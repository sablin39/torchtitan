# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""RWKV7 time mixing backed by the rwkv7-kernels package."""

# Shape suffixes:
# T = packed tokens, D = model dimension, R = low-rank channels,
# H = heads, K = key head dimension, V = value head dimension.

from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch_remat as remat
from torch import nn

from torchtitan.models.base.module import Module
from torchtitan.models.common.attention import (
    create_varlen_metadata_for_document,
    InnerAttention,
    local_head_split,
)
from torchtitan.models.common.attention.linear_attention import (
    LinearAttention,
    LinearAttentionMetadata,
)
from torchtitan.models.common.flops import delta_rule_flops_per_token
from torchtitan.models.common.linear import Linear

from .prologue import chunk_rwkv7, gn_corr, kk_pre

_DECAY_SCALE = 0.6065306597126334


class RWKV7LoRA(Module):
    """RWKV's two-projection low-rank branch, including its nonlinear middle."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        input_dim: int
        output_dim: int
        rank: int
        activation: str | None
        down: Linear.Config
        up: Linear.Config

        def __post_init__(self):
            if self.activation not in (None, "sigmoid", "tanh"):
                raise ValueError(
                    "RWKV7 LoRA activation must be None, 'sigmoid', or 'tanh', "
                    f"got {self.activation!r}."
                )
            if self.down.in_features != self.input_dim:
                raise ValueError("RWKV7 LoRA down projection has the wrong input dim")
            if self.down.out_features != self.rank:
                raise ValueError("RWKV7 LoRA down projection has the wrong rank")
            if self.up.in_features != self.rank:
                raise ValueError("RWKV7 LoRA up projection has the wrong rank")
            if self.up.out_features != self.output_dim:
                raise ValueError("RWKV7 LoRA up projection has the wrong output dim")

    def __init__(self, config: Config):
        super().__init__()
        self.activation = config.activation
        self.down = config.down.build()
        self.up = config.up.build()

    def forward(self, x_TD: torch.Tensor) -> torch.Tensor:
        value_TR = self.down(x_TD)
        remat.recompute_needs_tensor(value_TR)
        if self.activation == "tanh":
            value_TR = torch.tanh(value_TR)
        elif self.activation == "sigmoid":
            value_TR = torch.sigmoid(value_TR)
        output_TD = self.up(value_TR)
        remat.recompute_needs_tensor(output_TD)
        return output_TD


class RWKV7KernelBoundary(InnerAttention):
    """Select packed-varlen metadata for the external RWKV7 kernels."""

    @dataclass(kw_only=True, slots=True)
    class Config(InnerAttention.Config):
        def build_attention_metadata(
            self,
            positions: torch.Tensor,
            *,
            padding_mask: torch.Tensor | None = None,
            max_num_documents: int | None = None,
            max_context_length: int | None = None,
        ) -> LinearAttentionMetadata:
            return LinearAttentionMetadata(
                varlen=create_varlen_metadata_for_document(
                    positions,
                    padding_mask=padding_mask,
                    max_num_documents=max_num_documents,
                    max_context_length=max_context_length,
                ),
                num_conv_history_tokens=0,
            )

    def __init__(self, config: Config):
        super().__init__()

    def forward(self):
        raise NotImplementedError("RWKV7TimeMix invokes its external kernel directly")


class RWKV7TimeMix(LinearAttention):
    """RWKV7's generalized delta rule and first-layer value residual.

    Each TP rank owns complete heads. The external TileLang kernels run inside
    a local SPMD boundary, and reset token shifts and recurrent state at every
    document boundary supplied by the packed dataloader.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(LinearAttention.Config):
        layer_id: int
        hidden_size: int
        head_dim: int
        value_dim: int
        norm_eps: float
        chunk_size: int
        r_proj: Linear.Config
        k_proj: Linear.Config
        v_proj: Linear.Config
        o_proj: Linear.Config
        w_lora: RWKV7LoRA.Config
        a_lora: RWKV7LoRA.Config
        g_lora: RWKV7LoRA.Config
        v_lora: RWKV7LoRA.Config | None

        def __post_init__(self):
            LinearAttention.Config.__post_init__(self)
            if self.layer_id < 0:
                raise ValueError(f"layer_id must be non-negative, got {self.layer_id}")
            if self.hidden_size != self.n_heads * self.head_dim:
                raise ValueError(
                    f"hidden_size ({self.hidden_size}) must equal "
                    f"n_heads * head_dim ({self.n_heads * self.head_dim})"
                )
            if self.head_dim != 64:
                raise ValueError(
                    f"RWKV7 training supports head_dim=64, got {self.head_dim}"
                )
            if self.value_dim % self.n_heads:
                raise ValueError(
                    f"value_dim ({self.value_dim}) must be divisible by "
                    f"n_heads ({self.n_heads})"
                )
            if self.v_lora is None and self.layer_id != 0:
                raise ValueError("v_lora is required after RWKV7's first layer")
            if self.v_lora is not None and self.layer_id == 0:
                raise ValueError("RWKV7's first layer must not have v_lora")
            if self.chunk_size not in (16, 32, 64):
                raise ValueError(
                    f"RWKV7 chunk_size must be 16, 32, or 64, got {self.chunk_size}"
                )

        def flops(self, positions: torch.Tensor) -> int:
            return positions.numel() * delta_rule_flops_per_token(
                num_heads=self.n_heads,
                key_head_dim=self.head_dim,
                v_head_dim=self.value_dim // self.n_heads,
            )

        def build_attention_metadata(
            self,
            positions: torch.Tensor,
            *,
            padding_mask: torch.Tensor | None = None,
            max_num_documents: int | None = None,
            max_context_length: int | None = None,
        ) -> LinearAttentionMetadata:
            return LinearAttentionMetadata(
                varlen=create_varlen_metadata_for_document(
                    positions,
                    padding_mask=padding_mask,
                    max_num_documents=max_num_documents,
                    max_context_length=max_context_length,
                ),
                num_conv_history_tokens=0,
            )

    def __init__(self, config: Config):
        self.config = config
        super().__init__()
        self.inner_attention = config.inner_attention.build()
        self.layer_id = config.layer_id
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.head_v_dim = config.value_dim // config.n_heads
        self.value_dim = config.value_dim
        self.chunk_size = config.chunk_size
        self.g_eps = config.head_dim * config.norm_eps

        self.r_proj = config.r_proj.build()
        self.k_proj = config.k_proj.build()
        self.v_proj = config.v_proj.build()
        self.o_proj = config.o_proj.build()
        self.w_lora = config.w_lora.build()
        self.a_lora = config.a_lora.build()
        self.g_lora = config.g_lora.build()
        self.v_lora = config.v_lora.build() if config.v_lora is not None else None

        self.k_k = nn.Parameter(torch.empty(config.n_heads, config.head_dim))
        self.k_a = nn.Parameter(torch.empty(config.n_heads, config.head_dim))
        self.r_k = nn.Parameter(torch.empty(config.n_heads, config.head_dim))
        self.g_weight = nn.Parameter(torch.empty(config.n_heads, self.head_v_dim))
        self.g_bias = nn.Parameter(torch.zeros(config.n_heads, self.head_v_dim))

    def forward(
        self,
        projection_inputs: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
        attention_metadata: LinearAttentionMetadata | None = None,
        v_first_TD: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        varlen = attention_metadata.varlen if attention_metadata is not None else None
        cu_seqlens = varlen.cu_seq_q if varlen is not None else None
        (
            xr_TD,
            xw_TD,
            xk_TD,
            xv_TD,
            xa_TD,
            xg_TD,
        ) = projection_inputs
        r_TD = self.r_proj(xr_TD)
        w_TD = -_DECAY_SCALE * torch.sigmoid(self.w_lora(xw_TD))
        k_TD = self.k_proj(xk_TD)
        v_TD = self.v_proj(xv_TD)
        if self.layer_id == 0:
            v_first_TD = v_TD
        else:
            assert v_first_TD is not None and self.v_lora is not None
            remat.recompute_needs_tensor(v_TD, v_first_TD)
            v_residual_TD = torch.sigmoid(self.v_lora(xv_TD))
            v_TD = torch.lerp(v_TD, v_first_TD, v_residual_TD)
        a_TD = torch.sigmoid(self.a_lora(xa_TD))
        g_TD = self.g_lora(xg_TD)
        remat.recompute_needs_tensor(r_TD, w_TD, k_TD, v_TD, a_TD, g_TD)

        k_TD, neg_kk_THK, kka_THK = kk_pre(
            k_TD, a_TD, self.k_k, self.k_a, self.head_dim
        )
        r_THK = local_head_split(r_TD, self.head_dim, cp_shard_dim=0)
        w_THK = local_head_split(w_TD, self.head_dim, cp_shard_dim=0)
        k_THK = local_head_split(k_TD, self.head_dim, cp_shard_dim=0)
        v_THV = local_head_split(v_TD, self.head_v_dim, cp_shard_dim=0)
        with spmd.local():
            output_THV, _ = chunk_rwkv7(
                r_THK.unsqueeze(0),
                w_THK.unsqueeze(0),
                k_THK.unsqueeze(0),
                v_THV.unsqueeze(0),
                neg_kk_THK.unsqueeze(0),
                kka_THK.unsqueeze(0),
                cu_seqlens,
                self.chunk_size,
                _DECAY_SCALE,
            )
            output_THV = output_THV.squeeze(0)
        output_THV = gn_corr(
            output_THV,
            r_THK,
            k_THK,
            self.r_k,
            v_THV,
            local_head_split(g_TD, self.head_v_dim, cp_shard_dim=0),
            self.g_weight,
            self.g_bias,
            self.g_eps,
        )
        remat.recompute_needs_tensor(output_THV)
        return self.o_proj(output_THV.flatten(1)), v_first_TD


__all__ = ["RWKV7LoRA", "RWKV7TimeMix"]
