# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass, field

import spmd_types as spmd
import torch
import torch_remat as remat

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common.attention import AttentionMetadataMap
from torchtitan.models.common.attention.linear_attention import LinearAttentionMetadata
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.linear import maybe_gather_tp_input
from torchtitan.models.common.nn_modules import LayerNorm, RMSNorm

from .attention import RWKV7TimeMix
from .feed_forward import RWKV7FeedForward
from .prologue import fused_prologue
from .state_dict_adapter import RWKV7StateDictAdapter


class RWKV7TransformerBlock(TransformerBlock):
    """Pre-norm RWKV7 time mixing and channel mixing."""

    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        attention: RWKV7TimeMix.Config  # pyrefly: ignore [bad-override]
        feed_forward: RWKV7FeedForward.Config  # pyrefly: ignore [bad-override]
        pre_norm: LayerNorm.Config | None = None

    def __init__(self, config: Config):
        super().__init__()
        self.pre_norm = config.pre_norm.build() if config.pre_norm is not None else None
        self.x_r: torch.Tensor
        self.x_w: torch.Tensor
        self.x_k: torch.Tensor
        self.x_v: torch.Tensor
        self.x_a: torch.Tensor
        self.x_g: torch.Tensor
        self.attention = config.attention.build()
        self.feed_forward = config.feed_forward.build()
        self.attention_norm = config.attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()
        for name in ("r", "w", "k", "v", "a", "g"):
            self.register_parameter(
                f"x_{name}",
                torch.nn.Parameter(torch.zeros(config.attention.hidden_size)),
            )

    def forward(
        self,
        x_TD: torch.Tensor,
        attention_metadata: LinearAttentionMetadata | None = None,
        positions: torch.Tensor | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
        v_first_TD: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del positions, padding_mask, aux_loss_denominator
        varlen = attention_metadata.varlen if attention_metadata is not None else None
        cu_seqlens = varlen.cu_seq_q if varlen is not None else None
        if spmd.is_type_checking() and cu_seqlens is not None:
            spmd.assert_type(
                cu_seqlens,
                {"dp": spmd.V, "cp": spmd.R, "tp": spmd.R},
                partition_spec=None,
            )

        residual_TD = self.pre_norm(x_TD) if self.pre_norm is not None else x_TD
        mix_6D = torch.stack(
            (self.x_r, self.x_w, self.x_k, self.x_v, self.x_a, self.x_g)
        )
        prologue_input_TD = maybe_gather_tp_input(self, residual_TD)
        remat.recompute_needs_tensor(prologue_input_TD)
        (xr_TD, xw_TD, xk_TD, xv_TD, xa_TD, xg_TD,) = fused_prologue(
            prologue_input_TD,
            self.attention_norm.weight,
            self.attention_norm.bias,
            mix_6D,
            cu_seqlens,
        )
        attention_TD, v_first_TD = self.attention(
            (xr_TD, xw_TD, xk_TD, xv_TD, xa_TD, xg_TD),
            attention_metadata,
            v_first_TD,
        )
        remat.recompute_needs_tensor(attention_TD)
        x_TD = residual_TD + attention_TD
        ffn_TD = self.feed_forward(
            self.ffn_norm(x_TD), attention_metadata=attention_metadata
        )
        x_TD = remat.region(
            torch.add, self.remat_region_name("ffn_residual"), recompute=False
        )(x_TD, ffn_TD)
        return x_TD, v_first_TD


class RWKV7Model(Decoder):
    """RWKV7 decoder for supervised training on packed documents."""

    state_dict_adapter_cls = RWKV7StateDictAdapter
    config: "RWKV7Model.Config"  # pyrefly: ignore [bad-override]

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        dim: int = 768
        vocab_size: int = 65536
        layers: list[RWKV7TransformerBlock.Config]  # pyrefly: ignore [bad-override]
        local_compile: LocalCompileConfig = field(
            default_factory=lambda: LocalCompileConfig(regions=["loss"])
        )
        # Use cuBLASLt's full-precision reduction without split-K. This makes
        # BF16 GEMM results independent of the packed token count. The setting
        # is process-wide; preserve PyTorch's default when it is disabled.
        disable_split_k: bool = False
        norm: RMSNorm.Config | LayerNorm.Config  # pyrefly: ignore [bad-override]

    def _parallelize(self, parallelism_context: ParallelismContext) -> None:
        if self.config.disable_split_k:
            torch.backends.cuda.preferred_blas_library("cublaslt")
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (
                False,
                False,
            )
        super()._parallelize(parallelism_context)

    def forward_embeddings(
        self,
        h: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata: AttentionMetadataMap | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del aux_loss_denominators
        v_first = None
        for layer in self.layers.values():
            layer_attention_metadata = (
                None
                if attention_metadata is None
                else attention_metadata.get(type(layer.attention.inner_attention))
            )
            h, v_first = layer(
                h,
                layer_attention_metadata,
                positions,
                padding_mask=padding_mask,
                v_first_TD=v_first,
            )
        h = self._pre_lm_head_norm_and_gather(h)
        if self._skip_lm_head:
            return h
        return self.lm_head(h) if self.lm_head is not None else h


__all__ = ["RWKV7Model", "RWKV7TransformerBlock"]
