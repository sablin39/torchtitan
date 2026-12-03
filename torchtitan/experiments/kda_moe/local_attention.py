# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Local packed KDA projections and short convolution.

T = tokens, D = model width, C = convolution channels, W = convolution width,
H = heads, K = head width, V = value width.
"""

from dataclasses import dataclass

import torch

from torchtitan.models.common.attention.kda import InnerKDA, KDA
from torchtitan.quantization.mxfp8.linear import MXFP8Linear


class PackedShortConvKDA(InnerKDA):
    """Use a 256-channel input-gradient tile on the packed S and L shapes."""

    @dataclass(kw_only=True, slots=True)
    class Config(InnerKDA.Config):
        pass

    def short_convolution(
        self, qkv_1TC, conv_weight_C1W, initial_state=None, *, cu_seqlens, routing
    ):
        from attn_gym.linear.short_conv import causal_conv1d, ShortConvConfig

        return causal_conv1d(
            qkv_1TC,
            conv_weight_C1W[:, 0],
            activation="silu",
            cu_seqlens=cu_seqlens,
            initial_state=initial_state,
            kernel_options={
                "input_grad_config": ShortConvConfig(
                    threads=128, channels_per_thread=2, times_per_block=16
                )
            },
        )


class JointMXFP8Linear(MXFP8Linear):
    """Keep the per-projection parameters while sharing the MXFP8 input operands."""

    @dataclass(kw_only=True, slots=True)
    class Config(MXFP8Linear.Config):
        pass

    def project_jointly(self, x_TD, *other_weights):
        # dMuon accumulates each leaf gradient after cat's backward splits it.
        return self._linear(x_TD, torch.cat((self.weight, *other_weights)), None)


class JointInputProjectionKDA(KDA):
    """Project the common normalized input once for local MXFP8 dMuon training."""

    @dataclass(kw_only=True, slots=True)
    class Config(KDA.Config):
        q_proj: JointMXFP8Linear.Config

        def __post_init__(self):
            KDA.Config.__post_init__(self)
            if self.q_proj.inplace_wgrad_accum or any(
                proj.bias
                for proj in (
                    self.q_proj,
                    self.k_proj,
                    self.v_proj,
                    self.output_gate,
                    self.forget_a,
                )
            ):
                raise ValueError(
                    "Joint KDA input projections require bias=False and out-of-place WGRAD."
                )

    def forward(self, x_TD, attention_metadata=None, positions=None):
        if x_TD.ndim != 2:
            raise ValueError(f"KDA input must have shape [T, D], got {x_TD.shape}.")
        varlen = attention_metadata.varlen if attention_metadata is not None else None
        offsets = varlen.cu_seq_q if varlen is not None else None
        projections_TC = self.q_proj.project_jointly(
            x_TD,
            self.k_proj.weight,
            self.v_proj.weight,
            self.output_gate.weight,
            self.forget_a.weight,
        )
        width = self.n_heads * self.head_dim
        qkv_TC, out_gate_TC, forget_TK = projections_TC.split(
            (3 * width, width, self.head_dim), dim=-1
        )
        conv_weight_C1W = torch.cat(
            (self.q_conv.weight, self.k_conv.weight, self.v_conv.weight)
        )
        conv_1TC = self.inner_attention.short_convolution(
            qkv_TC.contiguous().unsqueeze(0),
            conv_weight_C1W,
            cu_seqlens=offsets,
            routing=None,
        )
        q_1THK, k_1THK, v_1THV = (
            part.unflatten(-1, (-1, self.head_dim))
            for part in conv_1TC.chunk(3, dim=-1)
        )
        gate_THK = self.forget_b(forget_TK.contiguous()).unflatten(
            -1, (-1, self.head_dim)
        )
        out_THV = self.inner_attention.kda_core(
            q_1THK,
            k_1THK,
            v_1THV,
            gate_THK.unsqueeze(0),
            self.beta(x_TD).unsqueeze(0),
            self.A_log,
            self.dt_bias,
            cu_seqlens=offsets,
            routing=None,
        ).squeeze(0)
        out_gate_THV = out_gate_TC.contiguous().unflatten(-1, (-1, self.head_dim))
        return self.output_proj(self.output_norm(out_THV, out_gate_THV).flatten(-2))
