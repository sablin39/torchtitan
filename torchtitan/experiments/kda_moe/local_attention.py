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


class LocalQKVProjectionKDA(KDA):
    """Produce contiguous Q/K/V in one local GEMM while retaining separate parameters."""

    @dataclass(kw_only=True, slots=True)
    class Config(KDA.Config):
        pass

    def forward(self, x_TD, attention_metadata=None, positions=None):
        varlen = attention_metadata.varlen if attention_metadata is not None else None
        offsets = varlen.cu_seq_q if varlen is not None else None
        weight_CD = torch.cat(
            (self.q_proj.weight, self.k_proj.weight, self.v_proj.weight)
        )
        qkv_1TC = torch.nn.functional.linear(x_TD, weight_CD).unsqueeze(0)
        conv_weight_C1W = torch.cat(
            (self.q_conv.weight, self.k_conv.weight, self.v_conv.weight)
        )
        conv_1TC = self.inner_attention.short_convolution(
            qkv_1TC, conv_weight_C1W, cu_seqlens=offsets, routing=None
        )
        q_1THK, k_1THK, v_1THV = (
            part.unflatten(-1, (-1, self.head_dim))
            for part in conv_1TC.chunk(3, dim=-1)
        )
        gate_THK = self.forget_b(self.forget_a(x_TD)).unflatten(-1, (-1, self.head_dim))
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
        out_gate_THV = self.output_gate(x_TD).unflatten(-1, (-1, self.head_dim))
        return self.output_proj(self.output_norm(out_THV, out_gate_THV).flatten(-2))
