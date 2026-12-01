# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""RWKV7 channel mixing with document-boundary token shifts."""

from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch_remat as remat
from torch import nn

from torchtitan.models.common.attention.linear_attention import LinearAttentionMetadata
from torchtitan.models.common.feed_forward import FeedForward
from torchtitan.models.common.linear import Linear, maybe_gather_tp_input

from .prologue import ffn_prologue


class RWKV7FeedForward(FeedForward):
    """RWKV7's token-shifted squared-ReLU feed-forward network."""

    @dataclass(kw_only=True, slots=True)
    class Config(FeedForward.Config):
        hidden_size: int
        key: Linear.Config
        value: Linear.Config

    def __init__(self, config: Config):
        self.config = config
        super().__init__()
        self.x_k = nn.Parameter(torch.zeros(config.hidden_size))
        self.key = config.key.build()
        self.value = config.value.build()

    def forward(
        self,
        x_TD: torch.Tensor,
        *,
        attention_metadata: LinearAttentionMetadata | None = None,
    ) -> torch.Tensor:
        x_TD = maybe_gather_tp_input(self, x_TD)
        remat.recompute_needs_tensor(x_TD)
        varlen = attention_metadata.varlen if attention_metadata is not None else None
        cu_seqlens = varlen.cu_seq_q if varlen is not None else None
        if spmd.is_type_checking() and cu_seqlens is not None:
            spmd.assert_type(
                cu_seqlens,
                {"dp": spmd.V, "cp": spmd.R, "tp": spmd.R},
                partition_spec=None,
            )
        shifted_TD = ffn_prologue(x_TD, self.x_k, cu_seqlens=cu_seqlens)
        remat.recompute_needs_tensor(shifted_TD)
        projected_TF = self.key(shifted_TD)
        remat.recompute_needs_tensor(projected_TF)
        activated_TF = torch.relu(projected_TF).square()
        remat.recompute_needs_tensor(activated_TF)
        return self.value(activated_TF)


__all__ = ["RWKV7FeedForward"]
