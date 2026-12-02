# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Throughput recipes for pure KDA MoE with per-head dMuon on four L20Ds."""

from dataclasses import replace

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.trainer import Trainer

from torchtitan_recipes.models import kda_moe


def kda_moe_s_dmuon() -> Trainer.Config:
    return replace(
        kda_moe.kda_moe_s_dmuon(
            parallelism=ParallelismConfig(data_parallel_shard_degree=4),
            num_tokens_per_microbatch_per_dp_rank=204_800,
            loss_num_chunks=16,
        ),
        activation_remat=None,
    )


def kda_moe_m_dmuon() -> Trainer.Config:
    return kda_moe.kda_moe_m_dmuon(
        parallelism=ParallelismConfig(data_parallel_shard_degree=4),
        num_tokens_per_microbatch_per_dp_rank=1_048_576,
        loss_num_chunks=32,
    )


def kda_moe_l_dmuon() -> Trainer.Config:
    return kda_moe.kda_moe_l_dmuon(
        parallelism=ParallelismConfig(data_parallel_shard_degree=4),
        num_tokens_per_microbatch_per_dp_rank=786_432,
        loss_num_chunks=32,
    )
