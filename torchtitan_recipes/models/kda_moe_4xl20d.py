# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Throughput recipes for pure KDA MoE with per-head dMuon on four L20Ds."""

from collections.abc import Callable
from dataclasses import dataclass

from torchtitan.config import derive
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.trainer import Trainer

from torchtitan_recipes.models import kda_moe


class _B300ReferenceMetrics(MetricsProcessor):
    """Report MFU against the dense BF16 peak of one HGX B300."""

    @dataclass(kw_only=True, slots=True)
    class Config(MetricsProcessor.Config):
        pass

    def __init__(self, config: Config, **kwargs) -> None:
        super().__init__(config, **kwargs)
        self.gpu_peak_flops = 2.25e15


def _four_gpu_dmuon(
    recipe: Callable[..., Trainer.Config], *, tokens_per_rank: int, loss_num_chunks: int
) -> Trainer.Config:
    config = recipe(
        parallelism=ParallelismConfig(data_parallel_shard_degree=4),
        num_tokens_per_microbatch_per_dp_rank=tokens_per_rank,
        loss_num_chunks=loss_num_chunks,
    )
    config.training.num_tokens_per_train_step = 3_145_728
    config.metrics = derive(config.metrics, _B300ReferenceMetrics.Config)
    return config


def kda_moe_s_dmuon() -> Trainer.Config:
    config = _four_gpu_dmuon(
        kda_moe.kda_moe_s_dmuon, tokens_per_rank=196_608, loss_num_chunks=16
    )
    config.activation_remat = None
    return config


def kda_moe_m_dmuon() -> Trainer.Config:
    config = _four_gpu_dmuon(
        kda_moe.kda_moe_m_dmuon, tokens_per_rank=98_304, loss_num_chunks=16
    )
    config.activation_remat = None
    return config


def kda_moe_l_dmuon() -> Trainer.Config:
    return _four_gpu_dmuon(
        kda_moe.kda_moe_l_dmuon, tokens_per_rank=786_432, loss_num_chunks=32
    )


def kda_moe_s_dmuon_throughput() -> Trainer.Config:
    from torchtitan.experiments.kda_moe.throughput import four_gpu_throughput

    return four_gpu_throughput(kda_moe_s_dmuon(), flavor="S")


def kda_moe_m_dmuon_throughput() -> Trainer.Config:
    from torchtitan.experiments.kda_moe.throughput import four_gpu_throughput

    return four_gpu_throughput(kda_moe_m_dmuon(), flavor="M")


def kda_moe_l_dmuon_throughput() -> Trainer.Config:
    from torchtitan.experiments.kda_moe.throughput import four_gpu_throughput

    config = _four_gpu_dmuon(
        kda_moe.kda_moe_l_dmuon, tokens_per_rank=65_536, loss_num_chunks=32
    )
    return four_gpu_throughput(config, flavor="L")
