# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""RWKV7-specific activation and per-head parameter sharding."""

import spmd_types as spmd

from torchtitan.models.base.sharding import ShardingConfig
from torchtitan.models.common.decoder_sharding import (
    dense_activation_placement,
    dense_param_placement,
    residual_activation_placement,
)


def time_mix_sharding_config(*, enable_sp: bool) -> ShardingConfig:
    residual_layout = residual_activation_placement(enable_sp=enable_sp)
    head_layout = dense_activation_placement(tp=spmd.S(-1), cp=spmd.S(0))
    head_params = dense_param_placement(tp=spmd.S(0))
    return ShardingConfig(
        state_shardings={
            "k_k": head_params,
            "k_a": head_params,
            "r_k": head_params,
            "g_weight": head_params,
            "g_bias": head_params,
        },
        input_shardings={"v_first_TD": head_layout},
        output_shardings=(residual_layout, head_layout),
    )


def layer_norm_sharding_config(*, enable_sp: bool) -> ShardingConfig:
    layout = residual_activation_placement(enable_sp=enable_sp)
    param_layout = dense_param_placement(tp=spmd.R if enable_sp else spmd.I)
    return ShardingConfig(
        state_shardings={"weight": param_layout, "bias": param_layout},
        input_shardings={"input": layout},
        output_shardings=layout,
    )


def channel_mix_sharding_config(*, enable_sp: bool) -> ShardingConfig:
    layout = residual_activation_placement(enable_sp=enable_sp)
    return ShardingConfig(
        state_shardings={"x_k": dense_param_placement(tp=spmd.R)},
        input_shardings={"x_TD": layout},
        output_shardings=layout,
    )


def block_sharding_config(*, enable_sp: bool) -> ShardingConfig:
    residual_layout = residual_activation_placement(enable_sp=enable_sp)
    head_layout = dense_activation_placement(tp=spmd.S(-1), cp=spmd.S(0))
    replicated_params = dense_param_placement(tp=spmd.R)
    return ShardingConfig(
        state_shardings={
            name: replicated_params
            for name in ("x_r", "x_w", "x_k", "x_v", "x_a", "x_g")
        },
        input_shardings={"x_TD": residual_layout, "v_first_TD": head_layout},
        output_shardings=(residual_layout, head_layout),
    )


__all__ = [
    "block_sharding_config",
    "channel_mix_sharding_config",
    "layer_norm_sharding_config",
    "time_mix_sharding_config",
]
