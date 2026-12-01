# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""RWKV7 model flavors for supervised training."""

import math
from collections.abc import Callable
from functools import partial

import spmd_types as spmd
import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor, Replicate

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.base.sharding import ShardingConfig
from torchtitan.models.common import (
    LayerNorm,
    Linear,
    RowParallelLinear,
    VocabParallelEmbedding,
)
from torchtitan.models.common.decoder_sharding import (
    colwise_sharding_config,
    dense_param_placement,
    lm_head_sharding_config,
    replicated_activation_placement,
    replicated_input_colwise_sharding_config,
    residual_activation_placement,
    rowwise_sharding_config,
    token_embedding_sharding_config,
)

from .attention import RWKV7KernelBoundary, RWKV7LoRA, RWKV7TimeMix
from .feed_forward import RWKV7FeedForward
from .model import RWKV7Model, RWKV7TransformerBlock
from .sharding import (
    block_sharding_config,
    channel_mix_sharding_config,
    layer_norm_sharding_config,
    time_mix_sharding_config,
)

__all__ = ["RWKV7Model", "MODEL_FLAVORS", "build_model_config"]

_LAYERNORM_INIT = {"weight": nn.init.ones_, "bias": nn.init.zeros_}


def _copy_values(param: nn.Parameter, values: torch.Tensor) -> None:
    with torch.no_grad():
        if isinstance(param, DTensor):
            values = DTensor.from_local(
                values,
                param.device_mesh,
                [Replicate()] * param.device_mesh.ndim,
                run_check=False,
                shape=param.shape,
                stride=param.stride(),
            )
        param.copy_(values)


def _orthogonal(param: nn.Parameter, *, gain: float = 1.0) -> None:
    with torch.no_grad():
        device = param.to_local().device if isinstance(param, DTensor) else param.device
        values = torch.empty(param.shape, dtype=torch.float32, device=device)
        _copy_values(param, nn.init.orthogonal_(values, gain=gain))


def _zero(param: nn.Parameter) -> None:
    _copy_values(
        param,
        torch.zeros(param.shape, dtype=param.dtype, device=param.device),
    )


def _embedding_init(param: nn.Parameter) -> None:
    with torch.no_grad():
        param.uniform_(-1e-4, 1e-4)


def _lm_head_init(dim: int, vocab_size: int):
    gain = 0.5 * math.sqrt(vocab_size / dim) if vocab_size > dim else 0.5
    return {"weight": partial(_orthogonal, gain=gain)}


def _token_mix_init(dim: int, layer_id: int, num_layers: int, name: str):
    powers = {"r": 0.2, "w": 0.9, "k": 0.7, "v": 0.7, "a": 0.9, "g": 0.2}

    def init(param: nn.Parameter) -> None:
        ratio = 1 - layer_id / num_layers
        values = 1 - torch.linspace(0, 1, dim, device=param.device) ** (
            powers[name] * ratio
        )
        _copy_values(param, values)

    return init


def _head_params_init(layer_id: int, num_layers: int) -> dict[str, Callable]:
    def init_kk(param: nn.Parameter) -> None:
        values = 0.71 - 0.1 * torch.linspace(
            -0.5, 0.5, param.numel(), dtype=param.dtype, device=param.device
        )
        _copy_values(param, values.reshape(param.shape))

    def fill(value: float) -> Callable:
        def init(param: nn.Parameter) -> None:
            _copy_values(
                param,
                torch.full(param.shape, value, dtype=param.dtype, device=param.device),
            )

        return init

    return {
        "k_k": init_kk,
        "k_a": fill(1.02),
        "r_k": fill(-0.04),
        "g_weight": fill(((layer_id + 1) / num_layers) ** 0.7),
        "g_bias": _zero,
    }


def _lora_bias_init(
    dim: int,
    layer_id: int,
    num_layers: int,
    branch: str,
) -> Callable:
    def init(param: nn.Parameter) -> None:
        channels = torch.arange(dim, dtype=torch.float32, device=param.device)
        linear = channels / (dim - 1) - 0.5
        head_dim = 64
        zigzag = ((channels % head_dim) - (head_dim - 1) / 2) / ((head_dim - 1) / 2)
        zigzag = zigzag * zigzag.abs()
        if branch == "w":
            decay = -6 + 6 * (
                (channels / (dim - 1))
                ** (1 + (layer_id / max(num_layers - 1, 1)) ** 0.3)
            )
            values = decay + 0.5 + 2.5 * zigzag
        elif branch == "a":
            values = -0.19 + 0.3 * zigzag + 0.4 * linear
        elif branch == "v":
            values = 0.73 - 0.4 * linear
        else:
            raise ValueError(f"Unknown RWKV7 LoRA branch {branch!r}")
        _copy_values(param, values)

    return init


def _ffn_mix_init(dim: int, layer_id: int, num_layers: int):
    def init(param: nn.Parameter) -> None:
        ratio = 1 - layer_id / num_layers
        values = 1 - torch.linspace(0, 1, dim, device=param.device) ** (ratio**4)
        _copy_values(param, values)

    return init


def _build_layers(
    *,
    dim: int,
    n_layers: int,
    hidden_dim: int,
    decay_rank: int,
    gate_rank: int,
    a_rank: int,
    v_rank: int,
    norm_eps: float,
    chunk_size: int,
    enable_sp: bool,
) -> list[RWKV7TransformerBlock.Config]:
    input_sharding = replicated_input_colwise_sharding_config()
    lora_down_sharding = ShardingConfig(
        state_shardings={"weight": dense_param_placement(tp=spmd.R)},
        input_shardings={"input": replicated_activation_placement()},
        output_shardings=replicated_activation_placement(),
    )

    def projection(
        in_features: int, out_features: int, *, gain: float
    ) -> Linear.Config:
        return Linear.Config(
            in_features=in_features,
            out_features=out_features,
            param_init={"weight": partial(_orthogonal, gain=gain)},
            sharding_config=input_sharding,
        )

    def lora(
        *, layer_id: int, output_dim: int, rank: int, activation: str | None, bias: bool
    ) -> RWKV7LoRA.Config:
        name = {"tanh": "w", None: "a", "sigmoid": "g"}[activation]
        return RWKV7LoRA.Config(
            input_dim=dim,
            output_dim=output_dim,
            rank=rank,
            activation=activation,
            down=Linear.Config(
                in_features=dim,
                out_features=rank,
                param_init={"weight": partial(_orthogonal)},
                sharding_config=lora_down_sharding,
            ),
            up=Linear.Config(
                in_features=rank,
                out_features=output_dim,
                bias=bias,
                param_init={
                    "weight": partial(_orthogonal),
                    "bias": (
                        _lora_bias_init(dim, layer_id, n_layers, name)
                        if bias
                        else nn.init.zeros_
                    ),
                },
                sharding_config=colwise_sharding_config(
                    input_layout=replicated_activation_placement()
                ),
            ),
        )

    layers = []
    for layer_id in range(n_layers):
        layers.append(
            RWKV7TransformerBlock.Config(
                attention=RWKV7TimeMix.Config(
                    inner_attention=RWKV7KernelBoundary.Config(),
                    n_heads=dim // 64,
                    layer_id=layer_id,
                    hidden_size=dim,
                    head_dim=64,
                    value_dim=dim,
                    norm_eps=norm_eps,
                    chunk_size=chunk_size,
                    r_proj=projection(dim, dim, gain=1.0),
                    k_proj=projection(dim, dim, gain=0.1),
                    v_proj=projection(dim, dim, gain=1.0),
                    o_proj=RowParallelLinear.Config(
                        in_features=dim,
                        out_features=dim,
                        param_init={
                            "weight": partial(
                                _orthogonal, gain=1 / math.sqrt(2 * n_layers)
                            )
                        },
                        sharding_config=rowwise_sharding_config(
                            output_layout=residual_activation_placement(
                                enable_sp=enable_sp
                            )
                        ),
                    ),
                    w_lora=lora(
                        layer_id=layer_id,
                        output_dim=dim,
                        rank=decay_rank,
                        activation="tanh",
                        bias=True,
                    ),
                    a_lora=lora(
                        layer_id=layer_id,
                        output_dim=dim,
                        rank=a_rank,
                        activation=None,
                        bias=True,
                    ),
                    g_lora=lora(
                        layer_id=layer_id,
                        output_dim=dim,
                        rank=gate_rank,
                        activation="sigmoid",
                        bias=False,
                    ),
                    v_lora=(
                        None
                        if layer_id == 0
                        else RWKV7LoRA.Config(
                            input_dim=dim,
                            output_dim=dim,
                            rank=v_rank,
                            activation=None,
                            down=Linear.Config(
                                in_features=dim,
                                out_features=v_rank,
                                param_init={"weight": partial(_orthogonal)},
                                sharding_config=lora_down_sharding,
                            ),
                            up=Linear.Config(
                                in_features=v_rank,
                                out_features=dim,
                                bias=True,
                                param_init={
                                    "weight": partial(_orthogonal),
                                    "bias": _lora_bias_init(
                                        dim, layer_id, n_layers, "v"
                                    ),
                                },
                                sharding_config=colwise_sharding_config(
                                    input_layout=replicated_activation_placement()
                                ),
                            ),
                        )
                    ),
                    param_init=_head_params_init(layer_id, n_layers),
                    sharding_config=time_mix_sharding_config(enable_sp=enable_sp),
                ),
                feed_forward=RWKV7FeedForward.Config(
                    hidden_size=dim,
                    key=Linear.Config(
                        in_features=dim,
                        out_features=hidden_dim,
                        param_init={"weight": partial(_orthogonal)},
                        sharding_config=replicated_input_colwise_sharding_config(),
                    ),
                    value=RowParallelLinear.Config(
                        in_features=hidden_dim,
                        out_features=dim,
                        param_init={
                            "weight": partial(
                                _orthogonal, gain=1 / math.sqrt(2 * n_layers)
                            )
                        },
                        sharding_config=rowwise_sharding_config(
                            output_layout=residual_activation_placement(
                                enable_sp=enable_sp
                            )
                        ),
                    ),
                    param_init={"x_k": _ffn_mix_init(dim, layer_id, n_layers)},
                    sharding_config=channel_mix_sharding_config(enable_sp=enable_sp),
                ),
                pre_norm=(
                    LayerNorm.Config(
                        normalized_shape=dim,
                        eps=norm_eps,
                        param_init=_LAYERNORM_INIT,
                        sharding_config=layer_norm_sharding_config(enable_sp=enable_sp),
                    )
                    if layer_id == 0
                    else None
                ),
                attention_norm=LayerNorm.Config(
                    normalized_shape=dim,
                    eps=norm_eps,
                    param_init=_LAYERNORM_INIT,
                    sharding_config=layer_norm_sharding_config(enable_sp=enable_sp),
                ),
                ffn_norm=LayerNorm.Config(
                    normalized_shape=dim,
                    eps=norm_eps,
                    param_init=_LAYERNORM_INIT,
                    sharding_config=layer_norm_sharding_config(enable_sp=enable_sp),
                ),
                param_init={
                    f"x_{name}": _token_mix_init(dim, layer_id, n_layers, name)
                    for name in "rwkvag"
                },
                sharding_config=block_sharding_config(enable_sp=enable_sp),
            )
        )
    return layers


def _model_config(
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
    dim: int,
    n_layers: int,
    hidden_dim: int,
    decay_rank: int,
    gate_rank: int,
    a_rank: int,
    v_rank: int,
    vocab_size: int,
    chunk_size: int,
) -> RWKV7Model.Config:
    enable_sp = parallelism.enable_sequence_parallel
    norm_eps = 1e-5
    return RWKV7Model.Config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab_size,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            param_init={"weight": _embedding_init},
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=LayerNorm.Config(
            normalized_shape=dim,
            eps=norm_eps,
            param_init=_LAYERNORM_INIT,
            sharding_config=layer_norm_sharding_config(enable_sp=enable_sp),
        ),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=_lm_head_init(dim, vocab_size),
            sharding_config=lm_head_sharding_config(),
        ),
        layers=_build_layers(
            dim=dim,
            n_layers=n_layers,
            hidden_dim=hidden_dim,
            decay_rank=decay_rank,
            gate_rank=gate_rank,
            a_rank=a_rank,
            v_rank=v_rank,
            norm_eps=norm_eps,
            chunk_size=chunk_size,
            enable_sp=enable_sp,
        ),
    )


def _debugmodel(*, seq_len: int, parallelism: ParallelismConfig) -> RWKV7Model.Config:
    return _model_config(
        seq_len=seq_len,
        parallelism=parallelism,
        dim=256,
        n_layers=4,
        hidden_dim=1024,
        decay_rank=32,
        gate_rank=64,
        a_rank=32,
        v_rank=32,
        vocab_size=2048,
        chunk_size=32,
    )


def _0_1b(*, seq_len: int, parallelism: ParallelismConfig) -> RWKV7Model.Config:
    return _model_config(
        seq_len=seq_len,
        parallelism=parallelism,
        dim=768,
        n_layers=12,
        hidden_dim=3072,
        decay_rank=64,
        gate_rank=128,
        a_rank=64,
        v_rank=32,
        vocab_size=65536,
        chunk_size=32,
    )


def _0_4b(*, seq_len: int, parallelism: ParallelismConfig) -> RWKV7Model.Config:
    return _model_config(
        seq_len=seq_len,
        parallelism=parallelism,
        dim=1024,
        n_layers=24,
        hidden_dim=4096,
        decay_rank=64,
        gate_rank=128,
        a_rank=64,
        v_rank=32,
        vocab_size=65536,
        chunk_size=32,
    )


def _1_5b(*, seq_len: int, parallelism: ParallelismConfig) -> RWKV7Model.Config:
    return _model_config(
        seq_len=seq_len,
        parallelism=parallelism,
        dim=2048,
        n_layers=24,
        hidden_dim=8192,
        decay_rank=96,
        gate_rank=256,
        a_rank=96,
        v_rank=64,
        vocab_size=65536,
        chunk_size=32,
    )


def _2_9b(*, seq_len: int, parallelism: ParallelismConfig) -> RWKV7Model.Config:
    return _model_config(
        seq_len=seq_len,
        parallelism=parallelism,
        dim=2560,
        n_layers=32,
        hidden_dim=10240,
        decay_rank=96,
        gate_rank=320,
        a_rank=96,
        v_rank=64,
        vocab_size=65536,
        chunk_size=32,
    )


def _7_2b(*, seq_len: int, parallelism: ParallelismConfig) -> RWKV7Model.Config:
    return _model_config(
        seq_len=seq_len,
        parallelism=parallelism,
        dim=4096,
        n_layers=32,
        hidden_dim=16384,
        decay_rank=128,
        gate_rank=480,
        a_rank=128,
        v_rank=96,
        vocab_size=65536,
        chunk_size=32,
    )


def _13_3b(*, seq_len: int, parallelism: ParallelismConfig) -> RWKV7Model.Config:
    return _model_config(
        seq_len=seq_len,
        parallelism=parallelism,
        dim=4096,
        n_layers=61,
        hidden_dim=16384,
        decay_rank=192,
        gate_rank=384,
        a_rank=192,
        v_rank=128,
        vocab_size=65536,
        chunk_size=32,
    )


MODEL_FLAVORS = {
    "debugmodel": _debugmodel,
    "0.1B": _0_1b,
    "0.4B": _0_4b,
    "1.5B": _1_5b,
    "2.9B": _2_9b,
    "7.2B": _7_2b,
    "13.3B": _13_3b,
}


def build_model_config(
    flavor: str,
    *,
    seq_len: int | None = None,
    parallelism: ParallelismConfig,
    attn_backend: str = "rwkv7",
) -> RWKV7Model.Config:
    if flavor not in MODEL_FLAVORS:
        raise ValueError(
            f"Unknown RWKV7 flavor {flavor!r}; choose from {list(MODEL_FLAVORS)}"
        )
    if attn_backend != "rwkv7":
        raise ValueError(
            f"RWKV7 only supports attn_backend='rwkv7', got {attn_backend!r}"
        )
    if parallelism.pipeline_parallel_degree > 1:
        raise ValueError("RWKV7 does not support pipeline parallelism")
    if parallelism.context_parallel_degree > 1:
        raise ValueError("RWKV7 does not support context parallelism")
    if parallelism.expert_parallel_degree > 1:
        raise ValueError("RWKV7 does not support expert parallelism")
    if (
        parallelism.tensor_parallel_degree > 1
        and not parallelism.enable_sequence_parallel
    ):
        raise ValueError("RWKV7 tensor parallelism requires sequence parallelism")
    config = MODEL_FLAVORS[flavor](
        seq_len=2048 if seq_len is None else seq_len, parallelism=parallelism
    )
    tp_degree = parallelism.tensor_parallel_degree
    for layer in config.layers:
        if layer.attention.n_heads % tp_degree:
            raise ValueError(
                f"RWKV7 tensor parallel degree ({tp_degree}) must divide "
                f"the number of heads ({layer.attention.n_heads})"
            )
        if layer.feed_forward.key.out_features % tp_degree:
            raise ValueError(
                f"RWKV7 tensor parallel degree ({tp_degree}) must divide "
                f"the feed-forward hidden size ({layer.feed_forward.key.out_features})"
            )
    return config
