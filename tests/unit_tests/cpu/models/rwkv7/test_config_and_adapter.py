# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from unittest import mock

import pytest
import torch
import torch.distributed as dist
from torch.testing._internal.distributed.fake_pg import FakeStore

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.rwkv7 import build_model_config
from torchtitan.models.rwkv7.state_dict_adapter import RWKV7StateDictAdapter


def test_cpu_initialization_writes_every_parameter() -> None:
    torch.manual_seed(42)
    model = build_model_config(
        "debugmodel", seq_len=128, parallelism=ParallelismConfig()
    ).build()
    model.init_states()

    for name, parameter in model.named_parameters():
        assert parameter.dtype == torch.float32
        assert torch.isfinite(parameter).all(), name
        if not name.endswith("bias"):
            assert parameter.count_nonzero().item() > 0, name
    assert model.layers["0"].pre_norm is not None
    assert model.layers["1"].pre_norm is None


@pytest.mark.parametrize("disable_split_k", [False, True])
def test_split_k_setting_is_applied_during_parallelization(
    disable_split_k: bool,
) -> None:
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=1)
    context = ParallelismContext(
        dp_replicate=1,
        dp_shard=1,
        cp=1,
        tp=1,
        pp=1,
        ep=1,
        world_size=1,
        enable_sequence_parallel=False,
    )
    try:
        with mock.patch(
            "torchtitan.distributed.parallelism_context.device_type", "cpu"
        ):
            context.build_mesh()
        config = build_model_config(
            "debugmodel", seq_len=128, parallelism=ParallelismConfig()
        )
        config.disable_split_k = disable_split_k
        model = config.build()
        with (
            mock.patch(
                "torch.backends.cuda.preferred_blas_library"
            ) as preferred_library,
            mock.patch.object(
                torch._C,
                "_set_cublas_allow_bf16_reduced_precision_reduction",
            ) as reduced_precision,
        ):
            model._parallelize(context)
        assert preferred_library.call_count == int(disable_split_k)
        if disable_split_k:
            preferred_library.assert_called_once_with("cublaslt")
            reduced_precision.assert_called_once_with(False, False)
        else:
            reduced_precision.assert_not_called()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("parallelism", "error"),
    [
        (ParallelismConfig(pipeline_parallel_degree=2), "pipeline parallelism"),
        (ParallelismConfig(context_parallel_degree=2), "context parallelism"),
        (ParallelismConfig(expert_parallel_degree=2), "expert parallelism"),
        (
            ParallelismConfig(tensor_parallel_degree=2, enable_sequence_parallel=False),
            "requires sequence parallelism",
        ),
    ],
)
def test_reject_unsupported_parallelism(
    parallelism: ParallelismConfig, error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        build_model_config("debugmodel", seq_len=128, parallelism=parallelism)


def test_hf_checkpoint_round_trip_covers_every_native_state() -> None:
    config = build_model_config(
        "debugmodel", seq_len=128, parallelism=ParallelismConfig()
    )
    adapter = RWKV7StateDictAdapter(config, hf_assets_path=None)
    generator = torch.Generator().manual_seed(42)
    model = config.build()
    native = {
        key: torch.randn(parameter.shape, generator=generator)
        for key, parameter in model.named_parameters()
    }

    hf_state_dict = adapter.to_hf(native)
    for key, value in hf_state_dict.items():
        assert not key.startswith("model.layers.0.attn.v_lora.")
        if "_lora." in key and key.endswith("weight"):
            assert ".lora.0.weight" in key or ".lora.2.weight" in key
        if key.endswith(("attn.g_norm.weight", "attn.g_norm.bias")):
            assert value.shape == (config.dim,)
        if key.endswith(("attn.k_k", "attn.k_a")):
            assert value.shape == (config.dim,)
    restored = adapter.to_hf(adapter.from_hf(hf_state_dict))
    assert restored.keys() == hf_state_dict.keys()
    for key, value in hf_state_dict.items():
        torch.testing.assert_close(restored[key], value, rtol=0, atol=0)
