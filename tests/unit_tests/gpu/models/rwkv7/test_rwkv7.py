# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any
from unittest import mock

import pytest
import torch
import torch.distributed as dist
from torch.testing._internal.distributed.fake_pg import FakeStore

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common.attention import create_varlen_metadata_for_document
from torchtitan.models.common.attention.linear_attention import LinearAttentionMetadata
from torchtitan.models.rwkv7 import build_model_config
from torchtitan.models.rwkv7.prologue import fused_prologue


def _small_hf_model():
    from scripts.checkpoint_conversion.convert_rwkv7_g1l_to_hf import (
        CONFIGURATION_SOURCE,
        MODELING_SOURCE,
    )

    namespace: dict[str, Any] = {"__name__": "rwkv7_hf_test"}
    exec(CONFIGURATION_SOURCE, namespace)
    exec(
        MODELING_SOURCE.replace("from .configuration_rwkv7 import RWKV7Config", ""),
        namespace,
    )
    config = namespace["RWKV7Config"](
        hidden_size=128,
        intermediate_size=512,
        num_hidden_layers=2,
        num_heads=2,
        decay_low_rank_dim=16,
        gate_low_rank_dim=32,
        a_low_rank_dim=16,
        v_low_rank_dim=8,
        vocab_size=256,
        eos_token_id=255,
        max_position_embeddings=64,
    )
    torch.manual_seed(42)
    return namespace["RWKV7ForCausalLM"](config).cuda().to(torch.bfloat16).eval()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@torch.inference_mode()
def test_hf_cached_generation_preserves_current_values_and_packing() -> None:
    model = _small_hf_model()
    input_ids = torch.tensor([[0, 0, 11, 12, 13], [21, 22, 23, 24, 25]], device="cuda")
    attention_mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], device="cuda")
    packed = model(input_ids, attention_mask, use_cache=True)
    empty = model(
        input_ids, attention_mask, cache=type(packed.past_key_values)(), use_cache=True
    )
    torch.testing.assert_close(empty.logits, packed.logits, rtol=0, atol=0)

    token = packed.logits[:, -1:].argmax(-1)
    mask = torch.cat((attention_mask, torch.ones_like(token)), dim=1)
    decoded = model(token, mask, cache=packed.past_key_values, use_cache=True)
    for row, length in enumerate((3, 5)):
        expected = model(
            torch.cat((input_ids[row : row + 1, -length:], token[row : row + 1]), 1),
            use_cache=False,
        )
        torch.testing.assert_close(
            decoded.logits[row, 0], expected.logits[0, -1], atol=0.002, rtol=0.02
        )
    for layer in decoded.past_key_values.layers:
        assert layer.number_of_states == 2
        assert set(layer.conv_states) == {0, 1}
        assert layer.recurrent_states[1] is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_hf_uncached_generation_ignores_cache_history() -> None:
    model = _small_hf_model()
    input_ids = torch.tensor([[0, 0, 11, 12, 13], [21, 22, 23, 24, 25]], device="cuda")
    attention_mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], device="cuda")
    cached = model.generate(
        input_ids,
        attention_mask=attention_mask,
        max_new_tokens=3,
        do_sample=False,
        use_cache=True,
        return_dict_in_generate=True,
        output_logits=True,
    )

    class ForceCachedTokens:
        def __call__(self, ids, scores):
            step = ids.shape[1] - input_ids.shape[1]
            if step >= len(cached.logits):
                return scores
            tokens = cached.logits[step].argmax(-1, keepdim=True)
            return torch.full_like(scores, -torch.inf).scatter(1, tokens, 0.0)

    uncached = model.generate(
        input_ids,
        attention_mask=attention_mask,
        max_new_tokens=3,
        do_sample=False,
        use_cache=False,
        return_dict_in_generate=True,
        output_logits=True,
        logits_processor=[ForceCachedTokens()],
    )
    torch.testing.assert_close(uncached.sequences, cached.sequences, rtol=0, atol=0)
    for actual, expected in zip(uncached.logits, cached.logits, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.002)
    assert uncached.past_key_values is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_fused_prologue_supports_model_width_and_packed_documents() -> None:
    torch.manual_seed(42)
    num_tokens, dim = 128, 768
    x, weight, bias, mix = inputs = (
        torch.randn(
            (num_tokens, dim), device="cuda", dtype=torch.bfloat16, requires_grad=True
        ),
        torch.randn((dim,), device="cuda", dtype=torch.bfloat16, requires_grad=True),
        torch.randn((dim,), device="cuda", dtype=torch.bfloat16, requires_grad=True),
        torch.randn((6, dim), device="cuda", dtype=torch.bfloat16, requires_grad=True),
    )
    cu_seqlens = torch.tensor([0, 37, 64, num_tokens], device="cuda", dtype=torch.int32)
    outputs = fused_prologue(x, weight, bias, mix, cu_seqlens)

    def reference() -> tuple[torch.Tensor, ...]:
        normalized = torch.nn.functional.layer_norm(
            inputs[0].float(), (dim,), inputs[1].float(), inputs[2].float(), 1e-5
        )
        previous = torch.zeros_like(normalized)
        for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist()):
            previous[start + 1 : end] = normalized[start : end - 1]
        delta = previous - normalized
        return tuple(
            (normalized + delta * inputs[3][j].float()).bfloat16() for j in range(6)
        )

    expected = reference()
    for actual_value, expected_value in zip(outputs, expected):
        torch.testing.assert_close(actual_value, expected_value, atol=0.02, rtol=0.02)
    grad_outputs = tuple(torch.randn_like(value) for value in outputs)
    actual_grads = torch.autograd.grad(outputs, inputs, grad_outputs)
    expected_grads = torch.autograd.grad(reference(), inputs, grad_outputs)
    for actual_value, expected_value in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_value, expected_value, atol=0.08, rtol=0.08)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("disable_split_k", [False, True])
def test_packed_documents_match_independent_forwards_and_backward(
    disable_split_k: bool,
) -> None:
    torch.manual_seed(42)
    config = build_model_config(
        "debugmodel", seq_len=128, parallelism=ParallelismConfig()
    )
    config.disable_split_k = disable_split_k
    config.layers = config.layers[:2]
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
    with mock.patch("torchtitan.distributed.parallelism_context.device_type", "cuda"):
        context.build_mesh()
    try:
        model = config.build().cuda().to(torch.bfloat16)
        model._parallelize(context)
        model.init_states()
        lengths = (5, 37, 22)
        positions = torch.cat(
            [
                torch.arange(length, device="cuda", dtype=torch.int32)
                for length in lengths
            ]
        )
        metadata = LinearAttentionMetadata(
            varlen=create_varlen_metadata_for_document(positions),
            num_conv_history_tokens=0,
        )
        packed_embeddings = torch.randn(
            sum(lengths), config.dim, device="cuda", dtype=torch.bfloat16
        )

        packed = model.forward_embeddings(
            packed_embeddings,
            attention_metadata={
                type(model.layers["0"].attention.inner_attention): metadata
            },
        )
        independent = []
        start = 0
        for length in lengths:
            document = packed_embeddings[start : start + length].clone()
            independent.append(model.forward_embeddings(document))
            start += length
        expected = torch.cat(independent)
        if config.disable_split_k:
            assert not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            torch.testing.assert_close(packed, expected, atol=0, rtol=0)
        else:
            torch.testing.assert_close(packed, expected, atol=0.02, rtol=0.02)

        packed_embeddings.requires_grad_()
        packed = model.forward_embeddings(
            packed_embeddings,
            attention_metadata={
                type(model.layers["0"].attention.inner_attention): metadata
            },
        )
        packed.float().square().mean().backward()
        assert packed_embeddings.grad is not None
        assert torch.isfinite(packed_embeddings.grad).all()
        assert packed_embeddings.grad.abs().max() > 0
        for name, parameter in model.named_parameters():
            if name == "tok_embeddings.weight":
                assert parameter.grad is None
                continue
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
            assert parameter.grad.abs().max() > 0, name
    finally:
        dist.destroy_process_group()
