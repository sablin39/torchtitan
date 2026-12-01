# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.attention import create_varlen_metadata_for_document
from torchtitan.models.common.attention.linear_attention import LinearAttentionMetadata
from torchtitan.models.rwkv7 import build_model_config
from torchtitan.models.rwkv7.prologue import fused_prologue


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_fused_prologue_supports_model_width_and_packed_documents() -> None:
    torch.manual_seed(42)
    num_tokens, dim = 128, 768
    inputs = tuple(
        torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for shape in ((num_tokens, dim), (dim,), (dim,), (6, dim))
    )
    cu_seqlens = torch.tensor([0, 37, 64, num_tokens], device="cuda", dtype=torch.int32)
    outputs = fused_prologue(*inputs, cu_seqlens)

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
def test_packed_documents_match_independent_forwards_and_backward() -> None:
    torch.manual_seed(42)
    config = build_model_config(
        "debugmodel", seq_len=128, parallelism=ParallelismConfig()
    )
    config.layers = config.layers[:2]
    model = config.build().cuda().to(torch.bfloat16)
    model.init_states()
    lengths = (5, 37, 22)
    positions = torch.cat(
        [torch.arange(length, device="cuda", dtype=torch.int32) for length in lengths]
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
