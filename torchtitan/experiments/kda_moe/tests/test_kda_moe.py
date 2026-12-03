# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import importlib.util
import unittest
from itertools import accumulate

import pytest
import torch
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

from torchtitan.components.optim import AdamW, OptimizersContainer
from torchtitan.config import derive
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.experiments.kda_moe import build_model_config
from torchtitan.experiments.kda_moe.model import KDAMoEModel, QuantileBalancedMoE
from torchtitan.models.common.attention import LinearAttentionMetadata
from torchtitan.models.common.attention.kda import KDA
from torchtitan.models.common.moe import QuantileBalancedTopKRouter
from torchtitan.models.qwen3_5.model import Qwen35TransformerBlock


class _ParallelismContext:
    ep_enabled = False
    tp = 1

    def get_optional_mesh(self, name: str) -> None:
        assert name == "loss"
        return None


def test_quantile_balancing_optimizer_hook() -> None:
    config = build_model_config(
        "debugmodel", seq_len=128, parallelism=ParallelismConfig()
    )
    assert isinstance(config.layers[0].attention, KDA.Config)
    model = config.build()
    model.init_states()
    assert isinstance(model, KDAMoEModel)
    assert isinstance(model.layers["0"], Qwen35TransformerBlock)
    moes = [layer.feed_forward for layer in model.layers.values()]
    for moe in moes:
        assert isinstance(moe, QuantileBalancedMoE)
        assert isinstance(moe.router, QuantileBalancedTopKRouter)
        histogram = moe.router.quantile_balancer.required_bias_histogram_EB
        for expert_id in range(moe.num_experts):
            histogram[expert_id, expert_id % histogram.shape[-1]] = 1
        moe.router.tokens_per_expert_E.fill_(3)
    optimizers = OptimizersContainer.Config(
        optimizers=[
            AdamW.Config(
                pattern=r".*",
                lr=0.0,
                weight_decay=0.0,
                fused=False,
            )
        ]
    ).build(model_parts=[model])
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.grad = torch.zeros_like(parameter)

    model._register_optimizer_hooks(optimizers, [model], _ParallelismContext())
    optimizers.step()

    for moe in moes:
        assert isinstance(moe, QuantileBalancedMoE)
        assert isinstance(moe.router, QuantileBalancedTopKRouter)
        assert moe.expert_bias_E is not None
        assert torch.count_nonzero(moe.expert_bias_E) > 0
        assert (
            torch.count_nonzero(moe.router.quantile_balancer.required_bias_histogram_EB)
            == 0
        )
        assert torch.count_nonzero(moe.router.tokens_per_expert_E) == 0


def test_vocabulary_weights_update_and_roundtrip_independently(tmp_path) -> None:
    config = build_model_config("debugmodel", parallelism=ParallelismConfig())
    model = config.build()
    model.init_states()
    embedding = model.tok_embeddings.weight
    head = model.lm_head.weight
    assert embedding.data_ptr() != head.data_ptr()
    unused_row = embedding[0].detach().clone()
    input_row = embedding[1].detach().clone()
    output_row = head[0].detach().clone()
    logits = model.lm_head(model.tok_embeddings(torch.tensor([1, 2])))
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 0])).backward()
    torch.optim.SGD([embedding, head], lr=0.1).step()
    torch.testing.assert_close(embedding[0], unused_row, rtol=0, atol=0)
    assert not torch.equal(embedding[1], input_row)
    assert not torch.equal(head[0], output_row)

    path = tmp_path / "model.pt"
    torch.save(model.state_dict(), path)
    restored = config.build()
    restored.load_state_dict(torch.load(path, weights_only=True))
    assert (
        restored.tok_embeddings.weight.data_ptr() != restored.lm_head.weight.data_ptr()
    )
    torch.testing.assert_close(
        restored.tok_embeddings.weight, embedding, rtol=0, atol=0
    )
    torch.testing.assert_close(restored.lm_head.weight, head, rtol=0, atol=0)


@pytest.mark.skipif(
    importlib.util.find_spec("dmuon") is None,
    reason="DMuon is an optional KDA optimizer dependency",
)
def test_dmuon_per_head_and_per_expert_matrix_policy() -> None:
    from torchtitan_recipes.models.kda_moe import kda_moe_debugmodel_dmuon

    recipe = kda_moe_debugmodel_dmuon(seq_len=128)
    with torch.device("meta"):
        model = recipe.model.build()
    layouts = model.matrix_layouts()
    expected_matrices = {
        "q_proj.weight": ((128, 256),) * 2,
        "k_proj.weight": ((128, 256),) * 2,
        "v_proj.weight": ((128, 256),) * 2,
        "forget_b.weight": ((128, 128),) * 2,
        "output_gate.weight": ((128, 256),) * 2,
        "forget_a.weight": ((128, 256),),
        "output_proj.weight": ((256, 256),),
        "routed_experts.w13.weight": ((128, 256),) * 16,
        "routed_experts.w2.weight": ((256, 128),) * 8,
        "shared_experts.w13.weight": ((512, 256),) * 2,
        "shared_experts.w2.weight": ((256, 512),),
        "router.gate.weight": ((8, 256),),
    }
    seen = set()
    for name, parameter in model.named_parameters():
        projection = next(
            (suffix for suffix in expected_matrices if name.endswith(suffix)),
            None,
        )
        if projection is None:
            assert name not in layouts, name
            continue
        seen.add(projection)
        matrices = tuple(
            matrix.shape for matrix in layouts[name].compile(parameter.shape).matrices
        )
        assert matrices == expected_matrices[projection], name
    assert seen == set(expected_matrices)


@pytest.mark.skipif(
    importlib.util.find_spec("dmuon") is None,
    reason="DMuon is an optional KDA optimizer dependency",
)
def test_accumulation_restores_owner_buckets_and_expires_publications(monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import Mock

    from torchtitan.experiments.kda_moe.throughput import (
        AccumulatingDMuonEngine,
        OwnerBucketedDMuonModel,
    )
    from torchtitan.training_engine import TrainingEngine

    with torch.device("meta"):
        config = build_model_config("debugmodel", parallelism=ParallelismConfig())
        model = derive(config, OwnerBucketedDMuonModel.Config).build()
    native = torch.empty(4, dtype=torch.bfloat16)
    matrices = Mock(
        broadcast_runs=[(native, 0, 2, (0, 0)), (native, 2, 2, (1, 0))],
        packed_buffers={"weight": native},
    )
    expected = torch.arange(4, dtype=native.dtype)
    buckets, publications = [], []

    def broadcast(buffer, *, src, group):
        publications.append(src)
        if src == 0:
            assert torch.equal(buffer, expected[:2])
        else:
            buffer.copy_(expected[2:])

    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
    monkeypatch.setattr(
        torch.distributed, "_coalescing_manager", lambda **_: nullcontext()
    )

    def unshard():
        # dMuon allocates fresh native storage and fills the slices owned locally.
        native.fill_(float("nan"))
        native[:2].copy_(expected[:2])
        model._broadcast_owner_buckets(
            matrices, buckets, None, {(0, 0): 0, (1, 0): 1}, native.device
        )
        assert torch.equal(native, expected)

    def run_microbatches(self, microbatches, loss_counts):
        for microbatch in microbatches:
            microbatch()

    def interrupt():
        raise RuntimeError("interrupted")

    engine = AccumulatingDMuonEngine.__new__(AccumulatingDMuonEngine)
    engine.model_parts = [model]
    monkeypatch.setattr(TrainingEngine, "_forward_backward_body", run_microbatches)
    for _ in range(3):
        engine._forward_backward_body([unshard, unshard], 1)
        expected.add_(4)
    with pytest.raises(RuntimeError, match="interrupted"):
        engine._forward_backward_body([unshard, interrupt], 1)
    expected.add_(4)
    unshard()
    expected.add_(4)
    unshard()
    assert publications == [0, 1] * 6


@pytest.mark.multi_gpu
@unittest.skipUnless(
    torch.cuda.device_count() >= 2 and importlib.util.find_spec("dmuon"),
    "requires dMuon and two CUDA devices",
)
class TestDMuonGlobalUpdate(DTensorTestBase):
    @property
    def world_size(self):
        return 2

    @property
    def device_type(self):
        return "cuda"

    @with_comms(eager_init=True)
    def test_clipped_head_updates_match_summed_gradients(self):
        import dmuon
        from dmuon.optim import direct_newton_schulz
        from torch.distributed.fsdp import fully_shard

        from torchtitan.components.optim import GradientClipper
        from torchtitan.distributed import ParallelismContext
        from torchtitan.distributed.fsdp import disable_fsdp_gradient_division
        from torchtitan.experiments.kda_moe.dmuon import (
            DMuon,
            DMuonContainer,
            DMuonGradientClipper,
        )

        device = torch.device("cuda", self.rank)
        context = ParallelismContext(
            dp_shard=2,
            dp_replicate=1,
            cp=1,
            tp=1,
            pp=1,
            ep=1,
            world_size=self.world_size,
            enable_sequence_parallel=False,
        )
        mesh = context.get_mesh("dp_shard")
        model = torch.nn.Linear(2, 4, device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            model.weight.zero_()
            model.bias.zero_()
        dmuon.dedicate_params(
            model,
            mesh,
            predicate=lambda name, parameter: name == "weight",
            param_policy_fn=lambda name, parameter: dmuon.DMuonParamPolicy(
                route="muon",
                matrix_layout=dmuon.MatrixLayout.view(2, 2, 2),
                param_dtype=torch.bfloat16,
                master_dtype=torch.bfloat16,
                optim_dtype=torch.bfloat16,
                grad_dtype=torch.float32,
            ),
        )
        fully_shard(model, mesh=mesh)
        disable_fsdp_gradient_division(model)
        config = DMuon.Config(
            pattern=".*",
            lr=0.5,
            adamw_lr=0.0,
            momentum=0.0,
            weight_decay=0.0,
        )
        optimizers = DMuonContainer.Config(optimizers=[config]).build(
            model_parts=[model]
        )
        (optimizer,) = optimizers
        clipper = DMuonGradientClipper(GradientClipper.Config(), optimizer=optimizer)

        parameters = list(model.parameters())
        inputs = torch.eye(2, device=device, dtype=torch.bfloat16)
        errors = torch.tensor(
            [[1, 2, 3, 4], [2, 0, 0, -1]], device=device, dtype=torch.bfloat16
        )
        model(inputs[self.rank]).backward(errors[self.rank])
        weight_grad = errors.T.float()
        bias_grad = errors.sum(0).float()
        expected_norm = torch.cat([weight_grad.flatten(), bias_grad]).norm()
        norm = clipper.clip_grad_norm_(parameters, 1.0, parallelism_context=context)
        torch.testing.assert_close(norm, expected_norm)
        coef = 1.0 / (expected_norm + 1e-6)
        torch.testing.assert_close(
            model.bias.grad.full_tensor(), (bias_grad * coef).bfloat16()
        )
        optimizers.step()

        coefficients = [(3.4445, -4.7750, 2.0315)] * 8 + [(2.0, -1.5, 0.5)] * 2
        updates = torch.cat(
            [
                direct_newton_schulz(head, coefficients=coefficients)
                for head in (weight_grad * coef).chunk(2)
            ]
        ).bfloat16()
        expected = torch.zeros_like(updates).add_(updates, alpha=-0.5 * 0.2 * 2**0.5)
        with torch.no_grad():
            torch.testing.assert_close(model(inputs).T, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    importlib.util.find_spec("cudnn") is None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="cuDNN KDA requires the frontend and an SM100/SM103 GPU",
)
@pytest.mark.parametrize("throughput", [False, True], ids=["base", "throughput"])
def test_ragged_packed_forward_backward_has_finite_gradients(throughput) -> None:
    torch.manual_seed(42)
    config = build_model_config("debugmodel", parallelism=ParallelismConfig())
    if throughput:
        pytest.importorskip("dmuon")
        from torchtitan_recipes.models.kda_moe import kda_moe_debugmodel_dmuon

        from torchtitan.experiments.kda_moe.throughput import four_gpu_throughput

        recipe = kda_moe_debugmodel_dmuon(
            parallelism=ParallelismConfig(data_parallel_shard_degree=2)
        )
        config = four_gpu_throughput(recipe, flavor="S").model
    with torch.device("meta"):
        model = config.build()
    model.to(torch.bfloat16)
    model.to_empty(device="cuda")
    model.init_states()
    model.train()
    lengths = (1, 3, 31, 63, 65, 127, 129, 255, 257, 2047, 1025)
    positions = torch.cat(
        [torch.arange(length, device="cuda", dtype=torch.int32) for length in lengths]
    )
    padding_mask = None
    expected_offsets = list(accumulate(lengths, initial=0))
    physical_offsets = expected_offsets
    if throughput:
        positions = torch.cat(
            (positions, torch.arange(7, device="cuda", dtype=torch.int32))
        )
        padding_mask = torch.arange(positions.numel(), device="cuda") >= sum(lengths)
        physical_offsets = [*expected_offsets, positions.numel()]
    metadata = model._get_attention_metadata(
        positions, padding_mask=padding_mask, max_num_documents=len(lengths) + 4
    )
    assert len(metadata) == 1
    linear_metadata = next(iter(metadata.values()))
    assert isinstance(linear_metadata, LinearAttentionMetadata)
    assert linear_metadata.varlen is not None
    recurrent_offsets = linear_metadata.varlen.cu_seq_q.tolist()
    assert recurrent_offsets[: len(physical_offsets)] == physical_offsets
    empty_slots = recurrent_offsets[len(physical_offsets) :]
    assert len(empty_slots) >= 4 and all(
        end == positions.numel() for end in empty_slots
    )
    tokens = torch.randint(
        config.vocab_size, (positions.numel(),), device="cuda", dtype=torch.long
    )

    embeddings = model.tok_embeddings(tokens)
    if throughput:
        # All five projections share the token input. A swapped output slice
        # changes attention even though its shape and gradients remain valid.
        attention = model.layers["0"].attention
        with torch.no_grad():
            packed = attention(embeddings, linear_metadata).float()
            separate = KDA.forward(attention, embeddings, linear_metadata).float()
            assert (packed - separate).norm() <= 0.01 * separate.norm()
    embeddings.retain_grad()
    logits = model.forward_embeddings(embeddings, positions, metadata)
    # Isolate the 2047-token document, which starts at an odd offset.
    start, stop = expected_offsets[-3:-1]
    torch.nn.functional.cross_entropy(
        logits[start:stop].float(),
        torch.randint_like(tokens[start:stop], config.vocab_size),
    ).backward()
    assert embeddings.grad is not None
    assert embeddings.grad[:start].count_nonzero() == 0
    assert embeddings.grad[start:stop].count_nonzero() > 0
    assert embeddings.grad[stop:].count_nonzero() == 0

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().max() > 0, name
    for layer in model.layers.values():
        histogram = (
            layer.feed_forward.router.quantile_balancer.required_bias_histogram_EB
        )
        assert torch.count_nonzero(histogram) > 0

    if throughput:
        # Merging the first three documents lets token 1 see token 0 in the next pack.
        merged_positions = positions.clone()
        merged_positions[: expected_offsets[3]] = torch.arange(
            expected_offsets[3], device=positions.device, dtype=positions.dtype
        )
        merged_metadata = model._get_attention_metadata(
            merged_positions,
            padding_mask=padding_mask,
            max_num_documents=len(lengths) + 4,
        )
        (merged,) = merged_metadata.values()
        merged_ends = [0, *physical_offsets[3:]]
        assert merged.varlen.cu_seq_q.shape == linear_metadata.varlen.cu_seq_q.shape
        assert merged.varlen.cu_seq_q[: len(merged_ends)].tolist() == merged_ends
        real_tokens = expected_offsets[-1]
        exact_positions = merged_positions[:real_tokens]
        exact_metadata = model._get_attention_metadata(exact_positions)
        (exact,) = exact_metadata.values()
        assert exact.varlen.cu_seq_q.tolist() == [0, *expected_offsets[3:]]
        exact_embeddings = embeddings[:real_tokens].detach().requires_grad_()
        exact_logits = model.forward_embeddings(
            exact_embeddings, exact_positions, exact_metadata
        )
        (grad,) = torch.autograd.grad(exact_logits[1, 0], exact_embeddings)
        assert grad[0].count_nonzero() > 0
        assert grad[2:].count_nonzero() == 0
