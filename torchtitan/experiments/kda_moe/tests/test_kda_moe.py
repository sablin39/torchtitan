# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import importlib.util
import unittest

import pytest
import torch
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

from torchtitan.components.optim import AdamW, OptimizersContainer
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.experiments.kda_moe import build_model_config, GroupedKDA
from torchtitan.experiments.kda_moe.kernels import (
    _reference_short_conv,
    _reference_wy_gqa_kda,
    NativeDenseFeedForward,
    NativeGatedRMSNorm,
    NativeQuantileBalancedTopKRouter,
)
from torchtitan.experiments.kda_moe.model import KDAMoEModel, QuantileBalancedMoE
from torchtitan.models.common.attention import LinearAttentionMetadata
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.moe import QuantileBalancedTopKRouter
from torchtitan.models.common.norm import GatedRMSNorm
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
    assert isinstance(config.layers[0].attention, GroupedKDA.Config)
    assert config.layers[0].attention.n_heads == 4
    assert config.layers[0].attention.num_kv_heads == 2
    model = config.build()
    model.init_states()
    assert isinstance(model, KDAMoEModel)
    assert model.layers["0"].attention.A_log.shape == (2,)
    assert model.layers["0"].attention.dt_bias.shape == (2, 128)
    assert model.tok_embeddings.weight is model.lm_head.weight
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
        "q_proj.weight": ((128, 256),) * 4,
        "k_proj.weight": ((128, 256),) * 2,
        "v_proj.weight": ((128, 256),) * 2,
        "forget_b.weight": ((128, 128),) * 2,
        "output_gate.weight": ((128, 256),) * 4,
        "forget_a.weight": ((128, 256),),
        "output_proj.weight": ((256, 512),),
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
        from torch.distributed.tensor import DTensor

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
        assert model.bias is not None and isinstance(model.bias.grad, DTensor)
        torch.testing.assert_close(
            model.bias.grad.full_tensor(), (bias_grad * coef).bfloat16()
        )
        optimizers.step()

        coefficients = [[3.4445, -4.7750, 2.0315]] * 8 + [[2.0, -1.5, 0.5]] * 2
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
    importlib.util.find_spec("tvm_ffi") is None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] != 10,
    reason="Blackwell KDA MoE native kernels require tvm_ffi and an SM100/SM103 GPU",
)
def test_ragged_packed_forward_backward_has_finite_gradients() -> None:
    torch.manual_seed(42)
    config = build_model_config(
        "debugmodel", seq_len=257, parallelism=ParallelismConfig()
    )
    with torch.device("meta"):
        model = config.build()
    model.to(torch.bfloat16)
    model.to_empty(device="cuda")
    model.init_states()
    model.train()
    lengths = (1, 3, 5, 17, 31, 63, 257)
    active_tokens = sum(lengths)
    positions = torch.cat(
        [torch.arange(length, device="cuda", dtype=torch.int32) for length in lengths]
    )
    metadata = model._get_attention_metadata(positions, max_num_documents=11)
    assert len(metadata) == 1
    linear_metadata = next(iter(metadata.values()))
    assert isinstance(linear_metadata, LinearAttentionMetadata)
    assert linear_metadata.varlen is not None
    cu_seqlens = linear_metadata.varlen.cu_seq_q
    assert cu_seqlens.tolist() == [
        0,
        1,
        4,
        9,
        26,
        57,
        120,
        377,
        377,
        377,
        377,
        377,
    ]
    tokens = torch.randint(
        config.vocab_size, (active_tokens,), device="cuda", dtype=torch.long
    )

    # Run two backward accumulations into shared_experts.w2.weight to guard
    # running_grad in-place WGRAD accumulation (used by ChunkedLossWrapper).
    logits_a = model(tokens, positions, metadata)
    loss_a = torch.nn.functional.cross_entropy(
        logits_a.float(),
        torch.randint_like(tokens, config.vocab_size),
    )
    loss_a.backward()
    logits_b = model(tokens, positions, metadata)
    loss_b = torch.nn.functional.cross_entropy(
        logits_b.float(),
        torch.randint_like(tokens, config.vocab_size),
    )
    loss_b.backward()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().max() > 0, name
    for layer in model.layers.values():
        histogram = (
            layer.feed_forward.router.quantile_balancer.required_bias_histogram_EB
        )
        assert torch.count_nonzero(histogram) > 0

    # Guard native KDA (unaligned C=1024 ShortConv + WY GQA + GatedRMSNorm),
    # CUTLASS SM100 FFN, and QuantileRouter against PyTorch references on the
    # ragged + inactive-tail packed sequence.
    layer0 = model.layers["0"]
    attn = layer0.attention
    assert isinstance(attn, GroupedKDA)
    assert isinstance(attn.output_norm, NativeGatedRMSNorm)
    moe0 = layer0.feed_forward
    assert isinstance(moe0.shared_experts, NativeDenseFeedForward)
    assert isinstance(moe0.router, NativeQuantileBalancedTopKRouter)

    pad_tokens = 19
    x_nat = (
        (
            torch.randn(
                active_tokens + pad_tokens,
                config.dim,
                device="cuda",
                dtype=torch.bfloat16,
            )
            * 0.5
        )
        .detach()
        .requires_grad_(True)
    )
    x_ref = x_nat.detach().clone().requires_grad_(True)
    dout_TD = torch.randn_like(x_nat) * 0.3

    model.zero_grad(set_to_none=True)
    y_nat = attn(x_nat, attention_metadata=linear_metadata)
    y_nat.backward(dout_TD)
    assert x_nat.grad is not None
    assert attn.A_log.grad is not None
    assert attn.dt_bias.grad is not None
    dx_nat = x_nat.grad.clone()
    dalog_nat = attn.A_log.grad.clone()
    ddtb_nat = attn.dt_bias.grad.clone()

    model.zero_grad(set_to_none=True)
    q_TC = attn.q_proj(x_ref)
    k_TC = attn.k_proj(x_ref)
    v_TC = attn.v_proj(x_ref)
    mixed_TC = torch.cat((q_TC, k_TC, v_TC), dim=-1)
    conv_w_CW = torch.cat(
        (attn.q_conv.weight[:, 0], attn.k_conv.weight[:, 0], attn.v_conv.weight[:, 0]),
        dim=0,
    )
    conv_TC = _reference_short_conv(mixed_TC, conv_w_CW, cu_seqlens)
    qc, kc, vc = conv_TC.split([q_TC.shape[-1], k_TC.shape[-1], v_TC.shape[-1]], dim=-1)
    rg_TGK = attn.forget_b(attn.forget_a(x_ref)).unflatten(-1, (-1, 128))
    rb_TG = attn.beta(x_ref)
    core_ref = _reference_wy_gqa_kda(
        qc.unflatten(-1, (-1, 128)),
        kc.unflatten(-1, (-1, 128)),
        vc.unflatten(-1, (-1, 128)),
        rg_TGK,
        rb_TG,
        attn.A_log,
        attn.dt_bias,
        cu_seqlens,
        lower_bound=-5.0,
    )
    og_THV = attn.output_gate(x_ref).unflatten(-1, (-1, 128))
    norm_ref = GatedRMSNorm.forward(attn.output_norm, core_ref, og_THV)
    y_ref = attn.output_proj(norm_ref.flatten(-2))
    y_ref.backward(dout_TD)

    assert core_ref[active_tokens:].abs().max().item() == 0.0
    torch.testing.assert_close(y_nat, y_ref, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(dx_nat, x_ref.grad, atol=4e-2, rtol=4e-2)
    torch.testing.assert_close(dalog_nat, attn.A_log.grad, atol=6e-2, rtol=3e-2)
    torch.testing.assert_close(ddtb_nat, attn.dt_bias.grad, atol=6e-2, rtol=3e-2)

    # Guard CUTLASS SM100 2-SM shared-expert FFN on aligned token counts (M=512).
    xf_nat = (
        (torch.randn(512, config.dim, device="cuda", dtype=torch.bfloat16) * 0.5)
        .detach()
        .requires_grad_(True)
    )
    xf_ref = xf_nat.detach().clone().requires_grad_(True)
    df_TD = torch.randn_like(xf_nat) * 0.3
    model.zero_grad(set_to_none=True)
    moe0.shared_experts(xf_nat).backward(df_TD)
    assert moe0.shared_experts.w2.weight.grad is not None
    dw2_nat = moe0.shared_experts.w2.weight.grad.clone()
    model.zero_grad(set_to_none=True)
    DenseFeedForward.forward(moe0.shared_experts, xf_ref).backward(df_TD)
    torch.testing.assert_close(xf_nat.grad, xf_ref.grad, atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(
        dw2_nat, moe0.shared_experts.w2.weight.grad, atol=3e-2, rtol=2e-2
    )

    # Guard NativeQuantileBalancedTopKRouter with padding_mask_T=True on padded tail.
    pad_mask_T = (
        torch.arange(active_tokens + pad_tokens, device="cuda") >= active_tokens
    )
    xr_nat = x_nat.detach().clone().requires_grad_(True)
    xr_ref = x_nat.detach().clone().requires_grad_(True)
    dscores_TK = torch.randn(
        active_tokens + pad_tokens,
        moe0.router.top_k,
        device="cuda",
        dtype=torch.float32,
    )
    moe0.router.tokens_per_expert_E.zero_()
    moe0.router.quantile_balancer.required_bias_histogram_EB.zero_()
    model.zero_grad(set_to_none=True)
    scores_nat, ids_nat, map_nat = moe0.router(
        xr_nat, moe0.expert_bias_E, padding_mask_T=pad_mask_T
    )
    scores_nat.backward(dscores_TK)
    assert moe0.router.gate.weight.grad is not None
    tok_nat = moe0.router.tokens_per_expert_E.clone()
    hist_nat = moe0.router.quantile_balancer.required_bias_histogram_EB.clone()
    dgate_nat = moe0.router.gate.weight.grad.clone()

    moe0.router.tokens_per_expert_E.zero_()
    moe0.router.quantile_balancer.required_bias_histogram_EB.zero_()
    model.zero_grad(set_to_none=True)
    scores_ref, ids_ref, map_ref = QuantileBalancedTopKRouter.forward(
        moe0.router, xr_ref, moe0.expert_bias_E, padding_mask_T=pad_mask_T
    )
    scores_ref.backward(dscores_TK)
    assert torch.equal(ids_nat, ids_ref)
    assert torch.equal(map_nat, map_ref)
    assert torch.equal(tok_nat, moe0.router.tokens_per_expert_E)
    assert (
        hist_nat - moe0.router.quantile_balancer.required_bias_histogram_EB
    ).abs().sum().item() <= 4
    torch.testing.assert_close(scores_nat, scores_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(xr_nat.grad, xr_ref.grad, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(
        dgate_nat, moe0.router.gate.weight.grad, atol=1e-3, rtol=1e-3
    )
