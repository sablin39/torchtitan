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
    recipe.parallelism.fsdp_defer_gradient_reduction = True
    with pytest.raises(ValueError, match="accumulation trainer"):
        recipe.__post_init__()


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


def test_kda_moe_mxfp8_config_transform() -> None:
    """Guard dense MXFP8 config validation and uniform per-layer replacement."""
    from torchtitan.experiments.kda_moe import (
        apply_kda_moe_mxfp8,
        CuTeDSLMXFP8Linear,
        CuTeDSLMXFP8RowParallelLinear,
        FusedMXFP8ChunkedLossWrapper,
        FusedMXFP8SiTUGLUDenseFFN,
        FusedResidualKDAMoEBlock,
        JointMXFP8GroupedKDA,
        MXFP8RoutedExperts,
        NativeLocalTokenDispatcher,
        WarpdriveGQAKDA,
    )
    from torchtitan.experiments.kda_moe.kernels import GroupedInnerKDA
    from torchtitan_recipes.models import kda_moe

    base_cfg = kda_moe.kda_moe_debugmodel()
    mx_cfg = apply_kda_moe_mxfp8(
        base_cfg,
        lm_head_mode="asymmetric",
        use_warpdrive_kda=True,
        fp32_master_weights=True,
    )
    assert mx_cfg.precision.dtype == "float32"
    assert mx_cfg.precision.param_dtype == "bfloat16"
    assert mx_cfg.precision.reduce_dtype == "float32"
    assert isinstance(mx_cfg.model.lm_head, CuTeDSLMXFP8Linear.Config)
    assert mx_cfg.model.lm_head.asymmetric_bwd_only is True
    assert isinstance(mx_cfg.loss, FusedMXFP8ChunkedLossWrapper.Config)
    for layer_cfg in mx_cfg.model.layers:
        assert isinstance(layer_cfg, FusedResidualKDAMoEBlock.Config)
        assert isinstance(layer_cfg.attention, JointMXFP8GroupedKDA.Config)
        assert isinstance(
            layer_cfg.attention.output_proj, CuTeDSLMXFP8RowParallelLinear.Config
        )
        assert isinstance(layer_cfg.attention.inner_attention, GroupedInnerKDA.Config)
        assert isinstance(
            layer_cfg.attention.inner_attention.kernel, WarpdriveGQAKDA.Config
        )
        assert isinstance(layer_cfg.feed_forward, QuantileBalancedMoE.Config)
        assert (
            type(layer_cfg.feed_forward.shared_experts)
            is FusedMXFP8SiTUGLUDenseFFN.Config
        )
        assert isinstance(
            layer_cfg.feed_forward.shared_experts.w13, CuTeDSLMXFP8Linear.Config
        )
        assert isinstance(
            layer_cfg.feed_forward.shared_experts.w2,
            (CuTeDSLMXFP8Linear.Config, CuTeDSLMXFP8RowParallelLinear.Config),
        )
        assert isinstance(
            layer_cfg.feed_forward.routed_experts.token_dispatcher,
            NativeLocalTokenDispatcher.Config,
        )
        assert not isinstance(
            layer_cfg.feed_forward.routed_experts, MXFP8RoutedExperts.Config
        )

    rmoe_cfg = apply_kda_moe_mxfp8(base_cfg, routed_moe_mxfp8=True)
    assert isinstance(rmoe_cfg.model.lm_head, CuTeDSLMXFP8Linear.Config)
    assert rmoe_cfg.model.lm_head.wgrad_only is True
    assert rmoe_cfg.model.lm_head.asymmetric_bwd_only is False
    assert isinstance(rmoe_cfg.loss, FusedMXFP8ChunkedLossWrapper.Config)
    for layer_cfg in rmoe_cfg.model.layers:
        assert isinstance(layer_cfg.feed_forward, QuantileBalancedMoE.Config)
        assert isinstance(
            layer_cfg.feed_forward.routed_experts, MXFP8RoutedExperts.Config
        )

    bf16_head_cfg = apply_kda_moe_mxfp8(base_cfg, lm_head_mode="bf16")
    assert not isinstance(bf16_head_cfg.model.lm_head, CuTeDSLMXFP8Linear.Config)
    assert not isinstance(bf16_head_cfg.loss, FusedMXFP8ChunkedLossWrapper.Config)

    full_head_cfg = apply_kda_moe_mxfp8(base_cfg, lm_head_mode="full")
    assert isinstance(full_head_cfg.model.lm_head, CuTeDSLMXFP8Linear.Config)
    assert full_head_cfg.model.lm_head.asymmetric_bwd_only is False
    assert full_head_cfg.model.lm_head.wgrad_only is False

    wgrad_head_cfg = apply_kda_moe_mxfp8(base_cfg, lm_head_mode="wgrad_only")
    assert isinstance(wgrad_head_cfg.model.lm_head, CuTeDSLMXFP8Linear.Config)
    assert wgrad_head_cfg.model.lm_head.asymmetric_bwd_only is False
    assert wgrad_head_cfg.model.lm_head.wgrad_only is True
    assert isinstance(wgrad_head_cfg.loss, FusedMXFP8ChunkedLossWrapper.Config)

    with pytest.raises(ValueError, match="wgrad_only"):
        CuTeDSLMXFP8Linear.Config(
            in_features=128,
            out_features=128,
            bias=False,
            asymmetric_bwd_only=True,
            wgrad_only=True,
        )

    s_mx_cfg = kda_moe.kda_moe_s_mxfp8()
    assert isinstance(s_mx_cfg.model, KDAMoEModel.Config)
    assert isinstance(s_mx_cfg.model.lm_head, CuTeDSLMXFP8Linear.Config)
    assert s_mx_cfg.model.lm_head.wgrad_only is True
    assert isinstance(s_mx_cfg.loss, FusedMXFP8ChunkedLossWrapper.Config)

    with pytest.raises(ValueError, match="lm_head_mode"):
        apply_kda_moe_mxfp8(base_cfg, lm_head_mode="invalid")  # type: ignore[arg-type]

    dmuon_cfg = kda_moe.kda_moe_debugmodel_dmuon()
    with pytest.raises(ValueError, match="DMuon"):
        apply_kda_moe_mxfp8(dmuon_cfg, fp32_master_weights=True)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="Blackwell (SM100+) CUDA required for CuTeDSL MXFP8 and Warpdrive KDA",
)
def test_kda_moe_mxfp8_and_warpdrive_kda_blackwell_cuda() -> None:
    """Guard dense MXFP8 parity, Warpdrive ragged pad masking, and CUDA graphs."""
    from torchtitan.experiments.kda_moe import (
        apply_kda_moe_mxfp8,
        CuTeDSLMXFP8Linear,
        WarpdriveGQAKDA,
    )
    from torchtitan.experiments.kda_moe.kernels import _reference_wy_gqa_kda
    from torchtitan_recipes.models import kda_moe

    torch.manual_seed(0)
    device = torch.device("cuda")

    def sqnr_db(ref: torch.Tensor | None, test: torch.Tensor | None) -> float:
        assert ref is not None and test is not None
        ref_f = ref.detach().float()
        err = ref_f - test.detach().float()
        return float(
            10.0 * torch.log10((ref_f.pow(2).sum() + 1e-30) / (err.pow(2).sum() + 1e-30))
        )

    # 1. CuTeDSLMXFP8Linear aligned, odd-row fallback, asymmetric, wgrad_only, and inplace accum.
    for rows, asym, wg_only in (
        (256, False, False),
        (256, True, False),
        (256, False, True),
        (197, False, False),
    ):
        mod = (
            CuTeDSLMXFP8Linear.Config(
                in_features=256,
                out_features=512,
                bias=False,
                asymmetric_bwd_only=asym,
                wgrad_only=wg_only,
            )
            .build()
            .to(device=device, dtype=torch.bfloat16)
        )
        x = torch.randn(rows, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(rows, 512, device=device, dtype=torch.bfloat16)
        y = mod(x)
        y.backward(dy)

        x_ref = x.detach().clone().requires_grad_(True)
        w_ref = mod.weight.detach().clone().requires_grad_(True)
        y_ref = torch.nn.functional.linear(x_ref, w_ref)
        y_ref.backward(dy)
        assert sqnr_db(y_ref, y) > (100.0 if (asym or wg_only) else 27.0)
        assert sqnr_db(x_ref.grad, x.grad) > (100.0 if wg_only else 27.0)
        assert sqnr_db(w_ref.grad, mod.weight.grad) > 27.0

    # 2. WarpdriveGQAKDA ragged docs + empty terminal offsets + inactive padding tail.
    T, H, G, K = 307, 8, 4, 128
    cu = torch.tensor([0, 73, 199, 288, 288, 288], device=device, dtype=torch.int32)
    q = torch.randn(1, T, H, K, device=device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, T, G, K, device=device, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, T, G, K, device=device, dtype=torch.bfloat16, requires_grad=True)
    rg = torch.randn(1, T, G, K, device=device, dtype=torch.bfloat16, requires_grad=True)
    rb = torch.randn(1, T, G, device=device, dtype=torch.bfloat16, requires_grad=True)
    A_log = torch.randn(G, device=device, dtype=torch.float32, requires_grad=True)
    dt_bias = torch.randn(G, K, device=device, dtype=torch.float32, requires_grad=True)
    dout = torch.randn(1, T, H, K, device=device, dtype=torch.bfloat16)

    wd = WarpdriveGQAKDA.Config().build()
    out_wd = wd(q, k, v, rg, rb, A_log, dt_bias, cu_seqlens=cu)
    out_wd.backward(dout)
    assert out_wd[0, 288:].abs().max().item() == 0.0
    for tensor in (q, k, v, rg, rb):
        assert tensor.grad is not None and tensor.grad[0, 288:].abs().max().item() == 0.0

    q_r, k_r, v_r, rg_r, rb_r, al_r, dt_r = [
        t.detach().clone().requires_grad_(True)
        for t in (q, k, v, rg, rb, A_log, dt_bias)
    ]
    out_ref = _reference_wy_gqa_kda(
        q_r[0], k_r[0], v_r[0], rg_r[0], rb_r[0], al_r, dt_r, cu, -5.0
    ).unsqueeze(0)
    out_ref.backward(dout)
    assert sqnr_db(out_ref, out_wd) > 40.0
    assert sqnr_db(q_r.grad, q.grad) > 40.0
    assert sqnr_db(rg_r.grad, rg.grad) > 35.0
    assert sqnr_db(al_r.grad, A_log.grad) > 30.0
    assert sqnr_db(dt_r.grad, dt_bias.grad) > 30.0

    # 3. Full MXFP8 debugmodel strict state_dict compatibility + CUDA Graph replay.
    base_cfg = kda_moe.kda_moe_debugmodel()
    mx_cfg = apply_kda_moe_mxfp8(
        base_cfg, lm_head_mode="full", use_warpdrive_kda=True, fp32_master_weights=False
    )
    torch.set_default_dtype(torch.bfloat16)
    try:
        m_base = base_cfg.model.build()
        m_base.init_states(buffer_device=device)
        m_base.to(device=device)
        m_mx = mx_cfg.model.build()
        m_mx.init_states(buffer_device=device)
        m_mx.to(device=device)
    finally:
        torch.set_default_dtype(torch.float32)

    m_mx.load_state_dict(m_base.state_dict(), strict=True)
    tokens = torch.randint(0, 2048, (512,), device=device, dtype=torch.long)
    pos = torch.arange(512, device=device, dtype=torch.long) % 128
    meta = m_mx._get_attention_metadata(pos, max_num_documents=16)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            m_mx.zero_grad(set_to_none=False)
            out = m_mx(tokens, pos, meta)
            loss = out.float().pow(2).mean()
            loss.backward()
            del out, loss
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    m_mx.zero_grad(set_to_none=False)
    with torch.cuda.graph(graph, stream=stream):
        out_g = m_mx(tokens, pos, meta)
        loss_g = out_g.float().pow(2).mean()
        loss_g.backward()
    torch.cuda.synchronize()
    m_mx.zero_grad(set_to_none=False)
    graph.replay()
    torch.cuda.synchronize()
    replay_1 = loss_g.item()
    m_mx.zero_grad(set_to_none=False)
    graph.replay()
    torch.cuda.synchronize()
    assert replay_1 > 0.0 and replay_1 == loss_g.item()

    # 4. FusedMXFP8ChunkedLossWrapper parity (full, asymmetric, wgrad_only) with IGNORE_INDEX.
    from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
    from torchtitan.experiments.kda_moe import FusedMXFP8ChunkedLossWrapper

    for asym, wg_only in ((False, False), (True, False), (False, True)):
        lm_cfg = CuTeDSLMXFP8Linear.Config(
            in_features=256,
            out_features=512,
            bias=False,
            asymmetric_bwd_only=asym,
            wgrad_only=wg_only,
        )
        lm1 = lm_cfg.build().to(device=device, dtype=torch.bfloat16)
        lm2 = lm_cfg.build().to(device=device, dtype=torch.bfloat16)
        lm2.load_state_dict(lm1.state_dict())
        h1 = torch.randn(512, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
        h2 = h1.detach().clone().requires_grad_(True)
        lbl = torch.randint(0, 512, (512,), device=device, dtype=torch.int64)
        lbl[:19] = -100
        gvt = torch.tensor(float(512 - 19), device=device, dtype=torch.float32)

        w_ref = ChunkedLossWrapper.Config(
            num_chunks=4, loss_fn=CrossEntropyLoss.Config(global_vocab_size=512)
        ).build()
        w_ref.set_lm_head(lm1)
        w_fused = FusedMXFP8ChunkedLossWrapper.Config(
            num_chunks=4, loss_fn=CrossEntropyLoss.Config(global_vocab_size=512)
        ).build()
        w_fused.set_lm_head(lm2)
        l_ref, _ = w_ref(h1, lbl, gvt)
        l_ref.backward()
        l_f, _ = w_fused(h2, lbl, gvt)
        l_f.backward()
        assert (l_ref - l_f).abs().item() < 1e-4
        assert sqnr_db(h1.grad, h2.grad) > (60.0 if wg_only else 50.0)
        assert sqnr_db(lm1.weight.grad, lm2.weight.grad) > 50.0

    # 5. MXFP8RoutedExperts (incl. 0-token expert, strict state_dict, and CUDA Graph).
    rmoe_cfg = apply_kda_moe_mxfp8(
        base_cfg,
        lm_head_mode="full",
        use_warpdrive_kda=True,
        fp32_master_weights=False,
        routed_moe_mxfp8=True,
    )
    torch.set_default_dtype(torch.bfloat16)
    try:
        m_rmoe = rmoe_cfg.model.build()
        m_rmoe.init_states(buffer_device=device)
        m_rmoe.to(device=device)
    finally:
        torch.set_default_dtype(torch.float32)

    m_rmoe.load_state_dict(m_base.state_dict(), strict=True)
    # Verify 0-token expert handling directly on layer 0 MXFP8RoutedExperts.
    exp_mx = m_rmoe.layers["0"].feed_forward.routed_experts
    exp_ref = m_base.layers["0"].feed_forward.routed_experts
    T_e, D_e, K_e, E_e = 128, 256, 2, exp_mx.w13.group_size
    x_e1 = torch.randn(T_e, D_e, device=device, dtype=torch.bfloat16, requires_grad=True)
    x_e2 = x_e1.detach().clone().requires_grad_(True)
    sc_e1 = torch.softmax(torch.randn(T_e, K_e, device=device), dim=-1).requires_grad_(True)
    sc_e2 = sc_e1.detach().clone().requires_grad_(True)
    # Route only to experts 1..(E_e-3), leaving expert 0 and the last 2 experts with 0 tokens.
    eids = torch.randint(1, E_e - 2, (T_e, K_e), device=device, dtype=torch.int64)
    rmap = torch.zeros((T_e, E_e), device=device, dtype=torch.bool)
    rmap.scatter_(1, eids, True)
    dy_e = torch.randn(T_e, D_e, device=device, dtype=torch.bfloat16)

    y_e1 = exp_ref(x_e1, sc_e1, eids, rmap)
    y_e1.backward(dy_e)
    # Poison recycled CUDA allocator blocks with NaN so uninitialized 0-token wgrad slices fail.
    _poison_w13 = torch.full(
        (E_e, 2 * exp_mx.w2.in_features, D_e),
        float("nan"),
        device=device,
        dtype=torch.bfloat16,
    )
    _poison_w2 = torch.full(
        (E_e, D_e, exp_mx.w2.in_features),
        float("nan"),
        device=device,
        dtype=torch.bfloat16,
    )
    del _poison_w13, _poison_w2
    y_e2 = exp_mx(x_e2, sc_e2, eids, rmap)
    y_e2.backward(dy_e)
    assert torch.isfinite(exp_mx.w13.weight.grad).all()
    assert torch.isfinite(exp_mx.w2.weight.grad).all()
    for empty_e in (0, E_e - 2, E_e - 1):
        assert exp_mx.w13.weight.grad[empty_e].abs().max().item() == 0.0
        assert exp_mx.w2.weight.grad[empty_e].abs().max().item() == 0.0
    assert sqnr_db(y_e1, y_e2) > 22.0
    assert sqnr_db(x_e1.grad, x_e2.grad) > 22.0
    assert sqnr_db(sc_e1.grad, sc_e2.grad) > 22.0
    assert sqnr_db(exp_ref.w13.weight.grad, exp_mx.w13.weight.grad) > 22.0
    assert sqnr_db(exp_ref.w2.weight.grad, exp_mx.w2.weight.grad) > 22.0
    del y_e1, y_e2, x_e1, x_e2, sc_e1, sc_e2
    m_rmoe.zero_grad(set_to_none=True)

    # CUDA Graph capture & replay on full routed_moe_mxfp8 model.
    stream_r = torch.cuda.Stream()
    stream_r.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream_r):
        for _ in range(2):
            m_rmoe.zero_grad(set_to_none=False)
            out_r = m_rmoe(tokens, pos, meta)
            loss_r = out_r.float().pow(2).mean()
            loss_r.backward()
            del out_r, loss_r
    torch.cuda.current_stream().wait_stream(stream_r)
    graph_r = torch.cuda.CUDAGraph()
    m_rmoe.zero_grad(set_to_none=False)
    with torch.cuda.graph(graph_r, stream=stream_r):
        out_rg = m_rmoe(tokens, pos, meta)
        loss_rg = out_rg.float().pow(2).mean()
        loss_rg.backward()
    torch.cuda.synchronize()
    m_rmoe.zero_grad(set_to_none=False)
    graph_r.replay()
    torch.cuda.synchronize()
    r1 = loss_rg.item()
    m_rmoe.zero_grad(set_to_none=False)
    graph_r.replay()
    torch.cuda.synchronize()
    assert r1 > 0.0 and r1 == loss_rg.item()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="requires Blackwell SM100+ GPU",
)
def test_kda_gate_clip_and_causal_chunk_budget_invariants() -> None:
    """Verify causal_chunk_budget parity and exact anchored QK-Clip propagation."""
    from torchtitan.experiments.kda_moe.mxfp8 import (
        _reference_causal_chunk_budget_gate,
        _reference_wy_gqa_kda_precomputed_gate,
        apply_kda_moe_mxfp8,
        WarpdriveGQAKDA,
    )
    from torchtitan.experiments.kda_moe.stability import (
        apply_kda_gate_clip_step,
        KDAGateClipConfig,
    )
    from torchtitan_recipes.models import kda_moe

    torch.manual_seed(7)
    device = torch.device("cuda")

    def sqnr_db(ref: torch.Tensor | None, test: torch.Tensor | None) -> float:
        assert ref is not None and test is not None
        rf = ref.detach().double()
        err = test.detach().double() - rf
        return float(
            10.0 * torch.log10((rf.pow(2).sum() + 1e-30) / (err.pow(2).sum() + 1e-30))
        )

    # 1. Causal chunk-budget forward/backward parity on ragged docs + empty slots.
    T, H, G, K = 307, 8, 4, 128
    cu = torch.tensor([0, 73, 199, 288, 288, 288], device=device, dtype=torch.int32)
    q = torch.randn(1, T, H, K, device=device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, T, G, K, device=device, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, T, G, K, device=device, dtype=torch.bfloat16, requires_grad=True)
    rg = torch.randn(1, T, G, K, device=device, dtype=torch.bfloat16, requires_grad=True)
    rb = torch.randn(1, T, G, device=device, dtype=torch.bfloat16, requires_grad=True)
    A_log = torch.randn(G, device=device, dtype=torch.float32, requires_grad=True)
    dt_bias = torch.randn(G, K, device=device, dtype=torch.float32, requires_grad=True)
    dout = torch.randn(1, T, H, K, device=device, dtype=torch.bfloat16)

    wd_cb = WarpdriveGQAKDA.Config(gate_mode="causal_chunk_budget").build()
    out_cb = wd_cb(q, k, v, rg, rb, A_log, dt_bias, cu_seqlens=cu)
    out_cb.backward(dout)
    assert out_cb[0, 288:].abs().max().item() == 0.0
    for tensor in (q, k, v, rg, rb):
        assert tensor.grad is not None and tensor.grad[0, 288:].abs().max().item() == 0.0

    qr, kr, vr, rgr, rbr, alr, dtr = [
        t.detach().clone().requires_grad_(True)
        for t in (q, k, v, rg, rb, A_log, dt_bias)
    ]
    g_eff, smax_ref = _reference_causal_chunk_budget_gate(rgr[0], alr, dtr, cu, 80.0)
    out_ref = _reference_wy_gqa_kda_precomputed_gate(
        qr[0], kr[0], vr[0], g_eff, rbr[0], cu
    ).unsqueeze(0)
    out_ref.backward(dout)
    assert sqnr_db(out_ref, out_cb) > 40.0
    assert sqnr_db(qr.grad, q.grad) > 40.0
    assert sqnr_db(rgr.grad, rg.grad) > 35.0
    assert sqnr_db(dtr.grad, dt_bias.grad) > 35.0
    # 4-scalar dA_log sums 36k signed BF16-checkpoint dg terms; verify both SQNR and cosine.
    assert sqnr_db(alr.grad, A_log.grad) > 22.0
    assert (
        torch.nn.functional.cosine_similarity(
            alr.grad.double(), A_log.grad.double(), dim=0
        ).item()
        > 0.995
    )
    assert wd_cb._gate_monitor_smax_GK is not None
    assert (wd_cb._gate_monitor_smax_GK - smax_ref).abs().max().item() < 1e-3

    # 2. Exact algebraic verification of anchored per-channel QK-Clip (safe_gate mode):
    #    hot channel retracts to s_tau, anchor s_0 preserved, cold channel & forget_a untouched.
    base_cfg = kda_moe.kda_moe_debugmodel()
    mx_cfg = apply_kda_moe_mxfp8(
        base_cfg,
        lm_head_mode="bf16",
        use_warpdrive_kda=True,
        fp32_master_weights=False,
        gate_mode="safe_gate",
    )
    torch.set_default_dtype(torch.bfloat16)
    try:
        model = mx_cfg.model.build()
        model.init_states(buffer_device=device)
        model.to(device=device)
    finally:
        torch.set_default_dtype(torch.float32)
    attn = model.layers["0"].attention
    attn.A_log.data = attn.A_log.data.float()
    attn.dt_bias.data = attn.dt_bias.data.float()
    kern = attn.inner_attention.kernel
    assert isinstance(kern, WarpdriveGQAKDA)

    with torch.no_grad():
        # Force channel 0 of head 0 hot (s_max = 12.0 > s_tau = 4.0) while channel 1 is cold.
        attn.A_log.copy_(torch.tensor([0.5, 0.2], device=device, dtype=torch.float32))
        attn.dt_bias.zero_()
        attn.dt_bias[0, 0] = 2.0
        attn.dt_bias[0, 1] = -3.0
        fa_before = attn.forget_a.weight.detach().clone()
        fb_before = attn.forget_b.weight.detach().clone()
        a_before = attn.A_log.detach().clone()
        dt_before = attn.dt_bias.detach().clone()

        # Construct input x_TD so channel (0, 0) reaches s = 12.0 and (0, 1) stays cold.
        x_TD = torch.randn(32, 256, device=device, dtype=torch.bfloat16)
        u_TK = attn.forget_a(x_TD)
        raw_before = attn.forget_b(u_TK).view(32, 2, 128).float()
        amp_before = attn.A_log.float().exp().view(1, 2, 1)
        s_before = amp_before * (raw_before + attn.dt_bias.float().unsqueeze(0))
        # Inject exact known peak s_max = 12.0 on channel (0, 0) via dt_bias offset.
        s_target_peak = 12.0
        delta_b = (s_target_peak - s_before[:, 0, 0].max()) / amp_before[0, 0, 0]
        attn.dt_bias[0, 0] += delta_b
        dt_before = attn.dt_bias.detach().clone()
        s_before = amp_before * (raw_before + attn.dt_bias.float().unsqueeze(0))
        assert abs(s_before[:, 0, 0].max().item() - s_target_peak) < 1e-4

        smax_buf, _ = kern.ensure_monitor_buffers(2, 128, device)
        smax_buf.copy_(s_before.amax(dim=0))
        # Ensure head 0 channel 1 stays cold (< 4.0) and head 1 stays cold.
        smax_buf[0, 1] = -2.0
        smax_buf[1, :] = 0.0

        clip_cfg = KDAGateClipConfig(
            trigger_thresh=4.0, anchor_pivot=-4.0, a_log_split=0.5, min_gamma=0.1
        )
        stats = apply_kda_gate_clip_step(
            [(attn, kern)], clip_cfg, collect_stats=True
        )
        assert stats["clip_frac"].item() > 0.0
        # Shared forget_a must never be modified.
        assert torch.equal(attn.forget_a.weight, fa_before)
        # Cold channel (0, 1) and cold head 1 must be untouched (head 0 had cold channels -> A_log untouched).
        assert torch.equal(attn.A_log, a_before)
        assert torch.equal(attn.forget_b.weight[1], fb_before[1])
        assert torch.equal(attn.dt_bias[0, 1], dt_before[0, 1])

        # Hot channel (0, 0) must retract s_max from 12.0 -> 4.0 (within BF16 weight rounding).
        raw_after = attn.forget_b(u_TK).view(32, 2, 128).float()
        amp_after = attn.A_log.float().exp().view(1, 2, 1)
        s_after = amp_after * (raw_after + attn.dt_bias.float().unsqueeze(0))
        assert abs(s_after[:, 0, 0].max().item() - 4.0) < 0.1
        # Verify anchored preservation: s_after - s0 == gamma * (s_before - s0).
        gamma_expected = (4.0 - (-4.0)) / (12.0 - (-4.0))
        expected_s00 = -4.0 + gamma_expected * (s_before[:, 0, 0] - (-4.0))
        assert (s_after[:, 0, 0] - expected_s00).abs().max().item() < 0.1

    # 3. Provable Jensen upper bound for causal_chunk_budget mode.
    mx_cb_cfg = apply_kda_moe_mxfp8(
        base_cfg,
        lm_head_mode="bf16",
        use_warpdrive_kda=True,
        fp32_master_weights=False,
        gate_mode="causal_chunk_budget",
    )
    torch.set_default_dtype(torch.bfloat16)
    try:
        model_cb = mx_cb_cfg.model.build()
        model_cb.init_states(buffer_device=device)
        model_cb.to(device=device)
    finally:
        torch.set_default_dtype(torch.float32)
    attn_cb = model_cb.layers["0"].attention
    attn_cb.A_log.data = attn_cb.A_log.data.float()
    attn_cb.dt_bias.data = attn_cb.dt_bias.data.float()
    kern_cb = attn_cb.inner_attention.kernel
    assert isinstance(kern_cb, WarpdriveGQAKDA)
    with torch.no_grad():
        attn_cb.A_log.fill_(1.5)  # exp(1.5) = 4.48
        attn_cb.dt_bias.fill_(1.2)
        fa_cb_before = attn_cb.forget_a.weight.detach().clone()
        x_cb = torch.randn(64, 256, device=device, dtype=torch.bfloat16)
        cu_cb = torch.tensor([0, 64], device=device, dtype=torch.int32)
        u_cb = attn_cb.forget_a(x_cb)
        rg_cb = attn_cb.forget_b(u_cb).view(64, 2, 128)
        _, smax_cb_before = _reference_causal_chunk_budget_gate(
            rg_cb, attn_cb.A_log, attn_cb.dt_bias, cu_cb, 80.0
        )
        assert smax_cb_before.max().item() > 64.0
        smax_buf_cb, _ = kern_cb.ensure_monitor_buffers(2, 128, device)
        smax_buf_cb.copy_(smax_cb_before)
        apply_kda_gate_clip_step(
            [(attn_cb, kern_cb)],
            KDAGateClipConfig(
                trigger_thresh=64.0, anchor_pivot=-4.0, a_log_split=0.5, min_gamma=0.1
            ),
            collect_stats=True,
        )
        assert torch.equal(attn_cb.forget_a.weight, fa_cb_before)
        # All channels in both heads were hot -> A_log should decrease cleanly!
        assert (attn_cb.A_log < 1.5).all()
        rg_cb_after = attn_cb.forget_b(u_cb).view(64, 2, 128)
        _, smax_cb_after = _reference_causal_chunk_budget_gate(
            rg_cb_after, attn_cb.A_log, attn_cb.dt_bias, cu_cb, 80.0
        )
        assert smax_cb_after.max().item() <= 64.5
