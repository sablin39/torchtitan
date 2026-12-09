# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Dense CuTeDSL MXFP8 projections and tcgen05+TMEM Warpdrive GQA-KDA."""

from __future__ import annotations

from dataclasses import replace

from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.components.optim import AdamW
from torchtitan.config import derive, PrecisionConfig
from torchtitan.models.common.linear import RowParallelLinear
from torchtitan.models.common.moe.token_dispatcher import (
    AllToAllTokenDispatcher,
    LocalTokenDispatcher,
)

from .ffn_moe import (
    FusedMXFP8SiTUGLUDenseFFN,
    FusedQuantileBalancedMoE,
    FusedResidualKDAMoEBlock,
    NativeLocalTokenDispatcher,
)
from .kda import JointMXFP8GroupedKDA
from .linear import CuTeDSLMXFP8Linear, CuTeDSLMXFP8RowParallelLinear, LMHeadMXFP8Mode
from .lm_head import FusedMXFP8ChunkedLossWrapper
from .warpdrive_kda import (
    GATE_MONITOR_RESET_VAL,
    KDAGateMode,
    WARPDRIVE_CHUNK,
    WarpdriveGQAKDA,
)

__all__ = [
    "apply_kda_moe_mxfp8",
    "CuTeDSLMXFP8Linear",
    "CuTeDSLMXFP8RowParallelLinear",
    "FusedMXFP8ChunkedLossWrapper",
    "FusedMXFP8SiTUGLUDenseFFN",
    "FusedQuantileBalancedMoE",
    "FusedResidualKDAMoEBlock",
    "GATE_MONITOR_RESET_VAL",
    "JointMXFP8GroupedKDA",
    "KDAGateMode",
    "LMHeadMXFP8Mode",
    "NativeLocalTokenDispatcher",
    "WARPDRIVE_CHUNK",
    "WarpdriveGQAKDA",
]

# ============================================================================
# 4. Dense MXFP8 + Warpdrive KDA Config Transform (Unified Across All Layers)
# ============================================================================


def apply_kda_moe_mxfp8(
    config,
    *,
    lm_head_mode: LMHeadMXFP8Mode = "wgrad_only",
    use_warpdrive_kda: bool = True,
    fp32_master_weights: bool = True,
    gate_mode: KDAGateMode = "safe_gate",
    gate_sat_thresh: float | None = None,
):
    """Apply unified CuTeDSL MXFP8 + tcgen05 Warpdrive KDA to a Trainer.Config.

    Converts uniformly across every layer:
      - KDA q/k/v/output_gate -> JointMXFP8GroupedKDA (zero-copy packed QKV + shared quant)
      - KDA output_proj -> CuTeDSLMXFP8RowParallelLinear
      - Shared expert w13 & w2 -> FusedMXFP8SiTUGLUDenseFFN (fused SiTU-GLU -> 2D MXFP8)
      - Residual add + ffn_norm -> FusedResidualKDAMoEBlock (Quack prenorm=True)
      - Routed MoE dispatcher -> NativeLocalTokenDispatcher (token-centric BF16x8)
      - LM head -> "wgrad_only" by default (BF16 fwd + BF16 DGRAD + fused online CE
        -> in-place BF16 dLogits & colwise MXFP8 WGRAD, avoiding both 32x32 forward
        weight quant error and E4M3FN dLogits DGRAD underflow bias into final
        norm.weight); "bf16", "asymmetric", and "full" remain selectable
      - KDA recurrence -> WarpdriveGQAKDA (tcgen05+TMEM, optional)
    Keeps BF16/FP32 uniformly for routed MoE experts, MoE router
    (StackedHiMidLoLinear), KDA forget_a/forget_b/beta, convs, norms,
    embeddings, and LM head fwd/DGRAD.
    """
    if lm_head_mode not in ("full", "asymmetric", "wgrad_only", "bf16"):
        raise ValueError(f"Unsupported lm_head_mode: {lm_head_mode!r}")

    new_layers = []
    for layer_cfg in config.model.layers:
        attn_cfg = layer_cfg.attention
        inner_cfg = attn_cfg.inner_attention
        if use_warpdrive_kda:
            inner_cfg = replace(
                inner_cfg,
                kernel=WarpdriveGQAKDA.Config(
                    lower_bound=inner_cfg.kernel.lower_bound,
                    gate_mode=gate_mode,
                    gate_sat_thresh=gate_sat_thresh,
                ),
            )
        new_attn = derive(
            attn_cfg,
            JointMXFP8GroupedKDA.Config,
            inner_attention=inner_cfg,
            output_proj=derive(
                attn_cfg.output_proj, CuTeDSLMXFP8RowParallelLinear.Config
            ),
        )
        moe_cfg = layer_cfg.feed_forward
        sh_cfg = moe_cfg.shared_experts
        new_w2 = (
            derive(sh_cfg.w2, CuTeDSLMXFP8RowParallelLinear.Config)
            if isinstance(sh_cfg.w2, RowParallelLinear.Config)
            else derive(sh_cfg.w2, CuTeDSLMXFP8Linear.Config)
        )
        new_sh = derive(
            sh_cfg,
            FusedMXFP8SiTUGLUDenseFFN.Config,
            w13=derive(sh_cfg.w13, CuTeDSLMXFP8Linear.Config),
            w2=new_w2,
        )
        experts_cfg = moe_cfg.routed_experts
        if type(experts_cfg.token_dispatcher) in (
            LocalTokenDispatcher.Config,
            AllToAllTokenDispatcher.Config,
        ):
            new_disp = derive(
                experts_cfg.token_dispatcher,
                NativeLocalTokenDispatcher.Config,
            )
            experts_cfg = replace(experts_cfg, token_dispatcher=new_disp)
        if moe_cfg.load_balance_coeff is None:
            new_moe = derive(
                moe_cfg,
                FusedQuantileBalancedMoE.Config,
                shared_experts=new_sh,
                routed_experts=experts_cfg,
            )
        else:
            new_moe = replace(
                moe_cfg,
                shared_experts=new_sh,
                routed_experts=experts_cfg,
            )
        new_layers.append(
            derive(
                layer_cfg,
                FusedResidualKDAMoEBlock.Config,
                attention=new_attn,
                feed_forward=new_moe,
            )
        )

    new_lm_head = config.model.lm_head
    new_loss = config.loss
    if lm_head_mode != "bf16":
        new_lm_head = derive(
            new_lm_head,
            CuTeDSLMXFP8Linear.Config,
            asymmetric_bwd_only=(lm_head_mode == "asymmetric"),
            wgrad_only=(lm_head_mode == "wgrad_only"),
        )
        if type(new_loss) is ChunkedLossWrapper.Config:
            new_loss = derive(new_loss, FusedMXFP8ChunkedLossWrapper.Config)

    new_model = replace(
        config.model,
        layers=new_layers,
        lm_head=new_lm_head,
    )

    new_precision = config.precision
    new_optim = config.optim
    if fp32_master_weights:
        has_adamw = any(
            isinstance(opt_cfg, AdamW.Config)
            for opt_cfg in config.optim.optimizer.optimizers
        )
        if not has_adamw:
            raise ValueError(
                "fp32_master_weights=True requires AdamW; pass "
                "fp32_master_weights=False for DMuon recipes."
            )
        new_precision = PrecisionConfig(
            dtype="float32",
            param_dtype="bfloat16",
            reduce_dtype="float32",
        )
        new_opt_list = [
            replace(opt_cfg, moment_dtype="bfloat16")
            if isinstance(opt_cfg, AdamW.Config)
            else opt_cfg
            for opt_cfg in config.optim.optimizer.optimizers
        ]
        new_optim = replace(
            config.optim,
            optimizer=replace(config.optim.optimizer, optimizers=new_opt_list),
        )

    return replace(
        config,
        model=new_model,
        loss=new_loss,
        precision=new_precision,
        optim=new_optim,
    )
