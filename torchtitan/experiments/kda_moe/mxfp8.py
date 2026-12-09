# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Dense CuTeDSL MXFP8 projections and tcgen05+TMEM Warpdrive GQA-KDA.

Shape suffix legend:
  T = packed tokens, M = flattened token rows, D = model dimension,
  K = input features (or head dim in KDA), N = output features,
  H = query heads, G = key/value head groups, V = value head dim.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Literal

import spmd_types as spmd
import torch
import torch.nn.functional as F
import torch_remat as remat
from torch.autograd.function import once_differentiable
from torch.distributed.tensor import DTensor
from torchao.prototype.mx_formats.kernels import (
    mxfp8_quantize_cuda,
    triton_mx_block_rearrange,
    triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale,
)

from torchtitan.components.loss import (
    ChunkedLossWrapper,
    CrossEntropyLoss,
    GradAccumulator,
    IGNORE_INDEX,
)
from torchtitan.components.optim import AdamW
from torchtitan.config import derive, PrecisionConfig
from torchtitan.distributed.batch_invariant import is_in_batch_invariant_mode
from torchtitan.distributed.local_compile import compile as local_compile
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import spmd_mesh_group, spmd_mesh_size
from torchtitan.models.common.activation import SiTUGLU
from torchtitan.models.common.attention.attention import local_head_split
from torchtitan.models.common.attention.kda import KDAKernel
from torchtitan.models.common.attention.linear_attention import LinearAttentionMetadata
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.linear import (
    Linear,
    maybe_gather_tp_input,
    RowParallelLinear,
)
from torchtitan.models.common.linear.inplace_wgrad_accum import (
    running_grad,
    uses_inplace_wgrad_accum,
)
from torchtitan.models.common.moe import MoE, RoutedExperts
from torchtitan.models.common.moe.token_dispatcher import (
    _ep_process_group,
    AllToAllTokenDispatcher,
    LocalTokenDispatcher,
)
from torchtitan.models.qwen3_5.model import Qwen35TransformerBlock

from .kernels import (
    _is_blackwell_cuda,
    _L2_NORM_EPS,
    _reference_wy_gqa_kda,
    GroupedInnerKDA,
    GroupedKDA,
    load_native_kernels,
)

__all__ = [
    "apply_kda_moe_mxfp8",
    "CuTeDSLMXFP8Linear",
    "CuTeDSLMXFP8RowParallelLinear",
    "FusedMXFP8ChunkedLossWrapper",
    "FusedMXFP8SiTUGLUDenseFFN",
    "FusedResidualKDAMoEBlock",
    "JointMXFP8GroupedKDA",
    "KDAGateMode",
    "LMHeadMXFP8Mode",
    "MXFP8RoutedExperts",
    "NativeLocalTokenDispatcher",
    "WarpdriveGQAKDA",
]

LMHeadMXFP8Mode = Literal["full", "asymmetric", "wgrad_only", "bf16"]
KDAGateMode = Literal["safe_gate", "causal_chunk_budget"]

_MXFP8_BLOCK = 32
_CUTEDSL_ALIGN = 128
_SCALING_MODE = "rceil"

try:
    from torchao.prototype.moe_training.kernels.mxfp8 import (
        mxfp8_quantize_2d_1x32_32x1_cutedsl as _cutedsl_quant_2d,
    )
except Exception:
    _cutedsl_quant_2d = None


def _scaled_mm_mxfp8(
    a_q: torch.Tensor,
    b_q: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    return F.scaled_mm(
        a_q,
        b_q,
        scale_a=scale_a,
        scale_recipe_a=F.ScalingType.BlockWise1x32,
        scale_b=scale_b,
        scale_recipe_b=F.ScalingType.BlockWise1x32,
        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
        swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
        bias=bias,
        output_dtype=output_dtype,
    )


def _pad_rows_multiple(x_MK: torch.Tensor, mult: int) -> tuple[torch.Tensor, int]:
    num_rows = x_MK.shape[0]
    padded = ((num_rows + mult - 1) // mult) * mult
    if padded == num_rows:
        return x_MK, num_rows
    return F.pad(x_MK, (0, 0, 0, padded - num_rows)), num_rows


def _quant_act_2d(
    x_MK: torch.Tensor, *, need_col: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, int, bool]:
    """Quantize BF16 [M, K] into rowwise (and optionally colwise) swizzled MXFP8.

    Returns (q_row, s_row, q_col, s_col, orig_rows, col_is_transposed).
    When CuTeDSL is used, q_col has shape [K, M_pad] (already transposed for WGRAD);
    when falling back to mxfp8_quantize_cuda, q_col has shape [M_pad, K].
    """
    M, K = x_MK.shape
    if (
        need_col
        and _cutedsl_quant_2d is not None
        and M % _CUTEDSL_ALIGN == 0
        and K % _CUTEDSL_ALIGN == 0
    ):
        q_row, s_row, q_col, s_col = _cutedsl_quant_2d(x_MK)
        return q_row, s_row, q_col, s_col, M, True

    x_pad, orig_rows = _pad_rows_multiple(x_MK, _MXFP8_BLOCK)
    q_row, q_col, s_row, s_col = mxfp8_quantize_cuda(
        x_pad,
        rowwise=True,
        colwise=need_col,
        scaling_mode=_SCALING_MODE,
    )
    s_row = triton_mx_block_rearrange(s_row)
    if need_col:
        s_col = triton_mx_block_rearrange(s_col)
    return q_row, s_row, q_col, s_col, orig_rows, False


def _wgrad_from_col(
    dy_col: torch.Tensor,
    dy_s_col: torch.Tensor,
    dy_transposed: bool,
    x_col: torch.Tensor,
    x_s_col: torch.Tensor,
    x_transposed: bool,
    *,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    a = dy_col if dy_transposed else dy_col.t()
    b = x_col.t() if x_transposed else x_col
    return _scaled_mm_mxfp8(a, b, dy_s_col, x_s_col, output_dtype=out_dtype)


def _accumulate_wgrad(
    dw_NK: torch.Tensor,
    weight_param: torch.Tensor | None,
    weight_shape: torch.Size,
) -> torch.Tensor:
    if weight_param is None:
        return dw_NK.reshape(weight_shape)
    grad = running_grad(weight_param)
    if grad is None:
        return dw_NK.reshape(weight_shape)
    grad.add_(dw_NK.reshape(weight_shape))
    weight_param.grad = None
    return grad


# ============================================================================
# 1. Tied-Safe CuTeDSL MXFP8 Linear (Dense Projections, Shared FFN, LM Head)
# ============================================================================


def _can_use_mxfp8_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> bool:
    out_features = math.prod(weight.shape[:-1])
    in_features = weight.shape[-1]
    weight_ok = weight.dtype == torch.bfloat16 or (
        weight.dtype == torch.float32 and torch.is_autocast_enabled("cuda")
    )
    bias_ok = (
        bias is None
        or bias.dtype == torch.bfloat16
        or (bias.dtype == torch.float32 and torch.is_autocast_enabled("cuda"))
    )
    return (
        _is_blackwell_cuda(input)
        and not isinstance(input, DTensor)
        and not isinstance(weight, DTensor)
        and input.dtype == torch.bfloat16
        and weight_ok
        and bias_ok
        and in_features % _MXFP8_BLOCK == 0
        and out_features % _MXFP8_BLOCK == 0
        and input.numel() > 0
    )


@spmd.register_local_autograd_function
class _CuTeDSLMXFP8LinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias_N: torch.Tensor | None,
        asymmetric_bwd_only: bool,
        wgrad_only: bool,
        inplace_wgrad_accum: bool,
    ) -> torch.Tensor:
        input_shape = x.shape
        K = weight.shape[-1]
        N = math.prod(weight.shape[:-1])
        x_MK = x.reshape(-1, K).contiguous()
        w_NK = weight.reshape(N, K)
        if w_NK.dtype != torch.bfloat16:
            w_NK = w_NK.to(torch.bfloat16)
        w_NK = w_NK.contiguous()
        bias_bf16 = (
            bias_N.to(torch.bfloat16)
            if bias_N is not None and bias_N.dtype != torch.bfloat16
            else bias_N
        )
        requires_wgrad = ctx.needs_input_grad[1]

        if asymmetric_bwd_only or wgrad_only:
            out_MN = F.linear(x_MK, w_NK, bias_bf16)
            if requires_wgrad:
                if (
                    _cutedsl_quant_2d is not None
                    and x_MK.shape[0] % _CUTEDSL_ALIGN == 0
                    and K % _CUTEDSL_ALIGN == 0
                ):
                    _, _, x_q_col, x_s_col = _cutedsl_quant_2d(x_MK)
                    x_col_transposed = True
                else:
                    x_pad, _ = _pad_rows_multiple(x_MK, _MXFP8_BLOCK)
                    _, x_q_col, _, x_s_col = mxfp8_quantize_cuda(
                        x_pad, rowwise=False, colwise=True, scaling_mode=_SCALING_MODE
                    )
                    x_s_col = triton_mx_block_rearrange(x_s_col)
                    x_col_transposed = False
            else:
                x_q_col = x_s_col = None
                x_col_transposed = False
            if wgrad_only:
                ctx.save_for_backward(x_q_col, x_s_col, w_NK, None)
            else:
                w_q, _, w_sf_dgrad = triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale(
                    w_NK
                )
                ctx.save_for_backward(x_q_col, x_s_col, w_q, w_sf_dgrad)
            ctx.x_col_transposed = x_col_transposed
            ctx.orig_rows = x_MK.shape[0]
        else:
            x_q_row, x_s_row, x_q_col, x_s_col, orig_rows, x_col_transposed = (
                _quant_act_2d(x_MK, need_col=requires_wgrad)
            )
            w_q, w_sf_fprop, w_sf_dgrad = (
                triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale(w_NK)
            )
            out_MN = _scaled_mm_mxfp8(
                x_q_row,
                w_q.t(),
                x_s_row,
                w_sf_fprop,
                output_dtype=torch.bfloat16,
                bias=bias_bf16,
            )[:orig_rows]
            ctx.save_for_backward(x_q_col, x_s_col, w_q, w_sf_dgrad)
            ctx.x_col_transposed = x_col_transposed
            ctx.orig_rows = orig_rows

        ctx.wgrad_only = wgrad_only
        ctx.input_shape = input_shape
        ctx.weight_shape = weight.shape
        ctx.has_bias = bias_N is not None
        ctx.bias_dtype = bias_N.dtype if bias_N is not None else torch.bfloat16
        ctx.wgrad_dtype = getattr(weight, "grad_dtype", None) or weight.dtype
        ctx.weight_param = weight if inplace_wgrad_accum else None
        return out_MN.reshape(*input_shape[:-1], N)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):  # pyrefly: ignore[bad-override]
        x_q_col, x_s_col, w_saved, w_sf_dgrad = ctx.saved_tensors
        needs_dx, needs_dw, needs_db, _, _, _ = ctx.needs_input_grad
        N = math.prod(ctx.weight_shape[:-1])
        dy_MN = grad_output.reshape(-1, N).contiguous()
        if dy_MN.dtype != torch.bfloat16:
            dy_MN = dy_MN.to(torch.bfloat16)

        db = (
            dy_MN.sum(dim=0, dtype=torch.float32).to(ctx.bias_dtype)
            if (ctx.has_bias and needs_db)
            else None
        )

        if ctx.wgrad_only:
            dx = (
                torch.mm(dy_MN, w_saved).reshape(ctx.input_shape)
                if needs_dx
                else None
            )
            dw = None
            if needs_dw:
                assert x_q_col is not None and x_s_col is not None
                if (
                    _cutedsl_quant_2d is not None
                    and dy_MN.shape[0] % _CUTEDSL_ALIGN == 0
                    and N % _CUTEDSL_ALIGN == 0
                ):
                    _, _, dy_q_col, dy_s_col = _cutedsl_quant_2d(dy_MN)
                    dy_col_transposed = True
                else:
                    dy_pad, _ = _pad_rows_multiple(dy_MN, _MXFP8_BLOCK)
                    _, dy_q_col, _, dy_s_col = mxfp8_quantize_cuda(
                        dy_pad, rowwise=False, colwise=True, scaling_mode=_SCALING_MODE
                    )
                    dy_s_col = triton_mx_block_rearrange(dy_s_col)
                    dy_col_transposed = False
                dw_NK = _wgrad_from_col(
                    dy_q_col,
                    dy_s_col,
                    dy_col_transposed,
                    x_q_col,
                    x_s_col,
                    ctx.x_col_transposed,
                    out_dtype=ctx.wgrad_dtype,
                )
                dw = _accumulate_wgrad(dw_NK, ctx.weight_param, ctx.weight_shape)
            return dx, dw, db, None, None, None

        dy_q_row, dy_s_row, dy_q_col, dy_s_col, orig_rows, dy_col_transposed = (
            _quant_act_2d(dy_MN, need_col=needs_dw)
        )

        dx = None
        if needs_dx:
            dx_MK = _scaled_mm_mxfp8(
                dy_q_row, w_saved, dy_s_row, w_sf_dgrad, output_dtype=torch.bfloat16
            )[:orig_rows]
            dx = dx_MK.reshape(ctx.input_shape)

        dw = None
        if needs_dw:
            assert dy_q_col is not None and dy_s_col is not None
            dw_NK = _wgrad_from_col(
                dy_q_col,
                dy_s_col,
                dy_col_transposed,
                x_q_col,
                x_s_col,
                ctx.x_col_transposed,
                out_dtype=ctx.wgrad_dtype,
            )
            dw = _accumulate_wgrad(dw_NK, ctx.weight_param, ctx.weight_shape)

        return dx, dw, db, None, None, None


class CuTeDSLMXFP8Linear(Linear):
    """BF16-parameter Linear executing CuTeDSL-quantized MXFP8 GEMMs on Blackwell.

    Keeps the parameter as an ordinary BF16/FSDP tensor so weight-tying with
    embeddings, FP32 master weights, dMuon, and CUDA graphs all compose cleanly.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
        asymmetric_bwd_only: bool = False
        wgrad_only: bool = False

        def __post_init__(self) -> None:
            if self.asymmetric_bwd_only and self.wgrad_only:
                raise ValueError(
                    "CuTeDSLMXFP8Linear.Config cannot set both "
                    "asymmetric_bwd_only=True and wgrad_only=True."
                )

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.asymmetric_bwd_only = config.asymmetric_bwd_only
        self.wgrad_only = config.wgrad_only
        self._fused_ce_state: dict[str, Any] | None = None

    def _linear(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        ce_state = self._fused_ce_state
        if ce_state is not None:
            return _run_fused_ce_lm_head_chunk(
                self, input, weight, ce_state
            )
        if _can_use_mxfp8_linear(input, weight, bias):
            return _CuTeDSLMXFP8LinearFunction.apply(
                input,
                weight,
                bias,
                self.asymmetric_bwd_only,
                self.wgrad_only,
                uses_inplace_wgrad_accum(self.inplace_wgrad_accum, weight, self),
            )
        return super()._linear(input, weight, bias)


class CuTeDSLMXFP8RowParallelLinear(RowParallelLinear):
    """RowParallelLinear counterpart using CuTeDSL-quantized MXFP8 GEMMs."""

    @dataclass(kw_only=True, slots=True)
    class Config(RowParallelLinear.Config):
        asymmetric_bwd_only: bool = False

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.asymmetric_bwd_only = config.asymmetric_bwd_only

    def _linear(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        if _can_use_mxfp8_linear(input, weight, bias):
            return _CuTeDSLMXFP8LinearFunction.apply(
                input,
                weight,
                bias,
                self.asymmetric_bwd_only,
                False,
                uses_inplace_wgrad_accum(self.inplace_wgrad_accum, weight, self),
            )
        return super()._linear(input, weight, bias)


# ============================================================================
# 1b. Priority 2: Fused Chunked MXFP8 LM Head + Online CE -> Direct 2D MXFP8 dLogits
# ============================================================================


@spmd.register_local_autograd_function
class _FusedMXFP8LMHeadCEFunction(torch.autograd.Function):
    """Fused LM-head projection + online CE forward and direct 2D-MXFP8 dLogits backward.

    Eliminates BF16/FP32 dLogits HBM materialization and separate dLogits 2D
    quantization while reusing a single per-step quantized LM-head weight across
    all chunks.
    """

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        h_MD: torch.Tensor,
        weight_param: torch.Tensor,
        labels_M: torch.Tensor,
        inv_gvt_1: torch.Tensor,
        w_q_VD: torch.Tensor | None,
        w_sf_fprop: torch.Tensor | None,
        w_sf_dgrad: torch.Tensor | None,
        w_bf16_VD: torch.Tensor | None,
        asymmetric_bwd_only: bool,
        wgrad_only: bool,
        inplace_wgrad_accum: bool,
    ) -> torch.Tensor:
        import tvm_ffi

        h_c = h_MD.contiguous()
        M, D = h_c.shape
        needs_wgrad = ctx.needs_input_grad[1]

        if asymmetric_bwd_only or wgrad_only:
            assert w_bf16_VD is not None
            logits_MV = F.linear(h_c, w_bf16_VD)
            if needs_wgrad:
                _, _, h_q_col, h_s_col, _, h_col_transposed = _quant_act_2d(
                    h_c, need_col=True
                )
            else:
                h_q_col = h_s_col = None
                h_col_transposed = False
        else:
            assert w_q_VD is not None and w_sf_fprop is not None
            h_q_row, h_s_row, h_q_col, h_s_col, _, h_col_transposed = _quant_act_2d(
                h_c, need_col=needs_wgrad
            )
            logits_MV = _scaled_mm_mxfp8(
                h_q_row,
                w_q_VD.t(),
                h_s_row,
                w_sf_fprop,
                output_dtype=torch.bfloat16,
            )

        lse_M = torch.empty((M,), device=h_c.device, dtype=torch.float32)
        loss_M = torch.empty((M,), device=h_c.device, dtype=torch.float32)
        mod = load_native_kernels(h_c.device)
        labels_i64 = (
            labels_M.contiguous()
            if labels_M.dtype == torch.int64
            else labels_M.to(torch.int64).contiguous()
        )
        with tvm_ffi.use_torch_stream():
            mod.kda_online_ce_lse(lse_M, loss_M, logits_MV, labels_i64, IGNORE_INDEX)

        chunk_loss = loss_M.sum() * inv_gvt_1.squeeze(0)
        ctx.save_for_backward(
            logits_MV,
            labels_i64,
            lse_M,
            inv_gvt_1,
            h_q_col,
            h_s_col,
            w_bf16_VD if wgrad_only else w_q_VD,
            None if wgrad_only else w_sf_dgrad,
        )
        ctx.wgrad_only = wgrad_only
        ctx.h_col_transposed = h_col_transposed
        ctx.weight_shape = weight_param.shape
        ctx.wgrad_dtype = getattr(weight_param, "grad_dtype", None) or weight_param.dtype
        ctx.weight_param = weight_param if inplace_wgrad_accum else None
        return chunk_loss

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):  # pyrefly: ignore[bad-override]
        import tvm_ffi

        (
            logits_MV,
            labels_i64,
            lse_M,
            inv_gvt_1,
            h_q_col,
            h_s_col,
            w_saved,
            w_sf_dgrad,
        ) = ctx.saved_tensors
        needs_dh = ctx.needs_input_grad[0]
        needs_dw = ctx.needs_input_grad[1]
        M, V = logits_MV.shape
        dev = logits_MV.device

        eff_inv_gvt = (grad_output.float() * inv_gvt_1).reshape(1).contiguous()
        dq_col = torch.empty((V, M), device=dev, dtype=torch.float8_e4m3fn)
        ds_col = torch.empty((V, M // _MXFP8_BLOCK), device=dev, dtype=torch.float8_e8m0fnu)

        mod = load_native_kernels(dev)
        if ctx.wgrad_only:
            with tvm_ffi.use_torch_stream():
                mod.kda_ce_dlogits_bf16_col_mxfp8(
                    logits_MV,
                    dq_col,
                    ds_col,
                    labels_i64,
                    lse_M,
                    eff_inv_gvt,
                    IGNORE_INDEX,
                )
            dh = torch.mm(logits_MV, w_saved) if needs_dh else None
        else:
            dq_row = torch.empty((M, V), device=dev, dtype=torch.float8_e4m3fn)
            ds_row = torch.empty(
                (M, V // _MXFP8_BLOCK), device=dev, dtype=torch.float8_e8m0fnu
            )
            with tvm_ffi.use_torch_stream():
                mod.kda_ce_dlogits_2d_mxfp8(
                    dq_row,
                    ds_row,
                    dq_col,
                    ds_col,
                    logits_MV,
                    labels_i64,
                    lse_M,
                    eff_inv_gvt,
                    IGNORE_INDEX,
                )
            dh = (
                _scaled_mm_mxfp8(
                    dq_row,
                    w_saved,
                    ds_row,
                    w_sf_dgrad,
                    output_dtype=torch.bfloat16,
                )
                if needs_dh
                else None
            )

        dw = None
        if needs_dw:
            assert h_q_col is not None and h_s_col is not None
            dw_VD = _wgrad_from_col(
                dq_col,
                ds_col,
                True,
                h_q_col,
                h_s_col,
                ctx.h_col_transposed,
                out_dtype=ctx.wgrad_dtype,
            )
            dw = _accumulate_wgrad(dw_VD, ctx.weight_param, ctx.weight_shape)

        return dh, dw, None, None, None, None, None, None, None, None, None


def _run_fused_ce_lm_head_chunk(
    lm_head: CuTeDSLMXFP8Linear,
    h_MD: torch.Tensor,
    weight: torch.Tensor,
    ce_state: dict[str, Any],
) -> torch.Tensor:
    """Execute one chunk inside lm_head._linear while caching weight prep across chunks."""
    if "w_ready" not in ce_state:
        with torch.no_grad():
            w_VD = weight.detach().flatten(0, -2)
            if w_VD.dtype != torch.bfloat16:
                w_VD = w_VD.to(torch.bfloat16)
            w_VD = w_VD.contiguous()
            if lm_head.wgrad_only:
                w_q = w_sf_fprop = w_sf_dgrad = None
            else:
                w_q, w_sf_fprop, w_sf_dgrad = (
                    triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale(w_VD)
                )
        ce_state["w_ready"] = True
        ce_state["w_q"] = w_q
        ce_state["w_sf_fprop"] = w_sf_fprop
        ce_state["w_sf_dgrad"] = w_sf_dgrad
        ce_state["w_bf16"] = (
            w_VD if (lm_head.asymmetric_bwd_only or lm_head.wgrad_only) else None
        )

    return _FusedMXFP8LMHeadCEFunction.apply(
        h_MD,
        weight,
        ce_state["labels"],
        ce_state["inv_gvt"],
        ce_state["w_q"],
        ce_state["w_sf_fprop"],
        ce_state["w_sf_dgrad"],
        ce_state["w_bf16"],
        lm_head.asymmetric_bwd_only,
        lm_head.wgrad_only,
        uses_inplace_wgrad_accum(lm_head.inplace_wgrad_accum, weight, lm_head),
    )


class FusedMXFP8ChunkedLossWrapper(ChunkedLossWrapper):
    """ChunkedLossWrapper fusing MXFP8 LM head + online CE -> direct 2D MXFP8 dLogits.

    Preserves exact FSDP2 lifecycle hooks by calling lm_head(h_chunk) inside
    fsdp_partial_backwards, while caching the quantized LM-head weight once
    across all chunks and eliminating BF16/FP32 dLogits materialization.
    Falls back cleanly to ChunkedLossWrapper for unsupported layouts/parallelisms.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(ChunkedLossWrapper.Config):
        pass

    def _can_use_fused_ce(
        self,
        pred: torch.Tensor | tuple[torch.Tensor, ...],
        labels: torch.Tensor | tuple[torch.Tensor, ...],
        loss_inputs: dict[str, Any],
    ) -> bool:
        lm_head = self.lm_head
        if (
            not isinstance(pred, torch.Tensor)
            or not isinstance(labels, torch.Tensor)
            or bool(loss_inputs)
            or not isinstance(lm_head, CuTeDSLMXFP8Linear)
            or lm_head.bias is not None
            or lm_head.num_linears != 1
            or not isinstance(self.loss_fn, CrossEntropyLoss)
            or spmd_mesh_size("tp") > 1
            or not _is_blackwell_cuda(pred)
            or pred.dtype != torch.bfloat16
            or pred.ndim != 2
            or isinstance(pred, DTensor)
            or pred.numel() == 0
        ):
            return False
        seq_len, D = pred.shape
        V = lm_head.out_features
        if seq_len % self.num_chunks != 0:
            return False
        chunk_len = seq_len // self.num_chunks
        return (
            chunk_len % _CUTEDSL_ALIGN == 0
            and V % _CUTEDSL_ALIGN == 0
            and D % _CUTEDSL_ALIGN == 0
        )

    def __call__(
        self,
        pred: torch.Tensor | tuple[torch.Tensor, ...],
        labels: torch.Tensor | tuple[torch.Tensor, ...],
        global_loss_token_counts: torch.Tensor | None = None,
        **loss_inputs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if not self._can_use_fused_ce(pred, labels, loss_inputs):
            return super().__call__(
                pred, labels, global_loss_token_counts, **loss_inputs
            )

        from torchtitan.distributed.fsdp_lifecycle import fsdp_partial_backwards

        assert isinstance(pred, torch.Tensor) and isinstance(labels, torch.Tensor)
        lm_head = self.lm_head
        assert isinstance(lm_head, CuTeDSLMXFP8Linear)
        num_chunks = self.num_chunks
        decoder_requires_grad = pred.requires_grad
        run_backward = decoder_requires_grad or (
            torch.is_grad_enabled()
            and any(p.requires_grad for p in lm_head.parameters())
        )

        chunk_len = pred.shape[0] // num_chunks
        with spmd.local():
            h_chunks = tuple(
                c.contiguous().detach().requires_grad_(decoder_requires_grad)
                for c in torch.split(pred, [chunk_len] * num_chunks, dim=0)
            )
            label_chunks = tuple(
                c.contiguous()
                for c in torch.split(labels, [chunk_len] * num_chunks, dim=0)
            )
            grad_accumulator = (
                GradAccumulator(pred, num_chunks=num_chunks, dtype=pred.dtype)
                if decoder_requires_grad
                else None
            )
            if global_loss_token_counts is not None:
                inv_gvt = (
                    1.0 / global_loss_token_counts.to(device=pred.device, dtype=torch.float32)
                ).reshape(1).contiguous()
            else:
                inv_gvt = torch.ones((1,), device=pred.device, dtype=torch.float32)

            total_loss = pred.new_zeros((), dtype=torch.float32)
            if spmd.is_type_checking():
                total_loss = spmd.mutate_type(
                    total_loss,
                    src=spmd.R,
                    dst={"dp": spmd.P, "cp": spmd.P, "tp": spmd.I},
                )

            ce_state: dict[str, Any] = {"inv_gvt": inv_gvt}
            lm_head._fused_ce_state = ce_state
            try:
                with fsdp_partial_backwards(
                    lm_head,
                    run_backward=run_backward,
                    outer_backward_follows=decoder_requires_grad,
                ) as fsdp:
                    for chunk_index in range(num_chunks):
                        if chunk_index == num_chunks - 1:
                            fsdp.before_last_forward()
                        h_chunk = h_chunks[chunk_index]
                        ce_state["labels"] = label_chunks[chunk_index]
                        chunk_loss = lm_head(h_chunk)
                        chunk_loss = fsdp.after_forward((chunk_loss,))[0]
                        total_loss = total_loss + chunk_loss.detach()

                        if run_backward:
                            with spmd.no_typecheck():
                                chunk_loss.backward()
                                if grad_accumulator is not None:
                                    assert h_chunk.grad is not None
                                    grad_accumulator.add(h_chunk.grad)
                                    h_chunk.grad = None
            finally:
                lm_head._fused_ce_state = None
                ce_state.clear()

            if not decoder_requires_grad:
                return total_loss.requires_grad_(run_backward), {}

            assert grad_accumulator is not None
            accumulated_grads = (grad_accumulator.buffer,)

        with spmd.no_typecheck():
            loss = self._gradient_backprop((pred,), accumulated_grads, total_loss)
        return loss, {}


# ============================================================================
# 1c. Priority 5: Fused Shared-FFN SiTU-GLU -> 2D MXFP8 W2
# ============================================================================


@spmd.register_local_autograd_function
class _FusedSiTUGLUW2MXFP8Function(torch.autograd.Function):
    """Fuse SiTUGLU(gate_up) -> direct swizzled 2D MXFP8 -> W2 MXFP8 GEMM.

    Saves only (gate_up, h_q_col, h_s_col, w2_q, w2_sf_dgrad), avoiding both
    BF16 hidden activation materialization/retention and separate 2D quantization.
    """

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        gate_up_T2F: torch.Tensor,
        w2_weight_DF: torch.Tensor,
        beta: float,
        linear_beta: float | None,
        inplace_wgrad_accum: bool,
    ) -> torch.Tensor:
        import tvm_ffi

        lead_shape = gate_up_T2F.shape[:-2]
        F_dim = gate_up_T2F.shape[-1]
        gu_2d = gate_up_T2F.contiguous().view(-1, 2 * F_dim)
        M = gu_2d.shape[0]
        dev = gu_2d.device
        has_lb = linear_beta is not None
        lb_val = float(linear_beta) if has_lb else 1.0

        h_q_row = torch.empty((M, F_dim), device=dev, dtype=torch.float8_e4m3fn)
        h_s_row = torch.empty(
            (M, F_dim // _MXFP8_BLOCK), device=dev, dtype=torch.float8_e8m0fnu
        )
        h_q_col = torch.empty((F_dim, M), device=dev, dtype=torch.float8_e4m3fn)
        h_s_col = torch.empty(
            (F_dim, M // _MXFP8_BLOCK), device=dev, dtype=torch.float8_e8m0fnu
        )

        mod = load_native_kernels(dev)
        with tvm_ffi.use_torch_stream():
            mod.kda_situ_glu_2d_mxfp8_fwd(
                h_q_row,
                h_s_row,
                h_q_col,
                h_s_col,
                gu_2d,
                float(beta),
                lb_val,
                has_lb,
            )

        w2_2d = w2_weight_DF.flatten(0, -2)
        if w2_2d.dtype != torch.bfloat16:
            w2_2d = w2_2d.to(torch.bfloat16)
        w2_2d = w2_2d.contiguous()
        w2_q, w2_sf_fprop, w2_sf_dgrad = (
            triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale(w2_2d)
        )
        out_2d = _scaled_mm_mxfp8(
            h_q_row,
            w2_q.t(),
            h_s_row,
            w2_sf_fprop,
            output_dtype=torch.bfloat16,
        )

        ctx.save_for_backward(gu_2d, h_q_col, h_s_col, w2_q, w2_sf_dgrad)
        ctx.w2_param = w2_weight_DF if inplace_wgrad_accum else None
        ctx.w2_shape = w2_weight_DF.shape
        ctx.wgrad_dtype = getattr(w2_weight_DF, "grad_dtype", None) or w2_weight_DF.dtype
        ctx.lead_shape = lead_shape
        ctx.F_dim = F_dim
        ctx.beta = float(beta)
        ctx.lb_val = lb_val
        ctx.has_lb = 1 if has_lb else 0
        return out_2d.view(*lead_shape, w2_2d.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, dout_TD: torch.Tensor):  # pyrefly: ignore[bad-override]
        import tvm_ffi

        gu_2d, h_q_col, h_s_col, w2_q, w2_sf_dgrad = ctx.saved_tensors
        needs_dgu, needs_dw2, _, _, _ = ctx.needs_input_grad
        D = w2_q.shape[0]
        dy_2d = dout_TD.contiguous().view(-1, D)
        if dy_2d.dtype != torch.bfloat16:
            dy_2d = dy_2d.to(torch.bfloat16)

        dy_qr, dy_sr, dy_qc, dy_sc, orig_rows, dy_tr = _quant_act_2d(
            dy_2d, need_col=needs_dw2
        )

        dgu_out = None
        if needs_dgu:
            dh_2d = _scaled_mm_mxfp8(
                dy_qr, w2_q, dy_sr, w2_sf_dgrad, output_dtype=torch.bfloat16
            )[:orig_rows]
            dgu_2d = torch.empty_like(gu_2d)
            mod = load_native_kernels(gu_2d.device)
            with tvm_ffi.use_torch_stream():
                mod.kda_situ_glu_bwd(
                    dgu_2d, gu_2d, dh_2d, ctx.beta, ctx.lb_val, ctx.has_lb
                )
            dgu_out = dgu_2d.view(*ctx.lead_shape, 2, ctx.F_dim)

        dw2_out = None
        if needs_dw2:
            assert dy_qc is not None and dy_sc is not None
            dw2_2d = _wgrad_from_col(
                dy_qc,
                dy_sc,
                dy_tr,
                h_q_col,
                h_s_col,
                True,
                out_dtype=ctx.wgrad_dtype,
            )
            dw2_out = _accumulate_wgrad(dw2_2d, ctx.w2_param, ctx.w2_shape)

        return dgu_out, dw2_out, None, None, None


class FusedMXFP8SiTUGLUDenseFFN(DenseFeedForward):
    """Shared-expert DenseFeedForward fusing SiTUGLU directly into 2D MXFP8 W2.

    Preserves exact w13/w2 parameter FQNs, remat regions, FSDP2, and dMuon
    compatibility; falls back to super().forward on unsupported shapes/TP.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(DenseFeedForward.Config):
        pass

    def _fused_situ_w2_mxfp8(
        self, gate_up_T2F: torch.Tensor, w2_weight_DF: torch.Tensor
    ) -> torch.Tensor:
        assert isinstance(self.activation_fn, SiTUGLU)
        return _FusedSiTUGLUW2MXFP8Function.apply(
            gate_up_T2F,
            w2_weight_DF,
            self.activation_fn.beta,
            self.activation_fn.linear_beta,
            uses_inplace_wgrad_accum(
                self.w2.inplace_wgrad_accum, w2_weight_DF, self.w2
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w2_weight, w2_bias = self.w2.weight, self.w2.bias
        w2_ok = w2_weight.dtype == torch.bfloat16 or (
            w2_weight.dtype == torch.float32 and torch.is_autocast_enabled("cuda")
        )
        if (
            isinstance(self.w2, (CuTeDSLMXFP8Linear, CuTeDSLMXFP8RowParallelLinear))
            and not self.w2.asymmetric_bwd_only
            and spmd_mesh_group(MeshAxisName.TP) is None
            and isinstance(self.activation_fn, SiTUGLU)
            and w2_bias is None
            and not isinstance(x, DTensor)
            and not isinstance(w2_weight, DTensor)
            and _is_blackwell_cuda(x)
            and x.dtype == torch.bfloat16
            and w2_ok
            and x.numel() > 0
        ):
            M = math.prod(x.shape[:-1])
            F_dim = w2_weight.shape[-1]
            D_dim = math.prod(w2_weight.shape[:-1])
            if (
                M % _CUTEDSL_ALIGN == 0
                and F_dim % _CUTEDSL_ALIGN == 0
                and D_dim % _MXFP8_BLOCK == 0
            ):
                gate_up_T2F = self.w13(x)
                remat.recompute_needs_tensor(gate_up_T2F)
                return remat.region(
                    self._fused_situ_w2_mxfp8,
                    self.w2.remat_region_name("linear"),
                    recompute=self.w2.remat_should_recompute("linear"),
                )(gate_up_T2F, w2_weight)
        return super().forward(x)


# ============================================================================
# 1d. Priority 3A: Token-Centric Vectorized BF16x8 NativeLocalTokenDispatcher
# ============================================================================


@spmd.register_local_autograd_function
class _NativeMoEPermuteFunction(torch.autograd.Function):
    """Token-centric BF16x8 MoE permute forward & FP32-accumulated gather-sum backward."""

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        x_TD: torch.Tensor,
        inv_slot_TK: torch.Tensor,
        out_rows: int,
    ) -> torch.Tensor:
        import tvm_ffi

        x_c = x_TD.contiguous()
        out_RD = torch.empty(
            (out_rows, x_c.shape[1]), device=x_c.device, dtype=x_c.dtype
        )
        mod = load_native_kernels(x_c.device)
        with tvm_ffi.use_torch_stream():
            mod.kda_moe_permute_fwd(out_RD, x_c, inv_slot_TK)
        ctx.save_for_backward(inv_slot_TK)
        ctx.T = x_c.shape[0]
        return out_RD

    @staticmethod
    @once_differentiable
    def backward(ctx, dout_RD: torch.Tensor):  # pyrefly: ignore[bad-override]
        import tvm_ffi

        (inv_slot_TK,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None
        dout_c = dout_RD.contiguous()
        if dout_c.dtype != torch.bfloat16:
            dout_c = dout_c.to(torch.bfloat16)
        dx_TD = torch.empty(
            (ctx.T, dout_c.shape[1]), device=dout_c.device, dtype=torch.bfloat16
        )
        mod = load_native_kernels(dout_c.device)
        with tvm_ffi.use_torch_stream():
            mod.kda_moe_permute_bwd(dx_TD, dout_c, inv_slot_TK)
        return dx_TD, None, None


@spmd.register_local_autograd_function
class _NativeMoECombineFunction(torch.autograd.Function):
    """Token-centric BF16x8 MoE combine forward & single-kernel fused backward."""

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        routed_RD: torch.Tensor,
        scores_TK: torch.Tensor,
        inv_slot_TK: torch.Tensor,
    ) -> torch.Tensor:
        import tvm_ffi

        routed_c = routed_RD.contiguous()
        scores_f32 = scores_TK.to(torch.float32).contiguous()
        T = inv_slot_TK.shape[0]
        D = routed_c.shape[1]
        out_TD = torch.empty((T, D), device=routed_c.device, dtype=routed_c.dtype)
        mod = load_native_kernels(routed_c.device)
        with tvm_ffi.use_torch_stream():
            mod.kda_moe_combine_fwd(out_TD, routed_c, scores_f32, inv_slot_TK)
        ctx.save_for_backward(routed_c, scores_f32, inv_slot_TK)
        ctx.scores_dtype = scores_TK.dtype
        return out_TD

    @staticmethod
    @once_differentiable
    def backward(ctx, dout_TD: torch.Tensor):  # pyrefly: ignore[bad-override]
        import tvm_ffi

        routed_c, scores_f32, inv_slot_TK = ctx.saved_tensors
        needs_drouted, needs_dscores, _ = ctx.needs_input_grad
        if not needs_drouted and not needs_dscores:
            return None, None, None
        dout_c = dout_TD.contiguous()
        if dout_c.dtype != torch.bfloat16:
            dout_c = dout_c.to(torch.bfloat16)
        drouted_RD = torch.empty_like(routed_c)
        dscores_f32 = torch.empty_like(scores_f32)
        mod = load_native_kernels(dout_c.device)
        with tvm_ffi.use_torch_stream():
            mod.kda_moe_combine_bwd(
                drouted_RD,
                dscores_f32,
                dout_c,
                routed_c,
                scores_f32,
                inv_slot_TK,
            )
        return (
            drouted_RD if needs_drouted else None,
            dscores_f32.to(ctx.scores_dtype) if needs_dscores else None,
            None,
        )


class NativeLocalTokenDispatcher(AllToAllTokenDispatcher):
    """Blackwell token-centric BF16x8 MoE token dispatcher (zero precision change).

    Replaces PyTorch gather/scatter permute+combine on EP=1 with vectorized uint4
    CUDA kernels that read x_TD and dout_TD once per token (4x fewer source reads)
    and fuse drouted + dscores in backward. Delegates cleanly to
    AllToAllTokenDispatcher when EP > 1.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(AllToAllTokenDispatcher.Config):
        pass

    def _can_use_native(self, x_2d: torch.Tensor) -> bool:
        return (
            _ep_process_group() is None
            and _is_blackwell_cuda(x_2d)
            and not isinstance(x_2d, DTensor)
            and x_2d.dtype == torch.bfloat16
            and x_2d.ndim == 2
            and x_2d.shape[1] % 8 == 0
            and self.top_k <= 8
            and x_2d.numel() > 0
        )

    def _local_reorder(
        self,
        x_TD: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self._can_use_native(x_TD):
            return super()._local_reorder(x_TD, topk_expert_ids_TK)
        import tvm_ffi

        slot_perm_N = torch.argsort(
            topk_expert_ids_TK.view(-1).to(self._expert_ids_sort_dtype), stable=True
        )
        inv_slot_TK = torch.empty(
            topk_expert_ids_TK.shape, device=x_TD.device, dtype=torch.int32
        )
        dummy_offs = inv_slot_TK.new_empty(1)
        mod = load_native_kernels(x_TD.device)
        with tvm_ffi.use_torch_stream():
            mod.kda_moe_build_inv_slot(
                inv_slot_TK, slot_perm_N, dummy_offs, dummy_offs, False
            )
        routed_input_ND = _NativeMoEPermuteFunction.apply(
            x_TD, inv_slot_TK, int(slot_perm_N.shape[0])
        )
        return routed_input_ND, slot_perm_N, inv_slot_TK

    def _score_and_combine(
        self,
        routed_output_ND: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        inv_slot_indices_TK: torch.Tensor,
    ) -> torch.Tensor:
        if self._can_use_native(routed_output_ND) and inv_slot_indices_TK.dtype == torch.int32:
            return _NativeMoECombineFunction.apply(
                routed_output_ND, topk_scores_TK, inv_slot_indices_TK
            )
        return super()._score_and_combine(
            routed_output_ND, topk_scores_TK, inv_slot_indices_TK
        )


# ============================================================================
# 1e. Priority 3B: Static-Shape 128-Padded Fused MXFP8RoutedExperts
# ============================================================================


@spmd.register_local_autograd_function
class _FusedMXFP8RoutedExpertsFunction(torch.autograd.Function):
    """Static-shape 128-padded fused MXFP8 routed MoE (zero host sync, CUDA-graph safe).

    Fuses permute -> 2D MXFP8, SiTU-GLU fwd -> 2D MXFP8, combine bwd -> 2D MXFP8,
    and SiTU-GLU bwd -> 2D MXFP8 directly around torch._scaled_grouped_mm,
    saving FP8 colwise activations instead of BF16 routed_in / hidden.
    """

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        routing_map_TE: torch.Tensor,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        beta: float,
        linear_beta: float | None,
    ) -> torch.Tensor:
        import tvm_ffi
        from torchao.prototype.moe_training.kernels.mxfp8 import mxfp8_quantize_cuda_3d

        x_c = x_TD.contiguous()
        T, D = x_c.shape
        top_k = topk_expert_ids_TK.shape[1]
        E = w13_weight.shape[0]
        F_dim = w2_weight.shape[-1]
        N = T * top_k
        R_pad = N + E * _CUTEDSL_ALIGN
        dev = x_c.device
        has_lb = linear_beta is not None
        lb_val = float(linear_beta) if has_lb else 1.0

        sort_dtype = (
            torch.uint8 if E <= 256 else (torch.int16 if E <= 2**15 else torch.int64)
        )
        orig_counts = routing_map_TE.sum(dim=0, dtype=torch.int32)
        orig_offs = torch.cumsum(orig_counts, dim=0, dtype=torch.int32)
        pad_counts = ((orig_counts + (_CUTEDSL_ALIGN - 1)) // _CUTEDSL_ALIGN) * _CUTEDSL_ALIGN
        pad_offs = torch.cumsum(pad_counts, dim=0, dtype=torch.int32)
        slot_perm = torch.argsort(
            topk_expert_ids_TK.view(-1).to(sort_dtype), stable=True
        )

        inv_slot_TK = torch.empty((T, top_k), device=dev, dtype=torch.int32)
        src_of_pad_R = torch.full((R_pad,), -1, device=dev, dtype=torch.int32)

        x_qr = torch.empty((R_pad, D), device=dev, dtype=torch.float8_e4m3fn)
        x_sr = torch.empty((R_pad, D // _MXFP8_BLOCK), device=dev, dtype=torch.float8_e8m0fnu)
        x_qc = torch.empty((D, R_pad), device=dev, dtype=torch.float8_e4m3fn)
        x_sc = torch.empty(
            (D, R_pad // _MXFP8_BLOCK + E * 4), device=dev, dtype=torch.float8_e8m0fnu
        )

        mod = load_native_kernels(dev)
        with tvm_ffi.use_torch_stream():
            mod.kda_moe_build_pad128_maps(
                inv_slot_TK, src_of_pad_R, slot_perm, orig_offs, pad_offs
            )
            mod.kda_moe_permute_to_2d_mxfp8(
                x_qr, x_sr, x_qc, x_sc, x_c, src_of_pad_R, pad_offs, top_k
            )

        w13_3d = w13_weight.flatten(1, -2)
        if w13_3d.dtype != torch.bfloat16:
            w13_3d = w13_3d.to(torch.bfloat16)
        w13_3d = w13_3d.contiguous()
        w2_3d = w2_weight.flatten(1, -2)
        if w2_3d.dtype != torch.bfloat16:
            w2_3d = w2_3d.to(torch.bfloat16)
        w2_3d = w2_3d.contiguous()

        w13_qf, w13_sf = mxfp8_quantize_cuda_3d(
            w13_3d.transpose(-2, -1), scaling_mode=_SCALING_MODE, blocked_scale_output=True
        )
        gu_R2F = torch._scaled_grouped_mm(
            x_qr, w13_qf, x_sr, w13_sf, offs=pad_offs, out_dtype=torch.bfloat16
        )

        h_qr = torch.empty((R_pad, F_dim), device=dev, dtype=torch.float8_e4m3fn)
        h_sr = torch.empty(
            (R_pad, F_dim // _MXFP8_BLOCK), device=dev, dtype=torch.float8_e8m0fnu
        )
        h_qc = torch.empty((F_dim, R_pad), device=dev, dtype=torch.float8_e4m3fn)
        h_sc = torch.empty(
            (F_dim, R_pad // _MXFP8_BLOCK + E * 4),
            device=dev,
            dtype=torch.float8_e8m0fnu,
        )
        with tvm_ffi.use_torch_stream():
            mod.kda_situ_glu_2d_mxfp8_fwd_grouped(
                h_qr,
                h_sr,
                h_qc,
                h_sc,
                gu_R2F,
                pad_offs,
                float(beta),
                lb_val,
                has_lb,
            )

        w2_qf, w2_sf = mxfp8_quantize_cuda_3d(
            w2_3d.transpose(-2, -1), scaling_mode=_SCALING_MODE, blocked_scale_output=True
        )
        routed_out_RD = torch._scaled_grouped_mm(
            h_qr, w2_qf, h_sr, w2_sf, offs=pad_offs, out_dtype=torch.bfloat16
        )

        scores_f32 = topk_scores_TK.to(torch.float32).contiguous()
        out_TD = torch.empty((T, D), device=dev, dtype=torch.bfloat16)
        with tvm_ffi.use_torch_stream():
            mod.kda_moe_combine_fwd(out_TD, routed_out_RD, scores_f32, inv_slot_TK)

        ctx.save_for_backward(
            gu_R2F,
            routed_out_RD,
            x_qc,
            x_sc,
            h_qc,
            h_sc,
            w13_3d,
            w2_3d,
            scores_f32,
            src_of_pad_R,
            inv_slot_TK,
            pad_offs,
        )
        ctx.w13_shape = w13_weight.shape
        ctx.w2_shape = w2_weight.shape
        ctx.w13_grad_dtype = getattr(w13_weight, "grad_dtype", None) or w13_weight.dtype
        ctx.w2_grad_dtype = getattr(w2_weight, "grad_dtype", None) or w2_weight.dtype
        ctx.scores_dtype = topk_scores_TK.dtype
        ctx.beta = float(beta)
        ctx.lb_val = lb_val
        ctx.has_lb = has_lb
        return out_TD

    @staticmethod
    @once_differentiable
    def backward(ctx, dout_TD: torch.Tensor):  # pyrefly: ignore[bad-override]
        import tvm_ffi
        from torchao.prototype.moe_training.kernels.mxfp8 import mxfp8_quantize_cuda_3d

        (
            gu_R2F,
            routed_out_RD,
            x_qc,
            x_sc,
            h_qc,
            h_sc,
            w13_3d,
            w2_3d,
            scores_f32,
            src_of_pad_R,
            inv_slot_TK,
            pad_offs,
        ) = ctx.saved_tensors
        needs_dx = ctx.needs_input_grad[0]
        needs_dscores = ctx.needs_input_grad[1]
        needs_dw13 = ctx.needs_input_grad[4]
        needs_dw2 = ctx.needs_input_grad[5]

        dout_c = dout_TD.contiguous()
        if dout_c.dtype != torch.bfloat16:
            dout_c = dout_c.to(torch.bfloat16)
        T, D = dout_c.shape
        R_pad = src_of_pad_R.shape[0]
        E = pad_offs.shape[0]
        F_dim = w2_3d.shape[-1]
        dev = dout_c.device

        dy_qr = torch.empty((R_pad, D), device=dev, dtype=torch.float8_e4m3fn)
        dy_sr = torch.empty((R_pad, D // _MXFP8_BLOCK), device=dev, dtype=torch.float8_e8m0fnu)
        dy_qc = torch.empty((D, R_pad), device=dev, dtype=torch.float8_e4m3fn)
        dy_sc = torch.empty(
            (D, R_pad // _MXFP8_BLOCK + E * 4), device=dev, dtype=torch.float8_e8m0fnu
        )
        dscores_f32 = torch.empty_like(scores_f32)

        mod = load_native_kernels(dev)
        with tvm_ffi.use_torch_stream():
            mod.kda_moe_combine_bwd_to_2d_mxfp8(
                dy_qr,
                dy_sr,
                dy_qc,
                dy_sc,
                dscores_f32,
                dout_c,
                routed_out_RD,
                scores_f32,
                src_of_pad_R,
                inv_slot_TK,
                pad_offs,
                needs_dscores,
            )

        empty_E11 = None
        if needs_dw2 or needs_dw13:
            # torch._scaled_grouped_mm (2D x 2D -> 3D) skips groups with K_e == 0,
            # leaving uninitialized GPU memory in dw[e] for 0-token experts.
            pad_starts = torch.cat((pad_offs.new_zeros((1,)), pad_offs[:-1]))
            empty_E11 = (pad_offs == pad_starts).view(E, 1, 1)

        dw2_out = None
        if needs_dw2:
            dw2_bf16 = torch._scaled_grouped_mm(
                dy_qc, h_qc.t(), dy_sc, h_sc, offs=pad_offs, out_dtype=torch.bfloat16
            )
            assert empty_E11 is not None
            dw2_bf16.masked_fill_(empty_E11, 0.0)
            dw2_out = (
                dw2_bf16.to(ctx.w2_grad_dtype)
                if ctx.w2_grad_dtype != torch.bfloat16
                else dw2_bf16
            ).reshape(ctx.w2_shape)

        dx_out = None
        dw13_out = None
        if needs_dx or needs_dw13:
            w2_qd, w2_sd = mxfp8_quantize_cuda_3d(
                w2_3d, scaling_mode=_SCALING_MODE, blocked_scale_output=True
            )
            dh_RF = torch._scaled_grouped_mm(
                dy_qr, w2_qd, dy_sr, w2_sd, offs=pad_offs, out_dtype=torch.bfloat16
            )

            C_gu = 2 * F_dim
            dg_qr = torch.empty((R_pad, C_gu), device=dev, dtype=torch.float8_e4m3fn)
            dg_sr = torch.empty(
                (R_pad, C_gu // _MXFP8_BLOCK), device=dev, dtype=torch.float8_e8m0fnu
            )
            dg_qc = torch.empty((C_gu, R_pad), device=dev, dtype=torch.float8_e4m3fn)
            dg_sc = torch.empty(
                (C_gu, R_pad // _MXFP8_BLOCK + E * 4),
                device=dev,
                dtype=torch.float8_e8m0fnu,
            )
            with tvm_ffi.use_torch_stream():
                mod.kda_situ_glu_bwd_2d_mxfp8_grouped(
                    dg_qr,
                    dg_sr,
                    dg_qc,
                    dg_sc,
                    gu_R2F,
                    dh_RF,
                    pad_offs,
                    ctx.beta,
                    ctx.lb_val,
                    ctx.has_lb,
                )

            if needs_dw13:
                dw13_bf16 = torch._scaled_grouped_mm(
                    dg_qc, x_qc.t(), dg_sc, x_sc, offs=pad_offs, out_dtype=torch.bfloat16
                )
                assert empty_E11 is not None
                dw13_bf16.masked_fill_(empty_E11, 0.0)
                dw13_out = (
                    dw13_bf16.to(ctx.w13_grad_dtype)
                    if ctx.w13_grad_dtype != torch.bfloat16
                    else dw13_bf16
                ).reshape(ctx.w13_shape)

            if needs_dx:
                w13_qd, w13_sd = mxfp8_quantize_cuda_3d(
                    w13_3d, scaling_mode=_SCALING_MODE, blocked_scale_output=True
                )
                drouted_in_RD = torch._scaled_grouped_mm(
                    dg_qr, w13_qd, dg_sr, w13_sd, offs=pad_offs, out_dtype=torch.bfloat16
                )
                dx_out = torch.empty((T, D), device=dev, dtype=torch.bfloat16)
                with tvm_ffi.use_torch_stream():
                    mod.kda_moe_permute_bwd(dx_out, drouted_in_RD, inv_slot_TK)

        dscores_out = dscores_f32.to(ctx.scores_dtype) if needs_dscores else None
        return dx_out, dscores_out, None, None, dw13_out, dw2_out, None, None


class MXFP8RoutedExperts(RoutedExperts):
    """RoutedExperts executing static-shape 128-padded fused MXFP8 grouped GEMMs.

    Preserves exact w13/w2 parameter FQNs, FSDP2, dMuon, and CUDA-graph
    compatibility; falls back cleanly to BF16 RoutedExperts when EP > 1 or
    dimensions are not 128-aligned.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(RoutedExperts.Config):
        pass

    def forward(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        routing_map_TE: torch.Tensor,
        *,
        padding_mask_T: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w13_w = self.w13.weight
        w2_w = self.w2.weight
        weights_ok = all(
            w.dtype == torch.bfloat16
            or (w.dtype == torch.float32 and torch.is_autocast_enabled("cuda"))
            for w in (w13_w, w2_w)
        )
        if (
            _ep_process_group() is None
            and _is_blackwell_cuda(x_TD)
            and x_TD.dtype == torch.bfloat16
            and x_TD.ndim == 2
            and weights_ok
            and isinstance(self.activation_fn, SiTUGLU)
            and self.output_postprocess is None
            and not isinstance(x_TD, DTensor)
            and not isinstance(w13_w, DTensor)
            and not isinstance(w2_w, DTensor)
            and topk_expert_ids_TK.shape[1] <= 8
            and (x_TD.shape[0] * topk_expert_ids_TK.shape[1]) % _CUTEDSL_ALIGN == 0
            and x_TD.shape[1] % _CUTEDSL_ALIGN == 0
            and self.w2.in_features % _CUTEDSL_ALIGN == 0
            and x_TD.numel() > 0
        ):
            return _FusedMXFP8RoutedExpertsFunction.apply(
                x_TD,
                topk_scores_TK,
                topk_expert_ids_TK,
                routing_map_TE,
                w13_w,
                w2_w,
                self.activation_fn.beta,
                self.activation_fn.linear_beta,
            )
        return super().forward(
            x_TD,
            topk_scores_TK,
            topk_expert_ids_TK,
            routing_map_TE,
            padding_mask_T=padding_mask_T,
        )


# ============================================================================
# 2. Zero-Copy Joint QKV + Shared-Quant OutputGate & Packed ForgetA/Beta KDA
# ============================================================================


@spmd.register_local_autograd_function
class _JointQKVAndOGMXFP8Function(torch.autograd.Function):
    """Quantize x once, emit contiguous packed qkv_TC and contiguous og_TC.

    Eliminates both forward and backward activation CatArrayBatchedCopy while
    sharing a single CuTeDSL 2D input quantization across q, k, v, output_gate.
    """

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        x_TD: torch.Tensor,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        w_v: torch.Tensor,
        w_og: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_c = x_TD.contiguous()
        qkv_splits = (w_q.shape[0], w_k.shape[0], w_v.shape[0])
        needs_wgrad = any(ctx.needs_input_grad[1:5])

        x_q_row, x_s_row, x_q_col, x_s_col, orig_rows, x_col_transposed = _quant_act_2d(
            x_c, need_col=needs_wgrad
        )
        w_qkv = torch.cat((w_q, w_k, w_v), dim=0)
        if w_qkv.dtype != torch.bfloat16:
            w_qkv = w_qkv.to(torch.bfloat16)
        w_qkv = w_qkv.contiguous()
        w_og_bf = w_og.to(torch.bfloat16) if w_og.dtype != torch.bfloat16 else w_og
        w_og_bf = w_og_bf.contiguous()

        wq_qkv, wsf_qkv_f, wsf_qkv_d = (
            triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale(w_qkv)
        )
        wq_og, wsf_og_f, wsf_og_d = (
            triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale(w_og_bf)
        )

        qkv_TC = _scaled_mm_mxfp8(
            x_q_row, wq_qkv.t(), x_s_row, wsf_qkv_f, output_dtype=torch.bfloat16
        )[:orig_rows]
        og_TC = _scaled_mm_mxfp8(
            x_q_row, wq_og.t(), x_s_row, wsf_og_f, output_dtype=torch.bfloat16
        )[:orig_rows]

        ctx.save_for_backward(
            x_q_col, x_s_col, wq_qkv, wsf_qkv_d, wq_og, wsf_og_d
        )
        ctx.x_col_transposed = x_col_transposed
        ctx.qkv_splits = qkv_splits
        ctx.wgrad_dtype = getattr(w_q, "grad_dtype", None) or w_q.dtype
        return qkv_TC, og_TC

    @staticmethod
    @once_differentiable
    def backward(  # pyrefly: ignore[bad-override]
        ctx,
        dqkv_TC: torch.Tensor,
        dog_TC: torch.Tensor,
    ):
        x_q_col, x_s_col, wq_qkv, wsf_qkv_d, wq_og, wsf_og_d = ctx.saved_tensors
        needs_dx = ctx.needs_input_grad[0]
        needs_dw_qkv = any(ctx.needs_input_grad[1:4])
        needs_dw_og = ctx.needs_input_grad[4]

        dqkv_c = dqkv_TC.contiguous()
        if dqkv_c.dtype != torch.bfloat16:
            dqkv_c = dqkv_c.to(torch.bfloat16)
        dog_c = dog_TC.contiguous()
        if dog_c.dtype != torch.bfloat16:
            dog_c = dog_c.to(torch.bfloat16)

        dqkv_qr, dqkv_sr, dqkv_qc, dqkv_sc, orig_rows, dqkv_tr = _quant_act_2d(
            dqkv_c, need_col=needs_dw_qkv
        )
        dog_qr, dog_sr, dog_qc, dog_sc, _, dog_tr = _quant_act_2d(
            dog_c, need_col=needs_dw_og
        )

        dx = None
        if needs_dx:
            dx_qkv = _scaled_mm_mxfp8(
                dqkv_qr, wq_qkv, dqkv_sr, wsf_qkv_d, output_dtype=torch.bfloat16
            )[:orig_rows]
            dx_og = _scaled_mm_mxfp8(
                dog_qr, wq_og, dog_sr, wsf_og_d, output_dtype=torch.bfloat16
            )[:orig_rows]
            dx = dx_qkv + dx_og

        dw_q = dw_k = dw_v = dw_og = None
        if needs_dw_qkv:
            assert dqkv_qc is not None and dqkv_sc is not None
            dw_qkv = _wgrad_from_col(
                dqkv_qc,
                dqkv_sc,
                dqkv_tr,
                x_q_col,
                x_s_col,
                ctx.x_col_transposed,
                out_dtype=ctx.wgrad_dtype,
            )
            dw_q, dw_k, dw_v = dw_qkv.split(ctx.qkv_splits, dim=0)
        if needs_dw_og:
            assert dog_qc is not None and dog_sc is not None
            dw_og = _wgrad_from_col(
                dog_qc,
                dog_sc,
                dog_tr,
                x_q_col,
                x_s_col,
                ctx.x_col_transposed,
                out_dtype=ctx.wgrad_dtype,
            )

        return dx, dw_q, dw_k, dw_v, dw_og


@spmd.register_local_autograd_function
class _PackedForgetABetaFunction(torch.autograd.Function):
    """Fuse BF16 forget_a (D->K) and beta (D->G) into one GEMM sharing x_TD read."""

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        x_TD: torch.Tensor,
        w_fa: torch.Tensor,
        w_beta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_fa = w_fa.shape[0]
        n_beta = w_beta.shape[0]
        w_cat = torch.cat((w_fa, w_beta), dim=0)
        if w_cat.dtype != x_TD.dtype:
            w_cat = w_cat.to(x_TD.dtype)
        y_cat = F.linear(x_TD, w_cat)
        ctx.save_for_backward(x_TD, w_cat)
        ctx.splits = (n_fa, n_beta)
        ctx.wgrad_dtype = getattr(w_fa, "grad_dtype", None) or w_fa.dtype
        fa_TK, beta_TG = y_cat.split((n_fa, n_beta), dim=-1)
        return fa_TK.contiguous(), beta_TG.contiguous()

    @staticmethod
    @once_differentiable
    def backward(  # pyrefly: ignore[bad-override]
        ctx, dfa_TK: torch.Tensor, dbeta_TG: torch.Tensor
    ):
        x_TD, w_cat = ctx.saved_tensors
        dy_cat = torch.cat((dfa_TK, dbeta_TG), dim=-1)
        dx = torch.mm(dy_cat, w_cat) if ctx.needs_input_grad[0] else None
        dw_fa = dw_beta = None
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            if ctx.wgrad_dtype == x_TD.dtype:
                dw_cat = torch.mm(dy_cat.t(), x_TD)
            else:
                dw_cat = torch.mm(dy_cat.t(), x_TD, out_dtype=ctx.wgrad_dtype)
            dw_fa, dw_beta = dw_cat.split(ctx.splits, dim=0)
        return dx, dw_fa, dw_beta


class JointMXFP8GroupedKDA(GroupedKDA):
    """GroupedKDA with zero-copy packed QKV + shared-quant OG and packed forget_a/beta.

    Preserves exact parameter names and shapes for checkpoint and dMuon parity,
    while keeping forget_a, forget_b, and beta projections in BF16.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(GroupedKDA.Config):
        pass

    def forward(
        self,
        x_TD: torch.Tensor,
        attention_metadata: LinearAttentionMetadata | None = None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del positions
        x_TD = maybe_gather_tp_input(self, x_TD)
        if x_TD.ndim != 2:
            raise ValueError(
                f"KDA input must have shape [T, D], got {tuple(x_TD.shape)}."
            )

        weights_ok = all(
            w.dtype == torch.bfloat16
            or (w.dtype == torch.float32 and torch.is_autocast_enabled("cuda"))
            for w in (
                self.q_proj.weight,
                self.k_proj.weight,
                self.v_proj.weight,
                self.output_gate.weight,
            )
        )
        use_joint_mx = (
            _is_blackwell_cuda(x_TD)
            and x_TD.dtype == torch.bfloat16
            and weights_ok
            and isinstance(self.inner_attention, GroupedInnerKDA)
            and not isinstance(x_TD, DTensor)
            and not isinstance(self.q_proj.weight, DTensor)
            and self.q_proj.bias is None
            and self.k_proj.bias is None
            and self.v_proj.bias is None
            and self.output_gate.bias is None
            and x_TD.shape[-1] % _MXFP8_BLOCK == 0
            and self.q_proj.weight.shape[0] % _MXFP8_BLOCK == 0
            and self.k_proj.weight.shape[0] % _MXFP8_BLOCK == 0
            and x_TD.numel() > 0
        )

        # Keep forget_a, forget_b, beta in BF16; pack forget_a + beta to share x_TD read.
        use_packed_fab = (
            use_joint_mx
            and self.forget_a.bias is None
            and self.beta.bias is None
            and not isinstance(self.forget_a.weight, DTensor)
            and not isinstance(self.beta.weight, DTensor)
        )
        if use_packed_fab:
            fa_TK, raw_beta_TG = _PackedForgetABetaFunction.apply(
                x_TD, self.forget_a.weight, self.beta.weight
            )
            raw_gate_TGK = local_head_split(
                self.forget_b(fa_TK), self.head_dim, cp_shard_dim=0
            )
        else:
            raw_gate_TGK = local_head_split(
                self.forget_b(self.forget_a(x_TD)),
                self.head_dim,
                cp_shard_dim=0,
            )
            raw_beta_TG = self.beta(x_TD)

        if use_joint_mx:
            qkv_TC, og_TC = _JointQKVAndOGMXFP8Function.apply(
                x_TD,
                self.q_proj.weight,
                self.k_proj.weight,
                self.v_proj.weight,
                self.output_gate.weight,
            )
            assert isinstance(self.inner_attention, GroupedInnerKDA)
            out_THV = remat.region(
                self.inner_attention.forward_packed_qkv,
                self.remat_region_name("inner_attention"),
                recompute=self.remat_should_recompute("inner_attention"),
            )(
                qkv_TC,
                self.q_proj.weight.shape[0],
                self.k_proj.weight.shape[0],
                self.v_proj.weight.shape[0],
                raw_gate_TGK,
                raw_beta_TG,
                self.q_conv.weight,
                self.k_conv.weight,
                self.v_conv.weight,
                self.A_log,
                self.dt_bias,
                attention_metadata=attention_metadata,
            )
        else:
            q_TC = self.q_proj(x_TD)
            k_TC = self.k_proj(x_TD)
            v_TC = self.v_proj(x_TD)
            og_TC = self.output_gate(x_TD)
            out_THV = remat.region(
                self.inner_attention,
                self.remat_region_name("inner_attention"),
                recompute=self.remat_should_recompute("inner_attention"),
            )(
                q_TC,
                k_TC,
                v_TC,
                raw_gate_TGK,
                raw_beta_TG,
                self.q_conv.weight,
                self.k_conv.weight,
                self.v_conv.weight,
                self.A_log,
                self.dt_bias,
                attention_metadata=attention_metadata,
            )

        output_gate_THV = local_head_split(og_TC, self.head_dim, cp_shard_dim=0)
        remat.recompute_needs_tensor(out_THV, output_gate_THV)
        return self.output_proj(self.output_norm(out_THV, output_gate_THV).flatten(-2))


# ============================================================================
# 3. Unified-BF16 Blackwell tcgen05+TMEM Warpdrive GQA-KDA Recurrence
# ============================================================================

_WARPDRIVE_CHUNK = 16
_GATE_MONITOR_RESET_VAL = -1.0e30


def _reference_causal_chunk_budget_gate(
    raw_gate_TGK: torch.Tensor,
    A_log_G: torch.Tensor,
    dt_bias_GK: torch.Tensor,
    cu_seqlens: torch.Tensor,
    budget: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference for strictly causal 16-token chunk-budget gate.

    Returns (gate_eff_TGK, chunk_sum_max_GK) in FP32.
    """
    T_len, G, K = raw_gate_TGK.shape
    amp = A_log_G.float().exp().view(1, G, 1)
    a_TGK = amp * F.softplus(raw_gate_TGK.float() + dt_bias_GK.float().unsqueeze(0))
    gate_eff = torch.zeros_like(a_TGK)
    smax = torch.full(
        (G, K), _GATE_MONITOR_RESET_VAL, dtype=torch.float32, device=a_TGK.device
    )
    cu_list = cu_seqlens.tolist()
    for d in range(len(cu_list) - 1):
        s0, s1 = cu_list[d], cu_list[d + 1]
        for start in range(s0, s1, _WARPDRIVE_CHUNK):
            stop = min(start + _WARPDRIVE_CHUNK, s1)
            u = torch.cumsum(a_TGK[start:stop], dim=0)
            g_cum = -budget * torch.tanh(u / budget)
            g_prev = torch.cat([g_cum.new_zeros((1, G, K)), g_cum[:-1]], dim=0)
            gate_eff[start:stop] = g_cum - g_prev
            smax = torch.maximum(smax, u[-1].detach())
    return gate_eff, smax


@spmd.register_local_autograd_function
class _WarpdriveGQAKDAFunction(torch.autograd.Function):
    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        q_THK: torch.Tensor,
        k_TGK: torch.Tensor,
        v_TGV: torch.Tensor,
        raw_gate_TGK: torch.Tensor,
        raw_beta_TG: torch.Tensor,
        A_log_G: torch.Tensor,
        dt_bias_GK: torch.Tensor,
        cu_seqlens: torch.Tensor,
        monitor_smax_GK: torch.Tensor,
        monitor_sat_count: torch.Tensor,
        lower_bound: float,
        sat_thresh: float,
        gate_mode_id: int,
    ) -> torch.Tensor:
        import tvm_ffi
        from attn_gym.linear._delta_rule.warpdrive.drivers.kda import kda_forward

        T_len, H_q, K = q_THK.shape
        H_kv = k_TGK.shape[1]
        V = v_TGV.shape[-1]
        group_size = H_q // H_kv
        scale = K**-0.5
        dev = q_THK.device

        q_c = q_THK.contiguous()
        k_c = k_TGK.contiguous()
        v_c = v_TGV.contiguous()
        rg_c = raw_gate_TGK.contiguous()
        rb_c = raw_beta_TG.contiguous()
        A_f32 = A_log_G.float().contiguous()
        dt_f32 = dt_bias_GK.float().contiguous()
        cu_i32 = cu_seqlens.to(torch.int32).contiguous()

        q_hat = torch.empty((T_len, H_q, K), device=dev, dtype=torch.bfloat16)
        q_inv = torch.empty((T_len, H_q), device=dev, dtype=torch.float32)
        k_hat = torch.empty((T_len, H_kv, K), device=dev, dtype=torch.bfloat16)
        k_inv = torch.empty((T_len, H_kv), device=dev, dtype=torch.float32)
        v_h = torch.empty((T_len, H_q, V), device=dev, dtype=torch.bfloat16)
        g_h = torch.empty((T_len, H_q, K), device=dev, dtype=torch.float32)
        b_h = torch.empty((T_len, H_q), device=dev, dtype=torch.float32)
        chunk_offsets = torch.empty_like(cu_i32)

        mod = load_native_kernels(dev)
        with tvm_ffi.use_torch_stream():
            mod.kda_warpdrive_fwd_prep_fused(
                q_hat,
                q_inv,
                k_hat,
                k_inv,
                v_h,
                g_h,
                b_h,
                chunk_offsets,
                monitor_smax_GK,
                monitor_sat_count,
                q_c,
                k_c,
                v_c,
                rg_c,
                rb_c,
                A_f32,
                dt_f32,
                cu_i32,
                float(lower_bound),
                float(sat_thresh),
                int(gate_mode_id),
            )

        out_THV, _ = kda_forward(q_hat, k_hat, v_h, g_h, b_h, cu_i32, scale=scale)
        with tvm_ffi.use_torch_stream():
            mod.kda_warpdrive_zero_tail_bf16(out_THV, cu_i32)

        # Save compact q_hat/k_hat + q_inv/k_inv (no q_c/k_c reload in backward).
        ctx.save_for_backward(
            q_hat,
            q_inv,
            k_hat,
            k_inv,
            v_c,
            rg_c,
            rb_c,
            A_f32,
            dt_f32,
            cu_i32,
            chunk_offsets,
        )
        ctx.group_size = group_size
        ctx.scale = scale
        ctx.lower_bound = float(lower_bound)
        ctx.gate_mode_id = int(gate_mode_id)
        ctx.A_log_dtype = A_log_G.dtype
        ctx.dt_bias_dtype = dt_bias_GK.dtype
        return out_THV

    @staticmethod
    @once_differentiable
    def backward(ctx, dout_THV: torch.Tensor):  # pyrefly: ignore[bad-override]
        import tvm_ffi
        from attn_gym.linear._delta_rule.warpdrive.drivers.kda import kda_backward

        (
            q_hat,
            q_inv,
            k_hat,
            k_inv,
            v_c,
            rg_c,
            rb_c,
            A_f32,
            dt_f32,
            cu_i32,
            chunk_offsets,
        ) = ctx.saved_tensors
        T_len, H_q, K = q_hat.shape
        H_kv = k_hat.shape[1]
        V = v_c.shape[-1]
        dev = q_hat.device
        dout_c = dout_THV.contiguous()

        g_h = torch.empty((T_len, H_q, K), device=dev, dtype=torch.float32)
        b_h = torch.empty((T_len, H_q), device=dev, dtype=torch.float32)
        dout_m = torch.empty((T_len, H_q, V), device=dev, dtype=torch.bfloat16)

        mod = load_native_kernels(dev)
        with tvm_ffi.use_torch_stream():
            mod.kda_warpdrive_bwd_gate_prep_fused(
                g_h,
                b_h,
                dout_m,
                rg_c,
                rb_c,
                A_f32,
                dt_f32,
                dout_c,
                cu_i32,
                chunk_offsets,
                ctx.lower_bound,
                ctx.gate_mode_id,
            )

        dq_hat, dk_hat, dv_c, dg_h, db_h, _ = kda_backward(
            q_hat, k_hat, v_c, g_h, b_h, dout_m, cu_i32, scale=ctx.scale
        )

        dq = torch.empty_like(q_hat)
        dk = torch.empty_like(k_hat)
        drg = torch.empty_like(rg_c)
        drb = torch.empty_like(rb_c)
        dA_log = torch.empty((H_kv,), device=dev, dtype=torch.float32)
        ddt_bias = torch.empty((H_kv, K), device=dev, dtype=torch.float32)

        with tvm_ffi.use_torch_stream():
            mod.kda_warpdrive_bwd_post_fused(
                dq,
                dk,
                dv_c,
                drg,
                drb,
                dA_log,
                ddt_bias,
                q_hat,
                q_inv,
                k_hat,
                k_inv,
                rg_c,
                rb_c,
                A_f32,
                dt_f32,
                dq_hat.contiguous(),
                dk_hat.contiguous(),
                dg_h.contiguous(),
                db_h.contiguous(),
                cu_i32,
                chunk_offsets,
                ctx.lower_bound,
                ctx.gate_mode_id,
            )
        return (
            dq,
            dk,
            dv_c,
            drg,
            drb,
            dA_log.to(ctx.A_log_dtype),
            ddt_bias.to(ctx.dt_bias_dtype),
            None,
            None,
            None,
            None,
            None,
            None,
        )


class WarpdriveGQAKDA(KDAKernel):
    """Blackwell tcgen05+TMEM GQA-KDA recurrence via attn_gym warpdrive.

    Uses unified BF16 I/O across all layers with FP32 TMEM state accumulators,
    native fused CUDA prep/post kernels, zero saved chunk checkpoints, and
    zero-overhead persistent gate-saturation monitor buffers for anchored
    post-step QK-Clip style parameter feedback.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(KDAKernel.Config):
        gate_mode: KDAGateMode = "safe_gate"
        gate_sat_thresh: float | None = None

        def __post_init__(self):
            KDAKernel.Config.__post_init__(self)
            if self.gate_mode not in ("safe_gate", "causal_chunk_budget"):
                raise ValueError(
                    f"Unsupported KDA gate_mode: {self.gate_mode!r}. "
                    "Expected 'safe_gate' or 'causal_chunk_budget'."
                )
            if self.gate_sat_thresh is not None and self.gate_sat_thresh <= 0.0:
                raise ValueError(
                    f"gate_sat_thresh must be positive, got {self.gate_sat_thresh}."
                )

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.lower_bound = config.lower_bound
        self.gate_mode: KDAGateMode = config.gate_mode
        if config.gate_sat_thresh is not None:
            self.gate_sat_thresh = float(config.gate_sat_thresh)
        elif self.gate_mode == "causal_chunk_budget":
            self.gate_sat_thresh = 0.8 * _WARPDRIVE_CHUNK * abs(self.lower_bound)
        else:
            self.gate_sat_thresh = 4.0
        # Lazily materialized non-persistent device buffers (fixed addresses for
        # CUDA graph replay; omitted from state_dict for strict checkpoint parity).
        self._gate_monitor_smax_GK: torch.Tensor | None = None
        self._gate_monitor_sat_count: torch.Tensor | None = None
        self._gate_monitor_active_tokens: int = 0

    def ensure_monitor_buffers(
        self, num_kv_heads: int, head_dim: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self._gate_monitor_smax_GK is None
            or self._gate_monitor_smax_GK.shape != (num_kv_heads, head_dim)
            or self._gate_monitor_smax_GK.device != device
        ):
            self._gate_monitor_smax_GK = torch.full(
                (num_kv_heads, head_dim),
                _GATE_MONITOR_RESET_VAL,
                dtype=torch.float32,
                device=device,
            )
            self._gate_monitor_sat_count = torch.zeros(
                (1,), dtype=torch.int64, device=device
            )
        assert self._gate_monitor_sat_count is not None
        return self._gate_monitor_smax_GK, self._gate_monitor_sat_count

    @torch.no_grad()
    def reset_gate_monitors(self) -> None:
        if self._gate_monitor_smax_GK is not None:
            self._gate_monitor_smax_GK.fill_(_GATE_MONITOR_RESET_VAL)
        if self._gate_monitor_sat_count is not None:
            self._gate_monitor_sat_count.zero_()

    def forward(
        self,
        q_1THK: torch.Tensor,
        k_1THK: torch.Tensor,
        v_1THV: torch.Tensor,
        raw_gate_1THK: torch.Tensor,
        raw_beta_1TH: torch.Tensor,
        A_log_H: torch.Tensor,
        dt_bias_HK: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q_THK = q_1THK.squeeze(0)
        k_TGK = k_1THK.squeeze(0)
        v_TGV = v_1THV.squeeze(0)
        raw_gate_TGK = raw_gate_1THK.squeeze(0)
        raw_beta_TG = raw_beta_1TH.squeeze(0)

        if cu_seqlens is None:
            cu_seqlens = torch.tensor(
                [0, q_THK.shape[0]], dtype=torch.int32, device=q_THK.device
            )
        elif cu_seqlens.dtype != torch.int32:
            cu_seqlens = cu_seqlens.to(torch.int32)

        num_kv_heads, head_dim = k_TGK.shape[1], k_TGK.shape[2]
        self._gate_monitor_active_tokens = int(q_THK.shape[0])
        smax_buf, sat_buf = self.ensure_monitor_buffers(
            num_kv_heads, head_dim, q_THK.device
        )

        if (
            _is_blackwell_cuda(q_THK)
            and q_THK.dtype == torch.bfloat16
            and not torch.are_deterministic_algorithms_enabled()
            and not is_in_batch_invariant_mode()
        ):
            gate_mode_id = 0 if self.gate_mode == "safe_gate" else 1
            out_THV = _WarpdriveGQAKDAFunction.apply(
                q_THK,
                k_TGK,
                v_TGV,
                raw_gate_TGK,
                raw_beta_TG,
                A_log_H,
                dt_bias_HK,
                cu_seqlens,
                smax_buf,
                sat_buf,
                self.lower_bound,
                self.gate_sat_thresh,
                gate_mode_id,
            )
            return out_THV.unsqueeze(0)

        if self.gate_mode == "causal_chunk_budget":
            budget = _WARPDRIVE_CHUNK * abs(self.lower_bound)
            gate_eff, smax_val = _reference_causal_chunk_budget_gate(
                raw_gate_TGK, A_log_H, dt_bias_HK, cu_seqlens, budget
            )
            with torch.no_grad():
                torch.maximum(smax_buf, smax_val, out=smax_buf)
            return _reference_wy_gqa_kda_precomputed_gate(
                q_THK, k_TGK, v_TGV, gate_eff, raw_beta_TG, cu_seqlens
            ).unsqueeze(0)

        with torch.no_grad():
            amp = A_log_H.float().exp().view(1, -1, 1)
            s_val = amp * (raw_gate_TGK.float() + dt_bias_HK.float().unsqueeze(0))
            torch.maximum(smax_buf, s_val.amax(dim=0), out=smax_buf)
            sat_buf.add_((s_val > self.gate_sat_thresh).sum(dtype=torch.int64))

        return _reference_wy_gqa_kda(
            q_THK,
            k_TGK,
            v_TGV,
            raw_gate_TGK,
            raw_beta_TG,
            A_log_H,
            dt_bias_HK,
            cu_seqlens,
            self.lower_bound,
        ).unsqueeze(0)


def _reference_wy_gqa_kda_precomputed_gate(
    q_THK: torch.Tensor,
    k_TGK: torch.Tensor,
    v_TGV: torch.Tensor,
    gate_TGK: torch.Tensor,
    raw_beta_TG: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Exact FP32 sequential token recurrence for arbitrary precomputed log-gate."""
    T_len, H_q, K = q_THK.shape
    H_kv = k_TGK.shape[1]
    V = v_TGV.shape[-1]
    group_size = H_q // H_kv
    scale = K**-0.5

    qf = F.normalize(q_THK.float(), dim=-1, eps=_L2_NORM_EPS) * scale
    kf = F.normalize(k_TGK.float(), dim=-1, eps=_L2_NORM_EPS)
    vf = v_TGV.float()
    beta = torch.sigmoid(raw_beta_TG.float())
    alpha = torch.exp(gate_TGK.float())

    qf_g = qf.view(T_len, H_kv, group_size, K)
    out = torch.zeros(
        (T_len, H_kv, group_size, V), dtype=torch.float32, device=q_THK.device
    )
    cu_list = cu_seqlens.tolist()
    for d in range(len(cu_list) - 1):
        s0, s1 = cu_list[d], cu_list[d + 1]
        if s0 >= s1:
            continue
        state = torch.zeros((H_kv, K, V), dtype=torch.float32, device=q_THK.device)
        for t in range(s0, s1):
            a_t = alpha[t].unsqueeze(-1)
            k_t = kf[t]
            v_t = vf[t]
            b_t = beta[t].view(H_kv, 1, 1)
            s_dec = state * a_t
            ks = torch.einsum("gk,gkv->gv", k_t, s_dec)
            state = s_dec + b_t * torch.einsum("gk,gv->gkv", k_t, v_t - ks)
            out[t] = torch.einsum("grk,gkv->grv", qf_g[t], state)
    return out.reshape(T_len, H_q, V).to(q_THK.dtype)


# ============================================================================
# 3b. Fused Residual-Add + Quack RMSNorm Transformer Block
# ============================================================================


class FusedResidualKDAMoEBlock(Qwen35TransformerBlock):
    """Qwen35TransformerBlock fusing (x_TD + attn_out) with ffn_norm via Quack."""

    @dataclass(kw_only=True, slots=True)
    class Config(Qwen35TransformerBlock.Config):
        pass

    def forward(
        self,
        x_TD: torch.Tensor,
        attention_metadata,
        positions: torch.Tensor | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h_TD = self.attention_norm(x_TD)
        if self.full_attn:
            h_TD = self.attention(h_TD, attention_metadata, positions)
        else:
            h_TD = self.attention(h_TD, attention_metadata)
        remat.recompute_needs_tensor(h_TD)

        ffn_w = self.ffn_norm.weight
        if (
            _is_blackwell_cuda(x_TD)
            and x_TD.dtype == torch.bfloat16
            and h_TD.dtype == torch.bfloat16
            and ffn_w is not None
            and not isinstance(x_TD, DTensor)
            and not isinstance(ffn_w, DTensor)
        ):
            from torch._vendor.quack.rmsnorm import rmsnorm as quack_rmsnorm

            w_bf = ffn_w.to(torch.bfloat16) if ffn_w.dtype != torch.bfloat16 else ffn_w
            h_norm_TD, x_TD = quack_rmsnorm(
                h_TD,
                w_bf,
                residual=x_TD,
                eps=self.ffn_norm.eps,
                prenorm=True,
            )
        else:
            x_TD = x_TD + h_TD
            h_norm_TD = self.ffn_norm(x_TD)

        if isinstance(self.feed_forward, MoE):
            h_ffn_TD = self.feed_forward(
                h_norm_TD,
                padding_mask_T=padding_mask,
                aux_loss_denominator=aux_loss_denominator,
            )
        else:
            h_ffn_TD = self.feed_forward(h_norm_TD)
        return remat.region(
            torch.add, self.remat_region_name("ffn_residual"), recompute=False
        )(x_TD, h_ffn_TD)


# ============================================================================
# 4. Dense MXFP8 + Warpdrive KDA Config Transform (Unified Across All Layers)
# ============================================================================


def apply_kda_moe_mxfp8(
    config,
    *,
    lm_head_mode: LMHeadMXFP8Mode = "wgrad_only",
    use_warpdrive_kda: bool = True,
    fp32_master_weights: bool = True,
    routed_moe_mxfp8: bool = False,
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
      - Routed MoE experts -> MXFP8RoutedExperts when routed_moe_mxfp8=True (optional)
      - LM head -> "wgrad_only" by default (BF16 fwd + BF16 DGRAD + fused online CE
        -> in-place BF16 dLogits & colwise MXFP8 WGRAD, avoiding both 32x32 forward
        weight quant error and E4M3FN dLogits DGRAD underflow bias into final
        norm.weight); "bf16", "asymmetric", and "full" remain selectable
      - KDA recurrence -> WarpdriveGQAKDA (tcgen05+TMEM, optional)
    Keeps BF16/FP32 uniformly for MoE router (StackedHiMidLoLinear), KDA
    forget_a/forget_b/beta, convs, norms, embeddings, and LM head fwd/DGRAD.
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
            output_proj=derive(attn_cfg.output_proj, CuTeDSLMXFP8RowParallelLinear.Config),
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
        if routed_moe_mxfp8:
            experts_cfg = derive(experts_cfg, MXFP8RoutedExperts.Config)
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
