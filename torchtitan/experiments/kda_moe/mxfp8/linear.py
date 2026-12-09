# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CuTeDSL MXFP8 quantization helpers and tied-safe MXFP8 Linear modules.

Shape suffix legend:
  M = flattened token rows, K = input features, N = output features.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import spmd_types as spmd
import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from torch.distributed.tensor import DTensor
from torchao.prototype.mx_formats.kernels import (
    mxfp8_quantize_cuda,
    triton_mx_block_rearrange,
    triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale,
)

from torchtitan.models.common.linear import Linear, RowParallelLinear
from torchtitan.models.common.linear.inplace_wgrad_accum import (
    running_grad,
    uses_inplace_wgrad_accum,
)

from ..kernels import _is_blackwell_cuda

LMHeadMXFP8Mode = Literal["full", "asymmetric", "wgrad_only", "bf16"]

MXFP8_BLOCK = 32
CUTEDSL_ALIGN = 128
SCALING_MODE = "rceil"

try:
    from torchao.prototype.moe_training.kernels.mxfp8 import (
        mxfp8_quantize_2d_1x32_32x1_cutedsl as _cutedsl_quant_2d,
    )
except Exception:
    _cutedsl_quant_2d = None


def scaled_mm_mxfp8(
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


def pad_rows_multiple(x_MK: torch.Tensor, mult: int) -> tuple[torch.Tensor, int]:
    num_rows = x_MK.shape[0]
    padded = ((num_rows + mult - 1) // mult) * mult
    if padded == num_rows:
        return x_MK, num_rows
    return F.pad(x_MK, (0, 0, 0, padded - num_rows)), num_rows


def quant_act_2d(
    x_MK: torch.Tensor, *, need_col: bool
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, int, bool
]:
    """Quantize BF16 [M, K] into rowwise (and optionally colwise) swizzled MXFP8.

    Returns (q_row, s_row, q_col, s_col, orig_rows, col_is_transposed).
    When CuTeDSL is used, q_col has shape [K, M_pad] (already transposed for WGRAD);
    when falling back to mxfp8_quantize_cuda, q_col has shape [M_pad, K].
    """
    M, K = x_MK.shape
    if (
        need_col
        and _cutedsl_quant_2d is not None
        and M % CUTEDSL_ALIGN == 0
        and K % CUTEDSL_ALIGN == 0
    ):
        q_row, s_row, q_col, s_col = _cutedsl_quant_2d(x_MK)
        return q_row, s_row, q_col, s_col, M, True

    x_pad, orig_rows = pad_rows_multiple(x_MK, MXFP8_BLOCK)
    q_row, q_col, s_row, s_col = mxfp8_quantize_cuda(
        x_pad,
        rowwise=True,
        colwise=need_col,
        scaling_mode=SCALING_MODE,
    )
    s_row = triton_mx_block_rearrange(s_row)
    if need_col:
        s_col = triton_mx_block_rearrange(s_col)
    return q_row, s_row, q_col, s_col, orig_rows, False


def wgrad_from_col(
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
    return scaled_mm_mxfp8(a, b, dy_s_col, x_s_col, output_dtype=out_dtype)


def accumulate_wgrad(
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


def can_use_mxfp8_linear(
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
        and in_features % MXFP8_BLOCK == 0
        and out_features % MXFP8_BLOCK == 0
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
                    and x_MK.shape[0] % CUTEDSL_ALIGN == 0
                    and K % CUTEDSL_ALIGN == 0
                ):
                    _, _, x_q_col, x_s_col = _cutedsl_quant_2d(x_MK)
                    x_col_transposed = True
                else:
                    x_pad, _ = pad_rows_multiple(x_MK, MXFP8_BLOCK)
                    _, x_q_col, _, x_s_col = mxfp8_quantize_cuda(
                        x_pad, rowwise=False, colwise=True, scaling_mode=SCALING_MODE
                    )
                    x_s_col = triton_mx_block_rearrange(x_s_col)
                    x_col_transposed = False
            else:
                x_q_col = x_s_col = None
                x_col_transposed = False
            if wgrad_only:
                ctx.save_for_backward(x_q_col, x_s_col, w_NK, None)
            else:
                (
                    w_q,
                    _,
                    w_sf_dgrad,
                ) = triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale(w_NK)
                ctx.save_for_backward(x_q_col, x_s_col, w_q, w_sf_dgrad)
            ctx.x_col_transposed = x_col_transposed
            ctx.orig_rows = x_MK.shape[0]
        else:
            (
                x_q_row,
                x_s_row,
                x_q_col,
                x_s_col,
                orig_rows,
                x_col_transposed,
            ) = quant_act_2d(x_MK, need_col=requires_wgrad)
            (
                w_q,
                w_sf_fprop,
                w_sf_dgrad,
            ) = triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale(w_NK)
            out_MN = scaled_mm_mxfp8(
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
            dx = torch.mm(dy_MN, w_saved).reshape(ctx.input_shape) if needs_dx else None
            dw = None
            if needs_dw:
                assert x_q_col is not None and x_s_col is not None
                if (
                    _cutedsl_quant_2d is not None
                    and dy_MN.shape[0] % CUTEDSL_ALIGN == 0
                    and N % CUTEDSL_ALIGN == 0
                ):
                    _, _, dy_q_col, dy_s_col = _cutedsl_quant_2d(dy_MN)
                    dy_col_transposed = True
                else:
                    dy_pad, _ = pad_rows_multiple(dy_MN, MXFP8_BLOCK)
                    _, dy_q_col, _, dy_s_col = mxfp8_quantize_cuda(
                        dy_pad, rowwise=False, colwise=True, scaling_mode=SCALING_MODE
                    )
                    dy_s_col = triton_mx_block_rearrange(dy_s_col)
                    dy_col_transposed = False
                dw_NK = wgrad_from_col(
                    dy_q_col,
                    dy_s_col,
                    dy_col_transposed,
                    x_q_col,
                    x_s_col,
                    ctx.x_col_transposed,
                    out_dtype=ctx.wgrad_dtype,
                )
                dw = accumulate_wgrad(dw_NK, ctx.weight_param, ctx.weight_shape)
            return dx, dw, db, None, None, None

        (
            dy_q_row,
            dy_s_row,
            dy_q_col,
            dy_s_col,
            orig_rows,
            dy_col_transposed,
        ) = quant_act_2d(dy_MN, need_col=needs_dw)

        dx = None
        if needs_dx:
            dx_MK = scaled_mm_mxfp8(
                dy_q_row, w_saved, dy_s_row, w_sf_dgrad, output_dtype=torch.bfloat16
            )[:orig_rows]
            dx = dx_MK.reshape(ctx.input_shape)

        dw = None
        if needs_dw:
            assert dy_q_col is not None and dy_s_col is not None
            dw_NK = wgrad_from_col(
                dy_q_col,
                dy_s_col,
                dy_col_transposed,
                x_q_col,
                x_s_col,
                ctx.x_col_transposed,
                out_dtype=ctx.wgrad_dtype,
            )
            dw = accumulate_wgrad(dw_NK, ctx.weight_param, ctx.weight_shape)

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
            return ce_state["run_chunk"](self, input, weight, ce_state)
        if can_use_mxfp8_linear(input, weight, bias):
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
        if can_use_mxfp8_linear(input, weight, bias):
            return _CuTeDSLMXFP8LinearFunction.apply(
                input,
                weight,
                bias,
                self.asymmetric_bwd_only,
                False,
                uses_inplace_wgrad_accum(self.inplace_wgrad_accum, weight, self),
            )
        return super()._linear(input, weight, bias)
