# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Local dMuon expert MLPs with MXFP8 FPROP, DGRAD and WGRAD.

R = packed token rows, D = model width, F = expert width, E = experts.
The dense and grouped paths keep dMuon's original BF16 parameters.
"""

from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from torchao.prototype.moe_training.kernels.mxfp8 import (
    mxfp8_quantize_2d_1x32_32x1_cutedsl,
    mxfp8_quantize_cuda_3d,
    triton_mx_block_rearrange_per_group_3d,
)
from torchao.prototype.mx_formats.kernels import (
    triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale,
    triton_to_mxfp8_dim0,
)

from torchtitan.distributed.spmd_types import maybe_set_sparse_mesh
from torchtitan.models.common.activation import SiTUGLU
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.moe.moe import RoutedExperts

from .local_moe import clipped_situ


def _quantize_situ(gate_up_R2F, offsets_E, *, beta, up, grad_RF=None):
    value = clipped_situ(gate_up_R2F, beta=beta, up=up, grad_RF=grad_RF)
    return mxfp8_quantize_2d_1x32_32x1_cutedsl(value.flatten(1), offs=offsets_E)


def _matmul(a, b, scale_a, scale_b, offsets_E, dtype=torch.bfloat16):
    scaling = dict(
        scale_a=scale_a,
        scale_b=scale_b,
        scale_recipe_a=F.ScalingType.BlockWise1x32,
        scale_recipe_b=F.ScalingType.BlockWise1x32,
        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
        swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
    )
    if offsets_E is not None:
        # Blackwell's block-scaled grouped kernel accumulates in FP32 and
        # writes BF16. dMuon may request a wider buffer for gradient reduction.
        return F.scaled_grouped_mm(  # pyrefly: ignore [missing-attribute]
            a, b, offs=offsets_E, output_dtype=torch.bfloat16, **scaling
        ).to(dtype)
    return F.scaled_mm(a, b, output_dtype=dtype, **scaling)


@triton.jit
def _clear_empty_wgrad(dw, ends, N: tl.constexpr, B: tl.constexpr):
    expert = tl.program_id(1)
    start = tl.load(ends + expert - 1, expert > 0, 0)
    if start == tl.load(ends + expert):
        for block in range(tl.program_id(0), tl.cdiv(N, B), tl.num_programs(0)):
            index = block * B + tl.arange(0, B)
            tl.store(dw + expert.to(tl.int64) * N + index, 0, index < N)


def _wgrad(grad_IR, x_DR, grad_scale, x_scale, offsets_E, shape, dtype):
    dw = _matmul(grad_IR, x_DR.t(), grad_scale, x_scale, offsets_E, dtype)
    if offsets_E is not None:
        # Native grouped GEMM leaves zero-contraction results unspecified.
        # An unrouted expert must contribute an exactly zero weight gradient.
        count = dw.shape[-2] * dw.shape[-1]
        _clear_empty_wgrad[(min(16, triton.cdiv(count, 1024)), offsets_E.numel())](
            dw, offsets_E, count, 1024  # pyrefly: ignore [bad-argument-type]
        )
    return dw.reshape(shape)


def _project(input_RI, input_scale, weight, offsets_E):
    if offsets_E is None:
        # Square weight tiles share the quantized matrix between both directions.
        (
            weight_OI,
            forward_scale,
            backward_scale,
        ) = triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale(
            weight.reshape(-1, weight.shape[-1])
        )
        backward_weight = (weight_OI, backward_scale)
    else:
        # TorchAO's grouped training recipe uses independent 1D scales in
        # each direction. Quantize its DGRAD weight when backward needs it.
        weight_EOI = weight.reshape(weight.shape[0], -1, weight.shape[-1])
        weight_OI, scale = triton_to_mxfp8_dim0(weight_EOI, 32, "rceil")
        forward_scale = triton_mx_block_rearrange_per_group_3d(scale)
        backward_weight = (weight_EOI, None)
    output_RO = _matmul(input_RI, weight_OI.mT, input_scale, forward_scale, offsets_E)
    return output_RO, backward_weight


def _dgrad(grad_RO, grad_scale, weight, weight_scale, offsets_E):
    if offsets_E is not None:
        weight, weight_scale = mxfp8_quantize_cuda_3d(weight)
    return _matmul(grad_RO, weight, grad_scale, weight_scale, offsets_E)


class _MXFP8MLP(torch.autograd.Function):
    @staticmethod
    # pyrefly: ignore [bad-override]
    def forward(ctx, x, w13, w2, offsets_E, beta, up):
        if x.dtype != torch.bfloat16 or w13.dtype != x.dtype or w2.dtype != x.dtype:
            raise ValueError(
                "KDA MXFP8 expert projections require BF16 inputs and weights"
            )
        x_RD = x.reshape(-1, x.shape[-1]).contiguous()
        rows = x_RD.shape[0]
        if rows % 128:
            x_RD = F.pad(x_RD, (0, 0, 0, -rows % 128))
        (
            x_row_RD,
            x_row_scale,
            x_col_DR,
            x_col_scale,
        ) = mxfp8_quantize_2d_1x32_32x1_cutedsl(x_RD, offs=offsets_E)
        gate_up_RI, w13_bwd = _project(x_row_RD, x_row_scale, w13, offsets_E)
        del x_row_RD, x_row_scale
        gate_up_R2F = gate_up_RI.unflatten(-1, (2, -1))
        h_row_RF, h_row_scale, h_col_FR, h_col_scale = _quantize_situ(
            gate_up_R2F, offsets_E, beta=beta, up=up
        )
        y_RD, w2_bwd = _project(h_row_RF, h_row_scale, w2, offsets_E)
        ctx.save_for_backward(
            x_col_DR,
            x_col_scale,
            h_col_FR,
            h_col_scale,
            gate_up_R2F,
            *w13_bwd,
            *w2_bwd,
            offsets_E,
        )
        ctx.x_shape, ctx.w13_shape, ctx.w2_shape = x.shape, w13.shape, w2.shape
        ctx.w13_grad_dtype = w13.grad_dtype or w13.dtype
        ctx.w2_grad_dtype = w2.grad_dtype or w2.dtype
        ctx.rows, ctx.beta, ctx.up = rows, beta, up
        return y_RD[:rows].reshape(*x.shape[:-1], y_RD.shape[-1])

    @staticmethod
    @once_differentiable
    # pyrefly: ignore [bad-override]
    def backward(ctx, grad):
        (
            x_col_DR,
            x_col_scale,
            h_col_FR,
            h_col_scale,
            gate_up_R2F,
            w13_bwd,
            w13_scale,
            w2_bwd,
            w2_scale,
            offsets_E,
        ) = ctx.saved_tensors
        grad_RD = grad.reshape(-1, grad.shape[-1]).contiguous()
        if ctx.rows % 128:
            grad_RD = F.pad(grad_RD, (0, 0, 0, -ctx.rows % 128))
        (
            dy_row_RD,
            dy_row_scale,
            dy_col_DR,
            dy_col_scale,
        ) = mxfp8_quantize_2d_1x32_32x1_cutedsl(grad_RD, offs=offsets_E)
        dw2 = None
        if ctx.needs_input_grad[2]:
            dw2 = _wgrad(
                dy_col_DR,
                h_col_FR,
                dy_col_scale,
                h_col_scale,
                offsets_E,
                ctx.w2_shape,
                ctx.w2_grad_dtype,
            )
        del dy_col_DR, dy_col_scale
        dx, dw13 = None, None
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            dh_RF = _dgrad(dy_row_RD, dy_row_scale, w2_bwd, w2_scale, offsets_E)
            del dy_row_RD, dy_row_scale
            dg_row_RI, dg_row_scale, dg_col_IR, dg_col_scale = _quantize_situ(
                gate_up_R2F, offsets_E, beta=ctx.beta, up=ctx.up, grad_RF=dh_RF
            )
            if ctx.needs_input_grad[0]:
                dx = _dgrad(dg_row_RI, dg_row_scale, w13_bwd, w13_scale, offsets_E)
                dx = dx[: ctx.rows].reshape(ctx.x_shape)
            if ctx.needs_input_grad[1]:
                dw13 = _wgrad(
                    dg_col_IR,
                    x_col_DR,
                    dg_col_scale,
                    x_col_scale,
                    offsets_E,
                    ctx.w13_shape,
                    ctx.w13_grad_dtype,
                )
        return dx, dw13, dw2, None, None, None


spmd.register_local_autograd_function(_MXFP8MLP)


class MXFP8SiTUFeedForward(DenseFeedForward):
    """Unsharded shared expert for the KDA throughput recipe."""

    @dataclass(kw_only=True, slots=True)
    class Config(DenseFeedForward.Config):
        def __post_init__(self):
            DenseFeedForward.Config.__post_init__(self)
            if self.w13.bias or self.w2.bias:
                raise ValueError("Fused KDA expert projections require bias=False")
            if self.w2.num_linears != 1 or self.w13.out_features != self.w2.in_features:
                raise ValueError(
                    "The KDA MXFP8 down projection must consume the SiTU width"
                )
            if self.w13.inplace_wgrad_accum or self.w2.inplace_wgrad_accum:
                raise ValueError(
                    "The KDA MXFP8 MLP requires inplace_wgrad_accum=False on w13 "
                    "and w2 because dMuon accumulates their gradients"
                )
            if (
                not isinstance(self.activation_fn, SiTUGLU.Config)
                or self.activation_fn.linear_beta is None
            ):
                raise ValueError("Fused KDA expert projections require clipped SiTU")
            if any(
                width % 128
                for width in (
                    self.w13.in_features,
                    self.w13.out_features,
                    self.w2.out_features,
                )
            ):
                raise ValueError("KDA MXFP8 MLP widths must be divisible by 128")

    def forward(self, x):
        return _MXFP8MLP.apply(
            x,
            self.w13.weight,
            self.w2.weight,
            None,
            self.activation_fn.beta,
            self.activation_fn.linear_beta,
        )


class MXFP8SiTURoutedExperts(RoutedExperts):
    """Locally routed expert MLP with per-expert grouped WGRAD scale slabs."""

    @dataclass(kw_only=True, slots=True)
    class Config(RoutedExperts.Config):
        def __post_init__(self):
            RoutedExperts.Config.__post_init__(self)
            if getattr(self.token_dispatcher, "pad_multiple", None) != 128:
                raise ValueError(
                    "Fused KDA routed projections require 128-aligned expert groups"
                )
            if self.output_postprocess is not None:
                raise ValueError(
                    "Fused KDA expert projections require output_postprocess=None"
                )
            if (
                not isinstance(self.activation_fn, SiTUGLU.Config)
                or self.activation_fn.linear_beta is None
            ):
                raise ValueError("Fused KDA expert projections require clipped SiTU")
            if self.w13.in_features % 128 or self.w13.out_features % 128:
                raise ValueError("KDA MXFP8 MLP widths must be divisible by 128")

    def forward(
        self,
        x_TD,
        topk_scores_TK,
        topk_expert_ids_TK,
        routing_map_TE,
        *,
        padding_mask_T=None
    ):
        routed_RD, counts_E, metadata = self.token_dispatcher.dispatch(
            x_TD, topk_scores_TK, topk_expert_ids_TK, routing_map_TE
        )
        offsets_E = counts_E.cumsum(0, dtype=torch.int32)
        with maybe_set_sparse_mesh():
            y_RD = _MXFP8MLP.apply(
                routed_RD,
                self.w13.weight,
                self.w2.weight,
                offsets_E,
                self.activation_fn.beta,
                self.activation_fn.linear_beta,
            )
        return self.token_dispatcher.combine(y_RD, metadata, x_TD)
