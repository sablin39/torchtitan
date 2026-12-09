# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Zero-copy joint MXFP8 KDA input projections and fused gated-RMSNorm output.

Shape suffix legend:
  T = packed tokens, D = model dimension, C = projection channels,
  H = query heads, G = key/value head groups, K = head dimension.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch.nn.functional as F
import torch_remat as remat
from torch.autograd.function import once_differentiable
from torch.distributed.tensor import DTensor
from torchao.prototype.mx_formats.kernels import (
    triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale,
)

from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import spmd_mesh_group
from torchtitan.models.common.attention.attention import local_head_split
from torchtitan.models.common.attention.linear_attention import LinearAttentionMetadata
from torchtitan.models.common.linear import maybe_gather_tp_input
from torchtitan.models.common.linear.inplace_wgrad_accum import uses_inplace_wgrad_accum

from ..kernels import (
    _is_blackwell_cuda,
    GroupedInnerKDA,
    GroupedKDA,
    load_native_kernels,
)
from .linear import (
    accumulate_wgrad,
    CUTEDSL_ALIGN,
    CuTeDSLMXFP8RowParallelLinear,
    MXFP8_BLOCK,
    quant_act_2d,
    scaled_mm_mxfp8,
    wgrad_from_col,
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

        x_q_row, x_s_row, x_q_col, x_s_col, orig_rows, x_col_transposed = quant_act_2d(
            x_c, need_col=needs_wgrad
        )
        w_qkv = torch.cat((w_q, w_k, w_v), dim=0)
        if w_qkv.dtype != torch.bfloat16:
            w_qkv = w_qkv.to(torch.bfloat16)
        w_qkv = w_qkv.contiguous()
        w_og_bf = w_og.to(torch.bfloat16) if w_og.dtype != torch.bfloat16 else w_og
        w_og_bf = w_og_bf.contiguous()

        (
            wq_qkv,
            wsf_qkv_f,
            wsf_qkv_d,
        ) = triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale(w_qkv)
        (
            wq_og,
            wsf_og_f,
            wsf_og_d,
        ) = triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale(w_og_bf)

        qkv_TC = scaled_mm_mxfp8(
            x_q_row, wq_qkv.t(), x_s_row, wsf_qkv_f, output_dtype=torch.bfloat16
        )[:orig_rows]
        og_TC = scaled_mm_mxfp8(
            x_q_row, wq_og.t(), x_s_row, wsf_og_f, output_dtype=torch.bfloat16
        )[:orig_rows]

        ctx.save_for_backward(x_q_col, x_s_col, wq_qkv, wsf_qkv_d, wq_og, wsf_og_d)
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

        dqkv_qr, dqkv_sr, dqkv_qc, dqkv_sc, orig_rows, dqkv_tr = quant_act_2d(
            dqkv_c, need_col=needs_dw_qkv
        )
        dog_qr, dog_sr, dog_qc, dog_sc, _, dog_tr = quant_act_2d(
            dog_c, need_col=needs_dw_og
        )

        dx = None
        if needs_dx:
            dx_qkv = scaled_mm_mxfp8(
                dqkv_qr, wq_qkv, dqkv_sr, wsf_qkv_d, output_dtype=torch.bfloat16
            )[:orig_rows]
            dx_og = scaled_mm_mxfp8(
                dog_qr, wq_og, dog_sr, wsf_og_d, output_dtype=torch.bfloat16
            )[:orig_rows]
            dx = dx_qkv + dx_og

        dw_q = dw_k = dw_v = dw_og = None
        if needs_dw_qkv:
            assert dqkv_qc is not None and dqkv_sc is not None
            dw_qkv = wgrad_from_col(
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
            dw_og = wgrad_from_col(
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
class _JointKDAInputProjFunction(torch.autograd.Function):
    """Joint MXFP8 (q,k,v,og) + aligned-16 BF16 (forget_a, forget_b, beta) input projections.

    Eliminates:
      - activation CatArrayBatchedCopy in fwd/bwd for q, k, v,
      - Ampere SM80 align2 GEMM fallback from 128+4=132 packed forget_a+beta,
      - strided contiguous copy in fwd and CatArrayBatchedCopy in bwd for forget_a+beta,
      - standalone CUDAFunctor_add for dx_fab via in-place addmm accumulation.
    """

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        x_TD: torch.Tensor,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        w_v: torch.Tensor,
        w_og: torch.Tensor,
        w_fa: torch.Tensor,
        w_fb: torch.Tensor,
        w_beta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_c = x_TD.contiguous()
        qkv_splits = (w_q.shape[0], w_k.shape[0], w_v.shape[0])
        needs_wgrad_mx = any(ctx.needs_input_grad[1:5])

        x_q_row, x_s_row, x_q_col, x_s_col, orig_rows, x_col_transposed = quant_act_2d(
            x_c, need_col=needs_wgrad_mx
        )
        w_qkv = torch.cat((w_q, w_k, w_v), dim=0)
        if w_qkv.dtype != torch.bfloat16:
            w_qkv = w_qkv.to(torch.bfloat16)
        w_qkv = w_qkv.contiguous()
        w_og_bf = w_og.to(torch.bfloat16) if w_og.dtype != torch.bfloat16 else w_og
        w_og_bf = w_og_bf.contiguous()

        (
            wq_qkv,
            wsf_qkv_f,
            wsf_qkv_d,
        ) = triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale(w_qkv)
        (
            wq_og,
            wsf_og_f,
            wsf_og_d,
        ) = triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale(w_og_bf)

        qkv_TC = scaled_mm_mxfp8(
            x_q_row, wq_qkv.t(), x_s_row, wsf_qkv_f, output_dtype=torch.bfloat16
        )[:orig_rows]
        og_TC = scaled_mm_mxfp8(
            x_q_row, wq_og.t(), x_s_row, wsf_og_f, output_dtype=torch.bfloat16
        )[:orig_rows]

        # Pad forget_a (K) + beta (G) rows to a multiple of 16 so Blackwell SM103
        # TensorCore GEMMs are selected instead of Ampere SM80 align2 fallbacks.
        n_fa = w_fa.shape[0]
        n_beta = w_beta.shape[0]
        n_fab = n_fa + n_beta
        n_pad = ((n_fab + 15) // 16) * 16
        w_fab = torch.zeros(
            (n_pad, w_fa.shape[1]), device=x_c.device, dtype=torch.bfloat16
        )
        w_fab[:n_fa].copy_(w_fa)
        w_fab[n_fa:n_fab].copy_(w_beta)
        w_fb_bf = (
            w_fb.to(torch.bfloat16) if w_fb.dtype != torch.bfloat16 else w_fb
        ).contiguous()

        y_fab = F.linear(x_c, w_fab)
        fa_view = y_fab[:, :n_fa]
        raw_gate_flat = torch.mm(fa_view, w_fb_bf.t())
        raw_beta_TG = y_fab[:, n_fa:n_fab].contiguous()

        ctx.save_for_backward(
            x_c,
            y_fab,
            x_q_col,
            x_s_col,
            wq_qkv,
            wsf_qkv_d,
            wq_og,
            wsf_og_d,
            w_fab,
            w_fb_bf,
        )
        ctx.x_col_transposed = x_col_transposed
        ctx.qkv_splits = qkv_splits
        ctx.fab_dims = (n_fa, n_beta, n_pad)
        ctx.wgrad_dtype_mx = getattr(w_q, "grad_dtype", None) or w_q.dtype
        ctx.wgrad_dtype_fa = getattr(w_fa, "grad_dtype", None) or w_fa.dtype
        ctx.wgrad_dtype_fb = getattr(w_fb, "grad_dtype", None) or w_fb.dtype
        return qkv_TC, og_TC, raw_gate_flat, raw_beta_TG

    @staticmethod
    @once_differentiable
    def backward(  # pyrefly: ignore[bad-override]
        ctx,
        dqkv_TC: torch.Tensor,
        dog_TC: torch.Tensor,
        drg_flat: torch.Tensor,
        dbeta_TG: torch.Tensor,
    ):
        (
            x_c,
            y_fab,
            x_q_col,
            x_s_col,
            wq_qkv,
            wsf_qkv_d,
            wq_og,
            wsf_og_d,
            w_fab,
            w_fb_bf,
        ) = ctx.saved_tensors
        n_fa, n_beta, n_pad = ctx.fab_dims
        n_fab = n_fa + n_beta
        needs_dx = ctx.needs_input_grad[0]
        needs_dw_qkv = any(ctx.needs_input_grad[1:4])
        needs_dw_og = ctx.needs_input_grad[4]
        needs_dw_fa = ctx.needs_input_grad[5]
        needs_dw_fb = ctx.needs_input_grad[6]
        needs_dw_beta = ctx.needs_input_grad[7]

        dqkv_c = dqkv_TC.contiguous()
        if dqkv_c.dtype != torch.bfloat16:
            dqkv_c = dqkv_c.to(torch.bfloat16)
        dog_c = dog_TC.contiguous()
        if dog_c.dtype != torch.bfloat16:
            dog_c = dog_c.to(torch.bfloat16)
        drg_c = drg_flat.contiguous()
        if drg_c.dtype != torch.bfloat16:
            drg_c = drg_c.to(torch.bfloat16)
        dbeta_c = dbeta_TG.contiguous()
        if dbeta_c.dtype != torch.bfloat16:
            dbeta_c = dbeta_c.to(torch.bfloat16)

        dqkv_qr, dqkv_sr, dqkv_qc, dqkv_sc, orig_rows, dqkv_tr = quant_act_2d(
            dqkv_c, need_col=needs_dw_qkv
        )
        dog_qr, dog_sr, dog_qc, dog_sc, _, dog_tr = quant_act_2d(
            dog_c, need_col=needs_dw_og
        )

        # Write dfa directly into the [:, :n_fa] slice of dy_fab (zero CatArrayBatchedCopy).
        dy_fab = torch.empty(
            (x_c.shape[0], n_pad), device=x_c.device, dtype=torch.bfloat16
        )
        torch.mm(drg_c, w_fb_bf, out=dy_fab[:, :n_fa])
        dy_fab[:, n_fa:n_fab].copy_(dbeta_c)
        if n_pad > n_fab:
            dy_fab[:, n_fab:].zero_()

        dx = None
        if needs_dx:
            dx = scaled_mm_mxfp8(
                dqkv_qr, wq_qkv, dqkv_sr, wsf_qkv_d, output_dtype=torch.bfloat16
            )[:orig_rows]
            dx_og = scaled_mm_mxfp8(
                dog_qr, wq_og, dog_sr, wsf_og_d, output_dtype=torch.bfloat16
            )[:orig_rows]
            torch.addmm(dx, dy_fab, w_fab, out=dx)
            dx.add_(dx_og)

        dw_q = dw_k = dw_v = dw_og = None
        if needs_dw_qkv:
            assert dqkv_qc is not None and dqkv_sc is not None
            dw_qkv = wgrad_from_col(
                dqkv_qc,
                dqkv_sc,
                dqkv_tr,
                x_q_col,
                x_s_col,
                ctx.x_col_transposed,
                out_dtype=ctx.wgrad_dtype_mx,
            )
            dw_q, dw_k, dw_v = dw_qkv.split(ctx.qkv_splits, dim=0)
        if needs_dw_og:
            assert dog_qc is not None and dog_sc is not None
            dw_og = wgrad_from_col(
                dog_qc,
                dog_sc,
                dog_tr,
                x_q_col,
                x_s_col,
                ctx.x_col_transposed,
                out_dtype=ctx.wgrad_dtype_mx,
            )

        dw_fb = None
        if needs_dw_fb:
            fa_view = y_fab[:, :n_fa]
            if ctx.wgrad_dtype_fb == torch.bfloat16:
                dw_fb = torch.mm(drg_c.t(), fa_view)
            else:
                dw_fb = torch.mm(drg_c.t(), fa_view, out_dtype=ctx.wgrad_dtype_fb)

        dw_fa = dw_beta = None
        if needs_dw_fa or needs_dw_beta:
            if ctx.wgrad_dtype_fa == torch.bfloat16:
                dw_fab = torch.mm(dy_fab.t(), x_c)
            else:
                dw_fab = torch.mm(dy_fab.t(), x_c, out_dtype=ctx.wgrad_dtype_fa)
            dw_fa = dw_fab[:n_fa] if needs_dw_fa else None
            dw_beta = dw_fab[n_fa:n_fab] if needs_dw_beta else None

        return dx, dw_q, dw_k, dw_v, dw_og, dw_fa, dw_fb, dw_beta


@spmd.register_local_autograd_function
class _FusedGatedRMSNormMXFP8LinearFunction(torch.autograd.Function):
    """Fused GatedRMSNorm (head_dim=128) -> 2D MXFP8 + MXFP8 output_proj.

    Eliminates BF16 normalized-output materialization and standalone CuTeDSL 2D
    quantization for KDA output_proj while preserving exact GatedRMSNorm bwd.
    """

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        x_THV: torch.Tensor,
        g_TD: torch.Tensor,
        norm_weight_128: torch.Tensor,
        proj_weight_ND: torch.Tensor,
        eps: float,
        inplace_wgrad_accum: bool,
    ) -> torch.Tensor:
        import tvm_ffi

        lead_shape = g_TD.shape[:-1]
        D = g_TD.shape[-1]
        H = D // 128
        N = math.prod(proj_weight_ND.shape[:-1])
        x_2d = x_THV.contiguous().view(-1, D)
        g_2d = g_TD.contiguous().view(-1, D)
        M = x_2d.shape[0]
        dev = x_2d.device
        nw_bf = (
            norm_weight_128.to(torch.bfloat16)
            if norm_weight_128.dtype != torch.bfloat16
            else norm_weight_128
        ).contiguous()

        q_row = torch.empty((M, D), device=dev, dtype=torch.float8_e4m3fn)
        s_row = torch.empty(
            (M, D // MXFP8_BLOCK), device=dev, dtype=torch.float8_e8m0fnu
        )
        q_col = torch.empty((D, M), device=dev, dtype=torch.float8_e4m3fn)
        s_col = torch.empty(
            (D, M // MXFP8_BLOCK), device=dev, dtype=torch.float8_e8m0fnu
        )
        inv_rms = torch.empty((M * H,), device=dev, dtype=torch.float32)

        mod = load_native_kernels(dev)
        with tvm_ffi.use_torch_stream():
            mod.kda_gated_rms_norm_2d_mxfp8_fwd(
                q_row, s_row, q_col, s_col, inv_rms, x_2d, g_2d, nw_bf, float(eps)
            )

        w_2d = proj_weight_ND.reshape(N, D)
        if w_2d.dtype != torch.bfloat16:
            w_2d = w_2d.to(torch.bfloat16)
        w_2d = w_2d.contiguous()
        (
            w_q,
            w_sf_fprop,
            w_sf_dgrad,
        ) = triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale(w_2d)
        out_MN = scaled_mm_mxfp8(
            q_row,
            w_q.t(),
            s_row,
            w_sf_fprop,
            output_dtype=torch.bfloat16,
        )

        ctx.save_for_backward(x_2d, g_2d, nw_bf, inv_rms, q_col, s_col, w_q, w_sf_dgrad)
        ctx.x_shape = x_THV.shape
        ctx.g_shape = g_TD.shape
        ctx.norm_w_dtype = norm_weight_128.dtype
        ctx.proj_w_shape = proj_weight_ND.shape
        ctx.proj_wgrad_dtype = (
            getattr(proj_weight_ND, "grad_dtype", None) or proj_weight_ND.dtype
        )
        ctx.proj_w_param = proj_weight_ND if inplace_wgrad_accum else None
        return out_MN.reshape(*lead_shape, N)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):  # pyrefly: ignore[bad-override]
        import tvm_ffi

        x_2d, g_2d, nw_bf, inv_rms, q_col, s_col, w_q, w_sf_dgrad = ctx.saved_tensors
        needs_dx, needs_dg, needs_dnw, needs_dw, _, _ = ctx.needs_input_grad
        N = math.prod(ctx.proj_w_shape[:-1])
        dy_MN = grad_output.reshape(-1, N).contiguous()
        if dy_MN.dtype != torch.bfloat16:
            dy_MN = dy_MN.to(torch.bfloat16)

        (
            dy_q_row,
            dy_s_row,
            dy_q_col,
            dy_s_col,
            orig_rows,
            dy_col_transposed,
        ) = quant_act_2d(dy_MN, need_col=needs_dw)

        dw = None
        if needs_dw:
            assert dy_q_col is not None and dy_s_col is not None
            dw_ND = wgrad_from_col(
                dy_q_col,
                dy_s_col,
                dy_col_transposed,
                q_col,
                s_col,
                True,
                out_dtype=ctx.proj_wgrad_dtype,
            )
            dw = accumulate_wgrad(dw_ND, ctx.proj_w_param, ctx.proj_w_shape)

        dx = dg = dnw = None
        if needs_dx or needs_dg or needs_dnw:
            dnorm_out_2d = scaled_mm_mxfp8(
                dy_q_row, w_q, dy_s_row, w_sf_dgrad, output_dtype=torch.bfloat16
            )[:orig_rows]
            x_h = x_2d.view(-1, 128)
            g_h = g_2d.view(-1, 128)
            dout_h = dnorm_out_2d.view(-1, 128)
            dx_h = torch.empty_like(x_h)
            dg_h = torch.empty_like(g_h)
            dw_bf16 = torch.empty_like(nw_bf)
            dw_partials = torch.empty(512, 128, device=x_2d.device, dtype=torch.float32)
            mod = load_native_kernels(x_2d.device)
            with tvm_ffi.use_torch_stream():
                mod.kda_gated_rms_norm_bwd(
                    dx_h,
                    dg_h,
                    dw_bf16,
                    dw_partials,
                    x_h,
                    g_h,
                    nw_bf,
                    dout_h,
                    inv_rms,
                )
            if needs_dx:
                dx = dx_h.view(ctx.x_shape)
            if needs_dg:
                dg = dg_h.view(ctx.g_shape)
            if needs_dnw:
                dnw = (
                    dw_bf16.to(ctx.norm_w_dtype)
                    if ctx.norm_w_dtype != torch.bfloat16
                    else dw_bf16
                )
        return dx, dg, dnw, dw, None, None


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
            and x_TD.shape[-1] % MXFP8_BLOCK == 0
            and self.q_proj.weight.shape[0] % MXFP8_BLOCK == 0
            and self.k_proj.weight.shape[0] % MXFP8_BLOCK == 0
            and x_TD.numel() > 0
        )

        # Keep forget_a, forget_b, beta in BF16; fuse with joint QKV+OG when possible
        # to eliminate align2 Ampere fallback, activation copies, and extra dx adds.
        use_joint_all = (
            use_joint_mx
            and self.forget_a.bias is None
            and self.forget_b.bias is None
            and self.beta.bias is None
            and not isinstance(self.forget_a.weight, DTensor)
            and not isinstance(self.forget_b.weight, DTensor)
            and not isinstance(self.beta.weight, DTensor)
        )
        if use_joint_all:
            (
                qkv_TC,
                og_TC,
                raw_gate_flat,
                raw_beta_TG,
            ) = _JointKDAInputProjFunction.apply(
                x_TD,
                self.q_proj.weight,
                self.k_proj.weight,
                self.v_proj.weight,
                self.output_gate.weight,
                self.forget_a.weight,
                self.forget_b.weight,
                self.beta.weight,
            )
            raw_gate_TGK = local_head_split(
                raw_gate_flat, self.head_dim, cp_shard_dim=0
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
        elif use_joint_mx:
            raw_gate_TGK = local_head_split(
                self.forget_b(self.forget_a(x_TD)),
                self.head_dim,
                cp_shard_dim=0,
            )
            raw_beta_TG = self.beta(x_TD)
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
            raw_gate_TGK = local_head_split(
                self.forget_b(self.forget_a(x_TD)),
                self.head_dim,
                cp_shard_dim=0,
            )
            raw_beta_TG = self.beta(x_TD)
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

        if (
            self.head_dim == 128
            and isinstance(self.output_proj, CuTeDSLMXFP8RowParallelLinear)
            and not self.output_proj.asymmetric_bwd_only
            and self.output_proj.bias is None
            and getattr(self.output_norm, "weight", None) is not None
            and hasattr(self.output_norm, "eps")
            and spmd_mesh_group(MeshAxisName.TP) is None
            and _is_blackwell_cuda(out_THV)
            and out_THV.dtype == torch.bfloat16
            and og_TC.dtype == torch.bfloat16
            and not isinstance(out_THV, DTensor)
            and not isinstance(og_TC, DTensor)
            and not isinstance(self.output_proj.weight, DTensor)
            and not isinstance(self.output_norm.weight, DTensor)
            and og_TC.numel() // og_TC.shape[-1] % CUTEDSL_ALIGN == 0
            and og_TC.shape[-1] % CUTEDSL_ALIGN == 0
        ):
            remat.recompute_needs_tensor(out_THV, og_TC)
            return _FusedGatedRMSNormMXFP8LinearFunction.apply(
                out_THV,
                og_TC,
                self.output_norm.weight,
                self.output_proj.weight,
                float(self.output_norm.eps),
                uses_inplace_wgrad_accum(
                    self.output_proj.inplace_wgrad_accum,
                    self.output_proj.weight,
                    self.output_proj,
                ),
            )

        output_gate_THV = local_head_split(og_TC, self.head_dim, cp_shard_dim=0)
        remat.recompute_needs_tensor(out_THV, output_gate_THV)
        return self.output_proj(self.output_norm(out_THV, output_gate_THV).flatten(-2))
