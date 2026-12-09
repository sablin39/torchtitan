# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Fused MXFP8 shared FFN, native BF16x8 MoE dispatch, and residual block.

Shape suffix legend:
  T = packed tokens, D = model dimension, F = FFN hidden dimension,
  E = routed experts, K = top-k experts per token, R = routed token slots.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch_remat as remat
from torch.autograd.function import once_differentiable
from torch.distributed.tensor import DTensor
from torchao.prototype.mx_formats.kernels import (
    triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale,
)

from torchtitan.distributed.batch_invariant import is_in_batch_invariant_mode
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import spmd_mesh_group
from torchtitan.models.common.activation import SiTUGLU
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.linear.inplace_wgrad_accum import uses_inplace_wgrad_accum
from torchtitan.models.common.moe import MoE
from torchtitan.models.common.moe.token_dispatcher import (
    _ep_process_group,
    AllToAllTokenDispatcher,
)
from torchtitan.models.qwen3_5.model import Qwen35TransformerBlock

from ..kernels import _is_blackwell_cuda, load_native_kernels, StackedHiMidLoLinear
from ..model import QuantileBalancedMoE
from .linear import (
    accumulate_wgrad,
    CUTEDSL_ALIGN,
    CuTeDSLMXFP8Linear,
    CuTeDSLMXFP8RowParallelLinear,
    MXFP8_BLOCK,
    quant_act_2d,
    scaled_mm_mxfp8,
    wgrad_from_col,
)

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
            (M, F_dim // MXFP8_BLOCK), device=dev, dtype=torch.float8_e8m0fnu
        )
        h_q_col = torch.empty((F_dim, M), device=dev, dtype=torch.float8_e4m3fn)
        h_s_col = torch.empty(
            (F_dim, M // MXFP8_BLOCK), device=dev, dtype=torch.float8_e8m0fnu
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
        (
            w2_q,
            w2_sf_fprop,
            w2_sf_dgrad,
        ) = triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale(w2_2d)
        out_2d = scaled_mm_mxfp8(
            h_q_row,
            w2_q.t(),
            h_s_row,
            w2_sf_fprop,
            output_dtype=torch.bfloat16,
        )

        ctx.save_for_backward(gu_2d, h_q_col, h_s_col, w2_q, w2_sf_dgrad)
        ctx.w2_param = w2_weight_DF if inplace_wgrad_accum else None
        ctx.w2_shape = w2_weight_DF.shape
        ctx.wgrad_dtype = (
            getattr(w2_weight_DF, "grad_dtype", None) or w2_weight_DF.dtype
        )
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

        dy_qr, dy_sr, dy_qc, dy_sc, orig_rows, dy_tr = quant_act_2d(
            dy_2d, need_col=needs_dw2
        )

        dgu_out = None
        if needs_dgu:
            dh_2d = scaled_mm_mxfp8(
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
            dw2_2d = wgrad_from_col(
                dy_qc,
                dy_sc,
                dy_tr,
                h_q_col,
                h_s_col,
                True,
                out_dtype=ctx.wgrad_dtype,
            )
            dw2_out = accumulate_wgrad(dw2_2d, ctx.w2_param, ctx.w2_shape)

        return dgu_out, dw2_out, None, None, None


@spmd.register_local_autograd_function
class _FusedMXFP8SiTUGLUDenseFFNFunction(torch.autograd.Function):
    """Full Shared-FFN fusion: w13 MXFP8 -> SiTUGLU 2D-MXFP8 -> w2 MXFP8.

    In backward, fuses SiTUGLU backward directly into swizzled 2D MXFP8 dGateUp
    (single-pass dual-output kernel), eliminating BF16 dGateUp materialization
    and the standalone CuTeDSL 2D quantization of [M, 2*F].
    """

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        x_in: torch.Tensor,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        beta: float,
        linear_beta: float | None,
        w13_inplace: bool,
        w2_inplace: bool,
        dx_slot: list[torch.Tensor | None] | None = None,
    ) -> torch.Tensor:
        import tvm_ffi

        lead_shape = x_in.shape[:-1]
        D_dim = x_in.shape[-1]
        F_dim = w2_weight.shape[-1]
        x_2d = x_in.contiguous().view(-1, D_dim)
        M = x_2d.shape[0]
        dev = x_2d.device
        has_lb = linear_beta is not None
        lb_val = float(linear_beta) if has_lb else 1.0
        needs_dw13 = ctx.needs_input_grad[1]

        x_qr, x_sr, x_qc, x_sc, _, x_tr = quant_act_2d(x_2d, need_col=needs_dw13)

        w13_2d = w13_weight.flatten(0, -2)
        if w13_2d.dtype != torch.bfloat16:
            w13_2d = w13_2d.to(torch.bfloat16)
        w13_2d = w13_2d.contiguous()
        (
            w13_q,
            w13_sf_f,
            w13_sf_d,
        ) = triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale(w13_2d)
        gu_2d = scaled_mm_mxfp8(
            x_qr, w13_q.t(), x_sr, w13_sf_f, output_dtype=torch.bfloat16
        )

        h_qr = torch.empty((M, F_dim), device=dev, dtype=torch.float8_e4m3fn)
        h_sr = torch.empty(
            (M, F_dim // MXFP8_BLOCK), device=dev, dtype=torch.float8_e8m0fnu
        )
        h_qc = torch.empty((F_dim, M), device=dev, dtype=torch.float8_e4m3fn)
        h_sc = torch.empty(
            (F_dim, M // MXFP8_BLOCK), device=dev, dtype=torch.float8_e8m0fnu
        )
        mod = load_native_kernels(dev)
        with tvm_ffi.use_torch_stream():
            mod.kda_situ_glu_2d_mxfp8_fwd(
                h_qr, h_sr, h_qc, h_sc, gu_2d, float(beta), lb_val, has_lb
            )

        w2_2d = w2_weight.flatten(0, -2)
        if w2_2d.dtype != torch.bfloat16:
            w2_2d = w2_2d.to(torch.bfloat16)
        w2_2d = w2_2d.contiguous()
        w2_q, w2_sf_f, w2_sf_d = triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale(
            w2_2d
        )
        out_2d = scaled_mm_mxfp8(
            h_qr, w2_q.t(), h_sr, w2_sf_f, output_dtype=torch.bfloat16
        )

        ctx.save_for_backward(
            gu_2d, x_qc, x_sc, h_qc, h_sc, w13_q, w13_sf_d, w2_q, w2_sf_d
        )
        ctx.x_tr = x_tr
        ctx.w13_param = w13_weight if w13_inplace else None
        ctx.w2_param = w2_weight if w2_inplace else None
        ctx.w13_shape = w13_weight.shape
        ctx.w2_shape = w2_weight.shape
        ctx.w13_grad_dtype = getattr(w13_weight, "grad_dtype", None) or w13_weight.dtype
        ctx.w2_grad_dtype = getattr(w2_weight, "grad_dtype", None) or w2_weight.dtype
        ctx.lead_shape = lead_shape
        ctx.D_dim = D_dim
        ctx.F_dim = F_dim
        ctx.beta = float(beta)
        ctx.lb_val = lb_val
        ctx.has_lb = has_lb
        ctx.dx_slot = dx_slot
        return out_2d.view(*lead_shape, w2_2d.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, dout_TD: torch.Tensor):  # pyrefly: ignore[bad-override]
        import tvm_ffi

        (
            gu_2d,
            x_qc,
            x_sc,
            h_qc,
            h_sc,
            w13_q,
            w13_sf_d,
            w2_q,
            w2_sf_d,
        ) = ctx.saved_tensors
        needs_dx = ctx.needs_input_grad[0]
        needs_dw13 = ctx.needs_input_grad[1]
        needs_dw2 = ctx.needs_input_grad[2]

        M = gu_2d.shape[0]
        F_dim = ctx.F_dim
        C = 2 * F_dim
        D_out = w2_q.shape[0]
        dev = gu_2d.device
        dy_2d = dout_TD.contiguous().view(-1, D_out)
        if dy_2d.dtype != torch.bfloat16:
            dy_2d = dy_2d.to(torch.bfloat16)

        dy_qr, dy_sr, dy_qc, dy_sc, orig_rows, dy_tr = quant_act_2d(
            dy_2d, need_col=needs_dw2
        )

        dx_out = dw13_out = None
        if needs_dx or needs_dw13:
            dh_2d = scaled_mm_mxfp8(
                dy_qr, w2_q, dy_sr, w2_sf_d, output_dtype=torch.bfloat16
            )[:orig_rows]
            dgu_qr = torch.empty((M, C), device=dev, dtype=torch.float8_e4m3fn)
            dgu_sr = torch.empty(
                (M, C // MXFP8_BLOCK), device=dev, dtype=torch.float8_e8m0fnu
            )
            dgu_qc = torch.empty((C, M), device=dev, dtype=torch.float8_e4m3fn)
            dgu_sc = torch.empty(
                (C, M // MXFP8_BLOCK), device=dev, dtype=torch.float8_e8m0fnu
            )
            mod = load_native_kernels(dev)
            with tvm_ffi.use_torch_stream():
                mod.kda_situ_glu_bwd_2d_mxfp8(
                    dgu_qr,
                    dgu_sr,
                    dgu_qc,
                    dgu_sc,
                    gu_2d,
                    dh_2d,
                    ctx.beta,
                    ctx.lb_val,
                    ctx.has_lb,
                )
            if needs_dx:
                dx_2d = scaled_mm_mxfp8(
                    dgu_qr, w13_q, dgu_sr, w13_sf_d, output_dtype=torch.bfloat16
                )
                if ctx.dx_slot is not None and ctx.dx_slot[0] is None:
                    ctx.dx_slot[0] = dx_2d
                else:
                    dx_out = dx_2d.view(*ctx.lead_shape, ctx.D_dim)
            if needs_dw13:
                assert x_qc is not None and x_sc is not None
                dw13_2d = wgrad_from_col(
                    dgu_qc,
                    dgu_sc,
                    True,
                    x_qc,
                    x_sc,
                    ctx.x_tr,
                    out_dtype=ctx.w13_grad_dtype,
                )
                dw13_out = accumulate_wgrad(dw13_2d, ctx.w13_param, ctx.w13_shape)

        dw2_out = None
        if needs_dw2:
            assert dy_qc is not None and dy_sc is not None
            dw2_2d = wgrad_from_col(
                dy_qc,
                dy_sc,
                dy_tr,
                h_qc,
                h_sc,
                True,
                out_dtype=ctx.w2_grad_dtype,
            )
            dw2_out = accumulate_wgrad(dw2_2d, ctx.w2_param, ctx.w2_shape)

        return dx_out, dw13_out, dw2_out, None, None, None, None, None


class FusedMXFP8SiTUGLUDenseFFN(DenseFeedForward):
    """Shared-expert DenseFeedForward fusing w13 + SiTUGLU + w2 in 2D MXFP8.

    Preserves exact w13/w2 parameter FQNs, remat regions, FSDP2, and dMuon
    compatibility; falls back to super().forward on unsupported shapes/TP.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(DenseFeedForward.Config):
        pass

    _pending_dx_slot: list[torch.Tensor | None] | None = None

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

    def _fused_full_ffn_mxfp8(
        self,
        x: torch.Tensor,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
    ) -> torch.Tensor:
        assert isinstance(self.activation_fn, SiTUGLU)
        dx_slot = self._pending_dx_slot
        self._pending_dx_slot = None
        return _FusedMXFP8SiTUGLUDenseFFNFunction.apply(
            x,
            w13_weight,
            w2_weight,
            self.activation_fn.beta,
            self.activation_fn.linear_beta,
            uses_inplace_wgrad_accum(
                self.w13.inplace_wgrad_accum, w13_weight, self.w13
            ),
            uses_inplace_wgrad_accum(self.w2.inplace_wgrad_accum, w2_weight, self.w2),
            dx_slot,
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
                M % CUTEDSL_ALIGN == 0
                and F_dim % CUTEDSL_ALIGN == 0
                and D_dim % MXFP8_BLOCK == 0
            ):
                w13_weight, w13_bias = self.w13.weight, self.w13.bias
                w13_ok = w13_weight.dtype == torch.bfloat16 or (
                    w13_weight.dtype == torch.float32
                    and torch.is_autocast_enabled("cuda")
                )
                if (
                    isinstance(self.w13, CuTeDSLMXFP8Linear)
                    and not self.w13.asymmetric_bwd_only
                    and w13_bias is None
                    and not isinstance(w13_weight, DTensor)
                    and w13_ok
                    and x.shape[-1] == D_dim
                    and math.prod(w13_weight.shape[:-1]) == 2 * F_dim
                ):
                    return remat.region(
                        self._fused_full_ffn_mxfp8,
                        self.w2.remat_region_name("linear"),
                        recompute=self.w2.remat_should_recompute("linear"),
                    )(x, w13_weight, w2_weight)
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
        dx_slot: list[torch.Tensor | None] | None = None,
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
        ctx.dx_slot = dx_slot
        return out_RD

    @staticmethod
    @once_differentiable
    def backward(ctx, dout_RD: torch.Tensor):  # pyrefly: ignore[bad-override]
        import tvm_ffi

        (inv_slot_TK,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        dout_c = dout_RD.contiguous()
        if dout_c.dtype != torch.bfloat16:
            dout_c = dout_c.to(torch.bfloat16)
        mod = load_native_kernels(dout_c.device)
        if ctx.dx_slot is not None and ctx.dx_slot[0] is not None:
            dx_buf = ctx.dx_slot[0]
            with tvm_ffi.use_torch_stream():
                mod.kda_moe_permute_bwd_add(dx_buf, dout_c, dx_buf, inv_slot_TK)
            return None, None, None, None
        dx_TD = torch.empty(
            (ctx.T, dout_c.shape[1]), device=dout_c.device, dtype=torch.bfloat16
        )
        with tvm_ffi.use_torch_stream():
            mod.kda_moe_permute_bwd(dx_TD, dout_c, inv_slot_TK)
        if ctx.dx_slot is not None:
            ctx.dx_slot[0] = dx_TD
            return None, None, None, None
        return dx_TD, None, None, None


@spmd.register_local_autograd_function
class _NativeMoECombineFunction(torch.autograd.Function):
    """Token-centric BF16x8 MoE combine forward (with optional fused add) & fused backward."""

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        routed_RD: torch.Tensor,
        scores_TK: torch.Tensor,
        inv_slot_TK: torch.Tensor,
        add_in_TD: torch.Tensor | None = None,
    ) -> torch.Tensor:
        import tvm_ffi

        routed_c = routed_RD.contiguous()
        scores_f32 = scores_TK.to(torch.float32).contiguous()
        T = inv_slot_TK.shape[0]
        D = routed_c.shape[1]
        out_TD = torch.empty((T, D), device=routed_c.device, dtype=routed_c.dtype)
        mod = load_native_kernels(routed_c.device)
        with tvm_ffi.use_torch_stream():
            if add_in_TD is not None:
                mod.kda_moe_combine_fwd_add(
                    out_TD, routed_c, add_in_TD.contiguous(), scores_f32, inv_slot_TK
                )
            else:
                mod.kda_moe_combine_fwd(out_TD, routed_c, scores_f32, inv_slot_TK)
        ctx.save_for_backward(routed_c, scores_f32, inv_slot_TK)
        ctx.scores_dtype = scores_TK.dtype
        ctx.has_add_in = add_in_TD is not None
        return out_TD

    @staticmethod
    @once_differentiable
    def backward(ctx, dout_TD: torch.Tensor):  # pyrefly: ignore[bad-override]
        import tvm_ffi

        routed_c, scores_f32, inv_slot_TK = ctx.saved_tensors
        needs_drouted, needs_dscores, _, needs_dadd = ctx.needs_input_grad
        dadd = dout_TD if (ctx.has_add_in and needs_dadd) else None
        if not needs_drouted and not needs_dscores:
            return None, None, None, dadd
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
            dadd,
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

    _pending_add_in_td: torch.Tensor | None = None
    _pending_dx_slot: list[torch.Tensor | None] | None = None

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
        dx_slot = self._pending_dx_slot
        self._pending_dx_slot = None
        routed_input_ND = _NativeMoEPermuteFunction.apply(
            x_TD, inv_slot_TK, int(slot_perm_N.shape[0]), dx_slot
        )
        return routed_input_ND, slot_perm_N, inv_slot_TK

    def _score_and_combine(
        self,
        routed_output_ND: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        inv_slot_indices_TK: torch.Tensor,
    ) -> torch.Tensor:
        if (
            self._can_use_native(routed_output_ND)
            and inv_slot_indices_TK.dtype == torch.int32
        ):
            add_in = self._pending_add_in_td
            if (
                add_in is not None
                and add_in.dtype == torch.bfloat16
                and add_in.shape
                == (inv_slot_indices_TK.shape[0], routed_output_ND.shape[1])
                and not isinstance(add_in, DTensor)
            ):
                self._pending_add_in_td = None
                return _NativeMoECombineFunction.apply(
                    routed_output_ND, topk_scores_TK, inv_slot_indices_TK, add_in
                )
            return _NativeMoECombineFunction.apply(
                routed_output_ND, topk_scores_TK, inv_slot_indices_TK, None
            )
        return super()._score_and_combine(
            routed_output_ND, topk_scores_TK, inv_slot_indices_TK
        )


# ============================================================================
# 3b. Fused Residual-Add + Quack RMSNorm Transformer Block
# ============================================================================


@spmd.register_local_autograd_function
class _MoEDxAccumFork(torch.autograd.Function):
    """Fork x_TD to (shared, router, routed) while letting backward kernels accumulate dx in-place."""

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        x_TD: torch.Tensor,
        dx_slot: list[torch.Tensor | None],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        ctx.dx_slot = dx_slot
        return x_TD.view_as(x_TD), x_TD.view_as(x_TD), x_TD.view_as(x_TD)

    @staticmethod
    @once_differentiable
    def backward(ctx, g_s, g_r, g_e):  # pyrefly: ignore[bad-override]
        acc = ctx.dx_slot[0]
        ctx.dx_slot[0] = None
        for g in (g_s, g_r, g_e):
            if g is not None:
                acc = g if acc is None else (acc + g)
        return acc, None


@spmd.register_local_autograd_function
class _SharedAddGradTie(torch.autograd.Function):
    """Tie dout_TD to both routed+shared output and shared_TD without extra kernels.

    Places shared_TD second so PyTorch's LIFO autograd engine runs shared_experts
    backward before routed_experts / router, allowing in-place dx accumulation.
    """

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx, out_TD: torch.Tensor, shared_TD: torch.Tensor
    ) -> torch.Tensor:
        return out_TD.view_as(out_TD)

    @staticmethod
    @once_differentiable
    def backward(ctx, dout_TD: torch.Tensor):  # pyrefly: ignore[bad-override]
        return dout_TD, dout_TD


class FusedQuantileBalancedMoE(QuantileBalancedMoE):
    """QuantileBalancedMoE fusing shared_add in fwd and in-place dx accum in bwd.

    Preserves exact router/routed_experts/shared_experts/expert_bias_E FQNs.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(QuantileBalancedMoE.Config):
        pass

    def forward(
        self,
        x_TD: torch.Tensor,
        *,
        padding_mask_T: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
        **router_kwargs,
    ) -> torch.Tensor:
        disp = self.routed_experts.token_dispatcher
        if (
            self.shared_experts is not None
            and isinstance(disp, NativeLocalTokenDispatcher)
            and _ep_process_group() is None
            and spmd_mesh_group(MeshAxisName.TP) is None
            and _is_blackwell_cuda(x_TD)
            and x_TD.dtype == torch.bfloat16
            and not isinstance(x_TD, DTensor)
            and not is_in_batch_invariant_mode()
        ):
            use_dx_accum = (
                x_TD.requires_grad
                and x_TD.ndim == 2
                and isinstance(self.shared_experts, FusedMXFP8SiTUGLUDenseFFN)
                and isinstance(getattr(self.router, "gate", None), StackedHiMidLoLinear)
            )
            dx_slot: list[torch.Tensor | None] | None = [None] if use_dx_accum else None
            if use_dx_accum:
                assert dx_slot is not None
                x_shared, x_router, x_routed = _MoEDxAccumFork.apply(x_TD, dx_slot)
                self.shared_experts._pending_dx_slot = dx_slot
                self.router.gate._pending_dx_slot = dx_slot
                disp._pending_dx_slot = dx_slot
            else:
                x_shared = x_router = x_routed = x_TD
            try:
                shared_TD = self.shared_experts(x_shared)
                topk_scores_TK, topk_expert_ids_TK, routing_map_TE = self.router(
                    x_router,
                    self.expert_bias_E,
                    padding_mask_T=padding_mask_T,
                    aux_loss_denominator=aux_loss_denominator,
                    **router_kwargs,
                )
                disp._pending_add_in_td = (
                    shared_TD.detach() if use_dx_accum else shared_TD
                )
                out_TD = self.routed_experts(
                    x_routed,
                    topk_scores_TK,
                    topk_expert_ids_TK,
                    routing_map_TE,
                    padding_mask_T=padding_mask_T,
                )
            finally:
                unconsumed = disp._pending_add_in_td
                disp._pending_add_in_td = None
                disp._pending_dx_slot = None
                if isinstance(self.shared_experts, FusedMXFP8SiTUGLUDenseFFN):
                    self.shared_experts._pending_dx_slot = None
                if isinstance(getattr(self.router, "gate", None), StackedHiMidLoLinear):
                    self.router.gate._pending_dx_slot = None
            if unconsumed is not None:
                out_TD = remat.region(
                    torch.add, self.remat_region_name("shared_add"), recompute=False
                )(out_TD, shared_TD)
            elif use_dx_accum:
                out_TD = _SharedAddGradTie.apply(out_TD, shared_TD)
            return out_TD
        return super().forward(
            x_TD,
            padding_mask_T=padding_mask_T,
            aux_loss_denominator=aux_loss_denominator,
            **router_kwargs,
        )


class FusedResidualKDAMoEBlock(Qwen35TransformerBlock):
    """Qwen35TransformerBlock fusing residual adds with attention_norm and ffn_norm via Quack."""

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
        prev_residual_TD: torch.Tensor | None = None,
        return_residual_pair: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        attn_w = self.attention_norm.weight
        if (
            prev_residual_TD is not None
            and _is_blackwell_cuda(x_TD)
            and x_TD.dtype == torch.bfloat16
            and prev_residual_TD.dtype == torch.bfloat16
            and attn_w is not None
            and not isinstance(x_TD, DTensor)
            and not isinstance(prev_residual_TD, DTensor)
            and not isinstance(attn_w, DTensor)
        ):
            from torch._vendor.quack.rmsnorm import rmsnorm as quack_rmsnorm

            aw_bf = (
                attn_w.to(torch.bfloat16) if attn_w.dtype != torch.bfloat16 else attn_w
            )
            h_TD, x_TD = quack_rmsnorm(
                x_TD,
                aw_bf,
                residual=prev_residual_TD,
                eps=self.attention_norm.eps,
                prenorm=True,
            )
        else:
            if prev_residual_TD is not None:
                x_TD = prev_residual_TD + x_TD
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

        if return_residual_pair:
            return h_ffn_TD, x_TD
        return remat.region(
            torch.add, self.remat_region_name("ffn_residual"), recompute=False
        )(x_TD, h_ffn_TD)
