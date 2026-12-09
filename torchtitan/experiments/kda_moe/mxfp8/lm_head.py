# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Fused chunked MXFP8 LM head with online cross-entropy backward quantization.

Shape suffix legend:
  M = chunk token rows, D = model dimension, V = vocabulary size.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import spmd_types as spmd
import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from torch.distributed.tensor import DTensor
from torchao.prototype.mx_formats.kernels import (
    triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale,
)

from torchtitan.components.loss import (
    ChunkedLossWrapper,
    CrossEntropyLoss,
    GradAccumulator,
    IGNORE_INDEX,
)
from torchtitan.distributed.spmd_types import spmd_mesh_size
from torchtitan.models.common.linear.inplace_wgrad_accum import uses_inplace_wgrad_accum

from ..kernels import _is_blackwell_cuda, load_native_kernels
from .linear import (
    accumulate_wgrad,
    CUTEDSL_ALIGN,
    CuTeDSLMXFP8Linear,
    MXFP8_BLOCK,
    quant_act_2d,
    scaled_mm_mxfp8,
    wgrad_from_col,
)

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
                _, _, h_q_col, h_s_col, _, h_col_transposed = quant_act_2d(
                    h_c, need_col=True
                )
            else:
                h_q_col = h_s_col = None
                h_col_transposed = False
        else:
            assert w_q_VD is not None and w_sf_fprop is not None
            h_q_row, h_s_row, h_q_col, h_s_col, _, h_col_transposed = quant_act_2d(
                h_c, need_col=needs_wgrad
            )
            logits_MV = scaled_mm_mxfp8(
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
        ctx.wgrad_dtype = (
            getattr(weight_param, "grad_dtype", None) or weight_param.dtype
        )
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
        ds_col = torch.empty(
            (V, M // MXFP8_BLOCK), device=dev, dtype=torch.float8_e8m0fnu
        )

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
                (M, V // MXFP8_BLOCK), device=dev, dtype=torch.float8_e8m0fnu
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
                scaled_mm_mxfp8(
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
            dw_VD = wgrad_from_col(
                dq_col,
                ds_col,
                True,
                h_q_col,
                h_s_col,
                ctx.h_col_transposed,
                out_dtype=ctx.wgrad_dtype,
            )
            dw = accumulate_wgrad(dw_VD, ctx.weight_param, ctx.weight_shape)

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
                (
                    w_q,
                    w_sf_fprop,
                    w_sf_dgrad,
                ) = triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale(w_VD)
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
            chunk_len % CUTEDSL_ALIGN == 0
            and V % CUTEDSL_ALIGN == 0
            and D % CUTEDSL_ALIGN == 0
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
                    (
                        1.0
                        / global_loss_token_counts.to(
                            device=pred.device, dtype=torch.float32
                        )
                    )
                    .reshape(1)
                    .contiguous()
                )
            else:
                inv_gvt = torch.ones((1,), device=pred.device, dtype=torch.float32)

            total_loss = pred.new_zeros((), dtype=torch.float32)
            if spmd.is_type_checking():
                total_loss = spmd.mutate_type(
                    total_loss,
                    src=spmd.R,
                    dst={"dp": spmd.P, "cp": spmd.P, "tp": spmd.I},
                )

            ce_state: dict[str, Any] = {
                "inv_gvt": inv_gvt,
                "run_chunk": _run_fused_ce_lm_head_chunk,
            }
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
