# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unified-BF16 Blackwell tcgen05+TMEM Warpdrive GQA-KDA recurrence.

Shape suffix legend:
  T = packed tokens, H = query heads, G = key/value head groups,
  K = key/query head dim, V = value head dim, C = packed QKV channels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import spmd_types as spmd
import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from torchtitan.distributed.batch_invariant import is_in_batch_invariant_mode
from torchtitan.models.common.attention.kda import KDAKernel

from ..kernels import _is_blackwell_cuda, _L2_NORM_EPS, _reference_wy_gqa_kda

KDAGateMode = Literal["safe_gate", "causal_chunk_budget"]

# ============================================================================
# 3. Unified-BF16 Blackwell tcgen05+TMEM Warpdrive GQA-KDA Recurrence
# ============================================================================

WARPDRIVE_CHUNK = 16
GATE_MONITOR_RESET_VAL = -1.0e30


def reference_causal_chunk_budget_gate(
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
        (G, K), GATE_MONITOR_RESET_VAL, dtype=torch.float32, device=a_TGK.device
    )
    cu_list = cu_seqlens.tolist()
    for d in range(len(cu_list) - 1):
        s0, s1 = cu_list[d], cu_list[d + 1]
        for start in range(s0, s1, WARPDRIVE_CHUNK):
            stop = min(start + WARPDRIVE_CHUNK, s1)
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
        split: bool,
    ) -> torch.Tensor:
        import tvm_ffi

        from ..kda_fused import fused_kda_forward, load_fused_kda_ops

        T_len, H_q, K = q_THK.shape
        H_kv = k_TGK.shape[1]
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
        g_eff_c = torch.empty((T_len, H_kv, K), device=dev, dtype=torch.float32)
        chunk_offsets = torch.empty_like(cu_i32)

        mod = load_fused_kda_ops(dev)
        with tvm_ffi.use_torch_stream():
            mod.kda_fused_fwd_prep(
                q_hat,
                q_inv,
                k_hat,
                k_inv,
                g_eff_c,
                chunk_offsets,
                monitor_smax_GK,
                monitor_sat_count,
                q_c,
                k_c,
                rg_c,
                A_f32,
                dt_f32,
                cu_i32,
                float(lower_bound),
                float(sat_thresh),
                int(gate_mode_id),
            )

        out_THV, work_items, work_count = fused_kda_forward(
            q_hat, k_hat, v_c, g_eff_c, rb_c, cu_i32, scale=scale, split=bool(split)
        )
        with tvm_ffi.use_torch_stream():
            mod.kda_fused_zero_tail_bf16(out_THV, cu_i32)

        # Save compact q_hat/k_hat + tiny work_items (~48 KB) so backward skips
        # split_plan/scan/walk and work_table_kernel completely.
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
            work_items
            if work_items is not None
            else torch.empty(0, device=dev, dtype=torch.int32),
            work_count
            if work_count is not None
            else torch.empty(0, device=dev, dtype=torch.int32),
        )
        ctx.has_saved_work = work_items is not None
        ctx.scale = scale
        ctx.lower_bound = float(lower_bound)
        ctx.gate_mode_id = int(gate_mode_id)
        ctx.split = bool(split)
        ctx.A_log_dtype = A_log_G.dtype
        ctx.dt_bias_dtype = dt_bias_GK.dtype
        return out_THV

    @staticmethod
    @once_differentiable
    def backward(ctx, dout_THV: torch.Tensor):  # pyrefly: ignore[bad-override]
        import tvm_ffi

        from ..kda_fused import fused_kda_backward, load_fused_kda_ops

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
            saved_wi,
            saved_wc,
        ) = ctx.saved_tensors
        T_len, _, K = q_hat.shape
        H_kv = k_hat.shape[1]
        dev = q_hat.device
        dout_c = dout_THV.contiguous()

        g_eff_c = torch.empty((T_len, H_kv, K), device=dev, dtype=torch.float32)

        # RaggedTma in kda_fused never reads grad_out[cu_seqlens[-1]:] (verified bit-exact
        # even with NaNs in inactive tail rows), so pass dout_c directly with zero copy.
        mod = load_fused_kda_ops(dev)
        with tvm_ffi.use_torch_stream():
            mod.kda_fused_bwd_gate_prep(
                g_eff_c,
                rg_c,
                A_f32,
                dt_f32,
                cu_i32,
                chunk_offsets,
                ctx.lower_bound,
                ctx.gate_mode_id,
            )

        dq_hat, dk_hat_h, dv_h, dg_h, drb_h = fused_kda_backward(
            q_hat,
            k_hat,
            v_c,
            dout_c,
            g_eff_c,
            rb_c,
            cu_i32,
            scale=ctx.scale,
            skip_dgate_rev_cumsum=(ctx.gate_mode_id == 1),
            split=ctx.split,
            saved_work_items=saved_wi if ctx.has_saved_work else None,
            saved_work_count=saved_wc if ctx.has_saved_work else None,
        )

        dq = torch.empty_like(q_hat)
        dk = torch.empty_like(k_hat)
        dv = torch.empty_like(v_c)
        drg = torch.empty_like(rg_c)
        drb = torch.empty_like(rb_c)
        dA_log = torch.empty((H_kv,), device=dev, dtype=torch.float32)
        ddt_bias = torch.empty((H_kv, K), device=dev, dtype=torch.float32)

        with tvm_ffi.use_torch_stream():
            mod.kda_fused_bwd_post(
                dq,
                dk,
                dv,
                drg,
                drb,
                dA_log,
                ddt_bias,
                q_hat,
                q_inv,
                k_hat,
                k_inv,
                rg_c,
                A_f32,
                dt_f32,
                dq_hat,
                dk_hat_h,
                dv_h,
                dg_h,
                drb_h,
                cu_i32,
                chunk_offsets,
                ctx.lower_bound,
                ctx.gate_mode_id,
            )
        return (
            dq,
            dk,
            dv,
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
            None,
        )


@spmd.register_local_autograd_function
class _WarpdriveGQAKDAPackedFunction(torch.autograd.Function):
    """Zero-copy packed-QKV fused GQA-KDA reading/writing [T, q+k+v] directly."""

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        qkv_TC: torch.Tensor,
        q_channels: int,
        k_channels: int,
        v_channels: int,
        head_dim: int,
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
        split: bool,
    ) -> torch.Tensor:
        import tvm_ffi

        from ..kda_fused import fused_kda_forward, load_fused_kda_ops

        qkv_c = qkv_TC.contiguous()
        T_len = qkv_c.shape[0]
        H_q = q_channels // head_dim
        H_kv = k_channels // head_dim
        K = head_dim
        V = v_channels // H_kv
        scale = K**-0.5
        dev = qkv_c.device

        rg_c = raw_gate_TGK.contiguous()
        rb_c = raw_beta_TG.contiguous()
        A_f32 = A_log_G.float().contiguous()
        dt_f32 = dt_bias_GK.float().contiguous()
        cu_i32 = cu_seqlens.to(torch.int32).contiguous()

        q_hat = torch.empty((T_len, H_q, K), device=dev, dtype=torch.bfloat16)
        q_inv = torch.empty((T_len, H_q), device=dev, dtype=torch.float32)
        k_hat = torch.empty((T_len, H_kv, K), device=dev, dtype=torch.bfloat16)
        k_inv = torch.empty((T_len, H_kv), device=dev, dtype=torch.float32)
        v_c = torch.empty((T_len, H_kv, V), device=dev, dtype=torch.bfloat16)
        g_eff_c = torch.empty((T_len, H_kv, K), device=dev, dtype=torch.float32)
        chunk_offsets = torch.empty_like(cu_i32)

        mod = load_fused_kda_ops(dev)
        with tvm_ffi.use_torch_stream():
            mod.kda_fused_fwd_prep_packed(
                q_hat,
                q_inv,
                k_hat,
                k_inv,
                v_c,
                g_eff_c,
                chunk_offsets,
                monitor_smax_GK,
                monitor_sat_count,
                qkv_c,
                rg_c,
                A_f32,
                dt_f32,
                cu_i32,
                float(lower_bound),
                float(sat_thresh),
                int(gate_mode_id),
            )

        out_THV, work_items, work_count = fused_kda_forward(
            q_hat, k_hat, v_c, g_eff_c, rb_c, cu_i32, scale=scale, split=bool(split)
        )
        with tvm_ffi.use_torch_stream():
            mod.kda_fused_zero_tail_bf16(out_THV, cu_i32)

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
            work_items
            if work_items is not None
            else torch.empty(0, device=dev, dtype=torch.int32),
            work_count
            if work_count is not None
            else torch.empty(0, device=dev, dtype=torch.int32),
        )
        ctx.has_saved_work = work_items is not None
        ctx.qkv_width = qkv_c.shape[1]
        ctx.scale = scale
        ctx.lower_bound = float(lower_bound)
        ctx.gate_mode_id = int(gate_mode_id)
        ctx.split = bool(split)
        ctx.A_log_dtype = A_log_G.dtype
        ctx.dt_bias_dtype = dt_bias_GK.dtype
        return out_THV

    @staticmethod
    @once_differentiable
    def backward(ctx, dout_THV: torch.Tensor):  # pyrefly: ignore[bad-override]
        import tvm_ffi

        from ..kda_fused import fused_kda_backward, load_fused_kda_ops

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
            saved_wi,
            saved_wc,
        ) = ctx.saved_tensors
        T_len, _, K = q_hat.shape
        H_kv = k_hat.shape[1]
        dev = q_hat.device
        dout_c = dout_THV.contiguous()

        g_eff_c = torch.empty((T_len, H_kv, K), device=dev, dtype=torch.float32)

        mod = load_fused_kda_ops(dev)
        with tvm_ffi.use_torch_stream():
            mod.kda_fused_bwd_gate_prep(
                g_eff_c,
                rg_c,
                A_f32,
                dt_f32,
                cu_i32,
                chunk_offsets,
                ctx.lower_bound,
                ctx.gate_mode_id,
            )

        dq_hat, dk_hat_h, dv_h, dg_h, drb_h = fused_kda_backward(
            q_hat,
            k_hat,
            v_c,
            dout_c,
            g_eff_c,
            rb_c,
            cu_i32,
            scale=ctx.scale,
            skip_dgate_rev_cumsum=(ctx.gate_mode_id == 1),
            split=ctx.split,
            saved_work_items=saved_wi if ctx.has_saved_work else None,
            saved_work_count=saved_wc if ctx.has_saved_work else None,
        )

        dqkv_TC = torch.empty((T_len, ctx.qkv_width), device=dev, dtype=torch.bfloat16)
        drg = torch.empty_like(rg_c)
        drb = torch.empty_like(rb_c)
        dA_log = torch.empty((H_kv,), device=dev, dtype=torch.float32)
        ddt_bias = torch.empty((H_kv, K), device=dev, dtype=torch.float32)

        with tvm_ffi.use_torch_stream():
            mod.kda_fused_bwd_post_packed(
                dqkv_TC,
                drg,
                drb,
                dA_log,
                ddt_bias,
                q_hat,
                q_inv,
                k_hat,
                k_inv,
                rg_c,
                A_f32,
                dt_f32,
                dq_hat,
                dk_hat_h,
                dv_h,
                dg_h,
                drb_h,
                cu_i32,
                chunk_offsets,
                ctx.lower_bound,
                ctx.gate_mode_id,
            )
        return (
            dqkv_TC,
            None,
            None,
            None,
            None,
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
            None,
        )


class WarpdriveGQAKDA(KDAKernel):
    """Blackwell tcgen05+TMEM GQA-KDA recurrence via model-local kda_fused kernels.

    Uses unified BF16 I/O across all layers with FP32 TMEM state accumulators,
    unexpanded GQA gate/value/beta operands, forward->backward split-K work-table
    reuse, native fused CUDA prep/post kernels, zero saved chunk checkpoints, and
    zero-overhead persistent gate-saturation monitor buffers for anchored
    post-step QK-Clip style parameter feedback.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(KDAKernel.Config):
        gate_mode: KDAGateMode = "safe_gate"
        gate_sat_thresh: float | None = None
        split: bool = True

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
        self.split: bool = config.split
        if config.gate_sat_thresh is not None:
            self.gate_sat_thresh = float(config.gate_sat_thresh)
        elif self.gate_mode == "causal_chunk_budget":
            self.gate_sat_thresh = 0.8 * WARPDRIVE_CHUNK * abs(self.lower_bound)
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
                GATE_MONITOR_RESET_VAL,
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
            self._gate_monitor_smax_GK.fill_(GATE_MONITOR_RESET_VAL)
        if self._gate_monitor_sat_count is not None:
            self._gate_monitor_sat_count.zero_()

    def forward_packed_qkv(
        self,
        qkv_TC: torch.Tensor,
        q_channels: int,
        k_channels: int,
        v_channels: int,
        head_dim: int,
        raw_gate_TGK: torch.Tensor,
        raw_beta_TG: torch.Tensor,
        A_log_H: torch.Tensor,
        dt_bias_HK: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            _is_blackwell_cuda(qkv_TC)
            and qkv_TC.dtype == torch.bfloat16
            and head_dim == 128
            and k_channels == v_channels
            and qkv_TC.shape[-1] == q_channels + k_channels + v_channels
            and not torch.are_deterministic_algorithms_enabled()
            and not is_in_batch_invariant_mode()
        ):
            if cu_seqlens is None:
                cu_seqlens = torch.tensor(
                    [0, qkv_TC.shape[0]], dtype=torch.int32, device=qkv_TC.device
                )
            elif cu_seqlens.dtype != torch.int32:
                cu_seqlens = cu_seqlens.to(torch.int32)
            num_kv_heads = k_channels // head_dim
            self._gate_monitor_active_tokens = int(qkv_TC.shape[0])
            smax_buf, sat_buf = self.ensure_monitor_buffers(
                num_kv_heads, head_dim, qkv_TC.device
            )
            gate_mode_id = 0 if self.gate_mode == "safe_gate" else 1
            return _WarpdriveGQAKDAPackedFunction.apply(
                qkv_TC,
                q_channels,
                k_channels,
                v_channels,
                head_dim,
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
                self.split,
            )

        q_TC, k_TC, v_TC = qkv_TC.split([q_channels, k_channels, v_channels], dim=-1)
        return self.forward(
            q_TC.unflatten(-1, (-1, head_dim)).unsqueeze(0),
            k_TC.unflatten(-1, (-1, head_dim)).unsqueeze(0),
            v_TC.unflatten(-1, (-1, head_dim)).unsqueeze(0),
            raw_gate_TGK.unsqueeze(0),
            raw_beta_TG.unsqueeze(0),
            A_log_H,
            dt_bias_HK,
            cu_seqlens=cu_seqlens,
        ).squeeze(0)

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
                self.split,
            )
            return out_THV.unsqueeze(0)

        if self.gate_mode == "causal_chunk_budget":
            budget = WARPDRIVE_CHUNK * abs(self.lower_bound)
            gate_eff, smax_val = reference_causal_chunk_budget_gate(
                raw_gate_TGK, A_log_H, dt_bias_HK, cu_seqlens, budget
            )
            with torch.no_grad():
                torch.maximum(smax_buf, smax_val, out=smax_buf)
            return reference_wy_gqa_kda_precomputed_gate(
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


def reference_wy_gqa_kda_precomputed_gate(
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
