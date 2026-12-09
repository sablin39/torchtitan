# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Blackwell tvm_ffi / CUTLASS kernels and GQA-KDA modules for KDA MoE."""

from __future__ import annotations

import fcntl
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import spmd_types as spmd
import torch
import torch.nn.functional as F
import torch_remat as remat
from torch import nn
from torch.autograd.function import once_differentiable
from torch.distributed.tensor import DTensor

from torchtitan.distributed.batch_invariant import is_in_batch_invariant_mode
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import spmd_mesh_group
from torchtitan.models.base.module import Module
from torchtitan.models.common.activation import Sigmoid, SiTUGLU
from torchtitan.models.common.attention.attention import local_head_split
from torchtitan.models.common.attention.kda import InnerKDA, KDA, KDAKernel
from torchtitan.models.common.attention.linear_attention import LinearAttentionMetadata
from torchtitan.models.common.attn_gym import (
    causal_conv1d,
    ContextParallelRouting,
    is_missing_kernel,
)
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.linear import Linear, maybe_gather_tp_input
from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear
from torchtitan.models.common.linear.inplace_wgrad_accum import (
    running_grad,
    uses_inplace_wgrad_accum,
)
from torchtitan.models.common.moe import QuantileBalancedTopKRouter
from torchtitan.models.common.norm import GatedRMSNorm

# Shape suffix legend:
#   T = packed tokens, D = model dimension, C = projection channels,
#   H = query heads, G = key/value head groups, K = query/key head dimension,
#   V = value head dimension, W = convolution kernel width,
#   E = routed experts, R = top_k experts per token, F = FFN hidden dimension,
#   P = HiMidLo BF16 gradient pieces.

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_CUTLASS_ROOT = Path(__file__).resolve().parents[3] / "third_party" / "cutlass"
_CSRC_HEADERS = (
    "common.cuh",
    "mxfp8_common.cuh",
)
_CSRC_SOURCES = (
    "short_conv_and_norm.cu",
    "quantile_router.cu",
    "ffn_dual_situ.cu",
    "kda_wy_gqa.cu",
    "mxfp8_ce.cu",
    "mxfp8_epilogues.cu",
    "moe_dispatch.cu",
)
_NATIVE_MOD_CACHE: dict[tuple[int, int], Any] = {}
_WY_CKPT_CHUNK = 16
_L2_NORM_EPS = 1e-6


def _is_blackwell_cuda(tensor: torch.Tensor) -> bool:
    if not tensor.is_cuda:
        return False
    major, _ = torch.cuda.get_device_capability(tensor.device)
    return major == 10 and not is_in_batch_invariant_mode()


def load_native_kernels(device: torch.device | None = None) -> Any:
    """Build (under a cross-process file lock) and load the tvm_ffi extension."""
    import tvm_ffi
    import tvm_ffi.cpp

    major, minor = torch.cuda.get_device_capability(device)
    key = (major, minor)
    cached = _NATIVE_MOD_CACHE.get(key)
    if cached is not None:
        return cached

    hasher = hashlib.sha256()
    for fname in (*_CSRC_HEADERS, *_CSRC_SOURCES):
        hasher.update((_CSRC_DIR / fname).read_bytes())
    digest = hasher.hexdigest()[:12]

    arch_str = f"{major}.{minor}a"
    gencode = f"compute_{major}{minor}a,code=sm_{major}{minor}a"
    cache_base = Path(
        os.environ.get(
            "TORCH_EXTENSIONS_DIR",
            Path.home() / ".cache" / "torchtitan_kda_moe_native",
        )
    )
    build_dir = cache_base / f"sm{major}{minor}a_{digest}"
    build_dir.mkdir(parents=True, exist_ok=True)
    lock_path = build_dir / ".build.lock"

    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    os.environ.setdefault("TVM_FFI_CUDA_ARCH_LIST", arch_str)

    with open(lock_path, "w") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            lib_path = tvm_ffi.cpp.build(
                name="kda_moe_native",
                sources=[str(_CSRC_DIR / src) for src in _CSRC_SOURCES],
                build_directory=str(build_dir),
                backend="cuda",
                extra_include_paths=[
                    str(_CSRC_DIR),
                    str(_CUTLASS_ROOT / "include"),
                    str(_CUTLASS_ROOT / "tools" / "util" / "include"),
                ],
                extra_cuda_cflags=[
                    "-O3",
                    "-lineinfo",
                    "--expt-relaxed-constexpr",
                    f"-gencode=arch={gencode}",
                ],
                extra_ldflags=["-lcuda"],
            )
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    mod = tvm_ffi.load_module(str(lib_path))
    _NATIVE_MOD_CACHE[key] = mod
    return mod


# ============================================================================
# 1. Implicit-GEMM Varlen ShortConv (W = 4 + SiLU)
# ============================================================================


@spmd.register_local_autograd_function
class _NativeShortConvFunction(torch.autograd.Function):
    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        x_TC: torch.Tensor,
        weight_CW: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        import tvm_ffi

        x_contig = x_TC.contiguous()
        w_contig = weight_CW.contiguous()
        cu_i32 = cu_seqlens.to(torch.int32).contiguous()
        out_TC = torch.empty_like(x_contig)
        mod = load_native_kernels(x_contig.device)
        with tvm_ffi.use_torch_stream():
            mod.kda_short_conv_fwd(out_TC, x_contig, w_contig, cu_i32)
        ctx.save_for_backward(x_contig, w_contig, cu_i32)
        return out_TC

    @staticmethod
    @once_differentiable
    def backward(ctx, dout_TC: torch.Tensor):  # pyrefly: ignore[bad-override]
        import tvm_ffi

        x_TC, weight_CW, cu_i32 = ctx.saved_tensors
        dout_contig = dout_TC.contiguous()
        dx_TC = torch.empty_like(x_TC)
        dweight_f32 = torch.empty(
            weight_CW.shape, device=x_TC.device, dtype=torch.float32
        )
        mod = load_native_kernels(x_TC.device)
        with tvm_ffi.use_torch_stream():
            mod.kda_short_conv_bwd(
                dx_TC, dweight_f32, x_TC, weight_CW, dout_contig, cu_i32
            )
        return dx_TC, dweight_f32.to(weight_CW.dtype), None


def _reference_short_conv(
    x_TC: torch.Tensor,
    weight_CW: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
) -> torch.Tensor:
    T, C = x_TC.shape
    W = weight_CW.shape[1]
    if cu_seqlens is None:
        cu_list = [0, T]
    else:
        cu_list = cu_seqlens.tolist()
    out_TC = torch.zeros_like(x_TC)
    w_C1W = weight_CW.unsqueeze(1).float()
    for d in range(len(cu_list) - 1):
        s0, s1 = cu_list[d], cu_list[d + 1]
        if s0 >= s1:
            continue
        seg_1CT = x_TC[s0:s1].float().transpose(0, 1).unsqueeze(0)
        padded_1CT = F.pad(seg_1CT, (W - 1, 0))
        conv_1CT = F.conv1d(padded_1CT, w_C1W, groups=C)
        out_TC[s0:s1] = F.silu(conv_1CT).squeeze(0).transpose(0, 1).to(x_TC.dtype)
    return out_TC


# ============================================================================
# 2. Chunked WY State-Shared GQA-KDA Kernel + GroupedKDA Modules
# ============================================================================


@spmd.register_local_autograd_function
class _NativeWYKDAFunction(torch.autograd.Function):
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
        lower_bound: float,
    ) -> torch.Tensor:
        import tvm_ffi

        q_c = q_THK.contiguous()
        k_c = k_TGK.contiguous()
        v_c = v_TGV.contiguous()
        rg_c = raw_gate_TGK.contiguous()
        rb_c = raw_beta_TG.contiguous()
        alog_f32 = A_log_G.float().contiguous()
        dtb_f32 = dt_bias_GK.float().contiguous()
        cu_i32 = cu_seqlens.to(torch.int32).contiguous()

        T, _, K = q_c.shape
        G_heads = k_c.shape[1]
        num_docs = cu_i32.shape[0] - 1

        lens = torch.clamp(cu_i32[1:] - cu_i32[:-1], min=0)
        n_chunks = (lens + (_WY_CKPT_CHUNK - 1)) // _WY_CKPT_CHUNK
        chunk_offsets = torch.zeros_like(cu_i32)
        chunk_offsets[1:] = torch.cumsum(n_chunks, dim=0)

        # Static upper bound on 16-token chunks avoids any GPU->CPU .item() sync!
        max_chunks = max(1, (T // _WY_CKPT_CHUNK) + num_docs)
        s_ckpt = torch.empty(
            max_chunks, G_heads, K, K, device=q_c.device, dtype=torch.bfloat16
        )
        out_THV = torch.empty_like(q_c)
        scale = K**-0.5

        mod = load_native_kernels(q_c.device)
        with tvm_ffi.use_torch_stream():
            mod.kda_wy_gqa_fwd(
                out_THV,
                s_ckpt,
                q_c,
                k_c,
                v_c,
                rg_c,
                rb_c,
                alog_f32,
                dtb_f32,
                cu_i32,
                chunk_offsets,
                scale,
                lower_bound,
            )

        ctx.save_for_backward(
            q_c,
            k_c,
            v_c,
            rg_c,
            rb_c,
            alog_f32,
            dtb_f32,
            s_ckpt,
            cu_i32,
            chunk_offsets,
        )
        ctx.scale = scale
        ctx.lower_bound = lower_bound
        ctx.alog_dtype = A_log_G.dtype
        ctx.dtb_dtype = dt_bias_GK.dtype
        return out_THV

    @staticmethod
    @once_differentiable
    def backward(ctx, dout_THV: torch.Tensor):  # pyrefly: ignore[bad-override]
        import tvm_ffi

        (
            q_c,
            k_c,
            v_c,
            rg_c,
            rb_c,
            alog_f32,
            dtb_f32,
            s_ckpt,
            cu_i32,
            chunk_offsets,
        ) = ctx.saved_tensors
        dout_c = dout_THV.contiguous()

        dq_THK = torch.empty_like(q_c)
        dk_TGK = torch.empty_like(k_c)
        dv_TGV = torch.empty_like(v_c)
        drg_TGK = torch.empty_like(rg_c)
        drb_TG = torch.empty_like(rb_c)
        dalog_G = torch.empty_like(alog_f32)
        ddtb_GK = torch.empty_like(dtb_f32)

        mod = load_native_kernels(q_c.device)
        with tvm_ffi.use_torch_stream():
            mod.kda_wy_gqa_bwd(
                dq_THK,
                dk_TGK,
                dv_TGV,
                drg_TGK,
                drb_TG,
                dalog_G,
                ddtb_GK,
                q_c,
                k_c,
                v_c,
                rg_c,
                rb_c,
                alog_f32,
                dtb_f32,
                dout_c,
                s_ckpt,
                cu_i32,
                chunk_offsets,
                ctx.scale,
                ctx.lower_bound,
            )

        return (
            dq_THK,
            dk_TGK,
            dv_TGV,
            drg_TGK,
            drb_TG,
            dalog_G.to(ctx.alog_dtype),
            ddtb_GK.to(ctx.dtb_dtype),
            None,
            None,
        )


def _reference_wy_gqa_kda(
    q_THK: torch.Tensor,
    k_TGK: torch.Tensor,
    v_TGV: torch.Tensor,
    raw_gate_TGK: torch.Tensor,
    raw_beta_TG: torch.Tensor,
    A_log_G: torch.Tensor,
    dt_bias_GK: torch.Tensor,
    cu_seqlens: torch.Tensor,
    lower_bound: float,
) -> torch.Tensor:
    T, H, K = q_THK.shape
    G_heads = k_TGK.shape[1]
    group_size = H // G_heads
    scale = K**-0.5

    qf = q_THK.float()
    kf = k_TGK.float()
    vf = v_TGV.float()
    q_hat = (
        qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + _L2_NORM_EPS) * scale
    ).view(T, G_heads, group_size, K)
    k_hat = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + _L2_NORM_EPS)
    amp = A_log_G.float().exp().view(1, G_heads, 1)
    gate = lower_bound * torch.sigmoid(
        amp * (raw_gate_TGK.float() + dt_bias_GK.float().unsqueeze(0))
    )
    beta = torch.sigmoid(raw_beta_TG.float())

    out_f32 = torch.zeros(
        T, G_heads, group_size, K, device=q_THK.device, dtype=torch.float32
    )
    cu_list = cu_seqlens.tolist()
    for d in range(len(cu_list) - 1):
        s0, s1 = cu_list[d], cu_list[d + 1]
        if s0 >= s1:
            continue
        state = torch.zeros(G_heads, K, K, device=q_THK.device, dtype=torch.float32)
        for t in range(s0, s1):
            s_tilde = state * torch.exp(gate[t]).unsqueeze(-1)
            kt = k_hat[t]
            ut = beta[t].unsqueeze(-1) * (
                vf[t] - torch.einsum("gk,gkv->gv", kt, s_tilde)
            )
            state = s_tilde + kt.unsqueeze(-1) * ut.unsqueeze(-2)
            out_f32[t] = torch.einsum("grk,gkv->grv", q_hat[t], state)
    return out_f32.reshape(T, H, K).to(q_THK.dtype)


class NativeWYKDA(Module):
    """Blackwell Chunked WY State-Shared GQA-KDA recurrence kernel."""

    @dataclass(kw_only=True, slots=True)
    class Config(KDAKernel.Config):
        pass

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.lower_bound = config.lower_bound

    def forward(
        self,
        q_1THK: torch.Tensor,
        k_1TGK: torch.Tensor,
        v_1TGV: torch.Tensor,
        raw_gate_1TGK: torch.Tensor,
        raw_beta_1TG: torch.Tensor,
        A_log_G: torch.Tensor,
        dt_bias_GK: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q_THK = q_1THK.squeeze(0)
        k_TGK = k_1TGK.squeeze(0)
        v_TGV = v_1TGV.squeeze(0)
        raw_gate_TGK = raw_gate_1TGK.squeeze(0)
        raw_beta_TG = raw_beta_1TG.squeeze(0)

        if cu_seqlens is None:
            cu_seqlens = torch.tensor(
                [0, q_THK.shape[0]], dtype=torch.int32, device=q_THK.device
            )
        elif cu_seqlens.dtype != torch.int32:
            cu_seqlens = cu_seqlens.to(torch.int32)

        group_size = q_THK.shape[1] // k_TGK.shape[1]
        if (
            _is_blackwell_cuda(q_THK)
            and q_THK.dtype == torch.bfloat16
            and group_size in (1, 2, 4, 8)
        ):
            out_THV = _NativeWYKDAFunction.apply(
                q_THK,
                k_TGK,
                v_TGV,
                raw_gate_TGK,
                raw_beta_TG,
                A_log_G,
                dt_bias_GK,
                cu_seqlens,
                self.lower_bound,
            )
            return out_THV.unsqueeze(0)

        return _reference_wy_gqa_kda(
            q_THK,
            k_TGK,
            v_TGV,
            raw_gate_TGK,
            raw_beta_TG,
            A_log_G,
            dt_bias_GK,
            cu_seqlens,
            self.lower_bound,
        ).unsqueeze(0)


class GroupedInnerKDA(InnerKDA):
    """InnerKDA generalized for GQA head grouping and native W=4 ShortConv."""

    @dataclass(kw_only=True, slots=True)
    class Config(InnerKDA.Config):
        pass

    def __init__(self, config: Config) -> None:
        Module.__init__(self)
        self.head_dim = config.head_dim
        self.kernel = config.kernel.build()

    def run_stages(
        self,
        query_TC: torch.Tensor,
        key_TC: torch.Tensor,
        value_TC: torch.Tensor,
        raw_gate_THK: torch.Tensor,
        raw_beta_TH: torch.Tensor,
        conv_q_weight_C1W: torch.Tensor,
        conv_k_weight_C1W: torch.Tensor,
        conv_v_weight_C1W: torch.Tensor,
        A_log_H: torch.Tensor,
        dt_bias_HK: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor | None,
        routing: ContextParallelRouting | None,
    ) -> torch.Tensor:
        raw_gate_1TGK = raw_gate_THK.unsqueeze(0)
        raw_beta_1TG = raw_beta_TH.unsqueeze(0)
        q_channels = query_TC.shape[-1]
        k_channels = key_TC.shape[-1]
        v_channels = value_TC.shape[-1]

        mixed_qkv_1TC = torch.cat((query_TC, key_TC, value_TC), dim=-1).unsqueeze(0)
        conv_weight_C1W = torch.cat(
            (conv_q_weight_C1W, conv_k_weight_C1W, conv_v_weight_C1W),
            dim=0,
        )
        conv_output_1TC = self.short_convolution(
            mixed_qkv_1TC,
            conv_weight_C1W,
            cu_seqlens=cu_seqlens,
            routing=routing,
        )

        q_1TC, k_1TC, v_1TC = conv_output_1TC.split(
            [q_channels, k_channels, v_channels], dim=-1
        )
        q_1THK = q_1TC.unflatten(-1, (-1, self.head_dim))
        k_1TGK = k_1TC.unflatten(-1, (-1, self.head_dim))
        v_1TGV = v_1TC.unflatten(-1, (-1, self.head_dim))
        output_1THV = self.kda_core(
            q_1THK,
            k_1TGK,
            v_1TGV,
            raw_gate_1TGK,
            raw_beta_1TG,
            A_log_H,
            dt_bias_HK,
            cu_seqlens=cu_seqlens,
            routing=routing,
        )
        return output_1THV.squeeze(0)

    def forward_packed_qkv(
        self,
        mixed_qkv_TC: torch.Tensor,
        q_channels: int,
        k_channels: int,
        v_channels: int,
        raw_gate_TGK: torch.Tensor,
        raw_beta_TG: torch.Tensor,
        conv_q_weight_C1W: torch.Tensor,
        conv_k_weight_C1W: torch.Tensor,
        conv_v_weight_C1W: torch.Tensor,
        A_log_G: torch.Tensor,
        dt_bias_GK: torch.Tensor,
        *,
        attention_metadata: LinearAttentionMetadata | None = None,
    ) -> torch.Tensor:
        """Zero-copy fast path accepting already-contiguous packed [q, k, v]."""
        cu_seqlens = (
            attention_metadata.varlen.cu_seq_q
            if attention_metadata is not None and attention_metadata.varlen is not None
            else None
        )
        conv_weight_C1W = torch.cat(
            (conv_q_weight_C1W, conv_k_weight_C1W, conv_v_weight_C1W),
            dim=0,
        )
        conv_output_1TC = self.short_convolution(
            mixed_qkv_TC.unsqueeze(0),
            conv_weight_C1W,
            cu_seqlens=cu_seqlens,
            routing=None,
        )
        if hasattr(self.kernel, "forward_packed_qkv"):
            return self.kernel.forward_packed_qkv(
                conv_output_1TC.squeeze(0),
                q_channels,
                k_channels,
                v_channels,
                self.head_dim,
                raw_gate_TGK,
                raw_beta_TG,
                A_log_G,
                dt_bias_GK,
                cu_seqlens=cu_seqlens,
            )
        q_1TC, k_1TC, v_1TC = conv_output_1TC.split(
            [q_channels, k_channels, v_channels], dim=-1
        )
        output_1THV = self.kda_core(
            q_1TC.unflatten(-1, (-1, self.head_dim)),
            k_1TC.unflatten(-1, (-1, self.head_dim)),
            v_1TC.unflatten(-1, (-1, self.head_dim)),
            raw_gate_TGK.unsqueeze(0),
            raw_beta_TG.unsqueeze(0),
            A_log_G,
            dt_bias_GK,
            cu_seqlens=cu_seqlens,
            routing=None,
        )
        return output_1THV.squeeze(0)

    def short_convolution(
        self,
        qkv_1TC: torch.Tensor,
        conv_weight_C1W: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        *,
        cu_seqlens: torch.Tensor | None,
        routing: ContextParallelRouting | None,
    ) -> torch.Tensor:
        del routing
        channels = qkv_1TC.shape[-1]
        weight_CW = conv_weight_C1W[:, 0]
        if (
            initial_state is None
            and _is_blackwell_cuda(qkv_1TC)
            and qkv_1TC.dtype == torch.bfloat16
            and weight_CW.shape[1] == 4
            and channels % 4 == 0
        ):
            # Attention Gym's CuTe ShortConv hits 3.5 TB/s when C % 512 == 0,
            # while our register-pipeline kernel avoids its 2.5x unaligned cliff.
            if channels % 512 == 0 and not is_missing_kernel(causal_conv1d):
                out_1TC = causal_conv1d(
                    qkv_1TC,
                    weight_CW,
                    activation="silu",
                    cu_seqlens=cu_seqlens,
                    initial_state=None,
                )
                assert isinstance(out_1TC, torch.Tensor)
                return out_1TC
            if cu_seqlens is None:
                cu_seqlens = torch.tensor(
                    [0, qkv_1TC.shape[1]], dtype=torch.int32, device=qkv_1TC.device
                )
            return _NativeShortConvFunction.apply(
                qkv_1TC.squeeze(0), weight_CW, cu_seqlens
            ).unsqueeze(0)

        if qkv_1TC.is_cuda and not is_missing_kernel(causal_conv1d):
            out_1TC = causal_conv1d(
                qkv_1TC,
                weight_CW,
                activation="silu",
                cu_seqlens=cu_seqlens,
                initial_state=initial_state,
            )
            assert isinstance(out_1TC, torch.Tensor)
            return out_1TC

        return _reference_short_conv(
            qkv_1TC.squeeze(0), weight_CW, cu_seqlens
        ).unsqueeze(0)


class GroupedKDA(KDA):
    """State-shared GQA Kimi Delta Attention with num_kv_heads <= n_heads."""

    @dataclass(kw_only=True, slots=True)
    class Config(KDA.Config):
        num_kv_heads: int

        def __post_init__(self) -> None:
            KDA.Config.__post_init__(self)
            if self.num_kv_heads < 1:
                raise ValueError(
                    f"num_kv_heads must be positive, got {self.num_kv_heads}"
                )
            if self.n_heads % self.num_kv_heads != 0:
                raise ValueError(
                    f"n_heads ({self.n_heads}) must be divisible by "
                    f"num_kv_heads ({self.num_kv_heads})"
                )

        def flops(self, positions: torch.Tensor) -> int:
            # State recurrence (2 * K * V) runs on num_kv_heads states; query
            # readout (K * V) runs on n_heads. Factor 6 matches delta_rule_flops_per_token.
            k = self.head_dim
            v = self.head_dim
            flops_per_token = 6 * (2 * self.num_kv_heads + self.n_heads) * k * v
            return positions.numel() * flops_per_token

    def __init__(self, config: Config) -> None:
        Module.__init__(self)
        self.n_heads = config.n_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim

        self.q_proj = config.q_proj.build()
        self.k_proj = config.k_proj.build()
        self.v_proj = config.v_proj.build()
        self.q_conv = config.q_conv.build()
        self.k_conv = config.k_conv.build()
        self.v_conv = config.v_conv.build()
        self.forget_a = config.forget_a.build()
        self.forget_b = config.forget_b.build()
        self.beta = config.beta.build()
        self.output_gate = config.output_gate.build()
        self.inner_attention = config.inner_attention.build()
        self.output_norm = config.output_norm.build()
        self.output_proj = config.output_proj.build()

        self.A_log = nn.Parameter(torch.empty(config.num_kv_heads))
        self.dt_bias = nn.Parameter(torch.empty(config.num_kv_heads, config.head_dim))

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

        raw_gate_TGK = local_head_split(
            self.forget_b(self.forget_a(x_TD)),
            self.head_dim,
            cp_shard_dim=0,
        )
        raw_beta_TG = self.beta(x_TD)
        out_THV = remat.region(
            self.inner_attention,
            self.remat_region_name("inner_attention"),
            recompute=self.remat_should_recompute("inner_attention"),
        )(
            self.q_proj(x_TD),
            self.k_proj(x_TD),
            self.v_proj(x_TD),
            raw_gate_TGK,
            raw_beta_TG,
            self.q_conv.weight,
            self.k_conv.weight,
            self.v_conv.weight,
            self.A_log,
            self.dt_bias,
            attention_metadata=attention_metadata,
        )

        output_gate_THV = local_head_split(
            self.output_gate(x_TD), self.head_dim, cp_shard_dim=0
        )
        remat.recompute_needs_tensor(out_THV, output_gate_THV)
        return self.output_proj(self.output_norm(out_THV, output_gate_THV).flatten(-2))


# ============================================================================
# 2b. Vectorized BF16x8 GatedRMSNorm (dim = 128) + Persistent Backward
# ============================================================================


@spmd.register_local_autograd_function
class _NativeGatedRMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        input_THV: torch.Tensor,
        gate_THV: torch.Tensor,
        weight_V: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        import tvm_ffi

        lead_shape = input_THV.shape[:-1]
        x_2d = input_THV.contiguous().view(-1, 128)
        g_2d = gate_THV.contiguous().view(-1, 128)
        w_1d = weight_V.contiguous()
        out_2d = torch.empty_like(x_2d)
        inv_rms = torch.empty(x_2d.shape[0], device=x_2d.device, dtype=torch.float32)

        mod = load_native_kernels(x_2d.device)
        with tvm_ffi.use_torch_stream():
            mod.kda_gated_rms_norm_fwd(out_2d, inv_rms, x_2d, g_2d, w_1d, float(eps))

        ctx.save_for_backward(x_2d, g_2d, w_1d, inv_rms)
        ctx.lead_shape = lead_shape
        return out_2d.view(*lead_shape, 128)

    @staticmethod
    @once_differentiable
    def backward(ctx, dout_THV: torch.Tensor):  # pyrefly: ignore[bad-override]
        import tvm_ffi

        x_2d, g_2d, w_1d, inv_rms = ctx.saved_tensors
        dout_2d = dout_THV.contiguous().view(-1, 128)
        dx_2d = torch.empty_like(x_2d)
        dg_2d = torch.empty_like(g_2d)
        dw_bf16 = torch.empty_like(w_1d)
        dw_partials = torch.empty(512, 128, device=x_2d.device, dtype=torch.float32)

        mod = load_native_kernels(x_2d.device)
        with tvm_ffi.use_torch_stream():
            mod.kda_gated_rms_norm_bwd(
                dx_2d,
                dg_2d,
                dw_bf16,
                dw_partials,
                x_2d,
                g_2d,
                w_1d,
                dout_2d,
                inv_rms,
            )
        return (
            dx_2d.view(*ctx.lead_shape, 128),
            dg_2d.view(*ctx.lead_shape, 128),
            dw_bf16,
            None,
        )


class NativeGatedRMSNorm(GatedRMSNorm):
    """Vectorized BF16x8 dim=128 GatedRMSNorm with persistent single-launch backward."""

    @dataclass(kw_only=True, slots=True)
    class Config(GatedRMSNorm.Config):
        pass

    def forward(self, input: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        if (
            isinstance(self.activation_fn, Sigmoid)
            and not isinstance(input, DTensor)
            and not isinstance(gate, DTensor)
            and not isinstance(weight, DTensor)
            and _is_blackwell_cuda(input)
            and input.dtype == gate.dtype == weight.dtype == torch.bfloat16
            and input.shape == gate.shape
            and input.shape[-1] == 128
            and input.numel() > 0
        ):
            return _NativeGatedRMSNormFunction.apply(input, gate, weight, self.eps)
        return super().forward(input, gate)


# ============================================================================
# 3. Vectorized Split-Half SiTUGLU + CUTLASS SM100 Fused Shared-Expert FFN
# ============================================================================


@spmd.register_local_autograd_function
class _NativeSiTUGLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        gate_up_T2F: torch.Tensor,
        beta: float,
        linear_beta: float | None,
    ) -> torch.Tensor:
        import tvm_ffi

        lead_shape = gate_up_T2F.shape[:-2]
        F_dim = gate_up_T2F.shape[-1]
        gu_2d = gate_up_T2F.contiguous().view(-1, 2 * F_dim)
        out_2d = torch.empty(
            gu_2d.shape[0], F_dim, device=gu_2d.device, dtype=gu_2d.dtype
        )
        has_lb = 1 if linear_beta is not None else 0
        lb_val = float(linear_beta) if linear_beta is not None else 1.0

        mod = load_native_kernels(gu_2d.device)
        with tvm_ffi.use_torch_stream():
            mod.kda_situ_glu_fwd(out_2d, gu_2d, float(beta), lb_val, has_lb)

        ctx.save_for_backward(gu_2d)
        ctx.lead_shape = lead_shape
        ctx.F_dim = F_dim
        ctx.beta = float(beta)
        ctx.lb_val = lb_val
        ctx.has_lb = has_lb
        return out_2d.view(*lead_shape, F_dim)

    @staticmethod
    @once_differentiable
    def backward(ctx, dout_TF: torch.Tensor):  # pyrefly: ignore[bad-override]
        import tvm_ffi

        (gu_2d,) = ctx.saved_tensors
        dout_2d = dout_TF.contiguous().view(-1, ctx.F_dim)
        dgu_2d = torch.empty_like(gu_2d)
        mod = load_native_kernels(gu_2d.device)
        with tvm_ffi.use_torch_stream():
            mod.kda_situ_glu_bwd(
                dgu_2d, gu_2d, dout_2d, ctx.beta, ctx.lb_val, ctx.has_lb
            )
        return dgu_2d.view(*ctx.lead_shape, 2, ctx.F_dim), None, None


class NativeSiTUGLU(SiTUGLU):
    """Vectorized BF16x8 split-half SiTUGLU safe on ragged routed-expert rows."""

    @dataclass(kw_only=True, slots=True)
    class Config(SiTUGLU.Config):
        pass

    def __call__(
        self, gate_up: torch.Tensor, *, offsets: torch.Tensor | None = None
    ) -> torch.Tensor:
        if (
            not isinstance(gate_up, DTensor)
            and _is_blackwell_cuda(gate_up)
            and gate_up.dtype == torch.bfloat16
            and gate_up.shape[-2] == 2
            and gate_up.shape[-1] % 8 == 0
            and gate_up.numel() > 0
        ):
            return _NativeSiTUGLUFunction.apply(gate_up, self.beta, self.linear_beta)
        return super().__call__(gate_up, offsets=offsets)


@spmd.register_local_autograd_function
class _CutlassSm100SiTUGLUW2Function(torch.autograd.Function):
    """Fuse SiTUGLU(gate_up) -> w2 with CUTLASS SM100 2-SM W2_DGRAD + dSiTUGLU."""

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        gate_up_T2F: torch.Tensor,
        w2_weight_DF: torch.Tensor,
        beta: float,
        linear_beta: float | None,
        inplace_wgrad: bool,
    ) -> torch.Tensor:
        import tvm_ffi

        lead_shape = gate_up_T2F.shape[:-2]
        F_dim = gate_up_T2F.shape[-1]
        gu_2d = gate_up_T2F.contiguous().view(-1, 2 * F_dim)
        hidden_2d = torch.empty(
            gu_2d.shape[0], F_dim, device=gu_2d.device, dtype=gu_2d.dtype
        )
        has_lb = 1 if linear_beta is not None else 0
        lb_val = float(linear_beta) if linear_beta is not None else 1.0

        mod = load_native_kernels(gu_2d.device)
        with tvm_ffi.use_torch_stream():
            mod.kda_situ_glu_fwd(hidden_2d, gu_2d, float(beta), lb_val, has_lb)

        w2_2d = w2_weight_DF.flatten(0, -2)
        out_2d = torch.mm(hidden_2d, w2_2d.T)

        ctx.save_for_backward(gu_2d, hidden_2d, w2_2d)
        ctx.w2_param = w2_weight_DF if inplace_wgrad else None
        ctx.w2_shape = w2_weight_DF.shape
        ctx.lead_shape = lead_shape
        ctx.F_dim = F_dim
        ctx.beta = float(beta)
        ctx.lb_val = lb_val
        ctx.has_lb = has_lb
        return out_2d.view(*lead_shape, w2_2d.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, dout_TD: torch.Tensor):  # pyrefly: ignore[bad-override]
        import tvm_ffi

        gu_2d, hidden_2d, w2_2d = ctx.saved_tensors
        needs_dgu, needs_dw2, _, _, _ = ctx.needs_input_grad
        dout_2d = dout_TD.contiguous().view(-1, w2_2d.shape[0])

        dgu_out = None
        if needs_dgu:
            dgu_2d = torch.empty_like(gu_2d)
            mod = load_native_kernels(gu_2d.device)
            with tvm_ffi.use_torch_stream():
                mod.kda_w2_dgrad_dsitu(
                    dgu_2d, dout_2d, w2_2d, gu_2d, ctx.beta, ctx.lb_val, ctx.has_lb
                )
            dgu_out = dgu_2d.view(*ctx.lead_shape, 2, ctx.F_dim)

        dw2_out = None
        if needs_dw2:
            w2_param = ctx.w2_param
            grad = running_grad(w2_param)
            if grad is None:
                grad_dtype = (
                    getattr(w2_param, "grad_dtype", None)
                    if w2_param is not None
                    else None
                )
                if grad_dtype is None or grad_dtype == hidden_2d.dtype:
                    dw2_out = torch.mm(dout_2d.T, hidden_2d)
                else:
                    dw2_out = torch.mm(dout_2d.T, hidden_2d, out_dtype=grad_dtype)
                dw2_out = dw2_out.view(ctx.w2_shape)
            else:
                grad_2d = grad.view(-1, grad.shape[-1])
                if grad.dtype == hidden_2d.dtype:
                    torch.addmm(grad_2d, dout_2d.T, hidden_2d, out=grad_2d)
                else:
                    torch.addmm(
                        grad_2d,
                        dout_2d.T,
                        hidden_2d,
                        out_dtype=grad.dtype,
                        out=grad_2d,
                    )
                assert w2_param is not None
                w2_param.grad = None
                dw2_out = grad

        return dgu_out, dw2_out, None, None, None


class NativeDenseFeedForward(DenseFeedForward):
    """Shared-expert FFN with CUTLASS SM100 2-SM fused W2_DGRAD + dSiTUGLU."""

    @dataclass(kw_only=True, slots=True)
    class Config(DenseFeedForward.Config):
        pass

    def _fused_act_w2(
        self,
        gate_up_T2F: torch.Tensor,
        w2_weight_DF: torch.Tensor,
    ) -> torch.Tensor:
        assert isinstance(self.activation_fn, SiTUGLU)
        return _CutlassSm100SiTUGLUW2Function.apply(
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
        if (
            type(self.w2) is Linear
            and spmd_mesh_group(MeshAxisName.TP) is None
            and isinstance(self.activation_fn, SiTUGLU)
            and w2_bias is None
            and not isinstance(x, DTensor)
            and not isinstance(w2_weight, DTensor)
            and _is_blackwell_cuda(x)
            and x.dtype == torch.bfloat16
            and w2_weight.dtype == torch.bfloat16
            and w2_weight.shape[-1] % 8 == 0
            and w2_weight.shape[0] % 8 == 0
            and x.numel() > 0
        ):
            gate_up_T2F = self.w13(x)
            remat.recompute_needs_tensor(gate_up_T2F)
            return remat.region(
                self._fused_act_w2,
                self.w2.remat_region_name("linear"),
                recompute=self.w2.remat_should_recompute("linear"),
            )(gate_up_T2F, w2_weight)
        return super().forward(x)


# ============================================================================
# 4. Fused Warp-Register QuantileBalancedTopKRouter + Stacked HiMidLoLinear
# ============================================================================


def _upcast_bf16_to_fp32(tensor_bf16: torch.Tensor) -> torch.Tensor:
    return (tensor_bf16.view(torch.int16).to(torch.int32) << 16).view(torch.float32)


def _split_fp32_to_bf16_pieces(x_TE: torch.Tensor, num_pieces: int) -> torch.Tensor:
    """Split FP32 grad_output [T, E] into stacked BF16 pieces [T, num_pieces * E]."""
    hi = x_TE.to(torch.bfloat16)
    rem1 = x_TE - _upcast_bf16_to_fp32(hi)
    if num_pieces == 2:
        return torch.cat((hi, rem1.to(torch.bfloat16)), dim=1)
    mid = rem1.to(torch.bfloat16)
    lo = (rem1 - _upcast_bf16_to_fp32(mid)).to(torch.bfloat16)
    return torch.cat((hi, mid, lo), dim=1)


@spmd.register_local_autograd_function
class _StackedHiMidLoFunction(torch.autograd.Function):
    """Single-GEMM [P*E, T] @ [T, D] narrow backward for router HiMidLoLinear."""

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        input_TD: torch.Tensor,
        weight: torch.Tensor,
        num_pieces: int,
        dx_slot: list[torch.Tensor | None] | None = None,
    ) -> torch.Tensor:
        weight_OD = weight.flatten(0, -2)
        ctx.weight_shape = weight.shape
        ctx.use_bf16_gemm = (
            input_TD.is_cuda
            and input_TD.dtype == weight_OD.dtype == torch.bfloat16
            and not is_in_batch_invariant_mode()
        )
        ctx.num_pieces = num_pieces
        ctx.dx_slot = dx_slot
        ctx.save_for_backward(input_TD, weight_OD)
        if ctx.use_bf16_gemm:
            return torch.mm(input_TD, weight_OD.T, out_dtype=torch.float32)
        return torch.mm(input_TD.float(), weight_OD.float().T)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output_TO: torch.Tensor):  # pyrefly: ignore[bad-override]
        input_TD, weight_OD = ctx.saved_tensors
        needs_grad_input, needs_grad_weight = ctx.needs_input_grad[:2]
        grad_output_TO = grad_output_TO.float()

        if not ctx.use_bf16_gemm:
            grad_in = (
                torch.mm(grad_output_TO, weight_OD.float()).to(input_TD.dtype)
                if needs_grad_input
                else None
            )
            grad_w = (
                torch.mm(grad_output_TO.T, input_TD.float()).view(ctx.weight_shape)
                if needs_grad_weight
                else None
            )
            return grad_in, grad_w, None, None

        stacked_T_PO = _split_fp32_to_bf16_pieces(grad_output_TO, ctx.num_pieces)
        out_features, in_features = weight_OD.shape

        grad_input_TD = None
        if needs_grad_input:
            w_cat = torch.cat([weight_OD] * ctx.num_pieces, dim=0)
            if ctx.dx_slot is not None and ctx.dx_slot[0] is not None:
                torch.addmm(ctx.dx_slot[0], stacked_T_PO, w_cat, out=ctx.dx_slot[0])
            else:
                dx = torch.mm(stacked_T_PO, w_cat)
                if ctx.dx_slot is not None:
                    ctx.dx_slot[0] = dx
                else:
                    grad_input_TD = dx

        grad_weight_OD = None
        if needs_grad_weight:
            # One [P*O, T] @ [T, D] BF16->FP32 GEMM without copying input_TD.
            pieces_POD = torch.mm(
                stacked_T_PO.T, input_TD, out_dtype=torch.float32
            ).view(ctx.num_pieces, out_features, in_features)
            grad_weight_OD = pieces_POD.sum(dim=0).view(ctx.weight_shape)

        return grad_input_TD, grad_weight_OD, None, None


class StackedHiMidLoLinear(HiMidLoLinear):
    """HiMidLoLinear that stacks narrow wgrad pieces into one Tensor Core GEMM."""

    @dataclass(kw_only=True, slots=True)
    class Config(HiMidLoLinear.Config):
        pass

    _pending_dx_slot: list[torch.Tensor | None] | None = None

    def _linear(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        dx_slot = self._pending_dx_slot
        self._pending_dx_slot = None
        input_2d = input.reshape(-1, input.shape[-1])
        if (
            not isinstance(input, DTensor)
            and not isinstance(weight, DTensor)
            and input_2d.shape[0] >= weight.flatten(0, -2).shape[0]
        ):
            output = _StackedHiMidLoFunction.apply(
                input_2d, weight, self.num_pieces, dx_slot
            )
            output = output.reshape(*input.shape[:-1], -1)
            return output if bias is None else output + bias.flatten().float()
        return super()._linear(input, weight, bias)


@spmd.register_local_autograd_function
class _NativeQuantileRouterFunction(torch.autograd.Function):
    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        gate_TE: torch.Tensor,
        expert_bias_E: torch.Tensor,
        padding_mask_T: torch.Tensor | None,
        tokens_per_expert_E: torch.Tensor,
        histogram_EB: torch.Tensor,
        top_k: int,
        num_bins: int,
        route_eps: float,
        route_scale: float,
        route_norm: bool,
        observe_stats: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        import tvm_ffi

        gate_c = gate_TE.float().contiguous()
        bias_c = expert_bias_E.float().contiguous()
        T, E = gate_c.shape

        topk_scores_TK = torch.empty(
            T, top_k, device=gate_c.device, dtype=torch.float32
        )
        topk_ids_TK = torch.empty(T, top_k, device=gate_c.device, dtype=torch.int64)
        routing_map_TE = torch.empty(T, E, device=gate_c.device, dtype=torch.bool)

        has_mask = 1 if padding_mask_T is not None else 0
        mask_arg = (
            padding_mask_T.contiguous()
            if padding_mask_T is not None
            else routing_map_TE
        )

        mod = load_native_kernels(gate_c.device)
        with tvm_ffi.use_torch_stream():
            mod.kda_quantile_router_fwd(
                topk_scores_TK,
                topk_ids_TK,
                routing_map_TE,
                tokens_per_expert_E,
                histogram_EB,
                gate_c,
                bias_c,
                mask_arg,
                has_mask,
                int(num_bins),
                float(route_eps),
                float(route_scale),
                int(route_norm),
                int(observe_stats),
            )

        ctx.save_for_backward(gate_c, topk_ids_TK)
        ctx.route_eps = float(route_eps)
        ctx.route_scale = float(route_scale)
        ctx.route_norm = int(route_norm)
        ctx.mark_non_differentiable(topk_ids_TK, routing_map_TE)
        return topk_scores_TK, topk_ids_TK, routing_map_TE

    @staticmethod
    @once_differentiable
    def backward(  # pyrefly: ignore[bad-override]
        ctx,
        dscores_TK: torch.Tensor,
        _dids: torch.Tensor | None,
        _dmap: torch.Tensor | None,
    ):
        import tvm_ffi

        gate_c, topk_ids_TK = ctx.saved_tensors
        dgate_TE = torch.empty_like(gate_c)
        mod = load_native_kernels(gate_c.device)
        with tvm_ffi.use_torch_stream():
            mod.kda_quantile_router_bwd(
                dgate_TE,
                gate_c,
                topk_ids_TK,
                dscores_TK.float().contiguous(),
                ctx.route_eps,
                ctx.route_scale,
                ctx.route_norm,
            )
        return (dgate_TE,) + (None,) * 10


class NativeQuantileBalancedTopKRouter(QuantileBalancedTopKRouter):
    """Single-kernel warp-register QuantileBalancedTopKRouter on Blackwell."""

    @dataclass(kw_only=True, slots=True)
    class Config(QuantileBalancedTopKRouter.Config):
        pass

    def forward(
        self,
        x_TD: torch.Tensor,
        expert_bias_E: torch.Tensor | None = None,
        *,
        padding_mask_T: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
        **router_kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if (
            expert_bias_E is not None
            and self.aux_loss is None
            and not isinstance(x_TD, DTensor)
            and _is_blackwell_cuda(x_TD)
            and self.num_experts <= 128
            and self.top_k + 1 <= 17
        ):
            if padding_mask_T is not None:
                if padding_mask_T.dtype != torch.bool:
                    raise ValueError(
                        f"padding_mask_T must have dtype bool, got {padding_mask_T.dtype}."
                    )
                if padding_mask_T.shape != (x_TD.shape[0],):
                    raise ValueError(
                        "padding_mask_T must match token axis, "
                        f"got {tuple(padding_mask_T.shape)} vs {(x_TD.shape[0],)}."
                    )
            gate_TE = self.gate(x_TD)
            remat.recompute_needs_tensor(gate_TE)
            observe_stats = self.training and not remat.is_recomputing()
            return _NativeQuantileRouterFunction.apply(
                gate_TE,
                expert_bias_E,
                padding_mask_T,
                self.tokens_per_expert_E,
                self.quantile_balancer.required_bias_histogram_EB,
                self.top_k,
                self.quantile_balancer.num_bins,
                self.route_norm_epsilon,
                self.route_scale,
                self.route_norm,
                observe_stats,
            )
        return super().forward(
            x_TD,
            expert_bias_E,
            padding_mask_T=padding_mask_T,
            aux_loss_denominator=aux_loss_denominator,
            **router_kwargs,
        )
