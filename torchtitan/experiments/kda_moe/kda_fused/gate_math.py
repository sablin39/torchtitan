# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CuTe-DSL PTX math and atomic helpers for model-local fused KDA kernels."""

from __future__ import annotations

import cutlass
from cutlass import cute, Float32, Int32, Int64
from cutlass.cute.arch import inline_ptx

LOG2_E = 1.4426950408889634
LN_2 = 0.6931471805599453


@cute.jit
def ptx_tanh_f32(x: Float32) -> Float32:
    """Blackwell hardware tanh.approx.f32."""
    return inline_ptx(
        "tanh.approx.f32 $0, $1;",
        write_only_types=[Float32],
        read_only_args=[x],
    )


@cute.jit
def ptx_sigmoid_f32(x: Float32) -> Float32:
    """Overflow-free hardware sigmoid via 0.5 + 0.5 * tanh(0.5 * x)."""
    return Float32(0.5) + Float32(0.5) * ptx_tanh_f32(x * Float32(0.5))


@cute.jit
def ptx_softplus_f32(x: Float32) -> Float32:
    """Overflow-free, cancellation-free softplus: max(x, 0) + log(1 + exp(-|x|))."""
    ax = cutlass.select_(x >= Float32(0.0), x, -x)
    pos = cutlass.select_(x >= Float32(0.0), x, Float32(0.0))
    e = cute.math.exp2(-ax * Float32(LOG2_E), fastmath=True)
    # Avoid lg2.approx cancellation when e is tiny (< 1e-3).
    taylor = e * (Float32(1.0) - Float32(0.5) * e)
    lg = cute.math.log2(Float32(1.0) + e, fastmath=True) * Float32(LN_2)
    return pos + cutlass.select_(e < Float32(1e-3), taylor, lg)


@cute.jit
def atomic_add_f32_gmem(addr: Int64, val: Float32) -> None:
    """Relaxed global FP32 atomic add."""
    inline_ptx(
        "red.relaxed.gpu.global.add.f32 [$0], $1;",
        read_only_args=[addr, val],
    )


@cute.jit
def atomic_add_i64_gmem(addr: Int64, val: Int64) -> None:
    """Relaxed global uint64/int64 atomic add."""
    inline_ptx(
        "red.relaxed.gpu.global.add.u64 [$0], $1;",
        read_only_args=[addr, val],
    )


@cute.jit
def atomic_max_f32_gmem(addr: Int64, val: Float32) -> None:
    """Global FP32 atomic max via CAS loop (invoked once per work item)."""
    inline_ptx(
        "{\n\t"
        ".reg .b32 old_i, assumed_i, val_i;\n\t"
        ".reg .f32 old_f;\n\t"
        ".reg .pred p_gt, p_eq;\n\t"
        "mov.b32 val_i, $1;\n\t"
        "ld.global.b32 old_i, [$0];\n\t"
        "L_AMAX:\n\t"
        "mov.b32 assumed_i, old_i;\n\t"
        "mov.b32 old_f, assumed_i;\n\t"
        "setp.gt.f32 p_gt, $1, old_f;\n\t"
        "@!p_gt bra L_AMAX_DONE;\n\t"
        "atom.global.cas.b32 old_i, [$0], assumed_i, val_i;\n\t"
        "setp.ne.b32 p_eq, old_i, assumed_i;\n\t"
        "@p_eq bra L_AMAX;\n\t"
        "L_AMAX_DONE:\n\t"
        "}",
        read_only_args=[addr, val],
    )


@cute.jit
def warp_sum_f32(val: Float32) -> Float32:
    """Full-warp butterfly reduction for FP32."""
    v = val
    for offset in cutlass.range_constexpr(5):
        mask = 16 >> offset
        other = cute.arch.shuffle_sync_bfly(v, offset=mask)
        v = v + other
    return v


@cute.jit
def warp_sum_i64(val: Int64) -> Int64:
    """Full-warp butterfly reduction for Int64 via lo/hi 32-bit shuffles."""
    v = val
    for offset in cutlass.range_constexpr(5):
        mask = 16 >> offset
        other = inline_ptx(
            "{\n\t"
            ".reg .u32 l, h, ol, oh;\n\t"
            "mov.b64 {l, h}, $1;\n\t"
            "shfl.sync.bfly.b32 ol, l, $2, 31, 0xffffffff;\n\t"
            "shfl.sync.bfly.b32 oh, h, $2, 31, 0xffffffff;\n\t"
            "mov.b64 $0, {ol, oh};\n\t"
            "}",
            write_only_types=[Int64],
            read_only_args=[v, Int32(mask)],
        )
        v = v + other
    return v
