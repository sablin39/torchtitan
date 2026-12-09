// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include "common.cuh"

namespace kda_moe_csrc {

// OCP MXFP8 RCEIL E8M0 scale and FP32 inverse scale (bias 127).
__device__ __forceinline__ void rceil_e8m0_and_inv(
    float amax, uint8_t& exp_u8, float& inv_scale) {
  if (amax == 0.0f) {
    exp_u8 = 0;
    inv_scale = 0.0f;
    return;
  }
  const float scaled = amax * (1.0f / 448.0f);
  const uint32_t bits = __float_as_uint(scaled);
  const uint32_t exp_u32 = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
  exp_u8 = static_cast<uint8_t>(exp_u32);
  const uint32_t inv_exp = (exp_u32 < 254u) ? (254u - exp_u32) : 0u;
  inv_scale = __uint_as_float(inv_exp << 23);
}

// Fast BF16-packed RCEIL scale from unsigned sign-masked BF16 bit pattern in high 16 bits.
__device__ __forceinline__ void rceil_e8m0_bf16_bits(
    uint32_t bits_hi, uint8_t& exp_u8, uint32_t& inv_bf16x2) {
  if (bits_hi < 0x04600000u) {
    exp_u8 = 0;
    inv_bf16x2 = 0u;
    return;
  }
  if (bits_hi >= 0x7F800000u) {
    exp_u8 = 255;
    inv_bf16x2 = 0x7FC07FC0u;
    return;
  }
  const uint32_t w = bits_hi + 0x1FFFFFu;
  const uint32_t e = (w >> 23) - 8u;
  exp_u8 = static_cast<uint8_t>(e);
  const uint32_t ib = (254u - e) << 23;
  inv_bf16x2 = ib | (ib >> 16);
}

__device__ __forceinline__ uint32_t bf16x2_abs_max(uint32_t acc, uint32_t a) {
  uint32_t out;
  asm("{\n"
      "  .reg .b32 t;\n"
      "  and.b32 t, %2, 0x7fff7fff;\n"
      "  max.u16x2 %0, %1, t;\n"
      "}"
      : "=r"(out)
      : "r"(acc), "r"(a));
  return out;
}

__device__ __forceinline__ uint16_t bf16x2_scale_to_e4m3x2(
    uint32_t a_bf16x2, uint32_t inv_bf16x2) {
  uint16_t out;
  asm("{\n"
      "  .reg .b32 t;\n"
      "  mul.rn.bf16x2 t, %1, %2;\n"
      "  cvt.rn.satfinite.e4m3x2.bf16x2 %0, t;\n"
      "}"
      : "=h"(out)
      : "r"(a_bf16x2), "r"(inv_bf16x2));
  return out;
}

__device__ __forceinline__ uint32_t cvt2_bf16x2_to_e4m3x4(
    uint32_t a, uint32_t b, uint32_t invx2) {
  uint32_t out;
  asm("{\n"
      "  .reg .b16 l, h;\n"
      "  .reg .b32 t;\n"
      "  mul.rn.bf16x2 t, %1, %3;\n"
      "  cvt.rn.satfinite.e4m3x2.bf16x2 l, t;\n"
      "  mul.rn.bf16x2 t, %2, %3;\n"
      "  cvt.rn.satfinite.e4m3x2.bf16x2 h, t;\n"
      "  mov.b32 %0, {l, h};\n"
      "}"
      : "=r"(out)
      : "r"(a), "r"(b), "r"(invx2));
  return out;
}

__device__ __forceinline__ uint32_t prmt_even(uint32_t a, uint32_t b) {
  uint32_t out;
  asm("prmt.b32 %0, %1, %2, 0x6420;" : "=r"(out) : "r"(a), "r"(b));
  return out;
}

__device__ __forceinline__ uint32_t prmt_odd(uint32_t a, uint32_t b) {
  uint32_t out;
  asm("prmt.b32 %0, %1, %2, 0x7531;" : "=r"(out) : "r"(a), "r"(b));
  return out;
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float a, float b) {
  uint16_t out;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
               : "=h"(out)
               : "f"(b), "f"(a));
  return out;
}

__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(
    float a0, float a1, float a2, float a3) {
  const uint16_t lo = f32x2_to_e4m3x2(a0, a1);
  const uint16_t hi = f32x2_to_e4m3x2(a2, a3);
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// Shared Pass-2 helper: bank-free LDS.64 + dual-col bf16x2 + prmt.b32 + overlaid TMA 2D store.
// Callers stage uint4 at 128B-aligned sbuf[(lr >> 5)*2056 + ((lr >> 4) & 1)*1028 + (lr & 15)*64 + lane16*4].
// After loading cf0/cf1 into registers, sbuf is reused in-place (zero extra SMEM) as 16 KB s_fp8 for TMA store!
// Supports both dense (pad_offs == nullptr, s_col shape [C, M/32]) and
// 128-aligned grouped mode (pad_offs != nullptr, s_col shape [C, M/32 + E*4]).
template <bool WAIT_TMA = true>
__device__ __forceinline__ void emit_colwise_2d_mxfp8_from_smem(
    uint32_t* __restrict__ sbuf,
    uint8_t (&smem_sc)[512],
    const CUtensorMap& tma_qcol,
    uint8_t* __restrict__ s_col,
    const int32_t* __restrict__ pad_offs,
    int32_t E,
    int64_t pid_c,
    int64_t pid_m,
    int64_t M,
    int64_t C,
    int tid) {
  const int64_t m0 = pid_m * 128;
  const int64_t c0 = pid_c * 128;

  // Zero the G*4*C legacy slack tail at the end of grouped s_col from pid_m == 0 CTAs.
  if (pad_offs != nullptr && pid_m == 0) {
    const int64_t num_c_tiles = C >> 7;
    const int64_t tail_words = static_cast<int64_t>(E) * C;  // E * 4 * C bytes / 4
    const int64_t tail_base_u32 = ((M >> 5) * C) >> 2;
    const int64_t stride = num_c_tiles * 256;
    uint32_t* sc_u32 = reinterpret_cast<uint32_t*>(s_col);
    for (int64_t idx = pid_c * 256 + tid; idx < tail_words; idx += stride) {
      sc_u32[tail_base_u32 + idx] = 0u;
    }
  }

  // In grouped mode, uncovered tiles (m0 >= pad_offs[E-1]) only zero their s_col slab.
  int64_t sc_byte_off = 0;
  if (pad_offs != nullptr) {
    const int32_t total_valid = pad_offs[E - 1];
    if (m0 >= static_cast<int64_t>(total_valid)) {
      uint8_t* sc_tile = s_col + (m0 >> 5) * C + pid_c * 512;
      if (tid < 128) {
        reinterpret_cast<uint32_t*>(sc_tile)[tid] = 0u;
      }
      return;
    }
    int32_t lo = 0;
    int32_t hi = E - 1;
    const int32_t m0_i32 = static_cast<int32_t>(m0);
    while (lo < hi) {
      const int32_t mid = (lo + hi) >> 1;
      if (m0_i32 < pad_offs[mid]) {
        hi = mid;
      } else {
        lo = mid + 1;
      }
    }
    const int64_t g_start = (lo == 0) ? 0 : static_cast<int64_t>(pad_offs[lo - 1]);
    const int64_t g_end = static_cast<int64_t>(pad_offs[lo]);
    const int64_t g_m_tiles = (g_end - g_start) >> 7;
    const int64_t local_mt = (m0 - g_start) >> 7;
    sc_byte_off = (g_start >> 5) * C + (pid_c * g_m_tiles + local_mt) * 512;
  } else {
    const int64_t num_m_tiles = M >> 7;
    sc_byte_off = (pid_c * num_m_tiles + pid_m) * 512;
  }

  const int mg = (tid & 7) >> 1;
  const int half = tid & 1;
  const int jq = tid >> 3;
  const uint32_t* s_ptr = sbuf + mg * 2056 + half * 1028 + jq * 2;

  uint32_t cf0[16], cf1[16];
  uint32_t a0 = 0u, a1 = 0u;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const uint2 v2 = *reinterpret_cast<const uint2*>(s_ptr + i * 64);
    cf0[i] = v2.x;
    cf1[i] = v2.y;
    a0 = bf16x2_abs_max(a0, v2.x);
    a1 = bf16x2_abs_max(a1, v2.y);
  }
  a0 = bf16x2_abs_max(a0, __shfl_xor_sync(0xFFFFFFFFu, a0, 1));
  a1 = bf16x2_abs_max(a1, __shfl_xor_sync(0xFFFFFFFFu, a1, 1));

  // All threads finished reading sbuf; reuse sbuf in-place as 16 KB s_fp8!
  __syncthreads();
  uint8_t* s_fp8 = reinterpret_cast<uint8_t*>(sbuf);
  const int m_local = mg * 32 + half * 16;
  const int fc_base = jq * 4;
#pragma unroll
  for (int w = 0; w < 2; ++w) {
    const uint32_t pk = (w == 0) ? a0 : a1;
    const uint32_t* cf = (w == 0) ? cf0 : cf1;
    uint8_t e0, e1;
    uint32_t inv0, inv1;
    rceil_e8m0_bf16_bits(pk << 16, e0, inv0);
    rceil_e8m0_bf16_bits(pk & 0xFFFF0000u, e1, inv1);
    const uint32_t invw = (inv0 & 0xFFFFu) | (inv1 & 0xFFFF0000u);

    uint32_t oe[4], oo[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const uint32_t ua = cvt2_bf16x2_to_e4m3x4(cf[4 * g + 0], cf[4 * g + 1], invw);
      const uint32_t ub = cvt2_bf16x2_to_e4m3x4(cf[4 * g + 2], cf[4 * g + 3], invw);
      oe[g] = prmt_even(ua, ub);
      oo[g] = prmt_odd(ua, ub);
    }
    const int fc_e = fc_base + 2 * w;
    const int fc_o = fc_e + 1;
    *reinterpret_cast<uint4*>(s_fp8 + fc_e * 128 + m_local) =
        make_uint4(oe[0], oe[1], oe[2], oe[3]);
    *reinterpret_cast<uint4*>(s_fp8 + fc_o * 128 + m_local) =
        make_uint4(oo[0], oo[1], oo[2], oo[3]);
    if (half == 0) {
      smem_sc[(fc_e & 31) * 16 + (fc_e >> 5) * 4 + mg] = e0;
      smem_sc[(fc_o & 31) * 16 + (fc_o >> 5) * 4 + mg] = e1;
    }
  }

  __syncthreads();
  asm volatile("fence.proxy.async.shared::cta;");
  if (tid == 0) {
    const uint32_t s_addr =
        static_cast<uint32_t>(__cvta_generic_to_shared(s_fp8));
    if constexpr (WAIT_TMA) {
      asm volatile(
          "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group "
          "[%0, {%1, %2}], [%3];\n"
          "cp.async.bulk.commit_group;\n"
          "cp.async.bulk.wait_group.read 0;\n"
          ::"l"(&tma_qcol),
            "r"(static_cast<int32_t>(m0)),
            "r"(static_cast<int32_t>(c0)),
            "r"(s_addr)
          : "memory");
    } else {
      asm volatile(
          "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group "
          "[%0, {%1, %2}], [%3];\n"
          "cp.async.bulk.commit_group;\n"
          ::"l"(&tma_qcol),
            "r"(static_cast<int32_t>(m0)),
            "r"(static_cast<int32_t>(c0)),
            "r"(s_addr)
          : "memory");
    }
  }
  uint8_t* sc_tile = s_col + sc_byte_off;
  if (tid < 128) {
    reinterpret_cast<uint32_t*>(sc_tile)[tid] =
        reinterpret_cast<const uint32_t*>(smem_sc)[tid];
  }
}

}  // namespace kda_moe_csrc
