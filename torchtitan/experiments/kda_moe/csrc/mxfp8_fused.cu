// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "common.cuh"

#include <cmath>
#include <limits>

namespace kda_moe_csrc {

namespace {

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

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
  }
  return v;
}

__device__ __forceinline__ float half_warp_sum_f32(float v) {
#pragma unroll
  for (int mask = 8; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
  }
  return v;
}

// ============================================================================
// 1. Fused Online-Softmax LSE + Per-Token CE Loss (BF16 logits -> FP32 lse, loss)
// ============================================================================

__global__ __launch_bounds__(256) void online_ce_lse_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits,
    const int64_t* __restrict__ labels,
    float* __restrict__ lse_out,
    float* __restrict__ loss_out,
    int64_t V,
    int64_t ignore_index) {
  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;

  const __nv_bfloat16* row_ptr = logits + row * V;
  const int64_t V_vec = V >> 3;
  const uint4* vec_ptr = reinterpret_cast<const uint4*>(row_ptr);

  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float kLn2 = 0.6931471805599453f;

  // Track max in base-2 (m_log2 = max(x) * log2(e)) and rescale s only when
  // local_m exceeds m_log2, eliminating ~90% of rescaling MUFU ops.
  float m_log2 = -std::numeric_limits<float>::infinity();
  float s = 0.0f;

  int64_t i = tid;
  for (; i + 256 < V_vec; i += 512) {
    const uint4 v0 = vec_ptr[i];
    const uint4 v1 = vec_ptr[i + 256];
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    float vals[16];
    float local_m = -std::numeric_limits<float>::infinity();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(p0[j]);
      const float x0 = f.x * kLog2E;
      const float x1 = f.y * kLog2E;
      vals[2 * j] = x0;
      vals[2 * j + 1] = x1;
      local_m = fmaxf(local_m, fmaxf(x0, x1));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(p1[j]);
      const float x0 = f.x * kLog2E;
      const float x1 = f.y * kLog2E;
      vals[8 + 2 * j] = x0;
      vals[8 + 2 * j + 1] = x1;
      local_m = fmaxf(local_m, fmaxf(x0, x1));
    }
    if (local_m > m_log2) {
      s = (m_log2 == -std::numeric_limits<float>::infinity())
              ? 0.0f
              : s * ptx_exp2_approx(m_log2 - local_m);
      m_log2 = local_m;
    }
    float local_s = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      local_s += ptx_exp2_approx(vals[j] - m_log2);
    }
    s += local_s;
  }
  if (i < V_vec) {
    const uint4 v0 = vec_ptr[i];
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    float vals[8];
    float local_m = -std::numeric_limits<float>::infinity();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(p0[j]);
      const float x0 = f.x * kLog2E;
      const float x1 = f.y * kLog2E;
      vals[2 * j] = x0;
      vals[2 * j + 1] = x1;
      local_m = fmaxf(local_m, fmaxf(x0, x1));
    }
    if (local_m > m_log2) {
      s = (m_log2 == -std::numeric_limits<float>::infinity())
              ? 0.0f
              : s * ptx_exp2_approx(m_log2 - local_m);
      m_log2 = local_m;
    }
    float local_s = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      local_s += ptx_exp2_approx(vals[j] - m_log2);
    }
    s += local_s;
  }

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    const float m_other = __shfl_xor_sync(0xFFFFFFFFu, m_log2, mask);
    const float s_other = __shfl_xor_sync(0xFFFFFFFFu, s, mask);
    const float m_new = fmaxf(m_log2, m_other);
    const float a = (m_log2 == -std::numeric_limits<float>::infinity())
                        ? 0.0f
                        : ptx_exp2_approx(m_log2 - m_new);
    const float b = (m_other == -std::numeric_limits<float>::infinity())
                        ? 0.0f
                        : ptx_exp2_approx(m_other - m_new);
    s = s * a + s_other * b;
    m_log2 = m_new;
  }

  __shared__ float smem_m[8];
  __shared__ float smem_s[8];
  if (lane_id == 0) {
    smem_m[warp_id] = m_log2;
    smem_s[warp_id] = s;
  }
  __syncthreads();

  if (warp_id == 0) {
    float bm = (lane_id < 8) ? smem_m[lane_id]
                             : -std::numeric_limits<float>::infinity();
    float bs = (lane_id < 8) ? smem_s[lane_id] : 0.0f;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
      const float m_other = __shfl_xor_sync(0xFFFFFFFFu, bm, mask);
      const float s_other = __shfl_xor_sync(0xFFFFFFFFu, bs, mask);
      const float m_new = fmaxf(bm, m_other);
      const float a = (bm == -std::numeric_limits<float>::infinity())
                          ? 0.0f
                          : ptx_exp2_approx(bm - m_new);
      const float b = (m_other == -std::numeric_limits<float>::infinity())
                          ? 0.0f
                          : ptx_exp2_approx(m_other - m_new);
      bs = bs * a + s_other * b;
      bm = m_new;
    }
    if (lane_id == 0) {
      const float lse = bm * kLn2 + logf(bs);
      lse_out[row] = lse;
      const int64_t label = labels[row];
      if (label != ignore_index) {
        const float z_t = __bfloat162float(row_ptr[label]);
        loss_out[row] = lse - z_t;
      } else {
        loss_out[row] = 0.0f;
      }
    }
  }
}

// ============================================================================
// 2. Fused CE dLogits -> Swizzled 2D MXFP8 (256-thread, bank-free LDS.64 + STG.128)
// ============================================================================

__global__ __launch_bounds__(256) void ce_dlogits_2d_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ logits,
    const int64_t* __restrict__ labels,
    const float* __restrict__ lse_in,
    const float* __restrict__ inv_gvt_ptr,
    uint8_t* __restrict__ dq_row,
    uint8_t* __restrict__ ds_row,
    uint8_t* __restrict__ dq_col,
    uint8_t* __restrict__ ds_col,
    int64_t M,
    int64_t V,
    int64_t ignore_index) {
  const int64_t num_v_tiles = V >> 7;
  const int64_t num_m_tiles = M >> 7;
  const int64_t lin = static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x;
  constexpr int64_t kGroupV = 8;
  const int64_t tiles_per_group = kGroupV * num_m_tiles;
  const int64_t grp = lin / tiles_per_group;
  const int64_t rem = lin - grp * tiles_per_group;
  const int64_t v_base = grp * kGroupV;
  const int64_t grp_w =
      ((v_base + kGroupV) <= num_v_tiles) ? kGroupV : (num_v_tiles - v_base);
  const int64_t pid_m = rem / grp_w;
  const int64_t pid_v = v_base + (rem - pid_m * grp_w);
  const int tid = threadIdx.x;

  const int64_t m0 = pid_m * 128;
  const int64_t v0 = pid_v * 128;
  const float inv_gvt = *inv_gvt_ptr;

  // Layout (4, 2, 16, 16, 4) stride (2056, 1028, 64, 4, 1): zero bank conflicts
  // for both Pass-1 STS.128 and Pass-2 LDS.64.
  __shared__ uint32_t sbuf[4 * 2056];
  __shared__ float smem_lse[128];
  __shared__ int32_t smem_lbl[128];
  __shared__ uint8_t smem_sr[512];
  __shared__ uint8_t smem_sc[512];

  if (tid < 128) {
    smem_lse[tid] = lse_in[m0 + tid];
    const int64_t lbl = labels[m0 + tid];
    smem_lbl[tid] = (lbl == ignore_index) ? -1 : static_cast<int32_t>(lbl);
  }
  __syncthreads();

  // --- PASS 1: 128-bit load -> FP32 CE grad -> rowwise MXFP8 + SMEM stage ---
  const int lane16 = tid & 15;
  const int rbase = tid >> 4;
  const int col_off = lane16 * 8;
  const int quad = lane16 >> 2;
  const bool is_quad_lead = (lane16 & 3) == 0;
  const int32_t cbase = static_cast<int32_t>(v0) + col_off;

#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int lr = it * 16 + rbase;
    const int64_t m_idx = m0 + lr;
    const float lse_log2e = smem_lse[lr] * 1.4426950408889634f;
    const int32_t label = smem_lbl[lr];
    const bool valid = (label >= 0);

    const uint4 raw = *reinterpret_cast<const uint4*>(
        logits + m_idx * V + v0 + col_off);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);

    float d[8];
    float local_amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(p[j]);
      float d0 = 0.0f;
      float d1 = 0.0f;
      if (valid) {
        d0 = (ptx_exp2_approx(fmaf(f.x, 1.4426950408889634f, -lse_log2e)) -
              ((cbase + 2 * j == label) ? 1.0f : 0.0f)) *
             inv_gvt;
        d1 = (ptx_exp2_approx(fmaf(f.y, 1.4426950408889634f, -lse_log2e)) -
              ((cbase + 2 * j + 1 == label) ? 1.0f : 0.0f)) *
             inv_gvt;
      }
      d[2 * j] = d0;
      d[2 * j + 1] = d1;
      local_amax = fmaxf(local_amax, fmaxf(fabsf(d0), fabsf(d1)));
    }

    uint32_t s_u32[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __nv_bfloat162 b2 =
          __float22bfloat162_rn(make_float2(d[2 * j], d[2 * j + 1]));
      s_u32[j] = *reinterpret_cast<const uint32_t*>(&b2);
    }
    const int s_off =
        (lr >> 5) * 2056 + ((lr >> 4) & 1) * 1028 + (lr & 15) * 64 + lane16 * 4;
    *reinterpret_cast<uint4*>(sbuf + s_off) =
        make_uint4(s_u32[0], s_u32[1], s_u32[2], s_u32[3]);

    float amax_r = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, 1));
    amax_r = fmaxf(amax_r, __shfl_xor_sync(0xFFFFFFFFu, amax_r, 2));
    uint8_t exp_r;
    float inv_r;
    rceil_e8m0_and_inv(amax_r, exp_r, inv_r);

    const uint32_t q0 =
        f32x4_to_e4m3x4(d[0] * inv_r, d[1] * inv_r, d[2] * inv_r, d[3] * inv_r);
    const uint32_t q1 =
        f32x4_to_e4m3x4(d[4] * inv_r, d[5] * inv_r, d[6] * inv_r, d[7] * inv_r);
    *reinterpret_cast<uint2*>(dq_row + m_idx * V + v0 + col_off) =
        make_uint2(q0, q1);

    if (is_quad_lead) {
      smem_sr[(lr & 31) * 16 + (lr >> 5) * 4 + quad] = exp_r;
    }
  }

  __syncthreads();

  uint8_t* sr_tile = ds_row + (pid_m * num_v_tiles + pid_v) * 512;
  if (tid < 128) {
    reinterpret_cast<uint32_t*>(sr_tile)[tid] =
        reinterpret_cast<const uint32_t*>(smem_sr)[tid];
  }

  // --- PASS 2: Bank-free LDS.64 + dual-col bf16x2 + prmt.b32 + coalesced STG.128 ---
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

  const int64_t m_off = m0 + mg * 32 + half * 16;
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
    *reinterpret_cast<uint4*>(dq_col + (v0 + fc_e) * M + m_off) =
        make_uint4(oe[0], oe[1], oe[2], oe[3]);
    *reinterpret_cast<uint4*>(dq_col + (v0 + fc_o) * M + m_off) =
        make_uint4(oo[0], oo[1], oo[2], oo[3]);
    if (half == 0) {
      smem_sc[(fc_e & 31) * 16 + (fc_e >> 5) * 4 + mg] = e0;
      smem_sc[(fc_o & 31) * 16 + (fc_o >> 5) * 4 + mg] = e1;
    }
  }

  __syncthreads();
  uint8_t* sc_tile = ds_col + (pid_v * num_m_tiles + pid_m) * 512;
  if (tid < 128) {
    reinterpret_cast<uint32_t*>(sc_tile)[tid] =
        reinterpret_cast<const uint32_t*>(smem_sc)[tid];
  }
}

// Fused CE dLogits -> in-place BF16 dLogits (for exact BF16 DGRAD) + colwise MXFP8 (for WGRAD).
// Uses full SM100+ hardware TMA 2D load+store for logits_inout and TMA 2D store for dq_col.
__global__ __launch_bounds__(256) void ce_dlogits_bf16_col_mxfp8_kernel(
    const int64_t* __restrict__ labels,
    const float* __restrict__ lse_in,
    const float* __restrict__ inv_gvt_ptr,
    uint8_t* __restrict__ ds_col,
    const __grid_constant__ CUtensorMap tma_logits,
    const __grid_constant__ CUtensorMap tma_dq_col,
    int64_t M,
    int64_t V,
    int64_t ignore_index) {
  const int64_t num_m_tiles = M >> 7;
  const int64_t pid_v = blockIdx.x;
  const int64_t pid_m = blockIdx.y;
  const int tid = threadIdx.x;

  const int64_t m0 = pid_m * 128;
  const int64_t v0 = pid_v * 128;
  const float inv_gvt = *inv_gvt_ptr;

  __shared__ alignas(128) uint32_t sbuf[128 * 64];   // 32 KB (128x128 BF16)
  __shared__ alignas(128) uint8_t s_fp8[128 * 128];  // 16 KB (128x128 FP8)
  __shared__ float smem_lse[128];
  __shared__ int32_t smem_lbl[128];
  __shared__ uint8_t smem_sc[512];
  __shared__ uint64_t mbar;

  if (tid < 128) {
    smem_lse[tid] = lse_in[m0 + tid] * 1.4426950408889634f;
    const int64_t lbl = labels[m0 + tid];
    smem_lbl[tid] = (lbl == ignore_index) ? -1 : static_cast<int32_t>(lbl);
  }
  if (tid == 0) {
    const uint32_t mbar_addr =
        static_cast<uint32_t>(__cvta_generic_to_shared(&mbar));
    const uint32_t s_addr =
        static_cast<uint32_t>(__cvta_generic_to_shared(sbuf));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(mbar_addr));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 ::"r"(mbar_addr), "r"(128 * 128 * 2));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n"
        ::"r"(s_addr),
          "l"(&tma_logits),
          "r"(static_cast<int32_t>(v0)),
          "r"(static_cast<int32_t>(m0)),
          "r"(mbar_addr)
        : "memory");
  }
  __syncthreads();
  if (tid == 0) {
    const uint32_t mbar_addr =
        static_cast<uint32_t>(__cvta_generic_to_shared(&mbar));
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  WAIT_CE_TMA:\n"
        "  mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n"
        "  @!p bra WAIT_CE_TMA;\n"
        "}\n" ::"r"(mbar_addr));
  }
  __syncthreads();

  // Pass 1: In-SMEM MUFU ex2 CE grad -> overwrite sbuf with BF16 dLogits.
  const int lane16 = tid & 15;
  const int rbase = tid >> 4;
  const int col_off = lane16 * 8;
  const int32_t cbase = static_cast<int32_t>(v0) + col_off;

#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int lr = it * 16 + rbase;
    const float lse_log2e = smem_lse[lr];
    const int32_t label = smem_lbl[lr];
    const bool valid = (label >= 0);

    uint4* s_tile = reinterpret_cast<uint4*>(sbuf + lr * 64 + lane16 * 4);
    const uint4 raw = *s_tile;
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);

    uint32_t s_u32[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(p[j]);
      float d0 = 0.0f;
      float d1 = 0.0f;
      if (valid) {
        d0 = (ptx_exp2_approx(fmaf(f.x, 1.4426950408889634f, -lse_log2e)) -
              ((cbase + 2 * j == label) ? 1.0f : 0.0f)) *
             inv_gvt;
        d1 = (ptx_exp2_approx(fmaf(f.y, 1.4426950408889634f, -lse_log2e)) -
              ((cbase + 2 * j + 1 == label) ? 1.0f : 0.0f)) *
             inv_gvt;
      }
      const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(d0, d1));
      s_u32[j] = *reinterpret_cast<const uint32_t*>(&b2);
    }
    *s_tile = make_uint4(s_u32[0], s_u32[1], s_u32[2], s_u32[3]);
  }

  __syncthreads();
  // Fire TMA store of BF16 dLogits back to logits_inout overlapped with Pass 2!
  asm volatile("fence.proxy.async.shared::cta;");
  if (tid == 0) {
    const uint32_t s_addr =
        static_cast<uint32_t>(__cvta_generic_to_shared(sbuf));
    asm volatile(
        "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group "
        "[%0, {%1, %2}], [%3];\n"
        ::"l"(&tma_logits),
          "r"(static_cast<int32_t>(v0)),
          "r"(static_cast<int32_t>(m0)),
          "r"(s_addr)
        : "memory");
  }

  // Pass 2: Read sbuf -> dual-col bf16x2 quant -> stage into s_fp8 -> TMA store dq_col.
  const int mg = (tid & 7) >> 1;
  const int half = tid & 1;
  const int jq = tid >> 3;
  const uint32_t* s_ptr = sbuf + (mg * 32 + half * 16) * 64 + jq * 2;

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
    asm volatile(
        "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group "
        "[%0, {%1, %2}], [%3];\n"
        "cp.async.bulk.commit_group;\n"
        "cp.async.bulk.wait_group.read 0;\n"
        ::"l"(&tma_dq_col),
          "r"(static_cast<int32_t>(m0)),
          "r"(static_cast<int32_t>(v0)),
          "r"(s_addr)
        : "memory");
  }
  uint8_t* sc_tile = ds_col + (pid_v * num_m_tiles + pid_m) * 512;
  if (tid < 128) {
    reinterpret_cast<uint32_t*>(sc_tile)[tid] =
        reinterpret_cast<const uint32_t*>(smem_sc)[tid];
  }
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

// ============================================================================
// 2b. Fused GatedRMSNorm (head_dim=128) Forward -> Direct 2D MXFP8 for output_proj
// ============================================================================

__global__ __launch_bounds__(256) void gated_rms_norm_2d_mxfp8_fwd_kernel(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ inv_rms,
    uint8_t* __restrict__ q_row,
    uint8_t* __restrict__ s_row,
    uint8_t* __restrict__ s_col,
    const __grid_constant__ CUtensorMap tma_qcol,
    int64_t T,
    int64_t H,
    float eps) {
  const int64_t pid_h = blockIdx.x;
  const int64_t pid_m = blockIdx.y;
  const int tid = threadIdx.x;
  const int64_t m0 = pid_m * 128;
  const int64_t d0 = pid_h * 128;
  const int64_t D = H * 128;

  __shared__ alignas(128) uint32_t sbuf[4 * 2056];
  __shared__ uint8_t smem_sr[512];
  __shared__ uint8_t smem_sc[512];

  const int lane16 = tid & 15;
  const int rbase = tid >> 4;
  const int col_off = lane16 * 8;
  const int quad = lane16 >> 2;
  const bool is_quad_lead = (lane16 & 3) == 0;

  float wv[8];
  load_bf16x8(weight + col_off, wv);

#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int lr = it * 16 + rbase;
    const int64_t m_idx = m0 + lr;
    const int64_t off = m_idx * D + d0 + col_off;
    float xv[8], gv[8];
    load_bf16x8(input + off, xv);
    load_bf16x8(gate + off, gv);

    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sq += xv[i] * xv[i];
    const float rstd = rsqrtf(half_warp_sum_f32(sq) * (1.0f / 128.0f) + eps);
    if (lane16 == 0) inv_rms[m_idx * H + pid_h] = rstd;

    uint32_t s_u32[4];
    uint32_t acc = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float y0 = (xv[2 * j] * rstd * wv[2 * j]) * ptx_sigmoid_approx(gv[2 * j]);
      const float y1 =
          (xv[2 * j + 1] * rstd * wv[2 * j + 1]) * ptx_sigmoid_approx(gv[2 * j + 1]);
      const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(y0, y1));
      const uint32_t u = *reinterpret_cast<const uint32_t*>(&b2);
      s_u32[j] = u;
      acc = bf16x2_abs_max(acc, u);
    }
    const int s_off =
        (lr >> 5) * 2056 + ((lr >> 4) & 1) * 1028 + (lr & 15) * 64 + lane16 * 4;
    *reinterpret_cast<uint4*>(sbuf + s_off) =
        make_uint4(s_u32[0], s_u32[1], s_u32[2], s_u32[3]);

    const uint32_t max16 =
        ((acc & 0xFFFFu) > (acc >> 16)) ? (acc & 0xFFFFu) : (acc >> 16);
    uint32_t amax_hi = max16 << 16;
    amax_hi = max(amax_hi, __shfl_xor_sync(0xFFFFFFFFu, amax_hi, 1));
    amax_hi = max(amax_hi, __shfl_xor_sync(0xFFFFFFFFu, amax_hi, 2));
    uint8_t exp_r;
    uint32_t inv_x2;
    rceil_e8m0_bf16_bits(amax_hi, exp_r, inv_x2);

    const uint32_t q0 =
        static_cast<uint32_t>(bf16x2_scale_to_e4m3x2(s_u32[0], inv_x2)) |
        (static_cast<uint32_t>(bf16x2_scale_to_e4m3x2(s_u32[1], inv_x2)) << 16);
    const uint32_t q1 =
        static_cast<uint32_t>(bf16x2_scale_to_e4m3x2(s_u32[2], inv_x2)) |
        (static_cast<uint32_t>(bf16x2_scale_to_e4m3x2(s_u32[3], inv_x2)) << 16);
    *reinterpret_cast<uint2*>(q_row + m_idx * D + d0 + col_off) =
        make_uint2(q0, q1);

    if (is_quad_lead) {
      smem_sr[(lr & 31) * 16 + (lr >> 5) * 4 + quad] = exp_r;
    }
  }

  __syncthreads();
  uint8_t* sr_tile = s_row + (pid_m * H + pid_h) * 512;
  if (tid < 128) {
    reinterpret_cast<uint32_t*>(sr_tile)[tid] =
        reinterpret_cast<const uint32_t*>(smem_sr)[tid];
  }

  emit_colwise_2d_mxfp8_from_smem(
      sbuf, smem_sc, tma_qcol, s_col, nullptr, 0, pid_h, pid_m, T, D, tid);
}

// ============================================================================
// 3. Fused SiTU-GLU Forward & Backward -> Direct Swizzled 2D MXFP8 (Dense & Grouped)
// ============================================================================

__global__ __launch_bounds__(256) void situ_glu_2d_mxfp8_fwd_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    const int32_t* __restrict__ pad_offs,
    int32_t E,
    uint8_t* __restrict__ q_row,
    uint8_t* __restrict__ s_row,
    const __grid_constant__ CUtensorMap tma_qcol,
    uint8_t* __restrict__ s_col,
    int64_t M,
    int64_t F,
    float beta,
    float inv_beta,
    float linear_beta,
    float inv_linear_beta,
    bool has_linear_beta) {
  const int64_t pid_f = blockIdx.x;
  const int64_t pid_m = blockIdx.y;
  const int tid = threadIdx.x;

  const int64_t m0 = pid_m * 128;
  const int64_t f0 = pid_f * 128;

  __shared__ alignas(128) uint32_t sbuf[4 * 2056];
  __shared__ uint8_t smem_sr[512];
  __shared__ uint8_t smem_sc[512];

  // Fast exit for uncovered grouped tail tiles (m0 >= pad_offs[E-1]).
  if (pad_offs != nullptr && m0 >= static_cast<int64_t>(pad_offs[E - 1])) {
    emit_colwise_2d_mxfp8_from_smem(
        sbuf, smem_sc, tma_qcol, s_col, pad_offs, E, pid_f, pid_m, M, F, tid);
    return;
  }

  const int lane16 = tid & 15;
  const int rbase = tid >> 4;
  const int col_off = lane16 * 8;
  const int quad = lane16 >> 2;
  const bool is_quad_lead = (lane16 & 3) == 0;

#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int lr = it * 16 + rbase;
    const int64_t m_idx = m0 + lr;
    const __nv_bfloat16* row_ptr = gate_up + m_idx * (2 * F) + f0 + col_off;
    const uint4 rg = *reinterpret_cast<const uint4*>(row_ptr);
    const uint4 ru = *reinterpret_cast<const uint4*>(row_ptr + F);
    const __nv_bfloat162* pg = reinterpret_cast<const __nv_bfloat162*>(&rg);
    const __nv_bfloat162* pu = reinterpret_cast<const __nv_bfloat162*>(&ru);

    float h[8];
    float local_amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fg = __bfloat1622float2(pg[j]);
      const float2 fu = __bfloat1622float2(pu[j]);
      const float h0 = situ_fwd_val(
          fg.x, fu.x, beta, inv_beta, linear_beta, inv_linear_beta,
          has_linear_beta);
      const float h1 = situ_fwd_val(
          fg.y, fu.y, beta, inv_beta, linear_beta, inv_linear_beta,
          has_linear_beta);
      h[2 * j] = h0;
      h[2 * j + 1] = h1;
      local_amax = fmaxf(local_amax, fmaxf(fabsf(h0), fabsf(h1)));
    }

    uint32_t s_u32[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __nv_bfloat162 b2 =
          __float22bfloat162_rn(make_float2(h[2 * j], h[2 * j + 1]));
      s_u32[j] = *reinterpret_cast<const uint32_t*>(&b2);
    }
    const int s_off =
        (lr >> 5) * 2056 + ((lr >> 4) & 1) * 1028 + (lr & 15) * 64 + lane16 * 4;
    *reinterpret_cast<uint4*>(sbuf + s_off) =
        make_uint4(s_u32[0], s_u32[1], s_u32[2], s_u32[3]);

    float amax_r = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, 1));
    amax_r = fmaxf(amax_r, __shfl_xor_sync(0xFFFFFFFFu, amax_r, 2));
    uint8_t exp_r;
    float inv_r;
    rceil_e8m0_and_inv(amax_r, exp_r, inv_r);

    const uint32_t q0 =
        f32x4_to_e4m3x4(h[0] * inv_r, h[1] * inv_r, h[2] * inv_r, h[3] * inv_r);
    const uint32_t q1 =
        f32x4_to_e4m3x4(h[4] * inv_r, h[5] * inv_r, h[6] * inv_r, h[7] * inv_r);
    *reinterpret_cast<uint2*>(q_row + m_idx * F + f0 + col_off) =
        make_uint2(q0, q1);

    if (is_quad_lead) {
      smem_sr[(lr & 31) * 16 + (lr >> 5) * 4 + quad] = exp_r;
    }
  }

  __syncthreads();
  const int64_t num_f_tiles = F >> 7;
  uint8_t* sr_tile = s_row + (pid_m * num_f_tiles + pid_f) * 512;
  if (tid < 128) {
    reinterpret_cast<uint32_t*>(sr_tile)[tid] =
        reinterpret_cast<const uint32_t*>(smem_sr)[tid];
  }

  emit_colwise_2d_mxfp8_from_smem(
      sbuf, smem_sc, tma_qcol, s_col, pad_offs, E, pid_f, pid_m, M, F, tid);
}

// Single-pass dual-output SiTU-GLU backward -> direct swizzled 2D MXFP8 dGateUp (grouped or dense).
// Grid: (F / 128, M / 128). Reads gate_up and dh_in ONCE and emits BOTH dGate and dUp!
__global__ __launch_bounds__(256) void situ_glu_bwd_2d_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    const __nv_bfloat16* __restrict__ dh_in,
    const int32_t* __restrict__ pad_offs,
    int32_t E,
    uint8_t* __restrict__ dq_row,
    uint8_t* __restrict__ ds_row,
    const __grid_constant__ CUtensorMap tma_dqcol,
    uint8_t* __restrict__ ds_col,
    int64_t M,
    int64_t F,
    float beta,
    float inv_beta,
    float linear_beta,
    float inv_linear_beta,
    bool has_linear_beta) {
  const int64_t pid_f = blockIdx.x;
  const int64_t pid_m = blockIdx.y;
  const int tid = threadIdx.x;
  const int64_t m0 = pid_m * 128;
  const int64_t C = 2 * F;
  const int64_t num_f_tiles = F >> 7;
  const int64_t num_c_tiles = num_f_tiles * 2;
  const int64_t f0 = pid_f * 128;
  const int64_t pid_cg = pid_f;
  const int64_t pid_cu = num_f_tiles + pid_f;

  extern __shared__ uint8_t dyn_raw[];
  uint32_t* dyn_smem = reinterpret_cast<uint32_t*>(
      (reinterpret_cast<uintptr_t>(dyn_raw) + 127u) & ~uintptr_t(127u));
  uint32_t* sbuf_g = dyn_smem;
  uint32_t* sbuf_u = dyn_smem + 4 * 2056;
  __shared__ uint8_t smem_sr_g[512];
  __shared__ uint8_t smem_sr_u[512];
  __shared__ uint8_t smem_sc[512];

  if (pad_offs != nullptr && m0 >= static_cast<int64_t>(pad_offs[E - 1])) {
    emit_colwise_2d_mxfp8_from_smem(
        sbuf_g, smem_sc, tma_dqcol, ds_col, pad_offs, E, pid_cg, pid_m, M, C, tid);
    emit_colwise_2d_mxfp8_from_smem(
        sbuf_u, smem_sc, tma_dqcol, ds_col, pad_offs, E, pid_cu, pid_m, M, C, tid);
    return;
  }

  const int lane16 = tid & 15;
  const int rbase = tid >> 4;
  const int col_off = lane16 * 8;
  const int quad = lane16 >> 2;
  const bool is_quad_lead = (lane16 & 3) == 0;

#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int lr = it * 16 + rbase;
    const int64_t m_idx = m0 + lr;
    const __nv_bfloat16* row_gu = gate_up + m_idx * C;
    const uint4 raw_g = *reinterpret_cast<const uint4*>(row_gu + f0 + col_off);
    const uint4 raw_u = *reinterpret_cast<const uint4*>(row_gu + F + f0 + col_off);
    const uint4 raw_dh = *reinterpret_cast<const uint4*>(dh_in + m_idx * F + f0 + col_off);
    const __nv_bfloat162* pg = reinterpret_cast<const __nv_bfloat162*>(&raw_g);
    const __nv_bfloat162* pu = reinterpret_cast<const __nv_bfloat162*>(&raw_u);
    const __nv_bfloat162* pd = reinterpret_cast<const __nv_bfloat162*>(&raw_dh);

    float dg_v[8], du_v[8];
    float amax_g_loc = 0.0f;
    float amax_u_loc = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 gf = __bfloat1622float2(pg[j]);
      const float2 uf = __bfloat1622float2(pu[j]);
      const float2 df = __bfloat1622float2(pd[j]);
      float dg0, du0, dg1, du1;
      situ_bwd_val(gf.x, uf.x, df.x, beta, inv_beta, linear_beta, inv_linear_beta,
                   has_linear_beta, dg0, du0);
      situ_bwd_val(gf.y, uf.y, df.y, beta, inv_beta, linear_beta, inv_linear_beta,
                   has_linear_beta, dg1, du1);
      dg_v[2 * j] = dg0;
      dg_v[2 * j + 1] = dg1;
      du_v[2 * j] = du0;
      du_v[2 * j + 1] = du1;
      amax_g_loc = fmaxf(amax_g_loc, fmaxf(fabsf(dg0), fabsf(dg1)));
      amax_u_loc = fmaxf(amax_u_loc, fmaxf(fabsf(du0), fabsf(du1)));
    }

    uint32_t sg_u32[4], su_u32[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __nv_bfloat162 b_gate =
          __float22bfloat162_rn(make_float2(dg_v[2 * j], dg_v[2 * j + 1]));
      const __nv_bfloat162 b_up =
          __float22bfloat162_rn(make_float2(du_v[2 * j], du_v[2 * j + 1]));
      sg_u32[j] = *reinterpret_cast<const uint32_t*>(&b_gate);
      su_u32[j] = *reinterpret_cast<const uint32_t*>(&b_up);
    }
    const int s_off =
        (lr >> 5) * 2056 + ((lr >> 4) & 1) * 1028 + (lr & 15) * 64 + lane16 * 4;
    *reinterpret_cast<uint4*>(sbuf_g + s_off) =
        make_uint4(sg_u32[0], sg_u32[1], sg_u32[2], sg_u32[3]);
    *reinterpret_cast<uint4*>(sbuf_u + s_off) =
        make_uint4(su_u32[0], su_u32[1], su_u32[2], su_u32[3]);

    float amax_rg = fmaxf(amax_g_loc, __shfl_xor_sync(0xFFFFFFFFu, amax_g_loc, 1));
    amax_rg = fmaxf(amax_rg, __shfl_xor_sync(0xFFFFFFFFu, amax_rg, 2));
    uint8_t exp_rg;
    float inv_rg;
    rceil_e8m0_and_inv(amax_rg, exp_rg, inv_rg);
    const uint32_t qg0 = f32x4_to_e4m3x4(
        dg_v[0] * inv_rg, dg_v[1] * inv_rg, dg_v[2] * inv_rg, dg_v[3] * inv_rg);
    const uint32_t qg1 = f32x4_to_e4m3x4(
        dg_v[4] * inv_rg, dg_v[5] * inv_rg, dg_v[6] * inv_rg, dg_v[7] * inv_rg);
    *reinterpret_cast<uint2*>(dq_row + m_idx * C + f0 + col_off) =
        make_uint2(qg0, qg1);

    float amax_ru = fmaxf(amax_u_loc, __shfl_xor_sync(0xFFFFFFFFu, amax_u_loc, 1));
    amax_ru = fmaxf(amax_ru, __shfl_xor_sync(0xFFFFFFFFu, amax_ru, 2));
    uint8_t exp_ru;
    float inv_ru;
    rceil_e8m0_and_inv(amax_ru, exp_ru, inv_ru);
    const uint32_t qu0 = f32x4_to_e4m3x4(
        du_v[0] * inv_ru, du_v[1] * inv_ru, du_v[2] * inv_ru, du_v[3] * inv_ru);
    const uint32_t qu1 = f32x4_to_e4m3x4(
        du_v[4] * inv_ru, du_v[5] * inv_ru, du_v[6] * inv_ru, du_v[7] * inv_ru);
    *reinterpret_cast<uint2*>(dq_row + m_idx * C + F + f0 + col_off) =
        make_uint2(qu0, qu1);

    if (is_quad_lead) {
      const int sr_idx = (lr & 31) * 16 + (lr >> 5) * 4 + quad;
      smem_sr_g[sr_idx] = exp_rg;
      smem_sr_u[sr_idx] = exp_ru;
    }
  }

  __syncthreads();
  uint8_t* sr_tile_g = ds_row + (pid_m * num_c_tiles + pid_cg) * 512;
  uint8_t* sr_tile_u = ds_row + (pid_m * num_c_tiles + pid_cu) * 512;
  if (tid < 128) {
    reinterpret_cast<uint32_t*>(sr_tile_g)[tid] =
        reinterpret_cast<const uint32_t*>(smem_sr_g)[tid];
  } else {
    reinterpret_cast<uint32_t*>(sr_tile_u)[tid - 128] =
        reinterpret_cast<const uint32_t*>(smem_sr_u)[tid - 128];
  }

  emit_colwise_2d_mxfp8_from_smem<false>(
      sbuf_g, smem_sc, tma_dqcol, ds_col, pad_offs, E, pid_cg, pid_m, M, C, tid);
  __syncthreads();
  emit_colwise_2d_mxfp8_from_smem<true>(
      sbuf_u, smem_sc, tma_dqcol, ds_col, pad_offs, E, pid_cu, pid_m, M, C, tid);
}

// ============================================================================
// 4. Token-Centric Vectorized BF16x8 MoE Permute / Combine & Static 128-Pad
// ============================================================================

// Build inv_slot_TK [T * top_k] int32 mapping flat_idx (t*top_k + k) -> dst_row.
// When orig_offs == nullptr (unpadded), dst_row = s.
// When orig_offs != nullptr (128-padded), dst_row = pad_start + (s - orig_start),
// and if src_of_pad != nullptr, writes src_of_pad[dst_row] = flat_idx (caller pre-fills -1).
__global__ void moe_build_inv_slot_kernel(
    const int64_t* __restrict__ slot_perm,
    const int32_t* __restrict__ orig_offs,
    const int32_t* __restrict__ pad_offs,
    int32_t* __restrict__ inv_slot,
    int32_t* __restrict__ src_of_pad,
    int32_t N,
    int32_t E) {
  const int32_t s = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (s >= N) return;
  int32_t dst_row = s;
  if (orig_offs != nullptr) {
    int32_t lo = 0;
    int32_t hi = E - 1;
    while (lo < hi) {
      const int32_t mid = (lo + hi) >> 1;
      if (s < orig_offs[mid]) {
        hi = mid;
      } else {
        lo = mid + 1;
      }
    }
    const int32_t orig_start = (lo == 0) ? 0 : orig_offs[lo - 1];
    const int32_t pad_start = (lo == 0) ? 0 : pad_offs[lo - 1];
    dst_row = pad_start + (s - orig_start);
  }
  const int32_t flat_idx = static_cast<int32_t>(slot_perm[s]);
  inv_slot[flat_idx] = dst_row;
  if (src_of_pad != nullptr) {
    src_of_pad[dst_row] = flat_idx;
  }
}

// ============================================================================
// 5. Priority 3B: Fused MoE Permute / Combine-Bwd -> Grouped 2D MXFP8 Kernels
// ============================================================================

// Fused MoE permute + zero-pad128 + grouped 2D MXFP8 quantization directly from x_TD!
__global__ __launch_bounds__(256) void moe_permute_to_2d_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ x_TD,
    const int32_t* __restrict__ src_of_pad,
    const int32_t* __restrict__ pad_offs,
    int32_t E,
    int32_t top_k,
    uint8_t* __restrict__ q_row,
    uint8_t* __restrict__ s_row,
    const __grid_constant__ CUtensorMap tma_qcol,
    uint8_t* __restrict__ s_col,
    int64_t R_pad,
    int64_t D) {
  const int64_t pid_d = blockIdx.x;
  const int64_t pid_m = blockIdx.y;
  const int tid = threadIdx.x;
  const int64_t m0 = pid_m * 128;
  const int64_t d0 = pid_d * 128;

  __shared__ alignas(128) uint32_t sbuf[4 * 2056];
  __shared__ int32_t smem_tok[128];
  __shared__ uint8_t smem_sr[512];
  __shared__ uint8_t smem_sc[512];

  if (m0 >= static_cast<int64_t>(pad_offs[E - 1])) {
    emit_colwise_2d_mxfp8_from_smem(
        sbuf, smem_sc, tma_qcol, s_col, pad_offs, E, pid_d, pid_m, R_pad, D, tid);
    return;
  }

  if (tid < 128) {
    const int32_t flat = src_of_pad[m0 + tid];
    smem_tok[tid] = (flat >= 0) ? (flat / top_k) : -1;
  }
  __syncthreads();

  const int lane16 = tid & 15;
  const int rbase = tid >> 4;
  const int col_off = lane16 * 8;
  const int quad = lane16 >> 2;
  const bool is_quad_lead = (lane16 & 3) == 0;

#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int lr = it * 16 + rbase;
    const int64_t m_idx = m0 + lr;
    const int32_t tok = smem_tok[lr];

    uint4 raw = make_uint4(0u, 0u, 0u, 0u);
    if (tok >= 0) {
      raw = *reinterpret_cast<const uint4*>(
          x_TD + static_cast<int64_t>(tok) * D + d0 + col_off);
    }
    const int s_off =
        (lr >> 5) * 2056 + ((lr >> 4) & 1) * 1028 + (lr & 15) * 64 + lane16 * 4;
    *reinterpret_cast<uint4*>(sbuf + s_off) = raw;

    uint32_t acc = 0u;
    acc = bf16x2_abs_max(acc, raw.x);
    acc = bf16x2_abs_max(acc, raw.y);
    acc = bf16x2_abs_max(acc, raw.z);
    acc = bf16x2_abs_max(acc, raw.w);
    const uint32_t max16 =
        ((acc & 0xFFFFu) > (acc >> 16)) ? (acc & 0xFFFFu) : (acc >> 16);
    uint32_t amax_hi = max16 << 16;
    amax_hi = max(amax_hi, __shfl_xor_sync(0xFFFFFFFFu, amax_hi, 1));
    amax_hi = max(amax_hi, __shfl_xor_sync(0xFFFFFFFFu, amax_hi, 2));

    uint8_t exp_r;
    uint32_t inv_x2;
    rceil_e8m0_bf16_bits(amax_hi, exp_r, inv_x2);

    const uint32_t q0 =
        static_cast<uint32_t>(bf16x2_scale_to_e4m3x2(raw.x, inv_x2)) |
        (static_cast<uint32_t>(bf16x2_scale_to_e4m3x2(raw.y, inv_x2)) << 16);
    const uint32_t q1 =
        static_cast<uint32_t>(bf16x2_scale_to_e4m3x2(raw.z, inv_x2)) |
        (static_cast<uint32_t>(bf16x2_scale_to_e4m3x2(raw.w, inv_x2)) << 16);
    *reinterpret_cast<uint2*>(q_row + m_idx * D + d0 + col_off) =
        make_uint2(q0, q1);

    if (is_quad_lead) {
      smem_sr[(lr & 31) * 16 + (lr >> 5) * 4 + quad] = exp_r;
    }
  }

  __syncthreads();
  const int64_t num_d_tiles = D >> 7;
  uint8_t* sr_tile = s_row + (pid_m * num_d_tiles + pid_d) * 512;
  if (tid < 128) {
    reinterpret_cast<uint32_t*>(sr_tile)[tid] =
        reinterpret_cast<const uint32_t*>(smem_sr)[tid];
  }

  emit_colwise_2d_mxfp8_from_smem(
      sbuf, smem_sc, tma_qcol, s_col, pad_offs, E, pid_d, pid_m, R_pad, D, tid);
}

// Fused MoE combine backward drouted + optional dscores + zero-pad128 + grouped 2D MXFP8!
__global__ __launch_bounds__(256) void moe_combine_bwd_drouted_2d_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ dout_TD,
    const __nv_bfloat16* __restrict__ routed_RD,
    const float* __restrict__ scores_flat,
    const int32_t* __restrict__ src_of_pad,
    const int32_t* __restrict__ pad_offs,
    int32_t E,
    int32_t top_k,
    uint8_t* __restrict__ dq_row,
    uint8_t* __restrict__ ds_row,
    const __grid_constant__ CUtensorMap tma_dqcol,
    uint8_t* __restrict__ ds_col,
    float* __restrict__ dscores_flat,
    int64_t R_pad,
    int64_t D) {
  const int64_t pid_d = blockIdx.x;
  const int64_t pid_m = blockIdx.y;
  const int tid = threadIdx.x;
  const int64_t m0 = pid_m * 128;
  const int64_t d0 = pid_d * 128;

  __shared__ alignas(128) uint32_t sbuf[4 * 2056];
  __shared__ int32_t smem_tok[128];
  __shared__ int32_t smem_flat[128];
  __shared__ float smem_sc_w[128];
  __shared__ uint8_t smem_sr[512];
  __shared__ uint8_t smem_sc[512];

  if (m0 >= static_cast<int64_t>(pad_offs[E - 1])) {
    emit_colwise_2d_mxfp8_from_smem(
        sbuf, smem_sc, tma_dqcol, ds_col, pad_offs, E, pid_d, pid_m, R_pad, D, tid);
    return;
  }

  if (tid < 128) {
    const int32_t flat = src_of_pad[m0 + tid];
    smem_flat[tid] = flat;
    if (flat >= 0) {
      smem_tok[tid] = flat / top_k;
      smem_sc_w[tid] = scores_flat[flat];
    } else {
      smem_tok[tid] = -1;
      smem_sc_w[tid] = 0.0f;
    }
  }
  __syncthreads();

  const int lane16 = tid & 15;
  const int rbase = tid >> 4;
  const int col_off = lane16 * 8;
  const int quad = lane16 >> 2;
  const bool is_quad_lead = (lane16 & 3) == 0;
  const bool do_dscores = (dscores_flat != nullptr);

#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int lr = it * 16 + rbase;
    const int64_t m_idx = m0 + lr;
    const int32_t tok = smem_tok[lr];
    const float w = smem_sc_w[lr];

    float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float local_amax = 0.0f;
    float dot_part = 0.0f;
    if (tok >= 0) {
      const uint4 raw = *reinterpret_cast<const uint4*>(
          dout_TD + static_cast<int64_t>(tok) * D + d0 + col_off);
      const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
      uint4 r_raw;
      const __nv_bfloat162* rp = nullptr;
      if (do_dscores) {
        r_raw = *reinterpret_cast<const uint4*>(
            routed_RD + m_idx * D + d0 + col_off);
        rp = reinterpret_cast<const __nv_bfloat162*>(&r_raw);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(p[j]);
        const float a0 = f.x * w;
        const float a1 = f.y * w;
        v[2 * j] = a0;
        v[2 * j + 1] = a1;
        local_amax = fmaxf(local_amax, fmaxf(fabsf(a0), fabsf(a1)));
        if (do_dscores) {
          const float2 rf = __bfloat1622float2(rp[j]);
          dot_part += f.x * rf.x + f.y * rf.y;
        }
      }
    }
    if (do_dscores) {
      const float dot_128 = half_warp_sum_f32(dot_part);
      if (lane16 == 0 && tok >= 0) {
        atomicAdd(dscores_flat + smem_flat[lr], dot_128);
      }
    }

    uint32_t s_u32[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __nv_bfloat162 b2 =
          __float22bfloat162_rn(make_float2(v[2 * j], v[2 * j + 1]));
      s_u32[j] = *reinterpret_cast<const uint32_t*>(&b2);
    }
    const int s_off =
        (lr >> 5) * 2056 + ((lr >> 4) & 1) * 1028 + (lr & 15) * 64 + lane16 * 4;
    *reinterpret_cast<uint4*>(sbuf + s_off) =
        make_uint4(s_u32[0], s_u32[1], s_u32[2], s_u32[3]);

    float amax_r = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, 1));
    amax_r = fmaxf(amax_r, __shfl_xor_sync(0xFFFFFFFFu, amax_r, 2));
    uint8_t exp_r;
    float inv_r;
    rceil_e8m0_and_inv(amax_r, exp_r, inv_r);

    const uint32_t q0 =
        f32x4_to_e4m3x4(v[0] * inv_r, v[1] * inv_r, v[2] * inv_r, v[3] * inv_r);
    const uint32_t q1 =
        f32x4_to_e4m3x4(v[4] * inv_r, v[5] * inv_r, v[6] * inv_r, v[7] * inv_r);
    *reinterpret_cast<uint2*>(dq_row + m_idx * D + d0 + col_off) =
        make_uint2(q0, q1);

    if (is_quad_lead) {
      smem_sr[(lr & 31) * 16 + (lr >> 5) * 4 + quad] = exp_r;
    }
  }

  __syncthreads();
  const int64_t num_d_tiles = D >> 7;
  uint8_t* sr_tile = ds_row + (pid_m * num_d_tiles + pid_d) * 512;
  if (tid < 128) {
    reinterpret_cast<uint32_t*>(sr_tile)[tid] =
        reinterpret_cast<const uint32_t*>(smem_sr)[tid];
  }

  emit_colwise_2d_mxfp8_from_smem(
      sbuf, smem_sc, tma_dqcol, ds_col, pad_offs, E, pid_d, pid_m, R_pad, D, tid);
}

// Standalone dscores backward kernel for Priority 3B (pairs with drouted_2d_mxfp8).
__global__ __launch_bounds__(128) void moe_combine_bwd_dscores_only_bf16x8_kernel(
    const __nv_bfloat16* __restrict__ dout_TD,
    const __nv_bfloat16* __restrict__ routed_RD,
    const int32_t* __restrict__ inv_slot_TK,
    float* __restrict__ dscores_TK,
    int64_t T,
    int64_t D_vec8,
    int32_t top_k) {
  const int64_t t = blockIdx.x;
  if (t >= T) return;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;

  const uint4* dout_row = reinterpret_cast<const uint4*>(dout_TD) + t * D_vec8;
  const uint4* routed_base = reinterpret_cast<const uint4*>(routed_RD);
  const int32_t* inv_t = inv_slot_TK + t * top_k;

  float partial[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int64_t c = tid; c < D_vec8; c += blockDim.x) {
    const uint4 d_raw = dout_row[c];
    const __nv_bfloat162* dp = reinterpret_cast<const __nv_bfloat162*>(&d_raw);
    float dv[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(dp[j]);
      dv[2 * j] = f.x;
      dv[2 * j + 1] = f.y;
    }
    for (int k = 0; k < top_k; ++k) {
      const uint4 r_raw =
          routed_base[static_cast<int64_t>(inv_t[k]) * D_vec8 + c];
      const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&r_raw);
      float dot = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 rf = __bfloat1622float2(rp[j]);
        dot += dv[2 * j] * rf.x + dv[2 * j + 1] * rf.y;
      }
      partial[k] += dot;
    }
  }

  __shared__ float smem_red[4][8];
  for (int k = 0; k < top_k; ++k) {
    const float ws = warp_sum_f32(partial[k]);
    if (lane_id == 0) {
      smem_red[warp_id][k] = ws;
    }
  }
  __syncthreads();
  if (tid < top_k) {
    dscores_TK[t * top_k + tid] = smem_red[0][tid] + smem_red[1][tid] +
                                  smem_red[2][tid] + smem_red[3][tid];
  }
}

// Token-centric BF16x8 permute forward:
// Reads x_TD[t, :] ONCE linearly and scatters to out_RD[inv_slot_TK[t, k], :] for all k.
// Cuts x_TD HBM reads by top_k (4x) vs slot-centric gather.
__global__ __launch_bounds__(128) void moe_permute_fwd_bf16x8_kernel(
    const __nv_bfloat16* __restrict__ x_TD,
    const int32_t* __restrict__ inv_slot_TK,
    __nv_bfloat16* __restrict__ out_RD,
    int64_t T,
    int64_t D_vec8,
    int32_t top_k) {
  const int64_t t = blockIdx.x;
  if (t >= T) return;
  const uint4* src_row = reinterpret_cast<const uint4*>(x_TD) + t * D_vec8;
  uint4* dst_base = reinterpret_cast<uint4*>(out_RD);
  const int32_t* inv_t = inv_slot_TK + t * top_k;

  for (int64_t c = threadIdx.x; c < D_vec8; c += blockDim.x) {
    const uint4 val = src_row[c];
    for (int k = 0; k < top_k; ++k) {
      dst_base[static_cast<int64_t>(inv_t[k]) * D_vec8 + c] = val;
    }
  }
}

// Parallelized zeroing of ONLY the <128 padding rows per expert + trailing rows.
// Grid: E * 128 blocks for expert tails + 256 strided blocks for [pad_offs[E-1], R_pad).
__global__ __launch_bounds__(128) void moe_zero_pad128_tails_kernel(
    __nv_bfloat16* __restrict__ buf_RD,
    const int32_t* __restrict__ orig_offs,
    const int32_t* __restrict__ pad_offs,
    int32_t E,
    int64_t R_pad,
    int64_t D_vec8) {
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t per_expert_blocks = E * 128;
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  uint4* base = reinterpret_cast<uint4*>(buf_RD);

  if (bid < per_expert_blocks) {
    const int32_t e = bid >> 7;
    const int32_t off = bid & 127;
    const int32_t orig_start = (e == 0) ? 0 : orig_offs[e - 1];
    const int32_t count = orig_offs[e] - orig_start;
    const int32_t pad_start = (e == 0) ? 0 : pad_offs[e - 1];
    const int32_t pad_end = pad_offs[e];
    const int64_t r = static_cast<int64_t>(pad_start) + count + off;
    if (r < pad_end) {
      uint4* row = base + r * D_vec8;
      for (int64_t c = threadIdx.x; c < D_vec8; c += blockDim.x) {
        row[c] = zero4;
      }
    }
  } else {
    const int32_t tail_bid = bid - per_expert_blocks;
    const int64_t tail_start = static_cast<int64_t>(pad_offs[E - 1]);
    for (int64_t r = tail_start + tail_bid; r < R_pad; r += 256) {
      uint4* row = base + r * D_vec8;
      for (int64_t c = threadIdx.x; c < D_vec8; c += blockDim.x) {
        row[c] = zero4;
      }
    }
  }
}

// Vectorized BF16x8 permute backward with optional fused add_in_TD (supports in-place dx_TD == add_in_TD):
// dx[t, :] = (add_in != nullptr ? add_in[t, :] : 0) + sum_k grad_out[inv_slot[t, k], :]
__global__ __launch_bounds__(128) void moe_permute_bwd_bf16x8_kernel(
    const __nv_bfloat16* __restrict__ dout_RD,
    const __nv_bfloat16* add_in_TD,
    const int32_t* __restrict__ inv_slot_TK,
    __nv_bfloat16* dx_TD,
    int64_t T,
    int64_t D_vec8,
    int32_t top_k) {
  const int64_t t = blockIdx.x;
  if (t >= T) return;
  const uint4* src_base = reinterpret_cast<const uint4*>(dout_RD);
  const uint4* add_row =
      (add_in_TD != nullptr)
          ? (reinterpret_cast<const uint4*>(add_in_TD) + t * D_vec8)
          : nullptr;
  uint4* dst_row = reinterpret_cast<uint4*>(dx_TD) + t * D_vec8;
  const int32_t* inv_t = inv_slot_TK + t * top_k;

  for (int64_t c = threadIdx.x; c < D_vec8; c += blockDim.x) {
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (add_row != nullptr) {
      const uint4 a_raw = add_row[c];
      const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&a_raw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 af = __bfloat1622float2(ap[j]);
        acc[2 * j] = af.x;
        acc[2 * j + 1] = af.y;
      }
    }
    for (int k = 0; k < top_k; ++k) {
      const uint4 raw = src_base[static_cast<int64_t>(inv_t[k]) * D_vec8 + c];
      const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(p[j]);
        acc[2 * j] += f.x;
        acc[2 * j + 1] += f.y;
      }
    }
    __nv_bfloat162 out_p[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      out_p[j] = __float22bfloat162_rn(make_float2(acc[2 * j], acc[2 * j + 1]));
    }
    dst_row[c] = *reinterpret_cast<const uint4*>(out_p);
  }
}

// Vectorized BF16x8 combine forward with optional fused residual/shared add:
// out[t, :] = (add_in != nullptr ? add_in[t, :] : 0) + sum_k scores[t, k] * routed[inv_slot[t, k], :]
__global__ __launch_bounds__(128) void moe_combine_fwd_bf16x8_kernel(
    const __nv_bfloat16* __restrict__ routed_RD,
    const __nv_bfloat16* __restrict__ add_in_TD,
    const float* __restrict__ scores_TK,
    const int32_t* __restrict__ inv_slot_TK,
    __nv_bfloat16* __restrict__ out_TD,
    int64_t T,
    int64_t D_vec8,
    int32_t top_k) {
  const int64_t t = blockIdx.x;
  if (t >= T) return;
  const uint4* src_base = reinterpret_cast<const uint4*>(routed_RD);
  const uint4* add_row =
      (add_in_TD != nullptr)
          ? (reinterpret_cast<const uint4*>(add_in_TD) + t * D_vec8)
          : nullptr;
  uint4* dst_row = reinterpret_cast<uint4*>(out_TD) + t * D_vec8;
  const int32_t* inv_t = inv_slot_TK + t * top_k;
  const float* sc_t = scores_TK + t * top_k;

  for (int64_t c = threadIdx.x; c < D_vec8; c += blockDim.x) {
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (add_row != nullptr) {
      const uint4 a_raw = add_row[c];
      const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&a_raw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 af = __bfloat1622float2(ap[j]);
        acc[2 * j] = af.x;
        acc[2 * j + 1] = af.y;
      }
    }
    for (int k = 0; k < top_k; ++k) {
      const float w = sc_t[k];
      const uint4 raw = src_base[static_cast<int64_t>(inv_t[k]) * D_vec8 + c];
      const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(p[j]);
        acc[2 * j] += f.x * w;
        acc[2 * j + 1] += f.y * w;
      }
    }
    __nv_bfloat162 out_p[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      out_p[j] = __float22bfloat162_rn(make_float2(acc[2 * j], acc[2 * j + 1]));
    }
    dst_row[c] = *reinterpret_cast<const uint4*>(out_p);
  }
}

// Single fused token-centric combine backward:
// Reads dout_TD[t, :] ONCE linearly, writes drouted_RD[inv_slot[t, k], :] = grad_out * scores[t, k],
// and computes dscores[t, k] = dot(grad_out[t, :], routed_RD[inv_slot[t, k], :]).
__global__ __launch_bounds__(128) void moe_combine_bwd_fused_bf16x8_kernel(
    const __nv_bfloat16* __restrict__ dout_TD,
    const __nv_bfloat16* __restrict__ routed_RD,
    const float* __restrict__ scores_TK,
    const int32_t* __restrict__ inv_slot_TK,
    __nv_bfloat16* __restrict__ drouted_RD,
    float* __restrict__ dscores_TK,
    int64_t T,
    int64_t D_vec8,
    int32_t top_k) {
  const int64_t t = blockIdx.x;
  if (t >= T) return;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;

  const uint4* dout_row = reinterpret_cast<const uint4*>(dout_TD) + t * D_vec8;
  const uint4* routed_base = reinterpret_cast<const uint4*>(routed_RD);
  uint4* drouted_base = reinterpret_cast<uint4*>(drouted_RD);
  const int32_t* inv_t = inv_slot_TK + t * top_k;
  const float* sc_t = scores_TK + t * top_k;

  float partial[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int64_t c = tid; c < D_vec8; c += blockDim.x) {
    const uint4 d_raw = dout_row[c];
    const __nv_bfloat162* dp = reinterpret_cast<const __nv_bfloat162*>(&d_raw);
    float dv[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(dp[j]);
      dv[2 * j] = f.x;
      dv[2 * j + 1] = f.y;
    }
    for (int k = 0; k < top_k; ++k) {
      const int64_t dst = static_cast<int64_t>(inv_t[k]);
      const float w = sc_t[k];
      __nv_bfloat162 out_p[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        out_p[j] = __float22bfloat162_rn(
            make_float2(dv[2 * j] * w, dv[2 * j + 1] * w));
      }
      drouted_base[dst * D_vec8 + c] = *reinterpret_cast<const uint4*>(out_p);

      const uint4 r_raw = routed_base[dst * D_vec8 + c];
      const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&r_raw);
      float dot = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 rf = __bfloat1622float2(rp[j]);
        dot += dv[2 * j] * rf.x + dv[2 * j + 1] * rf.y;
      }
      partial[k] += dot;
    }
  }

  __shared__ float smem_red[4][8];
  for (int k = 0; k < top_k; ++k) {
    const float ws = warp_sum_f32(partial[k]);
    if (lane_id == 0) {
      smem_red[warp_id][k] = ws;
    }
  }
  __syncthreads();
  if (tid < top_k) {
    dscores_TK[t * top_k + tid] = smem_red[0][tid] + smem_red[1][tid] +
                                  smem_red[2][tid] + smem_red[3][tid];
  }
}

}  // namespace

void kda_online_ce_lse(
    tvm::ffi::TensorView lse_out,
    tvm::ffi::TensorView loss_out,
    tvm::ffi::TensorView logits,
    tvm::ffi::TensorView labels,
    int64_t ignore_index) {
  require_bf16(logits, "logits");
  require_f32(lse_out, "lse_out");
  require_f32(loss_out, "loss_out");
  const int64_t M = logits.size(0);
  const int64_t V = logits.size(1);
  require(V % 8 == 0, "kda_online_ce_lse: V must be multiple of 8");
  cudaStream_t stream = stream_of(logits);
  online_ce_lse_bf16_kernel<<<static_cast<uint32_t>(M), 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr()),
      reinterpret_cast<const int64_t*>(labels.data_ptr()),
      reinterpret_cast<float*>(lse_out.data_ptr()),
      reinterpret_cast<float*>(loss_out.data_ptr()),
      V,
      ignore_index);
  check_launch("online_ce_lse_bf16_kernel");
}

void kda_ce_dlogits_2d_mxfp8(
    tvm::ffi::TensorView dq_row,
    tvm::ffi::TensorView ds_row,
    tvm::ffi::TensorView dq_col,
    tvm::ffi::TensorView ds_col,
    tvm::ffi::TensorView logits,
    tvm::ffi::TensorView labels,
    tvm::ffi::TensorView lse_in,
    tvm::ffi::TensorView inv_gvt,
    int64_t ignore_index) {
  require_bf16(logits, "logits");
  require_f32(lse_in, "lse_in");
  require_f32(inv_gvt, "inv_gvt");
  const int64_t M = logits.size(0);
  const int64_t V = logits.size(1);
  require(M % 128 == 0 && V % 128 == 0,
          "kda_ce_dlogits_2d_mxfp8: M and V must be multiples of 128");
  cudaStream_t stream = stream_of(logits);
  dim3 grid(static_cast<uint32_t>(V / 128), static_cast<uint32_t>(M / 128));
  ce_dlogits_2d_mxfp8_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr()),
      reinterpret_cast<const int64_t*>(labels.data_ptr()),
      reinterpret_cast<const float*>(lse_in.data_ptr()),
      reinterpret_cast<const float*>(inv_gvt.data_ptr()),
      reinterpret_cast<uint8_t*>(dq_row.data_ptr()),
      reinterpret_cast<uint8_t*>(ds_row.data_ptr()),
      reinterpret_cast<uint8_t*>(dq_col.data_ptr()),
      reinterpret_cast<uint8_t*>(ds_col.data_ptr()),
      M,
      V,
      ignore_index);
  check_launch("ce_dlogits_2d_mxfp8_kernel");
}

void kda_ce_dlogits_bf16_col_mxfp8(
    tvm::ffi::TensorView logits_inout,
    tvm::ffi::TensorView dq_col,
    tvm::ffi::TensorView ds_col,
    tvm::ffi::TensorView labels,
    tvm::ffi::TensorView lse_in,
    tvm::ffi::TensorView inv_gvt,
    int64_t ignore_index) {
  require_bf16(logits_inout, "logits_inout");
  require_f32(lse_in, "lse_in");
  require_f32(inv_gvt, "inv_gvt");
  const int64_t M = logits_inout.size(0);
  const int64_t V = logits_inout.size(1);
  require(M % 128 == 0 && V % 128 == 0,
          "kda_ce_dlogits_bf16_col_mxfp8: M and V must be multiples of 128");
  cudaStream_t stream = stream_of(logits_inout);
  const CUtensorMap tma_logits = make_tma_2d_map(
      logits_inout.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      static_cast<uint64_t>(V),
      static_cast<uint64_t>(M),
      static_cast<uint64_t>(V) * 2u);
  const CUtensorMap tma_dq_col = make_tma_2d_map(
      dq_col.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      static_cast<uint64_t>(M),
      static_cast<uint64_t>(V),
      static_cast<uint64_t>(M));
  dim3 grid(static_cast<uint32_t>(V / 128), static_cast<uint32_t>(M / 128));
  ce_dlogits_bf16_col_mxfp8_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const int64_t*>(labels.data_ptr()),
      reinterpret_cast<const float*>(lse_in.data_ptr()),
      reinterpret_cast<const float*>(inv_gvt.data_ptr()),
      reinterpret_cast<uint8_t*>(ds_col.data_ptr()),
      tma_logits,
      tma_dq_col,
      M,
      V,
      ignore_index);
  check_launch("ce_dlogits_bf16_col_mxfp8_kernel");
}

void kda_gated_rms_norm_2d_mxfp8_fwd(
    tvm::ffi::TensorView q_row,
    tvm::ffi::TensorView s_row,
    tvm::ffi::TensorView q_col,
    tvm::ffi::TensorView s_col,
    tvm::ffi::TensorView inv_rms,
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView gate,
    tvm::ffi::TensorView weight,
    double eps) {
  require_bf16(input, "input");
  require_bf16(gate, "gate");
  require_bf16(weight, "weight");
  require_f32(inv_rms, "inv_rms");
  require_contiguous(input, "input");
  require_contiguous(gate, "gate");
  require_contiguous(weight, "weight");
  require_contiguous(inv_rms, "inv_rms");
  const int64_t T = input.size(0);
  const int64_t D = input.size(1);
  require(T % 128 == 0 && D % 128 == 0 && weight.size(0) == 128,
          "kda_gated_rms_norm_2d_mxfp8_fwd: expected [T, H*128] with T%128==0 and weight[128]");
  const int64_t H = D >> 7;
  cudaStream_t stream = stream_of(input);
  const CUtensorMap tma_qcol = make_tma_2d_map(
      q_col.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      static_cast<uint64_t>(T),
      static_cast<uint64_t>(D),
      static_cast<uint64_t>(T));
  dim3 grid(static_cast<uint32_t>(H), static_cast<uint32_t>(T / 128));
  gated_rms_norm_2d_mxfp8_fwd_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(input.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
      reinterpret_cast<float*>(inv_rms.data_ptr()),
      reinterpret_cast<uint8_t*>(q_row.data_ptr()),
      reinterpret_cast<uint8_t*>(s_row.data_ptr()),
      reinterpret_cast<uint8_t*>(s_col.data_ptr()),
      tma_qcol,
      T,
      H,
      static_cast<float>(eps));
  check_launch("gated_rms_norm_2d_mxfp8_fwd_kernel");
}

void kda_situ_glu_2d_mxfp8_fwd(
    tvm::ffi::TensorView q_row,
    tvm::ffi::TensorView s_row,
    tvm::ffi::TensorView q_col,
    tvm::ffi::TensorView s_col,
    tvm::ffi::TensorView gate_up,
    double beta,
    double linear_beta,
    bool has_linear_beta) {
  require_bf16(gate_up, "gate_up");
  const int64_t M = gate_up.size(0);
  const int64_t F = gate_up.size(1) / 2;
  require(M % 128 == 0 && F % 128 == 0,
          "kda_situ_glu_2d_mxfp8_fwd: M and F must be multiples of 128");
  cudaStream_t stream = stream_of(gate_up);
  const CUtensorMap tma_qcol = make_tma_2d_map(
      q_col.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      static_cast<uint64_t>(M),
      static_cast<uint64_t>(F),
      static_cast<uint64_t>(M));
  dim3 grid(static_cast<uint32_t>(F / 128), static_cast<uint32_t>(M / 128));
  const float b = static_cast<float>(beta);
  const float lb = static_cast<float>(linear_beta);
  situ_glu_2d_mxfp8_fwd_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(gate_up.data_ptr()),
      nullptr,
      0,
      reinterpret_cast<uint8_t*>(q_row.data_ptr()),
      reinterpret_cast<uint8_t*>(s_row.data_ptr()),
      tma_qcol,
      reinterpret_cast<uint8_t*>(s_col.data_ptr()),
      M,
      F,
      b,
      1.0f / b,
      lb,
      has_linear_beta ? (1.0f / lb) : 0.0f,
      has_linear_beta);
  check_launch("situ_glu_2d_mxfp8_fwd_kernel");
}

void kda_situ_glu_2d_mxfp8_fwd_grouped(
    tvm::ffi::TensorView q_row,
    tvm::ffi::TensorView s_row,
    tvm::ffi::TensorView q_col,
    tvm::ffi::TensorView s_col,
    tvm::ffi::TensorView gate_up,
    tvm::ffi::TensorView pad_offs,
    double beta,
    double linear_beta,
    bool has_linear_beta) {
  require_bf16(gate_up, "gate_up");
  require_i32(pad_offs, "pad_offs");
  const int64_t M = gate_up.size(0);
  const int64_t F = gate_up.size(1) / 2;
  const int32_t E = static_cast<int32_t>(pad_offs.size(0));
  require(M % 128 == 0 && F % 128 == 0,
          "kda_situ_glu_2d_mxfp8_fwd_grouped: M and F must be multiples of 128");
  cudaStream_t stream = stream_of(gate_up);
  const CUtensorMap tma_qcol = make_tma_2d_map(
      q_col.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      static_cast<uint64_t>(M),
      static_cast<uint64_t>(F),
      static_cast<uint64_t>(M));
  dim3 grid(static_cast<uint32_t>(F / 128), static_cast<uint32_t>(M / 128));
  const float b = static_cast<float>(beta);
  const float lb = static_cast<float>(linear_beta);
  situ_glu_2d_mxfp8_fwd_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(gate_up.data_ptr()),
      reinterpret_cast<const int32_t*>(pad_offs.data_ptr()),
      E,
      reinterpret_cast<uint8_t*>(q_row.data_ptr()),
      reinterpret_cast<uint8_t*>(s_row.data_ptr()),
      tma_qcol,
      reinterpret_cast<uint8_t*>(s_col.data_ptr()),
      M,
      F,
      b,
      1.0f / b,
      lb,
      has_linear_beta ? (1.0f / lb) : 0.0f,
      has_linear_beta);
  check_launch("situ_glu_2d_mxfp8_fwd_kernel");
}

void kda_situ_glu_bwd_2d_mxfp8(
    tvm::ffi::TensorView dq_row,
    tvm::ffi::TensorView ds_row,
    tvm::ffi::TensorView dq_col,
    tvm::ffi::TensorView ds_col,
    tvm::ffi::TensorView gate_up,
    tvm::ffi::TensorView dh_in,
    double beta,
    double linear_beta,
    bool has_linear_beta) {
  require_bf16(gate_up, "gate_up");
  require_bf16(dh_in, "dh_in");
  const int64_t M = gate_up.size(0);
  const int64_t F = gate_up.size(1) / 2;
  const int64_t C = 2 * F;
  require(M % 128 == 0 && F % 128 == 0,
          "kda_situ_glu_bwd_2d_mxfp8: M and F must be multiples of 128");
  cudaStream_t stream = stream_of(gate_up);
  constexpr size_t kSmemBytes = 2 * 4 * 2056 * sizeof(uint32_t) + 128;
  const int dev_id = gate_up.device().device_id;
  static bool smem_configured[16] = {};
  if (dev_id >= 0 && dev_id < 16 && !smem_configured[dev_id]) {
    cudaFuncSetAttribute(
        situ_glu_bwd_2d_mxfp8_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSmemBytes));
    smem_configured[dev_id] = true;
  } else if (dev_id < 0 || dev_id >= 16) {
    cudaFuncSetAttribute(
        situ_glu_bwd_2d_mxfp8_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSmemBytes));
  }
  const CUtensorMap tma_dqcol = make_tma_2d_map(
      dq_col.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      static_cast<uint64_t>(M),
      static_cast<uint64_t>(C),
      static_cast<uint64_t>(M));
  dim3 grid(static_cast<uint32_t>(F / 128), static_cast<uint32_t>(M / 128));
  const float b = static_cast<float>(beta);
  const float lb = static_cast<float>(linear_beta);
  situ_glu_bwd_2d_mxfp8_kernel<<<grid, 256, kSmemBytes, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(gate_up.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(dh_in.data_ptr()),
      nullptr,
      0,
      reinterpret_cast<uint8_t*>(dq_row.data_ptr()),
      reinterpret_cast<uint8_t*>(ds_row.data_ptr()),
      tma_dqcol,
      reinterpret_cast<uint8_t*>(ds_col.data_ptr()),
      M,
      F,
      b,
      1.0f / b,
      lb,
      has_linear_beta ? (1.0f / lb) : 0.0f,
      has_linear_beta);
  check_launch("situ_glu_bwd_2d_mxfp8_kernel");
}

void kda_situ_glu_bwd_2d_mxfp8_grouped(
    tvm::ffi::TensorView dq_row,
    tvm::ffi::TensorView ds_row,
    tvm::ffi::TensorView dq_col,
    tvm::ffi::TensorView ds_col,
    tvm::ffi::TensorView gate_up,
    tvm::ffi::TensorView dh_in,
    tvm::ffi::TensorView pad_offs,
    double beta,
    double linear_beta,
    bool has_linear_beta) {
  require_bf16(gate_up, "gate_up");
  require_bf16(dh_in, "dh_in");
  require_i32(pad_offs, "pad_offs");
  const int64_t M = gate_up.size(0);
  const int64_t F = gate_up.size(1) / 2;
  const int64_t C = 2 * F;
  const int32_t E = static_cast<int32_t>(pad_offs.size(0));
  require(M % 128 == 0 && F % 128 == 0,
          "kda_situ_glu_bwd_2d_mxfp8_grouped: M and F must be multiples of 128");
  cudaStream_t stream = stream_of(gate_up);
  constexpr size_t kSmemBytes = 2 * 4 * 2056 * sizeof(uint32_t) + 128;
  const int dev_id = gate_up.device().device_id;
  static bool smem_configured[16] = {};
  if (dev_id >= 0 && dev_id < 16 && !smem_configured[dev_id]) {
    cudaFuncSetAttribute(
        situ_glu_bwd_2d_mxfp8_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSmemBytes));
    smem_configured[dev_id] = true;
  } else if (dev_id < 0 || dev_id >= 16) {
    cudaFuncSetAttribute(
        situ_glu_bwd_2d_mxfp8_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSmemBytes));
  }
  const CUtensorMap tma_dqcol = make_tma_2d_map(
      dq_col.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      static_cast<uint64_t>(M),
      static_cast<uint64_t>(C),
      static_cast<uint64_t>(M));
  dim3 grid(static_cast<uint32_t>(F / 128), static_cast<uint32_t>(M / 128));
  const float b = static_cast<float>(beta);
  const float lb = static_cast<float>(linear_beta);
  situ_glu_bwd_2d_mxfp8_kernel<<<grid, 256, kSmemBytes, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(gate_up.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(dh_in.data_ptr()),
      reinterpret_cast<const int32_t*>(pad_offs.data_ptr()),
      E,
      reinterpret_cast<uint8_t*>(dq_row.data_ptr()),
      reinterpret_cast<uint8_t*>(ds_row.data_ptr()),
      tma_dqcol,
      reinterpret_cast<uint8_t*>(ds_col.data_ptr()),
      M,
      F,
      b,
      1.0f / b,
      lb,
      has_linear_beta ? (1.0f / lb) : 0.0f,
      has_linear_beta);
  check_launch("situ_glu_bwd_2d_mxfp8_kernel");
}

void kda_moe_build_inv_slot(
    tvm::ffi::TensorView inv_slot_TK,
    tvm::ffi::TensorView slot_perm,
    tvm::ffi::TensorView orig_offs,
    tvm::ffi::TensorView pad_offs,
    bool use_pad128) {
  require_i32(inv_slot_TK, "inv_slot_TK");
  const int32_t N = static_cast<int32_t>(slot_perm.size(0));
  const int32_t E = use_pad128 ? static_cast<int32_t>(orig_offs.size(0)) : 0;
  if (use_pad128) {
    require_i32(orig_offs, "orig_offs");
    require_i32(pad_offs, "pad_offs");
  }
  cudaStream_t stream = stream_of(inv_slot_TK);
  const int threads = 256;
  const int blocks = (N + threads - 1) / threads;
  moe_build_inv_slot_kernel<<<blocks, threads, 0, stream>>>(
      reinterpret_cast<const int64_t*>(slot_perm.data_ptr()),
      use_pad128 ? reinterpret_cast<const int32_t*>(orig_offs.data_ptr())
                 : nullptr,
      use_pad128 ? reinterpret_cast<const int32_t*>(pad_offs.data_ptr())
                 : nullptr,
      reinterpret_cast<int32_t*>(inv_slot_TK.data_ptr()),
      nullptr,
      N,
      E);
  check_launch("moe_build_inv_slot_kernel");
}

void kda_moe_build_pad128_maps(
    tvm::ffi::TensorView inv_slot_TK,
    tvm::ffi::TensorView src_of_pad_R,
    tvm::ffi::TensorView slot_perm,
    tvm::ffi::TensorView orig_offs,
    tvm::ffi::TensorView pad_offs) {
  require_i32(inv_slot_TK, "inv_slot_TK");
  require_i32(src_of_pad_R, "src_of_pad_R");
  require_i32(orig_offs, "orig_offs");
  require_i32(pad_offs, "pad_offs");
  const int32_t N = static_cast<int32_t>(slot_perm.size(0));
  const int32_t E = static_cast<int32_t>(orig_offs.size(0));
  cudaStream_t stream = stream_of(inv_slot_TK);
  const int threads = 256;
  const int blocks = (N + threads - 1) / threads;
  moe_build_inv_slot_kernel<<<blocks, threads, 0, stream>>>(
      reinterpret_cast<const int64_t*>(slot_perm.data_ptr()),
      reinterpret_cast<const int32_t*>(orig_offs.data_ptr()),
      reinterpret_cast<const int32_t*>(pad_offs.data_ptr()),
      reinterpret_cast<int32_t*>(inv_slot_TK.data_ptr()),
      reinterpret_cast<int32_t*>(src_of_pad_R.data_ptr()),
      N,
      E);
  check_launch("moe_build_inv_slot_kernel");
}

void kda_moe_permute_to_2d_mxfp8(
    tvm::ffi::TensorView q_row,
    tvm::ffi::TensorView s_row,
    tvm::ffi::TensorView q_col,
    tvm::ffi::TensorView s_col,
    tvm::ffi::TensorView x_TD,
    tvm::ffi::TensorView src_of_pad_R,
    tvm::ffi::TensorView pad_offs,
    int64_t top_k) {
  require_bf16(x_TD, "x_TD");
  require_i32(src_of_pad_R, "src_of_pad_R");
  require_i32(pad_offs, "pad_offs");
  const int64_t R_pad = src_of_pad_R.size(0);
  const int64_t D = x_TD.size(1);
  const int32_t E = static_cast<int32_t>(pad_offs.size(0));
  require(R_pad % 128 == 0 && D % 128 == 0,
          "kda_moe_permute_to_2d_mxfp8: R_pad and D must be multiples of 128");
  cudaStream_t stream = stream_of(x_TD);
  const CUtensorMap tma_qcol = make_tma_2d_map(
      q_col.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      static_cast<uint64_t>(R_pad),
      static_cast<uint64_t>(D),
      static_cast<uint64_t>(R_pad));
  dim3 grid(static_cast<uint32_t>(D / 128), static_cast<uint32_t>(R_pad / 128));
  moe_permute_to_2d_mxfp8_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x_TD.data_ptr()),
      reinterpret_cast<const int32_t*>(src_of_pad_R.data_ptr()),
      reinterpret_cast<const int32_t*>(pad_offs.data_ptr()),
      E,
      static_cast<int32_t>(top_k),
      reinterpret_cast<uint8_t*>(q_row.data_ptr()),
      reinterpret_cast<uint8_t*>(s_row.data_ptr()),
      tma_qcol,
      reinterpret_cast<uint8_t*>(s_col.data_ptr()),
      R_pad,
      D);
  check_launch("moe_permute_to_2d_mxfp8_kernel");
}

void kda_moe_combine_bwd_to_2d_mxfp8(
    tvm::ffi::TensorView dq_row,
    tvm::ffi::TensorView ds_row,
    tvm::ffi::TensorView dq_col,
    tvm::ffi::TensorView ds_col,
    tvm::ffi::TensorView dscores_TK,
    tvm::ffi::TensorView dout_TD,
    tvm::ffi::TensorView routed_RD,
    tvm::ffi::TensorView scores_TK,
    tvm::ffi::TensorView src_of_pad_R,
    tvm::ffi::TensorView inv_slot_TK,
    tvm::ffi::TensorView pad_offs,
    bool compute_dscores) {
  require_bf16(dout_TD, "dout_TD");
  require_bf16(routed_RD, "routed_RD");
  require_f32(scores_TK, "scores_TK");
  require_f32(dscores_TK, "dscores_TK");
  require_i32(src_of_pad_R, "src_of_pad_R");
  require_i32(inv_slot_TK, "inv_slot_TK");
  require_i32(pad_offs, "pad_offs");
  const int64_t T = dout_TD.size(0);
  const int64_t D = dout_TD.size(1);
  const int64_t R_pad = src_of_pad_R.size(0);
  const int32_t E = static_cast<int32_t>(pad_offs.size(0));
  const int32_t top_k = static_cast<int32_t>(scores_TK.size(1));
  require(R_pad % 128 == 0 && D % 128 == 0 && top_k <= 8,
          "kda_moe_combine_bwd_to_2d_mxfp8: R_pad/D must be multiples of 128, top_k <= 8");
  cudaStream_t stream = stream_of(dout_TD);
  if (compute_dscores) {
    cudaMemsetAsync(
        dscores_TK.data_ptr(), 0, sizeof(float) * T * top_k, stream);
  }
  const CUtensorMap tma_dqcol = make_tma_2d_map(
      dq_col.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      static_cast<uint64_t>(R_pad),
      static_cast<uint64_t>(D),
      static_cast<uint64_t>(R_pad));
  dim3 grid(static_cast<uint32_t>(D / 128), static_cast<uint32_t>(R_pad / 128));
  moe_combine_bwd_drouted_2d_mxfp8_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(dout_TD.data_ptr()),
      compute_dscores ? reinterpret_cast<const __nv_bfloat16*>(routed_RD.data_ptr())
                      : nullptr,
      reinterpret_cast<const float*>(scores_TK.data_ptr()),
      reinterpret_cast<const int32_t*>(src_of_pad_R.data_ptr()),
      reinterpret_cast<const int32_t*>(pad_offs.data_ptr()),
      E,
      top_k,
      reinterpret_cast<uint8_t*>(dq_row.data_ptr()),
      reinterpret_cast<uint8_t*>(ds_row.data_ptr()),
      tma_dqcol,
      reinterpret_cast<uint8_t*>(ds_col.data_ptr()),
      compute_dscores ? reinterpret_cast<float*>(dscores_TK.data_ptr())
                      : nullptr,
      R_pad,
      D);
  check_launch("moe_combine_bwd_drouted_2d_mxfp8_kernel");
}

void kda_moe_permute_fwd(
    tvm::ffi::TensorView out_RD,
    tvm::ffi::TensorView x_TD,
    tvm::ffi::TensorView inv_slot_TK) {
  require_bf16(out_RD, "out_RD");
  require_bf16(x_TD, "x_TD");
  require_i32(inv_slot_TK, "inv_slot_TK");
  const int64_t T = x_TD.size(0);
  const int64_t D = x_TD.size(1);
  const int32_t top_k = static_cast<int32_t>(inv_slot_TK.size(1));
  require(D % 8 == 0, "kda_moe_permute_fwd: D must be multiple of 8");
  cudaStream_t stream = stream_of(x_TD);
  moe_permute_fwd_bf16x8_kernel<<<static_cast<uint32_t>(T), 128, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x_TD.data_ptr()),
      reinterpret_cast<const int32_t*>(inv_slot_TK.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out_RD.data_ptr()),
      T,
      D / 8,
      top_k);
  check_launch("moe_permute_fwd_bf16x8_kernel");
}

void kda_moe_zero_pad128_tails(
    tvm::ffi::TensorView buf_RD,
    tvm::ffi::TensorView orig_offs,
    tvm::ffi::TensorView pad_offs) {
  require_bf16(buf_RD, "buf_RD");
  require_i32(orig_offs, "orig_offs");
  require_i32(pad_offs, "pad_offs");
  const int32_t E = static_cast<int32_t>(orig_offs.size(0));
  const int64_t R_pad = buf_RD.size(0);
  const int64_t D = buf_RD.size(1);
  require(D % 8 == 0, "kda_moe_zero_pad128_tails: D must be multiple of 8");
  cudaStream_t stream = stream_of(buf_RD);
  const uint32_t grid = static_cast<uint32_t>(E * 128 + 256);
  moe_zero_pad128_tails_kernel<<<grid, 128, 0, stream>>>(
      reinterpret_cast<__nv_bfloat16*>(buf_RD.data_ptr()),
      reinterpret_cast<const int32_t*>(orig_offs.data_ptr()),
      reinterpret_cast<const int32_t*>(pad_offs.data_ptr()),
      E,
      R_pad,
      D / 8);
  check_launch("moe_zero_pad128_tails_kernel");
}

void kda_moe_permute_bwd(
    tvm::ffi::TensorView dx_TD,
    tvm::ffi::TensorView dout_RD,
    tvm::ffi::TensorView inv_slot_TK) {
  require_bf16(dx_TD, "dx_TD");
  require_bf16(dout_RD, "dout_RD");
  require_i32(inv_slot_TK, "inv_slot_TK");
  const int64_t T = dx_TD.size(0);
  const int64_t D = dx_TD.size(1);
  const int32_t top_k = static_cast<int32_t>(inv_slot_TK.size(1));
  require(D % 8 == 0, "kda_moe_permute_bwd: D must be multiple of 8");
  cudaStream_t stream = stream_of(dx_TD);
  moe_permute_bwd_bf16x8_kernel<<<static_cast<uint32_t>(T), 128, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(dout_RD.data_ptr()),
      nullptr,
      reinterpret_cast<const int32_t*>(inv_slot_TK.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(dx_TD.data_ptr()),
      T,
      D / 8,
      top_k);
  check_launch("moe_permute_bwd_bf16x8_kernel");
}

void kda_moe_permute_bwd_add(
    tvm::ffi::TensorView dx_TD,
    tvm::ffi::TensorView dout_RD,
    tvm::ffi::TensorView add_in_TD,
    tvm::ffi::TensorView inv_slot_TK) {
  require_bf16(dx_TD, "dx_TD");
  require_bf16(dout_RD, "dout_RD");
  require_bf16(add_in_TD, "add_in_TD");
  require_i32(inv_slot_TK, "inv_slot_TK");
  const int64_t T = dx_TD.size(0);
  const int64_t D = dx_TD.size(1);
  const int32_t top_k = static_cast<int32_t>(inv_slot_TK.size(1));
  require(D % 8 == 0, "kda_moe_permute_bwd_add: D must be multiple of 8");
  cudaStream_t stream = stream_of(dx_TD);
  moe_permute_bwd_bf16x8_kernel<<<static_cast<uint32_t>(T), 128, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(dout_RD.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(add_in_TD.data_ptr()),
      reinterpret_cast<const int32_t*>(inv_slot_TK.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(dx_TD.data_ptr()),
      T,
      D / 8,
      top_k);
  check_launch("moe_permute_bwd_bf16x8_kernel");
}

void kda_moe_combine_fwd(
    tvm::ffi::TensorView out_TD,
    tvm::ffi::TensorView routed_RD,
    tvm::ffi::TensorView scores_TK,
    tvm::ffi::TensorView inv_slot_TK) {
  require_bf16(out_TD, "out_TD");
  require_bf16(routed_RD, "routed_RD");
  require_f32(scores_TK, "scores_TK");
  require_i32(inv_slot_TK, "inv_slot_TK");
  const int64_t T = out_TD.size(0);
  const int64_t D = out_TD.size(1);
  const int32_t top_k = static_cast<int32_t>(scores_TK.size(1));
  require(D % 8 == 0, "kda_moe_combine_fwd: D must be multiple of 8");
  cudaStream_t stream = stream_of(out_TD);
  moe_combine_fwd_bf16x8_kernel<<<static_cast<uint32_t>(T), 128, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(routed_RD.data_ptr()),
      nullptr,
      reinterpret_cast<const float*>(scores_TK.data_ptr()),
      reinterpret_cast<const int32_t*>(inv_slot_TK.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out_TD.data_ptr()),
      T,
      D / 8,
      top_k);
  check_launch("moe_combine_fwd_bf16x8_kernel");
}

void kda_moe_combine_fwd_add(
    tvm::ffi::TensorView out_TD,
    tvm::ffi::TensorView routed_RD,
    tvm::ffi::TensorView add_in_TD,
    tvm::ffi::TensorView scores_TK,
    tvm::ffi::TensorView inv_slot_TK) {
  require_bf16(out_TD, "out_TD");
  require_bf16(routed_RD, "routed_RD");
  require_bf16(add_in_TD, "add_in_TD");
  require_f32(scores_TK, "scores_TK");
  require_i32(inv_slot_TK, "inv_slot_TK");
  const int64_t T = out_TD.size(0);
  const int64_t D = out_TD.size(1);
  const int32_t top_k = static_cast<int32_t>(scores_TK.size(1));
  require(D % 8 == 0, "kda_moe_combine_fwd_add: D must be multiple of 8");
  cudaStream_t stream = stream_of(out_TD);
  moe_combine_fwd_bf16x8_kernel<<<static_cast<uint32_t>(T), 128, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(routed_RD.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(add_in_TD.data_ptr()),
      reinterpret_cast<const float*>(scores_TK.data_ptr()),
      reinterpret_cast<const int32_t*>(inv_slot_TK.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out_TD.data_ptr()),
      T,
      D / 8,
      top_k);
  check_launch("moe_combine_fwd_bf16x8_kernel");
}

void kda_moe_combine_bwd(
    tvm::ffi::TensorView drouted_RD,
    tvm::ffi::TensorView dscores_TK,
    tvm::ffi::TensorView dout_TD,
    tvm::ffi::TensorView routed_RD,
    tvm::ffi::TensorView scores_TK,
    tvm::ffi::TensorView inv_slot_TK) {
  require_bf16(drouted_RD, "drouted_RD");
  require_bf16(dout_TD, "dout_TD");
  require_bf16(routed_RD, "routed_RD");
  require_f32(dscores_TK, "dscores_TK");
  require_f32(scores_TK, "scores_TK");
  require_i32(inv_slot_TK, "inv_slot_TK");
  const int64_t T = dout_TD.size(0);
  const int64_t D = dout_TD.size(1);
  const int32_t top_k = static_cast<int32_t>(scores_TK.size(1));
  require(D % 8 == 0 && top_k <= 8,
          "kda_moe_combine_bwd: D must be multiple of 8 and top_k <= 8");
  cudaStream_t stream = stream_of(dout_TD);
  moe_combine_bwd_fused_bf16x8_kernel<<<static_cast<uint32_t>(T), 128, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(dout_TD.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(routed_RD.data_ptr()),
      reinterpret_cast<const float*>(scores_TK.data_ptr()),
      reinterpret_cast<const int32_t*>(inv_slot_TK.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(drouted_RD.data_ptr()),
      reinterpret_cast<float*>(dscores_TK.data_ptr()),
      T,
      D / 8,
      top_k);
  check_launch("moe_combine_bwd_fused_bf16x8_kernel");
}

// ============================================================================
// 5. Fused Warpdrive GQA-KDA Prep, Tail-Zero, Gate-Monitor, and Post Kernels
// ============================================================================

namespace {

constexpr float kWarpdriveL2Eps = 1e-6f;
constexpr int kWarpdriveChunk = 16;

__device__ __forceinline__ void atomic_max_f32(float* addr, float val) {
  int* addr_i = reinterpret_cast<int*>(addr);
  int old = *addr_i;
  int assumed;
  do {
    assumed = old;
    const float old_f = __int_as_float(assumed);
    if (!(val > old_f)) break;
    old = atomicCAS(addr_i, assumed, __float_as_int(val));
  } while (assumed != old);
}

__device__ __forceinline__ float fast_softplus_ptx(float x) {
  return (x > 20.0f) ? x : log1pf(expf(x));
}

__global__ __launch_bounds__(1) void kda_build_chunk_offsets_kernel(
    const int32_t* __restrict__ cu_seqlens,
    int32_t* __restrict__ chunk_offsets,
    int num_docs) {
  int32_t acc = 0;
  chunk_offsets[0] = 0;
  for (int d = 0; d < num_docs; ++d) {
    const int32_t len = cu_seqlens[d + 1] - cu_seqlens[d];
    acc += (len > 0) ? ((len + kWarpdriveChunk - 1) >> 4) : 0;
    chunk_offsets[d + 1] = acc;
  }
}

__global__ __launch_bounds__(256) void kda_l2norm_fwd_kernel(
    const __nv_bfloat16* __restrict__ x_THD,
    __nv_bfloat16* __restrict__ x_hat_THD,
    float* __restrict__ x_inv_TH,
    int64_t T,
    int H,
    int64_t x_tok_stride) {
  const int hw = threadIdx.x >> 4;
  const int lane16 = threadIdx.x & 15;
  const int64_t total_rows = T * H;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 16;
  const bool packed_in = (x_tok_stride == static_cast<int64_t>(H) * 128);
  for (int64_t row = static_cast<int64_t>(blockIdx.x) * 16 + hw;
       row < total_rows;
       row += stride) {
    const int64_t out_off = row * 128 + lane16 * 8;
    int64_t in_off = out_off;
    if (!packed_in) {
      const int64_t tok = row / H;
      const int h = static_cast<int>(row - tok * H);
      in_off = tok * x_tok_stride + static_cast<int64_t>(h) * 128 + lane16 * 8;
    }
    float v[8];
    load_bf16x8(x_THD + in_off, v);
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sq += v[i] * v[i];
    const float inv = rsqrtf(half_warp_sum_f32(sq) + kWarpdriveL2Eps);
    if (lane16 == 0) x_inv_TH[row] = inv;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= inv;
    store_bf16x8(x_hat_THD + out_off, v);
  }
}

__global__ __launch_bounds__(256) void kda_l2norm_bwd_tail_kernel(
    const __nv_bfloat16* __restrict__ x_hat_THD,
    const __nv_bfloat16* __restrict__ dx_hat_THD,
    const float* __restrict__ x_inv_TH,
    const int32_t* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ dx_THD,
    int64_t T,
    int H,
    int64_t dx_tok_stride,
    int num_docs) {
  const int64_t active_rows = static_cast<int64_t>(cu_seqlens[num_docs]) * H;
  const int64_t total_rows = T * H;
  const int64_t active_lim = (active_rows < total_rows) ? active_rows : total_rows;
  const int hw = threadIdx.x >> 4;
  const int lane16 = threadIdx.x & 15;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 16;
  const bool packed_out = (dx_tok_stride == static_cast<int64_t>(H) * 128);

  int64_t row = static_cast<int64_t>(blockIdx.x) * 16 + hw;
  for (; row < active_lim; row += stride) {
    const int64_t in_off = row * 128 + lane16 * 8;
    int64_t out_off = in_off;
    if (!packed_out) {
      const int64_t tok = row / H;
      const int h = static_cast<int>(row - tok * H);
      out_off = tok * dx_tok_stride + static_cast<int64_t>(h) * 128 + lane16 * 8;
    }
    float xh[8], dxh[8];
    load_bf16x8(x_hat_THD + in_off, xh);
    load_bf16x8(dx_hat_THD + in_off, dxh);
    float dsum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) dsum += xh[i] * dxh[i];
    const float dot = half_warp_sum_f32(dsum);
    const float inv = x_inv_TH[row];
    float dx[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) dx[i] = (dxh[i] - xh[i] * dot) * inv;
    store_bf16x8(dx_THD + out_off, dx);
  }
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  for (; row < total_rows; row += stride) {
    int64_t out_off = row * 128 + lane16 * 8;
    if (!packed_out) {
      const int64_t tok = row / H;
      const int h = static_cast<int>(row - tok * H);
      out_off = tok * dx_tok_stride + static_cast<int64_t>(h) * 128 + lane16 * 8;
    }
    *reinterpret_cast<uint4*>(dx_THD + out_off) = zero4;
  }
}

__global__ __launch_bounds__(256) void kda_zero_tail_bf16_kernel(
    __nv_bfloat16* __restrict__ x_THD,
    const int32_t* __restrict__ cu_seqlens,
    int64_t T,
    int H,
    int num_docs) {
  const int64_t active_end = static_cast<int64_t>(cu_seqlens[num_docs]);
  if (active_end >= T) return;
  const int64_t tail_rows = (T - active_end) * H;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 8;
  const int64_t base_row = active_end * H;
  for (int64_t r = static_cast<int64_t>(blockIdx.x) * 8 + warp_id;
       r < tail_rows;
       r += stride) {
    *reinterpret_cast<uint64_t*>(x_THD + (base_row + r) * 128 + lane * 4) = 0ULL;
  }
}

__global__ __launch_bounds__(256) void kda_zero_tail_f32_kernel(
    float* __restrict__ x_THD,
    const int32_t* __restrict__ cu_seqlens,
    int64_t T,
    int H,
    int num_docs) {
  const int64_t active_end = static_cast<int64_t>(cu_seqlens[num_docs]);
  if (active_end >= T) return;
  const int64_t tail_rows = (T - active_end) * H;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 8;
  const int64_t base_row = active_end * H;
  const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int64_t r = static_cast<int64_t>(blockIdx.x) * 8 + warp_id;
       r < tail_rows;
       r += stride) {
    *reinterpret_cast<float4*>(x_THD + (base_row + r) * 128 + lane * 4) = z;
  }
}

// Fused KV prep: k L2-norm + v GQA expand (+ optional contiguous v_c_out) +
// beta sigmoid expand + optional safe_gate expand + zero-extra-HBM monitor.
// Uses 16 threads/head (128-bit BF16x8 loads/stores) and contiguous token-major
// head packing across all G heads when gridDim.y == 1 (16 % G == 0).
__global__ __launch_bounds__(256) void kda_kv_fwd_prep_kernel(
    const __nv_bfloat16* __restrict__ k_TGK,
    const __nv_bfloat16* __restrict__ v_TGV,
    const __nv_bfloat16* __restrict__ raw_gate_TGK,
    const __nv_bfloat16* __restrict__ raw_beta_TG,
    const float* __restrict__ A_log_G,
    const float* __restrict__ dt_bias_GK,
    const int32_t* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ k_hat_TGK,
    float* __restrict__ k_inv_TG,
    __nv_bfloat16* __restrict__ v_c_out_TGV,
    __nv_bfloat16* __restrict__ v_h_THV,
    float* __restrict__ g_h_THK,
    float* __restrict__ b_h_TH,
    float* __restrict__ monitor_smax_GK,
    int64_t* __restrict__ monitor_sat_count,
    int64_t T,
    int G,
    int group_size,
    int64_t k_tok_stride,
    int64_t v_tok_stride,
    int num_docs,
    float lower_bound,
    float sat_thresh,
    int compute_safe_gate) {
  const int hw = threadIdx.x >> 4;
  const int lane16 = threadIdx.x & 15;
  const bool pack_g = (gridDim.y == 1);
  const int g = pack_g ? (hw % G) : static_cast<int>(blockIdx.y);
  const int toks_per_cta = pack_g ? (16 / G) : 16;
  const int t_local = pack_g ? (hw / G) : hw;
  const int H = G * group_size;
  const int d0 = lane16 * 8;
  const int64_t active_end = static_cast<int64_t>(cu_seqlens[num_docs]);

  const float amp = expf(A_log_G[g]);
  float dt[8];
  if (compute_safe_gate) {
    const float4 dt_a = *reinterpret_cast<const float4*>(dt_bias_GK + g * 128 + d0);
    const float4 dt_b = *reinterpret_cast<const float4*>(dt_bias_GK + g * 128 + d0 + 4);
    dt[0] = dt_a.x; dt[1] = dt_a.y; dt[2] = dt_a.z; dt[3] = dt_a.w;
    dt[4] = dt_b.x; dt[5] = dt_b.y; dt[6] = dt_b.z; dt[7] = dt_b.w;
  }

  float reg_smax[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    reg_smax[i] = -std::numeric_limits<float>::infinity();
  }
  int64_t reg_sat = 0;

  const int64_t stride = static_cast<int64_t>(gridDim.x) * toks_per_cta;
  for (int64_t t = static_cast<int64_t>(blockIdx.x) * toks_per_cta + t_local;
       t < T;
       t += stride) {
    const int64_t kv_row = t * G + g;
    const int64_t kv_off = kv_row * 128 + d0;
    const int64_t k_in_off = t * k_tok_stride + static_cast<int64_t>(g) * 128 + d0;
    const int64_t v_in_off = t * v_tok_stride + static_cast<int64_t>(g) * 128 + d0;
    const int64_t h_base = t * H + g * group_size;

    // 1. K L2-norm (128-bit load/store)
    float kv[8];
    load_bf16x8(k_TGK + k_in_off, kv);
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sq += kv[i] * kv[i];
    const float rk = rsqrtf(half_warp_sum_f32(sq) + kWarpdriveL2Eps);
    if (lane16 == 0) k_inv_TG[kv_row] = rk;
#pragma unroll
    for (int i = 0; i < 8; ++i) kv[i] *= rk;
    store_bf16x8(k_hat_TGK + kv_off, kv);

    // 2. V raw 128-bit GQA expand (+ optional contiguous v_c_out copy)
    const uint4 v_raw = *reinterpret_cast<const uint4*>(v_TGV + v_in_off);
    if (v_c_out_TGV != nullptr) {
      *reinterpret_cast<uint4*>(v_c_out_TGV + kv_off) = v_raw;
    }
    for (int r = 0; r < group_size; ++r) {
      *reinterpret_cast<uint4*>(v_h_THV + (h_base + r) * 128 + d0) = v_raw;
    }

    // 3. Beta sigmoid GQA expand
    if (lane16 == 0) {
      const float beta = ptx_sigmoid_approx(__bfloat162float(raw_beta_TG[kv_row]));
      for (int r = 0; r < group_size; ++r) {
        b_h_TH[h_base + r] = beta;
      }
    }

    // 4. Safe gate + fused saturation monitor
    if (compute_safe_gate) {
      float rg[8];
      load_bf16x8(raw_gate_TGK + kv_off, rg);
      float s[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) s[i] = amp * (rg[i] + dt[i]);
      const float4 g_a = make_float4(
          lower_bound * ptx_sigmoid_approx(s[0]),
          lower_bound * ptx_sigmoid_approx(s[1]),
          lower_bound * ptx_sigmoid_approx(s[2]),
          lower_bound * ptx_sigmoid_approx(s[3]));
      const float4 g_b = make_float4(
          lower_bound * ptx_sigmoid_approx(s[4]),
          lower_bound * ptx_sigmoid_approx(s[5]),
          lower_bound * ptx_sigmoid_approx(s[6]),
          lower_bound * ptx_sigmoid_approx(s[7]));
      for (int r = 0; r < group_size; ++r) {
        float* dst = g_h_THK + (h_base + r) * 128 + d0;
        *reinterpret_cast<float4*>(dst) = g_a;
        *reinterpret_cast<float4*>(dst + 4) = g_b;
      }
      if (t < active_end) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          reg_smax[i] = fmaxf(reg_smax[i], s[i]);
          reg_sat += static_cast<int64_t>(s[i] > sat_thresh);
        }
      }
    }
  }

  if (compute_safe_gate && monitor_smax_GK != nullptr) {
    __shared__ float sm_smax[16][128];
    __shared__ int64_t sm_sat[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      sm_smax[hw][d0 + i] = reg_smax[i];
    }
    int64_t w_sat = reg_sat;
#pragma unroll
    for (int mask = 8; mask > 0; mask >>= 1) {
      w_sat += __shfl_xor_sync(0xFFFFFFFFu, w_sat, mask);
    }
    if (lane16 == 0) sm_sat[hw] = w_sat;
    __syncthreads();

    if (pack_g) {
      if (hw < G) {
        const int g_out = hw;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int d = d0 + i;
          float mx = sm_smax[g_out][d];
          for (int tl = 1; tl < toks_per_cta; ++tl) {
            mx = fmaxf(mx, sm_smax[tl * G + g_out][d]);
          }
          atomic_max_f32(monitor_smax_GK + g_out * 128 + d, mx);
        }
      }
    } else if (hw == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int d = d0 + i;
        float mx = sm_smax[0][d];
#pragma unroll
        for (int w = 1; w < 16; ++w) {
          mx = fmaxf(mx, sm_smax[w][d]);
        }
        atomic_max_f32(monitor_smax_GK + g * 128 + d, mx);
      }
    }
    if (threadIdx.x == 0 && monitor_sat_count != nullptr) {
      int64_t total_sat = 0;
#pragma unroll
      for (int w = 0; w < 16; ++w) total_sat += sm_sat[w];
      if (total_sat > 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(monitor_sat_count),
                  static_cast<unsigned long long>(total_sat));
      }
    }
  }
}

// Causal 16-token chunk-budget forward gate:
// a_{r,d} = exp(A_log) * softplus(raw_gate + dt_bias),
// u_{r,d} = sum_{j<=r} a_{j,d},
// G_tilde_{r,d} = -budget * tanh(u_{r,d} / budget),
// g_eff_{r,d} = G_tilde_{r,d} - G_tilde_{r-1,d}.
// Strictly causal, guarantees chunk sum in (-budget, 0), monitors max chunk sum u.
__global__ __launch_bounds__(128) void kda_causal_chunk_budget_fwd_kernel(
    const __nv_bfloat16* __restrict__ raw_gate_TGK,
    const float* __restrict__ A_log_G,
    const float* __restrict__ dt_bias_GK,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_offsets,
    float* __restrict__ g_h_THK,
    float* __restrict__ monitor_smax_GK,
    int64_t* __restrict__ monitor_sat_count,
    int G,
    int group_size,
    int num_docs,
    float budget,
    float sat_thresh) {
  const int g = blockIdx.y;
  const int d = threadIdx.x;  // 0..127
  const int H = G * group_size;
  const int32_t total_chunks = chunk_offsets[num_docs];
  const float amp = expf(A_log_G[g]);
  const float dt = dt_bias_GK[g * 128 + d];
  const float inv_budget = 1.0f / budget;

  float reg_smax = -std::numeric_limits<float>::infinity();
  int64_t reg_sat = 0;

  for (int32_t c_global = blockIdx.x; c_global < total_chunks; c_global += gridDim.x) {
    const int doc = find_doc_id(chunk_offsets, num_docs, c_global);
    const int32_t c_local = c_global - chunk_offsets[doc];
    const int32_t sub_start = cu_seqlens[doc] + (c_local << 4);
    const int32_t doc_end = cu_seqlens[doc + 1];
    const int32_t sub_len = min(kWarpdriveChunk, doc_end - sub_start);

    float u = 0.0f;
    float g_prev = 0.0f;
    for (int r = 0; r < sub_len; ++r) {
      const int64_t t = static_cast<int64_t>(sub_start + r);
      const float rg = __bfloat162float(raw_gate_TGK[(t * G + g) * 128 + d]);
      const float a = amp * fast_softplus_ptx(rg + dt);
      u += a;
      const float g_cur = -budget * ptx_tanh_approx(u * inv_budget);
      const float g_eff = g_cur - g_prev;
      g_prev = g_cur;
      const int64_t h_base = t * H + g * group_size;
      for (int rq = 0; rq < group_size; ++rq) {
        g_h_THK[(h_base + rq) * 128 + d] = g_eff;
      }
    }
    reg_smax = fmaxf(reg_smax, u);
    if (u > sat_thresh) reg_sat += 1;
  }

  if (monitor_smax_GK != nullptr) {
    atomic_max_f32(monitor_smax_GK + g * 128 + d, reg_smax);
    if (monitor_sat_count != nullptr) {
      __shared__ int64_t sm_sat[4];
      const int warp_id = d >> 5;
      const int lane = d & 31;
      int64_t w_sat = reg_sat;
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        w_sat += __shfl_xor_sync(0xFFFFFFFFu, w_sat, mask);
      }
      if (lane == 0) sm_sat[warp_id] = w_sat;
      __syncthreads();
      if (d == 0) {
        const int64_t total_sat = sm_sat[0] + sm_sat[1] + sm_sat[2] + sm_sat[3];
        if (total_sat > 0) {
          atomicAdd(reinterpret_cast<unsigned long long*>(monitor_sat_count),
                    static_cast<unsigned long long>(total_sat));
        }
      }
    }
  }
}

// Recompute g_h (safe_gate mode) + b_h for backward without touching q/k/v.
// Uses 32 threads/head (100% contiguous 128-bit float4 store on g_h_THK) + pack_g.
__global__ __launch_bounds__(256) void kda_bwd_gate_beta_prep_kernel(
    const __nv_bfloat16* __restrict__ raw_gate_TGK,
    const __nv_bfloat16* __restrict__ raw_beta_TG,
    const float* __restrict__ A_log_G,
    const float* __restrict__ dt_bias_GK,
    float* __restrict__ g_h_THK,
    float* __restrict__ b_h_TH,
    int64_t T,
    int G,
    int group_size,
    float lower_bound,
    int compute_safe_gate) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const bool pack_g = (gridDim.y == 1);
  const int g = pack_g ? (warp_id % G) : static_cast<int>(blockIdx.y);
  const int toks_per_cta = pack_g ? (8 / G) : 8;
  const int t_local = pack_g ? (warp_id / G) : warp_id;
  const int H = G * group_size;
  const int d0 = lane * 4;
  const float amp = expf(A_log_G[g]);
  float dt[4];
  if (compute_safe_gate) {
    const float4 dt4 = *reinterpret_cast<const float4*>(dt_bias_GK + g * 128 + d0);
    dt[0] = dt4.x; dt[1] = dt4.y; dt[2] = dt4.z; dt[3] = dt4.w;
  }
  const int64_t stride = static_cast<int64_t>(gridDim.x) * toks_per_cta;
  for (int64_t t = static_cast<int64_t>(blockIdx.x) * toks_per_cta + t_local;
       t < T;
       t += stride) {
    const int64_t kv_row = t * G + g;
    const int64_t h_base = t * H + g * group_size;
    if (lane == 0) {
      const float beta = ptx_sigmoid_approx(__bfloat162float(raw_beta_TG[kv_row]));
      for (int r = 0; r < group_size; ++r) {
        b_h_TH[h_base + r] = beta;
      }
    }
    if (compute_safe_gate) {
      float rg[4];
      load_bf16x4(raw_gate_TGK + kv_row * 128 + d0, rg);
      const float4 g4 = make_float4(
          lower_bound * ptx_sigmoid_approx(amp * (rg[0] + dt[0])),
          lower_bound * ptx_sigmoid_approx(amp * (rg[1] + dt[1])),
          lower_bound * ptx_sigmoid_approx(amp * (rg[2] + dt[2])),
          lower_bound * ptx_sigmoid_approx(amp * (rg[3] + dt[3])));
      for (int r = 0; r < group_size; ++r) {
        *reinterpret_cast<float4*>(g_h_THK + (h_base + r) * 128 + d0) = g4;
      }
    }
  }
}

// Mask grad_out copy only onto active_end (preserves caller's dout_THV immutably).
__global__ __launch_bounds__(256) void kda_mask_dout_bf16_kernel(
    const __nv_bfloat16* __restrict__ dout_THV,
    const int32_t* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ dout_m_THV,
    int64_t T,
    int H,
    int num_docs) {
  const int64_t active_rows = static_cast<int64_t>(cu_seqlens[num_docs]) * H;
  const int64_t total_rows = T * H;
  if (dout_m_THV == dout_THV && active_rows >= total_rows) return;
  const int hw = threadIdx.x >> 4;
  const int lane16 = threadIdx.x & 15;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 16;
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  for (int64_t row = static_cast<int64_t>(blockIdx.x) * 16 + hw;
       row < total_rows;
       row += stride) {
    const int64_t off = row * 128 + lane16 * 8;
    const uint4 val =
        (row < active_rows) ? *reinterpret_cast<const uint4*>(dout_THV + off) : zero4;
    *reinterpret_cast<uint4*>(dout_m_THV + off) = val;
  }
}

// Fused KV backward post: dk L2-norm bwd + optional dv scatter/mask into packed dqkv +
// db GQA sum & beta bwd + optional safe_gate GQA sum, drg, ddt_bias, dA_log reductions.
// Uses 16 threads/head (128-bit BF16x8 loads/stores) + pack_g (16 % G == 0).
__global__ __launch_bounds__(256) void kda_kv_bwd_post_kernel(
    const __nv_bfloat16* __restrict__ k_hat_TGK,
    const __nv_bfloat16* __restrict__ dk_hat_TGK,
    const float* __restrict__ k_inv_TG,
    const __nv_bfloat16* __restrict__ dv_in_TGV,
    const __nv_bfloat16* __restrict__ raw_gate_TGK,
    const __nv_bfloat16* __restrict__ raw_beta_TG,
    const float* __restrict__ A_log_G,
    const float* __restrict__ dt_bias_GK,
    const float* __restrict__ dg_h_THK,
    const float* __restrict__ db_h_TH,
    const int32_t* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ dk_TGK,
    __nv_bfloat16* __restrict__ dv_out_TGV,
    __nv_bfloat16* __restrict__ drg_TGK,
    __nv_bfloat16* __restrict__ drb_TG,
    float* __restrict__ dA_log_G,
    float* __restrict__ ddt_bias_GK,
    int64_t T,
    int G,
    int group_size,
    int64_t dk_tok_stride,
    int64_t dv_out_tok_stride,
    int num_docs,
    float lower_bound,
    int compute_safe_gate) {
  const int hw = threadIdx.x >> 4;
  const int lane16 = threadIdx.x & 15;
  const bool pack_g = (gridDim.y == 1);
  const int g = pack_g ? (hw % G) : static_cast<int>(blockIdx.y);
  const int toks_per_cta = pack_g ? (16 / G) : 16;
  const int t_local = pack_g ? (hw / G) : hw;
  const int H = G * group_size;
  const int d0 = lane16 * 8;
  const int64_t active_end = static_cast<int64_t>(cu_seqlens[num_docs]);
  const int64_t active_lim = (active_end < T) ? active_end : T;
  const bool copy_dv = (dv_in_TGV != nullptr && dv_out_TGV != nullptr);

  const float amp = expf(A_log_G[g]);
  float dt[8];
  if (compute_safe_gate) {
    const float4 dt_a = *reinterpret_cast<const float4*>(dt_bias_GK + g * 128 + d0);
    const float4 dt_b = *reinterpret_cast<const float4*>(dt_bias_GK + g * 128 + d0 + 4);
    dt[0] = dt_a.x; dt[1] = dt_a.y; dt[2] = dt_a.z; dt[3] = dt_a.w;
    dt[4] = dt_b.x; dt[5] = dt_b.y; dt[6] = dt_b.z; dt[7] = dt_b.w;
  }
  float ddt_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float dalog_acc = 0.0f;

  const int64_t stride = static_cast<int64_t>(gridDim.x) * toks_per_cta;
  int64_t t = static_cast<int64_t>(blockIdx.x) * toks_per_cta + t_local;

  for (; t < active_lim; t += stride) {
    const int64_t kv_row = t * G + g;
    const int64_t kv_off = kv_row * 128 + d0;
    const int64_t dk_out_off = t * dk_tok_stride + static_cast<int64_t>(g) * 128 + d0;
    const int64_t h_base = t * H + g * group_size;

    // 1. K L2-norm backward using saved k_hat & k_inv (128-bit load/store)
    float kh[8], dkh[8];
    load_bf16x8(k_hat_TGK + kv_off, kh);
    load_bf16x8(dk_hat_TGK + kv_off, dkh);
    float dsum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) dsum += kh[i] * dkh[i];
    const float dot = half_warp_sum_f32(dsum);
    const float inv = k_inv_TG[kv_row];
    float dk[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) dk[i] = (dkh[i] - kh[i] * dot) * inv;
    store_bf16x8(dk_TGK + dk_out_off, dk);

    // 1b. Optional 128-bit dv scatter directly into packed dqkv[:, q+k:]
    if (copy_dv) {
      const int64_t dv_out_off =
          t * dv_out_tok_stride + static_cast<int64_t>(g) * 128 + d0;
      *reinterpret_cast<uint4*>(dv_out_TGV + dv_out_off) =
          *reinterpret_cast<const uint4*>(dv_in_TGV + kv_off);
    }

    // 2. Beta GQA group sum & sigmoid backward
    if (lane16 == 0) {
      float db = 0.0f;
      for (int r = 0; r < group_size; ++r) db += db_h_TH[h_base + r];
      const float sb = ptx_sigmoid_approx(__bfloat162float(raw_beta_TG[kv_row]));
      drb_TG[kv_row] = __float2bfloat16_rn(db * sb * (1.0f - sb));
    }

    // 3. Safe gate GQA group sum + drg + ddt_bias/dA_log accumulators
    if (compute_safe_gate) {
      float dg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (int r = 0; r < group_size; ++r) {
        const float* src = dg_h_THK + (h_base + r) * 128 + d0;
        const float4 g_a = *reinterpret_cast<const float4*>(src);
        const float4 g_b = *reinterpret_cast<const float4*>(src + 4);
        dg[0] += g_a.x; dg[1] += g_a.y; dg[2] += g_a.z; dg[3] += g_a.w;
        dg[4] += g_b.x; dg[5] += g_b.y; dg[6] += g_b.z; dg[7] += g_b.w;
      }
      float rg[8];
      load_bf16x8(raw_gate_TGK + kv_off, rg);
      float drg[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float u = rg[i] + dt[i];
        const float sg = ptx_sigmoid_approx(amp * u);
        const float ds = dg[i] * (lower_bound * sg * (1.0f - sg));
        const float ds_amp = ds * amp;
        drg[i] = ds_amp;
        ddt_acc[i] += ds_amp;
        dalog_acc += ds_amp * u;
      }
      store_bf16x8(drg_TGK + kv_off, drg);
    }
  }

  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  for (; t < T; t += stride) {
    const int64_t kv_row = t * G + g;
    const int64_t kv_off = kv_row * 128 + d0;
    const int64_t dk_out_off = t * dk_tok_stride + static_cast<int64_t>(g) * 128 + d0;
    *reinterpret_cast<uint4*>(dk_TGK + dk_out_off) = zero4;
    if (copy_dv) {
      const int64_t dv_out_off =
          t * dv_out_tok_stride + static_cast<int64_t>(g) * 128 + d0;
      *reinterpret_cast<uint4*>(dv_out_TGV + dv_out_off) = zero4;
    }
    if (lane16 == 0) drb_TG[kv_row] = __float2bfloat16_rn(0.0f);
    if (compute_safe_gate) {
      *reinterpret_cast<uint4*>(drg_TGK + kv_off) = zero4;
    }
  }

  if (compute_safe_gate) {
    __shared__ float sm_ddt[16][128];
    __shared__ float sm_dalog[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      sm_ddt[hw][d0 + i] = ddt_acc[i];
    }
    const float w_dalog = half_warp_sum_f32(dalog_acc);
    if (lane16 == 0) sm_dalog[hw] = w_dalog;
    __syncthreads();

    if (pack_g) {
      if (hw < G) {
        const int g_out = hw;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int d = d0 + i;
          float s = 0.0f;
          for (int tl = 0; tl < toks_per_cta; ++tl) {
            s += sm_ddt[tl * G + g_out][d];
          }
          atomicAdd(ddt_bias_GK + g_out * 128 + d, s);
        }
        if (lane16 == 0) {
          float s_a = 0.0f;
          for (int tl = 0; tl < toks_per_cta; ++tl) {
            s_a += sm_dalog[tl * G + g_out];
          }
          atomicAdd(dA_log_G + g_out, s_a);
        }
      }
    } else if (hw == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int d = d0 + i;
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) s += sm_ddt[w][d];
        atomicAdd(ddt_bias_GK + g * 128 + d, s);
      }
      if (lane16 == 0) {
        float s_a = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) s_a += sm_dalog[w];
        atomicAdd(dA_log_G + g, s_a);
      }
    }
  }
}

// Causal 16-token chunk-budget backward pass (exact analytical Jacobian).
__global__ __launch_bounds__(128) void kda_causal_chunk_budget_bwd_kernel(
    const __nv_bfloat16* __restrict__ raw_gate_TGK,
    const float* __restrict__ A_log_G,
    const float* __restrict__ dt_bias_GK,
    const float* __restrict__ dg_h_THK,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_offsets,
    __nv_bfloat16* __restrict__ drg_TGK,
    float* __restrict__ dA_log_G,
    float* __restrict__ ddt_bias_GK,
    int G,
    int group_size,
    int num_docs,
    float budget) {
  const int g = blockIdx.y;
  const int d = threadIdx.x;  // 0..127
  const int H = G * group_size;
  const int32_t total_chunks = chunk_offsets[num_docs];
  const float amp = expf(A_log_G[g]);
  const float dt = dt_bias_GK[g * 128 + d];
  const float inv_budget = 1.0f / budget;

  float ddt_acc = 0.0f;
  float dalog_acc = 0.0f;

  for (int32_t c_global = blockIdx.x; c_global < total_chunks; c_global += gridDim.x) {
    const int doc = find_doc_id(chunk_offsets, num_docs, c_global);
    const int32_t c_local = c_global - chunk_offsets[doc];
    const int32_t sub_start = cu_seqlens[doc] + (c_local << 4);
    const int32_t doc_end = cu_seqlens[doc + 1];
    const int32_t sub_len = min(kWarpdriveChunk, doc_end - sub_start);

    float z_buf[16];
    float a_buf[16];
    float th_buf[16];
    float u = 0.0f;
    for (int r = 0; r < sub_len; ++r) {
      const int64_t t = static_cast<int64_t>(sub_start + r);
      const float z = __bfloat162float(raw_gate_TGK[(t * G + g) * 128 + d]) + dt;
      const float a = amp * fast_softplus_ptx(z);
      u += a;
      z_buf[r] = z;
      a_buf[r] = a;
      th_buf[r] = ptx_tanh_approx(u * inv_budget);
    }

    float dg_next = 0.0f;
    float da_suffix = 0.0f;
    for (int r = sub_len - 1; r >= 0; --r) {
      const int64_t t = static_cast<int64_t>(sub_start + r);
      const int64_t h_base = t * H + g * group_size;
      float dg_r = 0.0f;
      for (int rq = 0; rq < group_size; ++rq) {
        dg_r += dg_h_THK[(h_base + rq) * 128 + d];
      }
      const float w_r = (r == sub_len - 1) ? dg_r : (dg_r - dg_next);
      dg_next = dg_r;
      const float th = th_buf[r];
      const float du_r = -w_r * (1.0f - th * th);
      da_suffix += du_r;
      const float drg = da_suffix * amp * ptx_sigmoid_approx(z_buf[r]);
      drg_TGK[(t * G + g) * 128 + d] = __float2bfloat16_rn(drg);
      ddt_acc += drg;
      dalog_acc += da_suffix * a_buf[r];
    }
  }

  atomicAdd(ddt_bias_GK + g * 128 + d, ddt_acc);

  __shared__ float sm_dalog[4];
  const int warp_id = d >> 5;
  const int lane = d & 31;
  const float w_a = warp_sum_f32(dalog_acc);
  if (lane == 0) sm_dalog[warp_id] = w_a;
  __syncthreads();
  if (d == 0) {
    atomicAdd(dA_log_G + g, sm_dalog[0] + sm_dalog[1] + sm_dalog[2] + sm_dalog[3]);
  }
}

}  // namespace

void kda_warpdrive_fwd_prep_fused(
    tvm::ffi::TensorView q_hat_THK,
    tvm::ffi::TensorView q_inv_TH,
    tvm::ffi::TensorView k_hat_TGK,
    tvm::ffi::TensorView k_inv_TG,
    tvm::ffi::TensorView v_h_THV,
    tvm::ffi::TensorView g_h_THK,
    tvm::ffi::TensorView b_h_TH,
    tvm::ffi::TensorView chunk_offsets_out,
    tvm::ffi::TensorView monitor_smax_GK,
    tvm::ffi::TensorView monitor_sat_count,
    tvm::ffi::TensorView q_THK,
    tvm::ffi::TensorView k_TGK,
    tvm::ffi::TensorView v_TGV,
    tvm::ffi::TensorView raw_gate_TGK,
    tvm::ffi::TensorView raw_beta_TG,
    tvm::ffi::TensorView A_log_G,
    tvm::ffi::TensorView dt_bias_GK,
    tvm::ffi::TensorView cu_seqlens,
    double lower_bound,
    double sat_thresh,
    int64_t gate_mode) {
  require_bf16(q_THK, "q_THK");
  require_bf16(k_TGK, "k_TGK");
  require_bf16(v_TGV, "v_TGV");
  require_bf16(raw_gate_TGK, "raw_gate_TGK");
  require_bf16(raw_beta_TG, "raw_beta_TG");
  require_f32(A_log_G, "A_log_G");
  require_f32(dt_bias_GK, "dt_bias_GK");
  require_i32(cu_seqlens, "cu_seqlens");
  require_f32(g_h_THK, "g_h_THK");
  require_f32(b_h_TH, "b_h_TH");
  require_f32(monitor_smax_GK, "monitor_smax_GK");
  require_i64(monitor_sat_count, "monitor_sat_count");

  const int64_t T = q_THK.size(0);
  const int H = static_cast<int>(q_THK.size(1));
  const int G = static_cast<int>(k_TGK.size(1));
  const int group_size = H / G;
  const int num_docs = static_cast<int>(cu_seqlens.size(0)) - 1;
  require(q_THK.size(2) == 128 && k_TGK.size(2) == 128 && v_TGV.size(2) == 128,
          "kda_warpdrive_fwd_prep_fused requires head_dim == 128");
  require(H == G * group_size && group_size >= 1,
          "kda_warpdrive_fwd_prep_fused: H must be divisible by G");

  cudaStream_t stream = stream_of(q_THK);
  const int64_t q_rows = T * H;
  const uint32_t q_grid = static_cast<uint32_t>(
      std::min<int64_t>((q_rows + 15) / 16, 2048));
  if (q_grid > 0) {
    kda_l2norm_fwd_kernel<<<q_grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_THK.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(q_hat_THK.data_ptr()),
        reinterpret_cast<float*>(q_inv_TH.data_ptr()),
        T,
        H,
        q_THK.stride(0));
    check_launch("kda_l2norm_fwd_kernel");
  }

  const bool pack_g = (G <= 16 && (16 % G == 0));
  const int toks_per_cta = pack_g ? (16 / G) : 16;
  const uint32_t kv_grid_x = static_cast<uint32_t>(
      std::min<int64_t>((T + toks_per_cta - 1) / toks_per_cta, pack_g ? 1024 : 256));
  const dim3 kv_grid(kv_grid_x, pack_g ? 1u : static_cast<uint32_t>(G));
  const int compute_safe_gate = (gate_mode == 0) ? 1 : 0;
  if (kv_grid_x > 0) {
    kda_kv_fwd_prep_kernel<<<kv_grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(k_TGK.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(v_TGV.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(raw_gate_TGK.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(raw_beta_TG.data_ptr()),
        reinterpret_cast<const float*>(A_log_G.data_ptr()),
        reinterpret_cast<const float*>(dt_bias_GK.data_ptr()),
        reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(k_hat_TGK.data_ptr()),
        reinterpret_cast<float*>(k_inv_TG.data_ptr()),
        nullptr,
        reinterpret_cast<__nv_bfloat16*>(v_h_THV.data_ptr()),
        reinterpret_cast<float*>(g_h_THK.data_ptr()),
        reinterpret_cast<float*>(b_h_TH.data_ptr()),
        reinterpret_cast<float*>(monitor_smax_GK.data_ptr()),
        reinterpret_cast<int64_t*>(monitor_sat_count.data_ptr()),
        T,
        G,
        group_size,
        k_TGK.stride(0),
        v_TGV.stride(0),
        num_docs,
        static_cast<float>(lower_bound),
        static_cast<float>(sat_thresh),
        compute_safe_gate);
    check_launch("kda_kv_fwd_prep_kernel");
  }

  if (gate_mode == 1) {
    require_i32(chunk_offsets_out, "chunk_offsets_out");
    kda_build_chunk_offsets_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
        reinterpret_cast<int32_t*>(chunk_offsets_out.data_ptr()),
        num_docs);
    check_launch("kda_build_chunk_offsets_kernel");

    const int64_t max_chunks = std::max<int64_t>(1, (T >> 4) + num_docs);
    const uint32_t c_grid_x = static_cast<uint32_t>(
        std::min<int64_t>(max_chunks, 1024));
    const float budget = static_cast<float>(kWarpdriveChunk) * fabsf(static_cast<float>(lower_bound));
    kda_causal_chunk_budget_fwd_kernel<<<dim3(c_grid_x, G), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(raw_gate_TGK.data_ptr()),
        reinterpret_cast<const float*>(A_log_G.data_ptr()),
        reinterpret_cast<const float*>(dt_bias_GK.data_ptr()),
        reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
        reinterpret_cast<const int32_t*>(chunk_offsets_out.data_ptr()),
        reinterpret_cast<float*>(g_h_THK.data_ptr()),
        reinterpret_cast<float*>(monitor_smax_GK.data_ptr()),
        reinterpret_cast<int64_t*>(monitor_sat_count.data_ptr()),
        G,
        group_size,
        num_docs,
        budget,
        static_cast<float>(sat_thresh));
    check_launch("kda_causal_chunk_budget_fwd_kernel");

    const uint32_t tail_grid = static_cast<uint32_t>(
        std::min<int64_t>((T * H + 7) / 8, 512));
    kda_zero_tail_f32_kernel<<<tail_grid, 256, 0, stream>>>(
        reinterpret_cast<float*>(g_h_THK.data_ptr()),
        reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
        T,
        H,
        num_docs);
    check_launch("kda_zero_tail_f32_kernel");
  }
}

void kda_warpdrive_zero_tail_bf16(
    tvm::ffi::TensorView x_THD,
    tvm::ffi::TensorView cu_seqlens) {
  require_bf16(x_THD, "x_THD");
  require_i32(cu_seqlens, "cu_seqlens");
  const int64_t T = x_THD.size(0);
  const int H = static_cast<int>(x_THD.size(1));
  const int num_docs = static_cast<int>(cu_seqlens.size(0)) - 1;
  cudaStream_t stream = stream_of(x_THD);
  const uint32_t grid = static_cast<uint32_t>(
      std::min<int64_t>((T * H + 7) / 8, 512));
  if (grid > 0) {
    kda_zero_tail_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(x_THD.data_ptr()),
        reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
        T,
        H,
        num_docs);
    check_launch("kda_zero_tail_bf16_kernel");
  }
}

void kda_warpdrive_bwd_gate_prep_fused(
    tvm::ffi::TensorView g_h_THK,
    tvm::ffi::TensorView b_h_TH,
    tvm::ffi::TensorView dout_m_THV,
    tvm::ffi::TensorView raw_gate_TGK,
    tvm::ffi::TensorView raw_beta_TG,
    tvm::ffi::TensorView A_log_G,
    tvm::ffi::TensorView dt_bias_GK,
    tvm::ffi::TensorView dout_THV,
    tvm::ffi::TensorView cu_seqlens,
    tvm::ffi::TensorView chunk_offsets,
    double lower_bound,
    int64_t gate_mode) {
  require_f32(g_h_THK, "g_h_THK");
  require_f32(b_h_TH, "b_h_TH");
  require_bf16(dout_m_THV, "dout_m_THV");
  require_bf16(raw_gate_TGK, "raw_gate_TGK");
  require_bf16(raw_beta_TG, "raw_beta_TG");
  require_f32(A_log_G, "A_log_G");
  require_f32(dt_bias_GK, "dt_bias_GK");
  require_bf16(dout_THV, "dout_THV");
  require_i32(cu_seqlens, "cu_seqlens");

  const int64_t T = dout_THV.size(0);
  const int H = static_cast<int>(dout_THV.size(1));
  const int G = static_cast<int>(raw_gate_TGK.size(1));
  const int group_size = H / G;
  const int num_docs = static_cast<int>(cu_seqlens.size(0)) - 1;
  cudaStream_t stream = stream_of(dout_THV);

  const bool pack_g = (G <= 8 && (8 % G == 0));
  const int toks_per_cta = pack_g ? (8 / G) : 8;
  const uint32_t kv_grid_x = static_cast<uint32_t>(
      std::min<int64_t>((T + toks_per_cta - 1) / toks_per_cta, pack_g ? 1024 : 256));
  const dim3 kv_grid(kv_grid_x, pack_g ? 1u : static_cast<uint32_t>(G));
  const int compute_safe_gate = (gate_mode == 0) ? 1 : 0;
  if (kv_grid_x > 0) {
    kda_bwd_gate_beta_prep_kernel<<<kv_grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(raw_gate_TGK.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(raw_beta_TG.data_ptr()),
        reinterpret_cast<const float*>(A_log_G.data_ptr()),
        reinterpret_cast<const float*>(dt_bias_GK.data_ptr()),
        reinterpret_cast<float*>(g_h_THK.data_ptr()),
        reinterpret_cast<float*>(b_h_TH.data_ptr()),
        T,
        G,
        group_size,
        static_cast<float>(lower_bound),
        compute_safe_gate);
    check_launch("kda_bwd_gate_beta_prep_kernel");
  }

  if (gate_mode == 1) {
    require_i32(chunk_offsets, "chunk_offsets");
    const int64_t max_chunks = std::max<int64_t>(1, (T >> 4) + num_docs);
    const uint32_t c_grid_x = static_cast<uint32_t>(
        std::min<int64_t>(max_chunks, 1024));
    const float budget = static_cast<float>(kWarpdriveChunk) * fabsf(static_cast<float>(lower_bound));
    kda_causal_chunk_budget_fwd_kernel<<<dim3(c_grid_x, G), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(raw_gate_TGK.data_ptr()),
        reinterpret_cast<const float*>(A_log_G.data_ptr()),
        reinterpret_cast<const float*>(dt_bias_GK.data_ptr()),
        reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
        reinterpret_cast<const int32_t*>(chunk_offsets.data_ptr()),
        reinterpret_cast<float*>(g_h_THK.data_ptr()),
        nullptr,
        nullptr,
        G,
        group_size,
        num_docs,
        budget,
        0.0f);
    check_launch("kda_causal_chunk_budget_fwd_kernel");

    const uint32_t tail_grid = static_cast<uint32_t>(
        std::min<int64_t>((T * H + 7) / 8, 512));
    kda_zero_tail_f32_kernel<<<tail_grid, 256, 0, stream>>>(
        reinterpret_cast<float*>(g_h_THK.data_ptr()),
        reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
        T,
        H,
        num_docs);
    check_launch("kda_zero_tail_f32_kernel");
  }

  if (dout_m_THV.data_ptr() != dout_THV.data_ptr()) {
    const uint32_t dout_grid = static_cast<uint32_t>(
        std::min<int64_t>((T * H + 15) / 16, 2048));
    if (dout_grid > 0) {
      kda_mask_dout_bf16_kernel<<<dout_grid, 256, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(dout_THV.data_ptr()),
          reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(dout_m_THV.data_ptr()),
          T,
          H,
          num_docs);
      check_launch("kda_mask_dout_bf16_kernel");
    }
  }
}

void kda_warpdrive_bwd_post_fused(
    tvm::ffi::TensorView dq_THK,
    tvm::ffi::TensorView dk_TGK,
    tvm::ffi::TensorView dv_TGV,
    tvm::ffi::TensorView drg_TGK,
    tvm::ffi::TensorView drb_TG,
    tvm::ffi::TensorView dA_log_G,
    tvm::ffi::TensorView ddt_bias_GK,
    tvm::ffi::TensorView q_hat_THK,
    tvm::ffi::TensorView q_inv_TH,
    tvm::ffi::TensorView k_hat_TGK,
    tvm::ffi::TensorView k_inv_TG,
    tvm::ffi::TensorView raw_gate_TGK,
    tvm::ffi::TensorView raw_beta_TG,
    tvm::ffi::TensorView A_log_G,
    tvm::ffi::TensorView dt_bias_GK,
    tvm::ffi::TensorView dq_hat_THK,
    tvm::ffi::TensorView dk_hat_TGK,
    tvm::ffi::TensorView dg_h_THK,
    tvm::ffi::TensorView db_h_TH,
    tvm::ffi::TensorView cu_seqlens,
    tvm::ffi::TensorView chunk_offsets,
    double lower_bound,
    int64_t gate_mode) {
  require_bf16(dq_THK, "dq_THK");
  require_bf16(dk_TGK, "dk_TGK");
  require_bf16(dv_TGV, "dv_TGV");
  require_bf16(drg_TGK, "drg_TGK");
  require_bf16(drb_TG, "drb_TG");
  require_f32(dA_log_G, "dA_log_G");
  require_f32(ddt_bias_GK, "ddt_bias_GK");
  require_bf16(q_hat_THK, "q_hat_THK");
  require_f32(q_inv_TH, "q_inv_TH");
  require_bf16(k_hat_TGK, "k_hat_TGK");
  require_f32(k_inv_TG, "k_inv_TG");
  require_i32(cu_seqlens, "cu_seqlens");

  const int64_t T = dq_THK.size(0);
  const int H = static_cast<int>(dq_THK.size(1));
  const int G = static_cast<int>(dk_TGK.size(1));
  const int group_size = H / G;
  const int num_docs = static_cast<int>(cu_seqlens.size(0)) - 1;
  cudaStream_t stream = stream_of(dq_THK);

  cudaMemsetAsync(dA_log_G.data_ptr(), 0, sizeof(float) * G, stream);
  cudaMemsetAsync(ddt_bias_GK.data_ptr(), 0, sizeof(float) * G * 128, stream);

  const uint32_t q_grid = static_cast<uint32_t>(
      std::min<int64_t>((T * H + 15) / 16, 2048));
  if (q_grid > 0) {
    kda_l2norm_bwd_tail_kernel<<<q_grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_hat_THK.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(dq_hat_THK.data_ptr()),
        reinterpret_cast<const float*>(q_inv_TH.data_ptr()),
        reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dq_THK.data_ptr()),
        T,
        H,
        dq_THK.stride(0),
        num_docs);
    check_launch("kda_l2norm_bwd_tail_kernel");
  }

  const uint32_t dv_grid = static_cast<uint32_t>(
      std::min<int64_t>((T * G + 7) / 8, 512));
  if (dv_grid > 0) {
    kda_zero_tail_bf16_kernel<<<dv_grid, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(dv_TGV.data_ptr()),
        reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
        T,
        G,
        num_docs);
    check_launch("kda_zero_tail_bf16_kernel");
  }

  const bool pack_g = (G <= 16 && (16 % G == 0));
  const int toks_per_cta = pack_g ? (16 / G) : 16;
  const uint32_t kv_grid_x = static_cast<uint32_t>(
      std::min<int64_t>((T + toks_per_cta - 1) / toks_per_cta, pack_g ? 1024 : 256));
  const dim3 kv_grid(kv_grid_x, pack_g ? 1u : static_cast<uint32_t>(G));
  const int compute_safe_gate = (gate_mode == 0) ? 1 : 0;
  if (kv_grid_x > 0) {
    kda_kv_bwd_post_kernel<<<kv_grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(k_hat_TGK.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(dk_hat_TGK.data_ptr()),
        reinterpret_cast<const float*>(k_inv_TG.data_ptr()),
        nullptr,
        reinterpret_cast<const __nv_bfloat16*>(raw_gate_TGK.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(raw_beta_TG.data_ptr()),
        reinterpret_cast<const float*>(A_log_G.data_ptr()),
        reinterpret_cast<const float*>(dt_bias_GK.data_ptr()),
        reinterpret_cast<const float*>(dg_h_THK.data_ptr()),
        reinterpret_cast<const float*>(db_h_TH.data_ptr()),
        reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dk_TGK.data_ptr()),
        nullptr,
        reinterpret_cast<__nv_bfloat16*>(drg_TGK.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(drb_TG.data_ptr()),
        reinterpret_cast<float*>(dA_log_G.data_ptr()),
        reinterpret_cast<float*>(ddt_bias_GK.data_ptr()),
        T,
        G,
        group_size,
        dk_TGK.stride(0),
        0,
        num_docs,
        static_cast<float>(lower_bound),
        compute_safe_gate);
    check_launch("kda_kv_bwd_post_kernel");
  }

  if (gate_mode == 1) {
    require_i32(chunk_offsets, "chunk_offsets");
    const int64_t max_chunks = std::max<int64_t>(1, (T >> 4) + num_docs);
    const uint32_t c_grid_x = static_cast<uint32_t>(
        std::min<int64_t>(max_chunks, 1024));
    const float budget = static_cast<float>(kWarpdriveChunk) * fabsf(static_cast<float>(lower_bound));
    kda_causal_chunk_budget_bwd_kernel<<<dim3(c_grid_x, G), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(raw_gate_TGK.data_ptr()),
        reinterpret_cast<const float*>(A_log_G.data_ptr()),
        reinterpret_cast<const float*>(dt_bias_GK.data_ptr()),
        reinterpret_cast<const float*>(dg_h_THK.data_ptr()),
        reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
        reinterpret_cast<const int32_t*>(chunk_offsets.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(drg_TGK.data_ptr()),
        reinterpret_cast<float*>(dA_log_G.data_ptr()),
        reinterpret_cast<float*>(ddt_bias_GK.data_ptr()),
        G,
        group_size,
        num_docs,
        budget);
    check_launch("kda_causal_chunk_budget_bwd_kernel");

    if (dv_grid > 0) {
      kda_zero_tail_bf16_kernel<<<dv_grid, 256, 0, stream>>>(
          reinterpret_cast<__nv_bfloat16*>(drg_TGK.data_ptr()),
          reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
          T,
          G,
          num_docs);
      check_launch("kda_zero_tail_bf16_kernel");
    }
  }
}

void kda_warpdrive_fwd_prep_packed(
    tvm::ffi::TensorView q_hat_THK,
    tvm::ffi::TensorView q_inv_TH,
    tvm::ffi::TensorView k_hat_TGK,
    tvm::ffi::TensorView k_inv_TG,
    tvm::ffi::TensorView v_c_out_TGV,
    tvm::ffi::TensorView v_h_THV,
    tvm::ffi::TensorView g_h_THK,
    tvm::ffi::TensorView b_h_TH,
    tvm::ffi::TensorView chunk_offsets_out,
    tvm::ffi::TensorView monitor_smax_GK,
    tvm::ffi::TensorView monitor_sat_count,
    tvm::ffi::TensorView qkv_TC,
    tvm::ffi::TensorView raw_gate_TGK,
    tvm::ffi::TensorView raw_beta_TG,
    tvm::ffi::TensorView A_log_G,
    tvm::ffi::TensorView dt_bias_GK,
    tvm::ffi::TensorView cu_seqlens,
    double lower_bound,
    double sat_thresh,
    int64_t gate_mode) {
  require_bf16(qkv_TC, "qkv_TC");
  require_bf16(raw_gate_TGK, "raw_gate_TGK");
  require_bf16(raw_beta_TG, "raw_beta_TG");
  require_f32(A_log_G, "A_log_G");
  require_f32(dt_bias_GK, "dt_bias_GK");
  require_i32(cu_seqlens, "cu_seqlens");
  require_f32(g_h_THK, "g_h_THK");
  require_f32(b_h_TH, "b_h_TH");
  require_f32(monitor_smax_GK, "monitor_smax_GK");
  require_i64(monitor_sat_count, "monitor_sat_count");

  const int64_t T = q_hat_THK.size(0);
  const int H = static_cast<int>(q_hat_THK.size(1));
  const int G = static_cast<int>(k_hat_TGK.size(1));
  const int group_size = H / G;
  const int num_docs = static_cast<int>(cu_seqlens.size(0)) - 1;
  const int64_t qkv_stride = qkv_TC.size(1);
  const int64_t q_ch = static_cast<int64_t>(H) * 128;
  const int64_t k_ch = static_cast<int64_t>(G) * 128;
  require(q_hat_THK.size(2) == 128 && k_hat_TGK.size(2) == 128 &&
              qkv_stride == q_ch + 2 * k_ch,
          "kda_warpdrive_fwd_prep_packed: shape mismatch");

  const auto* qkv_ptr = reinterpret_cast<const __nv_bfloat16*>(qkv_TC.data_ptr());
  const __nv_bfloat16* q_ptr = qkv_ptr;
  const __nv_bfloat16* k_ptr = qkv_ptr + q_ch;
  const __nv_bfloat16* v_ptr = qkv_ptr + q_ch + k_ch;

  cudaStream_t stream = stream_of(qkv_TC);
  const int64_t q_rows = T * H;
  const uint32_t q_grid = static_cast<uint32_t>(
      std::min<int64_t>((q_rows + 15) / 16, 2048));
  if (q_grid > 0) {
    kda_l2norm_fwd_kernel<<<q_grid, 256, 0, stream>>>(
        q_ptr,
        reinterpret_cast<__nv_bfloat16*>(q_hat_THK.data_ptr()),
        reinterpret_cast<float*>(q_inv_TH.data_ptr()),
        T,
        H,
        qkv_stride);
    check_launch("kda_l2norm_fwd_kernel");
  }

  const bool pack_g = (G <= 16 && (16 % G == 0));
  const int toks_per_cta = pack_g ? (16 / G) : 16;
  const uint32_t kv_grid_x = static_cast<uint32_t>(
      std::min<int64_t>((T + toks_per_cta - 1) / toks_per_cta, pack_g ? 1024 : 256));
  const dim3 kv_grid(kv_grid_x, pack_g ? 1u : static_cast<uint32_t>(G));
  const int compute_safe_gate = (gate_mode == 0) ? 1 : 0;
  if (kv_grid_x > 0) {
    kda_kv_fwd_prep_kernel<<<kv_grid, 256, 0, stream>>>(
        k_ptr,
        v_ptr,
        reinterpret_cast<const __nv_bfloat16*>(raw_gate_TGK.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(raw_beta_TG.data_ptr()),
        reinterpret_cast<const float*>(A_log_G.data_ptr()),
        reinterpret_cast<const float*>(dt_bias_GK.data_ptr()),
        reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(k_hat_TGK.data_ptr()),
        reinterpret_cast<float*>(k_inv_TG.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(v_c_out_TGV.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(v_h_THV.data_ptr()),
        reinterpret_cast<float*>(g_h_THK.data_ptr()),
        reinterpret_cast<float*>(b_h_TH.data_ptr()),
        reinterpret_cast<float*>(monitor_smax_GK.data_ptr()),
        reinterpret_cast<int64_t*>(monitor_sat_count.data_ptr()),
        T,
        G,
        group_size,
        qkv_stride,
        qkv_stride,
        num_docs,
        static_cast<float>(lower_bound),
        static_cast<float>(sat_thresh),
        compute_safe_gate);
    check_launch("kda_kv_fwd_prep_kernel");
  }

  if (gate_mode == 1) {
    require_i32(chunk_offsets_out, "chunk_offsets_out");
    kda_build_chunk_offsets_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
        reinterpret_cast<int32_t*>(chunk_offsets_out.data_ptr()),
        num_docs);
    check_launch("kda_build_chunk_offsets_kernel");

    const int64_t max_chunks = std::max<int64_t>(1, (T >> 4) + num_docs);
    const uint32_t c_grid_x = static_cast<uint32_t>(
        std::min<int64_t>(max_chunks, 1024));
    const float budget =
        static_cast<float>(kWarpdriveChunk) * fabsf(static_cast<float>(lower_bound));
    kda_causal_chunk_budget_fwd_kernel<<<dim3(c_grid_x, G), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(raw_gate_TGK.data_ptr()),
        reinterpret_cast<const float*>(A_log_G.data_ptr()),
        reinterpret_cast<const float*>(dt_bias_GK.data_ptr()),
        reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
        reinterpret_cast<const int32_t*>(chunk_offsets_out.data_ptr()),
        reinterpret_cast<float*>(g_h_THK.data_ptr()),
        reinterpret_cast<float*>(monitor_smax_GK.data_ptr()),
        reinterpret_cast<int64_t*>(monitor_sat_count.data_ptr()),
        G,
        group_size,
        num_docs,
        budget,
        static_cast<float>(sat_thresh));
    check_launch("kda_causal_chunk_budget_fwd_kernel");

    const uint32_t tail_grid = static_cast<uint32_t>(
        std::min<int64_t>((T * H + 7) / 8, 512));
    kda_zero_tail_f32_kernel<<<tail_grid, 256, 0, stream>>>(
        reinterpret_cast<float*>(g_h_THK.data_ptr()),
        reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
        T,
        H,
        num_docs);
    check_launch("kda_zero_tail_f32_kernel");
  }
}

void kda_warpdrive_bwd_post_packed(
    tvm::ffi::TensorView dqkv_TC,
    tvm::ffi::TensorView drg_TGK,
    tvm::ffi::TensorView drb_TG,
    tvm::ffi::TensorView dA_log_G,
    tvm::ffi::TensorView ddt_bias_GK,
    tvm::ffi::TensorView q_hat_THK,
    tvm::ffi::TensorView q_inv_TH,
    tvm::ffi::TensorView k_hat_TGK,
    tvm::ffi::TensorView k_inv_TG,
    tvm::ffi::TensorView raw_gate_TGK,
    tvm::ffi::TensorView raw_beta_TG,
    tvm::ffi::TensorView A_log_G,
    tvm::ffi::TensorView dt_bias_GK,
    tvm::ffi::TensorView dq_hat_THK,
    tvm::ffi::TensorView dk_hat_TGK,
    tvm::ffi::TensorView dv_in_TGV,
    tvm::ffi::TensorView dg_h_THK,
    tvm::ffi::TensorView db_h_TH,
    tvm::ffi::TensorView cu_seqlens,
    tvm::ffi::TensorView chunk_offsets,
    double lower_bound,
    int64_t gate_mode) {
  require_bf16(dqkv_TC, "dqkv_TC");
  require_bf16(drg_TGK, "drg_TGK");
  require_bf16(drb_TG, "drb_TG");
  require_f32(dA_log_G, "dA_log_G");
  require_f32(ddt_bias_GK, "ddt_bias_GK");
  require_bf16(q_hat_THK, "q_hat_THK");
  require_f32(q_inv_TH, "q_inv_TH");
  require_bf16(k_hat_TGK, "k_hat_TGK");
  require_f32(k_inv_TG, "k_inv_TG");
  require_bf16(dv_in_TGV, "dv_in_TGV");
  require_i32(cu_seqlens, "cu_seqlens");

  const int64_t T = q_hat_THK.size(0);
  const int H = static_cast<int>(q_hat_THK.size(1));
  const int G = static_cast<int>(k_hat_TGK.size(1));
  const int group_size = H / G;
  const int num_docs = static_cast<int>(cu_seqlens.size(0)) - 1;
  const int64_t qkv_stride = dqkv_TC.size(1);
  const int64_t q_ch = static_cast<int64_t>(H) * 128;
  const int64_t k_ch = static_cast<int64_t>(G) * 128;
  require(qkv_stride == q_ch + 2 * k_ch,
          "kda_warpdrive_bwd_post_packed: dqkv_TC width mismatch");

  auto* dqkv_ptr = reinterpret_cast<__nv_bfloat16*>(dqkv_TC.data_ptr());
  __nv_bfloat16* dq_ptr = dqkv_ptr;
  __nv_bfloat16* dk_ptr = dqkv_ptr + q_ch;
  __nv_bfloat16* dv_out_ptr = dqkv_ptr + q_ch + k_ch;

  cudaStream_t stream = stream_of(dqkv_TC);
  cudaMemsetAsync(dA_log_G.data_ptr(), 0, sizeof(float) * G, stream);
  cudaMemsetAsync(ddt_bias_GK.data_ptr(), 0, sizeof(float) * G * 128, stream);

  const uint32_t q_grid = static_cast<uint32_t>(
      std::min<int64_t>((T * H + 15) / 16, 2048));
  if (q_grid > 0) {
    kda_l2norm_bwd_tail_kernel<<<q_grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_hat_THK.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(dq_hat_THK.data_ptr()),
        reinterpret_cast<const float*>(q_inv_TH.data_ptr()),
        reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
        dq_ptr,
        T,
        H,
        qkv_stride,
        num_docs);
    check_launch("kda_l2norm_bwd_tail_kernel");
  }

  const bool pack_g = (G <= 16 && (16 % G == 0));
  const int toks_per_cta = pack_g ? (16 / G) : 16;
  const uint32_t kv_grid_x = static_cast<uint32_t>(
      std::min<int64_t>((T + toks_per_cta - 1) / toks_per_cta, pack_g ? 1024 : 256));
  const dim3 kv_grid(kv_grid_x, pack_g ? 1u : static_cast<uint32_t>(G));
  const int compute_safe_gate = (gate_mode == 0) ? 1 : 0;
  if (kv_grid_x > 0) {
    kda_kv_bwd_post_kernel<<<kv_grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(k_hat_TGK.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(dk_hat_TGK.data_ptr()),
        reinterpret_cast<const float*>(k_inv_TG.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(dv_in_TGV.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(raw_gate_TGK.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(raw_beta_TG.data_ptr()),
        reinterpret_cast<const float*>(A_log_G.data_ptr()),
        reinterpret_cast<const float*>(dt_bias_GK.data_ptr()),
        reinterpret_cast<const float*>(dg_h_THK.data_ptr()),
        reinterpret_cast<const float*>(db_h_TH.data_ptr()),
        reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
        dk_ptr,
        dv_out_ptr,
        reinterpret_cast<__nv_bfloat16*>(drg_TGK.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(drb_TG.data_ptr()),
        reinterpret_cast<float*>(dA_log_G.data_ptr()),
        reinterpret_cast<float*>(ddt_bias_GK.data_ptr()),
        T,
        G,
        group_size,
        qkv_stride,
        qkv_stride,
        num_docs,
        static_cast<float>(lower_bound),
        compute_safe_gate);
    check_launch("kda_kv_bwd_post_kernel");
  }

  if (gate_mode == 1) {
    require_i32(chunk_offsets, "chunk_offsets");
    const int64_t max_chunks = std::max<int64_t>(1, (T >> 4) + num_docs);
    const uint32_t c_grid_x = static_cast<uint32_t>(
        std::min<int64_t>(max_chunks, 1024));
    const float budget =
        static_cast<float>(kWarpdriveChunk) * fabsf(static_cast<float>(lower_bound));
    kda_causal_chunk_budget_bwd_kernel<<<dim3(c_grid_x, G), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(raw_gate_TGK.data_ptr()),
        reinterpret_cast<const float*>(A_log_G.data_ptr()),
        reinterpret_cast<const float*>(dt_bias_GK.data_ptr()),
        reinterpret_cast<const float*>(dg_h_THK.data_ptr()),
        reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
        reinterpret_cast<const int32_t*>(chunk_offsets.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(drg_TGK.data_ptr()),
        reinterpret_cast<float*>(dA_log_G.data_ptr()),
        reinterpret_cast<float*>(ddt_bias_GK.data_ptr()),
        G,
        group_size,
        num_docs,
        budget);
    check_launch("kda_causal_chunk_budget_bwd_kernel");

    const uint32_t dv_grid = static_cast<uint32_t>(
        std::min<int64_t>((T * G + 7) / 8, 512));
    if (dv_grid > 0) {
      kda_zero_tail_bf16_kernel<<<dv_grid, 256, 0, stream>>>(
          reinterpret_cast<__nv_bfloat16*>(drg_TGK.data_ptr()),
          reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
          T,
          G,
          num_docs);
      check_launch("kda_zero_tail_bf16_kernel");
    }
  }
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_online_ce_lse, kda_online_ce_lse);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_ce_dlogits_2d_mxfp8, kda_ce_dlogits_2d_mxfp8);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    kda_ce_dlogits_bf16_col_mxfp8, kda_ce_dlogits_bf16_col_mxfp8);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    kda_gated_rms_norm_2d_mxfp8_fwd, kda_gated_rms_norm_2d_mxfp8_fwd);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    kda_situ_glu_2d_mxfp8_fwd, kda_situ_glu_2d_mxfp8_fwd);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    kda_situ_glu_2d_mxfp8_fwd_grouped, kda_situ_glu_2d_mxfp8_fwd_grouped);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    kda_situ_glu_bwd_2d_mxfp8, kda_situ_glu_bwd_2d_mxfp8);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    kda_situ_glu_bwd_2d_mxfp8_grouped, kda_situ_glu_bwd_2d_mxfp8_grouped);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_moe_build_inv_slot, kda_moe_build_inv_slot);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    kda_moe_build_pad128_maps, kda_moe_build_pad128_maps);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    kda_moe_permute_to_2d_mxfp8, kda_moe_permute_to_2d_mxfp8);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    kda_moe_combine_bwd_to_2d_mxfp8, kda_moe_combine_bwd_to_2d_mxfp8);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_moe_permute_fwd, kda_moe_permute_fwd);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_moe_zero_pad128_tails, kda_moe_zero_pad128_tails);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_moe_permute_bwd, kda_moe_permute_bwd);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_moe_permute_bwd_add, kda_moe_permute_bwd_add);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_moe_combine_fwd, kda_moe_combine_fwd);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_moe_combine_fwd_add, kda_moe_combine_fwd_add);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_moe_combine_bwd, kda_moe_combine_bwd);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    kda_warpdrive_fwd_prep_fused, kda_warpdrive_fwd_prep_fused);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    kda_warpdrive_fwd_prep_packed, kda_warpdrive_fwd_prep_packed);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    kda_warpdrive_zero_tail_bf16, kda_warpdrive_zero_tail_bf16);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    kda_warpdrive_bwd_gate_prep_fused, kda_warpdrive_bwd_gate_prep_fused);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    kda_warpdrive_bwd_post_fused, kda_warpdrive_bwd_post_fused);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    kda_warpdrive_bwd_post_packed, kda_warpdrive_bwd_post_packed);

}  // namespace kda_moe_csrc
