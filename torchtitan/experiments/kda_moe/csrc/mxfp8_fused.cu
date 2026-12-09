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

  float m = -std::numeric_limits<float>::infinity();
  float s = 0.0f;

  for (int64_t i = tid; i < V_vec; i += 256) {
    const uint4 v = vec_ptr[i];
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
    float vals[8];
    float local_m = -std::numeric_limits<float>::infinity();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(p[j]);
      vals[2 * j] = f.x;
      vals[2 * j + 1] = f.y;
      local_m = fmaxf(local_m, fmaxf(f.x, f.y));
    }
    const float m_new = fmaxf(m, local_m);
    const float scale_old = (m == -std::numeric_limits<float>::infinity())
                                ? 0.0f
                                : __expf(m - m_new);
    float local_s = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      local_s += __expf(vals[j] - m_new);
    }
    s = s * scale_old + local_s;
    m = m_new;
  }

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    const float m_other = __shfl_xor_sync(0xFFFFFFFFu, m, mask);
    const float s_other = __shfl_xor_sync(0xFFFFFFFFu, s, mask);
    const float m_new = fmaxf(m, m_other);
    const float a = (m == -std::numeric_limits<float>::infinity())
                        ? 0.0f
                        : __expf(m - m_new);
    const float b = (m_other == -std::numeric_limits<float>::infinity())
                        ? 0.0f
                        : __expf(m_other - m_new);
    s = s * a + s_other * b;
    m = m_new;
  }

  __shared__ float smem_m[8];
  __shared__ float smem_s[8];
  if (lane_id == 0) {
    smem_m[warp_id] = m;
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
                          : __expf(bm - m_new);
      const float b = (m_other == -std::numeric_limits<float>::infinity())
                          ? 0.0f
                          : __expf(m_other - m_new);
      bs = bs * a + s_other * b;
      bm = m_new;
    }
    if (lane_id == 0) {
      const float lse = bm + logf(bs);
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
// 2. Fused CE dLogits -> Swizzled 2D MXFP8 (256-thread, 32 KB SMEM, bf16x2 Pass 2)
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
  const int64_t pid_v = blockIdx.x;
  const int64_t pid_m = blockIdx.y;
  const int tid = threadIdx.x;

  const int64_t m0 = pid_m * 128;
  const int64_t v0 = pid_v * 128;
  const float inv_gvt = *inv_gvt_ptr;

  // 128 rows x 68 uint32 (each uint32 = 2 adjacent BF16 cols; +4 uint32 pad avoids bank conflicts)
  __shared__ uint32_t smem_dy[128][68];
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

  // --- PASS 1: 128-bit load -> FP32 CE grad -> rowwise MXFP8 + SMEM bf16x2 stage ---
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
        d0 = (exp2f(fmaf(f.x, 1.4426950408889634f, -lse_log2e)) -
              ((cbase + 2 * j == label) ? 1.0f : 0.0f)) *
             inv_gvt;
        d1 = (exp2f(fmaf(f.y, 1.4426950408889634f, -lse_log2e)) -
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
    *reinterpret_cast<uint4*>(&smem_dy[lr][lane16 * 4]) =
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

  const int64_t num_v_tiles = V >> 7;
  uint8_t* sr_tile = ds_row + (pid_m * num_v_tiles + pid_v) * 512;
  if (tid < 128) {
    reinterpret_cast<uint32_t*>(sr_tile)[tid] =
        reinterpret_cast<const uint32_t*>(smem_sr)[tid];
  }

  // --- PASS 2: Fast bf16x2 colwise 32x1 MXFP8 (2 adjacent cols/thread via uint32 SMEM loads) ---
  // 256 threads = 64 column-pairs x 4 row-groups (mg = 0..3)
  const int mg = tid & 3;
  const int cpair = tid >> 2;  // 0..63 -> handles cols (2*cpair, 2*cpair + 1)
  const int r0 = mg * 32;

  uint32_t buf[32];
  uint32_t acc = 0u;
#pragma unroll
  for (int r = 0; r < 32; ++r) {
    const uint32_t v2 = smem_dy[r0 + r][cpair];
    buf[r] = v2;
    acc = bf16x2_abs_max(acc, v2);
  }
  const uint32_t amax0_hi = acc << 16;
  const uint32_t amax1_hi = acc & 0xFFFF0000u;
  uint8_t exp0, exp1;
  uint32_t inv0_x2, inv1_x2;
  rceil_e8m0_bf16_bits(amax0_hi, exp0, inv0_x2);
  rceil_e8m0_bf16_bits(amax1_hi, exp1, inv1_x2);
  const int vc0 = cpair * 2;
  const int vc1 = vc0 + 1;
  smem_sc[(vc0 & 31) * 16 + (vc0 >> 5) * 4 + mg] = exp0;
  smem_sc[(vc1 & 31) * 16 + (vc1 >> 5) * 4 + mg] = exp1;

  // Pack 32 rows for col0 and col1 into 2x uint4 each using bf16x2 hardware PTX
  uint32_t qc0[8], qc1[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t b0 = buf[4 * k + 0];
    const uint32_t b1 = buf[4 * k + 1];
    const uint32_t b2 = buf[4 * k + 2];
    const uint32_t b3 = buf[4 * k + 3];
    // Transpose 2x2 bf16x2 pairs: lo half = col0, hi half = col1
    const uint32_t c0_01 = (b0 & 0xFFFFu) | ((b1 & 0xFFFFu) << 16);
    const uint32_t c0_23 = (b2 & 0xFFFFu) | ((b3 & 0xFFFFu) << 16);
    const uint32_t c1_01 = (b0 >> 16) | (b1 & 0xFFFF0000u);
    const uint32_t c1_23 = (b2 >> 16) | (b3 & 0xFFFF0000u);
    qc0[k] = static_cast<uint32_t>(bf16x2_scale_to_e4m3x2(c0_01, inv0_x2)) |
             (static_cast<uint32_t>(bf16x2_scale_to_e4m3x2(c0_23, inv0_x2)) << 16);
    qc1[k] = static_cast<uint32_t>(bf16x2_scale_to_e4m3x2(c1_01, inv1_x2)) |
             (static_cast<uint32_t>(bf16x2_scale_to_e4m3x2(c1_23, inv1_x2)) << 16);
  }
  uint4* dst0 = reinterpret_cast<uint4*>(dq_col + (v0 + vc0) * M + m0 + r0);
  dst0[0] = make_uint4(qc0[0], qc0[1], qc0[2], qc0[3]);
  dst0[1] = make_uint4(qc0[4], qc0[5], qc0[6], qc0[7]);
  uint4* dst1 = reinterpret_cast<uint4*>(dq_col + (v0 + vc1) * M + m0 + r0);
  dst1[0] = make_uint4(qc1[0], qc1[1], qc1[2], qc1[3]);
  dst1[1] = make_uint4(qc1[4], qc1[5], qc1[6], qc1[7]);

  __syncthreads();
  const int64_t num_m_tiles = M >> 7;
  uint8_t* sc_tile = ds_col + (pid_v * num_m_tiles + pid_m) * 512;
  if (tid < 128) {
    reinterpret_cast<uint32_t*>(sc_tile)[tid] =
        reinterpret_cast<const uint32_t*>(smem_sc)[tid];
  }
}

// Fused CE dLogits -> in-place BF16 dLogits (for exact BF16 DGRAD) + colwise MXFP8 (for WGRAD).
__global__ __launch_bounds__(256) void ce_dlogits_bf16_col_mxfp8_kernel(
    __nv_bfloat16* __restrict__ logits_inout,
    const int64_t* __restrict__ labels,
    const float* __restrict__ lse_in,
    const float* __restrict__ inv_gvt_ptr,
    uint8_t* __restrict__ dq_col,
    uint8_t* __restrict__ ds_col,
    int64_t M,
    int64_t V,
    int64_t ignore_index) {
  const int64_t pid_v = blockIdx.x;
  const int64_t pid_m = blockIdx.y;
  const int tid = threadIdx.x;

  const int64_t m0 = pid_m * 128;
  const int64_t v0 = pid_v * 128;
  const float inv_gvt = *inv_gvt_ptr;

  __shared__ uint32_t smem_dy[128][68];
  __shared__ float smem_lse[128];
  __shared__ int32_t smem_lbl[128];
  __shared__ uint8_t smem_sc[512];

  if (tid < 128) {
    smem_lse[tid] = lse_in[m0 + tid];
    const int64_t lbl = labels[m0 + tid];
    smem_lbl[tid] = (lbl == ignore_index) ? -1 : static_cast<int32_t>(lbl);
  }
  __syncthreads();

  // Pass 1: 128-bit load logits -> FP32 CE grad -> in-place BF16 store + SMEM stage.
  const int lane16 = tid & 15;
  const int rbase = tid >> 4;
  const int col_off = lane16 * 8;
  const int32_t cbase = static_cast<int32_t>(v0) + col_off;

#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int lr = it * 16 + rbase;
    const int64_t m_idx = m0 + lr;
    const float lse_log2e = smem_lse[lr] * 1.4426950408889634f;
    const int32_t label = smem_lbl[lr];
    const bool valid = (label >= 0);

    uint4* tile_ptr =
        reinterpret_cast<uint4*>(logits_inout + m_idx * V + v0 + col_off);
    const uint4 raw = *tile_ptr;
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);

    uint32_t s_u32[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(p[j]);
      float d0 = 0.0f;
      float d1 = 0.0f;
      if (valid) {
        d0 = (exp2f(fmaf(f.x, 1.4426950408889634f, -lse_log2e)) -
              ((cbase + 2 * j == label) ? 1.0f : 0.0f)) *
             inv_gvt;
        d1 = (exp2f(fmaf(f.y, 1.4426950408889634f, -lse_log2e)) -
              ((cbase + 2 * j + 1 == label) ? 1.0f : 0.0f)) *
             inv_gvt;
      }
      const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(d0, d1));
      s_u32[j] = *reinterpret_cast<const uint32_t*>(&b2);
    }
    const uint4 packed = make_uint4(s_u32[0], s_u32[1], s_u32[2], s_u32[3]);
    *tile_ptr = packed;
    *reinterpret_cast<uint4*>(&smem_dy[lr][lane16 * 4]) = packed;
  }

  __syncthreads();

  // Pass 2: colwise 32x1 MXFP8 directly from SMEM bf16x2 -> dq_col, ds_col.
  const int mg = tid & 3;
  const int cpair = tid >> 2;
  const int r0 = mg * 32;

  uint32_t buf[32];
  uint32_t acc = 0u;
#pragma unroll
  for (int r = 0; r < 32; ++r) {
    const uint32_t v2 = smem_dy[r0 + r][cpair];
    buf[r] = v2;
    acc = bf16x2_abs_max(acc, v2);
  }
  const uint32_t amax0_hi = acc << 16;
  const uint32_t amax1_hi = acc & 0xFFFF0000u;
  uint8_t exp0, exp1;
  uint32_t inv0_x2, inv1_x2;
  rceil_e8m0_bf16_bits(amax0_hi, exp0, inv0_x2);
  rceil_e8m0_bf16_bits(amax1_hi, exp1, inv1_x2);
  const int vc0 = cpair * 2;
  const int vc1 = vc0 + 1;
  smem_sc[(vc0 & 31) * 16 + (vc0 >> 5) * 4 + mg] = exp0;
  smem_sc[(vc1 & 31) * 16 + (vc1 >> 5) * 4 + mg] = exp1;

  uint32_t qc0[8], qc1[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t b0 = buf[4 * k + 0];
    const uint32_t b1 = buf[4 * k + 1];
    const uint32_t b2 = buf[4 * k + 2];
    const uint32_t b3 = buf[4 * k + 3];
    const uint32_t c0_01 = (b0 & 0xFFFFu) | ((b1 & 0xFFFFu) << 16);
    const uint32_t c0_23 = (b2 & 0xFFFFu) | ((b3 & 0xFFFFu) << 16);
    const uint32_t c1_01 = (b0 >> 16) | (b1 & 0xFFFF0000u);
    const uint32_t c1_23 = (b2 >> 16) | (b3 & 0xFFFF0000u);
    qc0[k] = static_cast<uint32_t>(bf16x2_scale_to_e4m3x2(c0_01, inv0_x2)) |
             (static_cast<uint32_t>(bf16x2_scale_to_e4m3x2(c0_23, inv0_x2)) << 16);
    qc1[k] = static_cast<uint32_t>(bf16x2_scale_to_e4m3x2(c1_01, inv1_x2)) |
             (static_cast<uint32_t>(bf16x2_scale_to_e4m3x2(c1_23, inv1_x2)) << 16);
  }
  uint4* dst0 = reinterpret_cast<uint4*>(dq_col + (v0 + vc0) * M + m0 + r0);
  dst0[0] = make_uint4(qc0[0], qc0[1], qc0[2], qc0[3]);
  dst0[1] = make_uint4(qc0[4], qc0[5], qc0[6], qc0[7]);
  uint4* dst1 = reinterpret_cast<uint4*>(dq_col + (v0 + vc1) * M + m0 + r0);
  dst1[0] = make_uint4(qc1[0], qc1[1], qc1[2], qc1[3]);
  dst1[1] = make_uint4(qc1[4], qc1[5], qc1[6], qc1[7]);

  __syncthreads();
  const int64_t num_m_tiles = M >> 7;
  uint8_t* sc_tile = ds_col + (pid_v * num_m_tiles + pid_m) * 512;
  if (tid < 128) {
    reinterpret_cast<uint32_t*>(sc_tile)[tid] =
        reinterpret_cast<const uint32_t*>(smem_sc)[tid];
  }
}

// Shared Pass-2 helper: bf16x2 colwise 32x1 MXFP8 from smem_h[128][68] -> q_col, s_col.
// Supports both dense (pad_offs == nullptr, s_col shape [C, M/32]) and
// 128-aligned grouped mode (pad_offs != nullptr, s_col shape [C, M/32 + E*4]).
__device__ __forceinline__ void emit_colwise_2d_mxfp8_from_smem(
    const uint32_t (&smem_h)[128][68],
    uint8_t (&smem_sc)[512],
    uint8_t* __restrict__ q_col,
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

  const int mg = tid & 3;
  const int cpair = tid >> 2;
  const int r0 = mg * 32;

  uint32_t buf[32];
  uint32_t acc = 0u;
#pragma unroll
  for (int r = 0; r < 32; ++r) {
    const uint32_t v2 = smem_h[r0 + r][cpair];
    buf[r] = v2;
    acc = bf16x2_abs_max(acc, v2);
  }
  uint8_t exp0, exp1;
  uint32_t inv0_x2, inv1_x2;
  rceil_e8m0_bf16_bits(acc << 16, exp0, inv0_x2);
  rceil_e8m0_bf16_bits(acc & 0xFFFF0000u, exp1, inv1_x2);
  const int fc0 = cpair * 2;
  const int fc1 = fc0 + 1;
  smem_sc[(fc0 & 31) * 16 + (fc0 >> 5) * 4 + mg] = exp0;
  smem_sc[(fc1 & 31) * 16 + (fc1 >> 5) * 4 + mg] = exp1;

  uint32_t qc0[8], qc1[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t b0 = buf[4 * k + 0];
    const uint32_t b1 = buf[4 * k + 1];
    const uint32_t b2 = buf[4 * k + 2];
    const uint32_t b3 = buf[4 * k + 3];
    const uint32_t c0_01 = (b0 & 0xFFFFu) | ((b1 & 0xFFFFu) << 16);
    const uint32_t c0_23 = (b2 & 0xFFFFu) | ((b3 & 0xFFFFu) << 16);
    const uint32_t c1_01 = (b0 >> 16) | (b1 & 0xFFFF0000u);
    const uint32_t c1_23 = (b2 >> 16) | (b3 & 0xFFFF0000u);
    qc0[k] = static_cast<uint32_t>(bf16x2_scale_to_e4m3x2(c0_01, inv0_x2)) |
             (static_cast<uint32_t>(bf16x2_scale_to_e4m3x2(c0_23, inv0_x2)) << 16);
    qc1[k] = static_cast<uint32_t>(bf16x2_scale_to_e4m3x2(c1_01, inv1_x2)) |
             (static_cast<uint32_t>(bf16x2_scale_to_e4m3x2(c1_23, inv1_x2)) << 16);
  }
  uint4* dst0 = reinterpret_cast<uint4*>(q_col + (c0 + fc0) * M + m0 + r0);
  dst0[0] = make_uint4(qc0[0], qc0[1], qc0[2], qc0[3]);
  dst0[1] = make_uint4(qc0[4], qc0[5], qc0[6], qc0[7]);
  uint4* dst1 = reinterpret_cast<uint4*>(q_col + (c0 + fc1) * M + m0 + r0);
  dst1[0] = make_uint4(qc1[0], qc1[1], qc1[2], qc1[3]);
  dst1[1] = make_uint4(qc1[4], qc1[5], qc1[6], qc1[7]);

  __syncthreads();
  uint8_t* sc_tile = s_col + sc_byte_off;
  if (tid < 128) {
    reinterpret_cast<uint32_t*>(sc_tile)[tid] =
        reinterpret_cast<const uint32_t*>(smem_sc)[tid];
  }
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
    uint8_t* __restrict__ q_col,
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

  __shared__ uint32_t smem_h[128][68];
  __shared__ uint8_t smem_sr[512];
  __shared__ uint8_t smem_sc[512];

  // Fast exit for uncovered grouped tail tiles (m0 >= pad_offs[E-1]).
  if (pad_offs != nullptr && m0 >= static_cast<int64_t>(pad_offs[E - 1])) {
    emit_colwise_2d_mxfp8_from_smem(
        smem_h, smem_sc, q_col, s_col, pad_offs, E, pid_f, pid_m, M, F, tid);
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
    *reinterpret_cast<uint4*>(&smem_h[lr][lane16 * 4]) =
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
      smem_h, smem_sc, q_col, s_col, pad_offs, E, pid_f, pid_m, M, F, tid);
}

// Fused SiTU-GLU backward -> direct swizzled 2D MXFP8 dGateUp (grouped or dense).
// Grid: (2*F / 128, M / 128). pid_c < F/128 emits dGate; pid_c >= F/128 emits dUp.
__global__ __launch_bounds__(256) void situ_glu_bwd_2d_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    const __nv_bfloat16* __restrict__ dh_in,
    const int32_t* __restrict__ pad_offs,
    int32_t E,
    uint8_t* __restrict__ dq_row,
    uint8_t* __restrict__ ds_row,
    uint8_t* __restrict__ dq_col,
    uint8_t* __restrict__ ds_col,
    int64_t M,
    int64_t F,
    float beta,
    float inv_beta,
    float linear_beta,
    float inv_linear_beta,
    bool has_linear_beta) {
  const int64_t pid_c = blockIdx.x;
  const int64_t pid_m = blockIdx.y;
  const int tid = threadIdx.x;
  const int64_t m0 = pid_m * 128;
  const int64_t C = 2 * F;
  const int64_t num_f_tiles = F >> 7;
  const bool is_up = (pid_c >= num_f_tiles);
  const int64_t f0 = (is_up ? (pid_c - num_f_tiles) : pid_c) * 128;
  const int64_t c0 = pid_c * 128;

  __shared__ uint32_t smem_h[128][68];
  __shared__ uint8_t smem_sr[512];
  __shared__ uint8_t smem_sc[512];

  if (pad_offs != nullptr && m0 >= static_cast<int64_t>(pad_offs[E - 1])) {
    emit_colwise_2d_mxfp8_from_smem(
        smem_h, smem_sc, dq_col, ds_col, pad_offs, E, pid_c, pid_m, M, C, tid);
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

    float out_v[8];
    float local_amax = 0.0f;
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
      const float v0 = is_up ? du0 : dg0;
      const float v1 = is_up ? du1 : dg1;
      out_v[2 * j] = v0;
      out_v[2 * j + 1] = v1;
      local_amax = fmaxf(local_amax, fmaxf(fabsf(v0), fabsf(v1)));
    }

    uint32_t s_u32[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __nv_bfloat162 b2 =
          __float22bfloat162_rn(make_float2(out_v[2 * j], out_v[2 * j + 1]));
      s_u32[j] = *reinterpret_cast<const uint32_t*>(&b2);
    }
    *reinterpret_cast<uint4*>(&smem_h[lr][lane16 * 4]) =
        make_uint4(s_u32[0], s_u32[1], s_u32[2], s_u32[3]);

    float amax_r = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, 1));
    amax_r = fmaxf(amax_r, __shfl_xor_sync(0xFFFFFFFFu, amax_r, 2));
    uint8_t exp_r;
    float inv_r;
    rceil_e8m0_and_inv(amax_r, exp_r, inv_r);

    const uint32_t q0 = f32x4_to_e4m3x4(
        out_v[0] * inv_r, out_v[1] * inv_r, out_v[2] * inv_r, out_v[3] * inv_r);
    const uint32_t q1 = f32x4_to_e4m3x4(
        out_v[4] * inv_r, out_v[5] * inv_r, out_v[6] * inv_r, out_v[7] * inv_r);
    *reinterpret_cast<uint2*>(dq_row + m_idx * C + c0 + col_off) =
        make_uint2(q0, q1);

    if (is_quad_lead) {
      smem_sr[(lr & 31) * 16 + (lr >> 5) * 4 + quad] = exp_r;
    }
  }

  __syncthreads();
  const int64_t num_c_tiles = C >> 7;
  uint8_t* sr_tile = ds_row + (pid_m * num_c_tiles + pid_c) * 512;
  if (tid < 128) {
    reinterpret_cast<uint32_t*>(sr_tile)[tid] =
        reinterpret_cast<const uint32_t*>(smem_sr)[tid];
  }

  emit_colwise_2d_mxfp8_from_smem(
      smem_h, smem_sc, dq_col, ds_col, pad_offs, E, pid_c, pid_m, M, C, tid);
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
    uint8_t* __restrict__ q_col,
    uint8_t* __restrict__ s_col,
    int64_t R_pad,
    int64_t D) {
  const int64_t pid_d = blockIdx.x;
  const int64_t pid_m = blockIdx.y;
  const int tid = threadIdx.x;
  const int64_t m0 = pid_m * 128;
  const int64_t d0 = pid_d * 128;

  __shared__ uint32_t smem_h[128][68];
  __shared__ int32_t smem_tok[128];
  __shared__ uint8_t smem_sr[512];
  __shared__ uint8_t smem_sc[512];

  if (m0 >= static_cast<int64_t>(pad_offs[E - 1])) {
    emit_colwise_2d_mxfp8_from_smem(
        smem_h, smem_sc, q_col, s_col, pad_offs, E, pid_d, pid_m, R_pad, D, tid);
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
    *reinterpret_cast<uint4*>(&smem_h[lr][lane16 * 4]) = raw;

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
      smem_h, smem_sc, q_col, s_col, pad_offs, E, pid_d, pid_m, R_pad, D, tid);
}

// Fused MoE combine backward drouted + zero-pad128 + grouped 2D MXFP8 directly from dout_TD * scores!
__global__ __launch_bounds__(256) void moe_combine_bwd_drouted_2d_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ dout_TD,
    const float* __restrict__ scores_flat,
    const int32_t* __restrict__ src_of_pad,
    const int32_t* __restrict__ pad_offs,
    int32_t E,
    int32_t top_k,
    uint8_t* __restrict__ dq_row,
    uint8_t* __restrict__ ds_row,
    uint8_t* __restrict__ dq_col,
    uint8_t* __restrict__ ds_col,
    int64_t R_pad,
    int64_t D) {
  const int64_t pid_d = blockIdx.x;
  const int64_t pid_m = blockIdx.y;
  const int tid = threadIdx.x;
  const int64_t m0 = pid_m * 128;
  const int64_t d0 = pid_d * 128;

  __shared__ uint32_t smem_h[128][68];
  __shared__ int32_t smem_tok[128];
  __shared__ float smem_sc_w[128];
  __shared__ uint8_t smem_sr[512];
  __shared__ uint8_t smem_sc[512];

  if (m0 >= static_cast<int64_t>(pad_offs[E - 1])) {
    emit_colwise_2d_mxfp8_from_smem(
        smem_h, smem_sc, dq_col, ds_col, pad_offs, E, pid_d, pid_m, R_pad, D, tid);
    return;
  }

  if (tid < 128) {
    const int32_t flat = src_of_pad[m0 + tid];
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

#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int lr = it * 16 + rbase;
    const int64_t m_idx = m0 + lr;
    const int32_t tok = smem_tok[lr];
    const float w = smem_sc_w[lr];

    float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float local_amax = 0.0f;
    if (tok >= 0) {
      const uint4 raw = *reinterpret_cast<const uint4*>(
          dout_TD + static_cast<int64_t>(tok) * D + d0 + col_off);
      const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(p[j]);
        const float a0 = f.x * w;
        const float a1 = f.y * w;
        v[2 * j] = a0;
        v[2 * j + 1] = a1;
        local_amax = fmaxf(local_amax, fmaxf(fabsf(a0), fabsf(a1)));
      }
    }

    uint32_t s_u32[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __nv_bfloat162 b2 =
          __float22bfloat162_rn(make_float2(v[2 * j], v[2 * j + 1]));
      s_u32[j] = *reinterpret_cast<const uint32_t*>(&b2);
    }
    *reinterpret_cast<uint4*>(&smem_h[lr][lane16 * 4]) =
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
      smem_h, smem_sc, dq_col, ds_col, pad_offs, E, pid_d, pid_m, R_pad, D, tid);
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

// Vectorized BF16x8 permute backward: dx[t, :] = sum_k dout[inv_slot[t, k], :]
__global__ __launch_bounds__(128) void moe_permute_bwd_bf16x8_kernel(
    const __nv_bfloat16* __restrict__ dout_RD,
    const int32_t* __restrict__ inv_slot_TK,
    __nv_bfloat16* __restrict__ dx_TD,
    int64_t T,
    int64_t D_vec8,
    int32_t top_k) {
  const int64_t t = blockIdx.x;
  if (t >= T) return;
  const uint4* src_base = reinterpret_cast<const uint4*>(dout_RD);
  uint4* dst_row = reinterpret_cast<uint4*>(dx_TD) + t * D_vec8;
  const int32_t* inv_t = inv_slot_TK + t * top_k;

  for (int64_t c = threadIdx.x; c < D_vec8; c += blockDim.x) {
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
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

// Vectorized BF16x8 combine forward: out[t, :] = sum_k scores[t, k] * routed[inv_slot[t, k], :]
__global__ __launch_bounds__(128) void moe_combine_fwd_bf16x8_kernel(
    const __nv_bfloat16* __restrict__ routed_RD,
    const float* __restrict__ scores_TK,
    const int32_t* __restrict__ inv_slot_TK,
    __nv_bfloat16* __restrict__ out_TD,
    int64_t T,
    int64_t D_vec8,
    int32_t top_k) {
  const int64_t t = blockIdx.x;
  if (t >= T) return;
  const uint4* src_base = reinterpret_cast<const uint4*>(routed_RD);
  uint4* dst_row = reinterpret_cast<uint4*>(out_TD) + t * D_vec8;
  const int32_t* inv_t = inv_slot_TK + t * top_k;
  const float* sc_t = scores_TK + t * top_k;

  for (int64_t c = threadIdx.x; c < D_vec8; c += blockDim.x) {
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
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
// Reads dout_TD[t, :] ONCE linearly, writes drouted_RD[inv_slot[t, k], :] = dout * scores[t, k],
// and computes dscores[t, k] = dot(dout[t, :], routed_RD[inv_slot[t, k], :]).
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
  dim3 grid(static_cast<uint32_t>(V / 128), static_cast<uint32_t>(M / 128));
  ce_dlogits_bf16_col_mxfp8_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<__nv_bfloat16*>(logits_inout.data_ptr()),
      reinterpret_cast<const int64_t*>(labels.data_ptr()),
      reinterpret_cast<const float*>(lse_in.data_ptr()),
      reinterpret_cast<const float*>(inv_gvt.data_ptr()),
      reinterpret_cast<uint8_t*>(dq_col.data_ptr()),
      reinterpret_cast<uint8_t*>(ds_col.data_ptr()),
      M,
      V,
      ignore_index);
  check_launch("ce_dlogits_bf16_col_mxfp8_kernel");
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
  dim3 grid(static_cast<uint32_t>(F / 128), static_cast<uint32_t>(M / 128));
  const float b = static_cast<float>(beta);
  const float lb = static_cast<float>(linear_beta);
  situ_glu_2d_mxfp8_fwd_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(gate_up.data_ptr()),
      nullptr,
      0,
      reinterpret_cast<uint8_t*>(q_row.data_ptr()),
      reinterpret_cast<uint8_t*>(s_row.data_ptr()),
      reinterpret_cast<uint8_t*>(q_col.data_ptr()),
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
  dim3 grid(static_cast<uint32_t>(F / 128), static_cast<uint32_t>(M / 128));
  const float b = static_cast<float>(beta);
  const float lb = static_cast<float>(linear_beta);
  situ_glu_2d_mxfp8_fwd_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(gate_up.data_ptr()),
      reinterpret_cast<const int32_t*>(pad_offs.data_ptr()),
      E,
      reinterpret_cast<uint8_t*>(q_row.data_ptr()),
      reinterpret_cast<uint8_t*>(s_row.data_ptr()),
      reinterpret_cast<uint8_t*>(q_col.data_ptr()),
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
  const int32_t E = static_cast<int32_t>(pad_offs.size(0));
  require(M % 128 == 0 && F % 128 == 0,
          "kda_situ_glu_bwd_2d_mxfp8_grouped: M and F must be multiples of 128");
  cudaStream_t stream = stream_of(gate_up);
  dim3 grid(static_cast<uint32_t>((2 * F) / 128), static_cast<uint32_t>(M / 128));
  const float b = static_cast<float>(beta);
  const float lb = static_cast<float>(linear_beta);
  situ_glu_bwd_2d_mxfp8_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(gate_up.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(dh_in.data_ptr()),
      reinterpret_cast<const int32_t*>(pad_offs.data_ptr()),
      E,
      reinterpret_cast<uint8_t*>(dq_row.data_ptr()),
      reinterpret_cast<uint8_t*>(ds_row.data_ptr()),
      reinterpret_cast<uint8_t*>(dq_col.data_ptr()),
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
  dim3 grid(static_cast<uint32_t>(D / 128), static_cast<uint32_t>(R_pad / 128));
  moe_permute_to_2d_mxfp8_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x_TD.data_ptr()),
      reinterpret_cast<const int32_t*>(src_of_pad_R.data_ptr()),
      reinterpret_cast<const int32_t*>(pad_offs.data_ptr()),
      E,
      static_cast<int32_t>(top_k),
      reinterpret_cast<uint8_t*>(q_row.data_ptr()),
      reinterpret_cast<uint8_t*>(s_row.data_ptr()),
      reinterpret_cast<uint8_t*>(q_col.data_ptr()),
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
  dim3 grid(static_cast<uint32_t>(D / 128), static_cast<uint32_t>(R_pad / 128));
  moe_combine_bwd_drouted_2d_mxfp8_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(dout_TD.data_ptr()),
      reinterpret_cast<const float*>(scores_TK.data_ptr()),
      reinterpret_cast<const int32_t*>(src_of_pad_R.data_ptr()),
      reinterpret_cast<const int32_t*>(pad_offs.data_ptr()),
      E,
      top_k,
      reinterpret_cast<uint8_t*>(dq_row.data_ptr()),
      reinterpret_cast<uint8_t*>(ds_row.data_ptr()),
      reinterpret_cast<uint8_t*>(dq_col.data_ptr()),
      reinterpret_cast<uint8_t*>(ds_col.data_ptr()),
      R_pad,
      D);
  check_launch("moe_combine_bwd_drouted_2d_mxfp8_kernel");
  if (compute_dscores) {
    moe_combine_bwd_dscores_only_bf16x8_kernel<<<static_cast<uint32_t>(T), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(dout_TD.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(routed_RD.data_ptr()),
        reinterpret_cast<const int32_t*>(inv_slot_TK.data_ptr()),
        reinterpret_cast<float*>(dscores_TK.data_ptr()),
        T,
        D / 8,
        top_k);
    check_launch("moe_combine_bwd_dscores_only_bf16x8_kernel");
  }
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
    int64_t total_rows) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 8;
  for (int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + warp_id;
       row < total_rows;
       row += stride) {
    float v[4];
    const int64_t off = row * 128 + lane * 4;
    load_bf16x4(x_THD + off, v);
    const float sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
    const float inv = rsqrtf(warp_sum_f32(sq) + kWarpdriveL2Eps);
    if (lane == 0) x_inv_TH[row] = inv;
    v[0] *= inv;
    v[1] *= inv;
    v[2] *= inv;
    v[3] *= inv;
    store_bf16x4(x_hat_THD + off, v);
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
    int num_docs) {
  const int64_t active_end = static_cast<int64_t>(cu_seqlens[num_docs]);
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t total_rows = T * H;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 8;
  for (int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + warp_id;
       row < total_rows;
       row += stride) {
    const int64_t tok = row / H;
    const int64_t off = row * 128 + lane * 4;
    if (tok < active_end) {
      float xh[4], dxh[4];
      load_bf16x4(x_hat_THD + off, xh);
      load_bf16x4(dx_hat_THD + off, dxh);
      const float dot =
          warp_sum_f32(xh[0] * dxh[0] + xh[1] * dxh[1] + xh[2] * dxh[2] + xh[3] * dxh[3]);
      const float inv = x_inv_TH[row];
      float dx[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        dx[i] = (dxh[i] - xh[i] * dot) * inv;
      }
      store_bf16x4(dx_THD + off, dx);
    } else {
      *reinterpret_cast<uint64_t*>(dx_THD + off) = 0ULL;
    }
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

// Fused KV prep: k L2-norm + v GQA expand + beta sigmoid expand +
// optional safe_gate expand + zero-extra-HBM per-channel s_max / sat_count monitor.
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
    __nv_bfloat16* __restrict__ v_h_THV,
    float* __restrict__ g_h_THK,
    float* __restrict__ b_h_TH,
    float* __restrict__ monitor_smax_GK,
    int64_t* __restrict__ monitor_sat_count,
    int64_t T,
    int G,
    int group_size,
    int num_docs,
    float lower_bound,
    float sat_thresh,
    int compute_safe_gate) {
  const int g = blockIdx.y;
  const int H = G * group_size;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t active_end = static_cast<int64_t>(cu_seqlens[num_docs]);

  const float amp = expf(A_log_G[g]);
  float dt[4];
  if (compute_safe_gate) {
    const float4 dt4 = *reinterpret_cast<const float4*>(dt_bias_GK + g * 128 + lane * 4);
    dt[0] = dt4.x;
    dt[1] = dt4.y;
    dt[2] = dt4.z;
    dt[3] = dt4.w;
  }

  float reg_smax[4] = {
      -std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
  };
  int64_t reg_sat = 0;

  const int64_t stride = static_cast<int64_t>(gridDim.x) * 8;
  for (int64_t t = static_cast<int64_t>(blockIdx.x) * 8 + warp_id;
       t < T;
       t += stride) {
    const int64_t kv_row = t * G + g;
    const int64_t kv_off = kv_row * 128 + lane * 4;

    // 1. K L2-norm
    float kv[4];
    load_bf16x4(k_TGK + kv_off, kv);
    const float sq = kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2] + kv[3] * kv[3];
    const float rk = rsqrtf(warp_sum_f32(sq) + kWarpdriveL2Eps);
    if (lane == 0) k_inv_TG[kv_row] = rk;
    kv[0] *= rk;
    kv[1] *= rk;
    kv[2] *= rk;
    kv[3] *= rk;
    store_bf16x4(k_hat_TGK + kv_off, kv);

    // 2. V raw 64-bit GQA expand (zero FP32 unpack/repack)
    const uint64_t v_raw = *reinterpret_cast<const uint64_t*>(v_TGV + kv_off);
    const int64_t h_base = t * H + g * group_size;
    for (int r = 0; r < group_size; ++r) {
      *reinterpret_cast<uint64_t*>(v_h_THV + (h_base + r) * 128 + lane * 4) = v_raw;
    }

    // 3. Beta sigmoid GQA expand
    if (lane == 0) {
      const float beta = ptx_sigmoid_approx(__bfloat162float(raw_beta_TG[kv_row]));
      for (int r = 0; r < group_size; ++r) {
        b_h_TH[h_base + r] = beta;
      }
    }

    // 4. Safe gate + fused saturation monitor
    if (compute_safe_gate) {
      float rg[4];
      load_bf16x4(raw_gate_TGK + kv_off, rg);
      float4 g4;
      const float s0 = amp * (rg[0] + dt[0]);
      const float s1 = amp * (rg[1] + dt[1]);
      const float s2 = amp * (rg[2] + dt[2]);
      const float s3 = amp * (rg[3] + dt[3]);
      g4.x = lower_bound * ptx_sigmoid_approx(s0);
      g4.y = lower_bound * ptx_sigmoid_approx(s1);
      g4.z = lower_bound * ptx_sigmoid_approx(s2);
      g4.w = lower_bound * ptx_sigmoid_approx(s3);
      for (int r = 0; r < group_size; ++r) {
        *reinterpret_cast<float4*>(g_h_THK + (h_base + r) * 128 + lane * 4) = g4;
      }
      if (t < active_end) {
        reg_smax[0] = fmaxf(reg_smax[0], s0);
        reg_smax[1] = fmaxf(reg_smax[1], s1);
        reg_smax[2] = fmaxf(reg_smax[2], s2);
        reg_smax[3] = fmaxf(reg_smax[3], s3);
        reg_sat += static_cast<int64_t>(s0 > sat_thresh)
                 + static_cast<int64_t>(s1 > sat_thresh)
                 + static_cast<int64_t>(s2 > sat_thresh)
                 + static_cast<int64_t>(s3 > sat_thresh);
      }
    }
  }

  if (compute_safe_gate && monitor_smax_GK != nullptr) {
    __shared__ float sm_smax[8][128];
    __shared__ int64_t sm_sat[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      sm_smax[warp_id][lane * 4 + i] = reg_smax[i];
    }
    int64_t w_sat = reg_sat;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      w_sat += __shfl_xor_sync(0xFFFFFFFFu, w_sat, mask);
    }
    if (lane == 0) sm_sat[warp_id] = w_sat;
    __syncthreads();

    if (warp_id == 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int d = lane * 4 + i;
        float mx = sm_smax[0][d];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
          mx = fmaxf(mx, sm_smax[w][d]);
        }
        atomic_max_f32(monitor_smax_GK + g * 128 + d, mx);
      }
      if (lane == 0 && monitor_sat_count != nullptr) {
        int64_t total_sat = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) total_sat += sm_sat[w];
        if (total_sat > 0) {
          atomicAdd(reinterpret_cast<unsigned long long*>(monitor_sat_count),
                    static_cast<unsigned long long>(total_sat));
        }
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
  const int g = blockIdx.y;
  const int H = G * group_size;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const float amp = expf(A_log_G[g]);
  float dt[4];
  if (compute_safe_gate) {
    const float4 dt4 = *reinterpret_cast<const float4*>(dt_bias_GK + g * 128 + lane * 4);
    dt[0] = dt4.x;
    dt[1] = dt4.y;
    dt[2] = dt4.z;
    dt[3] = dt4.w;
  }
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 8;
  for (int64_t t = static_cast<int64_t>(blockIdx.x) * 8 + warp_id;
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
      load_bf16x4(raw_gate_TGK + kv_row * 128 + lane * 4, rg);
      float4 g4;
      g4.x = lower_bound * ptx_sigmoid_approx(amp * (rg[0] + dt[0]));
      g4.y = lower_bound * ptx_sigmoid_approx(amp * (rg[1] + dt[1]));
      g4.z = lower_bound * ptx_sigmoid_approx(amp * (rg[2] + dt[2]));
      g4.w = lower_bound * ptx_sigmoid_approx(amp * (rg[3] + dt[3]));
      for (int r = 0; r < group_size; ++r) {
        *reinterpret_cast<float4*>(g_h_THK + (h_base + r) * 128 + lane * 4) = g4;
      }
    }
  }
}

// Mask dout copy only onto active_end (preserves caller's dout_THV immutably).
__global__ __launch_bounds__(256) void kda_mask_dout_bf16_kernel(
    const __nv_bfloat16* __restrict__ dout_THV,
    const int32_t* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ dout_m_THV,
    int64_t T,
    int H,
    int num_docs) {
  const int64_t active_end = static_cast<int64_t>(cu_seqlens[num_docs]);
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t total_rows = T * H;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 8;
  for (int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + warp_id;
       row < total_rows;
       row += stride) {
    const int64_t tok = row / H;
    const int64_t off = row * 128 + lane * 4;
    const uint64_t val =
        (tok < active_end) ? *reinterpret_cast<const uint64_t*>(dout_THV + off) : 0ULL;
    *reinterpret_cast<uint64_t*>(dout_m_THV + off) = val;
  }
}

// Fused KV backward post: dk L2-norm bwd + db GQA sum & beta bwd +
// optional safe_gate GQA sum, drg, ddt_bias, dA_log reductions.
__global__ __launch_bounds__(256) void kda_kv_bwd_post_kernel(
    const __nv_bfloat16* __restrict__ k_hat_TGK,
    const __nv_bfloat16* __restrict__ dk_hat_TGK,
    const float* __restrict__ k_inv_TG,
    const __nv_bfloat16* __restrict__ raw_gate_TGK,
    const __nv_bfloat16* __restrict__ raw_beta_TG,
    const float* __restrict__ A_log_G,
    const float* __restrict__ dt_bias_GK,
    const float* __restrict__ dg_h_THK,
    const float* __restrict__ db_h_TH,
    const int32_t* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ dk_TGK,
    __nv_bfloat16* __restrict__ drg_TGK,
    __nv_bfloat16* __restrict__ drb_TG,
    float* __restrict__ dA_log_G,
    float* __restrict__ ddt_bias_GK,
    int64_t T,
    int G,
    int group_size,
    int num_docs,
    float lower_bound,
    int compute_safe_gate) {
  const int g = blockIdx.y;
  const int H = G * group_size;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t active_end = static_cast<int64_t>(cu_seqlens[num_docs]);

  const float amp = expf(A_log_G[g]);
  float dt[4];
  if (compute_safe_gate) {
    const float4 dt4 = *reinterpret_cast<const float4*>(dt_bias_GK + g * 128 + lane * 4);
    dt[0] = dt4.x;
    dt[1] = dt4.y;
    dt[2] = dt4.z;
    dt[3] = dt4.w;
  }
  float ddt_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float dalog_acc = 0.0f;

  const int64_t stride = static_cast<int64_t>(gridDim.x) * 8;
  for (int64_t t = static_cast<int64_t>(blockIdx.x) * 8 + warp_id;
       t < T;
       t += stride) {
    const int64_t kv_row = t * G + g;
    const int64_t kv_off = kv_row * 128 + lane * 4;
    const int64_t h_base = t * H + g * group_size;

    if (t < active_end) {
      // 1. K L2-norm backward using saved k_hat & k_inv (no k_c read)
      float kh[4], dkh[4];
      load_bf16x4(k_hat_TGK + kv_off, kh);
      load_bf16x4(dk_hat_TGK + kv_off, dkh);
      const float dot =
          warp_sum_f32(kh[0] * dkh[0] + kh[1] * dkh[1] + kh[2] * dkh[2] + kh[3] * dkh[3]);
      const float inv = k_inv_TG[kv_row];
      float dk[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) dk[i] = (dkh[i] - kh[i] * dot) * inv;
      store_bf16x4(dk_TGK + kv_off, dk);

      // 2. Beta GQA group sum & sigmoid backward
      if (lane == 0) {
        float db = 0.0f;
        for (int r = 0; r < group_size; ++r) db += db_h_TH[h_base + r];
        const float sb = ptx_sigmoid_approx(__bfloat162float(raw_beta_TG[kv_row]));
        drb_TG[kv_row] = __float2bfloat16_rn(db * sb * (1.0f - sb));
      }

      // 3. Safe gate GQA group sum + drg + ddt_bias/dA_log accumulators
      if (compute_safe_gate) {
        float dg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int r = 0; r < group_size; ++r) {
          const float4 g4 =
              *reinterpret_cast<const float4*>(dg_h_THK + (h_base + r) * 128 + lane * 4);
          dg[0] += g4.x;
          dg[1] += g4.y;
          dg[2] += g4.z;
          dg[3] += g4.w;
        }
        float rg[4];
        load_bf16x4(raw_gate_TGK + kv_off, rg);
        float drg[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float u = rg[i] + dt[i];
          const float sg = ptx_sigmoid_approx(amp * u);
          const float ds = dg[i] * (lower_bound * sg * (1.0f - sg));
          const float ds_amp = ds * amp;
          drg[i] = ds_amp;
          ddt_acc[i] += ds_amp;
          dalog_acc += ds_amp * u;
        }
        store_bf16x4(drg_TGK + kv_off, drg);
      }
    } else {
      *reinterpret_cast<uint64_t*>(dk_TGK + kv_off) = 0ULL;
      if (lane == 0) drb_TG[kv_row] = __float2bfloat16_rn(0.0f);
      if (compute_safe_gate) {
        *reinterpret_cast<uint64_t*>(drg_TGK + kv_off) = 0ULL;
      }
    }
  }

  if (compute_safe_gate) {
    __shared__ float sm_ddt[8][128];
    __shared__ float sm_dalog[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      sm_ddt[warp_id][lane * 4 + i] = ddt_acc[i];
    }
    const float w_dalog = warp_sum_f32(dalog_acc);
    if (lane == 0) sm_dalog[warp_id] = w_dalog;
    __syncthreads();

    if (warp_id == 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int d = lane * 4 + i;
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += sm_ddt[w][d];
        atomicAdd(ddt_bias_GK + g * 128 + d, s);
      }
      if (lane == 0) {
        float s_a = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s_a += sm_dalog[w];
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
      std::min<int64_t>((q_rows + 7) / 8, 2048));
  if (q_grid > 0) {
    kda_l2norm_fwd_kernel<<<q_grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_THK.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(q_hat_THK.data_ptr()),
        reinterpret_cast<float*>(q_inv_TH.data_ptr()),
        q_rows);
    check_launch("kda_l2norm_fwd_kernel");
  }

  const uint32_t kv_grid_x = static_cast<uint32_t>(
      std::min<int64_t>((T + 7) / 8, 256));
  const int compute_safe_gate = (gate_mode == 0) ? 1 : 0;
  if (kv_grid_x > 0) {
    kda_kv_fwd_prep_kernel<<<dim3(kv_grid_x, G), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(k_TGK.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(v_TGV.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(raw_gate_TGK.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(raw_beta_TG.data_ptr()),
        reinterpret_cast<const float*>(A_log_G.data_ptr()),
        reinterpret_cast<const float*>(dt_bias_GK.data_ptr()),
        reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(k_hat_TGK.data_ptr()),
        reinterpret_cast<float*>(k_inv_TG.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(v_h_THV.data_ptr()),
        reinterpret_cast<float*>(g_h_THK.data_ptr()),
        reinterpret_cast<float*>(b_h_TH.data_ptr()),
        reinterpret_cast<float*>(monitor_smax_GK.data_ptr()),
        reinterpret_cast<int64_t*>(monitor_sat_count.data_ptr()),
        T,
        G,
        group_size,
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

  const uint32_t kv_grid_x = static_cast<uint32_t>(
      std::min<int64_t>((T + 7) / 8, 256));
  const int compute_safe_gate = (gate_mode == 0) ? 1 : 0;
  if (kv_grid_x > 0) {
    kda_bwd_gate_beta_prep_kernel<<<dim3(kv_grid_x, G), 256, 0, stream>>>(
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

  const uint32_t dout_grid = static_cast<uint32_t>(
      std::min<int64_t>((T * H + 7) / 8, 2048));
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
      std::min<int64_t>((T * H + 7) / 8, 2048));
  if (q_grid > 0) {
    kda_l2norm_bwd_tail_kernel<<<q_grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_hat_THK.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(dq_hat_THK.data_ptr()),
        reinterpret_cast<const float*>(q_inv_TH.data_ptr()),
        reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dq_THK.data_ptr()),
        T,
        H,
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

  const uint32_t kv_grid_x = static_cast<uint32_t>(
      std::min<int64_t>((T + 7) / 8, 256));
  const int compute_safe_gate = (gate_mode == 0) ? 1 : 0;
  if (kv_grid_x > 0) {
    kda_kv_bwd_post_kernel<<<dim3(kv_grid_x, G), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(k_hat_TGK.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(dk_hat_TGK.data_ptr()),
        reinterpret_cast<const float*>(k_inv_TG.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(raw_gate_TGK.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(raw_beta_TG.data_ptr()),
        reinterpret_cast<const float*>(A_log_G.data_ptr()),
        reinterpret_cast<const float*>(dt_bias_GK.data_ptr()),
        reinterpret_cast<const float*>(dg_h_THK.data_ptr()),
        reinterpret_cast<const float*>(db_h_TH.data_ptr()),
        reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dk_TGK.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(drg_TGK.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(drb_TG.data_ptr()),
        reinterpret_cast<float*>(dA_log_G.data_ptr()),
        reinterpret_cast<float*>(ddt_bias_GK.data_ptr()),
        T,
        G,
        group_size,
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

TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_online_ce_lse, kda_online_ce_lse);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_ce_dlogits_2d_mxfp8, kda_ce_dlogits_2d_mxfp8);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    kda_ce_dlogits_bf16_col_mxfp8, kda_ce_dlogits_bf16_col_mxfp8);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    kda_situ_glu_2d_mxfp8_fwd, kda_situ_glu_2d_mxfp8_fwd);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    kda_situ_glu_2d_mxfp8_fwd_grouped, kda_situ_glu_2d_mxfp8_fwd_grouped);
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
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_moe_combine_fwd, kda_moe_combine_fwd);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_moe_combine_bwd, kda_moe_combine_bwd);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    kda_warpdrive_fwd_prep_fused, kda_warpdrive_fwd_prep_fused);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    kda_warpdrive_zero_tail_bf16, kda_warpdrive_zero_tail_bf16);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    kda_warpdrive_bwd_gate_prep_fused, kda_warpdrive_bwd_gate_prep_fused);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    kda_warpdrive_bwd_post_fused, kda_warpdrive_bwd_post_fused);

}  // namespace kda_moe_csrc
