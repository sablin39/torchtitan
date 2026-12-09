// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "mxfp8_common.cuh"

#include <cmath>
#include <limits>

namespace kda_moe_csrc {

namespace {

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

TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_online_ce_lse, kda_online_ce_lse);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_ce_dlogits_2d_mxfp8, kda_ce_dlogits_2d_mxfp8);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    kda_ce_dlogits_bf16_col_mxfp8, kda_ce_dlogits_bf16_col_mxfp8);

}  // namespace kda_moe_csrc
