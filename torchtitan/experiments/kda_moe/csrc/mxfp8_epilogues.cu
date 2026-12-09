// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "mxfp8_common.cuh"

namespace kda_moe_csrc {

namespace {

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

}  // namespace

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

TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    kda_gated_rms_norm_2d_mxfp8_fwd, kda_gated_rms_norm_2d_mxfp8_fwd);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    kda_situ_glu_2d_mxfp8_fwd, kda_situ_glu_2d_mxfp8_fwd);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    kda_situ_glu_bwd_2d_mxfp8, kda_situ_glu_bwd_2d_mxfp8);

}  // namespace kda_moe_csrc
