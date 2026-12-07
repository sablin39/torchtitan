// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "common.cuh"

namespace kda_moe_csrc {

// ============================================================================
// Blackwell Warp-Specialized Single-Pass ChunkWY State-Shared GQA-KDA (v7)
//   - True state-shared GQA: H_kv recurrent states [K=128, V=128] shared across
//     G = H_q / H_kv query heads via Dual-GEMM ([K_dec; Q_dec_0..G-1] @ S_prev).
//   - Warp-parallel intra-chunk matrices (ZERO cta_8warp reduction barriers!):
//       * Warp 0 computes W_kk (8 BF16 MMAs) + 4-syncwarp blockwise T_inv
//         CONCURRENTLY while Warps 1..G compute A_qk[0..G-1] in parallel!
//       * Warps 0..G-1 compute dA_qk[0..G-1] in parallel (1 barrier for all G)!
//   - Zero stack frame, zero register spills (2 CTAs/SM = 296 CTAs/wave for
//     G <= 2 covering S & M; 1 CTA/SM = 148 CTAs/wave covering L's 128 CTAs!).
// ============================================================================

constexpr int kKDADim = 128;
constexpr int kSubChunk = 16;
constexpr int kCkptChunk = 16;
constexpr float kL2NormEps = 1.0e-6f;
constexpr float kLog2E = 1.4426950408889634f;

__device__ __forceinline__ float ptx_exp(float x) {
  const float xc = fmaxf(x, -87.3f) * kLog2E;
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(xc));
  return r;
}

__device__ __forceinline__ uint32_t to_tf32_bits(float v) {
  uint32_t r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(v));
  return r;
}

__device__ __forceinline__ uint32_t pack_bf16_pair(__nv_bfloat16 lo,
                                                   __nv_bfloat16 hi) {
  __nv_bfloat162 b2 = __halves2bfloat162(lo, hi);
  return *reinterpret_cast<uint32_t*>(&b2);
}

__device__ __forceinline__ void mma_m16n8k8_tf32(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void zero_frag_16x16(float (&acc)[2][4]) {
#pragma unroll
  for (int nb = 0; nb < 2; ++nb) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[nb][i] = 0.0f;
  }
}

__device__ __forceinline__ void store_frag_16x16_f32(const float (&acc)[2][4],
                                                     float* dst, int ldd,
                                                     int lane) {
  const int t0 = lane & 3;
  const int t1 = lane >> 2;
#pragma unroll
  for (int nb = 0; nb < 2; ++nb) {
    const int n0 = nb * 8 + 2 * t0;
    dst[t1 * ldd + n0 + 0] = acc[nb][0];
    dst[t1 * ldd + n0 + 1] = acc[nb][1];
    dst[(t1 + 8) * ldd + n0 + 0] = acc[nb][2];
    dst[(t1 + 8) * ldd + n0 + 1] = acc[nb][3];
  }
}

__device__ __forceinline__ void store_frag_16x16_bf16(
    const float (&acc)[2][4], __nv_bfloat16* dst, int ldd, int lane) {
  const int t0 = lane & 3;
  const int t1 = lane >> 2;
#pragma unroll
  for (int nb = 0; nb < 2; ++nb) {
    const int n0 = nb * 8 + 2 * t0;
    dst[t1 * ldd + n0 + 0] = __float2bfloat16_rn(acc[nb][0]);
    dst[t1 * ldd + n0 + 1] = __float2bfloat16_rn(acc[nb][1]);
    dst[(t1 + 8) * ldd + n0 + 0] = __float2bfloat16_rn(acc[nb][2]);
    dst[(t1 + 8) * ldd + n0 + 1] = __float2bfloat16_rn(acc[nb][3]);
  }
}

template <int KDim, bool TransA, bool TransB>
__device__ __forceinline__ void warp_mma_tf32_16x16(const float* A, int lda,
                                                    const float* B, int ldb,
                                                    float (&acc)[2][4],
                                                    int lane) {
  const int t0 = lane & 3;
  const int t1 = lane >> 2;
#pragma unroll
  for (int ks = 0; ks < KDim; ks += 8) {
    const float av0 = TransA ? A[(ks + t0) * lda + t1] : A[t1 * lda + (ks + t0)];
    const float av1 =
        TransA ? A[(ks + t0) * lda + (t1 + 8)] : A[(t1 + 8) * lda + (ks + t0)];
    const float av2 = TransA ? A[(ks + t0 + 4) * lda + t1]
                             : A[t1 * lda + (ks + t0 + 4)];
    const float av3 = TransA ? A[(ks + t0 + 4) * lda + (t1 + 8)]
                             : A[(t1 + 8) * lda + (ks + t0 + 4)];
    const uint32_t a0 = to_tf32_bits(av0);
    const uint32_t a1 = to_tf32_bits(av1);
    const uint32_t a2 = to_tf32_bits(av2);
    const uint32_t a3 = to_tf32_bits(av3);
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      const int ncol = nb * 8 + t1;
      const float bv0 =
          TransB ? B[ncol * ldb + (ks + t0)] : B[(ks + t0) * ldb + ncol];
      const float bv1 = TransB ? B[ncol * ldb + (ks + t0 + 4)]
                               : B[(ks + t0 + 4) * ldb + ncol];
      mma_m16n8k8_tf32(acc[nb], a0, a1, a2, a3, to_tf32_bits(bv0),
                       to_tf32_bits(bv1));
    }
  }
}

template <int KDim, bool TransA, bool TransB>
__device__ __forceinline__ void warp_mma_bf16_16x16(
    const __nv_bfloat16* A, int lda, const __nv_bfloat16* B, int ldb,
    float (&acc)[2][4], int lane) {
  const int t0 = lane & 3;
  const int t1 = lane >> 2;
#pragma unroll
  for (int ks = 0; ks < KDim; ks += 16) {
    const int k0 = ks + 2 * t0;
    const int k8 = k0 + 8;
    const uint32_t a0 =
        TransA ? pack_bf16_pair(A[(k0 + 0) * lda + t1], A[(k0 + 1) * lda + t1])
               : pack_bf16_pair(A[t1 * lda + k0 + 0], A[t1 * lda + k0 + 1]);
    const uint32_t a1 = TransA ? pack_bf16_pair(A[(k0 + 0) * lda + (t1 + 8)],
                                                A[(k0 + 1) * lda + (t1 + 8)])
                               : pack_bf16_pair(A[(t1 + 8) * lda + k0 + 0],
                                                A[(t1 + 8) * lda + k0 + 1]);
    const uint32_t a2 =
        TransA ? pack_bf16_pair(A[(k8 + 0) * lda + t1], A[(k8 + 1) * lda + t1])
               : pack_bf16_pair(A[t1 * lda + k8 + 0], A[t1 * lda + k8 + 1]);
    const uint32_t a3 = TransA ? pack_bf16_pair(A[(k8 + 0) * lda + (t1 + 8)],
                                                A[(k8 + 1) * lda + (t1 + 8)])
                               : pack_bf16_pair(A[(t1 + 8) * lda + k8 + 0],
                                                A[(t1 + 8) * lda + k8 + 1]);
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      const int ncol = nb * 8 + t1;
      const uint32_t b0 =
          TransB ? pack_bf16_pair(B[ncol * ldb + k0 + 0], B[ncol * ldb + k0 + 1])
                 : pack_bf16_pair(B[(k0 + 0) * ldb + ncol],
                                  B[(k0 + 1) * ldb + ncol]);
      const uint32_t b1 =
          TransB ? pack_bf16_pair(B[ncol * ldb + k8 + 0], B[ncol * ldb + k8 + 1])
                 : pack_bf16_pair(B[(k8 + 0) * ldb + ncol],
                                  B[(k8 + 1) * ldb + ncol]);
      mma_m16n8k16_bf16(acc[nb], a0, a1, a2, a3, b0, b1);
    }
  }
}

__device__ __forceinline__ float warp_sum32(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ void invert_unit_lower_16x16_warp0(
    const float (&L)[16][20], float (&T_inv)[16][20], float (&tmp)[8][8],
    int lane) {
#pragma unroll
  for (int idx = lane; idx < 256; idx += 32) {
    const int r = idx >> 4;
    const int c = idx & 15;
    T_inv[r][c] = (r == c) ? 1.0f : 0.0f;
  }
  __syncwarp();

  if (lane < 4) {
    const int base = lane * 4;
    const float a10 = L[base + 1][base + 0];
    const float a20 = L[base + 2][base + 0];
    const float a21 = L[base + 2][base + 1];
    const float a30 = L[base + 3][base + 0];
    const float a31 = L[base + 3][base + 1];
    const float a32 = L[base + 3][base + 2];

    const float t10 = -a10;
    const float t21 = -a21;
    const float t32 = -a32;
    const float t20 = -a20 - a21 * t10;
    const float t31 = -a31 - a32 * t21;
    const float t30 = -a30 - a31 * t10 - a32 * t20;

    T_inv[base + 1][base + 0] = t10;
    T_inv[base + 2][base + 0] = t20;
    T_inv[base + 2][base + 1] = t21;
    T_inv[base + 3][base + 0] = t30;
    T_inv[base + 3][base + 1] = t31;
    T_inv[base + 3][base + 2] = t32;
  }
  __syncwarp();

  {
    const int blk = lane >> 4;
    const int i = (lane >> 2) & 3;
    const int j = lane & 3;
    const int base = blk * 8;
    float m_ij = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      m_ij += L[base + 4 + i][base + k] * T_inv[base + k][base + j];
    }
    tmp[blk * 4 + i][j] = m_ij;
  }
  __syncwarp();
  {
    const int blk = lane >> 4;
    const int i = (lane >> 2) & 3;
    const int j = lane & 3;
    const int base = blk * 8;
    float res = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      res -= T_inv[base + 4 + i][base + 4 + k] * tmp[blk * 4 + k][j];
    }
    T_inv[base + 4 + i][base + j] = res;
  }
  __syncwarp();

#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int idx = pass * 32 + lane;
    const int i = idx >> 3;
    const int j = idx & 7;
    float m_ij = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      m_ij += L[8 + i][k] * T_inv[k][j];
    }
    tmp[i][j] = m_ij;
  }
  __syncwarp();
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int idx = pass * 32 + lane;
    const int i = idx >> 3;
    const int j = idx & 7;
    float res = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      res -= T_inv[8 + i][8 + k] * tmp[k][j];
    }
    T_inv[8 + i][j] = res;
  }
  __syncwarp();
}

// ============================================================================
// 1. Batched-Warp Single-Pass Forward Kernel (4 barriers/chunk!)
// ============================================================================

template <int G>
struct FwdBatchedSmem {
  __nv_bfloat16 s_bf16[128][136];
  __nv_bfloat16 k_dec[16][136];
  __nv_bfloat16 k_dec_sh[16][136];
  __nv_bfloat16 k_inv_sh[16][136];
  __nv_bfloat16 k_rest[16][136];
  __nv_bfloat16 q_dec[G * 16][136];
  __nv_bfloat16 q_dec_sh[G * 16][136];
  __nv_bfloat16 v_bf16[16][136];
  __nv_bfloat16 u_bf16[16][136];
  __nv_bfloat16 a_qk_bf16[G][16][24];
  float g_cum[16][132];
  float work_f32[16][132];
  float decay_last[128];
  float dt_bias[128];
  float beta[16];
  float w_kk[16][20];
  float l_mat[16][20];
  float t_inv[16][20];
  float inv_tmp[8][8];
};
static_assert(sizeof(FwdBatchedSmem<2>) <= 113664, "FwdBatchedSmem<2> 2 CTAs/SM");
static_assert(sizeof(FwdBatchedSmem<8>) <= 228000, "FwdBatchedSmem<8> fits SMEM");

template <int G>
__global__ __launch_bounds__(256, (G <= 2 ? 2 : 1)) void kda_wy_gqa_fwd_kernel(
    const __nv_bfloat16* __restrict__ q_THqK,
    const __nv_bfloat16* __restrict__ k_THkvK,
    const __nv_bfloat16* __restrict__ v_THkvV,
    const __nv_bfloat16* __restrict__ raw_gate_THkvK,
    const __nv_bfloat16* __restrict__ raw_beta_THkv,
    const float* __restrict__ A_log_Hkv,
    const float* __restrict__ dt_bias_HkvK,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_offsets,
    __nv_bfloat16* __restrict__ out_THqV,
    __nv_bfloat16* __restrict__ S_ckpt,
    int H_kv, float scale, float lower_bound) {
  extern __shared__ char smem_raw[];
  auto& sm = *reinterpret_cast<FwdBatchedSmem<G>*>(smem_raw);

  const int h_kv = blockIdx.x;
  const int doc = blockIdx.y;
  const int H_q = H_kv * G;
  const int doc_start = cu_seqlens[doc];
  const int doc_end = cu_seqlens[doc + 1];
  if (doc_start >= doc_end) return;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int t0 = lane & 3;
  const int t1 = lane >> 2;
  const int v_warp_base = warp_id * 16;

  const float amp = expf(A_log_Hkv[h_kv]);
  if (tid < 128) sm.dt_bias[tid] = dt_bias_HkvK[h_kv * kKDADim + tid];
  __syncthreads();

  float s_reg[8][2][4];
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) zero_frag_16x16(s_reg[kb]);

  const int num_doc_chunks =
      (doc_end - doc_start + kCkptChunk - 1) / kCkptChunk;
  const int chunk_base = chunk_offsets[doc];

  for (int c_local = 0; c_local < num_doc_chunks; ++c_local) {
    const int c_global = chunk_base + c_local;
    const int sub_start = doc_start + c_local * kSubChunk;
    const int sub_len = min(kSubChunk, doc_end - sub_start);

    __nv_bfloat16* ckpt_ptr =
        S_ckpt + (int64_t(c_global) * H_kv + h_kv) * (kKDADim * kKDADim);
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      store_frag_16x16_bf16(
          s_reg[kb], ckpt_ptr + (kb * 16) * kKDADim + v_warp_base, kKDADim,
          lane);
      store_frag_16x16_bf16(s_reg[kb], &sm.s_bf16[kb * 16][v_warp_base], 136,
                            lane);
    }

    // Batch load K, V, raw_gate, raw_beta AND all G Q heads before Barrier 1!
    for (int idx = warp_id; idx < 16; idx += 8) {
      if (idx < sub_len) {
        const int64_t tok = sub_start + idx;
        const int64_t kv_off = (tok * H_kv + h_kv) * kKDADim;
        float kv[4], vv[4], gv[4];
        load_bf16x4(k_THkvK + kv_off + lane * 4, kv);
        load_bf16x4(v_THkvV + kv_off + lane * 4, vv);
        load_bf16x4(raw_gate_THkvK + kv_off + lane * 4, gv);
        float sq = kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2] + kv[3] * kv[3];
        const float rk = rsqrtf(warp_sum32(sq) + kL2NormEps);
        if (lane == 0) {
          sm.beta[idx] = ptx_sigmoid_approx(
              __bfloat162float(raw_beta_THkv[tok * H_kv + h_kv]));
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int d = lane * 4 + i;
          sm.k_dec[idx][d] = __float2bfloat16_rn(kv[i] * rk);
          sm.v_bf16[idx][d] = __float2bfloat16_rn(vv[i]);
          sm.g_cum[idx][d] =
              lower_bound * ptx_sigmoid_approx(amp * (gv[i] + sm.dt_bias[d]));
        }
      } else {
        if (lane == 0) sm.beta[idx] = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int d = lane * 4 + i;
          sm.k_dec[idx][d] = __float2bfloat16_rn(0.0f);
          sm.v_bf16[idx][d] = __float2bfloat16_rn(0.0f);
          sm.g_cum[idx][d] = 0.0f;
        }
      }
    }

    for (int qr = warp_id; qr < G * 16; qr += 8) {
      const int r = qr >> 4;
      const int idx = qr & 15;
      if (idx < sub_len) {
        const int64_t q_off =
            (int64_t(sub_start + idx) * H_q + (h_kv * G + r)) * kKDADim;
        float qv[4];
        load_bf16x4(q_THqK + q_off + lane * 4, qv);
        float sq = qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2] + qv[3] * qv[3];
        const float rq = scale * rsqrtf(warp_sum32(sq) + kL2NormEps);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          sm.q_dec[qr][lane * 4 + i] = __float2bfloat16_rn(qv[i] * rq);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          sm.q_dec[qr][lane * 4 + i] = __float2bfloat16_rn(0.0f);
        }
      }
    }
    __syncthreads();  // Barrier 1

    if (tid < 128) {
      const int d = tid;
      float acc_g = 0.0f;
#pragma unroll
      for (int t = 0; t < 16; ++t) {
        acc_g += sm.g_cum[t][d];
        sm.g_cum[t][d] = acc_g;
      }
      const float g_ref = sm.g_cum[7][d];
      const float g_last = sm.g_cum[15][d];
      sm.decay_last[d] = ptx_exp(g_last);
      const float e_ref = ptx_exp(g_ref);
      const float e_last_minus_ref = ptx_exp(g_last - g_ref);
#pragma unroll
      for (int t = 0; t < 16; ++t) {
        const float kh = __bfloat162float(sm.k_dec[t][d]);
        const float gc = sm.g_cum[t][d];
        const float e_pos_sh = ptx_exp(gc - g_ref);
        const float e_neg_sh = ptx_exp(g_ref - gc);
        const float e_pos = e_pos_sh * e_ref;
        sm.k_dec_sh[t][d] = __float2bfloat16_rn(kh * e_pos_sh);
        sm.k_inv_sh[t][d] = __float2bfloat16_rn(kh * e_neg_sh);
        sm.k_dec[t][d] = __float2bfloat16_rn(kh * e_pos);
        sm.k_rest[t][d] = __float2bfloat16_rn(
            (t < sub_len) ? (kh * (e_neg_sh * e_last_minus_ref)) : 0.0f);
#pragma unroll
        for (int r = 0; r < G; ++r) {
          const float qhs = __bfloat162float(sm.q_dec[r * 16 + t][d]);
          sm.q_dec_sh[r * 16 + t][d] = __float2bfloat16_rn(qhs * e_pos_sh);
          sm.q_dec[r * 16 + t][d] = __float2bfloat16_rn(qhs * e_pos);
        }
      }
    }
    __syncthreads();  // Barrier 2

    // Warp 0 runs W_kk + T_inv CONCURRENTLY with Warps 1..7 running A_qk[0..G-1]!
    if (warp_id == 0) {
      float wkk_acc[2][4];
      zero_frag_16x16(wkk_acc);
      warp_mma_bf16_16x16<128, false, true>(
          &sm.k_dec_sh[0][0], 136, &sm.k_inv_sh[0][0], 136, wkk_acc, lane);
      store_frag_16x16_f32(wkk_acc, &sm.w_kk[0][0], 20, lane);
      __syncwarp();
#pragma unroll
      for (int idx = lane; idx < 256; idx += 32) {
        const int r = idx >> 4;
        const int c = idx & 15;
        sm.l_mat[r][c] =
            (r > c && r < sub_len) ? (sm.beta[r] * sm.w_kk[r][c]) : 0.0f;
      }
      __syncwarp();
      invert_unit_lower_16x16_warp0(sm.l_mat, sm.t_inv, sm.inv_tmp, lane);
    } else {
      for (int r = warp_id - 1; r < G; r += 7) {
        float aqk_acc[2][4];
        zero_frag_16x16(aqk_acc);
        warp_mma_bf16_16x16<128, false, true>(
            &sm.q_dec_sh[r * 16][0], 136, &sm.k_inv_sh[0][0], 136, aqk_acc,
            lane);
#pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
          const int c0 = nb * 8 + 2 * t0;
          if (t1 >= sub_len || c0 + 0 > t1) aqk_acc[nb][0] = 0.0f;
          if (t1 >= sub_len || c0 + 1 > t1) aqk_acc[nb][1] = 0.0f;
          if (t1 + 8 >= sub_len || c0 + 0 > t1 + 8) aqk_acc[nb][2] = 0.0f;
          if (t1 + 8 >= sub_len || c0 + 1 > t1 + 8) aqk_acc[nb][3] = 0.0f;
        }
        store_frag_16x16_bf16(aqk_acc, &sm.a_qk_bf16[r][0][0], 24, lane);
      }
    }
    __syncthreads();  // Barrier 3

    // Dual-GEMM: KS = K_dec @ S_prev -> U = T_inv @ Y -> O_r = Q_dec_r @ S_prev + A_qk_r @ U!
    {
      float ks_acc[2][4];
      zero_frag_16x16(ks_acc);
      warp_mma_bf16_16x16<128, false, false>(
          &sm.k_dec[0][0], 136, &sm.s_bf16[0][v_warp_base], 136, ks_acc, lane);
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int c0 = v_warp_base + nb * 8 + 2 * t0;
        const float b0 = sm.beta[t1];
        const float b1 = sm.beta[t1 + 8];
        sm.work_f32[t1][c0 + 0] =
            b0 * (__bfloat162float(sm.v_bf16[t1][c0 + 0]) - ks_acc[nb][0]);
        sm.work_f32[t1][c0 + 1] =
            b0 * (__bfloat162float(sm.v_bf16[t1][c0 + 1]) - ks_acc[nb][1]);
        sm.work_f32[t1 + 8][c0 + 0] =
            b1 * (__bfloat162float(sm.v_bf16[t1 + 8][c0 + 0]) - ks_acc[nb][2]);
        sm.work_f32[t1 + 8][c0 + 1] =
            b1 * (__bfloat162float(sm.v_bf16[t1 + 8][c0 + 1]) - ks_acc[nb][3]);
      }
      __syncwarp();

      float u_acc[2][4];
      zero_frag_16x16(u_acc);
      warp_mma_tf32_16x16<16, false, false>(
          &sm.t_inv[0][0], 20, &sm.work_f32[0][v_warp_base], 132, u_acc, lane);
      store_frag_16x16_bf16(u_acc, &sm.u_bf16[0][v_warp_base], 136, lane);
      __syncwarp();

      const int row_in_sub = lane >> 2;
      const int vec_in_warp = lane & 3;
#pragma unroll
      for (int r = 0; r < G; ++r) {
        float o_acc[2][4];
        zero_frag_16x16(o_acc);
        warp_mma_bf16_16x16<128, false, false>(&sm.q_dec[r * 16][0], 136,
                                               &sm.s_bf16[0][v_warp_base], 136,
                                               o_acc, lane);
        warp_mma_bf16_16x16<16, false, false>(&sm.a_qk_bf16[r][0][0], 24,
                                              &sm.u_bf16[0][v_warp_base], 136,
                                              o_acc, lane);
        store_frag_16x16_f32(o_acc, &sm.work_f32[0][v_warp_base], 132, lane);
        __syncwarp();

#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
          const int rt = row_in_sub + pass * 8;
          if (rt < sub_len) {
            float ov[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              ov[i] = sm.work_f32[rt][v_warp_base + vec_in_warp * 4 + i];
            }
            const int64_t out_off =
                (int64_t(sub_start + rt) * H_q + (h_kv * G + r)) * kKDADim +
                v_warp_base + vec_in_warp * 4;
            store_bf16x4(out_THqV + out_off, ov);
          }
        }
        __syncwarp();
      }
    }

#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const float d_r0 = sm.decay_last[kb * 16 + t1];
      const float d_r1 = sm.decay_last[kb * 16 + t1 + 8];
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        s_reg[kb][nb][0] *= d_r0;
        s_reg[kb][nb][1] *= d_r0;
        s_reg[kb][nb][2] *= d_r1;
        s_reg[kb][nb][3] *= d_r1;
      }
      warp_mma_bf16_16x16<16, true, false>(
          &sm.k_rest[0][kb * 16], 136, &sm.u_bf16[0][v_warp_base], 136,
          s_reg[kb], lane);
    }
    __syncthreads();  // Barrier 4
  }
}

// ============================================================================
// 2. Batched-Warp Single-Pass Backward Kernel (0 stack frame, 0 spills!)
// ============================================================================

template <int G>
struct BwdBatchedSmem {
  __nv_bfloat16 state_bf16[128][136];   // 34,816 B
  __nv_bfloat16 k_dec_sh[16][136];      // 4,352 B (holds k_hat before Barrier 2)
  __nv_bfloat16 k_inv_sh[16][136];      // 4,352 B
  __nv_bfloat16 q_dec[G * 16][136];     // 4,352 * G B (reused for k_dec after r)
  __nv_bfloat16 q_dec_sh[G * 16][136];  // 4,352 * G B (reused for k_rest, dy_bf16)
  __nv_bfloat16 do_bf16[G * 16][136];   // 4,352 * G B (reused for -dV)
  __nv_bfloat16 u_bf16[16][136];        // 4,352 B (reused for k_hat, raw_gate)
  __nv_bfloat16 v_res_bf16[16][136];    // 4,352 B
  __nv_bfloat16 a_qk_bf16[G][16][24];   // 768 * G B
  __nv_bfloat16 da_qk_bf16[G][16][24];  // 768 * G B
  float g_cum[16][132];                 // 8,448 B
  float dg_cum[16][132];                // 8,448 B
  float work_f32[16][132];              // 8,448 B
  float decay_last[128];
  float g_ref_arr[128];
  float dt_bias[128];
  float rstd_k[16];
  float rstd_q[G * 16];
  float beta[16];
  float dbeta_part[8][16];
  float dalog_warp[8];
  float w_kk[16][20];
  float l_or_dl[16][20];
  float t_inv[16][20];                  // reused for dw_kk after dY = T_inv^T @ dU
  float inv_tmp[8][8];
};
static_assert(sizeof(BwdBatchedSmem<2>) <= 113664,
              "BwdBatchedSmem<2> fits 2 CTAs/SM (296 CTAs/wave)!");
static_assert(sizeof(BwdBatchedSmem<8>) <= 228000, "BwdBatchedSmem<8> fits SMEM");

template <int G>
__global__ __launch_bounds__(256, (G <= 2 ? 2 : 1)) void kda_wy_gqa_bwd_kernel(
    const __nv_bfloat16* __restrict__ q_THqK,
    const __nv_bfloat16* __restrict__ k_THkvK,
    const __nv_bfloat16* __restrict__ v_THkvV,
    const __nv_bfloat16* __restrict__ raw_gate_THkvK,
    const __nv_bfloat16* __restrict__ raw_beta_THkv,
    const float* __restrict__ A_log_Hkv,
    const float* __restrict__ dt_bias_HkvK,
    const __nv_bfloat16* __restrict__ grad_out_THqV,
    const __nv_bfloat16* __restrict__ S_ckpt,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_offsets,
    __nv_bfloat16* __restrict__ dq_THqK,
    __nv_bfloat16* __restrict__ dk_THkvK,
    __nv_bfloat16* __restrict__ dv_THkvV,
    __nv_bfloat16* __restrict__ draw_gate_THkvK,
    __nv_bfloat16* __restrict__ draw_beta_THkv,
    float* __restrict__ dA_log_Hkv,
    float* __restrict__ ddt_bias_HkvK,
    int H_kv, float scale, float lower_bound) {
  extern __shared__ char smem_raw[];
  auto& sm = *reinterpret_cast<BwdBatchedSmem<G>*>(smem_raw);

  const int h_kv = blockIdx.x;
  const int doc = blockIdx.y;
  const int H_q = H_kv * G;
  const int doc_start = cu_seqlens[doc];
  const int doc_end = cu_seqlens[doc + 1];
  if (doc_start >= doc_end) return;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int t0 = lane & 3;
  const int t1 = lane >> 2;
  const int v_warp_base = warp_id * 16;
  const int d_warp_base = warp_id * 16;

  const float amp = expf(A_log_Hkv[h_kv]);
  if (tid < 128) sm.dt_bias[tid] = dt_bias_HkvK[h_kv * kKDADim + tid];
  __syncthreads();

  float ds_reg[8][2][4];
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) zero_frag_16x16(ds_reg[kb]);

  float ddt_accum = 0.0f;
  float dalog_accum = 0.0f;

  const int num_doc_chunks =
      (doc_end - doc_start + kCkptChunk - 1) / kCkptChunk;
  const int chunk_base = chunk_offsets[doc];

  for (int c_local = num_doc_chunks - 1; c_local >= 0; --c_local) {
    const int c_global = chunk_base + c_local;
    const int sub_start = doc_start + c_local * kSubChunk;
    const int sub_len = min(kSubChunk, doc_end - sub_start);

    const __nv_bfloat16* ckpt_ptr =
        S_ckpt + (int64_t(c_global) * H_kv + h_kv) * (kKDADim * kKDADim);
    for (int r = warp_id; r < 128; r += 8) {
      *reinterpret_cast<uint64_t*>(&sm.state_bf16[r][lane * 4]) =
          *reinterpret_cast<const uint64_t*>(ckpt_ptr + r * kKDADim + lane * 4);
    }

    // Batch load K, V, raw_gate, raw_beta AND all G (Q, dO) heads before Barrier 1!
    for (int idx = warp_id; idx < 16; idx += 8) {
      if (idx < sub_len) {
        const int64_t tok = sub_start + idx;
        const int64_t kv_off = (tok * H_kv + h_kv) * kKDADim;
        float kv[4], vv[4], gv[4];
        load_bf16x4(k_THkvK + kv_off + lane * 4, kv);
        load_bf16x4(v_THkvV + kv_off + lane * 4, vv);
        load_bf16x4(raw_gate_THkvK + kv_off + lane * 4, gv);
        float sq = kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2] + kv[3] * kv[3];
        const float rk = rsqrtf(warp_sum32(sq) + kL2NormEps);
        if (lane == 0) {
          sm.rstd_k[idx] = rk;
          sm.beta[idx] = ptx_sigmoid_approx(
              __bfloat162float(raw_beta_THkv[tok * H_kv + h_kv]));
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int d = lane * 4 + i;
          sm.k_dec_sh[idx][d] = __float2bfloat16_rn(kv[i] * rk);
          sm.v_res_bf16[idx][d] = __float2bfloat16_rn(vv[i]);
          sm.g_cum[idx][d] =
              lower_bound * ptx_sigmoid_approx(amp * (gv[i] + sm.dt_bias[d]));
          sm.dg_cum[idx][d] = 0.0f;
        }
      } else {
        if (lane == 0) {
          sm.rstd_k[idx] = 0.0f;
          sm.beta[idx] = 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int d = lane * 4 + i;
          sm.k_dec_sh[idx][d] = __float2bfloat16_rn(0.0f);
          sm.v_res_bf16[idx][d] = __float2bfloat16_rn(0.0f);
          sm.g_cum[idx][d] = 0.0f;
          sm.dg_cum[idx][d] = 0.0f;
        }
      }
    }

    for (int qr = warp_id; qr < G * 16; qr += 8) {
      const int r = qr >> 4;
      const int idx = qr & 15;
      if (idx < sub_len) {
        const int64_t q_off =
            (int64_t(sub_start + idx) * H_q + (h_kv * G + r)) * kKDADim;
        float qv[4], dov[4];
        load_bf16x4(q_THqK + q_off + lane * 4, qv);
        load_bf16x4(grad_out_THqV + q_off + lane * 4, dov);
        float sq = qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2] + qv[3] * qv[3];
        const float rq = rsqrtf(warp_sum32(sq) + kL2NormEps);
        if (lane == 0) sm.rstd_q[qr] = rq;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          sm.q_dec[qr][lane * 4 + i] =
              __float2bfloat16_rn(qv[i] * (rq * scale));
          sm.do_bf16[qr][lane * 4 + i] = __float2bfloat16_rn(dov[i]);
        }
      } else {
        if (lane == 0) sm.rstd_q[qr] = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          sm.q_dec[qr][lane * 4 + i] = __float2bfloat16_rn(0.0f);
          sm.do_bf16[qr][lane * 4 + i] = __float2bfloat16_rn(0.0f);
        }
      }
    }
    __syncthreads();  // Barrier 1

    if (tid < 128) {
      const int d = tid;
      float acc_g = 0.0f;
#pragma unroll
      for (int t = 0; t < 16; ++t) {
        acc_g += sm.g_cum[t][d];
        sm.g_cum[t][d] = acc_g;
      }
      const float g_ref = sm.g_cum[7][d];
      const float g_last = sm.g_cum[15][d];
      sm.g_ref_arr[d] = g_ref;
      sm.decay_last[d] = ptx_exp(g_last);
      const float e_ref = ptx_exp(g_ref);
#pragma unroll
      for (int t = 0; t < 16; ++t) {
        const float kh = __bfloat162float(sm.k_dec_sh[t][d]);
        const float gc = sm.g_cum[t][d];
        const float e_pos_sh = ptx_exp(gc - g_ref);
        const float e_neg_sh = ptx_exp(g_ref - gc);
        const float e_pos = e_pos_sh * e_ref;
        sm.k_dec_sh[t][d] = __float2bfloat16_rn(kh * e_pos_sh);
        sm.k_inv_sh[t][d] = __float2bfloat16_rn(kh * e_neg_sh);
        sm.u_bf16[t][d] = __float2bfloat16_rn(kh * e_pos);  // temp K_dec before U!
#pragma unroll
        for (int r = 0; r < G; ++r) {
          const float qhs = __bfloat162float(sm.q_dec[r * 16 + t][d]);
          sm.q_dec_sh[r * 16 + t][d] = __float2bfloat16_rn(qhs * e_pos_sh);
          sm.q_dec[r * 16 + t][d] = __float2bfloat16_rn(qhs * e_pos);
        }
      }
    }
    __syncthreads();  // Barrier 2

    // Warp 0 runs W_kk + T_inv CONCURRENTLY with Warps 1..7 running A_qk[0..G-1]!
    if (warp_id == 0) {
      float wkk_acc[2][4];
      zero_frag_16x16(wkk_acc);
      warp_mma_bf16_16x16<128, false, true>(
          &sm.k_dec_sh[0][0], 136, &sm.k_inv_sh[0][0], 136, wkk_acc, lane);
      store_frag_16x16_f32(wkk_acc, &sm.w_kk[0][0], 20, lane);
      __syncwarp();
#pragma unroll
      for (int idx = lane; idx < 256; idx += 32) {
        const int r = idx >> 4;
        const int c = idx & 15;
        sm.l_or_dl[r][c] =
            (r > c && r < sub_len) ? (sm.beta[r] * sm.w_kk[r][c]) : 0.0f;
      }
      __syncwarp();
      invert_unit_lower_16x16_warp0(sm.l_or_dl, sm.t_inv, sm.inv_tmp, lane);
    } else {
      for (int r = warp_id - 1; r < G; r += 7) {
        float aqk_acc[2][4];
        zero_frag_16x16(aqk_acc);
        warp_mma_bf16_16x16<128, false, true>(
            &sm.q_dec_sh[r * 16][0], 136, &sm.k_inv_sh[0][0], 136, aqk_acc,
            lane);
#pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
          const int c0 = nb * 8 + 2 * t0;
          if (t1 >= sub_len || c0 + 0 > t1) aqk_acc[nb][0] = 0.0f;
          if (t1 >= sub_len || c0 + 1 > t1) aqk_acc[nb][1] = 0.0f;
          if (t1 + 8 >= sub_len || c0 + 0 > t1 + 8) aqk_acc[nb][2] = 0.0f;
          if (t1 + 8 >= sub_len || c0 + 1 > t1 + 8) aqk_acc[nb][3] = 0.0f;
        }
        store_frag_16x16_bf16(aqk_acc, &sm.a_qk_bf16[r][0][0], 24, lane);
      }
    }
    __syncthreads();  // Barrier 3

    // Compute U = T_inv @ (beta * (V - K_dec @ S_prev)) (K_dec is in sm.u_bf16!):
    {
      float ks_acc[2][4];
      zero_frag_16x16(ks_acc);
      warp_mma_bf16_16x16<128, false, false>(
          &sm.u_bf16[0][0], 136, &sm.state_bf16[0][v_warp_base], 136, ks_acc,
          lane);
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int c0 = v_warp_base + nb * 8 + 2 * t0;
        const float r00 =
            (t1 < sub_len)
                ? (__bfloat162float(sm.v_res_bf16[t1][c0 + 0]) - ks_acc[nb][0])
                : 0.0f;
        const float r01 =
            (t1 < sub_len)
                ? (__bfloat162float(sm.v_res_bf16[t1][c0 + 1]) - ks_acc[nb][1])
                : 0.0f;
        const float r10 =
            (t1 + 8 < sub_len)
                ? (__bfloat162float(sm.v_res_bf16[t1 + 8][c0 + 0]) -
                   ks_acc[nb][2])
                : 0.0f;
        const float r11 =
            (t1 + 8 < sub_len)
                ? (__bfloat162float(sm.v_res_bf16[t1 + 8][c0 + 1]) -
                   ks_acc[nb][3])
                : 0.0f;
        sm.v_res_bf16[t1][c0 + 0] = __float2bfloat16_rn(r00);
        sm.v_res_bf16[t1][c0 + 1] = __float2bfloat16_rn(r01);
        sm.v_res_bf16[t1 + 8][c0 + 0] = __float2bfloat16_rn(r10);
        sm.v_res_bf16[t1 + 8][c0 + 1] = __float2bfloat16_rn(r11);
        sm.work_f32[t1][c0 + 0] = sm.beta[t1] * r00;
        sm.work_f32[t1][c0 + 1] = sm.beta[t1] * r01;
        sm.work_f32[t1 + 8][c0 + 0] = sm.beta[t1 + 8] * r10;
        sm.work_f32[t1 + 8][c0 + 1] = sm.beta[t1 + 8] * r11;
      }
    }
    __syncthreads();
    {
      float u_acc[2][4];
      zero_frag_16x16(u_acc);
      warp_mma_tf32_16x16<16, false, false>(
          &sm.t_inv[0][0], 20, &sm.work_f32[0][v_warp_base], 132, u_acc, lane);
      store_frag_16x16_bf16(u_acc, &sm.u_bf16[0][v_warp_base], 136, lane);
    }
    __syncthreads();  // Barrier 4

    // Warps 0..G-1 compute ALL dA_qk[0..G-1] = tril(dO_r @ U^T) in parallel!
    if (warp_id < G) {
      float da_acc[2][4];
      zero_frag_16x16(da_acc);
      warp_mma_bf16_16x16<128, false, true>(
          &sm.do_bf16[warp_id * 16][0], 136, &sm.u_bf16[0][0], 136, da_acc,
          lane);
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int c0 = nb * 8 + 2 * t0;
        if (t1 >= sub_len || c0 + 0 > t1) da_acc[nb][0] = 0.0f;
        if (t1 >= sub_len || c0 + 1 > t1) da_acc[nb][1] = 0.0f;
        if (t1 + 8 >= sub_len || c0 + 0 > t1 + 8) da_acc[nb][2] = 0.0f;
        if (t1 + 8 >= sub_len || c0 + 1 > t1 + 8) da_acc[nb][3] = 0.0f;
      }
      store_frag_16x16_bf16(da_acc, &sm.da_qk_bf16[warp_id][0][0], 24, lane);
    }
    __syncthreads();  // Barrier 5

    // Compute dQ[0..G-1] using fast BF16 m16n8k16 MMAs!
    float du_acc[2][4];
    float ginv_acc[2][4];
    zero_frag_16x16(du_acc);
    zero_frag_16x16(ginv_acc);

#pragma unroll
    for (int r = 0; r < G; ++r) {
      warp_mma_bf16_16x16<16, true, false>(&sm.a_qk_bf16[r][0][0], 24,
                                           &sm.do_bf16[r * 16][v_warp_base], 136,
                                           du_acc, lane);
      warp_mma_bf16_16x16<16, true, false>(&sm.da_qk_bf16[r][0][0], 24,
                                           &sm.q_dec_sh[r * 16][d_warp_base],
                                           136, ginv_acc, lane);

      float dq_a[2][4];
      zero_frag_16x16(dq_a);
      warp_mma_bf16_16x16<16, false, false>(
          &sm.da_qk_bf16[r][0][0], 24, &sm.k_inv_sh[0][d_warp_base], 136, dq_a,
          lane);
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int d0 = d_warp_base + nb * 8 + 2 * t0;
        const float gr0 = sm.g_ref_arr[d0 + 0];
        const float gr1 = sm.g_ref_arr[d0 + 1];
        dq_a[nb][0] *= ptx_exp(sm.g_cum[t1][d0 + 0] - gr0);
        dq_a[nb][1] *= ptx_exp(sm.g_cum[t1][d0 + 1] - gr1);
        dq_a[nb][2] *= ptx_exp(sm.g_cum[t1 + 8][d0 + 0] - gr0);
        dq_a[nb][3] *= ptx_exp(sm.g_cum[t1 + 8][d0 + 1] - gr1);
      }
      store_frag_16x16_f32(dq_a, &sm.work_f32[0][d_warp_base], 132, lane);

      float dq_s[2][4];
      zero_frag_16x16(dq_s);
      warp_mma_bf16_16x16<128, false, true>(&sm.do_bf16[r * 16][0], 136,
                                            &sm.state_bf16[d_warp_base][0], 136,
                                            dq_s, lane);
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int d0 = d_warp_base + nb * 8 + 2 * t0;
        const float gc00 = sm.g_cum[t1][d0 + 0];
        const float gc01 = sm.g_cum[t1][d0 + 1];
        const float gc10 = sm.g_cum[t1 + 8][d0 + 0];
        const float gc11 = sm.g_cum[t1 + 8][d0 + 1];

        sm.work_f32[t1][d0 + 0] =
            (t1 < sub_len)
                ? (scale * (ptx_exp(gc00) * dq_s[nb][0] +
                            sm.work_f32[t1][d0 + 0]))
                : 0.0f;
        sm.work_f32[t1][d0 + 1] =
            (t1 < sub_len)
                ? (scale * (ptx_exp(gc01) * dq_s[nb][1] +
                            sm.work_f32[t1][d0 + 1]))
                : 0.0f;
        sm.work_f32[t1 + 8][d0 + 0] =
            (t1 + 8 < sub_len)
                ? (scale * (ptx_exp(gc10) * dq_s[nb][2] +
                            sm.work_f32[t1 + 8][d0 + 0]))
                : 0.0f;
        sm.work_f32[t1 + 8][d0 + 1] =
            (t1 + 8 < sub_len)
                ? (scale * (ptx_exp(gc11) * dq_s[nb][3] +
                            sm.work_f32[t1 + 8][d0 + 1]))
                : 0.0f;
      }
      __syncthreads();

      for (int idx = warp_id; idx < sub_len; idx += 8) {
        const int qr = r * 16 + idx;
        const int64_t q_off =
            (int64_t(sub_start + idx) * H_q + (h_kv * G + r)) * kKDADim +
            lane * 4;
        const float rq = sm.rstd_q[qr];
        float qv[4], qh[4], dqh[4];
        load_bf16x4(q_THqK + q_off, qv);
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int d = lane * 4 + i;
          qh[i] = qv[i] * rq;
          dqh[i] = sm.work_f32[idx][d];
          dot += qh[i] * dqh[i];
          sm.dg_cum[idx][d] += qh[i] * dqh[i];
        }
        dot = warp_sum32(dot);
        float dqv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) dqv[i] = rq * (dqh[i] - qh[i] * dot);
        store_bf16x4(dq_THqK + q_off, dqv);
      }
      __syncthreads();
    }

    // Stage ds_reg -> sm.state_bf16 (fusing s_dot_ds), decay ds_reg, add Q_dec^T @ dO,
    // AND form K_rest in sm.q_dec_sh[0..15] (q_dec_sh is now dead!):
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const int r0 = kb * 16 + t1;
      const int r1 = r0 + 8;
      float p0 = 0.0f;
      float p1 = 0.0f;
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int c0 = v_warp_base + nb * 8 + 2 * t0;
        p0 += __bfloat162float(sm.state_bf16[r0][c0 + 0]) * ds_reg[kb][nb][0] +
              __bfloat162float(sm.state_bf16[r0][c0 + 1]) * ds_reg[kb][nb][1];
        p1 += __bfloat162float(sm.state_bf16[r1][c0 + 0]) * ds_reg[kb][nb][2] +
              __bfloat162float(sm.state_bf16[r1][c0 + 1]) * ds_reg[kb][nb][3];
      }
      p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
      p0 += __shfl_xor_sync(0xffffffffu, p0, 2);
      p1 += __shfl_xor_sync(0xffffffffu, p1, 1);
      p1 += __shfl_xor_sync(0xffffffffu, p1, 2);
      if (t0 == 0) {
        sm.work_f32[warp_id][r0] = p0;
        sm.work_f32[warp_id][r1] = p1;
      }
      store_frag_16x16_bf16(ds_reg[kb], &sm.state_bf16[kb * 16][v_warp_base],
                            136, lane);

      const float d_r0 = sm.decay_last[r0];
      const float d_r1 = sm.decay_last[r1];
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        ds_reg[kb][nb][0] *= d_r0;
        ds_reg[kb][nb][1] *= d_r0;
        ds_reg[kb][nb][2] *= d_r1;
        ds_reg[kb][nb][3] *= d_r1;
      }
#pragma unroll
      for (int r = 0; r < G; ++r) {
        warp_mma_bf16_16x16<16, true, false>(
            &sm.q_dec[r * 16][kb * 16], 136, &sm.do_bf16[r * 16][v_warp_base],
            136, ds_reg[kb], lane);
      }
    }
    for (int t = warp_id; t < 16; t += 8) {
      if (t < sub_len) {
        const int64_t kv_off =
            (int64_t(sub_start + t) * H_kv + h_kv) * kKDADim + lane * 4;
        const float rk = sm.rstd_k[t];
        float kv[4];
        load_bf16x4(k_THkvK + kv_off, kv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int d = lane * 4 + i;
          const float kh = __bfloat162float(__float2bfloat16_rn(kv[i] * rk));
          sm.q_dec_sh[t][d] = __float2bfloat16_rn(
              kh * ptx_exp(sm.g_cum[15][d] - sm.g_cum[t][d]));
        }
      } else {
        *reinterpret_cast<uint64_t*>(&sm.q_dec_sh[t][lane * 4]) = 0ULL;
      }
    }
    __syncthreads();

    if (tid < 128) {
      const float rdot =
          sm.work_f32[0][tid] + sm.work_f32[1][tid] + sm.work_f32[2][tid] +
          sm.work_f32[3][tid] + sm.work_f32[4][tid] + sm.work_f32[5][tid] +
          sm.work_f32[6][tid] + sm.work_f32[7][tid];
      sm.dg_cum[sub_len - 1][tid] += sm.decay_last[tid] * rdot;
    }

    float grest_acc[2][4];
    zero_frag_16x16(grest_acc);
    warp_mma_bf16_16x16<128, false, false>(
        &sm.q_dec_sh[0][0], 136, &sm.state_bf16[0][v_warp_base], 136, du_acc,
        lane);
    warp_mma_bf16_16x16<128, false, true>(
        &sm.u_bf16[0][0], 136, &sm.state_bf16[d_warp_base][0], 136, grest_acc,
        lane);
    __syncthreads();

    float dy_acc[2][4];
    zero_frag_16x16(dy_acc);
    store_frag_16x16_f32(du_acc, &sm.work_f32[0][v_warp_base], 132, lane);
    __syncwarp();
    warp_mma_tf32_16x16<16, true, false>(
        &sm.t_inv[0][0], 20, &sm.work_f32[0][v_warp_base], 132, dy_acc, lane);
    __syncwarp();
    store_frag_16x16_f32(dy_acc, &sm.work_f32[0][v_warp_base], 132, lane);
    // Stage dy_bf16 into q_dec_sh[0..15] AND K_dec into q_dec[0..15] (both dead after Q_dec^T @ dO!):
    store_frag_16x16_bf16(dy_acc, &sm.q_dec_sh[0][v_warp_base], 136, lane);
    for (int t = warp_id; t < 16; t += 8) {
      if (t < sub_len) {
        const int64_t kv_off =
            (int64_t(sub_start + t) * H_kv + h_kv) * kKDADim + lane * 4;
        const float rk = sm.rstd_k[t];
        float kv[4];
        load_bf16x4(k_THkvK + kv_off, kv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int d = lane * 4 + i;
          const float kh = __bfloat162float(__float2bfloat16_rn(kv[i] * rk));
          sm.q_dec[t][d] = __float2bfloat16_rn(kh * ptx_exp(sm.g_cum[t][d]));
        }
      } else {
        *reinterpret_cast<uint64_t*>(&sm.q_dec[t][lane * 4]) = 0ULL;
      }
    }
    for (int r = warp_id; r < 128; r += 8) {
      *reinterpret_cast<uint64_t*>(&sm.state_bf16[r][lane * 4]) =
          *reinterpret_cast<const uint64_t*>(ckpt_ptr + r * kKDADim + lane * 4);
    }
    __syncthreads();

    // Warp 0 computes dL = -tril(dY @ U^T, -1) in 8 BF16 MMAs concurrently with dV store!
    if (warp_id == 0) {
      float dl_acc[2][4];
      zero_frag_16x16(dl_acc);
      warp_mma_bf16_16x16<128, false, true>(&sm.q_dec_sh[0][0], 136,
                                            &sm.u_bf16[0][0], 136, dl_acc, lane);
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int c0 = nb * 8 + 2 * t0;
        dl_acc[nb][0] = (t1 < sub_len && c0 + 0 < t1) ? (-dl_acc[nb][0]) : 0.0f;
        dl_acc[nb][1] = (t1 < sub_len && c0 + 1 < t1) ? (-dl_acc[nb][1]) : 0.0f;
        dl_acc[nb][2] =
            (t1 + 8 < sub_len && c0 + 0 < t1 + 8) ? (-dl_acc[nb][2]) : 0.0f;
        dl_acc[nb][3] =
            (t1 + 8 < sub_len && c0 + 1 < t1 + 8) ? (-dl_acc[nb][3]) : 0.0f;
      }
      store_frag_16x16_f32(dl_acc, &sm.l_or_dl[0][0], 20, lane);
      __syncwarp();
#pragma unroll
      for (int idx = lane; idx < 256; idx += 32) {
        const int r = idx >> 4;
        const int c = idx & 15;
        sm.t_inv[r][c] = sm.beta[r] * sm.l_or_dl[r][c];
      }
    }

    // Store +dV to global memory and stage -dV into do_bf16[0..15]!
    for (int idx = warp_id; idx < sub_len; idx += 8) {
      float db = 0.0f;
      const float b = sm.beta[idx];
      float dvv[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int v = lane * 4 + i;
        const float dyv = sm.work_f32[idx][v];
        db += dyv * __bfloat162float(sm.v_res_bf16[idx][v]);
        dvv[i] = b * dyv;
        sm.do_bf16[idx][v] = __float2bfloat16_rn(-dvv[i]);
      }
      sm.dbeta_part[warp_id][idx] = warp_sum32(db);
      const int64_t dv_off =
          (int64_t(sub_start + idx) * H_kv + h_kv) * kKDADim + lane * 4;
      store_bf16x4(dv_THkvV + dv_off, dvv);
    }
    for (int idx = sub_len + warp_id; idx < 16; idx += 8) {
      *reinterpret_cast<uint64_t*>(&sm.do_bf16[idx][lane * 4]) = 0ULL;
    }
    __syncthreads();

#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      warp_mma_bf16_16x16<16, true, false>(
          &sm.q_dec[0][kb * 16], 136, &sm.do_bf16[0][v_warp_base], 136,
          ds_reg[kb], lane);
    }
    for (int t = warp_id; t < sub_len; t += 8) {
      const int64_t kv_off =
          (int64_t(sub_start + t) * H_kv + h_kv) * kKDADim + lane * 4;
      const float rk = sm.rstd_k[t];
      float kv[4];
      load_bf16x4(k_THkvK + kv_off, kv);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        sm.u_bf16[t][lane * 4 + i] = __float2bfloat16_rn(kv[i] * rk);
      }
    }

    if (warp_id == 0 && lane < sub_len) {
      const int idx = lane;
      float db = sm.dbeta_part[idx & 7][idx];
      for (int s = 0; s < idx; ++s) {
        db += sm.l_or_dl[idx][s] * sm.w_kk[idx][s];
      }
      const float b = sm.beta[idx];
      draw_beta_THkv[(sub_start + idx) * H_kv + h_kv] =
          __float2bfloat16_rn(db * b * (1.0f - b));
    }

    {
      float neg_gdec_s[2][4];
      float gdec_w[2][4];
      zero_frag_16x16(neg_gdec_s);
      zero_frag_16x16(gdec_w);

      warp_mma_bf16_16x16<128, false, true>(&sm.do_bf16[0][0], 136,
                                            &sm.state_bf16[d_warp_base][0], 136,
                                            neg_gdec_s, lane);
#pragma unroll
      for (int ks = 0; ks < 16; ks += 8) {
        const uint32_t a0 = to_tf32_bits(sm.t_inv[t1][ks + t0]);
        const uint32_t a1 = to_tf32_bits(sm.t_inv[t1 + 8][ks + t0]);
        const uint32_t a2 = to_tf32_bits(sm.t_inv[t1][ks + t0 + 4]);
        const uint32_t a3 = to_tf32_bits(sm.t_inv[t1 + 8][ks + t0 + 4]);
        const uint32_t at0 = to_tf32_bits(sm.t_inv[ks + t0][t1]);
        const uint32_t at1 = to_tf32_bits(sm.t_inv[ks + t0][t1 + 8]);
        const uint32_t at2 = to_tf32_bits(sm.t_inv[ks + t0 + 4][t1]);
        const uint32_t at3 = to_tf32_bits(sm.t_inv[ks + t0 + 4][t1 + 8]);
#pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
          const int dcol = d_warp_base + nb * 8 + t1;
          const float ki0 = __bfloat162float(sm.k_inv_sh[ks + t0][dcol]);
          const float ki1 = __bfloat162float(sm.k_inv_sh[ks + t0 + 4][dcol]);
          const float kd0 = __bfloat162float(sm.k_dec_sh[ks + t0][dcol]);
          const float kd1 = __bfloat162float(sm.k_dec_sh[ks + t0 + 4][dcol]);
          mma_m16n8k8_tf32(gdec_w[nb], a0, a1, a2, a3, to_tf32_bits(ki0),
                           to_tf32_bits(ki1));
          mma_m16n8k8_tf32(ginv_acc[nb], at0, at1, at2, at3, to_tf32_bits(kd0),
                           to_tf32_bits(kd1));
        }
      }
      __syncthreads();

#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int d0 = d_warp_base + nb * 8 + 2 * t0;
        const float gr0 = sm.g_ref_arr[d0 + 0];
        const float gr1 = sm.g_ref_arr[d0 + 1];
        const float gl0 = sm.g_cum[15][d0 + 0];
        const float gl1 = sm.g_cum[15][d0 + 1];

        const int rows[2] = {t1, t1 + 8};
        float grest_col0 = 0.0f;
        float grest_col1 = 0.0f;
#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
          const int rt = rows[ri];
          if (rt < sub_len) {
            const float gc0 = sm.g_cum[rt][d0 + 0];
            const float gc1 = sm.g_cum[rt][d0 + 1];

            const float gd0 = ptx_exp(gc0) * neg_gdec_s[nb][ri * 2 + 0] +
                              ptx_exp(gc0 - gr0) * gdec_w[nb][ri * 2 + 0];
            const float gd1 = ptx_exp(gc1) * neg_gdec_s[nb][ri * 2 + 1] +
                              ptx_exp(gc1 - gr1) * gdec_w[nb][ri * 2 + 1];

            const float gi0 = ptx_exp(gr0 - gc0) * ginv_acc[nb][ri * 2 + 0];
            const float gi1 = ptx_exp(gr1 - gc1) * ginv_acc[nb][ri * 2 + 1];

            const float grest0 =
                ptx_exp(gl0 - gc0) * grest_acc[nb][ri * 2 + 0];
            const float grest1 =
                ptx_exp(gl1 - gc1) * grest_acc[nb][ri * 2 + 1];

            sm.work_f32[rt][d0 + 0] = gd0 + gi0 + grest0;
            sm.work_f32[rt][d0 + 1] = gd1 + gi1 + grest1;

            const float kh0 = __bfloat162float(sm.u_bf16[rt][d0 + 0]);
            const float kh1 = __bfloat162float(sm.u_bf16[rt][d0 + 1]);
            sm.dg_cum[rt][d0 + 0] += kh0 * (gd0 - gi0 - grest0);
            sm.dg_cum[rt][d0 + 1] += kh1 * (gd1 - gi1 - grest1);
            grest_col0 += kh0 * grest0;
            grest_col1 += kh1 * grest1;
          } else {
            sm.work_f32[rt][d0 + 0] = 0.0f;
            sm.work_f32[rt][d0 + 1] = 0.0f;
          }
        }
        grest_col0 += __shfl_xor_sync(0xffffffffu, grest_col0, 4);
        grest_col0 += __shfl_xor_sync(0xffffffffu, grest_col0, 8);
        grest_col0 += __shfl_xor_sync(0xffffffffu, grest_col0, 16);
        grest_col1 += __shfl_xor_sync(0xffffffffu, grest_col1, 4);
        grest_col1 += __shfl_xor_sync(0xffffffffu, grest_col1, 8);
        grest_col1 += __shfl_xor_sync(0xffffffffu, grest_col1, 16);
        if (t1 == 0) {
          sm.dg_cum[sub_len - 1][d0 + 0] += grest_col0;
          sm.dg_cum[sub_len - 1][d0 + 1] += grest_col1;
        }
      }
    }
    __syncthreads();

    for (int idx = warp_id; idx < sub_len; idx += 8) {
      const int64_t kv_off =
          (int64_t(sub_start + idx) * H_kv + h_kv) * kKDADim + lane * 4;
      const float rk = sm.rstd_k[idx];
      float kv[4], kh[4], dkh[4];
      load_bf16x4(k_THkvK + kv_off, kv);
      *reinterpret_cast<uint64_t*>(&sm.u_bf16[idx][lane * 4]) =
          *reinterpret_cast<const uint64_t*>(raw_gate_THkvK + kv_off);
      float dot = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int d = lane * 4 + i;
        kh[i] = kv[i] * rk;
        dkh[i] = sm.work_f32[idx][d];
        dot += kh[i] * dkh[i];
      }
      dot = warp_sum32(dot);
      float dkv[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) dkv[i] = rk * (dkh[i] - kh[i] * dot);
      store_bf16x4(dk_THkvK + kv_off, dkv);
    }
    __syncthreads();

    if (tid < 128) {
      const int d = tid;
      const float dtb_d = sm.dt_bias[d];
      float suffix = 0.0f;
      for (int t = sub_len - 1; t >= 0; --t) {
        suffix += sm.dg_cum[t][d];
        const float rg_val = __bfloat162float(sm.u_bf16[t][d]);
        const float z = amp * (rg_val + dtb_d);
        const float sg = ptx_sigmoid_approx(z);
        const float dz = suffix * lower_bound * sg * (1.0f - sg);
        const float drg = amp * dz;
        sm.work_f32[t][d] = drg;
        ddt_accum += drg;
        dalog_accum += dz * z;
      }
    }
    __syncthreads();

    for (int idx = warp_id; idx < sub_len; idx += 8) {
      float drgv[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) drgv[i] = sm.work_f32[idx][lane * 4 + i];
      const int64_t kv_off =
          (int64_t(sub_start + idx) * H_kv + h_kv) * kKDADim + lane * 4;
      store_bf16x4(draw_gate_THkvK + kv_off, drgv);
    }
    __syncthreads();
  }

  if (tid < 128) {
    if (ddt_accum != 0.0f) {
      atomicAdd(&ddt_bias_HkvK[h_kv * kKDADim + tid], ddt_accum);
    }
    const float wsum = warp_sum32(dalog_accum);
    if (lane == 0) sm.dalog_warp[warp_id] = wsum;
  }
  __syncthreads();
  if (tid == 0) {
    const float total_dalog =
        sm.dalog_warp[0] + sm.dalog_warp[1] + sm.dalog_warp[2] + sm.dalog_warp[3];
    if (total_dalog != 0.0f) {
      atomicAdd(&dA_log_Hkv[h_kv], total_dalog);
    }
  }
}

__global__ void zero_inactive_tail_fwd_kernel(
    __nv_bfloat16* __restrict__ out_THqV, const int32_t* __restrict__ cu_seqlens,
    int num_docs, int total_tokens, int row_elems) {
  const int active = cu_seqlens[num_docs];
  if (active >= total_tokens) return;
  const int64_t start = int64_t(active) * row_elems;
  const int64_t end = int64_t(total_tokens) * row_elems;
  for (int64_t i = start + int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < end; i += int64_t(gridDim.x) * blockDim.x) {
    out_THqV[i] = __float2bfloat16_rn(0.0f);
  }
}

__global__ void zero_inactive_tail_bwd_kernel(
    __nv_bfloat16* __restrict__ dq, __nv_bfloat16* __restrict__ dk,
    __nv_bfloat16* __restrict__ dv, __nv_bfloat16* __restrict__ drg,
    __nv_bfloat16* __restrict__ drb, const int32_t* __restrict__ cu_seqlens,
    int num_docs, int total_tokens, int H_q, int H_kv) {
  const int active = cu_seqlens[num_docs];
  if (active >= total_tokens) return;
  for (int tok = active + blockIdx.x; tok < total_tokens; tok += gridDim.x) {
    const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
    for (int i = threadIdx.x; i < H_q * kKDADim; i += blockDim.x) {
      dq[int64_t(tok) * (H_q * kKDADim) + i] = z;
    }
    for (int i = threadIdx.x; i < H_kv * kKDADim; i += blockDim.x) {
      const int64_t off = int64_t(tok) * (H_kv * kKDADim) + i;
      dk[off] = z;
      dv[off] = z;
      drg[off] = z;
    }
    for (int i = threadIdx.x; i < H_kv; i += blockDim.x) {
      drb[int64_t(tok) * H_kv + i] = z;
    }
  }
}

template <int G>
void launch_wy_fwd(const __nv_bfloat16* q, const __nv_bfloat16* k,
                   const __nv_bfloat16* v, const __nv_bfloat16* rg,
                   const __nv_bfloat16* rb, const float* a_log,
                   const float* dtb, const int32_t* cu, const int32_t* coff,
                   __nv_bfloat16* out, __nv_bfloat16* sckpt, int num_docs,
                   int H_kv, float scale, float lb, cudaStream_t stream) {
  constexpr size_t smem_bytes = sizeof(FwdBatchedSmem<G>);
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(kda_wy_gqa_fwd_kernel<G>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(smem_bytes));
    configured = true;
  }
  dim3 grid(H_kv, num_docs);
  kda_wy_gqa_fwd_kernel<G><<<grid, 256, smem_bytes, stream>>>(
      q, k, v, rg, rb, a_log, dtb, cu, coff, out, sckpt, H_kv, scale, lb);
}

template <int G>
void launch_wy_bwd(const __nv_bfloat16* q, const __nv_bfloat16* k,
                   const __nv_bfloat16* v, const __nv_bfloat16* rg,
                   const __nv_bfloat16* rb, const float* a_log,
                   const float* dtb, const __nv_bfloat16* grad_out,
                   const __nv_bfloat16* sckpt, const int32_t* cu,
                   const int32_t* coff, __nv_bfloat16* dq, __nv_bfloat16* dk,
                   __nv_bfloat16* dv, __nv_bfloat16* drg, __nv_bfloat16* drb,
                   float* da_log, float* ddtb, int num_docs, int H_kv,
                   float scale, float lb, cudaStream_t stream) {
  constexpr size_t smem_bytes = sizeof(BwdBatchedSmem<G>);
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(kda_wy_gqa_bwd_kernel<G>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(smem_bytes));
    configured = true;
  }
  dim3 grid(H_kv, num_docs);
  kda_wy_gqa_bwd_kernel<G><<<grid, 256, smem_bytes, stream>>>(
      q, k, v, rg, rb, a_log, dtb, grad_out, sckpt, cu, coff, dq, dk, dv, drg,
      drb, da_log, ddtb, H_kv, scale, lb);
}

void kda_wy_gqa_fwd(tvm::ffi::TensorView out_THqV, tvm::ffi::TensorView S_ckpt,
                    tvm::ffi::TensorView q_THqK, tvm::ffi::TensorView k_THkvK,
                    tvm::ffi::TensorView v_THkvV,
                    tvm::ffi::TensorView raw_gate_THkvK,
                    tvm::ffi::TensorView raw_beta_THkv,
                    tvm::ffi::TensorView A_log_Hkv,
                    tvm::ffi::TensorView dt_bias_HkvK,
                    tvm::ffi::TensorView cu_seqlens,
                    tvm::ffi::TensorView chunk_offsets, double scale,
                    double lower_bound) {
  for (auto t : {out_THqV, S_ckpt, q_THqK, k_THkvK, v_THkvV, raw_gate_THkvK,
                 raw_beta_THkv}) {
    require_bf16(t, "bf16_arg");
    require_contiguous(t, "contig_arg");
  }
  for (auto t : {A_log_Hkv, dt_bias_HkvK}) {
    require_f32(t, "f32_arg");
    require_contiguous(t, "contig_arg");
  }
  require_i32(cu_seqlens, "cu_seqlens");
  require_i32(chunk_offsets, "chunk_offsets");
  require_contiguous(cu_seqlens, "cu_seqlens");
  require_contiguous(chunk_offsets, "chunk_offsets");

  const int T = static_cast<int>(q_THqK.size(0));
  const int H_q = static_cast<int>(q_THqK.size(1));
  const int H_kv = static_cast<int>(k_THkvK.size(1));
  const int num_docs = static_cast<int>(cu_seqlens.size(0)) - 1;
  require(T > 0 && H_kv > 0 && H_q % H_kv == 0 &&
              q_THqK.size(2) == kKDADim && k_THkvK.size(2) == kKDADim &&
              v_THkvV.size(2) == kKDADim && num_docs >= 1,
          "kda_wy_gqa_fwd: invalid shapes");
  const int G = H_q / H_kv;
  cudaStream_t stream = stream_of(q_THqK);

  const auto* q_p = static_cast<const __nv_bfloat16*>(q_THqK.data_ptr());
  const auto* k_p = static_cast<const __nv_bfloat16*>(k_THkvK.data_ptr());
  const auto* v_p = static_cast<const __nv_bfloat16*>(v_THkvV.data_ptr());
  const auto* rg_p =
      static_cast<const __nv_bfloat16*>(raw_gate_THkvK.data_ptr());
  const auto* rb_p =
      static_cast<const __nv_bfloat16*>(raw_beta_THkv.data_ptr());
  const auto* al_p = static_cast<const float*>(A_log_Hkv.data_ptr());
  const auto* dt_p = static_cast<const float*>(dt_bias_HkvK.data_ptr());
  const auto* cu_p = static_cast<const int32_t*>(cu_seqlens.data_ptr());
  const auto* co_p = static_cast<const int32_t*>(chunk_offsets.data_ptr());
  auto* out_p = static_cast<__nv_bfloat16*>(out_THqV.data_ptr());
  auto* sc_p = static_cast<__nv_bfloat16*>(S_ckpt.data_ptr());
  const float sc = static_cast<float>(scale);
  const float lb = static_cast<float>(lower_bound);

  if (G == 1) {
    launch_wy_fwd<1>(q_p, k_p, v_p, rg_p, rb_p, al_p, dt_p, cu_p, co_p, out_p,
                     sc_p, num_docs, H_kv, sc, lb, stream);
  } else if (G == 2) {
    launch_wy_fwd<2>(q_p, k_p, v_p, rg_p, rb_p, al_p, dt_p, cu_p, co_p, out_p,
                     sc_p, num_docs, H_kv, sc, lb, stream);
  } else if (G == 4) {
    launch_wy_fwd<4>(q_p, k_p, v_p, rg_p, rb_p, al_p, dt_p, cu_p, co_p, out_p,
                     sc_p, num_docs, H_kv, sc, lb, stream);
  } else if (G == 8) {
    launch_wy_fwd<8>(q_p, k_p, v_p, rg_p, rb_p, al_p, dt_p, cu_p, co_p, out_p,
                     sc_p, num_docs, H_kv, sc, lb, stream);
  } else {
    throw std::runtime_error(
        "kda_wy_gqa_fwd: G = num_heads / num_kv_heads must be 1, 2, 4, or 8");
  }
  zero_inactive_tail_fwd_kernel<<<64, 256, 0, stream>>>(
      out_p, cu_p, num_docs, T, H_q * kKDADim);
  check_launch("kda_wy_gqa_fwd");
}

void kda_wy_gqa_bwd(
    tvm::ffi::TensorView dq_THqK, tvm::ffi::TensorView dk_THkvK,
    tvm::ffi::TensorView dv_THkvV, tvm::ffi::TensorView draw_gate_THkvK,
    tvm::ffi::TensorView draw_beta_THkv, tvm::ffi::TensorView dA_log_Hkv,
    tvm::ffi::TensorView ddt_bias_HkvK, tvm::ffi::TensorView q_THqK,
    tvm::ffi::TensorView k_THkvK, tvm::ffi::TensorView v_THkvV,
    tvm::ffi::TensorView raw_gate_THkvK, tvm::ffi::TensorView raw_beta_THkv,
    tvm::ffi::TensorView A_log_Hkv, tvm::ffi::TensorView dt_bias_HkvK,
    tvm::ffi::TensorView grad_out_THqV, tvm::ffi::TensorView S_ckpt,
    tvm::ffi::TensorView cu_seqlens, tvm::ffi::TensorView chunk_offsets,
    double scale, double lower_bound) {
  for (auto t : {dq_THqK, dk_THkvK, dv_THkvV, draw_gate_THkvK, draw_beta_THkv,
                 q_THqK, k_THkvK, v_THkvV, raw_gate_THkvK, raw_beta_THkv,
                 grad_out_THqV, S_ckpt}) {
    require_bf16(t, "bf16_arg");
    require_contiguous(t, "contig_arg");
  }
  for (auto t : {dA_log_Hkv, ddt_bias_HkvK, A_log_Hkv, dt_bias_HkvK}) {
    require_f32(t, "f32_arg");
    require_contiguous(t, "contig_arg");
  }
  require_i32(cu_seqlens, "cu_seqlens");
  require_i32(chunk_offsets, "chunk_offsets");

  const int T = static_cast<int>(q_THqK.size(0));
  const int H_q = static_cast<int>(q_THqK.size(1));
  const int H_kv = static_cast<int>(k_THkvK.size(1));
  const int num_docs = static_cast<int>(cu_seqlens.size(0)) - 1;
  const int G = H_q / H_kv;
  cudaStream_t stream = stream_of(q_THqK);

  cudaMemsetAsync(dA_log_Hkv.data_ptr(), 0, H_kv * sizeof(float), stream);
  cudaMemsetAsync(ddt_bias_HkvK.data_ptr(), 0,
                  int64_t(H_kv) * kKDADim * sizeof(float), stream);

  const auto* q_p = static_cast<const __nv_bfloat16*>(q_THqK.data_ptr());
  const auto* k_p = static_cast<const __nv_bfloat16*>(k_THkvK.data_ptr());
  const auto* v_p = static_cast<const __nv_bfloat16*>(v_THkvV.data_ptr());
  const auto* rg_p =
      static_cast<const __nv_bfloat16*>(raw_gate_THkvK.data_ptr());
  const auto* rb_p =
      static_cast<const __nv_bfloat16*>(raw_beta_THkv.data_ptr());
  const auto* al_p = static_cast<const float*>(A_log_Hkv.data_ptr());
  const auto* dt_p = static_cast<const float*>(dt_bias_HkvK.data_ptr());
  const auto* do_p =
      static_cast<const __nv_bfloat16*>(grad_out_THqV.data_ptr());
  const auto* sc_p = static_cast<const __nv_bfloat16*>(S_ckpt.data_ptr());
  const auto* cu_p = static_cast<const int32_t*>(cu_seqlens.data_ptr());
  const auto* co_p = static_cast<const int32_t*>(chunk_offsets.data_ptr());
  auto* dq_p = static_cast<__nv_bfloat16*>(dq_THqK.data_ptr());
  auto* dk_p = static_cast<__nv_bfloat16*>(dk_THkvK.data_ptr());
  auto* dv_p = static_cast<__nv_bfloat16*>(dv_THkvV.data_ptr());
  auto* drg_p = static_cast<__nv_bfloat16*>(draw_gate_THkvK.data_ptr());
  auto* drb_p = static_cast<__nv_bfloat16*>(draw_beta_THkv.data_ptr());
  auto* dal_p = static_cast<float*>(dA_log_Hkv.data_ptr());
  auto* ddt_p = static_cast<float*>(ddt_bias_HkvK.data_ptr());
  const float sc = static_cast<float>(scale);
  const float lb = static_cast<float>(lower_bound);

  if (G == 1) {
    launch_wy_bwd<1>(q_p, k_p, v_p, rg_p, rb_p, al_p, dt_p, do_p, sc_p, cu_p,
                     co_p, dq_p, dk_p, dv_p, drg_p, drb_p, dal_p, ddt_p,
                     num_docs, H_kv, sc, lb, stream);
  } else if (G == 2) {
    launch_wy_bwd<2>(q_p, k_p, v_p, rg_p, rb_p, al_p, dt_p, do_p, sc_p, cu_p,
                     co_p, dq_p, dk_p, dv_p, drg_p, drb_p, dal_p, ddt_p,
                     num_docs, H_kv, sc, lb, stream);
  } else if (G == 4) {
    launch_wy_bwd<4>(q_p, k_p, v_p, rg_p, rb_p, al_p, dt_p, do_p, sc_p, cu_p,
                     co_p, dq_p, dk_p, dv_p, drg_p, drb_p, dal_p, ddt_p,
                     num_docs, H_kv, sc, lb, stream);
  } else if (G == 8) {
    launch_wy_bwd<8>(q_p, k_p, v_p, rg_p, rb_p, al_p, dt_p, do_p, sc_p, cu_p,
                     co_p, dq_p, dk_p, dv_p, drg_p, drb_p, dal_p, ddt_p,
                     num_docs, H_kv, sc, lb, stream);
  } else {
    throw std::runtime_error(
        "kda_wy_gqa_bwd: G = num_heads / num_kv_heads must be 1, 2, 4, or 8");
  }
  zero_inactive_tail_bwd_kernel<<<64, 256, 0, stream>>>(
      dq_p, dk_p, dv_p, drg_p, drb_p, cu_p, num_docs, T, H_q, H_kv);
  check_launch("kda_wy_gqa_bwd");
}

}  // namespace kda_moe_csrc

TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_wy_gqa_fwd, kda_moe_csrc::kda_wy_gqa_fwd);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_wy_gqa_bwd, kda_moe_csrc::kda_wy_gqa_bwd);
