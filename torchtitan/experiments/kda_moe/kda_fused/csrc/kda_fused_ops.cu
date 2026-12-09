// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// Isolated vectorized CUDA prologue/epilogue kernels for kda_fused.
// Targets 75%+ HBM roofline with zero local-memory spills, unexpanded GQA
// gates g_eff_c [T, G, 128], direct packed-QKV / unpacked-QKV support, and
// direct w_t consumption from bprop (skip_dgate_rev_cumsum=True).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace kda_fused_csrc {
namespace {

constexpr float kL2Eps = 1e-6f;
constexpr int kChunk = 16;

inline cudaStream_t stream_of(const tvm::ffi::TensorView& t) {
  return reinterpret_cast<cudaStream_t>(
      TVMFFIEnvGetStream(t.device().device_type, t.device().device_id));
}

inline void check_launch(const char* name) {
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    TVM_FFI_THROW(RuntimeError) << name << " launch failed: " << cudaGetErrorString(err);
  }
}

__device__ __forceinline__ float ptx_tanh_approx(float x) {
  float r;
  asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float ptx_sigmoid_approx(float x) {
  return 0.5f + 0.5f * ptx_tanh_approx(0.5f * x);
}

__device__ __forceinline__ float fast_softplus(float x) {
  return (x > 20.0f) ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float half_warp_sum_f32(float v) {
#pragma unroll
  for (int mask = 8; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
  }
  return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
  }
  return v;
}

__device__ __forceinline__ void atomic_max_f32(float* addr, float val) {
  int* addr_i = reinterpret_cast<int*>(addr);
  int old = *addr_i;
  int assumed;
  do {
    assumed = old;
    if (!(val > __int_as_float(assumed))) break;
    old = atomicCAS(addr_i, assumed, __float_as_int(val));
  } while (assumed != old);
}

__device__ __forceinline__ void load_bf16x4(const __nv_bfloat16* ptr, float (&out)[4]) {
  const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
  const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
  const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
  const float2 f0 = __bfloat1622float2(b0);
  const float2 f1 = __bfloat1622float2(b1);
  out[0] = f0.x;
  out[1] = f0.y;
  out[2] = f1.x;
  out[3] = f1.y;
}

__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* ptr, const float (&in)[4]) {
  const __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(in[0], in[1]));
  const __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(in[2], in[3]));
  uint2 raw;
  raw.x = *reinterpret_cast<const uint32_t*>(&b0);
  raw.y = *reinterpret_cast<const uint32_t*>(&b1);
  *reinterpret_cast<uint2*>(ptr) = raw;
}

__device__ __forceinline__ void load_bf16x8(const __nv_bfloat16* ptr, float (&out)[8]) {
  const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
  const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&words[i]);
    const float2 f = __bfloat1622float2(b);
    out[2 * i] = f.x;
    out[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ void store_bf16x8(__nv_bfloat16* ptr, const float (&in)[8]) {
  uint32_t words[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __nv_bfloat162 b = __float22bfloat162_rn(make_float2(in[2 * i], in[2 * i + 1]));
    words[i] = *reinterpret_cast<const uint32_t*>(&b);
  }
  *reinterpret_cast<uint4*>(ptr) = make_uint4(words[0], words[1], words[2], words[3]);
}

__device__ __forceinline__ int find_doc_id(
    const int32_t* __restrict__ chunk_offsets, int num_docs, int32_t c_global) {
  int lo = 0;
  int hi = num_docs - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (chunk_offsets[mid] <= c_global) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

__global__ __launch_bounds__(1) void build_chunk_offsets_kernel(
    const int32_t* __restrict__ cu_seqlens,
    int32_t* __restrict__ chunk_offsets,
    int num_docs) {
  int32_t acc = 0;
  chunk_offsets[0] = 0;
  for (int d = 0; d < num_docs; ++d) {
    const int32_t len = cu_seqlens[d + 1] - cu_seqlens[d];
    acc += (len > 0) ? ((len + kChunk - 1) >> 4) : 0;
    chunk_offsets[d + 1] = acc;
  }
}

// Single-launch Q L2-norm + K L2-norm + optional packed V copy (no v_h/b_h/g_h!).
// 16 threads (half-warp) per 128-dim head, 128-bit bf16x8 coalesced loads/stores.
__global__ __launch_bounds__(256) void qkv_l2norm_fwd_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_ptr,
    const __nv_bfloat16* __restrict__ v_ptr,
    __nv_bfloat16* __restrict__ q_hat_THK,
    float* __restrict__ q_inv_TH,
    __nv_bfloat16* __restrict__ k_hat_TGK,
    float* __restrict__ k_inv_TG,
    __nv_bfloat16* __restrict__ v_c_out_TGV,
    int64_t T,
    int H,
    int G,
    int64_t q_tok_stride,
    int64_t k_tok_stride,
    int64_t v_tok_stride) {
  const int hw = threadIdx.x >> 4;
  const int lane16 = threadIdx.x & 15;
  const int64_t q_rows = T * H;
  const int64_t kv_rows = T * G;
  const int64_t total_rows = q_rows + kv_rows;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 16;
  const bool q_packed = (q_tok_stride == static_cast<int64_t>(H) * 128);
  const bool k_packed = (k_tok_stride == static_cast<int64_t>(G) * 128);
  const bool copy_v = (v_c_out_TGV != nullptr && v_ptr != nullptr);

  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 16 + hw;
       idx < total_rows;
       idx += stride) {
    if (idx < q_rows) {
      const int64_t out_off = idx * 128 + lane16 * 8;
      int64_t in_off = out_off;
      if (!q_packed) {
        const int64_t tok = idx / H;
        const int h = static_cast<int>(idx - tok * H);
        in_off = tok * q_tok_stride + static_cast<int64_t>(h) * 128 + lane16 * 8;
      }
      float v[8];
      load_bf16x8(q_ptr + in_off, v);
      float sq = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) sq += v[i] * v[i];
      const float inv = rsqrtf(half_warp_sum_f32(sq) + kL2Eps);
      if (lane16 == 0) q_inv_TH[idx] = inv;
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] *= inv;
      store_bf16x8(q_hat_THK + out_off, v);
    } else {
      const int64_t k_row = idx - q_rows;
      const int64_t out_off = k_row * 128 + lane16 * 8;
      int64_t k_in_off = out_off;
      int64_t tok = 0;
      int g = 0;
      if (!k_packed || copy_v) {
        tok = k_row / G;
        g = static_cast<int>(k_row - tok * G);
      }
      if (!k_packed) {
        k_in_off = tok * k_tok_stride + static_cast<int64_t>(g) * 128 + lane16 * 8;
      }
      float kv[8];
      load_bf16x8(k_ptr + k_in_off, kv);
      float sq = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) sq += kv[i] * kv[i];
      const float inv = rsqrtf(half_warp_sum_f32(sq) + kL2Eps);
      if (lane16 == 0) k_inv_TG[k_row] = inv;
#pragma unroll
      for (int i = 0; i < 8; ++i) kv[i] *= inv;
      store_bf16x8(k_hat_TGK + out_off, kv);

      if (copy_v) {
        const int64_t v_in_off = tok * v_tok_stride + static_cast<int64_t>(g) * 128 + lane16 * 8;
        *reinterpret_cast<uint4*>(v_c_out_TGV + out_off) =
            *reinterpret_cast<const uint4*>(v_ptr + v_in_off);
      }
    }
  }
}

// Unexpanded safe_gate forward (writes [T, G, 128] FP32 = half of old g_h) + optional monitor.
__global__ __launch_bounds__(256) void unexpanded_safe_gate_fwd_kernel(
    const __nv_bfloat16* __restrict__ raw_gate_TGK,
    const float* __restrict__ A_log_G,
    const float* __restrict__ dt_bias_GK,
    const int32_t* __restrict__ cu_seqlens,
    float* __restrict__ g_eff_c_TGK,
    float* __restrict__ monitor_smax_GK,
    int64_t* __restrict__ monitor_sat_count,
    int64_t T,
    int G,
    int num_docs,
    float lower_bound,
    float sat_thresh) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const bool pack_g = (gridDim.y == 1);
  const int g = pack_g ? (warp_id % G) : static_cast<int>(blockIdx.y);
  const int toks_per_cta = pack_g ? (8 / G) : 8;
  const int t_local = pack_g ? (warp_id / G) : warp_id;
  const int d0 = lane * 4;
  const int64_t active_end = static_cast<int64_t>(cu_seqlens[num_docs]);
  const int64_t active_lim = (active_end < T) ? active_end : T;
  const bool do_mon = (monitor_smax_GK != nullptr);

  const float amp = expf(A_log_G[g]);
  const float4 dt4 = *reinterpret_cast<const float4*>(dt_bias_GK + g * 128 + d0);

  float reg_smax[4] = {
      -std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
  };
  int64_t reg_sat = 0;

  const int64_t stride = static_cast<int64_t>(gridDim.x) * toks_per_cta;
  for (int64_t t = static_cast<int64_t>(blockIdx.x) * toks_per_cta + t_local;
       t < active_lim;
       t += stride) {
    const int64_t kv_off = (t * G + g) * 128 + d0;
    float rg[4];
    load_bf16x4(raw_gate_TGK + kv_off, rg);
    const float s0 = amp * (rg[0] + dt4.x);
    const float s1 = amp * (rg[1] + dt4.y);
    const float s2 = amp * (rg[2] + dt4.z);
    const float s3 = amp * (rg[3] + dt4.w);
    *reinterpret_cast<float4*>(g_eff_c_TGK + kv_off) = make_float4(
        lower_bound * ptx_sigmoid_approx(s0),
        lower_bound * ptx_sigmoid_approx(s1),
        lower_bound * ptx_sigmoid_approx(s2),
        lower_bound * ptx_sigmoid_approx(s3));
    if (do_mon) {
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

  if (do_mon) {
    __shared__ float sm_smax[8][128];
    __shared__ int64_t sm_sat[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) sm_smax[warp_id][d0 + i] = reg_smax[i];
    int64_t w_sat = reg_sat;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      w_sat += __shfl_xor_sync(0xFFFFFFFFu, w_sat, mask);
    }
    if (lane == 0) sm_sat[warp_id] = w_sat;
    __syncthreads();

    if (pack_g) {
      if (warp_id < G) {
        const int g_out = warp_id;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int d = d0 + i;
          float mx = sm_smax[g_out][d];
          for (int tl = 1; tl < toks_per_cta; ++tl) {
            mx = fmaxf(mx, sm_smax[tl * G + g_out][d]);
          }
          atomic_max_f32(monitor_smax_GK + g_out * 128 + d, mx);
        }
      }
    } else if (warp_id == 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int d = d0 + i;
        float mx = sm_smax[0][d];
#pragma unroll
        for (int w = 1; w < 8; ++w) mx = fmaxf(mx, sm_smax[w][d]);
        atomic_max_f32(monitor_smax_GK + g * 128 + d, mx);
      }
    }
    if (threadIdx.x == 0 && monitor_sat_count != nullptr) {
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

// Vectorized unexpanded causal_chunk_budget forward: 8 warps/CTA, 1 warp = 1 chunk
// (32 lanes x 4 channels = 128), 64-bit bf16x4 loads, 128-bit float4 stores to [T, G, 128].
__global__ __launch_bounds__(256) void unexpanded_chunk_budget_fwd_kernel(
    const __nv_bfloat16* __restrict__ raw_gate_TGK,
    const float* __restrict__ A_log_G,
    const float* __restrict__ dt_bias_GK,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_offsets,
    float* __restrict__ g_eff_c_TGK,
    float* __restrict__ monitor_smax_GK,
    int64_t* __restrict__ monitor_sat_count,
    int G,
    int num_docs,
    float budget,
    float sat_thresh) {
  const int g = blockIdx.y;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int d0 = lane * 4;
  const int32_t total_chunks = chunk_offsets[num_docs];
  const float amp = expf(A_log_G[g]);
  const float4 dt4 = *reinterpret_cast<const float4*>(dt_bias_GK + g * 128 + d0);
  const float dt[4] = {dt4.x, dt4.y, dt4.z, dt4.w};
  const float inv_budget = 1.0f / budget;
  const bool do_mon = (monitor_smax_GK != nullptr);

  float reg_smax[4] = {
      -std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
  };
  int64_t reg_sat = 0;

  const int32_t c_stride = static_cast<int32_t>(gridDim.x) * 8;
  for (int32_t c_global = static_cast<int32_t>(blockIdx.x) * 8 + warp_id;
       c_global < total_chunks;
       c_global += c_stride) {
    const int doc = find_doc_id(chunk_offsets, num_docs, c_global);
    const int32_t c_local = c_global - chunk_offsets[doc];
    const int32_t sub_start = cu_seqlens[doc] + (c_local << 4);
    const int32_t doc_end = cu_seqlens[doc + 1];
    const int32_t sub_len = min(kChunk, doc_end - sub_start);

    float u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float g_prev[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (sub_len == kChunk) {
#pragma unroll
      for (int r = 0; r < kChunk; ++r) {
        const int64_t kv_off = (static_cast<int64_t>(sub_start + r) * G + g) * 128 + d0;
        float rg[4];
        load_bf16x4(raw_gate_TGK + kv_off, rg);
        float g_eff[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          u[i] += amp * fast_softplus(rg[i] + dt[i]);
          const float g_cur = -budget * ptx_tanh_approx(u[i] * inv_budget);
          g_eff[i] = g_cur - g_prev[i];
          g_prev[i] = g_cur;
        }
        *reinterpret_cast<float4*>(g_eff_c_TGK + kv_off) =
            make_float4(g_eff[0], g_eff[1], g_eff[2], g_eff[3]);
      }
    } else {
      for (int r = 0; r < sub_len; ++r) {
        const int64_t kv_off = (static_cast<int64_t>(sub_start + r) * G + g) * 128 + d0;
        float rg[4];
        load_bf16x4(raw_gate_TGK + kv_off, rg);
        float g_eff[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          u[i] += amp * fast_softplus(rg[i] + dt[i]);
          const float g_cur = -budget * ptx_tanh_approx(u[i] * inv_budget);
          g_eff[i] = g_cur - g_prev[i];
          g_prev[i] = g_cur;
        }
        *reinterpret_cast<float4*>(g_eff_c_TGK + kv_off) =
            make_float4(g_eff[0], g_eff[1], g_eff[2], g_eff[3]);
      }
    }

    if (do_mon) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        reg_smax[i] = fmaxf(reg_smax[i], u[i]);
        reg_sat += static_cast<int64_t>(u[i] > sat_thresh);
      }
    }
  }

  if (do_mon) {
    __shared__ float sm_smax[8][128];
    __shared__ int64_t sm_sat[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) sm_smax[warp_id][d0 + i] = reg_smax[i];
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
        const int d = d0 + i;
        float mx = sm_smax[0][d];
#pragma unroll
        for (int w = 1; w < 8; ++w) mx = fmaxf(mx, sm_smax[w][d]);
        atomic_max_f32(monitor_smax_GK + g * 128 + d, mx);
      }
    }
    if (threadIdx.x == 0 && monitor_sat_count != nullptr) {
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

__global__ __launch_bounds__(256) void zero_tail_bf16_kernel(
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

__global__ __launch_bounds__(256) void l2norm_bwd_tail_kernel(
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

// Fused GQA KV backward post (templated on kSafeGate so chunk_budget avoids
// smem/reg overhead):
//   1. GQA-sum dk_hat_h [T, H_q, 128] + K L2-norm bwd -> dk (packed or unpacked)
//   2. GQA-sum dv_h [T, H_q, 128] -> dv (packed or unpacked)  [replaces Triton group_sum!]
//   3. GQA-sum drb_h [T, H_q] -> drb (beta*(1-beta) already fused in bprop!)
//   4. If kSafeGate: GQA-sum dg_h [T, H_q, 128] -> drg, dA_log, ddt_bias
//   5. Tail zeroing of dk, dv, drb, drg for t >= active_end (replaces zero_tail launches!)
template <bool kSafeGate>
__global__ __launch_bounds__(256) void gqa_kv_bwd_post_kernel(
    const __nv_bfloat16* __restrict__ k_hat_TGK,
    const float* __restrict__ k_inv_TG,
    const __nv_bfloat16* __restrict__ dk_hat_h_THK,
    const __nv_bfloat16* __restrict__ dv_h_THV,
    const __nv_bfloat16* __restrict__ drb_h_TH,
    const __nv_bfloat16* __restrict__ raw_gate_TGK,
    const float* __restrict__ A_log_G,
    const float* __restrict__ dt_bias_GK,
    const float* __restrict__ dg_h_THK,
    const int32_t* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ dk_out,
    __nv_bfloat16* __restrict__ dv_out,
    __nv_bfloat16* __restrict__ drg_TGK,
    __nv_bfloat16* __restrict__ drb_TG,
    float* __restrict__ dA_log_G,
    float* __restrict__ ddt_bias_GK,
    int64_t T,
    int G,
    int group_size,
    int64_t dk_tok_stride,
    int64_t dv_tok_stride,
    int num_docs,
    float lower_bound) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const bool pack_g = (gridDim.y == 1);
  const int g = pack_g ? (warp_id % G) : static_cast<int>(blockIdx.y);
  const int toks_per_cta = pack_g ? (8 / G) : 8;
  const int t_local = pack_g ? (warp_id / G) : warp_id;
  const int H = G * group_size;
  const int d0 = lane * 4;
  const int64_t active_end = static_cast<int64_t>(cu_seqlens[num_docs]);
  const int64_t active_lim = (active_end < T) ? active_end : T;

  float amp = 0.0f;
  float dt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float ddt_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float dalog_acc = 0.0f;
  if constexpr (kSafeGate) {
    amp = expf(A_log_G[g]);
    const float4 dt4 = *reinterpret_cast<const float4*>(dt_bias_GK + g * 128 + d0);
    dt[0] = dt4.x;
    dt[1] = dt4.y;
    dt[2] = dt4.z;
    dt[3] = dt4.w;
  }

  const int64_t stride = static_cast<int64_t>(gridDim.x) * toks_per_cta;
  int64_t t = static_cast<int64_t>(blockIdx.x) * toks_per_cta + t_local;

  for (; t < active_lim; t += stride) {
    const int64_t kv_row = t * G + g;
    const int64_t kv_off = kv_row * 128 + d0;
    const int64_t dk_off = t * dk_tok_stride + static_cast<int64_t>(g) * 128 + d0;
    const int64_t dv_off = t * dv_tok_stride + static_cast<int64_t>(g) * 128 + d0;
    const int64_t h_base = t * H + g * group_size;

    // 1. GQA-sum dk_hat_h + dv_h + K L2-norm backward
    float dkh[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int r = 0; r < group_size; ++r) {
      const int64_t h_off = (h_base + r) * 128 + d0;
      float tk[4], tv[4];
      load_bf16x4(dk_hat_h_THK + h_off, tk);
      load_bf16x4(dv_h_THV + h_off, tv);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        dkh[i] += tk[i];
        dv[i] += tv[i];
      }
    }
    store_bf16x4(dv_out + dv_off, dv);

    float kh[4];
    load_bf16x4(k_hat_TGK + kv_off, kh);
    const float dot =
        warp_sum_f32(kh[0] * dkh[0] + kh[1] * dkh[1] + kh[2] * dkh[2] + kh[3] * dkh[3]);
    const float inv = k_inv_TG[kv_row];
    float dk[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) dk[i] = (dkh[i] - kh[i] * dot) * inv;
    store_bf16x4(dk_out + dk_off, dk);

    // 2. GQA-sum drb_h (beta*(1-beta) already fused inside bprop!)
    if (lane == 0) {
      float drb = 0.0f;
      for (int r = 0; r < group_size; ++r) {
        drb += __bfloat162float(drb_h_TH[h_base + r]);
      }
      drb_TG[kv_row] = __float2bfloat16_rn(drb);
    }

    // 3. Optional safe_gate GQA-sum + drg + reductions
    if constexpr (kSafeGate) {
      float dg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int r = 0; r < group_size; ++r) {
        const float4 g4 =
            *reinterpret_cast<const float4*>(dg_h_THK + (h_base + r) * 128 + d0);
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
        const float ds_amp = dg[i] * (lower_bound * sg * (1.0f - sg)) * amp;
        drg[i] = ds_amp;
        ddt_acc[i] += ds_amp;
        dalog_acc += ds_amp * u;
      }
      store_bf16x4(drg_TGK + kv_off, drg);
    }
  }

  // Zero inactive tail rows for dk, dv, drb, and drg (both gate modes!)
  for (; t < T; t += stride) {
    const int64_t kv_row = t * G + g;
    const int64_t kv_off = kv_row * 128 + d0;
    const int64_t dk_off = t * dk_tok_stride + static_cast<int64_t>(g) * 128 + d0;
    const int64_t dv_off = t * dv_tok_stride + static_cast<int64_t>(g) * 128 + d0;
    *reinterpret_cast<uint64_t*>(dk_out + dk_off) = 0ULL;
    *reinterpret_cast<uint64_t*>(dv_out + dv_off) = 0ULL;
    *reinterpret_cast<uint64_t*>(drg_TGK + kv_off) = 0ULL;
    if (lane == 0) drb_TG[kv_row] = __float2bfloat16_rn(0.0f);
  }

  if constexpr (kSafeGate) {
    __shared__ float sm_ddt[8][128];
    __shared__ float sm_dalog[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) sm_ddt[warp_id][d0 + i] = ddt_acc[i];
    const float w_dalog = warp_sum_f32(dalog_acc);
    if (lane == 0) sm_dalog[warp_id] = w_dalog;
    __syncthreads();

    if (pack_g) {
      if (warp_id < G) {
        const int g_out = warp_id;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int d = d0 + i;
          float s = 0.0f;
          for (int tl = 0; tl < toks_per_cta; ++tl) s += sm_ddt[tl * G + g_out][d];
          atomicAdd(ddt_bias_GK + g_out * 128 + d, s);
        }
        if (lane == 0) {
          float s_a = 0.0f;
          for (int tl = 0; tl < toks_per_cta; ++tl) s_a += sm_dalog[tl * G + g_out];
          atomicAdd(dA_log_G + g_out, s_a);
        }
      }
    } else if (warp_id == 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int d = d0 + i;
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

// Warp-vectorized (32 lanes x 4 channels = 128) zero-spill causal_chunk_budget
// backward consuming w_t directly from bprop (skip_dgate_rev_cumsum=True).
// 4 warps/CTA (1 warp = 1 chunk): 128-bit float4 loads of w_h_THK, 64-bit
// bf16x4 loads/stores of raw_gate/drg, 4x ILP across channels, and only
// sm_du[4][16][128] (32 KB SMEM) so raw_gate reloads hit L1 with zero spills.
__global__ __launch_bounds__(128) void causal_chunk_budget_bwd_w_kernel(
    const __nv_bfloat16* __restrict__ raw_gate_TGK,
    const float* __restrict__ A_log_G,
    const float* __restrict__ dt_bias_GK,
    const float* __restrict__ w_h_THK,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_offsets,
    __nv_bfloat16* __restrict__ drg_TGK,
    float* __restrict__ dA_log_G,
    float* __restrict__ ddt_bias_GK,
    int G,
    int group_size,
    int num_docs,
    float budget) {
  __shared__ float sm_du[4][kChunk][128];

  const int g = blockIdx.y;
  const int warp_id = threadIdx.x >> 5;  // 0..3
  const int lane = threadIdx.x & 31;     // 0..31
  const int d0 = lane * 4;
  const int H = G * group_size;
  const int32_t total_chunks = chunk_offsets[num_docs];
  const float amp = expf(A_log_G[g]);
  const float4 dt4 = *reinterpret_cast<const float4*>(dt_bias_GK + g * 128 + d0);
  const float dt[4] = {dt4.x, dt4.y, dt4.z, dt4.w};
  const float inv_budget = 1.0f / budget;

  float ddt_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float dalog_acc = 0.0f;

  const int32_t c_stride = static_cast<int32_t>(gridDim.x) * 4;
  for (int32_t c_global = static_cast<int32_t>(blockIdx.x) * 4 + warp_id;
       c_global < total_chunks;
       c_global += c_stride) {
    const int doc = find_doc_id(chunk_offsets, num_docs, c_global);
    const int32_t c_local = c_global - chunk_offsets[doc];
    const int32_t sub_start = cu_seqlens[doc] + (c_local << 4);
    const int32_t doc_end = cu_seqlens[doc + 1];
    const int32_t sub_len = min(kChunk, doc_end - sub_start);

    float u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int r = 0; r < sub_len; ++r) {
      const int64_t t = static_cast<int64_t>(sub_start + r);
      const int64_t kv_off = (t * G + g) * 128 + d0;
      float rg[4];
      load_bf16x4(raw_gate_TGK + kv_off, rg);

      const int64_t h_base = t * H + g * group_size;
      float w_r[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int rq = 0; rq < group_size; ++rq) {
        const float4 w4 =
            *reinterpret_cast<const float4*>(w_h_THK + (h_base + rq) * 128 + d0);
        w_r[0] += w4.x;
        w_r[1] += w4.y;
        w_r[2] += w4.z;
        w_r[3] += w4.w;
      }

      float du[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        u[i] += amp * fast_softplus(rg[i] + dt[i]);
        const float th = ptx_tanh_approx(u[i] * inv_budget);
        du[i] = -w_r[i] * (1.0f - th * th);
      }
      *reinterpret_cast<float4*>(&sm_du[warp_id][r][d0]) =
          make_float4(du[0], du[1], du[2], du[3]);
    }

    float da_suf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int r = sub_len - 1; r >= 0; --r) {
      const int64_t t = static_cast<int64_t>(sub_start + r);
      const int64_t kv_off = (t * G + g) * 128 + d0;
      const float4 du4 = *reinterpret_cast<const float4*>(&sm_du[warp_id][r][d0]);
      da_suf[0] += du4.x;
      da_suf[1] += du4.y;
      da_suf[2] += du4.z;
      da_suf[3] += du4.w;

      float rg[4];
      load_bf16x4(raw_gate_TGK + kv_off, rg);
      float drg[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float z = rg[i] + dt[i];
        const float sp = fast_softplus(z);
        const float d_val = da_suf[i] * amp * ptx_sigmoid_approx(z);
        drg[i] = d_val;
        ddt_acc[i] += d_val;
        dalog_acc += da_suf[i] * amp * sp;
      }
      store_bf16x4(drg_TGK + kv_off, drg);
    }
  }

  // CTA-level reduction across the 4 warps (4x fewer global atomics!)
  __shared__ float sm_ddt[4][128];
  __shared__ float sm_dalog[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) sm_ddt[warp_id][d0 + i] = ddt_acc[i];
  const float w_a = warp_sum_f32(dalog_acc);
  if (lane == 0) sm_dalog[warp_id] = w_a;
  __syncthreads();
  if (warp_id == 0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int d = d0 + i;
      const float s = sm_ddt[0][d] + sm_ddt[1][d] + sm_ddt[2][d] + sm_ddt[3][d];
      atomicAdd(ddt_bias_GK + g * 128 + d, s);
    }
    if (lane == 0) {
      atomicAdd(dA_log_G + g, sm_dalog[0] + sm_dalog[1] + sm_dalog[2] + sm_dalog[3]);
    }
  }
}

void launch_unexpanded_gate(
    const __nv_bfloat16* raw_gate_ptr,
    const float* A_log_ptr,
    const float* dt_bias_ptr,
    const int32_t* cu_ptr,
    int32_t* chunk_offsets_ptr,
    float* g_eff_c_ptr,
    float* mon_smax_ptr,
    int64_t* mon_sat_ptr,
    int64_t T,
    int G,
    int num_docs,
    float lower_bound,
    float sat_thresh,
    int gate_mode,
    bool build_offsets,
    cudaStream_t stream) {
  if (gate_mode == 0) {
    const bool pack_g = (G <= 8 && (8 % G == 0));
    const int toks_per_cta = pack_g ? (8 / G) : 8;
    const uint32_t gx = static_cast<uint32_t>(
        std::min<int64_t>((T + toks_per_cta - 1) / toks_per_cta, pack_g ? 1024 : 256));
    if (gx > 0) {
      unexpanded_safe_gate_fwd_kernel<<<dim3(gx, pack_g ? 1u : static_cast<uint32_t>(G)), 256, 0, stream>>>(
          raw_gate_ptr, A_log_ptr, dt_bias_ptr, cu_ptr, g_eff_c_ptr,
          mon_smax_ptr, mon_sat_ptr, T, G, num_docs, lower_bound, sat_thresh);
      check_launch("unexpanded_safe_gate_fwd_kernel");
    }
  } else {
    if (build_offsets) {
      build_chunk_offsets_kernel<<<1, 1, 0, stream>>>(cu_ptr, chunk_offsets_ptr, num_docs);
      check_launch("build_chunk_offsets_kernel");
    }
    const int64_t max_chunks = std::max<int64_t>(1, (T >> 4) + num_docs);
    const uint32_t gx = static_cast<uint32_t>(
        std::min<int64_t>((max_chunks + 7) / 8, 512));
    const float budget = static_cast<float>(kChunk) * fabsf(lower_bound);
    unexpanded_chunk_budget_fwd_kernel<<<dim3(gx, static_cast<uint32_t>(G)), 256, 0, stream>>>(
        raw_gate_ptr, A_log_ptr, dt_bias_ptr, cu_ptr, chunk_offsets_ptr, g_eff_c_ptr,
        mon_smax_ptr, mon_sat_ptr, G, num_docs, budget, sat_thresh);
    check_launch("unexpanded_chunk_budget_fwd_kernel");
  }
}

}  // namespace

void kda_fused_fwd_prep(
    tvm::ffi::TensorView q_hat_THK,
    tvm::ffi::TensorView q_inv_TH,
    tvm::ffi::TensorView k_hat_TGK,
    tvm::ffi::TensorView k_inv_TG,
    tvm::ffi::TensorView g_eff_c_TGK,
    tvm::ffi::TensorView chunk_offsets_out,
    tvm::ffi::TensorView monitor_smax_GK,
    tvm::ffi::TensorView monitor_sat_count,
    tvm::ffi::TensorView q_THK,
    tvm::ffi::TensorView k_TGK,
    tvm::ffi::TensorView raw_gate_TGK,
    tvm::ffi::TensorView A_log_G,
    tvm::ffi::TensorView dt_bias_GK,
    tvm::ffi::TensorView cu_seqlens,
    double lower_bound,
    double sat_thresh,
    int64_t gate_mode) {
  const int64_t T = q_hat_THK.size(0);
  const int H = static_cast<int>(q_hat_THK.size(1));
  const int G = static_cast<int>(k_hat_TGK.size(1));
  const int num_docs = static_cast<int>(cu_seqlens.size(0)) - 1;
  cudaStream_t stream = stream_of(q_THK);

  const uint32_t qk_grid = static_cast<uint32_t>(
      std::min<int64_t>((T * (H + G) + 15) / 16, 2048));
  if (qk_grid > 0) {
    qkv_l2norm_fwd_kernel<<<qk_grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_THK.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(k_TGK.data_ptr()),
        nullptr,
        reinterpret_cast<__nv_bfloat16*>(q_hat_THK.data_ptr()),
        reinterpret_cast<float*>(q_inv_TH.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(k_hat_TGK.data_ptr()),
        reinterpret_cast<float*>(k_inv_TG.data_ptr()),
        nullptr,
        T, H, G, q_THK.stride(0), k_TGK.stride(0), 0);
    check_launch("qkv_l2norm_fwd_kernel");
  }

  launch_unexpanded_gate(
      reinterpret_cast<const __nv_bfloat16*>(raw_gate_TGK.data_ptr()),
      reinterpret_cast<const float*>(A_log_G.data_ptr()),
      reinterpret_cast<const float*>(dt_bias_GK.data_ptr()),
      reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
      reinterpret_cast<int32_t*>(chunk_offsets_out.data_ptr()),
      reinterpret_cast<float*>(g_eff_c_TGK.data_ptr()),
      reinterpret_cast<float*>(monitor_smax_GK.data_ptr()),
      reinterpret_cast<int64_t*>(monitor_sat_count.data_ptr()),
      T, G, num_docs, static_cast<float>(lower_bound), static_cast<float>(sat_thresh),
      static_cast<int>(gate_mode), /*build_offsets=*/true, stream);
}

void kda_fused_fwd_prep_packed(
    tvm::ffi::TensorView q_hat_THK,
    tvm::ffi::TensorView q_inv_TH,
    tvm::ffi::TensorView k_hat_TGK,
    tvm::ffi::TensorView k_inv_TG,
    tvm::ffi::TensorView v_c_out_TGV,
    tvm::ffi::TensorView g_eff_c_TGK,
    tvm::ffi::TensorView chunk_offsets_out,
    tvm::ffi::TensorView monitor_smax_GK,
    tvm::ffi::TensorView monitor_sat_count,
    tvm::ffi::TensorView qkv_TC,
    tvm::ffi::TensorView raw_gate_TGK,
    tvm::ffi::TensorView A_log_G,
    tvm::ffi::TensorView dt_bias_GK,
    tvm::ffi::TensorView cu_seqlens,
    double lower_bound,
    double sat_thresh,
    int64_t gate_mode) {
  const int64_t T = q_hat_THK.size(0);
  const int H = static_cast<int>(q_hat_THK.size(1));
  const int G = static_cast<int>(k_hat_TGK.size(1));
  const int num_docs = static_cast<int>(cu_seqlens.size(0)) - 1;
  const int64_t qkv_stride = qkv_TC.size(1);
  const int64_t q_ch = static_cast<int64_t>(H) * 128;
  const int64_t k_ch = static_cast<int64_t>(G) * 128;
  const auto* qkv_ptr = reinterpret_cast<const __nv_bfloat16*>(qkv_TC.data_ptr());
  cudaStream_t stream = stream_of(qkv_TC);

  const uint32_t qk_grid = static_cast<uint32_t>(
      std::min<int64_t>((T * (H + G) + 15) / 16, 2048));
  if (qk_grid > 0) {
    qkv_l2norm_fwd_kernel<<<qk_grid, 256, 0, stream>>>(
        qkv_ptr,
        qkv_ptr + q_ch,
        qkv_ptr + q_ch + k_ch,
        reinterpret_cast<__nv_bfloat16*>(q_hat_THK.data_ptr()),
        reinterpret_cast<float*>(q_inv_TH.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(k_hat_TGK.data_ptr()),
        reinterpret_cast<float*>(k_inv_TG.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(v_c_out_TGV.data_ptr()),
        T, H, G, qkv_stride, qkv_stride, qkv_stride);
    check_launch("qkv_l2norm_fwd_kernel");
  }

  launch_unexpanded_gate(
      reinterpret_cast<const __nv_bfloat16*>(raw_gate_TGK.data_ptr()),
      reinterpret_cast<const float*>(A_log_G.data_ptr()),
      reinterpret_cast<const float*>(dt_bias_GK.data_ptr()),
      reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
      reinterpret_cast<int32_t*>(chunk_offsets_out.data_ptr()),
      reinterpret_cast<float*>(g_eff_c_TGK.data_ptr()),
      reinterpret_cast<float*>(monitor_smax_GK.data_ptr()),
      reinterpret_cast<int64_t*>(monitor_sat_count.data_ptr()),
      T, G, num_docs, static_cast<float>(lower_bound), static_cast<float>(sat_thresh),
      static_cast<int>(gate_mode), /*build_offsets=*/true, stream);
}

void kda_fused_zero_tail_bf16(
    tvm::ffi::TensorView x_THD, tvm::ffi::TensorView cu_seqlens) {
  const int64_t T = x_THD.size(0);
  const int H = static_cast<int>(x_THD.size(1));
  const int num_docs = static_cast<int>(cu_seqlens.size(0)) - 1;
  cudaStream_t stream = stream_of(x_THD);
  const uint32_t grid = static_cast<uint32_t>(std::min<int64_t>((T * H + 7) / 8, 512));
  if (grid > 0) {
    zero_tail_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(x_THD.data_ptr()),
        reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
        T, H, num_docs);
    check_launch("zero_tail_bf16_kernel");
  }
}

void kda_fused_bwd_gate_prep(
    tvm::ffi::TensorView g_eff_c_TGK,
    tvm::ffi::TensorView raw_gate_TGK,
    tvm::ffi::TensorView A_log_G,
    tvm::ffi::TensorView dt_bias_GK,
    tvm::ffi::TensorView cu_seqlens,
    tvm::ffi::TensorView chunk_offsets,
    double lower_bound,
    int64_t gate_mode) {
  const int64_t T = g_eff_c_TGK.size(0);
  const int G = static_cast<int>(g_eff_c_TGK.size(1));
  const int num_docs = static_cast<int>(cu_seqlens.size(0)) - 1;
  cudaStream_t stream = stream_of(g_eff_c_TGK);

  launch_unexpanded_gate(
      reinterpret_cast<const __nv_bfloat16*>(raw_gate_TGK.data_ptr()),
      reinterpret_cast<const float*>(A_log_G.data_ptr()),
      reinterpret_cast<const float*>(dt_bias_GK.data_ptr()),
      reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
      reinterpret_cast<int32_t*>(chunk_offsets.data_ptr()),
      reinterpret_cast<float*>(g_eff_c_TGK.data_ptr()),
      nullptr, nullptr,
      T, G, num_docs, static_cast<float>(lower_bound), 0.0f,
      static_cast<int>(gate_mode), /*build_offsets=*/false, stream);
}

void kda_fused_bwd_post(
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
    tvm::ffi::TensorView A_log_G,
    tvm::ffi::TensorView dt_bias_GK,
    tvm::ffi::TensorView dq_hat_THK,
    tvm::ffi::TensorView dk_hat_h_THK,
    tvm::ffi::TensorView dv_h_THV,
    tvm::ffi::TensorView dg_h_THK,
    tvm::ffi::TensorView drb_h_TH,
    tvm::ffi::TensorView cu_seqlens,
    tvm::ffi::TensorView chunk_offsets,
    double lower_bound,
    int64_t gate_mode) {
  const int64_t T = dq_THK.size(0);
  const int H = static_cast<int>(dq_THK.size(1));
  const int G = static_cast<int>(dk_TGK.size(1));
  const int group_size = H / G;
  const int num_docs = static_cast<int>(cu_seqlens.size(0)) - 1;
  cudaStream_t stream = stream_of(dq_THK);

  cudaMemsetAsync(dA_log_G.data_ptr(), 0, sizeof(float) * G, stream);
  cudaMemsetAsync(ddt_bias_GK.data_ptr(), 0, sizeof(float) * G * 128, stream);

  const uint32_t q_grid = static_cast<uint32_t>(std::min<int64_t>((T * H + 15) / 16, 2048));
  if (q_grid > 0) {
    l2norm_bwd_tail_kernel<<<q_grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_hat_THK.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(dq_hat_THK.data_ptr()),
        reinterpret_cast<const float*>(q_inv_TH.data_ptr()),
        reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dq_THK.data_ptr()),
        T, H, dq_THK.stride(0), num_docs);
    check_launch("l2norm_bwd_tail_kernel");
  }

  const bool pack_g = (G <= 8 && (8 % G == 0));
  const int toks_per_cta = pack_g ? (8 / G) : 8;
  const uint32_t kv_gx = static_cast<uint32_t>(
      std::min<int64_t>((T + toks_per_cta - 1) / toks_per_cta, pack_g ? 1024 : 256));
  if (kv_gx > 0) {
    const dim3 kv_grid(kv_gx, pack_g ? 1u : static_cast<uint32_t>(G));
    if (gate_mode == 0) {
      gqa_kv_bwd_post_kernel<true><<<kv_grid, 256, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(k_hat_TGK.data_ptr()),
          reinterpret_cast<const float*>(k_inv_TG.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(dk_hat_h_THK.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(dv_h_THV.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(drb_h_TH.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(raw_gate_TGK.data_ptr()),
          reinterpret_cast<const float*>(A_log_G.data_ptr()),
          reinterpret_cast<const float*>(dt_bias_GK.data_ptr()),
          reinterpret_cast<const float*>(dg_h_THK.data_ptr()),
          reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(dk_TGK.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(dv_TGV.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(drg_TGK.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(drb_TG.data_ptr()),
          reinterpret_cast<float*>(dA_log_G.data_ptr()),
          reinterpret_cast<float*>(ddt_bias_GK.data_ptr()),
          T, G, group_size, dk_TGK.stride(0), dv_TGV.stride(0), num_docs,
          static_cast<float>(lower_bound));
    } else {
      gqa_kv_bwd_post_kernel<false><<<kv_grid, 256, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(k_hat_TGK.data_ptr()),
          reinterpret_cast<const float*>(k_inv_TG.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(dk_hat_h_THK.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(dv_h_THV.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(drb_h_TH.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(raw_gate_TGK.data_ptr()),
          reinterpret_cast<const float*>(A_log_G.data_ptr()),
          reinterpret_cast<const float*>(dt_bias_GK.data_ptr()),
          reinterpret_cast<const float*>(dg_h_THK.data_ptr()),
          reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(dk_TGK.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(dv_TGV.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(drg_TGK.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(drb_TG.data_ptr()),
          reinterpret_cast<float*>(dA_log_G.data_ptr()),
          reinterpret_cast<float*>(ddt_bias_GK.data_ptr()),
          T, G, group_size, dk_TGK.stride(0), dv_TGV.stride(0), num_docs,
          static_cast<float>(lower_bound));
    }
    check_launch("gqa_kv_bwd_post_kernel");
  }

  if (gate_mode == 1) {
    const int64_t max_chunks = std::max<int64_t>(1, (T >> 4) + num_docs);
    const uint32_t c_gx = static_cast<uint32_t>(std::min<int64_t>((max_chunks + 3) / 4, 512));
    const float budget = static_cast<float>(kChunk) * fabsf(static_cast<float>(lower_bound));
    causal_chunk_budget_bwd_w_kernel<<<dim3(c_gx, static_cast<uint32_t>(G)), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(raw_gate_TGK.data_ptr()),
        reinterpret_cast<const float*>(A_log_G.data_ptr()),
        reinterpret_cast<const float*>(dt_bias_GK.data_ptr()),
        reinterpret_cast<const float*>(dg_h_THK.data_ptr()),
        reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
        reinterpret_cast<const int32_t*>(chunk_offsets.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(drg_TGK.data_ptr()),
        reinterpret_cast<float*>(dA_log_G.data_ptr()),
        reinterpret_cast<float*>(ddt_bias_GK.data_ptr()),
        G, group_size, num_docs, budget);
    check_launch("causal_chunk_budget_bwd_w_kernel");
  }
}

void kda_fused_bwd_post_packed(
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
    tvm::ffi::TensorView A_log_G,
    tvm::ffi::TensorView dt_bias_GK,
    tvm::ffi::TensorView dq_hat_THK,
    tvm::ffi::TensorView dk_hat_h_THK,
    tvm::ffi::TensorView dv_h_THV,
    tvm::ffi::TensorView dg_h_THK,
    tvm::ffi::TensorView drb_h_TH,
    tvm::ffi::TensorView cu_seqlens,
    tvm::ffi::TensorView chunk_offsets,
    double lower_bound,
    int64_t gate_mode) {
  const int64_t T = q_hat_THK.size(0);
  const int H = static_cast<int>(q_hat_THK.size(1));
  const int G = static_cast<int>(k_hat_TGK.size(1));
  const int group_size = H / G;
  const int num_docs = static_cast<int>(cu_seqlens.size(0)) - 1;
  const int64_t qkv_stride = dqkv_TC.size(1);
  const int64_t q_ch = static_cast<int64_t>(H) * 128;
  const int64_t k_ch = static_cast<int64_t>(G) * 128;
  auto* dqkv_ptr = reinterpret_cast<__nv_bfloat16*>(dqkv_TC.data_ptr());
  cudaStream_t stream = stream_of(dqkv_TC);

  cudaMemsetAsync(dA_log_G.data_ptr(), 0, sizeof(float) * G, stream);
  cudaMemsetAsync(ddt_bias_GK.data_ptr(), 0, sizeof(float) * G * 128, stream);

  const uint32_t q_grid = static_cast<uint32_t>(std::min<int64_t>((T * H + 15) / 16, 2048));
  if (q_grid > 0) {
    l2norm_bwd_tail_kernel<<<q_grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_hat_THK.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(dq_hat_THK.data_ptr()),
        reinterpret_cast<const float*>(q_inv_TH.data_ptr()),
        reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
        dqkv_ptr,
        T, H, qkv_stride, num_docs);
    check_launch("l2norm_bwd_tail_kernel");
  }

  const bool pack_g = (G <= 8 && (8 % G == 0));
  const int toks_per_cta = pack_g ? (8 / G) : 8;
  const uint32_t kv_gx = static_cast<uint32_t>(
      std::min<int64_t>((T + toks_per_cta - 1) / toks_per_cta, pack_g ? 1024 : 256));
  if (kv_gx > 0) {
    const dim3 kv_grid(kv_gx, pack_g ? 1u : static_cast<uint32_t>(G));
    if (gate_mode == 0) {
      gqa_kv_bwd_post_kernel<true><<<kv_grid, 256, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(k_hat_TGK.data_ptr()),
          reinterpret_cast<const float*>(k_inv_TG.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(dk_hat_h_THK.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(dv_h_THV.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(drb_h_TH.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(raw_gate_TGK.data_ptr()),
          reinterpret_cast<const float*>(A_log_G.data_ptr()),
          reinterpret_cast<const float*>(dt_bias_GK.data_ptr()),
          reinterpret_cast<const float*>(dg_h_THK.data_ptr()),
          reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
          dqkv_ptr + q_ch,
          dqkv_ptr + q_ch + k_ch,
          reinterpret_cast<__nv_bfloat16*>(drg_TGK.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(drb_TG.data_ptr()),
          reinterpret_cast<float*>(dA_log_G.data_ptr()),
          reinterpret_cast<float*>(ddt_bias_GK.data_ptr()),
          T, G, group_size, qkv_stride, qkv_stride, num_docs,
          static_cast<float>(lower_bound));
    } else {
      gqa_kv_bwd_post_kernel<false><<<kv_grid, 256, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(k_hat_TGK.data_ptr()),
          reinterpret_cast<const float*>(k_inv_TG.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(dk_hat_h_THK.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(dv_h_THV.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(drb_h_TH.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(raw_gate_TGK.data_ptr()),
          reinterpret_cast<const float*>(A_log_G.data_ptr()),
          reinterpret_cast<const float*>(dt_bias_GK.data_ptr()),
          reinterpret_cast<const float*>(dg_h_THK.data_ptr()),
          reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
          dqkv_ptr + q_ch,
          dqkv_ptr + q_ch + k_ch,
          reinterpret_cast<__nv_bfloat16*>(drg_TGK.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(drb_TG.data_ptr()),
          reinterpret_cast<float*>(dA_log_G.data_ptr()),
          reinterpret_cast<float*>(ddt_bias_GK.data_ptr()),
          T, G, group_size, qkv_stride, qkv_stride, num_docs,
          static_cast<float>(lower_bound));
    }
    check_launch("gqa_kv_bwd_post_kernel");
  }

  if (gate_mode == 1) {
    const int64_t max_chunks = std::max<int64_t>(1, (T >> 4) + num_docs);
    const uint32_t c_gx = static_cast<uint32_t>(std::min<int64_t>((max_chunks + 3) / 4, 512));
    const float budget = static_cast<float>(kChunk) * fabsf(static_cast<float>(lower_bound));
    causal_chunk_budget_bwd_w_kernel<<<dim3(c_gx, static_cast<uint32_t>(G)), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(raw_gate_TGK.data_ptr()),
        reinterpret_cast<const float*>(A_log_G.data_ptr()),
        reinterpret_cast<const float*>(dt_bias_GK.data_ptr()),
        reinterpret_cast<const float*>(dg_h_THK.data_ptr()),
        reinterpret_cast<const int32_t*>(cu_seqlens.data_ptr()),
        reinterpret_cast<const int32_t*>(chunk_offsets.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(drg_TGK.data_ptr()),
        reinterpret_cast<float*>(dA_log_G.data_ptr()),
        reinterpret_cast<float*>(ddt_bias_GK.data_ptr()),
        G, group_size, num_docs, budget);
    check_launch("causal_chunk_budget_bwd_w_kernel");
  }
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_fused_fwd_prep, kda_fused_fwd_prep);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_fused_fwd_prep_packed, kda_fused_fwd_prep_packed);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_fused_zero_tail_bf16, kda_fused_zero_tail_bf16);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_fused_bwd_gate_prep, kda_fused_bwd_gate_prep);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_fused_bwd_post, kda_fused_bwd_post);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_fused_bwd_post_packed, kda_fused_bwd_post_packed);

}  // namespace kda_fused_csrc
