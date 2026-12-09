// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace kda_moe_csrc {

inline void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

inline cudaStream_t stream_of(const tvm::ffi::TensorView& tensor) {
  const int device = tensor.device().device_id;
  if (cudaSetDevice(device) != cudaSuccess) {
    throw std::runtime_error("kda_moe: failed to select CUDA device");
  }
  return static_cast<cudaStream_t>(
      TVMFFIEnvGetStream(tensor.device().device_type, device));
}

inline void check_launch(const char* name) {
  const cudaError_t error = cudaGetLastError();
  if (error != cudaSuccess) {
    throw std::runtime_error(std::string("kda_moe: ") + name + ": " +
                             cudaGetErrorString(error));
  }
}

inline void require_bf16(const tvm::ffi::TensorView& tensor, const char* name) {
  require(tensor.dtype().code == kDLBfloat && tensor.dtype().bits == 16 &&
              tensor.dtype().lanes == 1,
          (std::string("kda_moe: expected BF16 tensor for ") + name).c_str());
}

inline void require_f32(const tvm::ffi::TensorView& tensor, const char* name) {
  require(tensor.dtype().code == kDLFloat && tensor.dtype().bits == 32 &&
              tensor.dtype().lanes == 1,
          (std::string("kda_moe: expected FP32 tensor for ") + name).c_str());
}

inline void require_i32(const tvm::ffi::TensorView& tensor, const char* name) {
  require(tensor.dtype().code == kDLInt && tensor.dtype().bits == 32 &&
              tensor.dtype().lanes == 1,
          (std::string("kda_moe: expected INT32 tensor for ") + name).c_str());
}

inline void require_i64(const tvm::ffi::TensorView& tensor, const char* name) {
  require(tensor.dtype().code == kDLInt && tensor.dtype().bits == 64 &&
              tensor.dtype().lanes == 1,
          (std::string("kda_moe: expected INT64 tensor for ") + name).c_str());
}

inline void require_contiguous(const tvm::ffi::TensorView& tensor,
                               const char* name) {
  if (tensor.ndim() == 0) return;
  int64_t expected = 1;
  for (int i = tensor.ndim() - 1; i >= 0; --i) {
    if (tensor.size(i) > 1) {
      require(
          tensor.stride(i) == expected,
          (std::string("kda_moe: expected contiguous tensor for ") + name)
              .c_str());
    }
    expected *= tensor.size(i);
  }
}

inline CUtensorMap make_tma_2d_map(
    void* ptr,
    CUtensorMapDataType dtype,
    uint64_t dim_inner,
    uint64_t dim_outer,
    uint64_t outer_stride_bytes,
    uint32_t box_inner = 128,
    uint32_t box_outer = 128) {
  CUtensorMap map{};
  const uint64_t gdim[2] = {dim_inner, dim_outer};
  const uint64_t gstr[1] = {outer_stride_bytes};
  const uint32_t bdim[2] = {box_inner, box_outer};
  const uint32_t estr[2] = {1u, 1u};
  const CUresult res = cuTensorMapEncodeTiled(
      &map,
      dtype,
      2,
      ptr,
      gdim,
      gstr,
      bdim,
      estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  require(res == CUDA_SUCCESS, "kda_moe: cuTensorMapEncodeTiled failed");
  return map;
}

inline void require_same_device(const tvm::ffi::TensorView& a,
                                const tvm::ffi::TensorView& b) {
  require(a.device().device_type == b.device().device_type &&
              a.device().device_id == b.device().device_id,
          "kda_moe: tensors must reside on the same device");
}

struct alignas(8) BF16x4 {
  __nv_bfloat16 values[4];
};

struct alignas(16) BF16x8 {
  __nv_bfloat16 values[8];
};

__device__ __forceinline__ void load_bf16x4(const __nv_bfloat16* src,
                                            float (&dst)[4]) {
  const BF16x4 packed = *reinterpret_cast<const BF16x4*>(src);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    dst[i] = __bfloat162float(packed.values[i]);
  }
}

__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* dst,
                                             const float (&src)[4]) {
  BF16x4 packed;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    packed.values[i] = __float2bfloat16_rn(src[i]);
  }
  *reinterpret_cast<BF16x4*>(dst) = packed;
}

__device__ __forceinline__ void load_bf16x8(const __nv_bfloat16* src,
                                            float (&dst)[8]) {
  const uint4 packed = *reinterpret_cast<const uint4*>(src);
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(p[i]);
    dst[2 * i] = f.x;
    dst[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ void store_bf16x8(__nv_bfloat16* dst,
                                             const float (&src)[8]) {
  __nv_bfloat162 p[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    p[i] = __float22bfloat162_rn(make_float2(src[2 * i], src[2 * i + 1]));
  }
  *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(p);
}

__device__ __forceinline__ float fast_sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float ptx_exp2_approx(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float ptx_tanh_approx(float x) {
  float r;
  asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float ptx_sigmoid_approx(float x) {
  // 1 / (1 + 2^(-x * log2(e))) using hardware MUFU ex2 + rcp
  float e;
  const float neg_x_log2e = -x * 1.4426950408889634f;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(neg_x_log2e));
  float denom = 1.0f + e;
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(denom));
  return r;
}

__device__ __forceinline__ float silu_fwd(float x) {
  return x * fast_sigmoid(x);
}

__device__ __forceinline__ float silu_bwd(float x, float dy) {
  const float s = fast_sigmoid(x);
  return dy * s * (1.0f + x * (1.0f - s));
}

__device__ __forceinline__ float situ_fwd_val(float gate, float up, float beta,
                                              float inv_beta,
                                              float linear_beta,
                                              float inv_linear_beta,
                                              bool has_linear_beta) {
  const float g_act =
      beta * ptx_tanh_approx(gate * inv_beta) * ptx_sigmoid_approx(gate);
  const float u_act =
      has_linear_beta ? (linear_beta * ptx_tanh_approx(up * inv_linear_beta))
                      : up;
  return g_act * u_act;
}

__device__ __forceinline__ void situ_bwd_val(
    float gate, float up, float dy, float beta, float inv_beta,
    float linear_beta, float inv_linear_beta, bool has_linear_beta, float& dg,
    float& du) {
  const float tg = ptx_tanh_approx(gate * inv_beta);
  const float sg = ptx_sigmoid_approx(gate);
  const float ag = beta * tg * sg;
  if (has_linear_beta) {
    const float tu = ptx_tanh_approx(up * inv_linear_beta);
    const float beta_u = linear_beta * tu;
    dg = dy * beta_u * sg * ((1.0f - tg * tg) + beta * tg * (1.0f - sg));
    du = dy * ag * (1.0f - tu * tu);
  } else {
    dg = dy * up * sg * ((1.0f - tg * tg) + beta * tg * (1.0f - sg));
    du = dy * ag;
  }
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

// Binary search document index d in [0, num_docs) such that
// cu_seqlens[d] <= token_idx < cu_seqlens[d + 1].
__device__ __forceinline__ int find_doc_id(const int32_t* __restrict__ cu,
                                           int num_docs, int token_idx) {
  int lo = 0;
  int hi = num_docs - 1;
  while (lo <= hi) {
    const int mid = (lo + hi) >> 1;
    if (token_idx < cu[mid]) {
      hi = mid - 1;
    } else if (token_idx >= cu[mid + 1]) {
      lo = mid + 1;
    } else {
      return mid;
    }
  }
  return lo < num_docs ? lo : (num_docs - 1);
}

}  // namespace kda_moe_csrc
