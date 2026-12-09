// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "common.cuh"

namespace kda_moe_csrc {

namespace {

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

TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_moe_build_inv_slot, kda_moe_build_inv_slot);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_moe_permute_fwd, kda_moe_permute_fwd);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_moe_permute_bwd, kda_moe_permute_bwd);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_moe_permute_bwd_add, kda_moe_permute_bwd_add);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_moe_combine_fwd, kda_moe_combine_fwd);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_moe_combine_fwd_add, kda_moe_combine_fwd_add);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_moe_combine_bwd, kda_moe_combine_bwd);

}  // namespace kda_moe_csrc
