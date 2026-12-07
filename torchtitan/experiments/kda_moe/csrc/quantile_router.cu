// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <cfloat>
#include "common.cuh"

namespace kda_moe_csrc {

// ============================================================================
// Fused Warp-Register QuantileBalancedTopKRouter Forward + Sparse Backward
// Collapse 15+ PyTorch kernel launches & 8 [T, E] HBM temporaries into 1 pass:
//   1) sigmoid(gate_TE) + expert_bias_E
//   2) Exact sorted Top-(top_k + 1) via warp-shuffle argmax (ties -> smaller id)
//   3) Gather unbiased topk_scores_TK, route_norm + route_scale
//   4) Write one-hot routing_map_TE (bool / uint8)
//   5) Accumulate tokens_per_expert_E in SMEM + 1000-bin quantile histogram
//      using Top-(k+1) cutoff (L2-resident [E, num_bins] atomicAdd)
// ============================================================================

constexpr int kRouterWarpsPerBlock = 8;
constexpr int kRouterThreads = kRouterWarpsPerBlock * 32;
constexpr int kMaxExperts = 128;
constexpr int kMaxTopKPlusOne = 17;

template <int ItemsPerLane>
__global__ __launch_bounds__(kRouterThreads) void quantile_router_fwd_kernel(
    const float* __restrict__ gate_TE,           // [T, E] FP32
    const float* __restrict__ expert_bias_E,     // [E] FP32
    const uint8_t* __restrict__ padding_mask_T,  // [T] bool or nullptr
    float* __restrict__ topk_scores_TK,          // [T, K] FP32
    int64_t* __restrict__ topk_ids_TK,           // [T, K] INT64
    uint8_t* __restrict__ routing_map_TE,        // [T, E] bool
    float* __restrict__ tokens_per_expert_E,     // [E] FP32 (in-place add)
    int32_t* __restrict__ histogram_EB,          // [E, num_bins] INT32 (in-place add)
    int num_tokens, int num_experts, int top_k, int num_bins, float route_eps,
    float route_scale, int route_norm, int observe_stats) {
  __shared__ float smem_bias[kMaxExperts];
  __shared__ float smem_tok_counts[kMaxExperts];
  __shared__ float smem_bias_minmax[2];  // [min_bias, max_bias]

  if (threadIdx.x < kMaxExperts) {
    smem_tok_counts[threadIdx.x] = 0.0f;
    if (threadIdx.x < num_experts) {
      smem_bias[threadIdx.x] = expert_bias_E[threadIdx.x];
    }
  }
  __syncthreads();

  if (observe_stats && threadIdx.x == 0) {
    float bmin = smem_bias[0];
    float bmax = smem_bias[0];
    for (int e = 1; e < num_experts; ++e) {
      bmin = fminf(bmin, smem_bias[e]);
      bmax = fmaxf(bmax, smem_bias[e]);
    }
    smem_bias_minmax[0] = bmin - 1.0f;
    smem_bias_minmax[1] = (bmax - bmin + 2.0f) / float(num_bins);
  }
  __syncthreads();

  const float lower_bound = observe_stats ? smem_bias_minmax[0] : 0.0f;
  const float bin_width = observe_stats ? smem_bias_minmax[1] : 1.0f;

  const int warp_id = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int row = blockIdx.x * kRouterWarpsPerBlock + warp_id;

  if (row < num_tokens) {
    const bool is_padded =
        (padding_mask_T != nullptr) && (padding_mask_T[row] != 0);

    float s_reg[ItemsPerLane];
    float b_reg[ItemsPerLane];
    float b_work[ItemsPerLane];
    uint8_t selected_mask[ItemsPerLane];

#pragma unroll
    for (int i = 0; i < ItemsPerLane; ++i) {
      const int e = lane + i * 32;
      selected_mask[i] = 0;
      if (e < num_experts) {
        const float g = gate_TE[int64_t(row) * num_experts + e];
        const float s = fast_sigmoid(g);
        s_reg[i] = s;
        b_reg[i] = s + smem_bias[e];
        b_work[i] = b_reg[i];
      } else {
        s_reg[i] = -FLT_MAX;
        b_reg[i] = -FLT_MAX;
        b_work[i] = -FLT_MAX;
      }
    }

    int chosen_id[kMaxTopKPlusOne];
    float chosen_unbiased[kMaxTopKPlusOne];
    float cutoff_val = 0.0f;

    const int k_total = top_k + 1;
    for (int step = 0; step < k_total; ++step) {
      float local_best = -FLT_MAX;
      int local_id = num_experts;
#pragma unroll
      for (int i = 0; i < ItemsPerLane; ++i) {
        const int e = lane + i * 32;
        if (e < num_experts) {
          if (b_work[i] > local_best ||
              (b_work[i] == local_best && e < local_id)) {
            local_best = b_work[i];
            local_id = e;
          }
        }
      }
      // Warp-wide argmax with deterministic smaller-index tiebreak.
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_val =
            __shfl_xor_sync(0xffffffffu, local_best, offset);
        const int other_id = __shfl_xor_sync(0xffffffffu, local_id, offset);
        if (other_val > local_best ||
            (other_val == local_best && other_id < local_id)) {
          local_best = other_val;
          local_id = other_id;
        }
      }

      if (step == top_k) {
        cutoff_val = local_best;
      } else {
        chosen_id[step] = local_id;
        // Broadcast unbiased score of winner from owning lane.
        const int owner_lane = local_id & 31;
        const int owner_slot = local_id >> 5;
        float win_s = 0.0f;
#pragma unroll
        for (int i = 0; i < ItemsPerLane; ++i) {
          if (i == owner_slot) win_s = s_reg[i];
        }
        chosen_unbiased[step] = __shfl_sync(0xffffffffu, win_s, owner_lane);

        if (lane == owner_lane) {
#pragma unroll
          for (int i = 0; i < ItemsPerLane; ++i) {
            if (i == owner_slot) {
              b_work[i] = -FLT_MAX;
              selected_mask[i] = 1;
            }
          }
        }
      }
    }

    // Write topk_scores_TK and topk_ids_TK from lanes [0 .. top_k).
    float sum_scores = 0.0f;
    for (int j = 0; j < top_k; ++j) {
      sum_scores += chosen_unbiased[j];
    }
    const float inv_denom =
        route_norm ? (route_scale / (sum_scores + route_eps)) : route_scale;
    if (lane < top_k) {
      topk_ids_TK[int64_t(row) * top_k + lane] = int64_t(chosen_id[lane]);
      topk_scores_TK[int64_t(row) * top_k + lane] =
          chosen_unbiased[lane] * inv_denom;
      if (observe_stats && !is_padded) {
        atomicAdd(&smem_tok_counts[chosen_id[lane]], 1.0f);
      }
    }

    // Write routing_map_TE [T, E] and update quantile histogram [E, num_bins].
#pragma unroll
    for (int i = 0; i < ItemsPerLane; ++i) {
      const int e = lane + i * 32;
      if (e < num_experts) {
        routing_map_TE[int64_t(row) * num_experts + e] = selected_mask[i];
        if (observe_stats && !is_padded) {
          const float req_bias = cutoff_val - s_reg[i];
          int bin =
              static_cast<int>(floorf((req_bias - lower_bound) / bin_width));
          if (bin < 0) bin = 0;
          if (bin >= num_bins) bin = num_bins - 1;
          atomicAdd(&histogram_EB[e * num_bins + bin], 1);
        }
      }
    }
  }

  __syncthreads();
  if (observe_stats && threadIdx.x < num_experts) {
    const float c = smem_tok_counts[threadIdx.x];
    if (c > 0.0f) {
      atomicAdd(&tokens_per_expert_E[threadIdx.x], c);
    }
  }
}

__global__ __launch_bounds__(256) void quantile_router_bwd_kernel(
    const float* __restrict__ gate_TE,       // [T, E] FP32
    const int64_t* __restrict__ topk_ids_TK, // [T, K] INT64
    const float* __restrict__ dscores_TK,    // [T, K] FP32
    float* __restrict__ dgate_TE,            // [T, E] FP32 (pre-zeroed or written)
    int num_tokens, int num_experts, int top_k, float route_eps,
    float route_scale, int route_norm) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= num_tokens) return;

  const int64_t base_te = int64_t(row) * num_experts;
  const int64_t base_tk = int64_t(row) * top_k;

  int ids[kMaxTopKPlusOne];
  float s[kMaxTopKPlusOne];
  float ds[kMaxTopKPlusOne];
  float sum_s = 0.0f;

  for (int j = 0; j < top_k; ++j) {
    const int id = static_cast<int>(topk_ids_TK[base_tk + j]);
    ids[j] = id;
    const float sj = fast_sigmoid(gate_TE[base_te + id]);
    s[j] = sj;
    ds[j] = dscores_TK[base_tk + j] * route_scale;
    sum_s += sj;
  }

  if (route_norm) {
    const float denom = sum_s + route_eps;
    const float inv_d = 1.0f / denom;
    float dot = 0.0f;
    for (int j = 0; j < top_k; ++j) {
      dot += ds[j] * s[j];
    }
    for (int j = 0; j < top_k; ++j) {
      const float d_unbiased = (ds[j] - dot * inv_d) * inv_d;
      const float sj = s[j];
      dgate_TE[base_te + ids[j]] = d_unbiased * sj * (1.0f - sj);
    }
  } else {
    for (int j = 0; j < top_k; ++j) {
      const float sj = s[j];
      dgate_TE[base_te + ids[j]] = ds[j] * sj * (1.0f - sj);
    }
  }
}

void kda_quantile_router_fwd(
    tvm::ffi::TensorView topk_scores_TK, tvm::ffi::TensorView topk_ids_TK,
    tvm::ffi::TensorView routing_map_TE,
    tvm::ffi::TensorView tokens_per_expert_E, tvm::ffi::TensorView histogram_EB,
    tvm::ffi::TensorView gate_TE, tvm::ffi::TensorView expert_bias_E,
    tvm::ffi::TensorView padding_mask_T, int has_padding_mask, int num_bins,
    double route_eps, double route_scale, int route_norm, int observe_stats) {
  require_f32(topk_scores_TK, "topk_scores_TK");
  require_i64(topk_ids_TK, "topk_ids_TK");
  require_f32(tokens_per_expert_E, "tokens_per_expert_E");
  require_i32(histogram_EB, "histogram_EB");
  require_f32(gate_TE, "gate_TE");
  require_f32(expert_bias_E, "expert_bias_E");
  for (auto t : {topk_scores_TK, topk_ids_TK, routing_map_TE,
                 tokens_per_expert_E, histogram_EB, gate_TE, expert_bias_E}) {
    require_contiguous(t, "router_arg");
  }
  const int T = static_cast<int>(gate_TE.size(0));
  const int E = static_cast<int>(gate_TE.size(1));
  const int K = static_cast<int>(topk_scores_TK.size(1));
  require(E > K && E <= kMaxExperts && K + 1 <= kMaxTopKPlusOne,
          "kda_quantile_router_fwd: unsupported E or top_k");
  if (T == 0) return;

  const uint8_t* mask_ptr =
      has_padding_mask ? static_cast<const uint8_t*>(padding_mask_T.data_ptr())
                       : nullptr;
  const int blocks = (T + kRouterWarpsPerBlock - 1) / kRouterWarpsPerBlock;
  cudaStream_t stream = stream_of(gate_TE);

  if (E <= 32) {
    quantile_router_fwd_kernel<1><<<blocks, kRouterThreads, 0, stream>>>(
        static_cast<const float*>(gate_TE.data_ptr()),
        static_cast<const float*>(expert_bias_E.data_ptr()), mask_ptr,
        static_cast<float*>(topk_scores_TK.data_ptr()),
        static_cast<int64_t*>(topk_ids_TK.data_ptr()),
        static_cast<uint8_t*>(routing_map_TE.data_ptr()),
        static_cast<float*>(tokens_per_expert_E.data_ptr()),
        static_cast<int32_t*>(histogram_EB.data_ptr()), T, E, K, num_bins,
        static_cast<float>(route_eps), static_cast<float>(route_scale),
        route_norm, observe_stats);
  } else if (E <= 64) {
    quantile_router_fwd_kernel<2><<<blocks, kRouterThreads, 0, stream>>>(
        static_cast<const float*>(gate_TE.data_ptr()),
        static_cast<const float*>(expert_bias_E.data_ptr()), mask_ptr,
        static_cast<float*>(topk_scores_TK.data_ptr()),
        static_cast<int64_t*>(topk_ids_TK.data_ptr()),
        static_cast<uint8_t*>(routing_map_TE.data_ptr()),
        static_cast<float*>(tokens_per_expert_E.data_ptr()),
        static_cast<int32_t*>(histogram_EB.data_ptr()), T, E, K, num_bins,
        static_cast<float>(route_eps), static_cast<float>(route_scale),
        route_norm, observe_stats);
  } else {
    quantile_router_fwd_kernel<4><<<blocks, kRouterThreads, 0, stream>>>(
        static_cast<const float*>(gate_TE.data_ptr()),
        static_cast<const float*>(expert_bias_E.data_ptr()), mask_ptr,
        static_cast<float*>(topk_scores_TK.data_ptr()),
        static_cast<int64_t*>(topk_ids_TK.data_ptr()),
        static_cast<uint8_t*>(routing_map_TE.data_ptr()),
        static_cast<float*>(tokens_per_expert_E.data_ptr()),
        static_cast<int32_t*>(histogram_EB.data_ptr()), T, E, K, num_bins,
        static_cast<float>(route_eps), static_cast<float>(route_scale),
        route_norm, observe_stats);
  }
  check_launch("kda_quantile_router_fwd");
}

void kda_quantile_router_bwd(tvm::ffi::TensorView dgate_TE,
                             tvm::ffi::TensorView gate_TE,
                             tvm::ffi::TensorView topk_ids_TK,
                             tvm::ffi::TensorView dscores_TK, double route_eps,
                             double route_scale, int route_norm) {
  require_f32(dgate_TE, "dgate_TE");
  require_f32(gate_TE, "gate_TE");
  require_i64(topk_ids_TK, "topk_ids_TK");
  require_f32(dscores_TK, "dscores_TK");
  for (auto t : {dgate_TE, gate_TE, topk_ids_TK, dscores_TK}) {
    require_contiguous(t, "router_bwd_arg");
  }
  const int T = static_cast<int>(gate_TE.size(0));
  const int E = static_cast<int>(gate_TE.size(1));
  const int K = static_cast<int>(topk_ids_TK.size(1));
  if (T == 0) return;
  cudaStream_t stream = stream_of(gate_TE);
  cudaMemsetAsync(dgate_TE.data_ptr(), 0, int64_t(T) * E * sizeof(float),
                  stream);
  const int blocks = (T + 255) / 256;
  quantile_router_bwd_kernel<<<blocks, 256, 0, stream>>>(
      static_cast<const float*>(gate_TE.data_ptr()),
      static_cast<const int64_t*>(topk_ids_TK.data_ptr()),
      static_cast<const float*>(dscores_TK.data_ptr()),
      static_cast<float*>(dgate_TE.data_ptr()), T, E, K,
      static_cast<float>(route_eps), static_cast<float>(route_scale),
      route_norm);
  check_launch("kda_quantile_router_bwd");
}

}  // namespace kda_moe_csrc

TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_quantile_router_fwd,
                              kda_moe_csrc::kda_quantile_router_fwd);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_quantile_router_bwd,
                              kda_moe_csrc::kda_quantile_router_bwd);
