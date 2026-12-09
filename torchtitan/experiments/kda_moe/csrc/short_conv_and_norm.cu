// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "common.cuh"

namespace kda_moe_csrc {

// ============================================================================
// 1. Implicit-GEMM Register-Pipeline Varlen ShortConv (W = 4 + SiLU)
//    - 256 threads/CTA (32 channel-vec4 = 128 channels x 8 warps along tokens)
//    - __launch_bounds__(256, 3) keeps register pressure <= 80 regs/thread for
//      24 active warps/SM while coalescing 256B (2 full 128B sectors) per warp.
//    - Fast interior unrolled path (#pragma unroll 4) when the 32-token sub-tile
//      lies inside a single document; exact boundary path for ragged edges.
// ============================================================================

constexpr int kConvWidth = 4;
constexpr int kConvChanVecs = 32;      // 32 * 4 = 128 channels per CTA (256B)
constexpr int kConvSubTiles = 8;       // 8 warps per CTA along token axis
constexpr int kConvTokensPerWarp = 32; // 256 tokens per CTA

__global__ __launch_bounds__(256, 3) void short_conv_w4_fwd_kernel(
    const __nv_bfloat16* __restrict__ x,       // [T, C]
    const __nv_bfloat16* __restrict__ weight,  // [C, 4]
    const int32_t* __restrict__ cu_seqlens,    // [num_docs + 1]
    __nv_bfloat16* __restrict__ out,           // [T, C]
    int total_tokens, int channels, int num_docs) {
  const int c_vec = threadIdx.x;  // 0..31
  const int sub = threadIdx.y;    // 0..7
  const int c_base = (blockIdx.x * kConvChanVecs + c_vec) * 4;
  if (c_base >= channels) return;

  const int t_start =
      (blockIdx.y * kConvSubTiles + sub) * kConvTokensPerWarp;
  if (t_start >= total_tokens) return;
  const int t_end = min(t_start + kConvTokensPerWarp, total_tokens);

  float w[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    load_bf16x4(weight + (c_base + i) * 4, w[i]);
  }

  int doc = find_doc_id(cu_seqlens, num_docs, t_start);
  int doc_start = cu_seqlens[doc];
  int doc_end = cu_seqlens[doc + 1];

  float h0[4], h1[4], h2[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    h0[i] = 0.0f;
    h1[i] = 0.0f;
    h2[i] = 0.0f;
  }
  if (t_start - 3 >= doc_start) {
    load_bf16x4(x + int64_t(t_start - 3) * channels + c_base, h0);
  }
  if (t_start - 2 >= doc_start) {
    load_bf16x4(x + int64_t(t_start - 2) * channels + c_base, h1);
  }
  if (t_start - 1 >= doc_start) {
    load_bf16x4(x + int64_t(t_start - 1) * channels + c_base, h2);
  }

  // Fast interior path: entire 32-token sub-tile lies strictly inside one doc.
  if (t_end - t_start == kConvTokensPerWarp && t_end <= doc_end) {
    const __nv_bfloat16* x_ptr = x + int64_t(t_start) * channels + c_base;
    __nv_bfloat16* out_ptr = out + int64_t(t_start) * channels + c_base;
    for (int step = 0; step < kConvTokensPerWarp; step += 4) {
      float x0[4], x1[4], x2[4], x3[4];
      load_bf16x4(x_ptr + int64_t(step + 0) * channels, x0);
      load_bf16x4(x_ptr + int64_t(step + 1) * channels, x1);
      load_bf16x4(x_ptr + int64_t(step + 2) * channels, x2);
      load_bf16x4(x_ptr + int64_t(step + 3) * channels, x3);

      float y0[4], y1[4], y2[4], y3[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        y0[i] = silu_fwd(h0[i] * w[i][0] + h1[i] * w[i][1] + h2[i] * w[i][2] +
                         x0[i] * w[i][3]);
        y1[i] = silu_fwd(h1[i] * w[i][0] + h2[i] * w[i][1] + x0[i] * w[i][2] +
                         x1[i] * w[i][3]);
        y2[i] = silu_fwd(h2[i] * w[i][0] + x0[i] * w[i][1] + x1[i] * w[i][2] +
                         x2[i] * w[i][3]);
        y3[i] = silu_fwd(x0[i] * w[i][0] + x1[i] * w[i][1] + x2[i] * w[i][2] +
                         x3[i] * w[i][3]);
        h0[i] = x1[i];
        h1[i] = x2[i];
        h2[i] = x3[i];
      }
      store_bf16x4(out_ptr + int64_t(step + 0) * channels, y0);
      store_bf16x4(out_ptr + int64_t(step + 1) * channels, y1);
      store_bf16x4(out_ptr + int64_t(step + 2) * channels, y2);
      store_bf16x4(out_ptr + int64_t(step + 3) * channels, y3);
    }
    return;
  }

  for (int t = t_start; t < t_end; ++t) {
    while (t >= doc_end && doc + 1 < num_docs) {
      ++doc;
      doc_start = cu_seqlens[doc];
      doc_end = cu_seqlens[doc + 1];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        h0[i] = 0.0f;
        h1[i] = 0.0f;
        h2[i] = 0.0f;
      }
    }
    float cur[4], y[4];
    load_bf16x4(x + int64_t(t) * channels + c_base, cur);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      y[i] = silu_fwd(h0[i] * w[i][0] + h1[i] * w[i][1] + h2[i] * w[i][2] +
                      cur[i] * w[i][3]);
      h0[i] = h1[i];
      h1[i] = h2[i];
      h2[i] = cur[i];
    }
    store_bf16x4(out + int64_t(t) * channels + c_base, y);
  }
}

__global__ __launch_bounds__(256, 3) void short_conv_w4_bwd_kernel(
    const __nv_bfloat16* __restrict__ x,         // [T, C]
    const __nv_bfloat16* __restrict__ weight,    // [C, 4]
    const __nv_bfloat16* __restrict__ grad_out,  // [T, C]
    const int32_t* __restrict__ cu_seqlens,      // [num_docs + 1]
    __nv_bfloat16* __restrict__ dx,              // [T, C]
    float* __restrict__ dweight_f32,             // [C, 4] FP32
    int total_tokens, int channels, int num_docs) {
  __shared__ float smem_dw[kConvSubTiles][kConvChanVecs * 4][4];

  const int c_vec = threadIdx.x;  // 0..31
  const int sub = threadIdx.y;    // 0..7
  const int c_local = c_vec * 4;
  const int c_base = blockIdx.x * (kConvChanVecs * 4) + c_local;

  float dw[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int k = 0; k < 4; ++k) dw[i][k] = 0.0f;
  }

  const int t_start =
      (blockIdx.y * kConvSubTiles + sub) * kConvTokensPerWarp;
  const int t_end = min(t_start + kConvTokensPerWarp, total_tokens);

  if (c_base < channels && t_start < total_tokens) {
    float w[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      load_bf16x4(weight + (c_base + i) * 4, w[i]);
    }

    int doc = find_doc_id(cu_seqlens, num_docs, t_start);
    int doc_start = cu_seqlens[doc];
    int doc_end = cu_seqlens[doc + 1];

    float h0[4], h1[4], h2[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      h0[i] = 0.0f;
      h1[i] = 0.0f;
      h2[i] = 0.0f;
    }
    if (t_start - 3 >= doc_start) {
      load_bf16x4(x + int64_t(t_start - 3) * channels + c_base, h0);
    }
    if (t_start - 2 >= doc_start) {
      load_bf16x4(x + int64_t(t_start - 2) * channels + c_base, h1);
    }
    if (t_start - 1 >= doc_start) {
      load_bf16x4(x + int64_t(t_start - 1) * channels + c_base, h2);
    }

    // Fast interior path: [t_start - 3 .. t_end + 3) all lie in one document!
    if (t_end - t_start == kConvTokensPerWarp && t_end + 3 <= doc_end) {
      const __nv_bfloat16* x_ptr = x + int64_t(t_start) * channels + c_base;
      const __nv_bfloat16* dy_ptr = grad_out + int64_t(t_start) * channels + c_base;
      __nv_bfloat16* dx_ptr = dx + int64_t(t_start) * channels + c_base;

      // Prime the 3-step dpre lookahead (steps 0, 1, 2):
      float dp0[4], dp1[4], dp2[4];
      {
        float x0[4], x1[4], x2[4], dy0[4], dy1[4], dy2[4];
        load_bf16x4(x_ptr + int64_t(0) * channels, x0);
        load_bf16x4(dy_ptr + int64_t(0) * channels, dy0);
        load_bf16x4(x_ptr + int64_t(1) * channels, x1);
        load_bf16x4(dy_ptr + int64_t(1) * channels, dy1);
        load_bf16x4(x_ptr + int64_t(2) * channels, x2);
        load_bf16x4(dy_ptr + int64_t(2) * channels, dy2);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          dp0[i] = silu_bwd(h0[i] * w[i][0] + h1[i] * w[i][1] +
                                h2[i] * w[i][2] + x0[i] * w[i][3],
                            dy0[i]);
          dw[i][0] += dp0[i] * h0[i];
          dw[i][1] += dp0[i] * h1[i];
          dw[i][2] += dp0[i] * h2[i];
          dw[i][3] += dp0[i] * x0[i];

          dp1[i] = silu_bwd(h1[i] * w[i][0] + h2[i] * w[i][1] +
                                x0[i] * w[i][2] + x1[i] * w[i][3],
                            dy1[i]);
          dw[i][0] += dp1[i] * h1[i];
          dw[i][1] += dp1[i] * h2[i];
          dw[i][2] += dp1[i] * x0[i];
          dw[i][3] += dp1[i] * x1[i];

          dp2[i] = silu_bwd(h2[i] * w[i][0] + x0[i] * w[i][1] +
                                x1[i] * w[i][2] + x2[i] * w[i][3],
                            dy2[i]);
          dw[i][0] += dp2[i] * h2[i];
          dw[i][1] += dp2[i] * x0[i];
          dw[i][2] += dp2[i] * x1[i];
          dw[i][3] += dp2[i] * x2[i];

          h0[i] = x0[i];
          h1[i] = x1[i];
          h2[i] = x2[i];
        }
      }

      // Main 4-unrolled steady state: s = 3 .. 30 (7 groups of 4 = 28, plus tail 4):
      for (int emit = 0; emit < kConvTokensPerWarp; emit += 4) {
        const int s = emit + 3;
        float xs0[4], xs1[4], xs2[4], xs3[4];
        float dys0[4], dys1[4], dys2[4], dys3[4];
        load_bf16x4(x_ptr + int64_t(s + 0) * channels, xs0);
        load_bf16x4(dy_ptr + int64_t(s + 0) * channels, dys0);
        load_bf16x4(x_ptr + int64_t(s + 1) * channels, xs1);
        load_bf16x4(dy_ptr + int64_t(s + 1) * channels, dys1);
        load_bf16x4(x_ptr + int64_t(s + 2) * channels, xs2);
        load_bf16x4(dy_ptr + int64_t(s + 2) * channels, dys2);
        if (s + 3 < kConvTokensPerWarp + 3) {
          load_bf16x4(x_ptr + int64_t(s + 3) * channels, xs3);
          load_bf16x4(dy_ptr + int64_t(s + 3) * channels, dys3);
        }

        float dp3[4], dp4[4], dp5[4], dp6[4];
        float dx0[4], dx1[4], dx2[4], dx3[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          dp3[i] = silu_bwd(h0[i] * w[i][0] + h1[i] * w[i][1] +
                                h2[i] * w[i][2] + xs0[i] * w[i][3],
                            dys0[i]);
          if (s + 0 < kConvTokensPerWarp) {
            dw[i][0] += dp3[i] * h0[i];
            dw[i][1] += dp3[i] * h1[i];
            dw[i][2] += dp3[i] * h2[i];
            dw[i][3] += dp3[i] * xs0[i];
          }
          dx0[i] = dp0[i] * w[i][3] + dp1[i] * w[i][2] + dp2[i] * w[i][1] +
                   dp3[i] * w[i][0];

          dp4[i] = silu_bwd(h1[i] * w[i][0] + h2[i] * w[i][1] +
                                xs0[i] * w[i][2] + xs1[i] * w[i][3],
                            dys1[i]);
          if (s + 1 < kConvTokensPerWarp) {
            dw[i][0] += dp4[i] * h1[i];
            dw[i][1] += dp4[i] * h2[i];
            dw[i][2] += dp4[i] * xs0[i];
            dw[i][3] += dp4[i] * xs1[i];
          }
          dx1[i] = dp1[i] * w[i][3] + dp2[i] * w[i][2] + dp3[i] * w[i][1] +
                   dp4[i] * w[i][0];

          dp5[i] = silu_bwd(h2[i] * w[i][0] + xs0[i] * w[i][1] +
                                xs1[i] * w[i][2] + xs2[i] * w[i][3],
                            dys2[i]);
          if (s + 2 < kConvTokensPerWarp) {
            dw[i][0] += dp5[i] * h2[i];
            dw[i][1] += dp5[i] * xs0[i];
            dw[i][2] += dp5[i] * xs1[i];
            dw[i][3] += dp5[i] * xs2[i];
          }
          dx2[i] = dp2[i] * w[i][3] + dp3[i] * w[i][2] + dp4[i] * w[i][1] +
                   dp5[i] * w[i][0];

          if (s + 3 < kConvTokensPerWarp + 3) {
            dp6[i] = silu_bwd(xs0[i] * w[i][0] + xs1[i] * w[i][1] +
                                  xs2[i] * w[i][2] + xs3[i] * w[i][3],
                              dys3[i]);
            if (s + 3 < kConvTokensPerWarp) {
              dw[i][0] += dp6[i] * xs0[i];
              dw[i][1] += dp6[i] * xs1[i];
              dw[i][2] += dp6[i] * xs2[i];
              dw[i][3] += dp6[i] * xs3[i];
            }
          } else {
            dp6[i] = 0.0f;
          }
          dx3[i] = dp3[i] * w[i][3] + dp4[i] * w[i][2] + dp5[i] * w[i][1] +
                   dp6[i] * w[i][0];

          h0[i] = xs1[i];
          h1[i] = xs2[i];
          h2[i] = xs3[i];
          dp0[i] = dp4[i];
          dp1[i] = dp5[i];
          dp2[i] = dp6[i];
        }
        store_bf16x4(dx_ptr + int64_t(emit + 0) * channels, dx0);
        store_bf16x4(dx_ptr + int64_t(emit + 1) * channels, dx1);
        store_bf16x4(dx_ptr + int64_t(emit + 2) * channels, dx2);
        store_bf16x4(dx_ptr + int64_t(emit + 3) * channels, dx3);
      }
    } else {
      // Exact ragged boundary path (handles 1-token & empty interior docs):
      const int s_limit = min(t_end + 3, total_tokens);
      float dp_ring[4][4];
      int dp_doc[4] = {-1, -1, -1, -1};
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int i = 0; i < 4; ++i) dp_ring[r][i] = 0.0f;
      }

      for (int s = t_start; s < t_end + 3; ++s) {
        float d_cur[4];
        int cur_doc = -2;
        if (s < s_limit) {
          while (s >= doc_end && doc + 1 < num_docs) {
            ++doc;
            doc_start = cu_seqlens[doc];
            doc_end = cu_seqlens[doc + 1];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              h0[i] = 0.0f;
              h1[i] = 0.0f;
              h2[i] = 0.0f;
            }
          }
          cur_doc = doc;
          float xs[4], dys[4];
          load_bf16x4(x + int64_t(s) * channels + c_base, xs);
          load_bf16x4(grad_out + int64_t(s) * channels + c_base, dys);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float pre = h0[i] * w[i][0] + h1[i] * w[i][1] +
                              h2[i] * w[i][2] + xs[i] * w[i][3];
            d_cur[i] = silu_bwd(pre, dys[i]);
            if (s < t_end) {
              dw[i][0] += d_cur[i] * h0[i];
              dw[i][1] += d_cur[i] * h1[i];
              dw[i][2] += d_cur[i] * h2[i];
              dw[i][3] += d_cur[i] * xs[i];
            }
            h0[i] = h1[i];
            h1[i] = h2[i];
            h2[i] = xs[i];
          }
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i) d_cur[i] = 0.0f;
        }

#pragma unroll
        for (int r = 0; r < 3; ++r) {
          dp_doc[r] = dp_doc[r + 1];
#pragma unroll
          for (int i = 0; i < 4; ++i) dp_ring[r][i] = dp_ring[r + 1][i];
        }
        dp_doc[3] = cur_doc;
#pragma unroll
        for (int i = 0; i < 4; ++i) dp_ring[3][i] = d_cur[i];

        const int t_emit = s - 3;
        if (t_emit >= t_start && t_emit < t_end) {
          const int emit_doc = dp_doc[0];
          const bool same1 = (dp_doc[1] == emit_doc);
          const bool same2 = (dp_doc[2] == emit_doc);
          const bool same3 = (dp_doc[3] == emit_doc);
          float dx_out[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            float acc = dp_ring[0][i] * w[i][3];
            if (same1) acc += dp_ring[1][i] * w[i][2];
            if (same2) acc += dp_ring[2][i] * w[i][1];
            if (same3) acc += dp_ring[3][i] * w[i][0];
            dx_out[i] = acc;
          }
          store_bf16x4(dx + int64_t(t_emit) * channels + c_base, dx_out);
        }
      }
    }
  }

#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      smem_dw[sub][c_local + i][k] = dw[i][k];
    }
  }
  __syncthreads();

  if (sub == 0 && c_base < channels) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float sum_dw = 0.0f;
#pragma unroll
        for (int s = 0; s < kConvSubTiles; ++s) {
          sum_dw += smem_dw[s][c_local + i][k];
        }
        if (sum_dw != 0.0f) {
          atomicAdd(&dweight_f32[(c_base + i) * 4 + k], sum_dw);
        }
      }
    }
  }
}

void kda_short_conv_fwd(tvm::ffi::TensorView out, tvm::ffi::TensorView x,
                        tvm::ffi::TensorView weight,
                        tvm::ffi::TensorView cu_seqlens) {
  require_bf16(out, "out");
  require_bf16(x, "x");
  require_bf16(weight, "weight");
  require_i32(cu_seqlens, "cu_seqlens");
  for (auto t : {out, x, weight, cu_seqlens}) require_contiguous(t, "conv_arg");
  const int T = static_cast<int>(x.size(0));
  const int C = static_cast<int>(x.size(1));
  const int num_docs = static_cast<int>(cu_seqlens.size(0)) - 1;
  require(T > 0 && C > 0 && C % 4 == 0 && weight.size(0) == C &&
              weight.size(1) == kConvWidth && num_docs >= 1,
          "kda_short_conv_fwd: invalid shapes");

  constexpr int kTokensPerBlock = kConvSubTiles * kConvTokensPerWarp;
  dim3 grid((C / 4 + kConvChanVecs - 1) / kConvChanVecs,
            (T + kTokensPerBlock - 1) / kTokensPerBlock);
  dim3 block(kConvChanVecs, kConvSubTiles);
  short_conv_w4_fwd_kernel<<<grid, block, 0, stream_of(x)>>>(
      static_cast<const __nv_bfloat16*>(x.data_ptr()),
      static_cast<const __nv_bfloat16*>(weight.data_ptr()),
      static_cast<const int32_t*>(cu_seqlens.data_ptr()),
      static_cast<__nv_bfloat16*>(out.data_ptr()), T, C, num_docs);
  check_launch("kda_short_conv_fwd");
}

void kda_short_conv_bwd(tvm::ffi::TensorView dx,
                        tvm::ffi::TensorView dweight_f32,
                        tvm::ffi::TensorView x, tvm::ffi::TensorView weight,
                        tvm::ffi::TensorView grad_out,
                        tvm::ffi::TensorView cu_seqlens) {
  for (auto t : {dx, x, weight, grad_out}) require_bf16(t, "bf16_arg");
  require_f32(dweight_f32, "dweight_f32");
  require_i32(cu_seqlens, "cu_seqlens");
  for (auto t : {dx, dweight_f32, x, weight, grad_out, cu_seqlens}) {
    require_contiguous(t, "conv_bwd_arg");
  }
  const int T = static_cast<int>(x.size(0));
  const int C = static_cast<int>(x.size(1));
  const int num_docs = static_cast<int>(cu_seqlens.size(0)) - 1;
  require(C % 4 == 0 && dweight_f32.size(0) == C && dweight_f32.size(1) == 4,
          "kda_short_conv_bwd: expected dweight_f32 [C, 4]");

  cudaStream_t stream = stream_of(x);
  cudaMemsetAsync(dweight_f32.data_ptr(), 0, int64_t(C) * 4 * sizeof(float),
                  stream);
  constexpr int kTokensPerBlock = kConvSubTiles * kConvTokensPerWarp;
  dim3 grid((C / 4 + kConvChanVecs - 1) / kConvChanVecs,
            (T + kTokensPerBlock - 1) / kTokensPerBlock);
  dim3 block(kConvChanVecs, kConvSubTiles);
  short_conv_w4_bwd_kernel<<<grid, block, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x.data_ptr()),
      static_cast<const __nv_bfloat16*>(weight.data_ptr()),
      static_cast<const __nv_bfloat16*>(grad_out.data_ptr()),
      static_cast<const int32_t*>(cu_seqlens.data_ptr()),
      static_cast<__nv_bfloat16*>(dx.data_ptr()),
      static_cast<float*>(dweight_f32.data_ptr()), T, C, num_docs);
  check_launch("kda_short_conv_bwd");
}

// ============================================================================
// 2. Vectorized BF16x8 GatedRMSNorm (dim = 128) Forward + Persistent Backward
//    Single-launch backward using persistent grid + last-block BF16 reduction
//    (eliminates cudaMemsetAsync, PyTorch cast, and 2048-CTA atomic contention!)
// ============================================================================

constexpr int kNormDim = 128;
constexpr int kThreadsPerRow = 16;
constexpr int kRowsPerNormBlock = 256;
constexpr int kNormBlockThreads = 256;
constexpr int kMaxNormBwdBlocks = 512;

__device__ int g_norm_bwd_retired_count = 0;

__device__ __forceinline__ float subwarp16_sum(float val) {
#pragma unroll
  for (int offset = 8; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, offset, 16);
  }
  return val;
}

__global__ __launch_bounds__(kNormBlockThreads) void gated_rms_norm_128_fwd_kernel(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ output, float* __restrict__ inv_rms,
    int num_rows, float eps) {
  constexpr int kRowsPerIter = kNormBlockThreads / kThreadsPerRow;
  const int lane = threadIdx.x % kThreadsPerRow;
  const int subwarp = threadIdx.x / kThreadsPerRow;
  const int col = lane * 8;
  const int first_row = blockIdx.x * kRowsPerNormBlock;

  float w[8];
  load_bf16x8(weight + col, w);

  for (int iter = 0; iter < kRowsPerNormBlock / kRowsPerIter; ++iter) {
    const int row = first_row + iter * kRowsPerIter + subwarp;
    if (row >= num_rows) break;
    const int64_t off = int64_t(row) * kNormDim + col;
    float x[8], g[8];
    load_bf16x8(input + off, x);
    load_bf16x8(gate + off, g);
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sq += x[i] * x[i];
    const float rstd = rsqrtf(subwarp16_sum(sq) * (1.0f / 128.0f) + eps);
    if (lane == 0) inv_rms[row] = rstd;
    float y[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      y[i] = (x[i] * rstd * w[i]) * ptx_sigmoid_approx(g[i]);
    }
    store_bf16x8(output + off, y);
  }
}

__global__ __launch_bounds__(kNormBlockThreads) void gated_rms_norm_128_bwd_kernel(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ grad_out,
    const float* __restrict__ inv_rms, __nv_bfloat16* __restrict__ dx,
    __nv_bfloat16* __restrict__ dgate, __nv_bfloat16* __restrict__ dw_bf16,
    float* __restrict__ dw_partials, int num_rows) {
  constexpr int kRowsPerIter = kNormBlockThreads / kThreadsPerRow;
  const int lane = threadIdx.x % kThreadsPerRow;
  const int subwarp = threadIdx.x / kThreadsPerRow;
  const int col = lane * 8;

  __shared__ float smem_dw[kRowsPerIter][kNormDim + 4];
  __shared__ bool is_last_block;

  float w[8], dw_local[8];
  load_bf16x8(weight + col, w);
#pragma unroll
  for (int i = 0; i < 8; ++i) dw_local[i] = 0.0f;

  for (int row = blockIdx.x * kRowsPerIter + subwarp; row < num_rows;
       row += gridDim.x * kRowsPerIter) {
    const int64_t off = int64_t(row) * kNormDim + col;
    const float rstd = inv_rms[row];
    float x[8], g[8], dy[8];
    load_bf16x8(input + off, x);
    load_bf16x8(gate + off, g);
    load_bf16x8(grad_out + off, dy);

    float norm_x[8], scaled_dy[8], dg_v[8];
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      norm_x[i] = x[i] * rstd;
      const float s = ptx_sigmoid_approx(g[i]);
      const float gs = dy[i] * s;
      scaled_dy[i] = gs * w[i];
      dot += norm_x[i] * scaled_dy[i];
      dw_local[i] += gs * norm_x[i];
      dg_v[i] = dy[i] * (norm_x[i] * w[i]) * (s * (1.0f - s));
    }
    const float mean_dot = subwarp16_sum(dot) * (1.0f / 128.0f);
    float dx_v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      dx_v[i] = rstd * (scaled_dy[i] - norm_x[i] * mean_dot);
    }
    store_bf16x8(dx + off, dx_v);
    store_bf16x8(dgate + off, dg_v);
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    smem_dw[subwarp][col + i] = dw_local[i];
  }
  __syncthreads();
  if (threadIdx.x < kNormDim) {
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < kRowsPerIter; ++r) {
      sum += smem_dw[r][threadIdx.x];
    }
    dw_partials[int64_t(blockIdx.x) * kNormDim + threadIdx.x] = sum;
  }

  if (gridDim.x == 1) {
    if (threadIdx.x < kNormDim) {
      dw_bf16[threadIdx.x] =
          __float2bfloat16_rn(dw_partials[threadIdx.x]);
    }
    return;
  }

  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const int prev = atomicAdd(&g_norm_bwd_retired_count, 1);
    is_last_block = (prev == static_cast<int>(gridDim.x) - 1);
  }
  __syncthreads();

  if (is_last_block) {
    if (threadIdx.x < kNormDim) {
      float total = 0.0f;
      for (int b = 0; b < static_cast<int>(gridDim.x); ++b) {
        total += dw_partials[int64_t(b) * kNormDim + threadIdx.x];
      }
      dw_bf16[threadIdx.x] = __float2bfloat16_rn(total);
    }
    if (threadIdx.x == 0) {
      g_norm_bwd_retired_count = 0;
    }
  }
}

void kda_gated_rms_norm_fwd(tvm::ffi::TensorView output,
                            tvm::ffi::TensorView inv_rms,
                            tvm::ffi::TensorView input,
                            tvm::ffi::TensorView gate,
                            tvm::ffi::TensorView weight, double eps) {
  for (auto t : {output, input, gate, weight}) require_bf16(t, "bf16_arg");
  require_f32(inv_rms, "inv_rms");
  for (auto t : {output, inv_rms, input, gate, weight}) {
    require_contiguous(t, "arg");
  }
  const int rows = static_cast<int>(input.size(0));
  require(input.ndim() == 2 && input.size(1) == kNormDim &&
              weight.size(0) == kNormDim && inv_rms.size(0) == rows,
          "kda_gated_rms_norm_fwd: expected [rows, 128]");
  const int blocks = (rows + kRowsPerNormBlock - 1) / kRowsPerNormBlock;
  gated_rms_norm_128_fwd_kernel<<<blocks, kNormBlockThreads, 0,
                                  stream_of(input)>>>(
      static_cast<const __nv_bfloat16*>(input.data_ptr()),
      static_cast<const __nv_bfloat16*>(gate.data_ptr()),
      static_cast<const __nv_bfloat16*>(weight.data_ptr()),
      static_cast<__nv_bfloat16*>(output.data_ptr()),
      static_cast<float*>(inv_rms.data_ptr()), rows, static_cast<float>(eps));
  check_launch("kda_gated_rms_norm_fwd");
}

void kda_gated_rms_norm_bwd(tvm::ffi::TensorView dx, tvm::ffi::TensorView dgate,
                            tvm::ffi::TensorView dw_bf16,
                            tvm::ffi::TensorView dw_partials,
                            tvm::ffi::TensorView input,
                            tvm::ffi::TensorView gate,
                            tvm::ffi::TensorView weight,
                            tvm::ffi::TensorView grad_out,
                            tvm::ffi::TensorView inv_rms) {
  for (auto t : {dx, dgate, dw_bf16, input, gate, weight, grad_out})
    require_bf16(t, "bf16_arg");
  require_f32(dw_partials, "dw_partials");
  require_f32(inv_rms, "inv_rms");
  for (auto t : {dx, dgate, dw_bf16, dw_partials, input, gate, weight, grad_out,
                 inv_rms}) {
    require_contiguous(t, "arg");
  }
  const int rows = static_cast<int>(input.size(0));
  require(dw_bf16.ndim() == 1 && dw_bf16.size(0) == kNormDim &&
              dw_partials.size(0) >= kMaxNormBwdBlocks &&
              dw_partials.size(1) == kNormDim,
          "kda_gated_rms_norm_bwd: expected dw_bf16 [128] & dw_partials [512, 128]");
  const int natural_blocks = (rows + kRowsPerNormBlock - 1) / kRowsPerNormBlock;
  const int blocks =
      natural_blocks < kMaxNormBwdBlocks ? natural_blocks : kMaxNormBwdBlocks;
  gated_rms_norm_128_bwd_kernel<<<blocks, kNormBlockThreads, 0,
                                  stream_of(input)>>>(
      static_cast<const __nv_bfloat16*>(input.data_ptr()),
      static_cast<const __nv_bfloat16*>(gate.data_ptr()),
      static_cast<const __nv_bfloat16*>(weight.data_ptr()),
      static_cast<const __nv_bfloat16*>(grad_out.data_ptr()),
      static_cast<const float*>(inv_rms.data_ptr()),
      static_cast<__nv_bfloat16*>(dx.data_ptr()),
      static_cast<__nv_bfloat16*>(dgate.data_ptr()),
      static_cast<__nv_bfloat16*>(dw_bf16.data_ptr()),
      static_cast<float*>(dw_partials.data_ptr()), rows);
  check_launch("kda_gated_rms_norm_bwd");
}

// ============================================================================
// 3. Vectorized Split-Half SiTUGLU ([rows, 2, F] / [rows, 2*F] -> [rows, F])
//    100% safe on arbitrary ragged token counts for routed experts!
// ============================================================================

__global__ __launch_bounds__(256) void situ_glu_split_fwd_kernel(
    const __nv_bfloat16* __restrict__ gate_up,  // [rows, 2 * F]
    __nv_bfloat16* __restrict__ out,            // [rows, F]
    int64_t num_rows, int F_vec8, float beta, float inv_beta,
    float linear_beta, float inv_linear_beta, int has_linear_beta) {
  const int col_vec = blockIdx.x * blockDim.x + threadIdx.x;
  if (col_vec >= F_vec8) return;
  const int F = F_vec8 * 8;
  for (int64_t row = int64_t(blockIdx.y) * blockDim.y + threadIdx.y;
       row < num_rows; row += int64_t(gridDim.y) * blockDim.y) {
    const __nv_bfloat16* row_ptr = gate_up + row * (2 * F) + col_vec * 8;
    float g[8], u[8], y[8];
    load_bf16x8(row_ptr, g);
    load_bf16x8(row_ptr + F, u);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      y[i] = situ_fwd_val(g[i], u[i], beta, inv_beta, linear_beta,
                          inv_linear_beta, has_linear_beta != 0);
    }
    store_bf16x8(out + row * F + col_vec * 8, y);
  }
}

__global__ __launch_bounds__(256) void situ_glu_split_bwd_kernel(
    const __nv_bfloat16* __restrict__ gate_up,   // [rows, 2 * F]
    const __nv_bfloat16* __restrict__ grad_out,  // [rows, F]
    __nv_bfloat16* __restrict__ dgate_up,        // [rows, 2 * F]
    int64_t num_rows, int F_vec8, float beta, float inv_beta,
    float linear_beta, float inv_linear_beta, int has_linear_beta) {
  const int col_vec = blockIdx.x * blockDim.x + threadIdx.x;
  if (col_vec >= F_vec8) return;
  const int F = F_vec8 * 8;
  for (int64_t row = int64_t(blockIdx.y) * blockDim.y + threadIdx.y;
       row < num_rows; row += int64_t(gridDim.y) * blockDim.y) {
    const int64_t gu_off = row * (2 * F) + col_vec * 8;
    const int64_t out_off = row * F + col_vec * 8;
    float g[8], u[8], dy[8], dg[8], du[8];
    load_bf16x8(gate_up + gu_off, g);
    load_bf16x8(gate_up + gu_off + F, u);
    load_bf16x8(grad_out + out_off, dy);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      situ_bwd_val(g[i], u[i], dy[i], beta, inv_beta, linear_beta,
                   inv_linear_beta, has_linear_beta != 0, dg[i], du[i]);
    }
    store_bf16x8(dgate_up + gu_off, dg);
    store_bf16x8(dgate_up + gu_off + F, du);
  }
}

void kda_situ_glu_fwd(tvm::ffi::TensorView out, tvm::ffi::TensorView gate_up,
                      double beta, double linear_beta, int has_linear_beta) {
  require_bf16(out, "out");
  require_bf16(gate_up, "gate_up");
  require_contiguous(out, "out");
  require_contiguous(gate_up, "gate_up");
  require(gate_up.ndim() == 2 && out.ndim() == 2 &&
              gate_up.size(0) == out.size(0) &&
              gate_up.size(1) == 2 * out.size(1) && out.size(1) % 8 == 0,
          "kda_situ_glu_fwd: expected [rows, 2*F] -> [rows, F] with F % 8 == 0");
  const int64_t rows = out.size(0);
  if (rows == 0) return;
  const int F_vec8 = static_cast<int>(out.size(1) / 8);
  const int tx = F_vec8 < 32 ? 16 : 32;
  const int ty = 256 / tx;
  const int gx = (F_vec8 + tx - 1) / tx;
  const int64_t raw_gy = (rows + ty - 1) / ty;
  const int gy = static_cast<int>(raw_gy < 65535 ? raw_gy : 65535);
  const float b = static_cast<float>(beta);
  const float lb = static_cast<float>(linear_beta);
  situ_glu_split_fwd_kernel<<<dim3(gx, gy), dim3(tx, ty), 0,
                              stream_of(gate_up)>>>(
      static_cast<const __nv_bfloat16*>(gate_up.data_ptr()),
      static_cast<__nv_bfloat16*>(out.data_ptr()), rows, F_vec8, b, 1.0f / b,
      lb, has_linear_beta ? (1.0f / lb) : 0.0f, has_linear_beta);
  check_launch("kda_situ_glu_fwd");
}

void kda_situ_glu_bwd(tvm::ffi::TensorView dgate_up,
                      tvm::ffi::TensorView gate_up,
                      tvm::ffi::TensorView grad_out, double beta,
                      double linear_beta, int has_linear_beta) {
  require_bf16(dgate_up, "dgate_up");
  require_bf16(gate_up, "gate_up");
  require_bf16(grad_out, "grad_out");
  for (auto t : {dgate_up, gate_up, grad_out}) require_contiguous(t, "arg");
  const int64_t rows = grad_out.size(0);
  if (rows == 0) return;
  const int F_vec8 = static_cast<int>(grad_out.size(1) / 8);
  const int tx = F_vec8 < 32 ? 16 : 32;
  const int ty = 256 / tx;
  const int gx = (F_vec8 + tx - 1) / tx;
  const int64_t raw_gy = (rows + ty - 1) / ty;
  const int gy = static_cast<int>(raw_gy < 65535 ? raw_gy : 65535);
  const float b = static_cast<float>(beta);
  const float lb = static_cast<float>(linear_beta);
  situ_glu_split_bwd_kernel<<<dim3(gx, gy), dim3(tx, ty), 0,
                              stream_of(gate_up)>>>(
      static_cast<const __nv_bfloat16*>(gate_up.data_ptr()),
      static_cast<const __nv_bfloat16*>(grad_out.data_ptr()),
      static_cast<__nv_bfloat16*>(dgate_up.data_ptr()), rows, F_vec8, b,
      1.0f / b, lb, has_linear_beta ? (1.0f / lb) : 0.0f, has_linear_beta);
  check_launch("kda_situ_glu_bwd");
}

}  // namespace kda_moe_csrc

TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_short_conv_fwd,
                              kda_moe_csrc::kda_short_conv_fwd);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_short_conv_bwd,
                              kda_moe_csrc::kda_short_conv_bwd);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_gated_rms_norm_fwd,
                              kda_moe_csrc::kda_gated_rms_norm_fwd);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_gated_rms_norm_bwd,
                              kda_moe_csrc::kda_gated_rms_norm_bwd);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_situ_glu_fwd, kda_moe_csrc::kda_situ_glu_fwd);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_situ_glu_bwd, kda_moe_csrc::kda_situ_glu_bwd);
