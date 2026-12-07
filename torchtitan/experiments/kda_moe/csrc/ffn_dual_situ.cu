// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "common.cuh"

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/default_epilogue.hpp"
#include "cutlass/epilogue/fusion/operations.hpp"
#include "cutlass/epilogue/fusion/sm100_callbacks_tma_warpspecialized.hpp"
#include "cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp"
#include "cutlass/epilogue/fusion/sm90_visitor_load_tma_warpspecialized.hpp"
#include "cutlass/epilogue/fusion/sm90_visitor_store_tma_warpspecialized.hpp"
#include "cutlass/epilogue/fusion/sm90_visitor_tma_warpspecialized.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)

namespace kda_moe_csrc {

// Custom FusionOperation tag for full-TMA Dual-In / Dual-Out W2_DGRAD + dSiTUGLU:
//   Inputs : dh = Acc (TMEM), gate = C (TMA), up = AuxLoad (TMA)
//   Outputs: dgate = D (TMA), dup = AuxStore (TMA)
struct FusionOpW2DgradDSiTUGLU : cutlass::epilogue::fusion::FusionOperation {
  using ElementOutput = cutlass::bfloat16_t;
  using ElementCompute = float;
  using ElementSource = cutlass::bfloat16_t;
  static constexpr bool IsSourceSupported = true;
  using ElementAux = cutlass::bfloat16_t;
  using GmemLayoutTagAux = cutlass::layout::RowMajor;
  static constexpr int AlignmentAux = 8;
};

// Root visitor node wrapping CUTLASS's TMA-backed Sm90AuxStore<StagesD, ...>:
//   Evaluates dSiTUGLU(gate, up, dh) once in registers using 1-instruction
//   PTX MUFU tanh.approx / ex2.approx, stages dup through swizzled SMEM + TMA
//   via AuxStoreNode, and returns dgate for CUTLASS's primary TMA D store!
template <class AuxStoreNode>
struct Sm100DSiTUGLUTmaDualOutNode {
  using ElementOut = cutlass::bfloat16_t;
  using SharedStorage = typename AuxStoreNode::SharedStorage;

  struct Arguments {
    typename AuxStoreNode::Arguments aux_store_args{};
    float beta = 4.0f;
    float inv_beta = 0.25f;
    float linear_beta = 25.0f;
    float inv_linear_beta = 0.04f;
    int has_linear_beta = 1;
  };

  struct Params {
    typename AuxStoreNode::Params aux_store_params;
    float beta;
    float inv_beta;
    float linear_beta;
    float inv_linear_beta;
    int has_linear_beta;
  };

  template <class ProblemShape>
  static constexpr Params to_underlying_arguments(
      ProblemShape const& problem_shape, Arguments const& args,
      void* workspace) {
    return Params{
        AuxStoreNode::to_underlying_arguments(
            problem_shape, args.aux_store_args, workspace),
        args.beta,
        args.inv_beta,
        args.linear_beta,
        args.inv_linear_beta,
        args.has_linear_beta,
    };
  }

  template <class ProblemShape>
  static bool can_implement(ProblemShape const& problem_shape,
                            Arguments const& args) {
    return AuxStoreNode::can_implement(problem_shape, args.aux_store_args);
  }

  template <class ProblemShape>
  static size_t get_workspace_size(ProblemShape const& problem_shape,
                                   Arguments const& args) {
    return AuxStoreNode::get_workspace_size(problem_shape, args.aux_store_args);
  }

  template <class ProblemShape>
  static cutlass::Status initialize_workspace(
      ProblemShape const& problem_shape, Arguments const& args, void* workspace,
      cudaStream_t stream, cutlass::CudaHostAdapter* cuda_adapter = nullptr) {
    return AuxStoreNode::initialize_workspace(
        problem_shape, args.aux_store_args, workspace, stream, cuda_adapter);
  }

  AuxStoreNode aux_store;
  Params const* params_ptr = nullptr;

  CUTLASS_HOST_DEVICE Sm100DSiTUGLUTmaDualOutNode() {}

  CUTLASS_HOST_DEVICE Sm100DSiTUGLUTmaDualOutNode(
      Params const& params, SharedStorage const& shared_storage)
      : aux_store(params.aux_store_params, shared_storage),
        params_ptr(&params) {}

  CUTLASS_DEVICE bool is_producer_load_needed() const { return false; }
  CUTLASS_DEVICE bool is_C_load_needed() const { return false; }

  template <class... Args>
  CUTLASS_DEVICE auto get_producer_load_callbacks(
      cutlass::epilogue::fusion::ProducerLoadArgs<Args...> const& args) {
    return aux_store.get_producer_load_callbacks(args);
  }

  template <class InnerCallbacks>
  struct ConsumerStoreCallbacks : InnerCallbacks {
    CUTLASS_DEVICE ConsumerStoreCallbacks(InnerCallbacks&& inner,
                                          Params const* params_ptr)
        : InnerCallbacks(cute::forward<InnerCallbacks>(inner)),
          params_ptr(params_ptr) {}

    Params const* params_ptr;

    template <typename ElementAccumulator, typename ElementGate,
              typename ElementUp, int FragmentSize>
    CUTLASS_DEVICE cutlass::Array<ElementOut, FragmentSize> visit(
        cutlass::Array<ElementAccumulator, FragmentSize> const& frg_acc,
        int epi_v, int epi_m, int epi_n,
        cutlass::Array<ElementAccumulator, FragmentSize> const& frg_dh,
        cutlass::Array<ElementGate, FragmentSize> const& frg_gate,
        cutlass::Array<ElementUp, FragmentSize> const& frg_up) {
      cutlass::NumericArrayConverter<
          float, ElementGate, FragmentSize,
          cutlass::FloatRoundStyle::round_to_nearest>
          conv_gate;
      cutlass::NumericArrayConverter<
          float, ElementUp, FragmentSize,
          cutlass::FloatRoundStyle::round_to_nearest>
          conv_up;
      cutlass::NumericArrayConverter<
          ElementOut, float, FragmentSize,
          cutlass::FloatRoundStyle::round_to_nearest>
          conv_out;

      const auto g_f32 = conv_gate(frg_gate);
      const auto u_f32 = conv_up(frg_up);
      cutlass::Array<float, FragmentSize> dg_f32;
      cutlass::Array<float, FragmentSize> du_f32;

      const float beta = params_ptr->beta;
      const float inv_beta = params_ptr->inv_beta;
      const float lbeta = params_ptr->linear_beta;
      const float inv_lbeta = params_ptr->inv_linear_beta;
      const bool has_lb = (params_ptr->has_linear_beta != 0);

      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < FragmentSize; ++i) {
        const float dh_bf16 = __bfloat162float(
            __float2bfloat16_rn(static_cast<float>(frg_dh[i])));
        situ_bwd_val(g_f32[i], u_f32[i], dh_bf16, beta, inv_beta, lbeta,
                     inv_lbeta, has_lb, dg_f32[i], du_f32[i]);
      }

      InnerCallbacks::visit(frg_acc, epi_v, epi_m, epi_n, du_f32);
      return conv_out(dg_f32);
    }
  };

  template <bool ReferenceSrc, class... Args>
  CUTLASS_DEVICE auto get_consumer_store_callbacks(
      cutlass::epilogue::fusion::ConsumerStoreArgs<Args...> const& args) {
    auto inner = aux_store.template get_consumer_store_callbacks<ReferenceSrc>(args);
    return ConsumerStoreCallbacks<decltype(inner)>(cute::move(inner), params_ptr);
  }
};

}  // namespace kda_moe_csrc

namespace cutlass::epilogue::fusion {

template <int StagesC, int StagesD, int FragmentSize, bool ReuseSmemC,
          bool DelayTmaStore, class CtaTileShape_MNK, class EpilogueTile_MN>
struct FusionCallbacks<
    epilogue::Sm90TmaWarpSpecialized<StagesC, StagesD, FragmentSize, ReuseSmemC,
                                     DelayTmaStore>,
    kda_moe_csrc::FusionOpW2DgradDSiTUGLU, CtaTileShape_MNK, EpilogueTile_MN>
    : Sm90EVT<
          kda_moe_csrc::Sm100DSiTUGLUTmaDualOutNode<Sm90AuxStore<
              StagesD, EpilogueTile_MN, cutlass::bfloat16_t,
              cutlass::FloatRoundStyle::round_to_nearest,
              cute::Stride<int64_t, cute::_1, int64_t>,
              decltype(epilogue::collective::detail::
                           sm100_get_epilogue_smem_swizzle_layout_atom<
                               cute::Stride<int64_t, cute::_1, int64_t>,
                               cutlass::bfloat16_t, EpilogueTile_MN>()),
              cute::AutoVectorizingCopyWithAssumedAlignment<128>, 8, false>>,
          Sm90AccFetch, Sm90SrcFetch<cutlass::bfloat16_t>,
          Sm90AuxLoad<
              StagesC, EpilogueTile_MN, cutlass::bfloat16_t,
              cute::Stride<int64_t, cute::_1, int64_t>,
              decltype(epilogue::collective::detail::
                           sm100_get_epilogue_smem_swizzle_layout_atom<
                               cute::Stride<int64_t, cute::_1, int64_t>,
                               cutlass::bfloat16_t, EpilogueTile_MN>()),
              cute::AutoVectorizingCopyWithAssumedAlignment<128>, 8, false>> {
  using ElementAux = cutlass::bfloat16_t;
  using StrideAux = cute::Stride<int64_t, cute::_1, int64_t>;
  using SmemLayoutAtomAux =
      decltype(epilogue::collective::detail::
                   sm100_get_epilogue_smem_swizzle_layout_atom<
                       StrideAux, ElementAux, EpilogueTile_MN>());
  using CopyOp = cute::AutoVectorizingCopyWithAssumedAlignment<128>;
  using AuxLoadUp = Sm90AuxLoad<StagesC, EpilogueTile_MN, ElementAux, StrideAux,
                                SmemLayoutAtomAux, CopyOp, 8, false>;
  using AuxStoreDup =
      Sm90AuxStore<StagesD, EpilogueTile_MN, ElementAux,
                   cutlass::FloatRoundStyle::round_to_nearest, StrideAux,
                   SmemLayoutAtomAux, CopyOp, 8, false>;
  using Impl =
      Sm90EVT<kda_moe_csrc::Sm100DSiTUGLUTmaDualOutNode<AuxStoreDup>,
              Sm90AccFetch, Sm90SrcFetch<ElementAux>, AuxLoadUp>;
  using Operation = kda_moe_csrc::FusionOpW2DgradDSiTUGLU;
  using Arguments = typename Impl::Arguments;
  using Impl::Impl;
};

}  // namespace cutlass::epilogue::fusion

namespace kda_moe_csrc {

using namespace cute;

template <bool Use2SmLargeTile>
struct Sm100W2DgradDSiTURunner {
  using Element = cutlass::bfloat16_t;
  using ElementAccumulator = float;
  using ElementCompute = float;

  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::RowMajor;
  using LayoutC = cutlass::layout::RowMajor;
  using LayoutD = cutlass::layout::RowMajor;

  // 2-SM cooperative MMA with Shape<_256, _128, _64> keeps epilogue sub-tile
  // 128x32 so 4 TMA epilogue buffers carve out only ~80 KB SMEM (5 mainloop stages!):
  using ClusterShapeMNK = cute::conditional_t<
      Use2SmLargeTile, Shape<_2, _1, _1>, Shape<_1, _1, _1>>;
  using MmaTileMNK = cute::conditional_t<
      Use2SmLargeTile, Shape<_256, _128, _64>, Shape<_128, _128, _64>>;
  using MainloopSchedule = cute::conditional_t<
      Use2SmLargeTile, cutlass::gemm::KernelTmaWarpSpecialized2SmSm100,
      cutlass::gemm::KernelTmaWarpSpecialized1SmSm100>;
  using EpilogueSchedule = cute::conditional_t<
      Use2SmLargeTile, cutlass::epilogue::TmaWarpSpecialized2Sm,
      cutlass::epilogue::TmaWarpSpecialized1Sm>;

  static constexpr int Alignment = 8;

  using CollectiveEpilogue =
      typename cutlass::epilogue::collective::CollectiveBuilder<
          cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, MmaTileMNK,
          ClusterShapeMNK, cutlass::epilogue::collective::EpilogueTileAuto,
          ElementAccumulator, ElementCompute, Element, LayoutC, Alignment,
          Element, LayoutD, Alignment, EpilogueSchedule,
          FusionOpW2DgradDSiTUGLU>::CollectiveOp;

  using CollectiveMainloop =
      typename cutlass::gemm::collective::CollectiveBuilder<
          cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, Element,
          LayoutA, Alignment, Element, LayoutB, Alignment, ElementAccumulator,
          MmaTileMNK, ClusterShapeMNK,
          cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
              sizeof(typename CollectiveEpilogue::SharedStorage))>,
          MainloopSchedule>::CollectiveOp;

  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
      Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

  static void run(Element* dgate_up_ptr, const Element* grad_out_ptr,
                  const Element* w2_ptr, const Element* gate_up_ptr, int M,
                  int N, int K, float beta, float linear_beta,
                  int has_linear_beta, int device_id, cudaStream_t stream) {
    typename Gemm::GemmKernel::ProblemShape problem_shape{M, N, K, 1};
    using StrideA = typename Gemm::GemmKernel::StrideA;
    using StrideB = typename Gemm::GemmKernel::StrideB;
    using StrideC = typename Gemm::GemmKernel::StrideC;
    using StrideD = typename Gemm::GemmKernel::StrideD;

    StrideA stride_A =
        cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(M, K, 1));
    StrideB stride_B =
        cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(N, K, 1));
    StrideC stride_gu{int64_t(2) * N, cute::_1{}, int64_t(0)};
    StrideD stride_dgu{int64_t(2) * N, cute::_1{}, int64_t(0)};

    static int cached_sm_counts[16] = {0};
    if (device_id >= 0 && device_id < 16 && cached_sm_counts[device_id] == 0) {
      cached_sm_counts[device_id] =
          cutlass::KernelHardwareInfo::query_device_multiprocessor_count(
              device_id);
    }
    cutlass::KernelHardwareInfo hw_info;
    hw_info.device_id = device_id;
    hw_info.sm_count =
        (device_id >= 0 && device_id < 16) ? cached_sm_counts[device_id] : 0;

    using EVTArgs = typename CollectiveEpilogue::FusionCallbacks::Arguments;
    EVTArgs evt_args{
        {},                                      // AccFetch (dh)
        {},                                      // SrcFetch (gate = C)
        {gate_up_ptr + N, Element(0), stride_gu}, // AuxLoadUp (up = gate_up + N)
        {{dgate_up_ptr + N, stride_dgu},
         beta,
         1.0f / beta,
         linear_beta,
         has_linear_beta ? (1.0f / linear_beta) : 0.0f,
         has_linear_beta}
    };

    typename Gemm::Arguments arguments{
        cutlass::gemm::GemmUniversalMode::kGemm,
        problem_shape,
        {grad_out_ptr, stride_A, w2_ptr, stride_B},
        {evt_args, gate_up_ptr, stride_gu, dgate_up_ptr, stride_dgu},
        hw_info};
    arguments.scheduler.max_swizzle_size = 8;

    Gemm gemm;
    require(gemm.can_implement(arguments) == cutlass::Status::kSuccess,
            "kda_w2_dgrad_dsitu: CUTLASS Sm100 cannot implement problem");
    require(gemm.get_workspace_size(arguments) == 0,
            "kda_w2_dgrad_dsitu: unexpected workspace requirement");
    require(gemm.initialize(arguments, nullptr, stream) ==
                cutlass::Status::kSuccess,
            "kda_w2_dgrad_dsitu: CUTLASS Sm100 initialize failed");
    require(gemm.run(stream) == cutlass::Status::kSuccess,
            "kda_w2_dgrad_dsitu: CUTLASS Sm100 run failed");
  }
};

}  // namespace kda_moe_csrc

#endif  // CUTLASS_ARCH_MMA_SM100_SUPPORTED

namespace kda_moe_csrc {

void kda_w2_dgrad_dsitu(tvm::ffi::TensorView dgate_up,
                        tvm::ffi::TensorView grad_out, tvm::ffi::TensorView w2,
                        tvm::ffi::TensorView gate_up, double beta,
                        double linear_beta, int has_linear_beta) {
#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)
  for (auto t : {dgate_up, grad_out, w2, gate_up}) {
    require_bf16(t, "bf16_arg");
    require_contiguous(t, "contig_arg");
  }
  require(grad_out.ndim() == 2 && w2.ndim() == 2 && gate_up.ndim() == 2 &&
              dgate_up.ndim() == 2,
          "kda_w2_dgrad_dsitu: expected 2D views");
  const int M = static_cast<int>(grad_out.size(0));
  const int K = static_cast<int>(grad_out.size(1));
  const int N = static_cast<int>(w2.size(1));
  require(w2.size(0) == K && gate_up.size(0) == M && gate_up.size(1) == 2 * N &&
              dgate_up.size(0) == M && dgate_up.size(1) == 2 * N,
          "kda_w2_dgrad_dsitu: shape mismatch");
  require(K % 8 == 0 && N % 8 == 0,
          "kda_w2_dgrad_dsitu: K and N must be multiples of 8");
  if (M == 0) return;

  cudaStream_t stream = stream_of(grad_out);
  const int dev = grad_out.device().device_id;
  auto* dgu_ptr = static_cast<cutlass::bfloat16_t*>(dgate_up.data_ptr());
  const auto* grad_out_ptr =
      static_cast<const cutlass::bfloat16_t*>(grad_out.data_ptr());
  const auto* w2_ptr = static_cast<const cutlass::bfloat16_t*>(w2.data_ptr());
  const auto* gu_ptr =
      static_cast<const cutlass::bfloat16_t*>(gate_up.data_ptr());

  if (M >= 512 && N >= 512) {
    Sm100W2DgradDSiTURunner<true>::run(
        dgu_ptr, grad_out_ptr, w2_ptr, gu_ptr, M, N, K,
        static_cast<float>(beta), static_cast<float>(linear_beta),
        has_linear_beta, dev, stream);
  } else {
    Sm100W2DgradDSiTURunner<false>::run(
        dgu_ptr, grad_out_ptr, w2_ptr, gu_ptr, M, N, K,
        static_cast<float>(beta), static_cast<float>(linear_beta),
        has_linear_beta, dev, stream);
  }
  check_launch("kda_w2_dgrad_dsitu");
#else
  throw std::runtime_error(
      "kda_w2_dgrad_dsitu requires CUTLASS_ARCH_MMA_SM100_SUPPORTED");
#endif
}

}  // namespace kda_moe_csrc

TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_w2_dgrad_dsitu,
                              kda_moe_csrc::kda_w2_dgrad_dsitu);
