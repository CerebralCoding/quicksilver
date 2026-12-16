// Exact MLX NAX BF16 Thin GEMM Kernels for Quicksilver (`MathOrder.mlx` 0-ULP bit-exact parity).
// Ported from Apple MLX `steel/gemm/kernels/steel_gemm_thin_nax.h` (Copyright (c) 2024-2026 Apple Inc., MIT License).
//
// Standalone compact MSL 4.0 family source — zero shared-tile/loop boilerplate so cold compile is minimal.
// Compiled lazily with `MTLMathModeSafe` (`.precise`) ONLY when `dev.info.supportsNax()` is true.
//
// Entrypoints (8 total):
//   - qs_mlx_gemm_thin_nax_nn_sn1_bf16      (UM=2, UN=2, SM=1, SN=1, KS=4, BK=64, NN, general)
//   - qs_mlx_gemm_thin_nax_nt_sn1_bf16      (UM=2, UN=2, SM=1, SN=1, KS=4, BK=64, NT, general)
//   - qs_mlx_gemm_thin_nax_nn_sn2_bf16      (UM=2, UN=2, SM=1, SN=2, KS=2, BK=64, NN, general)
//   - qs_mlx_gemm_thin_nax_nt_sn2_bf16      (UM=2, UN=2, SM=1, SN=2, KS=2, BK=64, NT, general)
//   - qs_mlx_gemm_thin_nax_nn_sn1_ank_bf16  (aligned_nk: M>=32, N%32==0, K%256==0, zero dynamic_extent)
//   - qs_mlx_gemm_thin_nax_nt_sn1_ank_bf16  (aligned_nk: M>=32, N%32==0, K%256==0, zero dynamic_extent)
//   - qs_mlx_gemm_thin_nax_nn_sn2_ank_bf16  (aligned_nk: M>=32, N%64==0, K%128==0, zero dynamic_extent)
//   - qs_mlx_gemm_thin_nax_nt_sn2_ank_bf16  (aligned_nk: M>=32, N%64==0, K%128==0, zero dynamic_extent)

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

#define QS_STEEL_PRAGMA_UNROLL _Pragma("clang loop unroll(full)")

#define QS_INSTANTIATE_KERNEL(name, func, ...) \
  template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;

struct QsMlxGemmParams {
  int M;
  int N;
  int K;

  int lda;
  int ldb;
  int ldd;

  int tiles_n;
  int tiles_m;

  int64_t batch_stride_a;
  int64_t batch_stride_b;
  int64_t batch_stride_d;

  int swizzle_log;
  int gemm_k_iterations_aligned;

  int batch_ndim;
  int _pad;
};

template <
    typename T,
    int UM,
    int UN,
    int SM,
    int SN,
    int KS,
    bool transpose_b,
    bool aligned_nk>
[[kernel, max_total_threads_per_threadgroup(SM * SN * KS * 32)]] void
qs_mlx_gemm_thin_nax_impl(
    const device T* A [[buffer(0)]],
    const device T* B [[buffer(1)]],
    device T* D [[buffer(2)]],
    const constant QsMlxGemmParams* params [[buffer(3)]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using tensor_t = metal::tensor<device T, extents_t, metal::tensor_inline>;

  constexpr int TSM = 16 * UM;
  constexpr int TSN = 16 * UN;
  constexpr int BK = 64;

  const int M = params->M;
  const int N = params->N;
  const int K = params->K;
  const int lda = params->lda;
  const int ldb = params->ldb;

  const bool align_M = (M % TSM) == 0;
  const bool align_N = aligned_nk ? true : ((N % (TSN * SN)) == 0);
  const bool align_K = aligned_nk ? true : ((K % BK) == 0);

  // Threadgroups go along M first, so groups that run together share B.
  const int tgp = int(tid.x);
  const int tile_m = tgp % params->tiles_m;
  const int tile_n = tgp / params->tiles_m;

  const int k_group = int(simd_group_id) / (SM * SN);
  const int sg = int(simd_group_id) % (SM * SN);
  int m_off = (tile_m * SM + sg % SM) * TSM;
  int n_off = (tile_n * SN + sg / SM) * TSN;

  // A block at the edge moves back inside if the matrix is large enough. It
  // then writes again some outputs of a neighbor block, with equal values.
  const bool active = aligned_nk ? true : ((align_M || m_off < M) && (align_N || n_off < N));
  if (!align_M && m_off + TSM > M && M >= TSM) {
    m_off = M - TSM;
  }
  if constexpr (!aligned_nk) {
    if (!align_N && n_off + TSN > N && N >= TSN) {
      n_off = N - TSN;
    }
  }
  const bool inside = aligned_nk
      ? true
      : ((align_M || m_off + TSM <= M) && (align_N || n_off + TSN <= N));
  const int rows = active ? M - m_off : 0;
  const int cols = active ? N - n_off : 0;

  A += int64_t(m_off) * lda;
  B += transpose_b ? int64_t(n_off) * ldb : int64_t(n_off);
  D += int64_t(m_off) * params->ldd + n_off;

  tensor_t tA((device T*)A, extents_t(K, rows), strides_t{1, lda});
  tensor_t tB(
      (device T*)B,
      transpose_b ? extents_t(K, cols) : extents_t(cols, K),
      strides_t{1, ldb});

  auto a_chunk = [&](int k) { return tA.template slice<BK, TSM>(k, 0); };
  auto b_chunk = [&](int k) {
    if constexpr (transpose_b) {
      return tB.template slice<BK, TSN>(k, 0);
    } else {
      return tB.template slice<TSN, BK>(0, k);
    }
  };
  auto b_tail = [&](int k) {
    if constexpr (transpose_b) {
      return tB.template slice<metal::dynamic_extent, TSN>(k, 0);
    } else {
      return tB.template slice<TSN, metal::dynamic_extent>(0, k);
    }
  };
  using a_chunk_t = decltype(a_chunk(0));
  using b_chunk_t = decltype(b_chunk(0));

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      TSM,
      TSN,
      BK,
      false,
      transpose_b,
      true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

  auto Dacc = op.template get_destination_cooperative_tensor<
      a_chunk_t,
      b_chunk_t,
      float>();
  QS_STEEL_PRAGMA_UNROLL
  for (uint16_t i = 0; i < Dacc.get_capacity(); i++) {
    Dacc[i] = 0.0f;
  }
  auto Areg = op.template get_left_input_cooperative_tensor<T, T, float>();

  const int k_iters = params->gemm_k_iterations_aligned;
  for (int it = 0; it < k_iters; it++) {
    if ((it & 3) == 0) {
      threadgroup_barrier(mem_flags::mem_none);
    }
    const int k = (it * KS + k_group) * BK;
    if constexpr (aligned_nk) {
      auto a = a_chunk(k);
      Areg.load(a);
      auto b = b_chunk(k);
      op.run(Areg, b, Dacc);
    } else {
      if (!active || k >= K) {
        continue;
      }
      if (inside && (align_K || k + BK <= K)) {
        auto a = a_chunk(k);
        Areg.load(a);
        auto b = b_chunk(k);
        op.run(Areg, b, Dacc);
      } else if (inside) {
        auto a = tA.template slice<metal::dynamic_extent, TSM>(k, 0);
        auto b = b_tail(k);
        op.run(a, b, Dacc);
      } else {
        const int kk = min(BK, K - k);
        tensor_t vA((device T*)A + k, extents_t(kk, rows), strides_t{1, lda});
        tensor_t vB(
            (device T*)B + (transpose_b ? int64_t(k) : int64_t(k) * ldb),
            transpose_b ? extents_t(kk, cols) : extents_t(cols, kk),
            strides_t{1, ldb});
        op.run(vA, vB, Dacc);
      }
    }
  }

  if constexpr (KS > 1) {
    using tg_tensor_t =
        metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;
    constexpr int kBlockSize = TSM * TSN;
    static_assert(
        (KS - 1) * SM * SN * kBlockSize <= 4096,
        "Partial sums need more than 16 KB of threadgroup memory");
    threadgroup float partials[(KS - 1) * SM * SN * kBlockSize];

    if (active && k_group > 0) {
      tg_tensor_t tP(
          partials + ((k_group - 1) * SM * SN + sg) * kBlockSize,
          extents_t(TSN, TSM),
          strides_t{1, TSN});
      Dacc.store(tP);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active && k_group == 0) {
      for (int g = 0; g < KS - 1; g++) {
        tg_tensor_t tP(
            partials + (g * SM * SN + sg) * kBlockSize,
            extents_t(TSN, TSM),
            strides_t{1, TSN});
        auto part = op.template get_destination_cooperative_tensor<
            a_chunk_t,
            b_chunk_t,
            float>();
        part.load(tP);
        QS_STEEL_PRAGMA_UNROLL
        for (uint16_t i = 0; i < Dacc.get_capacity(); i++) {
          Dacc[i] += part[i];
        }
      }
    }
  }
  if (k_group != 0 || !active) {
    return;
  }

  auto Dout =
      op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, T>();
  QS_STEEL_PRAGMA_UNROLL
  for (uint16_t i = 0; i < Dacc.get_capacity(); i++) {
    Dout[i] = static_cast<T>(Dacc[i]);
  }

  tensor_t tD(D, extents_t(cols, rows), strides_t{1, params->ldd});
  if constexpr (aligned_nk) {
    auto d = tD.template slice<TSN, TSM>(0, 0);
    Dout.store(d);
  } else if (inside) {
    auto d = tD.template slice<TSN, TSM>(0, 0);
    Dout.store(d);
  } else {
    Dout.store(tD);
  }
}

QS_INSTANTIATE_KERNEL("qs_mlx_gemm_thin_nax_nn_sn1_bf16", qs_mlx_gemm_thin_nax_impl, bfloat, 2, 2, 1, 1, 4, false, false)
QS_INSTANTIATE_KERNEL("qs_mlx_gemm_thin_nax_nt_sn1_bf16", qs_mlx_gemm_thin_nax_impl, bfloat, 2, 2, 1, 1, 4, true, false)
QS_INSTANTIATE_KERNEL("qs_mlx_gemm_thin_nax_nn_sn2_bf16", qs_mlx_gemm_thin_nax_impl, bfloat, 2, 2, 1, 2, 2, false, false)
QS_INSTANTIATE_KERNEL("qs_mlx_gemm_thin_nax_nt_sn2_bf16", qs_mlx_gemm_thin_nax_impl, bfloat, 2, 2, 1, 2, 2, true, false)
QS_INSTANTIATE_KERNEL("qs_mlx_gemm_thin_nax_nn_sn1_ank_bf16", qs_mlx_gemm_thin_nax_impl, bfloat, 2, 2, 1, 1, 4, false, true)
QS_INSTANTIATE_KERNEL("qs_mlx_gemm_thin_nax_nt_sn1_ank_bf16", qs_mlx_gemm_thin_nax_impl, bfloat, 2, 2, 1, 1, 4, true, true)
QS_INSTANTIATE_KERNEL("qs_mlx_gemm_thin_nax_nn_sn2_ank_bf16", qs_mlx_gemm_thin_nax_impl, bfloat, 2, 2, 1, 2, 2, false, true)
QS_INSTANTIATE_KERNEL("qs_mlx_gemm_thin_nax_nt_sn2_ank_bf16", qs_mlx_gemm_thin_nax_impl, bfloat, 2, 2, 1, 2, 2, true, true)
