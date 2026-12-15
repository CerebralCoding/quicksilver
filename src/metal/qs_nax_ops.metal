// Quicksilver Metal 4.0 NAX (Apple Silicon M5 / Apple9+ MPP) Tiled Matrix Kernels.
// Compiled lazily ONLY when `dev.info.supportsNax()` is true (macOS 26+ / Metal 4.0).
// Bit-for-bit deterministic: fixed K-dimension reduction order, zero float atomics.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

typedef bfloat bfloat16_t;

struct QsGemmParams {
    uint M;
    uint N;
    uint K;
    uint _pad;
};

// ---------------------------------------------------------------------------
// 1. Hardware-Accelerated NAX Tiled BF16 GEMM (`qs_bf16_gemm_nt_nax`)
//    Y[M, N] = X[M, K] @ W[N, K]^T
//    Tile: BM = 64, BN = 64, 4 simdgroups (128 threads/threadgroup).
//    Grid: (ceil(M / 64), ceil(N / 64), 1), TG: (128, 1, 1).
// ---------------------------------------------------------------------------
kernel void qs_bf16_gemm_nt_nax(
    device bfloat16_t* x       [[buffer(0)]], // [M, K]
    device bfloat16_t* w       [[buffer(1)]], // [N, K]
    device bfloat16_t* y       [[buffer(2)]], // [M, N]
    constant QsGemmParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]]) {
    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);
    const int m0 = int(tgid.x) * 64;
    const int n0 = int(tgid.y) * 64;
    if (m0 >= M || n0 >= N) return;

    const int m_len = min(64, M - m0);
    const int n_len = min(64, N - n0);

    // Note: metal::tensor dextents<int32_t, 2>(dim0, dim1) has dim0 = innermost (stride 1), dim1 = rows.
    auto tA = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        x + size_t(m0) * size_t(K),
        dextents<int32_t, 2>(K, m_len),
        array<int32_t, 2>({1, K}));
    auto tB = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        w + size_t(n0) * size_t(K),
        dextents<int32_t, 2>(K, n_len),
        array<int32_t, 2>({1, K}));

    constexpr auto desc = matmul2d_descriptor(
        64,
        64,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, cT);

    if (m_len == 64 && n_len == 64) {
        auto dT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), bfloat16_t>();
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                dT[i] = bfloat16_t(cT[i]);
            }
        }
        auto tC = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
            y + size_t(m0) * size_t(N) + size_t(n0),
            dextents<int32_t, 2>(64, 64),
            array<int32_t, 2>({1, N}));
        dT.store(tC);
    } else {
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                const auto ids = cT.get_multidimensional_index(i);
                const int col = int(ids[0]);
                const int row = int(ids[1]);
                if (row < m_len && col < n_len) {
                    y[size_t(m0 + row) * size_t(N) + size_t(n0 + col)] = bfloat16_t(cT[i]);
                }
            }
        }
    }
}
