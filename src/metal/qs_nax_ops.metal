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

// ---------------------------------------------------------------------------
// 2. Hardware-Accelerated NAX Tiled Affine Q4-G64 GEMM (`qs_q4_g64_gemm_nax_bf16`)
//    Y[M, N] = X[M, K] @ dequant(W_q[N, K/8], scales[N, K/64], biases[N, K/64])^T
//    Tile: BM = 64, BN = 64, BK = 64 (exact 1 group_size=64 block per K-step),
//    4 simdgroups (128 threads/TG), 8 KiB TG mem -> max occupancy + 64x weight reuse!
//    Grid: (ceil(M / 64), ceil(N / 64), 1), TG: (128, 1, 1).
// ---------------------------------------------------------------------------
kernel void qs_q4_g64_gemm_nax_bf16(
    device bfloat16_t* x            [[buffer(0)]], // [M, K]
    const device uint* w_q          [[buffer(1)]], // [N, K/8]
    const device bfloat16_t* scales [[buffer(2)]], // [N, K/64]
    const device bfloat16_t* biases [[buffer(3)]], // [N, K/64]
    device bfloat16_t* y            [[buffer(4)]], // [M, N]
    constant QsGemmParams& p        [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]) {
    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);
    const int m0 = int(tgid.x) * 64;
    const int n0 = int(tgid.y) * 64;
    if (m0 >= M || n0 >= N) return;

    const int m_len = min(64, M - m0);
    const int n_len = min(64, N - n0);
    const int ng64 = K >> 6;
    const int k_words = K >> 3;

    threadgroup bfloat16_t smB[2][64 * 64];

    constexpr auto desc = matmul2d_descriptor(
        64,
        64,
        64,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA0 = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        x + size_t(m0) * size_t(K),
        dextents<int32_t, 2>(64, m_len),
        array<int32_t, 2>({1, K}));
    auto tB0 = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        smB[0],
        dextents<int32_t, 2>(64, 64),
        array<int32_t, 2>({1, 64}));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    const uint row_b = tid >> 1;      // 0..63
    const uint half_idx = tid & 1u;   // 0..1 (32 elements = 4 uint32 words)
    const int gn = n0 + int(row_b);
    const bool valid_n = (gn < N);
    const bool w_al16 = ((reinterpret_cast<ulong>(w_q) & 15ul) == 0ul);
    const ushort4 q4_mask = ushort4(0x6400u);
    const half4 q4_bias = half4(1024.0h);

    for (int g = 0; g < ng64; ++g) {
        const int buf_idx = g & 1;
        threadgroup uint4* dst_u4 = (threadgroup uint4*)(smB[buf_idx] + row_b * 64u + half_idx * 32u);
        if (valid_n) {
            const float ws = float(scales[size_t(gn) * size_t(ng64) + size_t(g)]);
            const float wb = float(biases[size_t(gn) * size_t(ng64) + size_t(g)]);
            const device uint* wp = w_q + size_t(gn) * size_t(k_words) + size_t(g) * 8ul + size_t(half_idx) * 4ul;
            const uint4 w4 = w_al16 ? (*(const device uint4*)wp) : uint4(wp[0], wp[1], wp[2], wp[3]);
            #pragma clang loop unroll(full)
            for (int wi = 0; wi < 4; ++wi) {
                const uint uv = w4[wi];
                const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
                const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
                const float4 q0 = float4(as_type<half4>(nl | q4_mask) - q4_bias);
                const float4 q1 = float4(as_type<half4>(nh | q4_mask) - q4_bias);
                const vec<bfloat16_t, 4> b0 = vec<bfloat16_t, 4>(metal::fma(q0, ws, wb));
                const vec<bfloat16_t, 4> b1 = vec<bfloat16_t, 4>(metal::fma(q1, ws, wb));
                dst_u4[wi] = uint4(as_type<uint2>(b0), as_type<uint2>(b1));
            }
        } else {
            #pragma clang loop unroll(full)
            for (int wi = 0; wi < 4; ++wi) {
                dst_u4[wi] = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
            x + size_t(m0) * size_t(K) + size_t(g) * 64ul,
            dextents<int32_t, 2>(64, m_len),
            array<int32_t, 2>({1, K}));
        auto tB = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
            smB[buf_idx],
            dextents<int32_t, 2>(64, 64),
            array<int32_t, 2>({1, 64}));
        op.run(tA, tB, cT);
    }

    if (m_len == 64 && n_len == 64) {
        auto dT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), bfloat16_t>();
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
