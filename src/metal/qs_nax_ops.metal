// Quicksilver Metal 4.0 NAX (Apple Silicon M5 / Apple9+ MPP) Tiled Matrix Kernels.
// Compiled lazily ONLY when `dev.info.supportsNax()` is true (macOS 26+ / Metal 4.0).
// Bit-for-bit deterministic: fixed K-dimension reduction order, zero float atomics.
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

typedef bfloat bfloat16_t;

struct QsGemmParams {
    uint M;
    uint N;
    uint K;
    uint swizzle_log;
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
    int m_tile = int(tgid.x);
    int n_tile = int(tgid.y);
    if (p.swizzle_log > 0u) {
        const uint s = p.swizzle_log;
        const uint tile = 1u << s;
        n_tile = int(tgid.x >> s);
        m_tile = int((tgid.y << s) + (tgid.x & (tile - 1u)));
    }
    const int m0 = m_tile * 64;
    const int n0 = n_tile * 64;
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
//    4 simdgroups (128 threads/TG), 18 KiB padded double-buffered TG SRAM (stride 72 bf16 =
//    9 uint4 -> zero bank conflicts), software-pipelined dequant overlapped with NAX matmul2d.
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
    int m_tile = int(tgid.x);
    int n_tile = int(tgid.y);
    if (p.swizzle_log > 0u) {
        const uint s = p.swizzle_log;
        const uint tile = 1u << s;
        n_tile = int(tgid.x >> s);
        m_tile = int((tgid.y << s) + (tgid.x & (tile - 1u)));
    }
    const int m0 = m_tile * 64;
    const int n0 = n_tile * 64;
    if (m0 >= M || n0 >= N) return;

    const int m_len = min(64, M - m0);
    const int n_len = min(64, N - n0);
    const int ng64 = K >> 6;
    const int k_words = K >> 3;

    constexpr uint SMB_STRIDE = 72u;
    alignas(16) threadgroup bfloat16_t smB[2][64 * SMB_STRIDE];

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
        array<int32_t, 2>({1, int(SMB_STRIDE)}));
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

    const device uint* w_row = w_q + size_t(gn) * size_t(k_words) + size_t(half_idx) * 4ul;
    const device bfloat16_t* s_row = scales + size_t(gn) * size_t(ng64);
    const device bfloat16_t* b_row = biases + size_t(gn) * size_t(ng64);
    device bfloat16_t* x_m0 = x + size_t(m0) * size_t(K);

    if (ng64 > 0) {
        // Prologue: cooperatively dequantize group g = 0 into smB[0].
        {
            threadgroup uint4* dst_u4 = (threadgroup uint4*)(smB[0] + row_b * SMB_STRIDE + half_idx * 32u);
            if (valid_n) {
                const float ws = float(s_row[0]);
                const float wb = float(b_row[0]);
                const uint4 w4 = w_al16 ? (*(const device uint4*)w_row) : uint4(w_row[0], w_row[1], w_row[2], w_row[3]);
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
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int g = 0; g < ng64; ++g) {
            const int cur_buf = g & 1;
            const int nxt_buf = cur_buf ^ 1;
            const bool has_nxt = (g + 1 < ng64);

            // Software-pipelined dequant of group g + 1 into disjoint buffer smB[nxt_buf].
            if (has_nxt) {
                threadgroup uint4* dst_u4 = (threadgroup uint4*)(smB[nxt_buf] + row_b * SMB_STRIDE + half_idx * 32u);
                if (valid_n) {
                    const float ws = float(s_row[g + 1]);
                    const float wb = float(b_row[g + 1]);
                    const device uint* wp = w_row + size_t(g + 1) * 8ul;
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
            }

            auto tA = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                x_m0 + size_t(g) * 64ul,
                dextents<int32_t, 2>(64, m_len),
                array<int32_t, 2>({1, K}));
            auto tB = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                smB[cur_buf],
                dextents<int32_t, 2>(64, 64),
                array<int32_t, 2>({1, int(SMB_STRIDE)}));
            op.run(tA, tB, cT);

            if (has_nxt) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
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

// ---------------------------------------------------------------------------
// 2b. Shape-Optimized Small-M NAX Affine Q4-G64 GEMM (`qs_q4_g64_gemm_nax_smallm_bf16`)
//     Targeted at 2 <= M <= 15 (e.g. DFlash2 M=8 draft GEMMs N in {2048, 3072, 12288},
//     K in {2048, 6144}, and small-batch verify).
//     Tile: BM = 16, BN = 16, BK = 64 (1 group_size=64 block per K-step),
//     1 simdgroup (32 threads/TG), 4.5 KiB padded double-buffered TG SRAM (stride 72 bf16 =
//     9 uint4 -> zero 16-way bank conflicts), software-pipelined 128-bit uint4 weight prefetch
//     overlapped with hardware NAX matmul2d.
//     80-core M5 Ultra saturation: N=2048 -> 128 TGs, N=3072 -> 192 TGs, N=12288 -> 768 TGs.
//     Grid: (ceil(M / 16), ceil(N / 16), 1), TG: (32, 1, 1). 100% deterministic, zero atomics.
// ---------------------------------------------------------------------------
kernel void qs_q4_g64_gemm_nax_smallm_bf16(
    device bfloat16_t* x            [[buffer(0)]], // [M, K]
    const device uint* w_q          [[buffer(1)]], // [N, K/8]
    const device bfloat16_t* scales [[buffer(2)]], // [N, K/64]
    const device bfloat16_t* biases [[buffer(3)]], // [N, K/64]
    device bfloat16_t* y            [[buffer(4)]], // [M, N]
    constant QsGemmParams& p        [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]]) {
    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);
    const int m0 = int(tgid.x) * 16;
    const int n0 = int(tgid.y) * 16;
    if (m0 >= M || n0 >= N) return;

    const int m_len = min(16, M - m0);
    const int n_len = min(16, N - n0);
    const int ng64 = K >> 6;
    const int k_words = K >> 3;

    // 16 rows x (64 + 8 pad) bf16 = 16 x 9 uint4 per buffer -> 4.5 KiB total, zero bank conflicts.
    threadgroup uint4 smB_u4[2][16 * 9];

    constexpr auto desc = matmul2d_descriptor(
        16,
        16,
        64,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    auto tA0 = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        x + size_t(m0) * size_t(K),
        dextents<int32_t, 2>(64, m_len),
        array<int32_t, 2>({1, K}));
    auto tB0 = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        (threadgroup bfloat16_t*)smB_u4[0],
        dextents<int32_t, 2>(64, 16),
        array<int32_t, 2>({1, 72}));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    const uint row_b = lane >> 1;     // 0..15
    const uint half_idx = lane & 1u;  // 0..1 (32 elements = 4 uint32 words = 1 uint4)
    const int gn = n0 + int(row_b);
    const bool valid_n = (gn < N);
    const bool w_al16 = ((reinterpret_cast<ulong>(w_q) & 15ul) == 0ul);
    const ushort4 q4_mask = ushort4(0x6400u);
    const half4 q4_bias = half4(1024.0h);

    const device uint* w_row = w_q + size_t(gn) * size_t(k_words) + size_t(half_idx) * 4ul;
    const device bfloat16_t* s_row = scales + size_t(gn) * size_t(ng64);
    const device bfloat16_t* b_row = biases + size_t(gn) * size_t(ng64);
    device bfloat16_t* x_m0 = x + size_t(m0) * size_t(K);

    if (ng64 > 0) {
        // Prologue: load & cooperatively dequantize group g = 0 into smB_u4[0].
        {
            threadgroup uint4* dst_u4 = smB_u4[0] + row_b * 9u + half_idx * 4u;
            if (valid_n) {
                const float ws = float(s_row[0]);
                const float wb = float(b_row[0]);
                const uint4 w4 = w_al16
                    ? (*(const device uint4*)w_row)
                    : uint4(w_row[0], w_row[1], w_row[2], w_row[3]);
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
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (int g = 0; g < ng64; ++g) {
            const int cur_buf = g & 1;
            const int nxt_buf = cur_buf ^ 1;
            const bool has_nxt = (g + 1 < ng64);

            // 1. Prefetch group g + 1 weights/scales/biases from DRAM before NAX MMA.
            uint4 nxt_w4 = uint4(0u);
            float nxt_ws = 0.0f;
            float nxt_wb = 0.0f;
            if (has_nxt && valid_n) {
                const device uint* wp = w_row + size_t(g + 1) * 8ul;
                nxt_w4 = w_al16 ? (*(const device uint4*)wp) : uint4(wp[0], wp[1], wp[2], wp[3]);
                nxt_ws = float(s_row[g + 1]);
                nxt_wb = float(b_row[g + 1]);
            }

            // 2. Hardware NAX 16x16x64 MMA on smB_u4[cur_buf] overlapped with g + 1 DRAM fetch.
            auto tA = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                x_m0 + size_t(g) * 64ul,
                dextents<int32_t, 2>(64, m_len),
                array<int32_t, 2>({1, K}));
            auto tB = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                (threadgroup bfloat16_t*)smB_u4[cur_buf],
                dextents<int32_t, 2>(64, 16),
                array<int32_t, 2>({1, 72}));
            op.run(tA, tB, cT);

            // 3. Unpack prefetched group g + 1 into smB_u4[nxt_buf].
            if (has_nxt) {
                threadgroup uint4* dst_u4 = smB_u4[nxt_buf] + row_b * 9u + half_idx * 4u;
                if (valid_n) {
                    #pragma clang loop unroll(full)
                    for (int wi = 0; wi < 4; ++wi) {
                        const uint uv = nxt_w4[wi];
                        const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
                        const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
                        const float4 q0 = float4(as_type<half4>(nl | q4_mask) - q4_bias);
                        const float4 q1 = float4(as_type<half4>(nh | q4_mask) - q4_bias);
                        const vec<bfloat16_t, 4> b0 = vec<bfloat16_t, 4>(metal::fma(q0, nxt_ws, nxt_wb));
                        const vec<bfloat16_t, 4> b1 = vec<bfloat16_t, 4>(metal::fma(q1, nxt_ws, nxt_wb));
                        dst_u4[wi] = uint4(as_type<uint2>(b0), as_type<uint2>(b1));
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (int wi = 0; wi < 4; ++wi) {
                        dst_u4[wi] = uint4(0u);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (m_len == 16 && n_len == 16) {
        auto dT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), bfloat16_t>();
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                dT[i] = bfloat16_t(cT[i]);
            }
        }
        auto tC = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
            y + size_t(m0) * size_t(N) + size_t(n0),
            dextents<int32_t, 2>(16, 16),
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
// 3. Hardware-Accelerated NAX Tiled BF16 NN GEMM (`qs_bf16_gemm_nn_nax`)
//    Y[M, N] = X[M, K] @ W[K, N]   (transpose_right = false, e.g. GDN in_proj_ab [S, 2048] @ [2048, 64])
//    Tile: BM = 64, BN = 64, BK = 32, 4 simdgroups (128 threads/TG), f32 acc, bf16 out.
//    Grid: (ceil(M / 64), ceil(N / 64), 1), TG: (128, 1, 1).
//    100% deterministic fixed K-loop order, zero float atomics.
// ---------------------------------------------------------------------------
kernel void qs_bf16_gemm_nn_nax(
    device bfloat16_t* x       [[buffer(0)]], // [M, K]
    device bfloat16_t* w       [[buffer(1)]], // [K, N]
    device bfloat16_t* y       [[buffer(2)]], // [M, N]
    constant QsGemmParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]]) {
    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);
    int m_tile = int(tgid.x);
    int n_tile = int(tgid.y);
    if (p.swizzle_log > 0u) {
        const uint s = p.swizzle_log;
        const uint tile = 1u << s;
        n_tile = int(tgid.x >> s);
        m_tile = int((tgid.y << s) + (tgid.x & (tile - 1u)));
    }
    const int m0 = m_tile * 64;
    const int n0 = n_tile * 64;
    if (m0 >= M || n0 >= N) return;

    const int m_len = min(64, M - m0);
    const int n_len = min(64, N - n0);

    constexpr auto desc = matmul2d_descriptor(
        64,
        64,
        32,
        false,
        false, // transpose_right = false (NN layout)
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    const int k0_len = min(32, K);
    auto tA0 = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        x + size_t(m0) * size_t(K),
        dextents<int32_t, 2>(k0_len, m_len),
        array<int32_t, 2>({1, K}));
    auto tB0 = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        w + size_t(n0),
        dextents<int32_t, 2>(n_len, k0_len),
        array<int32_t, 2>({1, N}));

    auto cT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    for (int k0 = 0; k0 < K; k0 += 32) {
        const int k_len = min(32, K - k0);
        auto tA = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
            x + size_t(m0) * size_t(K) + size_t(k0),
            dextents<int32_t, 2>(k_len, m_len),
            array<int32_t, 2>({1, K}));
        auto tB = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
            w + size_t(k0) * size_t(N) + size_t(n0),
            dextents<int32_t, 2>(n_len, k_len),
            array<int32_t, 2>({1, N}));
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

// ---------------------------------------------------------------------------
// 4. Hardware-Accelerated NAX Flash SDPA Prefill (`qs_flash_sdpa_prefill_bf16`)
//    Supports Q [B, HQ, SQ, D], strided K/V [B, HKV, SK, D] (D <= 256, opt for D=64/128/256),
//    causal & non-causal, GQA (HQ / HKV), online softmax in f32, tiled K/V in TG memory.
//    BQ = 64 (4 simdgroups x 16 queries/sg), BK = 32, 128 threads/TG, 28.25 KiB TG mem.
//    Grid: (ceil(SQ / 64), HQ, B), TG: (128, 1, 1). 100% deterministic, zero atomics.
// ---------------------------------------------------------------------------
struct QsSdpaParams {
    uint B;
    uint HQ;
    uint HKV;
    uint SQ;
    uint SK;
    uint D;
    uint causal_offset;
    uint is_causal;
    float scale;
    uint n_splits;
    ulong k_sb;
    ulong k_sh;
    ulong k_ss;
    ulong v_sb;
    ulong v_sh;
    ulong v_ss;
};

kernel void qs_flash_sdpa_prefill_bf16(
    device bfloat16_t* Q       [[buffer(0)]],
    device bfloat16_t* K       [[buffer(1)]],
    device bfloat16_t* V       [[buffer(2)]],
    device bfloat16_t* O       [[buffer(3)]],
    constant QsSdpaParams& p   [[buffer(4)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgi                   [[simdgroup_index_in_threadgroup]]) {
    const uint q0 = tgid.x * 64u;
    const uint hq = tgid.y;
    const uint b = tgid.z;
    if (q0 >= p.SQ || hq >= p.HQ || b >= p.B) return;

    const int D = int(p.D);
    const int sm_ld = (D + 7) & ~7; // 16-byte aligned row stride in smKV (<= 256)
    const uint gqa = p.HQ / p.HKV;
    const uint hkv = hq / gqa;
    const uint q_tg_len = min(64u, p.SQ - q0);
    const uint q_sg = q0 + sgi * 16u;
    const int q_sg_len = (q_sg < p.SQ) ? int(min(16u, p.SQ - q_sg)) : 0;

    const uint k_max_tg = (p.is_causal != 0u)
        ? uint(min(ulong(p.SK), ulong(p.causal_offset) + ulong(q0 + q_tg_len - 1u) + 1ul))
        : p.SK;
    const uint k_max_sg = (q_sg_len > 0)
        ? ((p.is_causal != 0u)
            ? uint(min(ulong(p.SK), ulong(p.causal_offset) + ulong(q_sg + uint(q_sg_len) - 1u) + 1ul))
            : p.SK)
        : 0u;

    device bfloat16_t* k_base = K + (size_t(b) * size_t(p.k_sb) + size_t(hkv) * size_t(p.k_sh));
    device bfloat16_t* v_base = V + (size_t(b) * size_t(p.v_sb) + size_t(hkv) * size_t(p.v_sh));
    device bfloat16_t* q_sg_ptr = Q + (((size_t(b) * size_t(p.HQ) + size_t(hq)) * size_t(p.SQ) + size_t(q_sg)) * size_t(D));
    device bfloat16_t* o_sg_ptr = O + (((size_t(b) * size_t(p.HQ) + size_t(hq)) * size_t(p.SQ) + size_t(q_sg)) * size_t(D));

    threadgroup uint4 smKV_u4[32 * 32]; // 16 KiB, 16-byte aligned
    threadgroup bfloat16_t* smKV = (threadgroup bfloat16_t*)smKV_u4;
    threadgroup float smS[4][16 * 32];       // 8 KiB
    threadgroup bfloat16_t smP[4][16 * 32];  // 4 KiB
    threadgroup float smAlpha[4][16];        // 256 B

    constexpr auto descS = matmul2d_descriptor(
        16,
        32,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<descS, execution_simdgroup> opS;

    constexpr auto descO = matmul2d_descriptor(
        16,
        64,
        32,
        false,
        false,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descO, execution_simdgroup> opO;

    auto tP0 = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        smP[sgi],
        dextents<int32_t, 2>(32, 16),
        array<int32_t, 2>({1, 32}));
    auto tV0 = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        smKV,
        dextents<int32_t, 2>(min(64, D), 32),
        array<int32_t, 2>({1, sm_ld}));

    auto oT0 = opO.get_destination_cooperative_tensor<decltype(tP0), decltype(tV0), float>();
    auto oT1 = opO.get_destination_cooperative_tensor<decltype(tP0), decltype(tV0), float>();
    auto oT2 = opO.get_destination_cooperative_tensor<decltype(tP0), decltype(tV0), float>();
    auto oT3 = opO.get_destination_cooperative_tensor<decltype(tP0), decltype(tV0), float>();

    const ushort o_cap = ushort(oT0.get_capacity());
    for (ushort i = 0; i < o_cap; ++i) {
        if (oT0.is_valid_element(i)) oT0[i] = 0.0f;
    }
    if (D > 64) {
        for (ushort i = 0; i < o_cap; ++i) {
            if (oT1.is_valid_element(i)) oT1[i] = 0.0f;
        }
    }
    if (D > 128) {
        for (ushort i = 0; i < o_cap; ++i) {
            if (oT2.is_valid_element(i)) oT2[i] = 0.0f;
        }
    }
    if (D > 192) {
        for (ushort i = 0; i < o_cap; ++i) {
            if (oT3.is_valid_element(i)) oT3[i] = 0.0f;
        }
    }

    float m_row[16];
    float l_row[16];
    #pragma clang loop unroll(full)
    for (int r = 0; r < 16; ++r) {
        m_row[r] = -INFINITY;
        l_row[r] = 0.0f;
    }

    const float scale_log2 = p.scale * 1.4426950408889634f;
    const bool k_vec8 = ((D & 7) == 0) &&
                        ((reinterpret_cast<ulong>(k_base) & 15ul) == 0ul) &&
                        ((p.k_ss & 7ul) == 0ul);
    const bool v_vec8 = ((D & 7) == 0) &&
                        ((reinterpret_cast<ulong>(v_base) & 15ul) == 0ul) &&
                        ((p.v_ss & 7ul) == 0ul);
    const uint d_vecs = uint(D >> 3);
    const uint sm_ld_vecs = uint(sm_ld >> 3);
    const uint total_vecs = 32u * d_vecs;
    const uint total_elems = 32u * uint(D);

    for (uint kt = 0; kt < k_max_tg; kt += 32u) {
        // 1. Cooperatively load K[kt : kt+32, 0 : D] into smKV (128-bit uint4 coalesced).
        if (k_vec8) {
            for (uint idx = tid; idx < total_vecs; idx += 128u) {
                const uint r = idx / d_vecs;
                const uint dv = idx - r * d_vecs;
                const uint k_idx = kt + r;
                if (k_idx < p.SK) {
                    const device uint4* src = (const device uint4*)(k_base + size_t(k_idx) * size_t(p.k_ss)) + dv;
                    smKV_u4[r * sm_ld_vecs + dv] = *src;
                } else {
                    smKV_u4[r * sm_ld_vecs + dv] = uint4(0u);
                }
            }
        } else {
            for (uint idx = tid; idx < total_elems; idx += 128u) {
                const uint r = idx / uint(D);
                const uint d = idx - r * uint(D);
                const uint k_idx = kt + r;
                smKV[r * uint(sm_ld) + d] = (k_idx < p.SK)
                    ? k_base[size_t(k_idx) * size_t(p.k_ss) + size_t(d)]
                    : bfloat16_t(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Hardware NAX S = Q[16, D] @ K_tile[32, D]^T -> smS[sgi][16, 32] (f32).
        const bool sg_active = (q_sg_len > 0) && (kt < k_max_sg);
        if (sg_active) {
            auto tQ = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                q_sg_ptr,
                dextents<int32_t, 2>(D, q_sg_len),
                array<int32_t, 2>({1, D}));
            auto tK = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                smKV,
                dextents<int32_t, 2>(D, 32),
                array<int32_t, 2>({1, sm_ld}));
            auto sT = opS.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
            opS.run(tQ, tK, sT);
            auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
                smS[sgi],
                dextents<int32_t, 2>(32, 16),
                array<int32_t, 2>({1, 32}));
            sT.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Online softmax in f32 (each lane = 1 key column in 0..31) -> smP[sgi], smAlpha[sgi].
        if (sg_active) {
            const uint key = kt + lane;
            #pragma clang loop unroll(full)
            for (int r = 0; r < 16; ++r) {
                const uint q_idx = q_sg + uint(r);
                const bool valid_key = (r < q_sg_len) && (key < p.SK) &&
                    ((p.is_causal == 0u) || (ulong(key) <= ulong(p.causal_offset) + ulong(q_idx)));
                const float score = valid_key ? (smS[sgi][r * 32 + int(lane)] * scale_log2) : -INFINITY;
                const float row_max = simd_max(score);
                const float m_old = m_row[r];
                const float m_new = metal::max(m_old, row_max);
                const float alpha = (row_max == -INFINITY)
                    ? 1.0f
                    : ((m_old == -INFINITY) ? 0.0f : metal::precise::exp2(m_old - m_new));
                const float p_val = valid_key ? metal::precise::exp2(score - m_new) : 0.0f;
                const float row_sum = simd_sum(p_val);
                if (row_max != -INFINITY) {
                    l_row[r] = l_row[r] * alpha + row_sum;
                    m_row[r] = m_new;
                }
                smP[sgi][r * 32 + int(lane)] = bfloat16_t(p_val);
                if (lane == 0u) {
                    smAlpha[sgi][r] = alpha;
                }
            }
        }

        // 4. Cooperatively load V[kt : kt+32, 0 : D] into smKV (safe: barrier 2 completed opS).
        if (v_vec8) {
            for (uint idx = tid; idx < total_vecs; idx += 128u) {
                const uint r = idx / d_vecs;
                const uint dv = idx - r * d_vecs;
                const uint k_idx = kt + r;
                if (k_idx < p.SK) {
                    const device uint4* src = (const device uint4*)(v_base + size_t(k_idx) * size_t(p.v_ss)) + dv;
                    smKV_u4[r * sm_ld_vecs + dv] = *src;
                } else {
                    smKV_u4[r * sm_ld_vecs + dv] = uint4(0u);
                }
            }
        } else {
            for (uint idx = tid; idx < total_elems; idx += 128u) {
                const uint r = idx / uint(D);
                const uint d = idx - r * uint(D);
                const uint k_idx = kt + r;
                smKV[r * uint(sm_ld) + d] = (k_idx < p.SK)
                    ? v_base[size_t(k_idx) * size_t(p.v_ss) + size_t(d)]
                    : bfloat16_t(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Rescale running O accumulators and run NAX O += P[16, 32] @ V_tile[32, 64] chunks.
        if (sg_active) {
            for (ushort i = 0; i < o_cap; ++i) {
                if (oT0.is_valid_element(i)) {
                    const int row = int(oT0.get_multidimensional_index(i)[1]);
                    oT0[i] *= smAlpha[sgi][row];
                }
            }
            opO.run(tP0, tV0, oT0);

            if (D > 64) {
                for (ushort i = 0; i < o_cap; ++i) {
                    if (oT1.is_valid_element(i)) {
                        const int row = int(oT1.get_multidimensional_index(i)[1]);
                        oT1[i] *= smAlpha[sgi][row];
                    }
                }
                auto tV1 = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                    smKV + 64,
                    dextents<int32_t, 2>(min(64, D - 64), 32),
                    array<int32_t, 2>({1, sm_ld}));
                opO.run(tP0, tV1, oT1);
            }
            if (D > 128) {
                for (ushort i = 0; i < o_cap; ++i) {
                    if (oT2.is_valid_element(i)) {
                        const int row = int(oT2.get_multidimensional_index(i)[1]);
                        oT2[i] *= smAlpha[sgi][row];
                    }
                }
                auto tV2 = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                    smKV + 128,
                    dextents<int32_t, 2>(min(64, D - 128), 32),
                    array<int32_t, 2>({1, sm_ld}));
                opO.run(tP0, tV2, oT2);
            }
            if (D > 192) {
                for (ushort i = 0; i < o_cap; ++i) {
                    if (oT3.is_valid_element(i)) {
                        const int row = int(oT3.get_multidimensional_index(i)[1]);
                        oT3[i] *= smAlpha[sgi][row];
                    }
                }
                auto tV3 = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                    smKV + 192,
                    dextents<int32_t, 2>(min(64, D - 192), 32),
                    array<int32_t, 2>({1, sm_ld}));
                opO.run(tP0, tV3, oT3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 6. Finalize O = O / l_row and write bf16 output.
    if (q_sg_len <= 0) return;

    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (int r = 0; r < 16; ++r) {
            smAlpha[sgi][r] = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    #define QS_STORE_O_CHUNK(OT, D0) do {                                                \
        const int d_len_c = min(64, D - (D0));                                           \
        if (q_sg_len == 16 && d_len_c == 64) {                                           \
            auto dT = opO.get_destination_cooperative_tensor<                            \
                decltype(tP0), decltype(tV0), bfloat16_t>();                             \
            for (ushort i = 0; i < o_cap; ++i) {                                         \
                if ((OT).is_valid_element(i)) {                                          \
                    const int row = int((OT).get_multidimensional_index(i)[1]);          \
                    dT[i] = bfloat16_t((OT)[i] * smAlpha[sgi][row]);                     \
                }                                                                        \
            }                                                                            \
            auto tO = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(    \
                o_sg_ptr + size_t(D0),                                                   \
                dextents<int32_t, 2>(64, 16),                                            \
                array<int32_t, 2>({1, D}));                                              \
            dT.store(tO);                                                                \
        } else {                                                                         \
            for (ushort i = 0; i < o_cap; ++i) {                                         \
                if ((OT).is_valid_element(i)) {                                          \
                    const auto ids = (OT).get_multidimensional_index(i);                 \
                    const int col = int(ids[0]);                                         \
                    const int row = int(ids[1]);                                         \
                    if (row < q_sg_len && col < d_len_c) {                               \
                        o_sg_ptr[size_t(row) * size_t(D) + size_t((D0) + col)] =         \
                            bfloat16_t((OT)[i] * smAlpha[sgi][row]);                     \
                    }                                                                    \
                }                                                                        \
            }                                                                            \
        }                                                                                \
    } while (0)

    QS_STORE_O_CHUNK(oT0, 0);
    if (D > 64)  QS_STORE_O_CHUNK(oT1, 64);
    if (D > 128) QS_STORE_O_CHUNK(oT2, 128);
    if (D > 192) QS_STORE_O_CHUNK(oT3, 192);
    #undef QS_STORE_O_CHUNK
}

// ---------------------------------------------------------------------------
// 5. Exact MathOrder.mlx NAX Q4-G64 Small-M GEMV (`qs_q4_g64_mlx_qmv_nax_bf16`)
//    Matches Stock MLX `affine_qmv_nax<bfloat16_t, 64, 4, WK=8, BN=32>` line-for-line
//    (`quantized_nax.h:2140-2286`, `steel/gemm/nax.h:27-59, 393-456`):
//    - Non-FMA BF16 dequant (`ss * float(q) + bs`, compiled with MathMode.precise)
//    - WK = 8 simdgroups (256 threads/TG), BN = 32, BK = 128, TK = 8, TN = 2
//    - Exact BaseNAXFrag 16x32x16 cooperative-tensor MMA + Ps[7*16*32] cross-sg sum
//    - Requires: 1 <= M <= 16, N >= 32 (N % 32 == 0), K >= 128 (K % 128 == 0), 16B-aligned x & w_q
//    Grid: (N / 32, 1, 1), TG: (256, 1, 1). 100% deterministic, zero float atomics.
// ---------------------------------------------------------------------------
kernel void qs_q4_g64_mlx_qmv_nax_bf16(
    const device bfloat16_t* x      [[buffer(0)]], // [M, K]
    const device uint* w_q          [[buffer(1)]], // [N, K/8]
    const device bfloat16_t* scales [[buffer(2)]], // [N, K/64]
    const device bfloat16_t* biases [[buffer(3)]], // [N, K/64]
    device bfloat16_t* y            [[buffer(4)]], // [M, N]
    constant QsGemmParams& p        [[buffer(5)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint sgi                        [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]) {
    constexpr int WK = 8;
    constexpr int BN = 32;
    constexpr int BK = 128;
    constexpr short TK = BK / 16; // 8
    constexpr short TN = BN / 16; // 2

    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);
    const int y_col = int(tgid.x) * BN;
    if (y_col >= N) return;

    // BaseNAXFrag::get_coord()
    const ushort qid = ushort(lane) >> 2;
    const short fm = short((qid & 4u) | ((ushort(lane) >> 1) & 3u)); // 0..7
    const short fn = short(((qid & 2u) | (ushort(lane) & 1u)) * 4u); // 0, 4, 8, 12

    const int k_lane = 8 * int(fn); // 0, 32, 64, 96
    const int row_words = (K / 32) * 4;
    const int row_groups = K / 64;

    const device uint* w_base = w_q + size_t(y_col + int(fm)) * size_t(row_words) + size_t((k_lane / 32) * 4);
    const device bfloat16_t* s_base = scales + size_t(y_col + int(fm)) * size_t(row_groups);
    const device bfloat16_t* b_base = biases + size_t(y_col + int(fm)) * size_t(row_groups);
    const device bfloat16_t* x_base = x + size_t(fm) * size_t(K) + size_t(k_lane);
    device bfloat16_t* y_out = y + size_t(y_col);

    const bool x_row0 = int(fm) < M;
    const bool x_row1 = int(fm) + 8 < M;

    constexpr auto desc = matmul2d_descriptor(
        16,
        32,
        16,
        false,
        true,
        true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> gemm_op;
    auto ct_a = gemm_op.get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b = gemm_op.get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_c = gemm_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>,
        float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) {
        ct_c[i] = 0.0f;
    }

    for (int k = int(sgi) * BK; k < K; k += WK * BK) {
        const size_t kw = size_t((k / 32) * 4);
        const uint4 v00 = *(const device uint4*)(w_base + kw);
        const uint4 v01 = *(const device uint4*)(w_base + 8ul * size_t(row_words) + kw);
        const uint4 v10 = *(const device uint4*)(w_base + 16ul * size_t(row_words) + kw);
        const uint4 v11 = *(const device uint4*)(w_base + 24ul * size_t(row_words) + kw);

        const int g = (k + k_lane) >> 6;
        const size_t g00 = size_t(g);
        const size_t g01 = 8ul * size_t(row_groups) + size_t(g);
        const size_t g10 = 16ul * size_t(row_groups) + size_t(g);
        const size_t g11 = 24ul * size_t(row_groups) + size_t(g);
        const float s00 = float(s_base[g00]), b00 = float(b_base[g00]);
        const float s01 = float(s_base[g01]), b01 = float(b_base[g01]);
        const float s10 = float(s_base[g10]), b10 = float(b_base[g10]);
        const float s11 = float(s_base[g11]), b11 = float(b_base[g11]);

        const device uint4* xp0 = (const device uint4*)(x_base + size_t(k));
        const device uint4* xp1 = (const device uint4*)(x_base + 8ul * size_t(K) + size_t(k));

        #pragma clang loop unroll(full)
        for (short word = 0; word < TK / 2; ++word) {
            const uint4 xv0 = x_row0 ? xp0[word] : uint4(0u);
            const uint4 xv1 = x_row1 ? xp1[word] : uint4(0u);
            const uint w00 = v00[word];
            const uint w01 = v01[word];
            const uint w10 = v10[word];
            const uint w11 = v11[word];

            #pragma clang loop unroll(full)
            for (short sub = 0; sub < 2; ++sub) {
                const vec<bfloat16_t, 4> a0 = as_type<vec<bfloat16_t, 4>>(sub == 0 ? xv0.xy : xv0.zw);
                const vec<bfloat16_t, 4> a1 = as_type<vec<bfloat16_t, 4>>(sub == 0 ? xv1.xy : xv1.zw);
                ct_a[0] = a0[0];
                ct_a[1] = a0[1];
                ct_a[2] = a0[2];
                ct_a[3] = a0[3];
                ct_a[4] = a1[0];
                ct_a[5] = a1[1];
                ct_a[6] = a1[2];
                ct_a[7] = a1[3];

                const short shift = sub ? 16 : 0;
                const uint q00 = w00 >> shift;
                const uint q01 = w01 >> shift;
                const uint q10 = w10 >> shift;
                const uint q11 = w11 >> shift;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    ct_b[0  + j] = bfloat16_t(s00 * float((q00 >> (4 * j)) & 0xFu) + b00);
                    ct_b[4  + j] = bfloat16_t(s01 * float((q01 >> (4 * j)) & 0xFu) + b01);
                    ct_b[8  + j] = bfloat16_t(s10 * float((q10 >> (4 * j)) & 0xFu) + b10);
                    ct_b[12 + j] = bfloat16_t(s11 * float((q11 >> (4 * j)) & 0xFu) + b11);
                }
                gemm_op.run(ct_a, ct_b, ct_c);
            }
        }
    }

    constexpr int BN_STRIDE = BN + 1;
    threadgroup float Ps[(WK - 1) * 16 * BN_STRIDE];
    if (sgi > 0u) {
        threadgroup float* dst = Ps + (sgi - 1u) * 16u * uint(BN_STRIDE);
        #pragma clang loop unroll(full)
        for (short r = 0; r < 2; ++r) {
            const int row = int(fm) + int(r) * 8;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                dst[row * BN_STRIDE + int(fn) + int(j)] = ct_c[r * 4 + j];
                dst[row * BN_STRIDE + 16 + int(fn) + int(j)] = ct_c[8 + r * 4 + j];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u) {
        for (int i = 0; i < WK - 1; ++i) {
            const threadgroup float* src = Ps + i * 16 * BN_STRIDE;
            #pragma clang loop unroll(full)
            for (short r = 0; r < 2; ++r) {
                const int row = int(fm) + int(r) * 8;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    ct_c[r * 4 + j] += src[row * BN_STRIDE + int(fn) + int(j)];
                    ct_c[8 + r * 4 + j] += src[row * BN_STRIDE + 16 + int(fn) + int(j)];
                }
            }
        }
        #pragma clang loop unroll(full)
        for (short r = 0; r < 2; ++r) {
            const int out_r = int(fm) + int(r) * 8;
            if (out_r < M) {
                device bfloat16_t* yr = y_out + size_t(out_r) * size_t(N);
                vec<bfloat16_t, 4> o0, o1;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    o0[j] = bfloat16_t(ct_c[r * 4 + j]);
                    o1[j] = bfloat16_t(ct_c[8 + r * 4 + j]);
                }
                if ((reinterpret_cast<ulong>(yr) & 7ul) == 0ul) {
                    *(device vec<bfloat16_t, 4>*)(yr + int(fn)) = o0;
                    *(device vec<bfloat16_t, 4>*)(yr + 16 + int(fn)) = o1;
                } else {
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        yr[int(fn) + int(j)] = o0[j];
                        yr[16 + int(fn) + int(j)] = o1[j];
                    }
                }
            }
        }
    }
}

// Compact M <= 8 specialization (`qs_q4_g64_mlx_qmv_nax_m8_bf16`):
// Cuts TG SRAM in half (7,392 B vs 14,784 B) and skips upper 8 rows (r=1) for 0-ULP exact DFlash2 decode.
kernel void qs_q4_g64_mlx_qmv_nax_m8_bf16(
    const device bfloat16_t* x      [[buffer(0)]],
    const device uint* w_q          [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]],
    const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y            [[buffer(4)]],
    constant QsGemmParams& p        [[buffer(5)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint sgi                        [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]) {
    constexpr int WK = 8;
    constexpr int BN = 32;
    constexpr int BK = 128;
    constexpr short TK = BK / 16;

    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);
    const int y_col = int(tgid.x) * BN;
    if (y_col >= N) return;

    const ushort qid = ushort(lane) >> 2;
    const short fm = short((qid & 4u) | ((ushort(lane) >> 1) & 3u));
    const short fn = short(((qid & 2u) | (ushort(lane) & 1u)) * 4u);

    const int k_lane = 8 * int(fn);
    const int row_words = (K / 32) * 4;
    const int row_groups = K / 64;

    const device uint* w_base = w_q + size_t(y_col + int(fm)) * size_t(row_words) + size_t((k_lane / 32) * 4);
    const device bfloat16_t* s_base = scales + size_t(y_col + int(fm)) * size_t(row_groups);
    const device bfloat16_t* b_base = biases + size_t(y_col + int(fm)) * size_t(row_groups);
    const device bfloat16_t* x_base = x + size_t(fm) * size_t(K) + size_t(k_lane);
    device bfloat16_t* y_out = y + size_t(y_col);
    const bool x_row0 = int(fm) < M;

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> gemm_op;
    auto ct_a = gemm_op.get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b = gemm_op.get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_c = gemm_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>,
        float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) ct_c[i] = 0.0f;

    for (int k = int(sgi) * BK; k < K; k += WK * BK) {
        const size_t kw = size_t((k / 32) * 4);
        const uint4 v00 = *(const device uint4*)(w_base + kw);
        const uint4 v01 = *(const device uint4*)(w_base + 8ul * size_t(row_words) + kw);
        const uint4 v10 = *(const device uint4*)(w_base + 16ul * size_t(row_words) + kw);
        const uint4 v11 = *(const device uint4*)(w_base + 24ul * size_t(row_words) + kw);

        const int g = (k + k_lane) >> 6;
        const size_t g00 = size_t(g);
        const size_t g01 = 8ul * size_t(row_groups) + size_t(g);
        const size_t g10 = 16ul * size_t(row_groups) + size_t(g);
        const size_t g11 = 24ul * size_t(row_groups) + size_t(g);
        const float s00 = float(s_base[g00]), b00 = float(b_base[g00]);
        const float s01 = float(s_base[g01]), b01 = float(b_base[g01]);
        const float s10 = float(s_base[g10]), b10 = float(b_base[g10]);
        const float s11 = float(s_base[g11]), b11 = float(b_base[g11]);

        const device uint4* xp0 = (const device uint4*)(x_base + size_t(k));
        #pragma clang loop unroll(full)
        for (short word = 0; word < TK / 2; ++word) {
            const uint4 xv0 = x_row0 ? xp0[word] : uint4(0u);
            const uint w00 = v00[word];
            const uint w01 = v01[word];
            const uint w10 = v10[word];
            const uint w11 = v11[word];

            #pragma clang loop unroll(full)
            for (short sub = 0; sub < 2; ++sub) {
                const vec<bfloat16_t, 4> a0 = as_type<vec<bfloat16_t, 4>>(sub == 0 ? xv0.xy : xv0.zw);
                ct_a[0] = a0[0]; ct_a[1] = a0[1]; ct_a[2] = a0[2]; ct_a[3] = a0[3];
                ct_a[4] = bfloat16_t(0.0f); ct_a[5] = bfloat16_t(0.0f);
                ct_a[6] = bfloat16_t(0.0f); ct_a[7] = bfloat16_t(0.0f);

                const short shift = sub ? 16 : 0;
                const uint q00 = w00 >> shift;
                const uint q01 = w01 >> shift;
                const uint q10 = w10 >> shift;
                const uint q11 = w11 >> shift;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    ct_b[0  + j] = bfloat16_t(s00 * float((q00 >> (4 * j)) & 0xFu) + b00);
                    ct_b[4  + j] = bfloat16_t(s01 * float((q01 >> (4 * j)) & 0xFu) + b01);
                    ct_b[8  + j] = bfloat16_t(s10 * float((q10 >> (4 * j)) & 0xFu) + b10);
                    ct_b[12 + j] = bfloat16_t(s11 * float((q11 >> (4 * j)) & 0xFu) + b11);
                }
                gemm_op.run(ct_a, ct_b, ct_c);
            }
        }
    }

    constexpr int BN_STRIDE = BN + 1;
    threadgroup float Ps[(WK - 1) * 8 * BN_STRIDE];
    if (sgi > 0u) {
        threadgroup float* dst = Ps + (sgi - 1u) * 8u * uint(BN_STRIDE) + uint(fm) * uint(BN_STRIDE);
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            dst[int(fn) + int(j)] = ct_c[j];
            dst[16 + int(fn) + int(j)] = ct_c[8 + j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u) {
        for (int i = 0; i < WK - 1; ++i) {
            const threadgroup float* src = Ps + i * 8 * BN_STRIDE + int(fm) * BN_STRIDE;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                ct_c[j] += src[int(fn) + int(j)];
                ct_c[8 + j] += src[16 + int(fn) + int(j)];
            }
        }
        if (int(fm) < M) {
            device bfloat16_t* yr = y_out + size_t(fm) * size_t(N);
            vec<bfloat16_t, 4> o0, o1;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                o0[j] = bfloat16_t(ct_c[j]);
                o1[j] = bfloat16_t(ct_c[8 + j]);
            }
            if ((reinterpret_cast<ulong>(yr) & 7ul) == 0ul) {
                *(device vec<bfloat16_t, 4>*)(yr + int(fn)) = o0;
                *(device vec<bfloat16_t, 4>*)(yr + 16 + int(fn)) = o1;
            } else {
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    yr[int(fn) + int(j)] = o0[j];
                    yr[16 + int(fn) + int(j)] = o1[j];
                }
            }
        }
    }
}
