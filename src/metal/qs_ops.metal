// Quicksilver Foundation Compute Kernels (100% deterministic, zero float atomics).
// Replaces all remaining stock MLX compute ops across DFlash2, 40L Trunk Decode, and Prefill.
#include <metal_stdlib>
#include <metal_math>

using namespace metal;

typedef bfloat bfloat16_t;
typedef half float16_t;

// ---------------------------------------------------------------------------
// 1. Embedding Lookup (`qs_embed_take_bf16`) & Fused Tile (`qs_embed_take_tile_bf16`)
// ---------------------------------------------------------------------------
struct QsEmbedParams {
    uint M;
    uint H;
    uint V;
    uint tile_copies; // 1 for plain take, hc_count (4) for fused Seg-0 take+tile
};

kernel void qs_embed_take_bf16(
    const device bfloat16_t* table [[buffer(0)]],
    const device int* ids          [[buffer(1)]],
    device bfloat16_t* out         [[buffer(2)]],
    constant QsEmbedParams& p      [[buffer(3)]],
    uint2 gid                      [[thread_position_in_grid]]) {
    const uint m = gid.y;
    const uint h8 = gid.x;
    if (m >= p.M) return;
    int id = ids[m];
    if (id < 0) id += int(p.V);
    const uint uid = (id >= 0 && uint(id) < p.V) ? uint(id) : 0u;

    const uint h_base = h8 * 8u;
    if (h_base >= p.H) return;

    const device bfloat16_t* src = table + size_t(uid) * size_t(p.H) + h_base;
    const uint copies = p.tile_copies;
    const bool aligned16 = (h_base + 8u <= p.H) && ((p.H & 7u) == 0u) &&
                           ((reinterpret_cast<ulong>(table) & 15ul) == 0ul) &&
                           ((reinterpret_cast<ulong>(out) & 15ul) == 0ul);
    if (aligned16) {
        const uint4 v = *(const device uint4*)src;
        for (uint c = 0; c < copies; ++c) {
            device bfloat16_t* dst = out + (size_t(m) * size_t(copies) + size_t(c)) * size_t(p.H) + h_base;
            *(device uint4*)dst = v;
        }
    } else {
        for (uint k = 0; k < 8u && h_base + k < p.H; ++k) {
            const bfloat16_t val = src[k];
            for (uint c = 0; c < copies; ++c) {
                out[(size_t(m) * size_t(copies) + size_t(c)) * size_t(p.H) + h_base + k] = val;
            }
        }
    }
}

kernel void qs_embed_take_f32(
    const device float* table  [[buffer(0)]],
    const device int* ids      [[buffer(1)]],
    device float* out          [[buffer(2)]],
    constant QsEmbedParams& p  [[buffer(3)]],
    uint2 gid                  [[thread_position_in_grid]]) {
    const uint m = gid.y;
    const uint h = gid.x;
    if (m >= p.M || h >= p.H) return;
    int id = ids[m];
    if (id < 0) id += int(p.V);
    const uint uid = (id >= 0 && uint(id) < p.V) ? uint(id) : 0u;
    const float val = table[size_t(uid) * size_t(p.H) + h];
    for (uint c = 0; c < p.tile_copies; ++c) {
        out[(size_t(m) * size_t(p.tile_copies) + size_t(c)) * size_t(p.H) + h] = val;
    }
}

// ---------------------------------------------------------------------------
// 2. Deterministic RMSNorm (`qs_rms_norm_bf16`, `qs_rms_norm_f32`)
//    1 threadgroup (256 threads = 8 simdgroups) per row m.
//    Deterministic ascending thread order + simd_sum + 8-slot TG reduction.
// ---------------------------------------------------------------------------
struct QsRmsNormParams {
    uint M;
    uint H;
    float eps;
    uint has_weight;
};

kernel void qs_rms_norm_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device bfloat16_t* out     [[buffer(2)]],
    constant QsRmsNormParams& p [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgi                   [[simdgroup_index_in_threadgroup]]) {
    if (tgid >= p.M) return;
    const device bfloat16_t* x_row = x + size_t(tgid) * size_t(p.H);
    device bfloat16_t* o_row = out + size_t(tgid) * size_t(p.H);

    threadgroup float sg_sums[8];
    float sum_sq = 0.0f;
    for (uint h = tid; h < p.H; h += 256u) {
        const float v = float(x_row[h]);
        sum_sq = metal::fma(v, v, sum_sq);
    }
    const float sg = simd_sum(sum_sq);
    if (lane == 0u) sg_sums[sgi] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    if (tid == 0u) {
        for (uint s = 0; s < 8u; ++s) total += sg_sums[s];
        sg_sums[0] = metal::rsqrt(total / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_sums[0];

    if (p.has_weight != 0u) {
        for (uint h = tid; h < p.H; h += 256u) {
            o_row[h] = bfloat16_t(float(x_row[h]) * inv_rms * float(w[h]));
        }
    } else {
        for (uint h = tid; h < p.H; h += 256u) {
            o_row[h] = bfloat16_t(float(x_row[h]) * inv_rms);
        }
    }
}

kernel void qs_rms_norm_f32(
    const device float* x      [[buffer(0)]],
    const device float* w      [[buffer(1)]],
    device float* out          [[buffer(2)]],
    constant QsRmsNormParams& p [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgi                   [[simdgroup_index_in_threadgroup]]) {
    if (tgid >= p.M) return;
    const device float* x_row = x + size_t(tgid) * size_t(p.H);
    device float* o_row = out + size_t(tgid) * size_t(p.H);

    threadgroup float sg_sums[8];
    float sum_sq = 0.0f;
    for (uint h = tid; h < p.H; h += 256u) {
        const float v = x_row[h];
        sum_sq = metal::fma(v, v, sum_sq);
    }
    const float sg = simd_sum(sum_sq);
    if (lane == 0u) sg_sums[sgi] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float total = 0.0f;
        for (uint s = 0; s < 8u; ++s) total += sg_sums[s];
        sg_sums[0] = metal::rsqrt(total / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_sums[0];

    if (p.has_weight != 0u) {
        for (uint h = tid; h < p.H; h += 256u) {
            o_row[h] = x_row[h] * inv_rms * w[h];
        }
    } else {
        for (uint h = tid; h < p.H; h += 256u) {
            o_row[h] = x_row[h] * inv_rms;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Deterministic BF16 GEMV/GEMM (`qs_bf16_gemm_nt`, `qs_bf16_gemm_nn`)
//    Row-invariant across M: each threadgroup computes (m, BN=8 columns).
//    Grid: (M, ceil(N / 8), 1) threadgroups, TG: (64, 1, 1) (2 simdgroups, 4 rows/sg, 8 lanes/row).
// ---------------------------------------------------------------------------
struct QsGemmParams {
    uint M;
    uint N;
    uint K;
    uint _pad;
};

kernel void qs_bf16_gemm_nt(
    const device bfloat16_t* x [[buffer(0)]], // [M, K]
    const device bfloat16_t* w [[buffer(1)]], // [N, K]
    device bfloat16_t* y       [[buffer(2)]], // [M, N]
    constant QsGemmParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint m = tgid.x;
    const uint n = tgid.y * 8u + sgi * 4u + (lane >> 3);
    const uint lk = lane & 7u;
    if (m >= p.M || n >= p.N) return;

    const device bfloat16_t* x_row = x + size_t(m) * size_t(p.K);
    const device bfloat16_t* w_row = w + size_t(n) * size_t(p.K);

    float acc = 0.0f;
    const bool vec8 = ((p.K & 63u) == 0u) &&
                      ((reinterpret_cast<ulong>(x_row) & 15ul) == 0ul) &&
                      ((reinterpret_cast<ulong>(w_row) & 15ul) == 0ul);
    if (vec8) {
        for (uint kb = 0; kb < p.K; kb += 64u) {
            const uint k = kb + lk * 8u;
            const uint4 xu = *(const device uint4*)(x_row + k);
            const uint4 wu = *(const device uint4*)(w_row + k);
            const float4 x0 = float4(as_type<vec<bfloat16_t, 4>>(xu.xy));
            const float4 x1 = float4(as_type<vec<bfloat16_t, 4>>(xu.zw));
            const float4 w0 = float4(as_type<vec<bfloat16_t, 4>>(wu.xy));
            const float4 w1 = float4(as_type<vec<bfloat16_t, 4>>(wu.zw));
            float4 dp = x0 * w0;
            dp = metal::fma(x1, w1, dp);
            acc += (dp.x + dp.y) + (dp.z + dp.w);
        }
    } else {
        for (uint k = lk; k < p.K; k += 8u) {
            acc = metal::fma(float(x_row[k]), float(w_row[k]), acc);
        }
    }
    // Deterministic 8-lane butterfly reduction.
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (lk == 0u) {
        y[size_t(m) * size_t(p.N) + size_t(n)] = bfloat16_t(acc);
    }
}

kernel void qs_bf16_gemm_nn(
    const device bfloat16_t* x [[buffer(0)]], // [M, K]
    const device bfloat16_t* w [[buffer(1)]], // [K, N]
    device bfloat16_t* y       [[buffer(2)]], // [M, N]
    constant QsGemmParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint m = tgid.x;
    const uint n = tgid.y * 8u + sgi * 4u + (lane >> 3);
    const uint lk = lane & 7u;
    if (m >= p.M || n >= p.N) return;

    const device bfloat16_t* x_row = x + size_t(m) * size_t(p.K);
    float acc = 0.0f;
    for (uint k = lk; k < p.K; k += 8u) {
        acc = metal::fma(float(x_row[k]), float(w[size_t(k) * size_t(p.N) + size_t(n)]), acc);
    }
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (lk == 0u) {
        y[size_t(m) * size_t(p.N) + size_t(n)] = bfloat16_t(acc);
    }
}

// Fast vectorized N==1 BF16 GEMV (`Y[M, 1] = X[M, K] @ W[K, 1]`, e.g. MoE shared_gate).
// 1 TG of 256 threads (8 simdgroups) per row m; vectorized uint4 loads (8 bf16/thread).
kernel void qs_bf16_gemv_n1(
    const device bfloat16_t* x [[buffer(0)]], // [M, K]
    const device bfloat16_t* w [[buffer(1)]], // [K, 1]
    device bfloat16_t* y       [[buffer(2)]], // [M, 1]
    constant QsGemmParams& p   [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgi                   [[simdgroup_index_in_threadgroup]]) {
    const uint m = tgid;
    if (m >= p.M) return;
    const device bfloat16_t* x_row = x + size_t(m) * size_t(p.K);

    threadgroup float sg_sums[8];
    float acc = 0.0f;
    const bool vec8 = ((p.K & 7u) == 0u) &&
                      ((reinterpret_cast<ulong>(x_row) & 15ul) == 0ul) &&
                      ((reinterpret_cast<ulong>(w) & 15ul) == 0ul);
    if (vec8) {
        for (uint k = tid * 8u; k < p.K; k += 2048u) {
            const uint4 xu = *(const device uint4*)(x_row + k);
            const uint4 wu = *(const device uint4*)(w + k);
            const float4 x0 = float4(as_type<vec<bfloat16_t, 4>>(xu.xy));
            const float4 x1 = float4(as_type<vec<bfloat16_t, 4>>(xu.zw));
            const float4 w0 = float4(as_type<vec<bfloat16_t, 4>>(wu.xy));
            const float4 w1 = float4(as_type<vec<bfloat16_t, 4>>(wu.zw));
            float4 dp = x0 * w0;
            dp = metal::fma(x1, w1, dp);
            acc += (dp.x + dp.y) + (dp.z + dp.w);
        }
    } else {
        for (uint k = tid; k < p.K; k += 256u) {
            acc = metal::fma(float(x_row[k]), float(w[k]), acc);
        }
    }
    const float sg = simd_sum(acc);
    if (lane == 0u) sg_sums[sgi] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint s = 0u; s < 8u; ++s) total += sg_sums[s];
        y[m] = bfloat16_t(total);
    }
}

// ---------------------------------------------------------------------------
// 4. Deterministic Row-Invariant Affine Q4-G64 GEMM (`qs_q4_g64_gemm_bf16`)
//    Matches MLX `quantized_matmul(x, w_q, scales, biases, transpose=true, group_size=64, bits=4)`.
//    Grid: (M, ceil(N / 8), 1) threadgroups, TG: (64, 1, 1).
// ---------------------------------------------------------------------------
kernel void qs_q4_g64_gemm_bf16(
    const device bfloat16_t* x      [[buffer(0)]], // [M, K]
    const device uint* w_q          [[buffer(1)]], // [N, K/8]
    const device bfloat16_t* scales [[buffer(2)]], // [N, K/64]
    const device bfloat16_t* biases [[buffer(3)]], // [N, K/64]
    device bfloat16_t* y            [[buffer(4)]], // [M, N]
    constant QsGemmParams& p        [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sgi                        [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]) {
    const uint m = tgid.x;
    const uint n = tgid.y * 8u + sgi * 4u + (lane >> 3);
    const uint lk = lane & 7u;
    if (m >= p.M || n >= p.N) return;

    const uint ng64 = p.K >> 6;
    const device bfloat16_t* x_row = x + size_t(m) * size_t(p.K);
    const device uint* w_row = w_q + size_t(n) * size_t(p.K >> 3);
    const device bfloat16_t* s_row = scales + size_t(n) * size_t(ng64);
    const device bfloat16_t* b_row = biases + size_t(n) * size_t(ng64);

    const ushort4 q4_mask = ushort4(0x6400u);
    const half4 q4_bias = half4(1024.0h);
    const bool x_al16 = (reinterpret_cast<ulong>(x_row) & 15ul) == 0ul;

    float acc = 0.0f;
    // 8 lanes cover one 64-element group (8 elements = 1 uint32 word per lane).
    for (uint g = 0; g < ng64; ++g) {
        const uint k = g * 64u + lk * 8u;
        const uint uv = w_row[g * 8u + lk];
        const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
        const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
        const float4 w0 = float4(as_type<half4>(nl | q4_mask) - q4_bias);
        const float4 w1 = float4(as_type<half4>(nh | q4_mask) - q4_bias);

        float4 x0, x1;
        if (x_al16) {
            const uint4 xu = *(const device uint4*)(x_row + k);
            x0 = float4(as_type<vec<bfloat16_t, 4>>(xu.xy));
            x1 = float4(as_type<vec<bfloat16_t, 4>>(xu.zw));
        } else {
            x0 = float4(float(x_row[k + 0]), float(x_row[k + 1]), float(x_row[k + 2]), float(x_row[k + 3]));
            x1 = float4(float(x_row[k + 4]), float(x_row[k + 5]), float(x_row[k + 6]), float(x_row[k + 7]));
        }
        float4 dp = metal::fma(x0, w0, float4(0.0f));
        dp = metal::fma(x1, w1, dp);
        const float4 xs = x0 + x1;
        const float d = (dp.x + dp.y) + (dp.z + dp.w);
        const float s_sum = (xs.x + xs.y) + (xs.z + xs.w);
        const float ws = float(s_row[g]);
        const float wb = float(b_row[g]);
        acc = metal::fma(d, ws, metal::fma(s_sum, wb, acc));
    }

    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (lk == 0u) {
        y[size_t(m) * size_t(p.N) + size_t(n)] = bfloat16_t(acc);
    }
}

// ---------------------------------------------------------------------------
// 5. Strided 3D Slice Copy (`qs_strided_slice_copy_bf16`)
//    Extracts `[B, q_start : q_start + E_d, H]` -> contiguous `[B * E_d, H]`.
// ---------------------------------------------------------------------------
struct QsSliceCopyParams {
    uint B;
    uint Q;
    uint q_start;
    uint E_d;
    uint H;
    uint _pad;
};

kernel void qs_strided_slice_copy_bf16(
    const device bfloat16_t* src   [[buffer(0)]],
    device bfloat16_t* dst         [[buffer(1)]],
    constant QsSliceCopyParams& p  [[buffer(2)]],
    uint2 gid                      [[thread_position_in_grid]]) {
    const uint out_row = gid.y; // 0 .. B * E_d - 1
    const uint h8 = gid.x;
    const uint total_rows = p.B * p.E_d;
    if (out_row >= total_rows) return;
    const uint b = out_row / p.E_d;
    const uint e = out_row - b * p.E_d;
    const uint in_row = b * p.Q + (p.q_start + e);
    const uint h_base = h8 * 8u;
    if (h_base >= p.H) return;

    const device bfloat16_t* sp = src + size_t(in_row) * size_t(p.H) + h_base;
    device bfloat16_t* dp = dst + size_t(out_row) * size_t(p.H) + h_base;
    const bool aligned16 = (h_base + 8u <= p.H) && ((p.H & 7u) == 0u) &&
                           ((reinterpret_cast<ulong>(sp) & 15ul) == 0ul) &&
                           ((reinterpret_cast<ulong>(dp) & 15ul) == 0ul);
    if (aligned16) {
        *(device uint4*)dp = *(const device uint4*)sp;
    } else {
        for (uint k = 0; k < 8u && h_base + k < p.H; ++k) dp[k] = sp[k];
    }
}

// ---------------------------------------------------------------------------
// 6. Generic 2-Input Concat Along Axis (`qs_concat2_bf16`, `qs_concat2_f32`)
//    Logical shape: A = [outer, a_dim, inner], B = [outer, b_dim, inner]
//    Output:        O = [outer, a_dim + b_dim, inner]
// ---------------------------------------------------------------------------
struct QsConcatParams {
    uint outer;
    uint a_dim;
    uint b_dim;
    uint inner;
};

kernel void qs_concat2_bf16(
    const device bfloat16_t* a [[buffer(0)]],
    const device bfloat16_t* b [[buffer(1)]],
    device bfloat16_t* out     [[buffer(2)]],
    constant QsConcatParams& p [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
    const uint out_dim = p.a_dim + p.b_dim;
    const uint total = p.outer * out_dim * p.inner;
    if (tid >= total) return;
    const uint in_idx = tid % p.inner;
    const uint rem = tid / p.inner;
    const uint d = rem % out_dim;
    const uint o = rem / out_dim;
    if (d < p.a_dim) {
        out[tid] = a[(size_t(o) * size_t(p.a_dim) + size_t(d)) * size_t(p.inner) + size_t(in_idx)];
    } else {
        out[tid] = b[(size_t(o) * size_t(p.b_dim) + size_t(d - p.a_dim)) * size_t(p.inner) + size_t(in_idx)];
    }
}

kernel void qs_concat2_f32(
    const device float* a      [[buffer(0)]],
    const device float* b      [[buffer(1)]],
    device float* out          [[buffer(2)]],
    constant QsConcatParams& p [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
    const uint out_dim = p.a_dim + p.b_dim;
    const uint total = p.outer * out_dim * p.inner;
    if (tid >= total) return;
    const uint in_idx = tid % p.inner;
    const uint rem = tid / p.inner;
    const uint d = rem % out_dim;
    const uint o = rem / out_dim;
    if (d < p.a_dim) {
        out[tid] = a[(size_t(o) * size_t(p.a_dim) + size_t(d)) * size_t(p.inner) + size_t(in_idx)];
    } else {
        out[tid] = b[(size_t(o) * size_t(p.b_dim) + size_t(d - p.a_dim)) * size_t(p.inner) + size_t(in_idx)];
    }
}

// ---------------------------------------------------------------------------
// 7. Elementwise & Buffer Utility Kernels (add, mul, silu_mul, fill)
// ---------------------------------------------------------------------------
struct QsElemParams {
    uint count;
    uint op;     // 0=add, 1=mul, 2=silu_mul
    float val_f;
    uint val_u;
};

inline float qs_ops_safe_sigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + metal::exp(-x));
    const float ex = metal::exp(x);
    return ex / (1.0f + ex);
}

kernel void qs_elemwise_bf16(
    const device bfloat16_t* a [[buffer(0)]],
    const device bfloat16_t* b [[buffer(1)]],
    device bfloat16_t* out     [[buffer(2)]],
    constant QsElemParams& p   [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    const float fa = float(a[tid]);
    const float fb = float(b[tid]);
    float r = 0.0f;
    if (p.op == 0u) {
        r = fa + fb;
    } else if (p.op == 1u) {
        r = fa * fb;
    } else {
        const float s = (fa < -80.0f) ? 0.0f : (fa * qs_ops_safe_sigmoid(fa));
        r = s * fb;
    }
    out[tid] = bfloat16_t(r);
}

kernel void qs_fill_bf16(
    device bfloat16_t* out   [[buffer(0)]],
    constant QsElemParams& p [[buffer(1)]],
    uint tid                 [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    out[tid] = bfloat16_t(p.val_f);
}

kernel void qs_fill_u32(
    device uint* out         [[buffer(0)]],
    constant QsElemParams& p [[buffer(1)]],
    uint tid                 [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    out[tid] = p.val_u;
}

kernel void qs_fill_f32(
    device float* out        [[buffer(0)]],
    constant QsElemParams& p [[buffer(1)]],
    uint tid                 [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    out[tid] = p.val_f;
}

kernel void qs_cast_bf16_to_f32(
    const device bfloat16_t* src [[buffer(0)]],
    device float* dst            [[buffer(1)]],
    constant QsElemParams& p     [[buffer(2)]],
    uint tid                     [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    dst[tid] = float(src[tid]);
}

kernel void qs_cast_f32_to_bf16(
    const device float* src  [[buffer(0)]],
    device bfloat16_t* dst   [[buffer(1)]],
    constant QsElemParams& p [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    dst[tid] = bfloat16_t(src[tid]);
}

kernel void qs_sigmoid_bf16(
    const device bfloat16_t* src [[buffer(0)]],
    device bfloat16_t* dst       [[buffer(1)]],
    constant QsElemParams& p     [[buffer(2)]],
    uint tid                     [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    const float v = float(src[tid]);
    dst[tid] = bfloat16_t(qs_ops_safe_sigmoid(v));
}

kernel void qs_sigmoid_f32(
    const device float* src  [[buffer(0)]],
    device float* dst        [[buffer(1)]],
    constant QsElemParams& p [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    dst[tid] = qs_ops_safe_sigmoid(src[tid]);
}

struct QsTileParams {
    uint outer;
    uint inner;
    uint reps;
    uint _pad;
};

kernel void qs_tile_bf16(
    const device bfloat16_t* src [[buffer(0)]],
    device bfloat16_t* dst       [[buffer(1)]],
    constant QsTileParams& p     [[buffer(2)]],
    uint tid                     [[thread_position_in_grid]]) {
    const uint total = p.outer * p.reps * p.inner;
    if (tid >= total) return;
    const uint in_idx = tid % p.inner;
    const uint rem = tid / p.inner;
    const uint o = rem / p.reps;
    dst[tid] = src[size_t(o) * size_t(p.inner) + size_t(in_idx)];
}

struct QsStridedCopyParams {
    uint total;
    uint ndim;
    int shape[8];
    int64_t strides[8];
};

kernel void qs_copy_strided_bf16(
    const device bfloat16_t* src       [[buffer(0)]],
    device bfloat16_t* dst             [[buffer(1)]],
    constant QsStridedCopyParams& p    [[buffer(2)]],
    uint tid                           [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    uint rem = tid;
    int64_t off = 0;
    for (int d = int(p.ndim) - 1; d >= 0; --d) {
        const uint dim = uint(p.shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        off += int64_t(idx) * p.strides[d];
    }
    dst[tid] = src[off];
}

kernel void qs_copy_strided_f32(
    const device float* src            [[buffer(0)]],
    device float* dst                  [[buffer(1)]],
    constant QsStridedCopyParams& p    [[buffer(2)]],
    uint tid                           [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    uint rem = tid;
    int64_t off = 0;
    for (int d = int(p.ndim) - 1; d >= 0; --d) {
        const uint dim = uint(p.shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        off += int64_t(idx) * p.strides[d];
    }
    dst[tid] = src[off];
}

kernel void qs_copy_strided_u16(
    const device ushort* src           [[buffer(0)]],
    device ushort* dst                 [[buffer(1)]],
    constant QsStridedCopyParams& p    [[buffer(2)]],
    uint tid                           [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    uint rem = tid;
    int64_t off = 0;
    for (int d = int(p.ndim) - 1; d >= 0; --d) {
        const uint dim = uint(p.shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        off += int64_t(idx) * p.strides[d];
    }
    dst[tid] = src[off];
}

kernel void qs_copy_strided_u32(
    const device uint* src             [[buffer(0)]],
    device uint* dst                   [[buffer(1)]],
    constant QsStridedCopyParams& p    [[buffer(2)]],
    uint tid                           [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    uint rem = tid;
    int64_t off = 0;
    for (int d = int(p.ndim) - 1; d >= 0; --d) {
        const uint dim = uint(p.shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        off += int64_t(idx) * p.strides[d];
    }
    dst[tid] = src[off];
}

kernel void qs_copy_strided_u8(
    const device uchar* src            [[buffer(0)]],
    device uchar* dst                  [[buffer(1)]],
    constant QsStridedCopyParams& p    [[buffer(2)]],
    uint tid                           [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    uint rem = tid;
    int64_t off = 0;
    for (int d = int(p.ndim) - 1; d >= 0; --d) {
        const uint dim = uint(p.shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        off += int64_t(idx) * p.strides[d];
    }
    dst[tid] = src[off];
}

kernel void qs_concat2_u16(
    const device ushort* a     [[buffer(0)]],
    const device ushort* b     [[buffer(1)]],
    device ushort* out         [[buffer(2)]],
    constant QsConcatParams& p [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
    const uint sum_dim = p.a_dim + p.b_dim;
    const uint total = p.outer * sum_dim * p.inner;
    if (tid >= total) return;
    const uint in_idx = tid % p.inner;
    const uint rem = tid / p.inner;
    const uint ax = rem % sum_dim;
    const uint o = rem / sum_dim;
    if (ax < p.a_dim) {
        out[tid] = a[(size_t(o) * size_t(p.a_dim) + size_t(ax)) * size_t(p.inner) + size_t(in_idx)];
    } else {
        out[tid] = b[(size_t(o) * size_t(p.b_dim) + size_t(ax - p.a_dim)) * size_t(p.inner) + size_t(in_idx)];
    }
}

kernel void qs_concat2_u32(
    const device uint* a       [[buffer(0)]],
    const device uint* b       [[buffer(1)]],
    device uint* out           [[buffer(2)]],
    constant QsConcatParams& p [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
    const uint sum_dim = p.a_dim + p.b_dim;
    const uint total = p.outer * sum_dim * p.inner;
    if (tid >= total) return;
    const uint in_idx = tid % p.inner;
    const uint rem = tid / p.inner;
    const uint ax = rem % sum_dim;
    const uint o = rem / sum_dim;
    if (ax < p.a_dim) {
        out[tid] = a[(size_t(o) * size_t(p.a_dim) + size_t(ax)) * size_t(p.inner) + size_t(in_idx)];
    } else {
        out[tid] = b[(size_t(o) * size_t(p.b_dim) + size_t(ax - p.a_dim)) * size_t(p.inner) + size_t(in_idx)];
    }
}

kernel void qs_cast_u32_to_u32(
    const device uint* src   [[buffer(0)]],
    device uint* dst         [[buffer(1)]],
    constant QsElemParams& p [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    dst[tid] = src[tid];
}

kernel void qs_cast_i32_to_f32(
    const device int* src    [[buffer(0)]],
    device float* dst        [[buffer(1)]],
    constant QsElemParams& p [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    dst[tid] = float(src[tid]);
}

kernel void qs_cast_f32_to_i32(
    const device float* src  [[buffer(0)]],
    device int* dst          [[buffer(1)]],
    constant QsElemParams& p [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    dst[tid] = int(src[tid]);
}

kernel void qs_cast_i32_to_bf16(
    const device int* src    [[buffer(0)]],
    device bfloat16_t* dst   [[buffer(1)]],
    constant QsElemParams& p [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    dst[tid] = bfloat16_t(float(src[tid]));
}

kernel void qs_cast_bf16_to_i32(
    const device bfloat16_t* src [[buffer(0)]],
    device int* dst              [[buffer(1)]],
    constant QsElemParams& p     [[buffer(2)]],
    uint tid                     [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    dst[tid] = int(float(src[tid]));
}

struct QsBcastElemParams {
    uint total;
    uint ndim;
    uint op; // 0=add, 1=mul, 2=silu_mul, 3=sub, 4=div
    uint _pad;
    int shape[8];
    int64_t a_strides[8];
    int64_t b_strides[8];
};

inline float qs_apply_elem(float fa, float fb, uint op) {
    if (op == 0u) return fa + fb;
    if (op == 1u) return fa * fb;
    if (op == 2u) return ((fa < -80.0f) ? 0.0f : (fa * qs_ops_safe_sigmoid(fa))) * fb;
    if (op == 3u) return fa - fb;
    return fa / fb;
}

kernel void qs_elemwise_bcast_bf16(
    const device bfloat16_t* a       [[buffer(0)]],
    const device bfloat16_t* b       [[buffer(1)]],
    device bfloat16_t* out           [[buffer(2)]],
    constant QsBcastElemParams& p    [[buffer(3)]],
    uint tid                         [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    uint rem = tid;
    int64_t oa = 0;
    int64_t ob = 0;
    for (int d = int(p.ndim) - 1; d >= 0; --d) {
        const uint dim = uint(p.shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        oa += int64_t(idx) * p.a_strides[d];
        ob += int64_t(idx) * p.b_strides[d];
    }
    out[tid] = bfloat16_t(qs_apply_elem(float(a[oa]), float(b[ob]), p.op));
}

kernel void qs_elemwise_bcast_f32(
    const device float* a            [[buffer(0)]],
    const device float* b            [[buffer(1)]],
    device float* out                [[buffer(2)]],
    constant QsBcastElemParams& p    [[buffer(3)]],
    uint tid                         [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    uint rem = tid;
    int64_t oa = 0;
    int64_t ob = 0;
    for (int d = int(p.ndim) - 1; d >= 0; --d) {
        const uint dim = uint(p.shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        oa += int64_t(idx) * p.a_strides[d];
        ob += int64_t(idx) * p.b_strides[d];
    }
    out[tid] = qs_apply_elem(a[oa], b[ob], p.op);
}

// ---------------------------------------------------------------------------
// 8. Deterministic Dense GQA SDPA (`qs_dense_sdpa_bf16` + Split-K `bfloat4`)
//    Supports Q [B, HQ, SQ, D], strided K/V [B, HKV, SK, D] (D <= 256, stride_d == 1).
// ---------------------------------------------------------------------------
struct QsSdpaParams {
    uint B;
    uint HQ;
    uint HKV;
    uint SQ;
    uint SK;
    uint D;
    uint causal_offset; // if causal!=0, allow k <= causal_offset + sq
    uint is_causal;
    float scale;
    uint n_splits;      // number of K-splits (1..64)
    ulong k_sb;         // K strides in elements (dim 0, 1, 2; dim 3 == 1)
    ulong k_sh;
    ulong k_ss;
    ulong v_sb;         // V strides in elements (dim 0, 1, 2; dim 3 == 1)
    ulong v_sh;
    ulong v_ss;
};

kernel void qs_dense_sdpa_bf16(
    const device bfloat16_t* Q [[buffer(0)]],
    const device bfloat16_t* K [[buffer(1)]],
    const device bfloat16_t* V [[buffer(2)]],
    device bfloat16_t* O       [[buffer(3)]],
    constant QsSdpaParams& p   [[buffer(4)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint sq = tgid.x;
    const uint hq = tgid.y;
    const uint b = tgid.z;
    if (sq >= p.SQ || hq >= p.HQ || b >= p.B) return;

    const uint gqa = p.HQ / p.HKV;
    const uint hkv = hq / gqa;
    const uint D = p.D;
    const uint max_k = (p.is_causal != 0u)
        ? uint(min(ulong(p.SK), ulong(p.causal_offset) + ulong(sq) + 1ul))
        : p.SK;

    const device bfloat16_t* q_ptr = Q + (((size_t(b) * p.HQ + hq) * p.SQ + sq) * D);
    const device bfloat16_t* k_base = K + (size_t(b) * size_t(p.k_sb) + size_t(hkv) * size_t(p.k_sh));
    const device bfloat16_t* v_base = V + (size_t(b) * size_t(p.v_sb) + size_t(hkv) * size_t(p.v_sh));
    device bfloat16_t* o_ptr = O + (((size_t(b) * p.HQ + hq) * p.SQ + sq) * D);

    const float scale_log2 = p.scale * 1.4426950408889634f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    if (D == 256u) {
        // Fast vectorized bfloat4 path: 32 lanes x 2 bfloat4 = 256 dims in 2x 8-byte loads!
        const device bfloat4* q4 = (const device bfloat4*)q_ptr;
        float4 q0 = float4(q4[lane]);
        float4 q1 = float4(q4[lane + 32u]);
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        const size_t k_ss4 = size_t(p.k_ss) >> 2;
        const size_t v_ss4 = size_t(p.v_ss) >> 2;
        const device bfloat4* k4_base = (const device bfloat4*)k_base;
        const device bfloat4* v4_base = (const device bfloat4*)v_base;

        for (uint k = 0; k < max_k; ++k) {
            const device bfloat4* k4 = k4_base + size_t(k) * k_ss4;
            const device bfloat4* v4 = v4_base + size_t(k) * v_ss4;
            float4 kv0 = float4(k4[lane]);
            float4 kv1 = float4(k4[lane + 32u]);
            float4 vv0 = float4(v4[lane]);
            float4 vv1 = float4(v4[lane + 32u]);
            float dot = metal::dot(q0, kv0) + metal::dot(q1, kv1);
            dot = simd_sum(dot) * scale_log2;

            const float m_new = metal::max(m_max, dot);
            const float alpha = (k == 0u) ? 0.0f : metal::exp2(m_max - m_new);
            const float w_k = metal::exp2(dot - m_new);
            l_sum = l_sum * alpha + w_k;
            acc0 = metal::fma(float4(w_k), vv0, acc0 * alpha);
            acc1 = metal::fma(float4(w_k), vv1, acc1 * alpha);
            m_max = m_new;
        }
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        device bfloat4* o4 = (device bfloat4*)o_ptr;
        o4[lane] = bfloat4(acc0 * inv_l);
        o4[lane + 32u] = bfloat4(acc1 * inv_l);
        return;
    }

    float q_reg[8];
    float acc[8];
    const uint n_elem = (D + 31u) >> 5;
    for (uint i = 0; i < n_elem; ++i) {
        const uint d = i * 32u + lane;
        q_reg[i] = (d < D) ? float(q_ptr[d]) : 0.0f;
        acc[i] = 0.0f;
    }

    for (uint k = 0; k < max_k; ++k) {
        const device bfloat16_t* k_ptr = k_base + size_t(k) * size_t(p.k_ss);
        const device bfloat16_t* v_ptr = v_base + size_t(k) * size_t(p.v_ss);
        float dot = 0.0f;
        for (uint i = 0; i < n_elem; ++i) {
            const uint d = i * 32u + lane;
            const float kv = (d < D) ? float(k_ptr[d]) : 0.0f;
            dot = metal::fma(q_reg[i], kv, dot);
        }
        dot = simd_sum(dot) * scale_log2;

        const float m_new = metal::max(m_max, dot);
        const float alpha = (k == 0u) ? 0.0f : metal::exp2(m_max - m_new);
        const float w_k = metal::exp2(dot - m_new);
        l_sum = l_sum * alpha + w_k;
        for (uint i = 0; i < n_elem; ++i) {
            const uint d = i * 32u + lane;
            const float vv = (d < D) ? float(v_ptr[d]) : 0.0f;
            acc[i] = metal::fma(w_k, vv, acc[i] * alpha);
        }
        m_max = m_new;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint i = 0; i < n_elem; ++i) {
        const uint d = i * 32u + lane;
        if (d < D) {
            o_ptr[d] = bfloat16_t(acc[i] * inv_l);
        }
    }
}

// Stage 1 of Split-K GQA Flash SDPA: grid = { n_splits, SQ, B * HQ }, tg = { 32, 1, 1 }.
// Fills all 80 M5 Ultra GPU cores across K splits with coalesced bfloat4 loads!
kernel void qs_dense_sdpa_splitk_bf16(
    const device bfloat16_t* Q [[buffer(0)]],
    const device bfloat16_t* K [[buffer(1)]],
    const device bfloat16_t* V [[buffer(2)]],
    device float* partial_m    [[buffer(3)]],
    device float* partial_l    [[buffer(4)]],
    device float* partial_o    [[buffer(5)]],
    constant QsSdpaParams& p   [[buffer(6)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint ns = tgid.x;
    const uint sq = tgid.y;
    const uint bh = tgid.z;
    const uint b = bh / p.HQ;
    const uint hq = bh - b * p.HQ;
    if (ns >= p.n_splits || sq >= p.SQ || b >= p.B) return;

    const uint gqa = p.HQ / p.HKV;
    const uint hkv = hq / gqa;
    const uint D = p.D;
    const uint max_k = (p.is_causal != 0u)
        ? uint(min(ulong(p.SK), ulong(p.causal_offset) + ulong(sq) + 1ul))
        : p.SK;

    const uint chunk = (p.SK + p.n_splits - 1u) / p.n_splits;
    const uint k_beg = ns * chunk;
    const uint k_end = min(k_beg + chunk, max_k);
    const size_t slot = ((size_t(bh) * p.SQ + sq) * p.n_splits) + ns;

    if (k_beg >= k_end) {
        if (lane == 0u) {
            partial_m[slot] = -INFINITY;
            partial_l[slot] = 0.0f;
        }
        return;
    }

    const device bfloat16_t* q_ptr = Q + (((size_t(b) * p.HQ + hq) * p.SQ + sq) * D);
    const device bfloat16_t* k_base = K + (size_t(b) * size_t(p.k_sb) + size_t(hkv) * size_t(p.k_sh));
    const device bfloat16_t* v_base = V + (size_t(b) * size_t(p.v_sb) + size_t(hkv) * size_t(p.v_sh));
    device float* po_ptr = partial_o + slot * D;

    const float scale_log2 = p.scale * 1.4426950408889634f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    if (D == 256u) {
        const device bfloat4* q4 = (const device bfloat4*)q_ptr;
        float4 q0 = float4(q4[lane]);
        float4 q1 = float4(q4[lane + 32u]);
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        const size_t k_ss4 = size_t(p.k_ss) >> 2;
        const size_t v_ss4 = size_t(p.v_ss) >> 2;
        const device bfloat4* k4_base = (const device bfloat4*)k_base;
        const device bfloat4* v4_base = (const device bfloat4*)v_base;

        for (uint k = k_beg; k < k_end; ++k) {
            const device bfloat4* k4 = k4_base + size_t(k) * k_ss4;
            const device bfloat4* v4 = v4_base + size_t(k) * v_ss4;
            float4 kv0 = float4(k4[lane]);
            float4 kv1 = float4(k4[lane + 32u]);
            float4 vv0 = float4(v4[lane]);
            float4 vv1 = float4(v4[lane + 32u]);
            float dot = metal::dot(q0, kv0) + metal::dot(q1, kv1);
            dot = simd_sum(dot) * scale_log2;

            const float m_new = metal::max(m_max, dot);
            const float alpha = (k == k_beg) ? 0.0f : metal::exp2(m_max - m_new);
            const float w_k = metal::exp2(dot - m_new);
            l_sum = l_sum * alpha + w_k;
            acc0 = metal::fma(float4(w_k), vv0, acc0 * alpha);
            acc1 = metal::fma(float4(w_k), vv1, acc1 * alpha);
            m_max = m_new;
        }
        if (lane == 0u) {
            partial_m[slot] = m_max;
            partial_l[slot] = l_sum;
        }
        device float4* po4 = (device float4*)po_ptr;
        po4[lane] = acc0;
        po4[lane + 32u] = acc1;
        return;
    }

    float q_reg[8];
    float acc[8];
    const uint n_elem = (D + 31u) >> 5;
    for (uint i = 0; i < n_elem; ++i) {
        const uint d = i * 32u + lane;
        q_reg[i] = (d < D) ? float(q_ptr[d]) : 0.0f;
        acc[i] = 0.0f;
    }
    for (uint k = k_beg; k < k_end; ++k) {
        const device bfloat16_t* k_ptr = k_base + size_t(k) * size_t(p.k_ss);
        const device bfloat16_t* v_ptr = v_base + size_t(k) * size_t(p.v_ss);
        float dot = 0.0f;
        for (uint i = 0; i < n_elem; ++i) {
            const uint d = i * 32u + lane;
            const float kv = (d < D) ? float(k_ptr[d]) : 0.0f;
            dot = metal::fma(q_reg[i], kv, dot);
        }
        dot = simd_sum(dot) * scale_log2;
        const float m_new = metal::max(m_max, dot);
        const float alpha = (k == k_beg) ? 0.0f : metal::exp2(m_max - m_new);
        const float w_k = metal::exp2(dot - m_new);
        l_sum = l_sum * alpha + w_k;
        for (uint i = 0; i < n_elem; ++i) {
            const uint d = i * 32u + lane;
            const float vv = (d < D) ? float(v_ptr[d]) : 0.0f;
            acc[i] = metal::fma(w_k, vv, acc[i] * alpha);
        }
        m_max = m_new;
    }
    if (lane == 0u) {
        partial_m[slot] = m_max;
        partial_l[slot] = l_sum;
    }
    for (uint i = 0; i < n_elem; ++i) {
        const uint d = i * 32u + lane;
        if (d < D) po_ptr[d] = acc[i];
    }
}

// Stage 2 of Split-K GQA Flash SDPA: deterministic fixed-order LSE merge across 0..n_splits-1.
// grid = { SQ, HQ, B }, tg = { 32, 1, 1 }.
kernel void qs_dense_sdpa_merge_bf16(
    const device float* partial_m [[buffer(0)]],
    const device float* partial_l [[buffer(1)]],
    const device float* partial_o [[buffer(2)]],
    device bfloat16_t* O          [[buffer(3)]],
    constant QsSdpaParams& p      [[buffer(4)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]]) {
    const uint sq = tgid.x;
    const uint hq = tgid.y;
    const uint b = tgid.z;
    if (sq >= p.SQ || hq >= p.HQ || b >= p.B) return;

    const uint D = p.D;
    const uint bh = b * p.HQ + hq;
    const size_t base_slot = (size_t(bh) * p.SQ + sq) * p.n_splits;
    device bfloat16_t* o_ptr = O + (((size_t(b) * p.HQ + hq) * p.SQ + sq) * D);

    float m_tot = -INFINITY;
    for (uint ns = 0; ns < p.n_splits; ++ns) {
        const float l_s = partial_l[base_slot + ns];
        if (l_s > 0.0f) m_tot = metal::max(m_tot, partial_m[base_slot + ns]);
    }

    if (D == 256u) {
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        float l_tot = 0.0f;
        for (uint ns = 0; ns < p.n_splits; ++ns) {
            const float l_s = partial_l[base_slot + ns];
            if (l_s <= 0.0f) continue;
            const float w = metal::exp2(partial_m[base_slot + ns] - m_tot);
            l_tot += l_s * w;
            const device float4* po4 = (const device float4*)(partial_o + (base_slot + ns) * D);
            acc0 = metal::fma(float4(w), po4[lane], acc0);
            acc1 = metal::fma(float4(w), po4[lane + 32u], acc1);
        }
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        device bfloat4* o4 = (device bfloat4*)o_ptr;
        o4[lane] = bfloat4(acc0 * inv_l);
        o4[lane + 32u] = bfloat4(acc1 * inv_l);
        return;
    }

    float acc[8];
    const uint n_elem = (D + 31u) >> 5;
    for (uint i = 0; i < n_elem; ++i) acc[i] = 0.0f;
    float l_tot = 0.0f;
    for (uint ns = 0; ns < p.n_splits; ++ns) {
        const float l_s = partial_l[base_slot + ns];
        if (l_s <= 0.0f) continue;
        const float w = metal::exp2(partial_m[base_slot + ns] - m_tot);
        l_tot += l_s * w;
        const device float* po = partial_o + (base_slot + ns) * D;
        for (uint i = 0; i < n_elem; ++i) {
            const uint d = i * 32u + lane;
            if (d < D) acc[i] = metal::fma(w, po[d], acc[i]);
        }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    for (uint i = 0; i < n_elem; ++i) {
        const uint d = i * 32u + lane;
        if (d < D) o_ptr[d] = bfloat16_t(acc[i] * inv_l);
    }
}
