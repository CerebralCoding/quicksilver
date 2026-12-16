// Quicksilver Foundation Compute Kernels (100% deterministic, zero float atomics).
// Replaces all remaining stock MLX compute ops across DFlash2, 40L Trunk Decode, and Prefill.
#include <metal_stdlib>
#include <metal_math>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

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

// Vectorized axis-0 row gather for contiguous BF16 tables when inner row bytes is a multiple
// of 32 bytes (16 BF16s = 2 x 128-bit uint4 loads/stores per thread). Covers embedding lookup
// (D=2048 -> 128 threads/row) and multi-dim PLE gathers ([V, L, D]) for int32/uint32 indices.
struct QsTakeAxisVec16Params {
    uint M;          // number of indices
    uint inner_v16;  // inner_elems / 16 (each unit = 16 bf16 = 32 bytes)
    uint V;          // table.shape[0]
    uint idx_is_u32; // 0 = int32 (negative indices wrap), 1 = uint32
};

kernel void qs_take_axis_vec16_bf16(
    const device bfloat16_t* table      [[buffer(0)]],
    const device uint* ids_raw          [[buffer(1)]],
    device bfloat16_t* out              [[buffer(2)]],
    constant QsTakeAxisVec16Params& p   [[buffer(3)]],
    uint2 gid                           [[thread_position_in_grid]]) {
    const uint v16 = gid.x;
    const uint m = gid.y;
    if (v16 >= p.inner_v16 || m >= p.M) return;

    uint uid = 0u;
    if (p.idx_is_u32 != 0u) {
        const uint raw_id = ids_raw[m];
        uid = (raw_id < p.V) ? raw_id : 0u;
    } else {
        int id = as_type<int>(ids_raw[m]);
        if (id < 0) id += int(p.V);
        uid = (id >= 0 && uint(id) < p.V) ? uint(id) : 0u;
    }

    const bool aligned16 = ((reinterpret_cast<ulong>(table) & 15ul) == 0ul) &&
                           ((reinterpret_cast<ulong>(out) & 15ul) == 0ul);
    if (aligned16) {
        const size_t row_u4 = size_t(p.inner_v16) * 2ul;
        const size_t elem_u4 = size_t(v16) * 2ul;
        const device uint4* src = reinterpret_cast<const device uint4*>(table) + size_t(uid) * row_u4 + elem_u4;
        device uint4* dst = reinterpret_cast<device uint4*>(out) + size_t(m) * row_u4 + elem_u4;
        const uint4 v0 = src[0];
        const uint4 v1 = src[1];
        dst[0] = v0;
        dst[1] = v1;
    } else {
        const size_t row_elems = size_t(p.inner_v16) * 16ul;
        const size_t elem_base = size_t(v16) * 16ul;
        const device bfloat16_t* src = table + size_t(uid) * row_elems + elem_base;
        device bfloat16_t* dst = out + size_t(m) * row_elems + elem_base;
        for (uint k = 0; k < 16u; ++k) {
            dst[k] = src[k];
        }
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
    const bool vec8 = ((p.H & 7u) == 0u) &&
                      ((reinterpret_cast<ulong>(x_row) & 15ul) == 0ul) &&
                      ((reinterpret_cast<ulong>(o_row) & 15ul) == 0ul) &&
                      ((p.has_weight == 0u) || ((reinterpret_cast<ulong>(w) & 15ul) == 0ul));

    if (vec8) {
        const uint h_v8 = p.H >> 3;
        const device uint4* xv = reinterpret_cast<const device uint4*>(x_row);
        const device uint4* wv = reinterpret_cast<const device uint4*>(w);
        device uint4* ov = reinterpret_cast<device uint4*>(o_row);

        if (h_v8 <= 256u) {
            // Single-pass register-cached uint4 fast path (e.g. H=2048 -> h_v8=256:
            // 1 uint4 load, 1 uint4 weight load, 1 uint4 store per thread, 0 loop overhead).
            float4 x0 = float4(0.0f);
            float4 x1 = float4(0.0f);
            float sum_sq = 0.0f;
            if (tid < h_v8) {
                const uint4 xu = xv[tid];
                x0 = float4(as_type<vec<bfloat16_t, 4>>(xu.xy));
                x1 = float4(as_type<vec<bfloat16_t, 4>>(xu.zw));
                float4 sq = x0 * x0;
                sq = metal::fma(x1, x1, sq);
                sum_sq = (sq.x + sq.y) + (sq.z + sq.w);
            }
            const float sg = simd_sum(sum_sq);
            if (lane == 0u) sg_sums[sgi] = sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                float total = 0.0f;
                for (uint s = 0u; s < 8u; ++s) total += sg_sums[s];
                sg_sums[0] = metal::rsqrt(total / float(p.H) + p.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv_rms = sg_sums[0];

            if (tid < h_v8) {
                if (p.has_weight != 0u) {
                    const uint4 wu = wv[tid];
                    const float4 w0 = float4(as_type<vec<bfloat16_t, 4>>(wu.xy));
                    const float4 w1 = float4(as_type<vec<bfloat16_t, 4>>(wu.zw));
                    const uint2 lo = as_type<uint2>(bfloat4(x0 * inv_rms * w0));
                    const uint2 hi = as_type<uint2>(bfloat4(x1 * inv_rms * w1));
                    ov[tid] = uint4(lo.x, lo.y, hi.x, hi.y);
                } else {
                    const uint2 lo = as_type<uint2>(bfloat4(x0 * inv_rms));
                    const uint2 hi = as_type<uint2>(bfloat4(x1 * inv_rms));
                    ov[tid] = uint4(lo.x, lo.y, hi.x, hi.y);
                }
            }
            return;
        }

        // Vectorized uint4 path for H > 2048.
        float4 sq_acc = float4(0.0f);
        for (uint v = tid; v < h_v8; v += 256u) {
            const uint4 xu = xv[v];
            const float4 x0 = float4(as_type<vec<bfloat16_t, 4>>(xu.xy));
            const float4 x1 = float4(as_type<vec<bfloat16_t, 4>>(xu.zw));
            sq_acc = metal::fma(x0, x0, sq_acc);
            sq_acc = metal::fma(x1, x1, sq_acc);
        }
        const float sum_sq = (sq_acc.x + sq_acc.y) + (sq_acc.z + sq_acc.w);
        const float sg = simd_sum(sum_sq);
        if (lane == 0u) sg_sums[sgi] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float total = 0.0f;
            for (uint s = 0u; s < 8u; ++s) total += sg_sums[s];
            sg_sums[0] = metal::rsqrt(total / float(p.H) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = sg_sums[0];

        if (p.has_weight != 0u) {
            for (uint v = tid; v < h_v8; v += 256u) {
                const uint4 xu = xv[v];
                const uint4 wu = wv[v];
                const float4 x0 = float4(as_type<vec<bfloat16_t, 4>>(xu.xy));
                const float4 x1 = float4(as_type<vec<bfloat16_t, 4>>(xu.zw));
                const float4 w0 = float4(as_type<vec<bfloat16_t, 4>>(wu.xy));
                const float4 w1 = float4(as_type<vec<bfloat16_t, 4>>(wu.zw));
                const uint2 lo = as_type<uint2>(bfloat4(x0 * inv_rms * w0));
                const uint2 hi = as_type<uint2>(bfloat4(x1 * inv_rms * w1));
                ov[v] = uint4(lo.x, lo.y, hi.x, hi.y);
            }
        } else {
            for (uint v = tid; v < h_v8; v += 256u) {
                const uint4 xu = xv[v];
                const float4 x0 = float4(as_type<vec<bfloat16_t, 4>>(xu.xy));
                const float4 x1 = float4(as_type<vec<bfloat16_t, 4>>(xu.zw));
                const uint2 lo = as_type<uint2>(bfloat4(x0 * inv_rms));
                const uint2 hi = as_type<uint2>(bfloat4(x1 * inv_rms));
                ov[v] = uint4(lo.x, lo.y, hi.x, hi.y);
            }
        }
        return;
    }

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

// Exact MLX-order RMSNorm for BF16 (`QUICKSILVER_MATH_ORDER=mlx`):
// matches MLX `rms_norm.metal` (`N_READS=4`, contiguous lane reads, `simd_sum`
// reduction tree, `metal::precise::rsqrt`, and BF16 cast before weight multiply).
// Single-pass `vec<bfloat16_t, 4>` register-cached fast path (when `H <= lsize * 4` and 8B-aligned)
// eliminates the second DRAM read of `x` and skips TG barriers when `lsize <= 32`, staying 0-ULP exact.
kernel void qs_rms_norm_mlx_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device bfloat16_t* out     [[buffer(2)]],
    constant QsRmsNormParams& p [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lsize                 [[threads_per_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgi                   [[simdgroup_index_in_threadgroup]]) {
    if (tgid >= p.M) return;
    const device bfloat16_t* x_row = x + size_t(tgid) * size_t(p.H);
    device bfloat16_t* o_row = out + size_t(tgid) * size_t(p.H);

    threadgroup float local_sums[32];
    threadgroup float local_inv_rms[1];

    const uint stride = lsize * 4u;
    const bool single_pass = (p.H <= stride) && ((p.H & 3u) == 0u) &&
        ((reinterpret_cast<ulong>(x_row) & 7ul) == 0ul) &&
        ((reinterpret_cast<ulong>(o_row) & 7ul) == 0ul) &&
        ((p.has_weight == 0u) || ((reinterpret_cast<ulong>(w) & 7ul) == 0ul));

    vec<bfloat16_t, 4> cached_x = vec<bfloat16_t, 4>(bfloat16_t(0.0f));
    float acc = 0.0f;
    if (single_pass) {
        const uint base = tid * 4u;
        if (base < p.H) {
            cached_x = *(const device vec<bfloat16_t, 4>*)(x_row + base);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                const float v = float(cached_x[i]);
                acc += v * v;
            }
        }
    } else {
        for (uint base = tid * 4u; base < p.H; base += stride) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint h = base + i;
                if (h < p.H) {
                    const float v = float(x_row[h]);
                    acc += v * v;
                }
            }
        }
    }
    acc = simd_sum(acc);
    float inv_rms;
    if (lsize <= 32u) {
        inv_rms = simd_broadcast(metal::precise::rsqrt(acc / float(p.H) + p.eps), 0u);
    } else {
        if (sgi == 0u) local_sums[lane] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) local_sums[sgi] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u) {
            const float total = simd_sum(local_sums[lane]);
            if (lane == 0u) {
                local_inv_rms[0] = metal::precise::rsqrt(total / float(p.H) + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv_rms = local_inv_rms[0];
    }

    if (single_pass) {
        const uint base = tid * 4u;
        if (base < p.H) {
            vec<bfloat16_t, 4> ov;
            if (p.has_weight != 0u) {
                const vec<bfloat16_t, 4> wv = *(const device vec<bfloat16_t, 4>*)(w + base);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 4u; ++i) {
                    ov[i] = wv[i] * bfloat16_t(float(cached_x[i]) * inv_rms);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 4u; ++i) {
                    ov[i] = bfloat16_t(float(cached_x[i]) * inv_rms);
                }
            }
            *(device vec<bfloat16_t, 4>*)(o_row + base) = ov;
        }
    } else if (p.has_weight != 0u) {
        for (uint base = tid * 4u; base < p.H; base += stride) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint h = base + i;
                if (h < p.H) {
                    o_row[h] = w[h] * bfloat16_t(float(x_row[h]) * inv_rms);
                }
            }
        }
    } else {
        for (uint base = tid * 4u; base < p.H; base += stride) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint h = base + i;
                if (h < p.H) {
                    o_row[h] = bfloat16_t(float(x_row[h]) * inv_rms);
                }
            }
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

// Exact MLX-order RMSNorm for float32 (`QUICKSILVER_MATH_ORDER=mlx`):
// matches MLX `rms_norm.metal` (`N_READS=4`, contiguous lane reads, non-FMA `acc += v * v`,
// `simd_sum` reduction tree, `metal::precise::rsqrt`, `w[h] * (x_row[h] * inv_rms)`).
kernel void qs_rms_norm_mlx_f32(
    const device float* x      [[buffer(0)]],
    const device float* w      [[buffer(1)]],
    device float* out          [[buffer(2)]],
    constant QsRmsNormParams& p [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lsize                 [[threads_per_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgi                   [[simdgroup_index_in_threadgroup]]) {
    if (tgid >= p.M) return;
    const device float* x_row = x + size_t(tgid) * size_t(p.H);
    device float* o_row = out + size_t(tgid) * size_t(p.H);

    threadgroup float local_sums[32];
    threadgroup float local_inv_rms[1];

    float acc = 0.0f;
    const uint stride = lsize * 4u;
    for (uint base = tid * 4u; base < p.H; base += stride) {
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint h = base + i;
            if (h < p.H) {
                const float v = x_row[h];
                acc += v * v;
            }
        }
    }
    acc = simd_sum(acc);
    if (sgi == 0u) local_sums[lane] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) local_sums[sgi] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u) {
        const float total = simd_sum(local_sums[lane]);
        if (lane == 0u) {
            local_inv_rms[0] = metal::precise::rsqrt(total / float(p.H) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = local_inv_rms[0];

    if (p.has_weight != 0u) {
        for (uint base = tid * 4u; base < p.H; base += stride) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint h = base + i;
                if (h < p.H) {
                    o_row[h] = w[h] * (x_row[h] * inv_rms);
                }
            }
        }
    } else {
        for (uint base = tid * 4u; base < p.H; base += stride) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint h = base + i;
                if (h < p.H) {
                    o_row[h] = x_row[h] * inv_rms;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Deterministic BF16 GEMV/GEMM (`qs_bf16_gemm_nt`, `qs_bf16_gemm_nt_bm8`,
//    `qs_bf16_gemm_nn`, `qs_bf16_gemm_nn_bm8`)
//    Row-invariant across M = 1..15: `bm8` kernels match `M=1` 0-ULP bit-for-bit.
// ---------------------------------------------------------------------------
struct QsGemmParams {
    uint M;
    uint N;
    uint K;
    uint _pad;
};

inline float qs_bf16_nt_acc8(
    const device bfloat16_t* x_row,
    uint k,
    bool x_al16,
    float4 w0,
    float4 w1,
    float acc) {
    float4 x0, x1;
    if (x_al16) {
        const uint4 xu = *(const device uint4*)(x_row + k);
        x0 = float4(as_type<vec<bfloat16_t, 4>>(xu.xy));
        x1 = float4(as_type<vec<bfloat16_t, 4>>(xu.zw));
    } else {
        x0 = float4(float(x_row[k + 0u]), float(x_row[k + 1u]), float(x_row[k + 2u]), float(x_row[k + 3u]));
        x1 = float4(float(x_row[k + 4u]), float(x_row[k + 5u]), float(x_row[k + 6u]), float(x_row[k + 7u]));
    }
    float4 dp = x0 * w0;
    dp = metal::fma(x1, w1, dp);
    return acc + ((dp.x + dp.y) + (dp.z + dp.w));
}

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
    if ((p.K & 7u) == 0u) {
        const bool x_al16 = (reinterpret_cast<ulong>(x_row) & 15ul) == 0ul;
        const bool w_al16 = (reinterpret_cast<ulong>(w_row) & 15ul) == 0ul;
        for (uint k = lk * 8u; k < p.K; k += 64u) {
            float4 w0, w1;
            if (w_al16) {
                const uint4 wu = *(const device uint4*)(w_row + k);
                w0 = float4(as_type<vec<bfloat16_t, 4>>(wu.xy));
                w1 = float4(as_type<vec<bfloat16_t, 4>>(wu.zw));
            } else {
                w0 = float4(float(w_row[k + 0u]), float(w_row[k + 1u]), float(w_row[k + 2u]), float(w_row[k + 3u]));
                w1 = float4(float(w_row[k + 4u]), float(w_row[k + 5u]), float(w_row[k + 6u]), float(w_row[k + 7u]));
            }
            acc = qs_bf16_nt_acc8(x_row, k, x_al16, w0, w1, acc);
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

// 3b. Shape-Optimized Multi-Row BM=8 BF16 NT GEMM (`qs_bf16_gemm_nt_bm8`)
//     Matches `qs_bf16_gemm_nt` with exact 0-ULP bit-for-bit row invariance across M = 1..15
//     when (K % 8) == 0.
//     Tile: BM = 8 rows x BN = 8 cols, TG = 128 threads (4 simdgroups x 2 cols/sg).
//     Each 16-lane column slice splits rows into two lockstep 8-lane halves (rows 0..3 & 4..7)
//     coalescing onto ONE 128-byte BF16 weight load per 64-element K step (up to 8x DRAM reuse).
//     Grid: (ceil(M / 8), ceil(N / 8), 1) threadgroups, TG: (128, 1, 1).
kernel void qs_bf16_gemm_nt_bm8(
    const device bfloat16_t* x [[buffer(0)]], // [M, K]
    const device bfloat16_t* w [[buffer(1)]], // [N, K]
    device bfloat16_t* y       [[buffer(2)]], // [M, N]
    constant QsGemmParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint m0 = tgid.x * 8u;
    const uint n = tgid.y * 8u + sgi * 2u + (lane >> 4);
    const uint sub = lane & 15u;
    const uint row_half = sub >> 3;
    const uint lk = sub & 7u;
    if (m0 >= p.M || n >= p.N) return;

    const uint m_len = min(8u, p.M - m0);
    const uint r_base = row_half * 4u;
    if (r_base >= m_len) return;
    const uint r_cnt = min(4u, m_len - r_base);
    const uint m_base = m0 + r_base;

    const device bfloat16_t* w_row = w + size_t(n) * size_t(p.K);
    const device bfloat16_t* x_r0 = x + size_t(m_base) * size_t(p.K);
    const device bfloat16_t* x_r1 = x + size_t(m_base + ((r_cnt > 1u) ? 1u : 0u)) * size_t(p.K);
    const device bfloat16_t* x_r2 = x + size_t(m_base + ((r_cnt > 2u) ? 2u : 0u)) * size_t(p.K);
    const device bfloat16_t* x_r3 = x + size_t(m_base + ((r_cnt > 3u) ? 3u : 0u)) * size_t(p.K);

    const bool x_al16 = ((reinterpret_cast<ulong>(x) & 15ul) == 0ul) && ((p.K & 7u) == 0u);
    const bool w_al16 = ((reinterpret_cast<ulong>(w_row) & 15ul) == 0ul);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (uint k = lk * 8u; k < p.K; k += 64u) {
        float4 w0, w1;
        if (w_al16) {
            const uint4 wu = *(const device uint4*)(w_row + k);
            w0 = float4(as_type<vec<bfloat16_t, 4>>(wu.xy));
            w1 = float4(as_type<vec<bfloat16_t, 4>>(wu.zw));
        } else {
            w0 = float4(float(w_row[k + 0u]), float(w_row[k + 1u]), float(w_row[k + 2u]), float(w_row[k + 3u]));
            w1 = float4(float(w_row[k + 4u]), float(w_row[k + 5u]), float(w_row[k + 6u]), float(w_row[k + 7u]));
        }

        acc0 = qs_bf16_nt_acc8(x_r0, k, x_al16, w0, w1, acc0);
        if (r_cnt > 1u) acc1 = qs_bf16_nt_acc8(x_r1, k, x_al16, w0, w1, acc1);
        if (r_cnt > 2u) acc2 = qs_bf16_nt_acc8(x_r2, k, x_al16, w0, w1, acc2);
        if (r_cnt > 3u) acc3 = qs_bf16_nt_acc8(x_r3, k, x_al16, w0, w1, acc3);
    }

    acc0 += simd_shuffle_xor(acc0, 4);
    acc0 += simd_shuffle_xor(acc0, 2);
    acc0 += simd_shuffle_xor(acc0, 1);
    if (lk == 0u) y[size_t(m_base + 0u) * size_t(p.N) + size_t(n)] = bfloat16_t(acc0);

    if (r_cnt > 1u) {
        acc1 += simd_shuffle_xor(acc1, 4);
        acc1 += simd_shuffle_xor(acc1, 2);
        acc1 += simd_shuffle_xor(acc1, 1);
        if (lk == 0u) y[size_t(m_base + 1u) * size_t(p.N) + size_t(n)] = bfloat16_t(acc1);
    }
    if (r_cnt > 2u) {
        acc2 += simd_shuffle_xor(acc2, 4);
        acc2 += simd_shuffle_xor(acc2, 2);
        acc2 += simd_shuffle_xor(acc2, 1);
        if (lk == 0u) y[size_t(m_base + 2u) * size_t(p.N) + size_t(n)] = bfloat16_t(acc2);
    }
    if (r_cnt > 3u) {
        acc3 += simd_shuffle_xor(acc3, 4);
        acc3 += simd_shuffle_xor(acc3, 2);
        acc3 += simd_shuffle_xor(acc3, 1);
        if (lk == 0u) y[size_t(m_base + 3u) * size_t(p.N) + size_t(n)] = bfloat16_t(acc3);
    }
}

// 3b-fast. High-Occupancy Small-N BM=8 BF16 NT GEMM (`qs_bf16_gemm_nt_small_n_bm8`)
//          Targeted at MoE router (M=4..8, N=256, K=2048 -> 256 TGs = 3.2 TGs/core on 80 cores)
//          and other small-N NT projections (2 <= M <= 15, N <= 1024, (K % 8) == 0).
//          Tile: BM = 8 rows x BN = 1 col, TG = 32 threads (1 simdgroup, all 32 lanes along K).
//          - Each lane loads 1 uint4 (8 bf16 = 16 B) -> 512 B/step across simdgroup (only 8 iters at K=2048).
//          - Software-pipelined w_row prefetch + float4 FMA accumulators (zero horizontal adds in loop).
//          - Loads w_row ONCE per up to 8 rows; 0 B TG SRAM; deterministic 32-lane simd_sum reduction.
//          Grid: (ceil(M / 8), N, 1) threadgroups, TG: (32, 1, 1).
inline float4 qs_bf16_nt_f4_fma8(
    const device bfloat16_t* x_ptr,
    float4 w0,
    float4 w1,
    float4 acc) {
    const uint4 xu = *(const device uint4*)(x_ptr);
    acc = metal::fma(float4(as_type<vec<bfloat16_t, 4>>(xu.xy)), w0, acc);
    return metal::fma(float4(as_type<vec<bfloat16_t, 4>>(xu.zw)), w1, acc);
}

inline float4 qs_bf16_nt_f4_fma8_unaligned(
    const device bfloat16_t* x_ptr,
    float4 w0,
    float4 w1,
    float4 acc) {
    const float4 x0 = float4(float(x_ptr[0]), float(x_ptr[1]), float(x_ptr[2]), float(x_ptr[3]));
    const float4 x1 = float4(float(x_ptr[4]), float(x_ptr[5]), float(x_ptr[6]), float(x_ptr[7]));
    acc = metal::fma(x0, w0, acc);
    return metal::fma(x1, w1, acc);
}

inline void qs_bf16_f4_reduce_store(
    float4 acc,
    uint lane,
    device bfloat16_t* dst) {
    const float s = simd_sum((acc.x + acc.y) + (acc.z + acc.w));
    if (lane == 0u) *dst = bfloat16_t(s);
}

kernel void qs_bf16_gemm_nt_small_n_bm8(
    const device bfloat16_t* x [[buffer(0)]], // [M, K]
    const device bfloat16_t* w [[buffer(1)]], // [N, K]
    device bfloat16_t* y       [[buffer(2)]], // [M, N]
    constant QsGemmParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint m0 = tgid.x * 8u;
    const uint n = tgid.y;
    if (m0 >= p.M || n >= p.N) return;

    const uint m_len = min(8u, p.M - m0);
    const size_t stride_k = size_t(p.K);
    const size_t stride_n = size_t(p.N);
    const device bfloat16_t* w_row = w + size_t(n) * stride_k;
    const device bfloat16_t* x_base = x + size_t(m0) * stride_k;
    device bfloat16_t* y_col = y + size_t(m0) * stride_n + size_t(n);

    const bool x_al16 = ((reinterpret_cast<ulong>(x) & 15ul) == 0ul) && ((p.K & 7u) == 0u);
    const bool w_al16 = ((reinterpret_cast<ulong>(w_row) & 15ul) == 0ul) && ((p.K & 7u) == 0u);
    const uint k_init = lane * 8u;

    if (x_al16 && w_al16 && m_len == 8u) {
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        float4 acc2 = float4(0.0f);
        float4 acc3 = float4(0.0f);
        float4 acc4 = float4(0.0f);
        float4 acc5 = float4(0.0f);
        float4 acc6 = float4(0.0f);
        float4 acc7 = float4(0.0f);
        if (k_init < p.K) {
            uint4 wu = *(const device uint4*)(w_row + k_init);
            #pragma clang loop unroll_count(2)
            for (uint k = k_init; k < p.K; k += 256u) {
                const float4 w0 = float4(as_type<vec<bfloat16_t, 4>>(wu.xy));
                const float4 w1 = float4(as_type<vec<bfloat16_t, 4>>(wu.zw));
                if (k + 256u < p.K) {
                    wu = *(const device uint4*)(w_row + k + 256u);
                }
                const device bfloat16_t* xk = x_base + size_t(k);
                acc0 = qs_bf16_nt_f4_fma8(xk + 0u * stride_k, w0, w1, acc0);
                acc1 = qs_bf16_nt_f4_fma8(xk + 1u * stride_k, w0, w1, acc1);
                acc2 = qs_bf16_nt_f4_fma8(xk + 2u * stride_k, w0, w1, acc2);
                acc3 = qs_bf16_nt_f4_fma8(xk + 3u * stride_k, w0, w1, acc3);
                acc4 = qs_bf16_nt_f4_fma8(xk + 4u * stride_k, w0, w1, acc4);
                acc5 = qs_bf16_nt_f4_fma8(xk + 5u * stride_k, w0, w1, acc5);
                acc6 = qs_bf16_nt_f4_fma8(xk + 6u * stride_k, w0, w1, acc6);
                acc7 = qs_bf16_nt_f4_fma8(xk + 7u * stride_k, w0, w1, acc7);
            }
        }
        qs_bf16_f4_reduce_store(acc0, lane, y_col + 0u * stride_n);
        qs_bf16_f4_reduce_store(acc1, lane, y_col + 1u * stride_n);
        qs_bf16_f4_reduce_store(acc2, lane, y_col + 2u * stride_n);
        qs_bf16_f4_reduce_store(acc3, lane, y_col + 3u * stride_n);
        qs_bf16_f4_reduce_store(acc4, lane, y_col + 4u * stride_n);
        qs_bf16_f4_reduce_store(acc5, lane, y_col + 5u * stride_n);
        qs_bf16_f4_reduce_store(acc6, lane, y_col + 6u * stride_n);
        qs_bf16_f4_reduce_store(acc7, lane, y_col + 7u * stride_n);
        return;
    }

    if (x_al16 && w_al16 && m_len == 4u) {
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        float4 acc2 = float4(0.0f);
        float4 acc3 = float4(0.0f);
        if (k_init < p.K) {
            uint4 wu = *(const device uint4*)(w_row + k_init);
            #pragma clang loop unroll_count(2)
            for (uint k = k_init; k < p.K; k += 256u) {
                const float4 w0 = float4(as_type<vec<bfloat16_t, 4>>(wu.xy));
                const float4 w1 = float4(as_type<vec<bfloat16_t, 4>>(wu.zw));
                if (k + 256u < p.K) {
                    wu = *(const device uint4*)(w_row + k + 256u);
                }
                const device bfloat16_t* xk = x_base + size_t(k);
                acc0 = qs_bf16_nt_f4_fma8(xk + 0u * stride_k, w0, w1, acc0);
                acc1 = qs_bf16_nt_f4_fma8(xk + 1u * stride_k, w0, w1, acc1);
                acc2 = qs_bf16_nt_f4_fma8(xk + 2u * stride_k, w0, w1, acc2);
                acc3 = qs_bf16_nt_f4_fma8(xk + 3u * stride_k, w0, w1, acc3);
            }
        }
        qs_bf16_f4_reduce_store(acc0, lane, y_col + 0u * stride_n);
        qs_bf16_f4_reduce_store(acc1, lane, y_col + 1u * stride_n);
        qs_bf16_f4_reduce_store(acc2, lane, y_col + 2u * stride_n);
        qs_bf16_f4_reduce_store(acc3, lane, y_col + 3u * stride_n);
        return;
    }

    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    float4 acc2 = float4(0.0f);
    float4 acc3 = float4(0.0f);
    float4 acc4 = float4(0.0f);
    float4 acc5 = float4(0.0f);
    float4 acc6 = float4(0.0f);
    float4 acc7 = float4(0.0f);

    if (x_al16 && w_al16) {
        if (k_init < p.K) {
            uint4 wu = *(const device uint4*)(w_row + k_init);
            for (uint k = k_init; k < p.K; k += 256u) {
                const float4 w0 = float4(as_type<vec<bfloat16_t, 4>>(wu.xy));
                const float4 w1 = float4(as_type<vec<bfloat16_t, 4>>(wu.zw));
                if (k + 256u < p.K) {
                    wu = *(const device uint4*)(w_row + k + 256u);
                }
                const device bfloat16_t* xk = x_base + size_t(k);
                acc0 = qs_bf16_nt_f4_fma8(xk + 0u * stride_k, w0, w1, acc0);
                if (m_len > 1u) acc1 = qs_bf16_nt_f4_fma8(xk + 1u * stride_k, w0, w1, acc1);
                if (m_len > 2u) acc2 = qs_bf16_nt_f4_fma8(xk + 2u * stride_k, w0, w1, acc2);
                if (m_len > 3u) acc3 = qs_bf16_nt_f4_fma8(xk + 3u * stride_k, w0, w1, acc3);
                if (m_len > 4u) acc4 = qs_bf16_nt_f4_fma8(xk + 4u * stride_k, w0, w1, acc4);
                if (m_len > 5u) acc5 = qs_bf16_nt_f4_fma8(xk + 5u * stride_k, w0, w1, acc5);
                if (m_len > 6u) acc6 = qs_bf16_nt_f4_fma8(xk + 6u * stride_k, w0, w1, acc6);
                if (m_len > 7u) acc7 = qs_bf16_nt_f4_fma8(xk + 7u * stride_k, w0, w1, acc7);
            }
        }
    } else {
        for (uint k = k_init; k < p.K; k += 256u) {
            const float4 w0 = float4(float(w_row[k + 0u]), float(w_row[k + 1u]), float(w_row[k + 2u]), float(w_row[k + 3u]));
            const float4 w1 = float4(float(w_row[k + 4u]), float(w_row[k + 5u]), float(w_row[k + 6u]), float(w_row[k + 7u]));
            const device bfloat16_t* xk = x_base + size_t(k);
            acc0 = qs_bf16_nt_f4_fma8_unaligned(xk + 0u * stride_k, w0, w1, acc0);
            if (m_len > 1u) acc1 = qs_bf16_nt_f4_fma8_unaligned(xk + 1u * stride_k, w0, w1, acc1);
            if (m_len > 2u) acc2 = qs_bf16_nt_f4_fma8_unaligned(xk + 2u * stride_k, w0, w1, acc2);
            if (m_len > 3u) acc3 = qs_bf16_nt_f4_fma8_unaligned(xk + 3u * stride_k, w0, w1, acc3);
            if (m_len > 4u) acc4 = qs_bf16_nt_f4_fma8_unaligned(xk + 4u * stride_k, w0, w1, acc4);
            if (m_len > 5u) acc5 = qs_bf16_nt_f4_fma8_unaligned(xk + 5u * stride_k, w0, w1, acc5);
            if (m_len > 6u) acc6 = qs_bf16_nt_f4_fma8_unaligned(xk + 6u * stride_k, w0, w1, acc6);
            if (m_len > 7u) acc7 = qs_bf16_nt_f4_fma8_unaligned(xk + 7u * stride_k, w0, w1, acc7);
        }
    }

    qs_bf16_f4_reduce_store(acc0, lane, y_col + 0u * stride_n);
    if (m_len > 1u) qs_bf16_f4_reduce_store(acc1, lane, y_col + 1u * stride_n);
    if (m_len > 2u) qs_bf16_f4_reduce_store(acc2, lane, y_col + 2u * stride_n);
    if (m_len > 3u) qs_bf16_f4_reduce_store(acc3, lane, y_col + 3u * stride_n);
    if (m_len > 4u) qs_bf16_f4_reduce_store(acc4, lane, y_col + 4u * stride_n);
    if (m_len > 5u) qs_bf16_f4_reduce_store(acc5, lane, y_col + 5u * stride_n);
    if (m_len > 6u) qs_bf16_f4_reduce_store(acc6, lane, y_col + 6u * stride_n);
    if (m_len > 7u) qs_bf16_f4_reduce_store(acc7, lane, y_col + 7u * stride_n);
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

// 3c. Shape-Optimized Multi-Row BM=8 BF16 NN GEMM (`qs_bf16_gemm_nn_bm8`)
//     Matches `qs_bf16_gemm_nn` with exact 0-ULP bit-for-bit row invariance across M = 1..15.
//     Tile: BM = 8 rows x BN = 8 cols, TG = 128 threads (4 simdgroups x 2 cols/sg).
//     Each 16-lane column slice splits rows into two lockstep 8-lane halves (rows 0..3 & 4..7)
//     sharing the exact same `W[k, n]` load (up to 8x DRAM weight reuse, 4x unrolled K loop).
//     Grid: (ceil(M / 8), ceil(N / 8), 1) threadgroups, TG: (128, 1, 1).
kernel void qs_bf16_gemm_nn_bm8(
    const device bfloat16_t* x [[buffer(0)]], // [M, K]
    const device bfloat16_t* w [[buffer(1)]], // [K, N]
    device bfloat16_t* y       [[buffer(2)]], // [M, N]
    constant QsGemmParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint m0 = tgid.x * 8u;
    const uint n = tgid.y * 8u + sgi * 2u + (lane >> 4);
    const uint sub = lane & 15u;
    const uint row_half = sub >> 3;
    const uint lk = sub & 7u;
    if (m0 >= p.M || n >= p.N) return;

    const uint m_len = min(8u, p.M - m0);
    const uint r_base = row_half * 4u;
    if (r_base >= m_len) return;
    const uint r_cnt = min(4u, m_len - r_base);
    const uint m_base = m0 + r_base;

    const device bfloat16_t* x_r0 = x + size_t(m_base) * size_t(p.K);
    const device bfloat16_t* x_r1 = x + size_t(m_base + ((r_cnt > 1u) ? 1u : 0u)) * size_t(p.K);
    const device bfloat16_t* x_r2 = x + size_t(m_base + ((r_cnt > 2u) ? 2u : 0u)) * size_t(p.K);
    const device bfloat16_t* x_r3 = x + size_t(m_base + ((r_cnt > 3u) ? 3u : 0u)) * size_t(p.K);
    const size_t stride_n = size_t(p.N);
    const device bfloat16_t* w_col = w + size_t(n);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    uint k = lk;
    for (; k + 24u < p.K; k += 32u) {
        const float wv0 = float(w_col[size_t(k +  0u) * stride_n]);
        const float wv1 = float(w_col[size_t(k +  8u) * stride_n]);
        const float wv2 = float(w_col[size_t(k + 16u) * stride_n]);
        const float wv3 = float(w_col[size_t(k + 24u) * stride_n]);

        acc0 = metal::fma(float(x_r0[k +  0u]), wv0, acc0);
        acc0 = metal::fma(float(x_r0[k +  8u]), wv1, acc0);
        acc0 = metal::fma(float(x_r0[k + 16u]), wv2, acc0);
        acc0 = metal::fma(float(x_r0[k + 24u]), wv3, acc0);
        if (r_cnt > 1u) {
            acc1 = metal::fma(float(x_r1[k +  0u]), wv0, acc1);
            acc1 = metal::fma(float(x_r1[k +  8u]), wv1, acc1);
            acc1 = metal::fma(float(x_r1[k + 16u]), wv2, acc1);
            acc1 = metal::fma(float(x_r1[k + 24u]), wv3, acc1);
        }
        if (r_cnt > 2u) {
            acc2 = metal::fma(float(x_r2[k +  0u]), wv0, acc2);
            acc2 = metal::fma(float(x_r2[k +  8u]), wv1, acc2);
            acc2 = metal::fma(float(x_r2[k + 16u]), wv2, acc2);
            acc2 = metal::fma(float(x_r2[k + 24u]), wv3, acc2);
        }
        if (r_cnt > 3u) {
            acc3 = metal::fma(float(x_r3[k +  0u]), wv0, acc3);
            acc3 = metal::fma(float(x_r3[k +  8u]), wv1, acc3);
            acc3 = metal::fma(float(x_r3[k + 16u]), wv2, acc3);
            acc3 = metal::fma(float(x_r3[k + 24u]), wv3, acc3);
        }
    }
    for (; k < p.K; k += 8u) {
        const float wv = float(w_col[size_t(k) * stride_n]);
        acc0 = metal::fma(float(x_r0[k]), wv, acc0);
        if (r_cnt > 1u) acc1 = metal::fma(float(x_r1[k]), wv, acc1);
        if (r_cnt > 2u) acc2 = metal::fma(float(x_r2[k]), wv, acc2);
        if (r_cnt > 3u) acc3 = metal::fma(float(x_r3[k]), wv, acc3);
    }

    acc0 += simd_shuffle_xor(acc0, 4);
    acc0 += simd_shuffle_xor(acc0, 2);
    acc0 += simd_shuffle_xor(acc0, 1);
    if (lk == 0u) y[size_t(m_base + 0u) * stride_n + size_t(n)] = bfloat16_t(acc0);

    if (r_cnt > 1u) {
        acc1 += simd_shuffle_xor(acc1, 4);
        acc1 += simd_shuffle_xor(acc1, 2);
        acc1 += simd_shuffle_xor(acc1, 1);
        if (lk == 0u) y[size_t(m_base + 1u) * stride_n + size_t(n)] = bfloat16_t(acc1);
    }
    if (r_cnt > 2u) {
        acc2 += simd_shuffle_xor(acc2, 4);
        acc2 += simd_shuffle_xor(acc2, 2);
        acc2 += simd_shuffle_xor(acc2, 1);
        if (lk == 0u) y[size_t(m_base + 2u) * stride_n + size_t(n)] = bfloat16_t(acc2);
    }
    if (r_cnt > 3u) {
        acc3 += simd_shuffle_xor(acc3, 4);
        acc3 += simd_shuffle_xor(acc3, 2);
        acc3 += simd_shuffle_xor(acc3, 1);
        if (lk == 0u) y[size_t(m_base + 3u) * stride_n + size_t(n)] = bfloat16_t(acc3);
    }
}

// 3c-fast. Coalesced High-Occupancy Small-N BF16 NN GEMM (`qs_bf16_gemm_nn_small_n_bm8`)
//          Computes `Y[M, N] = X[M, K] @ W[K, N]` for 2 <= M <= 15, N <= 1024 (e.g. MoE router
//          `X[4..8, 2048] @ W[2048, 256]` -> 64..128 TGs x 4 sgs = 256..512 sgs on 80 M5 Ultra cores).
//          Tile: BM = 4 rows x BN = 4 contiguous cols per TG, TG = (128, 1, 1) (4 sgs splitting K).
//          - Coalesced 64-bit `uint2` weight loads of `W[k, n0..n0+3]` (reused across all 4 rows -> 16 FMAs/iter).
//          - Software-pipelined `W` prefetch, zero horizontal adds in K-loop, 256 B TG SRAM.
//          - 100% deterministic (simd_sum + fixed 4-sg tree reduction), zero float atomics.
//          Grid: (ceil(M / 4), ceil(N / 4), 1) threadgroups, TG: (128, 1, 1).
kernel void qs_bf16_gemm_nn_small_n_bm8(
    const device bfloat16_t* x [[buffer(0)]], // [M, K]
    const device bfloat16_t* w [[buffer(1)]], // [K, N]
    device bfloat16_t* y       [[buffer(2)]], // [M, N]
    constant QsGemmParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint m0 = tgid.x * 4u;
    const uint n0 = tgid.y * 4u;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint m_len = min(4u, p.M - m0);
    const size_t stride_k = size_t(p.K);
    const size_t stride_n = size_t(p.N);

    const device bfloat16_t* x_r0 = x + size_t(m0) * stride_k;
    const device bfloat16_t* x_r1 = x + size_t(m0 + ((m_len > 1u) ? 1u : 0u)) * stride_k;
    const device bfloat16_t* x_r2 = x + size_t(m0 + ((m_len > 2u) ? 2u : 0u)) * stride_k;
    const device bfloat16_t* x_r3 = x + size_t(m0 + ((m_len > 3u) ? 3u : 0u)) * stride_k;
    const device bfloat16_t* w_col = w + size_t(n0);

    const bool n_full = (n0 + 4u <= p.N);
    const bool w_al8 = n_full && ((p.N & 3u) == 0u) && ((reinterpret_cast<ulong>(w) & 7ul) == 0ul);

    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    float4 acc2 = float4(0.0f);
    float4 acc3 = float4(0.0f);

    if (w_al8 && m_len == 4u) {
        if (tid < p.K) {
            uint2 wu = *(const device uint2*)(w_col + size_t(tid) * stride_n);
            #pragma clang loop unroll_count(2)
            for (uint k = tid; k < p.K; k += 128u) {
                const float4 w4 = float4(as_type<vec<bfloat16_t, 4>>(wu));
                if (k + 128u < p.K) {
                    wu = *(const device uint2*)(w_col + size_t(k + 128u) * stride_n);
                }
                const float x0 = float(x_r0[k]);
                const float x1 = float(x_r1[k]);
                const float x2 = float(x_r2[k]);
                const float x3 = float(x_r3[k]);
                acc0 = metal::fma(float4(x0), w4, acc0);
                acc1 = metal::fma(float4(x1), w4, acc1);
                acc2 = metal::fma(float4(x2), w4, acc2);
                acc3 = metal::fma(float4(x3), w4, acc3);
            }
        }
    } else if (w_al8) {
        if (tid < p.K) {
            uint2 wu = *(const device uint2*)(w_col + size_t(tid) * stride_n);
            for (uint k = tid; k < p.K; k += 128u) {
                const float4 w4 = float4(as_type<vec<bfloat16_t, 4>>(wu));
                if (k + 128u < p.K) {
                    wu = *(const device uint2*)(w_col + size_t(k + 128u) * stride_n);
                }
                acc0 = metal::fma(float4(float(x_r0[k])), w4, acc0);
                if (m_len > 1u) acc1 = metal::fma(float4(float(x_r1[k])), w4, acc1);
                if (m_len > 2u) acc2 = metal::fma(float4(float(x_r2[k])), w4, acc2);
            }
        }
    } else {
        const uint n_len = min(4u, p.N - n0);
        for (uint k = tid; k < p.K; k += 128u) {
            const device bfloat16_t* wk = w_col + size_t(k) * stride_n;
            const float4 w4 = float4(
                float(wk[0]),
                (n_len > 1u) ? float(wk[1]) : 0.0f,
                (n_len > 2u) ? float(wk[2]) : 0.0f,
                (n_len > 3u) ? float(wk[3]) : 0.0f);
            acc0 = metal::fma(float4(float(x_r0[k])), w4, acc0);
            if (m_len > 1u) acc1 = metal::fma(float4(float(x_r1[k])), w4, acc1);
            if (m_len > 2u) acc2 = metal::fma(float4(float(x_r2[k])), w4, acc2);
            if (m_len > 3u) acc3 = metal::fma(float4(float(x_r3[k])), w4, acc3);
        }
    }

    threadgroup float sg_red[4][16];
    {
        const float c0 = simd_sum(acc0.x);
        const float c1 = simd_sum(acc0.y);
        const float c2 = simd_sum(acc0.z);
        const float c3 = simd_sum(acc0.w);
        if (lane == 0u) {
            sg_red[sgi][0] = c0;
            sg_red[sgi][1] = c1;
            sg_red[sgi][2] = c2;
            sg_red[sgi][3] = c3;
        }
    }
    if (m_len > 1u) {
        const float c0 = simd_sum(acc1.x);
        const float c1 = simd_sum(acc1.y);
        const float c2 = simd_sum(acc1.z);
        const float c3 = simd_sum(acc1.w);
        if (lane == 0u) {
            sg_red[sgi][4] = c0;
            sg_red[sgi][5] = c1;
            sg_red[sgi][6] = c2;
            sg_red[sgi][7] = c3;
        }
    }
    if (m_len > 2u) {
        const float c0 = simd_sum(acc2.x);
        const float c1 = simd_sum(acc2.y);
        const float c2 = simd_sum(acc2.z);
        const float c3 = simd_sum(acc2.w);
        if (lane == 0u) {
            sg_red[sgi][8] = c0;
            sg_red[sgi][9] = c1;
            sg_red[sgi][10] = c2;
            sg_red[sgi][11] = c3;
        }
    }
    if (m_len > 3u) {
        const float c0 = simd_sum(acc3.x);
        const float c1 = simd_sum(acc3.y);
        const float c2 = simd_sum(acc3.z);
        const float c3 = simd_sum(acc3.w);
        if (lane == 0u) {
            sg_red[sgi][12] = c0;
            sg_red[sgi][13] = c1;
            sg_red[sgi][14] = c2;
            sg_red[sgi][15] = c3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        const uint r = tid >> 2;
        const uint c = tid & 3u;
        if (r < m_len && (n0 + c) < p.N) {
            const float sum = (sg_red[0][tid] + sg_red[1][tid]) + (sg_red[2][tid] + sg_red[3][tid]);
            y[size_t(m0 + r) * stride_n + size_t(n0 + c)] = bfloat16_t(sum);
        }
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
// 3d. Exact MathOrder.mlx BF16 GEMV/GEMM (`qs_bf16_mlx_gemv_nt_*`, `qs_bf16_mlx_gemv_nn_bf16`)
//     Compiled with MathMode.precise, ZERO explicit metal::fma, matching Stock MLX `gemv.h`:
//     - `qs_bf16_mlx_gemv_nt_m1_bf16`: matches `GEMVKernel` (sn=32, tn=4, simd_shuffle_down)
//     - `qs_bf16_mlx_gemv_nt_kl32_bf16` / `_kl16_bf16`: matches `GemvWide` (vecs_per_tg=5, unroll=8,
//       metal::dot(float4, float4), simd_shuffle_down halving ladder)
//     - `qs_bf16_mlx_gemv_nn_bf16`: matches `GEMVTKernel` (SM=8, SN=4, TM=4, simd_shuffle_down(16,8,4))
// ---------------------------------------------------------------------------
kernel void qs_bf16_mlx_gemv_nt_m1_bf16(
    const device bfloat16_t* x [[buffer(0)]], // [M, K]
    const device bfloat16_t* w [[buffer(1)]], // [N, K]
    device bfloat16_t* y       [[buffer(2)]], // [M, N]
    constant QsGemmParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint m = tgid.x;
    const uint out_row = tgid.y * 4u + sgi;
    if (m >= p.M) return;

    const uint safe_row = min(out_row, p.N - 1u);
    const device bfloat16_t* x_row = x + size_t(m) * size_t(p.K);
    const device bfloat16_t* w_row = w + size_t(safe_row) * size_t(p.K);

    const uint n_iter = p.K / 128u;
    const uint last_iter = n_iter * 128u;
    const uint leftover = p.K - last_iter;

    float acc = 0.0f;
    uint bn = lane * 4u;
    for (uint it = 0u; it < n_iter; ++it) {
        #pragma clang loop unroll(full)
        for (uint tn = 0u; tn < 4u; ++tn) {
            acc += float(w_row[bn + tn]) * float(x_row[bn + tn]);
        }
        bn += 128u;
    }
    if (leftover > 0u) {
        #pragma clang loop unroll(full)
        for (uint tn = 0u; tn < 4u; ++tn) {
            if (bn + tn < p.K) {
                acc += float(w_row[bn + tn]) * float(x_row[bn + tn]);
            }
        }
    }

    acc += simd_shuffle_down(acc, 16);
    acc += simd_shuffle_down(acc, 8);
    acc += simd_shuffle_down(acc, 4);
    acc += simd_shuffle_down(acc, 2);
    acc += simd_shuffle_down(acc, 1);

    if (lane == 0u && out_row < p.N) {
        y[size_t(m) * size_t(p.N) + size_t(out_row)] = bfloat16_t(acc);
    }
}

template <int K_LANES>
inline void qs_bf16_mlx_gemv_nt_wide_impl(
    const device bfloat16_t* x,
    const device bfloat16_t* w,
    device bfloat16_t* y,
    constant QsGemmParams& p,
    uint2 tgid,
    uint sgi,
    uint lane) {
    constexpr int VECS_PER_TG = 5;
    constexpr int UNROLL = 8;
    constexpr int NUM_SG = K_LANES / 8;
    constexpr int ROWS_PER_SG = 32 / K_LANES;
    constexpr int ROWS_PER_TG = ROWS_PER_SG * NUM_SG; // 4

    const uint k_lane = lane % uint(K_LANES);
    const uint sg_row = lane / uint(K_LANES);
    const uint out_row = tgid.y * uint(ROWS_PER_TG) + uint(ROWS_PER_SG) * sgi + sg_row;
    const uint vec0 = tgid.x * uint(VECS_PER_TG);
    if (vec0 >= p.M) return;

    const uint safe_row = min(out_row, p.N - 1u);
    const device bfloat16_t* w_row = w + size_t(safe_row) * size_t(p.K);

    const uint n_v4 = p.K >> 2;
    const uint step_v4 = uint(K_LANES * UNROLL);
    const uint n_main = n_v4 - (n_v4 % step_v4);

    const bool al8 = ((reinterpret_cast<ulong>(x) & 7ul) == 0ul) &&
                     ((reinterpret_cast<ulong>(w_row) & 7ul) == 0ul);

    size_t x_off4[VECS_PER_TG];
    #pragma clang loop unroll(full)
    for (int v = 0; v < VECS_PER_TG; ++v) {
        x_off4[v] = size_t(min(vec0 + uint(v), p.M - 1u)) * size_t(n_v4);
    }

    float result[VECS_PER_TG] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    if (al8) {
        const device vec<bfloat16_t, 4>* w4 = (const device vec<bfloat16_t, 4>*)w_row;
        const device vec<bfloat16_t, 4>* x4 = (const device vec<bfloat16_t, 4>*)x;

        for (uint base = 0u; base < n_main; base += step_v4) {
            float4 wf[UNROLL];
            #pragma clang loop unroll(full)
            for (int i = 0; i < UNROLL; ++i) {
                wf[i] = float4(w4[base + uint(i) * uint(K_LANES) + k_lane]);
            }
            #pragma clang loop unroll(full)
            for (int v = 0; v < VECS_PER_TG; ++v) {
                float acc = 0.0f;
                #pragma clang loop unroll(full)
                for (int i = 0; i < UNROLL; ++i) {
                    acc += metal::dot(wf[i], float4(x4[x_off4[v] + size_t(base + uint(i) * uint(K_LANES) + k_lane)]));
                }
                result[v] += acc;
            }
        }
        for (uint idx = n_main + k_lane; idx < n_v4; idx += uint(K_LANES)) {
            const float4 wf = float4(w4[idx]);
            #pragma clang loop unroll(full)
            for (int v = 0; v < VECS_PER_TG; ++v) {
                result[v] += metal::dot(wf, float4(x4[x_off4[v] + size_t(idx)]));
            }
        }
    } else {
        for (uint base = 0u; base < n_main; base += step_v4) {
            float4 wf[UNROLL];
            #pragma clang loop unroll(full)
            for (int i = 0; i < UNROLL; ++i) {
                const uint k0 = (base + uint(i) * uint(K_LANES) + k_lane) * 4u;
                wf[i] = float4(float(w_row[k0 + 0u]), float(w_row[k0 + 1u]), float(w_row[k0 + 2u]), float(w_row[k0 + 3u]));
            }
            #pragma clang loop unroll(full)
            for (int v = 0; v < VECS_PER_TG; ++v) {
                const device bfloat16_t* xr = x + x_off4[v] * 4ul;
                float acc = 0.0f;
                #pragma clang loop unroll(full)
                for (int i = 0; i < UNROLL; ++i) {
                    const uint k0 = (base + uint(i) * uint(K_LANES) + k_lane) * 4u;
                    const float4 xf = float4(float(xr[k0 + 0u]), float(xr[k0 + 1u]), float(xr[k0 + 2u]), float(xr[k0 + 3u]));
                    acc += metal::dot(wf[i], xf);
                }
                result[v] += acc;
            }
        }
        for (uint idx = n_main + k_lane; idx < n_v4; idx += uint(K_LANES)) {
            const uint k0 = idx * 4u;
            const float4 wf = float4(float(w_row[k0 + 0u]), float(w_row[k0 + 1u]), float(w_row[k0 + 2u]), float(w_row[k0 + 3u]));
            #pragma clang loop unroll(full)
            for (int v = 0; v < VECS_PER_TG; ++v) {
                const device bfloat16_t* xr = x + x_off4[v] * 4ul;
                const float4 xf = float4(float(xr[k0 + 0u]), float(xr[k0 + 1u]), float(xr[k0 + 2u]), float(xr[k0 + 3u]));
                result[v] += metal::dot(wf, xf);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (int v = 0; v < VECS_PER_TG; ++v) {
        if (K_LANES >= 32) result[v] += simd_shuffle_down(result[v], 16);
        if (K_LANES >= 16) result[v] += simd_shuffle_down(result[v], 8);
        if (K_LANES >= 8)  result[v] += simd_shuffle_down(result[v], 4);
        if (K_LANES >= 4)  result[v] += simd_shuffle_down(result[v], 2);
        if (K_LANES >= 2)  result[v] += simd_shuffle_down(result[v], 1);
    }

    if (k_lane == 0u && out_row < p.N) {
        #pragma clang loop unroll(full)
        for (int v = 0; v < VECS_PER_TG; ++v) {
            if (vec0 + uint(v) < p.M) {
                y[size_t(vec0 + uint(v)) * size_t(p.N) + size_t(out_row)] = bfloat16_t(result[v]);
            }
        }
    }
}

kernel void qs_bf16_mlx_gemv_nt_kl32_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device bfloat16_t* y       [[buffer(2)]],
    constant QsGemmParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    qs_bf16_mlx_gemv_nt_wide_impl<32>(x, w, y, p, tgid, sgi, lane);
}

kernel void qs_bf16_mlx_gemv_nt_kl16_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device bfloat16_t* y       [[buffer(2)]],
    constant QsGemmParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    qs_bf16_mlx_gemv_nt_wide_impl<16>(x, w, y, p, tgid, sgi, lane);
}

// Exact MathOrder.mlx BF16 NN GEMV (`Y[M, N] = X[M, K] @ W[K, N]`):
// Matches Stock MLX `GEMVTKernel` (SM=8, SN=4, TM=4, non-FMA, simd_shuffle_down(16,8,4)),
// reading each W[k, col] once across up to 4 rows of X.
// Grid: (ceil(M / 4), ceil(N / 16), 1), TG: (128, 1, 1).
kernel void qs_bf16_mlx_gemv_nn_bf16(
    const device bfloat16_t* x [[buffer(0)]], // [M, K]
    const device bfloat16_t* w [[buffer(1)]], // [K, N]
    device bfloat16_t* y       [[buffer(2)]], // [M, N]
    constant QsGemmParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint m0 = tgid.x * 4u;
    const uint thrM = lane >> 2; // 0..7
    const uint thrN = lane & 3u; // 0..3
    const uint col = tgid.y * 16u + sgi * 4u + thrN;
    if (m0 >= p.M) return;

    const uint safe_col = min(col, p.N - 1u);
    const uint m_len = min(4u, p.M - m0);
    const size_t stride_k = size_t(p.K);
    const size_t stride_n = size_t(p.N);

    const device bfloat16_t* x_r0 = x + size_t(m0) * stride_k;
    const device bfloat16_t* x_r1 = x + size_t(min(m0 + 1u, p.M - 1u)) * stride_k;
    const device bfloat16_t* x_r2 = x + size_t(min(m0 + 2u, p.M - 1u)) * stride_k;
    const device bfloat16_t* x_r3 = x + size_t(min(m0 + 3u, p.M - 1u)) * stride_k;
    const device bfloat16_t* w_col = w + size_t(safe_col);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    const uint n_iter = p.K / 32u;
    const uint last_iter = n_iter * 32u;
    const uint leftover = p.K - last_iter;

    uint bm = thrM * 4u;
    for (uint it = 0u; it < n_iter; ++it) {
        const float w0 = float(w_col[size_t(bm + 0u) * stride_n]);
        const float w1 = float(w_col[size_t(bm + 1u) * stride_n]);
        const float w2 = float(w_col[size_t(bm + 2u) * stride_n]);
        const float w3 = float(w_col[size_t(bm + 3u) * stride_n]);

        acc0 += float(x_r0[bm + 0u]) * w0;
        acc0 += float(x_r0[bm + 1u]) * w1;
        acc0 += float(x_r0[bm + 2u]) * w2;
        acc0 += float(x_r0[bm + 3u]) * w3;
        if (m_len > 1u) {
            acc1 += float(x_r1[bm + 0u]) * w0;
            acc1 += float(x_r1[bm + 1u]) * w1;
            acc1 += float(x_r1[bm + 2u]) * w2;
            acc1 += float(x_r1[bm + 3u]) * w3;
        }
        if (m_len > 2u) {
            acc2 += float(x_r2[bm + 0u]) * w0;
            acc2 += float(x_r2[bm + 1u]) * w1;
            acc2 += float(x_r2[bm + 2u]) * w2;
            acc2 += float(x_r2[bm + 3u]) * w3;
        }
        if (m_len > 3u) {
            acc3 += float(x_r3[bm + 0u]) * w0;
            acc3 += float(x_r3[bm + 1u]) * w1;
            acc3 += float(x_r3[bm + 2u]) * w2;
            acc3 += float(x_r3[bm + 3u]) * w3;
        }
        bm += 32u;
    }
    if (leftover > 0u) {
        for (uint tm = 0u; tm < 4u && bm + tm < p.K; ++tm) {
            const float wv = float(w_col[size_t(bm + tm) * stride_n]);
            acc0 += float(x_r0[bm + tm]) * wv;
            if (m_len > 1u) acc1 += float(x_r1[bm + tm]) * wv;
            if (m_len > 2u) acc2 += float(x_r2[bm + tm]) * wv;
            if (m_len > 3u) acc3 += float(x_r3[bm + tm]) * wv;
        }
    }

    acc0 += simd_shuffle_down(acc0, 16);
    acc0 += simd_shuffle_down(acc0, 8);
    acc0 += simd_shuffle_down(acc0, 4);
    if (thrM == 0u && col < p.N) {
        y[size_t(m0 + 0u) * stride_n + size_t(col)] = bfloat16_t(acc0);
    }
    if (m_len > 1u) {
        acc1 += simd_shuffle_down(acc1, 16);
        acc1 += simd_shuffle_down(acc1, 8);
        acc1 += simd_shuffle_down(acc1, 4);
        if (thrM == 0u && col < p.N) {
            y[size_t(m0 + 1u) * stride_n + size_t(col)] = bfloat16_t(acc1);
        }
    }
    if (m_len > 2u) {
        acc2 += simd_shuffle_down(acc2, 16);
        acc2 += simd_shuffle_down(acc2, 8);
        acc2 += simd_shuffle_down(acc2, 4);
        if (thrM == 0u && col < p.N) {
            y[size_t(m0 + 2u) * stride_n + size_t(col)] = bfloat16_t(acc2);
        }
    }
    if (m_len > 3u) {
        acc3 += simd_shuffle_down(acc3, 16);
        acc3 += simd_shuffle_down(acc3, 8);
        acc3 += simd_shuffle_down(acc3, 4);
        if (thrM == 0u && col < p.N) {
            y[size_t(m0 + 3u) * stride_n + size_t(col)] = bfloat16_t(acc3);
        }
    }
}

// ---------------------------------------------------------------------------
// 3e. Exact Stock MLX 0.33.0 BF16 `dot_product`, Batched `GemvWide`,
//     `GEMVKernel` (all 7 variants), and `GEMVTKernel` (all 7 variants).
//     Compiled with MathMode.precise, ZERO explicit metal::fma.
// ---------------------------------------------------------------------------
#define QS_OPS_INSTANTIATE(name, func, ...) \
    template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;

struct QsMlxDotParams {
    int K;
    int _pad;
};

// Exact port of Stock MLX `dot_product_bfloat16_it32_tg512_sg16` (`kernels/dot.h:14-68`).
// Grid: (1, 1, 1), TG: (512, 1, 1).
kernel void qs_bf16_mlx_dot_product_bf16(
    const device bfloat16_t* a [[buffer(0)]],
    const device bfloat16_t* b [[buffer(1)]],
    device bfloat16_t* out     [[buffer(2)]],
    constant QsMlxDotParams& p [[buffer(3)]],
    uint tid                   [[thread_position_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]]) {
    constexpr int ITEMS_PER_THREAD = 32;
    constexpr int TG_SIZE = 512;
    constexpr uint SIMD_GROUPS = 16u;
    constexpr int VEC = 8; // 16 / sizeof(bfloat16_t)

    const int n = p.K;
    const int threads = (n + ITEMS_PER_THREAD - 1) / ITEMS_PER_THREAD;
    const int blocks = max(1, (threads + TG_SIZE - 1) / TG_SIZE);
    const bool al8 = ((reinterpret_cast<ulong>(a) & 7ul) == 0ul) &&
                     ((reinterpret_cast<ulong>(b) & 7ul) == 0ul);

    threadgroup float smem[SIMD_GROUPS];
    float total = 0.0f;

    for (int blk = 0; blk < blocks; ++blk) {
        const int start = (blk * TG_SIZE + int(simd_id) * 32) * ITEMS_PER_THREAD + int(lane) * VEC;
        float4 c = float4(0.0f);

        #pragma clang loop unroll(full)
        for (int i = 0; i < ITEMS_PER_THREAD; i += VEC) {
            const int idx = start + i * ITEMS_PER_THREAD;
            if (idx + VEC <= n) {
                if (al8) {
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < VEC; j += 4) {
                        c += float4(*reinterpret_cast<const device vec<bfloat16_t, 4>*>(a + idx + j)) *
                             float4(*reinterpret_cast<const device vec<bfloat16_t, 4>*>(b + idx + j));
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < VEC; j += 4) {
                        const float4 va = float4(float(a[idx + j + 0]), float(a[idx + j + 1]),
                                                 float(a[idx + j + 2]), float(a[idx + j + 3]));
                        const float4 vb = float4(float(b[idx + j + 0]), float(b[idx + j + 1]),
                                                 float(b[idx + j + 2]), float(b[idx + j + 3]));
                        c += va * vb;
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (int j = 0; j < VEC; ++j) {
                    const int nidx = idx + j;
                    if (nidx < n) {
                        c[j & 3] += float(a[nidx]) * float(b[nidx]);
                    }
                }
            }
        }

        float sum = c[0] + c[1] + c[2] + c[3];
        sum = simd_sum(sum);
        if (lane == 0u) {
            smem[simd_id] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < SIMD_GROUPS) {
            sum = smem[tid];
            sum = simd_sum(sum);
            if (tid == 0u) {
                total = (blk == 0) ? sum : (total + sum);
            }
        }
        if (blocks > 1) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid == 0u) {
        out[0] = static_cast<bfloat16_t>(total);
    }
}

struct QsMlxGemvWideParams {
    int M;
    int N;
    int K;
    int mat_ld;
    int vec_ld;
    int _pad;
    int64_t vec_batch_stride;
    int64_t mat_batch_stride;
    int64_t out_batch_stride;
};

// Exact port of Stock MLX `gemv_wide` (`kernels/gemv.h:782-965`) with full batching support.
template <int VECS_PER_TG, int K_LANES>
[[kernel, max_total_threads_per_threadgroup((K_LANES / 8) * 32)]] void qs_bf16_mlx_gemv_wide_impl(
    const device bfloat16_t* mat    [[buffer(0)]], // [..., N, K]
    const device bfloat16_t* in_vec [[buffer(1)]], // [..., M, K]
    device bfloat16_t* out_vec      [[buffer(2)]], // [..., M, N]
    constant QsMlxGemvWideParams& p [[buffer(3)]],
    uint3 tid                       [[threadgroup_position_in_grid]],
    uint3 tgpg                      [[threadgroups_per_grid]],
    uint simd_gid                   [[simdgroup_index_in_threadgroup]],
    uint simd_lid                   [[thread_index_in_simdgroup]]) {
    constexpr int UNROLL = 8;
    constexpr int NUM_SG = K_LANES / 8;
    constexpr int ROWS_PER_SG = 32 / K_LANES;
    constexpr int ROWS_PER_TG = ROWS_PER_SG * NUM_SG;

    in_vec += int64_t(tid.z) * p.vec_batch_stride;
    mat += int64_t(tid.z) * p.mat_batch_stride;
    out_vec += int64_t(tid.z) * p.out_batch_stride;

    const short k_lane = short(simd_lid % uint(K_LANES));
    const short sg_row = short(simd_lid / uint(K_LANES));
    const int out_row = int(tid.y) * ROWS_PER_TG + ROWS_PER_SG * int(simd_gid) + int(sg_row);

    const int row = min(out_row, p.N - 1);
    const device bfloat16_t* wrow = mat + int64_t(row) * int64_t(p.mat_ld);
    const device vec<bfloat16_t, 4>* w4 = reinterpret_cast<const device vec<bfloat16_t, 4>*>(wrow);
    const int n_v4 = p.K / 4;
    const int n_main = n_v4 - n_v4 % (K_LANES * UNROLL);

    const device vec<bfloat16_t, 4>* x4 = reinterpret_cast<const device vec<bfloat16_t, 4>*>(in_vec);
    const int64_t x_ld4 = int64_t(p.vec_ld / 4);
    const int n_chunks = (p.M + VECS_PER_TG - 1) / VECS_PER_TG;

    for (int chunk = int(tid.x); chunk < n_chunks; chunk += int(tgpg.x)) {
        const int vec0 = chunk * VECS_PER_TG;

        int64_t x_off4[VECS_PER_TG];
        #pragma clang loop unroll(full)
        for (int v = 0; v < VECS_PER_TG; ++v) {
            x_off4[v] = int64_t(min(vec0 + v, p.M - 1)) * x_ld4;
        }

        float result[VECS_PER_TG];
        #pragma clang loop unroll(full)
        for (int v = 0; v < VECS_PER_TG; ++v) {
            result[v] = 0.0f;
        }

        for (int base = 0; base < n_main; base += K_LANES * UNROLL) {
            // Stage weights in BF16 (64 B = 16 regs vs 128 B float4) to eliminate 64 B private stack spill
            // while executing the exact 0-ULP identical bf16->fp32 dot & accumulation order.
            vec<bfloat16_t, 4> wb[UNROLL];
            const device vec<bfloat16_t, 4>* wbase = w4 + base + int(k_lane);
            #pragma clang loop unroll(full)
            for (int i = 0; i < UNROLL; ++i) {
                wb[i] = wbase[i * K_LANES];
            }
            #pragma clang loop unroll(full)
            for (int v = 0; v < VECS_PER_TG; ++v) {
                const device vec<bfloat16_t, 4>* xv = x4 + x_off4[v] + int64_t(base + int(k_lane));
                float acc = 0.0f;
                #pragma clang loop unroll(full)
                for (int i = 0; i < UNROLL; ++i) {
                    acc += metal::dot(float4(wb[i]), float4(xv[i * K_LANES]));
                }
                result[v] += acc;
            }
        }
        for (int idx = n_main + int(k_lane); idx < n_v4; idx += K_LANES) {
            const float4 wf = float4(w4[idx]);
            #pragma clang loop unroll(full)
            for (int v = 0; v < VECS_PER_TG; ++v) {
                result[v] += metal::dot(wf, float4(x4[x_off4[v] + int64_t(idx)]));
            }
        }

        #pragma clang loop unroll(full)
        for (int v = 0; v < VECS_PER_TG; ++v) {
            #pragma clang loop unroll(full)
            for (ushort off = K_LANES / 2; off >= 1; off >>= 1) {
                result[v] += simd_shuffle_down(result[v], off);
            }
        }

        if (k_lane == 0 && out_row < p.N) {
            #pragma clang loop unroll(full)
            for (int v = 0; v < VECS_PER_TG; ++v) {
                if (vec0 + v < p.M) {
                    const int64_t out_idx = int64_t(vec0 + v) * int64_t(p.N) + int64_t(out_row);
                    out_vec[out_idx] = static_cast<bfloat16_t>(result[v]);
                }
            }
        }
    }
}

QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_wide_nv2_kl16_bf16", qs_bf16_mlx_gemv_wide_impl, 2, 16)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_wide_nv3_kl16_bf16", qs_bf16_mlx_gemv_wide_impl, 3, 16)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_wide_nv4_kl16_bf16", qs_bf16_mlx_gemv_wide_impl, 4, 16)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_wide_nv5_kl16_bf16", qs_bf16_mlx_gemv_wide_impl, 5, 16)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_wide_nv2_kl32_bf16", qs_bf16_mlx_gemv_wide_impl, 2, 32)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_wide_nv3_kl32_bf16", qs_bf16_mlx_gemv_wide_impl, 3, 32)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_wide_nv4_kl32_bf16", qs_bf16_mlx_gemv_wide_impl, 4, 32)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_wide_nv5_kl32_bf16", qs_bf16_mlx_gemv_wide_impl, 5, 32)

struct QsMlxGemvParams {
    int in_vec_size;
    int out_vec_size;
    int mat_ld;
    int _pad;
    int64_t vec_batch_stride;
    int64_t mat_batch_stride;
    int64_t out_batch_stride;
};

// Exact port of Stock MLX `GEMVKernel` (`kernels/gemv.h:29-248`), with uniform TG barrier.
template <int BM, int BN, int SM, int SN, int TM, int TN>
[[kernel, max_total_threads_per_threadgroup(BM * BN * 32)]] void qs_bf16_mlx_gemv_impl(
    const device bfloat16_t* mat    [[buffer(0)]],
    const device bfloat16_t* in_vec [[buffer(1)]],
    device bfloat16_t* out_vec      [[buffer(2)]],
    constant QsMlxGemvParams& p     [[buffer(3)]],
    uint3 tid                       [[threadgroup_position_in_grid]],
    uint simd_gid                   [[simdgroup_index_in_threadgroup]],
    uint simd_lid                   [[thread_index_in_simdgroup]]) {
    constexpr int threadsM = BM * SM;
    constexpr int threadsN = BN * SN;
    constexpr int blockM = threadsM * TM;
    constexpr int blockN = threadsN * TN;
    constexpr short tgp_mem_size = BN > 1 ? short(BN * (blockM + TM)) : short(1);

    threadgroup float tgp_memory[tgp_mem_size];

    in_vec += int64_t(tid.z) * p.vec_batch_stride;
    mat += int64_t(tid.z) * p.mat_batch_stride;
    out_vec += int64_t(tid.z) * p.out_batch_stride;

    float result[TM];
    #pragma clang loop unroll(full)
    for (int tm = 0; tm < TM; ++tm) result[tm] = 0.0f;

    const int thrM = SN != 32 ? int(simd_lid) / SN : 0;
    const int thrN = SN != 32 ? int(simd_lid) % SN : int(simd_lid);

    const int sgN = BN != 1 ? int(simd_gid) % BN : 0;
    const int simdM = BN != 1 ? SM * (int(simd_gid) / BN) : SM * int(simd_gid);
    const int simdN = BN != 1 ? SN * (int(simd_gid) % BN) : 0;

    const int bm = (simdM + thrM) * TM;
    int bn = (simdN + thrN) * TN;
    int out_row = int(tid.x) * blockM + bm;

    // Note: when BN > 1 (needs_tgp_reduction), BM=1 and SM=1 so bm==0 is threadgroup-uniform.
    if (out_row >= p.out_vec_size) return;
    out_row = (out_row + TM <= p.out_vec_size) ? out_row : (p.out_vec_size - TM);

    mat += size_t(out_row) * size_t(p.mat_ld);

    const int in_size = p.in_vec_size;
    const int n_iter = in_size / blockN;
    const int last_iter = blockN * n_iter;
    const int leftover = in_size - last_iter;

    if constexpr (TN == 4) {
        // Hoist 8-byte alignment checks outside the K-loop so aligned BF16 GEMVs (e.g. lm_head)
        // issue 1 x 8B ushort4 vector load instead of 4 x 2B scalar loads with 0-ULP exact order.
        const bool x_al8 = ((reinterpret_cast<ulong>(in_vec) & 7ul) == 0ul);
        const bool m_al8 = ((reinterpret_cast<ulong>(mat) & 7ul) == 0ul) && ((p.mat_ld & 3) == 0);
        if (x_al8 && m_al8) {
            for (int i = 0; i < n_iter; ++i) {
                const vec<bfloat16_t, 4> xv = as_type<vec<bfloat16_t, 4>>(*(const device ushort4*)(in_vec + bn));
                const float v0 = float(xv[0]);
                const float v1 = float(xv[1]);
                const float v2 = float(xv[2]);
                const float v3 = float(xv[3]);
                size_t mat_offset = 0;
                #pragma clang loop unroll(full)
                for (int tm = 0; tm < TM; ++tm) {
                    const vec<bfloat16_t, 4> wv = as_type<vec<bfloat16_t, 4>>(*(const device ushort4*)(mat + mat_offset + size_t(bn)));
                    result[tm] += float(wv[0]) * v0;
                    result[tm] += float(wv[1]) * v1;
                    result[tm] += float(wv[2]) * v2;
                    result[tm] += float(wv[3]) * v3;
                    mat_offset += size_t(p.mat_ld);
                }
                bn += blockN;
            }
        } else {
            for (int i = 0; i < n_iter; ++i) {
                const float v0 = float(in_vec[bn + 0]);
                const float v1 = float(in_vec[bn + 1]);
                const float v2 = float(in_vec[bn + 2]);
                const float v3 = float(in_vec[bn + 3]);
                size_t mat_offset = 0;
                #pragma clang loop unroll(full)
                for (int tm = 0; tm < TM; ++tm) {
                    const device bfloat16_t* mp = mat + mat_offset + size_t(bn);
                    const bfloat16_t w0 = mp[0];
                    const bfloat16_t w1 = mp[1];
                    const bfloat16_t w2 = mp[2];
                    const bfloat16_t w3 = mp[3];
                    result[tm] += float(w0) * v0;
                    result[tm] += float(w1) * v1;
                    result[tm] += float(w2) * v2;
                    result[tm] += float(w3) * v3;
                    mat_offset += size_t(p.mat_ld);
                }
                bn += blockN;
            }
        }
    } else {
        bfloat16_t inter[TN];
        float v_coeff[TN];
        for (int i = 0; i < n_iter; ++i) {
            #pragma clang loop unroll(full)
            for (int tn = 0; tn < TN; ++tn) {
                v_coeff[tn] = float(in_vec[bn + tn]);
            }
            size_t mat_offset = 0;
            #pragma clang loop unroll(full)
            for (int tm = 0; tm < TM; ++tm) {
                #pragma clang loop unroll(full)
                for (int tn = 0; tn < TN; ++tn) {
                    inter[tn] = mat[mat_offset + size_t(bn + tn)];
                }
                #pragma clang loop unroll(full)
                for (int tn = 0; tn < TN; ++tn) {
                    result[tm] += float(inter[tn]) * v_coeff[tn];
                }
                mat_offset += size_t(p.mat_ld);
            }
            bn += blockN;
        }
    }

    if (leftover > 0) {
        float v_coeff[TN];
        bfloat16_t inter[TN];
        if (bn + TN <= in_size) {
            #pragma clang loop unroll(full)
            for (int tn = 0; tn < TN; ++tn) {
                v_coeff[tn] = float(in_vec[bn + tn]);
            }
        } else {
            #pragma clang loop unroll(full)
            for (int tn = 0; tn < TN; ++tn) {
                v_coeff[tn] = (bn + tn < in_size) ? float(in_vec[bn + tn]) : 0.0f;
            }
        }
        #pragma clang loop unroll(full)
        for (int tm = 0; tm < TM; ++tm) {
            const device bfloat16_t* row_ptr = mat + size_t(tm) * size_t(p.mat_ld);
            if (bn + TN <= in_size) {
                #pragma clang loop unroll(full)
                for (int tn = 0; tn < TN; ++tn) {
                    inter[tn] = row_ptr[bn + tn];
                }
            } else {
                #pragma clang loop unroll(full)
                for (int tn = 0; tn < TN; ++tn) {
                    inter[tn] = (bn + tn < in_size) ? row_ptr[bn + tn] : bfloat16_t(0.0f);
                }
            }
            #pragma clang loop unroll(full)
            for (int tn = 0; tn < TN; ++tn) {
                result[tm] += float(inter[tn]) * v_coeff[tn];
            }
        }
    }

    #pragma clang loop unroll(full)
    for (int tm = 0; tm < TM; ++tm) {
        #pragma clang loop unroll(full)
        for (ushort sn = (SN / 2); sn >= 1; sn >>= 1) {
            result[tm] += simd_shuffle_down(result[tm], sn);
        }
    }

    if constexpr (BN > 1) {
        threadgroup float* tgp_results = tgp_memory + sgN * (blockM + TM) + bm;
        if (thrN == 0) {
            #pragma clang loop unroll(full)
            for (int tm = 0; tm < TM; ++tm) {
                tgp_results[tm] = result[tm];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (thrN == 0 && sgN == 0) {
            #pragma clang loop unroll(full)
            for (int sgn = 1; sgn < BN; ++sgn) {
                #pragma clang loop unroll(full)
                for (int tm = 0; tm < TM; ++tm) {
                    result[tm] += tgp_results[sgn * (blockM + TM) + tm];
                }
            }
        }
    }

    if (simdN == 0 && thrN == 0) {
        #pragma clang loop unroll(full)
        for (int tm = 0; tm < TM; ++tm) {
            out_vec[out_row + tm] = static_cast<bfloat16_t>(result[tm]);
        }
    }
}

QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_bm1_bn8_sm1_sn32_tm4_tn4", qs_bf16_mlx_gemv_impl, 1, 8, 1, 32, 4, 4)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_bm1_bn8_sm1_sn32_tm1_tn4", qs_bf16_mlx_gemv_impl, 1, 8, 1, 32, 1, 4)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_bm1_bn1_sm8_sn4_tm4_tn4", qs_bf16_mlx_gemv_impl, 1, 1, 8, 4, 4, 4)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_bm1_bn1_sm8_sn4_tm1_tn4", qs_bf16_mlx_gemv_impl, 1, 1, 8, 4, 1, 4)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_bm4_bn1_sm1_sn32_tm1_tn4", qs_bf16_mlx_gemv_impl, 4, 1, 1, 32, 1, 4)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_bm4_bn1_sm1_sn32_tm4_tn4", qs_bf16_mlx_gemv_impl, 4, 1, 1, 32, 4, 4)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_bm8_bn1_sm1_sn32_tm4_tn4", qs_bf16_mlx_gemv_impl, 8, 1, 1, 32, 4, 4)

// Exact port of Stock MLX `GEMVTKernel` (`kernels/gemv.h:254-436`), with uniform TG barrier.
template <int BM, int BN, int SM, int SN, int TM, int TN>
[[kernel, max_total_threads_per_threadgroup(BM * BN * 32)]] void qs_bf16_mlx_gemv_t_impl(
    const device bfloat16_t* mat    [[buffer(0)]],
    const device bfloat16_t* in_vec [[buffer(1)]],
    device bfloat16_t* out_vec      [[buffer(2)]],
    constant QsMlxGemvParams& p     [[buffer(3)]],
    uint3 tid                       [[threadgroup_position_in_grid]],
    uint simd_gid                   [[simdgroup_index_in_threadgroup]],
    uint simd_lid                   [[thread_index_in_simdgroup]]) {
    constexpr int threadsM = BM * SM;
    constexpr int threadsN = BN * SN;
    constexpr int blockM = threadsM * TM;
    constexpr int blockN = threadsN * TN;
    constexpr short tgp_mem_size = BM > 1 ? short(BM * (blockN + TN)) : short(1);

    threadgroup float tgp_memory[tgp_mem_size];

    in_vec += int64_t(tid.z) * p.vec_batch_stride;
    mat += int64_t(tid.z) * p.mat_batch_stride;
    out_vec += int64_t(tid.z) * p.out_batch_stride;

    float result[TN];
    #pragma clang loop unroll(full)
    for (int tn = 0; tn < TN; ++tn) result[tn] = 0.0f;

    const int thrM = SN != 32 ? int(simd_lid) / SN : 0;
    const int thrN = SN != 32 ? int(simd_lid) % SN : int(simd_lid);

    const int sgM = BN != 1 ? int(simd_gid) / BN : int(simd_gid);
    const int sgN = BN != 1 ? int(simd_gid) % BN : 0;

    const int simdM = SM * sgM;
    const int simdN = SN * sgN;

    const int cm = simdM + thrM;
    const int cn = simdN + thrN;

    int bm = cm * TM;
    const int bn = cn * TN;
    int out_col = int(tid.x) * blockN + bn;

    const int in_size = p.in_vec_size;
    const int n_iter = in_size / blockM;
    const int last_iter = blockM * n_iter;
    const int leftover = in_size - last_iter;

    if (out_col < p.out_vec_size) {
        out_col = (out_col + TN < p.out_vec_size) ? out_col : (p.out_vec_size - TN);

        if constexpr (TM == 4 && TN == 4) {
            const bool x_al8 = ((reinterpret_cast<ulong>(in_vec) & 7ul) == 0ul);
            const bool m_al8 = ((reinterpret_cast<ulong>(mat + out_col) & 7ul) == 0ul) && ((p.mat_ld & 3) == 0);
            if (x_al8 && m_al8) {
                for (int i = 0; i < n_iter; ++i) {
                    const vec<bfloat16_t, 4> xv = as_type<vec<bfloat16_t, 4>>(*(const device ushort4*)(in_vec + bm));
                    const float vc0 = float(xv[0]);
                    const float vc1 = float(xv[1]);
                    const float vc2 = float(xv[2]);
                    const float vc3 = float(xv[3]);
                    const device bfloat16_t* mp = mat + size_t(bm) * size_t(p.mat_ld) + size_t(out_col);
                    const vec<bfloat16_t, 4> w0 = as_type<vec<bfloat16_t, 4>>(*(const device ushort4*)mp);
                    result[0] += vc0 * float(w0[0]);
                    result[1] += vc0 * float(w0[1]);
                    result[2] += vc0 * float(w0[2]);
                    result[3] += vc0 * float(w0[3]);
                    mp += size_t(p.mat_ld);
                    const vec<bfloat16_t, 4> w1 = as_type<vec<bfloat16_t, 4>>(*(const device ushort4*)mp);
                    result[0] += vc1 * float(w1[0]);
                    result[1] += vc1 * float(w1[1]);
                    result[2] += vc1 * float(w1[2]);
                    result[3] += vc1 * float(w1[3]);
                    mp += size_t(p.mat_ld);
                    const vec<bfloat16_t, 4> w2 = as_type<vec<bfloat16_t, 4>>(*(const device ushort4*)mp);
                    result[0] += vc2 * float(w2[0]);
                    result[1] += vc2 * float(w2[1]);
                    result[2] += vc2 * float(w2[2]);
                    result[3] += vc2 * float(w2[3]);
                    mp += size_t(p.mat_ld);
                    const vec<bfloat16_t, 4> w3 = as_type<vec<bfloat16_t, 4>>(*(const device ushort4*)mp);
                    result[0] += vc3 * float(w3[0]);
                    result[1] += vc3 * float(w3[1]);
                    result[2] += vc3 * float(w3[2]);
                    result[3] += vc3 * float(w3[3]);
                    bm += blockM;
                }
            } else {
                for (int i = 0; i < n_iter; ++i) {
                    const float v0 = float(in_vec[bm + 0]);
                    const float v1 = float(in_vec[bm + 1]);
                    const float v2 = float(in_vec[bm + 2]);
                    const float v3 = float(in_vec[bm + 3]);
                    const device bfloat16_t* mp = mat + size_t(bm) * size_t(p.mat_ld) + size_t(out_col);
                    result[0] += v0 * float(mp[0]);
                    result[1] += v0 * float(mp[1]);
                    result[2] += v0 * float(mp[2]);
                    result[3] += v0 * float(mp[3]);
                    mp += size_t(p.mat_ld);
                    result[0] += v1 * float(mp[0]);
                    result[1] += v1 * float(mp[1]);
                    result[2] += v1 * float(mp[2]);
                    result[3] += v1 * float(mp[3]);
                    mp += size_t(p.mat_ld);
                    result[0] += v2 * float(mp[0]);
                    result[1] += v2 * float(mp[1]);
                    result[2] += v2 * float(mp[2]);
                    result[3] += v2 * float(mp[3]);
                    mp += size_t(p.mat_ld);
                    result[0] += v3 * float(mp[0]);
                    result[1] += v3 * float(mp[1]);
                    result[2] += v3 * float(mp[2]);
                    result[3] += v3 * float(mp[3]);
                    bm += blockM;
                }
            }
        } else {
            bfloat16_t inter[TN];
            float v_coeff[TM];
            for (int i = 0; i < n_iter; ++i) {
                #pragma clang loop unroll(full)
                for (int tm = 0; tm < TM; ++tm) {
                    v_coeff[tm] = float(in_vec[bm + tm]);
                }
                #pragma clang loop unroll(full)
                for (int tm = 0; tm < TM; ++tm) {
                    const float vc = v_coeff[tm];
                    #pragma clang loop unroll(full)
                    for (int tn = 0; tn < TN; ++tn) {
                        inter[tn] = mat[size_t(bm + tm) * size_t(p.mat_ld) + size_t(out_col + tn)];
                    }
                    #pragma clang loop unroll(full)
                    for (int tn = 0; tn < TN; ++tn) {
                        result[tn] += vc * float(inter[tn]);
                    }
                }
                bm += blockM;
            }
        }

        if (leftover > 0) {
            bfloat16_t inter[TN];
            float v_coeff[TM];
            for (int tm = 0; tm < TM && bm + tm < in_size; ++tm) {
                v_coeff[tm] = float(in_vec[bm + tm]);
                #pragma clang loop unroll(full)
                for (int tn = 0; tn < TN; ++tn) {
                    inter[tn] = mat[size_t(bm + tm) * size_t(p.mat_ld) + size_t(out_col + tn)];
                }
                #pragma clang loop unroll(full)
                for (int tn = 0; tn < TN; ++tn) {
                    result[tn] += v_coeff[tm] * float(inter[tn]);
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (int tn = 0; tn < TN; ++tn) {
        #pragma clang loop unroll(full)
        for (ushort sm = (SM / 2); sm >= 1; sm >>= 1) {
            result[tn] += simd_shuffle_down(result[tn], SN * sm);
        }
    }

    if constexpr (BM > 1) {
        threadgroup float* tgp_results = tgp_memory + sgM * (blockN + TN) + bn;
        if (thrM == 0) {
            #pragma clang loop unroll(full)
            for (int tn = 0; tn < TN; ++tn) {
                tgp_results[tn] = result[tn];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (thrM == 0 && sgM == 0) {
            #pragma clang loop unroll(full)
            for (int sgm = 1; sgm < BM; ++sgm) {
                #pragma clang loop unroll(full)
                for (int tn = 0; tn < TN; ++tn) {
                    result[tn] += tgp_results[sgm * (blockN + TN) + tn];
                }
            }
        }
    }

    if (cm == 0 && out_col < p.out_vec_size) {
        #pragma clang loop unroll(full)
        for (int j = 0; j < TN; ++j) {
            out_vec[out_col + j] = static_cast<bfloat16_t>(result[j]);
        }
    }
}

QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_t_bm1_bn2_sm8_sn4_tm4_tn1", qs_bf16_mlx_gemv_t_impl, 1, 2, 8, 4, 4, 1)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_t_bm1_bn2_sm8_sn4_tm4_tn4", qs_bf16_mlx_gemv_t_impl, 1, 2, 8, 4, 4, 4)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_t_bm1_bn4_sm8_sn4_tm4_tn4", qs_bf16_mlx_gemv_t_impl, 1, 4, 8, 4, 4, 4)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_t_bm1_bn8_sm8_sn4_tm4_tn4", qs_bf16_mlx_gemv_t_impl, 1, 8, 8, 4, 4, 4)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_t_bm1_bn16_sm8_sn4_tm4_tn4", qs_bf16_mlx_gemv_t_impl, 1, 16, 8, 4, 4, 4)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_t_bm1_bn16_sm4_sn8_tm4_tn4", qs_bf16_mlx_gemv_t_impl, 1, 16, 4, 8, 4, 4)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_t_bm4_bn2_sm8_sn4_tm4_tn4", qs_bf16_mlx_gemv_t_impl, 4, 2, 8, 4, 4, 4)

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
// 4b. High-Occupancy Single-Dequant Multi-Row Affine Q4-G64 GEMM
//     (`qs_q4_g64_gemm_bm4_bf16`, `qs_q4_g64_gemm_bm8_bf16`)
//     Matches `qs_q4_g64_gemm_bf16` with exact 0-ULP bit-for-bit row invariance across M = 1..15
//     (zero BF16 weight truncation, identical 8-lane K-split, FP32 fma(d, ws, fma(s_sum, wb, acc)),
//     4/2/1 butterfly reduction).
//     Tile: BM = 4 or 8 rows x BN = 4 cols, TG = 32 threads (1 simdgroup = 4 cols x 8 lanes/col).
//     - 100% single weight/scale/bias load & single nibble-unpack shared across all BM rows
//       (eliminates the 2x redundant dequant & 50% idle lanes of the old 16-lane split-row BM=8).
//     - 4x higher TG count for small/medium N (N=512 -> 128 TGs, N=2048 -> 512 TGs on 80 M5 Ultra cores).
//     - Software-pipelined next-group Q4/scale/bias prefetch overlapped with row FMA chains.
//     Grid: (ceil(M / BM), ceil(N / 4), 1) threadgroups, TG: (32, 1, 1).
// ---------------------------------------------------------------------------
inline float qs_q4_g64_acc_row_al16(
    const device bfloat16_t* x_ptr,
    float4 w0,
    float4 w1,
    float ws,
    float wb,
    float acc) {
    const uint4 xu = *(const device uint4*)(x_ptr);
    const float4 x0 = float4(as_type<vec<bfloat16_t, 4>>(xu.xy));
    const float4 x1 = float4(as_type<vec<bfloat16_t, 4>>(xu.zw));
    float4 dp = metal::fma(x0, w0, float4(0.0f));
    dp = metal::fma(x1, w1, dp);
    const float4 xs = x0 + x1;
    const float d = (dp.x + dp.y) + (dp.z + dp.w);
    const float s_sum = (xs.x + xs.y) + (xs.z + xs.w);
    return metal::fma(d, ws, metal::fma(s_sum, wb, acc));
}

inline float qs_q4_g64_acc_row_unaligned(
    const device bfloat16_t* x_ptr,
    float4 w0,
    float4 w1,
    float ws,
    float wb,
    float acc) {
    const float4 x0 = float4(float(x_ptr[0]), float(x_ptr[1]), float(x_ptr[2]), float(x_ptr[3]));
    const float4 x1 = float4(float(x_ptr[4]), float(x_ptr[5]), float(x_ptr[6]), float(x_ptr[7]));
    float4 dp = metal::fma(x0, w0, float4(0.0f));
    dp = metal::fma(x1, w1, dp);
    const float4 xs = x0 + x1;
    const float d = (dp.x + dp.y) + (dp.z + dp.w);
    const float s_sum = (xs.x + xs.y) + (xs.z + xs.w);
    return metal::fma(d, ws, metal::fma(s_sum, wb, acc));
}

inline void qs_q4_g64_reduce_store(
    float acc,
    uint lk,
    device bfloat16_t* dst) {
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (lk == 0u) *dst = bfloat16_t(acc);
}

kernel void qs_q4_g64_gemm_bm4_bf16(
    const device bfloat16_t* x      [[buffer(0)]], // [M, K]
    const device uint* w_q          [[buffer(1)]], // [N, K/8]
    const device bfloat16_t* scales [[buffer(2)]], // [N, K/64]
    const device bfloat16_t* biases [[buffer(3)]], // [N, K/64]
    device bfloat16_t* y            [[buffer(4)]], // [M, N]
    constant QsGemmParams& p        [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]]) {
    const uint m0 = tgid.x * 4u;
    const uint n = tgid.y * 4u + (lane >> 3);
    const uint lk = lane & 7u;
    if (m0 >= p.M || n >= p.N) return;

    const uint m_len = min(4u, p.M - m0);
    const uint ng64 = p.K >> 6;
    const size_t stride_k = size_t(p.K);
    const device uint* w_ptr = w_q + size_t(n) * size_t(p.K >> 3) + size_t(lk);
    const device bfloat16_t* s_row = scales + size_t(n) * size_t(ng64);
    const device bfloat16_t* b_row = biases + size_t(n) * size_t(ng64);
    const device bfloat16_t* x_base = x + size_t(m0) * stride_k + size_t(lk) * 8u;

    const ushort4 q4_mask = ushort4(0x6400u);
    const half4 q4_bias = half4(1024.0h);
    const bool x_al16 = ((reinterpret_cast<ulong>(x) & 15ul) == 0ul) && ((p.K & 7u) == 0u);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    if (x_al16 && m_len == 4u) {
        if (ng64 > 0u) {
            uint uv = w_ptr[0];
            float ws = float(s_row[0]);
            float wb = float(b_row[0]);
            const uint ng_m1 = ng64 - 1u;
            #pragma clang loop unroll_count(2)
            for (uint g = 0u; g < ng_m1; ++g) {
                const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
                const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
                const float4 w0 = float4(as_type<half4>(nl | q4_mask) - q4_bias);
                const float4 w1 = float4(as_type<half4>(nh | q4_mask) - q4_bias);
                const float cur_ws = ws;
                const float cur_wb = wb;

                uv = w_ptr[size_t(g + 1u) * 8u];
                ws = float(s_row[g + 1u]);
                wb = float(b_row[g + 1u]);

                const device bfloat16_t* x_g = x_base + size_t(g) * 64u;
                acc0 = qs_q4_g64_acc_row_al16(x_g + 0u * stride_k, w0, w1, cur_ws, cur_wb, acc0);
                acc1 = qs_q4_g64_acc_row_al16(x_g + 1u * stride_k, w0, w1, cur_ws, cur_wb, acc1);
                acc2 = qs_q4_g64_acc_row_al16(x_g + 2u * stride_k, w0, w1, cur_ws, cur_wb, acc2);
                acc3 = qs_q4_g64_acc_row_al16(x_g + 3u * stride_k, w0, w1, cur_ws, cur_wb, acc3);
            }
            {
                const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
                const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
                const float4 w0 = float4(as_type<half4>(nl | q4_mask) - q4_bias);
                const float4 w1 = float4(as_type<half4>(nh | q4_mask) - q4_bias);
                const device bfloat16_t* x_g = x_base + size_t(ng_m1) * 64u;
                acc0 = qs_q4_g64_acc_row_al16(x_g + 0u * stride_k, w0, w1, ws, wb, acc0);
                acc1 = qs_q4_g64_acc_row_al16(x_g + 1u * stride_k, w0, w1, ws, wb, acc1);
                acc2 = qs_q4_g64_acc_row_al16(x_g + 2u * stride_k, w0, w1, ws, wb, acc2);
                acc3 = qs_q4_g64_acc_row_al16(x_g + 3u * stride_k, w0, w1, ws, wb, acc3);
            }
        }
    } else if (x_al16) {
        if (ng64 > 0u) {
            uint uv = w_ptr[0];
            float ws = float(s_row[0]);
            float wb = float(b_row[0]);
            const uint ng_m1 = ng64 - 1u;
            #pragma clang loop unroll_count(2)
            for (uint g = 0u; g < ng_m1; ++g) {
                const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
                const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
                const float4 w0 = float4(as_type<half4>(nl | q4_mask) - q4_bias);
                const float4 w1 = float4(as_type<half4>(nh | q4_mask) - q4_bias);
                const float cur_ws = ws;
                const float cur_wb = wb;

                uv = w_ptr[size_t(g + 1u) * 8u];
                ws = float(s_row[g + 1u]);
                wb = float(b_row[g + 1u]);

                const device bfloat16_t* x_g = x_base + size_t(g) * 64u;
                acc0 = qs_q4_g64_acc_row_al16(x_g + 0u * stride_k, w0, w1, cur_ws, cur_wb, acc0);
                if (m_len > 1u) acc1 = qs_q4_g64_acc_row_al16(x_g + 1u * stride_k, w0, w1, cur_ws, cur_wb, acc1);
                if (m_len > 2u) acc2 = qs_q4_g64_acc_row_al16(x_g + 2u * stride_k, w0, w1, cur_ws, cur_wb, acc2);
            }
            {
                const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
                const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
                const float4 w0 = float4(as_type<half4>(nl | q4_mask) - q4_bias);
                const float4 w1 = float4(as_type<half4>(nh | q4_mask) - q4_bias);
                const device bfloat16_t* x_g = x_base + size_t(ng_m1) * 64u;
                acc0 = qs_q4_g64_acc_row_al16(x_g + 0u * stride_k, w0, w1, ws, wb, acc0);
                if (m_len > 1u) acc1 = qs_q4_g64_acc_row_al16(x_g + 1u * stride_k, w0, w1, ws, wb, acc1);
                if (m_len > 2u) acc2 = qs_q4_g64_acc_row_al16(x_g + 2u * stride_k, w0, w1, ws, wb, acc2);
            }
        }
    } else {
        for (uint g = 0u; g < ng64; ++g) {
            const uint uv = w_ptr[size_t(g) * 8u];
            const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
            const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
            const float4 w0 = float4(as_type<half4>(nl | q4_mask) - q4_bias);
            const float4 w1 = float4(as_type<half4>(nh | q4_mask) - q4_bias);
            const float ws = float(s_row[g]);
            const float wb = float(b_row[g]);

            const device bfloat16_t* x_g = x_base + size_t(g) * 64u;
            acc0 = qs_q4_g64_acc_row_unaligned(x_g + 0u * stride_k, w0, w1, ws, wb, acc0);
            if (m_len > 1u) acc1 = qs_q4_g64_acc_row_unaligned(x_g + 1u * stride_k, w0, w1, ws, wb, acc1);
            if (m_len > 2u) acc2 = qs_q4_g64_acc_row_unaligned(x_g + 2u * stride_k, w0, w1, ws, wb, acc2);
            if (m_len > 3u) acc3 = qs_q4_g64_acc_row_unaligned(x_g + 3u * stride_k, w0, w1, ws, wb, acc3);
        }
    }

    const size_t stride_n = size_t(p.N);
    device bfloat16_t* y_col = y + size_t(m0) * stride_n + size_t(n);
    qs_q4_g64_reduce_store(acc0, lk, y_col + 0u * stride_n);
    if (m_len > 1u) qs_q4_g64_reduce_store(acc1, lk, y_col + 1u * stride_n);
    if (m_len > 2u) qs_q4_g64_reduce_store(acc2, lk, y_col + 2u * stride_n);
    if (m_len > 3u) qs_q4_g64_reduce_store(acc3, lk, y_col + 3u * stride_n);
}

kernel void qs_q4_g64_gemm_bm8_bf16(
    const device bfloat16_t* x      [[buffer(0)]], // [M, K]
    const device uint* w_q          [[buffer(1)]], // [N, K/8]
    const device bfloat16_t* scales [[buffer(2)]], // [N, K/64]
    const device bfloat16_t* biases [[buffer(3)]], // [N, K/64]
    device bfloat16_t* y            [[buffer(4)]], // [M, N]
    constant QsGemmParams& p        [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]]) {
    const uint m0 = tgid.x * 8u;
    const uint n = tgid.y * 4u + (lane >> 3);
    const uint lk = lane & 7u;
    if (m0 >= p.M || n >= p.N) return;

    const uint m_len = min(8u, p.M - m0);
    const uint ng64 = p.K >> 6;
    const size_t stride_k = size_t(p.K);
    const device uint* w_ptr = w_q + size_t(n) * size_t(p.K >> 3) + size_t(lk);
    const device bfloat16_t* s_row = scales + size_t(n) * size_t(ng64);
    const device bfloat16_t* b_row = biases + size_t(n) * size_t(ng64);
    const device bfloat16_t* x_base = x + size_t(m0) * stride_k + size_t(lk) * 8u;

    const ushort4 q4_mask = ushort4(0x6400u);
    const half4 q4_bias = half4(1024.0h);
    const bool x_al16 = ((reinterpret_cast<ulong>(x) & 15ul) == 0ul) && ((p.K & 7u) == 0u);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    float acc4 = 0.0f;
    float acc5 = 0.0f;
    float acc6 = 0.0f;
    float acc7 = 0.0f;

    if (x_al16 && m_len == 8u) {
        if (ng64 > 0u) {
            uint uv = w_ptr[0];
            float ws = float(s_row[0]);
            float wb = float(b_row[0]);
            const uint ng_m1 = ng64 - 1u;
            #pragma clang loop unroll_count(2)
            for (uint g = 0u; g < ng_m1; ++g) {
                const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
                const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
                const float4 w0 = float4(as_type<half4>(nl | q4_mask) - q4_bias);
                const float4 w1 = float4(as_type<half4>(nh | q4_mask) - q4_bias);
                const float cur_ws = ws;
                const float cur_wb = wb;

                uv = w_ptr[size_t(g + 1u) * 8u];
                ws = float(s_row[g + 1u]);
                wb = float(b_row[g + 1u]);

                const device bfloat16_t* x_g = x_base + size_t(g) * 64u;
                acc0 = qs_q4_g64_acc_row_al16(x_g + 0u * stride_k, w0, w1, cur_ws, cur_wb, acc0);
                acc1 = qs_q4_g64_acc_row_al16(x_g + 1u * stride_k, w0, w1, cur_ws, cur_wb, acc1);
                acc2 = qs_q4_g64_acc_row_al16(x_g + 2u * stride_k, w0, w1, cur_ws, cur_wb, acc2);
                acc3 = qs_q4_g64_acc_row_al16(x_g + 3u * stride_k, w0, w1, cur_ws, cur_wb, acc3);
                acc4 = qs_q4_g64_acc_row_al16(x_g + 4u * stride_k, w0, w1, cur_ws, cur_wb, acc4);
                acc5 = qs_q4_g64_acc_row_al16(x_g + 5u * stride_k, w0, w1, cur_ws, cur_wb, acc5);
                acc6 = qs_q4_g64_acc_row_al16(x_g + 6u * stride_k, w0, w1, cur_ws, cur_wb, acc6);
                acc7 = qs_q4_g64_acc_row_al16(x_g + 7u * stride_k, w0, w1, cur_ws, cur_wb, acc7);
            }
            {
                const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
                const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
                const float4 w0 = float4(as_type<half4>(nl | q4_mask) - q4_bias);
                const float4 w1 = float4(as_type<half4>(nh | q4_mask) - q4_bias);
                const device bfloat16_t* x_g = x_base + size_t(ng_m1) * 64u;
                acc0 = qs_q4_g64_acc_row_al16(x_g + 0u * stride_k, w0, w1, ws, wb, acc0);
                acc1 = qs_q4_g64_acc_row_al16(x_g + 1u * stride_k, w0, w1, ws, wb, acc1);
                acc2 = qs_q4_g64_acc_row_al16(x_g + 2u * stride_k, w0, w1, ws, wb, acc2);
                acc3 = qs_q4_g64_acc_row_al16(x_g + 3u * stride_k, w0, w1, ws, wb, acc3);
                acc4 = qs_q4_g64_acc_row_al16(x_g + 4u * stride_k, w0, w1, ws, wb, acc4);
                acc5 = qs_q4_g64_acc_row_al16(x_g + 5u * stride_k, w0, w1, ws, wb, acc5);
                acc6 = qs_q4_g64_acc_row_al16(x_g + 6u * stride_k, w0, w1, ws, wb, acc6);
                acc7 = qs_q4_g64_acc_row_al16(x_g + 7u * stride_k, w0, w1, ws, wb, acc7);
            }
        }
    } else if (x_al16) {
        if (ng64 > 0u) {
            uint uv = w_ptr[0];
            float ws = float(s_row[0]);
            float wb = float(b_row[0]);
            const uint ng_m1 = ng64 - 1u;
            #pragma clang loop unroll_count(2)
            for (uint g = 0u; g < ng_m1; ++g) {
                const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
                const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
                const float4 w0 = float4(as_type<half4>(nl | q4_mask) - q4_bias);
                const float4 w1 = float4(as_type<half4>(nh | q4_mask) - q4_bias);
                const float cur_ws = ws;
                const float cur_wb = wb;

                uv = w_ptr[size_t(g + 1u) * 8u];
                ws = float(s_row[g + 1u]);
                wb = float(b_row[g + 1u]);

                const device bfloat16_t* x_g = x_base + size_t(g) * 64u;
                acc0 = qs_q4_g64_acc_row_al16(x_g + 0u * stride_k, w0, w1, cur_ws, cur_wb, acc0);
                if (m_len > 1u) acc1 = qs_q4_g64_acc_row_al16(x_g + 1u * stride_k, w0, w1, cur_ws, cur_wb, acc1);
                if (m_len > 2u) acc2 = qs_q4_g64_acc_row_al16(x_g + 2u * stride_k, w0, w1, cur_ws, cur_wb, acc2);
                if (m_len > 3u) acc3 = qs_q4_g64_acc_row_al16(x_g + 3u * stride_k, w0, w1, cur_ws, cur_wb, acc3);
                if (m_len > 4u) acc4 = qs_q4_g64_acc_row_al16(x_g + 4u * stride_k, w0, w1, cur_ws, cur_wb, acc4);
                if (m_len > 5u) acc5 = qs_q4_g64_acc_row_al16(x_g + 5u * stride_k, w0, w1, cur_ws, cur_wb, acc5);
                if (m_len > 6u) acc6 = qs_q4_g64_acc_row_al16(x_g + 6u * stride_k, w0, w1, cur_ws, cur_wb, acc6);
            }
            {
                const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
                const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
                const float4 w0 = float4(as_type<half4>(nl | q4_mask) - q4_bias);
                const float4 w1 = float4(as_type<half4>(nh | q4_mask) - q4_bias);
                const device bfloat16_t* x_g = x_base + size_t(ng_m1) * 64u;
                acc0 = qs_q4_g64_acc_row_al16(x_g + 0u * stride_k, w0, w1, ws, wb, acc0);
                if (m_len > 1u) acc1 = qs_q4_g64_acc_row_al16(x_g + 1u * stride_k, w0, w1, ws, wb, acc1);
                if (m_len > 2u) acc2 = qs_q4_g64_acc_row_al16(x_g + 2u * stride_k, w0, w1, ws, wb, acc2);
                if (m_len > 3u) acc3 = qs_q4_g64_acc_row_al16(x_g + 3u * stride_k, w0, w1, ws, wb, acc3);
                if (m_len > 4u) acc4 = qs_q4_g64_acc_row_al16(x_g + 4u * stride_k, w0, w1, ws, wb, acc4);
                if (m_len > 5u) acc5 = qs_q4_g64_acc_row_al16(x_g + 5u * stride_k, w0, w1, ws, wb, acc5);
                if (m_len > 6u) acc6 = qs_q4_g64_acc_row_al16(x_g + 6u * stride_k, w0, w1, ws, wb, acc6);
            }
        }
    } else {
        for (uint g = 0u; g < ng64; ++g) {
            const uint uv = w_ptr[size_t(g) * 8u];
            const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
            const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
            const float4 w0 = float4(as_type<half4>(nl | q4_mask) - q4_bias);
            const float4 w1 = float4(as_type<half4>(nh | q4_mask) - q4_bias);
            const float ws = float(s_row[g]);
            const float wb = float(b_row[g]);

            const device bfloat16_t* x_g = x_base + size_t(g) * 64u;
            acc0 = qs_q4_g64_acc_row_unaligned(x_g + 0u * stride_k, w0, w1, ws, wb, acc0);
            if (m_len > 1u) acc1 = qs_q4_g64_acc_row_unaligned(x_g + 1u * stride_k, w0, w1, ws, wb, acc1);
            if (m_len > 2u) acc2 = qs_q4_g64_acc_row_unaligned(x_g + 2u * stride_k, w0, w1, ws, wb, acc2);
            if (m_len > 3u) acc3 = qs_q4_g64_acc_row_unaligned(x_g + 3u * stride_k, w0, w1, ws, wb, acc3);
            if (m_len > 4u) acc4 = qs_q4_g64_acc_row_unaligned(x_g + 4u * stride_k, w0, w1, ws, wb, acc4);
            if (m_len > 5u) acc5 = qs_q4_g64_acc_row_unaligned(x_g + 5u * stride_k, w0, w1, ws, wb, acc5);
            if (m_len > 6u) acc6 = qs_q4_g64_acc_row_unaligned(x_g + 6u * stride_k, w0, w1, ws, wb, acc6);
            if (m_len > 7u) acc7 = qs_q4_g64_acc_row_unaligned(x_g + 7u * stride_k, w0, w1, ws, wb, acc7);
        }
    }

    const size_t stride_n = size_t(p.N);
    device bfloat16_t* y_col = y + size_t(m0) * stride_n + size_t(n);
    qs_q4_g64_reduce_store(acc0, lk, y_col + 0u * stride_n);
    if (m_len > 1u) qs_q4_g64_reduce_store(acc1, lk, y_col + 1u * stride_n);
    if (m_len > 2u) qs_q4_g64_reduce_store(acc2, lk, y_col + 2u * stride_n);
    if (m_len > 3u) qs_q4_g64_reduce_store(acc3, lk, y_col + 3u * stride_n);
    if (m_len > 4u) qs_q4_g64_reduce_store(acc4, lk, y_col + 4u * stride_n);
    if (m_len > 5u) qs_q4_g64_reduce_store(acc5, lk, y_col + 5u * stride_n);
    if (m_len > 6u) qs_q4_g64_reduce_store(acc6, lk, y_col + 6u * stride_n);
    if (m_len > 7u) qs_q4_g64_reduce_store(acc7, lk, y_col + 7u * stride_n);
}

// ---------------------------------------------------------------------------
// 4b-mlx. Exact MathOrder.mlx Affine Q4-G64 QMV Kernels
//         (`qs_q4_g64_mlx_qmv_fast_bf16`, `qs_q4_g64_mlx_qmv_wide_bf16`)
//         Compiled with MathMode.precise, ZERO explicit metal::fma.
//         - `qs_q4_g64_mlx_qmv_fast_bf16`: matches Stock MLX `affine_qmv_fast`
//           (`quantized.h:851-962`), TG = 128 (4 sgs x 4 rows/sg = 16 rows/TG),
//           32 lanes/col, values_per_thread = 16, block_size = 512,
//           exact `load_vector` + `qdot` (`scale * accum + sum * bias`), 32-lane `simd_sum`.
//         - `qs_q4_g64_mlx_qmv_wide_bf16`: matches Stock MLX `affine_qmv_wide`
//           (`quantized.h:1129-1220`), TG = 64 (2 sgs x 4 rows/sg = 8 rows/TG),
//           k_lanes = 8 striding over groups `g = k_lane; g += 8`, sub = 8,
//           non-FMA `dequantize` + `acc += float(xc[i]) * w_dq[i]`, `simd_shuffle_down(4,2,1)`.
// ---------------------------------------------------------------------------
inline float qs_mlx_q4_load_vec16(const device bfloat16_t* xp, thread float* x_thread) {
    float sum = 0.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 16; i += 4) {
        const float x0 = float(xp[i + 0]);
        const float x1 = float(xp[i + 1]);
        const float x2 = float(xp[i + 2]);
        const float x3 = float(xp[i + 3]);
        sum += x0 + x1 + x2 + x3;
        x_thread[i + 0] = x0;
        x_thread[i + 1] = x1 / 16.0f;
        x_thread[i + 2] = x2 / 256.0f;
        x_thread[i + 3] = x3 / 4096.0f;
    }
    return sum;
}

inline float qs_mlx_q4_qdot16(
    const device uchar* wl,
    const thread float* x_thread,
    float scale,
    float bias,
    float sum) {
    const device ushort* ws = (const device ushort*)wl;
    float accum = 0.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
        const ushort wv = ws[i];
        accum += (x_thread[4 * i + 0] * float(wv & 0x000fu) +
                  x_thread[4 * i + 1] * float(wv & 0x00f0u) +
                  x_thread[4 * i + 2] * float(wv & 0x0f00u) +
                  x_thread[4 * i + 3] * float(wv & 0xf000u));
    }
    return scale * accum + sum * bias;
}

kernel void qs_q4_g64_mlx_qmv_fast_bf16(
    const device bfloat16_t* x      [[buffer(0)]], // [M, K]
    const device uint* w_q          [[buffer(1)]], // [N, K/8]
    const device bfloat16_t* scales [[buffer(2)]], // [N, K/64]
    const device bfloat16_t* biases [[buffer(3)]], // [N, K/64]
    device bfloat16_t* y            [[buffer(4)]], // [M, N]
    constant QsGemmParams& p        [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sgi                        [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]) {
    constexpr uint NUM_SG = 4u;
    constexpr uint ROWS_PER_SG = 4u;
    constexpr uint VPT = 16u;
    constexpr uint BLOCK_SIZE = 512u; // 16 * 32
    constexpr uint SCALE_STEP = 4u;   // 64 / 16

    const uint m = tgid.x;
    const uint out_row = tgid.y * (NUM_SG * ROWS_PER_SG) + sgi * ROWS_PER_SG;
    if (m >= p.M || out_row >= p.N) return;

    const uint last_row = min(ROWS_PER_SG - 1u, p.N - 1u - out_row);
    const size_t in_vec_size_w = size_t(p.K >> 1); // bytes per weight row (bits=4 -> K/2 bytes)
    const size_t in_vec_size_g = size_t(p.K >> 6); // K / 64

    const device uchar* ws = reinterpret_cast<const device uchar*>(w_q) +
                             size_t(out_row) * in_vec_size_w + size_t(lane) * 8ul;
    const device bfloat16_t* sl_base = scales + size_t(out_row) * in_vec_size_g + size_t(lane / SCALE_STEP);
    const device bfloat16_t* bl_base = biases + size_t(out_row) * in_vec_size_g + size_t(lane / SCALE_STEP);
    const device bfloat16_t* xp = x + size_t(m) * size_t(p.K) + size_t(lane) * size_t(VPT);
    device bfloat16_t* yp = y + size_t(m) * size_t(p.N) + size_t(out_row);

    float x_thread[16];
    float result[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    const uint aligned_end = (p.K / BLOCK_SIZE) * BLOCK_SIZE;
    for (uint k = 0u; k < aligned_end; k += BLOCK_SIZE) {
        const float sum = qs_mlx_q4_load_vec16(xp, x_thread);
        #pragma clang loop unroll(full)
        for (uint row = 0u; row < ROWS_PER_SG; ++row) {
            const uint src = min(row, last_row);
            const device uchar* wl = ws + size_t(src) * in_vec_size_w;
            const float s = float(sl_base[size_t(src) * in_vec_size_g]);
            const float b = float(bl_base[size_t(src) * in_vec_size_g]);
            result[row] += qs_mlx_q4_qdot16(wl, x_thread, s, b, sum);
        }
        ws += 256ul; // BLOCK_SIZE / 2 bytes
        sl_base += 8ul; // BLOCK_SIZE / 64
        bl_base += 8ul;
        xp += BLOCK_SIZE;
    }

    if (aligned_end < p.K) {
        if (aligned_end + lane * VPT < p.K) {
            const float sum = qs_mlx_q4_load_vec16(xp, x_thread);
            #pragma clang loop unroll(full)
            for (uint row = 0u; row < ROWS_PER_SG; ++row) {
                const uint src = min(row, last_row);
                const device uchar* wl = ws + size_t(src) * in_vec_size_w;
                const float s = float(sl_base[size_t(src) * in_vec_size_g]);
                const float b = float(bl_base[size_t(src) * in_vec_size_g]);
                result[row] += qs_mlx_q4_qdot16(wl, x_thread, s, b, sum);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint row = 0u; row < ROWS_PER_SG; ++row) {
        const float total = simd_sum(result[row]);
        if (lane == 0u && row <= last_row) {
            yp[row] = bfloat16_t(total);
        }
    }
}

kernel void qs_q4_g64_mlx_qmv_wide_bf16(
    const device bfloat16_t* x      [[buffer(0)]], // [M, K]
    const device uint* w_q          [[buffer(1)]], // [N, K/8]
    const device bfloat16_t* scales [[buffer(2)]], // [N, K/64]
    const device bfloat16_t* biases [[buffer(3)]], // [N, K/64]
    device bfloat16_t* y            [[buffer(4)]], // [M, N]
    constant QsGemmParams& p        [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sgi                        [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]) {
    constexpr uint NUM_SG = 2u;
    constexpr uint K_LANES = 8u;
    constexpr uint ROWS_PER_SG = 32u / K_LANES; // 4
    constexpr uint VECS_PER_TG = 8u;

    const uint k_lane = lane & 7u;
    const uint sg_row = lane >> 3;
    const uint out_row = tgid.y * (ROWS_PER_SG * NUM_SG) + ROWS_PER_SG * sgi + sg_row;
    const uint vec0 = tgid.x * VECS_PER_TG;
    if (vec0 >= p.M) return;

    const uint safe_row = min(out_row, p.N - 1u);
    const uint v_cnt = min(VECS_PER_TG, p.M - vec0);
    const size_t in_vec_size_w = size_t(p.K >> 1); // K * 4 / 8 bytes
    const uint ng64 = p.K >> 6;

    const device uchar* wrow = reinterpret_cast<const device uchar*>(w_q) + size_t(safe_row) * in_vec_size_w;
    const device bfloat16_t* srow = scales + size_t(safe_row) * size_t(ng64);
    const device bfloat16_t* brow = biases + size_t(safe_row) * size_t(ng64);

    const device bfloat16_t* xv[8];
    #pragma clang loop unroll(full)
    for (uint v = 0u; v < VECS_PER_TG; ++v) {
        xv[v] = x + size_t(min(vec0 + v, p.M - 1u)) * size_t(p.K);
    }

    float result[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    for (uint g = k_lane; g < ng64; g += K_LANES) {
        const float scale = float(srow[g]);
        const float bias = float(brow[g]);
        const float sc0 = scale;
        const float sc1 = scale / 16.0f;

        #pragma clang loop unroll(full)
        for (uint sc = 0u; sc < 8u; ++sc) {
            const uint k0 = g * 64u + sc * 8u;
            const device uchar* wc = wrow + size_t(k0 >> 1);
            float w_dq[8];
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                const uchar wb = wc[i];
                w_dq[2 * i + 0] = sc0 * float(wb & 0x0fu) + bias;
                w_dq[2 * i + 1] = sc1 * float(wb & 0xf0u) + bias;
            }
            for (uint v = 0u; v < v_cnt; ++v) {
                const device bfloat16_t* xc = xv[v] + size_t(k0);
                float acc = 0.0f;
                #pragma clang loop unroll(full)
                for (int i = 0; i < 8; ++i) {
                    acc += float(xc[i]) * w_dq[i];
                }
                result[v] += acc;
            }
        }
    }

    for (uint v = 0u; v < v_cnt; ++v) {
        result[v] += simd_shuffle_down(result[v], 4);
        result[v] += simd_shuffle_down(result[v], 2);
        result[v] += simd_shuffle_down(result[v], 1);
    }

    if (k_lane == 0u && out_row < p.N) {
        for (uint v = 0u; v < v_cnt; ++v) {
            y[size_t(vec0 + v) * size_t(p.N) + size_t(out_row)] = bfloat16_t(result[v]);
        }
    }
}

// ---------------------------------------------------------------------------
// 4c. Shape-Optimized Multi-Row Affine Q2-G64 GEMM (`qs_q2_g64_gemm_bm4_bf16`, `qs_q2_g64_gemm_bm8_bf16`)
//     Matches MLX `quantized_matmul(x, w_q, scales, biases, transpose=true, group_size=64, bits=2)`.
//     Each 64-element group packs into 4 uint32 words (16 x 2-bit unsigned ints per uint32).
//     4 lanes (lk = 0..3) cover one 64-element group: 1 uint32 (16 contiguous weights) per lane,
//     coalescing a full 16-byte uint4 weight group across 4 adjacent lanes, and 2x uint4 = 16
//     BF16 activations per lane.
//     Both kernels share `qs_q2_g64_acc_row` and 4-lane butterfly reduction (2, 1) -> exact 0-ULP
//     bit-for-bit row invariance across ALL M >= 1 (`M = 1` vs `M = 4` vs `M = 7` vs `M = 8` vs `M = 12`).
//     - `qs_q2_g64_gemm_bm4_bf16`: BM = 4, BN = 32, TG = 128 (4 sgs x 8 cols/sg x 4 lanes/col).
//       Zero idle lanes for M = 1..4 (grid: ceil(M / 4), ceil(N / 32), 1).
//     - `qs_q2_g64_gemm_bm8_bf16`: BM = 8, BN = 16, TG = 128 (4 sgs x 4 cols/sg x 2 lockstep row-halves x 4 lanes/col).
//       Up to 8x DRAM weight reuse for M >= 5 (safe for all M >= 1; grid: ceil(M / 8), ceil(N / 16), 1).
// ---------------------------------------------------------------------------
inline float qs_q2_g64_acc_row(
    const device bfloat16_t* x_row,
    uint k,
    bool x_al16,
    half4 w0,
    half4 w1,
    half4 w2,
    half4 w3,
    float ws,
    float wb,
    float acc) {
    float4 x0, x1, x2, x3;
    if (x_al16) {
        const uint4 xu0 = *(const device uint4*)(x_row + k);
        const uint4 xu1 = *(const device uint4*)(x_row + k + 8u);
        x0 = float4(as_type<vec<bfloat16_t, 4>>(xu0.xy));
        x1 = float4(as_type<vec<bfloat16_t, 4>>(xu0.zw));
        x2 = float4(as_type<vec<bfloat16_t, 4>>(xu1.xy));
        x3 = float4(as_type<vec<bfloat16_t, 4>>(xu1.zw));
    } else {
        x0 = float4(float(x_row[k +  0u]), float(x_row[k +  1u]), float(x_row[k +  2u]), float(x_row[k +  3u]));
        x1 = float4(float(x_row[k +  4u]), float(x_row[k +  5u]), float(x_row[k +  6u]), float(x_row[k +  7u]));
        x2 = float4(float(x_row[k +  8u]), float(x_row[k +  9u]), float(x_row[k + 10u]), float(x_row[k + 11u]));
        x3 = float4(float(x_row[k + 12u]), float(x_row[k + 13u]), float(x_row[k + 14u]), float(x_row[k + 15u]));
    }
    float4 dp = metal::fma(x0, float4(w0), float4(0.0f));
    dp = metal::fma(x1, float4(w1), dp);
    dp = metal::fma(x2, float4(w2), dp);
    dp = metal::fma(x3, float4(w3), dp);
    const float4 xs = (x0 + x1) + (x2 + x3);
    const float d = (dp.x + dp.y) + (dp.z + dp.w);
    const float s_sum = (xs.x + xs.y) + (xs.z + xs.w);
    return metal::fma(d, ws, metal::fma(s_sum, wb, acc));
}

kernel void qs_q2_g64_gemm_bm4_bf16(
    const device bfloat16_t* x      [[buffer(0)]], // [M, K]
    const device uint* w_q          [[buffer(1)]], // [N, K/16]
    const device bfloat16_t* scales [[buffer(2)]], // [N, K/64]
    const device bfloat16_t* biases [[buffer(3)]], // [N, K/64]
    device bfloat16_t* y            [[buffer(4)]], // [M, N]
    constant QsGemmParams& p        [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sgi                        [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]) {
    const uint m0 = tgid.x * 4u;
    const uint n = tgid.y * 32u + sgi * 8u + (lane >> 2);
    const uint lk = lane & 3u;
    if (m0 >= p.M || n >= p.N) return;

    const uint r_cnt = min(4u, p.M - m0);
    const uint ng64 = p.K >> 6;
    const device uint* w_row = w_q + size_t(n) * size_t(p.K >> 4);
    const device bfloat16_t* s_row = scales + size_t(n) * size_t(ng64);
    const device bfloat16_t* b_row = biases + size_t(n) * size_t(ng64);

    const device bfloat16_t* x_r0 = x + size_t(m0) * size_t(p.K);
    const device bfloat16_t* x_r1 = x + size_t(m0 + ((r_cnt > 1u) ? 1u : 0u)) * size_t(p.K);
    const device bfloat16_t* x_r2 = x + size_t(m0 + ((r_cnt > 2u) ? 2u : 0u)) * size_t(p.K);
    const device bfloat16_t* x_r3 = x + size_t(m0 + ((r_cnt > 3u) ? 3u : 0u)) * size_t(p.K);

    const ushort4 q2_mask = ushort4(0x6400u);
    const half4 q2_bias = half4(1024.0h);
    const bool x_al16 = ((reinterpret_cast<ulong>(x) & 15ul) == 0ul) && ((p.K & 7u) == 0u);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (uint g = 0; g < ng64; ++g) {
        const uint k = g * 64u + lk * 16u;
        const uint uv = w_row[g * 4u + lk];
        const ushort4 q0 = ushort4(uv,       uv >>  2, uv >>  4, uv >>  6) & ushort4(3u);
        const ushort4 q1 = ushort4(uv >>  8, uv >> 10, uv >> 12, uv >> 14) & ushort4(3u);
        const ushort4 q2 = ushort4(uv >> 16, uv >> 18, uv >> 20, uv >> 22) & ushort4(3u);
        const ushort4 q3 = ushort4(uv >> 24, uv >> 26, uv >> 28, uv >> 30) & ushort4(3u);
        const half4 w0 = as_type<half4>(q0 | q2_mask) - q2_bias;
        const half4 w1 = as_type<half4>(q1 | q2_mask) - q2_bias;
        const half4 w2 = as_type<half4>(q2 | q2_mask) - q2_bias;
        const half4 w3 = as_type<half4>(q3 | q2_mask) - q2_bias;
        const float ws = float(s_row[g]);
        const float wb = float(b_row[g]);

        acc0 = qs_q2_g64_acc_row(x_r0, k, x_al16, w0, w1, w2, w3, ws, wb, acc0);
        if (r_cnt > 1u) acc1 = qs_q2_g64_acc_row(x_r1, k, x_al16, w0, w1, w2, w3, ws, wb, acc1);
        if (r_cnt > 2u) acc2 = qs_q2_g64_acc_row(x_r2, k, x_al16, w0, w1, w2, w3, ws, wb, acc2);
        if (r_cnt > 3u) acc3 = qs_q2_g64_acc_row(x_r3, k, x_al16, w0, w1, w2, w3, ws, wb, acc3);
    }

    acc0 += simd_shuffle_xor(acc0, 2);
    acc0 += simd_shuffle_xor(acc0, 1);
    if (lk == 0u) y[size_t(m0 + 0u) * size_t(p.N) + size_t(n)] = bfloat16_t(acc0);

    if (r_cnt > 1u) {
        acc1 += simd_shuffle_xor(acc1, 2);
        acc1 += simd_shuffle_xor(acc1, 1);
        if (lk == 0u) y[size_t(m0 + 1u) * size_t(p.N) + size_t(n)] = bfloat16_t(acc1);
    }
    if (r_cnt > 2u) {
        acc2 += simd_shuffle_xor(acc2, 2);
        acc2 += simd_shuffle_xor(acc2, 1);
        if (lk == 0u) y[size_t(m0 + 2u) * size_t(p.N) + size_t(n)] = bfloat16_t(acc2);
    }
    if (r_cnt > 3u) {
        acc3 += simd_shuffle_xor(acc3, 2);
        acc3 += simd_shuffle_xor(acc3, 1);
        if (lk == 0u) y[size_t(m0 + 3u) * size_t(p.N) + size_t(n)] = bfloat16_t(acc3);
    }
}

kernel void qs_q2_g64_gemm_bm8_bf16(
    const device bfloat16_t* x      [[buffer(0)]], // [M, K]
    const device uint* w_q          [[buffer(1)]], // [N, K/16]
    const device bfloat16_t* scales [[buffer(2)]], // [N, K/64]
    const device bfloat16_t* biases [[buffer(3)]], // [N, K/64]
    device bfloat16_t* y            [[buffer(4)]], // [M, N]
    constant QsGemmParams& p        [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sgi                        [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]) {
    const uint m0 = tgid.x * 8u;
    const uint n = tgid.y * 16u + sgi * 4u + (lane >> 3);
    const uint sub = lane & 7u;
    const uint row_half = sub >> 2;
    const uint lk = sub & 3u;
    if (m0 >= p.M || n >= p.N) return;

    const uint m_len = min(8u, p.M - m0);
    const uint r_base = row_half * 4u;
    if (r_base >= m_len) return;
    const uint r_cnt = min(4u, m_len - r_base);
    const uint m_base = m0 + r_base;

    const uint ng64 = p.K >> 6;
    const device uint* w_row = w_q + size_t(n) * size_t(p.K >> 4);
    const device bfloat16_t* s_row = scales + size_t(n) * size_t(ng64);
    const device bfloat16_t* b_row = biases + size_t(n) * size_t(ng64);

    const device bfloat16_t* x_r0 = x + size_t(m_base) * size_t(p.K);
    const device bfloat16_t* x_r1 = x + size_t(m_base + ((r_cnt > 1u) ? 1u : 0u)) * size_t(p.K);
    const device bfloat16_t* x_r2 = x + size_t(m_base + ((r_cnt > 2u) ? 2u : 0u)) * size_t(p.K);
    const device bfloat16_t* x_r3 = x + size_t(m_base + ((r_cnt > 3u) ? 3u : 0u)) * size_t(p.K);

    const ushort4 q2_mask = ushort4(0x6400u);
    const half4 q2_bias = half4(1024.0h);
    const bool x_al16 = ((reinterpret_cast<ulong>(x) & 15ul) == 0ul) && ((p.K & 7u) == 0u);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (uint g = 0; g < ng64; ++g) {
        const uint k = g * 64u + lk * 16u;
        const uint uv = w_row[g * 4u + lk];
        const ushort4 q0 = ushort4(uv,       uv >>  2, uv >>  4, uv >>  6) & ushort4(3u);
        const ushort4 q1 = ushort4(uv >>  8, uv >> 10, uv >> 12, uv >> 14) & ushort4(3u);
        const ushort4 q2 = ushort4(uv >> 16, uv >> 18, uv >> 20, uv >> 22) & ushort4(3u);
        const ushort4 q3 = ushort4(uv >> 24, uv >> 26, uv >> 28, uv >> 30) & ushort4(3u);
        const half4 w0 = as_type<half4>(q0 | q2_mask) - q2_bias;
        const half4 w1 = as_type<half4>(q1 | q2_mask) - q2_bias;
        const half4 w2 = as_type<half4>(q2 | q2_mask) - q2_bias;
        const half4 w3 = as_type<half4>(q3 | q2_mask) - q2_bias;
        const float ws = float(s_row[g]);
        const float wb = float(b_row[g]);

        acc0 = qs_q2_g64_acc_row(x_r0, k, x_al16, w0, w1, w2, w3, ws, wb, acc0);
        if (r_cnt > 1u) acc1 = qs_q2_g64_acc_row(x_r1, k, x_al16, w0, w1, w2, w3, ws, wb, acc1);
        if (r_cnt > 2u) acc2 = qs_q2_g64_acc_row(x_r2, k, x_al16, w0, w1, w2, w3, ws, wb, acc2);
        if (r_cnt > 3u) acc3 = qs_q2_g64_acc_row(x_r3, k, x_al16, w0, w1, w2, w3, ws, wb, acc3);
    }

    acc0 += simd_shuffle_xor(acc0, 2);
    acc0 += simd_shuffle_xor(acc0, 1);
    if (lk == 0u) y[size_t(m_base + 0u) * size_t(p.N) + size_t(n)] = bfloat16_t(acc0);

    if (r_cnt > 1u) {
        acc1 += simd_shuffle_xor(acc1, 2);
        acc1 += simd_shuffle_xor(acc1, 1);
        if (lk == 0u) y[size_t(m_base + 1u) * size_t(p.N) + size_t(n)] = bfloat16_t(acc1);
    }
    if (r_cnt > 2u) {
        acc2 += simd_shuffle_xor(acc2, 2);
        acc2 += simd_shuffle_xor(acc2, 1);
        if (lk == 0u) y[size_t(m_base + 2u) * size_t(p.N) + size_t(n)] = bfloat16_t(acc2);
    }
    if (r_cnt > 3u) {
        acc3 += simd_shuffle_xor(acc3, 2);
        acc3 += simd_shuffle_xor(acc3, 1);
        if (lk == 0u) y[size_t(m_base + 3u) * size_t(p.N) + size_t(n)] = bfloat16_t(acc3);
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

// 128-bit coalesced (8 bfloat16/thread) contiguous elementwise add/mul/silu_mul.
// Runs the exact same per-lane float math as qs_elemwise_bf16 -> 0-ULP bit-exact.
kernel void qs_elemwise_bf16_v8(
    const device bfloat16_t* a [[buffer(0)]],
    const device bfloat16_t* b [[buffer(1)]],
    device bfloat16_t* out     [[buffer(2)]],
    constant QsElemParams& p   [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
    const uint base = tid * 8u;
    if (base >= p.count) return;
    if (p.count - base >= 8u) {
        const vec<bfloat16_t, 4> a0 = *(const device vec<bfloat16_t, 4>*)(a + base);
        const vec<bfloat16_t, 4> a1 = *(const device vec<bfloat16_t, 4>*)(a + base + 4u);
        const vec<bfloat16_t, 4> b0 = *(const device vec<bfloat16_t, 4>*)(b + base);
        const vec<bfloat16_t, 4> b1 = *(const device vec<bfloat16_t, 4>*)(b + base + 4u);
        vec<bfloat16_t, 4> r0, r1;
        if (p.op == 0u) {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                r0[i] = bfloat16_t(float(a0[i]) + float(b0[i]));
                r1[i] = bfloat16_t(float(a1[i]) + float(b1[i]));
            }
        } else if (p.op == 1u) {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                r0[i] = bfloat16_t(float(a0[i]) * float(b0[i]));
                r1[i] = bfloat16_t(float(a1[i]) * float(b1[i]));
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                const float fa0 = float(a0[i]);
                const float s0 = (fa0 < -80.0f) ? 0.0f : (fa0 * qs_ops_safe_sigmoid(fa0));
                r0[i] = bfloat16_t(s0 * float(b0[i]));
                const float fa1 = float(a1[i]);
                const float s1 = (fa1 < -80.0f) ? 0.0f : (fa1 * qs_ops_safe_sigmoid(fa1));
                r1[i] = bfloat16_t(s1 * float(b1[i]));
            }
        }
        *(device vec<bfloat16_t, 4>*)(out + base) = r0;
        *(device vec<bfloat16_t, 4>*)(out + base + 4u) = r1;
    } else {
        for (uint idx = base; idx < p.count; ++idx) {
            const float fa = float(a[idx]);
            const float fb = float(b[idx]);
            float r = 0.0f;
            if (p.op == 0u) r = fa + fb;
            else if (p.op == 1u) r = fa * fb;
            else {
                const float s = (fa < -80.0f) ? 0.0f : (fa * qs_ops_safe_sigmoid(fa));
                r = s * fb;
            }
            out[idx] = bfloat16_t(r);
        }
    }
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

kernel void qs_fill_bf16_vec8(
    device bfloat16_t* out   [[buffer(0)]],
    constant QsElemParams& p [[buffer(1)]],
    uint tid                 [[thread_position_in_grid]]) {
    const size_t base = size_t(tid) * 8ul;
    const size_t cnt = size_t(p.count);
    if (base >= cnt) return;
    const bfloat16_t bv = bfloat16_t(p.val_f);
    if (base + 8ul <= cnt && ((reinterpret_cast<ulong>(out) & 15ul) == 0ul)) {
        const ushort raw16 = as_type<ushort>(bv);
        const uint packed = uint(raw16) | (uint(raw16) << 16u);
        *(device uint4*)(out + base) = uint4(packed);
    } else {
        const size_t lim = min(8ul, cnt - base);
        for (size_t i = 0ul; i < lim; ++i) {
            out[base + i] = bv;
        }
    }
}

kernel void qs_fill_u32_vec4(
    device uint* out         [[buffer(0)]],
    constant QsElemParams& p [[buffer(1)]],
    uint tid                 [[thread_position_in_grid]]) {
    const size_t base = size_t(tid) * 4ul;
    const size_t cnt = size_t(p.count);
    if (base >= cnt) return;
    if (base + 4ul <= cnt && ((reinterpret_cast<ulong>(out) & 15ul) == 0ul)) {
        *(device uint4*)(out + base) = uint4(p.val_u);
    } else {
        const size_t lim = min(4ul, cnt - base);
        for (size_t i = 0ul; i < lim; ++i) {
            out[base + i] = p.val_u;
        }
    }
}

kernel void qs_fill_u32_vec16(
    device uint* out         [[buffer(0)]],
    constant QsElemParams& p [[buffer(1)]],
    uint tid                 [[thread_position_in_grid]]) {
    const size_t base = size_t(tid) * 16ul;
    const size_t cnt = size_t(p.count);
    if (base >= cnt) return;
    const uint4 v = uint4(p.val_u);
    if (base + 16ul <= cnt && ((reinterpret_cast<ulong>(out) & 15ul) == 0ul)) {
        device uint4* dst = (device uint4*)(out + base);
        dst[0] = v;
        dst[1] = v;
        dst[2] = v;
        dst[3] = v;
    } else if ((reinterpret_cast<ulong>(out) & 15ul) == 0ul) {
        size_t pos = base;
        while (pos + 4ul <= cnt) {
            *(device uint4*)(out + pos) = v;
            pos += 4ul;
        }
        while (pos < cnt) {
            out[pos++] = p.val_u;
        }
    } else {
        const size_t lim = min(16ul, cnt - base);
        for (size_t i = 0ul; i < lim; ++i) {
            out[base + i] = p.val_u;
        }
    }
}

kernel void qs_fill_f32_vec4(
    device float* out        [[buffer(0)]],
    constant QsElemParams& p [[buffer(1)]],
    uint tid                 [[thread_position_in_grid]]) {
    const size_t base = size_t(tid) * 4ul;
    const size_t cnt = size_t(p.count);
    if (base >= cnt) return;
    if (base + 4ul <= cnt && ((reinterpret_cast<ulong>(out) & 15ul) == 0ul)) {
        *(device uint4*)(out + base) = uint4(as_type<uint>(p.val_f));
    } else {
        const size_t lim = min(4ul, cnt - base);
        for (size_t i = 0ul; i < lim; ++i) {
            out[base + i] = p.val_f;
        }
    }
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

// Exact MLX `Sigmoid<bfloat16_t>` bit-for-bit across all 65,536 BF16 bit patterns (incl. NaN/Inf).
kernel void qs_sigmoid_mlx_bf16(
    const device bfloat16_t* src [[buffer(0)]],
    device bfloat16_t* dst       [[buffer(1)]],
    constant QsElemParams& p     [[buffer(2)]],
    uint tid                     [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    const bfloat16_t x = src[tid];
    const bfloat16_t ax = bfloat16_t(metal::fabs(float(x)));
    const bfloat16_t ex = bfloat16_t(metal::precise::exp(float(ax)));
    const bfloat16_t den = bfloat16_t(1.0f + float(ex));
    const bfloat16_t y = bfloat16_t(1.0f / float(den));
    dst[tid] = (float(x) < 0.0f) ? y : bfloat16_t(1.0f - float(y));
}

kernel void qs_sigmoid_f32(
    const device float* src  [[buffer(0)]],
    device float* dst        [[buffer(1)]],
    constant QsElemParams& p [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    dst[tid] = qs_ops_safe_sigmoid(src[tid]);
}

kernel void qs_sigmoid_mlx_f32(
    const device float* src  [[buffer(0)]],
    device float* dst        [[buffer(1)]],
    constant QsElemParams& p [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    const float x = src[tid];
    const float tail = 1.f / (1.f + metal::precise::exp(abs(x)));
    dst[tid] = x < 0.f ? tail : 1.f - tail;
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

// Exact MathOrder.mlx Dense GQA SDPA (`qs_dense_sdpa_mlx_bf16`):
// Matches Stock MLX `sdpa_vector` (`sdpa_vector.h:25-211`) line-for-line for D <= 256:
// - TG = (1024, 1, 1) (BN = 32 simdgroups, BD = 32 lanes), Grid = (SQ, HQ, B).
// - Contiguous qk_per_thread = ceil(D / 32) elements per lane (d = lane * qk_per_thread + i).
// - Pre-scales q[i] = float(q_ptr[d]) * p.scale BEFORE dot product.
// - Loop k = sgi; k < max_k; k += 32: non-FMA score & output accumulation,
//   max_score init -FLT_MAX, metal::fast::exp, cross-simdgroup reduction via
//   max_scores[32], sum_exp_scores[32], outputs[32 * 32], direct division o[j] / sum_exp_score.
// Compiled with MathMode.precise, 100% deterministic, zero float atomics.
kernel void qs_dense_sdpa_mlx_bf16(
    const device bfloat16_t* Q [[buffer(0)]],
    const device bfloat16_t* K [[buffer(1)]],
    const device bfloat16_t* V [[buffer(2)]],
    device bfloat16_t* O       [[buffer(3)]],
    constant QsSdpaParams& p   [[buffer(4)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint sq = tgid.x;
    const uint hq = tgid.y;
    const uint b = tgid.z;
    if (sq >= p.SQ || hq >= p.HQ || b >= p.B) return;

    constexpr uint BN = 32u;
    constexpr uint BD = 32u;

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

    const uint qk_per_thread = (D + 31u) >> 5;
    const uint d_base = lane * qk_per_thread;

    threadgroup float outputs[BN * BD];
    threadgroup float max_scores[BN];
    threadgroup float sum_exp_scores[BN];

    float q[8];
    float o[8];
    for (uint i = 0u; i < qk_per_thread; ++i) {
        const uint d = d_base + i;
        q[i] = (d < D) ? (p.scale * float(q_ptr[d])) : 0.0f;
        o[i] = 0.0f;
    }

    float max_score = -metal::numeric_limits<float>::max();
    float sum_exp_score = 0.0f;

    if (D == 256u) {
        for (uint k = sgi; k < max_k; k += BN) {
            const device bfloat16_t* k_row = k_base + size_t(k) * size_t(p.k_ss) + d_base;
            const device bfloat16_t* v_row = v_base + size_t(k) * size_t(p.v_ss) + d_base;
            float score = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                score += q[j] * float(k_row[j]);
            }
            score = simd_sum(score);

            const float new_max = metal::max(max_score, score);
            const float factor = metal::fast::exp(max_score - new_max);
            const float exp_score = metal::fast::exp(score - new_max);
            max_score = new_max;
            sum_exp_score = sum_exp_score * factor + exp_score;

            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                o[j] = o[j] * factor + exp_score * float(v_row[j]);
            }
        }
    } else {
        for (uint k = sgi; k < max_k; k += BN) {
            const device bfloat16_t* k_row = k_base + size_t(k) * size_t(p.k_ss);
            const device bfloat16_t* v_row = v_base + size_t(k) * size_t(p.v_ss);
            float score = 0.0f;
            for (uint j = 0u; j < qk_per_thread; ++j) {
                const uint d = d_base + j;
                if (d < D) {
                    score += q[j] * float(k_row[d]);
                }
            }
            score = simd_sum(score);

            const float new_max = metal::max(max_score, score);
            const float factor = metal::fast::exp(max_score - new_max);
            const float exp_score = metal::fast::exp(score - new_max);
            max_score = new_max;
            sum_exp_score = sum_exp_score * factor + exp_score;

            for (uint j = 0u; j < qk_per_thread; ++j) {
                const uint d = d_base + j;
                if (d < D) {
                    o[j] = o[j] * factor + exp_score * float(v_row[d]);
                }
            }
        }
    }

    if (lane == 0u) {
        max_scores[sgi] = max_score;
        sum_exp_scores[sgi] = sum_exp_score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    max_score = max_scores[lane];
    const float new_max = simd_max(max_score);
    const float factor = metal::fast::exp(max_score - new_max);
    sum_exp_score = simd_sum(sum_exp_scores[lane] * factor);

    for (uint i = 0u; i < qk_per_thread; ++i) {
        outputs[lane * BD + sgi] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[sgi * BD + lane] * factor);
        o[i] = (sum_exp_score == 0.0f) ? o[i] : (o[i] / sum_exp_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        const uint out_d_base = sgi * qk_per_thread;
        for (uint i = 0u; i < qk_per_thread; ++i) {
            const uint d = out_d_base + i;
            if (d < D) {
                o_ptr[d] = bfloat16_t(o[i]);
            }
        }
    }
}

// Exact MathOrder.mlx 2-Pass SDPA Pass 1 (`qs_dense_sdpa_mlx_2pass_1_bf16`):
// Matches Stock MLX `sdpa_vector_2pass_1` (`sdpa_vector.h:215-467`):
// - Strided block assignment `k = block_idx; k < max_k; k += blocks`.
// - Non-FMA score & output accumulation, max_score init -FLT_MAX, metal::fast::exp.
// - Truncates partial_o to bfloat16_t (matching MLX `out[i] = static_cast<T>(o[i])`).
// - Layout: partial_o [B * HQ, SQ, blocks, D] (bf16), partial_m/l [B * HQ, SQ, blocks] (f32).
// Grid: (HKV * (gqa / tg_y), B * SQ, blocks), TG: (32, tg_y, 1).
kernel void qs_dense_sdpa_mlx_2pass_1_bf16(
    const device bfloat16_t* Q [[buffer(0)]],
    const device bfloat16_t* K [[buffer(1)]],
    const device bfloat16_t* V [[buffer(2)]],
    device bfloat16_t* partial_o [[buffer(3)]],
    device float* partial_m    [[buffer(4)]],
    device float* partial_l    [[buffer(5)]],
    constant QsSdpaParams& p   [[buffer(6)]],
    uint3 tptg                 [[threads_per_threadgroup]],
    uint3 tidtg                [[thread_position_in_threadgroup]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint hq = tgid.x * tptg.y + tidtg.y;
    const uint bs = tgid.y * tptg.z + tidtg.z;
    const uint block_idx = tgid.z;
    const uint b = bs / p.SQ;
    const uint sq = bs - b * p.SQ;
    if (hq >= p.HQ || b >= p.B || sq >= p.SQ || block_idx >= p.n_splits) return;

    const uint gqa = p.HQ / p.HKV;
    const uint hkv = hq / gqa;
    const uint D = p.D;
    const uint blocks = p.n_splits;
    const uint max_k = (p.is_causal != 0u)
        ? uint(min(ulong(p.SK), ulong(p.causal_offset) + ulong(sq) + 1ul))
        : p.SK;

    const uint bh = b * p.HQ + hq;
    const size_t q_off = size_t(bh) * size_t(p.SQ) + size_t(sq);
    const size_t slot = q_off * size_t(blocks) + size_t(block_idx);

    const device bfloat16_t* q_ptr = Q + q_off * size_t(D);
    const device bfloat16_t* k_base = K + (size_t(b) * size_t(p.k_sb) + size_t(hkv) * size_t(p.k_sh));
    const device bfloat16_t* v_base = V + (size_t(b) * size_t(p.v_sb) + size_t(hkv) * size_t(p.v_sh));
    device bfloat16_t* po_ptr = partial_o + slot * size_t(D);

    const uint qk_per_thread = (D + 31u) >> 5;
    const uint d_base = lane * qk_per_thread;

    float q[8];
    float o[8];
    for (uint i = 0u; i < qk_per_thread; ++i) {
        const uint d = d_base + i;
        q[i] = (d < D) ? (p.scale * float(q_ptr[d])) : 0.0f;
        o[i] = 0.0f;
    }

    float max_score = -metal::numeric_limits<float>::max();
    float sum_exp_score = 0.0f;

    if (D == 256u) {
        for (uint k = block_idx; k < max_k; k += blocks) {
            const device bfloat16_t* k_row = k_base + size_t(k) * size_t(p.k_ss) + d_base;
            const device bfloat16_t* v_row = v_base + size_t(k) * size_t(p.v_ss) + d_base;
            float score = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                score += q[j] * float(k_row[j]);
            }
            score = simd_sum(score);

            const float new_max = metal::max(max_score, score);
            const float factor = metal::fast::exp(max_score - new_max);
            const float exp_score = metal::fast::exp(score - new_max);
            max_score = new_max;
            sum_exp_score = sum_exp_score * factor + exp_score;

            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                o[j] = o[j] * factor + exp_score * float(v_row[j]);
            }
        }
        if (lane == 0u) {
            partial_m[slot] = max_score;
            partial_l[slot] = sum_exp_score;
        }
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            po_ptr[d_base + j] = bfloat16_t(o[j]);
        }
        return;
    }

    for (uint k = block_idx; k < max_k; k += blocks) {
        const device bfloat16_t* k_row = k_base + size_t(k) * size_t(p.k_ss);
        const device bfloat16_t* v_row = v_base + size_t(k) * size_t(p.v_ss);
        float score = 0.0f;
        for (uint j = 0u; j < qk_per_thread; ++j) {
            const uint d = d_base + j;
            if (d < D) {
                score += q[j] * float(k_row[d]);
            }
        }
        score = simd_sum(score);

        const float new_max = metal::max(max_score, score);
        const float factor = metal::fast::exp(max_score - new_max);
        const float exp_score = metal::fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;

        for (uint j = 0u; j < qk_per_thread; ++j) {
            const uint d = d_base + j;
            if (d < D) {
                o[j] = o[j] * factor + exp_score * float(v_row[d]);
            }
        }
    }

    if (lane == 0u) {
        partial_m[slot] = max_score;
        partial_l[slot] = sum_exp_score;
    }
    for (uint j = 0u; j < qk_per_thread; ++j) {
        const uint d = d_base + j;
        if (d < D) {
            po_ptr[d] = bfloat16_t(o[j]);
        }
    }
}

// Exact MathOrder.mlx 2-Pass SDPA Pass 2 (`qs_dense_sdpa_mlx_2pass_2_bf16`):
// Matches Stock MLX `sdpa_vector_2pass_2` (`sdpa_vector.h:614-687`) line-for-line:
// - TG = (1024, 1, 1) (BN = 32 simdgroups, BD = 32 lanes), Grid = (SQ, HQ, B).
// - metal::fast::exp, bf16 partial_o cast to float, outputs[32 * 32] transpose, direct o[i] / sum_exp_score.
kernel void qs_dense_sdpa_mlx_2pass_2_bf16(
    const device bfloat16_t* partial_o [[buffer(0)]],
    const device float* partial_m      [[buffer(1)]],
    const device float* partial_l      [[buffer(2)]],
    device bfloat16_t* O               [[buffer(3)]],
    constant QsSdpaParams& p           [[buffer(4)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint sgi                           [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]) {
    const uint sq = tgid.x;
    const uint hq = tgid.y;
    const uint b = tgid.z;
    if (sq >= p.SQ || hq >= p.HQ || b >= p.B) return;

    constexpr uint BN = 32u;
    constexpr uint BD = 32u;

    const uint D = p.D;
    const uint blocks = p.n_splits;
    const uint elem_per_thread = (D + 31u) >> 5;
    const uint d_base = lane * elem_per_thread;

    const uint bh = b * p.HQ + hq;
    const size_t q_off = size_t(bh) * size_t(p.SQ) + size_t(sq);
    const size_t base_slot = q_off * size_t(blocks);

    const device bfloat16_t* partials = partial_o + base_slot * size_t(D);
    const device float* maxs = partial_m + base_slot;
    const device float* sums = partial_l + base_slot;
    device bfloat16_t* o_ptr = O + q_off * size_t(D);

    threadgroup float outputs[BN * BD];

    float max_score = -metal::numeric_limits<float>::max();
    for (uint bi = lane; bi < blocks; bi += BN) {
        max_score = metal::max(max_score, maxs[bi]);
    }
    max_score = simd_max(max_score);

    float sum_exp_score = 0.0f;
    for (uint bi = lane; bi < blocks; bi += BN) {
        const float factor = metal::fast::exp(maxs[bi] - max_score);
        sum_exp_score += factor * sums[bi];
    }
    sum_exp_score = simd_sum(sum_exp_score);

    float o[8];
    for (uint i = 0u; i < elem_per_thread; ++i) {
        o[i] = 0.0f;
    }
    for (uint bi = sgi; bi < blocks; bi += BN) {
        const float factor = metal::fast::exp(maxs[bi] - max_score);
        const device bfloat16_t* p_row = partials + size_t(bi) * size_t(D);
        for (uint i = 0u; i < elem_per_thread; ++i) {
            const uint d = d_base + i;
            if (d < D) {
                o[i] += factor * float(p_row[d]);
            }
        }
    }

    for (uint i = 0u; i < elem_per_thread; ++i) {
        outputs[lane * BD + sgi] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[sgi * BD + lane]);
        o[i] = (sum_exp_score == 0.0f) ? o[i] : (o[i] / sum_exp_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        const uint out_d_base = sgi * elem_per_thread;
        for (uint i = 0u; i < elem_per_thread; ++i) {
            const uint d = out_d_base + i;
            if (d < D) {
                o_ptr[d] = bfloat16_t(o[i]);
            }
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

// ---------------------------------------------------------------------------
// 9. Portable Tiled BF16 NN GEMM (`qs_bf16_gemm_nn_tiled`)
//    Works on all Apple7 (M1) through Apple10 (M5) GPUs via `simdgroup_float8x8`.
//    Tile: BM = 32, BN = 32, BK = 32, 4 simdgroups (128 threads/TG), 9 KiB TG mem.
//    Grid: (ceil(M / 32), ceil(N / 32), 1), TG: (128, 1, 1). 100% deterministic.
// ---------------------------------------------------------------------------
kernel void qs_bf16_gemm_nn_tiled(
    const device bfloat16_t* x [[buffer(0)]], // [M, K]
    const device bfloat16_t* w [[buffer(1)]], // [K, N]
    device bfloat16_t* y       [[buffer(2)]], // [M, N]
    constant QsGemmParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sgi                   [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgid.x * 32u;
    const uint n0 = tgid.y * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    // +4 padding eliminates 32-bank conflicts on Apple GPU threadgroup SRAM.
    threadgroup float smA[32][36];
    threadgroup float smB[32][36];

    const uint sgr = sgi >> 1; // 0..1 (16 rows per simdgroup)
    const uint sgc = sgi & 1u; // 0..1 (16 cols per simdgroup)

    simdgroup_float8x8 acc[2][2];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 2u; ++r) {
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 2u; ++c) {
            acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0; k0 < p.K; k0 += 32u) {
        // Cooperatively load 32x32 tiles of A and B (8 elements/thread = 1024 total).
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            const uint r = idx >> 5;
            const uint c = idx & 31u;
            const uint gm = m0 + r;
            const uint gk = k0 + c;
            smA[r][c] = (gm < p.M && gk < p.K)
                ? float(x[size_t(gm) * size_t(p.K) + size_t(gk)])
                : 0.0f;

            const uint bk = k0 + r;
            const uint gn = n0 + c;
            smB[r][c] = (bk < p.K && gn < p.N)
                ? float(w[size_t(bk) * size_t(p.N) + size_t(gn)])
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_float8x8 aM[2];
            simdgroup_float8x8 bM[2];
            simdgroup_load(aM[0], &smA[sgr * 16u + 0u][kk], 36);
            simdgroup_load(aM[1], &smA[sgr * 16u + 8u][kk], 36);
            simdgroup_load(bM[0], &smB[kk][sgc * 16u + 0u], 36);
            simdgroup_load(bM[1], &smB[kk][sgc * 16u + 8u], 36);
            simdgroup_multiply_accumulate(acc[0][0], aM[0], bM[0], acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], aM[0], bM[1], acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], aM[1], bM[0], acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], aM[1], bM[1], acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse smA as scratch for bounds-safe coalesced bf16 output write.
    simdgroup_store(acc[0][0], &smA[sgr * 16u + 0u][sgc * 16u + 0u], 36);
    simdgroup_store(acc[0][1], &smA[sgr * 16u + 0u][sgc * 16u + 8u], 36);
    simdgroup_store(acc[1][0], &smA[sgr * 16u + 8u][sgc * 16u + 0u], 36);
    simdgroup_store(acc[1][1], &smA[sgr * 16u + 8u][sgc * 16u + 8u], 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        const uint r = idx >> 5;
        const uint c = idx & 31u;
        const uint gm = m0 + r;
        const uint gn = n0 + c;
        if (gm < p.M && gn < p.N) {
            y[size_t(gm) * size_t(p.N) + size_t(gn)] = bfloat16_t(smA[r][c]);
        }
    }
}

// ---------------------------------------------------------------------------
// 10. Standalone RoPE (`qs_rope_bf16`, `qs_rope_f32`, `qs_rope_dynamic_*`)
//     Supports [B, H, S, D] (strided input with stride_d == 1, contiguous output),
//     traditional (interleaved 2i, 2i+1) & NeoX (split halves i, i + dims/2),
//     arbitrary even dims <= D with vectorized pass-through for d >= dims,
//     pos = float(offset + seq_idx) * scale, deterministic f32 trig.
//     Grid: (ceil(D / 4), S, B * H) — 2 pairs (4 elems) per thread, coalesced!
// ---------------------------------------------------------------------------
struct QsRopeParams {
    uint B;
    uint H;
    uint S;
    uint D;
    uint dims;            // rotated dims (even, <= D)
    uint traditional;     // 0 = NeoX (i, i+half), 1 = interleaved (2i, 2i+1)
    int static_offset;    // used by static qs_rope_*
    uint offset_stride_b; // 0 = scalar offsets[0], 1 = per-batch offsets[b]
    float scale;          // pos = float(off + s) * scale
    float inv_freq_scale; // -2.0 * log2(base) / float(dims)
    float log2_base;      // f32 log2(base) for exact MLX rope order
    uint _pad1;
    ulong x_sb;
    ulong x_sh;
    ulong x_ss;
};

inline void qs_rope_exec_bf16(
    const device bfloat16_t* src,
    device bfloat16_t* dst,
    constant QsRopeParams& p,
    float pos,
    uint q) {
    const uint d0 = q * 4u;
    if (d0 >= p.D) return;

    // Fast 64-bit coalesced pass-through when all 4 elements are >= dims.
    if (d0 >= p.dims) {
        if (d0 + 4u <= p.D &&
            ((reinterpret_cast<ulong>(src + d0) & 7ul) == 0ul) &&
            ((reinterpret_cast<ulong>(dst + d0) & 7ul) == 0ul)) {
            *(device uint2*)(dst + d0) = *(const device uint2*)(src + d0);
        } else {
            for (uint k = 0; k < 4u && d0 + k < p.D; ++k) {
                dst[d0 + k] = src[d0 + k];
            }
        }
        return;
    }

    const uint half_d = p.dims >> 1;
    const uint i0 = q * 2u;
    const uint i1 = i0 + 1u;

    if (p.traditional != 0u) {
        if (i1 < half_d) {
            const float th0 = pos * metal::exp2(float(i0) * p.inv_freq_scale);
            const float th1 = pos * metal::exp2(float(i1) * p.inv_freq_scale);
            const float c0 = metal::cos(th0), s0 = metal::sin(th0);
            const float c1 = metal::cos(th1), s1 = metal::sin(th1);
            float4 v;
            const bool al8 = ((reinterpret_cast<ulong>(src + d0) & 7ul) == 0ul);
            if (al8) {
                v = float4(*(const device bfloat4*)(src + d0));
            } else {
                v = float4(float(src[d0 + 0u]), float(src[d0 + 1u]), float(src[d0 + 2u]), float(src[d0 + 3u]));
            }
            const float4 out_v = float4(
                v.x * c0 - v.y * s0,
                v.x * s0 + v.y * c0,
                v.z * c1 - v.w * s1,
                v.z * s1 + v.w * c1);
            if ((reinterpret_cast<ulong>(dst + d0) & 7ul) == 0ul) {
                *(device bfloat4*)(dst + d0) = bfloat4(out_v);
            } else {
                dst[d0 + 0u] = bfloat16_t(out_v.x);
                dst[d0 + 1u] = bfloat16_t(out_v.y);
                dst[d0 + 2u] = bfloat16_t(out_v.z);
                dst[d0 + 3u] = bfloat16_t(out_v.w);
            }
        } else {
            // Pair i0 is rotated (2*i0, 2*i0+1); pair i1 is pass-through (d0+2, d0+3).
            const float th0 = pos * metal::exp2(float(i0) * p.inv_freq_scale);
            const float c0 = metal::cos(th0), s0 = metal::sin(th0);
            const float x0 = float(src[d0 + 0u]);
            const float x1 = float(src[d0 + 1u]);
            dst[d0 + 0u] = bfloat16_t(x0 * c0 - x1 * s0);
            dst[d0 + 1u] = bfloat16_t(x0 * s0 + x1 * c0);
            if (d0 + 2u < p.D) dst[d0 + 2u] = src[d0 + 2u];
            if (d0 + 3u < p.D) dst[d0 + 3u] = src[d0 + 3u];
        }
    } else {
        // NeoX split halves: (i, i + half_d)
        if (i1 < half_d) {
            const float th0 = pos * metal::exp2(float(i0) * p.inv_freq_scale);
            const float th1 = pos * metal::exp2(float(i1) * p.inv_freq_scale);
            const float c0 = metal::cos(th0), s0 = metal::sin(th0);
            const float c1 = metal::cos(th1), s1 = metal::sin(th1);
            const float x0a = float(src[i0]);
            const float x0b = float(src[i0 + half_d]);
            const float x1a = float(src[i1]);
            const float x1b = float(src[i1 + half_d]);
            dst[i0]          = bfloat16_t(x0a * c0 - x0b * s0);
            dst[i0 + half_d] = bfloat16_t(x0a * s0 + x0b * c0);
            dst[i1]          = bfloat16_t(x1a * c1 - x1b * s1);
            dst[i1 + half_d] = bfloat16_t(x1a * s1 + x1b * c1);
        } else {
            // Odd half_d: i0 is last rotated pair (i0, i0 + half_d); i1 covers pass-through (dims, dims + 1).
            const float th0 = pos * metal::exp2(float(i0) * p.inv_freq_scale);
            const float c0 = metal::cos(th0), s0 = metal::sin(th0);
            const float x0a = float(src[i0]);
            const float x0b = float(src[i0 + half_d]);
            dst[i0]          = bfloat16_t(x0a * c0 - x0b * s0);
            dst[i0 + half_d] = bfloat16_t(x0a * s0 + x0b * c0);
            const uint pt = p.dims;
            if (pt < p.D) dst[pt] = src[pt];
            if (pt + 1u < p.D) dst[pt + 1u] = src[pt + 1u];
        }
    }
}

inline void qs_rope_exec_f32(
    const device float* src,
    device float* dst,
    constant QsRopeParams& p,
    float pos,
    uint q) {
    const uint d0 = q * 4u;
    if (d0 >= p.D) return;

    if (d0 >= p.dims) {
        if (d0 + 4u <= p.D &&
            ((reinterpret_cast<ulong>(src + d0) & 15ul) == 0ul) &&
            ((reinterpret_cast<ulong>(dst + d0) & 15ul) == 0ul)) {
            *(device float4*)(dst + d0) = *(const device float4*)(src + d0);
        } else {
            for (uint k = 0; k < 4u && d0 + k < p.D; ++k) {
                dst[d0 + k] = src[d0 + k];
            }
        }
        return;
    }

    const uint half_d = p.dims >> 1;
    const uint i0 = q * 2u;
    const uint i1 = i0 + 1u;

    if (p.traditional != 0u) {
        if (i1 < half_d) {
            const float th0 = pos * metal::exp2(float(i0) * p.inv_freq_scale);
            const float th1 = pos * metal::exp2(float(i1) * p.inv_freq_scale);
            const float c0 = metal::cos(th0), s0 = metal::sin(th0);
            const float c1 = metal::cos(th1), s1 = metal::sin(th1);
            const float x0 = src[d0 + 0u], y0 = src[d0 + 1u];
            const float x1 = src[d0 + 2u], y1 = src[d0 + 3u];
            dst[d0 + 0u] = x0 * c0 - y0 * s0;
            dst[d0 + 1u] = x0 * s0 + y0 * c0;
            dst[d0 + 2u] = x1 * c1 - y1 * s1;
            dst[d0 + 3u] = x1 * s1 + y1 * c1;
        } else {
            const float th0 = pos * metal::exp2(float(i0) * p.inv_freq_scale);
            const float c0 = metal::cos(th0), s0 = metal::sin(th0);
            const float x0 = src[d0 + 0u], y0 = src[d0 + 1u];
            dst[d0 + 0u] = x0 * c0 - y0 * s0;
            dst[d0 + 1u] = x0 * s0 + y0 * c0;
            if (d0 + 2u < p.D) dst[d0 + 2u] = src[d0 + 2u];
            if (d0 + 3u < p.D) dst[d0 + 3u] = src[d0 + 3u];
        }
    } else {
        if (i1 < half_d) {
            const float th0 = pos * metal::exp2(float(i0) * p.inv_freq_scale);
            const float th1 = pos * metal::exp2(float(i1) * p.inv_freq_scale);
            const float c0 = metal::cos(th0), s0 = metal::sin(th0);
            const float c1 = metal::cos(th1), s1 = metal::sin(th1);
            const float x0a = src[i0], x0b = src[i0 + half_d];
            const float x1a = src[i1], x1b = src[i1 + half_d];
            dst[i0]          = x0a * c0 - x0b * s0;
            dst[i0 + half_d] = x0a * s0 + x0b * c0;
            dst[i1]          = x1a * c1 - x1b * s1;
            dst[i1 + half_d] = x1a * s1 + x1b * c1;
        } else {
            const float th0 = pos * metal::exp2(float(i0) * p.inv_freq_scale);
            const float c0 = metal::cos(th0), s0 = metal::sin(th0);
            const float x0a = src[i0], x0b = src[i0 + half_d];
            dst[i0]          = x0a * c0 - x0b * s0;
            dst[i0 + half_d] = x0a * s0 + x0b * c0;
            const uint pt = p.dims;
            if (pt < p.D) dst[pt] = src[pt];
            if (pt + 1u < p.D) dst[pt + 1u] = src[pt + 1u];
        }
    }
}

kernel void qs_rope_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    device bfloat16_t* out     [[buffer(1)]],
    constant QsRopeParams& p   [[buffer(2)]],
    uint3 gid                  [[thread_position_in_grid]]) {
    const uint q = gid.x;
    const uint s = gid.y;
    const uint bh = gid.z;
    const uint total_bh = p.B * p.H;
    if (s >= p.S || bh >= total_bh || q * 4u >= p.D) return;
    const uint b = bh / p.H;
    const uint h = bh - b * p.H;
    const device bfloat16_t* src = x + (size_t(b) * size_t(p.x_sb) + size_t(h) * size_t(p.x_sh) + size_t(s) * size_t(p.x_ss));
    device bfloat16_t* dst = out + ((size_t(bh) * size_t(p.S) + size_t(s)) * size_t(p.D));
    const float pos = float(p.static_offset + int(s)) * p.scale;
    qs_rope_exec_bf16(src, dst, p, pos, q);
}

kernel void qs_rope_f32(
    const device float* x    [[buffer(0)]],
    device float* out        [[buffer(1)]],
    constant QsRopeParams& p [[buffer(2)]],
    uint3 gid                [[thread_position_in_grid]]) {
    const uint q = gid.x;
    const uint s = gid.y;
    const uint bh = gid.z;
    const uint total_bh = p.B * p.H;
    if (s >= p.S || bh >= total_bh || q * 4u >= p.D) return;
    const uint b = bh / p.H;
    const uint h = bh - b * p.H;
    const device float* src = x + (size_t(b) * size_t(p.x_sb) + size_t(h) * size_t(p.x_sh) + size_t(s) * size_t(p.x_ss));
    device float* dst = out + ((size_t(bh) * size_t(p.S) + size_t(s)) * size_t(p.D));
    const float pos = float(p.static_offset + int(s)) * p.scale;
    qs_rope_exec_f32(src, dst, p, pos, q);
}

kernel void qs_rope_dynamic_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device int* offsets  [[buffer(1)]],
    device bfloat16_t* out     [[buffer(2)]],
    constant QsRopeParams& p   [[buffer(3)]],
    uint3 gid                  [[thread_position_in_grid]]) {
    const uint q = gid.x;
    const uint s = gid.y;
    const uint bh = gid.z;
    const uint total_bh = p.B * p.H;
    if (s >= p.S || bh >= total_bh || q * 4u >= p.D) return;
    const uint b = bh / p.H;
    const uint h = bh - b * p.H;
    const device bfloat16_t* src = x + (size_t(b) * size_t(p.x_sb) + size_t(h) * size_t(p.x_sh) + size_t(s) * size_t(p.x_ss));
    device bfloat16_t* dst = out + ((size_t(bh) * size_t(p.S) + size_t(s)) * size_t(p.D));
    const int off = offsets[b * p.offset_stride_b];
    const float pos = float(off + int(s)) * p.scale;
    qs_rope_exec_bf16(src, dst, p, pos, q);
}

kernel void qs_rope_dynamic_f32(
    const device float* x     [[buffer(0)]],
    const device int* offsets [[buffer(1)]],
    device float* out         [[buffer(2)]],
    constant QsRopeParams& p  [[buffer(3)]],
    uint3 gid                 [[thread_position_in_grid]]) {
    const uint q = gid.x;
    const uint s = gid.y;
    const uint bh = gid.z;
    const uint total_bh = p.B * p.H;
    if (s >= p.S || bh >= total_bh || q * 4u >= p.D) return;
    const uint b = bh / p.H;
    const uint h = bh - b * p.H;
    const device float* src = x + (size_t(b) * size_t(p.x_sb) + size_t(h) * size_t(p.x_sh) + size_t(s) * size_t(p.x_ss));
    device float* dst = out + ((size_t(bh) * size_t(p.S) + size_t(s)) * size_t(p.D));
    const int off = offsets[b * p.offset_stride_b];
    const float pos = float(off + int(s)) * p.scale;
    qs_rope_exec_f32(src, dst, p, pos, q);
}

// Exact MathOrder.mlx RoPE (`qs_rope_mlx_bf16`, `qs_rope_dynamic_mlx_bf16`):
// Matches Stock MLX `rope.metal:20-180` (`d = float(i) / float(half_d)`,
// `inv_freq = metal::exp2(-d * log2_base)`, `metal::fast::cos(theta)` / `metal::fast::sin(theta)`).
inline void qs_rope_exec_mlx_bf16(
    const device bfloat16_t* src,
    device bfloat16_t* dst,
    constant QsRopeParams& p,
    float pos,
    uint q) {
    const uint d0 = q * 4u;
    if (d0 >= p.D) return;

    if (d0 >= p.dims) {
        if (d0 + 4u <= p.D &&
            ((reinterpret_cast<ulong>(src + d0) & 7ul) == 0ul) &&
            ((reinterpret_cast<ulong>(dst + d0) & 7ul) == 0ul)) {
            *(device uint2*)(dst + d0) = *(const device uint2*)(src + d0);
        } else {
            for (uint k = 0; k < 4u && d0 + k < p.D; ++k) {
                dst[d0 + k] = src[d0 + k];
            }
        }
        return;
    }

    const uint half_d = p.dims >> 1;
    const float inv_half_denom = float(half_d);
    const uint i0 = q * 2u;
    const uint i1 = i0 + 1u;

    const float d_f0 = float(i0) / inv_half_denom;
    const float inv_freq0 = metal::exp2(-d_f0 * p.log2_base);
    const float th0 = pos * inv_freq0;
    const float c0 = metal::fast::cos(th0);
    const float s0 = metal::fast::sin(th0);

    if (p.traditional != 0u) {
        if (i1 < half_d) {
            const float d_f1 = float(i1) / inv_half_denom;
            const float inv_freq1 = metal::exp2(-d_f1 * p.log2_base);
            const float th1 = pos * inv_freq1;
            const float c1 = metal::fast::cos(th1);
            const float s1 = metal::fast::sin(th1);
            const float x0a = float(src[d0 + 0u]);
            const float x0b = float(src[d0 + 1u]);
            const float x1a = float(src[d0 + 2u]);
            const float x1b = float(src[d0 + 3u]);
            dst[d0 + 0u] = bfloat16_t(x0a * c0 - x0b * s0);
            dst[d0 + 1u] = bfloat16_t(x0a * s0 + x0b * c0);
            dst[d0 + 2u] = bfloat16_t(x1a * c1 - x1b * s1);
            dst[d0 + 3u] = bfloat16_t(x1a * s1 + x1b * c1);
        } else {
            const float x0a = float(src[d0 + 0u]);
            const float x0b = float(src[d0 + 1u]);
            dst[d0 + 0u] = bfloat16_t(x0a * c0 - x0b * s0);
            dst[d0 + 1u] = bfloat16_t(x0a * s0 + x0b * c0);
            if (d0 + 2u < p.D) dst[d0 + 2u] = src[d0 + 2u];
            if (d0 + 3u < p.D) dst[d0 + 3u] = src[d0 + 3u];
        }
    } else {
        if (i1 < half_d) {
            const float d_f1 = float(i1) / inv_half_denom;
            const float inv_freq1 = metal::exp2(-d_f1 * p.log2_base);
            const float th1 = pos * inv_freq1;
            const float c1 = metal::fast::cos(th1);
            const float s1 = metal::fast::sin(th1);
            const float x0a = float(src[i0]);
            const float x0b = float(src[i0 + half_d]);
            const float x1a = float(src[i1]);
            const float x1b = float(src[i1 + half_d]);
            dst[i0]          = bfloat16_t(x0a * c0 - x0b * s0);
            dst[i0 + half_d] = bfloat16_t(x0a * s0 + x0b * c0);
            dst[i1]          = bfloat16_t(x1a * c1 - x1b * s1);
            dst[i1 + half_d] = bfloat16_t(x1a * s1 + x1b * c1);
        } else {
            const float x0a = float(src[i0]);
            const float x0b = float(src[i0 + half_d]);
            dst[i0]          = bfloat16_t(x0a * c0 - x0b * s0);
            dst[i0 + half_d] = bfloat16_t(x0a * s0 + x0b * c0);
            const uint pt = p.dims;
            if (pt < p.D) dst[pt] = src[pt];
            if (pt + 1u < p.D) dst[pt + 1u] = src[pt + 1u];
        }
    }
}

kernel void qs_rope_mlx_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    device bfloat16_t* out     [[buffer(1)]],
    constant QsRopeParams& p   [[buffer(2)]],
    uint3 gid                  [[thread_position_in_grid]]) {
    const uint q = gid.x;
    const uint s = gid.y;
    const uint bh = gid.z;
    const uint total_bh = p.B * p.H;
    if (s >= p.S || bh >= total_bh || q * 4u >= p.D) return;
    const uint b = bh / p.H;
    const uint h = bh - b * p.H;
    const device bfloat16_t* src = x + (size_t(b) * size_t(p.x_sb) + size_t(h) * size_t(p.x_sh) + size_t(s) * size_t(p.x_ss));
    device bfloat16_t* dst = out + ((size_t(bh) * size_t(p.S) + size_t(s)) * size_t(p.D));
    const float pos = p.scale * float(int(s) + p.static_offset);
    qs_rope_exec_mlx_bf16(src, dst, p, pos, q);
}

kernel void qs_rope_dynamic_mlx_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device int* offsets  [[buffer(1)]],
    device bfloat16_t* out     [[buffer(2)]],
    constant QsRopeParams& p   [[buffer(3)]],
    uint3 gid                  [[thread_position_in_grid]]) {
    const uint q = gid.x;
    const uint s = gid.y;
    const uint bh = gid.z;
    const uint total_bh = p.B * p.H;
    if (s >= p.S || bh >= total_bh || q * 4u >= p.D) return;
    const uint b = bh / p.H;
    const uint h = bh - b * p.H;
    const device bfloat16_t* src = x + (size_t(b) * size_t(p.x_sb) + size_t(h) * size_t(p.x_sh) + size_t(s) * size_t(p.x_ss));
    device bfloat16_t* dst = out + ((size_t(bh) * size_t(p.S) + size_t(s)) * size_t(p.D));
    const int off = offsets[b * p.offset_stride_b];
    const float pos = p.scale * float(int(s) + off);
    qs_rope_exec_mlx_bf16(src, dst, p, pos, q);
}

// ---------------------------------------------------------------------------
// 11. Deterministic Axis Reductions & Softmax (`qs_reduce_axis_*`, `qs_softmax_axis_*`)
//     Fast small-reduce path (reduce_len <= 32, e.g. QSA pooling reduce_len == 4):
//       1 thread per (outer, inner), deterministic serial loop in f32/i32.
//     General tree-reduce path (reduce_len > 32, e.g. vocab 248,320 or seq S):
//       1 TG (256 threads = 8 simdgroups) per (outer, inner), simd_sum/simd_max + 8-slot TG reduce.
//     Zero float atomics, 100% deterministic.
// ---------------------------------------------------------------------------
struct QsReduceParams {
    uint outer;
    uint reduce_len;
    uint inner;
    uint op; // 0=sum, 1=mean, 2=max, 3=min, 4=logsumexp
};

template <typename InT, typename OutT>
inline void qs_reduce_small_float_impl(
    const device InT* src,
    device OutT* dst,
    constant QsReduceParams& p,
    uint2 gid) {
    const uint i = gid.x;
    const uint o = gid.y;
    if (i >= p.inner || o >= p.outer) return;

    const size_t base = size_t(o) * size_t(p.reduce_len) * size_t(p.inner) + size_t(i);
    const size_t step = size_t(p.inner);
    const uint R = p.reduce_len;

    float res = 0.0f;
    if (p.op <= 1u) {
        // Fast unrolled QSA pooling path for reduce_len == 4.
        if (R == 4u) {
            const float v0 = float(src[base + 0ul * step]);
            const float v1 = float(src[base + 1ul * step]);
            const float v2 = float(src[base + 2ul * step]);
            const float v3 = float(src[base + 3ul * step]);
            res = ((v0 + v1) + v2) + v3;
        } else {
            float acc = 0.0f;
            for (uint r = 0; r < R; ++r) {
                acc += float(src[base + size_t(r) * step]);
            }
            res = acc;
        }
        if (p.op == 1u) res /= float(R);
    } else if (p.op == 2u) {
        float acc = -INFINITY;
        for (uint r = 0; r < R; ++r) {
            acc = metal::max(acc, float(src[base + size_t(r) * step]));
        }
        res = acc;
    } else if (p.op == 3u) {
        float acc = INFINITY;
        for (uint r = 0; r < R; ++r) {
            acc = metal::min(acc, float(src[base + size_t(r) * step]));
        }
        res = acc;
    } else {
        // op == 4: logsumexp
        float m = -INFINITY;
        for (uint r = 0; r < R; ++r) {
            m = metal::max(m, float(src[base + size_t(r) * step]));
        }
        if (!metal::isfinite(m)) {
            res = m;
        } else {
            float s = 0.0f;
            for (uint r = 0; r < R; ++r) {
                s += metal::exp(float(src[base + size_t(r) * step]) - m);
            }
            res = m + metal::log(s);
        }
    }
    dst[size_t(o) * size_t(p.inner) + size_t(i)] = OutT(res);
}

template <typename InT, typename OutT>
inline void qs_reduce_tree_float_impl(
    const device InT* src,
    device OutT* dst,
    constant QsReduceParams& p,
    uint2 tgid,
    uint tid,
    uint lane,
    uint sgi,
    threadgroup float* sg_buf) {
    const uint i = tgid.x;
    const uint o = tgid.y;
    if (i >= p.inner || o >= p.outer) return;

    const size_t base = size_t(o) * size_t(p.reduce_len) * size_t(p.inner) + size_t(i);
    const size_t step = size_t(p.inner);
    const uint R = p.reduce_len;

    if (p.op <= 1u) {
        float acc = 0.0f;
        for (uint r = tid; r < R; r += 256u) {
            acc += float(src[base + size_t(r) * step]);
        }
        const float sg = simd_sum(acc);
        if (lane == 0u) sg_buf[sgi] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint s = 0; s < 8u; ++s) tot += sg_buf[s];
            if (p.op == 1u) tot /= float(R);
            dst[size_t(o) * size_t(p.inner) + size_t(i)] = OutT(tot);
        }
    } else if (p.op == 2u) {
        float acc = -INFINITY;
        for (uint r = tid; r < R; r += 256u) {
            acc = metal::max(acc, float(src[base + size_t(r) * step]));
        }
        const float sg = simd_max(acc);
        if (lane == 0u) sg_buf[sgi] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = sg_buf[0];
            for (uint s = 1u; s < 8u; ++s) tot = metal::max(tot, sg_buf[s]);
            dst[size_t(o) * size_t(p.inner) + size_t(i)] = OutT(tot);
        }
    } else if (p.op == 3u) {
        float acc = INFINITY;
        for (uint r = tid; r < R; r += 256u) {
            acc = metal::min(acc, float(src[base + size_t(r) * step]));
        }
        const float sg = simd_min(acc);
        if (lane == 0u) sg_buf[sgi] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = sg_buf[0];
            for (uint s = 1u; s < 8u; ++s) tot = metal::min(tot, sg_buf[s]);
            dst[size_t(o) * size_t(p.inner) + size_t(i)] = OutT(tot);
        }
    } else {
        // op == 4: logsumexp (2-pass numerically stable deterministic reduction)
        float acc_m = -INFINITY;
        for (uint r = tid; r < R; r += 256u) {
            acc_m = metal::max(acc_m, float(src[base + size_t(r) * step]));
        }
        const float sg_m = simd_max(acc_m);
        if (lane == 0u) sg_buf[sgi] = sg_m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float m = sg_buf[0];
            for (uint s = 1u; s < 8u; ++s) m = metal::max(m, sg_buf[s]);
            sg_buf[0] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float m_tot = sg_buf[0];
        if (!metal::isfinite(m_tot)) {
            if (tid == 0u) dst[size_t(o) * size_t(p.inner) + size_t(i)] = OutT(m_tot);
            return;
        }
        float acc_s = 0.0f;
        for (uint r = tid; r < R; r += 256u) {
            acc_s += metal::exp(float(src[base + size_t(r) * step]) - m_tot);
        }
        const float sg_s = simd_sum(acc_s);
        if (lane == 0u) sg_buf[sgi] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint s = 0; s < 8u; ++s) tot += sg_buf[s];
            dst[size_t(o) * size_t(p.inner) + size_t(i)] = OutT(m_tot + metal::log(tot));
        }
    }
}

kernel void qs_reduce_axis_small_bf16(
    const device bfloat16_t* src [[buffer(0)]],
    device bfloat16_t* dst       [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint2 gid                    [[thread_position_in_grid]]) {
    qs_reduce_small_float_impl(src, dst, p, gid);
}

kernel void qs_reduce_axis_small_bf16_to_f32(
    const device bfloat16_t* src [[buffer(0)]],
    device float* dst            [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint2 gid                    [[thread_position_in_grid]]) {
    qs_reduce_small_float_impl(src, dst, p, gid);
}

kernel void qs_reduce_axis_small_f32(
    const device float* src    [[buffer(0)]],
    device float* dst          [[buffer(1)]],
    constant QsReduceParams& p [[buffer(2)]],
    uint2 gid                  [[thread_position_in_grid]]) {
    qs_reduce_small_float_impl(src, dst, p, gid);
}

kernel void qs_reduce_axis_small_i32(
    const device int* src      [[buffer(0)]],
    device int* dst            [[buffer(1)]],
    constant QsReduceParams& p [[buffer(2)]],
    uint2 gid                  [[thread_position_in_grid]]) {
    const uint i = gid.x;
    const uint o = gid.y;
    if (i >= p.inner || o >= p.outer) return;

    const size_t base = size_t(o) * size_t(p.reduce_len) * size_t(p.inner) + size_t(i);
    const size_t step = size_t(p.inner);
    const uint R = p.reduce_len;

    int res = 0;
    if (p.op <= 1u) {
        int64_t acc = 0;
        for (uint r = 0; r < R; ++r) acc += int64_t(src[base + size_t(r) * step]);
        res = (p.op == 1u) ? int(acc / int64_t(R)) : int(acc);
    } else if (p.op == 2u) {
        int acc = metal::numeric_limits<int>::min();
        for (uint r = 0; r < R; ++r) acc = metal::max(acc, src[base + size_t(r) * step]);
        res = acc;
    } else {
        int acc = metal::numeric_limits<int>::max();
        for (uint r = 0; r < R; ++r) acc = metal::min(acc, src[base + size_t(r) * step]);
        res = acc;
    }
    dst[size_t(o) * size_t(p.inner) + size_t(i)] = res;
}

kernel void qs_reduce_axis_bf16(
    const device bfloat16_t* src [[buffer(0)]],
    device bfloat16_t* dst       [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sg_buf[8];
    qs_reduce_tree_float_impl(src, dst, p, tgid, tid, lane, sgi, sg_buf);
}

// Exact MathOrder.mlx BF16 Sum/Mean small/col reduction (`col_reduce_small` / `thread_reduce`):
// Accumulates strictly in `bfloat16_t` (`op(x, acc)`) and multiplies by `bfloat16_t(1.0f / R)` for Mean.
kernel void qs_reduce_axis_mlx_small_bf16(
    const device bfloat16_t* src [[buffer(0)]],
    device bfloat16_t* dst       [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint2 gid                    [[thread_position_in_grid]]) {
    const uint i = gid.x;
    const uint o = gid.y;
    if (i >= p.inner || o >= p.outer) return;

    const size_t base = size_t(o) * size_t(p.reduce_len) * size_t(p.inner) + size_t(i);
    const size_t step = size_t(p.inner);
    const uint R = p.reduce_len;

    bfloat16_t acc = bfloat16_t(0.0f);
    for (uint r = 0u; r < R; ++r) {
        acc = bfloat16_t(float(src[base + size_t(r) * step]) + float(acc));
    }
    if (p.op == 1u) {
        const bfloat16_t inv = bfloat16_t(1.0f / float(R));
        acc = bfloat16_t(float(acc) * float(inv));
    }
    dst[size_t(o) * size_t(p.inner) + size_t(i)] = acc;
}

// Exact MathOrder.mlx BF16 Sum/Mean contiguous row reduction (`reduce_row.h:19-59,129-162`):
// N_READS = 4, lsize_x = min(1024, max(32, ceil(R/4) rounded up to 32)), bfloat16_t accumulation + simd_sum(bfloat16_t).
kernel void qs_reduce_axis_mlx_row_bf16(
    const device bfloat16_t* src [[buffer(0)]],
    device bfloat16_t* dst       [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint2 lsize                  [[threads_per_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg            [[simdgroups_per_threadgroup]]) {
    const uint o = tgid.y;
    if (o >= p.outer) return;

    const uint R = p.reduce_len;
    const device bfloat16_t* row = src + size_t(o) * size_t(R);
    constexpr uint N_READS = 4u;
    const uint stride = lsize.x * N_READS;
    const uint blocks = R / stride;
    const uint extra = R - blocks * stride;

    const device bfloat16_t* ptr = row + tid * N_READS;
    bfloat16_t total = bfloat16_t(0.0f);
    for (uint b = 0u; b < blocks; ++b) {
        for (uint j = 0u; j < N_READS; ++j) {
            total = bfloat16_t(float(ptr[j]) + float(total));
        }
        ptr += stride;
    }
    const uint idx = tid * N_READS;
    if (idx + N_READS <= extra) {
        for (uint j = 0u; j < N_READS; ++j) {
            total = bfloat16_t(float(ptr[j]) + float(total));
        }
    } else {
        for (uint j = 0u; idx + j < extra; ++j) {
            total = bfloat16_t(float(ptr[j]) + float(total));
        }
    }

    // Exact match to Stock MLX `bf16_math.h:362-378` (`instantiate_metal_simd_reduction_funcs(bfloat16_t, bfloat16_t, float)`),
    // where `metal::simd_sum(bfloat16_t)` is defined as `static_cast<bfloat16_t>(__metal_simd_sum(static_cast<float>(data)))`.
    total = bfloat16_t(simd_sum(float(total)));
    threadgroup bfloat16_t shared_vals[32];
    if (simds_per_tg > 1u) {
        if (lane == 0u) shared_vals[sgi] = total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bfloat16_t v = (tid < simds_per_tg) ? shared_vals[tid] : bfloat16_t(0.0f);
        total = bfloat16_t(simd_sum(float(v)));
    }
    if (tid == 0u) {
        if (p.op == 1u) {
            const bfloat16_t inv = bfloat16_t(1.0f / float(R));
            total = bfloat16_t(float(total) * float(inv));
        }
        dst[o] = total;
    }
}

kernel void qs_reduce_axis_bf16_to_f32(
    const device bfloat16_t* src [[buffer(0)]],
    device float* dst            [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sg_buf[8];
    qs_reduce_tree_float_impl(src, dst, p, tgid, tid, lane, sgi, sg_buf);
}

kernel void qs_reduce_axis_f32(
    const device float* src    [[buffer(0)]],
    device float* dst          [[buffer(1)]],
    constant QsReduceParams& p [[buffer(2)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgi                   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sg_buf[8];
    qs_reduce_tree_float_impl(src, dst, p, tgid, tid, lane, sgi, sg_buf);
}

kernel void qs_reduce_axis_i32(
    const device int* src      [[buffer(0)]],
    device int* dst            [[buffer(1)]],
    constant QsReduceParams& p [[buffer(2)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgi                   [[simdgroup_index_in_threadgroup]]) {
    const uint i = tgid.x;
    const uint o = tgid.y;
    if (i >= p.inner || o >= p.outer) return;

    const size_t base = size_t(o) * size_t(p.reduce_len) * size_t(p.inner) + size_t(i);
    const size_t step = size_t(p.inner);
    const uint R = p.reduce_len;

    threadgroup int sg_buf[8];
    if (p.op <= 1u) {
        int acc = 0;
        for (uint r = tid; r < R; r += 256u) acc += src[base + size_t(r) * step];
        const int sg = simd_sum(acc);
        if (lane == 0u) sg_buf[sgi] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            int64_t tot = 0;
            for (uint s = 0; s < 8u; ++s) tot += int64_t(sg_buf[s]);
            dst[size_t(o) * size_t(p.inner) + size_t(i)] = (p.op == 1u) ? int(tot / int64_t(R)) : int(tot);
        }
    } else if (p.op == 2u) {
        int acc = metal::numeric_limits<int>::min();
        for (uint r = tid; r < R; r += 256u) acc = metal::max(acc, src[base + size_t(r) * step]);
        const int sg = simd_max(acc);
        if (lane == 0u) sg_buf[sgi] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            int tot = sg_buf[0];
            for (uint s = 1u; s < 8u; ++s) tot = metal::max(tot, sg_buf[s]);
            dst[size_t(o) * size_t(p.inner) + size_t(i)] = tot;
        }
    } else {
        int acc = metal::numeric_limits<int>::max();
        for (uint r = tid; r < R; r += 256u) acc = metal::min(acc, src[base + size_t(r) * step]);
        const int sg = simd_min(acc);
        if (lane == 0u) sg_buf[sgi] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            int tot = sg_buf[0];
            for (uint s = 1u; s < 8u; ++s) tot = metal::min(tot, sg_buf[s]);
            dst[size_t(o) * size_t(p.inner) + size_t(i)] = tot;
        }
    }
}

template <typename InT, typename OutT>
inline void qs_softmax_small_impl(
    const device InT* src,
    device OutT* dst,
    constant QsReduceParams& p,
    uint2 gid) {
    const uint i = gid.x;
    const uint o = gid.y;
    if (i >= p.inner || o >= p.outer) return;

    const size_t base = size_t(o) * size_t(p.reduce_len) * size_t(p.inner) + size_t(i);
    const size_t step = size_t(p.inner);
    const uint R = p.reduce_len;

    float m = -INFINITY;
    for (uint r = 0; r < R; ++r) {
        m = metal::max(m, float(src[base + size_t(r) * step]));
    }
    if (!metal::isfinite(m)) {
        for (uint r = 0; r < R; ++r) dst[base + size_t(r) * step] = OutT(0.0f);
        return;
    }
    float s = 0.0f;
    for (uint r = 0; r < R; ++r) {
        s += metal::exp(float(src[base + size_t(r) * step]) - m);
    }
    const float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
    for (uint r = 0; r < R; ++r) {
        const float w = metal::exp(float(src[base + size_t(r) * step]) - m) * inv_s;
        dst[base + size_t(r) * step] = OutT(w);
    }
}

template <typename InT, typename OutT>
inline void qs_softmax_tree_impl(
    const device InT* src,
    device OutT* dst,
    constant QsReduceParams& p,
    uint2 tgid,
    uint tid,
    uint lane,
    uint sgi,
    threadgroup float* sg_buf) {
    const uint i = tgid.x;
    const uint o = tgid.y;
    if (i >= p.inner || o >= p.outer) return;

    const size_t base = size_t(o) * size_t(p.reduce_len) * size_t(p.inner) + size_t(i);
    const size_t step = size_t(p.inner);
    const uint R = p.reduce_len;

    float acc_m = -INFINITY;
    for (uint r = tid; r < R; r += 256u) {
        acc_m = metal::max(acc_m, float(src[base + size_t(r) * step]));
    }
    const float sg_m = simd_max(acc_m);
    if (lane == 0u) sg_buf[sgi] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = sg_buf[0];
        for (uint s = 1u; s < 8u; ++s) m = metal::max(m, sg_buf[s]);
        sg_buf[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float m_tot = sg_buf[0];
    if (!metal::isfinite(m_tot)) {
        for (uint r = tid; r < R; r += 256u) dst[base + size_t(r) * step] = OutT(0.0f);
        return;
    }

    float acc_s = 0.0f;
    for (uint r = tid; r < R; r += 256u) {
        acc_s += metal::exp(float(src[base + size_t(r) * step]) - m_tot);
    }
    const float sg_s = simd_sum(acc_s);
    if (lane == 0u) sg_buf[sgi] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint s = 0; s < 8u; ++s) tot += sg_buf[s];
        sg_buf[0] = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_s = sg_buf[0];

    for (uint r = tid; r < R; r += 256u) {
        const float w = metal::exp(float(src[base + size_t(r) * step]) - m_tot) * inv_s;
        dst[base + size_t(r) * step] = OutT(w);
    }
}

kernel void qs_softmax_axis_small_bf16(
    const device bfloat16_t* src [[buffer(0)]],
    device bfloat16_t* dst       [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint2 gid                    [[thread_position_in_grid]]) {
    qs_softmax_small_impl(src, dst, p, gid);
}

kernel void qs_softmax_axis_small_bf16_to_f32(
    const device bfloat16_t* src [[buffer(0)]],
    device float* dst            [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint2 gid                    [[thread_position_in_grid]]) {
    qs_softmax_small_impl(src, dst, p, gid);
}

kernel void qs_softmax_axis_small_f32(
    const device float* src    [[buffer(0)]],
    device float* dst          [[buffer(1)]],
    constant QsReduceParams& p [[buffer(2)]],
    uint2 gid                  [[thread_position_in_grid]]) {
    qs_softmax_small_impl(src, dst, p, gid);
}

kernel void qs_softmax_axis_bf16(
    const device bfloat16_t* src [[buffer(0)]],
    device bfloat16_t* dst       [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sg_buf[8];
    qs_softmax_tree_impl(src, dst, p, tgid, tid, lane, sgi, sg_buf);
}

kernel void qs_softmax_axis_bf16_to_f32(
    const device bfloat16_t* src [[buffer(0)]],
    device float* dst            [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sg_buf[8];
    qs_softmax_tree_impl(src, dst, p, tgid, tid, lane, sgi, sg_buf);
}

kernel void qs_softmax_axis_f32(
    const device float* src    [[buffer(0)]],
    device float* dst          [[buffer(1)]],
    constant QsReduceParams& p [[buffer(2)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgi                   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sg_buf[8];
    qs_softmax_tree_impl(src, dst, p, tgid, tid, lane, sgi, sg_buf);
}

// Exact MathOrder.mlx Softmax (`qs_softmax_mlx_precise_bf16`, `qs_softmax_mlx_bf16`):
// Matches Stock MLX `softmax.h:1-190` (`N_READS=4`, `metal::fast::exp`, single-row for R <= 4096,
// looped online max+normalizer for R > 4096, `precise` uses AccT=float, non-precise uses AccT=bfloat16_t).
// Grid: (outer, 1, 1), TG: (clamp(ceilDiv(ceilDiv(R,4),32)*32, 32, 1024), 1, 1) (1024 for R > 4096).
template<typename T>
inline void qs_softmax_mlx_precise(
    const device T* src,
    device T* dst,
    constant QsReduceParams& p,
    uint gid,
    uint lid,
    uint lsize,
    uint lane,
    uint sgi, threadgroup float* local_max, threadgroup float* local_normalizer) {
    if (gid >= p.outer) return;
    const uint R = p.reduce_len;



    if (R <= 4096u) {
        const device T* row_in = src + size_t(gid) * size_t(R) + size_t(lid) * 4ul;
        float ld[4];
        if (lid * 4u + 4u <= R) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) ld[i] = float(row_in[i]);
        } else {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                ld[i] = ((lid * 4u + uint(i)) < R) ? float(row_in[i]) : -INFINITY;
            }
        }
        if (sgi == 0u) {
            local_max[lane] = -INFINITY;
            local_normalizer[lane] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float maxval = -metal::numeric_limits<float>::max();
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) maxval = (maxval < ld[i]) ? ld[i] : maxval;
        maxval = simd_max(maxval);
        if (lane == 0u) local_max[sgi] = maxval;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u) {
            maxval = simd_max(local_max[lane]);
            if (lane == 0u) local_max[0] = maxval;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        maxval = local_max[0];

        float normalizer = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const float exp_x = metal::fast::exp(ld[i] - maxval);
            ld[i] = exp_x;
            normalizer += exp_x;
        }
        normalizer = simd_sum(normalizer);
        if (lane == 0u) local_normalizer[sgi] = normalizer;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u) {
            normalizer = simd_sum(local_normalizer[lane]);
            if (lane == 0u) local_normalizer[0] = normalizer;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        normalizer = 1.0f / local_normalizer[0];

        device T* row_out = dst + size_t(gid) * size_t(R) + size_t(lid) * 4ul;
        if (lid * 4u + 4u <= R) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) row_out[i] = T(ld[i] * normalizer);
        } else {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                if ((lid * 4u + uint(i)) < R) row_out[i] = T(ld[i] * normalizer);
            }
        }
        return;
    }

    // Looped path for R > 4096 matching Stock MLX `softmax_looped` (`softmax.h:101-190`).
    const device T* row_in = src + size_t(gid) * size_t(R);
    device T* row_out = dst + size_t(gid) * size_t(R);
    if (sgi == 0u) {
        local_max[lane] = -INFINITY;
        local_normalizer[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint chunk = 4u * lsize;
    const uint n_iters = (R + chunk - 1u) / chunk;
    float prevmax;
    float maxval = -metal::numeric_limits<float>::max();
    float normalizer = 0.0f;
    for (uint r = 0u; r < n_iters; ++r) {
        const uint offset = r * chunk + lid * 4u;
        float vals[4];
        if (offset + 4u <= R) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) vals[i] = float(row_in[offset + uint(i)]);
        } else {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                vals[i] = (offset + uint(i) < R) ? float(row_in[offset + uint(i)]) : -INFINITY;
            }
        }
        prevmax = maxval;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) maxval = (maxval < vals[i]) ? vals[i] : maxval;
        normalizer *= metal::fast::exp(prevmax - maxval);
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) normalizer += metal::fast::exp(vals[i] - maxval);
    }

    prevmax = maxval;
    maxval = simd_max(maxval);
    normalizer *= metal::fast::exp(prevmax - maxval);
    normalizer = simd_sum(normalizer);

    prevmax = maxval;
    if (lane == 0u) local_max[sgi] = maxval;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maxval = simd_max(local_max[lane]);
    normalizer *= metal::fast::exp(prevmax - maxval);
    if (lane == 0u) local_normalizer[sgi] = normalizer;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    normalizer = simd_sum(local_normalizer[lane]);
    normalizer = 1.0f / normalizer;

    for (uint r = 0u; r < n_iters; ++r) {
        const uint offset = r * chunk + lid * 4u;
        if (offset + 4u <= R) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                row_out[offset + uint(i)] = T(metal::fast::exp(float(row_in[offset + uint(i)]) - maxval) * normalizer);
            }
        } else {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                if (offset + uint(i) < R) {
                    row_out[offset + uint(i)] = T(metal::fast::exp(float(row_in[offset + uint(i)]) - maxval) * normalizer);
                }
            }
        }
    }
}

kernel void qs_softmax_mlx_precise_bf16(
    const device bfloat16_t* src [[buffer(0)]],
    device bfloat16_t* dst       [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint gid                     [[threadgroup_position_in_grid]],
    uint lid                     [[thread_position_in_threadgroup]],
    uint lsize                   [[threads_per_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]]) {
    threadgroup float maxima[32], sums[32];
    qs_softmax_mlx_precise(src,dst,p,gid,lid,lsize,lane,sgi,maxima,sums);
}

kernel void qs_softmax_mlx_precise_f32(
    const device float* src [[buffer(0)]],
    device float* dst       [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint gid                     [[threadgroup_position_in_grid]],
    uint lid                     [[thread_position_in_threadgroup]],
    uint lsize                   [[threads_per_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]]) {
    threadgroup float maxima[32], sums[32];
    qs_softmax_mlx_precise(src,dst,p,gid,lid,lsize,lane,sgi,maxima,sums);
}

kernel void qs_softmax_mlx_bf16(
    const device bfloat16_t* src [[buffer(0)]],
    device bfloat16_t* dst       [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint gid                     [[threadgroup_position_in_grid]],
    uint lid                     [[thread_position_in_threadgroup]],
    uint lsize                   [[threads_per_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]]) {
    if (gid >= p.outer) return;
    const uint R = p.reduce_len;

    const bfloat16_t bf_neg_inf = bfloat16_t(-INFINITY);
    const bfloat16_t bf_finite_min = as_type<bfloat16_t>(ushort(0xff7fu));

    threadgroup bfloat16_t local_max[32];
    threadgroup bfloat16_t local_normalizer[32];

    if (R <= 4096u) {
        const device bfloat16_t* row_in = src + size_t(gid) * size_t(R) + size_t(lid) * 4ul;
        bfloat16_t ld[4];
        if (lid * 4u + 4u <= R) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) ld[i] = row_in[i];
        } else {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                ld[i] = ((lid * 4u + uint(i)) < R) ? row_in[i] : bf_neg_inf;
            }
        }
        if (sgi == 0u) {
            local_max[lane] = bf_neg_inf;
            local_normalizer[lane] = bfloat16_t(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bfloat16_t maxval = bf_finite_min;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) maxval = (maxval < ld[i]) ? ld[i] : maxval;
        maxval = bfloat16_t(simd_max(float(maxval)));
        if (lane == 0u) local_max[sgi] = maxval;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u) {
            maxval = bfloat16_t(simd_max(float(local_max[lane])));
            if (lane == 0u) local_max[0] = maxval;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        maxval = local_max[0];

        bfloat16_t normalizer = bfloat16_t(0.0f);
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const bfloat16_t diff = bfloat16_t(float(ld[i]) - float(maxval));
            const bfloat16_t exp_x = bfloat16_t(metal::fast::exp(float(diff)));
            ld[i] = exp_x;
            normalizer = bfloat16_t(float(normalizer) + float(exp_x));
        }
        normalizer = bfloat16_t(simd_sum(float(normalizer)));
        if (lane == 0u) local_normalizer[sgi] = normalizer;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u) {
            normalizer = bfloat16_t(simd_sum(float(local_normalizer[lane])));
            if (lane == 0u) local_normalizer[0] = normalizer;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        normalizer = bfloat16_t(1.0f / float(local_normalizer[0]));

        device bfloat16_t* row_out = dst + size_t(gid) * size_t(R) + size_t(lid) * 4ul;
        if (lid * 4u + 4u <= R) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) row_out[i] = bfloat16_t(float(ld[i]) * float(normalizer));
        } else {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                if ((lid * 4u + uint(i)) < R) row_out[i] = bfloat16_t(float(ld[i]) * float(normalizer));
            }
        }
        return;
    }

    const device bfloat16_t* row_in = src + size_t(gid) * size_t(R);
    device bfloat16_t* row_out = dst + size_t(gid) * size_t(R);
    if (sgi == 0u) {
        local_max[lane] = bf_neg_inf;
        local_normalizer[lane] = bfloat16_t(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint chunk = 4u * lsize;
    const uint n_iters = (R + chunk - 1u) / chunk;
    bfloat16_t prevmax;
    bfloat16_t maxval = bf_finite_min;
    bfloat16_t normalizer = bfloat16_t(0.0f);
    for (uint r = 0u; r < n_iters; ++r) {
        const uint offset = r * chunk + lid * 4u;
        bfloat16_t vals[4];
        if (offset + 4u <= R) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) vals[i] = row_in[offset + uint(i)];
        } else {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                vals[i] = (offset + uint(i) < R) ? row_in[offset + uint(i)] : bf_neg_inf;
            }
        }
        prevmax = maxval;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) maxval = (maxval < vals[i]) ? vals[i] : maxval;
        const bfloat16_t decay = bfloat16_t(metal::fast::exp(float(bfloat16_t(float(prevmax) - float(maxval)))));
        normalizer = bfloat16_t(float(normalizer) * float(decay));
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const bfloat16_t ex = bfloat16_t(metal::fast::exp(float(bfloat16_t(float(vals[i]) - float(maxval)))));
            normalizer = bfloat16_t(float(normalizer) + float(ex));
        }
    }

    prevmax = maxval;
    maxval = bfloat16_t(simd_max(float(maxval)));
    normalizer = bfloat16_t(float(normalizer) * float(bfloat16_t(metal::fast::exp(float(bfloat16_t(float(prevmax) - float(maxval)))))));
    normalizer = bfloat16_t(simd_sum(float(normalizer)));

    prevmax = maxval;
    if (lane == 0u) local_max[sgi] = maxval;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maxval = bfloat16_t(simd_max(float(local_max[lane])));
    normalizer = bfloat16_t(float(normalizer) * float(bfloat16_t(metal::fast::exp(float(bfloat16_t(float(prevmax) - float(maxval)))))));
    if (lane == 0u) local_normalizer[sgi] = normalizer;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    normalizer = bfloat16_t(simd_sum(float(local_normalizer[lane])));
    normalizer = bfloat16_t(1.0f / float(normalizer));

    for (uint r = 0u; r < n_iters; ++r) {
        const uint offset = r * chunk + lid * 4u;
        if (offset + 4u <= R) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                const bfloat16_t ex = bfloat16_t(metal::fast::exp(float(bfloat16_t(float(row_in[offset + uint(i)]) - float(maxval)))));
                row_out[offset + uint(i)] = bfloat16_t(float(ex) * float(normalizer));
            }
        } else {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                if (offset + uint(i) < R) {
                    const bfloat16_t ex = bfloat16_t(metal::fast::exp(float(bfloat16_t(float(row_in[offset + uint(i)]) - float(maxval)))));
                    row_out[offset + uint(i)] = bfloat16_t(float(ex) * float(normalizer));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 12. In-Place Slice Update (`qs_slice_update_*`) & KV Append (`qs_kv_append_bf16`)
//     Vectorized 128-bit `uint4` fast path when inner bytes and row strides are 16B-aligned.
// ---------------------------------------------------------------------------
struct QsSliceUpdateParams {
    uint total;
    uint ndim;
    uint inner_len;
    uint outer_rows;
    int upd_shape[8];
    int starts[8];
    int64_t upd_strides[8];
    int64_t dst_strides[8];
};

kernel void qs_slice_update_vec16(
    const device uint4* update       [[buffer(0)]],
    device uint4* dst                [[buffer(1)]],
    constant QsSliceUpdateParams& p  [[buffer(2)]],
    uint2 gid                        [[thread_position_in_grid]]) {
    const uint vx = gid.x;
    const uint row = gid.y;
    if (vx >= p.inner_len || row >= p.outer_rows) return;

    uint rem = row;
    int64_t src_off = int64_t(vx);
    int64_t dst_off = int64_t(p.starts[p.ndim - 1u]) + int64_t(vx);
    for (int d = int(p.ndim) - 2; d >= 0; --d) {
        const uint dim = uint(p.upd_shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        src_off += int64_t(idx) * p.upd_strides[d];
        dst_off += (int64_t(idx) + int64_t(p.starts[d])) * p.dst_strides[d];
    }
    dst[dst_off] = update[src_off];
}

template <typename T>
inline void qs_slice_update_scalar_impl(
    const device T* update,
    device T* dst,
    constant QsSliceUpdateParams& p,
    uint tid) {
    if (tid >= p.total) return;
    uint rem = tid;
    int64_t src_off = 0;
    int64_t dst_off = 0;
    for (int d = int(p.ndim) - 1; d >= 0; --d) {
        const uint dim = uint(p.upd_shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        src_off += int64_t(idx) * p.upd_strides[d];
        dst_off += (int64_t(idx) + int64_t(p.starts[d])) * p.dst_strides[d];
    }
    dst[dst_off] = update[src_off];
}

kernel void qs_slice_update_u8(
    const device uchar* update      [[buffer(0)]],
    device uchar* dst               [[buffer(1)]],
    constant QsSliceUpdateParams& p [[buffer(2)]],
    uint tid                        [[thread_position_in_grid]]) {
    qs_slice_update_scalar_impl(update, dst, p, tid);
}

kernel void qs_slice_update_u16(
    const device ushort* update     [[buffer(0)]],
    device ushort* dst              [[buffer(1)]],
    constant QsSliceUpdateParams& p [[buffer(2)]],
    uint tid                        [[thread_position_in_grid]]) {
    qs_slice_update_scalar_impl(update, dst, p, tid);
}

kernel void qs_slice_update_u32(
    const device uint* update       [[buffer(0)]],
    device uint* dst                [[buffer(1)]],
    constant QsSliceUpdateParams& p [[buffer(2)]],
    uint tid                        [[thread_position_in_grid]]) {
    qs_slice_update_scalar_impl(update, dst, p, tid);
}

struct QsKvAppendParams {
    uint B;
    uint HKV;
    uint S_new;
    uint D;
    uint step;
    uint _pad;
    ulong src_sb;
    ulong src_sh;
    ulong src_ss;
    ulong dst_sb;
    ulong dst_sh;
    ulong dst_ss;
};

// Shape-optimized in-place KV append: [B, HKV, S_new, D] -> [B, HKV, Cap, D] at step offset.
// Grid: (ceil(D/8), S_new, B * HKV) — eliminates 4x per-thread integer div/mod on S_new and HKV.
kernel void qs_kv_append_bf16(
    const device bfloat16_t* src   [[buffer(0)]],
    device bfloat16_t* dst         [[buffer(1)]],
    constant QsKvAppendParams& p   [[buffer(2)]],
    uint3 gid                      [[thread_position_in_grid]]) {
    const uint d_base = gid.x * 8u;
    const uint s = gid.y;
    const uint bh = gid.z;
    if (s >= p.S_new || d_base >= p.D || bh >= p.B * p.HKV) return;

    const uint h = (p.B == 1u) ? bh : (bh % p.HKV);
    const uint b = (p.B == 1u) ? 0u : (bh / p.HKV);

    const device bfloat16_t* sp = src + (size_t(b) * size_t(p.src_sb) + size_t(h) * size_t(p.src_sh) + size_t(s) * size_t(p.src_ss)) + d_base;
    device bfloat16_t* dp = dst + (size_t(b) * size_t(p.dst_sb) + size_t(h) * size_t(p.dst_sh) + size_t(p.step + s) * size_t(p.dst_ss)) + d_base;

    if (d_base + 8u <= p.D &&
        ((reinterpret_cast<ulong>(sp) & 15ul) == 0ul) &&
        ((reinterpret_cast<ulong>(dp) & 15ul) == 0ul)) {
        *(device uint4*)dp = *(const device uint4*)sp;
    } else {
        for (uint k = 0; k < 8u && d_base + k < p.D; ++k) {
            dp[k] = sp[k];
        }
    }
}

kernel void qs_kv_append_pair_bf16(
    const device bfloat16_t* k_src [[buffer(0)]],
    const device bfloat16_t* v_src [[buffer(1)]],
    device bfloat16_t* k_dst       [[buffer(2)]],
    device bfloat16_t* v_dst       [[buffer(3)]],
    constant QsKvAppendParams& p   [[buffer(4)]],
    uint2 gid                      [[thread_position_in_grid]]) {
    const uint d8 = gid.x;
    const uint row = gid.y;
    const uint total_rows = p.B * p.HKV * p.S_new;
    const uint d_base = d8 * 8u;
    if (row >= total_rows || d_base >= p.D) return;

    const uint s = row % p.S_new;
    const uint bh = row / p.S_new;
    const uint h = bh % p.HKV;
    const uint b = bh / p.HKV;

    const size_t s_off = size_t(b) * size_t(p.src_sb) + size_t(h) * size_t(p.src_sh) + size_t(s) * size_t(p.src_ss) + d_base;
    const size_t d_off = size_t(b) * size_t(p.dst_sb) + size_t(h) * size_t(p.dst_sh) + size_t(p.step + s) * size_t(p.dst_ss) + d_base;

    const device bfloat16_t* ksp = k_src + s_off;
    const device bfloat16_t* vsp = v_src + s_off;
    device bfloat16_t* kdp = k_dst + d_off;
    device bfloat16_t* vdp = v_dst + d_off;

    if (d_base + 8u <= p.D &&
        ((reinterpret_cast<ulong>(ksp) & 15ul) == 0ul) &&
        ((reinterpret_cast<ulong>(kdp) & 15ul) == 0ul) &&
        ((reinterpret_cast<ulong>(vsp) & 15ul) == 0ul) &&
        ((reinterpret_cast<ulong>(vdp) & 15ul) == 0ul)) {
        *(device uint4*)kdp = *(const device uint4*)ksp;
        *(device uint4*)vdp = *(const device uint4*)vsp;
    } else {
        for (uint k = 0; k < 8u && d_base + k < p.D; ++k) {
            kdp[k] = ksp[k];
            vdp[k] = vsp[k];
        }
    }
}

// ---------------------------------------------------------------------------
// 13. N-Way Concat (`u8`/`u16`/`u32` + `vec16`) & Vectorized Strided Copy (`bf16x4`)
// ---------------------------------------------------------------------------
kernel void qs_concat2_u8(
    const device uchar* a      [[buffer(0)]],
    const device uchar* b      [[buffer(1)]],
    device uchar* out          [[buffer(2)]],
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

kernel void qs_concat2_vec16(
    const device uint4* a      [[buffer(0)]],
    const device uint4* b      [[buffer(1)]],
    device uint4* out          [[buffer(2)]],
    constant QsConcatParams& p [[buffer(3)]],
    uint2 gid                  [[thread_position_in_grid]]) {
    const uint vx = gid.x;
    const uint row = gid.y;
    const uint sum_dim = p.a_dim + p.b_dim;
    const uint total_rows = p.outer * sum_dim;
    if (vx >= p.inner || row >= total_rows) return;
    const uint ax = row % sum_dim;
    const uint o = row / sum_dim;
    const size_t dst_idx = size_t(row) * size_t(p.inner) + size_t(vx);
    if (ax < p.a_dim) {
        out[dst_idx] = a[(size_t(o) * size_t(p.a_dim) + size_t(ax)) * size_t(p.inner) + size_t(vx)];
    } else {
        out[dst_idx] = b[(size_t(o) * size_t(p.b_dim) + size_t(ax - p.a_dim)) * size_t(p.inner) + size_t(vx)];
    }
}

struct QsConcatPlaceParams {
    uint outer;
    uint src_dim;
    uint dst_dim;
    uint dst_off;
    uint inner;
    uint _pad;
};

template <typename T>
inline void qs_concat_place_impl(
    const device T* src,
    device T* dst,
    constant QsConcatPlaceParams& p,
    uint2 gid) {
    const uint ix = gid.x;
    const uint row = gid.y;
    const uint total_rows = p.outer * p.src_dim;
    if (ix >= p.inner || row >= total_rows) return;
    const uint ax = row % p.src_dim;
    const uint o = row / p.src_dim;
    const size_t s_idx = size_t(row) * size_t(p.inner) + size_t(ix);
    const size_t d_idx = (size_t(o) * size_t(p.dst_dim) + size_t(p.dst_off + ax)) * size_t(p.inner) + size_t(ix);
    dst[d_idx] = src[s_idx];
}

kernel void qs_concat_place_u8(
    const device uchar* src         [[buffer(0)]],
    device uchar* dst               [[buffer(1)]],
    constant QsConcatPlaceParams& p [[buffer(2)]],
    uint2 gid                       [[thread_position_in_grid]]) {
    qs_concat_place_impl(src, dst, p, gid);
}

kernel void qs_concat_place_u16(
    const device ushort* src        [[buffer(0)]],
    device ushort* dst              [[buffer(1)]],
    constant QsConcatPlaceParams& p [[buffer(2)]],
    uint2 gid                       [[thread_position_in_grid]]) {
    qs_concat_place_impl(src, dst, p, gid);
}

kernel void qs_concat_place_u32(
    const device uint* src          [[buffer(0)]],
    device uint* dst                [[buffer(1)]],
    constant QsConcatPlaceParams& p [[buffer(2)]],
    uint2 gid                       [[thread_position_in_grid]]) {
    qs_concat_place_impl(src, dst, p, gid);
}

kernel void qs_concat_place_vec16(
    const device uint4* src         [[buffer(0)]],
    device uint4* dst               [[buffer(1)]],
    constant QsConcatPlaceParams& p [[buffer(2)]],
    uint2 gid                       [[thread_position_in_grid]]) {
    qs_concat_place_impl(src, dst, p, gid);
}

struct QsCopyStrided2dParams {
    uint rows;
    uint cols_v4; // cols / 4
    uint _pad0;
    uint _pad1;
    int64_t src_row_stride; // in 2-byte elements
};

// Vectorized 2D strided slice copy: 4 x bf16 (64-bit uint2) per thread, zero division/modulo.
// Hits ~750+ GB/s on Attn QKVI slicing `[S, 14464]` -> `[S, 4096]`.
kernel void qs_copy_strided_2d_bf16x4(
    const device bfloat16_t* src       [[buffer(0)]],
    device bfloat16_t* dst             [[buffer(1)]],
    constant QsCopyStrided2dParams& p  [[buffer(2)]],
    uint2 gid                          [[thread_position_in_grid]]) {
    const uint cx4 = gid.x;
    const uint row = gid.y;
    if (cx4 >= p.cols_v4 || row >= p.rows) return;
    const uint col = cx4 * 4u;
    const device bfloat16_t* sp = src + int64_t(row) * p.src_row_stride + int64_t(col);
    device bfloat16_t* dp = dst + (size_t(row) * size_t(p.cols_v4) + size_t(cx4)) * 4ul;
    if (((reinterpret_cast<ulong>(sp) & 7ul) == 0ul) &&
        ((reinterpret_cast<ulong>(dp) & 7ul) == 0ul)) {
        *(device uint2*)dp = *(const device uint2*)sp;
    } else {
        dp[0] = sp[0];
        dp[1] = sp[1];
        dp[2] = sp[2];
        dp[3] = sp[3];
    }
}

// General N-D vectorized strided copy when innermost dim is contiguous and multiple of 4 bf16/u16.
// Decodes outer N-1 dims once per 4 elements and issues coalesced 64-bit uint2 loads/stores.
kernel void qs_copy_strided_nd_bf16x4(
    const device bfloat16_t* src     [[buffer(0)]],
    device bfloat16_t* dst           [[buffer(1)]],
    constant QsStridedCopyParams& p  [[buffer(2)]],
    uint2 gid                        [[thread_position_in_grid]]) {
    const uint cols = uint(p.shape[p.ndim - 1u]);
    const uint cols_v4 = cols >> 2;
    const uint cx4 = gid.x;
    const uint row = gid.y;
    if (cx4 >= cols_v4 || row >= p.total) return; // p.total holds outer_rows

    uint rem = row;
    int64_t off = int64_t(cx4 * 4u);
    for (int d = int(p.ndim) - 2; d >= 0; --d) {
        const uint dim = uint(p.shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        off += int64_t(idx) * p.strides[d];
    }
    const device bfloat16_t* sp = src + off;
    device bfloat16_t* dp = dst + (size_t(row) * size_t(cols_v4) + size_t(cx4)) * 4ul;
    if (((reinterpret_cast<ulong>(sp) & 7ul) == 0ul) &&
        ((reinterpret_cast<ulong>(dp) & 7ul) == 0ul)) {
        *(device uint2*)dp = *(const device uint2*)sp;
    } else {
        dp[0] = sp[0];
        dp[1] = sp[1];
        dp[2] = sp[2];
        dp[3] = sp[3];
    }
}

// Dtype-agnostic 128-bit (uint4) 2D strided slice copy: p.cols_v4 holds row_bytes / 16,
// p.src_row_stride holds byte stride between rows. Covers i8/u8 (16x vs scalar!), bf16/f16
// (2x vs bf16x4!), and f32/i32 (4x vs scalar) with zero division/modulo.
kernel void qs_copy_strided_2d_vec16(
    const device uchar* src            [[buffer(0)]],
    device uchar* dst                  [[buffer(1)]],
    constant QsCopyStrided2dParams& p  [[buffer(2)]],
    uint2 gid                          [[thread_position_in_grid]]) {
    const uint cx16 = gid.x;
    const uint row = gid.y;
    if (cx16 >= p.cols_v4 || row >= p.rows) return;
    const device uchar* sp = src + int64_t(row) * p.src_row_stride + int64_t(size_t(cx16) * 16ul);
    device uchar* dp = dst + (size_t(row) * size_t(p.cols_v4) + size_t(cx16)) * 16ul;
    if (((reinterpret_cast<ulong>(sp) & 15ul) == 0ul) &&
        ((reinterpret_cast<ulong>(dp) & 15ul) == 0ul)) {
        *(device uint4*)dp = *(const device uint4*)sp;
    } else if (((reinterpret_cast<ulong>(sp) & 3ul) == 0ul) &&
               ((reinterpret_cast<ulong>(dp) & 3ul) == 0ul)) {
        const device uint* s4 = (const device uint*)sp;
        device uint* d4 = (device uint*)dp;
        d4[0] = s4[0];
        d4[1] = s4[1];
        d4[2] = s4[2];
        d4[3] = s4[3];
    } else {
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 16u; ++b) dp[b] = sp[b];
    }
}

// Dtype-agnostic 128-bit (uint4) N-D strided copy when innermost dim is contiguous and
// row_bytes is a multiple of 16. p.total = outer_rows, p.shape[ndim-1] = row_bytes / 16,
// p.strides[0..ndim-2] = outer byte strides. Eliminates 1-byte scalar copies on prequantized
// int8 Q slices (`[1, 16, S, 256]`) and float32 scales (`[16, S]`) across 18K prefill.
kernel void qs_copy_strided_nd_vec16(
    const device uchar* src          [[buffer(0)]],
    device uchar* dst                [[buffer(1)]],
    constant QsStridedCopyParams& p  [[buffer(2)]],
    uint2 gid                        [[thread_position_in_grid]]) {
    const uint cols_v16 = uint(p.shape[p.ndim - 1u]);
    const uint cx16 = gid.x;
    const uint row = gid.y;
    if (cx16 >= cols_v16 || row >= p.total) return;

    uint rem = row;
    int64_t off_bytes = int64_t(size_t(cx16) * 16ul);
    for (int d = int(p.ndim) - 2; d >= 0; --d) {
        const uint dim = uint(p.shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        off_bytes += int64_t(idx) * p.strides[d];
    }
    const device uchar* sp = src + off_bytes;
    device uchar* dp = dst + (size_t(row) * size_t(cols_v16) + size_t(cx16)) * 16ul;
    if (((reinterpret_cast<ulong>(sp) & 15ul) == 0ul) &&
        ((reinterpret_cast<ulong>(dp) & 15ul) == 0ul)) {
        *(device uint4*)dp = *(const device uint4*)sp;
    } else if (((reinterpret_cast<ulong>(sp) & 3ul) == 0ul) &&
               ((reinterpret_cast<ulong>(dp) & 3ul) == 0ul)) {
        const device uint* s4 = (const device uint*)sp;
        device uint* d4 = (device uint*)dp;
        d4[0] = s4[0];
        d4[1] = s4[1];
        d4[2] = s4[2];
        d4[3] = s4[3];
    } else {
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 16u; ++b) dp[b] = sp[b];
    }
}

struct QsTransposeTiledU16Params {
    uint B;
    uint R;
    uint C;
    uint _pad0;
    int64_t stride_b;
    int64_t stride_c;
};

// Bank-conflict-free 32x32 shared-memory tiled 2D/batched transpose for u16/bf16/f16.
// dst[b, r, c] = src[b * stride_b + r + c * stride_c]. Coalesced reads & coalesced writes.
kernel void qs_transpose_tiled_u16(
    const device ushort* src               [[buffer(0)]],
    device ushort* dst                     [[buffer(1)]],
    constant QsTransposeTiledU16Params& p  [[buffer(2)]],
    uint3 tgid                             [[threadgroup_position_in_grid]],
    uint3 lid                              [[thread_position_in_threadgroup]]) {
    threadgroup ushort tile[32][33];
    const uint r_base = tgid.x * 32u;
    const uint c_base = tgid.y * 32u;
    const uint b = tgid.z;
    if (b >= p.B) return;

    const int64_t b_off = int64_t(b) * p.stride_b;
    const uint r_in = r_base + lid.x;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 32u; j += 8u) {
        const uint c_in = c_base + lid.y + j;
        if (r_in < p.R && c_in < p.C) {
            tile[lid.y + j][lid.x] = src[b_off + int64_t(r_in) + int64_t(c_in) * p.stride_c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c_out = c_base + lid.x;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 32u; j += 8u) {
        const uint r_out = r_base + lid.y + j;
        if (r_out < p.R && c_out < p.C) {
            dst[(uint64_t(b) * uint64_t(p.R) + uint64_t(r_out)) * uint64_t(p.C) + uint64_t(c_out)] =
                tile[lid.x][lid.y + j];
        }
    }
}

struct QsCopyStrided2dGenParams {
    uint rows;
    uint cols;
    int64_t stride0;
    int64_t stride1;
};

// Division-free 2D strided copy for arbitrary strides (u16/bf16/f16).
kernel void qs_copy_strided_2d_u16(
    const device ushort* src              [[buffer(0)]],
    device ushort* dst                    [[buffer(1)]],
    constant QsCopyStrided2dGenParams& p  [[buffer(2)]],
    uint2 gid                             [[thread_position_in_grid]]) {
    if (gid.x >= p.cols || gid.y >= p.rows) return;
    dst[uint64_t(gid.y) * uint64_t(p.cols) + uint64_t(gid.x)] =
        src[int64_t(gid.y) * p.stride0 + int64_t(gid.x) * p.stride1];
}

struct QsCopyStrided3dGenParams {
    uint d0;
    uint d1;
    uint d2;
    uint _pad0;
    int64_t stride0;
    int64_t stride1;
    int64_t stride2;
};

// Division-free 3D strided copy for arbitrary strides (u16/bf16/f16).
kernel void qs_copy_strided_3d_u16(
    const device ushort* src              [[buffer(0)]],
    device ushort* dst                    [[buffer(1)]],
    constant QsCopyStrided3dGenParams& p  [[buffer(2)]],
    uint3 gid                             [[thread_position_in_grid]]) {
    if (gid.x >= p.d2 || gid.y >= p.d1 || gid.z >= p.d0) return;
    dst[(uint64_t(gid.z) * uint64_t(p.d1) + uint64_t(gid.y)) * uint64_t(p.d2) + uint64_t(gid.x)] =
        src[int64_t(gid.z) * p.stride0 + int64_t(gid.y) * p.stride1 + int64_t(gid.x) * p.stride2];
}

// ---------------------------------------------------------------------------
// 14. Portable Tiled Flash SDPA Prefill (`qs_flash_sdpa_prefill_portable_bf16`)
//     Apple7-Apple10 fallback when NAX is unavailable. 4 simdgroups (128 threads/TG)
//     share 16-key K/V tiles in 8 KiB TG SRAM -> 4x KV DRAM reuse, 100% deterministic.
//     Grid: (ceil(SQ / 4), HQ, B), TG: (128, 1, 1).
// ---------------------------------------------------------------------------
kernel void qs_flash_sdpa_prefill_portable_bf16(
    const device bfloat16_t* Q [[buffer(0)]],
    const device bfloat16_t* K [[buffer(1)]],
    const device bfloat16_t* V [[buffer(2)]],
    device bfloat16_t* O       [[buffer(3)]],
    constant QsSdpaParams& p   [[buffer(4)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgi                   [[simdgroup_index_in_threadgroup]]) {
    const uint q0 = tgid.x * 4u;
    const uint hq = tgid.y;
    const uint b = tgid.z;
    if (q0 >= p.SQ || hq >= p.HQ || b >= p.B) return;

    const uint D = p.D;
    const uint sm_ld = (D + 7u) & ~7u;
    const uint gqa = p.HQ / p.HKV;
    const uint hkv = hq / gqa;
    const uint q_tg_len = min(4u, p.SQ - q0);
    const uint sq = q0 + sgi;
    const bool valid_q = (sq < p.SQ);

    const uint k_max_tg = (p.is_causal != 0u)
        ? uint(min(ulong(p.SK), ulong(p.causal_offset) + ulong(q0 + q_tg_len - 1u) + 1ul))
        : p.SK;
    const uint max_k = valid_q
        ? ((p.is_causal != 0u)
            ? uint(min(ulong(p.SK), ulong(p.causal_offset) + ulong(sq) + 1ul))
            : p.SK)
        : 0u;

    const device bfloat16_t* q_ptr = Q + (((size_t(b) * size_t(p.HQ) + size_t(hq)) * size_t(p.SQ) + size_t(min(sq, p.SQ - 1u))) * size_t(D));
    const device bfloat16_t* k_base = K + (size_t(b) * size_t(p.k_sb) + size_t(hkv) * size_t(p.k_sh));
    const device bfloat16_t* v_base = V + (size_t(b) * size_t(p.v_sb) + size_t(hkv) * size_t(p.v_sh));
    device bfloat16_t* o_ptr = O + (((size_t(b) * size_t(p.HQ) + size_t(hq)) * size_t(p.SQ) + size_t(min(sq, p.SQ - 1u))) * size_t(D));

    threadgroup uint4 smKV_u4[16 * 32]; // 8 KiB, 16-byte aligned
    threadgroup bfloat16_t* smKV = (threadgroup bfloat16_t*)smKV_u4;

    float q_reg[8];
    float acc[8];
    const uint n_elem = (D + 31u) >> 5;
    for (uint i = 0; i < n_elem; ++i) {
        const uint d = i * 32u + lane;
        q_reg[i] = (valid_q && d < D) ? float(q_ptr[d]) : 0.0f;
        acc[i] = 0.0f;
    }

    const float scale_log2 = p.scale * 1.4426950408889634f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    const bool k_vec8 = ((D & 7u) == 0u) &&
                        ((reinterpret_cast<ulong>(k_base) & 15ul) == 0ul) &&
                        ((p.k_ss & 7ul) == 0ul);
    const bool v_vec8 = ((D & 7u) == 0u) &&
                        ((reinterpret_cast<ulong>(v_base) & 15ul) == 0ul) &&
                        ((p.v_ss & 7ul) == 0ul);
    const uint d_vecs = D >> 3;
    const uint sm_ld_vecs = sm_ld >> 3;
    const uint total_vecs = 16u * d_vecs;
    const uint total_elems = 16u * D;

    for (uint kt = 0; kt < k_max_tg; kt += 16u) {
        // Load K[kt : kt+16, 0 : D] into smKV.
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
                const uint r = idx / D;
                const uint d = idx - r * D;
                const uint k_idx = kt + r;
                smKV[r * sm_ld + d] = (k_idx < p.SK)
                    ? k_base[size_t(k_idx) * size_t(p.k_ss) + size_t(d)]
                    : bfloat16_t(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute 16 attention scores + online softmax weights in registers.
        float pw[16];
        float tile_alpha = 1.0f;
        const bool sg_active = valid_q && (kt < max_k);
        if (sg_active) {
            const uint k_cnt = min(16u, max_k - kt);
            float scores[16];
            float row_max = -INFINITY;
            for (uint r = 0; r < 16u; ++r) {
                if (r < k_cnt) {
                    const threadgroup bfloat16_t* kr = smKV + r * sm_ld;
                    float dot = 0.0f;
                    for (uint i = 0; i < n_elem; ++i) {
                        const uint d = i * 32u + lane;
                        const float kv = (d < D) ? float(kr[d]) : 0.0f;
                        dot = metal::fma(q_reg[i], kv, dot);
                    }
                    const float sc = simd_sum(dot) * scale_log2;
                    scores[r] = sc;
                    row_max = metal::max(row_max, sc);
                } else {
                    scores[r] = -INFINITY;
                }
            }
            const float m_new = metal::max(m_max, row_max);
            tile_alpha = (m_max == -INFINITY) ? 0.0f : metal::exp2(m_max - m_new);
            float row_sum = 0.0f;
            for (uint r = 0; r < 16u; ++r) {
                const float w = (r < k_cnt) ? metal::exp2(scores[r] - m_new) : 0.0f;
                pw[r] = w;
                row_sum += w;
            }
            l_sum = l_sum * tile_alpha + row_sum;
            m_max = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load V[kt : kt+16, 0 : D] into smKV.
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
                const uint r = idx / D;
                const uint d = idx - r * D;
                const uint k_idx = kt + r;
                smKV[r * sm_ld + d] = (k_idx < p.SK)
                    ? v_base[size_t(k_idx) * size_t(p.v_ss) + size_t(d)]
                    : bfloat16_t(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            const uint k_cnt = min(16u, max_k - kt);
            for (uint i = 0; i < n_elem; ++i) {
                acc[i] *= tile_alpha;
            }
            for (uint r = 0; r < k_cnt; ++r) {
                const threadgroup bfloat16_t* vr = smKV + r * sm_ld;
                const float w = pw[r];
                for (uint i = 0; i < n_elem; ++i) {
                    const uint d = i * 32u + lane;
                    if (d < D) acc[i] = metal::fma(w, float(vr[d]), acc[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!valid_q) return;
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint i = 0; i < n_elem; ++i) {
        const uint d = i * 32u + lane;
        if (d < D) o_ptr[d] = bfloat16_t(acc[i] * inv_l);
    }
}
