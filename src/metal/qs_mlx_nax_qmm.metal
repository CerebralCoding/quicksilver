// Exact MLX NAX Q4-G64 & Q2-G64 Quantized Matmul Kernels for Quicksilver
// (`MathOrder.mlx` 0-ULP bit-exact parity with Apple MLX `quantized.cpp`).
// Ported from Apple MLX `quantized.h`, `quantized_nax.h`, and `steel/gemm/nax.h`
// (Copyright (c) 2023-2026 Apple Inc., MIT License).
//
// Self-contained MSL — zero external includes, zero function constants.
// Compiled lazily with `MTLMathModeSafe` (`.precise`).
// Metal 4.0 NAX MPP kernels are guarded by `__METAL_VERSION__ >= 400` so the
// non-NAX QMV/accum kernels still compile cleanly on Metal 3.2 devices.

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

using namespace metal;

#define QS_QMM_CONST static constant constexpr const
#define QS_QMM_PRAGMA_UNROLL _Pragma("clang loop unroll(full)")
#define QS_QMM_PRAGMA_NO_UNROLL _Pragma("clang loop unroll(disable)")

#define QS_QMM_INSTANTIATE(name, func, ...) \
  template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;

///////////////////////////////////////////////////////////////////////////////
// Parameter Structs (exact ABI match with `mlx_nax_qmm.zig`)
///////////////////////////////////////////////////////////////////////////////

struct QsMlxQmmParams {
  int K;
  int N;
  int M;
  int k_partition_size;
  int64_t split_k_partition_stride;
  int swizzle_log;
  int tiles_n;
};

struct QsMlxQmmSplitKAccumParams {
  int k_partitions;
  int ldd;
  int M;
  int _pad;
  int64_t partition_stride;
};

struct QsMlxQuantizeRowsParams {
  int K;
  int M;
};

struct QsMlxQmvParams {
  uint M;
  uint N;
  uint K;
  uint vecs_per_tg;
};

struct QsMlxCopyParams {
  uint64_t count;
};

///////////////////////////////////////////////////////////////////////////////
// 0. Contiguous BF16 Copy (for unaligned x_byte_offset % 8 != 0 in split-K)
///////////////////////////////////////////////////////////////////////////////

kernel void qs_mlx_bf16_copy(
    const device bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    const constant QsMlxCopyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (uint64_t(gid) < p.count) {
    dst[gid] = src[gid];
  }
}

///////////////////////////////////////////////////////////////////////////////
// 1. Split-K Float32 -> BF16 Accumulator (matches MLX `steel_gemm_splitk_accum`)
///////////////////////////////////////////////////////////////////////////////

kernel void qs_mlx_qmm_splitk_accum_bf16_f32(
    const device float* C_split [[buffer(0)]],
    device bfloat* D [[buffer(1)]],
    const constant QsMlxQmmSplitKAccumParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (int(gid.x) >= p.ldd || int(gid.y) >= p.M) {
    return;
  }
  const size_t base = size_t(gid.x) + size_t(gid.y) * size_t(p.ldd);
  D += base;
  C_split += base;

  size_t offset = 0;
  float out = 0.0f;
  for (int i = 0; i < p.k_partitions; i++) {
    out += C_split[offset];
    offset += size_t(p.partition_stride);
  }
  D[0] = static_cast<bfloat>(out);
}

///////////////////////////////////////////////////////////////////////////////
// 2. Vectorized 0-ULP Q4-G64 `affine_qmv_wide` (`quantized.h:1129-1220`)
//    Loads 1 `uint32_t` (8 nibbles) per sub-chunk and 1 `uint4` (8 bf16) per x
//    vector (when 16B-aligned), preserving the exact non-FMA FP32 arithmetic
//    order and `simd_shuffle_down(4, 2, 1)` reduction of Stock MLX.
///////////////////////////////////////////////////////////////////////////////

template <int VECS_PER_TG, bool X_ALIGNED16>
[[kernel]] void qs_q4_g64_mlx_qmv_wide_vec_impl(
    const device bfloat* x [[buffer(0)]],
    const device uint* w_q [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    const constant QsMlxQmvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint NUM_SG = 2u;
  constexpr uint K_LANES = 8u;
  constexpr uint ROWS_PER_SG = 32u / K_LANES; // 4

  const uint k_lane = lane & 7u;
  const uint sg_row = lane >> 3;
  const uint out_row = tgid.y * (ROWS_PER_SG * NUM_SG) + ROWS_PER_SG * sgi + sg_row;
  const uint vec0 = tgid.x * uint(VECS_PER_TG);
  if (vec0 >= p.M) return;

  const uint safe_row = min(out_row, p.N - 1u);
  const size_t in_vec_size_w = size_t(p.K >> 1); // K * 4 / 8 bytes
  const uint ng64 = p.K >> 6;

  const device uchar* wrow = reinterpret_cast<const device uchar*>(w_q) + size_t(safe_row) * in_vec_size_w;
  const device bfloat* srow = scales + size_t(safe_row) * size_t(ng64);
  const device bfloat* brow = biases + size_t(safe_row) * size_t(ng64);

  const device bfloat* xv[VECS_PER_TG];
  QS_QMM_PRAGMA_UNROLL
  for (int v = 0; v < VECS_PER_TG; ++v) {
    xv[v] = x + size_t(min(vec0 + uint(v), p.M - 1u)) * size_t(p.K);
  }

  float result[VECS_PER_TG];
  QS_QMM_PRAGMA_UNROLL
  for (int v = 0; v < VECS_PER_TG; ++v) {
    result[v] = 0.0f;
  }

  for (uint g = k_lane; g < ng64; g += K_LANES) {
    const float scale = float(srow[g]);
    const float bias = float(brow[g]);
    const float sc0 = scale;
    const float sc1 = scale / 16.0f;

    QS_QMM_PRAGMA_UNROLL
    for (uint sc = 0u; sc < 8u; ++sc) {
      const uint k0 = g * 64u + sc * 8u;
      // k0 is a multiple of 8 -> k0/2 is a multiple of 4 bytes (uint32_t aligned).
      const uint w32 = *(const device uint*)(wrow + size_t(k0 >> 1));
      const uchar b0 = uchar(w32);
      const uchar b1 = uchar(w32 >> 8);
      const uchar b2 = uchar(w32 >> 16);
      const uchar b3 = uchar(w32 >> 24);
      float w_dq[8];
      w_dq[0] = sc0 * float(b0 & 0x0fu) + bias;
      w_dq[1] = sc1 * float(b0 & 0xf0u) + bias;
      w_dq[2] = sc0 * float(b1 & 0x0fu) + bias;
      w_dq[3] = sc1 * float(b1 & 0xf0u) + bias;
      w_dq[4] = sc0 * float(b2 & 0x0fu) + bias;
      w_dq[5] = sc1 * float(b2 & 0xf0u) + bias;
      w_dq[6] = sc0 * float(b3 & 0x0fu) + bias;
      w_dq[7] = sc1 * float(b3 & 0xf0u) + bias;

      QS_QMM_PRAGMA_UNROLL
      for (int v = 0; v < VECS_PER_TG; ++v) {
        const device bfloat* xc = xv[v] + size_t(k0);
        float acc = 0.0f;
        if constexpr (X_ALIGNED16) {
          const uint4 xv4 = *(const device uint4*)xc;
          const vec<bfloat, 4> x0 = as_type<vec<bfloat, 4>>(xv4.xy);
          const vec<bfloat, 4> x1 = as_type<vec<bfloat, 4>>(xv4.zw);
          acc += float(x0[0]) * w_dq[0];
          acc += float(x0[1]) * w_dq[1];
          acc += float(x0[2]) * w_dq[2];
          acc += float(x0[3]) * w_dq[3];
          acc += float(x1[0]) * w_dq[4];
          acc += float(x1[1]) * w_dq[5];
          acc += float(x1[2]) * w_dq[6];
          acc += float(x1[3]) * w_dq[7];
        } else {
          QS_QMM_PRAGMA_UNROLL
          for (int i = 0; i < 8; ++i) {
            acc += float(xc[i]) * w_dq[i];
          }
        }
        result[v] += acc;
      }
    }
  }

  QS_QMM_PRAGMA_UNROLL
  for (int v = 0; v < VECS_PER_TG; ++v) {
    result[v] += simd_shuffle_down(result[v], 4);
    result[v] += simd_shuffle_down(result[v], 2);
    result[v] += simd_shuffle_down(result[v], 1);
  }

  if (k_lane == 0u && out_row < p.N) {
    QS_QMM_PRAGMA_UNROLL
    for (int v = 0; v < VECS_PER_TG; ++v) {
      if (vec0 + uint(v) < p.M) {
        y[size_t(vec0 + uint(v)) * size_t(p.N) + size_t(out_row)] = static_cast<bfloat>(result[v]);
      }
    }
  }
}

QS_QMM_INSTANTIATE("qs_q4_g64_mlx_qmv_wide_vec_nv2_bf16", qs_q4_g64_mlx_qmv_wide_vec_impl, 2, true)
QS_QMM_INSTANTIATE("qs_q4_g64_mlx_qmv_wide_vec_nv3_bf16", qs_q4_g64_mlx_qmv_wide_vec_impl, 3, true)
QS_QMM_INSTANTIATE("qs_q4_g64_mlx_qmv_wide_vec_nv4_bf16", qs_q4_g64_mlx_qmv_wide_vec_impl, 4, true)
QS_QMM_INSTANTIATE("qs_q4_g64_mlx_qmv_wide_vec_nv5_bf16", qs_q4_g64_mlx_qmv_wide_vec_impl, 5, true)
QS_QMM_INSTANTIATE("qs_q4_g64_mlx_qmv_wide_vec_nv6_bf16", qs_q4_g64_mlx_qmv_wide_vec_impl, 6, true)
QS_QMM_INSTANTIATE("qs_q4_g64_mlx_qmv_wide_vec_nv7_bf16", qs_q4_g64_mlx_qmv_wide_vec_impl, 7, true)
QS_QMM_INSTANTIATE("qs_q4_g64_mlx_qmv_wide_vec_nv8_bf16", qs_q4_g64_mlx_qmv_wide_vec_impl, 8, true)
QS_QMM_INSTANTIATE("qs_q4_g64_mlx_qmv_wide_u32_nv8_bf16", qs_q4_g64_mlx_qmv_wide_vec_impl, 8, false)

///////////////////////////////////////////////////////////////////////////////
// 3. Exact 0-ULP Q2-G64 `affine_qmv_fast` & `affine_qmv_wide`
//    Matches Stock MLX `quantized.h:851-962` (`qmv_fast_impl<bfloat, 64, 2>`)
//    and `quantized.h:1129-1220` (`qmv_wide_impl<bfloat, 64, 2, nv, 8>`).
///////////////////////////////////////////////////////////////////////////////

inline float qs_mlx_q2_load_vec16(const device bfloat* xp, thread float* x_thread) {
  float sum = 0.0f;
  if ((reinterpret_cast<ulong>(xp) & 15ul) == 0ul) {
    const uint4 v0 = *(const device uint4*)(xp);
    const uint4 v1 = *(const device uint4*)(xp + 8);
    const vec<bfloat, 4> q[4] = {
      as_type<vec<bfloat, 4>>(v0.xy),
      as_type<vec<bfloat, 4>>(v0.zw),
      as_type<vec<bfloat, 4>>(v1.xy),
      as_type<vec<bfloat, 4>>(v1.zw),
    };
    QS_QMM_PRAGMA_UNROLL
    for (int qi = 0; qi < 4; ++qi) {
      const int i = qi * 4;
      const float x0 = float(q[qi][0]);
      const float x1 = float(q[qi][1]);
      const float x2 = float(q[qi][2]);
      const float x3 = float(q[qi][3]);
      sum += x0 + x1 + x2 + x3;
      x_thread[i + 0] = x0;
      x_thread[i + 1] = x1 / 4.0f;
      x_thread[i + 2] = x2 / 16.0f;
      x_thread[i + 3] = x3 / 64.0f;
    }
  } else {
    QS_QMM_PRAGMA_UNROLL
    for (int i = 0; i < 16; i += 4) {
      const float x0 = float(xp[i + 0]);
      const float x1 = float(xp[i + 1]);
      const float x2 = float(xp[i + 2]);
      const float x3 = float(xp[i + 3]);
      sum += x0 + x1 + x2 + x3;
      x_thread[i + 0] = x0;
      x_thread[i + 1] = x1 / 4.0f;
      x_thread[i + 2] = x2 / 16.0f;
      x_thread[i + 3] = x3 / 64.0f;
    }
  }
  return sum;
}

inline float qs_mlx_q2_qdot16(
    const device uchar* wl,
    const thread float* x_thread,
    float scale,
    float bias,
    float sum) {
  const uint w32 = *(const device uint*)wl;
  float accum = 0.0f;
  QS_QMM_PRAGMA_UNROLL
  for (int i = 0; i < 4; ++i) {
    const uchar wb = uchar(w32 >> (8 * i));
    accum += (x_thread[4 * i + 0] * float(wb & 0x03u) +
              x_thread[4 * i + 1] * float(wb & 0x0cu) +
              x_thread[4 * i + 2] * float(wb & 0x30u) +
              x_thread[4 * i + 3] * float(wb & 0xc0u));
  }
  return scale * accum + sum * bias;
}

kernel void qs_q2_g64_mlx_qmv_fast_bf16(
    const device bfloat* x [[buffer(0)]],
    const device uint* w_q [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    const constant QsMlxQmvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint NUM_SG = 2u;
  constexpr uint ROWS_PER_SG = 4u;
  constexpr uint VPT = 16u;       // pack_factor<2, 32>() * 1 = 16
  constexpr uint BLOCK_SIZE = 512u; // 16 * 32
  constexpr uint SCALE_STEP = 4u;   // 64 / 16

  const uint m = tgid.x;
  const uint out_row = tgid.y * (NUM_SG * ROWS_PER_SG) + sgi * ROWS_PER_SG;
  if (m >= p.M || out_row >= p.N) return;

  const uint last_row = min(ROWS_PER_SG - 1u, p.N - 1u - out_row);
  const size_t in_vec_size_w = size_t(p.K >> 2); // K * 2 / 8 bytes per weight row
  const size_t in_vec_size_g = size_t(p.K >> 6); // K / 64

  const device uchar* ws = reinterpret_cast<const device uchar*>(w_q) +
                           size_t(out_row) * in_vec_size_w + size_t(lane) * 4ul;
  const device bfloat* sl_base = scales + size_t(out_row) * in_vec_size_g + size_t(lane / SCALE_STEP);
  const device bfloat* bl_base = biases + size_t(out_row) * in_vec_size_g + size_t(lane / SCALE_STEP);
  const device bfloat* xp = x + size_t(m) * size_t(p.K) + size_t(lane) * size_t(VPT);
  device bfloat* yp = y + size_t(m) * size_t(p.N) + size_t(out_row);

  float x_thread[16];
  float result[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

  const uint aligned_end = (p.K / BLOCK_SIZE) * BLOCK_SIZE;
  for (uint k = 0u; k < aligned_end; k += BLOCK_SIZE) {
    const float sum = qs_mlx_q2_load_vec16(xp, x_thread);
    QS_QMM_PRAGMA_UNROLL
    for (uint row = 0u; row < ROWS_PER_SG; ++row) {
      const uint src = min(row, last_row);
      const device uchar* wl = ws + size_t(src) * in_vec_size_w;
      const float s = float(sl_base[size_t(src) * in_vec_size_g]);
      const float b = float(bl_base[size_t(src) * in_vec_size_g]);
      result[row] += qs_mlx_q2_qdot16(wl, x_thread, s, b, sum);
    }
    ws += 128ul;    // BLOCK_SIZE / 4 bytes
    sl_base += 8ul; // BLOCK_SIZE / 64
    bl_base += 8ul;
    xp += BLOCK_SIZE;
  }

  if (aligned_end < p.K) {
    if (aligned_end + lane * VPT < p.K) {
      const float sum = qs_mlx_q2_load_vec16(xp, x_thread);
      QS_QMM_PRAGMA_UNROLL
      for (uint row = 0u; row < ROWS_PER_SG; ++row) {
        const uint src = min(row, last_row);
        const device uchar* wl = ws + size_t(src) * in_vec_size_w;
        const float s = float(sl_base[size_t(src) * in_vec_size_g]);
        const float b = float(bl_base[size_t(src) * in_vec_size_g]);
        result[row] += qs_mlx_q2_qdot16(wl, x_thread, s, b, sum);
      }
    }
  }

  QS_QMM_PRAGMA_UNROLL
  for (uint row = 0u; row < ROWS_PER_SG; ++row) {
    const float total = simd_sum(result[row]);
    if (lane == 0u && row <= last_row) {
      yp[row] = static_cast<bfloat>(total);
    }
  }
}

template <int VECS_PER_TG, bool X_ALIGNED16>
[[kernel]] void qs_q2_g64_mlx_qmv_wide_impl(
    const device bfloat* x [[buffer(0)]],
    const device uint* w_q [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    const constant QsMlxQmvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint NUM_SG = 2u;
  constexpr uint K_LANES = 8u;
  constexpr uint ROWS_PER_SG = 32u / K_LANES; // 4

  const uint k_lane = lane & 7u;
  const uint sg_row = lane >> 3;
  const uint out_row = tgid.y * (ROWS_PER_SG * NUM_SG) + ROWS_PER_SG * sgi + sg_row;
  const uint vec0 = tgid.x * uint(VECS_PER_TG);
  if (vec0 >= p.M) return;

  const uint safe_row = min(out_row, p.N - 1u);
  const size_t in_vec_size_w = size_t(p.K >> 2); // K * 2 / 8 bytes
  const uint ng64 = p.K >> 6;

  const device uchar* wrow = reinterpret_cast<const device uchar*>(w_q) + size_t(safe_row) * in_vec_size_w;
  const device bfloat* srow = scales + size_t(safe_row) * size_t(ng64);
  const device bfloat* brow = biases + size_t(safe_row) * size_t(ng64);

  const device bfloat* xv[VECS_PER_TG];
  QS_QMM_PRAGMA_UNROLL
  for (int v = 0; v < VECS_PER_TG; ++v) {
    xv[v] = x + size_t(min(vec0 + uint(v), p.M - 1u)) * size_t(p.K);
  }

  float result[VECS_PER_TG];
  QS_QMM_PRAGMA_UNROLL
  for (int v = 0; v < VECS_PER_TG; ++v) {
    result[v] = 0.0f;
  }

  for (uint g = k_lane; g < ng64; g += K_LANES) {
    const float scale = float(srow[g]);
    const float bias = float(brow[g]);
    const float sc0 = scale;
    const float sc1 = scale / 4.0f;
    const float sc2 = scale / 16.0f;
    const float sc3 = scale / 64.0f;

    QS_QMM_PRAGMA_UNROLL
    for (uint sc = 0u; sc < 8u; ++sc) {
      const uint k0 = g * 64u + sc * 8u;
      // k0 is a multiple of 8 -> k0/4 is a multiple of 2 bytes (ushort aligned).
      const ushort w16 = *(const device ushort*)(wrow + size_t(k0 >> 2));
      const uchar b0 = uchar(w16);
      const uchar b1 = uchar(w16 >> 8);
      float w_dq[8];
      w_dq[0] = sc0 * float(b0 & 0x03u) + bias;
      w_dq[1] = sc1 * float(b0 & 0x0cu) + bias;
      w_dq[2] = sc2 * float(b0 & 0x30u) + bias;
      w_dq[3] = sc3 * float(b0 & 0xc0u) + bias;
      w_dq[4] = sc0 * float(b1 & 0x03u) + bias;
      w_dq[5] = sc1 * float(b1 & 0x0cu) + bias;
      w_dq[6] = sc2 * float(b1 & 0x30u) + bias;
      w_dq[7] = sc3 * float(b1 & 0xc0u) + bias;

      QS_QMM_PRAGMA_UNROLL
      for (int v = 0; v < VECS_PER_TG; ++v) {
        const device bfloat* xc = xv[v] + size_t(k0);
        float acc = 0.0f;
        if constexpr (X_ALIGNED16) {
          const uint4 xv4 = *(const device uint4*)xc;
          const vec<bfloat, 4> x0 = as_type<vec<bfloat, 4>>(xv4.xy);
          const vec<bfloat, 4> x1 = as_type<vec<bfloat, 4>>(xv4.zw);
          acc += float(x0[0]) * w_dq[0];
          acc += float(x0[1]) * w_dq[1];
          acc += float(x0[2]) * w_dq[2];
          acc += float(x0[3]) * w_dq[3];
          acc += float(x1[0]) * w_dq[4];
          acc += float(x1[1]) * w_dq[5];
          acc += float(x1[2]) * w_dq[6];
          acc += float(x1[3]) * w_dq[7];
        } else {
          QS_QMM_PRAGMA_UNROLL
          for (int i = 0; i < 8; ++i) {
            acc += float(xc[i]) * w_dq[i];
          }
        }
        result[v] += acc;
      }
    }
  }

  QS_QMM_PRAGMA_UNROLL
  for (int v = 0; v < VECS_PER_TG; ++v) {
    result[v] += simd_shuffle_down(result[v], 4);
    result[v] += simd_shuffle_down(result[v], 2);
    result[v] += simd_shuffle_down(result[v], 1);
  }

  if (k_lane == 0u && out_row < p.N) {
    QS_QMM_PRAGMA_UNROLL
    for (int v = 0; v < VECS_PER_TG; ++v) {
      if (vec0 + uint(v) < p.M) {
        y[size_t(vec0 + uint(v)) * size_t(p.N) + size_t(out_row)] = static_cast<bfloat>(result[v]);
      }
    }
  }
}

QS_QMM_INSTANTIATE("qs_q2_g64_mlx_qmv_wide_nv2_bf16", qs_q2_g64_mlx_qmv_wide_impl, 2, true)
QS_QMM_INSTANTIATE("qs_q2_g64_mlx_qmv_wide_nv3_bf16", qs_q2_g64_mlx_qmv_wide_impl, 3, true)
QS_QMM_INSTANTIATE("qs_q2_g64_mlx_qmv_wide_nv4_bf16", qs_q2_g64_mlx_qmv_wide_impl, 4, true)
QS_QMM_INSTANTIATE("qs_q2_g64_mlx_qmv_wide_nv5_bf16", qs_q2_g64_mlx_qmv_wide_impl, 5, true)
QS_QMM_INSTANTIATE("qs_q2_g64_mlx_qmv_wide_nv6_bf16", qs_q2_g64_mlx_qmv_wide_impl, 6, true)
QS_QMM_INSTANTIATE("qs_q2_g64_mlx_qmv_wide_nv7_bf16", qs_q2_g64_mlx_qmv_wide_impl, 7, true)
QS_QMM_INSTANTIATE("qs_q2_g64_mlx_qmv_wide_nv8_bf16", qs_q2_g64_mlx_qmv_wide_impl, 8, true)
QS_QMM_INSTANTIATE("qs_q2_g64_mlx_qmv_wide_u16_nv8_bf16", qs_q2_g64_mlx_qmv_wide_impl, 8, false)

///////////////////////////////////////////////////////////////////////////////
// 3b. Exact 0-ULP Q4-G64 `affine_qmv_fast`, Q4/Q2 general `affine_qmv`, and
//     Q4/Q2 `affine_qmv_quad` (D=64, D=128) matching Stock MLX `quantized.h`.
///////////////////////////////////////////////////////////////////////////////

template <int VPT, int BITS>
inline float qs_mlx_load_vec(const device bfloat* xp, thread float* x_thread) {
  float sum = 0.0f;
  if constexpr (VPT == 16) {
    if ((reinterpret_cast<ulong>(xp) & 15ul) == 0ul) {
      const uint4 v0 = *(const device uint4*)(xp);
      const uint4 v1 = *(const device uint4*)(xp + 8);
      const vec<bfloat, 4> q[4] = {
        as_type<vec<bfloat, 4>>(v0.xy),
        as_type<vec<bfloat, 4>>(v0.zw),
        as_type<vec<bfloat, 4>>(v1.xy),
        as_type<vec<bfloat, 4>>(v1.zw),
      };
      QS_QMM_PRAGMA_UNROLL
      for (int qi = 0; qi < 4; ++qi) {
        const int i = qi * 4;
        const float x0 = float(q[qi][0]);
        const float x1 = float(q[qi][1]);
        const float x2 = float(q[qi][2]);
        const float x3 = float(q[qi][3]);
        sum += x0 + x1 + x2 + x3;
        x_thread[i + 0] = x0;
        if constexpr (BITS == 2) {
          x_thread[i + 1] = x1 / 4.0f;
          x_thread[i + 2] = x2 / 16.0f;
          x_thread[i + 3] = x3 / 64.0f;
        } else {
          x_thread[i + 1] = x1 / 16.0f;
          x_thread[i + 2] = x2 / 256.0f;
          x_thread[i + 3] = x3 / 4096.0f;
        }
      }
      return sum;
    }
  }
  QS_QMM_PRAGMA_UNROLL
  for (int i = 0; i < VPT; i += 4) {
    const float x0 = float(xp[i + 0]);
    const float x1 = float(xp[i + 1]);
    const float x2 = float(xp[i + 2]);
    const float x3 = float(xp[i + 3]);
    sum += x0 + x1 + x2 + x3;
    x_thread[i + 0] = x0;
    if constexpr (BITS == 2) {
      x_thread[i + 1] = x1 / 4.0f;
      x_thread[i + 2] = x2 / 16.0f;
      x_thread[i + 3] = x3 / 64.0f;
    } else {
      x_thread[i + 1] = x1 / 16.0f;
      x_thread[i + 2] = x2 / 256.0f;
      x_thread[i + 3] = x3 / 4096.0f;
    }
  }
  return sum;
}

template <int VPT, int BITS>
inline float qs_mlx_load_vec_safe(const device bfloat* xp, thread float* x_thread, int rem) {
  float sum = 0.0f;
  for (int i = 0; i < rem; i += 4) {
    const float x0 = float(xp[i + 0]);
    const float x1 = float(xp[i + 1]);
    const float x2 = float(xp[i + 2]);
    const float x3 = float(xp[i + 3]);
    sum += x0 + x1 + x2 + x3;
    x_thread[i + 0] = x0;
    if constexpr (BITS == 2) {
      x_thread[i + 1] = x1 / 4.0f;
      x_thread[i + 2] = x2 / 16.0f;
      x_thread[i + 3] = x3 / 64.0f;
    } else {
      x_thread[i + 1] = x1 / 16.0f;
      x_thread[i + 2] = x2 / 256.0f;
      x_thread[i + 3] = x3 / 4096.0f;
    }
  }
  for (int i = rem; i < VPT; ++i) {
    x_thread[i] = 0.0f;
  }
  return sum;
}

template <int VPT, int BITS>
inline float qs_mlx_qdot(
    const device uchar* wl,
    const thread float* x_thread,
    float scale,
    float bias,
    float sum) {
  float accum = 0.0f;
  if constexpr (BITS == 2) {
    if constexpr (VPT == 16) {
      if ((reinterpret_cast<ulong>(wl) & 3ul) == 0ul) {
        const uint w32 = *(const device uint*)wl;
        QS_QMM_PRAGMA_UNROLL
        for (int i = 0; i < 4; ++i) {
          const uchar wb = uchar(w32 >> (8 * i));
          accum += (x_thread[4 * i + 0] * float(wb & 0x03u) +
                    x_thread[4 * i + 1] * float(wb & 0x0cu) +
                    x_thread[4 * i + 2] * float(wb & 0x30u) +
                    x_thread[4 * i + 3] * float(wb & 0xc0u));
        }
        return scale * accum + sum * bias;
      }
    }
    QS_QMM_PRAGMA_UNROLL
    for (int i = 0; i < (VPT / 4); ++i) {
      const uchar wb = wl[i];
      accum += (x_thread[4 * i + 0] * float(wb & 0x03u) +
                x_thread[4 * i + 1] * float(wb & 0x0cu) +
                x_thread[4 * i + 2] * float(wb & 0x30u) +
                x_thread[4 * i + 3] * float(wb & 0xc0u));
    }
  } else {
    if constexpr (VPT == 16) {
      if ((reinterpret_cast<ulong>(wl) & 7ul) == 0ul) {
        const uint2 w2 = *(const device uint2*)wl;
        const ushort wv[4] = {
          ushort(w2.x & 0xffffu),
          ushort(w2.x >> 16),
          ushort(w2.y & 0xffffu),
          ushort(w2.y >> 16),
        };
        QS_QMM_PRAGMA_UNROLL
        for (int i = 0; i < 4; ++i) {
          accum += (x_thread[4 * i + 0] * float(wv[i] & 0x000fu) +
                    x_thread[4 * i + 1] * float(wv[i] & 0x00f0u) +
                    x_thread[4 * i + 2] * float(wv[i] & 0x0f00u) +
                    x_thread[4 * i + 3] * float(wv[i] & 0xf000u));
        }
        return scale * accum + sum * bias;
      }
    }
    const device ushort* ws = (const device ushort*)wl;
    QS_QMM_PRAGMA_UNROLL
    for (int i = 0; i < (VPT / 4); ++i) {
      const ushort wv = ws[i];
      accum += (x_thread[4 * i + 0] * float(wv & 0x000fu) +
                x_thread[4 * i + 1] * float(wv & 0x00f0u) +
                x_thread[4 * i + 2] * float(wv & 0x0f00u) +
                x_thread[4 * i + 3] * float(wv & 0xf000u));
    }
  }
  return scale * accum + sum * bias;
}

template <int VPT, int BITS>
inline float qs_mlx_qdot_safe(
    const device uchar* wl,
    const thread float* x_thread,
    float scale,
    float bias,
    float sum,
    int rem) {
  float accum = 0.0f;
  if constexpr (BITS == 2) {
    for (int i = 0; i < (rem / 4); ++i) {
      const uchar wb = wl[i];
      accum += (x_thread[4 * i + 0] * float(wb & 0x03u) +
                x_thread[4 * i + 1] * float(wb & 0x0cu) +
                x_thread[4 * i + 2] * float(wb & 0x30u) +
                x_thread[4 * i + 3] * float(wb & 0xc0u));
    }
  } else {
    const device ushort* ws = (const device ushort*)wl;
    for (int i = 0; i < (rem / 4); ++i) {
      const ushort wv = ws[i];
      accum += (x_thread[4 * i + 0] * float(wv & 0x000fu) +
                x_thread[4 * i + 1] * float(wv & 0x00f0u) +
                x_thread[4 * i + 2] * float(wv & 0x0f00u) +
                x_thread[4 * i + 3] * float(wv & 0xf000u));
    }
  }
  return scale * accum + sum * bias;
}

kernel void qs_q4_g64_mlx_qmv_fast_bf16(
    const device bfloat* x [[buffer(0)]],
    const device uint* w_q [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    const constant QsMlxQmvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint NUM_SG = 2u;
  constexpr uint ROWS_PER_SG = 4u;
  constexpr int VPT = 16;
  constexpr uint BLOCK_SIZE = 512u;
  constexpr uint SCALE_STEP = 4u;

  const uint m = tgid.x;
  const uint out_row = tgid.y * (NUM_SG * ROWS_PER_SG) + sgi * ROWS_PER_SG;
  if (m >= p.M || out_row >= p.N) return;

  const uint last_row = min(ROWS_PER_SG - 1u, p.N - 1u - out_row);
  const size_t in_vec_size_w = size_t(p.K >> 1);
  const size_t in_vec_size_g = size_t(p.K >> 6);

  const device uchar* ws = reinterpret_cast<const device uchar*>(w_q) +
                           size_t(out_row) * in_vec_size_w + size_t(lane) * 8ul;
  const device bfloat* sl_base = scales + size_t(out_row) * in_vec_size_g + size_t(lane / SCALE_STEP);
  const device bfloat* bl_base = biases + size_t(out_row) * in_vec_size_g + size_t(lane / SCALE_STEP);
  const device bfloat* xp = x + size_t(m) * size_t(p.K) + size_t(lane) * size_t(VPT);
  device bfloat* yp = y + size_t(m) * size_t(p.N) + size_t(out_row);

  float x_thread[VPT];
  float result[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

  const uint aligned_end = (p.K / BLOCK_SIZE) * BLOCK_SIZE;
  for (uint k = 0u; k < aligned_end; k += BLOCK_SIZE) {
    const float sum = qs_mlx_load_vec<VPT, 4>(xp, x_thread);
    QS_QMM_PRAGMA_UNROLL
    for (uint row = 0u; row < ROWS_PER_SG; ++row) {
      const uint src = min(row, last_row);
      const device uchar* wl = ws + size_t(src) * in_vec_size_w;
      const float s = float(sl_base[size_t(src) * in_vec_size_g]);
      const float b = float(bl_base[size_t(src) * in_vec_size_g]);
      result[row] += qs_mlx_qdot<VPT, 4>(wl, x_thread, s, b, sum);
    }
    ws += 256ul;
    sl_base += 8ul;
    bl_base += 8ul;
    xp += BLOCK_SIZE;
  }

  if (aligned_end < p.K) {
    if (aligned_end + lane * uint(VPT) < p.K) {
      const float sum = qs_mlx_load_vec<VPT, 4>(xp, x_thread);
      QS_QMM_PRAGMA_UNROLL
      for (uint row = 0u; row < ROWS_PER_SG; ++row) {
        const uint src = min(row, last_row);
        const device uchar* wl = ws + size_t(src) * in_vec_size_w;
        const float s = float(sl_base[size_t(src) * in_vec_size_g]);
        const float b = float(bl_base[size_t(src) * in_vec_size_g]);
        result[row] += qs_mlx_qdot<VPT, 4>(wl, x_thread, s, b, sum);
      }
    }
  }

  QS_QMM_PRAGMA_UNROLL
  for (uint row = 0u; row < ROWS_PER_SG; ++row) {
    const float total = simd_sum(result[row]);
    if (lane == 0u && row <= last_row) {
      yp[row] = static_cast<bfloat>(total);
    }
  }
}

template <int BITS>
[[kernel]] void qs_mlx_qmv_general_impl(
    const device bfloat* x [[buffer(0)]],
    const device uint* w_q [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    const constant QsMlxQmvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int NUM_SG = 2;
  constexpr int ROWS_PER_SG = 4;
  constexpr int PACK_FACTOR = 32 / BITS; // 8 (Q4) or 16 (Q2)
  constexpr int BYTES_PER_PACK = 4;
  constexpr int VPT = PACK_FACTOR;       // packs_per_thread = 1
  constexpr int BLOCK_SIZE = VPT * 32;   // 256 (Q4) or 512 (Q2)
  constexpr int SCALE_STEP = 64 / VPT;   // 8 (Q4) or 4 (Q2)

  const int m = int(tgid.x);
  const int in_vec_size = int(p.K);
  const int out_vec_size = int(p.N);
  const int out_row = int(tgid.y) * (NUM_SG * ROWS_PER_SG) + int(sgi) * ROWS_PER_SG;
  if (m >= int(p.M) || out_row >= out_vec_size) return;

  const size_t in_vec_size_w = size_t(in_vec_size) * BYTES_PER_PACK / PACK_FACTOR;
  const size_t in_vec_size_g = size_t(in_vec_size / 64);

  const device uchar* ws = reinterpret_cast<const device uchar*>(w_q);
  float x_thread[VPT];
  float result[ROWS_PER_SG] = { 0.0f, 0.0f, 0.0f, 0.0f };

  if (out_vec_size < (NUM_SG * ROWS_PER_SG)) {
    ws += size_t(out_row) * in_vec_size_w + size_t(lane) * BYTES_PER_PACK;
    scales += size_t(out_row) * in_vec_size_g + size_t(lane / SCALE_STEP);
    biases += size_t(out_row) * in_vec_size_g + size_t(lane / SCALE_STEP);
    x += size_t(m) * size_t(in_vec_size) + size_t(lane) * VPT;
    y += size_t(m) * size_t(out_vec_size) + size_t(out_row);

    int k = 0;
    for (; k < in_vec_size - BLOCK_SIZE; k += BLOCK_SIZE) {
      const float sum = qs_mlx_load_vec<VPT, BITS>(x, x_thread);
      for (int row = 0; row < ROWS_PER_SG && out_row + row < out_vec_size; ++row) {
        const device uchar* wl = ws + size_t(row) * in_vec_size_w;
        const float s = float(scales[size_t(row) * in_vec_size_g]);
        const float b = float(biases[size_t(row) * in_vec_size_g]);
        result[row] += qs_mlx_qdot<VPT, BITS>(wl, x_thread, s, b, sum);
      }
      ws += size_t(BLOCK_SIZE) * BYTES_PER_PACK / PACK_FACTOR;
      scales += BLOCK_SIZE / 64;
      biases += BLOCK_SIZE / 64;
      x += BLOCK_SIZE;
    }
    const int remaining = clamp(in_vec_size - k - int(lane) * VPT, 0, VPT);
    if (remaining > 0) {
      const float sum = qs_mlx_load_vec_safe<VPT, BITS>(x, x_thread, remaining);
      for (int row = 0; row < ROWS_PER_SG && out_row + row < out_vec_size; ++row) {
        const device uchar* wl = ws + size_t(row) * in_vec_size_w;
        const float s = float(scales[size_t(row) * in_vec_size_g]);
        const float b = float(biases[size_t(row) * in_vec_size_g]);
        result[row] += qs_mlx_qdot_safe<VPT, BITS>(wl, x_thread, s, b, sum, remaining);
      }
    }
    for (int row = 0; row < ROWS_PER_SG && out_row + row < out_vec_size; ++row) {
      result[row] = simd_sum(result[row]);
      if (lane == 0u) {
        y[row] = static_cast<bfloat>(result[row]);
      }
    }
  } else {
    const int used_out_row = min(out_vec_size - ROWS_PER_SG, out_row);
    ws += size_t(used_out_row) * in_vec_size_w + size_t(lane) * BYTES_PER_PACK;
    scales += size_t(used_out_row) * in_vec_size_g + size_t(lane / SCALE_STEP);
    biases += size_t(used_out_row) * in_vec_size_g + size_t(lane / SCALE_STEP);
    x += size_t(m) * size_t(in_vec_size) + size_t(lane) * VPT;
    y += size_t(m) * size_t(out_vec_size) + size_t(used_out_row);

    int k = 0;
    for (; k < in_vec_size - BLOCK_SIZE; k += BLOCK_SIZE) {
      const float sum = qs_mlx_load_vec<VPT, BITS>(x, x_thread);
      QS_QMM_PRAGMA_UNROLL
      for (int row = 0; row < ROWS_PER_SG; ++row) {
        const device uchar* wl = ws + size_t(row) * in_vec_size_w;
        const float s = float(scales[size_t(row) * in_vec_size_g]);
        const float b = float(biases[size_t(row) * in_vec_size_g]);
        result[row] += qs_mlx_qdot<VPT, BITS>(wl, x_thread, s, b, sum);
      }
      ws += size_t(BLOCK_SIZE) * BYTES_PER_PACK / PACK_FACTOR;
      scales += BLOCK_SIZE / 64;
      biases += BLOCK_SIZE / 64;
      x += BLOCK_SIZE;
    }
    const int remaining = clamp(in_vec_size - k - int(lane) * VPT, 0, VPT);
    if (remaining > 0) {
      const float sum = qs_mlx_load_vec_safe<VPT, BITS>(x, x_thread, remaining);
      QS_QMM_PRAGMA_UNROLL
      for (int row = 0; row < ROWS_PER_SG; ++row) {
        const device uchar* wl = ws + size_t(row) * in_vec_size_w;
        const float s = float(scales[size_t(row) * in_vec_size_g]);
        const float b = float(biases[size_t(row) * in_vec_size_g]);
        result[row] += qs_mlx_qdot_safe<VPT, BITS>(wl, x_thread, s, b, sum, remaining);
      }
    }
    QS_QMM_PRAGMA_UNROLL
    for (int row = 0; row < ROWS_PER_SG; ++row) {
      result[row] = simd_sum(result[row]);
      if (lane == 0u) {
        y[row] = static_cast<bfloat>(result[row]);
      }
    }
  }
}

template <int BITS, int D>
[[kernel]] void qs_mlx_qmv_quad_impl(
    const device bfloat* x [[buffer(0)]],
    const device uint* w_q [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    const constant QsMlxQmvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint quad_gid [[quadgroup_index_in_threadgroup]],
    uint quad_lid [[thread_index_in_quadgroup]]) {
  constexpr int QUADS_PER_SIMD = 8;
  constexpr int PACK_FACTOR = 32 / BITS;
  constexpr int VPT = D / 4;
  constexpr int PACKS_PER_THREAD = VPT / PACK_FACTOR;
  constexpr int SCALE_STEP = 64 / VPT;
  constexpr int RESULTS_PER_QUAD = 8;

  const int m = int(tgid.x);
  const int in_vec_size = int(p.K);
  const int out_vec_size = int(p.N);
  if (m >= int(p.M)) return;

  const int out_row = int(tgid.y) * QUADS_PER_SIMD * RESULTS_PER_QUAD + int(quad_gid);
  const size_t in_vec_size_w = size_t(in_vec_size / PACK_FACTOR);
  const size_t in_vec_size_g = size_t(in_vec_size / 64);

  const device uint* w_base = w_q + size_t(out_row) * in_vec_size_w + size_t(quad_lid) * PACKS_PER_THREAD;
  const device bfloat* s_base = scales + size_t(out_row) * in_vec_size_g + size_t(quad_lid / SCALE_STEP);
  const device bfloat* b_base = biases + size_t(out_row) * in_vec_size_g + size_t(quad_lid / SCALE_STEP);
  const device bfloat* xp = x + size_t(m) * size_t(in_vec_size) + size_t(quad_lid) * VPT;
  device bfloat* yp = y + size_t(m) * size_t(out_vec_size) + size_t(out_row);

  float x_thread[VPT];
  float result[RESULTS_PER_QUAD] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

  const float sum = qs_mlx_load_vec<VPT, BITS>(xp, x_thread);
  for (int row = 0; row < RESULTS_PER_QUAD; ++row) {
    if (row * QUADS_PER_SIMD + out_row < out_vec_size) {
      const device uchar* wl = reinterpret_cast<const device uchar*>(
          w_base + size_t(row) * in_vec_size_w * QUADS_PER_SIMD);
      const float s = float(s_base[size_t(row) * in_vec_size_g * QUADS_PER_SIMD]);
      const float b = float(b_base[size_t(row) * in_vec_size_g * QUADS_PER_SIMD]);
      result[row] += qs_mlx_qdot<VPT, BITS>(wl, x_thread, s, b, sum);
    }
  }
  for (int row = 0; row < RESULTS_PER_QUAD; ++row) {
    result[row] = quad_sum(result[row]);
    if (quad_lid == 0u && row * QUADS_PER_SIMD + out_row < out_vec_size) {
      yp[row * QUADS_PER_SIMD] = static_cast<bfloat>(result[row]);
    }
  }
}

QS_QMM_INSTANTIATE("qs_q4_g64_mlx_qmv_general_bf16", qs_mlx_qmv_general_impl, 4)
QS_QMM_INSTANTIATE("qs_q2_g64_mlx_qmv_general_bf16", qs_mlx_qmv_general_impl, 2)
QS_QMM_INSTANTIATE("qs_q4_g64_mlx_qmv_quad_d64_bf16", qs_mlx_qmv_quad_impl, 4, 64)
QS_QMM_INSTANTIATE("qs_q4_g64_mlx_qmv_quad_d128_bf16", qs_mlx_qmv_quad_impl, 4, 128)
QS_QMM_INSTANTIATE("qs_q2_g64_mlx_qmv_quad_d64_bf16", qs_mlx_qmv_quad_impl, 2, 64)
QS_QMM_INSTANTIATE("qs_q2_g64_mlx_qmv_quad_d128_bf16", qs_mlx_qmv_quad_impl, 2, 128)

///////////////////////////////////////////////////////////////////////////////
// 4. Metal 4.0 NAX Quantized Matmul Primitives & Kernels
//    Verbatim port of Apple MLX `steel/gemm/nax.h` + `quantized_nax.h`:
//      - `affine_qmm_t_nax` (staged WM=4, WN=1 + TGP WM=2, WN=2) for Q4 & Q2
//      - `affine_qmm_t_nax_splitk` (staged WM=4, WN=1) for Q4 & Q2
//      - `affine_quantize_rows` + `affine_qmm_t_int_nax` + `_splitk` for Q4
///////////////////////////////////////////////////////////////////////////////

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

namespace qs_mlx_qmm_nax {

template <typename T>
struct pointer_element {};
template <typename T>
struct pointer_element<thread T*> { using type = metal::remove_cv_t<T>; };
template <typename T>
struct pointer_element<device T*> { using type = metal::remove_cv_t<T>; };
template <typename T>
struct pointer_element<constant T*> { using type = metal::remove_cv_t<T>; };
template <typename T>
struct pointer_element<threadgroup T*> { using type = metal::remove_cv_t<T>; };

template <typename T>
using pointer_element_t = typename pointer_element<metal::remove_cv_t<T>>::type;

template <typename T, T v>
struct integral_constant {
  static constexpr constant T value = v;
  using value_type = T;
  using type = integral_constant;
  METAL_FUNC constexpr operator value_type() const thread { return value; }
};

template <bool B>
using bool_constant = integral_constant<bool, B>;
using true_type = bool_constant<true>;
using false_type = bool_constant<false>;

template <int val>
using Int = integral_constant<int, val>;

#define QS_QMM_IC_BINOP(__op__, __operator__) \
  template <typename T, T tv, typename U, U uv> \
  METAL_FUNC constexpr auto __operator__(integral_constant<T, tv>, integral_constant<U, uv>) { \
    return integral_constant<const decltype(tv __op__ uv), (tv __op__ uv)>{}; \
  }

QS_QMM_IC_BINOP(+, operator+)
QS_QMM_IC_BINOP(-, operator-)
QS_QMM_IC_BINOP(*, operator*)
QS_QMM_IC_BINOP(/, operator/)
QS_QMM_IC_BINOP(==, operator==)
QS_QMM_IC_BINOP(!=, operator!=)
QS_QMM_IC_BINOP(<, operator<)
QS_QMM_IC_BINOP(>, operator>)
QS_QMM_IC_BINOP(<=, operator<=)
QS_QMM_IC_BINOP(>=, operator>=)
QS_QMM_IC_BINOP(&&, operator&&)
QS_QMM_IC_BINOP(||, operator||)
#undef QS_QMM_IC_BINOP

template <typename F>
METAL_FUNC void dispatch_bool(bool v, F f) {
  if (v) {
    f(true_type{});
  } else {
    f(false_type{});
  }
}

template <int start, int stop, int step, typename F>
METAL_FUNC constexpr void const_for_loop(F f) {
  if constexpr (start < stop) {
    constexpr auto idx = Int<start>{};
    f(idx);
    const_for_loop<start + step, stop, step, F>(f);
  }
}

QS_QMM_CONST int SIMD_SIZE = 32;

template <int bits, int wsize = 8>
inline constexpr short get_pack_factor() {
  return (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : wsize / bits);
}

template <int bits, int wsize = 8>
inline constexpr short get_bytes_per_pack() {
  constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
  return power_of_2_bits ? (wsize / 8) : (bits == 5 ? 5 : 3);
}

///////////////////////////////////////////////////////////////////////////////
// BaseNAXFrag & NAXTile (verbatim from MLX `steel/gemm/nax.h`)
///////////////////////////////////////////////////////////////////////////////

struct BaseNAXFrag {
  QS_QMM_CONST short kFragRows = 16;
  QS_QMM_CONST short kFragCols = 16;
  QS_QMM_CONST short kElemsPerFrag = (kFragRows * kFragCols) / 32;
  QS_QMM_CONST short kElemRows = 2;
  QS_QMM_CONST short kElemCols = 4;
  QS_QMM_CONST short kElemRowsJump = 8;

  template <typename U>
  using dtype_frag_t = typename metal::vec<U, kElemsPerFrag>;

  METAL_FUNC static short2 get_coord() {
    const ushort simd_lane_id = __metal_get_thread_index_in_simdgroup(ushort());
    const short qid = simd_lane_id >> 2;
    const short fm = ((qid & 4) | ((simd_lane_id >> 1) & 3));
    const short fn = ((qid & 2) | (simd_lane_id & 1)) * 4;
    return short2{fn, fm};
  }

  template <
      typename T,
      typename SrcPtrType,
      typename StrX,
      typename StrY,
      typename OffX = Int<0>,
      typename OffY = Int<0>>
  METAL_FUNC static constexpr void load(
      thread dtype_frag_t<T>& dst,
      SrcPtrType src,
      StrX str_x,
      StrY str_y,
      OffX off_x = {},
      OffY off_y = {}) {
    const short2 sc = get_coord();
    src += sc.y * str_x + sc.x * str_y;
    QS_QMM_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      const auto r = off_x + i * kElemRowsJump;
      const auto c = off_y;
      if constexpr (metal::is_same<StrY, Int<1>>::value) {
        QS_QMM_PRAGMA_UNROLL
        for (short j = 0; j < kElemCols; j++) {
          dst[i * kElemCols + j] = static_cast<T>(src[r * str_x + c + j]);
        }
      } else {
        QS_QMM_PRAGMA_UNROLL
        for (short j = 0; j < kElemCols; j++) {
          dst[i * kElemCols + j] = static_cast<T>(src[r * str_x + (c + j) * str_y]);
        }
      }
    }
  }

  template <
      typename T,
      typename SrcPtrType,
      typename StrX,
      typename StrY,
      typename LimX,
      typename LimY,
      typename OffX = Int<0>,
      typename OffY = Int<0>>
  METAL_FUNC static constexpr void load_safe(
      thread dtype_frag_t<T>& dst,
      SrcPtrType src,
      StrX str_x,
      StrY str_y,
      LimX lim_x,
      LimY lim_y,
      OffX off_x = {},
      OffY off_y = {}) {
    const short2 sc = get_coord();
    src += sc.y * str_x + sc.x * str_y;
    auto lx = lim_x - sc.y;
    auto ly = lim_y - sc.x;
    QS_QMM_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      const auto r = off_x + i * kElemRowsJump;
      const auto c = off_y;
      QS_QMM_PRAGMA_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        if ((r < lx) && ((c + j) < ly)) {
          dst[i * kElemCols + j] = static_cast<T>(src[r * str_x + (c + j) * str_y]);
        } else {
          dst[i * kElemCols + j] = T(0);
        }
      }
    }
  }

  template <
      typename T,
      typename DstPtrType,
      typename StrX,
      typename StrY,
      typename OffX = Int<0>,
      typename OffY = Int<0>>
  METAL_FUNC static constexpr void store(
      const thread dtype_frag_t<T>& src,
      DstPtrType dst,
      StrX str_x,
      StrY str_y,
      OffX off_x = {},
      OffY off_y = {}) {
    using U = pointer_element_t<DstPtrType>;
    const short2 sc = get_coord();
    dst += sc.y * str_x + sc.x * str_y;
    QS_QMM_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      const auto r = off_x + i * kElemRowsJump;
      const auto c = off_y;
      if constexpr (metal::is_same<StrY, Int<1>>::value) {
        QS_QMM_PRAGMA_UNROLL
        for (short j = 0; j < kElemCols; j++) {
          dst[r * str_x + c + j] = static_cast<U>(src[i * kElemCols + j]);
        }
      } else {
        QS_QMM_PRAGMA_UNROLL
        for (short j = 0; j < kElemCols; j++) {
          dst[r * str_x + (c + j) * str_y] = static_cast<U>(src[i * kElemCols + j]);
        }
      }
    }
  }

  template <
      typename T,
      typename DstPtrType,
      typename StrX,
      typename StrY,
      typename LimX,
      typename LimY,
      typename OffX = Int<0>,
      typename OffY = Int<0>>
  METAL_FUNC static constexpr void store_safe(
      const thread dtype_frag_t<T>& src,
      DstPtrType dst,
      StrX str_x,
      StrY str_y,
      LimX lim_x,
      LimY lim_y,
      OffX off_x = {},
      OffY off_y = {}) {
    using U = pointer_element_t<DstPtrType>;
    const short2 sc = get_coord();
    dst += sc.y * str_x + sc.x * str_y;
    auto lx = lim_x - sc.y;
    auto ly = lim_y - sc.x;
    QS_QMM_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      const auto r = off_x + i * kElemRowsJump;
      const auto c = off_y;
      QS_QMM_PRAGMA_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        if (r < lx && (c + j) < ly) {
          dst[r * str_x + (c + j) * str_y] = static_cast<U>(src[i * kElemCols + j]);
        }
      }
    }
  }

  template <
      typename CType,
      typename AType,
      typename BType,
      bool transpose_a = false,
      bool transpose_b = false>
  METAL_FUNC static constexpr void mma(
      thread dtype_frag_t<CType>& Cn0,
      thread dtype_frag_t<CType>& Cn1,
      const thread dtype_frag_t<AType>& A,
      metal::bool_constant<transpose_a>,
      const thread dtype_frag_t<BType>& Bn0,
      const thread dtype_frag_t<BType>& Bn1,
      metal::bool_constant<transpose_b>) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16,
        32,
        16,
        transpose_a,
        transpose_b,
        true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;
    auto ct_a = gemm_op.template get_left_input_cooperative_tensor<AType, BType, CType>();
    auto ct_b = gemm_op.template get_right_input_cooperative_tensor<AType, BType, CType>();
    auto ct_c = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>,
        CType>();

    QS_QMM_PRAGMA_UNROLL
    for (short i = 0; i < kElemsPerFrag; i++) {
      ct_a[i] = A[i];
    }
    QS_QMM_PRAGMA_UNROLL
    for (short i = 0; i < kElemsPerFrag; i++) {
      ct_b[i] = Bn0[i];
      ct_b[kElemsPerFrag + i] = Bn1[i];
    }
    QS_QMM_PRAGMA_UNROLL
    for (short i = 0; i < kElemsPerFrag; i++) {
      ct_c[i] = Cn0[i];
      ct_c[kElemsPerFrag + i] = Cn1[i];
    }

    gemm_op.run(ct_a, ct_b, ct_c);

    QS_QMM_PRAGMA_UNROLL
    for (short i = 0; i < kElemsPerFrag; i++) {
      Cn0[i] = ct_c[i];
      Cn1[i] = ct_c[kElemsPerFrag + i];
    }
  }
};

template <typename T, short kTileRows_, short kTileCols_, class NAXFrag_ = BaseNAXFrag>
struct NAXTile {
  using NAXFrag_t = NAXFrag_;
  using elem_type = T;

  QS_QMM_CONST short kFragRows = NAXFrag_t::kFragRows;
  QS_QMM_CONST short kFragCols = NAXFrag_t::kFragCols;
  QS_QMM_CONST short kElemsPerFrag = NAXFrag_t::kElemsPerFrag;
  QS_QMM_CONST short kTileRows = kTileRows_;
  QS_QMM_CONST short kTileCols = kTileCols_;
  QS_QMM_CONST short kNumFrags = kTileRows * kTileCols;

  typedef typename NAXFrag_t::template dtype_frag_t<T> frag_type;
  frag_type val_frags[kNumFrags];

  METAL_FUNC NAXTile() thread {}

  METAL_FUNC constexpr void clear() thread {
    QS_QMM_PRAGMA_UNROLL
    for (short i = 0; i < kNumFrags; ++i) {
      val_frags[i] = frag_type(0);
    }
  }

  METAL_FUNC constexpr thread frag_type& frag_at(const short i, const short j) thread {
    return val_frags[i * kTileCols + j];
  }
  METAL_FUNC constexpr const thread frag_type& frag_at(const short i, const short j) const thread {
    return val_frags[i * kTileCols + j];
  }

  template <int i, int j>
  METAL_FUNC constexpr thread frag_type& frag_at() thread {
    return val_frags[i * kTileCols + j];
  }
  template <int i, int j>
  METAL_FUNC constexpr const thread frag_type& frag_at() const thread {
    return val_frags[i * kTileCols + j];
  }

  template <bool transpose>
  METAL_FUNC constexpr thread frag_type& frag_at(
      const short i, const short j, metal::bool_constant<transpose>) thread {
    if constexpr (transpose) {
      return frag_at(j, i);
    } else {
      return frag_at(i, j);
    }
  }

  template <typename U, int str_x, int str_y>
  METAL_FUNC void load(const threadgroup U* src) thread {
    const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
      const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
        NAXFrag_t::load(
            frag_at<idx_row.value, idx_col.value>(),
            src,
            Int<str_x>{},
            Int<str_y>{},
            idx_row * Int<kFragRows>{},
            idx_col * Int<kFragCols>{});
      });
    });
  }

  template <typename U>
  METAL_FUNC void load(const device U* src, const int ld) thread {
    const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
      const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
        NAXFrag_t::load(
            frag_at<idx_row.value, idx_col.value>(),
            src,
            ld,
            Int<1>{},
            idx_row * Int<kFragRows>{},
            idx_col * Int<kFragCols>{});
      });
    });
  }

  template <typename U>
  METAL_FUNC void load_safe(const device U* src, const int ld, const short2 src_tile_dims) thread {
    const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
      const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
        NAXFrag_t::load_safe(
            frag_at<idx_row.value, idx_col.value>(),
            src,
            ld,
            Int<1>{},
            src_tile_dims.y,
            src_tile_dims.x,
            idx_row * Int<kFragRows>{},
            idx_col * Int<kFragCols>{});
      });
    });
  }

  template <typename U>
  METAL_FUNC void store(device U* dst, const int ld) const thread {
    const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
      const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
        NAXFrag_t::store(
            frag_at<idx_row.value, idx_col.value>(),
            dst,
            ld,
            Int<1>{},
            idx_row * Int<kFragRows>{},
            idx_col * Int<kFragCols>{});
      });
    });
  }

  template <typename U>
  METAL_FUNC void store_safe(device U* dst, const int ld, const short2 dst_tile_dims) const thread {
    const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
      const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
        NAXFrag_t::store_safe(
            frag_at<idx_row.value, idx_col.value>(),
            dst,
            ld,
            Int<1>{},
            dst_tile_dims.y,
            dst_tile_dims.x,
            idx_row * Int<kFragRows>{},
            idx_col * Int<kFragCols>{});
      });
    });
  }
};

template <class CTile, class ATile, class BTile, bool transpose_a, bool transpose_b>
METAL_FUNC void tile_matmad_nax(
    thread CTile& C,
    thread ATile& A,
    metal::bool_constant<transpose_a>,
    thread BTile& B,
    metal::bool_constant<transpose_b>) {
  constexpr short TM = CTile::kTileRows;
  constexpr short TN = CTile::kTileCols;
  constexpr short TK = transpose_b ? BTile::kTileCols : BTile::kTileRows;
  constexpr auto ta = metal::bool_constant<transpose_a>{};
  constexpr auto tb = metal::bool_constant<transpose_b>{};

  QS_QMM_PRAGMA_UNROLL
  for (short mm = 0; mm < TM; ++mm) {
    QS_QMM_PRAGMA_UNROLL
    for (short nn = 0; nn < TN; nn += 2) {
      QS_QMM_PRAGMA_UNROLL
      for (short kk = 0; kk < TK; ++kk) {
        CTile::NAXFrag_t::mma(
            C.frag_at(mm, nn),
            C.frag_at(mm, nn + 1),
            A.frag_at(mm, kk, ta),
            metal::bool_constant<transpose_a>{},
            B.frag_at(kk, nn, tb),
            B.frag_at(kk, nn + 1, tb),
            metal::bool_constant<transpose_b>{});
      }
    }
  }
}

///////////////////////////////////////////////////////////////////////////////
// Affine Dequantize (verbatim from MLX `quantized_nax.h:566-677`)
///////////////////////////////////////////////////////////////////////////////

template <typename U, int N, int bits, typename BytePtr, typename OutPtr>
inline void dequantize_affine(BytePtr w, U scale, U bias, OutPtr w_local) {
  const float s = float(scale);
  const float b = float(bias);
  if constexpr (bits == 2) {
    float sc[4] = {s, s / 4.0f, s / 16.0f, s / 64.0f};
    QS_QMM_PRAGMA_UNROLL
    for (int i = 0; i < (N / 4); i++) {
      w_local[4 * i]     = static_cast<U>(sc[0] * (w[i] & 0x03) + b);
      w_local[4 * i + 1] = static_cast<U>(sc[1] * (w[i] & 0x0c) + b);
      w_local[4 * i + 2] = static_cast<U>(sc[2] * (w[i] & 0x30) + b);
      w_local[4 * i + 3] = static_cast<U>(sc[3] * (w[i] & 0xc0) + b);
    }
  } else if constexpr (bits == 4) {
    float sc[2] = {s, s / 16.0f};
    QS_QMM_PRAGMA_UNROLL
    for (int i = 0; i < (N / 2); i++) {
      w_local[2 * i]     = static_cast<U>(sc[0] * (w[i] & 0x0f) + b);
      w_local[2 * i + 1] = static_cast<U>(sc[1] * (w[i] & 0xf0) + b);
    }
  }
}

///////////////////////////////////////////////////////////////////////////////
// QuantizedBlockLoader (for TGP fallback, verbatim `quantized_nax.h:688-799`)
///////////////////////////////////////////////////////////////////////////////

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size,
    short group_size,
    short bits>
struct QuantizedBlockLoader {
  QS_QMM_CONST short pack_factor = get_pack_factor<bits, 8>();
  QS_QMM_CONST short bytes_per_pack = get_bytes_per_pack<bits>();
  QS_QMM_CONST short BCOLS_PACKED = BCOLS / pack_factor;
  QS_QMM_CONST short n_reads =
      (BCOLS_PACKED * BROWS < tgp_size) ? 1 : (BCOLS_PACKED * BROWS) / tgp_size;
  QS_QMM_CONST short group_steps = group_size / BCOLS;

  const int src_ld;
  const int tile_stride;
  short group_step_cnt;
  const int group_stride;
  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;
  const device T* scales;
  const device T* biases;

  QuantizedBlockLoader(
      const device uint8_t* src_,
      const device T* scales_,
      const device T* biases_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id,
      ushort simd_lane_id) thread
      : src_ld(src_ld_),
        tile_stride(
            reduction_dim ? BCOLS_PACKED * bytes_per_pack
                          : BROWS * src_ld * bytes_per_pack / pack_factor),
        group_step_cnt(0),
        group_stride(BROWS * src_ld / group_size),
        thread_idx(simd_group_id * 32 + simd_lane_id),
        bi(n_reads * thread_idx / BCOLS_PACKED),
        bj((n_reads * thread_idx) % BCOLS_PACKED),
        dst(dst_ + bi * dst_ld + bj * pack_factor),
        src(src_ + int64_t(bi) * int64_t(src_ld) * bytes_per_pack / pack_factor +
            bj * bytes_per_pack),
        scales(scales_ + int64_t(bi) * int64_t(src_ld / group_size)),
        biases(biases_ + int64_t(bi) * int64_t(src_ld / group_size)) {}

  void load_unsafe() const thread {
    if (BCOLS_PACKED * BROWS < tgp_size && bi >= BROWS) return;
    T scale = *scales;
    T bias = *biases;
    for (int i = 0; i < n_reads; i++) {
      dequantize_affine<T, pack_factor, bits>(
          src + i * bytes_per_pack, scale, bias, dst + i * pack_factor);
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (BCOLS_PACKED * BROWS < tgp_size && bi >= BROWS) return;
    if (bi >= src_tile_dim.y) {
      for (int i = 0; i < n_reads * pack_factor; i++) {
        dst[i] = T(0);
      }
      return;
    }
    T scale = *scales;
    T bias = *biases;
    for (int i = 0; i < n_reads; i++) {
      dequantize_affine<T, pack_factor, bits>(
          src + i * bytes_per_pack, scale, bias, dst + i * pack_factor);
    }
  }

  void next() thread {
    src += tile_stride;
    if (reduction_dim == 1) {
      if (group_steps > 1) {
        group_step_cnt++;
        if (group_step_cnt == group_steps) {
          group_step_cnt = 0;
          scales++;
          biases++;
        }
      } else {
        scales++;
        biases++;
      }
    } else {
      scales += group_stride;
      biases += group_stride;
    }
  }
};

///////////////////////////////////////////////////////////////////////////////
// QuantizedBlockLoaderStaged (verbatim from MLX `quantized_nax.h:1031-1113`)
///////////////////////////////////////////////////////////////////////////////

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short tgp_size,
    short group_size,
    short bits>
struct QuantizedBlockLoaderStaged {
  QS_QMM_CONST short pack_factor = get_pack_factor<bits, 8>();
  QS_QMM_CONST short bytes_per_pack = get_bytes_per_pack<bits>();
  QS_QMM_CONST short BCOLS_PACKED = BCOLS / pack_factor;
  QS_QMM_CONST short n_reads = (BCOLS_PACKED * BROWS) / tgp_size;
  QS_QMM_CONST short n_words = n_reads * bytes_per_pack / 4;

  static_assert(
      BCOLS_PACKED * BROWS >= tgp_size && n_words * 4 == n_reads * bytes_per_pack,
      "Every thread loads whole words");
  static_assert(
      n_reads * pack_factor <= group_size && n_reads * pack_factor <= BCOLS,
      "A thread's values must lie in one row and quantization group");

  const short thread_idx;
  const short bi;
  const short bj;
  const device uint8_t* src;
  const device T* scales;
  const device T* biases;
  uint32_t raw[n_words];
  T scale;
  T bias;

  QuantizedBlockLoaderStaged(
      const device uint8_t* src_,
      const device T* scales_,
      const device T* biases_,
      const int src_ld,
      ushort simd_group_id,
      ushort simd_lane_id) thread
      : thread_idx(simd_group_id * 32 + simd_lane_id),
        bi(n_reads * thread_idx / BCOLS_PACKED),
        bj((n_reads * thread_idx) % BCOLS_PACKED),
        src(src_ + int64_t(bi) * int64_t(src_ld) * bytes_per_pack / pack_factor +
            bj * bytes_per_pack),
        scales(scales_ + int64_t(bi) * int64_t(src_ld / group_size)),
        biases(biases_ + int64_t(bi) * int64_t(src_ld / group_size)) {}

  void fetch(const int k) thread {
    auto p = (const device uint32_t*)(src + int64_t(k) * bytes_per_pack / pack_factor);
    QS_QMM_PRAGMA_UNROLL
    for (short i = 0; i < n_words; i++) {
      raw[i] = p[i];
    }
    const int g = (k + bj * pack_factor) / group_size;
    scale = scales[g];
    bias = biases[g];
  }

  void store(threadgroup T* dst) const thread {
    constexpr short n_vals = n_reads * pack_factor;
    static_assert(n_vals % 8 == 0, "8-value stores");
    T v[n_vals] __attribute__((aligned(16)));
    uint8_t b[n_words * 4];
    QS_QMM_PRAGMA_UNROLL
    for (short i = 0; i < n_words * 4; i++) {
      b[i] = uint8_t(raw[i / 4] >> (8 * (i % 4)));
    }
    QS_QMM_PRAGMA_UNROLL
    for (short i = 0; i < n_reads; i++) {
      dequantize_affine<T, pack_factor, bits>(
          b + i * bytes_per_pack, scale, bias, v + i * pack_factor);
    }
    dst += bi * dst_ld + bj * pack_factor;
    QS_QMM_PRAGMA_UNROLL
    for (short i = 0; i < n_vals; i += 8) {
      *(threadgroup vec<T, 8>*)(dst + i) = *(thread vec<T, 8>*)(v + i);
    }
  }
};

///////////////////////////////////////////////////////////////////////////////
// Staged BF16 NAX QMM (`quantized_nax.h:1126-1288`, WM=4, WN=1, BM=64, BN=64, BK=64)
///////////////////////////////////////////////////////////////////////////////

template <
    typename T,
    int group_size,
    int bits,
    typename U = T,
    int BM = 64,
    int BK = 64,
    int BN = 64,
    int SM = 16>
METAL_FUNC void qmm_t_nax_staged_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device U* y,
    threadgroup T* Ws,
    const int K,
    const int N,
    const int M,
    const int k_end,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  constexpr int pack_factor = get_pack_factor<bits, 8>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits>();
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int tile_size = BN * BK_padded;

  using loader_w_t = QuantizedBlockLoaderStaged<
      T, BN, BK, BK_padded, (BM / SM) * SIMD_SIZE, group_size, bits>;
  using frag_t = typename BaseNAXFrag::template dtype_frag_t<T>;

  const int64_t K_w = int64_t(K) * bytes_per_pack / pack_factor;
  const int64_t K_g = int64_t(K / group_size);
  const int y_row = int(tid.y) * BM;
  const int y_col = int(tid.x) * BN;

  loader_w_t loader_w(
      (const device uint8_t*)w + int64_t(y_col) * K_w,
      scales + int64_t(y_col) * K_g,
      biases + int64_t(y_col) * K_g,
      K,
      simd_gid,
      simd_lid);

  const int tile_rows = min(BM, M - y_row);
  constexpr int TM = SM / 16;
  const int sm = SM * int(simd_gid);
  const int rows = min(SM, tile_rows - sm);
  const short2 sc = BaseNAXFrag::get_coord();
  const device T* x0[TM];
  const device T* x1[TM];
  QS_QMM_PRAGMA_UNROLL
  for (short m = 0; m < TM; m++) {
    const int r0 = min(sm + m * 16 + int(sc.y), tile_rows - 1);
    const int r1 = min(sm + m * 16 + int(sc.y) + 8, tile_rows - 1);
    x0[m] = x + int64_t(y_row + r0) * int64_t(K) + sc.x;
    x1[m] = x + int64_t(y_row + r1) * int64_t(K) + sc.x;
  }

  NAXTile<float, TM, BN / 16> Dtile;
  Dtile.clear();
  vec<T, 4> a_cur[BK / 16][TM][2];
  vec<T, 4> a_next[BK / 16][TM][2];

  loader_w.fetch(0);
  loader_w.store(Ws);
  if (rows > 0) {
    QS_QMM_PRAGMA_UNROLL
    for (short s = 0; s < BK / 16; s++) {
      QS_QMM_PRAGMA_UNROLL
      for (short m = 0; m < TM; m++) {
        a_cur[s][m][0] = *(const device vec<T, 4>*)(x0[m] + s * 16);
        a_cur[s][m][1] = *(const device vec<T, 4>*)(x1[m] + s * 16);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int k = 0, it = 0; k < k_end; k += BK, it++) {
    const bool more = k + BK < k_end;
    if (more) {
      loader_w.fetch(k + BK);
    }
    if (rows > 0) {
      const int kn = more ? k + BK : k;
      QS_QMM_PRAGMA_UNROLL
      for (short s = 0; s < BK / 16; s++) {
        QS_QMM_PRAGMA_UNROLL
        for (short m = 0; m < TM; m++) {
          a_next[s][m][0] = *(const device vec<T, 4>*)(x0[m] + kn + s * 16);
          a_next[s][m][1] = *(const device vec<T, 4>*)(x1[m] + kn + s * 16);
        }
      }
      const threadgroup T* ws = Ws + (it & 1) * tile_size + sc.y * BK_padded + sc.x;
      QS_QMM_PRAGMA_UNROLL
      for (short s = 0; s < BK / 16; s++) {
        QS_QMM_PRAGMA_UNROLL
        for (short j = 0; j < BN / 16; j += 2) {
          const threadgroup T* p0 = ws + (j * 16) * BK_padded + s * 16;
          const threadgroup T* p1 = p0 + 16 * BK_padded;
          frag_t b0;
          frag_t b1;
          QS_QMM_PRAGMA_UNROLL
          for (short h = 0; h < 2; h++) {
            const vec<T, 4> u0 = *(const threadgroup vec<T, 4>*)(p0 + h * 8 * BK_padded);
            const vec<T, 4> u1 = *(const threadgroup vec<T, 4>*)(p1 + h * 8 * BK_padded);
            QS_QMM_PRAGMA_UNROLL
            for (short c = 0; c < 4; c++) {
              b0[h * 4 + c] = u0[c];
              b1[h * 4 + c] = u1[c];
            }
          }
          QS_QMM_PRAGMA_UNROLL
          for (short m = 0; m < TM; m++) {
            frag_t a;
            QS_QMM_PRAGMA_UNROLL
            for (short c = 0; c < 4; c++) {
              a[c] = a_cur[s][m][0][c];
              a[4 + c] = a_cur[s][m][1][c];
            }
            BaseNAXFrag::mma(
                Dtile.frag_at(m, j),
                Dtile.frag_at(m, j + 1),
                a,
                metal::bool_constant<false>{},
                b0,
                b1,
                metal::bool_constant<true>{});
          }
        }
      }
      QS_QMM_PRAGMA_UNROLL
      for (short s = 0; s < BK / 16; s++) {
        QS_QMM_PRAGMA_UNROLL
        for (short m = 0; m < TM; m++) {
          a_cur[s][m][0] = a_next[s][m][0];
          a_cur[s][m][1] = a_next[s][m][1];
        }
      }
    }
    if (more) {
      loader_w.store(Ws + ((it + 1) & 1) * tile_size);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (rows <= 0) return;
  y += int64_t(y_row + sm) * int64_t(N) + y_col;
  if (rows == SM) {
    Dtile.store(y, N);
  } else {
    Dtile.store_safe(y, N, short2(BN, rows));
  }
}

///////////////////////////////////////////////////////////////////////////////
// TGP BF16 NAX QMM (`quantized_nax.h:1290-1435`, WM=2, WN=2, BM=32|64, BN=64, BK=64)
///////////////////////////////////////////////////////////////////////////////

template <
    typename T,
    int group_size,
    int bits,
    bool aligned_N,
    typename U = T,
    int BM = 64,
    int BK = 64,
    int BN = 64,
    int WM = 2,
    int WN = 2>
METAL_FUNC void qmm_t_nax_tgp_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device U* y,
    threadgroup T* Ws,
    const int K,
    const int N,
    const int M,
    const int k_end,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  constexpr int pack_factor = get_pack_factor<bits, 8>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits>();
  constexpr int BK_padded = (BK + 16 / sizeof(T));

  using loader_w_t = QuantizedBlockLoader<
      T, BN, BK, BK_padded, 1, WM * WN * SIMD_SIZE, group_size, bits>;

  const int64_t K_w = int64_t(K) * bytes_per_pack / pack_factor;
  const int64_t K_g = int64_t(K / group_size);
  const int y_row = int(tid.y) * BM;
  const int y_col = int(tid.x) * BN;

  auto wl = (const device uint8_t*)w;
  x += int64_t(y_row) * int64_t(K);
  wl += int64_t(y_col) * K_w;
  scales += int64_t(y_col) * K_g;
  biases += int64_t(y_col) * K_g;
  y += int64_t(y_row) * int64_t(N) + y_col;

  loader_w_t loader_w(wl, scales, biases, K, Ws, simd_gid, simd_lid);

  constexpr short SM = BM / WM;
  constexpr short SN = BN / WN;
  constexpr short SK = 32;
  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;

  const short tm = SM * short(simd_gid / uint(WN));
  const short tn = SN * short(simd_gid % uint(WN));

  const short sgp_sm = short(min(int(SM), M - (y_row + int(tm))));
  const bool is_unaligned_sm = (sgp_sm != SM);
  const bool is_unaligned_bm = (M - y_row) < BM;
  const short sgp_sn = aligned_N ? SN : short(min(int(SN), N - (y_col + int(tn))));
  const short tgp_bn = aligned_N ? BN : short(min(BN, N - y_col));
  const bool is_unaligned_bn = aligned_N ? false : (tgp_bn != BN);

  NAXTile<float, TM, TN> Dtile;
  Dtile.clear();
  x += int64_t(tm) * int64_t(K);

  // Threadgroup-uniform M-alignment dispatch: prevents divergent threadgroup_barrier
  // across WM=2 simdgroups when 32 <= M - y_row < 64.
  dispatch_bool(!is_unaligned_bm, [&](auto kAlignedM) {
    dispatch_bool(aligned_N || !is_unaligned_bn, [&](auto kAlignedN) {
      for (int k = 0; k < k_end; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (kAlignedN.value) {
          loader_w.load_unsafe();
        } else {
          loader_w.load_safe(short2(BK, tgp_bn));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        QS_QMM_PRAGMA_NO_UNROLL
        for (int kk1 = 0; kk1 < BK; kk1 += SK) {
          NAXTile<T, TM, TK> Atile;
          NAXTile<T, TN, TK> Btile;
          volatile int compiler_barrier;
          if constexpr (kAlignedM.value) {
            Atile.load(x + kk1, K);
          } else if (!is_unaligned_sm) {
            Atile.load(x + kk1, K);
          } else {
            Atile.load_safe(x + kk1, K, short2(SK, sgp_sm));
          }
          Btile.template load<T, BK_padded, 1>(Ws + tn * BK_padded + kk1);
          tile_matmad_nax(
              Dtile,
              Atile,
              metal::bool_constant<false>{},
              Btile,
              metal::bool_constant<true>{});
          (void)compiler_barrier;
        }
        x += BK;
        loader_w.next();
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);
      if constexpr (kAlignedM.value && kAlignedN.value) {
        Dtile.store(y + int64_t(tm) * int64_t(N) + tn, N);
      } else if (kAlignedM.value && sgp_sn == SN) {
        Dtile.store(y + int64_t(tm) * int64_t(N) + tn, N);
      } else if (sgp_sm > 0 && sgp_sn > 0) {
        if (!is_unaligned_sm && sgp_sn == SN) {
          Dtile.store(y + int64_t(tm) * int64_t(N) + tn, N);
        } else {
          Dtile.store_safe(y + int64_t(tm) * int64_t(N) + tn, N, short2(sgp_sn, sgp_sm));
        }
      }
    });
  });
}

///////////////////////////////////////////////////////////////////////////////
// INT8 NAX Quantized Block Loader & Kernel (verbatim `quantized_nax.h:2368-2703`)
///////////////////////////////////////////////////////////////////////////////

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short tgp_size,
    short group_size,
    short bits>
struct QuantizedBlockLoaderInt {
  static_assert(bits == 4, "Q4-G64 INT8 NAX loader");
  QS_QMM_CONST short pack_factor = get_pack_factor<bits, 8>();
  QS_QMM_CONST short bytes_per_pack = get_bytes_per_pack<bits>();
  QS_QMM_CONST short BCOLS_PACKED = BCOLS / pack_factor;
  QS_QMM_CONST short n_reads = (BCOLS_PACKED * BROWS) / tgp_size;
  QS_QMM_CONST short n_words = n_reads * bytes_per_pack / 4;
  QS_QMM_CONST short GK = group_size < BCOLS ? group_size : BCOLS;
  QS_QMM_CONST short GS = BCOLS / GK;
  QS_QMM_CONST int offset = 1 << (bits - 1);

  const short thread_idx;
  const short bi;
  const short bj;
  const device uint8_t* src;
  const device T* scales;
  uint32_t raw[n_words];
  T scale;

  QuantizedBlockLoaderInt(
      const device uint8_t* src_,
      const device T* scales_,
      const int src_ld,
      ushort simd_group_id,
      ushort simd_lane_id) thread
      : thread_idx(simd_group_id * 32 + simd_lane_id),
        bi(n_reads * thread_idx / BCOLS_PACKED),
        bj((n_reads * thread_idx) % BCOLS_PACKED),
        src(src_ + int64_t(bi) * int64_t(src_ld) * bytes_per_pack / pack_factor +
            bj * bytes_per_pack),
        scales(scales_ + int64_t(bi) * int64_t(src_ld / group_size)) {}

  void fetch(const int k) thread {
    auto p = (const device uint32_t*)(src + int64_t(k) * bytes_per_pack / pack_factor);
    QS_QMM_PRAGMA_UNROLL
    for (short i = 0; i < n_words; i++) {
      raw[i] = p[i];
    }
    scale = scales[(k + bj * pack_factor) / group_size];
  }

  void store(threadgroup int8_t* dst, threadgroup T* sb) const thread {
    static_assert(n_words == 2 || n_words == 4, "Q4-G64 INT8 NAX loader expects 128 or 256 threads");
    uint q[2 * n_words];
    QS_QMM_PRAGMA_UNROLL
    for (short i = 0; i < n_words; i++) {
      const uint u = raw[i];
      q[2 * i]     = ((u & 0x0f0f0f0f) + 0x78787878) ^ 0x80808080;
      q[2 * i + 1] = (((u >> 4) & 0x0f0f0f0f) + 0x78787878) ^ 0x80808080;
    }
    if constexpr (n_words == 4) {
      dst += bi * dst_ld + bj * pack_factor;
      *(threadgroup uint4*)dst = uint4(q[0], q[2], q[4], q[6]);
      *(threadgroup uint4*)(dst + 16) = uint4(q[1], q[3], q[5], q[7]);
    } else {
      // For WM=8 (256 threads, n_words=2): preserve exact 16-byte low/high nibble
      // de-interleaving within each 32-element half-tile (`bj` in {0, 8, 16, 24}).
      const short bj_blk = (bj / 16) * 32;
      const short bj_half = bj % 16;
      dst += bi * dst_ld + bj_blk + bj_half;
      *(threadgroup uint2*)dst = uint2(q[0], q[2]);
      *(threadgroup uint2*)(dst + 16) = uint2(q[1], q[3]);
    }

    const short col = bj * pack_factor;
    if (col % GK == 0) {
      sb[col / GK * BROWS + (bi % 16) / 4 * 16 + bi / 16 * 4 + bi % 4] = scale;
    }
  }
};

template <
    typename T,
    int group_size,
    int bits,
    typename U = T,
    int BM = 64,
    int BK = 64,
    int BN = 64,
    int SM = 16>
METAL_FUNC void qmm_t_int_nax_staged_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    device int8_t* x,
    const device float* xs,
    device U* y,
    threadgroup int8_t* Ws,
    threadgroup T* Sb,
    const int K,
    const int N,
    const int M,
    const int k_end,
    const int g0,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  constexpr int pack_factor = get_pack_factor<bits, 8>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits>();
  constexpr int BK_padded = BK + 16;
  constexpr int tile_size = BN * BK_padded;
  constexpr int TK = BK / 32;

  using loader_w_t = QuantizedBlockLoaderInt<
      T, BN, BK, BK_padded, (BM / SM) * SIMD_SIZE, group_size, bits>;
  constexpr int GK = loader_w_t::GK;
  constexpr int GS = loader_w_t::GS;

  const int64_t K_w = int64_t(K) * bytes_per_pack / pack_factor;
  const int64_t K_g = int64_t(K / group_size);
  const int y_row = int(tid.y) * BM;
  const int y_col = int(tid.x) * BN;

  loader_w_t loader_w(
      (const device uint8_t*)w + int64_t(y_col) * K_w,
      scales + int64_t(y_col) * K_g,
      K,
      simd_gid,
      simd_lid);

  const int sm = SM * int(simd_gid);
  const int rows = min(SM, M - y_row - sm);
  const short2 sc = BaseNAXFrag::get_coord();
  const short fm = sc.y;
  const short fn = sc.x;
  const device uint2* x0 =
      (const device uint2*)(x + int64_t(y_row + sm + fm) * int64_t(K) + 2 * fn);
  const device uint2* x1 = x0 + K;
  const device float* xs_sg = xs + int64_t(y_row + sm) * 2 * K_g;
  xs = xs_sg + 2 * int64_t(fm) * K_g + g0;

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16,
      BN,
      32,
      false,
      true,
      false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;
  using b_extents = extents<int, 32, BN>;
  using b_tensor = tensor<threadgroup int8_t, b_extents, tensor_inline>;
  auto ct_a = gemm_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
  auto ct_c = gemm_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ct_a)>,
      b_tensor,
      int>();
  QS_QMM_PRAGMA_UNROLL
  for (short i = 0; i < 32; i++) {
    ct_c[i] = 0;
  }

  NAXTile<float, 1, BN / 16> Dtile;
  Dtile.clear();
  uint2 a_cur[2];

  loader_w.fetch(0);
  loader_w.store(Ws, Sb);
  if (rows > 0) {
    a_cur[0] = x0[0];
    a_cur[1] = x1[0];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int k = 0, it = 0; k < k_end; k += BK, it++) {
    const bool more = k + BK < k_end;
    if (more) {
      loader_w.fetch(k + BK);
    }
    if (rows > 0) {
      threadgroup int8_t* ws = Ws + (it & 1) * tile_size;
      const threadgroup T* sb = Sb + (it & 1) * GS * BN;
      float xg[GS][2];
      QS_QMM_PRAGMA_UNROLL
      for (short gi = 0; gi < GS; gi++) {
        const int g = (k + gi * GK) / group_size;
        xg[gi][0] = xs[g];
        xg[gi][1] = xs[16 * K_g + g];
      }
      QS_QMM_PRAGMA_UNROLL
      for (short s = 0; s < TK; s++) {
        const int kn = s + 1 < TK ? k + 32 * (s + 1) : (more ? k + BK : k);
        const uint2 a_next[2] = {x0[kn / 8], x1[kn / 8]};
        QS_QMM_PRAGMA_UNROLL
        for (short r = 0; r < 2; r++) {
          const char4 lo = as_type<char4>(a_cur[r].x);
          const char4 hi = as_type<char4>(a_cur[r].y);
          QS_QMM_PRAGMA_UNROLL
          for (short c = 0; c < 4; c++) {
            ct_a[4 * r + c] = lo[c];
            ct_a[8 + 4 * r + c] = hi[c];
          }
        }
        b_tensor tB(ws + 32 * s, b_extents(), array<int, 2>{1, BK_padded});
        gemm_op.run(ct_a, tB, ct_c);

        if ((k + 32 * (s + 1)) % group_size == 0) {
          const short gi = (32 * s) / GK;
          const threadgroup vec<T, 8>* sv =
              (const threadgroup vec<T, 8>*)(sb + gi * BN + 4 * fn);
          const vec<T, 8> sw[2] = {sv[0], sv[1]};
          QS_QMM_PRAGMA_UNROLL
          for (short n = 0; n < BN / 16; n++) {
            QS_QMM_PRAGMA_UNROLL
            for (short e = 0; e < 8; e++) {
              const float p =
                  xg[gi][e / 4] * float(sw[n / 2][4 * (n % 2) + e % 4]);
              const float acc = Dtile.frag_at(0, n)[e];
              Dtile.frag_at(0, n)[e] = fma(float(ct_c[8 * n + e]), p, acc);
            }
          }
          QS_QMM_PRAGMA_UNROLL
          for (short i = 0; i < 32; i++) {
            ct_c[i] = 0;
          }
        }
        a_cur[0] = a_next[0];
        a_cur[1] = a_next[1];
      }
    }
    if (more) {
      loader_w.store(Ws + ((it + 1) & 1) * tile_size, Sb + ((it + 1) & 1) * GS * BN);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (rows <= 0) return;

  {
    constexpr auto desc_f = mpp::tensor_ops::matmul2d_descriptor(
        16,
        BN,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_f, metal::execution_simdgroup> f_op;
    const int groups = k_end / group_size;
    using tt = tensor<device T, dextents<int, 2>, tensor_inline>;
    device T* hi = (device T*)(xs_sg + K_g) + g0;
    tt tHi(hi, dextents<int, 2>(groups, 16), array<int, 2>{1, int(4 * K_g)});
    tt tLo(hi + K_g, dextents<int, 2>(groups, 16), array<int, 2>{1, int(4 * K_g)});
    tt tB((device T*)biases + int64_t(y_col) * K_g, dextents<int, 2>(groups, BN), array<int, 2>{1, int(K_g)});
    tt tS((device T*)scales + int64_t(y_col) * K_g, dextents<int, 2>(groups, BN), array<int, 2>{1, int(K_g)});
    auto ct_f = f_op.template get_destination_cooperative_tensor<tt, tt, float>();
    QS_QMM_PRAGMA_UNROLL
    for (short i = 0; i < 32; i++) {
      ct_f[i] = Dtile.frag_at(0, i / 8)[i % 8];
    }
    f_op.run(tHi, tB, ct_f);
    f_op.run(tLo, tB, ct_f);
    QS_QMM_PRAGMA_UNROLL
    for (short i = 0; i < 32; i++) {
      Dtile.frag_at(0, i / 8)[i % 8] = ct_f[i];
      ct_f[i] = 0;
    }
    f_op.run(tHi, tS, ct_f);
    f_op.run(tLo, tS, ct_f);
    QS_QMM_PRAGMA_UNROLL
    for (short i = 0; i < 32; i++) {
      const float acc = Dtile.frag_at(0, i / 8)[i % 8];
      Dtile.frag_at(0, i / 8)[i % 8] = fma(float(loader_w_t::offset), ct_f[i], acc);
    }
  }
  y += int64_t(y_row + sm) * int64_t(N) + y_col;
  if (rows == SM) {
    Dtile.store(y, N);
  } else {
    Dtile.store_safe(y, N, short2(BN, rows));
  }
}

///////////////////////////////////////////////////////////////////////////////
// Kernel Entry Templates
///////////////////////////////////////////////////////////////////////////////

template <int bits, bool SPLITK, typename OutT>
[[kernel]] void qs_mlx_qmm_t_nax_staged_kernel(
    const device uint32_t* w [[buffer(0)]],
    const device bfloat* scales [[buffer(1)]],
    const device bfloat* biases [[buffer(2)]],
    const device bfloat* x [[buffer(3)]],
    device OutT* y [[buffer(4)]],
    const constant QsMlxQmmParams& p [[buffer(5)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int group_size = 64;
  constexpr int BM = 64;
  constexpr int BK = 64;
  constexpr int BN = 64;
  constexpr int WM = 4;
  constexpr int BK_padded = (BK + 16 / sizeof(bfloat));
  constexpr int pack_factor = get_pack_factor<bits, 8>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits>();

  if (p.swizzle_log > 0) {
    const uint s = uint(p.swizzle_log);
    const uint tile = 1u << s;
    const uint tid_n = tid.x >> s;
    const uint tid_m = (tid.y << s) + (tid.x & (tile - 1u));
    if (int(tid_m) * BM >= p.M || int(tid_n) >= p.tiles_n) return;
    tid.x = tid_n;
    tid.y = tid_m;
  }

  threadgroup bfloat Ws[2 * BN * BK_padded] __attribute__((aligned(16)));

  if constexpr (SPLITK) {
    const int k_start = int(tid.z) * p.k_partition_size;
    x += k_start;
    auto wl = (const device uint8_t*)w + int64_t(k_start) * bytes_per_pack / pack_factor;
    scales += k_start / group_size;
    biases += k_start / group_size;
    y += int64_t(tid.z) * p.split_k_partition_stride;
    qmm_t_nax_staged_impl<bfloat, group_size, bits, float, BM, BK, BN, BM / WM>(
        (const device uint32_t*)wl, scales, biases, x, y, Ws, p.K, p.N, p.M, p.k_partition_size, tid, simd_gid, simd_lid);
  } else {
    qmm_t_nax_staged_impl<bfloat, group_size, bits, bfloat, BM, BK, BN, BM / WM>(
        w, scales, biases, x, y, Ws, p.K, p.N, p.M, p.K, tid, simd_gid, simd_lid);
  }
}

template <int bits, int BM, bool aligned_N>
[[kernel]] void qs_mlx_qmm_t_nax_tgp_kernel(
    const device uint32_t* w [[buffer(0)]],
    const device bfloat* scales [[buffer(1)]],
    const device bfloat* biases [[buffer(2)]],
    const device bfloat* x [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    const constant QsMlxQmmParams& p [[buffer(5)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int group_size = 64;
  constexpr int BK = 64;
  constexpr int BN = 64;
  constexpr int WM = 2;
  constexpr int WN = 2;
  constexpr int BK_padded = (BK + 16 / sizeof(bfloat));

  if (p.swizzle_log > 0) {
    const uint s = uint(p.swizzle_log);
    const uint tile = 1u << s;
    const uint tid_n = tid.x >> s;
    const uint tid_m = (tid.y << s) + (tid.x & (tile - 1u));
    if (int(tid_m) * BM >= p.M || int(tid_n) >= p.tiles_n) return;
    tid.x = tid_n;
    tid.y = tid_m;
  }

  threadgroup bfloat Ws[BN * BK_padded];
  qmm_t_nax_tgp_impl<bfloat, group_size, bits, aligned_N, bfloat, BM, BK, BN, WM, WN>(
      w, scales, biases, x, y, Ws, p.K, p.N, p.M, p.K, tid, simd_gid, simd_lid);
}

template <bool SPLITK, typename OutT, int BM = 64, int WM = 4>
[[kernel]] void qs_q4_g64_mlx_qmm_t_int_nax_kernel(
    const device uint32_t* w [[buffer(0)]],
    const device bfloat* scales [[buffer(1)]],
    const device bfloat* biases [[buffer(2)]],
    device int8_t* x [[buffer(3)]],
    const device float* xs [[buffer(4)]],
    device OutT* y [[buffer(5)]],
    const constant QsMlxQmmParams& p [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int group_size = 64;
  constexpr int bits = 4;
  constexpr int BK = 64;
  constexpr int BN = 64;
  constexpr int GS = 1;
  constexpr int pack_factor = get_pack_factor<bits, 8>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits>();

  if (p.swizzle_log > 0) {
    const uint s = uint(p.swizzle_log);
    const uint tile = 1u << s;
    const uint tid_n = tid.x >> s;
    const uint tid_m = (tid.y << s) + (tid.x & (tile - 1u));
    if (int(tid_m) * BM >= p.M || int(tid_n) >= p.tiles_n) return;
    tid.x = tid_n;
    tid.y = tid_m;
  }

  threadgroup int8_t Ws[2 * BN * (BK + 16)] __attribute__((aligned(16)));
  threadgroup bfloat Sb[2 * GS * BN] __attribute__((aligned(16)));

  if constexpr (SPLITK) {
    const int k_start = int(tid.z) * p.k_partition_size;
    x += k_start;
    auto wl = (const device uint8_t*)w + int64_t(k_start) * bytes_per_pack / pack_factor;
    scales += k_start / group_size;
    biases += k_start / group_size;
    y += int64_t(tid.z) * p.split_k_partition_stride;
    qmm_t_int_nax_staged_impl<bfloat, group_size, bits, float, BM, BK, BN, BM / WM>(
        (const device uint32_t*)wl, scales, biases, x, xs, y, Ws, Sb, p.K, p.N, p.M, p.k_partition_size, k_start / group_size, tid, simd_gid, simd_lid);
  } else {
    qmm_t_int_nax_staged_impl<bfloat, group_size, bits, bfloat, BM, BK, BN, BM / WM>(
        w, scales, biases, x, xs, y, Ws, Sb, p.K, p.N, p.M, p.K, 0, tid, simd_gid, simd_lid);
  }
}

} // namespace qs_mlx_qmm_nax

// Quantize BF16 rows of x to signed int8 for `affine_qmm_t_int_nax` (verbatim `quantized_nax.h:2294-2352`).
kernel void qs_q4_g64_mlx_quantize_rows_bf16(
    const device bfloat* x [[buffer(0)]],
    device uint2* xq [[buffer(1)]],
    device float* xs [[buffer(2)]],
    const constant QsMlxQuantizeRowsParams& p [[buffer(3)]],
    uint2 tid [[thread_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if (int(tid.y) >= p.M) return;
  constexpr int group_size = 64;
  constexpr short lanes = group_size / 8; // 8
  const int k = int(tid.x) * 8;
  const bool valid = k < p.K;
  const int64_t offset = int64_t(tid.y) * int64_t(p.K) + k;

  const vec<bfloat, 8> v =
      valid ? *(const device vec<bfloat, 8>*)(x + offset) : vec<bfloat, 8>(0);
  float amax = 0.0f;
  QS_QMM_PRAGMA_UNROLL
  for (short j = 0; j < 8; j++) {
    amax = max(amax, abs(float(v[j])));
  }
  QS_QMM_PRAGMA_UNROLL
  for (short o = 1; o < lanes; o *= 2) {
    amax = max(amax, simd_shuffle_xor(amax, ushort(o)));
  }

  const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
  char4 lo, hi;
  int qsum = 0;
  QS_QMM_PRAGMA_UNROLL
  for (short j = 0; j < 4; j++) {
    const short l = 2 * j;
    const short h = 2 * j + 1;
    lo[j] = static_cast<char>(rint(float(v[l]) * inv));
    hi[j] = static_cast<char>(rint(float(v[h]) * inv));
    qsum += lo[j] + hi[j];
  }
  QS_QMM_PRAGMA_UNROLL
  for (short o = 1; o < lanes; o *= 2) {
    qsum += simd_shuffle_xor(qsum, ushort(o));
  }
  if (!valid) return;

  xq[offset / 8] = uint2(as_type<uint>(lo), as_type<uint>(hi));
  if (simd_lid % lanes == 0) {
    const float scale = amax / 127.0f;
    const int64_t K_g = int64_t(p.K / group_size);
    const int g = k / group_size;
    xs += int64_t(tid.y) * 2 * K_g;
    xs[g] = scale;
    const float sum = scale * qsum;
    const bfloat sum_hi = static_cast<bfloat>(sum);
    device bfloat* xt = (device bfloat*)(xs + K_g);
    xt[g] = sum_hi;
    xt[K_g + g] = static_cast<bfloat>(sum - float(sum_hi));
  }
}

// Explicit NAX QMM Kernel Instantiations
QS_QMM_INSTANTIATE("qs_q4_g64_mlx_qmm_t_nax_staged_bf16", qs_mlx_qmm_nax::qs_mlx_qmm_t_nax_staged_kernel, 4, false, bfloat)
QS_QMM_INSTANTIATE("qs_q4_g64_mlx_qmm_t_nax_staged_splitk_bf16", qs_mlx_qmm_nax::qs_mlx_qmm_t_nax_staged_kernel, 4, true, float)
QS_QMM_INSTANTIATE("qs_q2_g64_mlx_qmm_t_nax_staged_bf16", qs_mlx_qmm_nax::qs_mlx_qmm_t_nax_staged_kernel, 2, false, bfloat)
QS_QMM_INSTANTIATE("qs_q2_g64_mlx_qmm_t_nax_staged_splitk_bf16", qs_mlx_qmm_nax::qs_mlx_qmm_t_nax_staged_kernel, 2, true, float)

QS_QMM_INSTANTIATE("qs_q4_g64_mlx_qmm_t_nax_tgp_bm32_aln0_bf16", qs_mlx_qmm_nax::qs_mlx_qmm_t_nax_tgp_kernel, 4, 32, false)
QS_QMM_INSTANTIATE("qs_q4_g64_mlx_qmm_t_nax_tgp_bm64_aln0_bf16", qs_mlx_qmm_nax::qs_mlx_qmm_t_nax_tgp_kernel, 4, 64, false)
QS_QMM_INSTANTIATE("qs_q4_g64_mlx_qmm_t_nax_tgp_bm32_aln1_bf16", qs_mlx_qmm_nax::qs_mlx_qmm_t_nax_tgp_kernel, 4, 32, true)
QS_QMM_INSTANTIATE("qs_q4_g64_mlx_qmm_t_nax_tgp_bm64_aln1_bf16", qs_mlx_qmm_nax::qs_mlx_qmm_t_nax_tgp_kernel, 4, 64, true)

QS_QMM_INSTANTIATE("qs_q2_g64_mlx_qmm_t_nax_tgp_bm32_aln0_bf16", qs_mlx_qmm_nax::qs_mlx_qmm_t_nax_tgp_kernel, 2, 32, false)
QS_QMM_INSTANTIATE("qs_q2_g64_mlx_qmm_t_nax_tgp_bm64_aln0_bf16", qs_mlx_qmm_nax::qs_mlx_qmm_t_nax_tgp_kernel, 2, 64, false)
QS_QMM_INSTANTIATE("qs_q2_g64_mlx_qmm_t_nax_tgp_bm32_aln1_bf16", qs_mlx_qmm_nax::qs_mlx_qmm_t_nax_tgp_kernel, 2, 32, true)
QS_QMM_INSTANTIATE("qs_q2_g64_mlx_qmm_t_nax_tgp_bm64_aln1_bf16", qs_mlx_qmm_nax::qs_mlx_qmm_t_nax_tgp_kernel, 2, 64, true)

QS_QMM_INSTANTIATE("qs_q4_g64_mlx_qmm_t_int_nax_bf16", qs_mlx_qmm_nax::qs_q4_g64_mlx_qmm_t_int_nax_kernel, false, bfloat)
QS_QMM_INSTANTIATE("qs_q4_g64_mlx_qmm_t_int_nax_bm128_bf16", qs_mlx_qmm_nax::qs_q4_g64_mlx_qmm_t_int_nax_kernel, false, bfloat, 128, 8)
QS_QMM_INSTANTIATE("qs_q4_g64_mlx_qmm_t_int_nax_splitk_bf16", qs_mlx_qmm_nax::qs_q4_g64_mlx_qmm_t_int_nax_kernel, true, float)

#endif // __METAL_VERSION__ >= 400
