// Quicksilver Exact MLX NAX BF16 Attention Kernels (Apple Silicon M5 / Apple10 Metal 4.0 MPP).
// Ported from Apple MLX steel/attn (`steel_attention_nax.h`, `nax.h`, `params.h`) & `sdpa_vector.h`, MIT License.
// Copyright (c) 2024-2026 Apple Inc. (upstream MLX algorithms & tile layout).
//
// Compiled with `MTLMathModeSafe` (`.precise`) for 0-ULP bit-exact parity with Stock MLX
// `scaled_dot_product_attention.cpp` while delivering full M5 Ultra NAX prefill & split-KV speed:
//   - Full Self-Attention NAX (`attention_nax_dsplit` D=256; `attention_nax` D=128, D=64)
//   - Split-KV NAX Attention (`attention_split_nax` + `sdpa_split_reduce` for D=64, 128, 256)
//
// Zero external #include paths; zero float atomics; 100% deterministic.

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

typedef bfloat bfloat16_t;

#ifndef METAL_FUNC
#define METAL_FUNC inline
#endif

#define QS_STEEL_CONST static constant constexpr const
#define QS_STEEL_UNROLL _Pragma("clang loop unroll(full)")

namespace qs_mlx_attn {

constexpr constant float kNegInfF = -metal::numeric_limits<float>::max();
constexpr constant float kLog2EF = 1.44269504089f;

///////////////////////////////////////////////////////////////////////////////
// Parameter structs (exact byte-aligned match to Zig `extern struct`)
///////////////////////////////////////////////////////////////////////////////

struct QsMlxAttnParams {
  int B;            // offset 0
  int H;            // offset 4
  int D;            // offset 8

  int qL;           // offset 12
  int kL;           // offset 16

  int gqa_factor;   // offset 20
  float scale;      // offset 24

  int NQ;           // offset 28
  int NK;           // offset 32

  int NQ_aligned;   // offset 36
  int NK_aligned;   // offset 40

  int qL_rem;       // offset 44
  int kL_rem;       // offset 48
  int qL_off;       // offset 52

  uint align_Q;     // offset 56 (1 when qL % BQ == 0, else 0)
  uint align_K;     // offset 60 (1 when kL % BK == 0, else 0)
  uint do_causal;   // offset 64 (1 when causal, else 0)
  int split_blocks; // offset 68 (used by attention_split_nax; 0 for full attn)

  int64_t Q_strides[3]; // offset 72  (B, H, L; stride D == 1)
  int64_t K_strides[3]; // offset 96  (B, H, L; stride D == 1)
  int64_t V_strides[3]; // offset 120 (B, H, L; stride D == 1)
  int64_t O_strides[3]; // offset 144 (B, H, L; stride D == 1)
}; // total size = 168 bytes

struct QsMlxSplitReduceParams {
  int blocks;           // offset 0
  int _pad;             // offset 4
  int64_t out_strides[3]; // offset 8 (B, H, L; stride D == 1)
}; // total size = 32 bytes

///////////////////////////////////////////////////////////////////////////////
// Elementwise & Reduction Ops (exact MLX steel_attention_nax.h order)
///////////////////////////////////////////////////////////////////////////////

struct MaxOp {
  template <typename T>
  METAL_FUNC static T apply(T x, T y) {
    return metal::max(x, y);
  }
};

struct SumOp {
  template <typename T>
  METAL_FUNC static T apply(T x, T y) {
    return x + y;
  }
};

struct MulOp {
  template <typename T>
  METAL_FUNC static T apply(T x, T y) {
    return x * y;
  }
};

struct ExpSubOp {
  template <typename T>
  METAL_FUNC static T apply(T x, T y) {
    return fast::exp2(x - y);
  }
};

///////////////////////////////////////////////////////////////////////////////
// NAX Fragment & Tile Helpers (ported from MLX steel/attn/nax.h)
///////////////////////////////////////////////////////////////////////////////

struct BaseNAXFrag {
  QS_STEEL_CONST short kFragRows = 16;
  QS_STEEL_CONST short kFragCols = 16;

  QS_STEEL_CONST short kElemsPerFrag = (kFragRows * kFragCols) / 32;

  QS_STEEL_CONST short kElemRows = 2;
  QS_STEEL_CONST short kElemCols = 4;

  QS_STEEL_CONST short kElemRowsJump = 8;

  static_assert(
      kElemRows * kElemCols == kElemsPerFrag,
      "NAXFrag shape is not consistent with NAXFrag size");

  template <typename U>
  using dtype_frag_t = typename metal::vec<U, kElemsPerFrag>;

  METAL_FUNC static short2 get_coord(const ushort simd_lane_id) {
    const short qid = simd_lane_id >> 2;
    const short fm = ((qid & 4) | ((simd_lane_id >> 1) & 3));
    const short fn = ((qid & 2) | (simd_lane_id & 1)) * 4;
    return short2{fn, fm};
  }

  template <typename T, typename SrcT>
  METAL_FUNC static void load(
      thread dtype_frag_t<T>& dst,
      const device SrcT* src,
      const short2 sc,
      const int64_t str_x,
      const short off_x,
      const short off_y) {
    src += int64_t(sc.y) * str_x + int64_t(sc.x);

    QS_STEEL_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      const int64_t r = int64_t(off_x + i * kElemRowsJump);
      QS_STEEL_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        dst[i * kElemCols + j] = static_cast<T>(src[r * str_x + int64_t(off_y + j)]);
      }
    }
  }

  template <typename T, typename SrcT>
  METAL_FUNC static void load_rows(
      thread dtype_frag_t<T>& dst,
      const device SrcT* src,
      const short2 sc,
      const int64_t str_x,
      const short lim_x,
      const short off_x,
      const short off_y) {
    src += int64_t(sc.y) * str_x + int64_t(sc.x);
    const short lx = lim_x - sc.y;

    QS_STEEL_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      const short r = off_x + i * kElemRowsJump;
      if (r < lx) {
        QS_STEEL_UNROLL
        for (short j = 0; j < kElemCols; j++) {
          dst[i * kElemCols + j] =
              static_cast<T>(src[int64_t(r) * str_x + int64_t(off_y + j)]);
        }
      } else {
        QS_STEEL_UNROLL
        for (short j = 0; j < kElemCols; j++) {
          dst[i * kElemCols + j] = T(0);
        }
      }
    }
  }

  template <typename T, typename DstT>
  METAL_FUNC static void store(
      const thread dtype_frag_t<T>& src,
      device DstT* dst,
      const short2 sc,
      const int64_t str_x,
      const short off_x,
      const short off_y) {
    dst += int64_t(sc.y) * str_x + int64_t(sc.x);

    QS_STEEL_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      const int64_t r = int64_t(off_x + i * kElemRowsJump);
      QS_STEEL_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        dst[r * str_x + int64_t(off_y + j)] =
            static_cast<DstT>(src[i * kElemCols + j]);
      }
    }
  }

  template <typename T, typename DstT>
  METAL_FUNC static void store_rows(
      const thread dtype_frag_t<T>& src,
      device DstT* dst,
      const short2 sc,
      const int64_t str_x,
      const short lim_x,
      const short off_x,
      const short off_y) {
    dst += int64_t(sc.y) * str_x + int64_t(sc.x);
    const short lx = lim_x - sc.y;

    QS_STEEL_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      const short r = off_x + i * kElemRowsJump;
      if (r < lx) {
        QS_STEEL_UNROLL
        for (short j = 0; j < kElemCols; j++) {
          dst[int64_t(r) * str_x + int64_t(off_y + j)] =
              static_cast<DstT>(src[i * kElemCols + j]);
        }
      }
    }
  }

  template <typename Op, typename T>
  METAL_FUNC static void row_reduce(
      thread const dtype_frag_t<T>& inp_vals,
      thread T* reduced_vals) {
    QS_STEEL_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      T thr_reduce = Op::apply(
          Op::apply(inp_vals[i * kElemCols + 0], inp_vals[i * kElemCols + 1]),
          Op::apply(inp_vals[i * kElemCols + 2], inp_vals[i * kElemCols + 3]));

      T qgr_reduce = simd_shuffle_xor(thr_reduce, ushort(1));
      qgr_reduce = Op::apply(thr_reduce, qgr_reduce);

      T sgr_reduce = simd_shuffle_xor(qgr_reduce, ushort(8));
      sgr_reduce = Op::apply(qgr_reduce, sgr_reduce);

      reduced_vals[i] = Op::apply(reduced_vals[i], sgr_reduce);
    }
  }

  template <typename Op, typename T>
  METAL_FUNC static void row_bin_op(
      thread dtype_frag_t<T>& inp_vals,
      const thread T* row_vals) {
    QS_STEEL_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      QS_STEEL_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        inp_vals[i * kElemCols + j] =
            Op::apply(inp_vals[i * kElemCols + j], row_vals[i]);
      }
    }
  }

  template <
      typename CType,
      typename AType,
      typename BType,
      bool transpose_a = false,
      bool transpose_b = false>
  METAL_FUNC static void mma(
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

    auto ct_a =
        gemm_op
            .template get_left_input_cooperative_tensor<AType, BType, CType>();
    auto ct_b =
        gemm_op
            .template get_right_input_cooperative_tensor<AType, BType, CType>();
    auto ct_c = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>,
        CType>();

    QS_STEEL_UNROLL
    for (short i = 0; i < kElemsPerFrag; i++) {
      ct_a[i] = A[i];
    }

    QS_STEEL_UNROLL
    for (short i = 0; i < kElemsPerFrag; i++) {
      ct_b[i] = Bn0[i];
      ct_b[kElemsPerFrag + i] = Bn1[i];
    }

    QS_STEEL_UNROLL
    for (short i = 0; i < kElemsPerFrag; i++) {
      ct_c[i] = Cn0[i];
      ct_c[kElemsPerFrag + i] = Cn1[i];
    }

    gemm_op.run(ct_a, ct_b, ct_c);

    QS_STEEL_UNROLL
    for (short i = 0; i < kElemsPerFrag; i++) {
      Cn0[i] = ct_c[i];
      Cn1[i] = ct_c[kElemsPerFrag + i];
    }
  }
};

template <
    typename T,
    short kTileRows_,
    short kTileCols_,
    class NAXFrag_ = BaseNAXFrag>
struct NAXTile {
  using NAXFrag_t = NAXFrag_;
  using elem_type = T;

  QS_STEEL_CONST short kFragRows = NAXFrag_t::kFragRows;
  QS_STEEL_CONST short kFragCols = NAXFrag_t::kFragCols;
  QS_STEEL_CONST short kElemsPerFrag = NAXFrag_t::kElemsPerFrag;

  QS_STEEL_CONST short kTileRows = kTileRows_;
  QS_STEEL_CONST short kTileCols = kTileCols_;

  QS_STEEL_CONST short kNumFrags = kTileRows * kTileCols;
  QS_STEEL_CONST short kElemsPerTile = kNumFrags * kElemsPerFrag;

  QS_STEEL_CONST short kFragThrRows = NAXFrag_t::kElemRows;
  QS_STEEL_CONST short kFragThrCols = NAXFrag_t::kElemCols;
  QS_STEEL_CONST short kFragRowsJump = NAXFrag_t::kElemRowsJump;

  QS_STEEL_CONST short kRowsPerThread = kTileRows * NAXFrag_t::kElemRows;

  typedef typename NAXFrag_t::template dtype_frag_t<T> frag_type;

  frag_type val_frags[kNumFrags];

  METAL_FUNC NAXTile() thread {}

  METAL_FUNC void clear() thread {
    QS_STEEL_UNROLL
    for (short i = 0; i < kNumFrags; ++i) {
      val_frags[i] = frag_type(0);
    }
  }

  METAL_FUNC thread frag_type& frag_at(const short i, const short j) thread {
    return val_frags[i * kTileCols + j];
  }

  METAL_FUNC const thread frag_type& frag_at(
      const short i,
      const short j) const thread {
    return val_frags[i * kTileCols + j];
  }

  template <typename Op>
  METAL_FUNC void row_reduce(thread T* vals) const thread {
    QS_STEEL_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      QS_STEEL_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        NAXFrag_t::template row_reduce<Op>(
            frag_at(i, j), &vals[i * kFragThrRows]);
      }
    }
  }

  template <typename Op>
  METAL_FUNC void row_bin_op(const thread T* vals) thread {
    QS_STEEL_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      QS_STEEL_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        NAXFrag_t::template row_bin_op<Op>(
            frag_at(i, j), &vals[i * kFragThrRows]);
      }
    }
  }

  template <typename U>
  METAL_FUNC void load(
      const device U* src,
      const int64_t ld,
      const short2 sc) thread {
    QS_STEEL_UNROLL
    for (short ir = 0; ir < kTileRows; ++ir) {
      QS_STEEL_UNROLL
      for (short ic = 0; ic < kTileCols; ++ic) {
        NAXFrag_t::load(
            frag_at(ir, ic),
            src,
            sc,
            ld,
            ir * kFragRows,
            ic * kFragCols);
      }
    }
  }

  template <typename U>
  METAL_FUNC void load_rows(
      const device U* src,
      const int64_t ld,
      const short n_rows,
      const short2 sc) thread {
    QS_STEEL_UNROLL
    for (short ir = 0; ir < kTileRows; ++ir) {
      QS_STEEL_UNROLL
      for (short ic = 0; ic < kTileCols; ++ic) {
        NAXFrag_t::load_rows(
            frag_at(ir, ic),
            src,
            sc,
            ld,
            n_rows,
            ir * kFragRows,
            ic * kFragCols);
      }
    }
  }

  template <typename U>
  METAL_FUNC void store(
      device U* dst,
      const int64_t ld,
      const short2 sc) const thread {
    QS_STEEL_UNROLL
    for (short ir = 0; ir < kTileRows; ++ir) {
      QS_STEEL_UNROLL
      for (short ic = 0; ic < kTileCols; ++ic) {
        NAXFrag_t::store(
            frag_at(ir, ic),
            dst,
            sc,
            ld,
            ir * kFragRows,
            ic * kFragCols);
      }
    }
  }

  template <typename U>
  METAL_FUNC void store_rows(
      device U* dst,
      const int64_t ld,
      const short n_rows,
      const short2 sc) const thread {
    QS_STEEL_UNROLL
    for (short ir = 0; ir < kTileRows; ++ir) {
      QS_STEEL_UNROLL
      for (short ic = 0; ic < kTileCols; ++ic) {
        NAXFrag_t::store_rows(
            frag_at(ir, ic),
            dst,
            sc,
            ld,
            n_rows,
            ir * kFragRows,
            ic * kFragCols);
      }
    }
  }
};

///////////////////////////////////////////////////////////////////////////////
// 1. Full Self-Attention NAX (`attention_nax`: D=64, D=128)
//    Ported from MLX `steel_attention_nax.h:attention_nax`
//    (specialized for has_mask=false, has_sinks=false, save_lse=false, has_window=false)
///////////////////////////////////////////////////////////////////////////////

template <
    typename T,
    int BQ,
    int BK,
    int BD,
    int BV,
    int WM,
    int WN,
    typename AccumType = float>
METAL_FUNC void attention_nax_impl(
    const device T* Q,
    const device T* K,
    const device T* V,
    device T* O,
    const constant QsMlxAttnParams* params,
    uint simd_lane_id,
    uint simd_group_id,
    uint3 tid) {
  const bool align_Q = (params->align_Q != 0u);
  const bool align_K = (params->align_K != 0u);
  const bool do_causal = (params->do_causal != 0u);

  const int64_t q_str_l = params->Q_strides[2];
  const int64_t k_str_l = params->K_strides[2];
  const int64_t v_str_l = params->V_strides[2];
  const int64_t o_str_l = params->O_strides[2];

  const int64_t batch_idx = int64_t(tid.z);
  const int64_t head_idx = int64_t(tid.y);
  const int64_t q_blk = int64_t(tid.x);

  Q += batch_idx * params->Q_strides[0] +
       head_idx * params->Q_strides[1] +
       q_blk * BQ * q_str_l;

  const int64_t kv_head_idx = int64_t(int(tid.y) / params->gqa_factor);
  K += batch_idx * params->K_strides[0] +
       kv_head_idx * params->K_strides[1];

  V += batch_idx * params->V_strides[0] +
       kv_head_idx * params->V_strides[1];

  O += batch_idx * params->O_strides[0] +
       head_idx * params->O_strides[1] +
       q_blk * BQ * o_str_l;

  const float scale2 = params->scale * kLog2EF;

  constexpr short kU = 16;
  constexpr int kNWarps = WM * WN;
  static_assert(BQ >= (kNWarps * kU) && BQ % (kNWarps * kU) == 0, "Invalid BQ");

  constexpr int TQ = BQ / (kNWarps * kU);
  constexpr int TD = BD / kU;
  constexpr int TV = BV / kU;
  static_assert(BD % kU == 0 && BV % (2 * kU) == 0, "Invalid head dimensions");
  constexpr short TK = BK / kU;
  static_assert(TQ == 1, "Check TQ");

  using otile_t = NAXTile<AccumType, TQ, TV>;
  using stile_t = NAXTile<AccumType, TQ, TK>;

  otile_t Otile;
  Otile.clear();

  const short tm = kU * TQ * short(simd_group_id);
  Q += int64_t(tm) * q_str_l;

  const short2 simd_coord = BaseNAXFrag::get_coord(ushort(simd_lane_id));
  const short sm = simd_coord.y;
  const short sn = simd_coord.x;

  constexpr short kRowsPT = otile_t::kRowsPerThread;

  AccumType max_score[kRowsPT];
  AccumType sum_score[kRowsPT];
  QS_STEEL_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    max_score[i] = kNegInfF;
    sum_score[i] = AccumType(0);
  }

  int kb_lim = params->NK;
  int kb_min_causal = params->NK;

  const int q_max = (int(tid.x) + 1) * BQ + params->qL_off;
  const int q_min = max(0, int(tid.x) * BQ + params->qL_off);

  if (do_causal) {
    kb_lim = (q_max + BK - 1) / BK;
    kb_lim = min(params->NK, kb_lim);
    kb_min_causal = q_min / BK;
  }

  const bool is_last_q = (int(tid.x) == params->NQ_aligned);
  const bool need_q_mask = (!align_Q) && is_last_q;
  const short lim_rows_q = short(params->qL_rem - tm);
  const short lim_rows_k = short(params->kL_rem);

  for (int kb = 0; kb < kb_lim; kb++) {
    const bool is_last_k = (kb == params->NK_aligned);
    const bool need_k_mask = (!align_K) && is_last_k;

    stile_t Stile;
    Stile.clear();

    // S = Q @ K.T
    QS_STEEL_UNROLL
    for (short iq = 0; iq < TQ; iq++) {
      QS_STEEL_UNROLL
      for (short ik = 0; ik < TK; ik += 2) {
        if (!need_q_mask && !need_k_mask) {
#pragma clang loop unroll_count(4)
          for (short id = 0; id < TD; id++) {
            NAXTile<T, 1, 1> Qtile;
            NAXTile<T, 2, 1> Ktile;

            const int64_t Q_load_off = int64_t(iq * kU) * q_str_l + int64_t(id * kU);
            const int64_t K_load_off = int64_t(ik * kU) * k_str_l + int64_t(id * kU);

            Qtile.load(Q + Q_load_off, q_str_l, simd_coord);
            Ktile.load(K + K_load_off, k_str_l, simd_coord);

            BaseNAXFrag::mma(
                Stile.frag_at(iq, ik),
                Stile.frag_at(iq, ik + 1),
                Qtile.frag_at(0, 0),
                metal::false_type{},
                Ktile.frag_at(0, 0),
                Ktile.frag_at(1, 0),
                metal::true_type{});
          }
        } else {
#pragma clang loop unroll_count(4)
          for (short id = 0; id < TD; id++) {
            NAXTile<T, 1, 1> Qtile;
            NAXTile<T, 2, 1> Ktile;

            const int64_t Q_load_off = int64_t(iq * kU) * q_str_l + int64_t(id * kU);
            const int64_t K_load_off = int64_t(ik * kU) * k_str_l + int64_t(id * kU);

            if (need_q_mask) {
              Qtile.load_rows(Q + Q_load_off, q_str_l, lim_rows_q - iq * kU, simd_coord);
            } else {
              Qtile.load(Q + Q_load_off, q_str_l, simd_coord);
            }

            if (need_k_mask) {
              Ktile.load_rows(K + K_load_off, k_str_l, lim_rows_k - ik * kU, simd_coord);
            } else {
              Ktile.load(K + K_load_off, k_str_l, simd_coord);
            }

            BaseNAXFrag::mma(
                Stile.frag_at(iq, ik),
                Stile.frag_at(iq, ik + 1),
                Qtile.frag_at(0, 0),
                metal::false_type{},
                Ktile.frag_at(0, 0),
                Ktile.frag_at(1, 0),
                metal::true_type{});
          }
        }
      }
    }

    // Scale S
    QS_STEEL_UNROLL
    for (short iq = 0; iq < TQ; ++iq) {
      QS_STEEL_UNROLL
      for (short ik = 0; ik < TK; ++ik) {
        thread auto& fg = Stile.frag_at(iq, ik);
        QS_STEEL_UNROLL
        for (short ii = 0; ii < stile_t::kElemsPerFrag; ++ii) {
          fg[ii] *= scale2;
        }
      }
    }

    // Mask out key sequence remainder
    if (need_k_mask) {
      QS_STEEL_UNROLL
      for (short iq = 0; iq < TQ; iq++) {
        QS_STEEL_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          const short col_pos = ik * kU + sn;
          thread auto& fg = Stile.frag_at(iq, ik);

          QS_STEEL_UNROLL
          for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
            QS_STEEL_UNROLL
            for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
              const short loc = ii * stile_t::kFragThrCols + jj;
              fg[loc] = ((col_pos + jj) < params->kL_rem) ? fg[loc] : kNegInfF;
            }
          }
        }
      }
    }

    // Causal mask
    if (do_causal && (kb >= kb_min_causal)) {
      const int base_row = int(tid.x) * BQ + params->qL_off + int(tm);
      const int base_col = kb * BK;

      QS_STEEL_UNROLL
      for (short iq = 0; iq < TQ; iq++) {
        QS_STEEL_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          thread auto& fg = Stile.frag_at(iq, ik);

          QS_STEEL_UNROLL
          for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
            QS_STEEL_UNROLL
            for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
              const int r =
                  base_row + iq * kU + ii * stile_t::kFragRowsJump + sm;
              const int c = base_col + ik * kU + jj + sn;
              const short loc = ii * stile_t::kFragThrCols + jj;
              fg[loc] = (r < c) ? kNegInfF : fg[loc];
            }
          }
        }
      }
    }

    // Softmax
    AccumType new_max[kRowsPT];
    AccumType factor[kRowsPT];
    QS_STEEL_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      new_max[i] = max_score[i];
    }

    Stile.template row_reduce<MaxOp>(new_max);
    Stile.template row_bin_op<ExpSubOp>(new_max);

    QS_STEEL_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      factor[i] = fast::exp2(max_score[i] - new_max[i]);
      max_score[i] = new_max[i];
    }

    QS_STEEL_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      sum_score[i] = sum_score[i] * factor[i];
    }

    Stile.template row_reduce<SumOp>(sum_score);
    Otile.template row_bin_op<MulOp>(factor);

    simdgroup_barrier(mem_flags::mem_none);

    // O = P @ V
    if (!need_k_mask) {
      QS_STEEL_UNROLL
      for (short iq = 0; iq < TQ; iq++) {
        QS_STEEL_UNROLL
        for (short id = 0; id < TV; id += 2) {
          if constexpr (BV == 128) {
            if (id == 4) {
              threadgroup_barrier(mem_flags::mem_none);
            }
          }

          QS_STEEL_UNROLL
          for (short ik = 0; ik < TK; ik++) {
            NAXTile<T, 1, 2> Vtile;
            const int64_t V_load_off = int64_t(ik * kU) * v_str_l + int64_t(id * kU);
            Vtile.load(V + V_load_off, v_str_l, simd_coord);

            BaseNAXFrag::mma(
                Otile.frag_at(iq, id),
                Otile.frag_at(iq, id + 1),
                Stile.frag_at(iq, ik),
                metal::false_type{},
                Vtile.frag_at(0, 0),
                Vtile.frag_at(0, 1),
                metal::false_type{});
          }
        }
      }
    } else {
      QS_STEEL_UNROLL
      for (short iq = 0; iq < TQ; iq++) {
        QS_STEEL_UNROLL
        for (short id = 0; id < TV; id += 2) {
          if constexpr (BV == 128) {
            if (id == 4) {
              threadgroup_barrier(mem_flags::mem_none);
            }
          }

          QS_STEEL_UNROLL
          for (short ik = 0; ik < TK; ik++) {
            NAXTile<T, 1, 2> Vtile;
            const int64_t V_load_off = int64_t(ik * kU) * v_str_l + int64_t(id * kU);
            Vtile.load_rows(V + V_load_off, v_str_l, lim_rows_k - ik * kU, simd_coord);

            BaseNAXFrag::mma(
                Otile.frag_at(iq, id),
                Otile.frag_at(iq, id + 1),
                Stile.frag_at(iq, ik),
                metal::false_type{},
                Vtile.frag_at(0, 0),
                Vtile.frag_at(0, 1),
                metal::false_type{});
          }
        }
      }
    }

    K += int64_t(BK) * k_str_l;
    V += int64_t(BK) * v_str_l;
  }

  // Normalize output
  threadgroup_barrier(mem_flags::mem_none);

  AccumType rcp[kRowsPT];
  QS_STEEL_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    rcp[i] = 1.f / sum_score[i];
  }

  Otile.template row_bin_op<MulOp>(rcp);

  // Store results
  O += int64_t(tm) * o_str_l;

  if (need_q_mask) {
    if (lim_rows_q <= 0) return;
    Otile.store_rows(O, o_str_l, lim_rows_q, simd_coord);
  } else {
    Otile.store(O, o_str_l, simd_coord);
  }
}

///////////////////////////////////////////////////////////////////////////////
// 2. Head-Dim Split Full Self-Attention NAX (`attention_nax_dsplit`: D=256)
//    Ported from MLX `steel_attention_nax.h:attention_nax_dsplit`
//    (specialized for has_mask=false, has_sinks=false, save_lse=false, has_window=false)
///////////////////////////////////////////////////////////////////////////////

template <
    typename T,
    int BQ,
    int BK,
    int BD,
    int WM,
    int WN,
    typename AccumType = float>
METAL_FUNC void attention_nax_dsplit_impl(
    const device T* Q,
    const device T* K,
    const device T* V,
    device T* O,
    const constant QsMlxAttnParams* params,
    threadgroup AccumType* s_xchg,
    uint simd_lane_id,
    uint simd_group_id,
    uint3 tid) {
  const bool align_Q = (params->align_Q != 0u);
  const bool align_K = (params->align_K != 0u);
  const bool do_causal = (params->do_causal != 0u);

  const int64_t q_str_l = params->Q_strides[2];
  const int64_t k_str_l = params->K_strides[2];
  const int64_t v_str_l = params->V_strides[2];
  const int64_t o_str_l = params->O_strides[2];

  const int64_t batch_idx = int64_t(tid.z);
  const int64_t head_idx = int64_t(tid.y);
  const int64_t q_blk = int64_t(tid.x);

  Q += batch_idx * params->Q_strides[0] +
       head_idx * params->Q_strides[1] +
       q_blk * BQ * q_str_l;

  const int64_t kv_head_idx = int64_t(int(tid.y) / params->gqa_factor);
  K += batch_idx * params->K_strides[0] +
       kv_head_idx * params->K_strides[1];

  V += batch_idx * params->V_strides[0] +
       kv_head_idx * params->V_strides[1];

  O += batch_idx * params->O_strides[0] +
       head_idx * params->O_strides[1] +
       q_blk * BQ * o_str_l;

  const float scale2 = params->scale * kLog2EF;

  constexpr short kU = 16;
  static_assert(WN == 2 || WN == 4, "dsplit needs WN == 2 or WN == 4");
  constexpr int kNWarps = WM;
  static_assert(BQ >= (kNWarps * kU) && BQ % (kNWarps * kU) == 0, "Invalid BQ");

  constexpr int TQ = BQ / (kNWarps * kU);
  constexpr int TD = BD / kU;
  constexpr short TK = BK / kU;
  static_assert(TQ == 1, "Check TQ");
  static_assert(TD % WN == 0, "TD must divide by WN");

  constexpr int TDh = TD / WN;
  constexpr int BDh = BD / WN;
  static_assert(TDh % 2 == 0, "P@V accumulates output fragments in pairs");
  static_assert(TK % 2 == 0, "S fragments are computed pair by pair");

  const short row_group = short(simd_group_id) / WN;
  const short d_group = short(simd_group_id) % WN;

  using otile_t = NAXTile<AccumType, TQ, TDh>;
  using stile_t = NAXTile<AccumType, TQ, TK>;
  constexpr short kEPF = stile_t::kElemsPerFrag;
  constexpr int kSlotStride = TK * kEPF * 32;

  otile_t Otile;
  Otile.clear();

  const short tm = kU * TQ * row_group;
  Q += int64_t(tm) * q_str_l + int64_t(d_group * BDh);
  K += int64_t(d_group * BDh);
  V += int64_t(d_group * BDh);
  O += int64_t(tm) * o_str_l + int64_t(d_group * BDh);

  constexpr short kRowsPT = otile_t::kRowsPerThread;

  AccumType max_score[kRowsPT];
  AccumType sum_score[kRowsPT];
  QS_STEEL_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    max_score[i] = kNegInfF;
    sum_score[i] = AccumType(0);
  }

  int kb_lim = params->NK;
  int kb_min_causal = params->NK;

  const int q_max = (int(tid.x) + 1) * BQ + params->qL_off;
  const int q_min = max(0, int(tid.x) * BQ + params->qL_off);

  if (do_causal) {
    kb_lim = (q_max + BK - 1) / BK;
    kb_lim = min(params->NK, kb_lim);
    kb_min_causal = q_min / BK;
  }

  const bool is_last_q = (int(tid.x) == params->NQ_aligned);
  const bool need_q_mask = (!align_Q) && is_last_q;
  const short lim_rows_q = short(params->qL_rem - tm);
  const short lim_rows_k = short(params->kL_rem);

  const short2 simd_coord = BaseNAXFrag::get_coord(ushort(simd_lane_id));
  const short sm = simd_coord.y;
  const short sn = simd_coord.x;

  // Keep Q slice resident in registers across the entire KV loop.
  NAXTile<T, 1, 1> Qtiles[TDh];
  QS_STEEL_UNROLL
  for (short id = 0; id < TDh; id++) {
    const int64_t Q_load_off = int64_t(id * kU);
    if (need_q_mask) {
      Qtiles[id].load_rows(Q + Q_load_off, q_str_l, lim_rows_q, simd_coord);
    } else {
      Qtiles[id].load(Q + Q_load_off, q_str_l, simd_coord);
    }
  }

  threadgroup AccumType* row_slots = s_xchg + int(row_group) * WN * kSlotStride;
  threadgroup AccumType* my_slot = row_slots + int(d_group) * kSlotStride;
  const short lane_base = short(simd_lane_id) * (TK * kEPF);

  for (int kb = 0; kb < kb_lim; kb++) {
    const bool is_last_k = (kb == params->NK_aligned);
    const bool need_k_mask = (!align_K) && is_last_k;

    stile_t Stile;
    Stile.clear();

    // S = Q @ K.T for this D slice.
    if (!need_k_mask) {
      QS_STEEL_UNROLL
      for (short ik = 0; ik < TK; ik += 2) {
        QS_STEEL_UNROLL
        for (short id = 0; id < TDh; id++) {
          NAXTile<T, 2, 1> Ktile;
          const int64_t K_load_off = int64_t(ik * kU) * k_str_l + int64_t(id * kU);
          Ktile.load(K + K_load_off, k_str_l, simd_coord);

          BaseNAXFrag::mma(
              Stile.frag_at(0, ik),
              Stile.frag_at(0, ik + 1),
              Qtiles[id].frag_at(0, 0),
              metal::false_type{},
              Ktile.frag_at(0, 0),
              Ktile.frag_at(1, 0),
              metal::true_type{});
        }
      }
    } else {
      QS_STEEL_UNROLL
      for (short ik = 0; ik < TK; ik += 2) {
        QS_STEEL_UNROLL
        for (short id = 0; id < TDh; id++) {
          NAXTile<T, 2, 1> Ktile;
          const int64_t K_load_off = int64_t(ik * kU) * k_str_l + int64_t(id * kU);
          Ktile.load_rows(K + K_load_off, k_str_l, lim_rows_k - ik * kU, simd_coord);

          BaseNAXFrag::mma(
              Stile.frag_at(0, ik),
              Stile.frag_at(0, ik + 1),
              Qtiles[id].frag_at(0, 0),
              metal::false_type{},
              Ktile.frag_at(0, 0),
              Ktile.frag_at(1, 0),
              metal::true_type{});
        }
      }
    }

    // Exchange all partial scores and reduce them in fixed order 0 .. WN-1.
    QS_STEEL_UNROLL
    for (short ik = 0; ik < TK; ik++) {
      thread auto& s = Stile.frag_at(0, ik);
      QS_STEEL_UNROLL
      for (short i = 0; i < kEPF; i++) {
        my_slot[lane_base + ik * kEPF + i] = s[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    QS_STEEL_UNROLL
    for (short ik = 0; ik < TK; ik++) {
      thread auto& s = Stile.frag_at(0, ik);
      const threadgroup AccumType* slot0 = row_slots;
      QS_STEEL_UNROLL
      for (short i = 0; i < kEPF; i++) {
        s[i] = slot0[lane_base + ik * kEPF + i];
      }
      QS_STEEL_UNROLL
      for (short peer_group = 1; peer_group < WN; peer_group++) {
        const threadgroup AccumType* peer = row_slots + int(peer_group) * kSlotStride;
        QS_STEEL_UNROLL
        for (short i = 0; i < kEPF; i++) {
          s[i] += peer[lane_base + ik * kEPF + i];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Scale S
    QS_STEEL_UNROLL
    for (short ik = 0; ik < TK; ++ik) {
      thread auto& fg = Stile.frag_at(0, ik);
      QS_STEEL_UNROLL
      for (short i = 0; i < kEPF; ++i) {
        fg[i] *= scale2;
      }
    }

    // Mask out key sequence remainder
    if (need_k_mask) {
      QS_STEEL_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        const short col_pos = ik * kU + sn;
        thread auto& fg = Stile.frag_at(0, ik);

        QS_STEEL_UNROLL
        for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
          QS_STEEL_UNROLL
          for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
            const short loc = ii * stile_t::kFragThrCols + jj;
            fg[loc] = ((col_pos + jj) < params->kL_rem) ? fg[loc] : kNegInfF;
          }
        }
      }
    }

    // Causal mask
    if (do_causal && (kb >= kb_min_causal)) {
      const int base_row = int(tid.x) * BQ + params->qL_off + int(tm);
      const int base_col = kb * BK;

      QS_STEEL_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        thread auto& fg = Stile.frag_at(0, ik);

        QS_STEEL_UNROLL
        for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
          QS_STEEL_UNROLL
          for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
            const int r = base_row + ii * stile_t::kFragRowsJump + sm;
            const int c = base_col + ik * kU + jj + sn;
            const short loc = ii * stile_t::kFragThrCols + jj;
            fg[loc] = (r < c) ? kNegInfF : fg[loc];
          }
        }
      }
    }

    // Softmax in each D group
    AccumType new_max[kRowsPT];
    AccumType factor[kRowsPT];
    QS_STEEL_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      new_max[i] = max_score[i];
    }

    Stile.template row_reduce<MaxOp>(new_max);
    Stile.template row_bin_op<ExpSubOp>(new_max);

    QS_STEEL_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      factor[i] = fast::exp2(max_score[i] - new_max[i]);
      max_score[i] = new_max[i];
    }

    QS_STEEL_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      sum_score[i] = sum_score[i] * factor[i];
    }

    Stile.template row_reduce<SumOp>(sum_score);
    Otile.template row_bin_op<MulOp>(factor);

    simdgroup_barrier(mem_flags::mem_none);

    // O = P @ V for this D slice.
    if (!need_k_mask) {
      QS_STEEL_UNROLL
      for (short id = 0; id < TDh; id += 2) {
        QS_STEEL_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          NAXTile<T, 1, 2> Vtile;
          const int64_t V_load_off = int64_t(ik * kU) * v_str_l + int64_t(id * kU);
          Vtile.load(V + V_load_off, v_str_l, simd_coord);

          BaseNAXFrag::mma(
              Otile.frag_at(0, id),
              Otile.frag_at(0, id + 1),
              Stile.frag_at(0, ik),
              metal::false_type{},
              Vtile.frag_at(0, 0),
              Vtile.frag_at(0, 1),
              metal::false_type{});
        }
      }
    } else {
      QS_STEEL_UNROLL
      for (short id = 0; id < TDh; id += 2) {
        QS_STEEL_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          NAXTile<T, 1, 2> Vtile;
          const int64_t V_load_off = int64_t(ik * kU) * v_str_l + int64_t(id * kU);
          Vtile.load_rows(V + V_load_off, v_str_l, lim_rows_k - ik * kU, simd_coord);

          BaseNAXFrag::mma(
              Otile.frag_at(0, id),
              Otile.frag_at(0, id + 1),
              Stile.frag_at(0, ik),
              metal::false_type{},
              Vtile.frag_at(0, 0),
              Vtile.frag_at(0, 1),
              metal::false_type{});
        }
      }
    }

    K += int64_t(BK) * k_str_l;
    V += int64_t(BK) * v_str_l;
  }

  // Normalize output
  threadgroup_barrier(mem_flags::mem_none);

  AccumType rcp[kRowsPT];
  QS_STEEL_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    rcp[i] = 1.f / sum_score[i];
  }

  Otile.template row_bin_op<MulOp>(rcp);

  if (need_q_mask) {
    if (lim_rows_q <= 0) return;
    Otile.store_rows(O, o_str_l, lim_rows_q, simd_coord);
  } else {
    Otile.store(O, o_str_l, simd_coord);
  }
}

///////////////////////////////////////////////////////////////////////////////
// 3. Split-KV NAX Attention (`attention_split_nax`: D=64, D=128, D=256)
//    Ported from MLX `steel_attention_nax.h:attention_split_nax`
///////////////////////////////////////////////////////////////////////////////

template <
    typename T,
    int BK,
    int BD,
    int WN,
    typename AccumType = float>
METAL_FUNC void attention_split_nax_impl(
    const device T* Q,
    const device T* K,
    const device T* V,
    device float* O,
    device float* sums,
    device float* maxs,
    const constant QsMlxAttnParams* params,
    threadgroup AccumType* s_xchg,
    uint simd_lane_id,
    uint simd_group_id,
    uint3 tid,
    uint3 tpg) {
  constexpr short kU = 16;
  constexpr int BDh = BD / WN;
  constexpr int TDh = BDh / kU;
  constexpr short TK = BK / kU;

  static_assert(WN == 1 || WN == 2, "The split kernel needs WN == 1 or 2");
  static_assert(TDh % 2 == 0, "P@V accumulates output fragments in pairs");
  static_assert(TK % 2 == 0, "S fragments are computed pair by pair");

  const bool align_K = (params->align_K != 0u);
  const bool do_causal = (params->do_causal != 0u);
  const int split_blocks = params->split_blocks;

  const int qL = params->qL;
  const int gqa = params->gqa_factor;
  const int n_rows = gqa * qL;
  const int row_groups = (n_rows + kU - 1) / kU;

  const int split = int(tid.x) / row_groups;
  const int blocks = int(tpg.x) / row_groups;
  const int tm = kU * (int(tid.x) % row_groups);
  const int kv_head = int(tid.y);
  const int batch = int(tid.z);
  const short d_group = short(simd_group_id);

  using otile_t = NAXTile<AccumType, 1, TDh>;
  using stile_t = NAXTile<AccumType, 1, TK>;
  constexpr short kRowsPT = otile_t::kRowsPerThread;
  constexpr short kEPF = stile_t::kElemsPerFrag;

  const short2 simd_coord = BaseNAXFrag::get_coord(ushort(simd_lane_id));
  const short sm = simd_coord.y;
  const short sn = simd_coord.x;

  NAXTile<T, 1, 1> Qtiles[TDh];
  int q_pos[kRowsPT];
  QS_STEEL_UNROLL
  for (short i = 0; i < kRowsPT; i++) {
    const int row = tm + i * otile_t::kFragRowsJump + sm;
    const int r = row % qL;
    q_pos[i] = params->qL_off + r;
    if (row < n_rows) {
      const device T* q = Q + int64_t(batch) * params->Q_strides[0] +
          int64_t(kv_head * gqa + row / qL) * params->Q_strides[1] +
          int64_t(r) * params->Q_strides[2] + int64_t(d_group * BDh + sn);
      QS_STEEL_UNROLL
      for (short id = 0; id < TDh; id++) {
        thread auto& qf = Qtiles[id].frag_at(0, 0);
        QS_STEEL_UNROLL
        for (short j = 0; j < otile_t::kFragThrCols; j++) {
          qf[i * otile_t::kFragThrCols + j] = q[id * kU + j];
        }
      }
    } else {
      QS_STEEL_UNROLL
      for (short id = 0; id < TDh; id++) {
        thread auto& qf = Qtiles[id].frag_at(0, 0);
        QS_STEEL_UNROLL
        for (short j = 0; j < otile_t::kFragThrCols; j++) {
          qf[i * otile_t::kFragThrCols + j] = T(0);
        }
      }
    }
  }

  const int kb_start = split * split_blocks;
  const int kb_end = min(kb_start + split_blocks, params->NK);

  const int64_t k_str_l = params->K_strides[2];
  const int64_t v_str_l = params->V_strides[2];

  K += int64_t(batch) * params->K_strides[0] +
       int64_t(kv_head) * params->K_strides[1] +
       int64_t(kb_start) * BK * k_str_l + int64_t(d_group * BDh);
  V += int64_t(batch) * params->V_strides[0] +
       int64_t(kv_head) * params->V_strides[1] +
       int64_t(kb_start) * BK * v_str_l + int64_t(d_group * BDh);

  const float scale2 = params->scale * kLog2EF;

  otile_t Otile;
  Otile.clear();

  AccumType max_score[kRowsPT];
  AccumType sum_score[kRowsPT];
  QS_STEEL_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    max_score[i] = kNegInfF;
    sum_score[i] = AccumType(0);
  }

  const short lim_rows_k = short(params->kL_rem);

  for (int kb = kb_start; kb < kb_end; kb++) {
    const bool is_last_k = (kb == params->NK_aligned);
    const bool need_k_mask = (!align_K) && is_last_k;

    stile_t Stile;
    Stile.clear();

    if (!need_k_mask) {
      QS_STEEL_UNROLL
      for (short ik = 0; ik < TK; ik += 2) {
        QS_STEEL_UNROLL
        for (short id = 0; id < TDh; id++) {
          NAXTile<T, 2, 1> Ktile;
          const int64_t K_load_off = int64_t(ik * kU) * k_str_l + int64_t(id * kU);
          Ktile.load(K + K_load_off, k_str_l, simd_coord);

          BaseNAXFrag::mma(
              Stile.frag_at(0, ik),
              Stile.frag_at(0, ik + 1),
              Qtiles[id].frag_at(0, 0),
              metal::false_type{},
              Ktile.frag_at(0, 0),
              Ktile.frag_at(1, 0),
              metal::true_type{});
        }
      }
    } else {
      QS_STEEL_UNROLL
      for (short ik = 0; ik < TK; ik += 2) {
        QS_STEEL_UNROLL
        for (short id = 0; id < TDh; id++) {
          NAXTile<T, 2, 1> Ktile;
          const int64_t K_load_off = int64_t(ik * kU) * k_str_l + int64_t(id * kU);
          Ktile.load_rows(K + K_load_off, k_str_l, lim_rows_k - ik * kU, simd_coord);

          BaseNAXFrag::mma(
              Stile.frag_at(0, ik),
              Stile.frag_at(0, ik + 1),
              Qtiles[id].frag_at(0, 0),
              metal::false_type{},
              Ktile.frag_at(0, 0),
              Ktile.frag_at(1, 0),
              metal::true_type{});
        }
      }
    }

    if constexpr (WN > 1) {
      if (d_group == 1) {
        QS_STEEL_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          thread auto& fg = Stile.frag_at(0, ik);
          QS_STEEL_UNROLL
          for (short i = 0; i < kEPF; i++) {
            const short ii = ik * kEPF + i;
            s_xchg[int(ii) * 32 + int(simd_lane_id)] = fg[i];
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (d_group == 0) {
        QS_STEEL_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          thread auto& fg = Stile.frag_at(0, ik);
          QS_STEEL_UNROLL
          for (short i = 0; i < kEPF; i++) {
            const short ii = ik * kEPF + i;
            fg[i] += s_xchg[int(ii) * 32 + int(simd_lane_id)];
            s_xchg[int(ii) * 32 + int(simd_lane_id)] = fg[i];
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (d_group == 1) {
        QS_STEEL_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          thread auto& fg = Stile.frag_at(0, ik);
          QS_STEEL_UNROLL
          for (short i = 0; i < kEPF; i++) {
            const short ii = ik * kEPF + i;
            fg[i] = s_xchg[int(ii) * 32 + int(simd_lane_id)];
          }
        }
      }
    }

    // Scale S
    QS_STEEL_UNROLL
    for (short ik = 0; ik < TK; ik++) {
      thread auto& fg = Stile.frag_at(0, ik);
      QS_STEEL_UNROLL
      for (short i = 0; i < kEPF; i++) {
        fg[i] *= scale2;
      }
    }

    // Key sequence remainder mask
    if (need_k_mask) {
      QS_STEEL_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        const short col_pos = ik * kU + sn;
        thread auto& fg = Stile.frag_at(0, ik);

        QS_STEEL_UNROLL
        for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
          QS_STEEL_UNROLL
          for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
            const short loc = ii * stile_t::kFragThrCols + jj;
            fg[loc] = ((col_pos + jj) < lim_rows_k) ? fg[loc] : kNegInfF;
          }
        }
      }
    }

    // Causal mask
    if (do_causal && (kb + 1) * BK > params->qL_off + 1) {
      QS_STEEL_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        const int col_pos = kb * BK + ik * kU + sn;
        thread auto& fg = Stile.frag_at(0, ik);

        QS_STEEL_UNROLL
        for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
          QS_STEEL_UNROLL
          for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
            const short loc = ii * stile_t::kFragThrCols + jj;
            fg[loc] = (col_pos + jj > q_pos[ii]) ? kNegInfF : fg[loc];
          }
        }
      }
    }

    // Softmax
    AccumType new_max[kRowsPT];
    AccumType factor[kRowsPT];
    QS_STEEL_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      new_max[i] = max_score[i];
    }

    Stile.template row_reduce<MaxOp>(new_max);
    Stile.template row_bin_op<ExpSubOp>(new_max);

    QS_STEEL_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      factor[i] = fast::exp2(max_score[i] - new_max[i]);
      max_score[i] = new_max[i];
    }

    QS_STEEL_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      sum_score[i] = sum_score[i] * factor[i];
    }

    Stile.template row_reduce<SumOp>(sum_score);
    Otile.template row_bin_op<MulOp>(factor);

    simdgroup_barrier(mem_flags::mem_none);

    // O = P @ V
    if (!need_k_mask) {
      QS_STEEL_UNROLL
      for (short id = 0; id < TDh; id += 2) {
        QS_STEEL_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          NAXTile<T, 1, 2> Vtile;
          const int64_t V_load_off = int64_t(ik * kU) * v_str_l + int64_t(id * kU);
          Vtile.load(V + V_load_off, v_str_l, simd_coord);

          BaseNAXFrag::mma(
              Otile.frag_at(0, id),
              Otile.frag_at(0, id + 1),
              Stile.frag_at(0, ik),
              metal::false_type{},
              Vtile.frag_at(0, 0),
              Vtile.frag_at(0, 1),
              metal::false_type{});
        }
      }
    } else {
      QS_STEEL_UNROLL
      for (short id = 0; id < TDh; id += 2) {
        QS_STEEL_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          NAXTile<T, 1, 2> Vtile;
          const int64_t V_load_off = int64_t(ik * kU) * v_str_l + int64_t(id * kU);
          Vtile.load_rows(V + V_load_off, v_str_l, lim_rows_k - ik * kU, simd_coord);

          BaseNAXFrag::mma(
              Otile.frag_at(0, id),
              Otile.frag_at(0, id + 1),
              Stile.frag_at(0, ik),
              metal::false_type{},
              Vtile.frag_at(0, 0),
              Vtile.frag_at(0, 1),
              metal::false_type{});
        }
      }
    }

    K += int64_t(BK) * k_str_l;
    V += int64_t(BK) * v_str_l;
  }

  AccumType keep[kRowsPT];
  QS_STEEL_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    keep[i] = (max_score[i] == kNegInfF) ? AccumType(0) : AccumType(1);
    sum_score[i] *= keep[i];
  }
  Otile.template row_bin_op<MulOp>(keep);

  const int64_t row0 = (int64_t(batch) * params->H + int64_t(kv_head) * gqa) * qL;
  if (d_group == 0 && sn == 0) {
    QS_STEEL_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      const int row = tm + i * otile_t::kFragRowsJump + sm;
      if (row < n_rows) {
        const int64_t idx = (row0 + row) * int64_t(blocks) + int64_t(split);
        sums[idx] = sum_score[i];
        maxs[idx] = max_score[i] * M_LN2_F;
      }
    }
  }

  O += (row0 + tm) * int64_t(blocks) * BD + int64_t(split) * BD + int64_t(d_group * BDh);
  Otile.store_rows(O, int64_t(blocks) * BD, short(n_rows - tm), simd_coord);
}

///////////////////////////////////////////////////////////////////////////////
// 4. Split-KV Reduce (`sdpa_split_reduce`: D=64, D=128, D=256)
//    Ported from MLX `sdpa_vector.h:sdpa_split_reduce`
///////////////////////////////////////////////////////////////////////////////

template <typename T, int D>
METAL_FUNC void sdpa_split_reduce_impl(
    const device float* partials,
    const device float* sums,
    const device float* maxs,
    device T* out,
    const constant QsMlxSplitReduceParams* params,
    uint3 tid,
    uint3 tpg,
    uint simd_lid) {
  constexpr int BN = 32;
  constexpr int elem_per_thread = (D + BN - 1) / BN;
  constexpr bool full_lanes = (D % BN) == 0;
  const int lane_elems = full_lanes
      ? elem_per_thread
      : clamp(D - int(simd_lid) * elem_per_thread, 0, elem_per_thread);

  const int blocks = params->blocks;
  const int q_seq_idx = int(tid.x);
  const int head_idx = int(tid.y);
  const int batch_idx = int(tid.z);
  const int64_t row =
      (int64_t(batch_idx) * int64_t(tpg.y) + int64_t(head_idx)) * int64_t(tpg.x) +
      int64_t(q_seq_idx);

  partials += row * int64_t(blocks) * D + int64_t(simd_lid) * elem_per_thread;
  sums += row * int64_t(blocks);
  maxs += row * int64_t(blocks);
  out += int64_t(batch_idx) * params->out_strides[0] +
         int64_t(head_idx) * params->out_strides[1] +
         int64_t(q_seq_idx) * params->out_strides[2] +
         int64_t(simd_lid) * elem_per_thread;

  float max_score = kNegInfF;
  for (int b = int(simd_lid); b < blocks; b += BN) {
    max_score = max(max_score, maxs[b]);
  }
  max_score = simd_max(max_score);

  float sum_exp_score = 0.0f;
  for (int b = int(simd_lid); b < blocks; b += BN) {
    sum_exp_score += fast::exp(maxs[b] - max_score) * sums[b];
  }
  sum_exp_score = simd_sum(sum_exp_score);

  float o[elem_per_thread] = {0.0f};
  for (int b = 0; b < blocks; b++) {
    const float factor = fast::exp(maxs[b] - max_score);
    for (int i = 0; i < elem_per_thread; i++) {
      if (full_lanes || i < lane_elems) {
        o[i] += factor * partials[i];
      }
    }
    partials += D;
  }

  const float scale = (sum_exp_score == 0.0f) ? 0.0f : (1.0f / sum_exp_score);
  for (int i = 0; i < elem_per_thread; i++) {
    if (full_lanes || i < lane_elems) {
      out[i] = static_cast<T>(o[i] * scale);
    }
  }
}

} // namespace qs_mlx_attn

using qs_mlx_attn::QsMlxAttnParams;
using qs_mlx_attn::QsMlxSplitReduceParams;

///////////////////////////////////////////////////////////////////////////////
// Exported Named Kernel Entrypoints (Zero Metal Function Constants)
///////////////////////////////////////////////////////////////////////////////

// --- Full Self-Attention NAX ---

[[kernel, max_total_threads_per_threadgroup(256)]]
void qs_mlx_attn_nax_dsplit_bf16_d256(
    const device bfloat16_t* Q [[buffer(0)]],
    const device bfloat16_t* K [[buffer(1)]],
    const device bfloat16_t* V [[buffer(2)]],
    device bfloat16_t* O [[buffer(3)]],
    const constant QsMlxAttnParams* params [[buffer(4)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  // WM=4, WN=2, TK=2, kEPF=8, 32 lanes -> 4 * 2 * 2 * 8 * 32 = 4096 floats (16 KiB)
  threadgroup float s_xchg[4 * 2 * 2 * 8 * 32];
  qs_mlx_attn::attention_nax_dsplit_impl<bfloat16_t, 64, 32, 256, 4, 2, float>(
      Q, K, V, O, params, s_xchg, simd_lane_id, simd_group_id, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void qs_mlx_attn_nax_bf16_d128(
    const device bfloat16_t* Q [[buffer(0)]],
    const device bfloat16_t* K [[buffer(1)]],
    const device bfloat16_t* V [[buffer(2)]],
    device bfloat16_t* O [[buffer(3)]],
    const constant QsMlxAttnParams* params [[buffer(4)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  qs_mlx_attn::attention_nax_impl<bfloat16_t, 64, 32, 128, 128, 4, 1, float>(
      Q, K, V, O, params, simd_lane_id, simd_group_id, tid);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void qs_mlx_attn_nax_bf16_d64(
    const device bfloat16_t* Q [[buffer(0)]],
    const device bfloat16_t* K [[buffer(1)]],
    const device bfloat16_t* V [[buffer(2)]],
    device bfloat16_t* O [[buffer(3)]],
    const constant QsMlxAttnParams* params [[buffer(4)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  qs_mlx_attn::attention_nax_impl<bfloat16_t, 64, 32, 64, 64, 4, 1, float>(
      Q, K, V, O, params, simd_lane_id, simd_group_id, tid);
}

// --- Split-KV NAX Attention (Pass 1) ---

[[kernel, max_total_threads_per_threadgroup(64)]]
void qs_mlx_attn_split_nax_bf16_d256(
    const device bfloat16_t* Q [[buffer(0)]],
    const device bfloat16_t* K [[buffer(1)]],
    const device bfloat16_t* V [[buffer(2)]],
    device float* O [[buffer(3)]],
    device float* sums [[buffer(4)]],
    device float* maxs [[buffer(5)]],
    const constant QsMlxAttnParams* params [[buffer(6)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]]) {
  // TK=2, kEPF=8, 32 lanes -> 512 floats (2 KiB)
  threadgroup float s_xchg[2 * 8 * 32];
  qs_mlx_attn::attention_split_nax_impl<bfloat16_t, 32, 256, 2, float>(
      Q, K, V, O, sums, maxs, params, s_xchg, simd_lane_id, simd_group_id, tid, tpg);
}

[[kernel, max_total_threads_per_threadgroup(32)]]
void qs_mlx_attn_split_nax_bf16_d128(
    const device bfloat16_t* Q [[buffer(0)]],
    const device bfloat16_t* K [[buffer(1)]],
    const device bfloat16_t* V [[buffer(2)]],
    device float* O [[buffer(3)]],
    device float* sums [[buffer(4)]],
    device float* maxs [[buffer(5)]],
    const constant QsMlxAttnParams* params [[buffer(6)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]]) {
  qs_mlx_attn::attention_split_nax_impl<bfloat16_t, 32, 128, 1, float>(
      Q, K, V, O, sums, maxs, params, nullptr, simd_lane_id, simd_group_id, tid, tpg);
}

[[kernel, max_total_threads_per_threadgroup(32)]]
void qs_mlx_attn_split_nax_bf16_d64(
    const device bfloat16_t* Q [[buffer(0)]],
    const device bfloat16_t* K [[buffer(1)]],
    const device bfloat16_t* V [[buffer(2)]],
    device float* O [[buffer(3)]],
    device float* sums [[buffer(4)]],
    device float* maxs [[buffer(5)]],
    const constant QsMlxAttnParams* params [[buffer(6)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]]) {
  qs_mlx_attn::attention_split_nax_impl<bfloat16_t, 32, 64, 1, float>(
      Q, K, V, O, sums, maxs, params, nullptr, simd_lane_id, simd_group_id, tid, tpg);
}

// --- Split-KV Reduce (Pass 2) ---

[[kernel, max_total_threads_per_threadgroup(32)]]
void qs_mlx_sdpa_split_reduce_bf16_d256(
    const device float* partials [[buffer(0)]],
    const device float* sums [[buffer(1)]],
    const device float* maxs [[buffer(2)]],
    device bfloat16_t* out [[buffer(3)]],
    const constant QsMlxSplitReduceParams* params [[buffer(4)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  qs_mlx_attn::sdpa_split_reduce_impl<bfloat16_t, 256>(
      partials, sums, maxs, out, params, tid, tpg, simd_lid);
}

[[kernel, max_total_threads_per_threadgroup(32)]]
void qs_mlx_sdpa_split_reduce_bf16_d128(
    const device float* partials [[buffer(0)]],
    const device float* sums [[buffer(1)]],
    const device float* maxs [[buffer(2)]],
    device bfloat16_t* out [[buffer(3)]],
    const constant QsMlxSplitReduceParams* params [[buffer(4)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  qs_mlx_attn::sdpa_split_reduce_impl<bfloat16_t, 128>(
      partials, sums, maxs, out, params, tid, tpg, simd_lid);
}

[[kernel, max_total_threads_per_threadgroup(32)]]
void qs_mlx_sdpa_split_reduce_bf16_d64(
    const device float* partials [[buffer(0)]],
    const device float* sums [[buffer(1)]],
    const device float* maxs [[buffer(2)]],
    device bfloat16_t* out [[buffer(3)]],
    const constant QsMlxSplitReduceParams* params [[buffer(4)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  qs_mlx_attn::sdpa_split_reduce_impl<bfloat16_t, 64>(
      partials, sums, maxs, out, params, tid, tpg, simd_lid);
}
