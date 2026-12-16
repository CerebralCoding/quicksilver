// Case 4: Compile-Time `(kAlignM, kAlignN)`-Specialized Fused NAX GEMM
// (from Apple MLX `steel_gemm_fused_nax.h`, 0-ULP bit-exact, zero runtime 4-way `dispatch_bool`).
// Prepended with `qs_mlx_nax_gemm.metal` shared NAX primitives and a single `QS_INSTANTIATE_KERNEL`
// per `(BM, BN, BK, WM, WN, transpose_b, kAlignM, kAlignN)` at comptime in `mlx_nax_gemm.zig`.

template <
    typename T,
    int BM,
    int BN,
    int BK,
    int WM,
    int WN,
    bool transpose_a,
    bool transpose_b,
    bool kAlignM,
    bool kAlignN,
    typename AccumType = float>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void
qs_mlx_gemm_fused_nax_impl(
    const device T* A [[buffer(0)]],
    const device T* B [[buffer(1)]],
    device T* D [[buffer(2)]],
    const constant QsMlxGemmParams* params [[buffer(3)]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  const int tid_y = (int(tid.y) << params->swizzle_log) +
      (int(tid.x) & ((1 << params->swizzle_log) - 1));
  const int tid_x = int(tid.x) >> params->swizzle_log;

  if (params->tiles_n <= tid_x || params->tiles_m <= tid_y) {
    return;
  }

  A += params->batch_stride_a * int64_t(tid.z);
  B += params->batch_stride_b * int64_t(tid.z);
  D += params->batch_stride_d * int64_t(tid.z);

  threadgroup_barrier(mem_flags::mem_none);

  const int c_row = tid_y * BM;
  const int c_col = tid_x * BN;
  const size_t c_row_long = size_t(c_row);
  const size_t c_col_long = size_t(c_col);

  A += transpose_a ? c_row_long : c_row_long * size_t(params->lda);
  B += transpose_b ? c_col_long * size_t(params->ldb) : c_col_long;
  D += c_row_long * size_t(params->ldd) + c_col_long;

  constexpr short SM = BM / WM;
  constexpr short SN = BN / WN;
  constexpr short SK = 32;

  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;

  const short tm = SM * short(simd_group_id / uint(WN));
  const short tn = SN * short(simd_group_id % uint(WN));

  const short sgp_sm = kAlignM
      ? SM
      : short(min(int(SM), params->M - (c_row + int(tm))));
  const short sgp_sn = kAlignN
      ? SN
      : short(min(int(SN), params->N - (c_col + int(tn))));

  A += transpose_a ? size_t(tm) : (size_t(tm) * size_t(params->lda));
  B += transpose_b ? (size_t(tn) * size_t(params->ldb)) : size_t(tn);
  D += size_t(tm) * size_t(params->ldd) + size_t(tn);

  NAXTile<AccumType, TM, TN> Dtile = gemm_loop<
      T,
      SM,
      SN,
      SK,
      BK,
      transpose_a,
      transpose_b,
      kAlignM,
      kAlignN,
      AccumType>(
      A,
      B,
      params->lda,
      params->ldb,
      params->K,
      params->gemm_k_iterations_aligned,
      sgp_sm,
      sgp_sn);
  if ((kAlignM || sgp_sm > 0) && (kAlignN || sgp_sn > 0)) {
    if constexpr (kAlignM && kAlignN) {
      Dtile.store(D, params->ldd);
    } else {
      Dtile.store_safe(D, params->ldd, short2(sgp_sn, sgp_sm));
    }
  }
}
