// Case 3: Compile-Time `(kAlignM, kAlignN)`-Specialized Split-K NAX GEMM
// (from Apple MLX `steel_gemm_splitk_nax.h`, 0-ULP bit-exact, zero runtime 4-way `dispatch_bool`).
// Prepended with `qs_mlx_nax_gemm.metal` shared NAX primitives and a single `QS_INSTANTIATE_KERNEL`
// per `(transpose_b, kAlignM, kAlignN)` at comptime in `mlx_nax_gemm.zig`.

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
qs_mlx_gemm_splitk_nax_impl(
    const device T* A [[buffer(0)]],
    const device T* B [[buffer(1)]],
    device AccumType* C [[buffer(2)]],
    const constant QsMlxSplitKParams* params [[buffer(3)]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  const int linear_tid = int(tid.x);

  const int tn_swizzled = params->tiles_n << params->swizzle_log;
  const int tm_swizzled =
      (params->tiles_m + (1 << params->swizzle_log) - 1) >> params->swizzle_log;
  const int tiles_per_partition = tn_swizzled * tm_swizzled;

  const int tid_z = linear_tid / tiles_per_partition;
  const int xy_flat = linear_tid % tiles_per_partition;

  const int grid_x = xy_flat % tn_swizzled;
  const int grid_y = xy_flat / tn_swizzled;

  const int tid_y = (grid_y << params->swizzle_log) +
      (grid_x & ((1 << params->swizzle_log) - 1));
  const int tid_x = grid_x >> params->swizzle_log;

  if (params->tiles_n <= tid_x || params->tiles_m <= tid_y ||
      params->split_k_partitions <= tid_z) {
    return;
  }

  const int c_row = tid_y * BM;
  const int c_col = tid_x * BN;
  const int k_start = params->split_k_partition_size * tid_z;
  const int k_end = min(k_start + params->split_k_partition_size, params->K);

  const size_t c_row_long = size_t(c_row);
  const size_t c_col_long = size_t(c_col);
  const size_t k_start_long = size_t(k_start);

  A += transpose_a ? (c_row_long + k_start_long * size_t(params->lda))
                   : (k_start_long + c_row_long * size_t(params->lda));
  B += transpose_b ? (k_start_long + c_col_long * size_t(params->ldb))
                   : (c_col_long + k_start_long * size_t(params->ldb));
  C += (size_t(params->split_k_partition_stride) * size_t(tid_z)) +
      (c_row_long * size_t(params->ldc) + c_col_long);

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
  C += size_t(tm) * size_t(params->ldc) + size_t(tn);

  const int partition_k_size = max(0, k_end - k_start);
  const int partition_k_iters = partition_k_size / BK;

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
      partition_k_size,
      partition_k_iters,
      sgp_sm,
      sgp_sn);
  if ((kAlignM || sgp_sm > 0) && (kAlignN || sgp_sn > 0)) {
    if constexpr (kAlignM && kAlignN) {
      Dtile.store(C, params->ldc);
    } else {
      Dtile.store_safe(C, params->ldc, short2(sgp_sn, sgp_sm));
    }
  }
}
