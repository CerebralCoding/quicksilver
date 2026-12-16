//! Exact MLX NAX BF16 GEMM dispatch for Quicksilver (`MathOrder.mlx` 0-ULP bit-exact parity).
//!
//! Ports Apple MLX `matmul.cpp` (`steel_matmul_axpby` NAX cases 2, 3, and 4) for `M > 1`
//! BF16 matrix multiplications (`Y[M, N] = X[M, K] @ W[K, N]` NN or `X[M, K] @ W[N, K]^T` NT):
//!   - Case 2 (`thin`):   `gemm_thin_nax` (`UM=2, UN=2, SM=1, SN=1|2, KS=4|2, BK=64`)
//!   - Case 3 (`splitk`): `gemm_splitk_nax` (`64x64x256_2x2`) + `gemm_splitk_accum` (`f32 -> bf16`)
//!   - Case 4 (`fused`):  `gemm_fused_nax` (M5 Ultra `128x64x512` / `64x128x512`; Max/Pro `64x128x256`)
//!
//! All pipelines compile with `.math_mode = .precise` (`MTLMathModeSafe`) and require
//! `dev.info.supportsNax()` (Metal 4.0 / Apple9+ / M5 NAX MPP).

const std = @import("std");
const types = @import("types.zig");
const device = @import("device.zig");
const encoder = @import("encoder.zig");

const Error = types.Error;
const Tensor = types.Tensor;
const Device = device.Device;
const Pipeline = device.Pipeline;
const PipelineCache = device.PipelineCache;
const Encoder = encoder.Encoder;
const KernelBundle = device.KernelBundle;

const COMMON_RAW = @embedFile("metal/qs_mlx_nax_gemm.metal");
pub const SOURCE: []const u8 = COMMON_RAW;
pub const THIN_SOURCE: []const u8 = @embedFile("metal/qs_mlx_nax_gemm_thin.metal");
const SPLITK_BODY = @embedFile("metal/qs_mlx_nax_gemm_splitk.metal");
const FUSED_BODY = @embedFile("metal/qs_mlx_nax_gemm_fused.metal");

/// Standalone minimal MSL source for `qs_mlx_gemm_splitk_accum_bf16_f32` (zero NAX headers).
const SPLITK_ACCUM_SOURCE: []const u8 =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\
    \\struct QsMlxSplitKAccumParams {
    \\  int k_partitions;
    \\  int partition_stride;
    \\  int ldd;
    \\  int M;
    \\};
    \\
    \\kernel void qs_mlx_gemm_splitk_accum_bf16_f32(
    \\    const device float* C_split [[buffer(0)]],
    \\    device bfloat* D [[buffer(1)]],
    \\    const constant QsMlxSplitKAccumParams& p [[buffer(2)]],
    \\    uint2 gid [[thread_position_in_grid]]) {
    \\  if (int(gid.x) >= p.ldd || int(gid.y) >= p.M) {
    \\    return;
    \\  }
    \\  const size_t base = size_t(gid.x) + size_t(gid.y) * size_t(p.ldd);
    \\  D += base;
    \\  C_split += base;
    \\
    \\  size_t offset = 0;
    \\  float out = 0.0f;
    \\  for (int i = 0; i < p.k_partitions; i++) {
    \\    out += C_split[offset];
    \\    offset += size_t(p.partition_stride);
    \\  }
    \\  D[0] = static_cast<bfloat>(out);
    \\}
    \\
;

const SpecBundle = struct {
    fn_name_z: [:0]const u8,
    source: []const u8,
};

pub const SplitkTileCfg = enum {
    bm64_bn64_bk256,
    bm128_bn64_bk512,
    bm64_bn128_bk512,
    bm128_bn128_bk512,
};

pub const SplitkTileInfo = struct {
    cfg: SplitkTileCfg,
    bm: u32,
    bn: u32,
    bk: u32,
    wm: u32,
    wn: u32,
};

pub const FusedTileCfg = enum {
    bm128_bn128_bk512,
    bm128_bn64_bk512,
    bm64_bn128_bk512,
    bm64_bn128_bk256,
    bm64_bn128_bk64,
};

pub const FusedTileInfo = struct {
    cfg: FusedTileCfg,
    bm: u32,
    bn: u32,
    bk: u32,
    wm: u32,
    wn: u32,
};

fn comptimeSplitkSpec(comptime cfg: SplitkTileCfg, comptime tb: bool, comptime am: bool, comptime an: bool) SpecBundle {
    const cfg_tag = switch (cfg) {
        .bm64_bn64_bk256 => "bm64_bn64_bk256_wm2_wn2",
        .bm128_bn64_bk512 => "bm128_bn64_bk512_wm4_wn2",
        .bm64_bn128_bk512 => "bm64_bn128_bk512_wm2_wn4",
        .bm128_bn128_bk512 => "bm128_bn128_bk512_wm4_wn4",
    };
    const cfg_args = switch (cfg) {
        .bm64_bn64_bk256 => "64, 64, 256, 2, 2",
        .bm128_bn64_bk512 => "128, 64, 512, 4, 2",
        .bm64_bn128_bk512 => "64, 128, 512, 2, 4",
        .bm128_bn128_bk512 => "128, 128, 512, 4, 4",
    };
    const fn_name_raw = "qs_mlx_gemm_splitk_nax_" ++
        (if (tb) "nt" else "nn") ++ "_" ++ cfg_tag ++ "_" ++
        (if (am) "am1" else "am0") ++ "_" ++
        (if (an) "an1" else "an0") ++ "_bf16";
    const src_raw = COMMON_RAW ++ "\n" ++ SPLITK_BODY ++
        "\nQS_INSTANTIATE_KERNEL(\"" ++ fn_name_raw ++ "\", qs_mlx_gemm_splitk_nax_impl, bfloat, " ++ cfg_args ++ ", false, " ++
        (if (tb) "true" else "false") ++ ", " ++
        (if (am) "true" else "false") ++ ", " ++
        (if (an) "true" else "false") ++ ", float)\n";
    return .{ .fn_name_z = fn_name_raw, .source = src_raw };
}

fn selectSplitkSpecForCfg(comptime cfg: SplitkTileCfg, tb: bool, am: bool, an: bool) SpecBundle {
    const idx: u3 = (@as(u3, @intFromBool(tb)) << 2) | (@as(u3, @intFromBool(am)) << 1) | @as(u3, @intFromBool(an));
    return switch (idx) {
        0 => comptime comptimeSplitkSpec(cfg, false, false, false),
        1 => comptime comptimeSplitkSpec(cfg, false, false, true),
        2 => comptime comptimeSplitkSpec(cfg, false, true, false),
        3 => comptime comptimeSplitkSpec(cfg, false, true, true),
        4 => comptime comptimeSplitkSpec(cfg, true, false, false),
        5 => comptime comptimeSplitkSpec(cfg, true, false, true),
        6 => comptime comptimeSplitkSpec(cfg, true, true, false),
        7 => comptime comptimeSplitkSpec(cfg, true, true, true),
    };
}

fn selectSplitkSpec(cfg: SplitkTileCfg, tb: bool, am: bool, an: bool) SpecBundle {
    return switch (cfg) {
        .bm64_bn64_bk256 => selectSplitkSpecForCfg(.bm64_bn64_bk256, tb, am, an),
        .bm128_bn64_bk512 => selectSplitkSpecForCfg(.bm128_bn64_bk512, tb, am, an),
        .bm64_bn128_bk512 => selectSplitkSpecForCfg(.bm64_bn128_bk512, tb, am, an),
        .bm128_bn128_bk512 => selectSplitkSpecForCfg(.bm128_bn128_bk512, tb, am, an),
    };
}

fn comptimeFusedSpec(comptime cfg: FusedTileCfg, comptime tb: bool, comptime am: bool, comptime an: bool) SpecBundle {
    const cfg_tag = switch (cfg) {
        .bm128_bn128_bk512 => "bm128_bn128_bk512_wm4_wn4",
        .bm128_bn64_bk512 => "bm128_bn64_bk512_wm4_wn2",
        .bm64_bn128_bk512 => "bm64_bn128_bk512_wm2_wn4",
        .bm64_bn128_bk256 => "bm64_bn128_bk256_wm2_wn4",
        .bm64_bn128_bk64 => "bm64_bn128_bk64_wm2_wn4",
    };
    const cfg_args = switch (cfg) {
        .bm128_bn128_bk512 => "128, 128, 512, 4, 4",
        .bm128_bn64_bk512 => "128, 64, 512, 4, 2",
        .bm64_bn128_bk512 => "64, 128, 512, 2, 4",
        .bm64_bn128_bk256 => "64, 128, 256, 2, 4",
        .bm64_bn128_bk64 => "64, 128, 64, 2, 4",
    };
    const fn_name_raw = "qs_mlx_gemm_fused_nax_" ++
        (if (tb) "nt" else "nn") ++ "_" ++ cfg_tag ++ "_" ++
        (if (am) "am1" else "am0") ++ "_" ++
        (if (an) "an1" else "an0") ++ "_bf16";
    const src_raw = COMMON_RAW ++ "\n" ++ FUSED_BODY ++
        "\nQS_INSTANTIATE_KERNEL(\"" ++ fn_name_raw ++ "\", qs_mlx_gemm_fused_nax_impl, bfloat, " ++ cfg_args ++ ", false, " ++
        (if (tb) "true" else "false") ++ ", " ++
        (if (am) "true" else "false") ++ ", " ++
        (if (an) "true" else "false") ++ ", float)\n";
    return .{ .fn_name_z = fn_name_raw, .source = src_raw };
}

fn selectFusedSpecForCfg(comptime cfg: FusedTileCfg, tb: bool, am: bool, an: bool) SpecBundle {
    const idx: u3 = (@as(u3, @intFromBool(tb)) << 2) | (@as(u3, @intFromBool(am)) << 1) | @as(u3, @intFromBool(an));
    return switch (idx) {
        0 => comptime comptimeFusedSpec(cfg, false, false, false),
        1 => comptime comptimeFusedSpec(cfg, false, false, true),
        2 => comptime comptimeFusedSpec(cfg, false, true, false),
        3 => comptime comptimeFusedSpec(cfg, false, true, true),
        4 => comptime comptimeFusedSpec(cfg, true, false, false),
        5 => comptime comptimeFusedSpec(cfg, true, false, true),
        6 => comptime comptimeFusedSpec(cfg, true, true, false),
        7 => comptime comptimeFusedSpec(cfg, true, true, true),
    };
}

fn selectFusedSpec(cfg: FusedTileCfg, tb: bool, am: bool, an: bool) SpecBundle {
    return switch (cfg) {
        .bm128_bn128_bk512 => selectFusedSpecForCfg(.bm128_bn128_bk512, tb, am, an),
        .bm128_bn64_bk512 => selectFusedSpecForCfg(.bm128_bn64_bk512, tb, am, an),
        .bm64_bn128_bk512 => selectFusedSpecForCfg(.bm64_bn128_bk512, tb, am, an),
        .bm64_bn128_bk256 => selectFusedSpecForCfg(.bm64_bn128_bk256, tb, am, an),
        .bm64_bn128_bk64 => selectFusedSpecForCfg(.bm64_bn128_bk64, tb, am, an),
    };
}

pub const DispatchKind = enum {
    thin,
    splitk,
    fused,
};

pub const DeviceClass = enum {
    ultra,
    max_or_pro,
    base,
};

const QsMlxGemmParams = extern struct {
    M: i32,
    N: i32,
    K: i32,

    lda: i32,
    ldb: i32,
    ldd: i32,

    tiles_n: i32,
    tiles_m: i32,

    batch_stride_a: i64 = 0,
    batch_stride_b: i64 = 0,
    batch_stride_d: i64 = 0,

    swizzle_log: i32,
    gemm_k_iterations_aligned: i32,

    batch_ndim: i32 = 0,
    _pad: i32 = 0,
};

const QsMlxSplitKParams = extern struct {
    M: i32,
    N: i32,
    K: i32,

    lda: i32,
    ldb: i32,
    ldc: i32,

    tiles_n: i32,
    tiles_m: i32,

    split_k_partitions: i32,
    split_k_partition_stride: i32,
    split_k_partition_size: i32,

    swizzle_log: i32,
    gemm_k_iterations_aligned: i32,
    _pad: i32 = 0,
};

const QsMlxSplitKAccumParams = extern struct {
    k_partitions: i32,
    partition_stride: i32,
    ldd: i32,
    M: i32,
};

comptime {
    if (@sizeOf(QsMlxGemmParams) != 72) @compileError("QsMlxGemmParams ABI size mismatch");
    if (@offsetOf(QsMlxGemmParams, "batch_stride_a") != 32) @compileError("QsMlxGemmParams alignment mismatch");
    if (@offsetOf(QsMlxGemmParams, "swizzle_log") != 56) @compileError("QsMlxGemmParams swizzle_log offset mismatch");
    if (@sizeOf(QsMlxSplitKParams) != 56) @compileError("QsMlxSplitKParams ABI size mismatch");
    if (@sizeOf(QsMlxSplitKAccumParams) != 16) @compileError("QsMlxSplitKAccumParams ABI size mismatch");
}

inline fn ceilDiv(a: u32, b: u32) u32 {
    return if (a == 0) 0 else (a - 1) / b + 1;
}

/// Exact MLX `steel_gemm_splitk_axpby_nax` (`matmul.cpp:697-732`) tile selection.
pub fn selectSplitkTile(dev_class: DeviceClass, M: u32, N: u32, K: u32) SplitkTileInfo {
    var info: SplitkTileInfo = .{
        .cfg = .bm128_bn128_bk512,
        .bm = 128,
        .bn = 128,
        .bk = 512,
        .wm = 4,
        .wn = 4,
    };
    if (dev_class == .ultra) {
        if (M <= 2048 and N <= 2048) {
            info = .{ .cfg = .bm64_bn64_bk256, .bm = 64, .bn = 64, .bk = 256, .wm = 2, .wn = 2 };
        } else if (N > M) {
            info = .{ .cfg = .bm128_bn64_bk512, .bm = 128, .bn = 64, .bk = 512, .wm = 4, .wn = 2 };
        } else {
            info = .{ .cfg = .bm64_bn128_bk512, .bm = 64, .bn = 128, .bk = 512, .wm = 2, .wn = 4 };
        }
    }
    const avg_mn: u64 = (@as(u64, M) + @as(u64, N)) / 2;
    if (avg_mn < 512 or K <= 4096) {
        info = .{ .cfg = .bm64_bn64_bk256, .bm = 64, .bn = 64, .bk = 256, .wm = 2, .wn = 2 };
    }
    return info;
}

/// Exact MLX `steel_matmul_regular_axpby_nax` (`matmul.cpp:207-231`) tile selection.
pub fn selectFusedTile(dev_class: DeviceClass, M: u32, N: u32, K: u32) FusedTileInfo {
    return switch (dev_class) {
        .base => .{
            .cfg = .bm128_bn128_bk512,
            .bm = 128,
            .bn = 128,
            .bk = 512,
            .wm = 4,
            .wn = 4,
        },
        .max_or_pro => if (K >= 8192 and @as(u64, K) > @as(u64, M) + @as(u64, N)) .{
            .cfg = .bm64_bn128_bk64,
            .bm = 64,
            .bn = 128,
            .bk = 64,
            .wm = 2,
            .wn = 4,
        } else .{
            .cfg = .bm64_bn128_bk256,
            .bm = 64,
            .bn = 128,
            .bk = 256,
            .wm = 2,
            .wn = 4,
        },
        .ultra => if (N > M) .{
            .cfg = .bm128_bn64_bk512,
            .bm = 128,
            .bn = 64,
            .bk = 512,
            .wm = 4,
            .wn = 2,
        } else .{
            .cfg = .bm64_bn128_bk512,
            .bm = 64,
            .bn = 128,
            .bk = 512,
            .wm = 2,
            .wn = 4,
        },
    };
}

/// Classify Apple Silicon SKU matching MLX `d.get_architecture().back()` (`'d'` vs `'s'/'c'` vs `'g'`).
pub fn detectDeviceClass(dev: Device) DeviceClass {
    const nm = dev.info.name();
    if (std.mem.indexOf(u8, nm, "Ultra") != null) return .ultra;
    if (std.mem.indexOf(u8, nm, "Max") != null or std.mem.indexOf(u8, nm, "Pro") != null) return .max_or_pro;
    return .base;
}

/// Exact MLX `matmul.cpp:995-1113` NAX GEMM dispatch selector for `M > 1`, `batch_size_out == 1`,
/// `transpose_a == false`, `bfloat16` output.
pub fn selectKind(M: u32, N: u32, K: u32, transpose_b: bool) DispatchKind {
    // Case 2: thin NAX (`matmul.cpp:995-997`)
    const ldb_ok = transpose_b or (@as(u64, K) * @as(u64, N) <= std.math.maxInt(i32));
    if ((N <= 64 or (M <= 64 and transpose_b)) and ldb_ok) {
        return .thin;
    }

    // Case 3: split-K NAX (`matmul.cpp:1050-1052`)
    const max_mn: u64 = @max(M, N);
    const k64: u64 = K;
    if (k64 >= 3 * max_mn or (max_mn <= 1024 and k64 > 2 * max_mn)) {
        return .splitk;
    }

    // Case 4: regular fused NAX (`matmul.cpp:1087-1113`)
    return .fused;
}

/// Exact MLX `steel_gemm_splitk_axpby_nax` (`matmul.cpp:699-739`) partition size along `K`.
pub fn splitKPartitionSize(dev_class: DeviceClass, M: u32, N: u32, K: u32) u32 {
    var part: u32 = 4096;
    if (dev_class == .ultra and M <= 2048 and N <= 2048) {
        part = 2048;
    }
    if (K <= 1024) {
        part = @max(@as(u32, 1), K / 2);
    } else if (K <= 2048) {
        part = 1024;
    } else if (K <= 4096) {
        part = 2048;
    }
    return part;
}

/// Number of `f32` scratch elements `[split_k_partitions, M, N]` required when split-K runs.
/// Returns `0` if the shape never selects `splitk` (either `N <= 64` or below the split-K K-ratio).
/// Uses M5 Ultra (`devc == 'd'`) partition sizing, which is exact on Ultra and a safe upper bound
/// on Max/Pro/Base GPUs.
pub fn splitKScratchElems(M: u32, N: u32, K: u32) usize {
    if (M == 0 or N == 0 or K == 0) return 0;
    if (selectKind(M, N, K, false) != .splitk) return 0;
    const part = splitKPartitionSize(.ultra, M, N, K);
    const partitions: usize = @intCast(ceilDiv(K, part));
    return partitions *| @as(usize, M) *| @as(usize, N);
}

/// Exact `f32` scratch element count taking `transpose_b` into account
/// (returns `0` whenever `selectKind(M, N, K, transpose_b) != .splitk`).
pub fn splitKScratchElemsFor(M: u32, N: u32, K: u32, transpose_b: bool) usize {
    if (M == 0 or N == 0 or K == 0) return 0;
    if (selectKind(M, N, K, transpose_b) != .splitk) return 0;
    return splitKScratchElems(M, N, K);
}

fn getPsoFrom(dev: Device, cache: *PipelineCache, src: []const u8, fn_name_z: [:0]const u8) Error!Pipeline {
    const bundle: KernelBundle = .{
        .fn_name_z = fn_name_z,
        .msl_source = src,
        .math_mode = if (types.isMlxMathOrder()) .precise else .fast,
    };
    return cache.getOrCompileBundle(dev, bundle);
}

/// Port of MLX `get_block_dims_common(dim0, dim1, 1, 10)` clamped to `max_threads`.
fn getBlockDims2d(dim0: u32, dim1: u32, max_threads: u32) [3]u32 {
    var bx: u32 = 1;
    var by: u32 = 1;
    const limit: u32 = @min(max_threads, 1024);
    while (true) {
        const prev = bx * by;
        if (dim0 >= bx * 2 and (bx * 2) * by <= limit) {
            bx *= 2;
        }
        if (dim1 >= by * 2 and bx * (by * 2) <= limit) {
            by *= 2;
        }
        if (bx * by == prev) break;
    }
    return .{ bx, by, 1 };
}

/// Exact MLX NAX BF16 GEMM (`M > 1`, `MathOrder.mlx` 0-ULP bit-exact with Stock MLX `matmul.cpp`).
///
/// - When `transpose_b == false` (NN): `x` is `[..., M, K]`, `w` is `[K, N]`, `y` is `[..., M, N]`.
/// - When `transpose_b == true`  (NT): `x` is `[..., M, K]`, `w` is `[N, K]`, `y` is `[..., M, N]`.
/// - When `selectKind(M, N, K, transpose_b) == .splitk`, `scratch_opt` MUST be a `.float32` tensor
///   with at least `splitKScratchElems(M, N, K)` elements (`SlabPool` allocation); otherwise ignored.
pub fn bf16GemmMlxNax(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w: Tensor,
    y: Tensor,
    scratch_opt: ?Tensor,
    transpose_b: bool,
) Error!void {
    if (!dev.info.supportsNax()) return Error.UnsupportedOperation;
    if (x.dtype != .bfloat16 or w.dtype != .bfloat16 or y.dtype != .bfloat16) return Error.InvalidDType;
    if (x.ndim < 2 or w.ndim != 2) return Error.InvalidShape;
    if (!x.isRowContiguous() or !w.isRowContiguous() or !y.isRowContiguous()) return Error.InvalidShape;

    const w0 = w.shape[0];
    const w1 = w.shape[1];
    if (w0 < 0 or w1 < 0) return Error.InvalidShape;

    const N: u32 = if (transpose_b) @intCast(w0) else @intCast(w1);
    const K: u32 = if (transpose_b) @intCast(w1) else @intCast(w0);
    if (K == 0) return Error.InvalidShape;
    if (x.shape[x.ndim - 1] != @as(i32, @intCast(K))) return Error.InvalidShape;
    if (N == 0) return;

    const m_usize = x.elemCount() / @as(usize, K);
    if (m_usize == 0) return;
    if (m_usize > std.math.maxInt(i32) or N > std.math.maxInt(i32) or K > std.math.maxInt(i32)) {
        return Error.InvalidShape;
    }
    const M: u32 = @intCast(m_usize);
    const expected_y = std.math.mul(usize, @as(usize, M), @as(usize, N)) catch return Error.InvalidShape;
    if (y.elemCount() < expected_y) return Error.InvalidShape;

    const ldb: u32 = if (transpose_b) K else N;

    switch (selectKind(M, N, K, transpose_b)) {
        .thin => {
            const sn: u32 = if (M < 2048) 1 else 2;
            const ks: u32 = 4 / sn;
            const aligned_nk = (M >= 32) and ((N % (32 * sn)) == 0) and ((K % (64 * ks)) == 0);
            const fn_name: [:0]const u8 = if (aligned_nk)
                (if (sn == 1)
                    (if (transpose_b) "qs_mlx_gemm_thin_nax_nt_sn1_ank_bf16" else "qs_mlx_gemm_thin_nax_nn_sn1_ank_bf16")
                else
                    (if (transpose_b) "qs_mlx_gemm_thin_nax_nt_sn2_ank_bf16" else "qs_mlx_gemm_thin_nax_nn_sn2_ank_bf16"))
            else if (sn == 1)
                (if (transpose_b) "qs_mlx_gemm_thin_nax_nt_sn1_bf16" else "qs_mlx_gemm_thin_nax_nn_sn1_bf16")
            else
                (if (transpose_b) "qs_mlx_gemm_thin_nax_nt_sn2_bf16" else "qs_mlx_gemm_thin_nax_nn_sn2_bf16");

            const pso = try getPsoFrom(dev, cache, THIN_SOURCE, fn_name);
            const tm = ceilDiv(M, 32);
            const tn = ceilDiv(N, 32 * sn);
            const k_iters = ceilDiv(ceilDiv(K, 64), ks);
            const grid_x = std.math.mul(u32, tm, tn) catch return Error.InvalidShape;

            const params: QsMlxGemmParams = .{
                .M = @intCast(M),
                .N = @intCast(N),
                .K = @intCast(K),
                .lda = @intCast(K),
                .ldb = @intCast(ldb),
                .ldd = @intCast(N),
                .tiles_n = @intCast(tn),
                .tiles_m = @intCast(tm),
                .swizzle_log = 0,
                .gemm_k_iterations_aligned = @intCast(k_iters),
            };

            enc.setPipeline(pso);
            try enc.setTensorReadOnly(x, 0);
            try enc.setTensorReadOnly(w, 1);
            try enc.setTensor(y, 2);
            try enc.setValue(QsMlxGemmParams, &params, 3);
            try enc.dispatchThreadgroups(.{ grid_x, 1, 1 }, .{ 32 * sn * ks, 1, 1 });
        },

        .splitk => {
            const scratch = scratch_opt orelse return Error.InvalidShape;
            if (scratch.dtype != .float32) return Error.InvalidDType;
            if (!scratch.isRowContiguous()) return Error.InvalidShape;

            const dev_class = detectDeviceClass(dev);
            const part_size = splitKPartitionSize(dev_class, M, N, K);
            const partitions = ceilDiv(K, part_size);

            if (expected_y > std.math.maxInt(i32)) return Error.InvalidShape;
            const needed = std.math.mul(usize, @as(usize, partitions), expected_y) catch return Error.InvalidShape;
            if (scratch.elemCount() < needed) return Error.InvalidShape;

            const tile_info = selectSplitkTile(dev_class, M, N, K);
            const bm = tile_info.bm;
            const bn = tile_info.bn;
            const bk = tile_info.bk;
            const wm = tile_info.wm;
            const wn = tile_info.wn;

            const tn = ceilDiv(N, bn);
            const tm = ceilDiv(M, bm);
            const swizzle_log: u32 = if (dev_class == .ultra)
                (if (M > N) 0 else 1)
            else
                (if (tm <= 3) 0 else 1);

            const tile: u32 = @as(u32, 1) << @intCast(swizzle_log);
            const tm_swizzled = ceilDiv(tm, tile);
            const tn_swizzled = std.math.mul(u32, tn, tile) catch return Error.InvalidShape;
            const tiles_per_part = std.math.mul(u32, tn_swizzled, tm_swizzled) catch return Error.InvalidShape;
            const grid_x = std.math.mul(u32, tiles_per_part, partitions) catch return Error.InvalidShape;

            const split_params: QsMlxSplitKParams = .{
                .M = @intCast(M),
                .N = @intCast(N),
                .K = @intCast(K),
                .lda = @intCast(K),
                .ldb = @intCast(ldb),
                .ldc = @intCast(N),
                .tiles_n = @intCast(tn),
                .tiles_m = @intCast(tm),
                .split_k_partitions = @intCast(partitions),
                .split_k_partition_stride = @intCast(expected_y),
                .split_k_partition_size = @intCast(part_size),
                .swizzle_log = @intCast(swizzle_log),
                .gemm_k_iterations_aligned = @intCast(part_size / bk),
            };

            const split_spec = selectSplitkSpec(tile_info.cfg, transpose_b, (M % bm) == 0, (N % bn) == 0);
            const split_pso = try getPsoFrom(dev, cache, split_spec.source, split_spec.fn_name_z);

            enc.setPipeline(split_pso);
            try enc.setTensorReadOnly(x, 0);
            try enc.setTensorReadOnly(w, 1);
            try enc.setTensor(scratch, 2);
            try enc.setValue(QsMlxSplitKParams, &split_params, 3);
            try enc.dispatchThreadgroups(.{ grid_x, 1, 1 }, .{ 32, wn, wm });

            // Enforce RAW visibility of `scratch` on live concurrent encoders; during ReplayGraph
            // capture (`enc.recorder != null`), `replay.zig` tracks the buffer-level RAW edge
            // (pass 1 writes `scratch`, pass 2 reads `scratch`) without injecting a global fence.
            if (enc.recorder == null) enc.memoryBarrierBuffers();

            const accum_pso = try getPsoFrom(dev, cache, SPLITK_ACCUM_SOURCE, "qs_mlx_gemm_splitk_accum_bf16_f32");
            const accum_params: QsMlxSplitKAccumParams = .{
                .k_partitions = @intCast(partitions),
                .partition_stride = @intCast(expected_y),
                .ldd = @intCast(N),
                .M = @intCast(M),
            };
            const tg = getBlockDims2d(N, M, accum_pso.max_tg_threads);

            enc.setPipeline(accum_pso);
            try enc.setTensorReadOnly(scratch, 0);
            try enc.setTensor(y, 1);
            try enc.setValue(QsMlxSplitKAccumParams, &accum_params, 2);
            try enc.dispatchThreads(.{ N, M, 1 }, tg);
        },

        .fused => {
            try dispatchFusedCore(
                dev,
                cache,
                enc,
                x,
                w,
                y,
                1,
                M,
                N,
                K,
                @intCast(K),
                @intCast(ldb),
                @intCast(N),
                0,
                0,
                0,
                transpose_b,
            );
        },
    }
}

fn dispatchFusedCore(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    batch: u32,
    M: u32,
    N: u32,
    K: u32,
    lda: i32,
    ldb: i32,
    ldd: i32,
    a_batch_stride: i64,
    b_batch_stride: i64,
    d_batch_stride: i64,
    transpose_b: bool,
) Error!void {
    const dev_class = detectDeviceClass(dev);
    const tile_info = selectFusedTile(dev_class, M, N, K);
    const bm = tile_info.bm;
    const bn = tile_info.bn;
    const bk = tile_info.bk;
    const wm = tile_info.wm;
    const wn = tile_info.wn;
    const cfg = tile_info.cfg;

    const tn = ceilDiv(N, bn);
    const tm = ceilDiv(M, bm);
    const ultra_mn_swz: u32 = blk_swz: {
        const S = struct {
            var cached: std.atomic.Value(i8) = .init(-1);
        };
        var v = S.cached.load(.acquire);
        if (v < 0) {
            v = 0;
            if (std.c.getenv("QUICKSILVER_GEMM_SWIZZLE_ULTRA_MN")) |p| {
                const sp = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
                if (std.fmt.parseInt(u32, sp, 10)) |parsed| {
                    v = @intCast(@min(parsed, 3));
                } else |_| {}
            }
            S.cached.store(v, .release);
        }
        break :blk_swz @intCast(v);
    };
    const swizzle_log: u32 = if (tm <= 1) 0 else switch (dev_class) {
        .max_or_pro => 2,
        .ultra => if (M > N) ultra_mn_swz else 2,
        .base => if (tm <= 3) 0 else 1,
    };

    const tile: u32 = @as(u32, 1) << @intCast(swizzle_log);
    const grid_x = std.math.mul(u32, tn, tile) catch return Error.InvalidShape;
    const grid_y = ceilDiv(tm, tile);

    const params: QsMlxGemmParams = .{
        .M = @intCast(M),
        .N = @intCast(N),
        .K = @intCast(K),
        .lda = lda,
        .ldb = ldb,
        .ldd = ldd,
        .tiles_n = @intCast(tn),
        .tiles_m = @intCast(tm),
        .batch_stride_a = a_batch_stride,
        .batch_stride_b = b_batch_stride,
        .batch_stride_d = d_batch_stride,
        .swizzle_log = @intCast(swizzle_log),
        .gemm_k_iterations_aligned = @intCast(K / bk),
        .batch_ndim = if (batch > 1) 1 else 0,
    };

    const spec = selectFusedSpec(cfg, transpose_b, (M % bm) == 0, (N % bn) == 0);
    const pso = try getPsoFrom(dev, cache, spec.source, spec.fn_name_z);
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(a, 0);
    try enc.setTensorReadOnly(b, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsMlxGemmParams, &params, 3);
    try enc.dispatchThreadgroups(.{ grid_x, grid_y, batch }, .{ 32, wn, wm });
}

/// Exact MLX batched NAX BF16 GEMM (`steel_matmul_regular_axpby_nax` with `grid.z = batch`).
/// Supports strided 3D/batched BF16 matmuls (`batch >= 1, M >= 1, N >= 1, K >= 1`, `transpose_a == false`)
/// with 0-ULP bit-exact `MathOrder.mlx` accumulation order.
pub fn matmulFusedBatched(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    batch: u32,
    M: u32,
    N: u32,
    K: u32,
    lda: i32,
    ldb: i32,
    ldd: i32,
    a_batch_stride: i64,
    b_batch_stride: i64,
    d_batch_stride: i64,
    transpose_b: bool,
) Error!void {
    if (!dev.info.supportsNax()) return Error.UnsupportedOperation;
    if (a.dtype != .bfloat16 or b.dtype != .bfloat16 or out.dtype != .bfloat16) return Error.InvalidDType;
    if (K == 0 or lda <= 0 or ldb <= 0 or ldd <= 0) return Error.InvalidShape;
    if (batch == 0 or M == 0 or N == 0) return;
    if (M > std.math.maxInt(i32) or N > std.math.maxInt(i32) or K > std.math.maxInt(i32)) {
        return Error.InvalidShape;
    }
    return dispatchFusedCore(
        dev,
        cache,
        enc,
        a,
        b,
        out,
        batch,
        M,
        N,
        K,
        lda,
        ldb,
        ldd,
        a_batch_stride,
        b_batch_stride,
        d_batch_stride,
        transpose_b,
    );
}

test "selectKind matches MLX matmul.cpp NAX dispatch thresholds" {
    // GDN in_proj_a/b: [M, 2048] @ [2048, 32] -> thin (both NN and NT)
    try std.testing.expectEqual(DispatchKind.thin, selectKind(16, 32, 2048, false));
    try std.testing.expectEqual(DispatchKind.thin, selectKind(4096, 32, 2048, false));
    try std.testing.expectEqual(DispatchKind.thin, selectKind(16, 32, 2048, true));

    // shared_expert_gate (N=1) and HC projections (N=4, 24) -> thin
    try std.testing.expectEqual(DispatchKind.thin, selectKind(64, 1, 2048, false));
    try std.testing.expectEqual(DispatchKind.thin, selectKind(64, 24, 2048, false));

    // MoE router NN: [M, 2048] @ [2048, 256]
    try std.testing.expectEqual(DispatchKind.splitk, selectKind(4, 256, 2048, false));
    try std.testing.expectEqual(DispatchKind.splitk, selectKind(64, 256, 2048, false));
    try std.testing.expectEqual(DispatchKind.splitk, selectKind(1023, 256, 2048, false));
    try std.testing.expectEqual(DispatchKind.fused, selectKind(1024, 256, 2048, false));
    try std.testing.expectEqual(DispatchKind.fused, selectKind(17724, 256, 2048, false));

    // MoE router NT: M <= 64 -> thin, 65..1023 -> splitk, >= 1024 -> fused
    try std.testing.expectEqual(DispatchKind.thin, selectKind(64, 256, 2048, true));
    try std.testing.expectEqual(DispatchKind.splitk, selectKind(65, 256, 2048, true));
    try std.testing.expectEqual(DispatchKind.fused, selectKind(1024, 256, 2048, true));

    // lm_head NT: [M, 2048] @ [248320, 2048]^T
    try std.testing.expectEqual(DispatchKind.thin, selectKind(32, 248320, 2048, true));
    try std.testing.expectEqual(DispatchKind.fused, selectKind(128, 248320, 2048, true));
}

test "splitKPartitionSize and splitKScratchElems match MLX" {
    try std.testing.expectEqual(@as(u32, 512), splitKPartitionSize(.ultra, 16, 256, 1024));
    try std.testing.expectEqual(@as(u32, 1024), splitKPartitionSize(.ultra, 16, 256, 2048));
    try std.testing.expectEqual(@as(u32, 2048), splitKPartitionSize(.ultra, 16, 256, 4096));
    try std.testing.expectEqual(@as(u32, 2048), splitKPartitionSize(.ultra, 512, 512, 8192));
    try std.testing.expectEqual(@as(u32, 4096), splitKPartitionSize(.ultra, 2500, 512, 8192));
    try std.testing.expectEqual(@as(u32, 4096), splitKPartitionSize(.max_or_pro, 512, 512, 8192));

    // MoE router M=16, N=256, K=2048 -> 2 partitions * 16 * 256 = 8192 f32 elems
    try std.testing.expectEqual(@as(usize, 2 * 16 * 256), splitKScratchElems(16, 256, 2048));
    try std.testing.expectEqual(@as(usize, 0), splitKScratchElems(16, 32, 2048));
    try std.testing.expectEqual(@as(usize, 0), splitKScratchElems(17724, 256, 2048));
    try std.testing.expectEqual(@as(usize, 0), splitKScratchElemsFor(16, 256, 2048, true));
    try std.testing.expectEqual(@as(usize, 2 * 16 * 256), splitKScratchElemsFor(16, 256, 2048, false));
}

test "getBlockDims2d matches MLX get_block_dims_common" {
    try std.testing.expectEqual([3]u32{ 32, 32, 1 }, getBlockDims2d(256, 256, 1024));
    try std.testing.expectEqual([3]u32{ 256, 4, 1 }, getBlockDims2d(256, 4, 1024));
    try std.testing.expectEqual([3]u32{ 64, 16, 1 }, getBlockDims2d(256, 16, 1024));
}

test "selectSplitkTile and selectFusedTile match MLX matmul.cpp across SKUs" {
    // Ultra large-K splitk: (M > 2048 || N > 2048) && K > 4096
    const sk_u_mn = selectSplitkTile(.ultra, 2500, 1024, 8192);
    try std.testing.expectEqual(SplitkTileCfg.bm64_bn128_bk512, sk_u_mn.cfg);
    const sk_u_nm = selectSplitkTile(.ultra, 1024, 2500, 8192);
    try std.testing.expectEqual(SplitkTileCfg.bm128_bn64_bk512, sk_u_nm.cfg);
    const sk_u_small = selectSplitkTile(.ultra, 2048, 2048, 8192);
    try std.testing.expectEqual(SplitkTileCfg.bm64_bn64_bk256, sk_u_small.cfg);
    // Non-Ultra large-K splitk: 128x128x512
    const sk_mp = selectSplitkTile(.max_or_pro, 1024, 1024, 8192);
    try std.testing.expectEqual(SplitkTileCfg.bm128_bn128_bk512, sk_mp.cfg);

    // Fused: Base uses 128x128x512 (wm=4, wn=4)
    const f_base = selectFusedTile(.base, 512, 1024, 2048);
    try std.testing.expectEqual(FusedTileCfg.bm128_bn128_bk512, f_base.cfg);
    // Fused: Max/Pro uses bk=64 when K >= 8192 && K > M + N, else bk=256
    const f_mp64 = selectFusedTile(.max_or_pro, 1024, 1024, 8192);
    try std.testing.expectEqual(FusedTileCfg.bm64_bn128_bk64, f_mp64.cfg);
    const f_mp256 = selectFusedTile(.max_or_pro, 4096, 4096, 8192);
    try std.testing.expectEqual(FusedTileCfg.bm64_bn128_bk256, f_mp256.cfg);
}
