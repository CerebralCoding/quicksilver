//! Exact MLX NAX Q4-G64 & Q2-G64 Quantized Matmul Dispatch for Quicksilver
//! (`MathOrder.mlx` 0-ULP bit-exact parity with Apple MLX `quantized.cpp`).
//!
//! Ports Apple MLX `dispatch_qmm_t` (`quantized.cpp:2366-2448`) for non-batched
//! transposed affine quantized matmuls (`group_size = 64`, `bits in {2, 4}`, `bfloat16`):
//!   - `qmm_int_nax`: `affine_quantize_rows` + `affine_qmm_t_int_nax[_splitk]` (Q4, M >= 32, 2*tiles >= 3*cores)
//!   - `qmm_splitk_nax`: staged `affine_qmm_t_nax_splitk` (BM=64, BN=64, BK=64, WM=4, WN=1) + `splitk_accum`
//!   - `qmm_nax`: staged `affine_qmm_t_nax` (or TGP `WM=2, WN=2` fallback when `N % 64 != 0` or unaligned `x`)
//!   - `qmv_wide_vec`: vectorized `uint32_t` / `uint16_t` + `uint4` exact MLX `affine_qmv_wide`
//!   - `qmv_fast`: exact MLX `affine_qmv_fast` for `Q2-G64 M=1`
//!
//! All pipelines compile with `.math_mode = .precise` (`MTLMathModeSafe`).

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

pub const SOURCE: []const u8 = @embedFile("metal/qs_mlx_nax_qmm.metal");
const NAX_OPS_SOURCE: []const u8 = @embedFile("metal/qs_nax_ops.metal");

pub const DeviceClass = enum {
    ultra,
    max,
    pro,
    base,
};

pub const DispatchPlan = enum {
    qmv_quad,
    qmv_general,
    qmv_fast,
    qmv_wide,
    qmv_nax,
    qmm_int_nax,
    qmm_splitk_nax,
    qmm_nax_staged,
    qmm_nax_tgp,
};

pub const DispatchPlanDetails = struct {
    plan: DispatchPlan,
    split_k: u32 = 1,
    copy_x: bool = false,
};

const QsMlxQmmParams = extern struct {
    K: i32,
    N: i32,
    M: i32,
    k_partition_size: i32 = 0,
    split_k_partition_stride: i64 = 0,
    swizzle_log: i32 = 0,
    tiles_n: i32 = 0,
};

var g_qmm_swizzle_override: std.atomic.Value(i8) = .init(-1);
var g_qmm_swizzle_env: std.atomic.Value(i8) = .init(-1);
var g_qmm_bm128_override: std.atomic.Value(i8) = .init(-1);
var g_qmm_bm128_env: std.atomic.Value(i8) = .init(-1);

fn qmmBm128EnvEnabled() bool {
    var v = g_qmm_bm128_env.load(.acquire);
    if (v < 0) {
        // Default ON for M>=128, tiles_n>=128 (N>=8192): A/B-verified 0-ULP on M5 Ultra
        // (+79 tok/s at B=64 W=4 on wide DFlash2 gate_up N=12288; 3/3 exact SHA on p01/p14/p21).
        v = 1;
        if (std.c.getenv("QUICKSILVER_QMM_BM128")) |p| {
            const s = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
            if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off")) v = 0;
        }
        g_qmm_bm128_env.store(v, .release);
    }
    return v != 0;
}

pub fn setQmmSwizzleOverrideForTest(val: ?u32) void {
    g_qmm_swizzle_override.store(if (val) |v| @intCast(@min(v, 3)) else -1, .release);
}

pub fn setQmmBm128OverrideForTest(val: ?bool) void {
    g_qmm_bm128_override.store(if (val) |v| (if (v) 1 else 0) else -1, .release);
}

fn resolveQmmSwizzleLog(tiles_m: u32, tiles_n: u32) u32 {
    if (tiles_m <= 1 or tiles_n <= 1) return 0;
    const ovr = g_qmm_swizzle_override.load(.acquire);
    const raw_log: u32 = if (ovr >= 0) @intCast(ovr) else blk: {
        var env_v = g_qmm_swizzle_env.load(.acquire);
        if (env_v < 0) {
            env_v = 0;
            if (std.c.getenv("QUICKSILVER_QMM_SWIZZLE")) |p| {
                const s = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
                if (std.fmt.parseInt(u32, s, 10)) |v| {
                    env_v = @intCast(@min(v, 3));
                } else |_| {}
            }
            g_qmm_swizzle_env.store(env_v, .release);
        }
        break :blk @intCast(env_v);
    };
    if (raw_log == 0) return 0;
    var s: u32 = raw_log;
    while (s > 0 and (@as(u32, 1) << @intCast(s)) > tiles_m) {
        s -= 1;
    }
    return s;
}

const QsMlxQmmSplitKAccumParams = extern struct {
    k_partitions: i32,
    ldd: i32,
    M: i32,
    _pad: i32 = 0,
    partition_stride: i64,
};

const QsMlxQuantizeRowsParams = extern struct {
    K: i32,
    M: i32,
};

const QsMlxQmvParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    vecs_per_tg: u32 = 0,
};

const QsMlxCopyParams = extern struct {
    count: u64,
};

comptime {
    if (@sizeOf(QsMlxQmmParams) != 32) @compileError("QsMlxQmmParams ABI size mismatch");
    if (@offsetOf(QsMlxQmmParams, "split_k_partition_stride") != 16) @compileError("QsMlxQmmParams alignment mismatch");
    if (@sizeOf(QsMlxQmmSplitKAccumParams) != 24) @compileError("QsMlxQmmSplitKAccumParams ABI size mismatch");
    if (@offsetOf(QsMlxQmmSplitKAccumParams, "partition_stride") != 16) @compileError("QsMlxQmmSplitKAccumParams alignment mismatch");
    if (@sizeOf(QsMlxQuantizeRowsParams) != 8) @compileError("QsMlxQuantizeRowsParams ABI size mismatch");
    if (@sizeOf(QsMlxQmvParams) != 16) @compileError("QsMlxQmvParams ABI size mismatch");
    if (@sizeOf(QsMlxCopyParams) != 8) @compileError("QsMlxCopyParams ABI size mismatch");
}

inline fn ceilDiv(a: u32, b: u32) u32 {
    return if (a == 0) 0 else (a - 1) / b + 1;
}

inline fn alignUpUsize(v: usize, align_bytes: usize) usize {
    return (v + align_bytes - 1) & ~(align_bytes - 1);
}

/// Classify Apple Silicon SKU matching MLX `d.get_architecture().back()` (`'d'`, `'s'`, `'c'`, `'g'`).
pub fn detectDeviceClass(dev: Device) DeviceClass {
    const nm = dev.info.name();
    if (std.mem.indexOf(u8, nm, "Ultra") != null) return .ultra;
    if (std.mem.indexOf(u8, nm, "Max") != null) return .max;
    if (std.mem.indexOf(u8, nm, "Pro") != null) return .pro;
    return .base;
}

/// GPU core count matching MLX `metal::gpu_core_count()` (80 on M5 Ultra / M3 Ultra, 40 on Max, 20 on Pro, 10 on Base).
pub fn gpuCoreCountForClass(dev_class: DeviceClass) u32 {
    return switch (dev_class) {
        .ultra => 80,
        .max => 40,
        .pro => 20,
        .base => 10,
    };
}

pub fn gpuCoreCount(dev: Device) u32 {
    if (std.c.getenv("QS_GPU_CORES")) |raw| {
        const s = std.mem.sliceTo(raw, 0);
        if (std.fmt.parseInt(u32, s, 10)) |parsed| {
            if (parsed > 0) return parsed;
        } else |_| {}
    }
    return gpuCoreCountForClass(detectDeviceClass(dev));
}

/// Matches MLX `config::get("MLX_ENABLE_INT8_QMM", 1)` (default enabled).
pub fn int8QmmEnabled() bool {
    if (std.c.getenv("MLX_ENABLE_INT8_QMM")) |raw| {
        const s = std.mem.sliceTo(raw, 0);
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false") or std.mem.eql(u8, s, "FALSE")) {
            return false;
        }
    }
    return true;
}

/// Exact port of MLX `get_qmv_batch_limit(D=K, O=N, d)` (`quantized.cpp:89-147`).
pub fn getQmvBatchLimitFor(dev_class: DeviceClass, supports_nax: bool, K: u32, N: u32) u32 {
    if (supports_nax and dev_class != .ultra) {
        if (K <= 2048 and N <= 2048) return 33;
        if (K <= 4096 and N <= 4096) return 25;
        return 13;
    }
    if (dev_class == .ultra) {
        if (K <= 2048 and N <= 2048) return 32;
        if (K <= 4096 and N <= 4096) return 18;
        return 12;
    }
    if (K <= 2048 and N <= 2048) return 13;
    if (K <= 4096 and N <= 4096) return 15;
    return 13;
}

/// Exact port of MLX `use_qmm_int_nax` (`quantized.cpp:1094-1110`) for `group_size=64, bf16`.
pub fn useQmmIntNaxFor(
    supports_nax: bool,
    int8_enabled: bool,
    cores: u32,
    x_offset: usize,
    M: u32,
    N: u32,
    K: u32,
    bits: u32,
) bool {
    if (!int8_enabled or !supports_nax) return false;
    if (bits != 4) return false;
    if ((K % 64) != 0 or (N % 64) != 0 or (x_offset % 16) != 0) return false;
    const tiles: u64 = (@as(u64, N) / 64) * @as(u64, ceilDiv(M, 64));
    const eff_cores: u64 = if (cores > 0) cores else 16;
    return M >= 32 and 2 * tiles >= 3 * eff_cores;
}

/// Exact port of MLX `qmm_int_nax_k_partitions` (`quantized.cpp:1158-1169`) for `group_size=64`.
pub fn qmmIntNaxKPartitionsFor(cores: u32, M: u32, N: u32, K: u32) u32 {
    const tiles: u64 = (@as(u64, N) / 64) * @as(u64, ceilDiv(M, 64));
    const k_align: u32 = 64;
    const max_tgs: u64 = if (cores > 0) 4 * @as(u64, cores) else 64;
    var split_k: u32 = 1;
    while (split_k < 8 and
        tiles * @as(u64, split_k) * 2 <= max_tgs and
        (K % (split_k * 2 * k_align)) == 0 and
        (K / (split_k * 2)) >= 256)
    {
        split_k *= 2;
    }
    return split_k;
}

/// Exact port of MLX `use_qmm_nax_splitk` (`quantized.cpp:1480-1491`) for `group_size=64, bf16`.
pub fn useQmmNaxSplitKFor(supports_nax: bool, M: u32, N: u32, K: u32) bool {
    if (!supports_nax or (N % 64) != 0 or (K % 64) != 0) return false;
    const bm: u32 = if (M <= 32) 32 else 64;
    const tiles: u64 = (@as(u64, N) / 64) * @as(u64, ceilDiv(M, bm));
    return (tiles * 2 <= 256) and ((K % 128) == 0);
}

/// Exact port of MLX `qmm_nax_k_partitions` (`quantized.cpp:1494-1510`) for `group_size=64`.
pub fn qmmNaxKPartitionsFor(cores: u32, M: u32, N: u32, K: u32) u32 {
    const tiles: u64 = (@as(u64, N) / 64) * @as(u64, ceilDiv(M, 64));
    const k_align: u32 = 64;
    var max_tgs: u64 = 256;
    if (cores > 0) {
        max_tgs = @min(@as(u64, 256), (6 * @as(u64, cores) * @max(@as(u64, K), 2048)) / 2048);
    }
    var split_k: u32 = 1;
    while (split_k < 4 and
        tiles * @as(u64, split_k) * 2 <= max_tgs and
        (K % (split_k * 2 * k_align)) == 0 and
        (K / (split_k * 2)) >= 256)
    {
        split_k *= 2;
    }
    return split_k;
}

/// Detailed dispatch planner matching MLX `dispatch_qmm_t` (`quantized.cpp:2366-2448`)
/// and `qmm_splitk_nax` (`quantized.cpp:1528-1533`) for `bits in {2, 4}, gs=64`.
pub fn selectDispatchPlanDetails(
    dev_class: DeviceClass,
    supports_nax: bool,
    int8_enabled: bool,
    cores: u32,
    x_offset: usize,
    w_offset: usize,
    s_offset: usize,
    M: u32,
    N: u32,
    K: u32,
    bits: u32,
) DispatchPlanDetails {
    const vector_limit = getQmvBatchLimitFor(dev_class, supports_nax, K, N);

    // Branch 1: affine_qmv_nax (bits == 4, 4 <= M <= 16, N >= 512, K >= 1024, aligned)
    if (supports_nax and bits == 4 and M >= 4 and M <= 16 and
        N >= 512 and (N % 32) == 0 and K >= 1024 and (K % 128) == 0 and
        (x_offset % 16) == 0 and (w_offset % 16) == 0 and (s_offset % 2) == 0)
    {
        return .{ .plan = .qmv_nax };
    }

    // Branch 2: affine_qmm_t_int_nax (bits == 4, M >= 32, 2*tiles >= 3*cores)
    if (useQmmIntNaxFor(supports_nax, int8_enabled, cores, x_offset, M, N, K, bits)) {
        return .{
            .plan = .qmm_int_nax,
            .split_k = qmmIntNaxKPartitionsFor(cores, M, N, K),
        };
    }

    // Branch 3: mid-row qmm_splitk_nax (8 <= M < vector_limit, M*N >= 16384)
    // Stock MLX copies `x` when `x.offset() % 8 != 0` so staged NAX always runs here.
    if (M >= 8 and M < vector_limit and @as(u64, M) * @as(u64, N) >= 16384 and
        useQmmNaxSplitKFor(supports_nax, M, N, K))
    {
        const sk = qmmNaxKPartitionsFor(cores, M, N, K);
        const copy_x = (x_offset & 7) != 0;
        return .{
            .plan = if (sk > 1) .qmm_splitk_nax else .qmm_nax_staged,
            .split_k = sk,
            .copy_x = copy_x,
        };
    }

    // Branch 4: M >= vector_limit (matrix-matrix product)
    if (M >= vector_limit) {
        if (useQmmNaxSplitKFor(supports_nax, M, N, K)) {
            const sk = qmmNaxKPartitionsFor(cores, M, N, K);
            const copy_x = (x_offset & 7) != 0;
            return .{
                .plan = if (sk > 1) .qmm_splitk_nax else .qmm_nax_staged,
                .split_k = sk,
                .copy_x = copy_x,
            };
        }
        if (supports_nax and (K % 64) == 0) {
            const staged_ok = ((N % 64) == 0) and ((x_offset & 7) == 0);
            return .{ .plan = if (staged_ok) .qmm_nax_staged else .qmm_nax_tgp };
        }
    }

    // Branch 5: dispatch_qmv (`quantized.cpp:2321-2363`)
    if (K == 64 or K == 128) return .{ .plan = .qmv_quad };
    if (M >= 2) return .{ .plan = .qmv_wide };
    if ((K % 512) == 0) return .{ .plan = .qmv_fast };
    return .{ .plan = .qmv_general };
}

/// Pure dispatch planner matching MLX `dispatch_qmm_t` (`quantized.cpp:2366-2448`) for `bits in {2, 4}, gs=64`.
pub fn selectDispatchPlan(
    dev_class: DeviceClass,
    supports_nax: bool,
    int8_enabled: bool,
    cores: u32,
    x_offset: usize,
    w_offset: usize,
    s_offset: usize,
    M: u32,
    N: u32,
    K: u32,
    bits: u32,
) DispatchPlan {
    return selectDispatchPlanDetails(
        dev_class,
        supports_nax,
        int8_enabled,
        cores,
        x_offset,
        w_offset,
        s_offset,
        M,
        N,
        K,
        bits,
    ).plan;
}

/// Pure scratch byte calculation (caller-allocated `SlabPool` / `Arena` tensor, 256B-aligned sub-slices).
/// Returns `0` for single-stage kernels that require no scratch.
pub fn scratchBytesNeededFor(
    dev_class: DeviceClass,
    supports_nax: bool,
    int8_enabled: bool,
    cores: u32,
    M: u32,
    N: u32,
    K: u32,
    bits: u32,
    x_byte_offset: usize,
    w_byte_offset: usize,
    s_byte_offset: usize,
) usize {
    if (M == 0 or N == 0 or K == 0 or (bits != 2 and bits != 4)) return 0;
    const d = selectDispatchPlanDetails(
        dev_class,
        supports_nax,
        int8_enabled and bits == 4,
        cores,
        x_byte_offset,
        w_byte_offset,
        s_byte_offset,
        M,
        N,
        K,
        bits,
    );
    const copy_x_bytes: usize = if (d.copy_x)
        alignUpUsize(@as(usize, M) *| @as(usize, K) *| 2, 256)
    else
        0;
    return switch (d.plan) {
        .qmm_int_nax => blk: {
            const rows: usize = @as(usize, ceilDiv(M, 64)) *| 64;
            const xq_bytes = alignUpUsize(rows *| @as(usize, K), 256);
            const xs_bytes = alignUpUsize(rows *| (@as(usize, 2) *| (@as(usize, K) / 64)) *| @sizeOf(f32), 256);
            const inter_bytes: usize = if (d.split_k > 1)
                alignUpUsize(@as(usize, d.split_k) *| @as(usize, M) *| @as(usize, N) *| @sizeOf(f32), 256)
            else
                0;
            break :blk xq_bytes +| xs_bytes +| inter_bytes;
        },
        .qmm_splitk_nax => blk: {
            const inter_bytes = alignUpUsize(@as(usize, d.split_k) *| @as(usize, M) *| @as(usize, N) *| @sizeOf(f32), 256);
            break :blk copy_x_bytes +| inter_bytes;
        },
        .qmm_nax_staged => copy_x_bytes,
        else => 0,
    };
}

/// Exact scratch bytes needed from caller's `SlabPool` / `Arena` for `q4G64Mlx` / `q2G64Mlx`.
/// Returns `0` when the selected MLX path is single-stage and requires no scratch buffer.
pub fn scratchBytesNeeded(
    dev: Device,
    M: u32,
    N: u32,
    K: u32,
    bits: u32,
    x_byte_offset: usize,
    w_byte_offset: usize,
    s_byte_offset: usize,
) usize {
    return scratchBytesNeededFor(
        detectDeviceClass(dev),
        dev.info.supportsNax(),
        int8QmmEnabled(),
        gpuCoreCount(dev),
        M,
        N,
        K,
        bits,
        x_byte_offset,
        w_byte_offset,
        s_byte_offset,
    );
}

fn getPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8) Error!Pipeline {
    const bundle: KernelBundle = .{
        .fn_name_z = fn_name_z,
        .msl_source = SOURCE,
        .math_mode = if (types.isMlxMathOrder()) .precise else .fast,
    };
    return cache.getOrCompileBundle(dev, bundle);
}

fn getNaxOpsPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8) Error!Pipeline {
    const bundle: KernelBundle = .{
        .fn_name_z = fn_name_z,
        .msl_source = NAX_OPS_SOURCE,
        .math_mode = if (types.isMlxMathOrder()) .precise else .fast,
    };
    return cache.getOrCompileBundle(dev, bundle);
}

/// Create a non-owning sub-slice `Tensor` view inside caller-allocated `scratch` with
/// overflow/bounds/alignment checks so `enc.setTensor` / `enc.setTensorReadOnly` properly
/// track RAW/WAW/WAR dependencies in `ReplayGraph` (including patchable and arena tensors).
fn sliceScratchView(scratch: Tensor, rel_offset: usize, byte_len: usize) Error!Tensor {
    if (scratch.mtl_buf == null) return Error.InvalidShape;
    if (!scratch.isRowContiguous()) return Error.InvalidShape;
    if ((scratch.byte_offset & 15) != 0) return Error.InvalidShape;
    const end = std.math.add(usize, rel_offset, byte_len) catch return Error.InvalidShape;
    if (end > scratch.nbytes()) return Error.InvalidShape;
    var view = scratch;
    view.byte_offset = std.math.add(usize, scratch.byte_offset, rel_offset) catch return Error.InvalidShape;
    if (view.patch_id != null) {
        view.patch_rel_offset = std.math.add(usize, scratch.patch_rel_offset, rel_offset) catch return Error.InvalidShape;
    }
    if (view.host_ptr) |hp| {
        view.host_ptr = hp + rel_offset;
    }
    return view;
}

fn dispatchCopyXAligned(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    dst_view: Tensor,
    M: u32,
    K: u32,
) Error!void {
    const count = std.math.mul(usize, @as(usize, M), @as(usize, K)) catch return Error.InvalidShape;
    const count_u32 = std.math.cast(u32, count) orelse return Error.InvalidShape;
    const pso = try getPso(dev, cache, "qs_mlx_bf16_copy");
    const params: QsMlxCopyParams = .{ .count = count };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensor(dst_view, 1);
    try enc.setValue(QsMlxCopyParams, &params, 2);
    try enc.dispatchThreads(.{ count_u32, 1, 1 }, .{ @min(count_u32, 256), 1, 1 });
    if (enc.recorder == null) enc.memoryBarrierBuffers();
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

fn dispatchSplitKAccum(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    inter_view: Tensor,
    y: Tensor,
    M: u32,
    N: u32,
    split_k: u32,
) Error!void {
    const accum_pso = try getPso(dev, cache, "qs_mlx_qmm_splitk_accum_bf16_f32");
    const accum_params: QsMlxQmmSplitKAccumParams = .{
        .k_partitions = @intCast(split_k),
        .ldd = @intCast(N),
        .M = @intCast(M),
        .partition_stride = @as(i64, M) * @as(i64, N),
    };
    const tg = getBlockDims2d(N, M, accum_pso.max_tg_threads);
    enc.setPipeline(accum_pso);
    try enc.setTensorReadOnly(inter_view, 0);
    try enc.setTensor(y, 1);
    try enc.setValue(QsMlxQmmSplitKAccumParams, &accum_params, 2);
    try enc.dispatchThreads(.{ N, M, 1 }, tg);
}

fn dispatchQmvFast(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    M: u32,
    N: u32,
    K: u32,
    comptime bits: u32,
) Error!void {
    const fn_name: [:0]const u8 = if (bits == 4)
        "qs_q4_g64_mlx_qmv_fast_bf16"
    else
        "qs_q2_g64_mlx_qmv_fast_bf16";
    const pso = try getPso(dev, cache, fn_name);
    const params: QsMlxQmvParams = .{ .M = M, .N = N, .K = K };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w_q, 1);
    try enc.setTensorReadOnly(scales, 2);
    try enc.setTensorReadOnly(biases, 3);
    try enc.setTensor(y, 4);
    try enc.setValue(QsMlxQmvParams, &params, 5);
    try enc.dispatchThreadgroups(.{ M, ceilDiv(N, 8), 1 }, .{ 64, 1, 1 });
}

fn dispatchQmvGeneral(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    M: u32,
    N: u32,
    K: u32,
    comptime bits: u32,
) Error!void {
    const fn_name: [:0]const u8 = if (bits == 4)
        "qs_q4_g64_mlx_qmv_general_bf16"
    else
        "qs_q2_g64_mlx_qmv_general_bf16";
    const pso = try getPso(dev, cache, fn_name);
    const params: QsMlxQmvParams = .{ .M = M, .N = N, .K = K };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w_q, 1);
    try enc.setTensorReadOnly(scales, 2);
    try enc.setTensorReadOnly(biases, 3);
    try enc.setTensor(y, 4);
    try enc.setValue(QsMlxQmvParams, &params, 5);
    try enc.dispatchThreadgroups(.{ M, ceilDiv(N, 8), 1 }, .{ 64, 1, 1 });
}

fn dispatchQmvQuad(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    M: u32,
    N: u32,
    K: u32,
    comptime bits: u32,
) Error!void {
    const fn_name: [:0]const u8 = if (bits == 4)
        (if (K == 64) "qs_q4_g64_mlx_qmv_quad_d64_bf16" else "qs_q4_g64_mlx_qmv_quad_d128_bf16")
    else
        (if (K == 64) "qs_q2_g64_mlx_qmv_quad_d64_bf16" else "qs_q2_g64_mlx_qmv_quad_d128_bf16");
    const pso = try getPso(dev, cache, fn_name);
    const params: QsMlxQmvParams = .{ .M = M, .N = N, .K = K };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w_q, 1);
    try enc.setTensorReadOnly(scales, 2);
    try enc.setTensorReadOnly(biases, 3);
    try enc.setTensor(y, 4);
    try enc.setValue(QsMlxQmvParams, &params, 5);
    try enc.dispatchThreadgroups(.{ M, ceilDiv(N, 64), 1 }, .{ 32, 1, 1 });
}

fn dispatchQ4QmvNax(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    M: u32,
    N: u32,
    K: u32,
) Error!void {
    const fn_name: [:0]const u8 = if (M <= 8) "qs_q4_g64_mlx_qmv_nax_m8_bf16" else "qs_q4_g64_mlx_qmv_nax_bf16";
    const pso = try getNaxOpsPso(dev, cache, fn_name);
    const params: QsMlxQmvParams = .{ .M = M, .N = N, .K = K };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w_q, 1);
    try enc.setTensorReadOnly(scales, 2);
    try enc.setTensorReadOnly(biases, 3);
    try enc.setTensor(y, 4);
    try enc.setValue(QsMlxQmvParams, &params, 5);
    try enc.dispatchThreadgroups(.{ N / 32, 1, 1 }, .{ 32, 8, 1 });
}

fn dispatchQmvWide(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    M: u32,
    N: u32,
    K: u32,
    comptime bits: u32,
) Error!void {
    const aligned16 = (x.byte_offset & 15) == 0;
    const n_tiles = ceilDiv(M, 8);
    const vecs_per_tg: u32 = if (aligned16) ceilDiv(M, n_tiles) else 8;
    const fn_name: [:0]const u8 = if (bits == 4) blk: {
        if (!aligned16) break :blk "qs_q4_g64_mlx_qmv_wide_u32_nv8_bf16";
        break :blk switch (vecs_per_tg) {
            2 => "qs_q4_g64_mlx_qmv_wide_vec_nv2_bf16",
            3 => "qs_q4_g64_mlx_qmv_wide_vec_nv3_bf16",
            4 => "qs_q4_g64_mlx_qmv_wide_vec_nv4_bf16",
            5 => "qs_q4_g64_mlx_qmv_wide_vec_nv5_bf16",
            6 => "qs_q4_g64_mlx_qmv_wide_vec_nv6_bf16",
            7 => "qs_q4_g64_mlx_qmv_wide_vec_nv7_bf16",
            else => "qs_q4_g64_mlx_qmv_wide_vec_nv8_bf16",
        };
    } else blk: {
        if (!aligned16) break :blk "qs_q2_g64_mlx_qmv_wide_u16_nv8_bf16";
        break :blk switch (vecs_per_tg) {
            2 => "qs_q2_g64_mlx_qmv_wide_nv2_bf16",
            3 => "qs_q2_g64_mlx_qmv_wide_nv3_bf16",
            4 => "qs_q2_g64_mlx_qmv_wide_nv4_bf16",
            5 => "qs_q2_g64_mlx_qmv_wide_nv5_bf16",
            6 => "qs_q2_g64_mlx_qmv_wide_nv6_bf16",
            7 => "qs_q2_g64_mlx_qmv_wide_nv7_bf16",
            else => "qs_q2_g64_mlx_qmv_wide_nv8_bf16",
        };
    };
    const pso = try getPso(dev, cache, fn_name);
    const params: QsMlxQmvParams = .{ .M = M, .N = N, .K = K, .vecs_per_tg = vecs_per_tg };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w_q, 1);
    try enc.setTensorReadOnly(scales, 2);
    try enc.setTensorReadOnly(biases, 3);
    try enc.setTensor(y, 4);
    try enc.setValue(QsMlxQmvParams, &params, 5);
    try enc.dispatchThreadgroups(.{ ceilDiv(M, vecs_per_tg), ceilDiv(N, 8), 1 }, .{ 64, 1, 1 });
}

fn dispatchQmmNaxStaged(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    M: u32,
    N: u32,
    K: u32,
    comptime bits: u32,
) Error!void {
    const fn_name: [:0]const u8 = if (bits == 4)
        "qs_q4_g64_mlx_qmm_t_nax_staged_bf16"
    else
        "qs_q2_g64_mlx_qmm_t_nax_staged_bf16";
    const pso = try getPso(dev, cache, fn_name);
    const tiles_n: u32 = N / 64;
    const tiles_m: u32 = ceilDiv(M, 64);
    const swz = resolveQmmSwizzleLog(tiles_m, tiles_n);
    const tile: u32 = @as(u32, 1) << @intCast(swz);
    const grid_x = std.math.mul(u32, tiles_n, tile) catch return Error.InvalidShape;
    const grid_y = ceilDiv(tiles_m, tile);
    const params: QsMlxQmmParams = .{
        .K = @intCast(K),
        .N = @intCast(N),
        .M = @intCast(M),
        .swizzle_log = @intCast(swz),
        .tiles_n = @intCast(tiles_n),
    };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(w_q, 0);
    try enc.setTensorReadOnly(scales, 1);
    try enc.setTensorReadOnly(biases, 2);
    try enc.setTensorReadOnly(x, 3);
    try enc.setTensor(y, 4);
    try enc.setValue(QsMlxQmmParams, &params, 5);
    try enc.dispatchThreadgroups(.{ grid_x, grid_y, 1 }, .{ 128, 1, 1 });
}

fn dispatchQmmNaxSplitK(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    scratch: Tensor,
    inter_off: usize,
    M: u32,
    N: u32,
    K: u32,
    split_k: u32,
    comptime bits: u32,
) Error!void {
    const mn = std.math.mul(usize, @as(usize, M), @as(usize, N)) catch return Error.InvalidShape;
    const inter_elems = std.math.mul(usize, @as(usize, split_k), mn) catch return Error.InvalidShape;
    const inter_bytes = std.math.mul(usize, inter_elems, @sizeOf(f32)) catch return Error.InvalidShape;
    const inter_view = try sliceScratchView(scratch, inter_off, inter_bytes);

    const fn_name: [:0]const u8 = if (bits == 4)
        "qs_q4_g64_mlx_qmm_t_nax_staged_splitk_bf16"
    else
        "qs_q2_g64_mlx_qmm_t_nax_staged_splitk_bf16";
    const pso = try getPso(dev, cache, fn_name);
    const tiles_n: u32 = N / 64;
    const tiles_m: u32 = ceilDiv(M, 64);
    const swz = resolveQmmSwizzleLog(tiles_m, tiles_n);
    const tile: u32 = @as(u32, 1) << @intCast(swz);
    const grid_x = std.math.mul(u32, tiles_n, tile) catch return Error.InvalidShape;
    const grid_y = ceilDiv(tiles_m, tile);
    const params: QsMlxQmmParams = .{
        .K = @intCast(K),
        .N = @intCast(N),
        .M = @intCast(M),
        .k_partition_size = @intCast(K / split_k),
        .split_k_partition_stride = @as(i64, M) * @as(i64, N),
        .swizzle_log = @intCast(swz),
        .tiles_n = @intCast(tiles_n),
    };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(w_q, 0);
    try enc.setTensorReadOnly(scales, 1);
    try enc.setTensorReadOnly(biases, 2);
    try enc.setTensorReadOnly(x, 3);
    try enc.setTensor(inter_view, 4);
    try enc.setValue(QsMlxQmmParams, &params, 5);
    try enc.dispatchThreadgroups(.{ grid_x, grid_y, split_k }, .{ 128, 1, 1 });

    // During ReplayGraph capture (`enc.recorder != null`), `replay.zig` tracks RAW dependency
    // on `inter_view` (written here, read-only in `dispatchSplitKAccum`) without a global fence.
    if (enc.recorder == null) enc.memoryBarrierBuffers();
    try dispatchSplitKAccum(dev, cache, enc, inter_view, y, M, N, split_k);
}

fn dispatchQmmNaxTgp(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    M: u32,
    N: u32,
    K: u32,
    comptime bits: u32,
) Error!void {
    const bm: u32 = if (M <= 32) 32 else 64;
    const aligned_n = (N % 64) == 0;
    const fn_name: [:0]const u8 = if (bits == 4) (if (bm == 32)
        (if (aligned_n) "qs_q4_g64_mlx_qmm_t_nax_tgp_bm32_aln1_bf16" else "qs_q4_g64_mlx_qmm_t_nax_tgp_bm32_aln0_bf16")
    else
        (if (aligned_n) "qs_q4_g64_mlx_qmm_t_nax_tgp_bm64_aln1_bf16" else "qs_q4_g64_mlx_qmm_t_nax_tgp_bm64_aln0_bf16")) else (if (bm == 32)
        (if (aligned_n) "qs_q2_g64_mlx_qmm_t_nax_tgp_bm32_aln1_bf16" else "qs_q2_g64_mlx_qmm_t_nax_tgp_bm32_aln0_bf16")
    else
        (if (aligned_n) "qs_q2_g64_mlx_qmm_t_nax_tgp_bm64_aln1_bf16" else "qs_q2_g64_mlx_qmm_t_nax_tgp_bm64_aln0_bf16"));

    const pso = try getPso(dev, cache, fn_name);
    const tiles_n: u32 = ceilDiv(N, 64);
    const tiles_m: u32 = ceilDiv(M, bm);
    const swz = resolveQmmSwizzleLog(tiles_m, tiles_n);
    const tile: u32 = @as(u32, 1) << @intCast(swz);
    const grid_x = std.math.mul(u32, tiles_n, tile) catch return Error.InvalidShape;
    const grid_y = ceilDiv(tiles_m, tile);
    const params: QsMlxQmmParams = .{
        .K = @intCast(K),
        .N = @intCast(N),
        .M = @intCast(M),
        .swizzle_log = @intCast(swz),
        .tiles_n = @intCast(tiles_n),
    };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(w_q, 0);
    try enc.setTensorReadOnly(scales, 1);
    try enc.setTensorReadOnly(biases, 2);
    try enc.setTensorReadOnly(x, 3);
    try enc.setTensor(y, 4);
    try enc.setValue(QsMlxQmmParams, &params, 5);
    try enc.dispatchThreadgroups(.{ grid_x, grid_y, 1 }, .{ 32, 2, 2 });
}

fn dispatchQ4IntNax(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    scratch: Tensor,
    M: u32,
    N: u32,
    K: u32,
    split_k: u32,
) Error!void {
    const rows: usize = std.math.mul(usize, @as(usize, ceilDiv(M, 64)), 64) catch return Error.InvalidShape;
    const xq_raw = std.math.mul(usize, rows, @as(usize, K)) catch return Error.InvalidShape;
    const xq_bytes = alignUpUsize(xq_raw, 256);
    const xs_elems = std.math.mul(usize, rows, @as(usize, 2) * (@as(usize, K) / 64)) catch return Error.InvalidShape;
    const xs_raw = std.math.mul(usize, xs_elems, @sizeOf(f32)) catch return Error.InvalidShape;
    const xs_bytes = alignUpUsize(xs_raw, 256);
    const inter_raw: usize = if (split_k > 1) blk: {
        const mn = std.math.mul(usize, @as(usize, M), @as(usize, N)) catch return Error.InvalidShape;
        const elems = std.math.mul(usize, @as(usize, split_k), mn) catch return Error.InvalidShape;
        break :blk std.math.mul(usize, elems, @sizeOf(f32)) catch return Error.InvalidShape;
    } else 0;

    const off_xs = xq_bytes;
    const off_inter = std.math.add(usize, xq_bytes, xs_bytes) catch return Error.InvalidShape;
    const xq_view = try sliceScratchView(scratch, 0, xq_raw);
    const xs_view = try sliceScratchView(scratch, off_xs, xs_raw);

    // Stage 1: quantize BF16 activations to int8 + per-group float scales & BF16 hi/lo sums.
    const q_pso = try getPso(dev, cache, "qs_q4_g64_mlx_quantize_rows_bf16");
    const q_params: QsMlxQuantizeRowsParams = .{ .K = @intCast(K), .M = @intCast(M) };
    const tx: u32 = ceilDiv(K / 8, 32) * 32;
    enc.setPipeline(q_pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensor(xq_view, 1);
    try enc.setTensor(xs_view, 2);
    try enc.setValue(QsMlxQuantizeRowsParams, &q_params, 3);
    try enc.dispatchThreads(.{ tx, M, 1 }, .{ @min(tx, 256), 1, 1 });

    if (enc.recorder == null) enc.memoryBarrierBuffers();

    // Stage 2: INT8 NAX QMM (`split_k == 1` writes BF16 `y` directly; `split_k > 1` writes f32 partials + accum).
    const tiles_n: u32 = N / 64;
    if (split_k == 1) {
        // Use BM=128, WM=8 (256 threads/TG, identical 10.5 KB SMEM, 2x fewer Q4 weight/scale/bias reads)
        // on wide N >= 8192 matrices (tiles_n >= 128, e.g. DFlash2 gate_up N=12288) where BM=128 fills
        // 4.8-9.6 full waves on 80-core Ultra; keep BM=64 on narrow N=2048/2560 where 128-thread TGs
        // maintain 2x wave count and avoid tail-wave stalls (strictly 0-ULP bit-identical).
        const tiles_m128: u32 = ceilDiv(M, 128);
        const bm128_ovr = g_qmm_bm128_override.load(.acquire);
        const use_bm128 = if (bm128_ovr >= 0)
            (bm128_ovr != 0)
        else
            qmmBm128EnvEnabled() and (M >= 128) and (tiles_n >= 128);
        const tiles_m: u32 = if (use_bm128) tiles_m128 else ceilDiv(M, 64);
        const swz = resolveQmmSwizzleLog(tiles_m, tiles_n);
        const tile: u32 = @as(u32, 1) << @intCast(swz);
        const grid_x = std.math.mul(u32, tiles_n, tile) catch return Error.InvalidShape;
        const grid_y = ceilDiv(tiles_m, tile);
        const pso = try getPso(dev, cache, if (use_bm128) "qs_q4_g64_mlx_qmm_t_int_nax_bm128_bf16" else "qs_q4_g64_mlx_qmm_t_int_nax_bf16");
        const params: QsMlxQmmParams = .{
            .K = @intCast(K),
            .N = @intCast(N),
            .M = @intCast(M),
            .swizzle_log = @intCast(swz),
            .tiles_n = @intCast(tiles_n),
        };
        enc.setPipeline(pso);
        try enc.setTensorReadOnly(w_q, 0);
        try enc.setTensorReadOnly(scales, 1);
        try enc.setTensorReadOnly(biases, 2);
        try enc.setTensorReadOnly(xq_view, 3);
        try enc.setTensorReadOnly(xs_view, 4);
        try enc.setTensor(y, 5);
        try enc.setValue(QsMlxQmmParams, &params, 6);
        try enc.dispatchThreadgroups(.{ grid_x, grid_y, 1 }, .{ if (use_bm128) 256 else 128, 1, 1 });
        return;
    }

    const tiles_m: u32 = ceilDiv(M, 64);
    const swz = resolveQmmSwizzleLog(tiles_m, tiles_n);
    const tile: u32 = @as(u32, 1) << @intCast(swz);
    const grid_x = std.math.mul(u32, tiles_n, tile) catch return Error.InvalidShape;
    const grid_y = ceilDiv(tiles_m, tile);

    const inter_view = try sliceScratchView(scratch, off_inter, inter_raw);
    const pso = try getPso(dev, cache, "qs_q4_g64_mlx_qmm_t_int_nax_splitk_bf16");
    const params: QsMlxQmmParams = .{
        .K = @intCast(K),
        .N = @intCast(N),
        .M = @intCast(M),
        .k_partition_size = @intCast(K / split_k),
        .split_k_partition_stride = @as(i64, M) * @as(i64, N),
        .swizzle_log = @intCast(swz),
        .tiles_n = @intCast(tiles_n),
    };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(w_q, 0);
    try enc.setTensorReadOnly(scales, 1);
    try enc.setTensorReadOnly(biases, 2);
    try enc.setTensorReadOnly(xq_view, 3);
    try enc.setTensorReadOnly(xs_view, 4);
    try enc.setTensor(inter_view, 5);
    try enc.setValue(QsMlxQmmParams, &params, 6);
    try enc.dispatchThreadgroups(.{ grid_x, grid_y, split_k }, .{ 128, 1, 1 });

    if (enc.recorder == null) enc.memoryBarrierBuffers();
    try dispatchSplitKAccum(dev, cache, enc, inter_view, y, M, N, split_k);
}

fn validateQmmInputs(
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    M: u32,
    N: u32,
    K: u32,
    comptime bits: u32,
) Error!void {
    if (x.dtype != .bfloat16 or y.dtype != .bfloat16 or w_q.dtype != .uint32 or
        scales.dtype != .bfloat16 or biases.dtype != .bfloat16) return Error.InvalidDType;
    if (!x.isRowContiguous() or !w_q.isRowContiguous() or !scales.isRowContiguous() or
        !biases.isRowContiguous() or !y.isRowContiguous()) return Error.InvalidShape;
    if (K == 0 or (K % 64) != 0) return Error.InvalidShape;
    if (M > std.math.maxInt(i32) or N > std.math.maxInt(i32) or K > std.math.maxInt(i32)) {
        return Error.InvalidShape;
    }
    const pack_factor: usize = 32 / bits;
    const exp_x = std.math.mul(usize, @as(usize, M), @as(usize, K)) catch return Error.InvalidShape;
    const exp_w = std.math.mul(usize, @as(usize, N), @as(usize, K) / pack_factor) catch return Error.InvalidShape;
    const exp_sb = std.math.mul(usize, @as(usize, N), @as(usize, K) / 64) catch return Error.InvalidShape;
    const exp_y = std.math.mul(usize, @as(usize, M), @as(usize, N)) catch return Error.InvalidShape;
    if (x.elemCount() < exp_x or w_q.elemCount() < exp_w or
        scales.elemCount() < exp_sb or biases.elemCount() < exp_sb or y.elemCount() < exp_y)
    {
        return Error.InvalidShape;
    }
}

fn dispatchMlxQmmCommon(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    M: u32,
    N: u32,
    K: u32,
    scratch_opt: ?Tensor,
    comptime bits: u32,
) Error!void {
    try validateQmmInputs(x, w_q, scales, biases, y, M, N, K, bits);
    if (M == 0 or N == 0) return;

    const dev_class = detectDeviceClass(dev);
    const cores = gpuCoreCount(dev);
    const details = selectDispatchPlanDetails(
        dev_class,
        dev.info.supportsNax(),
        bits == 4 and int8QmmEnabled(),
        cores,
        x.byte_offset,
        w_q.byte_offset,
        scales.byte_offset,
        M,
        N,
        K,
        bits,
    );

    const needed = scratchBytesNeededFor(
        dev_class,
        dev.info.supportsNax(),
        bits == 4 and int8QmmEnabled(),
        cores,
        M,
        N,
        K,
        bits,
        x.byte_offset,
        w_q.byte_offset,
        scales.byte_offset,
    );
    if (needed > 0) {
        const scratch = scratch_opt orelse return Error.InvalidShape;
        if (scratch.mtl_buf == null or !scratch.isRowContiguous() or
            (scratch.byte_offset & 15) != 0 or scratch.nbytes() < needed)
        {
            return Error.InvalidShape;
        }
    }

    var eff_x = x;
    var inter_off: usize = 0;
    if (details.copy_x) {
        const scratch = scratch_opt orelse return Error.InvalidShape;
        const x_bytes = std.math.mul(usize, std.math.mul(usize, @as(usize, M), @as(usize, K)) catch return Error.InvalidShape, 2) catch return Error.InvalidShape;
        const x_copy_view = try sliceScratchView(scratch, 0, x_bytes);
        try dispatchCopyXAligned(dev, cache, enc, x, x_copy_view, M, K);
        eff_x = x_copy_view;
        inter_off = alignUpUsize(x_bytes, 256);
    }

    switch (details.plan) {
        .qmv_quad => return dispatchQmvQuad(dev, cache, enc, x, w_q, scales, biases, y, M, N, K, bits),
        .qmv_general => return dispatchQmvGeneral(dev, cache, enc, x, w_q, scales, biases, y, M, N, K, bits),
        .qmv_fast => return dispatchQmvFast(dev, cache, enc, x, w_q, scales, biases, y, M, N, K, bits),
        .qmv_wide => return dispatchQmvWide(dev, cache, enc, x, w_q, scales, biases, y, M, N, K, bits),
        .qmv_nax => {
            if (bits == 4) {
                return dispatchQ4QmvNax(dev, cache, enc, x, w_q, scales, biases, y, M, N, K);
            }
            return dispatchQmvWide(dev, cache, enc, x, w_q, scales, biases, y, M, N, K, bits);
        },
        .qmm_int_nax => {
            if (bits == 4) {
                const scratch = scratch_opt orelse return Error.InvalidShape;
                return dispatchQ4IntNax(dev, cache, enc, x, w_q, scales, biases, y, scratch, M, N, K, details.split_k);
            }
            return dispatchQmmNaxStaged(dev, cache, enc, eff_x, w_q, scales, biases, y, M, N, K, bits);
        },
        .qmm_splitk_nax => {
            const scratch = scratch_opt orelse return Error.InvalidShape;
            return dispatchQmmNaxSplitK(dev, cache, enc, eff_x, w_q, scales, biases, y, scratch, inter_off, M, N, K, details.split_k, bits);
        },
        .qmm_nax_staged => return dispatchQmmNaxStaged(dev, cache, enc, eff_x, w_q, scales, biases, y, M, N, K, bits),
        .qmm_nax_tgp => return dispatchQmmNaxTgp(dev, cache, enc, x, w_q, scales, biases, y, M, N, K, bits),
    }
}

/// Exact `MathOrder.mlx` Q4-G64 dispatcher for ALL `M >= 1` (`qmv_quad`, `qmv_general`,
/// `qmv_fast`, `qmv_wide`, `qmv_nax`, `qmm_int_nax`, `qmm_splitk_nax`, `qmm_nax_staged`, `qmm_nax_tgp`).
/// Caller must pass `scratch_opt` with at least `scratchBytesNeeded(...)` bytes when non-zero.
pub fn q4G64Mlx(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    M: u32,
    N: u32,
    K: u32,
    scratch_opt: ?Tensor,
) Error!void {
    return dispatchMlxQmmCommon(dev, cache, enc, x, w_q, scales, biases, y, M, N, K, scratch_opt, 4);
}

/// Exact `MathOrder.mlx` Q2-G64 dispatcher for ALL `M >= 1` (`qmv_quad`, `qmv_general`,
/// `qmv_fast`, `qmv_wide`, `qmm_splitk_nax`, `qmm_nax_staged`, `qmm_nax_tgp`).
/// Caller must pass `scratch_opt` with at least `scratchBytesNeeded(...)` bytes when non-zero.
pub fn q2G64Mlx(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    M: u32,
    N: u32,
    K: u32,
    scratch_opt: ?Tensor,
) Error!void {
    return dispatchMlxQmmCommon(dev, cache, enc, x, w_q, scales, biases, y, M, N, K, scratch_opt, 2);
}

test "selectDispatchPlan matches MLX quantized.cpp on 80-core M5 Ultra" {
    // Q4-G64 M=1..16
    try std.testing.expectEqual(DispatchPlan.qmv_fast, selectDispatchPlan(.ultra, true, true, 80, 0, 0, 0, 1, 2048, 10240, 4));
    try std.testing.expectEqual(DispatchPlan.qmv_wide, selectDispatchPlan(.ultra, true, true, 80, 0, 0, 0, 2, 2048, 10240, 4));
    try std.testing.expectEqual(DispatchPlan.qmv_wide, selectDispatchPlan(.ultra, true, true, 80, 0, 0, 0, 3, 2048, 10240, 4));
    try std.testing.expectEqual(DispatchPlan.qmv_nax, selectDispatchPlan(.ultra, true, true, 80, 0, 0, 0, 4, 2048, 10240, 4));
    try std.testing.expectEqual(DispatchPlan.qmv_nax, selectDispatchPlan(.ultra, true, true, 80, 0, 0, 0, 16, 2048, 10240, 4));

    // Q4-G64 WEB S=26 shapes:
    //   kv_proj (M=26, N=512, K=2048): vector_limit=32, M*N=13312 < 16384 -> qmv_wide!
    try std.testing.expectEqual(DispatchPlan.qmv_wide, selectDispatchPlan(.ultra, true, true, 80, 0, 0, 0, 26, 512, 2048, 4));
    //   w.fc (M=26, N=2048, K=10240): vector_limit=12 -> qmm_splitk_nax (split_k=4)!
    try std.testing.expectEqual(DispatchPlan.qmm_splitk_nax, selectDispatchPlan(.ultra, true, true, 80, 0, 0, 0, 26, 2048, 10240, 4));
    try std.testing.expectEqual(@as(u32, 4), qmmNaxKPartitionsFor(80, 26, 2048, 10240));

    // Q4-G64 M=64, 128 on w.fc (tiles=32, 64 < 120) -> qmm_splitk_nax (split_k=4)!
    try std.testing.expectEqual(DispatchPlan.qmm_splitk_nax, selectDispatchPlan(.ultra, true, true, 80, 0, 0, 0, 64, 2048, 10240, 4));
    try std.testing.expectEqual(DispatchPlan.qmm_splitk_nax, selectDispatchPlan(.ultra, true, true, 80, 0, 0, 0, 128, 2048, 10240, 4));

    // Q4-G64 16K prefill M=2048 shapes (tiles=256 and 1024 >= 120) -> qmm_int_nax (split_k=1)!
    try std.testing.expectEqual(DispatchPlan.qmm_int_nax, selectDispatchPlan(.ultra, true, true, 80, 0, 0, 0, 2048, 512, 2048, 4));
    try std.testing.expectEqual(@as(u32, 1), qmmIntNaxKPartitionsFor(80, 2048, 512, 2048));
    try std.testing.expectEqual(DispatchPlan.qmm_int_nax, selectDispatchPlan(.ultra, true, true, 80, 0, 0, 0, 2048, 2048, 10240, 4));
    try std.testing.expectEqual(@as(u32, 1), qmmIntNaxKPartitionsFor(80, 2048, 2048, 10240));

    // Q4-G64 M=256 N=2048 K=10240 (tiles=128 >= 120) -> qmm_int_nax with split_k=2!
    try std.testing.expectEqual(DispatchPlan.qmm_int_nax, selectDispatchPlan(.ultra, true, true, 80, 0, 0, 0, 256, 2048, 10240, 4));
    try std.testing.expectEqual(@as(u32, 2), qmmIntNaxKPartitionsFor(80, 256, 2048, 10240));

    // Q4-G64 with MLX_ENABLE_INT8_QMM=0 on M=2048 -> qmm_nax_staged!
    try std.testing.expectEqual(DispatchPlan.qmm_nax_staged, selectDispatchPlan(.ultra, true, false, 80, 0, 0, 0, 2048, 2048, 10240, 4));

    // Q2-G64 oracle shapes:
    //   M=1, N=4096, K=2048 -> qmv_fast
    try std.testing.expectEqual(DispatchPlan.qmv_fast, selectDispatchPlan(.ultra, true, true, 80, 0, 0, 0, 1, 4096, 2048, 2));
    //   M=2, N=4096, K=2048 -> qmv_wide
    try std.testing.expectEqual(DispatchPlan.qmv_wide, selectDispatchPlan(.ultra, true, true, 80, 0, 0, 0, 2, 4096, 2048, 2));
    //   M=8, N=4096, K=2048 -> qmm_splitk_nax (split_k=4)!
    try std.testing.expectEqual(DispatchPlan.qmm_splitk_nax, selectDispatchPlan(.ultra, true, true, 80, 0, 0, 0, 8, 4096, 2048, 2));
    try std.testing.expectEqual(@as(u32, 4), qmmNaxKPartitionsFor(80, 8, 4096, 2048));

    // Lean counterexample #12: K == 64 or K == 128 routes to qmv_quad (both Q4 and Q2, M=1 and M=2)
    try std.testing.expectEqual(DispatchPlan.qmv_quad, selectDispatchPlan(.ultra, true, true, 80, 0, 0, 0, 1, 256, 64, 4));
    try std.testing.expectEqual(DispatchPlan.qmv_quad, selectDispatchPlan(.ultra, true, true, 80, 0, 0, 0, 2, 256, 128, 4));
    try std.testing.expectEqual(DispatchPlan.qmv_quad, selectDispatchPlan(.ultra, true, true, 80, 0, 0, 0, 1, 256, 128, 2));

    // Lean counterexample #13: M == 1 with K % 512 != 0 (and K > 128) routes to qmv_general
    try std.testing.expectEqual(DispatchPlan.qmv_general, selectDispatchPlan(.ultra, true, true, 80, 0, 0, 0, 1, 2048, 256, 4));
    try std.testing.expectEqual(DispatchPlan.qmv_general, selectDispatchPlan(.ultra, true, true, 80, 0, 0, 0, 1, 2048, 384, 2));

    // Scratch byte calculations
    try std.testing.expectEqual(@as(usize, 0), scratchBytesNeededFor(.ultra, true, true, 80, 1, 2048, 10240, 4, 0, 0, 0));
    try std.testing.expectEqual(@as(usize, 0), scratchBytesNeededFor(.ultra, true, true, 80, 8, 2048, 10240, 4, 0, 0, 0));
    try std.testing.expect(scratchBytesNeededFor(.ultra, true, true, 80, 26, 2048, 10240, 4, 0, 0, 0) >= 4 * 26 * 2048 * 4);
    try std.testing.expect(scratchBytesNeededFor(.ultra, true, true, 80, 2048, 2048, 10240, 4, 0, 0, 0) > 0);
    // Unaligned x_byte_offset % 8 != 0 on split-K path adds aligned x copy bytes
    const aligned_sk = scratchBytesNeededFor(.ultra, true, true, 80, 26, 2048, 10240, 4, 0, 0, 0);
    const unaligned_sk = scratchBytesNeededFor(.ultra, true, true, 80, 26, 2048, 10240, 4, 2, 0, 0);
    try std.testing.expectEqual(aligned_sk + alignUpUsize(26 * 10240 * 2, 256), unaligned_sk);
}
