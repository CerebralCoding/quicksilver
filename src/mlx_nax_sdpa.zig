//! Exact MLX NAX BF16 Attention Dispatchers for Quicksilver (`MathOrder.mlx` 0-ULP parity
//! + full Apple Silicon M5 / Apple10 NAX prefill & split-KV verify throughput).
//!
//! Ported from Apple MLX `scaled_dot_product_attention.cpp` + `steel_attention_nax.h` +
//! `sdpa_vector.h` (`sdpa_split_reduce`), MIT License.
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

pub const SOURCE: []const u8 = @embedFile("metal/qs_mlx_nax_sdpa.metal");

pub const SplitNaxBlocks = struct {
    blocks: u32,
    split_blocks: u32,
};

const QsMlxAttnParams = extern struct {
    B: i32,
    H: i32,
    D: i32,

    qL: i32,
    kL: i32,

    gqa_factor: i32,
    scale: f32,

    NQ: i32,
    NK: i32,

    NQ_aligned: i32,
    NK_aligned: i32,

    qL_rem: i32,
    kL_rem: i32,
    qL_off: i32,

    align_Q: u32,
    align_K: u32,
    do_causal: u32,
    split_blocks: i32,

    Q_strides: [3]i64,
    K_strides: [3]i64,
    V_strides: [3]i64,
    O_strides: [3]i64,
};

const QsMlxSplitReduceParams = extern struct {
    blocks: i32,
    _pad: i32 = 0,
    out_strides: [3]i64,
};

comptime {
    std.debug.assert(@sizeOf(QsMlxAttnParams) == 168);
    std.debug.assert(@offsetOf(QsMlxAttnParams, "Q_strides") == 72);
    std.debug.assert(@offsetOf(QsMlxAttnParams, "O_strides") == 144);
    std.debug.assert(@sizeOf(QsMlxSplitReduceParams) == 32);
    std.debug.assert(@offsetOf(QsMlxSplitReduceParams, "out_strides") == 8);
}

inline fn ceilDiv(a: u32, b: u32) u32 {
    return if (a == 0) 0 else (a - 1) / b + 1;
}

fn getPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8) Error!Pipeline {
    const bundle: KernelBundle = .{
        .fn_name_z = fn_name_z,
        .msl_source = SOURCE,
        .math_mode = if (types.isMlxMathOrder()) .precise else .fast,
    };
    return cache.getOrCompileBundle(dev, bundle);
}

/// Matches upstream `scaled_dot_product_attention.cpp:1024,1041-1043`:
/// NAX target threadgroups = 320 on Pro/Max/Ultra (`devc == 'c' || 's' || 'd'`),
/// halved to 160 only on base GPUs (`devc == 'g' || devc == 'p'`).
fn targetTgsForDevice(dev: Device) u32 {
    const nm = dev.info.name();
    if (std.mem.indexOf(u8, nm, "Pro") != null or
        std.mem.indexOf(u8, nm, "Max") != null or
        std.mem.indexOf(u8, nm, "Ultra") != null)
    {
        return 320;
    }
    return 160;
}

/// Returns true for head dimensions implemented by the exact MLX NAX full/split kernels.
pub fn supportsFullNax(D: u32) bool {
    return D == 64 or D == 128 or D == 256;
}

/// Exact match to Stock MLX `scaled_dot_product_attention.cpp:38-65` (`use_split` + `use_nax_split`)
/// for BF16 unmasked, no-sinks, non-windowed attention on NAX-capable Apple Silicon.
pub fn shouldUseSplitNax(dev: Device, HQ: u32, HKV: u32, SQ: u32, SK: u32, D: u32) bool {
    if (!dev.info.supportsNax()) return false;
    if (!supportsFullNax(D)) return false;
    if (HKV == 0 or (HQ % HKV) != 0) return false;
    if (SQ == 0 or SQ > 8) return false;
    const gqa_factor: u64 = @as(u64, HQ / HKV);
    const rows: u64 = @as(u64, SQ) * gqa_factor;
    return rows > 32 and rows <= 128 and SK >= 128;
}

/// Exact match to Stock MLX `scaled_dot_product_attention.cpp:1017-1054` block partitioning
/// for `attention_split_nax` (`bq = 16`, `bk = 32`).
pub fn splitNaxBlocks(dev: Device, B: u32, HQ: u32, HKV: u32, SQ: u32, SK: u32) SplitNaxBlocks {
    const bk: u32 = 32;
    const bq: u32 = 16;
    const gqa_factor: u32 = if (HKV > 0) HQ / HKV else 1;
    const target_tgs: u32 = targetTgsForDevice(dev);
    const total_rows: u32 = gqa_factor *| SQ;
    const row_groups: u32 = @max(@as(u32, 1), ceilDiv(@max(@as(u32, 1), total_rows), bq));
    const nk: u32 = @max(@as(u32, 1), ceilDiv(@max(@as(u32, 1), SK), bk));
    const current_tgs: u32 = @max(@as(u32, 1), B *| HKV *| row_groups);
    var blocks: u32 = @max(@as(u32, 1), target_tgs / current_tgs);
    const split_blocks: u32 = ceilDiv(nk, blocks);
    blocks = ceilDiv(nk, split_blocks);
    return .{
        .blocks = blocks,
        .split_blocks = split_blocks,
    };
}

const ValidatedAttnDims = struct {
    B: u32,
    HQ: u32,
    HKV: u32,
    SQ: u32,
    SK: u32,
    D: u32,
};

fn validateBf16AttnTensors(q: Tensor, k: Tensor, v: Tensor, o: Tensor) Error!ValidatedAttnDims {
    if (q.dtype != .bfloat16 or k.dtype != .bfloat16 or v.dtype != .bfloat16 or o.dtype != .bfloat16) {
        return Error.InvalidDType;
    }
    if (q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or o.ndim != 4) return Error.InvalidShape;
    if (q.strides[3] != 1 or k.strides[3] != 1 or v.strides[3] != 1 or o.strides[3] != 1) {
        return Error.InvalidShape;
    }
    if (q.strides[0] < 0 or q.strides[1] < 0 or q.strides[2] < 0) return Error.InvalidShape;
    if (k.strides[0] < 0 or k.strides[1] < 0 or k.strides[2] < 0) return Error.InvalidShape;
    if (v.strides[0] < 0 or v.strides[1] < 0 or v.strides[2] < 0) return Error.InvalidShape;
    if (o.strides[0] < 0 or o.strides[1] < 0 or o.strides[2] < 0) return Error.InvalidShape;

    const B = std.math.cast(u32, q.shape[0]) orelse return Error.InvalidShape;
    const HQ = std.math.cast(u32, q.shape[1]) orelse return Error.InvalidShape;
    const SQ = std.math.cast(u32, q.shape[2]) orelse return Error.InvalidShape;
    const D = std.math.cast(u32, q.shape[3]) orelse return Error.InvalidShape;
    const HKV = std.math.cast(u32, k.shape[1]) orelse return Error.InvalidShape;
    const SK = std.math.cast(u32, k.shape[2]) orelse return Error.InvalidShape;

    if (!supportsFullNax(D)) return Error.UnsupportedOperation;
    if (HKV == 0 or (HQ % HKV) != 0) return Error.InvalidShape;
    if (k.shape[0] != q.shape[0] or k.shape[3] != q.shape[3]) return Error.InvalidShape;
    if (v.shape[0] != k.shape[0] or v.shape[1] != k.shape[1] or v.shape[2] != k.shape[2] or v.shape[3] != k.shape[3]) {
        return Error.InvalidShape;
    }
    if (o.shape[0] != q.shape[0] or o.shape[1] != q.shape[1] or o.shape[2] != q.shape[2] or o.shape[3] != q.shape[3]) {
        return Error.InvalidShape;
    }

    return .{
        .B = B,
        .HQ = HQ,
        .HKV = HKV,
        .SQ = SQ,
        .SK = SK,
        .D = D,
    };
}

/// Full Self-Attention NAX (`attention_nax_dsplit` for D=256; `attention_nax` for D=128, D=64).
/// Supports arbitrary strided Q/K/V/O with `stride[3] == 1` (including contiguous `[B, H, qL, D]`
/// output and strided KV cache views). Compiles with `.precise` (`MTLMathModeSafe`).
pub fn fullSdpaMlxNax(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    scale: f32,
    is_causal: bool,
) Error!void {
    if (!dev.info.supportsNax()) return Error.UnsupportedOperation;
    const dims = try validateBf16AttnTensors(q, k, v, o);
    if (dims.B == 0 or dims.HQ == 0 or dims.SQ == 0 or dims.SK == 0) return;

    const bq: u32 = 64;
    const bk: u32 = 32;
    const nq: u32 = ceilDiv(dims.SQ, bq);
    const nk: u32 = ceilDiv(dims.SK, bk);
    const nq_aligned: u32 = dims.SQ / bq;
    const nk_aligned: u32 = dims.SK / bk;
    const ql_rem: u32 = dims.SQ - nq_aligned * bq;
    const kl_rem: u32 = dims.SK - nk_aligned * bk;

    const sk_i32 = std.math.cast(i32, dims.SK) orelse return Error.InvalidShape;
    const sq_i32 = std.math.cast(i32, dims.SQ) orelse return Error.InvalidShape;
    const ql_off: i32 = sk_i32 - sq_i32;

    const params: QsMlxAttnParams = .{
        .B = std.math.cast(i32, dims.B) orelse return Error.InvalidShape,
        .H = std.math.cast(i32, dims.HQ) orelse return Error.InvalidShape,
        .D = @intCast(dims.D),
        .qL = sq_i32,
        .kL = sk_i32,
        .gqa_factor = @intCast(dims.HQ / dims.HKV),
        .scale = scale,
        .NQ = @intCast(nq),
        .NK = @intCast(nk),
        .NQ_aligned = @intCast(nq_aligned),
        .NK_aligned = @intCast(nk_aligned),
        .qL_rem = @intCast(ql_rem),
        .kL_rem = @intCast(kl_rem),
        .qL_off = ql_off,
        .align_Q = if (ql_rem == 0) 1 else 0,
        .align_K = if (kl_rem == 0) 1 else 0,
        .do_causal = if (is_causal) 1 else 0,
        .split_blocks = 0,
        .Q_strides = .{ q.strides[0], q.strides[1], q.strides[2] },
        .K_strides = .{ k.strides[0], k.strides[1], k.strides[2] },
        .V_strides = .{ v.strides[0], v.strides[1], v.strides[2] },
        .O_strides = .{ o.strides[0], o.strides[1], o.strides[2] },
    };

    const fn_name_z: [:0]const u8 = switch (dims.D) {
        256 => "qs_mlx_attn_nax_dsplit_bf16_d256",
        128 => "qs_mlx_attn_nax_bf16_d128",
        64 => "qs_mlx_attn_nax_bf16_d64",
        else => return Error.UnsupportedOperation,
    };
    const wm: u32 = 4;
    const wn: u32 = if (dims.D == 256) 2 else 1;

    const pso = try getPso(dev, cache, fn_name_z);
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(q, 0);
    try enc.setTensorReadOnly(k, 1);
    try enc.setTensorReadOnly(v, 2);
    try enc.setTensor(o, 3);
    try enc.setValue(QsMlxAttnParams, &params, 4);
    try enc.dispatchThreadgroups(.{ nq, dims.HQ, dims.B }, .{ 32, wm, wn });
}

/// Split-KV NAX Attention (`attention_split_nax` + `sdpa_split_reduce` for D=64, D=128, D=256).
/// Scratch tensor requirements (row-contiguous `float32`):
///   - `partials`: at least `B * HQ * SQ * blocks * D` elements (canonical shape `[B, HQ, SQ, blocks, D]`)
///   - `sums`:     at least `B * HQ * SQ * blocks` elements     (canonical shape `[B, HQ, SQ, blocks]`)
///   - `maxs`:     at least `B * HQ * SQ * blocks` elements     (canonical shape `[B, HQ, SQ, blocks]`)
/// where `blocks = splitNaxBlocks(dev, B, HQ, HKV, SQ, SK).blocks`.
pub fn splitSdpaMlxNax(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    partials: Tensor,
    sums: Tensor,
    maxs: Tensor,
    o: Tensor,
    scale: f32,
    is_causal: bool,
) Error!void {
    if (!dev.info.supportsNax()) return Error.UnsupportedOperation;
    const dims = try validateBf16AttnTensors(q, k, v, o);
    if (partials.dtype != .float32 or sums.dtype != .float32 or maxs.dtype != .float32) {
        return Error.InvalidDType;
    }
    if (!partials.isRowContiguous() or !sums.isRowContiguous() or !maxs.isRowContiguous()) {
        return Error.InvalidShape;
    }
    if (dims.B == 0 or dims.HQ == 0 or dims.SQ == 0 or dims.SK == 0) return;

    const sb = splitNaxBlocks(dev, dims.B, dims.HQ, dims.HKV, dims.SQ, dims.SK);
    const b_hq = std.math.mul(usize, @as(usize, dims.B), @as(usize, dims.HQ)) catch return Error.InvalidShape;
    const total_rows = std.math.mul(usize, b_hq, @as(usize, dims.SQ)) catch return Error.InvalidShape;
    const sm_needed = std.math.mul(usize, total_rows, @as(usize, sb.blocks)) catch return Error.InvalidShape;
    const p_needed = std.math.mul(usize, sm_needed, @as(usize, dims.D)) catch return Error.InvalidShape;
    if (partials.elemCount() < p_needed or sums.elemCount() < sm_needed or maxs.elemCount() < sm_needed) {
        return Error.InvalidShape;
    }

    const bk: u32 = 32;
    const bq: u32 = 16;
    const gqa_factor: u32 = dims.HQ / dims.HKV;
    const gqa_sq = std.math.mul(u32, gqa_factor, dims.SQ) catch return Error.InvalidShape;
    const row_groups: u32 = ceilDiv(gqa_sq, bq);
    const nk: u32 = ceilDiv(dims.SK, bk);
    const nk_aligned: u32 = dims.SK / bk;
    const kl_rem: u32 = dims.SK - nk_aligned * bk;

    const sk_i32 = std.math.cast(i32, dims.SK) orelse return Error.InvalidShape;
    const sq_i32 = std.math.cast(i32, dims.SQ) orelse return Error.InvalidShape;
    const ql_off: i32 = sk_i32 - sq_i32;

    const params: QsMlxAttnParams = .{
        .B = std.math.cast(i32, dims.B) orelse return Error.InvalidShape,
        .H = std.math.cast(i32, dims.HQ) orelse return Error.InvalidShape,
        .D = @intCast(dims.D),
        .qL = sq_i32,
        .kL = sk_i32,
        .gqa_factor = @intCast(gqa_factor),
        .scale = scale,
        .NQ = 1,
        .NK = @intCast(nk),
        .NQ_aligned = 0,
        .NK_aligned = @intCast(nk_aligned),
        .qL_rem = sq_i32,
        .kL_rem = @intCast(kl_rem),
        .qL_off = ql_off,
        .align_Q = 0,
        .align_K = if (kl_rem == 0) 1 else 0,
        .do_causal = if (is_causal) 1 else 0,
        .split_blocks = @intCast(sb.split_blocks),
        .Q_strides = .{ q.strides[0], q.strides[1], q.strides[2] },
        .K_strides = .{ k.strides[0], k.strides[1], k.strides[2] },
        .V_strides = .{ v.strides[0], v.strides[1], v.strides[2] },
        .O_strides = .{ o.strides[0], o.strides[1], o.strides[2] },
    };

    const split_fn_z: [:0]const u8 = switch (dims.D) {
        256 => "qs_mlx_attn_split_nax_bf16_d256",
        128 => "qs_mlx_attn_split_nax_bf16_d128",
        64 => "qs_mlx_attn_split_nax_bf16_d64",
        else => return Error.UnsupportedOperation,
    };
    const reduce_fn_z: [:0]const u8 = switch (dims.D) {
        256 => "qs_mlx_sdpa_split_reduce_bf16_d256",
        128 => "qs_mlx_sdpa_split_reduce_bf16_d128",
        64 => "qs_mlx_sdpa_split_reduce_bf16_d64",
        else => return Error.UnsupportedOperation,
    };
    const wn: u32 = if (dims.D == 256) 2 else 1;

    const pso1 = try getPso(dev, cache, split_fn_z);
    enc.setPipeline(pso1);
    try enc.setTensorReadOnly(q, 0);
    try enc.setTensorReadOnly(k, 1);
    try enc.setTensorReadOnly(v, 2);
    try enc.setTensor(partials, 3);
    try enc.setTensor(sums, 4);
    try enc.setTensor(maxs, 5);
    try enc.setValue(QsMlxAttnParams, &params, 6);
    const grid_x = std.math.mul(u32, sb.blocks, row_groups) catch return Error.InvalidShape;
    try enc.dispatchThreadgroups(.{ grid_x, dims.HKV, dims.B }, .{ 32, wn, 1 });

    // During ReplayGraph capture (`enc.recorder != null`), `replay.zig` tracks buffer-level RAW
    // dependencies on `partials`, `sums`, and `maxs` (written by pass 1, read by pass 2) and
    // inserts only the local pass1 -> pass2 edge instead of a full-graph fence.
    if (enc.recorder == null) enc.memoryBarrierBuffers();

    const rparams: QsMlxSplitReduceParams = .{
        .blocks = @intCast(sb.blocks),
        .out_strides = .{ o.strides[0], o.strides[1], o.strides[2] },
    };
    const pso2 = try getPso(dev, cache, reduce_fn_z);
    enc.setPipeline(pso2);
    try enc.setTensorReadOnly(partials, 0);
    try enc.setTensorReadOnly(sums, 1);
    try enc.setTensorReadOnly(maxs, 2);
    try enc.setTensor(o, 3);
    try enc.setValue(QsMlxSplitReduceParams, &rparams, 4);
    try enc.dispatchThreadgroups(.{ dims.SQ, dims.HQ, dims.B }, .{ 32, 1, 1 });
}
