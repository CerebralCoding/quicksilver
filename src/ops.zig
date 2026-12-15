//! High-level backend-agnostic Zig wrappers over Quicksilver foundation compute kernels.
//! Dispatches through `KernelBundle` (Apple Metal `qs_ops.metal` today; pluggable CUDA/HIP/RDNA 4).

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

pub const OPS_MSL = @embedFile("metal/qs_ops.metal");
pub const NAX_OPS_MSL = @embedFile("metal/qs_nax_ops.metal");

const QsEmbedParams = extern struct {
    M: u32,
    H: u32,
    V: u32,
    tile_copies: u32,
};

const QsRmsNormParams = extern struct {
    M: u32,
    H: u32,
    eps: f32,
    has_weight: u32,
};

const QsGemmParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    _pad: u32 = 0,
};

const QsSliceCopyParams = extern struct {
    B: u32,
    Q: u32,
    q_start: u32,
    E_d: u32,
    H: u32,
    _pad: u32 = 0,
};

const QsConcatParams = extern struct {
    outer: u32,
    a_dim: u32,
    b_dim: u32,
    inner: u32,
};

const QsElemParams = extern struct {
    count: u32,
    op: u32,
    val_f: f32,
    val_u: u32,
};

const QsTileParams = extern struct {
    outer: u32,
    inner: u32,
    reps: u32,
    _pad: u32 = 0,
};

const QsStridedCopyParams = extern struct {
    total: u32,
    ndim: u32,
    shape: [8]i32,
    strides: [8]i64,
};

const QsSdpaParams = extern struct {
    B: u32,
    HQ: u32,
    HKV: u32,
    SQ: u32,
    SK: u32,
    D: u32,
    causal_offset: u32,
    is_causal: u32,
    scale: f32,
    n_splits: u32 = 1,
    k_sb: u64 = 0,
    k_sh: u64 = 0,
    k_ss: u64 = 0,
    v_sb: u64 = 0,
    v_sh: u64 = 0,
    v_ss: u64 = 0,
};

fn getOpPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8) Error!Pipeline {
    const bundle: KernelBundle = .{
        .fn_name_z = fn_name_z,
        .msl_source = OPS_MSL,
        .math_mode = .precise,
    };
    return cache.getOrCompileBundle(dev, bundle);
}

fn getNaxOpPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8) Error!Pipeline {
    const bundle: KernelBundle = .{
        .fn_name_z = fn_name_z,
        .msl_source = NAX_OPS_MSL,
        .math_mode = .fast,
    };
    return cache.getOrCompileBundle(dev, bundle);
}

inline fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

/// Embedding gather (`table [V, H]`, `ids [M] i32` -> `out [M, tile_copies * H]`).
pub fn embedTakeTile(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    table: Tensor,
    ids: Tensor,
    out: Tensor,
    tile_copies: u32,
) Error!void {
    if (table.ndim != 2 or tile_copies == 0) return Error.InvalidShape;
    if (ids.dtype != .int32 or out.dtype != table.dtype) return Error.InvalidDType;
    const V: u32 = @intCast(table.shape[0]);
    const H: u32 = @intCast(table.shape[1]);
    const M: u32 = @intCast(ids.elemCount());
    if (V == 0) return Error.InvalidShape;
    if (M == 0 or H == 0) return;
    const expected_out = std.math.mul(usize, @as(usize, M), std.math.mul(usize, @as(usize, tile_copies), @as(usize, H)) catch return Error.InvalidShape) catch return Error.InvalidShape;
    if (out.elemCount() < expected_out) return Error.InvalidShape;

    const params: QsEmbedParams = .{ .M = M, .H = H, .V = V, .tile_copies = tile_copies };
    switch (table.dtype) {
        .bfloat16 => {
            const pso = try getOpPso(dev, cache, "qs_embed_take_bf16");
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(table, 0);
            try enc.setTensorReadOnly(ids, 1);
            try enc.setTensor(out, 2);
            try enc.setValue(QsEmbedParams, &params, 3);
            const h_vecs = ceilDiv(H, 8);
            try enc.dispatchThreads(.{ h_vecs, M, 1 }, .{ @min(h_vecs, 256), 1, 1 });
        },
        .float32 => {
            const pso = try getOpPso(dev, cache, "qs_embed_take_f32");
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(table, 0);
            try enc.setTensorReadOnly(ids, 1);
            try enc.setTensor(out, 2);
            try enc.setValue(QsEmbedParams, &params, 3);
            try enc.dispatchThreads(.{ H, M, 1 }, .{ @min(H, 256), 1, 1 });
        },
        else => return Error.InvalidDType,
    }
}

pub fn embedTake(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    table: Tensor,
    ids: Tensor,
    out: Tensor,
) Error!void {
    return embedTakeTile(dev, cache, enc, table, ids, out, 1);
}

/// Deterministic RMSNorm over last dimension (`x [..., M, H]`, optional `weight [H]` -> `out`).
pub fn rmsNorm(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    weight: ?Tensor,
    out: Tensor,
    eps: f32,
) Error!void {
    if (x.ndim == 0) return Error.InvalidShape;
    if (out.dtype != x.dtype) return Error.InvalidDType;
    const H: u32 = @intCast(x.shape[x.ndim - 1]);
    if (H == 0) return Error.InvalidShape;
    if (weight) |w| {
        if (w.dtype != x.dtype) return Error.InvalidDType;
        if (w.elemCount() < H) return Error.InvalidShape;
    }
    const M: u32 = @intCast(x.elemCount() / H);
    if (out.elemCount() < x.elemCount()) return Error.InvalidShape;
    if (M == 0) return;

    const params: QsRmsNormParams = .{
        .M = M,
        .H = H,
        .eps = eps,
        .has_weight = if (weight != null) 1 else 0,
    };
    const fn_name: [:0]const u8 = switch (x.dtype) {
        .bfloat16 => "qs_rms_norm_bf16",
        .float32 => "qs_rms_norm_f32",
        else => return Error.InvalidDType,
    };
    const pso = try getOpPso(dev, cache, fn_name);
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(weight orelse x, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsRmsNormParams, &params, 3);
    try enc.dispatchThreadgroups(.{ M, 1, 1 }, .{ 256, 1, 1 });
}

/// Deterministic BF16 matmul `Y[M, N] = X[M, K] @ W[N, K]^T`.
pub fn bf16GemmNt(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_nk: Tensor,
    y: Tensor,
) Error!void {
    if (x.dtype != .bfloat16 or w_nk.dtype != .bfloat16 or y.dtype != .bfloat16) return Error.InvalidDType;
    if (x.ndim < 2 or w_nk.ndim != 2) return Error.InvalidShape;
    const N: u32 = @intCast(w_nk.shape[0]);
    const K: u32 = @intCast(w_nk.shape[1]);
    if (K == 0) return Error.InvalidShape;
    if (x.shape[x.ndim - 1] != @as(i32, @intCast(K))) return Error.InvalidShape;
    if (N == 0) return;
    const M: u32 = @intCast(x.elemCount() / K);
    if (M == 0) return;
    const expected_y = std.math.mul(usize, @as(usize, M), @as(usize, N)) catch return Error.InvalidShape;
    if (y.elemCount() < expected_y) return Error.InvalidShape;

    const params: QsGemmParams = .{ .M = M, .N = N, .K = K };
    // Auto-dispatch Metal 4.0 NAX tiled matmul2d (64x64) for compute-bound M >= 16 on Apple9+/M5.
    if (dev.info.supportsNax() and M >= 16 and N >= 32 and K >= 32) {
        if (getNaxOpPso(dev, cache, "qs_bf16_gemm_nt_nax")) |nax_pso| {
            enc.setPipeline(nax_pso);
            try enc.setTensorReadOnly(x, 0);
            try enc.setTensorReadOnly(w_nk, 1);
            try enc.setTensor(y, 2);
            try enc.setValue(QsGemmParams, &params, 3);
            try enc.dispatchThreadgroups(.{ ceilDiv(M, 64), ceilDiv(N, 64), 1 }, .{ 128, 1, 1 });
            return;
        } else |_| {}
    }

    const pso = try getOpPso(dev, cache, "qs_bf16_gemm_nt");
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w_nk, 1);
    try enc.setTensor(y, 2);
    try enc.setValue(QsGemmParams, &params, 3);
    try enc.dispatchThreadgroups(.{ M, ceilDiv(N, 8), 1 }, .{ 64, 1, 1 });
}

/// Deterministic BF16 matmul `Y[M, N] = X[M, K] @ W[K, N]`.
pub fn bf16GemmNn(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_kn: Tensor,
    y: Tensor,
) Error!void {
    if (x.dtype != .bfloat16 or w_kn.dtype != .bfloat16 or y.dtype != .bfloat16) return Error.InvalidDType;
    if (x.ndim < 2 or w_kn.ndim != 2) return Error.InvalidShape;
    const K: u32 = @intCast(w_kn.shape[0]);
    const N: u32 = @intCast(w_kn.shape[1]);
    if (K == 0) return Error.InvalidShape;
    if (x.shape[x.ndim - 1] != @as(i32, @intCast(K))) return Error.InvalidShape;
    if (N == 0) return;
    const M: u32 = @intCast(x.elemCount() / K);
    if (M == 0) return;
    const expected_y = std.math.mul(usize, @as(usize, M), @as(usize, N)) catch return Error.InvalidShape;
    if (y.elemCount() < expected_y) return Error.InvalidShape;

    const params: QsGemmParams = .{ .M = M, .N = N, .K = K };
    if (N == 1) {
        const pso_n1 = try getOpPso(dev, cache, "qs_bf16_gemv_n1");
        enc.setPipeline(pso_n1);
        try enc.setTensorReadOnly(x, 0);
        try enc.setTensorReadOnly(w_kn, 1);
        try enc.setTensor(y, 2);
        try enc.setValue(QsGemmParams, &params, 3);
        try enc.dispatchThreadgroups(.{ M, 1, 1 }, .{ 256, 1, 1 });
        return;
    }
    const pso = try getOpPso(dev, cache, "qs_bf16_gemm_nn");
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w_kn, 1);
    try enc.setTensor(y, 2);
    try enc.setValue(QsGemmParams, &params, 3);
    try enc.dispatchThreadgroups(.{ M, ceilDiv(N, 8), 1 }, .{ 64, 1, 1 });
}

/// Deterministic Row-Invariant Affine Q4-G64 GEMM (`group_size=64, bits=4, transpose=true`).
pub fn q4G64Gemm(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
) Error!void {
    if (x.dtype != .bfloat16 or y.dtype != .bfloat16 or w_q.dtype != .uint32 or
        scales.dtype != .bfloat16 or biases.dtype != .bfloat16) return Error.InvalidDType;
    if (x.ndim < 2 or w_q.ndim != 2) return Error.InvalidShape;
    const N: u32 = @intCast(w_q.shape[0]);
    const K: u32 = @as(u32, @intCast(w_q.shape[1])) * 8;
    if (K == 0 or (K % 64) != 0) return Error.InvalidShape;
    if (x.shape[x.ndim - 1] != @as(i32, @intCast(K))) return Error.InvalidShape;
    if (N == 0) return;
    const M: u32 = @intCast(x.elemCount() / K);
    if (M == 0) return;
    const ng64: usize = @as(usize, K) / 64;
    const expected_sb = std.math.mul(usize, @as(usize, N), ng64) catch return Error.InvalidShape;
    const expected_y = std.math.mul(usize, @as(usize, M), @as(usize, N)) catch return Error.InvalidShape;
    if (scales.elemCount() < expected_sb or biases.elemCount() < expected_sb or y.elemCount() < expected_y) {
        return Error.InvalidShape;
    }

    const params: QsGemmParams = .{ .M = M, .N = N, .K = K };
    // Auto-dispatch Metal 4.0 NAX tiled Q4-G64 GEMM (BM=64, BN=64, BK=64) for M >= 16 on M5/Apple9+
    // for 16x..64x weight reuse and hardware NAX matmul2d throughput (preserves M=1..15 0-ULP row invariance).
    if (dev.info.supportsNax() and M >= 16 and N >= 32 and K >= 64) {
        if (getNaxOpPso(dev, cache, "qs_q4_g64_gemm_nax_bf16")) |nax_pso| {
            enc.setPipeline(nax_pso);
            try enc.setTensorReadOnly(x, 0);
            try enc.setTensorReadOnly(w_q, 1);
            try enc.setTensorReadOnly(scales, 2);
            try enc.setTensorReadOnly(biases, 3);
            try enc.setTensor(y, 4);
            try enc.setValue(QsGemmParams, &params, 5);
            try enc.dispatchThreadgroups(.{ ceilDiv(M, 64), ceilDiv(N, 64), 1 }, .{ 128, 1, 1 });
            return;
        } else |_| {}
    }
    const pso = try getOpPso(dev, cache, "qs_q4_g64_gemm_bf16");
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w_q, 1);
    try enc.setTensorReadOnly(scales, 2);
    try enc.setTensorReadOnly(biases, 3);
    try enc.setTensor(y, 4);
    try enc.setValue(QsGemmParams, &params, 5);
    try enc.dispatchThreadgroups(.{ M, ceilDiv(N, 8), 1 }, .{ 64, 1, 1 });
}

/// Strided 3D slice copy `[B, Q, H]` -> `[B * E_d, H]` extracting `q_start .. q_start + E_d`.
pub fn stridedSliceCopyBf16(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    B: u32,
    Q: u32,
    q_start: u32,
    E_d: u32,
    H: u32,
) Error!void {
    if (src.dtype != .bfloat16 or dst.dtype != .bfloat16) return Error.InvalidDType;
    if (q_start > Q or E_d > Q - q_start) return Error.InvalidShape;
    if (B == 0 or E_d == 0 or H == 0) return;
    const out_rows = std.math.mul(u32, B, E_d) catch return Error.InvalidShape;
    const need_src = std.math.mul(usize, @as(usize, B), std.math.mul(usize, @as(usize, Q), @as(usize, H)) catch return Error.InvalidShape) catch return Error.InvalidShape;
    const need_dst = std.math.mul(usize, @as(usize, out_rows), @as(usize, H)) catch return Error.InvalidShape;
    if (src.elemCount() < need_src or dst.elemCount() < need_dst) return Error.InvalidShape;
    const params: QsSliceCopyParams = .{ .B = B, .Q = Q, .q_start = q_start, .E_d = E_d, .H = H };
    const pso = try getOpPso(dev, cache, "qs_strided_slice_copy_bf16");
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(src, 0);
    try enc.setTensor(dst, 1);
    try enc.setValue(QsSliceCopyParams, &params, 2);
    const h_vecs = ceilDiv(H, 8);
    try enc.dispatchThreads(.{ h_vecs, out_rows, 1 }, .{ @min(h_vecs, 256), 1, 1 });
}

/// Generic 2-input concatenation along any axis: `[outer, a_dim, inner]` + `[outer, b_dim, inner]`.
pub fn concatAxis2(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    outer: u32,
    a_dim: u32,
    b_dim: u32,
    inner: u32,
) Error!void {
    if (b.dtype != a.dtype or out.dtype != a.dtype) return Error.InvalidDType;
    if (!a.isRowContiguous() or !b.isRowContiguous() or !out.isRowContiguous()) return Error.InvalidShape;
    const sum_dim = std.math.add(u32, a_dim, b_dim) catch return Error.InvalidShape;
    const total = std.math.mul(u32, outer, std.math.mul(u32, sum_dim, inner) catch return Error.InvalidShape) catch return Error.InvalidShape;
    if (total == 0) return;
    const need_a = std.math.mul(usize, @as(usize, outer), std.math.mul(usize, @as(usize, a_dim), @as(usize, inner)) catch return Error.InvalidShape) catch return Error.InvalidShape;
    const need_b = std.math.mul(usize, @as(usize, outer), std.math.mul(usize, @as(usize, b_dim), @as(usize, inner)) catch return Error.InvalidShape) catch return Error.InvalidShape;
    if (a.elemCount() < need_a or b.elemCount() < need_b or out.elemCount() < total) return Error.InvalidShape;
    const params: QsConcatParams = .{ .outer = outer, .a_dim = a_dim, .b_dim = b_dim, .inner = inner };
    const fn_name: [:0]const u8 = switch (a.dtype) {
        .bfloat16, .float16, .uint16, .int16 => "qs_concat2_u16",
        .float32, .int32, .uint32 => "qs_concat2_u32",
        else => return Error.InvalidDType,
    };
    const pso = try getOpPso(dev, cache, fn_name);
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(a, 0);
    try enc.setTensorReadOnly(b, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsConcatParams, &params, 3);
    try enc.dispatchThreads(.{ total, 1, 1 }, .{ @min(total, 256), 1, 1 });
}

pub const ElemOp = enum(u32) {
    add = 0,
    mul = 1,
    silu_mul = 2,
    sub = 3,
    div = 4,
};

const QsBcastElemParams = extern struct {
    total: u32,
    ndim: u32,
    op: u32,
    _pad: u32 = 0,
    shape: [8]i32,
    a_strides: [8]i64,
    b_strides: [8]i64,
};

pub fn elemwiseBf16(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    op: enum(u32) { add = 0, mul = 1, silu_mul = 2 },
) Error!void {
    if (a.dtype != .bfloat16 or b.dtype != .bfloat16 or out.dtype != .bfloat16) return Error.InvalidDType;
    if (!a.isRowContiguous() or !b.isRowContiguous() or !out.isRowContiguous()) return Error.InvalidShape;
    const count: u32 = std.math.cast(u32, a.elemCount()) orelse return Error.InvalidShape;
    if (b.elemCount() != count or out.elemCount() != count) return Error.InvalidShape;
    if (count == 0) return;
    const params: QsElemParams = .{ .count = count, .op = @intFromEnum(op), .val_f = 0, .val_u = 0 };
    const pso = try getOpPso(dev, cache, "qs_elemwise_bf16");
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(a, 0);
    try enc.setTensorReadOnly(b, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsElemParams, &params, 3);
    try enc.dispatchThreads(.{ count, 1, 1 }, .{ @min(count, 256), 1, 1 });
}

/// Broadcast-aware elementwise binary op (`bf16` or `f32`, supports add/mul/silu_mul/sub/div).
pub fn elemwiseBroadcast(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    op: ElemOp,
) Error!void {
    if (a.dtype != b.dtype or out.dtype != a.dtype) return Error.InvalidDType;
    if (out.ndim == 0 or out.ndim > 8) return Error.InvalidShape;
    if (a.ndim > out.ndim or b.ndim > out.ndim or !out.isRowContiguous()) return Error.InvalidShape;
    const total: u32 = std.math.cast(u32, out.elemCount()) orelse return Error.InvalidShape;
    if (total == 0) return;

    // Fast path when contiguous, identical shape, bf16, and op in {add, mul, silu_mul}
    if (a.dtype == .bfloat16 and a.isRowContiguous() and b.isRowContiguous() and
        a.ndim == out.ndim and b.ndim == out.ndim and
        std.mem.eql(i32, a.shape[0..a.ndim], out.shape[0..out.ndim]) and
        std.mem.eql(i32, b.shape[0..b.ndim], out.shape[0..out.ndim]) and
        (op == .add or op == .mul or op == .silu_mul))
    {
        return elemwiseBf16(dev, cache, enc, a, b, out, switch (op) {
            .add => .add,
            .mul => .mul,
            .silu_mul => .silu_mul,
            else => unreachable,
        });
    }

    var a_st: [8]i64 = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var b_st: [8]i64 = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
    const out_nd: usize = out.ndim;
    for (0..out_nd) |i| {
        const od = out.shape[i];
        if (i + a.ndim >= out_nd) {
            const ai = i + a.ndim - out_nd;
            const ad = a.shape[ai];
            if (ad == od) {
                a_st[i] = a.strides[ai];
            } else if (ad == 1) {
                a_st[i] = 0;
            } else {
                return Error.InvalidShape;
            }
        }
        if (i + b.ndim >= out_nd) {
            const bi = i + b.ndim - out_nd;
            const bd = b.shape[bi];
            if (bd == od) {
                b_st[i] = b.strides[bi];
            } else if (bd == 1) {
                b_st[i] = 0;
            } else {
                return Error.InvalidShape;
            }
        }
    }
    const fn_name: [:0]const u8 = switch (a.dtype) {
        .bfloat16 => "qs_elemwise_bcast_bf16",
        .float32 => "qs_elemwise_bcast_f32",
        else => return Error.InvalidDType,
    };
    const params: QsBcastElemParams = .{
        .total = total,
        .ndim = out.ndim,
        .op = @intFromEnum(op),
        .shape = out.shape,
        .a_strides = a_st,
        .b_strides = b_st,
    };
    const pso = try getOpPso(dev, cache, fn_name);
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(a, 0);
    try enc.setTensorReadOnly(b, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsBcastElemParams, &params, 3);
    try enc.dispatchThreads(.{ total, 1, 1 }, .{ @min(total, 256), 1, 1 });
}

pub fn fillBf16(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    out: Tensor,
    value: f32,
) Error!void {
    if (out.dtype != .bfloat16) return Error.InvalidDType;
    if (!out.isRowContiguous()) return Error.InvalidShape;
    const count: u32 = std.math.cast(u32, out.elemCount()) orelse return Error.InvalidShape;
    if (count == 0) return;
    const params: QsElemParams = .{ .count = count, .op = 0, .val_f = value, .val_u = 0 };
    const pso = try getOpPso(dev, cache, "qs_fill_bf16");
    enc.setPipeline(pso);
    try enc.setTensor(out, 0);
    try enc.setValue(QsElemParams, &params, 1);
    try enc.dispatchThreads(.{ count, 1, 1 }, .{ @min(count, 256), 1, 1 });
}

pub fn fillU32(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    out: Tensor,
    value: u32,
) Error!void {
    if (out.dtype != .uint32 and out.dtype != .int32) return Error.InvalidDType;
    if (!out.isRowContiguous()) return Error.InvalidShape;
    const count: u32 = std.math.cast(u32, out.elemCount()) orelse return Error.InvalidShape;
    if (count == 0) return;
    const params: QsElemParams = .{ .count = count, .op = 0, .val_f = 0, .val_u = value };
    const pso = try getOpPso(dev, cache, "qs_fill_u32");
    enc.setPipeline(pso);
    try enc.setTensor(out, 0);
    try enc.setValue(QsElemParams, &params, 1);
    try enc.dispatchThreads(.{ count, 1, 1 }, .{ @min(count, 256), 1, 1 });
}

pub fn fillF32(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    out: Tensor,
    value: f32,
) Error!void {
    if (out.dtype != .float32) return Error.InvalidDType;
    if (!out.isRowContiguous()) return Error.InvalidShape;
    const count: u32 = std.math.cast(u32, out.elemCount()) orelse return Error.InvalidShape;
    if (count == 0) return;
    const params: QsElemParams = .{ .count = count, .op = 0, .val_f = value, .val_u = 0 };
    const pso = try getOpPso(dev, cache, "qs_fill_f32");
    enc.setPipeline(pso);
    try enc.setTensor(out, 0);
    try enc.setValue(QsElemParams, &params, 1);
    try enc.dispatchThreads(.{ count, 1, 1 }, .{ @min(count, 256), 1, 1 });
}

pub fn fillAny(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    out: Tensor,
    value: f32,
) Error!void {
    return switch (out.dtype) {
        .bfloat16 => fillBf16(dev, cache, enc, out, value),
        .float32 => fillF32(dev, cache, enc, out, value),
        .int32 => blk_i: {
            if (!std.math.isFinite(value) or value < -2147483648.0 or value > 2147483520.0) return Error.InvalidShape;
            break :blk_i fillU32(dev, cache, enc, out, @bitCast(@as(i32, @intFromFloat(value))));
        },
        .uint32 => blk_u: {
            if (!std.math.isFinite(value) or value < 0.0 or value > 4294967040.0) return Error.InvalidShape;
            break :blk_u fillU32(dev, cache, enc, out, @intFromFloat(value));
        },
        else => Error.InvalidDType,
    };
}

pub fn cast(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
) Error!void {
    if (!src.isRowContiguous() or !dst.isRowContiguous()) return Error.InvalidShape;
    const count: u32 = std.math.cast(u32, src.elemCount()) orelse return Error.InvalidShape;
    if (dst.elemCount() != count) return Error.InvalidShape;
    if (count == 0) return;
    const fn_name: [:0]const u8 = if (src.dtype == .bfloat16 and dst.dtype == .float32)
        "qs_cast_bf16_to_f32"
    else if (src.dtype == .float32 and dst.dtype == .bfloat16)
        "qs_cast_f32_to_bf16"
    else if ((src.dtype == .int32 or src.dtype == .uint32) and (dst.dtype == .int32 or dst.dtype == .uint32))
        "qs_cast_u32_to_u32"
    else if (src.dtype == .int32 and dst.dtype == .float32)
        "qs_cast_i32_to_f32"
    else if (src.dtype == .float32 and dst.dtype == .int32)
        "qs_cast_f32_to_i32"
    else if (src.dtype == .int32 and dst.dtype == .bfloat16)
        "qs_cast_i32_to_bf16"
    else if (src.dtype == .bfloat16 and dst.dtype == .int32)
        "qs_cast_bf16_to_i32"
    else
        return Error.InvalidDType;
    const params: QsElemParams = .{ .count = count, .op = 0, .val_f = 0, .val_u = 0 };
    const pso = try getOpPso(dev, cache, fn_name);
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(src, 0);
    try enc.setTensor(dst, 1);
    try enc.setValue(QsElemParams, &params, 2);
    try enc.dispatchThreads(.{ count, 1, 1 }, .{ @min(count, 256), 1, 1 });
}

pub fn sigmoid(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
) Error!void {
    if (src.dtype != dst.dtype) return Error.InvalidDType;
    if (!src.isRowContiguous() or !dst.isRowContiguous()) return Error.InvalidShape;
    const count: u32 = std.math.cast(u32, src.elemCount()) orelse return Error.InvalidShape;
    if (dst.elemCount() != count) return Error.InvalidShape;
    if (count == 0) return;
    const fn_name: [:0]const u8 = switch (src.dtype) {
        .bfloat16 => "qs_sigmoid_bf16",
        .float32 => "qs_sigmoid_f32",
        else => return Error.InvalidDType,
    };
    const params: QsElemParams = .{ .count = count, .op = 0, .val_f = 0, .val_u = 0 };
    const pso = try getOpPso(dev, cache, fn_name);
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(src, 0);
    try enc.setTensor(dst, 1);
    try enc.setValue(QsElemParams, &params, 2);
    try enc.dispatchThreads(.{ count, 1, 1 }, .{ @min(count, 256), 1, 1 });
}

pub fn tileBf16(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
    outer: u32,
    inner: u32,
    reps: u32,
) Error!void {
    if (src.dtype != .bfloat16 or dst.dtype != .bfloat16) return Error.InvalidDType;
    if (!src.isRowContiguous() or !dst.isRowContiguous()) return Error.InvalidShape;
    const total = std.math.mul(u32, outer, std.math.mul(u32, reps, inner) catch return Error.InvalidShape) catch return Error.InvalidShape;
    if (total == 0) return;
    const need_src = std.math.mul(usize, @as(usize, outer), @as(usize, inner)) catch return Error.InvalidShape;
    if (src.elemCount() < need_src or dst.elemCount() < total) return Error.InvalidShape;
    const params: QsTileParams = .{ .outer = outer, .inner = inner, .reps = reps };
    const pso = try getOpPso(dev, cache, "qs_tile_bf16");
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(src, 0);
    try enc.setTensor(dst, 1);
    try enc.setValue(QsTileParams, &params, 2);
    try enc.dispatchThreads(.{ total, 1, 1 }, .{ @min(total, 256), 1, 1 });
}

pub fn copyStrided(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    dst: Tensor,
) Error!void {
    if (src.dtype != dst.dtype) return Error.InvalidDType;
    if (src.ndim == 0 or src.ndim > 8 or !dst.isRowContiguous()) return Error.InvalidShape;
    const total: u32 = std.math.cast(u32, src.elemCount()) orelse return Error.InvalidShape;
    if (dst.elemCount() != total) return Error.InvalidShape;
    if (total == 0) return;
    const fn_name: [:0]const u8 = switch (src.dtype) {
        .bfloat16, .float16, .uint16, .int16 => "qs_copy_strided_u16",
        .float32, .int32, .uint32 => "qs_copy_strided_u32",
        .int8, .uint8, .bool_ => "qs_copy_strided_u8",
        else => return Error.InvalidDType,
    };
    const params: QsStridedCopyParams = .{
        .total = total,
        .ndim = src.ndim,
        .shape = src.shape,
        .strides = src.strides,
    };
    const pso = try getOpPso(dev, cache, fn_name);
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(src, 0);
    try enc.setTensor(dst, 1);
    try enc.setValue(QsStridedCopyParams, &params, 2);
    try enc.dispatchThreads(.{ total, 1, 1 }, .{ @min(total, 256), 1, 1 });
}

/// Deterministic dense GQA SDPA (`Q [B, HQ, SQ, D]`, `K/V [B, HKV, SK, D]`, `D <= 256`).
pub fn denseSdpaBf16(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    scale: f32,
    is_causal: bool,
    causal_offset: u32,
) Error!void {
    if (q.dtype != .bfloat16 or k.dtype != .bfloat16 or v.dtype != .bfloat16 or out.dtype != .bfloat16) {
        return Error.InvalidDType;
    }
    if (q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or out.ndim != 4) return Error.InvalidShape;
    const B: u32 = @intCast(q.shape[0]);
    const HQ: u32 = @intCast(q.shape[1]);
    const SQ: u32 = @intCast(q.shape[2]);
    const D: u32 = @intCast(q.shape[3]);
    const HKV: u32 = @intCast(k.shape[1]);
    const SK: u32 = @intCast(k.shape[2]);
    if (D == 0 or D > 256 or HKV == 0 or (HQ % HKV) != 0) return Error.InvalidShape;
    if (k.shape[0] != q.shape[0] or k.shape[3] != q.shape[3]) return Error.InvalidShape;
    if (v.shape[0] != k.shape[0] or v.shape[1] != k.shape[1] or v.shape[2] != k.shape[2] or v.shape[3] != k.shape[3]) {
        return Error.InvalidShape;
    }
    if (out.shape[0] != q.shape[0] or out.shape[1] != q.shape[1] or out.shape[2] != q.shape[2] or out.shape[3] != q.shape[3]) {
        return Error.InvalidShape;
    }
    if (B == 0 or HQ == 0 or SQ == 0 or SK == 0) return;

    if (k.strides[3] != 1 or v.strides[3] != 1) return Error.InvalidShape;
    if (k.strides[0] < 0 or k.strides[1] < 0 or k.strides[2] < 0) return Error.InvalidShape;
    if (v.strides[0] < 0 or v.strides[1] < 0 or v.strides[2] < 0) return Error.InvalidShape;
    if (D == 256 and ((k.strides[2] & 3) != 0 or (v.strides[2] & 3) != 0 or (k.strides[1] & 3) != 0 or (v.strides[1] & 3) != 0)) {
        return Error.InvalidShape;
    }

    const params: QsSdpaParams = .{
        .B = B,
        .HQ = HQ,
        .HKV = HKV,
        .SQ = SQ,
        .SK = SK,
        .D = D,
        .causal_offset = causal_offset,
        .is_causal = if (is_causal) 1 else 0,
        .scale = scale,
        .n_splits = 1,
        .k_sb = @intCast(k.strides[0]),
        .k_sh = @intCast(k.strides[1]),
        .k_ss = @intCast(k.strides[2]),
        .v_sb = @intCast(v.strides[0]),
        .v_sh = @intCast(v.strides[1]),
        .v_ss = @intCast(v.strides[2]),
    };
    const pso = try getOpPso(dev, cache, "qs_dense_sdpa_bf16");
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(q, 0);
    try enc.setTensorReadOnly(k, 1);
    try enc.setTensorReadOnly(v, 2);
    try enc.setTensor(out, 3);
    try enc.setValue(QsSdpaParams, &params, 4);
    try enc.dispatchThreadgroups(.{ SQ, HQ, B }, .{ 32, 1, 1 });
}

/// 2-stage deterministic Split-K GQA Flash SDPA (`qs_dense_sdpa_splitk_bf16` + `qs_dense_sdpa_merge_bf16`).
/// Parallelizes across `n_splits` chunks of `SK` to saturate all 80 M5 Ultra GPU cores even at B=1, SQ=1!
/// Supports strided K/V directly (as long as `stride[3] == 1`) with zero contiguous copy.
pub fn denseSdpaSplitKBf16(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    partial_m: Tensor,
    partial_l: Tensor,
    partial_o: Tensor,
    out: Tensor,
    scale: f32,
    is_causal: bool,
    causal_offset: u32,
    n_splits: u32,
) Error!void {
    if (n_splits <= 1) {
        return denseSdpaBf16(dev, cache, enc, q, k, v, out, scale, is_causal, causal_offset);
    }
    if (q.dtype != .bfloat16 or k.dtype != .bfloat16 or v.dtype != .bfloat16 or out.dtype != .bfloat16) {
        return Error.InvalidDType;
    }
    if (q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or out.ndim != 4) return Error.InvalidShape;
    const B: u32 = @intCast(q.shape[0]);
    const HQ: u32 = @intCast(q.shape[1]);
    const SQ: u32 = @intCast(q.shape[2]);
    const D: u32 = @intCast(q.shape[3]);
    const HKV: u32 = @intCast(k.shape[1]);
    const SK: u32 = @intCast(k.shape[2]);
    if (D == 0 or D > 256 or HKV == 0 or (HQ % HKV) != 0) return Error.InvalidShape;
    if (k.strides[3] != 1 or v.strides[3] != 1) return Error.InvalidShape;
    if (k.strides[0] < 0 or k.strides[1] < 0 or k.strides[2] < 0) return Error.InvalidShape;
    if (v.strides[0] < 0 or v.strides[1] < 0 or v.strides[2] < 0) return Error.InvalidShape;
    if (B == 0 or HQ == 0 or SQ == 0 or SK == 0) return;

    const params: QsSdpaParams = .{
        .B = B,
        .HQ = HQ,
        .HKV = HKV,
        .SQ = SQ,
        .SK = SK,
        .D = D,
        .causal_offset = causal_offset,
        .is_causal = if (is_causal) 1 else 0,
        .scale = scale,
        .n_splits = n_splits,
        .k_sb = @intCast(k.strides[0]),
        .k_sh = @intCast(k.strides[1]),
        .k_ss = @intCast(k.strides[2]),
        .v_sb = @intCast(v.strides[0]),
        .v_sh = @intCast(v.strides[1]),
        .v_ss = @intCast(v.strides[2]),
    };

    const pso1 = try getOpPso(dev, cache, "qs_dense_sdpa_splitk_bf16");
    enc.setPipeline(pso1);
    try enc.setTensorReadOnly(q, 0);
    try enc.setTensorReadOnly(k, 1);
    try enc.setTensorReadOnly(v, 2);
    try enc.setTensor(partial_m, 3);
    try enc.setTensor(partial_l, 4);
    try enc.setTensor(partial_o, 5);
    try enc.setValue(QsSdpaParams, &params, 6);
    try enc.dispatchThreadgroups(.{ n_splits, SQ, B * HQ }, .{ 32, 1, 1 });
    if (enc.recorder == null) enc.memoryBarrierBuffers();

    const pso2 = try getOpPso(dev, cache, "qs_dense_sdpa_merge_bf16");
    enc.setPipeline(pso2);
    try enc.setTensorReadOnly(partial_m, 0);
    try enc.setTensorReadOnly(partial_l, 1);
    try enc.setTensorReadOnly(partial_o, 2);
    try enc.setTensor(out, 3);
    try enc.setValue(QsSdpaParams, &params, 4);
    try enc.dispatchThreadgroups(.{ SQ, HQ, B }, .{ 32, 1, 1 });
}
