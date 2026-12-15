//! High-level Zig wrappers over `src/metal/qs_ops.metal` foundation kernels.
//! Replaces all remaining stock MLX compute ops cleanly and deterministically.

const std = @import("std");
const types = @import("types.zig");
const device = @import("device.zig");
const encoder = @import("encoder.zig");
const Error = types.Error;
const DType = types.DType;
const Tensor = types.Tensor;
const Device = device.Device;
const Pipeline = device.Pipeline;
const PipelineCache = device.PipelineCache;
const Encoder = encoder.Encoder;

pub const OPS_MSL = @embedFile("metal/qs_ops.metal");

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
    _pad: u32 = 0,
};

fn getOpPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8) Error!Pipeline {
    return cache.getOrCompile(dev, OPS_MSL, fn_name_z, .fast);
}

inline fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

/// Embedding gather (`table [V, H]`, `ids [M] i32` -> `out [M, tile_copies * H]`).
/// Set `tile_copies = 1` for plain `take_axis`, or `tile_copies = 4` for Qwen4 Seg-0 `take + tile`.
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
    const V: u32 = @intCast(table.shape[0]);
    const H: u32 = @intCast(table.shape[1]);
    const M: u32 = @intCast(ids.elemCount());
    if (M == 0 or H == 0) return;

    const params: QsEmbedParams = .{ .M = M, .H = H, .V = V, .tile_copies = tile_copies };
    switch (table.dtype) {
        .bfloat16 => {
            const pso = try getOpPso(dev, cache, "qs_embed_take_bf16");
            enc.setPipeline(pso);
            try enc.setTensor(table, 0);
            try enc.setTensor(ids, 1);
            try enc.setTensor(out, 2);
            try enc.setValue(QsEmbedParams, &params, 3);
            const h_vecs = ceilDiv(H, 8);
            try enc.dispatchThreads(.{ h_vecs, M, 1 }, .{ @min(h_vecs, 256), 1, 1 });
        },
        .float32 => {
            const pso = try getOpPso(dev, cache, "qs_embed_take_f32");
            enc.setPipeline(pso);
            try enc.setTensor(table, 0);
            try enc.setTensor(ids, 1);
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
    const H: u32 = @intCast(x.shape[x.ndim - 1]);
    if (H == 0) return Error.InvalidShape;
    const M: u32 = @intCast(x.elemCount() / H);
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
    try enc.setTensor(x, 0);
    try enc.setTensor(weight orelse x, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsRmsNormParams, &params, 3);
    try enc.dispatchThreadgroups(.{ M, 1, 1 }, .{ 256, 1, 1 });
}

/// Deterministic BF16 matmul `Y[M, N] = X[M, K] @ W[N, K]^T` (`transpose_b = true`).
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
    const K: u32 = @intCast(w_nk.shape[1]);
    const N: u32 = @intCast(w_nk.shape[0]);
    const M: u32 = @intCast(x.elemCount() / K);
    if (M == 0 or N == 0 or K == 0) return;

    const params: QsGemmParams = .{ .M = M, .N = N, .K = K };
    const pso = try getOpPso(dev, cache, "qs_bf16_gemm_nt");
    enc.setPipeline(pso);
    try enc.setTensor(x, 0);
    try enc.setTensor(w_nk, 1);
    try enc.setTensor(y, 2);
    try enc.setValue(QsGemmParams, &params, 3);
    try enc.dispatchThreadgroups(.{ M, ceilDiv(N, 8), 1 }, .{ 64, 1, 1 });
}

/// Deterministic BF16 matmul `Y[M, N] = X[M, K] @ W[K, N]` (`transpose_b = false`).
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
    const M: u32 = @intCast(x.elemCount() / K);
    if (M == 0 or N == 0 or K == 0) return;

    const params: QsGemmParams = .{ .M = M, .N = N, .K = K };
    const pso = try getOpPso(dev, cache, "qs_bf16_gemm_nn");
    enc.setPipeline(pso);
    try enc.setTensor(x, 0);
    try enc.setTensor(w_kn, 1);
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
    if (x.dtype != .bfloat16 or y.dtype != .bfloat16 or w_q.dtype != .uint32) return Error.InvalidDType;
    if (w_q.ndim != 2) return Error.InvalidShape;
    const N: u32 = @intCast(w_q.shape[0]);
    const K: u32 = @as(u32, @intCast(w_q.shape[1])) * 8;
    if (K == 0 or (K % 64) != 0) return Error.InvalidShape;
    const M: u32 = @intCast(x.elemCount() / K);
    if (M == 0 or N == 0) return;

    const params: QsGemmParams = .{ .M = M, .N = N, .K = K };
    const pso = try getOpPso(dev, cache, "qs_q4_g64_gemm_bf16");
    enc.setPipeline(pso);
    try enc.setTensor(x, 0);
    try enc.setTensor(w_q, 1);
    try enc.setTensor(scales, 2);
    try enc.setTensor(biases, 3);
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
    if (B == 0 or E_d == 0 or H == 0) return;
    const params: QsSliceCopyParams = .{ .B = B, .Q = Q, .q_start = q_start, .E_d = E_d, .H = H };
    const pso = try getOpPso(dev, cache, "qs_strided_slice_copy_bf16");
    enc.setPipeline(pso);
    try enc.setTensor(src, 0);
    try enc.setTensor(dst, 1);
    try enc.setValue(QsSliceCopyParams, &params, 2);
    const h_vecs = ceilDiv(H, 8);
    try enc.dispatchThreads(.{ h_vecs, B * E_d, 1 }, .{ @min(h_vecs, 256), 1, 1 });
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
    const total = outer * (a_dim + b_dim) * inner;
    if (total == 0) return;
    const params: QsConcatParams = .{ .outer = outer, .a_dim = a_dim, .b_dim = b_dim, .inner = inner };
    const fn_name: [:0]const u8 = switch (a.dtype) {
        .bfloat16 => "qs_concat2_bf16",
        .float32 => "qs_concat2_f32",
        else => return Error.InvalidDType,
    };
    const pso = try getOpPso(dev, cache, fn_name);
    enc.setPipeline(pso);
    try enc.setTensor(a, 0);
    try enc.setTensor(b, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsConcatParams, &params, 3);
    try enc.dispatchThreads(.{ total, 1, 1 }, .{ @min(total, 256), 1, 1 });
}

pub fn elemwiseBf16(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    op: enum(u32) { add = 0, mul = 1, silu_mul = 2 },
) Error!void {
    const count: u32 = @intCast(a.elemCount());
    if (count == 0) return;
    const params: QsElemParams = .{ .count = count, .op = @intFromEnum(op), .val_f = 0, .val_u = 0 };
    const pso = try getOpPso(dev, cache, "qs_elemwise_bf16");
    enc.setPipeline(pso);
    try enc.setTensor(a, 0);
    try enc.setTensor(b, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsElemParams, &params, 3);
    try enc.dispatchThreads(.{ count, 1, 1 }, .{ @min(count, 256), 1, 1 });
}

pub fn fillBf16(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    out: Tensor,
    value: f32,
) Error!void {
    const count: u32 = @intCast(out.elemCount());
    if (count == 0) return;
    const params: QsElemParams = .{ .count = count, .op = 0, .val_f = value, .val_u = 0 };
    const pso = try getOpPso(dev, cache, "qs_fill_bf16");
    enc.setPipeline(pso);
    try enc.setTensor(out, 0);
    try enc.setValue(QsElemParams, &params, 1);
    try enc.dispatchThreads(.{ count, 1, 1 }, .{ @min(count, 256), 1, 1 });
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
    if (q.ndim != 4 or k.ndim != 4 or v.ndim != 4) return Error.InvalidShape;
    const B: u32 = @intCast(q.shape[0]);
    const HQ: u32 = @intCast(q.shape[1]);
    const SQ: u32 = @intCast(q.shape[2]);
    const D: u32 = @intCast(q.shape[3]);
    const HKV: u32 = @intCast(k.shape[1]);
    const SK: u32 = @intCast(k.shape[2]);
    if (D == 0 or D > 256 or HKV == 0 or (HQ % HKV) != 0) return Error.InvalidShape;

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
    };
    const pso = try getOpPso(dev, cache, "qs_dense_sdpa_bf16");
    enc.setPipeline(pso);
    try enc.setTensor(q, 0);
    try enc.setTensor(k, 1);
    try enc.setTensor(v, 2);
    try enc.setTensor(out, 3);
    try enc.setValue(QsSdpaParams, &params, 4);
    try enc.dispatchThreadgroups(.{ SQ, HQ, B }, .{ 32, 1, 1 });
}
