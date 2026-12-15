//! Block-wise Optimal Brain Quantization (GPTQ) for ALL `quick-quant` weight formats.
//!
//! Implements exact Cholesky-inverse GPTQ (Frantar et al., 2022) with:
//! - Optional `act_order` column reordering by descending `diag(H)` (with exact un-permutation
//!   back to original column order before final packing into `cfg.format`).
//! - Upper-triangular Cholesky factor `U` of `H^{-1}` (`U^T * U = H^{-1}`) so each block column
//!   update `W[:, j+1..col_end] -= err * U[j, j+1..col_end]` and lazy block update
//!   `W[:, col_end..] -= Err_blk * U[col_start..col_end, col_end..]` matches exact Schur-complement
//!   Hessian downdating.
//! - Format-aware scalar grids for all 27 `QuantFormat` targets (including FWHT-256 rotation of
//!   both `W` and `H` for HINT Hadamard formats).
//! - Unweighted `ErrorMetrics` plus exact Hessian-weighted output MSE
//!   `Tr((W - W_q) * H * (W - W_q)^T)`.

const std = @import("std");
const qs = @import("quicksilver");
const formats = @import("formats.zig");
const hadamard = @import("hadamard.zig");
const calibrate = @import("calibrate.zig");

const Allocator = std.mem.Allocator;

pub const GptqConfig = struct {
    block_size: usize = 128,
    damp_percent: f64 = 0.01,
    act_order: bool = true,
    format: formats.QuantFormat = .mlx_q4_g64,
};

pub const GptqResult = struct {
    packed_bytes: []u8,
    dequant_f32: []f32,
    metrics: formats.ErrorMetrics,
    /// Exact Hessian-weighted output distortion `Tr((W - W_q) * H * (W - W_q)^T)`.
    weighted_mse: f64,

    pub fn deinit(self: *GptqResult, allocator: Allocator) void {
        allocator.free(self.packed_bytes);
        allocator.free(self.dequant_f32);
    }
};

const E2M1_DECODE_LUT = [16]f32{
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

const GroupGridKind = enum {
    passthrough_f16,
    passthrough_bf16,
    uniform_int,
    fp8_e4m3,
    fp8_e5m2,
    fp6_e3m2,
    e2m1,
    nf4,
};

const GroupParam = struct {
    kind: GroupGridKind,
    scale: f32,
    bias: f32,
    qmin: f32,
    qmax: f32,
};

fn isHintFormat(fmt: formats.QuantFormat) bool {
    return fmt == .hint8_h256 or fmt == .hint4l_g16_h256 or fmt == .hint4m_g32_h256;
}

/// Sub-group granularity sharing one scalar grid inside `fmt.blockSize()`.
fn subGroupSize(fmt: formats.QuantFormat) usize {
    return switch (fmt) {
        .fp16, .bf16 => 1,
        .nvfp4, .hint4l_g16_h256, .gguf_q6_k, .gguf_q3_k, .gguf_q2_k => 16,
        .mxfp8_e4m3, .mxfp6_e3m2, .mxfp4, .hint4m_g32_h256, .mlx_q4_g32, .gguf_q8_0, .gguf_q4_0, .gguf_q5_k, .gguf_q4_k => 32,
        .mlx_q8_g64, .mlx_q6_g64, .mlx_q4_g64, .mlx_q3_g64, .mlx_q2_g64, .nf4_g64 => 64,
        .fp8_e4m3, .fp8_e5m2, .awq_int4_g128 => 128,
        .hint8_h256, .bitnet_i2_s => 256,
    };
}

inline fn roundToF16(v: f32) f32 {
    if (!std.math.isFinite(v)) return 0.0;
    const h: f16 = @floatCast(std.math.clamp(v, -65504.0, 65504.0));
    return @floatCast(h);
}

inline fn roundToBf16(v: f32) f32 {
    if (!std.math.isFinite(v)) return 0.0;
    return qs.bf16ToF32(qs.f32ToBf16(v));
}

inline fn safeInv(scale: f32) f32 {
    if (!(scale > 0.0) or !std.math.isFinite(scale)) return 0.0;
    const inv = 1.0 / scale;
    return if (std.math.isFinite(inv)) inv else 0.0;
}

inline fn safeDivRound(num: f32, denom: f32, lo: f32, hi: f32) f32 {
    if (!std.math.isFinite(num) or !(denom > 0.0) or !std.math.isFinite(denom)) {
        return std.math.clamp(@as(f32, 0.0), lo, hi);
    }
    const q = num / denom;
    if (!std.math.isFinite(q)) {
        return if (q > 0.0) hi else if (q < 0.0) lo else std.math.clamp(@as(f32, 0.0), lo, hi);
    }
    return std.math.clamp(@round(q), lo, hi);
}

inline fn sliceAmax(src: []const f32) f32 {
    var am: f32 = 0.0;
    for (src) |v| {
        if (!std.math.isFinite(v)) continue;
        am = @max(am, @abs(v));
    }
    return am;
}

inline fn sliceMinMax(src: []const f32) struct { lo: f32, hi: f32 } {
    var lo: f32 = 0.0;
    var hi: f32 = 0.0;
    var any = false;
    for (src) |v| {
        if (!std.math.isFinite(v)) continue;
        if (!any) {
            lo = v;
            hi = v;
            any = true;
        } else {
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
    }
    return .{ .lo = lo, .hi = hi };
}

inline fn e8m0Scale(amax: f32, max_code_val: f32) f32 {
    if (!(amax > 0.0) or !std.math.isFinite(amax)) return 1.0;
    const ideal = @ceil(@log2(amax / max_code_val));
    const clamped: i32 = @intFromFloat(std.math.clamp(ideal, -127.0, 127.0));
    return std.math.ldexp(@as(f32, 1.0), clamped);
}

fn affineParam(src: []const f32, max_q: f32) GroupParam {
    const mm = sliceMinMax(src);
    const span_f64: f64 = @as(f64, mm.hi) - @as(f64, mm.lo);
    const raw_scale: f32 = if (span_f64 > 0.0) @floatCast(span_f64 / @as(f64, max_q)) else 0.0;
    const eff_s = roundToBf16(if (std.math.isFinite(raw_scale)) raw_scale else 0.0);
    const eff_b = roundToBf16(mm.lo);
    return .{ .kind = .uniform_int, .scale = eff_s, .bias = eff_b, .qmin = 0.0, .qmax = max_q };
}

/// Computes per-subgroup `GroupParam`s for one contiguous format block of length `fmt.blockSize()`.
fn computeBlockParams(fmt: formats.QuantFormat, blk_src: []const f32, out_params: []GroupParam) void {
    switch (fmt) {
        .fp16 => out_params[0] = .{ .kind = .passthrough_f16, .scale = 1.0, .bias = 0.0, .qmin = 0.0, .qmax = 0.0 },
        .bf16 => out_params[0] = .{ .kind = .passthrough_bf16, .scale = 1.0, .bias = 0.0, .qmin = 0.0, .qmax = 0.0 },
        .fp8_e4m3 => {
            const am = sliceAmax(blk_src);
            const raw_s: f32 = if (am > 0.0) am / 448.0 else 0.0;
            out_params[0] = .{ .kind = .fp8_e4m3, .scale = if (safeInv(raw_s) > 0.0) raw_s else 0.0, .bias = 0.0, .qmin = 0.0, .qmax = 0.0 };
        },
        .fp8_e5m2 => {
            const am = sliceAmax(blk_src);
            const raw_s: f32 = if (am > 0.0) am / 57344.0 else 0.0;
            out_params[0] = .{ .kind = .fp8_e5m2, .scale = if (safeInv(raw_s) > 0.0) raw_s else 0.0, .bias = 0.0, .qmin = 0.0, .qmax = 0.0 };
        },
        .mxfp8_e4m3 => {
            const s = e8m0Scale(sliceAmax(blk_src), 448.0);
            out_params[0] = .{ .kind = .fp8_e4m3, .scale = s, .bias = 0.0, .qmin = 0.0, .qmax = 0.0 };
        },
        .mxfp6_e3m2 => {
            const s = e8m0Scale(sliceAmax(blk_src), 28.0);
            out_params[0] = .{ .kind = .fp6_e3m2, .scale = s, .bias = 0.0, .qmin = 0.0, .qmax = 0.0 };
        },
        .mxfp4 => {
            const s = e8m0Scale(sliceAmax(blk_src), 6.0);
            out_params[0] = .{ .kind = .e2m1, .scale = s, .bias = 0.0, .qmin = 0.0, .qmax = 0.0 };
        },
        .nvfp4 => {
            var g_amax: [16]f32 = @splat(0.0);
            var max_g: f32 = 0.0;
            for (0..16) |g| {
                const am = sliceAmax(blk_src[g * 16 .. (g + 1) * 16]);
                g_amax[g] = am;
                max_g = @max(max_g, am);
            }
            const raw_super: f32 = if (max_g > 0.0) max_g / (6.0 * 448.0) else 0.0;
            const inv_super = safeInv(raw_super);
            const super_s: f32 = if (inv_super > 0.0) raw_super else 0.0;
            for (0..16) |g| {
                const eff_s: f32 = if (super_s > 0.0) blk: {
                    const ideal_ms = (g_amax[g] / 6.0) * inv_super;
                    const ms_bits = formats.encodeFp8E4M3(if (std.math.isFinite(ideal_ms)) ideal_ms else 0.0);
                    break :blk formats.decodeFp8E4M3(ms_bits) * super_s;
                } else 0.0;
                out_params[g] = .{ .kind = .e2m1, .scale = eff_s, .bias = 0.0, .qmin = 0.0, .qmax = 0.0 };
            }
        },
        .hint8_h256 => {
            const am = sliceAmax(blk_src);
            const s: f32 = if (am > 0.0) am / 127.0 else 0.0;
            out_params[0] = .{ .kind = .uniform_int, .scale = s, .bias = 0.0, .qmin = -127.0, .qmax = 127.0 };
        },
        .hint4l_g16_h256 => {
            var g_amax: [16]f32 = @splat(0.0);
            var max_g: f32 = 0.0;
            for (0..16) |g| {
                const am = sliceAmax(blk_src[g * 16 .. (g + 1) * 16]);
                g_amax[g] = am;
                max_g = @max(max_g, am);
            }
            const super_s: f32 = if (max_g > 0.0) max_g / 7.0 else 0.0;
            for (0..16) |g| {
                const ms = safeDivRound((g_amax[g] / 7.0) * 63.0, super_s, 0.0, 63.0);
                const eff_s = super_s * (ms / 63.0);
                out_params[g] = .{ .kind = .uniform_int, .scale = eff_s, .bias = 0.0, .qmin = -7.0, .qmax = 7.0 };
            }
        },
        .hint4m_g32_h256 => {
            var g_amax: [8]f32 = @splat(0.0);
            var max_g: f32 = 0.0;
            for (0..8) |g| {
                const am = sliceAmax(blk_src[g * 32 .. (g + 1) * 32]);
                g_amax[g] = am;
                max_g = @max(max_g, am);
            }
            const super_s: f32 = if (max_g > 0.0) max_g / 7.0 else 0.0;
            for (0..8) |g| {
                const ms = safeDivRound((g_amax[g] / 7.0) * 63.0, super_s, 0.0, 63.0);
                const eff_s = super_s * (ms / 63.0);
                out_params[g] = .{ .kind = .uniform_int, .scale = eff_s, .bias = 0.0, .qmin = -7.0, .qmax = 7.0 };
            }
        },
        .mlx_q8_g64 => out_params[0] = affineParam(blk_src, 255.0),
        .mlx_q6_g64 => out_params[0] = affineParam(blk_src, 63.0),
        .mlx_q4_g64, .mlx_q4_g32 => out_params[0] = affineParam(blk_src, 15.0),
        .mlx_q3_g64 => out_params[0] = affineParam(blk_src, 7.0),
        .mlx_q2_g64 => out_params[0] = affineParam(blk_src, 3.0),
        .gguf_q8_0 => {
            const d = roundToF16(sliceAmax(blk_src) / 127.0);
            out_params[0] = .{ .kind = .uniform_int, .scale = d, .bias = 0.0, .qmin = -127.0, .qmax = 127.0 };
        },
        .gguf_q4_0 => {
            const d = roundToF16(sliceAmax(blk_src) / 7.0);
            out_params[0] = .{ .kind = .uniform_int, .scale = d, .bias = 0.0, .qmin = -8.0, .qmax = 7.0 };
        },
        .gguf_q6_k => {
            var sub_sc: [16]f32 = @splat(0.0);
            var max_sc: f32 = 0.0;
            for (0..16) |g| {
                sub_sc[g] = sliceAmax(blk_src[g * 16 .. (g + 1) * 16]) / 31.0;
                max_sc = @max(max_sc, sub_sc[g]);
            }
            const d = roundToF16(max_sc / 127.0);
            for (0..16) |g| {
                const sc = safeDivRound(sub_sc[g], d, -127.0, 127.0);
                out_params[g] = .{ .kind = .uniform_int, .scale = d * sc, .bias = 0.0, .qmin = -32.0, .qmax = 31.0 };
            }
        },
        .gguf_q5_k, .gguf_q4_k => {
            const max_q: f32 = if (fmt == .gguf_q5_k) 31.0 else 15.0;
            var sub_sc: [8]f32 = @splat(0.0);
            var sub_mn: [8]f32 = @splat(0.0);
            var max_sc: f32 = 0.0;
            var max_mn: f32 = 0.0;
            for (0..8) |g| {
                const mm = sliceMinMax(blk_src[g * 32 .. (g + 1) * 32]);
                const neg_min = @max(-mm.lo, 0.0);
                const span = mm.hi + neg_min;
                sub_sc[g] = if (span > 0.0) span / max_q else 0.0;
                sub_mn[g] = neg_min;
                max_sc = @max(max_sc, sub_sc[g]);
                max_mn = @max(max_mn, sub_mn[g]);
            }
            const d = roundToF16(max_sc / 63.0);
            const dmin = roundToF16(max_mn / 63.0);
            for (0..8) |g| {
                const qsc = safeDivRound(sub_sc[g], d, 0.0, 63.0);
                const qmn = safeDivRound(sub_mn[g], dmin, 0.0, 63.0);
                out_params[g] = .{ .kind = .uniform_int, .scale = d * qsc, .bias = -(dmin * qmn), .qmin = 0.0, .qmax = max_q };
            }
        },
        .gguf_q3_k => {
            var sub_sc: [16]f32 = @splat(0.0);
            var max_sc: f32 = 0.0;
            for (0..16) |g| {
                const mm = sliceMinMax(blk_src[g * 16 .. (g + 1) * 16]);
                const need_neg: f32 = if (mm.lo < 0.0) (-mm.lo) / 4.0 else 0.0;
                const need_pos: f32 = if (mm.hi > 0.0) mm.hi / 3.0 else 0.0;
                sub_sc[g] = @max(need_neg, need_pos);
                max_sc = @max(max_sc, sub_sc[g]);
            }
            const d = roundToF16(max_sc / 31.0);
            for (0..16) |g| {
                const sc = safeDivRound(sub_sc[g], d, -32.0, 31.0);
                out_params[g] = .{ .kind = .uniform_int, .scale = d * sc, .bias = 0.0, .qmin = -4.0, .qmax = 3.0 };
            }
        },
        .gguf_q2_k => {
            var sub_sc: [16]f32 = @splat(0.0);
            var sub_mn: [16]f32 = @splat(0.0);
            var max_sc: f32 = 0.0;
            var max_mn: f32 = 0.0;
            for (0..16) |g| {
                const mm = sliceMinMax(blk_src[g * 16 .. (g + 1) * 16]);
                const neg_min = @max(-mm.lo, 0.0);
                const span = mm.hi + neg_min;
                sub_sc[g] = if (span > 0.0) span / 3.0 else 0.0;
                sub_mn[g] = neg_min;
                max_sc = @max(max_sc, sub_sc[g]);
                max_mn = @max(max_mn, sub_mn[g]);
            }
            const d = roundToF16(max_sc / 15.0);
            const dmin = roundToF16(max_mn / 15.0);
            for (0..16) |g| {
                const qsc = safeDivRound(sub_sc[g], d, 0.0, 15.0);
                const qmn = safeDivRound(sub_mn[g], dmin, 0.0, 15.0);
                out_params[g] = .{ .kind = .uniform_int, .scale = d * qsc, .bias = -(dmin * qmn), .qmin = 0.0, .qmax = 3.0 };
            }
        },
        .awq_int4_g128 => {
            const mm = sliceMinMax(blk_src);
            const adj_lo = @min(mm.lo, 0.0);
            const adj_hi = @max(mm.hi, 0.0);
            const span = adj_hi - adj_lo;
            const eff_s = roundToF16(if (span > 0.0) span / 15.0 else 0.0);
            const zp = safeDivRound(-adj_lo, eff_s, 0.0, 15.0);
            out_params[0] = .{ .kind = .uniform_int, .scale = eff_s, .bias = -(zp * eff_s), .qmin = 0.0, .qmax = 15.0 };
        },
        .nf4_g64 => {
            const eff_am = roundToF16(sliceAmax(blk_src));
            out_params[0] = .{ .kind = .nf4, .scale = eff_am, .bias = 0.0, .qmin = 0.0, .qmax = 15.0 };
        },
        .bitnet_i2_s => {
            var sum_abs: f64 = 0.0;
            for (blk_src) |v| {
                if (std.math.isFinite(v)) sum_abs += @abs(v);
            }
            const gamma: f32 = @floatCast(sum_abs / @as(f64, @floatFromInt(blk_src.len)));
            out_params[0] = .{ .kind = .uniform_int, .scale = gamma, .bias = 0.0, .qmin = -1.0, .qmax = 1.0 };
        },
    }
}

/// Scalar quantize-and-dequantize matching `param`'s exact grid.
fn quantizeScalar(v: f32, param: GroupParam) f32 {
    if (!std.math.isFinite(v)) return 0.0;
    return switch (param.kind) {
        .passthrough_f16 => roundToF16(v),
        .passthrough_bf16 => roundToBf16(v),
        .uniform_int => blk: {
            if (!(param.scale > 0.0)) break :blk param.bias;
            const diff: f32 = @floatCast(@as(f64, v) - @as(f64, param.bias));
            const q = safeDivRound(diff, param.scale, param.qmin, param.qmax);
            break :blk q * param.scale + param.bias;
        },
        .fp8_e4m3 => blk: {
            const inv = safeInv(param.scale);
            if (!(inv > 0.0)) break :blk 0.0;
            break :blk formats.decodeFp8E4M3(formats.encodeFp8E4M3(v * inv)) * param.scale;
        },
        .fp8_e5m2 => blk: {
            const inv = safeInv(param.scale);
            if (!(inv > 0.0)) break :blk 0.0;
            break :blk formats.decodeFp8E5M2(formats.encodeFp8E5M2(v * inv)) * param.scale;
        },
        .fp6_e3m2 => blk: {
            const inv = safeInv(param.scale);
            if (!(inv > 0.0)) break :blk 0.0;
            break :blk formats.decodeFp6E3M2(formats.encodeFp6E3M2(v * inv)) * param.scale;
        },
        .e2m1 => blk: {
            const inv = safeInv(param.scale);
            if (!(inv > 0.0)) break :blk 0.0;
            break :blk E2M1_DECODE_LUT[formats.encodeE2M1(v * inv)] * param.scale;
        },
        .nf4 => blk: {
            const inv = safeInv(param.scale);
            if (!(inv > 0.0)) break :blk 0.0;
            const norm_v = v * inv;
            var best_lvl: f32 = 0.0;
            var best_err: f32 = std.math.inf(f32);
            for (formats.NF4_LUT) |lvl| {
                const e = @abs(norm_v - lvl);
                if (e < best_err) {
                    best_err = e;
                    best_lvl = lvl;
                }
            }
            break :blk best_lvl * param.scale;
        },
    };
}

/// Orthonormal 256-point FWHT in `f64` for rotating the `[K, K]` Hessian (`R * H * R`) on HINT formats.
fn fwht256F64(block: *[256]f64) void {
    var step: usize = 1;
    while (step < 256) : (step <<= 1) {
        var idx: usize = 0;
        while (idx < 256) : (idx += step << 1) {
            for (0..step) |off| {
                const u = block[idx + off];
                const v = block[idx + off + step];
                block[idx + off] = u + v;
                block[idx + off + step] = u - v;
            }
        }
    }
    const inv_sqrt_256: f64 = 0.0625;
    for (block) |*elem| elem.* *= inv_sqrt_256;
}

/// Rotates symmetric `H` in place by block-diagonal `H_256`: `H <- R * H * R`.
fn rotateHessianH256(h_mat: []f64, cols: usize) void {
    const n_blocks = cols / 256;
    // Rotate rows: `H <- H * R`.
    for (0..cols) |r| {
        for (0..n_blocks) |b| {
            const seg = h_mat[r * cols + b * 256 .. r * cols + (b + 1) * 256];
            fwht256F64(seg[0..256]);
        }
    }
    // Rotate columns: `H <- R * (H * R)`.
    var col_buf: [256]f64 = undefined;
    for (0..cols) |c| {
        for (0..n_blocks) |b| {
            const base_r = b * 256;
            for (0..256) |i| col_buf[i] = h_mat[(base_r + i) * cols + c];
            fwht256F64(&col_buf);
            for (0..256) |i| h_mat[(base_r + i) * cols + c] = col_buf[i];
        }
    }
    // Re-enforce exact symmetry.
    for (0..cols) |i| {
        for (i + 1 .. cols) |j| {
            const sym = 0.5 * (h_mat[i * cols + j] + h_mat[j * cols + i]);
            h_mat[i * cols + j] = sym;
            h_mat[j * cols + i] = sym;
        }
    }
}

fn descDiagLessThan(diag: []const f64, a: usize, b: usize) bool {
    const da = diag[a];
    const db = diag[b];
    if (da != db) return da > db;
    return a < b;
}

/// Computes exact Hessian-weighted output MSE `Tr((W - W_q) * H * (W - W_q)^T)`.
///
/// Since `H = (2 / N) * X^T X`, this equals `(2 / N) * || (W - W_q) X^T ||_F^2`.
pub fn computeWeightedMse(
    orig_weights: []const f32,
    quant_weights: []const f32,
    rows: usize,
    cols: usize,
    hessian_kk: []const f64,
) f64 {
    if (rows == 0 or cols == 0) return 0.0;
    const total_w = std.math.mul(usize, rows, cols) catch return 0.0;
    const total_h = std.math.mul(usize, cols, cols) catch return 0.0;
    if (orig_weights.len < total_w or quant_weights.len < total_w or hessian_kk.len < total_h) return 0.0;

    var total: f64 = 0.0;
    for (0..rows) |r| {
        const w_row = orig_weights[r * cols .. (r + 1) * cols];
        const q_row = quant_weights[r * cols .. (r + 1) * cols];
        for (0..cols) |i| {
            const wi = w_row[i];
            const qi = q_row[i];
            const di: f64 = (if (std.math.isFinite(wi)) @as(f64, wi) else 0.0) -
                (if (std.math.isFinite(qi)) @as(f64, qi) else 0.0);
            if (di == 0.0) continue;
            const h_row = hessian_kk[i * cols .. (i + 1) * cols];
            var hd: f64 = 0.0;
            for (0..cols) |j| {
                const wj = w_row[j];
                const qj = q_row[j];
                const dj: f64 = (if (std.math.isFinite(wj)) @as(f64, wj) else 0.0) -
                    (if (std.math.isFinite(qj)) @as(f64, qj) else 0.0);
                const hij = h_row[j];
                if (std.math.isFinite(hij)) {
                    hd += hij * dj;
                }
            }
            total += di * hd;
        }
    }
    return if (total > 0.0 and std.math.isFinite(total)) total else 0.0;
}

/// Runs block-wise Cholesky-inverse GPTQ on a `[rows, cols]` weight matrix using `[cols, cols]`
/// Hessian `hessian_kk`, packing the error-compensated result into `cfg.format`.
pub fn quantizeMatrixGptq(
    allocator: Allocator,
    weights: []const f32,
    rows: usize,
    cols: usize,
    hessian_kk: []const f64,
    cfg: GptqConfig,
) !GptqResult {
    if (rows == 0 or cols == 0) return error.InvalidShape;
    const total_elems = std.math.mul(usize, rows, cols) catch return error.InvalidShape;
    const h_elems = std.math.mul(usize, cols, cols) catch return error.InvalidShape;
    if (weights.len < total_elems or hessian_kk.len < h_elems) return error.InvalidShape;

    const fmt_bs = cfg.format.blockSize();
    if (cols % fmt_bs != 0) return error.InvalidShape;
    const sub_g = subGroupSize(cfg.format);
    const subgroups_per_blk = fmt_bs / sub_g;
    const num_subgroups = cols / sub_g;
    const num_blocks = cols / fmt_bs;
    const is_hint = isHintFormat(cfg.format);

    // Prepare sanitized working weights and symmetric Hessian (rotating both for HINT formats).
    const w_base = try allocator.alloc(f32, total_elems);
    defer allocator.free(w_base);
    for (0..total_elems) |i| {
        const v = weights[i];
        w_base[i] = if (std.math.isFinite(v)) v else 0.0;
    }

    const h_base = try allocator.alloc(f64, h_elems);
    defer allocator.free(h_base);
    for (0..cols) |i| {
        const d = hessian_kk[i * cols + i];
        h_base[i * cols + i] = if (std.math.isFinite(d)) d else 0.0;
        for (i + 1 .. cols) |j| {
            const a_ij = hessian_kk[i * cols + j];
            const a_ji = hessian_kk[j * cols + i];
            const c_ij: f64 = if (std.math.isFinite(a_ij)) a_ij else 0.0;
            const c_ji: f64 = if (std.math.isFinite(a_ji)) a_ji else 0.0;
            const sym = 0.5 * (c_ij + c_ji);
            h_base[i * cols + j] = sym;
            h_base[j * cols + i] = sym;
        }
    }

    if (is_hint) {
        for (0..rows) |r| {
            for (0..num_blocks) |b| {
                const seg = w_base[r * cols + b * 256 .. r * cols + (b + 1) * 256];
                hadamard.fwht256(seg[0..256]);
            }
        }
        rotateHessianH256(h_base, cols);
    }

    // Record original diagonals for `act_order` sorting BEFORE replacing dead channels.
    const orig_diag = try allocator.alloc(f64, cols);
    defer allocator.free(orig_diag);
    for (0..cols) |c| {
        const d = h_base[c * cols + c];
        orig_diag[c] = if (std.math.isFinite(d)) d else -std.math.inf(f64);
    }

    // Decouple dead channels (`diag <= 0`) so Cholesky inversion is well-conditioned.
    for (0..cols) |i| {
        if (!(h_base[i * cols + i] > 0.0)) {
            for (0..cols) |j| {
                h_base[i * cols + j] = 0.0;
                h_base[j * cols + i] = 0.0;
            }
            h_base[i * cols + i] = 1.0;
        }
    }

    // Build column permutation (`act_order` sorts descending by original `diag(H)`).
    const perm = try allocator.alloc(usize, cols);
    defer allocator.free(perm);
    for (0..cols) |c| perm[c] = c;
    if (cfg.act_order) {
        std.sort.block(usize, perm, @as([]const f64, orig_diag), descDiagLessThan);
    }

    // Permute Hessian and compute `U = choleskyUpper(choleskyInverse(H_perm))`.
    const h_perm = try allocator.alloc(f64, h_elems);
    defer allocator.free(h_perm);
    for (0..cols) |i| {
        const pi = perm[i];
        for (0..cols) |j| {
            h_perm[i * cols + j] = h_base[pi * cols + perm[j]];
        }
    }

    const h_inv = try calibrate.choleskyInverse(allocator, h_perm, cols, cfg.damp_percent);
    defer allocator.free(h_inv);
    const h_inv_upper = try calibrate.choleskyUpper(allocator, h_inv, cols);
    defer allocator.free(h_inv_upper);

    // Precompute per-(row, subgroup) quantization parameters in original column order.
    const total_subgroups = std.math.mul(usize, rows, num_subgroups) catch return error.InvalidShape;
    const group_params = try allocator.alloc(GroupParam, total_subgroups);
    defer allocator.free(group_params);
    for (0..rows) |r| {
        const w_row = w_base[r * cols .. (r + 1) * cols];
        const p_row = group_params[r * num_subgroups .. (r + 1) * num_subgroups];
        for (0..num_blocks) |b| {
            computeBlockParams(
                cfg.format,
                w_row[b * fmt_bs .. (b + 1) * fmt_bs],
                p_row[b * subgroups_per_blk .. (b + 1) * subgroups_per_blk],
            );
        }
    }

    // Permuted `f64` working matrix and `f32` quantized output matrix.
    const w_work = try allocator.alloc(f64, total_elems);
    defer allocator.free(w_work);
    for (0..rows) |r| {
        const src_row = w_base[r * cols .. (r + 1) * cols];
        const dst_row = w_work[r * cols .. (r + 1) * cols];
        for (0..cols) |j| {
            dst_row[j] = src_row[perm[j]];
        }
    }

    const q_work = try allocator.alloc(f32, total_elems);
    defer allocator.free(q_work);

    const blk_sz = @min(@max(cfg.block_size, 1), cols);
    const err_elems = std.math.mul(usize, rows, blk_sz) catch return error.InvalidShape;
    const err_blk = try allocator.alloc(f64, err_elems);
    defer allocator.free(err_blk);

    // Temporary buffer for refreshing dynamic block params when `!cfg.act_order`.
    const blk_tmp = try allocator.alloc(f32, fmt_bs);
    defer allocator.free(blk_tmp);

    // Exact block-wise GPTQ column quantization & Schur-complement error propagation.
    var col_start: usize = 0;
    while (col_start < cols) {
        const col_end = @min(col_start + blk_sz, cols);
        const count = col_end - col_start;

        for (col_start..col_end) |j| {
            if (!cfg.act_order and (j % fmt_bs) == 0) {
                const blk_idx = j / fmt_bs;
                for (0..rows) |r| {
                    const w_row = w_work[r * cols .. (r + 1) * cols];
                    for (0..fmt_bs) |t| blk_tmp[t] = @floatCast(w_row[j + t]);
                    const p_row = group_params[r * num_subgroups .. (r + 1) * num_subgroups];
                    computeBlockParams(
                        cfg.format,
                        blk_tmp,
                        p_row[blk_idx * subgroups_per_blk .. (blk_idx + 1) * subgroups_per_blk],
                    );
                }
            }

            const local_j = j - col_start;
            const orig_col = perm[j];
            const sg_idx = orig_col / sub_g;
            const u_row = h_inv_upper[j * cols .. (j + 1) * cols];
            const diag = u_row[j];
            const inv_diag: f64 = if (diag > 1e-30 and std.math.isFinite(diag)) 1.0 / diag else 0.0;

            for (0..rows) |r| {
                const w_row = w_work[r * cols .. (r + 1) * cols];
                const w_val = w_row[j];
                const param = group_params[r * num_subgroups + sg_idx];
                const q_val = quantizeScalar(@floatCast(w_val), param);
                q_work[r * cols + j] = q_val;

                const err = (w_val - @as(f64, q_val)) * inv_diag;
                err_blk[r * count + local_j] = err;

                // Update remaining columns inside the current block `j+1 .. col_end`.
                for (j + 1 .. col_end) |c| {
                    w_row[c] -= err * u_row[c];
                }
            }
        }

        // Lazy block update: `W[:, col_end..] -= Err_blk * U[col_start..col_end, col_end..]`.
        if (col_end < cols) {
            for (0..rows) |r| {
                const w_row = w_work[r * cols .. (r + 1) * cols];
                const e_row = err_blk[r * count .. (r + 1) * count];
                for (0..count) |lp| {
                    const err = e_row[lp];
                    if (err == 0.0) continue;
                    const u_row = h_inv_upper[(col_start + lp) * cols .. (col_start + lp + 1) * cols];
                    for (col_end..cols) |c| {
                        w_row[c] -= err * u_row[c];
                    }
                }
            }
        }

        col_start = col_end;
    }

    // Un-permute back to original column order before final format packing.
    const q_unperm = try allocator.alloc(f32, total_elems);
    defer allocator.free(q_unperm);
    for (0..rows) |r| {
        const src_row = q_work[r * cols .. (r + 1) * cols];
        const dst_row = q_unperm[r * cols .. (r + 1) * cols];
        for (0..cols) |j| {
            dst_row[perm[j]] = src_row[j];
        }
        if (is_hint) {
            for (0..num_blocks) |b| {
                const seg = dst_row[b * 256 .. (b + 1) * 256];
                hadamard.fwht256(seg[0..256]);
            }
        }
    }

    // Pack final error-compensated weights into `cfg.format` and dequantize for exact metrics.
    const row_bytes = try formats.serializedBytes(cfg.format, cols);
    const total_bytes = std.math.mul(usize, rows, row_bytes) catch return error.InvalidShape;
    const packed_bytes = try allocator.alloc(u8, total_bytes);
    errdefer allocator.free(packed_bytes);
    const dequant_f32 = try allocator.alloc(f32, total_elems);
    errdefer allocator.free(dequant_f32);

    for (0..rows) |r| {
        const q_row = q_unperm[r * cols .. (r + 1) * cols];
        const dst_row = packed_bytes[r * row_bytes .. (r + 1) * row_bytes];
        const deq_row = dequant_f32[r * cols .. (r + 1) * cols];
        if (cfg.format == .bitnet_i2_s) {
            // Preserve the GPTQ block scale `gamma` directly instead of re-estimating `mean(|q_row|)`.
            const n_blks = cols / 256;
            for (0..n_blks) |bi| {
                const gamma = group_params[r * num_subgroups + bi].scale;
                const inv_g: f32 = if (gamma > 0.0 and std.math.isFinite(gamma)) 1.0 / gamma else 0.0;
                const o = dst_row[bi * 68 .. (bi + 1) * 68];
                @memset(o[0..64], 0);
                for (0..256) |i| {
                    const v = q_row[bi * 256 + i];
                    const t: i32 = if (std.math.isFinite(v) and inv_g > 0.0)
                        @intFromFloat(std.math.clamp(@round(v * inv_g), -1.0, 1.0))
                    else
                        0;
                    const code: u8 = @intCast(t + 1);
                    o[i >> 2] |= (code & 0x3) << @intCast((i & 3) * 2);
                }
                std.mem.writeInt(u32, o[64..68], @bitCast(gamma), .little);
            }
        } else {
            _ = try formats.quantizeRow(cfg.format, q_row, dst_row);
        }
        try formats.dequantizeRow(cfg.format, dst_row, deq_row);
    }

    const metrics = formats.computeErrorMetrics(weights[0..total_elems], dequant_f32);
    const weighted_mse = computeWeightedMse(weights[0..total_elems], dequant_f32, rows, cols, hessian_kk);

    return .{
        .packed_bytes = packed_bytes,
        .dequant_f32 = dequant_f32,
        .metrics = metrics,
        .weighted_mse = weighted_mse,
    };
}
