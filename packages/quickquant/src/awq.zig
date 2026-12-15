//! Activation-Aware Weight Quantization (AWQ) and SmoothQuant migration (`quick-quant`).
//!
//! Implements:
//! - `searchAwqScales`: exact AWQ grid search over `alpha in [0, 1]` (Lin et al., 2023)
//!   evaluating output MSE `(1 / (rows * num_tokens)) * || (Q(W * diag(s)) * diag(1/s) - W) X^T ||_F^2`
//!   across ANY `QuantFormat` target (`awq_int4_g128`, `mlx_q4_g64`, `gguf_q4_k`, `nvfp4`, etc.).
//! - `computeSmoothQuantScales`: exact SmoothQuant channel migration vector (Xiao et al., 2023)
//!   `s_j = pow(act_absmax[j], alpha) / pow(w_col_absmax[j], 1 - alpha)` with safe clamping for
//!   zero/dead channels.
//! - `applyChannelScales` / `applyInverseChannelScales`: in-place per-input-channel scaling of
//!   `[rows, cols]` weight or activation matrices.

const std = @import("std");
const formats = @import("formats.zig");

const Allocator = std.mem.Allocator;

pub const AwqConfig = struct {
    n_grid: usize = 20,
    format: formats.QuantFormat = .awq_int4_g128,
};

pub const AwqScaleResult = struct {
    scales: []f32,
    best_alpha: f32,
    /// Unscaled (`alpha = 0`, `s = 1`) output MSE: `(1 / (rows * num_tokens)) * || (Q(W) - W) X^T ||_F^2`.
    base_output_mse: f64,
    /// Optimal scaled output MSE: `(1 / (rows * num_tokens)) * || (Q(W * diag(s)) * diag(1/s) - W) X^T ||_F^2`.
    scaled_output_mse: f64,

    pub fn deinit(self: *AwqScaleResult, allocator: Allocator) void {
        allocator.free(self.scales);
    }
};

/// Grid-searches `alpha = i / n_grid` in `[0.0, 1.0]` to find per-input-channel AWQ scales
/// `s_j = pow(max(act_mean_abs[j], 1e-6), alpha)` (normalized by `sqrt(min_s * max_s)`)
/// minimizing output reconstruction error `|| (Q(W * diag(s)) * diag(1/s) - W) X^T ||_F^2`.
pub fn searchAwqScales(
    allocator: Allocator,
    weights: []const f32,
    rows: usize,
    cols: usize,
    act_mean_abs: []const f32,
    calib_x: []const f32,
    num_tokens: usize,
    cfg: AwqConfig,
) !AwqScaleResult {
    if (rows == 0 or cols == 0) return error.InvalidShape;
    const total_w = std.math.mul(usize, rows, cols) catch return error.InvalidShape;
    const total_x = std.math.mul(usize, num_tokens, cols) catch return error.InvalidShape;
    if (weights.len < total_w or act_mean_abs.len < cols or calib_x.len < total_x) {
        return error.InvalidShape;
    }
    if (cols % cfg.format.blockSize() != 0) return error.InvalidShape;

    const best_scales = try allocator.alloc(f32, cols);
    errdefer allocator.free(best_scales);
    @memset(best_scales, 1.0);

    if (num_tokens == 0) {
        return .{
            .scales = best_scales,
            .best_alpha = 0.0,
            .base_output_mse = 0.0,
            .scaled_output_mse = 0.0,
        };
    }

    const total_out = std.math.mul(usize, rows, num_tokens) catch return error.InvalidShape;
    const row_bytes = try formats.serializedBytes(cfg.format, cols);

    const raw_s_f64 = try allocator.alloc(f64, cols);
    defer allocator.free(raw_s_f64);
    const cand_scales = try allocator.alloc(f32, cols);
    defer allocator.free(cand_scales);
    const inv_scales = try allocator.alloc(f32, cols);
    defer allocator.free(inv_scales);
    const w_scaled = try allocator.alloc(f32, cols);
    defer allocator.free(w_scaled);
    const w_deq = try allocator.alloc(f32, cols);
    defer allocator.free(w_deq);
    const diff_row = try allocator.alloc(f64, cols);
    defer allocator.free(diff_row);
    const row_buf = try allocator.alloc(u8, row_bytes);
    defer allocator.free(row_buf);

    const out_denom: f64 = @floatFromInt(total_out);
    var base_mse: f64 = 0.0;
    var best_mse: f64 = std.math.inf(f64);
    var best_alpha: f32 = 0.0;

    for (0..cfg.n_grid + 1) |grid_idx| {
        const alpha: f64 = if (cfg.n_grid == 0)
            0.0
        else
            @as(f64, @floatFromInt(grid_idx)) / @as(f64, @floatFromInt(cfg.n_grid));

        // Build candidate scale vector `s_j = pow(max(act_mean_abs[j], 1e-6), alpha)`
        // normalized by geometric midpoint `sqrt(min_s * max_s)`.
        var min_s: f64 = std.math.inf(f64);
        var max_s: f64 = 0.0;
        for (0..cols) |c| {
            const raw_a = act_mean_abs[c];
            const clean_a: f64 = if (std.math.isFinite(raw_a) and raw_a > 1e-6) @as(f64, raw_a) else 1e-6;
            const sv: f64 = if (alpha == 0.0) 1.0 else std.math.pow(f64, clean_a, alpha);
            raw_s_f64[c] = sv;
            if (sv < min_s) min_s = sv;
            if (sv > max_s) max_s = sv;
        }
        const geo_mid = @sqrt(min_s * max_s);
        const inv_norm: f64 = if (geo_mid > 0.0 and std.math.isFinite(geo_mid)) 1.0 / geo_mid else 1.0;

        for (0..cols) |c| {
            const norm_s = std.math.clamp(raw_s_f64[c] * inv_norm, 1e-5, 1e5);
            const sf: f32 = @floatCast(norm_s);
            cand_scales[c] = sf;
            inv_scales[c] = 1.0 / sf;
        }

        // Evaluate output distortion `|| (Q(W * diag(s)) * diag(1/s) - W) X^T ||_F^2 / (rows * num_tokens)`.
        var total_sq_err: f64 = 0.0;
        for (0..rows) |r| {
            const w_row = weights[r * cols .. (r + 1) * cols];
            for (0..cols) |c| {
                const wv = if (std.math.isFinite(w_row[c])) w_row[c] else 0.0;
                w_scaled[c] = wv * cand_scales[c];
            }
            _ = try formats.quantizeRow(cfg.format, w_scaled, row_buf);
            try formats.dequantizeRow(cfg.format, row_buf, w_deq);

            for (0..cols) |c| {
                const wv: f64 = if (std.math.isFinite(w_row[c])) @as(f64, w_row[c]) else 0.0;
                const w_eff: f64 = @as(f64, w_deq[c]) * @as(f64, inv_scales[c]);
                diff_row[c] = w_eff - wv;
            }

            for (0..num_tokens) |tok| {
                const x_row = calib_x[tok * cols .. (tok + 1) * cols];
                var dot: f64 = 0.0;
                for (0..cols) |c| {
                    const xv = x_row[c];
                    if (std.math.isFinite(xv)) {
                        dot += diff_row[c] * @as(f64, xv);
                    }
                }
                total_sq_err += dot * dot;
            }
        }

        const mse = total_sq_err / out_denom;
        if (grid_idx == 0) {
            base_mse = mse;
            best_mse = mse;
            best_alpha = 0.0;
            @memcpy(best_scales, cand_scales);
        } else if (mse < best_mse) {
            best_mse = mse;
            best_alpha = @floatCast(alpha);
            @memcpy(best_scales, cand_scales);
        }
    }

    return .{
        .scales = best_scales,
        .best_alpha = best_alpha,
        .base_output_mse = base_mse,
        .scaled_output_mse = best_mse,
    };
}

/// Computes the exact SmoothQuant migration vector:
/// `s_j = pow(act_absmax[j], alpha) / pow(w_col_absmax[j], 1 - alpha)`.
///
/// Dead channels (both activation and weight absmax zero) receive `s_j = 1.0`; single-side zero
/// channels are safely clamped to `1e-5`, and output scales are clamped to `[1e-5, 1e5]`.
pub fn computeSmoothQuantScales(
    allocator: Allocator,
    weights: []const f32,
    rows: usize,
    cols: usize,
    act_absmax: []const f32,
    alpha: f32,
) ![]f32 {
    if (rows == 0 or cols == 0) return error.InvalidShape;
    const total_w = std.math.mul(usize, rows, cols) catch return error.InvalidShape;
    if (weights.len < total_w or act_absmax.len < cols) return error.InvalidShape;
    if (!std.math.isFinite(alpha)) return error.InvalidShape;

    const scales = try allocator.alloc(f32, cols);
    errdefer allocator.free(scales);
    @memset(scales, 0.0);

    // Compute per-input-channel weight column absmax in cache-friendly row-major order.
    for (0..rows) |r| {
        const w_row = weights[r * cols .. (r + 1) * cols];
        for (0..cols) |c| {
            const v = w_row[c];
            if (!std.math.isFinite(v)) continue;
            const av: f32 = @abs(v);
            if (av > scales[c]) scales[c] = av;
        }
    }

    const alpha_f64: f64 = std.math.clamp(@as(f64, alpha), 0.0, 1.0);
    const eps: f64 = 1e-5;
    for (0..cols) |c| {
        const w_max: f32 = scales[c];
        const raw_a: f32 = act_absmax[c];
        const a_max: f32 = if (std.math.isFinite(raw_a) and raw_a > 0.0) raw_a else 0.0;

        if (w_max <= 0.0 and a_max <= 0.0) {
            scales[c] = 1.0;
            continue;
        }

        const a_clamped: f64 = @max(@as(f64, a_max), eps);
        const w_clamped: f64 = @max(@as(f64, w_max), eps);
        const s_val = std.math.pow(f64, a_clamped, alpha_f64) /
            std.math.pow(f64, w_clamped, 1.0 - alpha_f64);
        scales[c] = @floatCast(std.math.clamp(s_val, 1e-5, 1e5));
    }

    return scales;
}

/// Multiplies each column `c` of a `[rows, cols]` row-major weight matrix in place by `scales[c]`.
pub fn applyChannelScales(weights: []f32, rows: usize, cols: usize, scales: []const f32) void {
    if (rows == 0 or cols == 0 or scales.len < cols) return;
    const total = std.math.mul(usize, rows, cols) catch return;
    if (weights.len < total) return;

    for (0..rows) |r| {
        const w_row = weights[r * cols .. (r + 1) * cols];
        for (0..cols) |c| {
            w_row[c] *= scales[c];
        }
    }
}

/// Divides each column `c` of a `[rows, cols]` row-major matrix in place by `scales[c]`
/// (for migrating scales into activations `X * diag(1/s)` or unscaling weights).
pub fn applyInverseChannelScales(weights: []f32, rows: usize, cols: usize, scales: []const f32) void {
    if (rows == 0 or cols == 0 or scales.len < cols) return;
    const total = std.math.mul(usize, rows, cols) catch return;
    if (weights.len < total) return;

    for (0..rows) |r| {
        const w_row = weights[r * cols .. (r + 1) * cols];
        for (0..cols) |c| {
            const s = scales[c];
            if (s != 0.0 and std.math.isFinite(s)) {
                w_row[c] /= s;
            }
        }
    }
}
