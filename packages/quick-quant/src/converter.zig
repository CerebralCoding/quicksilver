//! Zero-copy Safetensors inspection & universal matrix quantization/repacking across ALL 27 formats.

const std = @import("std");
const qs = @import("quicksilver");
const formats = @import("formats.zig");

const Allocator = std.mem.Allocator;

pub const InspectSummary = struct {
    num_tensors: usize = 0,
    total_params: u64 = 0,
    current_bytes: u64 = 0,
    quantizable_2d_params: u64 = 0,
    kept_non2d_bytes: u64 = 0,

    pub fn estimateBytes(self: InspectSummary, fmt: formats.QuantFormat) u64 {
        const bs: u64 = @intCast(fmt.blockSize());
        const bb: u64 = @intCast(fmt.blockBytes());
        const blocks = (self.quantizable_2d_params +| (bs - 1)) / bs;
        const q_bytes = blocks *| bb;
        return self.kept_non2d_bytes +| q_bytes;
    }
};

/// Inspects a mapped `SafetensorsFile` and estimates model footprints across all `quick-quant` formats.
pub fn inspectSafetensors(st: *const qs.SafetensorsFile) InspectSummary {
    var sum: InspectSummary = .{};
    var it = st.entries.valueIterator();
    while (it.next()) |m| {
        sum.num_tensors += 1;
        var elems: u64 = 1;
        for (0..m.ndim) |i| elems *|= @intCast(m.shape[i]);
        const nb: u64 = @intCast(m.data_end - m.data_start);
        sum.total_params +|= elems;
        sum.current_bytes +|= nb;
        if (m.ndim == 2 and (m.dtype == .bfloat16 or m.dtype == .float32 or m.dtype == .float16) and m.shape[1] >= 256) {
            sum.quantizable_2d_params +|= elems;
        } else {
            sum.kept_non2d_bytes +|= nb;
        }
    }
    return sum;
}

/// Packed quantized matrix in ANY `QuantFormat` alongside round-trip error metrics.
pub const QuantizedMatrix = struct {
    format: formats.QuantFormat,
    rows: usize,
    cols: usize,
    data: []u8,
    metrics: formats.ErrorMetrics,

    pub fn deinit(self: *QuantizedMatrix, a: Allocator) void {
        a.free(self.data);
    }
};

/// Quantize a BF16 `[rows, cols]` matrix into ANY of the 27 `QuantFormat` targets (`cols % blockSize == 0`).
pub fn quantizeBf16Matrix(
    allocator: Allocator,
    src_bf16: []const u16,
    rows: usize,
    cols: usize,
    fmt: formats.QuantFormat,
) !QuantizedMatrix {
    const total_elems = std.math.mul(usize, rows, cols) catch return error.InvalidShape;
    if (rows == 0 or cols == 0 or (cols % fmt.blockSize()) != 0) return error.InvalidShape;
    if (src_bf16.len < total_elems) return error.InvalidShape;

    const row_bytes = try formats.serializedBytes(fmt, cols);
    const total_bytes = std.math.mul(usize, rows, row_bytes) catch return error.InvalidShape;
    const out = try allocator.alloc(u8, total_bytes);
    errdefer allocator.free(out);

    const row_src = try allocator.alloc(f32, cols);
    defer allocator.free(row_src);
    const row_deq = try allocator.alloc(f32, cols);
    defer allocator.free(row_deq);

    var mse_sum: f64 = 0.0;
    var sig_sum: f64 = 0.0;
    var app_sum: f64 = 0.0;
    var dot_sum: f64 = 0.0;
    var max_err: f64 = 0.0;

    for (0..rows) |r| {
        const src_row = src_bf16[r * cols .. (r + 1) * cols];
        for (0..cols) |c| row_src[c] = qs.bf16ToF32(src_row[c]);

        const dst_slice = out[r * row_bytes .. (r + 1) * row_bytes];
        _ = try formats.quantizeRow(fmt, row_src, dst_slice);
        try formats.dequantizeRow(fmt, dst_slice, row_deq);

        for (0..cols) |c| {
            const rv: f64 = row_src[c];
            const av: f64 = row_deq[c];
            const d = rv - av;
            const ad = @abs(d);
            if (ad > max_err) max_err = ad;
            mse_sum += d * d;
            sig_sum += rv * rv;
            app_sum += av * av;
            dot_sum += rv * av;
        }
    }
    const n_tot: f64 = @floatFromInt(total_elems);
    const denom = @sqrt(sig_sum * app_sum);
    return .{
        .format = fmt,
        .rows = rows,
        .cols = cols,
        .data = out,
        .metrics = .{
            .rmse = @sqrt(mse_sum / n_tot),
            .max_abs = max_err,
            .snr_db = if (mse_sum <= 1e-30) 999.0 else 10.0 * @log10(sig_sum / mse_sum),
            .cosine_sim = if (denom <= 1e-30) 1.0 else dot_sum / denom,
        },
    };
}

/// Separate-buffer MLX Affine Q4-G64 layout (`weights [N, K/8] u32`, `scales [N, K/64] bf16`, `biases [N, K/64] bf16`)
/// matching `quicksilver.ops.q4G64Gemm` directly.
pub const QuantizedQ4Matrix = struct {
    weights_u32: []u32,
    scales_bf16: []u16,
    biases_bf16: []u16,
    metrics: formats.ErrorMetrics,

    pub fn deinit(self: *QuantizedQ4Matrix, a: Allocator) void {
        a.free(self.weights_u32);
        a.free(self.scales_bf16);
        a.free(self.biases_bf16);
    }
};

pub fn quantizeBf16MatrixQ4G64(
    allocator: Allocator,
    src_bf16: []const u16,
    n_rows: usize,
    k_cols: usize,
) !QuantizedQ4Matrix {
    if (n_rows == 0 or k_cols == 0 or (k_cols % 64) != 0) return error.InvalidShape;
    const total_elems = std.math.mul(usize, n_rows, k_cols) catch return error.InvalidShape;
    if (src_bf16.len < total_elems) return error.InvalidShape;

    const groups_per_row = k_cols / 64;
    const total_groups = std.math.mul(usize, n_rows, groups_per_row) catch return error.InvalidShape;
    const w_words = std.math.mul(usize, total_groups, 8) catch return error.InvalidShape;
    const w_out = try allocator.alloc(u32, w_words);
    errdefer allocator.free(w_out);
    const s_out = try allocator.alloc(u16, total_groups);
    errdefer allocator.free(s_out);
    const b_out = try allocator.alloc(u16, total_groups);
    errdefer allocator.free(b_out);

    var mse_sum: f64 = 0.0;
    var sig_sum: f64 = 0.0;
    var app_sum: f64 = 0.0;
    var dot_sum: f64 = 0.0;
    var max_err: f64 = 0.0;

    for (0..total_groups) |g| {
        var blk_f32: [64]f32 = undefined;
        for (0..64) |k| blk_f32[k] = qs.bf16ToF32(src_bf16[g * 64 + k]);
        const q = formats.quantizeAffineQ4G64(&blk_f32);
        @memcpy(w_out[g * 8 .. (g + 1) * 8], &q.packed_u32);
        s_out[g] = q.scale_bf16;
        b_out[g] = q.bias_bf16;

        var deq: [64]f32 = undefined;
        formats.dequantizeAffineQ4G64(q, &deq);
        for (0..64) |k| {
            const r: f64 = blk_f32[k];
            const a: f64 = deq[k];
            const d = r - a;
            if (@abs(d) > max_err) max_err = @abs(d);
            mse_sum += d * d;
            sig_sum += r * r;
            app_sum += a * a;
            dot_sum += r * a;
        }
    }
    const n_tot: f64 = @floatFromInt(total_elems);
    const denom = @sqrt(sig_sum * app_sum);
    return .{
        .weights_u32 = w_out,
        .scales_bf16 = s_out,
        .biases_bf16 = b_out,
        .metrics = .{
            .rmse = @sqrt(mse_sum / n_tot),
            .max_abs = max_err,
            .snr_db = if (mse_sum <= 1e-30) 999.0 else 10.0 * @log10(sig_sum / mse_sum),
            .cosine_sim = if (denom <= 1e-30) 1.0 else dot_sum / denom,
        },
    };
}
