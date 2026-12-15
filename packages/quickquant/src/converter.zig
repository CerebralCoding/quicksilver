//! End-to-end Safetensors / GGUF model inspection, recipe planning, and streaming quantization
//! converter across ALL 27 `quickquant` formats.

const std = @import("std");
const qs = @import("quicksilver");
const formats = @import("formats.zig");
const gguf = @import("gguf.zig");
const st_writer = @import("safetensors_writer.zig");
const recipes = @import("recipes.zig");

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

/// Inspects a mapped `SafetensorsFile` and estimates model footprints across all `quickquant` formats.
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

/// Build a deterministic per-tensor quantization plan for a `SafetensorsFile` under `recipe`.
pub fn buildRecipePlan(
    allocator: Allocator,
    st: *const qs.SafetensorsFile,
    recipe: recipes.QuantRecipe,
) ![]recipes.PlanEntry {
    var list: std.ArrayListUnmanaged(recipes.PlanEntry) = .empty;
    errdefer list.deinit(allocator);

    var it = st.entries.valueIterator();
    while (it.next()) |m| {
        var elems: u64 = 1;
        for (0..m.ndim) |i| elems *|= @intCast(m.shape[i]);
        const last_dim: usize = if (m.ndim > 0) @intCast(m.shape[m.ndim - 1]) else 0;
        const src_bytes: u64 = @intCast(m.data_end - m.data_start);
        const is_float_wt = (m.dtype == .bfloat16 or m.dtype == .float16 or m.dtype == .float32);
        const dec = if (is_float_wt)
            recipes.resolveTensorFormat(recipe, m.name, m.ndim, last_dim)
        else
            recipes.TensorDecision{ .format = .bf16, .use_gptq = false, .use_awq = false };
        const dst_bytes = if (is_float_wt) recipes.estimateTensorBytes(dec.format, elems) else src_bytes;

        try list.append(allocator, .{
            .name = m.name,
            .ndim = m.ndim,
            .num_params = elems,
            .src_bytes = src_bytes,
            .dst_bytes = dst_bytes,
            .format = dec.format,
            .use_gptq = dec.use_gptq,
            .use_awq = dec.use_awq,
        });
    }

    const lessThan = struct {
        fn cmp(_: void, a: recipes.PlanEntry, b: recipes.PlanEntry) bool {
            return std.mem.order(u8, a.name, b.name) == .lt;
        }
    }.cmp;
    std.mem.sort(recipes.PlanEntry, list.items, {}, lessThan);
    return list.toOwnedSlice(allocator);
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

// ── End-to-End File Conversion Helpers (Safetensors <-> GGUF / Safetensors) ──

pub const ConvertReport = struct {
    tensors_converted: usize = 0,
    tensors_copied: usize = 0,
    src_bytes: u64 = 0,
    dst_bytes: u64 = 0,
    avg_snr_db: f64 = 0.0,
};

fn decodeFloatTensorToF32(allocator: Allocator, dtype: qs.DType, raw: []const u8, elems: usize) ![]f32 {
    const out = try allocator.alloc(f32, elems);
    errdefer allocator.free(out);
    switch (dtype) {
        .bfloat16 => {
            const need = std.math.mul(usize, elems, 2) catch return error.InvalidShape;
            if (raw.len < need) return error.InvalidShape;
            for (0..elems) |i| {
                const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                out[i] = qs.bf16ToF32(bits);
            }
        },
        .float16 => {
            const need = std.math.mul(usize, elems, 2) catch return error.InvalidShape;
            if (raw.len < need) return error.InvalidShape;
            for (0..elems) |i| {
                const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                const h: f16 = @bitCast(bits);
                out[i] = @floatCast(h);
            }
        },
        .float32 => {
            const need = std.math.mul(usize, elems, 4) catch return error.InvalidShape;
            if (raw.len < need) return error.InvalidShape;
            for (0..elems) |i| {
                const bits = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
                out[i] = @bitCast(bits);
            }
        },
        else => return error.InvalidDType,
    }
    return out;
}

fn dtypeToSafetensorsStr(dt: qs.DType) ?[]const u8 {
    return switch (dt) {
        .bfloat16 => "BF16",
        .float16 => "F16",
        .float32 => "F32",
        .int32 => "I32",
        .uint32 => "U32",
        .int8 => "I8",
        .uint8 => "U8",
        .int16 => "I16",
        .uint16 => "U16",
        .int64 => "I64",
        .uint64 => "U64",
        .bool_ => "BOOL",
    };
}

/// Convert a mapped `SafetensorsFile` into a quantized GGUF v3 binary buffer using `target_fmt`
/// (must be a GGUF-native format: `fp16`, `bf16`, `gguf_q8_0`, `gguf_q6_k`, `gguf_q5_k`, `gguf_q4_k`,
/// `gguf_q4_0`, `gguf_q3_k`, `gguf_q2_k`). Non-2D or unaligned tensors are preserved as F16/BF16.
pub fn convertSafetensorsToGgufBytes(
    allocator: Allocator,
    st: *const qs.SafetensorsFile,
    target_fmt: formats.QuantFormat,
    model_name: []const u8,
) !struct { bytes: []u8, report: ConvertReport } {
    const target_ggml = gguf.GgmlType.fromQuantFormat(target_fmt) orelse return error.InvalidDType;

    var gw = gguf.GgufWriter.init(allocator);
    defer gw.deinit();
    try gw.addMetadataString("general.name", model_name);
    try gw.addMetadataString("general.quantized_by", "quickquant");
    try gw.addMetadataString("quickquant.format", target_fmt.name());

    // Keep quantized payload buffers alive until `gw.toBytes()` completes.
    var owned_bufs: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (owned_bufs.items) |b| allocator.free(b);
        owned_bufs.deinit(allocator);
    }

    var rep: ConvertReport = .{};
    var snr_sum: f64 = 0.0;
    var snr_cnt: usize = 0;

    // Sort tensor names lexicographically for 100% deterministic GGUF output.
    var names: std.ArrayListUnmanaged([]const u8) = .empty;
    defer names.deinit(allocator);
    var kit = st.entries.keyIterator();
    while (kit.next()) |kp| try names.append(allocator, kp.*);
    const lessStr = struct {
        fn cmp(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.cmp;
    std.mem.sort([]const u8, names.items, {}, lessStr);

    for (names.items) |tname| {
        const m = st.getMeta(tname) orelse continue;
        const raw = st.getBytes(tname) orelse continue;
        rep.src_bytes +|= raw.len;

        if (m.ndim == 0 or m.ndim > gguf.MAX_GGUF_DIMS) continue;
        var elems: usize = 1;
        for (0..m.ndim) |i| elems = std.math.mul(usize, elems, @intCast(m.shape[i])) catch return error.InvalidShape;

        // GGUF stores dims innermost-first (`dims[0] = cols`, `dims[1] = rows`).
        var gdims: [gguf.MAX_GGUF_DIMS]u64 = @splat(1);
        for (0..m.ndim) |i| gdims[i] = @intCast(m.shape[m.ndim - 1 - i]);
        const cols: usize = @intCast(gdims[0]);

        const is_float = (m.dtype == .bfloat16 or m.dtype == .float16 or m.dtype == .float32);
        const can_quant = is_float and m.ndim == 2 and m.shape[0] > 0 and cols > 0 and (cols % target_fmt.blockSize()) == 0;
        if (can_quant) {
            const f32_vals = try decodeFloatTensorToF32(allocator, m.dtype, raw, elems);
            defer allocator.free(f32_vals);
            const rows: usize = @intCast(m.shape[0]);
            const row_bytes = try formats.serializedBytes(target_fmt, cols);
            const packed_len = std.math.mul(usize, rows, row_bytes) catch return error.InvalidShape;
            const packed_buf = try allocator.alloc(u8, packed_len);
            errdefer allocator.free(packed_buf);

            const deq_row = try allocator.alloc(f32, cols);
            defer allocator.free(deq_row);
            for (0..rows) |r| {
                const sr = f32_vals[r * cols .. (r + 1) * cols];
                const dr = packed_buf[r * row_bytes .. (r + 1) * row_bytes];
                _ = try formats.quantizeRow(target_fmt, sr, dr);
                if (r == 0) {
                    try formats.dequantizeRow(target_fmt, dr, deq_row);
                    const em = formats.computeErrorMetrics(sr, deq_row);
                    if (std.math.isFinite(em.snr_db) and em.snr_db < 900.0) {
                        snr_sum += em.snr_db;
                        snr_cnt += 1;
                    }
                }
            }
            try owned_bufs.ensureUnusedCapacity(allocator, 1);
            try gw.addTensor(.{
                .name = tname,
                .dims = gdims[0..m.ndim],
                .ggml_type = target_ggml,
                .data = packed_buf,
            });
            owned_bufs.appendAssumeCapacity(packed_buf);
            rep.tensors_converted += 1;
            rep.dst_bytes +|= packed_buf.len;
        } else if (is_float) {
            const keep_ggml: gguf.GgmlType = switch (m.dtype) {
                .float32 => .f32,
                .float16 => .f16,
                .bfloat16 => .bf16,
                else => unreachable,
            };
            try gw.addTensor(.{
                .name = tname,
                .dims = gdims[0..m.ndim],
                .ggml_type = keep_ggml,
                .data = raw,
            });
            rep.tensors_copied += 1;
            rep.dst_bytes +|= raw.len;
        }
    }

    if (snr_cnt > 0) rep.avg_snr_db = snr_sum / @as(f64, @floatFromInt(snr_cnt));
    const bytes = try gw.toBytes(allocator);
    return .{ .bytes = bytes, .report = rep };
}

/// Convert a mapped `SafetensorsFile` into a quantized Safetensors v1 binary buffer under `recipe`
/// (or a single uniform `override_fmt`). Quantized 2D tensors are emitted as `U8` packed blocks
/// (`[rows, row_bytes]`) with format metadata recorded in `"__metadata__"`.
pub fn convertSafetensorsBytes(
    allocator: Allocator,
    st: *const qs.SafetensorsFile,
    recipe: ?recipes.QuantRecipe,
    override_fmt: ?formats.QuantFormat,
) !struct { bytes: []u8, report: ConvertReport } {
    var sw = st_writer.SafetensorsWriter.init(allocator);
    defer sw.deinit();
    try sw.addMetadata("format", "quicksilver");
    try sw.addMetadata("quantized_by", "quickquant");
    if (recipe) |r| try sw.addMetadata("recipe", r.name);
    if (override_fmt) |f| try sw.addMetadata("format_override", f.name());

    var owned_bufs: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (owned_bufs.items) |b| allocator.free(b);
        owned_bufs.deinit(allocator);
    }

    var rep: ConvertReport = .{};
    var snr_sum: f64 = 0.0;
    var snr_cnt: usize = 0;

    var it = st.entries.valueIterator();
    while (it.next()) |m| {
        const raw = st.getBytes(m.name) orelse continue;
        rep.src_bytes +|= raw.len;
        var shape_u: [qs.types.MAX_DIMS]usize = @splat(0);
        var elems: usize = 1;
        for (0..m.ndim) |i| {
            shape_u[i] = @intCast(m.shape[i]);
            elems = std.math.mul(usize, elems, shape_u[i]) catch return error.InvalidShape;
        }

        const is_float = (m.dtype == .bfloat16 or m.dtype == .float16 or m.dtype == .float32);
        const chosen_fmt: formats.QuantFormat = if (override_fmt) |f|
            f
        else if (recipe) |r|
            recipes.resolveTensorFormat(r, m.name, m.ndim, if (m.ndim > 0) shape_u[m.ndim - 1] else 0).format
        else
            .bf16;

        const do_quant = is_float and m.ndim == 2 and shape_u[0] > 0 and shape_u[1] > 0 and
            chosen_fmt != .bf16 and chosen_fmt != .fp16 and
            (shape_u[1] % chosen_fmt.blockSize()) == 0;

        if (do_quant) {
            const f32_vals = try decodeFloatTensorToF32(allocator, m.dtype, raw, elems);
            defer allocator.free(f32_vals);
            const rows = shape_u[0];
            const cols = shape_u[1];
            const row_bytes = try formats.serializedBytes(chosen_fmt, cols);
            const packed_len = std.math.mul(usize, rows, row_bytes) catch return error.InvalidShape;
            const packed_buf = try allocator.alloc(u8, packed_len);
            errdefer allocator.free(packed_buf);
            const deq_row = try allocator.alloc(f32, cols);
            defer allocator.free(deq_row);
            for (0..rows) |r| {
                const sr = f32_vals[r * cols .. (r + 1) * cols];
                const dr = packed_buf[r * row_bytes .. (r + 1) * row_bytes];
                _ = try formats.quantizeRow(chosen_fmt, sr, dr);
                if (r == 0) {
                    try formats.dequantizeRow(chosen_fmt, dr, deq_row);
                    const em = formats.computeErrorMetrics(sr, deq_row);
                    if (std.math.isFinite(em.snr_db) and em.snr_db < 900.0) {
                        snr_sum += em.snr_db;
                        snr_cnt += 1;
                    }
                }
            }
            const q_shape = [_]usize{ rows, row_bytes };
            try owned_bufs.ensureUnusedCapacity(allocator, 1);
            try sw.addTensor(m.name, "U8", &q_shape, packed_buf);
            owned_bufs.appendAssumeCapacity(packed_buf);
            rep.tensors_converted += 1;
            rep.dst_bytes +|= packed_buf.len;
        } else {
            const dt_s = dtypeToSafetensorsStr(m.dtype) orelse return error.InvalidDType;
            try sw.addTensor(m.name, dt_s, shape_u[0..m.ndim], raw);
            rep.tensors_copied += 1;
            rep.dst_bytes +|= raw.len;
        }
    }

    if (snr_cnt > 0) rep.avg_snr_db = snr_sum / @as(f64, @floatFromInt(snr_cnt));
    const bytes = try sw.toBytes(allocator);
    return .{ .bytes = bytes, .report = rep };
}
