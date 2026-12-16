//! One borrowed weight matrix. Callers supply one row of scratch space.
const std = @import("std");
const fmt = @import("formats.zig");
const gguf = @import("gguf.zig");
const qs = @import("quicksilver");

pub const WeightPlan = struct {
    pub const Layout = union(enum) { f32_le, blocks: fmt.QuantFormat };
    layout: Layout,
    bytes: []const u8,
    width: usize,
    rows: usize,
    row_bytes: usize,

    pub fn init(layout: Layout, width: usize, bytes: []const u8) !WeightPlan {
        if (width == 0 or bytes.len == 0) return error.InvalidShape;
        const stride = switch (layout) {
            .f32_le => std.math.mul(usize, width, 4) catch return error.InvalidShape,
            .blocks => |f| try fmt.serializedBytes(f, width),
        };
        if (bytes.len % stride != 0) return error.InvalidShape;
        return .{ .layout = layout, .width = width, .bytes = bytes, .rows = bytes.len / stride, .row_bytes = stride };
    }

    pub fn fromGguf(file: *const gguf.GgufFile, name: []const u8) !WeightPlan {
        const m = file.getTensor(name) orelse return error.MissingTensor;
        if (m.n_dims == 0) return error.InvalidShape;
        const layout: Layout = if (m.ggml_type == .f32) .f32_le else .{ .blocks = m.ggml_type.toQuantFormat() orelse return error.UnsupportedFormat };
        return init(layout, std.math.cast(usize, m.dims[0]) orelse return error.InvalidShape, file.tensorBytes(name) orelse return error.InvalidShape);
    }

    pub fn fromSafetensors(file: *const qs.SafetensorsFile, name: []const u8) !WeightPlan {
        const m = file.getMeta(name) orelse return error.MissingTensor;
        if (m.ndim == 0) return error.InvalidShape;
        const layout: Layout = switch (m.dtype) {
            .float32 => .f32_le,
            .float16 => .{ .blocks = .fp16 },
            .bfloat16 => .{ .blocks = .bf16 },
            else => return error.AmbiguousFormat,
        };
        return init(layout, @intCast(m.shape[m.ndim - 1]), file.getBytes(name) orelse return error.InvalidShape);
    }

    fn unpack(self: WeightPlan, row: usize, tmp: []f32) ![]f32 {
        if (row >= self.rows or tmp.len < self.width) return error.InvalidShape;
        const src = self.bytes[row * self.row_bytes ..][0..self.row_bytes];
        const out = tmp[0..self.width];
        switch (self.layout) {
            .blocks => |f| try fmt.dequantizeRow(f, src, out),
            .f32_le => for (out, 0..) |*v, i| {
                v.* = @bitCast(std.mem.readInt(u32, src[4 * i ..][0..4], .little));
            },
        }
        return out;
    }

    pub fn bf16(self: WeightPlan, row: usize, dst: []u16, scratch: []f32) !void {
        if (dst.len != self.width) return error.InvalidShape;
        for (try self.unpack(row, scratch), dst) |v, *b| b.* = qs.f32ToBf16(v);
    }

    /// Symmetric groups with zero point 0 and nearest-even codes in [-127,127].
    pub fn int8(self: WeightPlan, row: usize, dst: []i8, group_size: usize, scales: []f32, scratch: []f32) !void {
        if (dst.len != self.width or group_size == 0 or scales.len != (self.width - 1) / group_size + 1) return error.InvalidShape;
        const values = try self.unpack(row, scratch);
        for (values) |v| if (!std.math.isFinite(v)) return error.NonFinite;
        for (scales, 0..) |*scale, g| {
            const start = g * group_size;
            const group = values[start..][0..@min(group_size, self.width - start)];
            var peak: f32 = 0;
            for (group) |v| peak = @max(peak, @abs(v));
            scale.* = if (peak == 0) 1 else @max(peak / 127, std.math.floatTrueMin(f32));
            for (group, 0..) |v, i| {
                const code = std.math.clamp(v / scale.*, -127, 127);
                const lower = @floor(code);
                const base: i16 = @intFromFloat(lower);
                const frac = code - lower;
                dst[start + i] = @intCast(if (frac > 0.5 or (frac == 0.5 and @mod(base, 2) != 0)) base + 1 else base);
            }
        }
    }
};
