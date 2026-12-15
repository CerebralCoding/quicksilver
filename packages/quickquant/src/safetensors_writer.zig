//! Deterministic Safetensors v1 binary writer for `quick-quant`.
//!
//! Produces bit-exact, reproducible `.safetensors` files compatible with HuggingFace Safetensors v1
//! and `quicksilver.SafetensorsFile.parseBuffer`:
//! - Lexicographically sorted `"__metadata__"` and tensor entries (100% deterministic SHA-256)
//! - RFC 8259 compliant JSON string escaping
//! - Overflow-checked `prod(shape) * dtype_byte_size == data.len` validation
//! - Duplicate tensor name rejection

const std = @import("std");

const Allocator = std.mem.Allocator;

pub const MAX_HEADER_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_SHAPE_DIMS: usize = 8;

pub const SafetensorsWriterError = error{
    InvalidDType,
    InvalidShape,
    ReservedTensorName,
    DuplicateTensor,
    TensorSizeMismatch,
    HeaderTooLarge,
    Overflow,
    OutOfMemory,
};

/// Return the element byte size for a standard Safetensors v1 dtype string.
pub fn dtypeByteSize(dtype_str: []const u8) ?usize {
    if (std.mem.eql(u8, dtype_str, "BOOL")) return 1;
    if (std.mem.eql(u8, dtype_str, "U8") or std.mem.eql(u8, dtype_str, "I8")) return 1;
    if (std.mem.eql(u8, dtype_str, "F8_E4M3") or std.mem.eql(u8, dtype_str, "F8_E5M2")) return 1;
    if (std.mem.eql(u8, dtype_str, "U16") or std.mem.eql(u8, dtype_str, "I16")) return 2;
    if (std.mem.eql(u8, dtype_str, "F16") or std.mem.eql(u8, dtype_str, "BF16")) return 2;
    if (std.mem.eql(u8, dtype_str, "U32") or std.mem.eql(u8, dtype_str, "I32") or std.mem.eql(u8, dtype_str, "F32")) return 4;
    if (std.mem.eql(u8, dtype_str, "U64") or std.mem.eql(u8, dtype_str, "I64") or std.mem.eql(u8, dtype_str, "F64")) return 8;
    return null;
}

/// Write a JSON-escaped quoted string (RFC 8259).
pub fn writeJsonString(w: *std.Io.Writer, s: []const u8) std.Io.Writer.Error!void {
    try w.writeByte('"');
    for (s) |ch| {
        switch (ch) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            0x08 => try w.writeAll("\\b"),
            0x0c => try w.writeAll("\\f"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            0x00...0x07, 0x0b, 0x0e...0x1f => try w.print("\\u00{x:0>2}", .{ch}),
            else => try w.writeByte(ch),
        }
    }
    try w.writeByte('"');
}

const MetadataItem = struct {
    key: []u8,
    value: []u8,
};

const TensorItem = struct {
    name: []u8,
    dtype_str: []u8,
    shape: []usize,
    data: []const u8,
};

fn lessThanMetadataIndex(items: []const MetadataItem, a: usize, b: usize) bool {
    return std.mem.order(u8, items[a].key, items[b].key) == .lt;
}

fn lessThanTensorIndex(items: []const TensorItem, a: usize, b: usize) bool {
    return std.mem.order(u8, items[a].name, items[b].name) == .lt;
}

/// Deterministic Safetensors v1 builder and serializer.
pub const SafetensorsWriter = struct {
    allocator: Allocator,
    metadata: std.ArrayListUnmanaged(MetadataItem) = .empty,
    tensors: std.ArrayListUnmanaged(TensorItem) = .empty,

    pub fn init(allocator: Allocator) SafetensorsWriter {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *SafetensorsWriter) void {
        for (self.metadata.items) |m| {
            self.allocator.free(m.key);
            self.allocator.free(m.value);
        }
        self.metadata.deinit(self.allocator);

        for (self.tensors.items) |t| {
            self.allocator.free(t.name);
            self.allocator.free(t.dtype_str);
            self.allocator.free(t.shape);
        }
        self.tensors.deinit(self.allocator);
    }

    /// Add or update a string key/value pair under `"__metadata__"`.
    pub fn addMetadata(self: *SafetensorsWriter, key: []const u8, value: []const u8) SafetensorsWriterError!void {
        for (self.metadata.items) |*existing| {
            if (std.mem.eql(u8, existing.key, key)) {
                const new_val = self.allocator.dupe(u8, value) catch return error.OutOfMemory;
                self.allocator.free(existing.value);
                existing.value = new_val;
                return;
            }
        }
        const owned_key = self.allocator.dupe(u8, key) catch return error.OutOfMemory;
        errdefer self.allocator.free(owned_key);
        const owned_val = self.allocator.dupe(u8, value) catch return error.OutOfMemory;
        errdefer self.allocator.free(owned_val);

        self.metadata.append(self.allocator, .{
            .key = owned_key,
            .value = owned_val,
        }) catch return error.OutOfMemory;
    }

    /// Add a tensor entry. Validates dtype, shape bounds, overflow-checked byte length, and uniqueness.
    /// `data` is borrowed (zero-copy) and must remain valid until `toBytes` / `writeToFile` completes.
    pub fn addTensor(
        self: *SafetensorsWriter,
        name: []const u8,
        dtype_str: []const u8,
        shape: []const usize,
        data: []const u8,
    ) SafetensorsWriterError!void {
        if (std.mem.eql(u8, name, "__metadata__")) return error.ReservedTensorName;
        if (shape.len > MAX_SHAPE_DIMS) return error.InvalidShape;

        for (self.tensors.items) |existing| {
            if (std.mem.eql(u8, existing.name, name)) return error.DuplicateTensor;
        }

        const elem_bytes = dtypeByteSize(dtype_str) orelse return error.InvalidDType;
        var elem_count: usize = 1;
        for (shape) |dim_v| {
            elem_count = std.math.mul(usize, elem_count, dim_v) catch return error.Overflow;
        }
        const expected_bytes = std.math.mul(usize, elem_count, elem_bytes) catch return error.Overflow;
        if (data.len != expected_bytes) return error.TensorSizeMismatch;

        const owned_name = self.allocator.dupe(u8, name) catch return error.OutOfMemory;
        errdefer self.allocator.free(owned_name);
        const owned_dtype = self.allocator.dupe(u8, dtype_str) catch return error.OutOfMemory;
        errdefer self.allocator.free(owned_dtype);
        const owned_shape = self.allocator.dupe(usize, shape) catch return error.OutOfMemory;
        errdefer self.allocator.free(owned_shape);

        self.tensors.append(self.allocator, .{
            .name = owned_name,
            .dtype_str = owned_dtype,
            .shape = owned_shape,
            .data = data,
        }) catch return error.OutOfMemory;
    }

    pub fn tensorCount(self: *const SafetensorsWriter) usize {
        return self.tensors.items.len;
    }

    /// Serialize into a deterministic Safetensors v1 byte buffer (`u64 LE header_len` + JSON + data).
    pub fn toBytes(self: *const SafetensorsWriter, allocator: Allocator) ![]u8 {
        // 1. Deterministically sort metadata keys and tensor names lexicographically.
        const meta_order = try allocator.alloc(usize, self.metadata.items.len);
        defer allocator.free(meta_order);
        for (meta_order, 0..) |*slot, idx| slot.* = idx;
        std.mem.sort(usize, meta_order, @as([]const MetadataItem, self.metadata.items), lessThanMetadataIndex);

        const tensor_order = try allocator.alloc(usize, self.tensors.items.len);
        defer allocator.free(tensor_order);
        for (tensor_order, 0..) |*slot, idx| slot.* = idx;
        std.mem.sort(usize, tensor_order, @as([]const TensorItem, self.tensors.items), lessThanTensorIndex);

        // 2. Build compact, properly escaped JSON header.
        var header_aw: std.Io.Writer.Allocating = .init(allocator);
        defer header_aw.deinit();
        const w = &header_aw.writer;

        try w.writeByte('{');
        var need_comma = false;

        if (meta_order.len > 0) {
            try w.writeAll("\"__metadata__\":{");
            for (meta_order, 0..) |m_idx, pos| {
                if (pos > 0) try w.writeByte(',');
                const m = self.metadata.items[m_idx];
                try writeJsonString(w, m.key);
                try w.writeByte(':');
                try writeJsonString(w, m.value);
            }
            try w.writeByte('}');
            need_comma = true;
        }

        var data_cursor: usize = 0;
        for (tensor_order) |t_idx| {
            const t = self.tensors.items[t_idx];
            const data_start = data_cursor;
            const data_end = std.math.add(usize, data_start, t.data.len) catch return error.Overflow;
            data_cursor = data_end;

            if (need_comma) try w.writeByte(',');
            need_comma = true;

            try writeJsonString(w, t.name);
            try w.writeAll(":{\"dtype\":");
            try writeJsonString(w, t.dtype_str);
            try w.writeAll(",\"shape\":[");
            for (t.shape, 0..) |dim_v, d_pos| {
                if (d_pos > 0) try w.writeByte(',');
                try w.print("{d}", .{dim_v});
            }
            try w.print("],\"data_offsets\":[{d},{d}]}}", .{ data_start, data_end });
        }
        try w.writeByte('}');

        const header_bytes = header_aw.written();
        if (header_bytes.len == 0 or header_bytes.len > MAX_HEADER_BYTES) return error.HeaderTooLarge;

        // 3. Allocate exact output buffer: 8-byte LE header_len + JSON header + contiguous payloads.
        const prefix_len = std.math.add(usize, 8, header_bytes.len) catch return error.Overflow;
        const total_len = std.math.add(usize, prefix_len, data_cursor) catch return error.Overflow;

        const out = try allocator.alloc(u8, total_len);
        errdefer allocator.free(out);

        std.mem.writeInt(u64, out[0..8], @intCast(header_bytes.len), .little);
        @memcpy(out[8..prefix_len], header_bytes);

        var out_cursor = prefix_len;
        for (tensor_order) |t_idx| {
            const t = self.tensors.items[t_idx];
            @memcpy(out[out_cursor .. out_cursor + t.data.len], t.data);
            out_cursor += t.data.len;
        }

        return out;
    }

    /// Serialize and write a Safetensors v1 file to disk via `std.Io`.
    pub fn writeToFile(self: *const SafetensorsWriter, allocator: Allocator, io: std.Io, path: []const u8) !void {
        const bytes = try self.toBytes(allocator);
        defer allocator.free(bytes);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bytes });
    }
};
