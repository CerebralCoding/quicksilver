//! Zero-copy `mmap` Safetensors weight loader for Quicksilver (`Phase 4`).
//!
//! Maps `.safetensors` files directly via `mmap(PROT_READ, MAP_PRIVATE)` (16 KB page-aligned
//! on Apple Silicon) and exposes every tensor straight to `WrapCache.wrapTensor` with ZERO host
//! copies and ZERO intermediate allocations — cutting cold model load latency to OS page-table setup.

const std = @import("std");
const types = @import("types.zig");
const device = @import("device.zig");
const buffer = @import("buffer.zig");

const Allocator = std.mem.Allocator;
const Error = types.Error;
const DType = types.DType;
const Tensor = types.Tensor;

pub const MAX_HEADER_BYTES: usize = 64 * 1024 * 1024;

pub const TensorMeta = struct {
    name: []u8,
    dtype: DType,
    shape: [types.MAX_DIMS]i32 = @splat(0),
    ndim: u8 = 0,
    data_start: usize = 0,
    data_end: usize = 0,
};

fn parseDType(s: []const u8) Error!DType {
    if (std.mem.eql(u8, s, "BF16")) return .bfloat16;
    if (std.mem.eql(u8, s, "F32")) return .float32;
    if (std.mem.eql(u8, s, "F16")) return .float16;
    if (std.mem.eql(u8, s, "I32")) return .int32;
    if (std.mem.eql(u8, s, "U32")) return .uint32;
    if (std.mem.eql(u8, s, "I8")) return .int8;
    if (std.mem.eql(u8, s, "U8")) return .uint8;
    if (std.mem.eql(u8, s, "I16")) return .int16;
    if (std.mem.eql(u8, s, "U16")) return .uint16;
    if (std.mem.eql(u8, s, "I64")) return .int64;
    if (std.mem.eql(u8, s, "U64")) return .uint64;
    if (std.mem.eql(u8, s, "BOOL")) return .bool_;
    return Error.InvalidDType;
}

/// Memory-mapped `.safetensors` file (or in-memory buffer for unit tests).
pub const SafetensorsFile = struct {
    allocator: Allocator,
    data: []align(std.heap.page_size_min) const u8,
    is_mmap: bool,
    data_base_offset: usize,
    entries: std.StringHashMapUnmanaged(TensorMeta) = .empty,

    /// Parse safetensors header directly from an already-mapped or in-memory byte slice.
    pub fn parseBuffer(
        allocator: Allocator,
        buf: []align(std.heap.page_size_min) const u8,
        is_mmap: bool,
    ) Error!SafetensorsFile {
        if (buf.len < 8) return Error.InvalidShape;
        const header_len_u64 = std.mem.readInt(u64, buf[0..8], .little);
        if (header_len_u64 == 0 or header_len_u64 > MAX_HEADER_BYTES) return Error.InvalidShape;
        const header_len: usize = std.math.cast(usize, header_len_u64) orelse return Error.InvalidShape;
        const data_base = std.math.add(usize, 8, header_len) catch return Error.InvalidShape;
        if (data_base > buf.len) return Error.InvalidShape;
        const payload_len = buf.len - data_base;

        const header_json = buf[8..data_base];
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, header_json, .{}) catch return Error.InvalidShape;
        defer parsed.deinit();

        if (parsed.value != .object) return Error.InvalidShape;

        var self: SafetensorsFile = .{
            .allocator = allocator,
            .data = buf,
            .is_mmap = is_mmap,
            .data_base_offset = data_base,
        };
        errdefer self.deinitEntriesOnly();

        var it = parsed.value.object.iterator();
        while (it.next()) |kv| {
            const key = kv.key_ptr.*;
            if (std.mem.eql(u8, key, "__metadata__")) continue;
            if (kv.value_ptr.* != .object) return Error.InvalidShape;
            const obj = kv.value_ptr.object;

            const dt_val = obj.get("dtype") orelse return Error.InvalidDType;
            if (dt_val != .string) return Error.InvalidDType;
            const dt = try parseDType(dt_val.string);

            const sh_val = obj.get("shape") orelse return Error.InvalidShape;
            if (sh_val != .array) return Error.InvalidShape;
            if (sh_val.array.items.len > types.MAX_DIMS) return Error.InvalidShape;

            var meta: TensorMeta = .{
                .name = undefined,
                .dtype = dt,
                .ndim = @intCast(sh_val.array.items.len),
            };
            var elem_count: usize = 1;
            for (sh_val.array.items, 0..) |dim_v, i| {
                if (dim_v != .integer or dim_v.integer < 0) return Error.InvalidShape;
                const d_i32 = std.math.cast(i32, dim_v.integer) orelse return Error.InvalidShape;
                meta.shape[i] = d_i32;
                elem_count = std.math.mul(usize, elem_count, @intCast(d_i32)) catch return Error.InvalidShape;
            }

            const off_val = obj.get("data_offsets") orelse return Error.InvalidShape;
            if (off_val != .array or off_val.array.items.len != 2) return Error.InvalidShape;
            const o0 = off_val.array.items[0];
            const o1 = off_val.array.items[1];
            if (o0 != .integer or o1 != .integer or o0.integer < 0 or o1.integer < o0.integer) return Error.InvalidShape;
            const start = std.math.cast(usize, o0.integer) orelse return Error.InvalidShape;
            const end = std.math.cast(usize, o1.integer) orelse return Error.InvalidShape;
            if (end > payload_len) return Error.InvalidShape;

            const expected_bytes = std.math.mul(usize, elem_count, dt.byteSize()) catch return Error.InvalidShape;
            if (end - start != expected_bytes) return Error.InvalidShape;

            meta.data_start = start;
            meta.data_end = end;
            meta.name = allocator.dupe(u8, key) catch return Error.OutOfMemory;
            errdefer allocator.free(meta.name);

            self.entries.put(allocator, meta.name, meta) catch return Error.OutOfMemory;
        }
        return self;
    }

    /// Open and `mmap(PROT_READ, MAP_PRIVATE)` a `.safetensors` file on disk with zero copy.
    pub fn open(allocator: Allocator, path: []const u8) Error!SafetensorsFile {
        const path_z = allocator.dupeSentinel(u8, path, 0) catch return Error.OutOfMemory;
        defer allocator.free(path_z);

        const fd = std.posix.openatZ(std.posix.AT.FDCWD, path_z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0) catch return Error.BufferWrapFailed;
        defer _ = std.c.close(fd);

        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return Error.BufferWrapFailed;
        // Verify regular file before calling mmap (directories/pipes return EINVAL -> panic).
        if ((st.mode & std.c.S.IFMT) != std.c.S.IFREG) return Error.InvalidShape;
        if (st.size < 8) return Error.InvalidShape;
        const file_len: usize = std.math.cast(usize, st.size) orelse return Error.InvalidShape;

        const mapped = std.posix.mmap(
            null,
            file_len,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            fd,
            0,
        ) catch return Error.BufferWrapFailed;
        errdefer std.posix.munmap(mapped);

        return parseBuffer(allocator, mapped, true);
    }

    fn deinitEntriesOnly(self: *SafetensorsFile) void {
        var it = self.entries.valueIterator();
        while (it.next()) |m| self.allocator.free(m.name);
        self.entries.deinit(self.allocator);
        self.entries = .empty;
    }

    /// Evict any `WrapCache` entries referencing this mapping (when `wraps != null`) and `munmap`.
    pub fn deinit(self: *SafetensorsFile, wraps: ?*buffer.WrapCache) void {
        if (wraps) |w| {
            if (self.data.len > 0) {
                w.invalidateRange(@ptrCast(self.data.ptr), self.data.len);
            }
        }
        self.deinitEntriesOnly();
        if (self.is_mmap and self.data.len > 0) {
            std.posix.munmap(self.data);
        }
        self.data = &.{};
        self.is_mmap = false;
    }

    pub fn tensorCount(self: *const SafetensorsFile) usize {
        return self.entries.count();
    }

    pub fn getMeta(self: *const SafetensorsFile, name: []const u8) ?TensorMeta {
        return self.entries.get(name);
    }

    pub fn getBytes(self: *const SafetensorsFile, name: []const u8) ?[]const u8 {
        const m = self.entries.get(name) orelse return null;
        const s = self.data_base_offset + m.data_start;
        const e = self.data_base_offset + m.data_end;
        return self.data[s..e];
    }

    /// Wrap tensor directly into a zero-copy GPU `Tensor` via `WrapCache` (0 host bytes copied!).
    pub fn getGpuTensor(
        self: *const SafetensorsFile,
        dev: device.Device,
        wraps: *buffer.WrapCache,
        name: []const u8,
    ) Error!Tensor {
        const m = self.entries.get(name) orelse return Error.FunctionNotFound;
        const raw_bytes = self.data[self.data_base_offset + m.data_start .. self.data_base_offset + m.data_end];
        if (raw_bytes.len == 0) {
            return Tensor.initContiguous(null, 0, null, m.shape[0..m.ndim], m.dtype);
        }
        return wraps.wrapTensor(dev, @ptrCast(raw_bytes.ptr), m.shape[0..m.ndim], m.dtype);
    }
};
