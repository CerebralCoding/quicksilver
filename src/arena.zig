//! Static bump-pointer scratch Arena backed by a single `MTLResourceStorageModeShared` buffer.
//! Zero per-step `malloc`/free overhead during steady-state LLM decode.

const std = @import("std");
const types = @import("types.zig");
const device = @import("device.zig");
const buffer = @import("buffer.zig");
const Error = types.Error;
const Tensor = types.Tensor;
const DType = types.DType;

/// 256-byte sub-allocation alignment satisfies Metal buffer offset alignment, Apple Silicon cachelines,
/// and 16-byte SIMD vector load requirements simultaneously.
pub const ARENA_ALIGN: usize = 256;

pub const ArenaMark = struct {
    offset: usize,
};

pub const Arena = struct {
    buf: buffer.Buffer,
    offset: usize = 0,
    high_water: usize = 0,

    pub fn init(dev: device.Device, capacity_bytes: usize) Error!Arena {
        const cap = types.alignUp(@max(capacity_bytes, types.APPLE_PAGE_SIZE), types.APPLE_PAGE_SIZE);
        const buf = try buffer.Buffer.alloc(dev, cap);
        return .{ .buf = buf };
    }

    pub fn deinit(self: *Arena) void {
        self.buf.deinit();
        self.offset = 0;
    }

    pub fn capacity(self: Arena) usize {
        return self.buf.len;
    }

    pub fn used(self: Arena) usize {
        return self.offset;
    }

    pub fn mark(self: Arena) ArenaMark {
        return .{ .offset = self.offset };
    }

    pub fn restore(self: *Arena, m: ArenaMark) void {
        std.debug.assert(m.offset <= self.offset);
        self.offset = m.offset;
    }

    pub fn reset(self: *Arena) void {
        self.offset = 0;
    }

    /// Allocate `nbytes` aligned to `ARENA_ALIGN` (256 B) inside the static Metal buffer.
    pub fn allocBytes(self: *Arena, nbytes: usize) Error!struct { byte_offset: usize, host_ptr: [*]u8 } {
        const start = types.alignUp(self.offset, ARENA_ALIGN);
        const size = @max(nbytes, 16);
        const end = start + size;
        if (end > self.buf.len) return Error.ArenaOutOfMemory;
        self.offset = end;
        if (end > self.high_water) self.high_water = end;
        return .{
            .byte_offset = start,
            .host_ptr = self.buf.ptr + start,
        };
    }

    /// Allocate a contiguous tensor inside the scratch arena.
    pub fn allocTensor(self: *Arena, dims: []const i32, dtype: DType) Error!Tensor {
        var t = try Tensor.initContiguous(self.buf.raw, 0, null, dims, dtype);
        const slice = try self.allocBytes(t.nbytes());
        t.byte_offset = slice.byte_offset;
        t.host_ptr = slice.host_ptr;
        return t;
    }
};
