//! Quicksilver Metal Buffer management + 16 KB page-aligned zero-copy WrapCache.

const std = @import("std");
const types = @import("types.zig");
const device = @import("device.zig");
const c = device.c;
const Error = types.Error;
const Tensor = types.Tensor;
const DType = types.DType;

/// Owned `MTLResourceStorageModeShared` buffer.
pub const Buffer = struct {
    raw: *anyopaque,
    ptr: [*]u8,
    len: usize,

    pub fn alloc(dev: device.Device, length: usize) Error!Buffer {
        const actual_len = if (length == 0) 16 else length;
        const raw = c.qs_buffer_alloc(dev.raw, actual_len) orelse return Error.BufferAllocFailed;
        const contents = c.qs_buffer_contents(raw) orelse {
            c.qs_buffer_release(raw);
            return Error.BufferAllocFailed;
        };
        return .{
            .raw = raw,
            .ptr = @ptrCast(contents),
            .len = c.qs_buffer_length(raw),
        };
    }

    pub fn deinit(self: *Buffer) void {
        c.qs_buffer_release(self.raw);
        self.len = 0;
    }

    /// Increment the Objective-C retain count (for handing to an external managed destructor such as
    /// `mlx_array_new_data_managed_payload`). Caller must pair with `releaseRaw`.
    pub fn retainRaw(self: Buffer) ?*anyopaque {
        return c.qs_buffer_retain(self.raw);
    }

    pub fn releaseRaw(raw: ?*anyopaque) void {
        if (raw) |r| c.qs_buffer_release(r);
    }

    pub fn bytes(self: Buffer) []u8 {
        return self.ptr[0..self.len];
    }

    pub fn sliceAs(self: Buffer, comptime T: type, count: usize) []T {
        const p: [*]T = @ptrCast(@alignCast(self.ptr));
        return p[0..count];
    }

    pub fn asTensor(self: Buffer, dims: []const i32, dtype: DType) Error!Tensor {
        const t = try Tensor.initContiguous(self.raw, 0, self.ptr, dims, dtype);
        if (t.nbytes() > self.len) return Error.InvalidShape;
        return t;
    }
};

pub const WrapKey = struct {
    page_base: usize,
    page_len: usize,
};

pub const WrappedView = struct {
    mtl_buf: *anyopaque,
    byte_offset: usize,
};

/// Thread-safe zero-copy cache wrapping external unified-memory allocations (e.g., MLX weight tensors,
/// KV pools, mmap tables) into 16 KB page-aligned `id<MTLBuffer>` objects via `newBufferWithBytesNoCopy:`.
///
/// Safety rules:
/// - External memory MUST remain live while wrapped and in-flight on the GPU.
/// - Call `invalidateRange(ptr)` before freeing/resizing a dynamic external buffer (such as a KV pool).
/// - For small metadata (`<= 4096 B`), prefer `Tensor.initInline` (`setBytes`) to avoid wrapping small
///   non-page-aligned heap allocations near guard pages.
pub const WrapCache = struct {
    allocator: std.mem.Allocator,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    map: std.AutoHashMapUnmanaged(WrapKey, *anyopaque) = .{},

    pub fn init(allocator: std.mem.Allocator) WrapCache {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *WrapCache) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        var it = self.map.valueIterator();
        while (it.next()) |buf_ptr| {
            c.qs_buffer_release(buf_ptr.*);
        }
        self.map.deinit(self.allocator);
    }

    pub fn computePageBounds(ptr_addr: usize, nbytes: usize) struct { base: usize, off: usize, len: usize } {
        const base = types.alignDown(ptr_addr, types.APPLE_PAGE_SIZE);
        const off = ptr_addr - base;
        const end = types.alignUp(ptr_addr + @max(nbytes, 1), types.APPLE_PAGE_SIZE);
        return .{ .base = base, .off = off, .len = end - base };
    }

    pub fn wrapExternal(
        self: *WrapCache,
        dev: device.Device,
        data_ptr: *const anyopaque,
        nbytes: usize,
    ) Error!WrappedView {
        const bounds = computePageBounds(@intFromPtr(data_ptr), nbytes);
        const key: WrapKey = .{ .page_base = bounds.base, .page_len = bounds.len };

        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);

        if (self.map.get(key)) |existing| {
            return .{ .mtl_buf = existing, .byte_offset = bounds.off };
        }
        const wrapped = c.qs_buffer_wrap_nocopy(
            dev.raw,
            @ptrFromInt(bounds.base),
            bounds.len,
        ) orelse return Error.BufferWrapFailed;
        self.map.put(self.allocator, key, wrapped) catch {
            c.qs_buffer_release(wrapped);
            return Error.OutOfMemory;
        };
        return .{ .mtl_buf = wrapped, .byte_offset = bounds.off };
    }

    /// Wrap an external contiguous tensor (automatically using `setBytes` inline path if `nbytes <= 4096`).
    pub fn wrapTensor(
        self: *WrapCache,
        dev: device.Device,
        data_ptr: *const anyopaque,
        dims: []const i32,
        dtype: DType,
    ) Error!Tensor {
        var t = try Tensor.initContiguous(null, 0, null, dims, dtype);
        const nb = t.nbytes();
        if (nb <= types.MAX_INLINE_BYTES) {
            t.inline_ptr = data_ptr;
            return t;
        }
        const view = try self.wrapExternal(dev, data_ptr, nb);
        t.mtl_buf = view.mtl_buf;
        t.byte_offset = view.byte_offset;
        t.host_ptr = @ptrCast(@constCast(data_ptr));
        return t;
    }

    /// Invalidate and release any cached `MTLBuffer` whose page range covers `ptr`.
    /// Must be called after GPU completion and before freeing/reallocating a dynamic pool.
    pub fn invalidatePtr(self: *WrapCache, ptr: *const anyopaque) void {
        const addr = @intFromPtr(ptr);
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        var to_remove: [64]WrapKey = undefined;
        var n_rem: usize = 0;
        var it = self.map.iterator();
        while (it.next()) |ent| {
            const k = ent.key_ptr.*;
            if (addr >= k.page_base and addr < k.page_base + k.page_len) {
                if (n_rem < to_remove.len) {
                    to_remove[n_rem] = k;
                    n_rem += 1;
                }
            }
        }
        for (to_remove[0..n_rem]) |k| {
            if (self.map.fetchRemove(k)) |kv| {
                c.qs_buffer_release(kv.value);
            }
        }
    }

    pub fn count(self: *WrapCache) usize {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.map.count();
    }
};
