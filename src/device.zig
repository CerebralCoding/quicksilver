//! Quicksilver Device, Queue, SharedEvent, and thread-safe PipelineCache over public Apple Metal.

const std = @import("std");
const types = @import("types.zig");
const Error = types.Error;
const MathMode = types.MathMode;

pub const c = @cImport({
    @cInclude("qs_metal.h");
});

pub const DeviceInfo = struct {
    name_buf: [128]u8 = @splat(0),
    name_len: usize = 0,
    max_buffer_length: u64 = 0,
    max_recommended_working_set_size: u64 = 0,
    max_threadgroup_memory_length: u32 = 0,
    max_threads_per_threadgroup: u32 = 0,
    language_version: u32 = 0,
    has_unified_memory: bool = false,
    supports_nax: bool = false,

    pub fn name(self: *const DeviceInfo) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn metalMajor(self: DeviceInfo) u16 {
        return @intCast(self.language_version >> 16);
    }

    pub fn metalMinor(self: DeviceInfo) u16 {
        return @intCast(self.language_version & 0xffff);
    }
};

pub fn lastError() []const u8 {
    const ptr = c.qs_metal_last_error();
    if (ptr == null) return "";
    return std.mem.span(ptr);
}

pub const Device = struct {
    raw: *anyopaque,
    info: DeviceInfo,

    pub fn initDefault() Error!Device {
        const raw = c.qs_device_default() orelse return Error.NoMetalDevice;
        var raw_info: c.QsDeviceInfo = undefined;
        if (c.qs_device_info(raw, &raw_info) != 0) {
            c.qs_device_release(raw);
            return Error.DeviceInfoFailed;
        }
        var info: DeviceInfo = .{
            .max_buffer_length = raw_info.max_buffer_length,
            .max_recommended_working_set_size = raw_info.max_recommended_working_set_size,
            .max_threadgroup_memory_length = raw_info.max_threadgroup_memory_length,
            .max_threads_per_threadgroup = raw_info.max_threads_per_threadgroup,
            .language_version = raw_info.language_version,
            .has_unified_memory = raw_info.has_unified_memory != 0,
            .supports_nax = raw_info.supports_nax != 0,
        };
        const c_name: [*:0]const u8 = @ptrCast(&raw_info.name);
        const span = std.mem.span(c_name);
        const n = @min(span.len, info.name_buf.len);
        @memcpy(info.name_buf[0..n], span[0..n]);
        info.name_len = n;
        return .{ .raw = raw, .info = info };
    }

    pub fn deinit(self: *Device) void {
        c.qs_device_release(self.raw);
    }

    pub fn createQueue(self: Device) Error!Queue {
        const raw = c.qs_queue_create(self.raw) orelse return Error.QueueCreateFailed;
        return .{ .raw = raw };
    }

    pub fn createSharedEvent(self: Device) Error!SharedEvent {
        const raw = c.qs_shared_event_create(self.raw) orelse return Error.SharedEventCreateFailed;
        return .{ .raw = raw, .owned = true };
    }

    pub fn compilePipeline(
        self: Device,
        source: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: MathMode,
    ) Error!Pipeline {
        var max_tg: u32 = 0;
        var simd_w: u32 = 0;
        const pso = c.qs_pipeline_compile(
            self.raw,
            source.ptr,
            source.len,
            fn_name_z.ptr,
            @intFromEnum(math_mode),
            &max_tg,
            &simd_w,
        ) orelse return Error.PipelineCompileFailed;
        return .{
            .raw = pso,
            .max_tg_threads = max_tg,
            .simd_width = simd_w,
        };
    }
};

pub const Queue = struct {
    raw: *anyopaque,

    pub fn deinit(self: *Queue) void {
        c.qs_queue_release(self.raw);
    }
};

pub const SharedEvent = struct {
    raw: *anyopaque,
    owned: bool,

    /// Bridge an external `id<MTLSharedEvent>` pointer (e.g., `HostGpu.event_metal` from stock `mlx-serve`).
    /// Does NOT take ownership or release the host event.
    pub fn fromExternal(mtl_shared_event_ptr: usize) Error!SharedEvent {
        if (mtl_shared_event_ptr == 0) return Error.SharedEventOpFailed;
        return .{
            .raw = @ptrFromInt(mtl_shared_event_ptr),
            .owned = false,
        };
    }

    pub fn deinit(self: *SharedEvent) void {
        if (self.owned) {
            c.qs_shared_event_release(self.raw);
        }
    }

    pub fn signaledValue(self: SharedEvent) u64 {
        return c.qs_shared_event_value(self.raw);
    }

    pub fn signalCpu(self: SharedEvent, value: u64) void {
        c.qs_shared_event_signal_cpu(self.raw, value);
    }
};

pub const Pipeline = struct {
    raw: *anyopaque,
    max_tg_threads: u32,
    simd_width: u32,

    pub fn deinit(self: *Pipeline) void {
        c.qs_pipeline_release(self.raw);
    }
};

/// Thread-safe in-memory PSO cache keyed by 64-bit Wyhash of (source, fn_name, math_mode).
pub const PipelineCache = struct {
    allocator: std.mem.Allocator,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    map: std.AutoHashMapUnmanaged(u64, Pipeline) = .{},

    pub fn init(allocator: std.mem.Allocator) PipelineCache {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *PipelineCache) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        var it = self.map.valueIterator();
        while (it.next()) |p| {
            p.deinit();
        }
        self.map.deinit(self.allocator);
    }

    pub fn hashKey(source: []const u8, fn_name: []const u8, math_mode: MathMode) u64 {
        var h = std.hash.Wyhash.init(0x5153_5053_4f31_0001); // "QSPSO1"
        h.update(source);
        h.update(&.{0xff});
        h.update(fn_name);
        h.update(&.{@intCast(@intFromEnum(math_mode))});
        return h.final();
    }

    pub fn getOrCompile(
        self: *PipelineCache,
        dev: Device,
        source: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: MathMode,
    ) Error!Pipeline {
        const key = hashKey(source, fn_name_z, math_mode);
        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            if (self.map.get(key)) |cached| return cached;
        }
        // Compile outside the lock so multi-threaded pre-warm doesn't serialize on lock.
        var compiled = try dev.compilePipeline(source, fn_name_z, math_mode);
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        const gop = self.map.getOrPut(self.allocator, key) catch {
            compiled.deinit();
            return Error.OutOfMemory;
        };
        if (gop.found_existing) {
            compiled.deinit();
            return gop.value_ptr.*;
        }
        gop.value_ptr.* = compiled;
        return compiled;
    }

    pub fn count(self: *PipelineCache) usize {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.map.count();
    }
};
