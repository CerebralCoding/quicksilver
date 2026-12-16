//! Quicksilver Backend-Agnostic Device, Stream (Queue), Event (SharedEvent), and PipelineCache.
//! Routes 100% of GPU calls through `backend.VTable` (Apple Metal today; pluggable CUDA & ROCm/HIP).

const std = @import("std");
const types = @import("types.zig");
const hal = @import("backend/backend.zig");
const Error = types.Error;
const MathMode = types.MathMode;

pub const BackendKind = hal.BackendKind;
pub const MatrixAccel = hal.MatrixAccel;
pub const MemoryDomain = hal.MemoryDomain;
pub const KernelLanguage = hal.KernelLanguage;
pub const KernelBundle = hal.KernelBundle;
pub const DeviceInfo = hal.DeviceInfo;

pub fn lastError() []const u8 {
    return hal.defaultVTable().lastError();
}

pub fn lastErrorFor(vt: *const hal.VTable) []const u8 {
    return vt.lastError();
}

pub const Device = struct {
    vt: *const hal.VTable,
    raw: *anyopaque,
    info: DeviceInfo,

    pub fn initDefault() Error!Device {
        return initWithVTable(hal.defaultVTable());
    }

    pub fn initBackend(kind: BackendKind) Error!Device {
        return initWithVTable(hal.getVTable(kind));
    }

    pub fn initWithVTable(vt: *const hal.VTable) Error!Device {
        if (vt.kind == .metal) {
            hal.metal.registerPrecompiledLibraries();
        }
        var info: DeviceInfo = .{};
        const raw = try vt.deviceInitDefault(&info);
        return .{ .vt = vt, .raw = raw, .info = info };
    }

    pub fn deinit(self: *Device) void {
        self.vt.deviceRelease(self.raw);
    }

    pub fn createStream(self: Device) Error!Stream {
        const raw = try self.vt.streamCreate(self.raw);
        return .{ .vt = self.vt, .raw = raw };
    }

    /// Alias for `createStream` (Metal queue naming convenience).
    pub fn createQueue(self: Device) Error!Stream {
        return self.createStream();
    }

    pub fn createEvent(self: Device) Error!Event {
        const raw = try self.vt.eventCreate(self.raw);
        return .{ .vt = self.vt, .raw = raw, .owned = true };
    }

    /// Alias for `createEvent` (Metal SharedEvent naming convenience).
    pub fn createSharedEvent(self: Device) Error!Event {
        return self.createEvent();
    }

    pub fn compileKernel(
        self: Device,
        lang: KernelLanguage,
        source: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: MathMode,
    ) Error!Pipeline {
        const ck = try self.vt.kernelCompile(self.raw, lang, source, fn_name_z, math_mode);
        return .{
            .vt = self.vt,
            .raw = ck.raw,
            .max_tg_threads = ck.max_threads_per_block,
            .simd_width = ck.warp_size,
        };
    }

    pub fn compileBundle(self: Device, bundle: KernelBundle) Error!Pipeline {
        const target = bundle.sourceFor(self.vt.kind) orelse return Error.UnsupportedOperation;
        return self.compileKernel(target.lang, target.src, bundle.fn_name_z, bundle.math_mode);
    }

    /// Metal convenience wrapper compiling an MSL source string directly.
    pub fn compilePipeline(
        self: Device,
        source: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: MathMode,
    ) Error!Pipeline {
        return self.compileKernel(.msl, source, fn_name_z, math_mode);
    }
};

pub const Stream = struct {
    vt: *const hal.VTable,
    raw: *anyopaque,

    pub fn deinit(self: *Stream) void {
        self.vt.streamRelease(self.raw);
    }
};

pub const Queue = Stream;

pub const Event = struct {
    vt: *const hal.VTable,
    raw: *anyopaque,
    owned: bool,

    /// Bridge an external native event handle (e.g., `HostGpu.event_metal` `id<MTLSharedEvent>` on stock
    /// `mlx-serve`, or an external `CUevent` / `hipEvent_t`). Does NOT take ownership.
    pub fn fromExternal(mtl_or_native_event_ptr: usize) Error!Event {
        return fromExternalWithVTable(hal.defaultVTable(), mtl_or_native_event_ptr);
    }

    pub fn fromExternalWithVTable(vt: *const hal.VTable, ptr: usize) Error!Event {
        if (ptr == 0) return Error.SharedEventOpFailed;
        return .{
            .vt = vt,
            .raw = @ptrFromInt(ptr),
            .owned = false,
        };
    }

    pub fn deinit(self: *Event) void {
        if (self.owned) {
            self.vt.eventRelease(self.raw);
        }
    }

    pub fn signaledValue(self: Event) u64 {
        return self.vt.eventValue(self.raw);
    }

    pub fn signalCpu(self: Event, value: u64) void {
        self.vt.eventSignalCpu(self.raw, value);
    }
};

pub const SharedEvent = Event;

pub const Pipeline = struct {
    vt: *const hal.VTable,
    raw: *anyopaque,
    max_tg_threads: u32,
    simd_width: u32,

    pub fn deinit(self: *Pipeline) void {
        self.vt.kernelRelease(self.raw);
    }
};

/// Thread-safe in-memory kernel/PSO cache with a lock-free 2-way set-associative fast table.
/// - Built-in `@embedFile` / `KernelBundle` shaders use `getOrCompileStatic` / `getOrCompileBundle`,
///   keyed by `(backend, lang, math_mode, source.ptr, source.len, fn_name)` (~40 bytes hashed instead
///   of 45-215 KiB per op) with lock-free atomic fast-table hits (~3-5 ns, zero mutex lock).
/// - Dynamic / heap-allocated shader sources (`getOrCompile` / `getOrCompileLang`, e.g. `custom_kernel`)
///   hash full source bytes via `hashKey` so freed/reused heap buffers never alias, while still
///   benefiting from lock-free fast-table hits.
pub const PipelineCache = struct {
    const FAST_SETS: usize = 512;
    const FAST_MASK: usize = FAST_SETS - 1;

    const CacheEntry = struct {
        key: u64,
        pipe: Pipeline,
    };

    const FastSet = struct {
        w0: std.atomic.Value(usize) = .init(0),
        w1: std.atomic.Value(usize) = .init(0),
    };

    allocator: std.mem.Allocator,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    map: std.AutoHashMapUnmanaged(u64, *CacheEntry) = .{},
    fast_sets: [FAST_SETS]FastSet = @splat(.{}),

    pub fn init(allocator: std.mem.Allocator) PipelineCache {
        hal.metal.registerPrecompiledLibraries();
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *PipelineCache) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        for (&self.fast_sets) |*set| {
            set.w0.store(0, .monotonic);
            set.w1.store(0, .monotonic);
        }
        var it = self.map.valueIterator();
        while (it.next()) |entry_ptr| {
            const entry = entry_ptr.*;
            entry.pipe.deinit();
            self.allocator.destroy(entry);
        }
        self.map.deinit(self.allocator);
        _ = std.c.pthread_mutex_unlock(&self.mu);
        _ = std.c.pthread_mutex_destroy(&self.mu);
    }

    pub fn hashKey(kind: BackendKind, lang: KernelLanguage, source: []const u8, fn_name: []const u8, math_mode: MathMode) u64 {
        var h = std.hash.Wyhash.init(0x5153_5053_4f32_0001); // "QSPSO2"
        h.update(&.{ @intFromEnum(kind), @intFromEnum(lang), @intCast(@intFromEnum(math_mode)) });
        const src_len: u64 = source.len;
        h.update(std.mem.asBytes(&src_len));
        h.update(source);
        const fn_len: u64 = fn_name.len;
        h.update(std.mem.asBytes(&fn_len));
        h.update(fn_name);
        return h.final();
    }

    /// Fast O(fn_name.len) key for immutable static / `@embedFile` shader sources.
    /// Hashes `(kind, lang, math_mode, source.ptr, source.len, fn_name)` instead of scanning
    /// 45-215 KiB of shader text on every op dispatch.
    pub fn hashStaticKey(
        kind: BackendKind,
        lang: KernelLanguage,
        source: []const u8,
        fn_name: []const u8,
        math_mode: MathMode,
    ) u64 {
        var h = std.hash.Wyhash.init(0x5153_5053_4f53_0001); // "QSPSOS" (disjoint from "QSPSO2")
        const meta: [3]u8 = .{ @intFromEnum(kind), @intFromEnum(lang), @intCast(@intFromEnum(math_mode)) };
        h.update(&meta);
        const src_id: [2]u64 = .{
            @as(u64, @intFromPtr(source.ptr)),
            @as(u64, source.len),
        };
        h.update(std.mem.asBytes(&src_id));
        const fn_len: u64 = fn_name.len;
        h.update(std.mem.asBytes(&fn_len));
        h.update(fn_name);
        return h.final();
    }

    inline fn fastLookup(self: *const PipelineCache, key: u64) ?Pipeline {
        const set_idx: usize = @intCast(key & FAST_MASK);
        const set = &self.fast_sets[set_idx];
        const p0 = set.w0.load(.acquire);
        if (p0 != 0) {
            const e0: *const CacheEntry = @ptrFromInt(p0);
            if (e0.key == key) return e0.pipe;
        }
        const p1 = set.w1.load(.acquire);
        if (p1 != 0) {
            const e1: *const CacheEntry = @ptrFromInt(p1);
            if (e1.key == key) return e1.pipe;
        }
        return null;
    }

    inline fn fastInsertLocked(self: *PipelineCache, key: u64, entry: *const CacheEntry) void {
        const set_idx: usize = @intCast(key & FAST_MASK);
        const set = &self.fast_sets[set_idx];
        const addr = @intFromPtr(entry);
        const cur0 = set.w0.load(.monotonic);
        if (cur0 == addr) return;
        if (cur0 == 0) {
            set.w0.store(addr, .release);
            return;
        }
        const cur1 = set.w1.load(.monotonic);
        if (cur1 == addr) return;
        if (cur1 == 0) {
            set.w1.store(addr, .release);
            return;
        }
        // Shift way 0 -> way 1 before updating way 0 so concurrent readers searching for cur0
        // still hit in way 1 if they race with the way 0 store. Entries remain immutable until deinit.
        set.w1.store(cur0, .release);
        set.w0.store(addr, .release);
    }

    fn getOrCompileByKey(
        self: *PipelineCache,
        dev: Device,
        key: u64,
        lang: KernelLanguage,
        source: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: MathMode,
    ) Error!Pipeline {
        if (self.fastLookup(key)) |cached| return cached;
        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            if (self.map.get(key)) |entry| {
                self.fastInsertLocked(key, entry);
                return entry.pipe;
            }
        }
        var compiled = try dev.compileKernel(lang, source, fn_name_z, math_mode);
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.map.get(key)) |existing| {
            compiled.deinit();
            self.fastInsertLocked(key, existing);
            return existing.pipe;
        }
        const entry = self.allocator.create(CacheEntry) catch {
            compiled.deinit();
            return Error.OutOfMemory;
        };
        entry.* = .{
            .key = key,
            .pipe = compiled,
        };
        self.map.put(self.allocator, key, entry) catch {
            self.allocator.destroy(entry);
            compiled.deinit();
            return Error.OutOfMemory;
        };
        self.fastInsertLocked(key, entry);
        return compiled;
    }

    pub fn getOrCompileLang(
        self: *PipelineCache,
        dev: Device,
        lang: KernelLanguage,
        source: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: MathMode,
    ) Error!Pipeline {
        const key = hashKey(dev.vt.kind, lang, source, fn_name_z, math_mode);
        return self.getOrCompileByKey(dev, key, lang, source, fn_name_z, math_mode);
    }

    /// Zero-full-source-hash lookup/compile for immutable static / `@embedFile` shader sources.
    /// Callers MUST guarantee `source` stays immutable at its address for the lifetime of the
    /// `PipelineCache` (for temporary/heap sources, use `getOrCompileLang` / `getOrCompile`).
    pub fn getOrCompileStatic(
        self: *PipelineCache,
        dev: Device,
        lang: KernelLanguage,
        source: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: MathMode,
    ) Error!Pipeline {
        const key = hashStaticKey(dev.vt.kind, lang, source, fn_name_z, math_mode);
        return self.getOrCompileByKey(dev, key, lang, source, fn_name_z, math_mode);
    }

    pub fn getOrCompileBundle(
        self: *PipelineCache,
        dev: Device,
        bundle: KernelBundle,
    ) Error!Pipeline {
        const target = bundle.sourceFor(dev.vt.kind) orelse return Error.UnsupportedOperation;
        return self.getOrCompileStatic(dev, target.lang, target.src, bundle.fn_name_z, bundle.math_mode);
    }

    /// MSL convenience entry point (Metal backend).
    pub fn getOrCompile(
        self: *PipelineCache,
        dev: Device,
        source: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: MathMode,
    ) Error!Pipeline {
        return self.getOrCompileLang(dev, .msl, source, fn_name_z, math_mode);
    }

    pub fn count(self: *PipelineCache) usize {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.map.count();
    }
};
