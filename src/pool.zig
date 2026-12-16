//! Epoch-Fenced Size-Class `MTLBuffer` Slab Pool (`SlabPool`).
//!
//! Replaces MLX's `BufferCache`, `SsmPoolCaps`, and `wide_reserve` with a thread-safe,
//! timeline-epoch-fenced slab allocator backed directly by Quicksilver `Buffer` + `Event`.
//!
//! - Size classes: power-of-2 + half-step (`1.0x`, `1.5x`) from 4 KiB up to 1 GiB (37 classes).
//! - Buffers `> 1 GiB` bypass pooling and are freed directly once their GPU epoch completes.
//! - Newly allocated Metal buffers `<= 768 MiB` are registered with the queue's `MTLResidencySet`
//!   and evicted prior to release so zero-overhead residency tracking never leaks allocations.
//! - GPU acquires use barrier-aware FIFO selection (`acquireForGpuAvoiding`) to avoid handing
//!   out slabs still referenced in an open `MTLDispatchTypeConcurrent` encoder's `dirty_writes`
//!   or `recent_reads` sets (eliminating false GPU-wide WAR/WAW `memoryBarrierBuffers()` stalls).

const std = @import("std");
const types = @import("types.zig");
const device = @import("device.zig");
const buffer = @import("buffer.zig");
const metal = @import("backend/metal.zig");

pub const MIN_CLASS_SHIFT: u6 = 12; // 4 KiB
pub const MAX_CLASS_SHIFT: u6 = 30; // 1 GiB (covers S=18K..1M QSA/prefill slabs; >1 GiB exact unpooled)
pub const MIN_CLASS_BYTES: usize = @as(usize, 1) << MIN_CLASS_SHIFT;
pub const MAX_POOLED_BYTES: usize = @as(usize, 1) << MAX_CLASS_SHIFT;
pub const RESIDENCY_MAX_BYTES: usize = 768 * 1024 * 1024; // 768 MiB (keeps 18K prefill slabs resident)
pub const HAZARD_FRESH_MAX_BYTES: usize = 16 * 1024 * 1024; // 16 MiB cap for barrier-avoidance fresh alloc
pub const CROSS_STREAM_FRESH_MAX_BYTES: usize = 64 * 1024 * 1024; // 64 MiB cap for cross-stream fresh alloc; huge slabs reuse with GPU event fence
pub const HAZARD_FRESH_MAX_BUCKET_LEN: usize = 8; // max pooled slabs/class before oldest-FIFO fallback
pub const DEFAULT_MAX_POOL_BYTES: usize = 16 * 1024 * 1024 * 1024; // 16 GiB (preserves 512K/1M prefill/decode slab reuse; evicted slabs purge immediately)
pub const UNPOOLED_TRIM_FLOOR_BYTES: usize = 4 * 1024 * 1024 * 1024; // 4 GiB hot transient floor preserved when trimming for >1 GiB allocs
pub const BACKPRESSURE_MIN_ALLOC_BYTES: usize = 16 * 1024 * 1024; // Only apply GPU backpressure on >=16 MiB misses
pub const BACKPRESSURE_MIN_RECLAIM_BYTES: usize = 1024 * 1024; // Prefer waiting on >=1 MiB reclaimable slabs first
pub const MAX_BACKPRESSURE_WAITS: usize = 8; // Upper bound on backpressure waits per miss
pub const DEFAULT_WARM_POOL_BYTES: usize = 64 * 1024 * 1024; // 64 MiB default startup warmbuffer budget
pub const WARM_PAGE_STRIDE: usize = 16 * 1024; // 16 KiB Apple Silicon VM page stride
pub const UNPOOLED_CLASS: u8 = 0xFF;

pub const BackpressureWaitFn = *const fn (ctx: *anyopaque, target_epochs: EpochVec) void;

const WarmSpecImpl = struct {
    bytes: usize,
    count: usize,
};
pub const WarmSpec = WarmSpecImpl;

/// Balanced default warmbuffer ladder covering 64 KiB .. 64 MiB (strictly ascending).
/// Achieves >98% utilization at 16 MiB (15.75 MiB), 64 MiB (63.75 MiB), 128 MiB (127.75 MiB),
/// and 256 MiB (255.75 MiB) budgets.
const DEFAULT_WARM_SPECS = [_]WarmSpecImpl{
    .{ .bytes = 64 * 1024, .count = 4 },
    .{ .bytes = 128 * 1024, .count = 4 },
    .{ .bytes = 256 * 1024, .count = 4 },
    .{ .bytes = 512 * 1024, .count = 4 },
    .{ .bytes = 1 * 1024 * 1024, .count = 4 },
    .{ .bytes = 2 * 1024 * 1024, .count = 2 },
    .{ .bytes = 4 * 1024 * 1024, .count = 2 },
    .{ .bytes = 8 * 1024 * 1024, .count = 2 },
    .{ .bytes = 12 * 1024 * 1024, .count = 1 },
    .{ .bytes = 16 * 1024 * 1024, .count = 1 },
    .{ .bytes = 32 * 1024 * 1024, .count = 2 },
    .{ .bytes = 64 * 1024 * 1024, .count = 2 },
};
pub const MAX_STREAMS: usize = 4;
pub const EpochVec = [MAX_STREAMS]u64;
pub const ZERO_EPOCHS: EpochVec = @splat(0);

/// 19 powers of two (4 KiB .. 1 GiB) + 18 half-steps (6 KiB .. 768 MiB) = 37 classes.
/// Low-fragmentation half-step ladder maximizes FIFO GPU-timeline reuse across async prefill chunks.
pub const NUM_CLASSES: usize = (@as(usize, MAX_CLASS_SHIFT - MIN_CLASS_SHIFT) * 2) + 1;

pub const CLASS_SIZES: [NUM_CLASSES]usize = blk: {
    var table: [NUM_CLASSES]usize = undefined;
    var idx: usize = 0;
    var shift: u6 = MIN_CLASS_SHIFT;
    while (shift < MAX_CLASS_SHIFT) : (shift += 1) {
        const base: usize = @as(usize, 1) << shift;
        table[idx] = base;
        idx += 1;
        table[idx] = base + (base >> 1);
        idx += 1;
    }
    table[idx] = @as(usize, 1) << MAX_CLASS_SHIFT;
    break :blk table;
};

/// Map a requested byte count to its smallest fitting slab class index (`0..NUM_CLASSES-1`),
/// or `null` if `min_bytes > MAX_POOLED_BYTES` (bypasses pooling with exact allocation).
pub fn sizeClassFor(min_bytes: usize) ?u8 {
    if (min_bytes > MAX_POOLED_BYTES) return null;
    if (min_bytes <= MIN_CLASS_BYTES) return 0;
    const n = min_bytes - 1;
    const msb: usize = (@bitSizeOf(usize) - 1) - @as(usize, @clz(n));
    const base: usize = @as(usize, 1) << @intCast(msb);
    const half: usize = base + (base >> 1);
    const even_idx: usize = (msb - @as(usize, MIN_CLASS_SHIFT)) * 2;
    if (min_bytes <= half) {
        return @intCast(even_idx + 1);
    }
    return @intCast(even_idx + 2);
}

/// Return the byte capacity of a slab size class, or `null` if out of range.
pub fn classSize(class_idx: u8) ?usize {
    if (class_idx >= NUM_CLASSES) return null;
    return CLASS_SIZES[class_idx];
}

pub const PooledBuf = struct {
    buf: buffer.Buffer,
    class_idx: u8,
    capacity: usize,
    from_pool: bool,
    /// Non-zero entries indicate cross-stream GPU epochs that MUST be waited on
    /// (`encodeWaitForEvent`) before the acquiring stream writes to `buf`.
    retired_epochs: EpochVec = ZERO_EPOCHS,
};

const BucketEntry = struct {
    buf: buffer.Buffer,
    capacity: usize,
    retired_epochs: EpochVec,
    lru_seq: u64,
};

const PendingFree = struct {
    buf: buffer.Buffer,
    retired_epochs: EpochVec,
};

fn resolveDefaultMaxPoolBytes() usize {
    if (std.c.getenv("QUICKSILVER_POOL_MAX_MB")) |env_p| {
        const span = std.mem.trim(u8, std.mem.span(env_p), " \t\r\n");
        if (std.fmt.parseInt(usize, span, 10)) |mb| {
            return std.math.mul(usize, mb, 1024 * 1024) catch std.math.maxInt(usize);
        } else |_| {}
    }
    return DEFAULT_MAX_POOL_BYTES;
}

/// Pure testable parser for `QUICKSILVER_WARM_POOL_MB`.
/// - `null`, empty, or invalid string -> `DEFAULT_WARM_POOL_BYTES` (64 MiB).
/// - `"0"` -> `0` (disables automatic startup warmbuffer).
/// - Valid non-negative integer MiB -> saturating `mb * 1 MiB`.
pub fn parseWarmPoolEnv(raw_opt: ?[]const u8) usize {
    const raw = raw_opt orelse return DEFAULT_WARM_POOL_BYTES;
    const span = std.mem.trim(u8, raw, " \t\r\n");
    if (span.len == 0) return DEFAULT_WARM_POOL_BYTES;
    const mb = std.fmt.parseInt(usize, span, 10) catch |err| switch (err) {
        error.Overflow => {
            for (span) |c| {
                if (c < '0' or c > '9') return DEFAULT_WARM_POOL_BYTES;
            }
            return std.math.maxInt(usize);
        },
        else => return DEFAULT_WARM_POOL_BYTES,
    };
    return std.math.mul(usize, mb, 1024 * 1024) catch std.math.maxInt(usize);
}

/// Read `QUICKSILVER_WARM_POOL_MB` from the environment and return the warmbuffer byte budget.
pub fn resolveDefaultWarmPoolBytes() usize {
    const env_p = std.c.getenv("QUICKSILVER_WARM_POOL_MB") orelse return DEFAULT_WARM_POOL_BYTES;
    return parseWarmPoolEnv(std.mem.span(env_p));
}

/// Fault every 16 KiB VM page of a host-visible unified-memory buffer so request #1 hits zero
/// macOS zero-fill page faults.
fn touchBufferPages(buf: buffer.Buffer) void {
    const ptr = buf.ptr orelse return;
    if (buf.len == 0) return;
    var off: usize = 0;
    while (off < buf.len) : (off += WARM_PAGE_STRIDE) {
        const vp: *volatile u8 = @ptrCast(ptr + off);
        vp.* = 0;
    }
    const last: *volatile u8 = @ptrCast(ptr + (buf.len - 1));
    last.* = 0;
}

var g_pool_miss_log: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on, 2=off

inline fn poolMissLogEnabled() bool {
    const v = g_pool_miss_log.load(.monotonic);
    if (v != 0) return v == 1;
    const on = if (std.c.getenv("QUICKSILVER_POOL_MISS_LOG")) |p| p[0] == '1' else false;
    g_pool_miss_log.store(if (on) 1 else 2, .monotonic);
    return on;
}

pub const SlabPool = struct {
    pub const WarmSpec = WarmSpecImpl;

    allocator: std.mem.Allocator,
    dev: device.Device,
    queue: device.Stream,
    event: device.Event,
    stream_events: [MAX_STREAMS]?device.Event = @splat(null),
    stream_submitted_epochs: [MAX_STREAMS]?*const std.atomic.Value(u64) = @splat(null),
    backpressure_wait_fn: ?BackpressureWaitFn = null,
    backpressure_wait_ctx: ?*anyopaque = null,
    has_secondary_streams: bool = false,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    next_epoch: u64 = 0,
    cached_completed: EpochVec = ZERO_EPOCHS,
    reap_probe_counter: u32 = 0,
    max_pool_bytes: usize = DEFAULT_MAX_POOL_BYTES,
    live_pooled_bytes: usize = 0,
    pending_free_bytes: usize = 0,
    backpressure_wait_count: u64 = 0,
    lru_counter: u64 = 0,
    buckets: [NUM_CLASSES]std.ArrayListUnmanaged(BucketEntry) = @splat(.empty),
    pending_free: std.ArrayListUnmanaged(PendingFree) = .empty,

    pub fn init(allocator: std.mem.Allocator, dev: device.Device, queue: device.Stream) types.Error!SlabPool {
        var ev = try dev.createEvent();
        errdefer ev.deinit();

        var pending: std.ArrayListUnmanaged(PendingFree) = .empty;
        pending.ensureTotalCapacity(allocator, 64) catch return types.Error.OutOfMemory;

        var stream_evs: [MAX_STREAMS]?device.Event = @splat(null);
        stream_evs[0] = ev;

        return .{
            .allocator = allocator,
            .dev = dev,
            .queue = queue,
            .event = ev,
            .stream_events = stream_evs,
            .max_pool_bytes = resolveDefaultMaxPoolBytes(),
            .pending_free = pending,
        };
    }

    /// Register a secondary stream's `Event` (non-owning) so cross-stream slab reuse and
    /// deferred frees observe completion across all active GPU queues.
    pub fn registerStreamEvent(self: *SlabPool, stream_id: u8, ev: device.Event) void {
        if (stream_id == 0 or stream_id >= MAX_STREAMS) return;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.stream_events[stream_id] = ev;
        self.has_secondary_streams = true;
    }

    /// Unregister a secondary stream's `Event` after syncing and before releasing that `Event`.
    pub fn unregisterStreamEvent(self: *SlabPool, stream_id: u8) void {
        if (stream_id == 0 or stream_id >= MAX_STREAMS) return;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.stream_events[stream_id] = null;
        self.stream_submitted_epochs[stream_id] = null;
        self.cached_completed[stream_id] = std.math.maxInt(u64);
    }

    /// Register an atomic submitted-epoch pointer for `stream_id` (`0..MAX_STREAMS-1`) so GPU
    /// memory backpressure only ever waits on command buffers already committed to Metal.
    pub fn registerStreamSubmittedEpoch(self: *SlabPool, stream_id: u8, ptr: ?*const std.atomic.Value(u64)) void {
        if (stream_id >= MAX_STREAMS) return;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.stream_submitted_epochs[stream_id] = ptr;
    }

    /// Install (or clear with `null, null`) the unlocked GPU-epoch wait callback used for
    /// long-context / high-concurrency memory backpressure when in-flight reclaimable bytes
    /// exceed `max_pool_bytes`.
    pub fn setBackpressureWaiter(self: *SlabPool, ctx: ?*anyopaque, wait_fn: ?BackpressureWaitFn) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.backpressure_wait_ctx = ctx;
        self.backpressure_wait_fn = wait_fn;
    }

    pub fn deinit(self: *SlabPool) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        const completed = self.refreshCompletedLocked();
        var batch: [64]buffer.Buffer = undefined;
        var purge_ok: [64]bool = undefined;
        var batch_len: usize = 0;
        var evicted_residency = false;

        for (&self.buckets) |*bucket| {
            for (bucket.items) |*ent| {
                if (self.shouldRegisterResidency(ent.buf.len)) {
                    metal.evictBufferResident(self.queue.raw, ent.buf.raw);
                    evicted_residency = true;
                }
                batch[batch_len] = ent.buf;
                purge_ok[batch_len] = (self.dev.info.backend == .metal) and allCompleted(ent.retired_epochs, completed);
                batch_len += 1;
                if (batch_len == batch.len) {
                    self.flushReleaseBatchLocked(batch[0..batch_len], purge_ok[0..batch_len], &evicted_residency);
                    batch_len = 0;
                }
            }
            bucket.deinit(self.allocator);
        }
        for (self.pending_free.items) |*pf| {
            if (self.shouldRegisterResidency(pf.buf.len)) {
                metal.evictBufferResident(self.queue.raw, pf.buf.raw);
                evicted_residency = true;
            }
            batch[batch_len] = pf.buf;
            purge_ok[batch_len] = (self.dev.info.backend == .metal) and allCompleted(pf.retired_epochs, completed);
            batch_len += 1;
            if (batch_len == batch.len) {
                self.flushReleaseBatchLocked(batch[0..batch_len], purge_ok[0..batch_len], &evicted_residency);
                batch_len = 0;
            }
        }
        if (batch_len > 0 or evicted_residency) {
            self.flushReleaseBatchLocked(batch[0..batch_len], purge_ok[0..batch_len], &evicted_residency);
        }
        self.pending_free.deinit(self.allocator);
        self.live_pooled_bytes = 0;
        self.pending_free_bytes = 0;
        self.event.deinit();
        _ = std.c.pthread_mutex_unlock(&self.mu);
        _ = std.c.pthread_mutex_destroy(&self.mu);
    }

    /// Increment and return the next monotonically increasing timeline epoch for
    /// `cb.signalSharedEvent(pool.event, epoch)`.
    pub fn nextEpoch(self: *SlabPool) u64 {
        return @atomicRmw(u64, &self.next_epoch, .Add, 1, .monotonic) + 1;
    }

    /// Return the latest GPU-completed timeline epoch signaled on `self.event`.
    pub fn completedEpoch(self: *const SlabPool) u64 {
        return self.event.signaledValue();
    }

    /// Acquire a GPU buffer for CPU host writes (strictly waits for all streams' `retired_epochs <= completed`).
    pub fn acquire(self: *SlabPool, min_bytes: usize) types.Error!PooledBuf {
        return self.acquireImpl(min_bytes, false, 0, &.{}, &.{});
    }

    /// Acquire a GPU buffer strictly for GPU-written dispatches on stream 0.
    pub fn acquireForGpu(self: *SlabPool, min_bytes: usize) types.Error!PooledBuf {
        return self.acquireImpl(min_bytes, true, 0, &.{}, &.{});
    }

    /// Barrier-aware FIFO GPU acquire on stream 0 for `MTLDispatchTypeConcurrent` encoders.
    pub fn acquireForGpuAvoiding(
        self: *SlabPool,
        min_bytes: usize,
        avoid_a: []const *anyopaque,
        avoid_b: []const *anyopaque,
    ) types.Error!PooledBuf {
        return self.acquireImpl(min_bytes, true, 0, avoid_a, avoid_b);
    }

    /// Multi-stream barrier-aware FIFO GPU acquire on `stream_id` (`0..MAX_STREAMS-1`).
    /// Prefers slabs completed on all other streams; for huge slabs (> 64 MiB) or when at
    /// bucket/pool cap, returns the slab with its exact `retired_epochs` fence so the caller
    /// encodes a GPU-side `encodeWaitForEvent` before writing.
    pub fn acquireForGpuOnStream(
        self: *SlabPool,
        min_bytes: usize,
        stream_id: u8,
        avoid_a: []const *anyopaque,
        avoid_b: []const *anyopaque,
    ) types.Error!PooledBuf {
        const sid: u8 = if (stream_id < MAX_STREAMS) stream_id else 0;
        return self.acquireImpl(min_bytes, true, sid, avoid_a, avoid_b);
    }

    inline fn isAvoided(raw: *anyopaque, avoid_a: []const *anyopaque, avoid_b: []const *anyopaque) bool {
        for (avoid_a) |p| {
            if (p == raw) return true;
        }
        for (avoid_b) |p| {
            if (p == raw) return true;
        }
        return false;
    }

    inline fn allCompleted(eps: EpochVec, completed: EpochVec) bool {
        inline for (0..MAX_STREAMS) |k| {
            if (eps[k] > completed[k]) return false;
        }
        return true;
    }

    inline fn otherStreamsCompleted(eps: EpochVec, completed: EpochVec, stream_id: u8) bool {
        inline for (0..MAX_STREAMS) |k| {
            if (k != stream_id and eps[k] > completed[k]) return false;
        }
        return true;
    }

    inline fn uncompletedEpochs(eps: EpochVec, completed: EpochVec) EpochVec {
        var out = eps;
        inline for (0..MAX_STREAMS) |k| {
            if (out[k] <= completed[k]) out[k] = 0;
        }
        return out;
    }

    inline fn refreshCompletedLocked(self: *SlabPool) EpochVec {
        const hw0 = self.event.signaledValue();
        if (hw0 > self.cached_completed[0]) {
            self.cached_completed[0] = hw0;
        }
        if (self.has_secondary_streams) {
            inline for (1..MAX_STREAMS) |k| {
                if (self.stream_events[k]) |ev| {
                    const hwk = ev.signaledValue();
                    if (hwk > self.cached_completed[k]) {
                        self.cached_completed[k] = hwk;
                    }
                }
            }
        }
        return self.cached_completed;
    }

    /// Lazily reap `pending_free` without issuing an Obj-C `[MTLSharedEvent signaledValue]`
    /// call when `pending_free` is empty (the 99.9%+ steady-state hot path).
    fn reapPendingLazyLocked(self: *SlabPool, refreshed: *bool, completed: *EpochVec, force_refresh: bool) void {
        if (self.pending_free.items.len == 0) return;

        self.reapCompletedLocked(completed.*);
        if (self.pending_free.items.len == 0) return;

        var should_refresh = force_refresh or
            self.pending_free.items.len >= 8 or
            self.pending_free_bytes >= 256 * 1024 * 1024;
        if (!should_refresh) {
            const probe = self.reap_probe_counter;
            self.reap_probe_counter +%= 1;
            should_refresh = (probe & 15) == 0;
        }
        if (should_refresh and !refreshed.*) {
            completed.* = self.refreshCompletedLocked();
            refreshed.* = true;
            self.reapCompletedLocked(completed.*);
        }
    }

    fn acquireImpl(
        self: *SlabPool,
        min_bytes: usize,
        same_serial_gpu_only: bool,
        stream_id: u8,
        avoid_a: []const *anyopaque,
        avoid_b: []const *anyopaque,
    ) types.Error!PooledBuf {
        const class_opt = sizeClassFor(min_bytes);

        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);

            var refreshed = false;
            var completed = self.cached_completed;

            if (class_opt) |cidx| {
                const bucket = &self.buckets[cidx];
                if (same_serial_gpu_only) {
                    // Barrier-aware FIFO reuse for GPU-only dispatches on `stream_id`.
                    if (bucket.items.len > 0) {
                        const has_avoid = (avoid_a.len > 0 or avoid_b.len > 0);
                        const multi = self.has_secondary_streams;

                        if (!has_avoid and !multi) {
                            const ent = bucket.orderedRemove(0);
                            self.live_pooled_bytes -= ent.capacity;
                            if (self.pending_free.items.len > 0) {
                                self.reapPendingLazyLocked(&refreshed, &completed, false);
                            }
                            return .{
                                .buf = ent.buf,
                                .class_idx = cidx,
                                .capacity = ent.capacity,
                                .from_pool = true,
                                .retired_epochs = uncompletedEpochs(ent.retired_epochs, completed),
                            };
                        }

                        // Pass 1: find oldest (FIFO) non-avoided entry already completed on all other streams.
                        var any_non_avoided_cross_busy = false;
                        for (bucket.items, 0..) |ent, idx| {
                            if (has_avoid and isAvoided(ent.buf.raw, avoid_a, avoid_b)) continue;
                            if (!multi or otherStreamsCompleted(ent.retired_epochs, completed, stream_id)) {
                                const picked = bucket.orderedRemove(idx);
                                self.live_pooled_bytes -= picked.capacity;
                                if (self.pending_free.items.len > 0) {
                                    self.reapPendingLazyLocked(&refreshed, &completed, false);
                                }
                                return .{
                                    .buf = picked.buf,
                                    .class_idx = cidx,
                                    .capacity = picked.capacity,
                                    .from_pool = true,
                                    .retired_epochs = uncompletedEpochs(picked.retired_epochs, completed),
                                };
                            }
                            any_non_avoided_cross_busy = true;
                        }

                        // Pass 2 (multi-stream only): refresh live events once before deciding to
                        // allocate fresh or emit a cross-stream GPU wait fence.
                        if (any_non_avoided_cross_busy and !refreshed) {
                            completed = self.refreshCompletedLocked();
                            refreshed = true;
                            for (bucket.items, 0..) |ent, idx| {
                                if (has_avoid and isAvoided(ent.buf.raw, avoid_a, avoid_b)) continue;
                                if (otherStreamsCompleted(ent.retired_epochs, completed, stream_id)) {
                                    const picked = bucket.orderedRemove(idx);
                                    self.live_pooled_bytes -= picked.capacity;
                                    if (self.pending_free.items.len > 0) {
                                        self.reapCompletedLocked(completed);
                                    }
                                    return .{
                                        .buf = picked.buf,
                                        .class_idx = cidx,
                                        .capacity = picked.capacity,
                                        .from_pool = true,
                                        .retired_epochs = uncompletedEpochs(picked.retired_epochs, completed),
                                    };
                                }
                            }
                        }

                        // Pass 3: every ready entry is either avoided by the open concurrent encoder
                        // or still in-flight on another stream.
                        const class_bytes = CLASS_SIZES[cidx];
                        const has_headroom = self.live_pooled_bytes <= self.max_pool_bytes and
                            (self.max_pool_bytes - self.live_pooled_bytes) >= class_bytes;
                        const fresh_cap = if (any_non_avoided_cross_busy)
                            CROSS_STREAM_FRESH_MAX_BYTES
                        else
                            HAZARD_FRESH_MAX_BYTES;
                        const alloc_fresh = class_bytes <= fresh_cap and
                            bucket.items.len < HAZARD_FRESH_MAX_BUCKET_LEN and
                            has_headroom;
                        if (!alloc_fresh) {
                            // Prefer oldest non-avoided entry (carries exact cross-stream fence),
                            // else oldest entry overall (preferring otherStreamsCompleted).
                            var pick_idx: usize = 0;
                            if (any_non_avoided_cross_busy) {
                                for (bucket.items, 0..) |ent, idx| {
                                    if (!has_avoid or !isAvoided(ent.buf.raw, avoid_a, avoid_b)) {
                                        pick_idx = idx;
                                        break;
                                    }
                                }
                            } else if (multi) {
                                for (bucket.items, 0..) |ent, idx| {
                                    if (otherStreamsCompleted(ent.retired_epochs, completed, stream_id)) {
                                        pick_idx = idx;
                                        break;
                                    }
                                }
                            }
                            const fallback = bucket.orderedRemove(pick_idx);
                            self.live_pooled_bytes -= fallback.capacity;
                            if (self.pending_free.items.len > 0) {
                                self.reapPendingLazyLocked(&refreshed, &completed, false);
                            }
                            return .{
                                .buf = fallback.buf,
                                .class_idx = cidx,
                                .capacity = fallback.capacity,
                                .from_pool = true,
                                .retired_epochs = uncompletedEpochs(fallback.retired_epochs, completed),
                            };
                        }
                    }
                } else {
                    // CPU-writable acquire: LIFO scan against cached_completed first (0 Obj-C calls on hit).
                    var i: usize = bucket.items.len;
                    while (i > 0) {
                        i -= 1;
                        if (allCompleted(bucket.items[i].retired_epochs, completed)) {
                            const ent = bucket.swapRemove(i);
                            self.live_pooled_bytes -= ent.capacity;
                            if (self.pending_free.items.len > 0) {
                                self.reapPendingLazyLocked(&refreshed, &completed, false);
                            }
                            return .{
                                .buf = ent.buf,
                                .class_idx = cidx,
                                .capacity = ent.capacity,
                                .from_pool = true,
                            };
                        }
                    }
                    // Bucket non-empty but all entries exceed cached_completed: query live
                    // signaledValue() once so newly-completed slabs are reused instead of reallocating.
                    if (bucket.items.len > 0) {
                        completed = self.refreshCompletedLocked();
                        refreshed = true;
                        var j: usize = bucket.items.len;
                        while (j > 0) {
                            j -= 1;
                            if (allCompleted(bucket.items[j].retired_epochs, completed)) {
                                const ent = bucket.swapRemove(j);
                                self.live_pooled_bytes -= ent.capacity;
                                if (self.pending_free.items.len > 0) {
                                    self.reapCompletedLocked(completed);
                                }
                                return .{
                                    .buf = ent.buf,
                                    .class_idx = cidx,
                                    .capacity = ent.capacity,
                                    .from_pool = true,
                                };
                            }
                        }
                    }
                }
            }

            // Bucket miss (or unpooled > MAX_POOLED_BYTES): reap completed deferred frees before allocating.
            if (self.pending_free.items.len > 0) {
                self.reapPendingLazyLocked(&refreshed, &completed, true);
            }

            // Cache miss: trim idle completed entries if adding this class would exceed max_pool_bytes,
            // or for huge unpooled (>1 GiB) KV allocations trim idle slabs above the 4 GiB hot floor.
            var target: usize = if (class_opt) |cidx| blk_t: {
                const alloc_size_t = CLASS_SIZES[cidx];
                break :blk_t self.max_pool_bytes -| alloc_size_t;
            } else @min(self.max_pool_bytes, UNPOOLED_TRIM_FLOOR_BYTES);

            const evict_target0 = target -| self.pending_free_bytes;
            if (self.live_pooled_bytes > evict_target0) {
                self.evictToLimitLocked(evict_target0, completed);
                if (self.live_pooled_bytes > (target -| self.pending_free_bytes) and !refreshed) {
                    completed = self.refreshCompletedLocked();
                    refreshed = true;
                    if (self.pending_free.items.len > 0) {
                        self.reapCompletedLocked(completed);
                    }
                    self.evictToLimitLocked(target -| self.pending_free_bytes, completed);
                }
            }

            // Deadlock-free GPU backpressure for large (>=16 MiB) misses during async prefill /
            // high-concurrency bursts: when reclaimable in-flight bytes (`live_pooled + pending_free`)
            // still exceed `target`, wait ONLY on the oldest ALREADY-COMMITTED GPU epoch so dead
            // KV-growth and QSA buffers are freed while newer chunks continue executing on the GPU.
            const miss_bytes = if (class_opt) |cidx| CLASS_SIZES[cidx] else min_bytes;
            if (miss_bytes >= BACKPRESSURE_MIN_ALLOC_BYTES and
                self.backpressure_wait_fn != null and
                self.backpressure_wait_ctx != null)
            {
                var waits: usize = 0;
                while (waits < MAX_BACKPRESSURE_WAITS and
                    (self.live_pooled_bytes +| self.pending_free_bytes) > target) : (waits += 1)
                {
                    if (!refreshed) {
                        completed = self.refreshCompletedLocked();
                        refreshed = true;
                        if (self.pending_free.items.len > 0) {
                            self.reapCompletedLocked(completed);
                        }
                        const et = target -| self.pending_free_bytes;
                        if (self.live_pooled_bytes > et) {
                            self.evictToLimitLocked(et, completed);
                        }
                        if ((self.live_pooled_bytes +| self.pending_free_bytes) <= target) break;
                    }
                    const submitted = self.snapshotSubmittedEpochsLocked();
                    const wait_eps = self.findOldestCommittedReclaimEpochLocked(completed, submitted, target -| self.pending_free_bytes) orelse break;
                    const wfn = self.backpressure_wait_fn orelse break;
                    const wctx = self.backpressure_wait_ctx orelse break;
                    const prev_completed = completed;

                    _ = std.c.pthread_mutex_unlock(&self.mu);
                    wfn(wctx, wait_eps);
                    _ = std.c.pthread_mutex_lock(&self.mu);

                    // Recompute target under lock in case `setCacheLimit` changed concurrently.
                    target = if (class_opt) |cidx|
                        self.max_pool_bytes -| CLASS_SIZES[cidx]
                    else
                        @min(self.max_pool_bytes, UNPOOLED_TRIM_FLOOR_BYTES);

                    completed = self.refreshCompletedLocked();
                    refreshed = true;
                    const advanced = epochsAdvanced(prev_completed, completed);
                    if (advanced) {
                        self.backpressure_wait_count += 1;
                    }
                    if (self.pending_free.items.len > 0) {
                        self.reapCompletedLocked(completed);
                    }
                    // Re-check `self.buckets[cidx]` before evicting so any newly-completed or
                    // concurrently-released slab in our own class is reused instead of destroyed.
                    if (class_opt) |cidx| {
                        const bucket = &self.buckets[cidx];
                        if (bucket.items.len > 0) {
                            if (!same_serial_gpu_only) {
                                var j: usize = bucket.items.len;
                                while (j > 0) {
                                    j -= 1;
                                    if (allCompleted(bucket.items[j].retired_epochs, completed)) {
                                        const ent = bucket.swapRemove(j);
                                        self.live_pooled_bytes -= ent.capacity;
                                        return .{
                                            .buf = ent.buf,
                                            .class_idx = cidx,
                                            .capacity = ent.capacity,
                                            .from_pool = true,
                                        };
                                    }
                                }
                            } else {
                                const has_avoid = (avoid_a.len > 0 or avoid_b.len > 0);
                                const multi = self.has_secondary_streams;
                                for (bucket.items, 0..) |ent, idx| {
                                    if (has_avoid and isAvoided(ent.buf.raw, avoid_a, avoid_b)) continue;
                                    if (!multi or otherStreamsCompleted(ent.retired_epochs, completed, stream_id)) {
                                        const picked = bucket.orderedRemove(idx);
                                        self.live_pooled_bytes -= picked.capacity;
                                        return .{
                                            .buf = picked.buf,
                                            .class_idx = cidx,
                                            .capacity = picked.capacity,
                                            .from_pool = true,
                                            .retired_epochs = uncompletedEpochs(picked.retired_epochs, completed),
                                        };
                                    }
                                }
                            }
                        }
                    }
                    const et2 = target -| self.pending_free_bytes;
                    if (self.live_pooled_bytes > et2) {
                        self.evictToLimitLocked(et2, completed);
                    }
                    if (!advanced) break;
                }
            }
        }

        const alloc_size = if (class_opt) |cidx| CLASS_SIZES[cidx] else min_bytes;
        // MLX array_data exposes a stable pointer after synchronization.
        // Keep ordinary discrete buffers device-local outside the slab pool.
        const buf = if (self.dev.info.backend == .cuda)
            try buffer.Buffer.allocDomain(self.dev, alloc_size, .unified_shared)
        else
            try buffer.Buffer.alloc(self.dev, alloc_size);
        if (poolMissLogEnabled() and alloc_size >= (1024 * 1024)) {
            _ = std.c.pthread_mutex_lock(&self.mu);
            const lp_mb = @as(f64, @floatFromInt(self.live_pooled_bytes)) / (1024.0 * 1024.0);
            const pf_mb = @as(f64, @floatFromInt(self.pending_free_bytes)) / (1024.0 * 1024.0);
            const pf_n = self.pending_free.items.len;
            const bpw = self.backpressure_wait_count;
            const sub0 = if (self.stream_submitted_epochs[0]) |p| p.load(.acquire) else 0;
            const comp0 = self.cached_completed[0];
            _ = std.c.pthread_mutex_unlock(&self.mu);
            std.debug.print("[qs-pool-miss] class={d} cap_mb={d:.2} req_mb={d:.2} pool_mb={d:.1} pend_mb={d:.1} pend_n={d} bpw={d} sub0={d} comp0={d}\n", .{
                class_opt orelse UNPOOLED_CLASS,
                @as(f64, @floatFromInt(alloc_size)) / (1024.0 * 1024.0),
                @as(f64, @floatFromInt(min_bytes)) / (1024.0 * 1024.0),
                lp_mb,
                pf_mb,
                pf_n,
                bpw,
                sub0,
                comp0,
            });
        }
        if (self.shouldRegisterResidency(buf.len)) {
            // Mark residency dirty only — ActiveStream.flushAsyncLocked commits the
            // MTLResidencySet once per command buffer instead of issuing an IOGPU ioctl per alloc!
            metal.makeBufferResident(self.queue.raw, buf.raw);
        }
        return .{
            .buf = buf,
            .class_idx = class_opt orelse UNPOOLED_CLASS,
            .capacity = buf.len,
            .from_pool = false,
        };
    }

    /// Return a previously acquired buffer to the pool fenced on stream 0's `last_use_epoch`.
    pub fn release(self: *SlabPool, pb: PooledBuf, last_use_epoch: u64) void {
        var eps: EpochVec = ZERO_EPOCHS;
        eps[0] = last_use_epoch;
        self.releaseMulti(pb, eps);
    }

    /// Return a previously acquired buffer to the pool fenced on all streams' `retired_epochs`.
    pub fn releaseMulti(self: *SlabPool, pb: PooledBuf, retired_epochs: EpochVec) void {
        var local_pb = pb;

        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);

        const is_poolable = local_pb.class_idx < NUM_CLASSES and
            local_pb.capacity <= MAX_POOLED_BYTES and
            local_pb.capacity <= self.max_pool_bytes;

        if (!is_poolable) {
            self.freeOrDeferLocked(&local_pb.buf, retired_epochs);
            return;
        }

        const target = self.max_pool_bytes - local_pb.capacity;
        var completed = self.cached_completed;
        if (self.live_pooled_bytes > target) {
            self.evictToLimitLocked(target, completed);
            if (self.live_pooled_bytes > target) {
                completed = self.refreshCompletedLocked();
                if (self.pending_free.items.len > 0) {
                    self.reapCompletedLocked(completed);
                }
                self.evictToLimitLocked(target, completed);
            }
        }

        if (self.live_pooled_bytes > target) {
            // Pool still at capacity with only in-flight slabs: free immediately if completed,
            // otherwise defer to `pending_free` so backpressure reclaims dead growth buffers cleanly.
            self.freeOrDeferLocked(&local_pb.buf, retired_epochs);
            return;
        }

        self.lru_counter += 1;
        const entry: BucketEntry = .{
            .buf = local_pb.buf,
            .capacity = local_pb.capacity,
            .retired_epochs = retired_epochs,
            .lru_seq = self.lru_counter,
        };
        self.buckets[local_pb.class_idx].append(self.allocator, entry) catch {
            self.freeOrDeferLocked(&local_pb.buf, retired_epochs);
            return;
        };
        self.live_pooled_bytes += local_pb.capacity;
    }

    /// Free all `pending_free` buffers whose GPU epochs have completed across all streams.
    pub fn reapCompleted(self: *SlabPool) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.pending_free.items.len == 0) return;
        const completed = self.refreshCompletedLocked();
        self.reapCompletedLocked(completed);
    }

    /// Evict and free all idle completed buffers across every size-class bucket.
    /// Any still-in-flight entries in buckets are moved to `pending_free` so they are
    /// freed on the next `reapCompleted` / `acquire` once their GPU epochs complete.
    pub fn clearCache(self: *SlabPool) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);

        const completed = self.refreshCompletedLocked();
        self.reapCompletedLocked(completed);

        var batch: [64]buffer.Buffer = undefined;
        var purge_ok: [64]bool = undefined;
        var batch_len: usize = 0;
        var evicted_residency = false;
        for (&self.buckets) |*bucket| {
            var i: usize = 0;
            while (i < bucket.items.len) {
                if (allCompleted(bucket.items[i].retired_epochs, completed)) {
                    const ent = bucket.swapRemove(i);
                    self.live_pooled_bytes -= ent.capacity;
                    if (self.shouldRegisterResidency(ent.buf.len)) {
                        metal.evictBufferResident(self.queue.raw, ent.buf.raw);
                        evicted_residency = true;
                    }
                    batch[batch_len] = ent.buf;
                    purge_ok[batch_len] = (self.dev.info.backend == .metal);
                    batch_len += 1;
                    if (batch_len == batch.len) {
                        self.flushReleaseBatchLocked(batch[0..batch_len], purge_ok[0..batch_len], &evicted_residency);
                        batch_len = 0;
                    }
                } else {
                    const ent = bucket.items[i];
                    if (self.pending_free.append(self.allocator, .{
                        .buf = ent.buf,
                        .retired_epochs = ent.retired_epochs,
                    })) |_| {
                        _ = bucket.swapRemove(i);
                        self.live_pooled_bytes -= ent.capacity;
                        self.pending_free_bytes += ent.buf.len;
                    } else |_| {
                        i += 1;
                    }
                }
            }
        }
        if (batch_len > 0 or evicted_residency) {
            self.flushReleaseBatchLocked(batch[0..batch_len], purge_ok[0..batch_len], &evicted_residency);
        }
    }

    /// Update the maximum pooled byte budget and return the previous limit.
    /// Immediately evicts oldest completed entries if `live_pooled_bytes > limit_bytes`.
    pub fn setCacheLimit(self: *SlabPool, limit_bytes: usize) usize {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);

        const prev = self.max_pool_bytes;
        self.max_pool_bytes = limit_bytes;
        if (self.live_pooled_bytes > limit_bytes) {
            self.evictToLimitLocked(limit_bytes, self.cached_completed);
            if (self.live_pooled_bytes > limit_bytes) {
                const completed = self.refreshCompletedLocked();
                self.evictToLimitLocked(limit_bytes, completed);
            }
        }
        return prev;
    }

    pub fn pooledBytes(self: *SlabPool) usize {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.live_pooled_bytes;
    }

    pub fn pendingFreeBytes(self: *SlabPool) usize {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.pending_free_bytes;
    }

    pub fn cacheLimit(self: *SlabPool) usize {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.max_pool_bytes;
    }

    pub const WarmStats = struct {
        bytes: usize = 0,
        slabs: usize = 0,
    };

    /// Pre-allocate, page-fault (1 byte per 16 KiB page), and register residency for `specs`
    /// up to `budget_bytes` (also bounded by `self.max_pool_bytes`). Returns total bytes added.
    /// Commits Metal residency at most once before returning (including on partial-success exits).
    pub fn warmSpecs(self: *SlabPool, specs: []const WarmSpecImpl, budget_bytes: usize) usize {
        return self.warmSpecsImpl(specs, budget_bytes, false).bytes;
    }

    /// Top up each size class in `specs` ONLY by the deficit above slabs already cached in
    /// `self.buckets[cidx]` (avoiding duplicate allocations when earlier boot prewarms already
    /// populated large slabs). Returns `{ bytes, slabs }` actually added.
    pub fn topUpSpecs(self: *SlabPool, specs: []const WarmSpecImpl, budget_bytes: usize) WarmStats {
        return self.warmSpecsImpl(specs, budget_bytes, true);
    }

    fn warmSpecsImpl(self: *SlabPool, specs: []const WarmSpecImpl, budget_bytes: usize, deficit_only: bool) WarmStats {
        if (budget_bytes == 0 or specs.len == 0) return .{};

        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);

        const cap = @min(budget_bytes, self.max_pool_bytes);
        if (cap == 0 or self.live_pooled_bytes >= self.max_pool_bytes) return .{};

        var warmed: usize = 0;
        var warmed_slabs: usize = 0;
        var residency_dirty = false;
        defer if (residency_dirty) {
            metal.commitResidency(self.queue.raw);
        };

        // Snapshot pre-existing bucket lengths once so multiple specs mapping to the same size
        // class debit pre-existing slabs at most once and sum to `sum(count_i)` instead of `max`.
        var existing_avail: [NUM_CLASSES]usize = @splat(0);
        if (deficit_only) {
            for (0..NUM_CLASSES) |ci| {
                existing_avail[ci] = self.buckets[ci].items.len;
            }
        }

        outer: for (specs) |spec| {
            if (spec.bytes == 0 or spec.count == 0) continue;
            const cidx = sizeClassFor(spec.bytes) orelse continue;
            const slab_bytes = CLASS_SIZES[cidx];
            const covered = if (deficit_only) @min(spec.count, existing_avail[cidx]) else 0;
            if (deficit_only) existing_avail[cidx] -= covered;
            const need_count = spec.count - covered;
            if (need_count == 0) continue;

            var i: usize = 0;
            while (i < need_count) : (i += 1) {
                if (slab_bytes > cap - warmed) break;
                if (self.live_pooled_bytes > self.max_pool_bytes or
                    slab_bytes > self.max_pool_bytes - self.live_pooled_bytes)
                {
                    break;
                }

                // Reserve bucket slot before allocating Metal buffer / mutating residency so
                // host OOM never creates dirty residency churn.
                self.buckets[cidx].ensureUnusedCapacity(self.allocator, 1) catch break :outer;

                var buf = buffer.Buffer.alloc(self.dev, slab_bytes) catch break :outer;
                const actual_bytes = buf.len;
                if (actual_bytes > cap - warmed or
                    actual_bytes > self.max_pool_bytes - self.live_pooled_bytes)
                {
                    buf.deinit();
                    break;
                }

                touchBufferPages(buf);

                if (self.shouldRegisterResidency(buf.len)) {
                    metal.makeBufferResident(self.queue.raw, buf.raw);
                    residency_dirty = true;
                }

                self.lru_counter += 1;
                self.buckets[cidx].appendAssumeCapacity(.{
                    .buf = buf,
                    .capacity = actual_bytes,
                    .retired_epochs = ZERO_EPOCHS,
                    .lru_seq = self.lru_counter,
                });

                self.live_pooled_bytes += actual_bytes;
                warmed += actual_bytes;
                warmed_slabs += 1;
            }
        }

        return .{ .bytes = warmed, .slabs = warmed_slabs };
    }

    /// Pre-warm the pool with the balanced default slab ladder (`64 KiB .. 64 MiB`) up to
    /// `budget_bytes`. Returns total bytes added to the pool.
    pub fn warmBufferPool(self: *SlabPool, budget_bytes: usize) usize {
        return self.warmSpecs(&DEFAULT_WARM_SPECS, budget_bytes);
    }

    inline fn shouldRegisterResidency(self: *const SlabPool, byte_len: usize) bool {
        return self.dev.info.backend == .metal and byte_len <= RESIDENCY_MAX_BYTES;
    }

    fn freeImmediateLocked(self: *SlabPool, buf: *buffer.Buffer) void {
        if (self.shouldRegisterResidency(buf.len)) {
            metal.evictBufferResident(self.queue.raw, buf.raw);
            metal.commitResidency(self.queue.raw);
        }
        if (self.dev.info.backend == .metal) metal.purgeBuffer(buf.raw);
        buf.deinit();
    }

    fn freeOrDeferLocked(self: *SlabPool, buf: *buffer.Buffer, retired_epochs: EpochVec) void {
        if (allCompleted(retired_epochs, self.cached_completed)) {
            self.freeImmediateLocked(buf);
            return;
        }
        if (buf.len >= 64 * 1024 * 1024 and allCompleted(retired_epochs, self.refreshCompletedLocked())) {
            self.freeImmediateLocked(buf);
            return;
        }
        self.pending_free.append(self.allocator, .{
            .buf = buf.*,
            .retired_epochs = retired_epochs,
        }) catch {
            // Host allocator OOM: re-check live events before giving up; if completed now, free safely.
            if (allCompleted(retired_epochs, self.refreshCompletedLocked())) {
                self.freeImmediateLocked(buf);
            }
            return;
        };
        self.pending_free_bytes += buf.len;
    }

    inline fn epochsAdvanced(prev: EpochVec, cur: EpochVec) bool {
        inline for (0..MAX_STREAMS) |k| {
            if (cur[k] > prev[k]) return true;
        }
        return false;
    }

    inline fn snapshotSubmittedEpochsLocked(self: *const SlabPool) EpochVec {
        var out: EpochVec = ZERO_EPOCHS;
        inline for (0..MAX_STREAMS) |k| {
            if (self.stream_submitted_epochs[k]) |ptr| {
                out[k] = ptr.load(.acquire);
            }
        }
        return out;
    }

    inline fn committedUncompletedTarget(eps: EpochVec, completed: EpochVec, submitted: EpochVec) ?EpochVec {
        var target: EpochVec = ZERO_EPOCHS;
        var any = false;
        inline for (0..MAX_STREAMS) |k| {
            if (eps[k] > completed[k]) {
                if (eps[k] > submitted[k]) return null; // Still in open uncommitted CB; never wait.
                target[k] = eps[k];
                any = true;
            }
        }
        return if (any) target else null;
    }

    inline fn epochRank(eps: EpochVec) u64 {
        var r: u64 = 0;
        inline for (0..MAX_STREAMS) |k| {
            r +|= eps[k];
        }
        return r;
    }

    fn findOldestCommittedReclaimEpochLocked(
        self: *const SlabPool,
        completed: EpochVec,
        submitted: EpochVec,
        target_pool_bytes: usize,
    ) ?EpochVec {
        // Pass 1: Prioritize `pending_free` (dead KV-growth / unpooled buffers); prefer >=1 MiB
        // entries first so one wait reclaims meaningful memory.
        var best_big: ?EpochVec = null;
        var best_big_rank: u64 = std.math.maxInt(u64);
        var best_any: ?EpochVec = null;
        var best_any_rank: u64 = std.math.maxInt(u64);

        for (self.pending_free.items) |pf| {
            const tgt = committedUncompletedTarget(pf.retired_epochs, completed, submitted) orelse continue;
            const rank = epochRank(tgt);
            if (pf.buf.len >= BACKPRESSURE_MIN_RECLAIM_BYTES) {
                if (rank < best_big_rank) {
                    best_big_rank = rank;
                    best_big = tgt;
                }
            } else if (rank < best_any_rank) {
                best_any_rank = rank;
                best_any = tgt;
            }
        }
        if (best_big) |ep| return ep;
        if (best_any) |ep| return ep;

        // Pass 2: If `live_pooled_bytes` itself exceeds `target_pool_bytes` due to in-flight slabs
        // in other size classes, wait on the oldest committed in-flight bucket entry so
        // `evictToLimitLocked` can reclaim it immediately.
        if (self.live_pooled_bytes > target_pool_bytes) {
            var best_b_ep: ?EpochVec = null;
            var best_b_lru: u64 = std.math.maxInt(u64);
            var best_b_any_ep: ?EpochVec = null;
            var best_b_any_lru: u64 = std.math.maxInt(u64);
            for (&self.buckets) |*bucket| {
                for (bucket.items) |ent| {
                    const tgt = committedUncompletedTarget(ent.retired_epochs, completed, submitted) orelse continue;
                    if (ent.capacity >= BACKPRESSURE_MIN_RECLAIM_BYTES) {
                        if (ent.lru_seq < best_b_lru) {
                            best_b_lru = ent.lru_seq;
                            best_b_ep = tgt;
                        }
                    } else if (ent.lru_seq < best_b_any_lru) {
                        best_b_any_lru = ent.lru_seq;
                        best_b_any_ep = tgt;
                    }
                }
            }
            if (best_b_ep) |ep| return ep;
            if (best_b_any_ep) |ep| return ep;
        }
        return null;
    }

    /// Commit any staged `MTLResidencySet` removals STRICTLY BEFORE calling `metal.purgeBuffer`
    /// (`MTLPurgeableStateEmpty`) and `buf.deinit()`, so a buffer is never purged while still
    /// committed in an active queue's residency set.
    fn flushReleaseBatchLocked(
        self: *SlabPool,
        batch: []buffer.Buffer,
        purge_ok: []const bool,
        evicted_residency: *bool,
    ) void {
        if (evicted_residency.*) {
            metal.commitResidency(self.queue.raw);
            evicted_residency.* = false;
        }
        for (batch, 0..) |*buf, idx| {
            if (purge_ok[idx]) {
                metal.purgeBuffer(buf.raw);
            }
            buf.deinit();
        }
    }

    fn reapCompletedLocked(self: *SlabPool, completed: EpochVec) void {
        if (self.pending_free.items.len == 0) return;
        var batch: [64]buffer.Buffer = undefined;
        var purge_ok: [64]bool = undefined;
        var batch_len: usize = 0;
        var evicted_residency = false;
        var i: usize = 0;
        while (i < self.pending_free.items.len) {
            if (allCompleted(self.pending_free.items[i].retired_epochs, completed)) {
                const pf = self.pending_free.swapRemove(i);
                self.pending_free_bytes -= pf.buf.len;
                if (self.shouldRegisterResidency(pf.buf.len)) {
                    metal.evictBufferResident(self.queue.raw, pf.buf.raw);
                    evicted_residency = true;
                }
                batch[batch_len] = pf.buf;
                purge_ok[batch_len] = (self.dev.info.backend == .metal);
                batch_len += 1;
                if (batch_len == batch.len) {
                    self.flushReleaseBatchLocked(batch[0..batch_len], purge_ok[0..batch_len], &evicted_residency);
                    batch_len = 0;
                }
            } else {
                i += 1;
            }
        }
        if (batch_len > 0 or evicted_residency) {
            self.flushReleaseBatchLocked(batch[0..batch_len], purge_ok[0..batch_len], &evicted_residency);
        }
    }

    /// Evict completed slabs until `live_pooled_bytes <= target_bytes`.
    /// Two-pass policy: evict completed huge slabs (`>= 64 MiB`, e.g. transient prefill or
    /// KV-cache growth slabs) in oldest-LRU order FIRST so boot-prewarmed / hot small decode
    /// slabs (`4 KiB .. 16 MiB`) are never purged while dead huge slabs occupy the pool budget.
    fn evictToLimitLocked(self: *SlabPool, target_bytes: usize, completed: EpochVec) void {
        const HUGE_EVICT_MIN_BYTES: usize = 64 * 1024 * 1024;
        var batch: [64]buffer.Buffer = undefined;
        var purge_ok: [64]bool = undefined;
        var batch_len: usize = 0;
        var evicted_residency = false;
        while (self.live_pooled_bytes > target_bytes) {
            var best_huge_class: ?usize = null;
            var best_huge_idx: usize = 0;
            var best_huge_lru: u64 = std.math.maxInt(u64);

            var best_any_class: ?usize = null;
            var best_any_idx: usize = 0;
            var best_any_lru: u64 = std.math.maxInt(u64);

            for (&self.buckets, 0..) |*bucket, cidx| {
                const is_huge = CLASS_SIZES[cidx] >= HUGE_EVICT_MIN_BYTES;
                for (bucket.items, 0..) |ent, idx| {
                    if (!allCompleted(ent.retired_epochs, completed)) continue;
                    if (is_huge) {
                        if (ent.lru_seq < best_huge_lru) {
                            best_huge_lru = ent.lru_seq;
                            best_huge_class = cidx;
                            best_huge_idx = idx;
                        }
                    } else if (best_huge_class == null) {
                        if (ent.lru_seq < best_any_lru) {
                            best_any_lru = ent.lru_seq;
                            best_any_class = cidx;
                            best_any_idx = idx;
                        }
                    }
                }
            }

            const cidx = best_huge_class orelse (best_any_class orelse break);
            const victim_idx = if (best_huge_class != null) best_huge_idx else best_any_idx;
            const ent = self.buckets[cidx].swapRemove(victim_idx);
            self.live_pooled_bytes -= ent.capacity;
            if (self.shouldRegisterResidency(ent.buf.len)) {
                metal.evictBufferResident(self.queue.raw, ent.buf.raw);
                evicted_residency = true;
            }
            batch[batch_len] = ent.buf;
            purge_ok[batch_len] = (self.dev.info.backend == .metal);
            batch_len += 1;
            if (batch_len == batch.len) {
                self.flushReleaseBatchLocked(batch[0..batch_len], purge_ok[0..batch_len], &evicted_residency);
                batch_len = 0;
            }
        }
        if (batch_len > 0 or evicted_residency) {
            self.flushReleaseBatchLocked(batch[0..batch_len], purge_ok[0..batch_len], &evicted_residency);
        }
    }
};
