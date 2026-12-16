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
pub const MAX_CLASS_SHIFT: u6 = 30; // 1 GiB (covers S=18K 512 MiB prefill transients!)
pub const MIN_CLASS_BYTES: usize = @as(usize, 1) << MIN_CLASS_SHIFT;
pub const MAX_POOLED_BYTES: usize = @as(usize, 1) << MAX_CLASS_SHIFT;
pub const RESIDENCY_MAX_BYTES: usize = 768 * 1024 * 1024; // 768 MiB (keeps 18K prefill slabs resident)
pub const HAZARD_FRESH_MAX_BYTES: usize = 16 * 1024 * 1024; // 16 MiB cap for barrier-avoidance fresh alloc
pub const HAZARD_FRESH_MAX_BUCKET_LEN: usize = 8; // max pooled slabs/class before oldest-FIFO fallback
pub const DEFAULT_MAX_POOL_BYTES: usize = 16 * 1024 * 1024 * 1024; // 16 GiB
pub const UNPOOLED_CLASS: u8 = 0xFF;

/// 17 powers of two (4 KiB .. 256 MiB) + 16 half-steps (6 KiB .. 192 MiB) = 33 classes.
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
/// or `null` if `min_bytes > MAX_POOLED_BYTES` (bypasses pooling).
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
};

const BucketEntry = struct {
    buf: buffer.Buffer,
    capacity: usize,
    retired_epoch: u64,
    lru_seq: u64,
};

const PendingFree = struct {
    buf: buffer.Buffer,
    retired_epoch: u64,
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

pub const SlabPool = struct {
    allocator: std.mem.Allocator,
    dev: device.Device,
    queue: device.Stream,
    event: device.Event,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    next_epoch: u64 = 0,
    cached_completed_epoch: u64 = 0,
    reap_probe_counter: u32 = 0,
    max_pool_bytes: usize = DEFAULT_MAX_POOL_BYTES,
    live_pooled_bytes: usize = 0,
    lru_counter: u64 = 0,
    buckets: [NUM_CLASSES]std.ArrayListUnmanaged(BucketEntry) = @splat(.empty),
    pending_free: std.ArrayListUnmanaged(PendingFree) = .empty,

    pub fn init(allocator: std.mem.Allocator, dev: device.Device, queue: device.Stream) types.Error!SlabPool {
        var ev = try dev.createEvent();
        errdefer ev.deinit();

        var pending: std.ArrayListUnmanaged(PendingFree) = .empty;
        pending.ensureTotalCapacity(allocator, 64) catch return types.Error.OutOfMemory;

        return .{
            .allocator = allocator,
            .dev = dev,
            .queue = queue,
            .event = ev,
            .max_pool_bytes = resolveDefaultMaxPoolBytes(),
            .pending_free = pending,
        };
    }

    pub fn deinit(self: *SlabPool) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        var evicted_residency = false;
        for (&self.buckets) |*bucket| {
            for (bucket.items) |*ent| {
                if (self.shouldRegisterResidency(ent.buf.len)) {
                    metal.evictBufferResident(self.queue.raw, ent.buf.raw);
                    evicted_residency = true;
                }
                ent.buf.deinit();
            }
            bucket.deinit(self.allocator);
        }
        for (self.pending_free.items) |*pf| {
            if (self.shouldRegisterResidency(pf.buf.len)) {
                metal.evictBufferResident(self.queue.raw, pf.buf.raw);
                evicted_residency = true;
            }
            pf.buf.deinit();
        }
        self.pending_free.deinit(self.allocator);
        self.live_pooled_bytes = 0;
        if (evicted_residency) {
            metal.commitResidency(self.queue.raw);
        }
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

    /// Acquire a GPU buffer for CPU host writes (strictly waits for `retired_epoch <= completed`).
    pub fn acquire(self: *SlabPool, min_bytes: usize) types.Error!PooledBuf {
        return self.acquireImpl(min_bytes, false, &.{}, &.{});
    }

    /// Acquire a GPU buffer strictly for GPU-written dispatches on the SAME serial command queue.
    /// Metal serial queues execute FIFO, so any idle slab freed on the same serial queue can be
    /// immediately reused by the next GPU dispatch without waiting for `completedEpoch()` (eliminates
    /// 250+ GB of fresh VM page-faulting buffers during 40-layer 16K/1M prefill!).
    /// Uses FIFO (oldest-released first) ordering so consecutive concurrent waves rotate through
    /// distinct slabs instead of immediately re-acquiring a just-freed buffer.
    pub fn acquireForGpu(self: *SlabPool, min_bytes: usize) types.Error!PooledBuf {
        return self.acquireImpl(min_bytes, true, &.{}, &.{});
    }

    /// Barrier-aware FIFO GPU acquire for `MTLDispatchTypeConcurrent` encoders.
    /// Picks the oldest (lowest-index) ready slab in the size class whose raw `MTLBuffer` handle
    /// is NOT in `avoid_a` (`dirty_writes`) or `avoid_b` (`recent_reads`), eliminating false
    /// GPU-wide WAR/WAW `memoryBarrierBuffers()` stalls across independent concurrent ops.
    /// If every pooled slab in the class is currently referenced by the open encoder, allocates a
    /// fresh slab when `class_bytes <= HAZARD_FRESH_MAX_BYTES`, `bucket.items.len < HAZARD_FRESH_MAX_BUCKET_LEN`,
    /// and `live_pooled_bytes + class_bytes <= max_pool_bytes`; otherwise falls back to oldest-FIFO
    /// reuse (where `ConcurrentBarrierTracker` inserts the exact WAR/WAW barrier for 0-ULP safety).
    pub fn acquireForGpuAvoiding(
        self: *SlabPool,
        min_bytes: usize,
        avoid_a: []const *anyopaque,
        avoid_b: []const *anyopaque,
    ) types.Error!PooledBuf {
        return self.acquireImpl(min_bytes, true, avoid_a, avoid_b);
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

    inline fn refreshCompletedLocked(self: *SlabPool) u64 {
        const hw = self.event.signaledValue();
        if (hw > self.cached_completed_epoch) {
            self.cached_completed_epoch = hw;
        }
        return self.cached_completed_epoch;
    }

    /// Lazily reap `pending_free` without issuing an Obj-C `[MTLSharedEvent signaledValue]`
    /// call when `pending_free` is empty (the 99.9%+ steady-state hot path).
    /// When `pending_free` is non-empty, first reaps using `cached_completed_epoch`, then queries
    /// the live event when `force_refresh` is true, backlog reaches >= 8, or every 16th probe so
    /// even a single deferred unpooled buffer is reclaimed promptly once its GPU epoch finishes.
    fn reapPendingLazyLocked(self: *SlabPool, refreshed: *bool, completed: *u64, force_refresh: bool) void {
        if (self.pending_free.items.len == 0) return;

        self.reapCompletedLocked(completed.*);
        if (self.pending_free.items.len == 0) return;

        var should_refresh = force_refresh or self.pending_free.items.len >= 8;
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
        avoid_a: []const *anyopaque,
        avoid_b: []const *anyopaque,
    ) types.Error!PooledBuf {
        const class_opt = sizeClassFor(min_bytes);

        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);

            var refreshed = false;
            var completed = self.cached_completed_epoch;

            if (class_opt) |cidx| {
                const bucket = &self.buckets[cidx];
                if (same_serial_gpu_only) {
                    // Barrier-aware FIFO reuse for GPU-only dispatches on the same serial queue
                    // with ZERO Obj-C `signaledValue()` calls when `pending_free` is empty.
                    if (bucket.items.len > 0) {
                        const has_avoid = (avoid_a.len > 0 or avoid_b.len > 0);
                        if (!has_avoid) {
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
                            };
                        }

                        for (bucket.items, 0..) |ent, idx| {
                            if (!isAvoided(ent.buf.raw, avoid_a, avoid_b)) {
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
                                };
                            }
                        }

                        // All pooled slabs in this class are tracked by the active concurrent encoder.
                        // Prefer a bounded fresh slab for small/medium temps over a GPU-wide barrier.
                        const class_bytes = CLASS_SIZES[cidx];
                        const has_headroom = self.live_pooled_bytes <= self.max_pool_bytes and
                            (self.max_pool_bytes - self.live_pooled_bytes) >= class_bytes;
                        const alloc_fresh = class_bytes <= HAZARD_FRESH_MAX_BYTES and
                            bucket.items.len < HAZARD_FRESH_MAX_BUCKET_LEN and
                            has_headroom;
                        if (!alloc_fresh) {
                            const fallback = bucket.orderedRemove(0);
                            self.live_pooled_bytes -= fallback.capacity;
                            if (self.pending_free.items.len > 0) {
                                self.reapPendingLazyLocked(&refreshed, &completed, false);
                            }
                            return .{
                                .buf = fallback.buf,
                                .class_idx = cidx,
                                .capacity = fallback.capacity,
                                .from_pool = true,
                            };
                        }
                    }
                } else {
                    // CPU-writable acquire: LIFO scan against cached_completed_epoch first (0 Obj-C calls on hit).
                    var i: usize = bucket.items.len;
                    while (i > 0) {
                        i -= 1;
                        if (bucket.items[i].retired_epoch <= completed) {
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
                    // Bucket non-empty but all entries exceed cached_completed_epoch: query live
                    // signaledValue() once so newly-completed slabs are reused instead of reallocating.
                    if (bucket.items.len > 0) {
                        completed = self.refreshCompletedLocked();
                        refreshed = true;
                        var j: usize = bucket.items.len;
                        while (j > 0) {
                            j -= 1;
                            if (bucket.items[j].retired_epoch <= completed) {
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

            // Cache miss: trim idle completed entries if adding this class would exceed max_pool_bytes.
            if (class_opt) |cidx| {
                const alloc_size = CLASS_SIZES[cidx];
                const target = if (self.max_pool_bytes >= alloc_size)
                    self.max_pool_bytes - alloc_size
                else
                    self.max_pool_bytes;
                if (self.live_pooled_bytes > target) {
                    self.evictToLimitLocked(target, completed);
                    if (self.live_pooled_bytes > target and !refreshed) {
                        completed = self.refreshCompletedLocked();
                        refreshed = true;
                        self.evictToLimitLocked(target, completed);
                    }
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

    /// Return a previously acquired buffer to the pool fenced on `last_use_epoch`.
    /// Unpooled buffers (`> MAX_POOLED_BYTES`) or buffers exceeding `max_pool_bytes` are freed
    /// immediately if `last_use_epoch <= cached_completed_epoch`, or deferred to `pending_free`.
    /// Zero Obj-C `signaledValue()` calls on the normal pooled return path.
    pub fn release(self: *SlabPool, pb: PooledBuf, last_use_epoch: u64) void {
        var local_pb = pb;

        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);

        const is_poolable = local_pb.class_idx < NUM_CLASSES and
            local_pb.capacity <= MAX_POOLED_BYTES and
            local_pb.capacity <= self.max_pool_bytes;

        if (!is_poolable) {
            self.freeOrDeferLocked(&local_pb.buf, last_use_epoch);
            return;
        }

        const target = self.max_pool_bytes - local_pb.capacity;
        if (self.live_pooled_bytes > target) {
            self.evictToLimitLocked(target, self.cached_completed_epoch);
            if (self.live_pooled_bytes > target) {
                const completed = self.refreshCompletedLocked();
                if (self.pending_free.items.len > 0) {
                    self.reapCompletedLocked(completed);
                }
                self.evictToLimitLocked(target, completed);
            }
        }

        if (self.live_pooled_bytes > target) {
            // Pool still at capacity with only in-flight slabs: free or defer this buffer.
            self.freeOrDeferLocked(&local_pb.buf, last_use_epoch);
            return;
        }

        self.lru_counter += 1;
        const entry: BucketEntry = .{
            .buf = local_pb.buf,
            .capacity = local_pb.capacity,
            .retired_epoch = last_use_epoch,
            .lru_seq = self.lru_counter,
        };
        self.buckets[local_pb.class_idx].append(self.allocator, entry) catch {
            self.freeOrDeferLocked(&local_pb.buf, last_use_epoch);
            return;
        };
        self.live_pooled_bytes += local_pb.capacity;
    }

    /// Free all `pending_free` buffers whose GPU epoch has completed.
    pub fn reapCompleted(self: *SlabPool) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.pending_free.items.len == 0) return;
        const completed = self.refreshCompletedLocked();
        self.reapCompletedLocked(completed);
    }

    /// Evict and free all idle completed buffers across every size-class bucket.
    /// Any still-in-flight entries in buckets are moved to `pending_free` so they are
    /// freed on the next `reapCompleted` / `acquire` once their GPU epoch completes.
    pub fn clearCache(self: *SlabPool) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);

        const completed = self.refreshCompletedLocked();
        self.reapCompletedLocked(completed);

        var evicted_residency = false;
        for (&self.buckets) |*bucket| {
            var i: usize = 0;
            while (i < bucket.items.len) {
                if (bucket.items[i].retired_epoch <= completed) {
                    var ent = bucket.swapRemove(i);
                    self.live_pooled_bytes -= ent.capacity;
                    if (self.shouldRegisterResidency(ent.buf.len)) {
                        metal.evictBufferResident(self.queue.raw, ent.buf.raw);
                        evicted_residency = true;
                    }
                    ent.buf.deinit();
                } else {
                    const ent = bucket.items[i];
                    if (self.pending_free.append(self.allocator, .{
                        .buf = ent.buf,
                        .retired_epoch = ent.retired_epoch,
                    })) |_| {
                        _ = bucket.swapRemove(i);
                        self.live_pooled_bytes -= ent.capacity;
                    } else |_| {
                        i += 1;
                    }
                }
            }
        }
        if (evicted_residency) {
            metal.commitResidency(self.queue.raw);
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
            self.evictToLimitLocked(limit_bytes, self.cached_completed_epoch);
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

    pub fn cacheLimit(self: *SlabPool) usize {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.max_pool_bytes;
    }

    inline fn shouldRegisterResidency(self: *const SlabPool, byte_len: usize) bool {
        return self.dev.info.backend == .metal and byte_len <= RESIDENCY_MAX_BYTES;
    }

    fn freeImmediateLocked(self: *SlabPool, buf: *buffer.Buffer) void {
        if (self.shouldRegisterResidency(buf.len)) {
            metal.evictBufferResident(self.queue.raw, buf.raw);
            metal.commitResidency(self.queue.raw);
        }
        buf.deinit();
    }

    fn freeOrDeferLocked(self: *SlabPool, buf: *buffer.Buffer, last_use_epoch: u64) void {
        if (last_use_epoch <= self.cached_completed_epoch) {
            self.freeImmediateLocked(buf);
            return;
        }
        self.pending_free.append(self.allocator, .{
            .buf = buf.*,
            .retired_epoch = last_use_epoch,
        }) catch {
            // Host allocator OOM: re-check live event before giving up; if completed now, free safely.
            if (last_use_epoch <= self.refreshCompletedLocked()) {
                self.freeImmediateLocked(buf);
            }
        };
    }

    fn reapCompletedLocked(self: *SlabPool, completed: u64) void {
        if (self.pending_free.items.len == 0) return;
        var evicted_residency = false;
        var i: usize = 0;
        while (i < self.pending_free.items.len) {
            if (self.pending_free.items[i].retired_epoch <= completed) {
                var pf = self.pending_free.swapRemove(i);
                if (self.shouldRegisterResidency(pf.buf.len)) {
                    metal.evictBufferResident(self.queue.raw, pf.buf.raw);
                    evicted_residency = true;
                }
                pf.buf.deinit();
            } else {
                i += 1;
            }
        }
        if (evicted_residency) {
            metal.commitResidency(self.queue.raw);
        }
    }

    fn evictToLimitLocked(self: *SlabPool, target_bytes: usize, completed: u64) void {
        var evicted_residency = false;
        while (self.live_pooled_bytes > target_bytes) {
            var best_class: ?usize = null;
            var best_idx: usize = 0;
            var best_lru: u64 = std.math.maxInt(u64);

            for (&self.buckets, 0..) |*bucket, cidx| {
                for (bucket.items, 0..) |ent, idx| {
                    if (ent.retired_epoch <= completed and ent.lru_seq < best_lru) {
                        best_lru = ent.lru_seq;
                        best_class = cidx;
                        best_idx = idx;
                    }
                }
            }

            const cidx = best_class orelse break;
            var ent = self.buckets[cidx].swapRemove(best_idx);
            self.live_pooled_bytes -= ent.capacity;
            if (self.shouldRegisterResidency(ent.buf.len)) {
                metal.evictBufferResident(self.queue.raw, ent.buf.raw);
                evicted_residency = true;
            }
            ent.buf.deinit();
        }
        if (evicted_residency) {
            metal.commitResidency(self.queue.raw);
        }
    }
};
