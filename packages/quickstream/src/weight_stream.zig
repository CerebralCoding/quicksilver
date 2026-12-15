//! Weight Streaming Primitives for `quickstream`:
//! - `ShardIndex`: Hugging Face `model.safetensors.index.json` parser & tensor-to-shard map.
//! - `LayerPrefetchPlan`: per-layer byte-range table + page-aligned `std.c.madvise` hints.
//! - `WindowStreamer`: deterministic sliding-window prefetch/eviction state machine bounded by `max_resident_bytes`.
//! - `HotSlabCache`: deterministic LRU cache with ref-counted pinning for MoE expert / PLE n-gram slabs.

const std = @import("std");

const Allocator = std.mem.Allocator;

pub const IndexError = error{
    InvalidIndexJson,
    OutOfMemory,
};

pub const MadviseError = error{
    Overflow,
    MadviseFailed,
};

pub const WindowError = error{
    InvalidLayer,
    OutOfMemory,
};

/// Parsed Hugging Face `model.safetensors.index.json` mapping tensor names to shard filenames.
pub const ShardIndex = struct {
    allocator: Allocator,
    /// Owned tensor name -> slice pointing into `shards.items` (stable heap-allocated shard string).
    weight_map: std.StringHashMapUnmanaged([]const u8) = .empty,
    /// Deduplicated, lexicographically sorted list of shard filenames.
    shards: std.ArrayListUnmanaged([]u8) = .empty,
    /// Total tensor count tracked in `weight_map`.
    total_tensors: usize = 0,
    /// Optional `metadata.total_size` field from the index JSON when present.
    total_size_bytes: ?u64 = null,

    /// Parse a Hugging Face `model.safetensors.index.json` payload.
    pub fn parseJson(allocator: Allocator, json_bytes: []const u8) IndexError!ShardIndex {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidIndexJson,
        };
        defer parsed.deinit();

        if (parsed.value != .object) return error.InvalidIndexJson;
        const root_obj = parsed.value.object;

        var self: ShardIndex = .{
            .allocator = allocator,
        };
        errdefer self.deinit();

        if (root_obj.get("metadata")) |meta_val| {
            if (meta_val == .object) {
                if (meta_val.object.get("total_size")) |ts_val| {
                    switch (ts_val) {
                        .integer => |iv| {
                            if (iv >= 0) self.total_size_bytes = @intCast(iv);
                        },
                        .number_string => |ns| {
                            self.total_size_bytes = std.fmt.parseInt(u64, ns, 10) catch null;
                        },
                        else => {},
                    }
                }
            }
        }

        const wm_val = root_obj.get("weight_map") orelse return error.InvalidIndexJson;
        if (wm_val != .object) return error.InvalidIndexJson;

        var shard_dedup: std.StringHashMapUnmanaged([]u8) = .empty;
        defer shard_dedup.deinit(allocator);

        var it = wm_val.object.iterator();
        while (it.next()) |kv| {
            const tensor_name = kv.key_ptr.*;
            if (tensor_name.len == 0) return error.InvalidIndexJson;
            if (kv.value_ptr.* != .string) return error.InvalidIndexJson;
            const shard_name = kv.value_ptr.string;
            if (shard_name.len == 0) return error.InvalidIndexJson;

            const shard_owned = if (shard_dedup.get(shard_name)) |existing_shard|
                existing_shard
            else blk: {
                const duped_shard = try allocator.dupe(u8, shard_name);
                {
                    errdefer allocator.free(duped_shard);
                    try self.shards.append(allocator, duped_shard);
                }
                try shard_dedup.put(allocator, duped_shard, duped_shard);
                break :blk duped_shard;
            };

            if (self.weight_map.getEntry(tensor_name)) |existing_entry| {
                existing_entry.value_ptr.* = shard_owned;
            } else {
                const duped_tensor = try allocator.dupe(u8, tensor_name);
                errdefer allocator.free(duped_tensor);
                try self.weight_map.put(allocator, duped_tensor, shard_owned);
            }
        }

        // Deterministic lexicographic ordering of unique shard filenames.
        std.mem.sort([]u8, self.shards.items, {}, struct {
            fn lessThan(_: void, a: []u8, b: []u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lessThan);

        self.total_tensors = self.weight_map.count();
        return self;
    }

    pub fn deinit(self: *ShardIndex) void {
        var kit = self.weight_map.keyIterator();
        while (kit.next()) |k| {
            self.allocator.free(k.*);
        }
        self.weight_map.deinit(self.allocator);

        for (self.shards.items) |s| {
            self.allocator.free(s);
        }
        self.shards.deinit(self.allocator);
        self.total_tensors = 0;
        self.total_size_bytes = null;
    }

    /// Look up the shard filename containing `tensor_name`, or `null` if not present.
    pub fn shardForTensor(self: *const ShardIndex, tensor_name: []const u8) ?[]const u8 {
        return self.weight_map.get(tensor_name);
    }

    /// Return the deduplicated, sorted list of shard filenames.
    pub fn uniqueShards(self: *const ShardIndex) []const []u8 {
        return self.shards.items;
    }

    /// Number of unique shard files referenced by this index.
    pub fn shardCount(self: *const ShardIndex) usize {
        return self.shards.items.len;
    }

    /// Total number of tensors mapped by this index.
    pub fn tensorCount(self: *const ShardIndex) usize {
        return self.total_tensors;
    }
};

/// Contiguous byte range inside a weight mapping belonging to a single transformer layer.
pub const LayerRange = struct {
    layer_id: u32,
    offset: usize,
    len: usize,
};

fn issueMadvise(base_ptr: [*]const u8, offset: usize, len: usize, advice: u32) MadviseError!void {
    if (len == 0) return;

    const page_sz = std.heap.pageSize();
    const raw_start = std.math.add(usize, @intFromPtr(base_ptr), offset) catch return error.Overflow;
    const aligned_start = std.mem.alignBackward(usize, raw_start, page_sz);
    if (aligned_start == 0) return error.MadviseFailed;
    const delta = raw_start - aligned_start;
    const raw_span = std.math.add(usize, len, delta) catch return error.Overflow;
    if (raw_span > std.math.maxInt(usize) - (page_sz - 1)) return error.Overflow;
    const aligned_len = std.mem.alignForward(usize, raw_span, page_sz);

    const aligned_ptr: *align(std.heap.page_size_min) anyopaque = @ptrFromInt(aligned_start);
    const rc = std.c.madvise(aligned_ptr, aligned_len, advice);
    if (rc != 0) return error.MadviseFailed;
}

/// Per-layer byte-range plan and OS page-cache advisory helper for mmap-backed weight files.
pub const LayerPrefetchPlan = struct {
    allocator: Allocator,
    ranges: std.ArrayListUnmanaged(LayerRange) = .empty,

    pub fn init(allocator: Allocator) LayerPrefetchPlan {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *LayerPrefetchPlan) void {
        self.ranges.deinit(self.allocator);
    }

    /// Append a layer byte range to the prefetch plan.
    pub fn addLayer(self: *LayerPrefetchPlan, layer_id: u32, offset: usize, len: usize) Allocator.Error!void {
        try self.ranges.append(self.allocator, .{
            .layer_id = layer_id,
            .offset = offset,
            .len = len,
        });
    }

    /// Look up the byte range registered for `layer_id`.
    pub fn rangeForLayer(self: *const LayerPrefetchPlan, layer_id: u32) ?LayerRange {
        for (self.ranges.items) |r| {
            if (r.layer_id == layer_id) return r;
        }
        return null;
    }

    pub fn layerCount(self: *const LayerPrefetchPlan) usize {
        return self.ranges.items.len;
    }

    pub fn totalBytes(self: *const LayerPrefetchPlan) usize {
        var acc: usize = 0;
        for (self.ranges.items) |r| {
            acc +|= r.len;
        }
        return acc;
    }

    /// Issue a page-aligned `MADV_WILLNEED` hint for `[base_ptr + offset, base_ptr + offset + len)`.
    /// Safe no-op when `len == 0`.
    pub fn adviseWillNeed(base_ptr: [*]const u8, offset: usize, len: usize) MadviseError!void {
        return issueMadvise(base_ptr, offset, len, std.posix.MADV.WILLNEED);
    }

    /// Issue a page-aligned `MADV_DONTNEED` hint for `[base_ptr + offset, base_ptr + offset + len)`.
    /// Safe no-op when `len == 0`.
    pub fn adviseDontNeed(base_ptr: [*]const u8, offset: usize, len: usize) MadviseError!void {
        return issueMadvise(base_ptr, offset, len, std.posix.MADV.DONTNEED);
    }

    /// Issue `MADV_WILLNEED` for a registered `layer_id` (no-op if unregistered or zero-length).
    pub fn adviseLayerWillNeed(self: *const LayerPrefetchPlan, base_ptr: [*]const u8, layer_id: u32) MadviseError!void {
        const r = self.rangeForLayer(layer_id) orelse return;
        return issueMadvise(base_ptr, r.offset, r.len, std.posix.MADV.WILLNEED);
    }

    /// Issue `MADV_DONTNEED` for a registered `layer_id` (no-op if unregistered or zero-length).
    pub fn adviseLayerDontNeed(self: *const LayerPrefetchPlan, base_ptr: [*]const u8, layer_id: u32) MadviseError!void {
        const r = self.rangeForLayer(layer_id) orelse return;
        return issueMadvise(base_ptr, r.offset, r.len, std.posix.MADV.DONTNEED);
    }
};

/// Result of `WindowStreamer.advanceToLayer`: lists of layer IDs to evict and prefetch.
pub const WindowStep = struct {
    allocator: Allocator,
    /// Layer IDs to prefetch (in ascending window order starting at the active layer).
    prefetch: []u32,
    /// Layer IDs evicted to stay within `max_resident_bytes` (in deterministic LRU order).
    evict: []u32,

    pub fn deinit(self: *WindowStep) void {
        self.allocator.free(self.prefetch);
        self.allocator.free(self.evict);
        self.prefetch = &.{};
        self.evict = &.{};
    }
};

const WindowLayerState = struct {
    layer_id: u32,
    byte_len: usize,
    resident: bool = false,
    last_touch: u64 = 0,
};

/// Deterministic sliding-window layer streamer that decides which layers to prefetch
/// and which resident layers to evict as inference advances through layers `0..L-1`.
pub const WindowStreamer = struct {
    allocator: Allocator,
    layers: []WindowLayerState,
    active_layer: u32 = 0,
    lookahead: usize,
    resident_bytes: usize = 0,
    max_resident_bytes: usize,
    tick: u64 = 0,

    pub fn init(
        allocator: Allocator,
        plan: *const LayerPrefetchPlan,
        lookahead: usize,
        max_resident_bytes: usize,
    ) Allocator.Error!WindowStreamer {
        const layers = try allocator.alloc(WindowLayerState, plan.ranges.items.len);
        for (plan.ranges.items, 0..) |r, idx| {
            layers[idx] = .{
                .layer_id = r.layer_id,
                .byte_len = r.len,
                .resident = false,
                .last_touch = 0,
            };
        }
        return .{
            .allocator = allocator,
            .layers = layers,
            .active_layer = if (layers.len > 0) layers[0].layer_id else 0,
            .lookahead = lookahead,
            .resident_bytes = 0,
            .max_resident_bytes = max_resident_bytes,
            .tick = 0,
        };
    }

    pub fn deinit(self: *WindowStreamer) void {
        self.allocator.free(self.layers);
        self.layers = &.{};
        self.resident_bytes = 0;
    }

    fn findLayerIndex(self: *const WindowStreamer, layer_id: u32) ?usize {
        for (self.layers, 0..) |st, idx| {
            if (st.layer_id == layer_id) return idx;
        }
        return null;
    }

    /// Advance the streamer to `layer`, returning which layers must be evicted to respect
    /// `max_resident_bytes` and which layers in `[layer, layer + lookahead]` should be prefetched.
    ///
    /// Invariant: `self.resident_bytes <= self.max_resident_bytes` always holds on return.
    pub fn advanceToLayer(self: *WindowStreamer, layer: u32) WindowError!WindowStep {
        const active_idx = self.findLayerIndex(layer) orelse return error.InvalidLayer;
        self.active_layer = layer;

        const win_end = @min(self.layers.len, active_idx +| self.lookahead +| 1);

        var prefetch_list: std.ArrayListUnmanaged(u32) = .empty;
        errdefer prefetch_list.deinit(self.allocator);
        var evict_list: std.ArrayListUnmanaged(u32) = .empty;
        errdefer evict_list.deinit(self.allocator);

        // Refresh timestamps for layers already resident inside the active lookahead window.
        for (active_idx..win_end) |idx| {
            if (self.layers[idx].resident) {
                self.tick += 1;
                self.layers[idx].last_touch = self.tick;
            }
        }

        // Bring each missing layer in the target window `[active_idx .. win_end)` into residency
        // in priority order (active layer first, then ascending lookahead order).
        for (active_idx..win_end) |target_idx| {
            if (self.layers[target_idx].resident) continue;
            const need = self.layers[target_idx].byte_len;
            if (need > self.max_resident_bytes) continue;

            // Evict resident layers outside `[active_idx .. target_idx]` until `need` fits.
            // Prefer evicting non-window layers in strict LRU order (oldest `last_touch`,
            // lowest index tie-break); if still short for a higher-priority layer, evict
            // farthest lookahead layers (`idx > target_idx`) furthest-first.
            while (self.resident_bytes +| need > self.max_resident_bytes) {
                var victim: ?usize = null;
                var best_tick: u64 = std.math.maxInt(u64);

                for (self.layers, 0..) |st, idx| {
                    if (!st.resident) continue;
                    if (idx >= active_idx and idx < win_end) continue;
                    if (victim == null or st.last_touch < best_tick) {
                        best_tick = st.last_touch;
                        victim = idx;
                    }
                }

                if (victim == null) {
                    // Only layers inside `[active_idx .. win_end)` remain; evict farthest lookahead
                    // strictly beyond `target_idx` so the active / nearer layer always wins.
                    var rev_idx: usize = win_end;
                    while (rev_idx > target_idx + 1) {
                        rev_idx -= 1;
                        if (self.layers[rev_idx].resident) {
                            victim = rev_idx;
                            break;
                        }
                    }
                }

                const vic_idx = victim orelse break;
                self.layers[vic_idx].resident = false;
                self.resident_bytes -= self.layers[vic_idx].byte_len;
                try evict_list.append(self.allocator, self.layers[vic_idx].layer_id);
            }

            if (self.resident_bytes +| need <= self.max_resident_bytes) {
                self.tick += 1;
                self.layers[target_idx].resident = true;
                self.layers[target_idx].last_touch = self.tick;
                self.resident_bytes += need;
                try prefetch_list.append(self.allocator, self.layers[target_idx].layer_id);
            }
        }

        const prefetch_owned = try prefetch_list.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(prefetch_owned);
        const evict_owned = try evict_list.toOwnedSlice(self.allocator);

        return .{
            .allocator = self.allocator,
            .prefetch = prefetch_owned,
            .evict = evict_owned,
        };
    }

    /// Issue OS `madvise` hints corresponding to a `WindowStep` (evictions first, then prefetches).
    pub fn applyStep(
        plan: *const LayerPrefetchPlan,
        base_ptr: [*]const u8,
        step: *const WindowStep,
    ) MadviseError!void {
        for (step.evict) |lid| {
            try plan.adviseLayerDontNeed(base_ptr, lid);
        }
        for (step.prefetch) |lid| {
            try plan.adviseLayerWillNeed(base_ptr, lid);
        }
    }

    pub fn isResident(self: *const WindowStreamer, layer_id: u32) bool {
        const idx = self.findLayerIndex(layer_id) orelse return false;
        return self.layers[idx].resident;
    }

    pub fn residentLayerCount(self: *const WindowStreamer) usize {
        var count: usize = 0;
        for (self.layers) |st| {
            if (st.resident) count += 1;
        }
        return count;
    }
};

pub const SlabEntry = struct {
    slab_id: u64,
    byte_size: usize,
    pin_count: u32 = 0,
    last_touch: u64 = 0,
};

pub const TouchOutcome = enum(u8) {
    hit,
    miss_inserted,
    miss_rejected,
};

/// Deterministic LRU cache bounded by `max_bytes` for hot MoE expert and PLE n-gram slabs.
/// Pinned slabs (`pin_count > 0`) are never evicted; unpinned slabs evict strictly by oldest
/// `last_touch` (tie-break: lowest `slab_id`).
pub const HotSlabCache = struct {
    allocator: Allocator,
    max_bytes: usize,
    resident_bytes: usize = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
    tick: u64 = 0,
    entries: std.AutoHashMapUnmanaged(u64, SlabEntry) = .empty,

    pub fn init(allocator: Allocator, max_bytes: usize) HotSlabCache {
        return .{
            .allocator = allocator,
            .max_bytes = max_bytes,
        };
    }

    pub fn deinit(self: *HotSlabCache) void {
        self.entries.deinit(self.allocator);
        self.resident_bytes = 0;
    }

    /// Returns `true` if `slab_id` is currently resident in the cache.
    pub fn isResident(self: *const HotSlabCache, slab_id: u64) bool {
        return self.entries.contains(slab_id);
    }

    /// Increment the pin ref-count of a resident slab so it cannot be evicted.
    /// Returns `false` if `slab_id` is not resident.
    pub fn pin(self: *HotSlabCache, slab_id: u64) bool {
        const entry = self.entries.getPtr(slab_id) orelse return false;
        entry.pin_count +|= 1;
        return true;
    }

    /// Decrement the pin ref-count of a resident slab (saturating at 0).
    /// Returns `false` if `slab_id` is not resident.
    pub fn unpin(self: *HotSlabCache, slab_id: u64) bool {
        const entry = self.entries.getPtr(slab_id) orelse return false;
        if (entry.pin_count > 0) entry.pin_count -= 1;
        return true;
    }

    /// Evict unpinned slabs in deterministic LRU order (oldest `last_touch`, lowest `slab_id`
    /// tie-break) until `resident_bytes + need_bytes <= max_bytes` or no unpinned slabs remain.
    /// Returns the total bytes freed.
    pub fn evictToFit(self: *HotSlabCache, need_bytes: usize) usize {
        var freed_bytes: usize = 0;

        while (self.resident_bytes +| need_bytes > self.max_bytes) {
            var best_id: ?u64 = null;
            var best_tick: u64 = std.math.maxInt(u64);

            var it = self.entries.valueIterator();
            while (it.next()) |entry| {
                if (entry.pin_count > 0) continue;
                if (best_id == null or
                    entry.last_touch < best_tick or
                    (entry.last_touch == best_tick and entry.slab_id < best_id.?))
                {
                    best_tick = entry.last_touch;
                    best_id = entry.slab_id;
                }
            }

            const vic_id = best_id orelse break;
            const removed = self.entries.fetchRemove(vic_id).?;
            self.resident_bytes -= removed.value.byte_size;
            freed_bytes += removed.value.byte_size;
            self.evictions += 1;
        }

        return freed_bytes;
    }

    /// Record an access to `slab_id` of size `byte_size`.
    /// - If already resident: updates LRU timestamp, increments `hits`, returns `.hit`.
    /// - If absent: increments `misses`, evicts unpinned LRU slabs to make room, inserts and
    ///   returns `.miss_inserted` (or `.miss_rejected` if `byte_size` cannot fit alongside pinned slabs).
    pub fn touch(self: *HotSlabCache, slab_id: u64, byte_size: usize) Allocator.Error!TouchOutcome {
        self.tick += 1;
        const now = self.tick;

        if (self.entries.getPtr(slab_id)) |existing| {
            self.hits += 1;
            existing.last_touch = now;
            if (byte_size < existing.byte_size) {
                self.resident_bytes -= (existing.byte_size - byte_size);
                existing.byte_size = byte_size;
            } else if (byte_size > existing.byte_size) {
                const delta = byte_size - existing.byte_size;
                // Temporarily guard `existing` from self-eviction during resize.
                existing.pin_count +|= 1;
                _ = self.evictToFit(delta);
                if (self.entries.getPtr(slab_id)) |still_here| {
                    if (still_here.pin_count > 0) still_here.pin_count -= 1;
                    if (self.resident_bytes +| delta <= self.max_bytes) {
                        self.resident_bytes += delta;
                        still_here.byte_size = byte_size;
                    }
                }
            }
            return .hit;
        }

        self.misses += 1;
        if (byte_size > self.max_bytes) return .miss_rejected;

        _ = self.evictToFit(byte_size);
        if (self.resident_bytes +| byte_size > self.max_bytes) return .miss_rejected;

        try self.entries.put(self.allocator, slab_id, .{
            .slab_id = slab_id,
            .byte_size = byte_size,
            .pin_count = 0,
            .last_touch = now,
        });
        self.resident_bytes += byte_size;
        return .miss_inserted;
    }

    pub fn entryCount(self: *const HotSlabCache) usize {
        return self.entries.count();
    }

    pub fn availableBytes(self: *const HotSlabCache) usize {
        return self.max_bytes -| self.resident_bytes;
    }

    pub fn hitRate(self: *const HotSlabCache) f64 {
        const total = self.hits + self.misses;
        if (total == 0) return 0.0;
        return @as(f64, @floatFromInt(self.hits)) / @as(f64, @floatFromInt(total));
    }
};
