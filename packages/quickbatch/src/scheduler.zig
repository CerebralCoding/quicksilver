//! `Scheduler` — Continuous Batching, Memory Admission & Chunked Prefill-Interleave Planner.
//!
//! Integrates `RadixPrefixCache` and `SlotPool` into a deterministic, zero-stub serving scheduler:
//! - Memory admission controller with `Bill.fits()` / `Bill.fitsAfterEviction()` crediting ONLY
//!   provably `reclaimable` cache bytes (never pinned residency or the prompt's own matched prefix).
//! - Priority (`background` / `normal` / `high`) + anti-starvation aging + exclusive single-flight
//!   admission without head-of-line blocking + memory-hold drain guard.
//! - Chunked prefill budgeting with deterministic count- and wall-time-weighted decode interleaving
//!   (`decode_share_bps`) plus chunk-boundary preemption for small / high-priority prompts.
//! - Zero-allocation `B=1..64` `StepPlan` output (`.idle` | `.prefill_chunk` | `.decode_batch`)
//!   carrying active slot IDs, token offsets/counts, speculative draft widths, prefix restore
//!   offsets, and SSM/GDN checkpoint handles.

const std = @import("std");
const radix_mod = @import("radix_cache.zig");
const slot_mod = @import("slot_pool.zig");

const Allocator = std.mem.Allocator;

pub const RadixPrefixCache = radix_mod.RadixPrefixCache;
pub const SlotPool = slot_mod.SlotPool;
pub const Slot = slot_mod.Slot;
pub const SlotPhase = slot_mod.SlotPhase;
pub const RollbackResult = slot_mod.RollbackResult;

pub const MAX_BATCH_SIZE: usize = 64;
pub const MAX_DECODE_SHARE_BPS: u16 = 9000; // 90% max decode share (mirrors PREFILL_DECODE_SHARE_MAX)

pub const SUBMIT_FLAG_EXCLUSIVE: u8 = 1 << 0;
pub const SUBMIT_FLAG_SKIP_PREFIX_CACHE: u8 = 1 << 1;
pub const SUBMIT_FLAG_SPECULATIVE: u8 = 1 << 2;

pub const STEP_ITEM_FLAG_PREFIX_RESTORED: u8 = 1 << 0;
pub const STEP_ITEM_FLAG_LAST_PREFILL_CHUNK: u8 = 1 << 1;
pub const STEP_ITEM_FLAG_SPECULATIVE: u8 = 1 << 2;

pub const Error = error{
    InvalidConfig,
    InvalidRequest,
    DuplicateRequestId,
    RequestNotFound,
    InvalidPhase,
    RefusedMemory,
    OutOfKvPages,
    OutOfMemory,
};

pub const Priority = enum(u8) {
    background = 0,
    normal = 1,
    high = 2,
};

pub const StepKind = enum(u8) {
    idle = 0,
    prefill_chunk = 1,
    decode_batch = 2,
};

pub const AdmissionVerdict = enum(i32) {
    admit = 0,
    evict_and_admit = 1,
    hold_for_memory = 2,
    refuse = 3,
};

/// Memory admission bill (pinned C ABI layout).
///
/// Proven invariant (`admit.zig` / `abi/engine.zig`):
/// - `evictable`: total resident cache bytes (pinned + unpinned).
/// - `reclaimable`: bytes provably freeable right now (excluding pinned nodes AND any unpinned
///   prefix that this prompt itself will match and pin upon restore).
/// - `fitsAfterEviction()` credits ONLY `reclaimable`, NEVER `evictable`.
pub const Bill = extern struct {
    needed: u64 = 0,
    available: u64 = 0,
    evictable: u64 = 0,
    reclaimable: u64 = 0,
    chunk: u64 = 0,

    pub fn fits(self: Bill) bool {
        return self.needed <= self.available;
    }

    pub fn evictionCredit(self: Bill) u64 {
        return self.reclaimable;
    }

    pub fn fitsAfterEviction(self: Bill) bool {
        return self.needed <= self.available +| self.evictionCredit();
    }

    pub fn pinnedResidentBytes(self: Bill) u64 {
        return self.evictable -| self.evictionCredit();
    }
};

pub const SchedulerConfig = extern struct {
    max_batch_size: u16 = 64,
    max_draft_tokens: u16 = 8,
    /// Speculative decoding is enabled when active decode batch `<= batch_spec_max_slots`.
    batch_spec_max_slots: u16 = 1,
    /// Decode wall-time share in basis points (0..9000, default 2500 = 25%).
    decode_share_bps: u16 = 2500,
    total_kv_pages: u32 = 4096,
    page_size: u32 = 16,
    max_prefill_chunk_tokens: u32 = 2048,
    /// Prefill chunk cap while other slots are actively decoding (smooths ITL).
    interleave_prefill_chunk_tokens: u32 = 1024,
    /// Minimum decode batch rounds owed after each prefill chunk when decoders exist.
    interleave_decode_rounds: u32 = 1,
    /// Upper bound on consecutive interleaved decode rounds between prefill chunks.
    max_interleave_decode_rounds: u32 = 8,
    /// Small-tail boundary admission threshold (tokens).
    boundary_max_tail: u32 = 1024,
    /// High-priority boundary admission threshold (tokens).
    priority_max_tail: u32 = 8192,
    bytes_per_page: u64 = slot_mod.DEFAULT_BYTES_PER_PAGE,
    /// Total KV + transient memory budget (0 = derive from `total_kv_pages * bytes_per_page`).
    memory_budget_bytes: u64 = 0,
    /// Optional soft cap on radix prefix cache residency (0 = share `memory_budget_bytes`).
    radix_max_bytes: u64 = 0,
};

pub const SubmitRequest = struct {
    request_id: u64,
    prompt_tokens: []const i32,
    max_new_tokens: u32,
    priority: Priority = .normal,
    exclusive: bool = false,
    skip_prefix_cache: bool = false,
    speculative_enabled: bool = false,
    transient_extra_bytes: u64 = 0,
};

pub const StepItem = extern struct {
    request_id: u64 = 0,
    slot_id: u16 = 0,
    priority: u8 = 1,
    flags: u8 = 0,
    token_offset: u32 = 0,
    token_count: u32 = 0,
    draft_width: u16 = 0,
    _pad0: u16 = 0,
    cache_restore_offset: u32 = 0,
    kv_len: u32 = 0,
    ssm_checkpoint_handle: u64 = 0,
};

pub const StepPlan = extern struct {
    kind: u8 = @intFromEnum(StepKind.idle),
    item_count: u8 = 0,
    _pad0: [2]u8 = .{ 0, 0 },
    step_id: u32 = 0,
    total_tokens: u32 = 0,
    evicted_pages: u32 = 0,
    evicted_bytes: u64 = 0,
    items: [MAX_BATCH_SIZE]StepItem = @splat(.{}),

    pub fn stepKind(self: *const StepPlan) StepKind {
        return @enumFromInt(self.kind);
    }

    pub fn slice(self: *const StepPlan) []const StepItem {
        return self.items[0..self.item_count];
    }
};

pub const SchedulerStats = extern struct {
    pending_count: u32 = 0,
    active_slots: u32 = 0,
    prefilling_slots: u32 = 0,
    decoding_slots: u32 = 0,
    free_pages: u32 = 0,
    cached_pages: u32 = 0,
    total_steps: u64 = 0,
    live_reserved_bytes: u64 = 0,
    evictable_cache_bytes: u64 = 0,
    reclaimable_cache_bytes: u64 = 0,
    available_memory_bytes: u64 = 0,
};

const PendingRequest = struct {
    request_id: u64,
    prompt_tokens: []i32,
    max_new_tokens: u32,
    priority: Priority,
    flags: u8,
    transient_extra_bytes: u64,
    enqueued_step: u64,
    held_since_step: ?u64 = null,
};

pub const Scheduler = struct {
    allocator: Allocator,
    cfg: SchedulerConfig,
    slot_pool: SlotPool,
    radix_cache: RadixPrefixCache,

    pending: std.ArrayListUnmanaged(PendingRequest) = .empty,
    /// Maps active `request_id -> slot_id` in O(1).
    active_map: std.AutoHashMapUnmanaged(u64, u16) = .empty,

    // Memory & fairness state.
    live_reserved_bytes: u64 = 0,
    step_counter: u64 = 0,
    starvation_age_steps: u64 = 32,
    held_drain_steps: u64 = 16,

    // Prefill-decode interleave state.
    owed_decode_rounds: u32 = 0,
    interleave_decode_streak: u32 = 0,
    decode_budget_ns: u64 = 0,
    decode_spent_ns: u64 = 0,

    pub fn init(allocator: Allocator, cfg: SchedulerConfig) Error!Scheduler {
        if (cfg.max_batch_size == 0 or cfg.max_batch_size > MAX_BATCH_SIZE or
            cfg.total_kv_pages == 0 or cfg.page_size == 0 or
            cfg.max_prefill_chunk_tokens == 0 or cfg.interleave_prefill_chunk_tokens == 0 or
            cfg.bytes_per_page == 0 or cfg.decode_share_bps > MAX_DECODE_SHARE_BPS)
        {
            return Error.InvalidConfig;
        }

        var slot_pool = SlotPool.init(allocator, .{
            .max_slots = cfg.max_batch_size,
            .total_pages = cfg.total_kv_pages,
            .page_size = cfg.page_size,
            .bytes_per_page = cfg.bytes_per_page,
        }) catch |err| return switch (err) {
            error.OutOfMemory => Error.OutOfMemory,
            else => Error.InvalidConfig,
        };
        errdefer slot_pool.deinit();

        const radix_cache = RadixPrefixCache.initWithConfig(
            allocator,
            cfg.page_size,
            cfg.bytes_per_page,
            cfg.radix_max_bytes,
        ) catch |err| return switch (err) {
            error.OutOfMemory => Error.OutOfMemory,
            else => Error.InvalidConfig,
        };

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .slot_pool = slot_pool,
            .radix_cache = radix_cache,
        };
    }

    pub fn deinit(self: *Scheduler) void {
        for (self.pending.items) |req| {
            self.allocator.free(req.prompt_tokens);
        }
        self.pending.deinit(self.allocator);
        self.active_map.deinit(self.allocator);
        self.radix_cache.deinit();
        self.slot_pool.deinit();
    }

    // ── Memory Budget & Admission Controller ─────────────────────────────────

    pub fn effectiveMemoryBudget(self: *const Scheduler) u64 {
        if (self.cfg.memory_budget_bytes > 0) return self.cfg.memory_budget_bytes;
        return @as(u64, self.cfg.total_kv_pages) *| self.cfg.bytes_per_page;
    }

    pub fn availableMemoryBytes(self: *const Scheduler) u64 {
        const budget = self.effectiveMemoryBudget();
        const used = self.live_reserved_bytes +| self.radix_cache.evictableBytes();
        return budget -| used;
    }

    /// Compute the prompt-aware memory admission `Bill` (read-only, zero side effects).
    /// Credits ONLY provably reclaimable cache bytes (excluding both active pinned chains AND
    /// any unpinned prefix this prompt itself will restore and pin).
    pub fn computeBill(
        self: *const Scheduler,
        prompt_tokens: []const i32,
        max_new_tokens: u32,
        skip_prefix_cache: bool,
        transient_extra_bytes: u64,
    ) Bill {
        const total_tokens: u32 = @intCast(@min(prompt_tokens.len + @as(usize, max_new_tokens), std.math.maxInt(u32)));
        const total_pages = self.slot_pool.pagesForTokens(total_tokens);
        const peek = if (skip_prefix_cache) radix_mod.PeekResult{} else self.radix_cache.peekPrefix(prompt_tokens);
        const new_pages = total_pages -| peek.matched_pages;
        const needed = (@as(u64, new_pages) *| self.cfg.bytes_per_page) +| transient_extra_bytes;
        const evictable = self.radix_cache.evictableBytes();
        const reclaimable = if (skip_prefix_cache)
            self.radix_cache.reclaimableBytes()
        else
            self.radix_cache.reclaimableBytesFor(prompt_tokens);
        const chunk: u64 = if (self.slot_pool.decoding_count > 0)
            @min(self.cfg.max_prefill_chunk_tokens, self.cfg.interleave_prefill_chunk_tokens)
        else
            self.cfg.max_prefill_chunk_tokens;

        return .{
            .needed = needed,
            .available = self.availableMemoryBytes(),
            .evictable = evictable,
            .reclaimable = reclaimable,
            .chunk = chunk,
        };
    }

    /// Evaluate admission verdict for a candidate request using `Bill.fits()` / `Bill.fitsAfterEviction()`.
    pub fn checkAdmission(
        self: *const Scheduler,
        prompt_tokens: []const i32,
        max_new_tokens: u32,
        skip_prefix_cache: bool,
        transient_extra_bytes: u64,
        out_bill: ?*Bill,
    ) AdmissionVerdict {
        const bill = self.computeBill(prompt_tokens, max_new_tokens, skip_prefix_cache, transient_extra_bytes);
        if (out_bill) |b| b.* = bill;
        if (bill.fits()) return .admit;
        if (bill.fitsAfterEviction()) return .evict_and_admit;
        // Never hold an intrinsically impossible request whose own bill exceeds the total budget.
        if (bill.needed > self.effectiveMemoryBudget()) return .refuse;
        // If active slots hold memory or pins, hold in queue until they drain.
        if (self.slot_pool.active_count > 0) return .hold_for_memory;
        // Even with 0 active slots and all reclaimable cache evicted, this request cannot fit.
        return .refuse;
    }

    /// Evict at least `want_bytes` from `radix_cache` and return freed physical pages to `slot_pool`.
    pub fn evictFromCache(self: *Scheduler, want_bytes: u64) radix_mod.TrimResult {
        var total: radix_mod.TrimResult = .{};
        if (want_bytes == 0) return total;

        var buf: [256]u32 = undefined;
        while (total.freed_bytes < want_bytes) {
            const rem = want_bytes - total.freed_bytes;
            const res = self.radix_cache.trimCollect(rem, &buf);
            if (res.freed_pages == 0) break;
            for (buf[0..res.freed_pages]) |pid| {
                self.slot_pool.releasePage(pid) catch {};
            }
            total.freed_bytes += res.freed_bytes;
            total.freed_pages += res.freed_pages;
            total.evicted_nodes += res.evicted_nodes;
        }
        return total;
    }

    /// Trim excess cache residency above `radix_max_bytes` (if configured).
    fn enforceRadixCap(self: *Scheduler) radix_mod.TrimResult {
        const over = self.radix_cache.overBudgetBytes();
        if (over == 0) return .{};
        return self.evictFromCache(over);
    }

    // ── Submission & Cancellation ────────────────────────────────────────────

    fn requestExists(self: *const Scheduler, request_id: u64) bool {
        if (self.active_map.contains(request_id)) return true;
        for (self.pending.items) |p| {
            if (p.request_id == request_id) return true;
        }
        return false;
    }

    pub fn submit(self: *Scheduler, req: SubmitRequest) Error!void {
        if (req.request_id == 0 or req.prompt_tokens.len == 0 or req.max_new_tokens == 0) {
            return Error.InvalidRequest;
        }
        if (self.requestExists(req.request_id)) {
            return Error.DuplicateRequestId;
        }

        const verdict = self.checkAdmission(
            req.prompt_tokens,
            req.max_new_tokens,
            req.skip_prefix_cache,
            req.transient_extra_bytes,
            null,
        );
        if (verdict == .refuse) {
            return Error.RefusedMemory;
        }

        const prompt_copy = self.allocator.dupe(i32, req.prompt_tokens) catch return Error.OutOfMemory;
        errdefer self.allocator.free(prompt_copy);

        var flags: u8 = 0;
        if (req.exclusive) flags |= SUBMIT_FLAG_EXCLUSIVE;
        if (req.skip_prefix_cache) flags |= SUBMIT_FLAG_SKIP_PREFIX_CACHE;
        if (req.speculative_enabled) flags |= SUBMIT_FLAG_SPECULATIVE;

        self.pending.append(self.allocator, .{
            .request_id = req.request_id,
            .prompt_tokens = prompt_copy,
            .max_new_tokens = req.max_new_tokens,
            .priority = req.priority,
            .flags = flags,
            .transient_extra_bytes = req.transient_extra_bytes,
            .enqueued_step = self.step_counter,
        }) catch return Error.OutOfMemory;
    }

    /// Cancel a pending or active request cleanly (idempotent: returns `false` if unknown).
    pub fn cancel(self: *Scheduler, request_id: u64) bool {
        // 1. Check pending queue.
        for (self.pending.items, 0..) |req, idx| {
            if (req.request_id == request_id) {
                self.allocator.free(req.prompt_tokens);
                _ = self.pending.orderedRemove(idx);
                return true;
            }
        }
        // 2. Check active slots.
        const kv = self.active_map.fetchRemove(request_id) orelse return false;
        const slot_id = kv.value;
        self.teardownSlot(slot_id, false);
        return true;
    }

    /// Unpin prefix chain, release reservation, and free slot back to `slot_pool`.
    fn teardownSlot(self: *Scheduler, slot_id: u16, commit_prefix: bool) void {
        const s = self.slot_pool.get(slot_id) catch return;
        if (commit_prefix and (s.flags & SUBMIT_FLAG_SKIP_PREFIX_CACHE) == 0) {
            self.commitSlotPrefixToCache(slot_id);
        }
        if (s.prefix_leaf_node != 0) {
            self.radix_cache.unpinChain(s.prefix_leaf_node);
            s.prefix_leaf_node = 0;
        }
        self.live_reserved_bytes -|= s.reserved_bytes;
        s.reserved_bytes = 0;
        self.slot_pool.releaseImmediate(slot_id) catch {};
        _ = self.enforceRadixCap();
    }

    /// Commit any full uncommitted KV pages on `slot_id` into `radix_cache`, retaining refcounts
    /// for newly inserted pages and moving the slot's pinned leaf to the extended chain.
    fn commitSlotPrefixToCache(self: *Scheduler, slot_id: u16) void {
        const s = self.slot_pool.get(slot_id) catch return;
        const ps: usize = self.cfg.page_size;
        const committed_tokens = @min(@as(usize, s.kv_len), s.tokens.items.len);
        const full_pages = @min(committed_tokens / ps, s.kv_pages.items.len);
        if (full_pages == 0) return;

        const full_tokens: u32 = @intCast(full_pages * ps);
        const exact_ssm = s.ssmHandleAt(full_tokens);

        const ins = self.radix_cache.insertPrefixWithSsm(
            s.tokens.items[0..full_tokens],
            s.kv_pages.items[0..full_pages],
            exact_ssm,
        ) catch return;

        // Retain physical page refcounts ONLY for pages newly adopted by `radix_cache`.
        if (ins.inserted_pages > 0) {
            const start = ins.reused_pages;
            const end = start + ins.inserted_pages;
            for (s.kv_pages.items[start..end]) |pid| {
                self.slot_pool.retainPage(pid) catch {};
            }
            // Pages now live in `radix_cache.evictableBytes()`; drop them from `live_reserved_bytes`
            // so memory accounting never double-counts cached pages.
            const shift_bytes = @min(s.reserved_bytes, ins.inserted_bytes);
            s.reserved_bytes -= shift_bytes;
            self.live_reserved_bytes -|= shift_bytes;
        }

        // Move slot's pin to the new leaf node.
        if (ins.leaf_node != 0 and ins.leaf_node != s.prefix_leaf_node) {
            self.radix_cache.pinChain(ins.leaf_node);
            if (s.prefix_leaf_node != 0) {
                self.radix_cache.unpinChain(s.prefix_leaf_node);
            }
            s.prefix_leaf_node = ins.leaf_node;
        }
        s.shared_prefix_pages = @intCast(full_pages);
    }

    // ── Admission Scheduling (Fairness, Priority, Exclusivity, Boundary) ─────

    fn hasActiveExclusive(self: *const Scheduler) bool {
        for (self.slot_pool.activeSlots()) |sid| {
            const s = self.slot_pool.getConst(sid) catch continue;
            if ((s.flags & SUBMIT_FLAG_EXCLUSIVE) != 0) return true;
        }
        return false;
    }

    fn effectivePriorityScore(self: *const Scheduler, req: *const PendingRequest) u8 {
        const base: u8 = @intFromEnum(req.priority);
        const age = self.step_counter -| req.enqueued_step;
        if (age >= self.starvation_age_steps) {
            // Anti-starvation boost: waiting background/normal requests rise above fresh ones.
            return 3;
        }
        return base;
    }

    fn uncachedTailFor(self: *const Scheduler, req: *const PendingRequest) u32 {
        const total: u32 = @intCast(req.prompt_tokens.len);
        if ((req.flags & SUBMIT_FLAG_SKIP_PREFIX_CACHE) != 0) return total;
        const peek = self.radix_cache.peekPrefix(req.prompt_tokens);
        return total -| peek.matched_tokens;
    }

    fn isBoundaryCandidate(self: *const Scheduler, req: *const PendingRequest) bool {
        if (self.slot_pool.prefilling_count == 0) return false;
        if ((req.flags & SUBMIT_FLAG_EXCLUSIVE) != 0) return false;
        const tail = self.uncachedTailFor(req);
        if (tail <= self.cfg.boundary_max_tail) return true;
        return req.priority == .high and tail <= self.cfg.priority_max_tail;
    }

    /// Admit eligible pending requests into free slots, respecting priority, anti-starvation,
    /// exclusive single-flight, and memory admission (`Bill.fitsAfterEviction`).
    fn admitPending(self: *Scheduler, evicted_pages: *u32, evicted_bytes: *u64) Error!void {
        while (self.pending.items.len > 0 and self.slot_pool.freeSlotCount() > 0) {
            // Anti-starvation memory-hold drain guard: if a previously held request has waited
            // past `held_drain_steps`, only admit THAT request once it fits; don't let newcomers
            // keep the pool occupied forever.
            var drain_idx: ?usize = null;
            for (self.pending.items, 0..) |*req, idx| {
                if (req.held_since_step) |hs| {
                    if (self.step_counter -| hs >= self.held_drain_steps) {
                        drain_idx = idx;
                        break;
                    }
                }
            }

            const active_excl = self.hasActiveExclusive();
            var best_idx: ?usize = null;
            var best_boundary: bool = false;
            var best_score: u8 = 0;
            var best_enq: u64 = std.math.maxInt(u64);
            var best_bill: Bill = .{};

            const scan_start: usize = if (drain_idx) |di| di else 0;
            const scan_end: usize = if (drain_idx) |di| di + 1 else self.pending.items.len;

            for (self.pending.items[scan_start..scan_end], scan_start..) |*req, idx| {
                const is_excl = (req.flags & SUBMIT_FLAG_EXCLUSIVE) != 0;
                if (is_excl and active_excl) continue;

                const skip_cache = (req.flags & SUBMIT_FLAG_SKIP_PREFIX_CACHE) != 0;
                const bill = self.computeBill(
                    req.prompt_tokens,
                    req.max_new_tokens,
                    skip_cache,
                    req.transient_extra_bytes,
                );
                if (!bill.fits() and !bill.fitsAfterEviction()) {
                    if (req.held_since_step == null) {
                        req.held_since_step = self.step_counter;
                    }
                    continue;
                }

                // Also verify physical pages can cover the prompt's uncached pages after eviction.
                const peek = if (skip_cache) radix_mod.PeekResult{} else self.radix_cache.peekPrefix(req.prompt_tokens);
                const prompt_new_pages = self.slot_pool.pagesForTokens(@intCast(req.prompt_tokens.len)) -| peek.matched_pages;
                const reclaim_pages: u32 = @intCast(@min(bill.reclaimable / self.cfg.bytes_per_page, std.math.maxInt(u32)));
                if (self.slot_pool.freePageCount() +| reclaim_pages < prompt_new_pages) {
                    if (req.held_since_step == null) {
                        req.held_since_step = self.step_counter;
                    }
                    continue;
                }

                const score = self.effectivePriorityScore(req);
                const boundary = self.isBoundaryCandidate(req);

                const better = if (best_idx == null)
                    true
                else if (boundary != best_boundary)
                    boundary
                else if (score != best_score)
                    score > best_score
                else
                    req.enqueued_step < best_enq;

                if (better) {
                    best_idx = idx;
                    best_boundary = boundary;
                    best_score = score;
                    best_enq = req.enqueued_step;
                    best_bill = bill;
                }
            }

            const chosen_idx = best_idx orelse break;
            const req = self.pending.items[chosen_idx];
            const skip_cache = (req.flags & SUBMIT_FLAG_SKIP_PREFIX_CACHE) != 0;

            // Step A: Match & pin this request's own prefix FIRST so subsequent eviction can NEVER
            // evict the very prefix this request is restoring (the restore-before-evict invariant).
            var pinned_leaf: u32 = 0;
            var matched_tokens: u32 = 0;
            var matched_ssm: u64 = 0;
            var matched_pages_owned: ?[]u32 = null;
            defer if (matched_pages_owned) |buf| self.allocator.free(buf);
            var matched_page_count: usize = 0;

            if (!skip_cache) {
                const max_pages = req.prompt_tokens.len / self.cfg.page_size;
                if (max_pages > 0) {
                    const matched_buf = self.allocator.alloc(u32, max_pages) catch return Error.OutOfMemory;
                    matched_pages_owned = matched_buf;

                    const m = self.radix_cache.matchPrefix(req.prompt_tokens, matched_buf);
                    if (m.matched_pages > 0) {
                        pinned_leaf = self.radix_cache.pinMatch(m) catch 0;
                        if (pinned_leaf != 0) {
                            matched_tokens = m.matched_tokens;
                            matched_page_count = m.matched_pages;
                            matched_ssm = m.ssm_checkpoint_id;
                        }
                    }
                }
            }
            errdefer if (pinned_leaf != 0) self.radix_cache.unpinChain(pinned_leaf);

            // Step B: Evict ONLY unpinned reclaimable cache bytes needed for memory & physical pages.
            if (!best_bill.fits()) {
                const deficit = best_bill.needed - best_bill.available;
                const trim_res = self.evictFromCache(deficit);
                evicted_pages.* += trim_res.freed_pages;
                evicted_bytes.* += trim_res.freed_bytes;
                if (best_bill.needed > self.availableMemoryBytes()) {
                    if (pinned_leaf != 0) {
                        self.radix_cache.unpinChain(pinned_leaf);
                        pinned_leaf = 0;
                    }
                    self.pending.items[chosen_idx].held_since_step = self.step_counter;
                    break;
                }
            }

            const prompt_new_pages = self.slot_pool.pagesForTokens(@intCast(req.prompt_tokens.len)) -| @as(u32, @intCast(matched_page_count));
            if (self.slot_pool.freePageCount() < prompt_new_pages) {
                const page_deficit = prompt_new_pages - self.slot_pool.freePageCount();
                const trim_res = self.evictFromCache(@as(u64, page_deficit) * self.cfg.bytes_per_page);
                evicted_pages.* += trim_res.freed_pages;
                evicted_bytes.* += trim_res.freed_bytes;
                if (self.slot_pool.freePageCount() < prompt_new_pages) {
                    if (pinned_leaf != 0) {
                        self.radix_cache.unpinChain(pinned_leaf);
                        pinned_leaf = 0;
                    }
                    self.pending.items[chosen_idx].held_since_step = self.step_counter;
                    break;
                }
            }

            // Step C: Acquire slot from `slot_pool` and attach the pinned prefix pages.
            const slot_id = self.slot_pool.acquire(
                req.request_id,
                req.prompt_tokens,
                req.max_new_tokens,
                @intFromEnum(req.priority),
                req.flags,
            ) catch {
                if (pinned_leaf != 0) self.radix_cache.unpinChain(pinned_leaf);
                break;
            };

            if (pinned_leaf != 0 and matched_page_count > 0) {
                const mbuf = matched_pages_owned.?;
                self.slot_pool.attachPrefixPages(
                    slot_id,
                    mbuf[0..matched_page_count],
                    matched_tokens,
                    pinned_leaf,
                    matched_ssm,
                ) catch {
                    self.slot_pool.releaseImmediate(slot_id) catch {};
                    return Error.OutOfMemory;
                };
                // Ownership of `pinned_leaf` transferred to the slot.
                pinned_leaf = 0;
            }

            // Step D: Record reservation, map request_id -> slot_id, and transition 100%-cached
            // prompts straight to `.decoding`.
            const s = self.slot_pool.get(slot_id) catch unreachable;
            s.enqueued_step = req.enqueued_step;
            s.reserved_bytes = best_bill.needed;
            self.live_reserved_bytes += best_bill.needed;

            self.active_map.put(self.allocator, req.request_id, slot_id) catch {
                self.teardownSlot(slot_id, false);
                return Error.OutOfMemory;
            };

            if (matched_tokens >= s.prompt_len) {
                self.slot_pool.transition(slot_id, .decoding) catch {};
            }

            // Free pending prompt copy and remove from pending list.
            self.allocator.free(req.prompt_tokens);
            _ = self.pending.orderedRemove(chosen_idx);
        }
    }

    // ── Wall-Time Interleave Feedback ────────────────────────────────────────

    /// Feed back measured step wall-clock duration (ns) so decode-share interleaving can schedule
    /// `chunk_ns * share / (1 - share)` of decode work between prefill chunks.
    pub fn recordStepDuration(self: *Scheduler, kind: StepKind, elapsed_ns: u64) void {
        if (elapsed_ns == 0) return;
        switch (kind) {
            .prefill_chunk => {
                if (self.cfg.decode_share_bps == 0) {
                    self.decode_budget_ns = 0;
                } else {
                    const num: u128 = @as(u128, elapsed_ns) * @as(u128, self.cfg.decode_share_bps);
                    const den: u128 = @as(u128, 10_000 - self.cfg.decode_share_bps);
                    const q = num / den;
                    self.decode_budget_ns = @intCast(@min(q, std.math.maxInt(u64)));
                }
                self.decode_spent_ns = 0;
            },
            .decode_batch => {
                self.decode_spent_ns +|= elapsed_ns;
            },
            .idle => {},
        }
    }

    fn shouldInterleaveDecode(self: *const Scheduler) bool {
        if (self.slot_pool.decoding_count == 0) return false;
        if (self.owed_decode_rounds > 0) return true;
        if (self.decode_budget_ns > 0 and
            self.decode_spent_ns < self.decode_budget_ns and
            self.interleave_decode_streak < self.cfg.max_interleave_decode_rounds)
        {
            return true;
        }
        return false;
    }

    // ── B=1..64 Pooled Step Planner ──────────────────────────────────────────

    /// Admit eligible pending requests and form the next deterministic `StepPlan`
    /// (`.idle`, `.prefill_chunk`, or `.decode_batch`, up to `B=64` slots, zero heap allocs).
    pub fn planNextStep(self: *Scheduler) Error!StepPlan {
        self.step_counter += 1;

        var plan: StepPlan = .{
            .step_id = @intCast(@min(self.step_counter, std.math.maxInt(u32))),
        };

        try self.admitPending(&plan.evicted_pages, &plan.evicted_bytes);

        const has_prefill = self.slot_pool.prefilling_count > 0;
        const has_decode = self.slot_pool.decoding_count > 0;

        if (!has_prefill and !has_decode) {
            plan.kind = @intFromEnum(StepKind.idle);
            return plan;
        }

        const pick_decode = if (!has_prefill)
            true
        else if (!has_decode)
            false
        else
            self.shouldInterleaveDecode();

        if (pick_decode) {
            if (has_prefill) {
                self.owed_decode_rounds -|= 1;
                self.interleave_decode_streak += 1;
            } else {
                self.owed_decode_rounds = 0;
                self.interleave_decode_streak = 0;
            }
            self.fillDecodeBatchPlan(&plan);
        } else {
            self.interleave_decode_streak = 0;
            self.decode_spent_ns = 0;
            self.decode_budget_ns = 0;
            self.owed_decode_rounds = self.cfg.interleave_decode_rounds;
            self.fillPrefillChunkPlan(&plan, has_decode);
        }

        return plan;
    }

    fn fillPrefillChunkPlan(self: *const Scheduler, plan: *StepPlan, decoders_active: bool) void {
        plan.kind = @intFromEnum(StepKind.prefill_chunk);

        const pre_slots = self.slot_pool.prefillingSlots();
        const count = @min(pre_slots.len, MAX_BATCH_SIZE);
        if (count == 0) {
            plan.kind = @intFromEnum(StepKind.idle);
            return;
        }

        var ordered: [MAX_BATCH_SIZE]u16 = undefined;
        @memcpy(ordered[0..count], pre_slots[0..count]);

        const SortCtx = struct {
            pool: *const SlotPool,
            boundary_max_tail: u32,
            priority_max_tail: u32,
            fn isSmall(ctx: @This(), s: *const Slot) bool {
                const rem = s.remainingPrefill();
                if (rem <= ctx.boundary_max_tail) return true;
                return s.priority >= @intFromEnum(Priority.high) and rem <= ctx.priority_max_tail;
            }
            fn lessThan(ctx: @This(), a: u16, b: u16) bool {
                const sa = &ctx.pool.slots[a];
                const sb = &ctx.pool.slots[b];
                if (sa.priority != sb.priority) return sa.priority > sb.priority;
                const a_small = ctx.isSmall(sa);
                const b_small = ctx.isSmall(sb);
                if (a_small != b_small) return a_small;
                if (sa.enqueued_step != sb.enqueued_step) return sa.enqueued_step < sb.enqueued_step;
                return a < b;
            }
        };
        std.sort.insertion(u16, ordered[0..count], SortCtx{
            .pool = &self.slot_pool,
            .boundary_max_tail = self.cfg.boundary_max_tail,
            .priority_max_tail = self.cfg.priority_max_tail,
        }, SortCtx.lessThan);

        var budget: u32 = if (decoders_active)
            @min(self.cfg.max_prefill_chunk_tokens, self.cfg.interleave_prefill_chunk_tokens)
        else
            self.cfg.max_prefill_chunk_tokens;

        var item_idx: usize = 0;
        var total_toks: u32 = 0;
        for (ordered[0..count]) |sid| {
            if (budget == 0 or item_idx >= self.cfg.max_batch_size) break;
            const s = &self.slot_pool.slots[sid];
            const rem = s.remainingPrefill();
            if (rem == 0) continue;
            const take = @min(rem, budget);

            var flags: u8 = 0;
            if (s.cached_prefix_tokens > 0) flags |= STEP_ITEM_FLAG_PREFIX_RESTORED;
            if (take == rem) flags |= STEP_ITEM_FLAG_LAST_PREFILL_CHUNK;
            if ((s.flags & SUBMIT_FLAG_SPECULATIVE) != 0) flags |= STEP_ITEM_FLAG_SPECULATIVE;

            plan.items[item_idx] = .{
                .request_id = s.request_id,
                .slot_id = s.slot_id,
                .priority = s.priority,
                .flags = flags,
                .token_offset = s.prefilled_tokens,
                .token_count = take,
                .draft_width = 0,
                .cache_restore_offset = s.cached_prefix_tokens,
                .kv_len = s.kv_len,
                .ssm_checkpoint_handle = s.ssm_state_handle,
            };
            item_idx += 1;
            budget -= take;
            total_toks += take;
        }

        plan.item_count = @intCast(item_idx);
        plan.total_tokens = total_toks;
        if (item_idx == 0) plan.kind = @intFromEnum(StepKind.idle);
    }

    fn fillDecodeBatchPlan(self: *const Scheduler, plan: *StepPlan) void {
        plan.kind = @intFromEnum(StepKind.decode_batch);

        const dec_slots = self.slot_pool.decodingSlots();
        const count = @min(dec_slots.len, @min(self.cfg.max_batch_size, MAX_BATCH_SIZE));
        if (count == 0) {
            plan.kind = @intFromEnum(StepKind.idle);
            return;
        }

        var ordered: [MAX_BATCH_SIZE]u16 = undefined;
        @memcpy(ordered[0..count], dec_slots[0..count]);

        // Deterministic ascending `slot_id` order for bit-for-bit reproducible batched forwards.
        const asc = struct {
            fn lessThan(_: void, a: u16, b: u16) bool {
                return a < b;
            }
        };
        std.sort.insertion(u16, ordered[0..count], {}, asc.lessThan);

        const batch_allows_spec = count <= self.cfg.batch_spec_max_slots;
        var item_idx: usize = 0;
        var total_toks: u32 = 0;

        for (ordered[0..count]) |sid| {
            const s = &self.slot_pool.slots[sid];
            const rem = s.remainingDecode();
            if (rem == 0) continue;

            const slot_spec = batch_allows_spec and
                ((s.flags & SUBMIT_FLAG_SPECULATIVE) != 0) and
                self.cfg.max_draft_tokens > 0 and
                rem > 1;
            const draft_w: u16 = if (slot_spec)
                @intCast(@min(@as(u32, self.cfg.max_draft_tokens), rem - 1))
            else
                0;
            const tok_count: u32 = 1 + @as(u32, draft_w);

            var flags: u8 = 0;
            if (s.cached_prefix_tokens > 0) flags |= STEP_ITEM_FLAG_PREFIX_RESTORED;
            if (draft_w > 0) flags |= STEP_ITEM_FLAG_SPECULATIVE;

            plan.items[item_idx] = .{
                .request_id = s.request_id,
                .slot_id = s.slot_id,
                .priority = s.priority,
                .flags = flags,
                .token_offset = s.kv_len,
                .token_count = tok_count,
                .draft_width = draft_w,
                .cache_restore_offset = s.cached_prefix_tokens,
                .kv_len = s.kv_len,
                .ssm_checkpoint_handle = s.ssm_state_handle,
            };
            item_idx += 1;
            total_toks += tok_count;
        }

        plan.item_count = @intCast(item_idx);
        plan.total_tokens = total_toks;
        if (item_idx == 0) plan.kind = @intFromEnum(StepKind.idle);
    }

    // ── Execution Commits & Speculative Rollback ─────────────────────────────

    /// Commit `tokens_processed` of prefill progress for `request_id`.
    /// When prefill completes, commits full prompt pages into `radix_cache` and transitions
    /// the slot `.prefilling -> .decoding`.
    pub fn commitPrefill(self: *Scheduler, request_id: u64, tokens_processed: u32, ssm_handle: u64) Error!void {
        const slot_id = self.active_map.get(request_id) orelse return Error.RequestNotFound;
        const s = self.slot_pool.get(slot_id) catch return Error.RequestNotFound;
        if (s.phase != .prefilling) return Error.InvalidPhase;

        const target_len = @min(s.prompt_len, s.prefilled_tokens +| tokens_processed);
        const need_pages = self.slot_pool.pagesForTokens(target_len);
        const cur_pages: u32 = @intCast(s.kv_pages.items.len);
        if (need_pages > cur_pages) {
            const delta = need_pages - cur_pages;
            if (self.slot_pool.freePageCount() < delta) {
                const deficit_pages = delta - self.slot_pool.freePageCount();
                _ = self.evictFromCache(@as(u64, deficit_pages) * self.cfg.bytes_per_page);
            }
        }

        self.slot_pool.advancePrefill(slot_id, tokens_processed, ssm_handle) catch |err| return switch (err) {
            error.OutOfKvPages => Error.OutOfKvPages,
            error.OutOfMemory => Error.OutOfMemory,
            else => Error.InvalidPhase,
        };

        if (s.prefilled_tokens >= s.prompt_len) {
            if ((s.flags & SUBMIT_FLAG_SKIP_PREFIX_CACHE) == 0) {
                self.commitSlotPrefixToCache(slot_id);
            }
            self.slot_pool.transition(slot_id, .decoding) catch return Error.InvalidPhase;
            _ = self.enforceRadixCap();
        }
    }

    /// Commit accepted decode tokens for `request_id`.
    /// On `hit_eos` or `generated_tokens >= max_new_tokens`, commits full generated pages into
    /// `radix_cache`, unpins prefix chain, and releases the slot cleanly back to `.free`.
    pub fn commitDecode(
        self: *Scheduler,
        request_id: u64,
        accepted_tokens: []const i32,
        hit_eos: bool,
        ssm_handle: u64,
    ) Error!bool {
        const slot_id = self.active_map.get(request_id) orelse return Error.RequestNotFound;
        const s = self.slot_pool.get(slot_id) catch return Error.RequestNotFound;
        if (s.phase != .decoding) return Error.InvalidPhase;

        const target_len = s.kv_len +| @as(u32, @intCast(accepted_tokens.len));
        const need_pages = self.slot_pool.pagesForTokens(target_len);
        const cur_pages: u32 = @intCast(s.kv_pages.items.len);
        if (need_pages > cur_pages) {
            const delta = need_pages - cur_pages;
            if (self.slot_pool.freePageCount() < delta) {
                const deficit_pages = delta - self.slot_pool.freePageCount();
                _ = self.evictFromCache(@as(u64, deficit_pages) * self.cfg.bytes_per_page);
            }
        }

        self.slot_pool.appendDecodedTokens(slot_id, accepted_tokens, ssm_handle) catch |err| return switch (err) {
            error.OutOfKvPages => Error.OutOfKvPages,
            error.OutOfMemory => Error.OutOfMemory,
            else => Error.InvalidPhase,
        };

        if (hit_eos or s.generated_tokens >= s.max_new_tokens) {
            _ = self.active_map.remove(request_id);
            self.teardownSlot(slot_id, true);
            return true;
        }
        return false;
    }

    /// Rewind `rejected_tokens` from an active `.decoding` slot on speculative verification mismatch.
    pub fn rollbackSpeculative(self: *Scheduler, request_id: u64, rejected_tokens: u32) Error!RollbackResult {
        const slot_id = self.active_map.get(request_id) orelse return Error.RequestNotFound;
        return self.slot_pool.rewindSpeculative(slot_id, rejected_tokens) catch |err| return switch (err) {
            error.InvalidTransition => Error.InvalidPhase,
            else => Error.InvalidRequest,
        };
    }

    // ── Introspection ────────────────────────────────────────────────────────

    pub fn slotForRequest(self: *const Scheduler, request_id: u64) ?u16 {
        return self.active_map.get(request_id);
    }

    pub fn pendingCount(self: *const Scheduler) usize {
        return self.pending.items.len;
    }

    pub fn activeSlotCount(self: *const Scheduler) usize {
        return self.slot_pool.active_count;
    }

    pub fn stats(self: *const Scheduler) SchedulerStats {
        return .{
            .pending_count = @intCast(self.pending.items.len),
            .active_slots = @intCast(self.slot_pool.active_count),
            .prefilling_slots = @intCast(self.slot_pool.prefilling_count),
            .decoding_slots = @intCast(self.slot_pool.decoding_count),
            .free_pages = self.slot_pool.freePageCount(),
            .cached_pages = @intCast(self.radix_cache.cachedPageCount()),
            .total_steps = self.step_counter,
            .live_reserved_bytes = self.live_reserved_bytes,
            .evictable_cache_bytes = self.radix_cache.evictableBytes(),
            .reclaimable_cache_bytes = self.radix_cache.reclaimableBytes(),
            .available_memory_bytes = self.availableMemoryBytes(),
        };
    }
};
