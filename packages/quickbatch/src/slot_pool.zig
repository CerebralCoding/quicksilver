//! `SlotPool` — Continuous Batching Slot Pool, KV Page Allocator & SSM Checkpoint Manager.
//!
//! Manages request slots for `B=1..64` (or configurable) continuous batching with:
//! - Strict slot lifecycle state machine: `free -> prefilling -> decoding -> finishing -> free`
//!   (plus `prefilling -> finishing` on cancellation or 0-token completion).
//! - Per-slot token history, KV sequence length, physical KV page table, and SSM/GDN checkpoint
//!   handles for hybrid attention + linear-attention / state-space architectures.
//! - Ref-counted physical KV page pool (`allocPage` / `retainPage` / `releasePage`) so prefix
//!   pages shared between `RadixPrefixCache` and multiple active slots never double-free or leak.
//! - Speculative decode rejection rollback (`rollbackTo` / `rewindSpeculative`) that truncates
//!   token history, releases excess KV pages, and restores the latest valid SSM/GDN checkpoint.
//! - O(1) dense active-slot compaction (`activeSlots`, `prefillingSlots`, `decodingSlots`) via
//!   index-tracked swap-remove so `B=1..64` batched forwards pack with zero scanning.

const std = @import("std");

const Allocator = std.mem.Allocator;

pub const INVALID_POS: u16 = std.math.maxInt(u16);
pub const DEFAULT_BYTES_PER_PAGE: u64 = 4096;

pub const Error = error{
    InvalidConfig,
    InvalidSlot,
    InvalidPage,
    InvalidTransition,
    PoolExhausted,
    OutOfKvPages,
    InvalidRollback,
    DoubleFree,
    OutOfMemory,
};

pub const SlotPhase = enum(u8) {
    free = 0,
    prefilling = 1,
    decoding = 2,
    finishing = 3,
};

pub const SsmCheckpoint = struct {
    token_pos: u32,
    state_handle: u64,
};

pub const RollbackResult = extern struct {
    new_kv_len: u32 = 0,
    rewound_tokens: u32 = 0,
    freed_pages: u32 = 0,
    checkpoint_pos: u32 = 0,
    restored_ssm_handle: u64 = 0,
};

pub const SlotInfo = extern struct {
    request_id: u64 = 0,
    ssm_state_handle: u64 = 0,
    slot_id: u16 = 0,
    phase: u8 = 0,
    priority: u8 = 1,
    generation: u32 = 0,
    prompt_len: u32 = 0,
    prefilled_tokens: u32 = 0,
    generated_tokens: u32 = 0,
    max_new_tokens: u32 = 0,
    kv_len: u32 = 0,
    kv_page_count: u32 = 0,
};

pub const SlotPoolStats = extern struct {
    max_slots: u32 = 0,
    active_slots: u32 = 0,
    prefilling_slots: u32 = 0,
    decoding_slots: u32 = 0,
    total_pages: u32 = 0,
    free_pages: u32 = 0,
    page_size: u32 = 0,
    _pad0: u32 = 0,
};

pub const Slot = struct {
    slot_id: u16 = 0,
    generation: u32 = 0,
    request_id: u64 = 0,
    phase: SlotPhase = .free,
    priority: u8 = 1,
    flags: u8 = 0,
    prompt_len: u32 = 0,
    prefilled_tokens: u32 = 0,
    generated_tokens: u32 = 0,
    max_new_tokens: u32 = 0,
    kv_len: u32 = 0,
    cached_prefix_tokens: u32 = 0,
    shared_prefix_pages: u32 = 0,
    prefix_leaf_node: u32 = 0,
    ssm_state_handle: u64 = 0,
    reserved_bytes: u64 = 0,
    enqueued_step: u64 = 0,
    /// Dense indices into `SlotPool`'s O(1) compacted arrays.
    active_pos: u16 = INVALID_POS,
    phase_pos: u16 = INVALID_POS,

    /// Per-slot token history (prompt tokens followed by accepted generated tokens).
    tokens: std.ArrayListUnmanaged(i32) = .empty,
    /// Physical KV page IDs held by this slot (each page holds a refcount in `SlotPool`).
    kv_pages: std.ArrayListUnmanaged(u32) = .empty,
    /// Ordered SSM/GDN state checkpoints recorded along the sequence for fast rollback.
    ssm_checkpoints: std.ArrayListUnmanaged(SsmCheckpoint) = .empty,

    pub fn remainingPrefill(self: *const Slot) u32 {
        return self.prompt_len -| self.prefilled_tokens;
    }

    pub fn remainingDecode(self: *const Slot) u32 {
        return self.max_new_tokens -| self.generated_tokens;
    }

    pub fn tokenHistory(self: *const Slot) []const i32 {
        return self.tokens.items;
    }

    pub fn pageTable(self: *const Slot) []const u32 {
        return self.kv_pages.items;
    }

    /// Return the SSM/GDN checkpoint handle recorded at exact `token_pos`, or 0 if none exists.
    pub fn ssmHandleAt(self: *const Slot, token_pos: u32) u64 {
        for (self.ssm_checkpoints.items) |cp| {
            if (cp.token_pos == token_pos) return cp.state_handle;
        }
        return 0;
    }

    pub fn info(self: *const Slot) SlotInfo {
        return .{
            .request_id = self.request_id,
            .ssm_state_handle = self.ssm_state_handle,
            .slot_id = self.slot_id,
            .phase = @intFromEnum(self.phase),
            .priority = self.priority,
            .generation = self.generation,
            .prompt_len = self.prompt_len,
            .prefilled_tokens = self.prefilled_tokens,
            .generated_tokens = self.generated_tokens,
            .max_new_tokens = self.max_new_tokens,
            .kv_len = self.kv_len,
            .kv_page_count = @intCast(self.kv_pages.items.len),
        };
    }

    fn deinitBuffers(self: *Slot, allocator: Allocator) void {
        self.tokens.deinit(allocator);
        self.kv_pages.deinit(allocator);
        self.ssm_checkpoints.deinit(allocator);
    }
};

pub const SlotPoolConfig = struct {
    max_slots: u16 = 64,
    total_pages: u32 = 4096,
    page_size: u32 = 16,
    bytes_per_page: u64 = DEFAULT_BYTES_PER_PAGE,
};

pub const SlotPool = struct {
    allocator: Allocator,
    cfg: SlotPoolConfig,
    slots: []Slot,

    // O(1) free slot stack.
    free_slot_stack: []u16,
    free_slot_top: usize,

    // O(1) dense compacted active/phase slot ID arrays.
    active_slots: []u16,
    active_count: usize = 0,
    prefilling_slots: []u16,
    prefilling_count: usize = 0,
    decoding_slots: []u16,
    decoding_count: usize = 0,

    // Ref-counted physical KV page pool.
    free_page_stack: []u32,
    free_page_top: usize,
    page_refcounts: []u32,

    pub fn init(allocator: Allocator, cfg: SlotPoolConfig) Error!SlotPool {
        if (cfg.max_slots == 0 or cfg.max_slots >= INVALID_POS or
            cfg.total_pages == 0 or cfg.page_size == 0 or cfg.bytes_per_page == 0)
        {
            return Error.InvalidConfig;
        }

        const n_slots: usize = cfg.max_slots;
        const n_pages: usize = cfg.total_pages;

        const slots = allocator.alloc(Slot, n_slots) catch return Error.OutOfMemory;
        errdefer allocator.free(slots);
        for (slots, 0..) |*s, i| {
            s.* = .{ .slot_id = @intCast(i) };
        }

        const free_slot_stack = allocator.alloc(u16, n_slots) catch return Error.OutOfMemory;
        errdefer allocator.free(free_slot_stack);
        for (0..n_slots) |i| {
            free_slot_stack[i] = @intCast(n_slots - 1 - i);
        }

        const active_slots = allocator.alloc(u16, n_slots) catch return Error.OutOfMemory;
        errdefer allocator.free(active_slots);
        const prefilling_slots = allocator.alloc(u16, n_slots) catch return Error.OutOfMemory;
        errdefer allocator.free(prefilling_slots);
        const decoding_slots = allocator.alloc(u16, n_slots) catch return Error.OutOfMemory;
        errdefer allocator.free(decoding_slots);

        const free_page_stack = allocator.alloc(u32, n_pages) catch return Error.OutOfMemory;
        errdefer allocator.free(free_page_stack);
        for (0..n_pages) |i| {
            free_page_stack[i] = @intCast(n_pages - 1 - i);
        }

        const page_refcounts = allocator.alloc(u32, n_pages) catch return Error.OutOfMemory;
        @memset(page_refcounts, 0);

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .slots = slots,
            .free_slot_stack = free_slot_stack,
            .free_slot_top = n_slots,
            .active_slots = active_slots,
            .prefilling_slots = prefilling_slots,
            .decoding_slots = decoding_slots,
            .free_page_stack = free_page_stack,
            .free_page_top = n_pages,
            .page_refcounts = page_refcounts,
        };
    }

    pub fn deinit(self: *SlotPool) void {
        for (self.slots) |*s| {
            s.deinitBuffers(self.allocator);
        }
        self.allocator.free(self.slots);
        self.allocator.free(self.free_slot_stack);
        self.allocator.free(self.active_slots);
        self.allocator.free(self.prefilling_slots);
        self.allocator.free(self.decoding_slots);
        self.allocator.free(self.free_page_stack);
        self.allocator.free(self.page_refcounts);
    }

    // ── Physical KV Page Management (Ref-Counted, O(1)) ──────────────────────

    pub fn allocPage(self: *SlotPool) Error!u32 {
        if (self.free_page_top == 0) return Error.OutOfKvPages;
        self.free_page_top -= 1;
        const pid = self.free_page_stack[self.free_page_top];
        self.page_refcounts[pid] = 1;
        return pid;
    }

    pub fn retainPage(self: *SlotPool, page_id: u32) Error!void {
        if (page_id >= self.cfg.total_pages) return Error.InvalidPage;
        if (self.page_refcounts[page_id] == 0) return Error.InvalidPage;
        self.page_refcounts[page_id] += 1;
    }

    pub fn releasePage(self: *SlotPool, page_id: u32) Error!void {
        if (page_id >= self.cfg.total_pages) return Error.InvalidPage;
        if (self.page_refcounts[page_id] == 0) return Error.DoubleFree;
        self.page_refcounts[page_id] -= 1;
        if (self.page_refcounts[page_id] == 0) {
            self.free_page_stack[self.free_page_top] = page_id;
            self.free_page_top += 1;
        }
    }

    pub fn pageRefCount(self: *const SlotPool, page_id: u32) u32 {
        if (page_id >= self.cfg.total_pages) return 0;
        return self.page_refcounts[page_id];
    }

    pub fn freePageCount(self: *const SlotPool) u32 {
        return @intCast(self.free_page_top);
    }

    pub fn usedPageCount(self: *const SlotPool) u32 {
        return self.cfg.total_pages - @as(u32, @intCast(self.free_page_top));
    }

    pub fn pagesForTokens(self: *const SlotPool, num_tokens: u32) u32 {
        if (num_tokens == 0) return 0;
        return std.math.divCeil(u32, num_tokens, self.cfg.page_size) catch unreachable;
    }

    // ── O(1) Dense Slot Compaction Helpers ───────────────────────────────────

    fn addToActive(self: *SlotPool, slot_id: u16) void {
        const pos: u16 = @intCast(self.active_count);
        self.active_slots[pos] = slot_id;
        self.slots[slot_id].active_pos = pos;
        self.active_count += 1;
    }

    fn removeFromActive(self: *SlotPool, slot_id: u16) void {
        const pos = self.slots[slot_id].active_pos;
        if (pos == INVALID_POS) return;
        self.active_count -= 1;
        const last_pos: u16 = @intCast(self.active_count);
        if (pos != last_pos) {
            const moved_id = self.active_slots[last_pos];
            self.active_slots[pos] = moved_id;
            self.slots[moved_id].active_pos = pos;
        }
        self.slots[slot_id].active_pos = INVALID_POS;
    }

    fn addToPhaseList(self: *SlotPool, list: []u16, count: *usize, slot_id: u16) void {
        const pos: u16 = @intCast(count.*);
        list[pos] = slot_id;
        self.slots[slot_id].phase_pos = pos;
        count.* += 1;
    }

    fn removeFromPhaseList(self: *SlotPool, list: []u16, count: *usize, slot_id: u16) void {
        const pos = self.slots[slot_id].phase_pos;
        if (pos == INVALID_POS) return;
        count.* -= 1;
        const last_pos: u16 = @intCast(count.*);
        if (pos != last_pos) {
            const moved_id = list[last_pos];
            list[pos] = moved_id;
            self.slots[moved_id].phase_pos = pos;
        }
        self.slots[slot_id].phase_pos = INVALID_POS;
    }

    // ── Slot Lifecycle (`free -> prefilling -> decoding -> finishing -> free`) ─

    pub fn acquire(
        self: *SlotPool,
        request_id: u64,
        prompt_tokens: []const i32,
        max_new_tokens: u32,
        priority: u8,
        flags: u8,
    ) Error!u16 {
        if (prompt_tokens.len == 0) return Error.InvalidConfig;
        if (self.free_slot_top == 0) return Error.PoolExhausted;

        const slot_id = self.free_slot_stack[self.free_slot_top - 1];
        const s = &self.slots[slot_id];

        s.tokens.clearRetainingCapacity();
        s.tokens.appendSlice(self.allocator, prompt_tokens) catch return Error.OutOfMemory;
        s.kv_pages.clearRetainingCapacity();
        s.ssm_checkpoints.clearRetainingCapacity();

        // Commit stack pop only after fallible allocations succeed.
        self.free_slot_top -= 1;
        s.generation +%= 1;
        s.request_id = request_id;
        s.phase = .prefilling;
        s.priority = priority;
        s.flags = flags;
        s.prompt_len = @intCast(prompt_tokens.len);
        s.prefilled_tokens = 0;
        s.generated_tokens = 0;
        s.max_new_tokens = max_new_tokens;
        s.kv_len = 0;
        s.cached_prefix_tokens = 0;
        s.shared_prefix_pages = 0;
        s.prefix_leaf_node = 0;
        s.ssm_state_handle = 0;
        s.reserved_bytes = 0;
        s.enqueued_step = 0;

        self.addToActive(slot_id);
        self.addToPhaseList(self.prefilling_slots, &self.prefilling_count, slot_id);
        return slot_id;
    }

    pub fn get(self: *SlotPool, slot_id: u16) Error!*Slot {
        if (slot_id >= self.slots.len) return Error.InvalidSlot;
        return &self.slots[slot_id];
    }

    pub fn getConst(self: *const SlotPool, slot_id: u16) Error!*const Slot {
        if (slot_id >= self.slots.len) return Error.InvalidSlot;
        return &self.slots[slot_id];
    }

    /// Strict slot lifecycle state transition:
    /// - `prefilling -> decoding`
    /// - `prefilling -> finishing`
    /// - `decoding   -> finishing`
    /// (`free -> prefilling` happens only via `acquire`; `finishing -> free` only via `release`.)
    pub fn transition(self: *SlotPool, slot_id: u16, new_phase: SlotPhase) Error!void {
        if (slot_id >= self.slots.len) return Error.InvalidSlot;
        const s = &self.slots[slot_id];
        if (s.phase == new_phase) return;

        switch (s.phase) {
            .prefilling => switch (new_phase) {
                .decoding => {
                    self.removeFromPhaseList(self.prefilling_slots, &self.prefilling_count, slot_id);
                    self.addToPhaseList(self.decoding_slots, &self.decoding_count, slot_id);
                    s.phase = .decoding;
                },
                .finishing => {
                    self.removeFromPhaseList(self.prefilling_slots, &self.prefilling_count, slot_id);
                    s.phase = .finishing;
                },
                else => return Error.InvalidTransition,
            },
            .decoding => switch (new_phase) {
                .finishing => {
                    self.removeFromPhaseList(self.decoding_slots, &self.decoding_count, slot_id);
                    s.phase = .finishing;
                },
                else => return Error.InvalidTransition,
            },
            .free, .finishing => return Error.InvalidTransition,
        }
    }

    /// Release a `.finishing` slot back to `.free`, releasing all held physical KV page refs.
    pub fn release(self: *SlotPool, slot_id: u16) Error!void {
        if (slot_id >= self.slots.len) return Error.InvalidSlot;
        const s = &self.slots[slot_id];
        if (s.phase != .finishing) return Error.InvalidTransition;

        for (s.kv_pages.items) |pid| {
            self.releasePage(pid) catch {};
        }
        s.kv_pages.clearRetainingCapacity();
        s.tokens.clearRetainingCapacity();
        s.ssm_checkpoints.clearRetainingCapacity();

        self.removeFromActive(slot_id);
        s.phase = .free;
        s.request_id = 0;
        s.prompt_len = 0;
        s.prefilled_tokens = 0;
        s.generated_tokens = 0;
        s.max_new_tokens = 0;
        s.kv_len = 0;
        s.cached_prefix_tokens = 0;
        s.shared_prefix_pages = 0;
        s.prefix_leaf_node = 0;
        s.ssm_state_handle = 0;
        s.reserved_bytes = 0;

        self.free_slot_stack[self.free_slot_top] = slot_id;
        self.free_slot_top += 1;
    }

    /// Transition an active slot to `.finishing` (if not already) and immediately release to `.free`.
    pub fn releaseImmediate(self: *SlotPool, slot_id: u16) Error!void {
        if (slot_id >= self.slots.len) return Error.InvalidSlot;
        const phase = self.slots[slot_id].phase;
        if (phase == .free) return Error.InvalidTransition;
        if (phase != .finishing) {
            try self.transition(slot_id, .finishing);
        }
        try self.release(slot_id);
    }

    // ── Prefix Attach, Page Growth, Token History & SSM Checkpoints ──────────

    /// Attach restored prefix KV pages from `RadixPrefixCache` to a freshly-acquired `.prefilling` slot.
    /// Increments refcounts on every attached page in `SlotPool` atomically.
    pub fn attachPrefixPages(
        self: *SlotPool,
        slot_id: u16,
        cached_pages: []const u32,
        cached_tokens: u32,
        leaf_node: u32,
        ssm_checkpoint_handle: u64,
    ) Error!void {
        if (slot_id >= self.slots.len) return Error.InvalidSlot;
        const s = &self.slots[slot_id];
        if (s.phase != .prefilling) return Error.InvalidTransition;
        if (s.kv_pages.items.len > 0 or cached_tokens > s.prompt_len) return Error.InvalidConfig;

        s.kv_pages.ensureUnusedCapacity(self.allocator, cached_pages.len) catch return Error.OutOfMemory;
        if (ssm_checkpoint_handle != 0) {
            s.ssm_checkpoints.ensureUnusedCapacity(self.allocator, 1) catch return Error.OutOfMemory;
        }
        var retained: usize = 0;
        errdefer for (0..retained) |i| {
            self.releasePage(cached_pages[i]) catch {};
        };
        for (cached_pages) |pid| {
            try self.retainPage(pid);
            retained += 1;
        }
        s.kv_pages.appendSliceAssumeCapacity(cached_pages);
        s.shared_prefix_pages = @intCast(cached_pages.len);
        s.prefix_leaf_node = leaf_node;
        s.cached_prefix_tokens = cached_tokens;
        s.prefilled_tokens = cached_tokens;
        s.kv_len = cached_tokens;

        if (ssm_checkpoint_handle != 0) {
            s.ssm_state_handle = ssm_checkpoint_handle;
            self.recordSsmCheckpoint(slot_id, cached_tokens, ssm_checkpoint_handle) catch unreachable;
        }
    }

    /// Ensure the slot owns enough physical KV pages to hold `target_kv_len` tokens.
    /// Atomic on `OutOfKvPages` or `OutOfMemory`.
    pub fn ensurePagesForLen(self: *SlotPool, slot_id: u16, target_kv_len: u32) Error!u32 {
        if (slot_id >= self.slots.len) return Error.InvalidSlot;
        const s = &self.slots[slot_id];
        if (s.phase == .free) return Error.InvalidTransition;

        const need_pages = self.pagesForTokens(target_kv_len);
        const cur_pages: u32 = @intCast(s.kv_pages.items.len);
        if (need_pages <= cur_pages) return 0;

        const delta = need_pages - cur_pages;
        if (self.free_page_top < delta) return Error.OutOfKvPages;

        s.kv_pages.ensureUnusedCapacity(self.allocator, delta) catch return Error.OutOfMemory;
        var added: u32 = 0;
        errdefer for (0..added) |_| {
            const popped = s.kv_pages.pop().?;
            self.releasePage(popped) catch {};
        };
        while (added < delta) : (added += 1) {
            const pid = try self.allocPage();
            s.kv_pages.appendAssumeCapacity(pid);
        }
        return delta;
    }

    /// Record (or update) an SSM/GDN checkpoint handle at `token_pos`.
    pub fn recordSsmCheckpoint(self: *SlotPool, slot_id: u16, token_pos: u32, state_handle: u64) Error!void {
        if (slot_id >= self.slots.len) return Error.InvalidSlot;
        const s = &self.slots[slot_id];
        if (s.phase == .free) return Error.InvalidTransition;

        s.ssm_state_handle = state_handle;
        if (state_handle == 0) return;

        // Replace existing checkpoint at same position, or append in monotonic `token_pos` order.
        var i: usize = s.ssm_checkpoints.items.len;
        while (i > 0) {
            i -= 1;
            if (s.ssm_checkpoints.items[i].token_pos == token_pos) {
                s.ssm_checkpoints.items[i].state_handle = state_handle;
                return;
            }
            if (s.ssm_checkpoints.items[i].token_pos < token_pos) {
                s.ssm_checkpoints.insert(self.allocator, i + 1, .{
                    .token_pos = token_pos,
                    .state_handle = state_handle,
                }) catch return Error.OutOfMemory;
                return;
            }
        }
        s.ssm_checkpoints.insert(self.allocator, 0, .{
            .token_pos = token_pos,
            .state_handle = state_handle,
        }) catch return Error.OutOfMemory;
    }

    /// Advance prefill progress by `tokens_processed`, allocating KV pages as needed.
    pub fn advancePrefill(self: *SlotPool, slot_id: u16, tokens_processed: u32, ssm_handle: u64) Error!void {
        if (slot_id >= self.slots.len) return Error.InvalidSlot;
        const s = &self.slots[slot_id];
        if (s.phase != .prefilling) return Error.InvalidTransition;

        const new_pre = @min(s.prompt_len, s.prefilled_tokens +| tokens_processed);
        _ = try self.ensurePagesForLen(slot_id, new_pre);
        s.prefilled_tokens = new_pre;
        s.kv_len = new_pre;
        if (ssm_handle != 0) {
            try self.recordSsmCheckpoint(slot_id, new_pre, ssm_handle);
        }
    }

    /// Append decoded tokens to a `.decoding` slot, growing its KV page table and recording any SSM handle.
    pub fn appendDecodedTokens(
        self: *SlotPool,
        slot_id: u16,
        new_tokens: []const i32,
        ssm_handle: u64,
    ) Error!void {
        if (slot_id >= self.slots.len) return Error.InvalidSlot;
        const s = &self.slots[slot_id];
        if (s.phase != .decoding) return Error.InvalidTransition;

        const target_kv_len = s.kv_len +| @as(u32, @intCast(new_tokens.len));
        // Reserve CPU buffers before allocating physical KV pages so OOM is atomic.
        s.tokens.ensureUnusedCapacity(self.allocator, new_tokens.len) catch return Error.OutOfMemory;
        if (ssm_handle != 0) {
            s.ssm_checkpoints.ensureUnusedCapacity(self.allocator, 1) catch return Error.OutOfMemory;
        }
        _ = try self.ensurePagesForLen(slot_id, target_kv_len);
        s.tokens.appendSliceAssumeCapacity(new_tokens);
        s.kv_len = target_kv_len;
        s.generated_tokens +|= @intCast(new_tokens.len);
        if (ssm_handle != 0) {
            self.recordSsmCheckpoint(slot_id, target_kv_len, ssm_handle) catch unreachable;
        }
    }

    /// Roll back / truncate a slot's KV length, token history, page table, and SSM checkpoints
    /// to `target_kv_len` (used on speculative decode rejection or partial prefill rewind).
    pub fn rollbackTo(self: *SlotPool, slot_id: u16, target_kv_len: u32) Error!RollbackResult {
        if (slot_id >= self.slots.len) return Error.InvalidSlot;
        const s = &self.slots[slot_id];
        if (s.phase != .prefilling and s.phase != .decoding) return Error.InvalidTransition;
        if (target_kv_len > s.kv_len) return Error.InvalidRollback;

        const rewound = s.kv_len - target_kv_len;
        s.kv_len = target_kv_len;

        if (target_kv_len >= s.prompt_len) {
            s.generated_tokens = target_kv_len - s.prompt_len;
            if (s.tokens.items.len > target_kv_len) {
                s.tokens.shrinkRetainingCapacity(target_kv_len);
            }
        } else {
            // Rewound into prompt region (e.g., partial prefill rollback).
            s.generated_tokens = 0;
            s.prefilled_tokens = target_kv_len;
            if (s.tokens.items.len > s.prompt_len) {
                s.tokens.shrinkRetainingCapacity(s.prompt_len);
            }
        }

        // Release excess trailing physical KV pages.
        const keep_pages = self.pagesForTokens(target_kv_len);
        var freed_pages: u32 = 0;
        while (s.kv_pages.items.len > keep_pages) {
            const pid = s.kv_pages.pop().?;
            self.releasePage(pid) catch {};
            freed_pages += 1;
        }
        if (s.shared_prefix_pages > keep_pages) {
            s.shared_prefix_pages = keep_pages;
        }

        // Truncate SSM checkpoints past `target_kv_len` and restore latest valid handle.
        while (s.ssm_checkpoints.items.len > 0 and
            s.ssm_checkpoints.items[s.ssm_checkpoints.items.len - 1].token_pos > target_kv_len)
        {
            _ = s.ssm_checkpoints.pop();
        }
        var restored_handle: u64 = 0;
        var checkpoint_pos: u32 = 0;
        if (s.ssm_checkpoints.items.len > 0) {
            const last = s.ssm_checkpoints.items[s.ssm_checkpoints.items.len - 1];
            restored_handle = last.state_handle;
            checkpoint_pos = last.token_pos;
        }
        s.ssm_state_handle = restored_handle;

        return .{
            .new_kv_len = target_kv_len,
            .rewound_tokens = rewound,
            .freed_pages = freed_pages,
            .checkpoint_pos = checkpoint_pos,
            .restored_ssm_handle = restored_handle,
        };
    }

    /// Convenience speculative-decode rejection rewind: drops `rejected_tokens` from the end
    /// of a `.decoding` slot (clamped at `prompt_len` so prompt KV is never corrupted).
    pub fn rewindSpeculative(self: *SlotPool, slot_id: u16, rejected_tokens: u32) Error!RollbackResult {
        if (slot_id >= self.slots.len) return Error.InvalidSlot;
        const s = &self.slots[slot_id];
        if (s.phase != .decoding) return Error.InvalidTransition;
        const target = @max(s.prompt_len, s.kv_len -| rejected_tokens);
        return self.rollbackTo(slot_id, target);
    }

    // ── O(1) Compacted Active / Phase Slices ─────────────────────────────────

    pub fn activeSlots(self: *const SlotPool) []const u16 {
        return self.active_slots[0..self.active_count];
    }

    pub fn prefillingSlots(self: *const SlotPool) []const u16 {
        return self.prefilling_slots[0..self.prefilling_count];
    }

    pub fn decodingSlots(self: *const SlotPool) []const u16 {
        return self.decoding_slots[0..self.decoding_count];
    }

    pub fn freeSlotCount(self: *const SlotPool) u16 {
        return @intCast(self.free_slot_top);
    }

    pub fn stats(self: *const SlotPool) SlotPoolStats {
        return .{
            .max_slots = self.cfg.max_slots,
            .active_slots = @intCast(self.active_count),
            .prefilling_slots = @intCast(self.prefilling_count),
            .decoding_slots = @intCast(self.decoding_count),
            .total_pages = self.cfg.total_pages,
            .free_pages = @intCast(self.free_page_top),
            .page_size = self.cfg.page_size,
        };
    }
};
