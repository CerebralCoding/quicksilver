//! Pinned C ABI for `quickbatch` (`libquickbatch` / any FFI consumer: C, C++, Rust, Swift, Python, Go).
//!
//! Exports:
//! - `qb_version`, `qb_version_string`
//! - `qb_radix_*`     (compressed-edge radix prefix cache)
//! - `qb_slot_*`      (KV/SSM slot pool & page manager)
//! - `qb_scheduler_*` (continuous batching, admission control & B=1..64 step planner)
//!
//! All structs crossing the boundary are `extern struct` with explicit fixed-width fields,
//! zero implicit padding, and compile-time pinned `@sizeOf`/`@offsetOf` invariants matching
//! `include/quickbatch.h`.

const std = @import("std");
const radix_mod = @import("radix_cache.zig");
const slot_mod = @import("slot_pool.zig");
const sched_mod = @import("scheduler.zig");

const RadixPrefixCache = radix_mod.RadixPrefixCache;
const SlotPool = slot_mod.SlotPool;
const SlotPhase = slot_mod.SlotPhase;
const Scheduler = sched_mod.Scheduler;

// ── ABI Version & Status Codes ───────────────────────────────────────────────

pub const QB_ABI_VERSION: u32 = 1;
pub const QB_VERSION_MAJOR: u32 = 0;
pub const QB_VERSION_MINOR: u32 = 2;
pub const QB_VERSION_PATCH: u32 = 0;
pub const QB_VERSION_STRING: [:0]const u8 = "0.2.0";

pub const QB_OK: i32 = 0;
pub const QB_ERR_INVALID_ARG: i32 = -1;
pub const QB_ERR_OUT_OF_MEMORY: i32 = -2;
pub const QB_ERR_NOT_FOUND: i32 = -3;
pub const QB_ERR_INVALID_STATE: i32 = -4;
pub const QB_ERR_CAPACITY_FULL: i32 = -5;
pub const QB_ERR_REFUSED_MEMORY: i32 = -6;
pub const QB_ERR_STALE_HANDLE: i32 = -7;
pub const QB_ERR_DUPLICATE_ID: i32 = -8;

// ── Opaque C Handles ─────────────────────────────────────────────────────────

pub const QbRadixCache = opaque {};
pub const QbSlotPool = opaque {};
pub const QbScheduler = opaque {};

// ── Pinned `extern struct` Types ─────────────────────────────────────────────

pub const QbVersion = extern struct {
    abi_version: u32 = QB_ABI_VERSION,
    major: u32 = QB_VERSION_MAJOR,
    minor: u32 = QB_VERSION_MINOR,
    patch: u32 = QB_VERSION_PATCH,
};

pub const QbSubmitRequest = extern struct {
    request_id: u64 = 0,
    prompt_tokens: ?[*]const i32 = null,
    prompt_len: u32 = 0,
    max_new_tokens: u32 = 0,
    priority: u8 = @intFromEnum(sched_mod.Priority.normal),
    flags: u8 = 0,
    _pad0: [6]u8 = .{ 0, 0, 0, 0, 0, 0 },
    transient_extra_bytes: u64 = 0,
};

pub const QbBill = sched_mod.Bill;
pub const QbPrefixMatch = radix_mod.PrefixMatch;
pub const QbInsertResult = radix_mod.InsertResult;
pub const QbTrimResult = radix_mod.TrimResult;
pub const QbRadixStats = radix_mod.RadixStats;
pub const QbRollbackResult = slot_mod.RollbackResult;
pub const QbSlotInfo = slot_mod.SlotInfo;
pub const QbSlotPoolStats = slot_mod.SlotPoolStats;
pub const QbSchedulerConfig = sched_mod.SchedulerConfig;
pub const QbStepItem = sched_mod.StepItem;
pub const QbStepPlan = sched_mod.StepPlan;
pub const QbSchedulerStats = sched_mod.SchedulerStats;

// ── Compile-Time Pinned Layout Assertions (matches `include/quickbatch.h`) ───

comptime {
    if (@sizeOf(QbVersion) != 16) @compileError("QbVersion ABI size mismatch");
    if (@offsetOf(QbVersion, "patch") != 12) @compileError("QbVersion.patch offset mismatch");

    if (@sizeOf(QbBill) != 40) @compileError("QbBill ABI size mismatch");
    if (@offsetOf(QbBill, "reclaimable") != 24) @compileError("QbBill.reclaimable offset mismatch");
    if (@offsetOf(QbBill, "chunk") != 32) @compileError("QbBill.chunk offset mismatch");

    if (@sizeOf(QbPrefixMatch) != 32) @compileError("QbPrefixMatch ABI size mismatch");
    if (@offsetOf(QbPrefixMatch, "exact_node_boundary") != 16) @compileError("QbPrefixMatch.exact_node_boundary offset mismatch");
    if (@offsetOf(QbPrefixMatch, "ssm_checkpoint_id") != 24) @compileError("QbPrefixMatch.ssm_checkpoint_id offset mismatch");

    if (@sizeOf(QbInsertResult) != 24) @compileError("QbInsertResult ABI size mismatch");
    if (@offsetOf(QbInsertResult, "inserted_bytes") != 16) @compileError("QbInsertResult.inserted_bytes offset mismatch");

    if (@sizeOf(QbTrimResult) != 16) @compileError("QbTrimResult ABI size mismatch");
    if (@offsetOf(QbTrimResult, "evicted_nodes") != 12) @compileError("QbTrimResult.evicted_nodes offset mismatch");

    if (@sizeOf(QbRadixStats) != 48) @compileError("QbRadixStats ABI size mismatch");
    if (@offsetOf(QbRadixStats, "page_size") != 40) @compileError("QbRadixStats.page_size offset mismatch");

    if (@sizeOf(QbRollbackResult) != 24) @compileError("QbRollbackResult ABI size mismatch");
    if (@offsetOf(QbRollbackResult, "restored_ssm_handle") != 16) @compileError("QbRollbackResult.restored_ssm_handle offset mismatch");

    if (@sizeOf(QbSlotInfo) != 48) @compileError("QbSlotInfo ABI size mismatch");
    if (@offsetOf(QbSlotInfo, "slot_id") != 16) @compileError("QbSlotInfo.slot_id offset mismatch");
    if (@offsetOf(QbSlotInfo, "kv_page_count") != 44) @compileError("QbSlotInfo.kv_page_count offset mismatch");

    if (@sizeOf(QbSlotPoolStats) != 32) @compileError("QbSlotPoolStats ABI size mismatch");
    if (@offsetOf(QbSlotPoolStats, "page_size") != 24) @compileError("QbSlotPoolStats.page_size offset mismatch");

    if (@sizeOf(QbSchedulerConfig) != 64) @compileError("QbSchedulerConfig ABI size mismatch");
    if (@offsetOf(QbSchedulerConfig, "bytes_per_page") != 40) @compileError("QbSchedulerConfig.bytes_per_page offset mismatch");
    if (@offsetOf(QbSchedulerConfig, "radix_max_bytes") != 56) @compileError("QbSchedulerConfig.radix_max_bytes offset mismatch");

    if (@sizeOf(QbStepItem) != 40) @compileError("QbStepItem ABI size mismatch");
    if (@offsetOf(QbStepItem, "token_offset") != 12) @compileError("QbStepItem.token_offset offset mismatch");
    if (@offsetOf(QbStepItem, "ssm_checkpoint_handle") != 32) @compileError("QbStepItem.ssm_checkpoint_handle offset mismatch");

    if (@sizeOf(QbStepPlan) != 2584) @compileError("QbStepPlan ABI size mismatch");
    if (@offsetOf(QbStepPlan, "evicted_bytes") != 16) @compileError("QbStepPlan.evicted_bytes offset mismatch");
    if (@offsetOf(QbStepPlan, "items") != 24) @compileError("QbStepPlan.items offset mismatch");

    if (@sizeOf(QbSchedulerStats) != 64) @compileError("QbSchedulerStats ABI size mismatch");
    if (@offsetOf(QbSchedulerStats, "available_memory_bytes") != 56) @compileError("QbSchedulerStats.available_memory_bytes offset mismatch");

    if (@sizeOf(usize) == 8) {
        if (@sizeOf(QbSubmitRequest) != 40) @compileError("QbSubmitRequest ABI size mismatch");
        if (@offsetOf(QbSubmitRequest, "transient_extra_bytes") != 32) @compileError("QbSubmitRequest.transient_extra_bytes offset mismatch");
    }
}

// ── Internal Cast & Error Translation Helpers ────────────────────────────────

fn asRadix(raw: ?*QbRadixCache) ?*RadixPrefixCache {
    const p = raw orelse return null;
    return @ptrCast(@alignCast(p));
}

fn asRadixConst(raw: ?*const QbRadixCache) ?*const RadixPrefixCache {
    const p = raw orelse return null;
    return @ptrCast(@alignCast(p));
}

fn asSlotPool(raw: ?*QbSlotPool) ?*SlotPool {
    const p = raw orelse return null;
    return @ptrCast(@alignCast(p));
}

fn asSlotPoolConst(raw: ?*const QbSlotPool) ?*const SlotPool {
    const p = raw orelse return null;
    return @ptrCast(@alignCast(p));
}

fn asScheduler(raw: ?*QbScheduler) ?*Scheduler {
    const p = raw orelse return null;
    return @ptrCast(@alignCast(p));
}

fn asSchedulerConst(raw: ?*const QbScheduler) ?*const Scheduler {
    const p = raw orelse return null;
    return @ptrCast(@alignCast(p));
}

fn mapRadixErr(err: radix_mod.Error) i32 {
    return switch (err) {
        error.InvalidConfig => QB_ERR_INVALID_ARG,
        error.StaleHandle => QB_ERR_STALE_HANDLE,
        error.OutOfMemory => QB_ERR_OUT_OF_MEMORY,
    };
}

fn mapSlotErr(err: slot_mod.Error) i32 {
    return switch (err) {
        error.InvalidConfig, error.InvalidSlot, error.InvalidPage, error.InvalidRollback => QB_ERR_INVALID_ARG,
        error.InvalidTransition, error.DoubleFree => QB_ERR_INVALID_STATE,
        error.PoolExhausted, error.OutOfKvPages => QB_ERR_CAPACITY_FULL,
        error.OutOfMemory => QB_ERR_OUT_OF_MEMORY,
    };
}

fn mapSchedErr(err: sched_mod.Error) i32 {
    return switch (err) {
        error.InvalidConfig, error.InvalidRequest => QB_ERR_INVALID_ARG,
        error.DuplicateRequestId => QB_ERR_DUPLICATE_ID,
        error.RequestNotFound => QB_ERR_NOT_FOUND,
        error.InvalidPhase => QB_ERR_INVALID_STATE,
        error.RefusedMemory => QB_ERR_REFUSED_MEMORY,
        error.OutOfKvPages => QB_ERR_CAPACITY_FULL,
        error.OutOfMemory => QB_ERR_OUT_OF_MEMORY,
    };
}

fn decodePriority(raw: u8) ?sched_mod.Priority {
    return switch (raw) {
        0 => .background,
        1 => .normal,
        2 => .high,
        else => null,
    };
}

fn decodeSlotPhase(raw: u8) ?SlotPhase {
    return switch (raw) {
        0 => .free,
        1 => .prefilling,
        2 => .decoding,
        3 => .finishing,
        else => null,
    };
}

fn decodeStepKind(raw: u8) ?sched_mod.StepKind {
    return switch (raw) {
        0 => .idle,
        1 => .prefill_chunk,
        2 => .decode_batch,
        else => null,
    };
}

// ── Version Exports ──────────────────────────────────────────────────────────

pub export fn qb_version(out_ver: ?*QbVersion) callconv(.c) u32 {
    if (out_ver) |v| {
        v.* = .{};
    }
    return QB_ABI_VERSION;
}

pub export fn qb_version_string() callconv(.c) [*:0]const u8 {
    return QB_VERSION_STRING.ptr;
}

// ── Radix Prefix Cache Exports (`qb_radix_*`) ────────────────────────────────

pub export fn qb_radix_create(page_size: u32, bytes_per_page: u64, max_bytes: u64) callconv(.c) ?*QbRadixCache {
    const ptr = std.heap.c_allocator.create(RadixPrefixCache) catch return null;
    ptr.* = RadixPrefixCache.initWithConfig(std.heap.c_allocator, page_size, bytes_per_page, max_bytes) catch {
        std.heap.c_allocator.destroy(ptr);
        return null;
    };
    return @ptrCast(ptr);
}

pub export fn qb_radix_destroy(handle: ?*QbRadixCache) callconv(.c) void {
    const cache = asRadix(handle) orelse return;
    cache.deinit();
    std.heap.c_allocator.destroy(cache);
}

pub export fn qb_radix_insert(
    handle: ?*QbRadixCache,
    tokens: ?[*]const i32,
    num_tokens: u32,
    page_ids: ?[*]const u32,
    num_pages: u32,
    ssm_checkpoint_id: u64,
    out_result: ?*QbInsertResult,
) callconv(.c) i32 {
    const cache = asRadix(handle) orelse return QB_ERR_INVALID_ARG;
    const tok_slice: []const i32 = if (num_tokens == 0) &.{} else (tokens orelse return QB_ERR_INVALID_ARG)[0..num_tokens];
    const page_slice: []const u32 = if (num_pages == 0) &.{} else (page_ids orelse return QB_ERR_INVALID_ARG)[0..num_pages];
    const res = cache.insertPrefixWithSsm(tok_slice, page_slice, ssm_checkpoint_id) catch |err| return mapRadixErr(err);
    if (out_result) |o| o.* = res;
    return QB_OK;
}

pub export fn qb_radix_match(
    handle: ?*QbRadixCache,
    tokens: ?[*]const i32,
    num_tokens: u32,
    out_pages: ?[*]u32,
    max_pages: u32,
    out_match: ?*QbPrefixMatch,
) callconv(.c) i32 {
    const cache = asRadix(handle) orelse return QB_ERR_INVALID_ARG;
    const tok_slice: []const i32 = if (num_tokens == 0) &.{} else (tokens orelse return QB_ERR_INVALID_ARG)[0..num_tokens];
    const page_slice: []u32 = if (max_pages == 0) &.{} else (out_pages orelse return QB_ERR_INVALID_ARG)[0..max_pages];
    const m = cache.matchPrefix(tok_slice, page_slice);
    if (out_match) |o| o.* = m;
    return QB_OK;
}

pub export fn qb_radix_pin_match(
    handle: ?*QbRadixCache,
    match_ptr: ?*const QbPrefixMatch,
    out_leaf_node: ?*u32,
) callconv(.c) i32 {
    const cache = asRadix(handle) orelse return QB_ERR_INVALID_ARG;
    const m = match_ptr orelse return QB_ERR_INVALID_ARG;
    const leaf = cache.pinMatch(m.*) catch |err| return mapRadixErr(err);
    if (out_leaf_node) |o| o.* = leaf;
    return QB_OK;
}

pub export fn qb_radix_pin_chain(handle: ?*QbRadixCache, leaf_node: u32) callconv(.c) i32 {
    const cache = asRadix(handle) orelse return QB_ERR_INVALID_ARG;
    cache.pinChain(leaf_node);
    return QB_OK;
}

pub export fn qb_radix_unpin_chain(handle: ?*QbRadixCache, leaf_node: u32) callconv(.c) i32 {
    const cache = asRadix(handle) orelse return QB_ERR_INVALID_ARG;
    cache.unpinChain(leaf_node);
    return QB_OK;
}

pub export fn qb_radix_trim(
    handle: ?*QbRadixCache,
    want_bytes: u64,
    out_freed_pages: ?[*]u32,
    max_freed_pages: u32,
    out_trim: ?*QbTrimResult,
) callconv(.c) i32 {
    const cache = asRadix(handle) orelse return QB_ERR_INVALID_ARG;
    const res: QbTrimResult = if (out_freed_pages) |buf|
        cache.trimCollect(want_bytes, buf[0..max_freed_pages])
    else
        cache.trimSummary(want_bytes);
    if (out_trim) |o| o.* = res;
    return QB_OK;
}

pub export fn qb_radix_reclaimable_for(
    handle: ?*const QbRadixCache,
    tokens: ?[*]const i32,
    num_tokens: u32,
) callconv(.c) u64 {
    const cache = asRadixConst(handle) orelse return 0;
    const tok_slice: []const i32 = if (num_tokens == 0) &.{} else (tokens orelse return 0)[0..num_tokens];
    return cache.reclaimableBytesFor(tok_slice);
}

pub export fn qb_radix_stats(handle: ?*const QbRadixCache, out_stats: ?*QbRadixStats) callconv(.c) i32 {
    const cache = asRadixConst(handle) orelse return QB_ERR_INVALID_ARG;
    const out = out_stats orelse return QB_ERR_INVALID_ARG;
    out.* = cache.stats();
    return QB_OK;
}

// ── Slot Pool Exports (`qb_slot_*`) ──────────────────────────────────────────

pub export fn qb_slot_pool_create(
    max_slots: u16,
    total_pages: u32,
    page_size: u32,
    bytes_per_page: u64,
) callconv(.c) ?*QbSlotPool {
    const ptr = std.heap.c_allocator.create(SlotPool) catch return null;
    ptr.* = SlotPool.init(std.heap.c_allocator, .{
        .max_slots = max_slots,
        .total_pages = total_pages,
        .page_size = page_size,
        .bytes_per_page = bytes_per_page,
    }) catch {
        std.heap.c_allocator.destroy(ptr);
        return null;
    };
    return @ptrCast(ptr);
}

pub export fn qb_slot_pool_destroy(handle: ?*QbSlotPool) callconv(.c) void {
    const pool = asSlotPool(handle) orelse return;
    pool.deinit();
    std.heap.c_allocator.destroy(pool);
}

pub export fn qb_slot_acquire(
    handle: ?*QbSlotPool,
    request_id: u64,
    prompt_tokens: ?[*]const i32,
    prompt_len: u32,
    max_new_tokens: u32,
    priority: u8,
    flags: u8,
    out_slot_id: ?*u16,
) callconv(.c) i32 {
    const pool = asSlotPool(handle) orelse return QB_ERR_INVALID_ARG;
    const out = out_slot_id orelse return QB_ERR_INVALID_ARG;
    if (prompt_len == 0) return QB_ERR_INVALID_ARG;
    const toks = (prompt_tokens orelse return QB_ERR_INVALID_ARG)[0..prompt_len];
    const sid = pool.acquire(request_id, toks, max_new_tokens, priority, flags) catch |err| return mapSlotErr(err);
    out.* = sid;
    return QB_OK;
}

pub export fn qb_slot_transition(handle: ?*QbSlotPool, slot_id: u16, new_phase: u8) callconv(.c) i32 {
    const pool = asSlotPool(handle) orelse return QB_ERR_INVALID_ARG;
    const phase = decodeSlotPhase(new_phase) orelse return QB_ERR_INVALID_ARG;
    pool.transition(slot_id, phase) catch |err| return mapSlotErr(err);
    return QB_OK;
}

pub export fn qb_slot_advance_prefill(
    handle: ?*QbSlotPool,
    slot_id: u16,
    tokens_processed: u32,
    ssm_handle: u64,
) callconv(.c) i32 {
    const pool = asSlotPool(handle) orelse return QB_ERR_INVALID_ARG;
    pool.advancePrefill(slot_id, tokens_processed, ssm_handle) catch |err| return mapSlotErr(err);
    return QB_OK;
}

pub export fn qb_slot_append_tokens(
    handle: ?*QbSlotPool,
    slot_id: u16,
    tokens: ?[*]const i32,
    num_tokens: u32,
    ssm_handle: u64,
) callconv(.c) i32 {
    const pool = asSlotPool(handle) orelse return QB_ERR_INVALID_ARG;
    const tok_slice: []const i32 = if (num_tokens == 0) &.{} else (tokens orelse return QB_ERR_INVALID_ARG)[0..num_tokens];
    pool.appendDecodedTokens(slot_id, tok_slice, ssm_handle) catch |err| return mapSlotErr(err);
    return QB_OK;
}

pub export fn qb_slot_rollback(
    handle: ?*QbSlotPool,
    slot_id: u16,
    target_kv_len: u32,
    out_rollback: ?*QbRollbackResult,
) callconv(.c) i32 {
    const pool = asSlotPool(handle) orelse return QB_ERR_INVALID_ARG;
    const res = pool.rollbackTo(slot_id, target_kv_len) catch |err| return mapSlotErr(err);
    if (out_rollback) |o| o.* = res;
    return QB_OK;
}

pub export fn qb_slot_rewind_speculative(
    handle: ?*QbSlotPool,
    slot_id: u16,
    rejected_tokens: u32,
    out_rollback: ?*QbRollbackResult,
) callconv(.c) i32 {
    const pool = asSlotPool(handle) orelse return QB_ERR_INVALID_ARG;
    const res = pool.rewindSpeculative(slot_id, rejected_tokens) catch |err| return mapSlotErr(err);
    if (out_rollback) |o| o.* = res;
    return QB_OK;
}

pub export fn qb_slot_release(handle: ?*QbSlotPool, slot_id: u16) callconv(.c) i32 {
    const pool = asSlotPool(handle) orelse return QB_ERR_INVALID_ARG;
    pool.releaseImmediate(slot_id) catch |err| return mapSlotErr(err);
    return QB_OK;
}

pub export fn qb_slot_info(handle: ?*const QbSlotPool, slot_id: u16, out_info: ?*QbSlotInfo) callconv(.c) i32 {
    const pool = asSlotPoolConst(handle) orelse return QB_ERR_INVALID_ARG;
    const out = out_info orelse return QB_ERR_INVALID_ARG;
    const s = pool.getConst(slot_id) catch |err| return mapSlotErr(err);
    out.* = s.info();
    return QB_OK;
}

pub export fn qb_slot_active_ids(handle: ?*const QbSlotPool, out_ids: ?[*]u16, max_ids: u32) callconv(.c) u32 {
    const pool = asSlotPoolConst(handle) orelse return 0;
    const src = pool.activeSlots();
    if (out_ids) |dst| {
        const n = @min(src.len, max_ids);
        if (n > 0) @memcpy(dst[0..n], src[0..n]);
    }
    return @intCast(src.len);
}

pub export fn qb_slot_decoding_ids(handle: ?*const QbSlotPool, out_ids: ?[*]u16, max_ids: u32) callconv(.c) u32 {
    const pool = asSlotPoolConst(handle) orelse return 0;
    const src = pool.decodingSlots();
    if (out_ids) |dst| {
        const n = @min(src.len, max_ids);
        if (n > 0) @memcpy(dst[0..n], src[0..n]);
    }
    return @intCast(src.len);
}

pub export fn qb_slot_pool_stats(handle: ?*const QbSlotPool, out_stats: ?*QbSlotPoolStats) callconv(.c) i32 {
    const pool = asSlotPoolConst(handle) orelse return QB_ERR_INVALID_ARG;
    const out = out_stats orelse return QB_ERR_INVALID_ARG;
    out.* = pool.stats();
    return QB_OK;
}

// ── Scheduler Exports (`qb_scheduler_*`) ─────────────────────────────────────

pub export fn qb_scheduler_config_default(out_cfg: ?*QbSchedulerConfig) callconv(.c) void {
    const out = out_cfg orelse return;
    out.* = .{};
}

pub export fn qb_scheduler_create(cfg_ptr: ?*const QbSchedulerConfig) callconv(.c) ?*QbScheduler {
    const cfg: QbSchedulerConfig = if (cfg_ptr) |p| p.* else .{};
    const ptr = std.heap.c_allocator.create(Scheduler) catch return null;
    ptr.* = Scheduler.init(std.heap.c_allocator, cfg) catch {
        std.heap.c_allocator.destroy(ptr);
        return null;
    };
    return @ptrCast(ptr);
}

pub export fn qb_scheduler_destroy(handle: ?*QbScheduler) callconv(.c) void {
    const sched = asScheduler(handle) orelse return;
    sched.deinit();
    std.heap.c_allocator.destroy(sched);
}

pub export fn qb_scheduler_check_admission(
    handle: ?*const QbScheduler,
    prompt_tokens: ?[*]const i32,
    prompt_len: u32,
    max_new_tokens: u32,
    flags: u8,
    transient_extra_bytes: u64,
    out_bill: ?*QbBill,
) callconv(.c) i32 {
    const sched = asSchedulerConst(handle) orelse return QB_ERR_INVALID_ARG;
    if (prompt_len == 0) return QB_ERR_INVALID_ARG;
    const toks = (prompt_tokens orelse return QB_ERR_INVALID_ARG)[0..prompt_len];
    const skip_cache = (flags & sched_mod.SUBMIT_FLAG_SKIP_PREFIX_CACHE) != 0;
    const verdict = sched.checkAdmission(toks, max_new_tokens, skip_cache, transient_extra_bytes, out_bill);
    return @intFromEnum(verdict);
}

pub export fn qb_scheduler_submit(handle: ?*QbScheduler, req_ptr: ?*const QbSubmitRequest) callconv(.c) i32 {
    const sched = asScheduler(handle) orelse return QB_ERR_INVALID_ARG;
    const r = req_ptr orelse return QB_ERR_INVALID_ARG;
    if (r.prompt_len == 0) return QB_ERR_INVALID_ARG;
    const toks = (r.prompt_tokens orelse return QB_ERR_INVALID_ARG)[0..r.prompt_len];
    const prio = decodePriority(r.priority) orelse return QB_ERR_INVALID_ARG;
    sched.submit(.{
        .request_id = r.request_id,
        .prompt_tokens = toks,
        .max_new_tokens = r.max_new_tokens,
        .priority = prio,
        .exclusive = (r.flags & sched_mod.SUBMIT_FLAG_EXCLUSIVE) != 0,
        .skip_prefix_cache = (r.flags & sched_mod.SUBMIT_FLAG_SKIP_PREFIX_CACHE) != 0,
        .speculative_enabled = (r.flags & sched_mod.SUBMIT_FLAG_SPECULATIVE) != 0,
        .transient_extra_bytes = r.transient_extra_bytes,
    }) catch |err| return mapSchedErr(err);
    return QB_OK;
}

pub export fn qb_scheduler_plan_step(handle: ?*QbScheduler, out_plan: ?*QbStepPlan) callconv(.c) i32 {
    const sched = asScheduler(handle) orelse return QB_ERR_INVALID_ARG;
    const out = out_plan orelse return QB_ERR_INVALID_ARG;
    out.* = sched.planNextStep() catch |err| return mapSchedErr(err);
    return QB_OK;
}

pub export fn qb_scheduler_commit_prefill(
    handle: ?*QbScheduler,
    request_id: u64,
    tokens_processed: u32,
    ssm_handle: u64,
) callconv(.c) i32 {
    const sched = asScheduler(handle) orelse return QB_ERR_INVALID_ARG;
    sched.commitPrefill(request_id, tokens_processed, ssm_handle) catch |err| return mapSchedErr(err);
    return QB_OK;
}

pub export fn qb_scheduler_commit_decode(
    handle: ?*QbScheduler,
    request_id: u64,
    accepted_tokens: ?[*]const i32,
    num_accepted: u32,
    hit_eos: bool,
    ssm_handle: u64,
    out_finished: ?*bool,
) callconv(.c) i32 {
    const sched = asScheduler(handle) orelse return QB_ERR_INVALID_ARG;
    const toks: []const i32 = if (num_accepted == 0) &.{} else (accepted_tokens orelse return QB_ERR_INVALID_ARG)[0..num_accepted];
    const finished = sched.commitDecode(request_id, toks, hit_eos, ssm_handle) catch |err| return mapSchedErr(err);
    if (out_finished) |o| o.* = finished;
    return QB_OK;
}

pub export fn qb_scheduler_rollback(
    handle: ?*QbScheduler,
    request_id: u64,
    rejected_tokens: u32,
    out_rollback: ?*QbRollbackResult,
) callconv(.c) i32 {
    const sched = asScheduler(handle) orelse return QB_ERR_INVALID_ARG;
    const res = sched.rollbackSpeculative(request_id, rejected_tokens) catch |err| return mapSchedErr(err);
    if (out_rollback) |o| o.* = res;
    return QB_OK;
}

pub export fn qb_scheduler_record_step_ns(handle: ?*QbScheduler, step_kind: u8, elapsed_ns: u64) callconv(.c) void {
    const sched = asScheduler(handle) orelse return;
    const kind = decodeStepKind(step_kind) orelse return;
    sched.recordStepDuration(kind, elapsed_ns);
}

pub export fn qb_scheduler_cancel(handle: ?*QbScheduler, request_id: u64) callconv(.c) bool {
    const sched = asScheduler(handle) orelse return false;
    return sched.cancel(request_id);
}

pub export fn qb_scheduler_evict_cache(
    handle: ?*QbScheduler,
    want_bytes: u64,
    out_trim: ?*QbTrimResult,
) callconv(.c) i32 {
    const sched = asScheduler(handle) orelse return QB_ERR_INVALID_ARG;
    const res = sched.evictFromCache(want_bytes);
    if (out_trim) |o| o.* = res;
    return QB_OK;
}

pub export fn qb_scheduler_stats(handle: ?*const QbScheduler, out_stats: ?*QbSchedulerStats) callconv(.c) i32 {
    const sched = asSchedulerConst(handle) orelse return QB_ERR_INVALID_ARG;
    const out = out_stats orelse return QB_ERR_INVALID_ARG;
    out.* = sched.stats();
    return QB_OK;
}
