//! Pinned C ABI for `quickdraft` (`libquickdraft`).
//!
//! Exports deterministic `extern struct` layouts and `callconv(.c)` entrypoints so Zig, C,
//! C++, Rust, Python (ctypes/cffi), and Swift can bind directly with zero runtime overhead:
//! - `qd_version`, `qd_abi_version`, `qd_version_string`
//! - `qd_tree_*` (512-node speculative tree builder, causal masks, paths)
//! - `qd_verify_*` (greedy, stochastic precomputed, full-vocab SpecInfer, Philox PRNG, residual sampler)
//! - `qd_planner_*` (EV width optimizer, IRLS VerifyBudget, StepCosts, Splash-Tree allocator)
//! - `qd_ngram_*` (O(1) rolling-hash suffix prompt-lookup drafter)
//! - `qd_batch_pool_*` (`B=1..64` pooled drafter pack/commit/KV-rewind coordinator)

const std = @import("std");
const tree_mod = @import("tree.zig");
const verify_mod = @import("verify.zig");
const planner_mod = @import("planner.zig");
const drafters_mod = @import("drafters.zig");

pub const QD_ABI_VERSION: u32 = 1;
pub const QD_VERSION_PACKED: u32 = (0 << 16) | (2 << 8) | 0; // 0.2.0
pub const QD_VERSION_STR: [:0]const u8 = "0.2.0";

pub const QD_OK: i32 = 0;
pub const QD_ERR_INVALID_ARG: i32 = -1;
pub const QD_ERR_FULL: i32 = -2;
pub const QD_ERR_INVALID_SHAPE: i32 = -3;
pub const QD_ERR_EMPTY: i32 = -4;
pub const QD_ERR_ALLOC: i32 = -5;
pub const QD_ERR_NOT_FOUND: i32 = -6;
pub const QD_ERR_INVALID_TREE: i32 = -7;

// ── Pinned `extern struct` ABI Layouts ───────────────────────────────────────

pub const QdVerifyResult = extern struct {
    accepted_nodes_len: u32 = 0,
    emitted_len: u32 = 0,
    bonus_token: i32 = 0,
    terminal_node: u16 = 0,
    kv_compact_needed: u8 = 0,
    stopped_on_eos: u8 = 0,
    accepted_nodes: [tree_mod.MAX_TREE_NODES]u16 = @splat(0),
    emitted_tokens: [tree_mod.MAX_TREE_NODES]i32 = @splat(0),
};

pub const QdPlannerConfig = extern struct {
    ema_alpha: f32 = 0.20,
    fallback_base_ms: f32 = 9.0,
    fallback_step_ms: f32 = 1.4,
    hysteresis: f32 = planner_mod.default_hysteresis_margin,
    max_batch_tokens_knee: u32 = 512,
    max_step_jump_ratio: f32 = 1.60,
    max_pooled_width: u8 = planner_mod.MAX_GROUP_WIDTH,
    max_solo_width: u8 = planner_mod.MAX_SOLO_WIDTH,
    _pad: [2]u8 = @splat(0),
};

pub const QdWidthDecision = extern struct {
    chosen_w: u8 = 1,
    best_w: u8 = 1,
    knee_clamped: u8 = 0,
    used_cold_fallback: u8 = 0,
    switched: u8 = 0,
    _pad: [3]u8 = @splat(0),
    best_score: f32 = 0.0,
    current_score: f32 = 0.0,
    expected_tokens: f32 = 1.0,
    predicted_ms: f32 = 0.0,
};

pub const QdSplashBudgetResult = extern struct {
    node_count: u16 = 0,
    max_depth_used: u16 = 0,
    expected_tokens: f32 = 1.0,
    nodes_per_depth: [planner_mod.MAX_TRACKED_DEPTH]u16 = @splat(0),
    parents: [tree_mod.MAX_TREE_NODES]i32 = @splat(-1),
    depths: [tree_mod.MAX_TREE_NODES]u16 = @splat(0),
    rank_in_parent: [tree_mod.MAX_TREE_NODES]u16 = @splat(0),
    reach_prob: [tree_mod.MAX_TREE_NODES]f32 = @splat(0.0),
};

pub const QdSlotConfig = extern struct {
    slot_id: u32 = 0,
    initial_kv_pos: u32 = 0,
    max_new_tokens: u32 = 0,
    anchor_token: i32 = 0,
    drafter_kind: u8 = 0,
    _pad: [3]u8 = @splat(0),
};

pub const QdPackedBatchInfo = extern struct {
    slot_count: u32 = 0,
    total_tokens: u32 = 0,
    uniform_width: u16 = 0,
    _pad: u16 = 0,
};

pub const QdSlotKvOp = extern struct {
    slot_id: u32 = 0,
    kv_anchor_pos: u32 = 0,
    kv_new_pos: u32 = 0,
    kv_rewind_from: u32 = 0,
    kv_rewind_to: u32 = 0,
    accepted_drafts: u16 = 0,
    emitted_len: u16 = 0,
    compact_len: u16 = 0,
    kv_compact_needed: u8 = 0,
    finished: u8 = 0,
    compact_src_rows: [tree_mod.MAX_TREE_NODES]u16 = @splat(0),
};

// Compile-time ABI layout pins (must match `include/quickdraft.h` byte-for-byte).
comptime {
    if (@sizeOf(QdVerifyResult) != 3088) @compileError("QdVerifyResult ABI size drift");
    if (@offsetOf(QdVerifyResult, "accepted_nodes") != 16) @compileError("QdVerifyResult.accepted_nodes offset drift");
    if (@offsetOf(QdVerifyResult, "emitted_tokens") != 1040) @compileError("QdVerifyResult.emitted_tokens offset drift");

    if (@sizeOf(QdPlannerConfig) != 28) @compileError("QdPlannerConfig ABI size drift");
    if (@offsetOf(QdPlannerConfig, "max_batch_tokens_knee") != 16) @compileError("QdPlannerConfig offset drift");
    if (@offsetOf(QdPlannerConfig, "max_pooled_width") != 24) @compileError("QdPlannerConfig offset drift");

    if (@sizeOf(QdWidthDecision) != 24) @compileError("QdWidthDecision ABI size drift");
    if (@offsetOf(QdWidthDecision, "best_score") != 8) @compileError("QdWidthDecision.best_score offset drift");
    if (@offsetOf(QdWidthDecision, "predicted_ms") != 20) @compileError("QdWidthDecision.predicted_ms offset drift");

    if (@sizeOf(QdSplashBudgetResult) != 6184) @compileError("QdSplashBudgetResult ABI size drift");
    if (@offsetOf(QdSplashBudgetResult, "parents") != 40) @compileError("QdSplashBudgetResult.parents offset drift");
    if (@offsetOf(QdSplashBudgetResult, "reach_prob") != 4136) @compileError("QdSplashBudgetResult.reach_prob offset drift");

    if (@sizeOf(QdSlotConfig) != 20) @compileError("QdSlotConfig ABI size drift");
    if (@sizeOf(QdPackedBatchInfo) != 12) @compileError("QdPackedBatchInfo ABI size drift");

    if (@sizeOf(QdSlotKvOp) != 1052) @compileError("QdSlotKvOp ABI size drift");
    if (@offsetOf(QdSlotKvOp, "compact_src_rows") != 28) @compileError("QdSlotKvOp.compact_src_rows offset drift");
}

// Opaque C handle types.
pub const QdTree = opaque {};
pub const QdPlanner = opaque {};
pub const QdNgram = opaque {};
pub const QdBatchPool = opaque {};

fn mapTreeError(err: tree_mod.TreeError) i32 {
    return switch (err) {
        error.TreeFull => QD_ERR_FULL,
        error.EmptyTree => QD_ERR_EMPTY,
        error.InvalidShape => QD_ERR_INVALID_SHAPE,
        error.InvalidParent, error.CycleDetected, error.DisconnectedTree, error.IndexOutOfBounds => QD_ERR_INVALID_TREE,
    };
}

fn mapVerifyError(err: verify_mod.VerifyError) i32 {
    return switch (err) {
        error.EmptyTree => QD_ERR_EMPTY,
        error.InvalidShape, error.EmptyVocab, error.BatchTooLarge, error.ScratchTooSmall, error.TokenOutOfVocab => QD_ERR_INVALID_SHAPE,
    };
}

fn copyVerifyResultToC(src: *const verify_mod.VerifyResult, dst: *QdVerifyResult) void {
    dst.accepted_nodes_len = @intCast(src.accepted_nodes_len);
    dst.emitted_len = @intCast(src.emitted_len);
    dst.bonus_token = src.bonus_token;
    dst.terminal_node = src.terminal_node;
    dst.kv_compact_needed = if (src.kv_compact_needed) 1 else 0;
    dst.stopped_on_eos = if (src.stopped_on_eos) 1 else 0;
    @memcpy(dst.accepted_nodes[0..src.accepted_nodes_len], src.accepted_nodes[0..src.accepted_nodes_len]);
    @memcpy(dst.emitted_tokens[0..src.emitted_len], src.emitted_tokens[0..src.emitted_len]);
}

// ── Version Exports ──────────────────────────────────────────────────────────

pub export fn qd_version() callconv(.c) u32 {
    return QD_VERSION_PACKED;
}

pub export fn qd_abi_version() callconv(.c) u32 {
    return QD_ABI_VERSION;
}

pub export fn qd_version_string() callconv(.c) [*:0]const u8 {
    return QD_VERSION_STR.ptr;
}

// ── Tree Exports (`qd_tree_*`) ───────────────────────────────────────────────

pub export fn qd_tree_create() callconv(.c) ?*QdTree {
    const t = std.heap.c_allocator.create(tree_mod.TreeDraft) catch return null;
    t.* = .{};
    return @ptrCast(t);
}

pub export fn qd_tree_destroy(raw: ?*QdTree) callconv(.c) void {
    const t: *tree_mod.TreeDraft = @ptrCast(@alignCast(raw orelse return));
    std.heap.c_allocator.destroy(t);
}

pub export fn qd_tree_reset(raw: ?*QdTree, root_token: i32) callconv(.c) i32 {
    const t: *tree_mod.TreeDraft = @ptrCast(@alignCast(raw orelse return QD_ERR_INVALID_ARG));
    t.reset(root_token);
    return QD_OK;
}

pub export fn qd_tree_add_child(
    raw: ?*QdTree,
    parent_idx: u16,
    token_id: i32,
    draft_prob: f32,
    out_node_idx: ?*u16,
) callconv(.c) i32 {
    const t: *tree_mod.TreeDraft = @ptrCast(@alignCast(raw orelse return QD_ERR_INVALID_ARG));
    const idx = t.addChild(parent_idx, token_id, draft_prob) catch |err| return mapTreeError(err);
    if (out_node_idx) |o| o.* = idx;
    return QD_OK;
}

pub export fn qd_tree_from_linear(
    raw: ?*QdTree,
    root_token: i32,
    draft_tokens: ?[*]const i32,
    draft_len: usize,
) callconv(.c) i32 {
    const t: *tree_mod.TreeDraft = @ptrCast(@alignCast(raw orelse return QD_ERR_INVALID_ARG));
    const slice: []const i32 = if (draft_len == 0)
        &.{}
    else if (draft_tokens) |p|
        p[0..draft_len]
    else
        return QD_ERR_INVALID_ARG;

    t.* = tree_mod.TreeDraft.fromLinearDraft(root_token, slice) catch |err| return mapTreeError(err);
    return QD_OK;
}

pub export fn qd_tree_from_parents(
    raw: ?*QdTree,
    tokens: ?[*]const i32,
    parents: ?[*]const i32,
    probs: ?[*]const f32,
    count: usize,
) callconv(.c) i32 {
    const t: *tree_mod.TreeDraft = @ptrCast(@alignCast(raw orelse return QD_ERR_INVALID_ARG));
    if (count == 0) return QD_ERR_EMPTY;
    const tok_p = tokens orelse return QD_ERR_INVALID_ARG;
    const par_p = parents orelse return QD_ERR_INVALID_ARG;
    const prob_slice: ?[]const f32 = if (probs) |p| p[0..count] else null;

    t.* = tree_mod.TreeDraft.fromParentPointers(
        tok_p[0..count],
        par_p[0..count],
        prob_slice,
    ) catch |err| return mapTreeError(err);
    return QD_OK;
}

pub export fn qd_tree_len(raw: ?*const QdTree) callconv(.c) u16 {
    const t: *const tree_mod.TreeDraft = @ptrCast(@alignCast(raw orelse return 0));
    return t.len;
}

pub export fn qd_tree_max_depth(raw: ?*const QdTree) callconv(.c) u16 {
    const t: *const tree_mod.TreeDraft = @ptrCast(@alignCast(raw orelse return 0));
    return t.max_depth;
}

pub export fn qd_tree_fill_tokens_positions(
    raw: ?*const QdTree,
    base_pos: i32,
    out_tokens: ?[*]i32,
    out_positions: ?[*]i32,
    cap: usize,
) callconv(.c) i32 {
    const t: *const tree_mod.TreeDraft = @ptrCast(@alignCast(raw orelse return QD_ERR_INVALID_ARG));
    const tp = out_tokens orelse return QD_ERR_INVALID_ARG;
    const pp = out_positions orelse return QD_ERR_INVALID_ARG;
    _ = t.fillTokenAndPositions(base_pos, tp[0..cap], pp[0..cap]) catch |err| return mapTreeError(err);
    return QD_OK;
}

pub export fn qd_tree_build_mask_u8(
    raw: ?*const QdTree,
    out_mask: ?[*]u8,
    cap: usize,
) callconv(.c) i32 {
    const t: *const tree_mod.TreeDraft = @ptrCast(@alignCast(raw orelse return QD_ERR_INVALID_ARG));
    const mp = out_mask orelse return QD_ERR_INVALID_ARG;
    t.buildCausalMaskU8(mp[0..cap]) catch |err| return mapTreeError(err);
    return QD_OK;
}

pub export fn qd_tree_build_mask_bitset(
    raw: ?*const QdTree,
    out_words: ?[*]u64,
    words_per_row: usize,
    cap_words: usize,
) callconv(.c) i32 {
    const t: *const tree_mod.TreeDraft = @ptrCast(@alignCast(raw orelse return QD_ERR_INVALID_ARG));
    const wp = out_words orelse return QD_ERR_INVALID_ARG;
    t.buildCausalMaskBitset(wp[0..cap_words], words_per_row) catch |err| return mapTreeError(err);
    return QD_OK;
}

pub export fn qd_tree_extract_path(
    raw: ?*const QdTree,
    leaf_idx: u16,
    out_nodes: ?[*]u16,
    cap: usize,
    out_len: ?*usize,
) callconv(.c) i32 {
    const t: *const tree_mod.TreeDraft = @ptrCast(@alignCast(raw orelse return QD_ERR_INVALID_ARG));
    const np = out_nodes orelse return QD_ERR_INVALID_ARG;
    const n = t.extractPath(leaf_idx, np[0..cap]) catch |err| return mapTreeError(err);
    if (out_len) |ol| ol.* = n;
    return QD_OK;
}

// ── Verify Exports (`qd_verify_*`) ───────────────────────────────────────────

pub export fn qd_verify_philox_uniform(request_id: u64, round_id: u64, sub_index: u32) callconv(.c) f32 {
    const rng = verify_mod.Philox4x32.init(.{ .request_id = request_id, .round_id = round_id });
    return rng.uniformF32(sub_index);
}

pub export fn qd_verify_residual_sample(
    target_probs: ?[*]const f32,
    draft_probs: ?[*]const f32,
    vocab_size: usize,
    request_id: u64,
    round_id: u64,
    draw_idx: u32,
    out_token: ?*i32,
) callconv(.c) i32 {
    const tp = target_probs orelse return QD_ERR_INVALID_ARG;
    const dp = draft_probs orelse return QD_ERR_INVALID_ARG;
    const ot = out_token orelse return QD_ERR_INVALID_ARG;
    if (vocab_size == 0) return QD_ERR_INVALID_SHAPE;

    const rng = verify_mod.Philox4x32.init(.{ .request_id = request_id, .round_id = round_id });
    const tok = verify_mod.sampleResidual(
        tp[0..vocab_size],
        dp[0..vocab_size],
        rng.uniformF32(draw_idx),
    ) catch |err| return mapVerifyError(err);
    ot.* = tok;
    return QD_OK;
}

pub export fn qd_verify_greedy(
    raw_tree: ?*const QdTree,
    target_argmax: ?[*]const i32,
    target_len: usize,
    eos_tokens: ?[*]const i32,
    eos_len: usize,
    max_emit: usize,
    out_res: ?*QdVerifyResult,
) callconv(.c) i32 {
    const t: *const tree_mod.TreeDraft = @ptrCast(@alignCast(raw_tree orelse return QD_ERR_INVALID_ARG));
    const ta = target_argmax orelse return QD_ERR_INVALID_ARG;
    const dst = out_res orelse return QD_ERR_INVALID_ARG;

    const eos_slice: []const i32 = if (eos_len == 0)
        &.{}
    else if (eos_tokens) |ep|
        ep[0..eos_len]
    else
        return QD_ERR_INVALID_ARG;

    const opts = verify_mod.VerifyOptions{
        .eos_tokens = eos_slice,
        .max_emit_tokens = if (max_emit > 0) max_emit else null,
    };
    const res = verify_mod.verifyGreedyWithOptions(t, ta[0..target_len], opts) catch |err| return mapVerifyError(err);
    copyVerifyResultToC(&res, dst);
    return QD_OK;
}

pub export fn qd_verify_stochastic_precomputed(
    raw_tree: ?*const QdTree,
    target_child_probs: ?[*]const f32,
    fallback_tokens: ?[*]const i32,
    request_id: u64,
    round_id: u64,
    eos_tokens: ?[*]const i32,
    eos_len: usize,
    max_emit: usize,
    out_res: ?*QdVerifyResult,
) callconv(.c) i32 {
    const t: *const tree_mod.TreeDraft = @ptrCast(@alignCast(raw_tree orelse return QD_ERR_INVALID_ARG));
    const tcp = target_child_probs orelse return QD_ERR_INVALID_ARG;
    const fb = fallback_tokens orelse return QD_ERR_INVALID_ARG;
    const dst = out_res orelse return QD_ERR_INVALID_ARG;

    const n: usize = t.len;
    if (n == 0) return QD_ERR_EMPTY;

    const eos_slice: []const i32 = if (eos_len == 0)
        &.{}
    else if (eos_tokens) |ep|
        ep[0..eos_len]
    else
        return QD_ERR_INVALID_ARG;

    const opts = verify_mod.VerifyOptions{
        .eos_tokens = eos_slice,
        .max_emit_tokens = if (max_emit > 0) max_emit else null,
    };
    const res = verify_mod.verifyStochasticPrecomputed(
        t,
        tcp[0..n],
        fb[0..n],
        null,
        .{ .request_id = request_id, .round_id = round_id },
        opts,
    ) catch |err| return mapVerifyError(err);
    copyVerifyResultToC(&res, dst);
    return QD_OK;
}

pub export fn qd_verify_stochastic_vocab(
    raw_tree: ?*const QdTree,
    vocab_size: usize,
    target_probs: ?[*]const f32,
    draft_probs: ?[*]const f32,
    request_id: u64,
    round_id: u64,
    eos_tokens: ?[*]const i32,
    eos_len: usize,
    max_emit: usize,
    out_res: ?*QdVerifyResult,
) callconv(.c) i32 {
    const t: *const tree_mod.TreeDraft = @ptrCast(@alignCast(raw_tree orelse return QD_ERR_INVALID_ARG));
    const tp = target_probs orelse return QD_ERR_INVALID_ARG;
    const dst = out_res orelse return QD_ERR_INVALID_ARG;
    const n: usize = t.len;
    if (n == 0) return QD_ERR_EMPTY;
    if (vocab_size == 0) return QD_ERR_INVALID_SHAPE;

    const total = std.math.mul(usize, n, vocab_size) catch return QD_ERR_INVALID_SHAPE;
    const dp_slice: ?[]const f32 = if (draft_probs) |dp| dp[0..total] else null;
    const eos_slice: []const i32 = if (eos_len == 0)
        &.{}
    else if (eos_tokens) |ep|
        ep[0..eos_len]
    else
        return QD_ERR_INVALID_ARG;

    var heap_scratch: ?[]f32 = null;
    defer if (heap_scratch) |hs| std.heap.c_allocator.free(hs);
    if (vocab_size > 4096) {
        heap_scratch = std.heap.c_allocator.alloc(f32, vocab_size) catch return QD_ERR_ALLOC;
    }

    const opts = verify_mod.VerifyOptions{
        .eos_tokens = eos_slice,
        .max_emit_tokens = if (max_emit > 0) max_emit else null,
    };
    const res = verify_mod.verifyStochasticFullVocab(
        t,
        vocab_size,
        tp[0..total],
        dp_slice,
        .{ .request_id = request_id, .round_id = round_id },
        opts,
        heap_scratch,
    ) catch |err| return mapVerifyError(err);
    copyVerifyResultToC(&res, dst);
    return QD_OK;
}

// ── Planner Exports (`qd_planner_*`) ─────────────────────────────────────────

pub export fn qd_planner_create(cfg_opt: ?*const QdPlannerConfig) callconv(.c) ?*QdPlanner {
    const p = std.heap.c_allocator.create(planner_mod.SpecPlanner) catch return null;
    const cfg: planner_mod.SpecPlannerConfig = if (cfg_opt) |c| .{
        .ema_alpha = c.ema_alpha,
        .fallback_base_ms = c.fallback_base_ms,
        .fallback_step_ms = c.fallback_step_ms,
        .hysteresis = c.hysteresis,
        .knee = .{
            .max_batch_tokens_knee = c.max_batch_tokens_knee,
            .max_pooled_width = c.max_pooled_width,
            .max_solo_width = c.max_solo_width,
            .max_step_jump_ratio = c.max_step_jump_ratio,
        },
    } else .{};
    p.* = planner_mod.SpecPlanner.init(cfg);
    return @ptrCast(p);
}

pub export fn qd_planner_destroy(raw: ?*QdPlanner) callconv(.c) void {
    const p: *planner_mod.SpecPlanner = @ptrCast(@alignCast(raw orelse return));
    std.heap.c_allocator.destroy(p);
}

pub export fn qd_planner_reset(raw: ?*QdPlanner) callconv(.c) void {
    const p: *planner_mod.SpecPlanner = @ptrCast(@alignCast(raw orelse return));
    p.reset();
}

pub export fn qd_planner_record_round(
    raw: ?*QdPlanner,
    active_lanes: u16,
    width: u8,
    round_ms: f32,
    accepted_tokens_sum: u32,
    compiled_or_repacked: bool,
) callconv(.c) i32 {
    const p: *planner_mod.SpecPlanner = @ptrCast(@alignCast(raw orelse return QD_ERR_INVALID_ARG));
    p.recordRound(active_lanes, width, round_ms, accepted_tokens_sum, compiled_or_repacked);
    return QD_OK;
}

pub export fn qd_planner_record_draft_outcome(
    raw: ?*QdPlanner,
    slot_idx: u32,
    raw_probs: ?[*]const f32,
    prob_len: usize,
    accepted_drafts: usize,
    is_sampled: bool,
) callconv(.c) i32 {
    const p: *planner_mod.SpecPlanner = @ptrCast(@alignCast(raw orelse return QD_ERR_INVALID_ARG));
    const rp = raw_probs orelse return QD_ERR_INVALID_ARG;
    _ = p.recordDraftOutcome(@intCast(slot_idx), rp[0..prob_len], accepted_drafts, is_sampled);
    return QD_OK;
}

pub export fn qd_planner_choose_width(
    raw: ?*QdPlanner,
    active_lanes: u16,
    current_w: u8,
    min_w: u8,
    max_w: u8,
    is_sampled: bool,
    out_dec: ?*QdWidthDecision,
) callconv(.c) i32 {
    const p: *planner_mod.SpecPlanner = @ptrCast(@alignCast(raw orelse return QD_ERR_INVALID_ARG));
    const dst = out_dec orelse return QD_ERR_INVALID_ARG;
    const dec = p.chooseWidth(active_lanes, current_w, min_w, max_w, is_sampled);
    dst.* = .{
        .chosen_w = dec.chosen_w,
        .best_w = dec.best_w,
        .knee_clamped = if (dec.knee_clamped) 1 else 0,
        .used_cold_fallback = if (dec.used_cold_fallback) 1 else 0,
        .switched = if (dec.switched) 1 else 0,
        .best_score = dec.best_score,
        .current_score = dec.current_score,
        .expected_tokens = dec.expected_tokens,
        .predicted_ms = dec.predicted_ms,
    };
    return QD_OK;
}

pub export fn qd_planner_allocate_splash_tree(
    raw: ?*const QdPlanner,
    node_budget: u16,
    max_depth: u16,
    max_branch: u16,
    rank_decay: f32,
    min_marginal_ev: f32,
    depth_probs: ?[*]const f32,
    depth_probs_len: usize,
    is_sampled: bool,
    out_budget: ?*QdSplashBudgetResult,
) callconv(.c) i32 {
    const p: *const planner_mod.SpecPlanner = @ptrCast(@alignCast(raw orelse return QD_ERR_INVALID_ARG));
    const dst = out_budget orelse return QD_ERR_INVALID_ARG;

    const ov: ?[]const f32 = if (depth_probs != null and depth_probs_len > 0)
        depth_probs.?[0..depth_probs_len]
    else
        null;

    const topo = p.allocateSplashTree(.{
        .node_budget = node_budget,
        .max_depth = max_depth,
        .max_branch_per_node = max_branch,
        .rank_decay = rank_decay,
        .min_marginal_ev = min_marginal_ev,
    }, ov, is_sampled) catch return QD_ERR_INVALID_SHAPE;

    dst.* = .{
        .node_count = topo.node_count,
        .max_depth_used = topo.max_depth_used,
        .expected_tokens = topo.expected_tokens,
        .nodes_per_depth = topo.nodes_per_depth,
        .parents = topo.parents,
        .depths = topo.depths,
        .rank_in_parent = topo.rank_in_parent,
        .reach_prob = topo.reach_prob,
    };
    return QD_OK;
}

// ── N-gram Drafter Exports (`qd_ngram_*`) ────────────────────────────────────

pub export fn qd_ngram_create(min_order: u8, max_order: u8, table_pow2: u8) callconv(.c) ?*QdNgram {
    const ng = std.heap.c_allocator.create(drafters_mod.NgramDrafter) catch return null;
    ng.* = drafters_mod.NgramDrafter.init(std.heap.c_allocator, min_order, max_order, table_pow2) catch {
        std.heap.c_allocator.destroy(ng);
        return null;
    };
    return @ptrCast(ng);
}

pub export fn qd_ngram_destroy(raw: ?*QdNgram) callconv(.c) void {
    const ng: *drafters_mod.NgramDrafter = @ptrCast(@alignCast(raw orelse return));
    ng.deinit();
    std.heap.c_allocator.destroy(ng);
}

pub export fn qd_ngram_reset(raw: ?*QdNgram) callconv(.c) void {
    const ng: *drafters_mod.NgramDrafter = @ptrCast(@alignCast(raw orelse return));
    ng.reset();
}

pub export fn qd_ngram_ingest(raw: ?*QdNgram, tokens: ?[*]const i32, len: usize) callconv(.c) i32 {
    const ng: *drafters_mod.NgramDrafter = @ptrCast(@alignCast(raw orelse return QD_ERR_INVALID_ARG));
    if (len == 0) return QD_OK;
    const tp = tokens orelse return QD_ERR_INVALID_ARG;
    ng.ingestTokens(tp[0..len]) catch return QD_ERR_ALLOC;
    return QD_OK;
}

/// Returns number of draft tokens written (`>= 0`), or negative error code on invalid arguments.
pub export fn qd_ngram_lookup(
    raw: ?*const QdNgram,
    tail: ?[*]const i32,
    tail_len: usize,
    max_draft: usize,
    out_draft: ?[*]i32,
    out_matched_order: ?*u8,
) callconv(.c) i32 {
    const ng: *const drafters_mod.NgramDrafter = @ptrCast(@alignCast(raw orelse return QD_ERR_INVALID_ARG));
    const tp = tail orelse return QD_ERR_INVALID_ARG;
    const od = out_draft orelse return QD_ERR_INVALID_ARG;
    const m = ng.lookup(tp[0..tail_len], max_draft, od[0..max_draft]);
    if (out_matched_order) |mo| mo.* = m.matched_order;
    return @intCast(m.len);
}

// ── Batched Pool Coordinator Exports (`qd_batch_pool_*`) ─────────────────────

pub export fn qd_batch_pool_create(max_slots: u16) callconv(.c) ?*QdBatchPool {
    const pool = std.heap.c_allocator.create(drafters_mod.BatchDraftPool) catch return null;
    pool.* = drafters_mod.BatchDraftPool.init(max_slots) catch {
        std.heap.c_allocator.destroy(pool);
        return null;
    };
    return @ptrCast(pool);
}

pub export fn qd_batch_pool_destroy(raw: ?*QdBatchPool) callconv(.c) void {
    const pool: *drafters_mod.BatchDraftPool = @ptrCast(@alignCast(raw orelse return));
    std.heap.c_allocator.destroy(pool);
}

pub export fn qd_batch_pool_register_slot(raw: ?*QdBatchPool, cfg: ?*const QdSlotConfig) callconv(.c) i32 {
    const pool: *drafters_mod.BatchDraftPool = @ptrCast(@alignCast(raw orelse return QD_ERR_INVALID_ARG));
    const c = cfg orelse return QD_ERR_INVALID_ARG;
    const kind: drafters_mod.DrafterKind = switch (c.drafter_kind) {
        0 => .dflash2,
        1 => .mtp,
        2 => .ngram,
        else => return QD_ERR_INVALID_ARG,
    };
    pool.registerSlot(c.slot_id, c.initial_kv_pos, c.max_new_tokens, c.anchor_token, kind) catch |err| {
        return switch (err) {
            error.PoolFull => QD_ERR_FULL,
            else => QD_ERR_INVALID_ARG,
        };
    };
    return QD_OK;
}

pub export fn qd_batch_pool_remove_slot(raw: ?*QdBatchPool, slot_id: u32) callconv(.c) i32 {
    const pool: *drafters_mod.BatchDraftPool = @ptrCast(@alignCast(raw orelse return QD_ERR_INVALID_ARG));
    pool.removeSlot(slot_id);
    return QD_OK;
}

pub export fn qd_batch_pool_active_count(raw: ?*const QdBatchPool) callconv(.c) u16 {
    const pool: *const drafters_mod.BatchDraftPool = @ptrCast(@alignCast(raw orelse return 0));
    return pool.activeCount();
}

pub export fn qd_batch_pool_pack_trees(
    raw: ?*QdBatchPool,
    slot_ids: ?[*]const u32,
    trees: ?[*]const ?*const QdTree,
    num_slots: usize,
    pad_uniform: bool,
    out_tokens: ?[*]i32,
    out_positions: ?[*]i32,
    out_parents: ?[*]i32,
    out_slot_offsets: ?[*]u32,
    out_slot_widths: ?[*]u16,
    out_cap: usize,
    out_info: ?*QdPackedBatchInfo,
) callconv(.c) i32 {
    const pool: *drafters_mod.BatchDraftPool = @ptrCast(@alignCast(raw orelse return QD_ERR_INVALID_ARG));
    if (num_slots > drafters_mod.MAX_POOL_SLOTS) return QD_ERR_INVALID_SHAPE;
    const sids = slot_ids orelse return QD_ERR_INVALID_ARG;
    const tptrs = trees orelse return QD_ERR_INVALID_ARG;
    const ot = out_tokens orelse return QD_ERR_INVALID_ARG;
    const op = out_positions orelse return QD_ERR_INVALID_ARG;

    var tree_refs: [drafters_mod.MAX_POOL_SLOTS]*const tree_mod.TreeDraft = undefined;
    for (0..num_slots) |i| {
        const raw_t = tptrs[i] orelse return QD_ERR_INVALID_ARG;
        tree_refs[i] = @ptrCast(@alignCast(raw_t));
    }

    const parents_slice: ?[]i32 = if (out_parents) |par| par[0..out_cap] else null;
    const batch = pool.packTrees(
        sids[0..num_slots],
        tree_refs[0..num_slots],
        pad_uniform,
        ot[0..out_cap],
        op[0..out_cap],
        parents_slice,
    ) catch |err| {
        return switch (err) {
            error.SlotNotFound => QD_ERR_NOT_FOUND,
            error.BufferTooSmall, error.InvalidShape => QD_ERR_INVALID_SHAPE,
            else => QD_ERR_INVALID_ARG,
        };
    };

    if (out_slot_offsets) |so| @memcpy(so[0..batch.slot_count], batch.slot_offsets[0..batch.slot_count]);
    if (out_slot_widths) |sw| @memcpy(sw[0..batch.slot_count], batch.slot_widths[0..batch.slot_count]);
    if (out_info) |info| {
        info.* = .{
            .slot_count = @intCast(batch.slot_count),
            .total_tokens = @intCast(batch.total_tokens),
            .uniform_width = batch.uniform_width,
        };
    }
    return QD_OK;
}

pub export fn qd_batch_pool_commit_slot(
    raw: ?*QdBatchPool,
    slot_id: u32,
    c_verify_res: ?*const QdVerifyResult,
    out_kv_op: ?*QdSlotKvOp,
) callconv(.c) i32 {
    const pool: *drafters_mod.BatchDraftPool = @ptrCast(@alignCast(raw orelse return QD_ERR_INVALID_ARG));
    const cvr = c_verify_res orelse return QD_ERR_INVALID_ARG;
    const dst = out_kv_op orelse return QD_ERR_INVALID_ARG;

    if (cvr.accepted_nodes_len > tree_mod.MAX_TREE_NODES or cvr.emitted_len > tree_mod.MAX_TREE_NODES) {
        return QD_ERR_INVALID_SHAPE;
    }

    var vr: verify_mod.VerifyResult = .{
        .accepted_nodes_len = cvr.accepted_nodes_len,
        .emitted_len = cvr.emitted_len,
        .terminal_node = cvr.terminal_node,
        .bonus_token = cvr.bonus_token,
        .kv_compact_needed = cvr.kv_compact_needed != 0,
        .stopped_on_eos = cvr.stopped_on_eos != 0,
    };
    @memcpy(vr.accepted_nodes[0..cvr.accepted_nodes_len], cvr.accepted_nodes[0..cvr.accepted_nodes_len]);
    @memcpy(vr.emitted_tokens[0..cvr.emitted_len], cvr.emitted_tokens[0..cvr.emitted_len]);

    const kv_op = pool.commitSingleSlot(slot_id, &vr) catch |err| {
        return switch (err) {
            error.SlotNotFound => QD_ERR_NOT_FOUND,
            else => QD_ERR_INVALID_ARG,
        };
    };

    dst.* = .{
        .slot_id = kv_op.slot_id,
        .kv_anchor_pos = kv_op.kv_anchor_pos,
        .kv_new_pos = kv_op.kv_new_pos,
        .kv_rewind_from = kv_op.kv_rewind_from,
        .kv_rewind_to = kv_op.kv_rewind_to,
        .accepted_drafts = kv_op.accepted_drafts,
        .emitted_len = kv_op.emitted_len,
        .compact_len = kv_op.compact_len,
        .kv_compact_needed = if (kv_op.kv_compact_needed) 1 else 0,
        .finished = if (kv_op.finished) 1 else 0,
        .compact_src_rows = kv_op.compact_src_rows,
    };
    return QD_OK;
}
