//! Speculative Drafter Backends & Batched Pooled Drafter Coordinator (`B = 1..64`).
//!
//! Provides:
//! - Unified `Drafter` interface (`Drafter`, `DrafterVTable`, `DrafterKind`).
//! - `DFlash2Controller`: block-diffusion drafter controller (block width, mask-token block
//!   construction, best-first lattice tree + preorder flattening, conditioning hidden-state
//!   sliding-window management, KV commit/rollback/compaction offset planning).
//! - `MtpController`: Multi-Token Prediction sequential & top-k tree drafter controller with
//!   cumulative log-probability pruning.
//! - `NgramDrafter`: zero-model prompt-lookup / suffix drafter backed by a rolling hash table
//!   with O(1) lookup, exact token verification, and deterministic latest-match tie-breaking.
//! - `BatchDraftPool`: `B = 1..64` pooled drafter coordinator packing active slots' draft
//!   trees/blocks into one contiguous verification batch (ragged or uniform-padded) and
//!   unpacking per-slot accepted counts and KV-cache commit/rewind/compaction maps.

const std = @import("std");
const tree_mod = @import("tree.zig");
const verify_mod = @import("verify.zig");

pub const MAX_TREE_NODES = tree_mod.MAX_TREE_NODES;
pub const MAX_POOL_SLOTS: usize = verify_mod.MAX_BATCH_SLOTS; // 64

pub const DrafterError = error{
    InvalidConfig,
    InvalidSlot,
    SlotNotFound,
    PoolFull,
    BufferTooSmall,
    InvalidShape,
    OutOfMemory,
};

pub const DrafterKind = enum(u8) {
    dflash2 = 0,
    mtp = 1,
    ngram = 2,
};

pub const DraftRequest = struct {
    slot_id: u32 = 0,
    anchor_token: i32 = 0,
    seq_pos: i32 = 0,
    max_nodes: u16 = 8,
    max_depth: u16 = 7,
    context_tokens: []const i32 = &.{},
};

pub const CommitFeedback = struct {
    slot_id: u32 = 0,
    accepted_drafts: u16 = 0,
    emitted_len: u16 = 0,
    bonus_token: i32 = 0,
    accepted_nodes: []const u16 = &.{},
    emitted_tokens: []const i32 = &.{},
    stopped: bool = false,
};

pub const DrafterVTable = struct {
    kind: *const fn (ptr: *anyopaque) DrafterKind,
    draft: *const fn (ptr: *anyopaque, req: DraftRequest, out_tree: *tree_mod.TreeDraft) anyerror!void,
    onCommit: *const fn (ptr: *anyopaque, fb: CommitFeedback) anyerror!void,
    resetSlot: *const fn (ptr: *anyopaque, slot_id: u32) void,
};

/// Polymorphic fat-pointer interface implemented by all drafter controllers.
pub const Drafter = struct {
    ptr: *anyopaque,
    vtable: *const DrafterVTable,

    pub fn kind(self: Drafter) DrafterKind {
        return self.vtable.kind(self.ptr);
    }

    pub fn draft(self: Drafter, req: DraftRequest, out_tree: *tree_mod.TreeDraft) anyerror!void {
        return self.vtable.draft(self.ptr, req, out_tree);
    }

    pub fn onCommit(self: Drafter, fb: CommitFeedback) anyerror!void {
        return self.vtable.onCommit(self.ptr, fb);
    }

    pub fn resetSlot(self: Drafter, slot_id: u32) void {
        self.vtable.resetSlot(self.ptr, slot_id);
    }
};

// ── 1. DFlash2 Block-Diffusion Drafter Controller ────────────────────────────

pub const DFlash2Config = struct {
    /// Physical block width including anchor (e.g. `4..16`).
    block_size: u16 = 8,
    /// Mask token ID filling slots `1 .. active_width - 1` in the diffusion block.
    mask_token_id: i32 = 0,
    /// Assistant conditioning context sliding window cap (in tokens).
    sliding_window: u32 = 4096,
    /// Block-causal attention inside the drafted block (`true` for Qwen4-DFlash2).
    is_causal: bool = true,
    /// True for DSpark-style exports where anchor row emits draft 0; false for SpecForge DFlash2.
    anchor_row_drafts: bool = false,
    /// Selector top-k per lattice position (`1` = linear chain, `>1` = best-first draft tree).
    selector_top_k: u16 = 1,
    /// Maximum nodes in a best-first draft tree (`<= MAX_TREE_NODES`).
    max_tree_nodes: u16 = 16,
    /// Weight on pairwise transition edges in best-first lattice scoring.
    edge_weight: f32 = 1.0,
    /// Softmax temperature for best-first lattice scoring.
    temperature: f32 = 1.0,
};

pub const DFlash2SlotState = struct {
    occupied: bool = false,
    slot_id: u32 = 0,
    kv_pos: u32 = 0,
    cond_window_start: u32 = 0,
    cond_window_len: u32 = 0,
    evicted_cond_tokens: u64 = 0,
    pending_block_len: u16 = 0,
    last_anchor_token: i32 = 0,
    total_accepted_drafts: u64 = 0,
    total_rounds: u64 = 0,
};

pub const DFlash2CommitPlan = struct {
    slot_id: u32 = 0,
    kv_anchor_pos: u32 = 0,
    kv_new_len: u32 = 0,
    kv_rollback_tokens: u32 = 0,
    kv_compact_needed: bool = false,
    /// Rows from the verify forward whose trunk hidden states append to DFlash2's assistant context.
    cond_append_rows: [MAX_TREE_NODES]u16 = @splat(0),
    cond_append_len: u16 = 0,
    /// Conditioning context sliding window start/len after append + eviction.
    cond_window_start: u32 = 0,
    cond_window_len: u32 = 0,
    cond_evicted_this_round: u32 = 0,
};

pub const DFlash2Controller = struct {
    cfg: DFlash2Config,
    slots: [MAX_POOL_SLOTS]DFlash2SlotState = @splat(.{}),

    pub fn init(cfg: DFlash2Config) DrafterError!DFlash2Controller {
        if (cfg.block_size < 2 or cfg.block_size > MAX_TREE_NODES) return DrafterError.InvalidConfig;
        if (cfg.max_tree_nodes == 0 or cfg.max_tree_nodes > MAX_TREE_NODES) return DrafterError.InvalidConfig;
        if (cfg.sliding_window == 0) return DrafterError.InvalidConfig;
        return .{ .cfg = cfg };
    }

    pub fn registerSlot(self: *DFlash2Controller, slot_id: u32, initial_kv_pos: u32) DrafterError!void {
        if (self.findSlotMut(slot_id)) |s| {
            s.* = .{
                .occupied = true,
                .slot_id = slot_id,
                .kv_pos = initial_kv_pos,
                .cond_window_start = if (initial_kv_pos > self.cfg.sliding_window) initial_kv_pos - self.cfg.sliding_window else 0,
                .cond_window_len = @min(initial_kv_pos, self.cfg.sliding_window),
            };
            return;
        }
        for (&self.slots) |*s| {
            if (!s.occupied) {
                s.* = .{
                    .occupied = true,
                    .slot_id = slot_id,
                    .kv_pos = initial_kv_pos,
                    .cond_window_start = if (initial_kv_pos > self.cfg.sliding_window) initial_kv_pos - self.cfg.sliding_window else 0,
                    .cond_window_len = @min(initial_kv_pos, self.cfg.sliding_window),
                };
                return;
            }
        }
        return DrafterError.PoolFull;
    }

    pub fn removeSlot(self: *DFlash2Controller, slot_id: u32) void {
        if (self.findSlotMut(slot_id)) |s| {
            s.* = .{};
        }
    }

    pub fn slotState(self: *const DFlash2Controller, slot_id: u32) ?*const DFlash2SlotState {
        for (&self.slots) |*s| {
            if (s.occupied and s.slot_id == slot_id) return s;
        }
        return null;
    }

    fn findSlotMut(self: *DFlash2Controller, slot_id: u32) ?*DFlash2SlotState {
        for (&self.slots) |*s| {
            if (s.occupied and s.slot_id == slot_id) return s;
        }
        return null;
    }

    /// Construct the DFlash2 diffusion input block `[anchor_token, mask, mask, ...]`
    /// and corresponding logical RoPE positions `[kv_pos, kv_pos + 1, ...]`.
    /// Returns the realized block width `w in [1, cfg.block_size]`.
    pub fn buildMaskBlock(
        self: *DFlash2Controller,
        slot_id: u32,
        anchor_token: i32,
        requested_width: u16,
        out_block_tokens: []i32,
        out_positions: []i32,
    ) DrafterError!u16 {
        const s = self.findSlotMut(slot_id) orelse return DrafterError.SlotNotFound;
        const w: u16 = std.math.clamp(requested_width, 1, self.cfg.block_size);
        if (out_block_tokens.len < w or out_positions.len < w) return DrafterError.BufferTooSmall;

        out_block_tokens[0] = anchor_token;
        out_positions[0] = @intCast(s.kv_pos);
        var i: usize = 1;
        while (i < w) : (i += 1) {
            out_block_tokens[i] = self.cfg.mask_token_id;
            out_positions[i] = @intCast(s.kv_pos + @as(u32, @intCast(i)));
        }

        s.pending_block_len = w;
        s.last_anchor_token = anchor_token;
        return w;
    }

    /// Build a `TreeDraft` from DFlash2 block-diffusion candidate logits/probabilities.
    ///
    /// - `draft_steps`: number of drafted positions (`m = active_width - 1`, or `active_width` if `anchor_row_drafts`).
    /// - `top_k`: candidates per position (`cand_tokens` & `cand_probs` have layout `[draft_steps, top_k]`).
    /// - `edge_scores`: optional pairwise transition scores `[(draft_steps - 1) * top_k * top_k]`
    ///   (indexed `[(d - 1) * k * k + prev_rank * k + cur_rank]`).
    /// - Builds a linear chain when `top_k == 1` or `max_nodes <= draft_steps + 1`, otherwise runs
    ///   deterministic best-first lattice expansion followed by preorder flattening.
    pub fn buildDraftTreeFromCandidates(
        self: *const DFlash2Controller,
        anchor_token: i32,
        draft_steps: usize,
        top_k: usize,
        cand_tokens: []const i32,
        cand_probs: []const f32,
        edge_scores: ?[]const f32,
        max_nodes: u16,
        out_tree: *tree_mod.TreeDraft,
    ) !void {
        const budget = @min(max_nodes, self.cfg.max_tree_nodes);
        if (budget == 0) return DrafterError.InvalidConfig;
        if (draft_steps == 0 or top_k == 0 or budget == 1) {
            out_tree.reset(anchor_token);
            return;
        }
        const need = draft_steps * top_k;
        if (cand_tokens.len < need or cand_probs.len < need) return DrafterError.InvalidShape;
        if (edge_scores) |es| {
            if (draft_steps > 1 and es.len < (draft_steps - 1) * top_k * top_k) return DrafterError.InvalidShape;
        }

        // Fast linear chain path (top_k == 1).
        if (top_k == 1) {
            out_tree.reset(anchor_token);
            var cur: u16 = 0;
            const steps = @min(draft_steps, @as(usize, budget - 1));
            for (0..steps) |d| {
                cur = try out_tree.addChild(cur, cand_tokens[d], cand_probs[d]);
            }
            return;
        }

        // Best-first lattice tree expansion (ported from `dflash.zig` `bestFirstTree`).
        const QueueItem = struct {
            score: f32,
            parent: u16,
            depth: u16, // 0..draft_steps-1
            cand_rank: u16,
            prob: f32,
        };

        var raw_tree = tree_mod.TreeDraft.initRoot(anchor_token);
        var queue: [MAX_TREE_NODES * 4]QueueItem = undefined;
        var q_len: usize = 0;

        const temp = @max(self.cfg.temperature, 1e-6);
        const edge_w = self.cfg.edge_weight;

        // Push root's depth-0 candidates.
        for (0..top_k) |j| {
            if (q_len >= queue.len) break;
            const p_j = if (std.math.isFinite(cand_probs[j])) std.math.clamp(cand_probs[j], 1e-12, 1.0) else 1e-12;
            const sc: f32 = @log(p_j) / temp;
            queue[q_len] = .{
                .score = sc,
                .parent = 0,
                .depth = 0,
                .cand_rank = @intCast(j),
                .prob = p_j,
            };
            q_len += 1;
        }

        while (raw_tree.len < budget and q_len > 0) {
            var best_i: usize = 0;
            for (1..q_len) |i| {
                const a = queue[i];
                const b = queue[best_i];
                const better = (a.score > b.score) or
                    (a.score == b.score and a.depth < b.depth) or
                    (a.score == b.score and a.depth == b.depth and a.parent < b.parent) or
                    (a.score == b.score and a.depth == b.depth and a.parent == b.parent and a.cand_rank < b.cand_rank);
                if (better) best_i = i;
            }
            const item = queue[best_i];
            q_len -= 1;
            queue[best_i] = queue[q_len];

            const tok = cand_tokens[@as(usize, item.depth) * top_k + item.cand_rank];
            const new_idx = try raw_tree.addChildWithScore(item.parent, tok, item.prob, item.score);

            if (@as(usize, item.depth) + 1 < draft_steps) {
                const next_d: usize = @as(usize, item.depth) + 1;
                for (0..top_k) |j| {
                    if (q_len >= queue.len) break;
                    const p_j = if (std.math.isFinite(cand_probs[next_d * top_k + j]))
                        std.math.clamp(cand_probs[next_d * top_k + j], 1e-12, 1.0)
                    else
                        1e-12;
                    var step_sc: f32 = @log(p_j) / temp;
                    if (edge_scores) |es| {
                        const e_val = es[(next_d - 1) * top_k * top_k + @as(usize, item.cand_rank) * top_k + j];
                        if (std.math.isFinite(e_val)) step_sc += (edge_w * e_val) / temp;
                    }
                    queue[q_len] = .{
                        .score = item.score + step_sc,
                        .parent = new_idx,
                        .depth = @intCast(next_d),
                        .cand_rank = @intCast(j),
                        .prob = p_j,
                    };
                    q_len += 1;
                }
            }
        }

        // Preorder flatten so highest-score path sits on consecutive rows `0, 1, 2, ...`.
        out_tree.* = try raw_tree.preorderFlatten(null);
    }

    /// Compute KV commit/rollback offsets & conditioning hidden-state window eviction after verify.
    pub fn applyVerifyCommit(
        self: *DFlash2Controller,
        slot_id: u32,
        vr: *const verify_mod.VerifyResult,
    ) DrafterError!DFlash2CommitPlan {
        const s = self.findSlotMut(slot_id) orelse return DrafterError.SlotNotFound;
        const n_commit: u32 = @intCast(vr.kvCommitLen());
        const pending: u32 = @max(@as(u32, s.pending_block_len), n_commit);

        var plan: DFlash2CommitPlan = .{
            .slot_id = slot_id,
            .kv_anchor_pos = s.kv_pos,
            .kv_new_len = s.kv_pos + n_commit,
            .kv_rollback_tokens = pending -| n_commit,
            .kv_compact_needed = vr.kv_compact_needed,
            .cond_append_len = @intCast(vr.accepted_nodes_len),
        };
        for (0..vr.accepted_nodes_len) |i| {
            plan.cond_append_rows[i] = vr.accepted_nodes[i];
        }

        // Advance slot KV position and update conditioning sliding window.
        s.kv_pos = plan.kv_new_len;
        const next_cond_len = s.cond_window_len + n_commit;
        if (next_cond_len > self.cfg.sliding_window) {
            const evict = next_cond_len - self.cfg.sliding_window;
            s.cond_window_start += evict;
            s.cond_window_len = self.cfg.sliding_window;
            s.evicted_cond_tokens += evict;
            plan.cond_evicted_this_round = evict;
        } else {
            s.cond_window_len = next_cond_len;
        }
        plan.cond_window_start = s.cond_window_start;
        plan.cond_window_len = s.cond_window_len;

        s.pending_block_len = 0;
        s.last_anchor_token = vr.bonus_token;
        s.total_accepted_drafts += vr.draftAcceptedCount();
        s.total_rounds += 1;
        return plan;
    }

    const vtable = DrafterVTable{
        .kind = vtableKind,
        .draft = vtableDraft,
        .onCommit = vtableOnCommit,
        .resetSlot = vtableResetSlot,
    };

    pub fn drafter(self: *DFlash2Controller) Drafter {
        return .{
            .ptr = @ptrCast(self),
            .vtable = &vtable,
        };
    }

    fn vtableKind(_: *anyopaque) DrafterKind {
        return .dflash2;
    }

    fn vtableDraft(ptr: *anyopaque, req: DraftRequest, out_tree: *tree_mod.TreeDraft) anyerror!void {
        const self: *DFlash2Controller = @ptrCast(@alignCast(ptr));
        const s = self.findSlotMut(req.slot_id) orelse blk: {
            try self.registerSlot(req.slot_id, if (req.seq_pos > 0) @intCast(req.seq_pos) else 0);
            break :blk self.findSlotMut(req.slot_id).?;
        };
        const w: u16 = std.math.clamp(req.max_nodes, 1, self.cfg.block_size);
        out_tree.reset(req.anchor_token);
        var cur: u16 = 0;
        var i: u16 = 1;
        while (i < w) : (i += 1) {
            cur = try out_tree.addChild(cur, self.cfg.mask_token_id, 1.0);
        }
        s.pending_block_len = w;
        s.last_anchor_token = req.anchor_token;
    }

    fn vtableOnCommit(ptr: *anyopaque, fb: CommitFeedback) anyerror!void {
        const self: *DFlash2Controller = @ptrCast(@alignCast(ptr));
        var vr: verify_mod.VerifyResult = .{};
        vr.accepted_nodes_len = @min(fb.accepted_nodes.len, MAX_TREE_NODES);
        for (0..vr.accepted_nodes_len) |i| vr.accepted_nodes[i] = fb.accepted_nodes[i];
        vr.bonus_token = fb.bonus_token;
        vr.emitted_len = fb.emitted_len;
        _ = try self.applyVerifyCommit(fb.slot_id, &vr);
    }

    fn vtableResetSlot(ptr: *anyopaque, slot_id: u32) void {
        const self: *DFlash2Controller = @ptrCast(@alignCast(ptr));
        self.removeSlot(slot_id);
    }
};

// ── 2. MTP Sequential / Tree Drafter Controller ──────────────────────────────

pub const MtpConfig = struct {
    num_heads: u16 = 4,
    top_k: u16 = 2,
    max_nodes: u16 = 32,
    /// Minimum conditional token probability to expand a child branch.
    min_branch_prob: f32 = 0.05,
    /// Cumulative path log-probability floor (`sum ln p_head < threshold` prunes the branch).
    log_prob_threshold: f32 = -4.5,
    /// Preorder-flatten resulting trees so likeliest path sits on consecutive KV rows.
    preorder_flatten: bool = true,
};

pub const MtpStepCandidates = struct {
    tokens: []const i32,
    probs: []const f32,
};

pub const MtpSlotState = struct {
    occupied: bool = false,
    slot_id: u32 = 0,
    kv_pos: u32 = 0,
    pending_nodes: u16 = 0,
    total_accepted_drafts: u64 = 0,
    total_rounds: u64 = 0,
};

pub const MtpController = struct {
    cfg: MtpConfig,
    slots: [MAX_POOL_SLOTS]MtpSlotState = @splat(.{}),

    pub fn init(cfg: MtpConfig) DrafterError!MtpController {
        if (cfg.num_heads == 0 or cfg.max_nodes == 0 or cfg.max_nodes > MAX_TREE_NODES) {
            return DrafterError.InvalidConfig;
        }
        return .{ .cfg = cfg };
    }

    /// Build a sequential MTP chain with cumulative log-prob pruning.
    pub fn expandSequential(
        self: *const MtpController,
        anchor_token: i32,
        draft_tokens: []const i32,
        draft_probs: []const f32,
        out_tree: *tree_mod.TreeDraft,
    ) !void {
        if (draft_tokens.len != draft_probs.len) return DrafterError.InvalidShape;
        out_tree.reset(anchor_token);

        const max_steps = @min(@min(draft_tokens.len, self.cfg.num_heads), @as(usize, self.cfg.max_nodes - 1));
        var cur: u16 = 0;
        var cum_lp: f32 = 0.0;
        for (0..max_steps) |i| {
            const p_raw = draft_probs[i];
            if (!std.math.isFinite(p_raw) or p_raw < self.cfg.min_branch_prob) break;
            const p = std.math.clamp(p_raw, 1e-12, 1.0);
            const next_lp = cum_lp + @log(p);
            if (next_lp < self.cfg.log_prob_threshold) break;
            cur = try out_tree.addChildWithScore(cur, draft_tokens[i], p, next_lp);
            cum_lp = next_lp;
        }
    }

    /// Build a multi-branch MTP speculative tree via best-first top-k expansion with
    /// `min_branch_prob` and cumulative `log_prob_threshold` pruning.
    ///
    /// `step_candidates[d]` holds up to `top_k` candidate `(token, prob)` pairs for depth `d + 1`.
    pub fn expandTree(
        self: *const MtpController,
        anchor_token: i32,
        step_candidates: []const MtpStepCandidates,
        out_tree: *tree_mod.TreeDraft,
    ) !void {
        var raw_tree = tree_mod.TreeDraft.initRoot(anchor_token);
        const max_depth = @min(step_candidates.len, self.cfg.num_heads);
        if (max_depth == 0 or self.cfg.max_nodes <= 1) {
            out_tree.* = raw_tree;
            return;
        }

        const FrontierItem = struct {
            cum_lp: f32,
            prob: f32,
            token_id: i32,
            parent: u16,
            depth: u16, // 0-based index into step_candidates
            rank: u16,
        };

        var frontier: [MAX_TREE_NODES * 4]FrontierItem = undefined;
        var f_len: usize = 0;

        const pushStep = struct {
            fn run(
                cfg: MtpConfig,
                f_buf: *[MAX_TREE_NODES * 4]FrontierItem,
                len_ptr: *usize,
                parent_idx: u16,
                parent_lp: f32,
                depth_idx: usize,
                cand: MtpStepCandidates,
            ) DrafterError!void {
                if (cand.tokens.len != cand.probs.len) return DrafterError.InvalidShape;
                const k = @min(cand.tokens.len, cfg.top_k);
                for (0..k) |r| {
                    if (len_ptr.* >= f_buf.len) break;
                    const p_raw = cand.probs[r];
                    if (!std.math.isFinite(p_raw) or p_raw < cfg.min_branch_prob) continue;
                    const p = std.math.clamp(p_raw, 1e-12, 1.0);
                    const next_lp = parent_lp + @log(p);
                    if (next_lp < cfg.log_prob_threshold) continue;
                    f_buf[len_ptr.*] = .{
                        .cum_lp = next_lp,
                        .prob = p,
                        .token_id = cand.tokens[r],
                        .parent = parent_idx,
                        .depth = @intCast(depth_idx),
                        .rank = @intCast(r),
                    };
                    len_ptr.* += 1;
                }
            }
        }.run;

        try pushStep(self.cfg, &frontier, &f_len, 0, 0.0, 0, step_candidates[0]);

        while (raw_tree.len < self.cfg.max_nodes and f_len > 0) {
            var best_i: usize = 0;
            for (1..f_len) |i| {
                const a = frontier[i];
                const b = frontier[best_i];
                const better = (a.cum_lp > b.cum_lp) or
                    (a.cum_lp == b.cum_lp and a.depth < b.depth) or
                    (a.cum_lp == b.cum_lp and a.depth == b.depth and a.parent < b.parent) or
                    (a.cum_lp == b.cum_lp and a.depth == b.depth and a.parent == b.parent and a.rank < b.rank);
                if (better) best_i = i;
            }
            const item = frontier[best_i];
            f_len -= 1;
            frontier[best_i] = frontier[f_len];

            const new_idx = try raw_tree.addChildWithScore(item.parent, item.token_id, item.prob, item.cum_lp);
            const next_depth = @as(usize, item.depth) + 1;
            if (next_depth < max_depth) {
                try pushStep(self.cfg, &frontier, &f_len, new_idx, item.cum_lp, next_depth, step_candidates[next_depth]);
            }
        }

        if (self.cfg.preorder_flatten and raw_tree.len > 1) {
            out_tree.* = try raw_tree.preorderFlatten(null);
        } else {
            out_tree.* = raw_tree;
        }
    }

    const vtable = DrafterVTable{
        .kind = vtableKind,
        .draft = vtableDraft,
        .onCommit = vtableOnCommit,
        .resetSlot = vtableResetSlot,
    };

    pub fn drafter(self: *MtpController) Drafter {
        return .{
            .ptr = @ptrCast(self),
            .vtable = &vtable,
        };
    }

    fn vtableKind(_: *anyopaque) DrafterKind {
        return .mtp;
    }

    fn vtableDraft(_: *anyopaque, req: DraftRequest, out_tree: *tree_mod.TreeDraft) anyerror!void {
        // Without explicit head logits, MTP emits anchor-only root (callers with logits use `expandSequential`/`expandTree`).
        out_tree.reset(req.anchor_token);
    }

    fn vtableOnCommit(ptr: *anyopaque, fb: CommitFeedback) anyerror!void {
        const self: *MtpController = @ptrCast(@alignCast(ptr));
        for (&self.slots) |*s| {
            if (s.occupied and s.slot_id == fb.slot_id) {
                s.kv_pos += @intCast(fb.accepted_nodes.len);
                s.total_accepted_drafts += fb.accepted_drafts;
                s.total_rounds += 1;
                return;
            }
        }
    }

    fn vtableResetSlot(ptr: *anyopaque, slot_id: u32) void {
        const self: *MtpController = @ptrCast(@alignCast(ptr));
        for (&self.slots) |*s| {
            if (s.occupied and s.slot_id == slot_id) {
                s.* = .{};
                return;
            }
        }
    }
};

// ── 3. N-gram / Suffix Prompt-Lookup Drafter (Rolling Hash Table, O(1)) ──────

pub const NgramMatch = struct {
    /// Number of continuation draft tokens copied into caller buffer.
    len: usize = 0,
    /// Suffix n-gram order (`min_order .. max_order`) that matched.
    matched_order: u8 = 0,
    /// History start index of the matched n-gram (latest matching occurrence wins).
    match_pos: usize = 0,
};

const NgramBucket = struct {
    occupied: bool = false,
    order: u8 = 0,
    hash: u64 = 0,
    /// Most recent history start index where this exact n-gram appeared.
    start_pos: u32 = 0,
    /// Second-most recent history start index (so if the latest match IS the trailing self-query,
    /// we still resolve the prior occurrence in O(1) without scanning!).
    prev_pos: u32 = 0,
    has_prev: bool = false,
};

/// Zero-model Prompt-Lookup / Suffix N-gram Drafter with O(1) rolling-hash lookup
/// and deterministic latest-match tie-breaking.
pub const NgramDrafter = struct {
    const MAX_PROBE: usize = 16;

    allocator: std.mem.Allocator,
    min_order: u8,
    max_order: u8,
    table_mask: usize,
    buckets: []NgramBucket,
    history: std.ArrayListUnmanaged(i32) = .empty,

    pub fn init(
        allocator: std.mem.Allocator,
        min_order: u8,
        max_order: u8,
        table_pow2: u8,
    ) DrafterError!NgramDrafter {
        if (min_order == 0 or max_order < min_order or max_order > 16) return DrafterError.InvalidConfig;
        if (table_pow2 < 6 or table_pow2 > 20) return DrafterError.InvalidConfig;
        const table_size: usize = @as(usize, 1) << @intCast(table_pow2);
        const buckets = allocator.alloc(NgramBucket, table_size) catch return DrafterError.OutOfMemory;
        @memset(buckets, .{});
        return .{
            .allocator = allocator,
            .min_order = min_order,
            .max_order = max_order,
            .table_mask = table_size - 1,
            .buckets = buckets,
        };
    }

    pub fn deinit(self: *NgramDrafter) void {
        self.allocator.free(self.buckets);
        self.history.deinit(self.allocator);
    }

    pub fn reset(self: *NgramDrafter) void {
        @memset(self.buckets, .{});
        self.history.clearRetainingCapacity();
    }

    pub fn historyLen(self: *const NgramDrafter) usize {
        return self.history.items.len;
    }

    /// Deterministic FNV-1a + Murmur3 finalizer over an n-gram slice + order tag.
    pub fn hashSlice(tokens: []const i32, order: u8) u64 {
        var h: u64 = 14695981039346656037 ^ (@as(u64, order) *% 0x9E3779B97F4A7C15);
        for (tokens) |tok| {
            const u: u64 = @as(u32, @bitCast(tok));
            h ^= u;
            h *%= 1099511628211;
        }
        h ^= h >> 33;
        h *%= 0xFF51AFD7ED558CCD;
        h ^= h >> 33;
        h *%= 0xC4CEB9FE1A85EC53;
        return h ^ (h >> 33);
    }

    fn insertNgramAt(self: *NgramDrafter, start_pos: usize, order: u8) void {
        const ord: usize = order;
        const key = self.history.items[start_pos .. start_pos + ord];
        const h = hashSlice(key, order);
        const base = @as(usize, @truncate(h)) & self.table_mask;

        var empty_slot: ?usize = null;
        var oldest_slot: usize = base;
        var oldest_pos: u32 = std.math.maxInt(u32);

        var probe: usize = 0;
        while (probe < MAX_PROBE) : (probe += 1) {
            const idx = (base + probe) & self.table_mask;
            const b = &self.buckets[idx];
            if (!b.occupied) {
                if (empty_slot == null) empty_slot = idx;
                break;
            }
            if (b.order == order and b.hash == h) {
                const existing = self.history.items[b.start_pos .. b.start_pos + ord];
                if (std.mem.eql(i32, existing, key)) {
                    // Latest occurrence wins deterministically; preserve previous site for self-query fallback.
                    if (b.start_pos != @as(u32, @intCast(start_pos))) {
                        b.prev_pos = b.start_pos;
                        b.has_prev = true;
                        b.start_pos = @intCast(start_pos);
                    }
                    return;
                }
            }
            if (b.start_pos < oldest_pos) {
                oldest_pos = b.start_pos;
                oldest_slot = idx;
            }
        }

        const dst = empty_slot orelse oldest_slot;
        self.buckets[dst] = .{
            .occupied = true,
            .order = order,
            .hash = h,
            .start_pos = @intCast(start_pos),
            .prev_pos = 0,
            .has_prev = false,
        };
    }

    /// Incrementally append `tokens` to history and index all newly completed n-grams in O(len * orders).
    pub fn ingestTokens(self: *NgramDrafter, tokens: []const i32) DrafterError!void {
        if (tokens.len == 0) return;
        const old_len = self.history.items.len;
        self.history.appendSlice(self.allocator, tokens) catch return DrafterError.OutOfMemory;
        const new_len = self.history.items.len;

        var order: u8 = self.min_order;
        while (order <= self.max_order) : (order += 1) {
            const ord: usize = order;
            if (new_len < ord) continue;
            const first_end = @max(old_len + 1, ord);
            var end_pos: usize = first_end;
            while (end_pos <= new_len) : (end_pos += 1) {
                self.insertNgramAt(end_pos - ord, order);
            }
        }
    }

    /// O(1) suffix lookup from `max_order` down to `min_order` (longest suffix wins, latest match breaks ties).
    /// Excludes self-matching at the very end of history (`start_pos + order == history.len`),
    /// automatically falling back to `prev_pos` when the trailing tokens were already ingested.
    pub fn lookup(
        self: *const NgramDrafter,
        tail: []const i32,
        max_draft: usize,
        out_draft: []i32,
    ) NgramMatch {
        if (max_draft == 0 or out_draft.len == 0 or tail.len < self.min_order) return .{};
        const hist = self.history.items;
        if (hist.len <= self.min_order) return .{};

        const cap_draft = @min(max_draft, out_draft.len);
        const start_order: u8 = @intCast(@min(@as(usize, self.max_order), tail.len));

        var order: u8 = start_order;
        while (order >= self.min_order) : (order -= 1) {
            const ord: usize = order;
            const key = tail[tail.len - ord ..];
            const h = hashSlice(key, order);
            const base = @as(usize, @truncate(h)) & self.table_mask;

            var probe: usize = 0;
            while (probe < MAX_PROBE) : (probe += 1) {
                const idx = (base + probe) & self.table_mask;
                const b = self.buckets[idx];
                if (!b.occupied) break;
                if (b.order != order or b.hash != h) continue;

                // Candidate site: prefer `start_pos` if continuation exists, else `prev_pos`.
                const site_opt: ?usize = blk: {
                    const sp: usize = b.start_pos;
                    if (sp + ord < hist.len and std.mem.eql(i32, hist[sp .. sp + ord], key)) {
                        break :blk sp;
                    }
                    if (b.has_prev) {
                        const pp: usize = b.prev_pos;
                        if (pp + ord < hist.len and std.mem.eql(i32, hist[pp .. pp + ord], key)) {
                            break :blk pp;
                        }
                    }
                    break :blk null;
                };

                if (site_opt) |site| {
                    const draft_start = site + ord;
                    const avail = hist.len - draft_start;
                    const take = @min(cap_draft, avail);
                    if (take > 0) {
                        @memcpy(out_draft[0..take], hist[draft_start .. draft_start + take]);
                        return .{
                            .len = take,
                            .matched_order = order,
                            .match_pos = site,
                        };
                    }
                }
            }

            if (order == self.min_order) break;
        }
        return .{};
    }

    /// Build a linear `TreeDraft` rooted at `anchor_token` from an O(1) suffix lookup.
    pub fn draftTree(
        self: *const NgramDrafter,
        anchor_token: i32,
        tail: []const i32,
        max_draft: usize,
        out_tree: *tree_mod.TreeDraft,
    ) !NgramMatch {
        var buf: [MAX_TREE_NODES]i32 = undefined;
        const limit = @min(max_draft, MAX_TREE_NODES - 1);
        const m = self.lookup(tail, limit, buf[0..limit]);
        out_tree.* = try tree_mod.TreeDraft.fromLinearDraft(anchor_token, buf[0..m.len]);
        return m;
    }

    const vtable = DrafterVTable{
        .kind = vtableKind,
        .draft = vtableDraft,
        .onCommit = vtableOnCommit,
        .resetSlot = vtableResetSlot,
    };

    pub fn drafter(self: *NgramDrafter) Drafter {
        return .{
            .ptr = @ptrCast(self),
            .vtable = &vtable,
        };
    }

    fn vtableKind(_: *anyopaque) DrafterKind {
        return .ngram;
    }

    fn vtableDraft(ptr: *anyopaque, req: DraftRequest, out_tree: *tree_mod.TreeDraft) anyerror!void {
        const self: *NgramDrafter = @ptrCast(@alignCast(ptr));
        const tail = if (req.context_tokens.len > 0) req.context_tokens else self.history.items;
        const max_draft: usize = if (req.max_nodes > 1) @as(usize, req.max_nodes - 1) else 0;
        _ = try self.draftTree(req.anchor_token, tail, max_draft, out_tree);
    }

    fn vtableOnCommit(ptr: *anyopaque, fb: CommitFeedback) anyerror!void {
        const self: *NgramDrafter = @ptrCast(@alignCast(ptr));
        if (fb.emitted_tokens.len > 0) {
            try self.ingestTokens(fb.emitted_tokens);
        }
    }

    fn vtableResetSlot(ptr: *anyopaque, _: u32) void {
        const self: *NgramDrafter = @ptrCast(@alignCast(ptr));
        self.reset();
    }
};

// ── 4. Batched Pooled Drafter Coordinator (`B = 1..64`) ──────────────────────

pub const PoolSlot = struct {
    occupied: bool = false,
    slot_id: u32 = 0,
    kv_pos: u32 = 0,
    max_new_tokens: u32 = 0,
    emitted_total: u32 = 0,
    anchor_token: i32 = 0,
    drafter_kind: DrafterKind = .dflash2,
    pending_width: u16 = 0,
    last_accepted_drafts: u16 = 0,
    finished: bool = false,
};

pub const PackedDraftBatch = struct {
    slot_count: usize = 0,
    total_tokens: usize = 0,
    /// Non-zero when right-padded to a uniform rectangular width (`B * uniform_width`); `0` for ragged packing.
    uniform_width: u16 = 0,
    slot_ids: [MAX_POOL_SLOTS]u32 = @splat(0),
    slot_offsets: [MAX_POOL_SLOTS]u32 = @splat(0),
    /// Logical (unpadded) node count per slot.
    slot_widths: [MAX_POOL_SLOTS]u16 = @splat(0),
    /// Physical packed stride per slot (`uniform_width` when padded, `slot_widths[i]` when ragged).
    slot_strides: [MAX_POOL_SLOTS]u16 = @splat(0),
};

pub const SlotKvOp = struct {
    slot_id: u32 = 0,
    kv_anchor_pos: u32 = 0,
    kv_new_pos: u32 = 0,
    /// Speculative KV end before rewind (`kv_anchor_pos + pending_width`).
    kv_rewind_from: u32 = 0,
    /// Post-commit KV length after truncation (`kv_new_pos`).
    kv_rewind_to: u32 = 0,
    accepted_drafts: u16 = 0,
    emitted_len: u16 = 0,
    kv_compact_needed: bool = false,
    finished: bool = false,
    compact_src_rows: [MAX_TREE_NODES]u16 = @splat(0),
    compact_len: u16 = 0,
};

pub const BatchCommitSummary = struct {
    slot_count: usize = 0,
    total_accepted_drafts: usize = 0,
    total_emitted_tokens: usize = 0,
    finished_slots: usize = 0,
    slots_needing_compact: usize = 0,
};

/// Pooled speculative coordinator managing up to `B = 64` concurrent decode slots.
pub const BatchDraftPool = struct {
    max_slots: u16 = MAX_POOL_SLOTS,
    slots: [MAX_POOL_SLOTS]PoolSlot = @splat(.{}),

    pub fn init(max_slots: u16) DrafterError!BatchDraftPool {
        if (max_slots == 0 or max_slots > MAX_POOL_SLOTS) return DrafterError.InvalidConfig;
        return .{ .max_slots = max_slots };
    }

    pub fn reset(self: *BatchDraftPool) void {
        const cap = self.max_slots;
        self.* = .{ .max_slots = cap };
    }

    pub fn activeCount(self: *const BatchDraftPool) u16 {
        var c: u16 = 0;
        for (self.slots[0..self.max_slots]) |s| {
            if (s.occupied and !s.finished) c += 1;
        }
        return c;
    }

    pub fn registerSlot(
        self: *BatchDraftPool,
        slot_id: u32,
        initial_kv_pos: u32,
        max_new_tokens: u32,
        anchor_token: i32,
        drafter_kind: DrafterKind,
    ) DrafterError!void {
        if (self.findSlotMut(slot_id)) |s| {
            s.* = .{
                .occupied = true,
                .slot_id = slot_id,
                .kv_pos = initial_kv_pos,
                .max_new_tokens = max_new_tokens,
                .emitted_total = 0,
                .anchor_token = anchor_token,
                .drafter_kind = drafter_kind,
                .pending_width = 0,
                .last_accepted_drafts = 0,
                .finished = false,
            };
            return;
        }
        for (self.slots[0..self.max_slots]) |*s| {
            if (!s.occupied) {
                s.* = .{
                    .occupied = true,
                    .slot_id = slot_id,
                    .kv_pos = initial_kv_pos,
                    .max_new_tokens = max_new_tokens,
                    .emitted_total = 0,
                    .anchor_token = anchor_token,
                    .drafter_kind = drafter_kind,
                };
                return;
            }
        }
        return DrafterError.PoolFull;
    }

    pub fn removeSlot(self: *BatchDraftPool, slot_id: u32) void {
        if (self.findSlotMut(slot_id)) |s| {
            s.* = .{};
        }
    }

    pub fn slotState(self: *const BatchDraftPool, slot_id: u32) ?*const PoolSlot {
        for (self.slots[0..self.max_slots]) |*s| {
            if (s.occupied and s.slot_id == slot_id) return s;
        }
        return null;
    }

    fn findSlotMut(self: *BatchDraftPool, slot_id: u32) ?*PoolSlot {
        for (self.slots[0..self.max_slots]) |*s| {
            if (s.occupied and s.slot_id == slot_id) return s;
        }
        return null;
    }

    /// Pack active slots' draft trees into one contiguous verification batch.
    ///
    /// - When `pad_uniform == false`: ragged packing (`total_tokens = sum(tree_i.len)`).
    /// - When `pad_uniform == true`: uniform rectangular packing (`total_tokens = B * max_len`),
    ///   right-padding shorter slots with their anchor token and `parent = 0` so group GEMMs
    ///   execute cleanly with shape `[B, W_max]`.
    pub fn packTrees(
        self: *BatchDraftPool,
        slot_ids: []const u32,
        trees: []const *const tree_mod.TreeDraft,
        pad_uniform: bool,
        out_tokens: []i32,
        out_positions: []i32,
        out_parents: ?[]i32,
    ) DrafterError!PackedDraftBatch {
        if (slot_ids.len != trees.len or slot_ids.len > self.max_slots) return DrafterError.InvalidShape;

        var max_w: u16 = 0;
        var sum_w: usize = 0;
        for (trees) |t| {
            if (t.len == 0) return DrafterError.InvalidShape;
            if (t.len > max_w) max_w = t.len;
            sum_w += t.len;
        }

        const total_needed = if (pad_uniform) slot_ids.len * @as(usize, max_w) else sum_w;
        if (out_tokens.len < total_needed or out_positions.len < total_needed) return DrafterError.BufferTooSmall;
        if (out_parents) |op| {
            if (op.len < total_needed) return DrafterError.BufferTooSmall;
        }

        var batch: PackedDraftBatch = .{
            .slot_count = slot_ids.len,
            .total_tokens = total_needed,
            .uniform_width = if (pad_uniform) max_w else 0,
        };

        var cursor: usize = 0;
        for (slot_ids, trees, 0..) |sid, t, i| {
            const s = self.findSlotMut(sid) orelse return DrafterError.SlotNotFound;
            const n: usize = t.len;
            const stride: usize = if (pad_uniform) @as(usize, max_w) else n;

            batch.slot_ids[i] = sid;
            batch.slot_offsets[i] = @intCast(cursor);
            batch.slot_widths[i] = t.len;
            batch.slot_strides[i] = @intCast(stride);

            const base_pos: i32 = @intCast(s.kv_pos);
            _ = t.fillTokenAndPositions(
                base_pos,
                out_tokens[cursor .. cursor + n],
                out_positions[cursor .. cursor + n],
            ) catch return DrafterError.InvalidShape;

            if (out_parents) |op| {
                for (0..n) |j| {
                    op[cursor + j] = if (t.nodes[j].parent) |p| @as(i32, p) else -1;
                }
            }

            if (pad_uniform and n < stride) {
                const pad_tok = t.nodes[0].token_id;
                const pad_pos = base_pos + @as(i32, t.max_depth);
                for (n..stride) |j| {
                    out_tokens[cursor + j] = pad_tok;
                    out_positions[cursor + j] = pad_pos;
                    if (out_parents) |op| op[cursor + j] = 0;
                }
            }

            s.pending_width = t.len;
            s.anchor_token = t.nodes[0].token_id;
            cursor += stride;
        }

        return batch;
    }

    /// Commit one verified slot, updating its KV offset, emitted count, anchor token, and
    /// returning its exact KV commit / rewind / compaction map.
    pub fn commitSingleSlot(
        self: *BatchDraftPool,
        slot_id: u32,
        vr: *const verify_mod.VerifyResult,
    ) DrafterError!SlotKvOp {
        const s = self.findSlotMut(slot_id) orelse return DrafterError.SlotNotFound;

        const kv_anchor = s.kv_pos;
        const emitted_raw: u32 = @intCast(vr.emitted_len);
        const emitted_capped: u32 = if (s.max_new_tokens > 0)
            @min(emitted_raw, s.max_new_tokens -| s.emitted_total)
        else
            emitted_raw;

        const n_commit_raw: u32 = @intCast(vr.kvCommitLen());
        const n_commit: u32 = if (s.max_new_tokens > 0 and emitted_capped < emitted_raw)
            @min(n_commit_raw, emitted_capped)
        else
            n_commit_raw;
        const pending: u32 = @max(@as(u32, s.pending_width), n_commit);
        const kv_new = kv_anchor + n_commit;

        s.kv_pos = kv_new;
        s.emitted_total += emitted_capped;
        s.anchor_token = vr.bonus_token;
        s.pending_width = 0;
        s.last_accepted_drafts = @intCast(vr.draftAcceptedCount());
        if (vr.stopped_on_eos or (s.max_new_tokens > 0 and s.emitted_total >= s.max_new_tokens)) {
            s.finished = true;
        }

        var op: SlotKvOp = .{
            .slot_id = slot_id,
            .kv_anchor_pos = kv_anchor,
            .kv_new_pos = kv_new,
            .kv_rewind_from = kv_anchor + pending,
            .kv_rewind_to = kv_new,
            .accepted_drafts = @intCast(vr.draftAcceptedCount()),
            .emitted_len = @intCast(emitted_capped),
            .kv_compact_needed = vr.kv_compact_needed,
            .finished = s.finished,
            .compact_len = @intCast(vr.accepted_nodes_len),
        };
        for (0..vr.accepted_nodes_len) |j| {
            op.compact_src_rows[j] = vr.accepted_nodes[j];
        }
        return op;
    }

    /// Unpack a whole `BatchVerifyResult` against a `PackedDraftBatch`, updating every slot's
    /// state and writing per-slot KV commit/rewind/compaction instructions to `out_kv_ops`.
    pub fn unpackAndCommit(
        self: *BatchDraftPool,
        packed_batch: *const PackedDraftBatch,
        verify_res: *const verify_mod.BatchVerifyResult,
        out_kv_ops: []SlotKvOp,
    ) DrafterError!BatchCommitSummary {
        if (packed_batch.slot_count != verify_res.count) return DrafterError.InvalidShape;
        if (out_kv_ops.len < packed_batch.slot_count) return DrafterError.BufferTooSmall;

        var summary: BatchCommitSummary = .{
            .slot_count = packed_batch.slot_count,
        };

        for (0..packed_batch.slot_count) |i| {
            const sid = packed_batch.slot_ids[i];
            const op = try self.commitSingleSlot(sid, &verify_res.results[i]);
            out_kv_ops[i] = op;
            summary.total_accepted_drafts += op.accepted_drafts;
            summary.total_emitted_tokens += op.emitted_len;
            if (op.finished) summary.finished_slots += 1;
            if (op.kv_compact_needed) summary.slots_needing_compact += 1;
        }
        return summary;
    }
};
