//! Exact Deterministic Speculative Verification.
//!
//! Provides:
//! - Counter-based `Philox4x32` (Philox-4x32-10, Salmon et al. 2011) PRNG deterministically
//!   seeded per `(request_id, round_id)` for 100% bit-exact replay across hosts/languages.
//! - Exact residual distribution `norm(max(0, p_target - p_draft))` computed in `f64` with
//!   `RESIDUAL_FLOOR = 1e-12` and non-finite fallback to sanitized `p_target` (zero UB / zero NaN).
//! - Deterministic greedy verification (`verifyGreedy`, `verifyGreedyWithOptions`) for linear
//!   chains (DFlash2 / MTP / PLD) and branching trees (Splash-Tree / EAGLE / Medusa).
//! - Exact distribution-preserving stochastic rejection sampling (Leviathan et al. 2023 /
//!   SpecInfer Algorithm 1, Miao et al. 2024) for both linear chains and branching trees.
//! - Batched verification (`B = 1..64`) over ragged or padded packed groups.

const std = @import("std");
const tree_mod = @import("tree.zig");

pub const MAX_TREE_NODES = tree_mod.MAX_TREE_NODES;
pub const MAX_BATCH_SLOTS: usize = 64;
pub const RESIDUAL_FLOOR: f64 = 1e-12;
pub const PROB_DENOM_FLOOR: f64 = 1e-12;
const STACK_VOCAB_LIMIT: usize = 4096;

pub const VerifyError = error{
    EmptyTree,
    InvalidShape,
    EmptyVocab,
    BatchTooLarge,
    ScratchTooSmall,
    TokenOutOfVocab,
};

/// Deterministic per-request, per-round PRNG seed.
pub const VerifySeed = struct {
    request_id: u64 = 0,
    round_id: u64 = 0,
    stream_id: u32 = 0,
};

/// Exact Salmon et al. (2011) Philox-4x32-10 counter-based PRNG.
/// Deterministic, bijection-based, zero mutable global state, identical across CPUs/GPUs.
pub const Philox4x32 = struct {
    const PHILOX_M0: u32 = 0xD2511F53;
    const PHILOX_M1: u32 = 0xCD9E8D57;
    const PHILOX_W0: u32 = 0x9E3779B9;
    const PHILOX_W1: u32 = 0xBB67AE85;

    key: [2]u32,
    base_ctr: [2]u32,
    stream_id: u32 = 0,

    pub fn init(seed: VerifySeed) Philox4x32 {
        return .{
            .key = .{
                @truncate(seed.request_id),
                @truncate(seed.request_id >> 32),
            },
            .base_ctr = .{
                @truncate(seed.round_id),
                @truncate(seed.round_id >> 32),
            },
            .stream_id = seed.stream_id,
        };
    }

    inline fn mulHiLo(a: u32, b: u32) struct { hi: u32, lo: u32 } {
        const prod: u64 = @as(u64, a) * @as(u64, b);
        return .{
            .hi = @truncate(prod >> 32),
            .lo = @truncate(prod),
        };
    }

    /// Generate 4 independent pseudorandom `u32` words for `(sub_counter, lane_or_stream)`.
    pub fn block(self: Philox4x32, sub_counter: u32) [4]u32 {
        var ctr = [4]u32{
            self.base_ctr[0],
            self.base_ctr[1],
            sub_counter,
            self.stream_id,
        };
        var k = self.key;

        var round: usize = 0;
        while (round < 10) : (round += 1) {
            const p0 = mulHiLo(PHILOX_M0, ctr[0]);
            const p1 = mulHiLo(PHILOX_M1, ctr[2]);
            ctr = .{
                p1.hi ^ ctr[1] ^ k[0],
                p1.lo,
                p0.hi ^ ctr[3] ^ k[1],
                p0.lo,
            };
            k[0] +%= PHILOX_W0;
            k[1] +%= PHILOX_W1;
        }
        return ctr;
    }

    /// Return a deterministic `u32` word at linear index `draw_index`.
    pub fn nextU32(self: Philox4x32, draw_index: u32) u32 {
        const blk = self.block(draw_index >> 2);
        return blk[draw_index & 3];
    }

    /// Return a deterministic uniform `f32` in `[0.0, 1.0)` (24-bit mantissa precision, strictly `< 1.0`).
    pub fn uniformF32(self: Philox4x32, draw_index: u32) f32 {
        const word = self.nextU32(draw_index);
        const top24: u32 = word >> 8;
        return @as(f32, @floatFromInt(top24)) * (1.0 / 16777216.0);
    }

    /// Return a deterministic uniform `f32` in `(0.0, 1.0)` (open interval, safe for `log`).
    pub fn uniformF32Open(self: Philox4x32, draw_index: u32) f32 {
        const word = self.nextU32(draw_index);
        const top24: u32 = word >> 8;
        return (@as(f32, @floatFromInt(top24)) + 0.5) * (1.0 / 16777216.0);
    }

    /// Return deterministic Gumbel(0, 1) noise `-log(-log(u))`.
    pub fn gumbelF32(self: Philox4x32, draw_index: u32) f32 {
        const u = self.uniformF32Open(draw_index);
        return -@log(-@log(u));
    }
};

/// Options controlling EOS handling and remaining output token budget.
pub const VerifyOptions = struct {
    eos_tokens: []const i32 = &.{},
    /// Optional cap on total tokens emitted this round (`accepted_drafts + bonus`).
    /// When set, prevents speculative commits from exceeding `max_tokens`.
    max_emit_tokens: ?usize = null,
};

/// Number of accepted draft tokens allowed alongside the guaranteed anchor/bonus token
/// without crossing `max_tokens`.
pub fn capAcceptedForTokenBudget(accepted: u32, completion: u32, max_tokens: u32) u32 {
    const remaining = max_tokens -| completion;
    if (remaining <= 1) return 0;
    return @min(accepted, remaining - 1);
}

pub const VerifyResult = struct {
    /// Accepted node indices along the winning path, starting with root `0`.
    accepted_nodes: [MAX_TREE_NODES]u16 = @splat(0),
    accepted_nodes_len: usize = 0,
    /// Emitted tokens for this round (accepted draft tokens + guaranteed bonus/correction token).
    emitted_tokens: [MAX_TREE_NODES]i32 = @splat(0),
    emitted_len: usize = 0,
    /// Deepest accepted node index in the tree.
    terminal_node: u16 = 0,
    /// Guaranteed bonus/correction token from the target model at `terminal_node`.
    bonus_token: i32 = 0,
    /// True if accepted node indices are non-contiguous (`accepted_nodes[j] != j`), requiring KV compaction.
    kv_compact_needed: bool = false,
    /// True if verification stopped on an EOS token.
    stopped_on_eos: bool = false,

    pub fn acceptedNodes(self: *const VerifyResult) []const u16 {
        return self.accepted_nodes[0..self.accepted_nodes_len];
    }

    pub fn emittedTokens(self: *const VerifyResult) []const i32 {
        return self.emitted_tokens[0..self.emitted_len];
    }

    /// Number of draft tokens accepted (excluding the guaranteed bonus/correction token).
    pub fn draftAcceptedCount(self: *const VerifyResult) usize {
        if (self.accepted_nodes_len == 0) return 0;
        return self.accepted_nodes_len - 1;
    }

    /// Number of KV rows to keep (`1 + draftAcceptedCount()`).
    pub fn kvCommitLen(self: *const VerifyResult) usize {
        return self.accepted_nodes_len;
    }
};

fn isEos(tok: i32, eos_tokens: []const i32) bool {
    for (eos_tokens) |e| {
        if (tok == e) return true;
    }
    return false;
}

fn checkCompactNeeded(nodes: []const u16) bool {
    for (nodes, 0..) |idx, j| {
        if (idx != @as(u16, @intCast(j))) return true;
    }
    return false;
}

inline fn sanitizeNonNegF64(v: f32) f64 {
    if (!std.math.isFinite(v) or v <= 0.0) return 0.0;
    return @floatCast(v);
}

/// Normalize a probability slice in-place in deterministic ascending index order.
/// Returns `true` if positive mass existed, `false` if degenerate (falls back to uniform).
fn normalizeProbsInPlace(probs: []f32) bool {
    var sum: f64 = 0.0;
    for (probs) |p| {
        sum += sanitizeNonNegF64(p);
    }
    if (!std.math.isFinite(sum) or sum <= RESIDUAL_FLOOR) {
        const inv: f32 = if (probs.len > 0) @floatCast(1.0 / @as(f64, @floatFromInt(probs.len))) else 0.0;
        for (probs) |*p| p.* = inv;
        return false;
    }
    const inv_sum = 1.0 / sum;
    for (probs) |*p| {
        p.* = @floatCast(sanitizeNonNegF64(p.*) * inv_sum);
    }
    return true;
}

/// Compute the exact normalized residual distribution `norm(max(0, p_target - p_draft))`
/// into `out_residual[0..V]`.
///
/// Guarantees:
/// - Computed in `f64` in strict ascending index order (`0..V-1`) for bit-exact determinism.
/// - If any entry of `draft_probs` is non-finite, or total residual mass `<= RESIDUAL_FLOOR`,
///   falls back cleanly to normalized `target_probs` (never emits NaN/Inf/all-zeros).
/// - Returns the pre-normalization residual mass `Z = sum(max(0, p - q))` (or `0.0` on fallback).
pub fn computeResidualProbs(
    target_probs: []const f32,
    draft_probs: []const f32,
    out_residual: []f32,
) VerifyError!f32 {
    const v = target_probs.len;
    if (v == 0) return VerifyError.EmptyVocab;
    if (draft_probs.len != v or out_residual.len < v) return VerifyError.InvalidShape;

    var draft_ok = true;
    var res_sum: f64 = 0.0;
    for (0..v) |i| {
        if (!std.math.isFinite(draft_probs[i])) {
            draft_ok = false;
            break;
        }
        const p = sanitizeNonNegF64(target_probs[i]);
        const q = sanitizeNonNegF64(draft_probs[i]);
        const d = if (p > q) p - q else 0.0;
        res_sum += d;
    }

    if (draft_ok and std.math.isFinite(res_sum) and res_sum > RESIDUAL_FLOOR) {
        const inv = 1.0 / res_sum;
        for (0..v) |i| {
            const p = sanitizeNonNegF64(target_probs[i]);
            const q = sanitizeNonNegF64(draft_probs[i]);
            const d = if (p > q) p - q else 0.0;
            out_residual[i] = @floatCast(d * inv);
        }
        return @floatCast(res_sum);
    }

    // Fallback to sanitized normalized target distribution (exact for one-hot targets & guards UB).
    for (0..v) |i| {
        out_residual[i] = @floatCast(sanitizeNonNegF64(target_probs[i]));
    }
    _ = normalizeProbsInPlace(out_residual[0..v]);
    return 0.0;
}

/// Deterministic categorical sampler given a probability vector `probs[0..V]` and `u in [0, 1)`.
/// Uses `f64` cumulative sum in strict ascending order `0..V-1` and guards edge rounding near `1.0`.
pub fn sampleCategorical(probs: []const f32, raw_u: f32) VerifyError!i32 {
    const v = probs.len;
    if (v == 0) return VerifyError.EmptyVocab;

    const u_clean: f64 = if (std.math.isFinite(raw_u))
        std.math.clamp(@as(f64, @floatCast(raw_u)), 0.0, 1.0 - 1e-7)
    else
        0.0;

    var total: f64 = 0.0;
    var last_pos: usize = 0;
    var found_pos = false;
    for (probs, 0..) |p, i| {
        const pf = sanitizeNonNegF64(p);
        if (pf > 0.0) {
            total += pf;
            last_pos = i;
            found_pos = true;
        }
    }

    if (!found_pos or !std.math.isFinite(total) or total <= 0.0) {
        // Degenerate zero/NaN probability vector: deterministically pick index within `[0, V)`.
        const idx: usize = @min(v - 1, @as(usize, @intFromFloat(u_clean * @as(f64, @floatFromInt(v)))));
        return @intCast(idx);
    }

    const threshold = u_clean * total;
    var cdf: f64 = 0.0;
    for (probs, 0..) |p, i| {
        const pf = sanitizeNonNegF64(p);
        if (pf <= 0.0) continue;
        cdf += pf;
        if (cdf > threshold) {
            return @intCast(i);
        }
    }
    return @intCast(last_pos);
}

/// Zero-allocation exact sampler from the residual distribution `norm(max(0, p_target - p_draft))`.
/// Deterministic two-pass `f64` scan in ascending token order with automatic fallback to `p_target`
/// when residual mass `<= RESIDUAL_FLOOR` or `draft_probs` contains non-finite values.
pub fn sampleResidual(
    target_probs: []const f32,
    draft_probs: []const f32,
    raw_u: f32,
) VerifyError!i32 {
    const v = target_probs.len;
    if (v == 0) return VerifyError.EmptyVocab;
    if (draft_probs.len != v) return VerifyError.InvalidShape;

    const u_clean: f64 = if (std.math.isFinite(raw_u))
        std.math.clamp(@as(f64, @floatCast(raw_u)), 0.0, 1.0 - 1e-7)
    else
        0.0;

    var draft_ok = true;
    var res_sum: f64 = 0.0;
    var last_pos: usize = 0;
    for (0..v) |i| {
        if (!std.math.isFinite(draft_probs[i])) {
            draft_ok = false;
            break;
        }
        const p = sanitizeNonNegF64(target_probs[i]);
        const q = sanitizeNonNegF64(draft_probs[i]);
        const d = if (p > q) p - q else 0.0;
        if (d > 0.0) {
            res_sum += d;
            last_pos = i;
        }
    }

    if (!draft_ok or !std.math.isFinite(res_sum) or res_sum <= RESIDUAL_FLOOR) {
        return sampleCategorical(target_probs, raw_u);
    }

    const threshold = u_clean * res_sum;
    var cdf: f64 = 0.0;
    for (0..v) |i| {
        const p = sanitizeNonNegF64(target_probs[i]);
        const q = sanitizeNonNegF64(draft_probs[i]);
        const d = if (p > q) p - q else 0.0;
        if (d <= 0.0) continue;
        cdf += d;
        if (cdf > threshold) {
            return @intCast(i);
        }
    }
    return @intCast(last_pos);
}

/// Deterministic greedy verification of a `TreeDraft` (linear or multi-branch).
pub fn verifyGreedy(tree: *const tree_mod.TreeDraft, target_argmax: []const i32) VerifyError!VerifyResult {
    return verifyGreedyWithOptions(tree, target_argmax, .{});
}

/// Deterministic greedy verification with EOS termination and output-token budget enforcement.
///
/// Walks from root `0`:
/// - At `cur`, target predicts `want = target_argmax[cur]`.
/// - If `want` is EOS, emits `want` as the terminal bonus token and stops immediately (never walks past EOS).
/// - If `max_emit_tokens` allows another draft accept, advances to the lowest-index child `c`
///   with `parent == cur and token_id == want`.
/// - Otherwise appends `want` as the guaranteed bonus/correction token and finishes.
pub fn verifyGreedyWithOptions(
    tree: *const tree_mod.TreeDraft,
    target_argmax: []const i32,
    opts: VerifyOptions,
) VerifyError!VerifyResult {
    const n: usize = tree.len;
    if (n == 0) return VerifyError.EmptyTree;
    if (target_argmax.len < n) return VerifyError.InvalidShape;

    var res: VerifyResult = .{};
    res.accepted_nodes[0] = 0;
    res.accepted_nodes_len = 1;

    if (opts.max_emit_tokens) |cap| {
        if (cap == 0) return res;
    }
    const max_draft_accepts: usize = if (opts.max_emit_tokens) |cap|
        cap - 1
    else
        MAX_TREE_NODES - 1;

    var cur: u16 = 0;
    while (true) {
        const want = target_argmax[cur];
        if (isEos(want, opts.eos_tokens)) {
            res.bonus_token = want;
            res.emitted_tokens[res.emitted_len] = want;
            res.emitted_len += 1;
            res.stopped_on_eos = true;
            break;
        }

        if (res.emitted_len >= max_draft_accepts) {
            res.bonus_token = want;
            res.emitted_tokens[res.emitted_len] = want;
            res.emitted_len += 1;
            break;
        }

        var matched_child: ?u16 = null;
        for (@as(usize, cur) + 1..n) |ci| {
            const node = tree.nodes[ci];
            if (node.parent == cur and node.token_id == want) {
                matched_child = @intCast(ci);
                break;
            }
        }

        if (matched_child) |child| {
            res.emitted_tokens[res.emitted_len] = want;
            res.emitted_len += 1;
            res.accepted_nodes[res.accepted_nodes_len] = child;
            res.accepted_nodes_len += 1;
            cur = child;
        } else {
            res.bonus_token = want;
            res.emitted_tokens[res.emitted_len] = want;
            res.emitted_len += 1;
            break;
        }
    }

    res.terminal_node = cur;
    res.kv_compact_needed = checkCompactNeeded(res.acceptedNodes());
    return res;
}

/// Deterministic stochastic tree verification with precomputed per-node target probabilities
/// and fallback tokens (fast GPU-assisted path).
///
/// - If `u_draws` is provided, uses `u_draws[child_idx]` directly; otherwise draws deterministically
///   from `Philox4x32.init(seed)` keyed by `child_idx`.
pub fn verifyStochasticPrecomputed(
    tree: *const tree_mod.TreeDraft,
    target_child_prob: []const f32,
    fallback_tokens: []const i32,
    u_draws: ?[]const f32,
    seed: VerifySeed,
    opts: VerifyOptions,
) VerifyError!VerifyResult {
    const n: usize = tree.len;
    if (n == 0) return VerifyError.EmptyTree;
    if (target_child_prob.len < n or fallback_tokens.len < n) return VerifyError.InvalidShape;
    if (u_draws) |ud| {
        if (ud.len < n) return VerifyError.InvalidShape;
    }

    var res: VerifyResult = .{};
    res.accepted_nodes[0] = 0;
    res.accepted_nodes_len = 1;

    if (opts.max_emit_tokens) |cap| {
        if (cap == 0) return res;
    }
    const max_draft_accepts: usize = if (opts.max_emit_tokens) |cap|
        cap - 1
    else
        MAX_TREE_NODES - 1;

    const rng = Philox4x32.init(seed);
    var cur: u16 = 0;

    while (true) {
        var accepted_child: ?u16 = null;
        if (res.emitted_len < max_draft_accepts) {
            for (@as(usize, cur) + 1..n) |ci| {
                const node = tree.nodes[ci];
                if (node.parent != cur) continue;

                const q = @max(sanitizeNonNegF64(node.draft_prob), PROB_DENOM_FLOOR);
                const p = sanitizeNonNegF64(target_child_prob[ci]);
                const raw_u: f64 = if (u_draws) |ud|
                    (if (std.math.isFinite(ud[ci])) @as(f64, @floatCast(ud[ci])) else 1.0)
                else
                    @floatCast(rng.uniformF32(@intCast(ci)));

                const accept_prob = @min(1.0, p / q);
                if (raw_u < accept_prob) {
                    accepted_child = @intCast(ci);
                    break;
                }
            }
        }

        if (accepted_child) |child| {
            const tok = tree.nodes[child].token_id;
            res.emitted_tokens[res.emitted_len] = tok;
            res.emitted_len += 1;
            res.accepted_nodes[res.accepted_nodes_len] = child;
            res.accepted_nodes_len += 1;
            cur = child;
            if (isEos(tok, opts.eos_tokens)) {
                res.bonus_token = tok;
                res.stopped_on_eos = true;
                break;
            }
        } else {
            const fb = fallback_tokens[cur];
            res.bonus_token = fb;
            res.emitted_tokens[res.emitted_len] = fb;
            res.emitted_len += 1;
            if (isEos(fb, opts.eos_tokens)) res.stopped_on_eos = true;
            break;
        }
    }

    res.terminal_node = cur;
    res.kv_compact_needed = checkCompactNeeded(res.acceptedNodes());
    return res;
}

/// Exact distribution-preserving stochastic verification (Leviathan et al. 2023 + SpecInfer Algorithm 1)
/// over full vocabulary probability rows `[N, vocab_size]`.
///
/// - `target_probs`: row-major `[N, vocab_size]`, where row `node` is `p_target(. | node)`.
/// - `draft_probs`: optional row-major `[N, vocab_size]`, where row `child` (`child >= 1`) is the
///   proposal distribution `q(. | parent(child))` from which `tree.nodes[child].token_id` was drawn.
///   When `null`, each candidate child `c` is verified as a deterministic/one-hot proposal at `c.token_id`
///   (`accept_prob = p_cur[tok]`, and on rejection `p_cur[tok] = 0` followed by exact renormalization),
///   which is exact for PLD / top-k candidate trees without replacement!
/// - `scratch_p_cur`: optional caller-provided buffer of length `>= vocab_size` (zero heap allocation).
///   When `null`, uses an internal stack buffer for `vocab_size <= 4096` and returns `ScratchTooSmall`
///   for larger vocabularies.
pub fn verifyStochasticFullVocab(
    tree: *const tree_mod.TreeDraft,
    vocab_size: usize,
    target_probs: []const f32,
    draft_probs: ?[]const f32,
    seed: VerifySeed,
    opts: VerifyOptions,
    scratch_p_cur: ?[]f32,
) VerifyError!VerifyResult {
    const n: usize = tree.len;
    if (n == 0) return VerifyError.EmptyTree;
    if (vocab_size == 0) return VerifyError.EmptyVocab;
    const expected_elems = std.math.mul(usize, n, vocab_size) catch return VerifyError.InvalidShape;
    if (target_probs.len < expected_elems) return VerifyError.InvalidShape;
    if (draft_probs) |dp| {
        if (dp.len < expected_elems) return VerifyError.InvalidShape;
    }

    var stack_buf: [STACK_VOCAB_LIMIT]f32 = undefined;
    const p_cur: []f32 = if (scratch_p_cur) |sc| blk: {
        if (sc.len < vocab_size) return VerifyError.ScratchTooSmall;
        break :blk sc[0..vocab_size];
    } else blk: {
        if (vocab_size > STACK_VOCAB_LIMIT) return VerifyError.ScratchTooSmall;
        break :blk stack_buf[0..vocab_size];
    };

    var res: VerifyResult = .{};
    res.accepted_nodes[0] = 0;
    res.accepted_nodes_len = 1;

    if (opts.max_emit_tokens) |cap| {
        if (cap == 0) return res;
    }
    const max_draft_accepts: usize = if (opts.max_emit_tokens) |cap|
        cap - 1
    else
        MAX_TREE_NODES - 1;

    const rng = Philox4x32.init(seed);
    var draw_idx: u32 = 0;
    var cur: u16 = 0;

    while (true) {
        // Initialize running residual target distribution `p_cur = norm(p_target[cur])`.
        const t_row = target_probs[@as(usize, cur) * vocab_size .. (@as(usize, cur) + 1) * vocab_size];
        for (0..vocab_size) |vi| {
            p_cur[vi] = @floatCast(sanitizeNonNegF64(t_row[vi]));
        }
        _ = normalizeProbsInPlace(p_cur);

        var accepted_child: ?u16 = null;
        if (res.emitted_len < max_draft_accepts) {
            for (@as(usize, cur) + 1..n) |ci| {
                const node = tree.nodes[ci];
                if (node.parent != cur) continue;
                if (node.token_id < 0 or @as(usize, @intCast(node.token_id)) >= vocab_size) {
                    return VerifyError.TokenOutOfVocab;
                }
                const tok_u: usize = @intCast(node.token_id);

                const p_tok = sanitizeNonNegF64(p_cur[tok_u]);
                const u_acc: f64 = @floatCast(rng.uniformF32(draw_idx));
                draw_idx +%= 1;

                if (draft_probs) |dp| {
                    const q_row = dp[ci * vocab_size .. (ci + 1) * vocab_size];
                    const q_tok = sanitizeNonNegF64(q_row[tok_u]);
                    const accept_prob: f64 = if (q_tok <= PROB_DENOM_FLOOR)
                        (if (p_tok > 0.0) 1.0 else 0.0)
                    else
                        @min(1.0, p_tok / q_tok);

                    if (u_acc < accept_prob) {
                        accepted_child = @intCast(ci);
                        break;
                    }

                    // SpecInfer Algorithm 1 residual update: p_cur <- norm(max(0, p_cur - q_row)).
                    var q_finite = true;
                    var res_sum: f64 = 0.0;
                    for (0..vocab_size) |vi| {
                        if (!std.math.isFinite(q_row[vi])) {
                            q_finite = false;
                            break;
                        }
                        const pv = sanitizeNonNegF64(p_cur[vi]);
                        const qv = sanitizeNonNegF64(q_row[vi]);
                        res_sum += if (pv > qv) pv - qv else 0.0;
                    }
                    if (q_finite and std.math.isFinite(res_sum) and res_sum > RESIDUAL_FLOOR) {
                        const inv = 1.0 / res_sum;
                        for (0..vocab_size) |vi| {
                            const pv = sanitizeNonNegF64(p_cur[vi]);
                            const qv = sanitizeNonNegF64(q_row[vi]);
                            const d = if (pv > qv) pv - qv else 0.0;
                            p_cur[vi] = @floatCast(d * inv);
                        }
                    }
                } else {
                    // Deterministic / one-hot proposal at `tok_u`: accept with prob `p_cur[tok_u]`.
                    if (u_acc < p_tok) {
                        accepted_child = @intCast(ci);
                        break;
                    }
                    // On reject, remove `tok_u` mass and renormalize remaining distribution.
                    const rem = 1.0 - p_tok;
                    if (rem > RESIDUAL_FLOOR) {
                        p_cur[tok_u] = 0.0;
                        const inv = 1.0 / rem;
                        for (p_cur) |*pv| {
                            pv.* = @floatCast(sanitizeNonNegF64(pv.*) * inv);
                        }
                    }
                }
            }
        }

        if (accepted_child) |child| {
            const tok = tree.nodes[child].token_id;
            res.emitted_tokens[res.emitted_len] = tok;
            res.emitted_len += 1;
            res.accepted_nodes[res.accepted_nodes_len] = child;
            res.accepted_nodes_len += 1;
            cur = child;
            if (isEos(tok, opts.eos_tokens)) {
                res.bonus_token = tok;
                res.stopped_on_eos = true;
                break;
            }
        } else {
            // Sample guaranteed bonus/correction token from exact residual `p_cur`.
            const u_res = rng.uniformF32(draw_idx);
            draw_idx +%= 1;
            const bonus = try sampleCategorical(p_cur, u_res);
            res.bonus_token = bonus;
            res.emitted_tokens[res.emitted_len] = bonus;
            res.emitted_len += 1;
            if (isEos(bonus, opts.eos_tokens)) res.stopped_on_eos = true;
            break;
        }
    }

    res.terminal_node = cur;
    res.kv_compact_needed = checkCompactNeeded(res.acceptedNodes());
    return res;
}

// ── Batched Verification (`B = 1..64`, Ragged or Padded Groups) ──────────────

pub const BatchVerifySlot = struct {
    slot_id: u32 = 0,
    tree: *const tree_mod.TreeDraft,
    /// Starting row offset of this slot's nodes inside the packed batch target buffer
    /// (supports both ragged `sum(len_i)` and uniform padded `slot * W_pad` layouts).
    row_offset: usize = 0,
    max_emit_tokens: ?usize = null,
    seed: VerifySeed = .{},
};

pub const BatchVerifyResult = struct {
    results: [MAX_BATCH_SLOTS]VerifyResult = @splat(.{}),
    slot_ids: [MAX_BATCH_SLOTS]u32 = @splat(0),
    count: usize = 0,
    total_accepted_drafts: usize = 0,
    total_emitted_tokens: usize = 0,

    pub fn slice(self: *const BatchVerifyResult) []const VerifyResult {
        return self.results[0..self.count];
    }
};

/// Batched greedy verification over `B = 1..64` ragged or padded slots.
pub fn verifyBatchGreedy(
    slots: []const BatchVerifySlot,
    packed_target_argmax: []const i32,
    eos_tokens: []const i32,
) VerifyError!BatchVerifyResult {
    if (slots.len > MAX_BATCH_SLOTS) return VerifyError.BatchTooLarge;

    var out: BatchVerifyResult = .{};
    out.count = slots.len;

    for (slots, 0..) |slot, i| {
        const n: usize = slot.tree.len;
        if (n == 0) return VerifyError.EmptyTree;
        const end = std.math.add(usize, slot.row_offset, n) catch return VerifyError.InvalidShape;
        if (end > packed_target_argmax.len) return VerifyError.InvalidShape;

        const vr = try verifyGreedyWithOptions(
            slot.tree,
            packed_target_argmax[slot.row_offset..end],
            .{ .eos_tokens = eos_tokens, .max_emit_tokens = slot.max_emit_tokens },
        );
        out.results[i] = vr;
        out.slot_ids[i] = slot.slot_id;
        out.total_accepted_drafts += vr.draftAcceptedCount();
        out.total_emitted_tokens += vr.emitted_len;
    }
    return out;
}

/// Batched stochastic verification (precomputed target child probs + fallbacks) over `B = 1..64` slots.
pub fn verifyBatchStochasticPrecomputed(
    slots: []const BatchVerifySlot,
    packed_target_child_probs: []const f32,
    packed_fallback_tokens: []const i32,
    eos_tokens: []const i32,
) VerifyError!BatchVerifyResult {
    if (slots.len > MAX_BATCH_SLOTS) return VerifyError.BatchTooLarge;

    var out: BatchVerifyResult = .{};
    out.count = slots.len;

    for (slots, 0..) |slot, i| {
        const n: usize = slot.tree.len;
        if (n == 0) return VerifyError.EmptyTree;
        const end = std.math.add(usize, slot.row_offset, n) catch return VerifyError.InvalidShape;
        if (end > packed_target_child_probs.len or end > packed_fallback_tokens.len) {
            return VerifyError.InvalidShape;
        }

        const vr = try verifyStochasticPrecomputed(
            slot.tree,
            packed_target_child_probs[slot.row_offset..end],
            packed_fallback_tokens[slot.row_offset..end],
            null,
            slot.seed,
            .{ .eos_tokens = eos_tokens, .max_emit_tokens = slot.max_emit_tokens },
        );
        out.results[i] = vr;
        out.slot_ids[i] = slot.slot_id;
        out.total_accepted_drafts += vr.draftAcceptedCount();
        out.total_emitted_tokens += vr.emitted_len;
    }
    return out;
}

/// Batched full-vocabulary SpecInfer stochastic verification over `B = 1..64` ragged or padded slots.
pub fn verifyBatchStochasticFullVocab(
    slots: []const BatchVerifySlot,
    vocab_size: usize,
    packed_target_probs: []const f32,
    packed_draft_probs: ?[]const f32,
    eos_tokens: []const i32,
    scratch_p_cur: ?[]f32,
) VerifyError!BatchVerifyResult {
    if (slots.len > MAX_BATCH_SLOTS) return VerifyError.BatchTooLarge;
    if (vocab_size == 0) return VerifyError.EmptyVocab;

    var out: BatchVerifyResult = .{};
    out.count = slots.len;

    for (slots, 0..) |slot, i| {
        const n: usize = slot.tree.len;
        if (n == 0) return VerifyError.EmptyTree;
        const row_end = std.math.add(usize, slot.row_offset, n) catch return VerifyError.InvalidShape;
        const elem_start = std.math.mul(usize, slot.row_offset, vocab_size) catch return VerifyError.InvalidShape;
        const elem_end = std.math.mul(usize, row_end, vocab_size) catch return VerifyError.InvalidShape;
        if (elem_end > packed_target_probs.len) return VerifyError.InvalidShape;
        const dp_slice: ?[]const f32 = if (packed_draft_probs) |dp| blk: {
            if (elem_end > dp.len) return VerifyError.InvalidShape;
            break :blk dp[elem_start..elem_end];
        } else null;

        const vr = try verifyStochasticFullVocab(
            slot.tree,
            vocab_size,
            packed_target_probs[elem_start..elem_end],
            dp_slice,
            slot.seed,
            .{ .eos_tokens = eos_tokens, .max_emit_tokens = slot.max_emit_tokens },
            scratch_p_cur,
        );
        out.results[i] = vr;
        out.slot_ids[i] = slot.slot_id;
        out.total_accepted_drafts += vr.draftAcceptedCount();
        out.total_emitted_tokens += vr.emitted_len;
    }
    return out;
}
