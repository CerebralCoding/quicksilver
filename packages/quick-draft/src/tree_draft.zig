//! Speculative Tree Drafting, Causal Tree-Attention Mask Generation, and Deterministic Verification.
//!
//! Supports arbitrary draft topologies: linear chains (MTP / DFlash2), branching trees (EAGLE /
//! Medusa / Sequoia), and hybrid width-adaptive trees up to `MAX_TREE_NODES = 128`.
//! Every node carries a 128-bit `ancestor_mask` so GPU tree-verify attention masks and KV compaction
//! indices generate in O(N) with zero dynamic heap allocation on the hot decode loop.

const std = @import("std");

pub const MAX_TREE_NODES: usize = 128;

pub const TreeError = error{
    TreeFull,
    InvalidParent,
    EmptyTree,
    InvalidShape,
};

pub const TreeNode = struct {
    token_id: i32,
    /// `null` for root (node 0, the last verified token); parent index `< node_idx` otherwise.
    parent: ?u8 = null,
    depth: u8 = 0,
    draft_prob: f32 = 1.0,
    /// Bit `j` is 1 iff node `j` is an ancestor of this node (including itself).
    ancestor_mask: u128 = 0,
};

pub const SpecTree = struct {
    nodes: [MAX_TREE_NODES]TreeNode = undefined,
    len: usize = 0,

    pub fn initRoot(root_token: i32) SpecTree {
        var self: SpecTree = .{};
        self.nodes[0] = .{
            .token_id = root_token,
            .parent = null,
            .depth = 0,
            .draft_prob = 1.0,
            .ancestor_mask = @as(u128, 1) << 0,
        };
        self.len = 1;
        return self;
    }

    /// Add a draft child under `parent_idx` (must be `< self.len`, maintaining topological order).
    pub fn addChild(self: *SpecTree, parent_idx: u8, token_id: i32, draft_prob: f32) TreeError!u8 {
        if (self.len == 0) return TreeError.EmptyTree;
        if (self.len >= MAX_TREE_NODES) return TreeError.TreeFull;
        if (parent_idx >= self.len) return TreeError.InvalidParent;

        const idx: u8 = @intCast(self.len);
        const p = self.nodes[parent_idx];
        self.nodes[idx] = .{
            .token_id = token_id,
            .parent = parent_idx,
            .depth = p.depth + 1,
            .draft_prob = draft_prob,
            .ancestor_mask = p.ancestor_mask | (@as(u128, 1) << @intCast(idx)),
        };
        self.len += 1;
        return idx;
    }

    /// Build a simple linear draft chain `root -> draft[0] -> draft[1] -> ...` (MTP / DFlash2).
    pub fn fromLinearDraft(root_token: i32, draft_tokens: []const i32) TreeError!SpecTree {
        var t = initRoot(root_token);
        var cur: u8 = 0;
        for (draft_tokens) |tok| {
            cur = try t.addChild(cur, tok, 1.0);
        }
        return t;
    }

    pub fn slice(self: *const SpecTree) []const TreeNode {
        return self.nodes[0..self.len];
    }

    /// Fill `out_tokens[0..len]` and logical RoPE `out_positions[0..len]` starting at `base_pos`.
    pub fn fillTokenAndPositions(
        self: *const SpecTree,
        base_pos: i32,
        out_tokens: []i32,
        out_positions: []i32,
    ) TreeError!usize {
        if (self.len == 0) return TreeError.EmptyTree;
        if (out_tokens.len < self.len or out_positions.len < self.len) return TreeError.InvalidShape;
        for (0..self.len) |i| {
            out_tokens[i] = self.nodes[i].token_id;
            out_positions[i] = std.math.add(i32, base_pos, @as(i32, self.nodes[i].depth)) catch return TreeError.InvalidShape;
        }
        return self.len;
    }

    /// Fill row-major `[N, N]` boolean tree-attention mask (`mask[i * N + j] == 1` iff node `j`
    /// is visible to query node `i`, i.e., `j` is an ancestor of `i` or `j == i`).
    pub fn buildTreeAttentionMask(self: *const SpecTree, out_mask_u8: []u8) TreeError!void {
        const n = self.len;
        if (n == 0) return TreeError.EmptyTree;
        if (n > MAX_TREE_NODES or out_mask_u8.len < n * n) return TreeError.InvalidShape;
        for (0..n) |i| {
            const am = self.nodes[i].ancestor_mask;
            const row = out_mask_u8[i * n .. (i + 1) * n];
            for (0..n) |j| {
                row[j] = if ((am & (@as(u128, 1) << @intCast(j))) != 0) 1 else 0;
            }
        }
    }
};

pub const VerifyResult = struct {
    /// Accepted node indices along the winning path (starting with root `0`, length `accepted_nodes_len`).
    /// Use these indices to compact newly appended KV slots in-place!
    accepted_nodes: [MAX_TREE_NODES]u8 = @splat(0),
    accepted_nodes_len: usize = 0,
    /// Emitted tokens for this round (accepted draft tokens + 1 guaranteed bonus/correction token).
    emitted_tokens: [MAX_TREE_NODES]i32 = @splat(0),
    emitted_len: usize = 0,

    pub fn acceptedNodes(self: *const VerifyResult) []const u8 {
        return self.accepted_nodes[0..self.accepted_nodes_len];
    }

    pub fn emittedTokens(self: *const VerifyResult) []const i32 {
        return self.emitted_tokens[0..self.emitted_len];
    }

    /// Number of draft tokens accepted (excludes the guaranteed bonus token from the target model).
    pub fn draftAcceptedCount(self: *const VerifyResult) usize {
        return if (self.emitted_len > 0) self.emitted_len - 1 else 0;
    }
};

/// Deterministic greedy verification of a `SpecTree`:
/// `target_argmax[i]` is the target model's greedy next-token prediction after node `i`.
/// Walks from root `0`, advancing to the lowest-index child whose `token_id == target_argmax[cur]`
/// until no child matches, then appends `target_argmax[cur]` as the bonus/correction token.
pub fn verifyGreedy(tree: *const SpecTree, target_argmax: []const i32) TreeError!VerifyResult {
    if (tree.len == 0) return TreeError.EmptyTree;
    if (target_argmax.len < tree.len) return TreeError.InvalidShape;

    var res: VerifyResult = .{};
    var cur: u8 = 0;
    res.accepted_nodes[0] = 0;
    res.accepted_nodes_len = 1;

    while (true) {
        const want_tok = target_argmax[cur];
        var matched_child: ?u8 = null;
        for (cur + 1..tree.len) |ci| {
            const node = tree.nodes[ci];
            if (node.parent == cur and node.token_id == want_tok) {
                matched_child = @intCast(ci);
                break;
            }
        }
        if (matched_child) |child| {
            res.emitted_tokens[res.emitted_len] = want_tok;
            res.emitted_len += 1;
            res.accepted_nodes[res.accepted_nodes_len] = child;
            res.accepted_nodes_len += 1;
            cur = child;
        } else {
            // Guaranteed bonus / correction token from target model at deepest matched node.
            res.emitted_tokens[res.emitted_len] = want_tok;
            res.emitted_len += 1;
            break;
        }
    }
    return res;
}

/// Deterministic speculative (stochastic) tree verification using SpecInfer sequential
/// rejection sampling with pre-drawn uniform numbers `u_draws[0..tree.len]` in `[0, 1)`:
/// - `target_child_prob[child]` = target probability `p_target(child.token_id | parent)` conditioned
///   on prior siblings having been rejected (for linear chains or mutually-disjoint token siblings,
///   this is the standard Leviathan/Chen `p_target(token | parent)`).
/// - `fallback_tokens[node]` = token sampled from residual distribution `norm(max(0, p_target - p_draft))`
///   at `node` when no child is accepted.
pub fn verifySpeculative(
    tree: *const SpecTree,
    target_child_prob: []const f32,
    fallback_tokens: []const i32,
    u_draws: []const f32,
) TreeError!VerifyResult {
    if (tree.len == 0) return TreeError.EmptyTree;
    if (target_child_prob.len < tree.len or fallback_tokens.len < tree.len or u_draws.len < tree.len) {
        return TreeError.InvalidShape;
    }

    var res: VerifyResult = .{};
    var cur: u8 = 0;
    res.accepted_nodes[0] = 0;
    res.accepted_nodes_len = 1;

    while (true) {
        var accepted_child: ?u8 = null;
        for (cur + 1..tree.len) |ci| {
            const node = tree.nodes[ci];
            if (node.parent != cur) continue;
            const raw_q = if (std.math.isFinite(node.draft_prob)) node.draft_prob else 0.0;
            const raw_p = if (std.math.isFinite(target_child_prob[ci])) target_child_prob[ci] else 0.0;
            const raw_u = if (std.math.isFinite(u_draws[ci])) u_draws[ci] else 1.0;
            const q = @max(raw_q, 1e-12);
            const p = @max(raw_p, 0.0);
            const accept_prob = @min(1.0, p / q);
            if (raw_u < accept_prob) {
                accepted_child = @intCast(ci);
                break;
            }
        }
        if (accepted_child) |child| {
            res.emitted_tokens[res.emitted_len] = tree.nodes[child].token_id;
            res.emitted_len += 1;
            res.accepted_nodes[res.accepted_nodes_len] = child;
            res.accepted_nodes_len += 1;
            cur = child;
        } else {
            res.emitted_tokens[res.emitted_len] = fallback_tokens[cur];
            res.emitted_len += 1;
            break;
        }
    }
    return res;
}
