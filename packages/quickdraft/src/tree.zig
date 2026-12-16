//! Speculative Tree Representation & Topology (`TreeDraft`).
//!
//! Supports arbitrary draft topologies — linear chains (DFlash2 / MTP / PLD),
//! branching trees (Splash-Tree / EAGLE / Medusa / Sequoia), and hybrid width-adaptive
//! trees up to `MAX_TREE_NODES = 512`.
//!
//! Design invariants:
//! - Zero dynamic heap allocation on hot paths (fixed-size node and 512-bit ancestor bitsets).
//! - Deterministic topological ordering: parents always precede children (`parent < idx`).
//! - Preorder flattening places the highest-probability path on consecutive indices so
//!   accepting the likeliest branch requires zero KV-cache row compaction.
//! - Bit-exact causal tree attention masks (`u8`, `bool`, packed `u64` bitset, additive `f32`).

const std = @import("std");

pub const MAX_TREE_NODES: usize = 512;
pub const ANCESTOR_WORDS: usize = MAX_TREE_NODES / 64; // 8 x u64 = 512 bits
pub const NO_PARENT: u16 = 0xFFFF;

pub const TreeError = error{
    TreeFull,
    InvalidParent,
    EmptyTree,
    InvalidShape,
    CycleDetected,
    DisconnectedTree,
    IndexOutOfBounds,
};

pub const TreeNode = struct {
    token_id: i32 = 0,
    /// `null` for root (node 0, the anchor / last verified token); parent index `< node_idx` otherwise.
    parent: ?u16 = null,
    /// Depth from root (`0` for root, `parent.depth + 1` for children).
    depth: u16 = 0,
    /// Conditional draft probability `q(token_id | parent)` in `[0, 1]`.
    draft_prob: f32 = 1.0,
    /// Cumulative path log-probability (used for best-first ordering and tie-breaking).
    log_prob: f32 = 0.0,
    /// 512-bit ancestor bitset: bit `j` is 1 iff node `j` is an ancestor of this node (including itself).
    ancestor_bits: [ANCESTOR_WORDS]u64 = @splat(0),

    pub inline fn hasAncestor(self: *const TreeNode, idx: u16) bool {
        if (idx >= MAX_TREE_NODES) return false;
        const word = @as(usize, idx) >> 6;
        const bit: u6 = @intCast(idx & 63);
        return (self.ancestor_bits[word] & (@as(u64, 1) << bit)) != 0;
    }

    inline fn setAncestorBit(self: *TreeNode, idx: u16) void {
        const word = @as(usize, idx) >> 6;
        const bit: u6 = @intCast(idx & 63);
        self.ancestor_bits[word] |= (@as(u64, 1) << bit);
    }
};

/// Result of resolving the longest accepted path + guaranteed bonus token on a `TreeDraft`.
pub const ResolvedPath = struct {
    /// Accepted node indices along the winning path, starting with root `0`.
    accepted_nodes: [MAX_TREE_NODES]u16 = @splat(0),
    accepted_nodes_len: usize = 0,
    /// Emitted tokens: accepted draft tokens followed by 1 guaranteed bonus/correction token.
    emitted_tokens: [MAX_TREE_NODES]i32 = @splat(0),
    emitted_len: usize = 0,
    /// Terminal node index in the tree where verification stopped.
    terminal_node: u16 = 0,
    /// Guaranteed bonus / correction token predicted by the target model after `terminal_node`.
    bonus_token: i32 = 0,
    /// True if the winning path does not match consecutive indices `0, 1, ..., k`.
    kv_compact_needed: bool = false,
    /// True if verification terminated on an EOS token.
    stopped_on_eos: bool = false,

    pub fn acceptedNodes(self: *const ResolvedPath) []const u16 {
        return self.accepted_nodes[0..self.accepted_nodes_len];
    }

    pub fn emittedTokens(self: *const ResolvedPath) []const i32 {
        return self.emitted_tokens[0..self.emitted_len];
    }

    /// Number of accepted draft tokens (excludes the guaranteed bonus/correction token).
    pub fn draftAcceptedCount(self: *const ResolvedPath) usize {
        return if (self.emitted_len > 0) self.emitted_len - 1 else 0;
    }

    /// Number of KV rows to commit (root + accepted draft tokens).
    pub fn kvCommitLen(self: *const ResolvedPath) usize {
        return self.accepted_nodes_len;
    }
};

fn sanitizeProb(p: f32) f32 {
    if (!std.math.isFinite(p)) return 0.0;
    return std.math.clamp(p, 0.0, 1.0);
}

fn isEosToken(tok: i32, eos_tokens: []const i32) bool {
    for (eos_tokens) |e| {
        if (tok == e) return true;
    }
    return false;
}

pub const TreeDraft = struct {
    nodes: [MAX_TREE_NODES]TreeNode = undefined,
    len: u16 = 0,
    max_depth: u16 = 0,

    pub fn initRoot(root_token: i32) TreeDraft {
        return initRootWithProb(root_token, 1.0);
    }

    pub fn initRootWithProb(root_token: i32, draft_prob: f32) TreeDraft {
        var self: TreeDraft = .{};
        self.resetWithProb(root_token, draft_prob);
        return self;
    }

    pub fn reset(self: *TreeDraft, root_token: i32) void {
        self.resetWithProb(root_token, 1.0);
    }

    pub fn resetWithProb(self: *TreeDraft, root_token: i32, draft_prob: f32) void {
        var root = TreeNode{
            .token_id = root_token,
            .parent = null,
            .depth = 0,
            .draft_prob = sanitizeProb(draft_prob),
            .log_prob = 0.0,
            .ancestor_bits = @splat(0),
        };
        root.setAncestorBit(0);
        self.nodes[0] = root;
        self.len = 1;
        self.max_depth = 0;
    }

    /// Add a draft child under `parent_idx` (`< self.len`, maintaining topological order).
    pub fn addChild(self: *TreeDraft, parent_idx: u16, token_id: i32, draft_prob: f32) TreeError!u16 {
        if (self.len == 0) return TreeError.EmptyTree;
        if (parent_idx >= self.len) return TreeError.InvalidParent;
        const p_clean = sanitizeProb(draft_prob);
        const step_lp: f32 = if (p_clean > 1e-12) @log(p_clean) else -27.631021;
        const cum_lp = self.nodes[parent_idx].log_prob + step_lp;
        return self.addChildWithScore(parent_idx, token_id, p_clean, cum_lp);
    }

    /// Add a draft child with an explicit cumulative log-probability score.
    pub fn addChildWithScore(
        self: *TreeDraft,
        parent_idx: u16,
        token_id: i32,
        draft_prob: f32,
        log_prob: f32,
    ) TreeError!u16 {
        if (self.len == 0) return TreeError.EmptyTree;
        if (self.len >= MAX_TREE_NODES) return TreeError.TreeFull;
        if (parent_idx >= self.len) return TreeError.InvalidParent;

        const idx: u16 = self.len;
        const parent_node = self.nodes[parent_idx];
        const next_depth = std.math.add(u16, parent_node.depth, 1) catch return TreeError.InvalidShape;

        var node = TreeNode{
            .token_id = token_id,
            .parent = parent_idx,
            .depth = next_depth,
            .draft_prob = sanitizeProb(draft_prob),
            .log_prob = if (std.math.isFinite(log_prob)) log_prob else -1e9,
            .ancestor_bits = parent_node.ancestor_bits,
        };
        node.setAncestorBit(idx);

        self.nodes[idx] = node;
        self.len += 1;
        if (next_depth > self.max_depth) self.max_depth = next_depth;
        return idx;
    }

    /// Build a linear draft chain `root -> draft[0] -> draft[1] -> ...` (DFlash2 / MTP / PLD).
    pub fn fromLinearDraft(root_token: i32, draft_tokens: []const i32) TreeError!TreeDraft {
        if (draft_tokens.len + 1 > MAX_TREE_NODES) return TreeError.TreeFull;
        var tree = initRoot(root_token);
        var cur: u16 = 0;
        for (draft_tokens) |tok| {
            cur = try tree.addChild(cur, tok, 1.0);
        }
        return tree;
    }

    /// Build a linear draft chain with per-draft conditional probabilities.
    pub fn fromLinearDraftProbs(
        root_token: i32,
        draft_tokens: []const i32,
        draft_probs: []const f32,
    ) TreeError!TreeDraft {
        if (draft_tokens.len != draft_probs.len) return TreeError.InvalidShape;
        if (draft_tokens.len + 1 > MAX_TREE_NODES) return TreeError.TreeFull;
        var tree = initRoot(root_token);
        var cur: u16 = 0;
        for (draft_tokens, draft_probs) |tok, prob| {
            cur = try tree.addChild(cur, tok, prob);
        }
        return tree;
    }

    /// Build a topologically flattened `TreeDraft` from arbitrary parent-pointer arrays.
    ///
    /// - `parents[i] < 0` designates the root (must be unique).
    /// - `parents[i] >= 0` must be `< tokens.len` and acyclic; every node must be reachable from root.
    /// - Performs deterministic BFS topological flattening (lowest original index wins ties)
    ///   so parents strictly precede children regardless of input order.
    pub fn fromParentPointers(
        tokens: []const i32,
        parents: []const i32,
        draft_probs: ?[]const f32,
    ) TreeError!TreeDraft {
        return fromParentPointersWithMap(tokens, parents, draft_probs, null, null);
    }

    pub fn fromParentPointersWithMap(
        tokens: []const i32,
        parents: []const i32,
        draft_probs: ?[]const f32,
        out_old_to_new: ?[]u16,
        out_new_to_old: ?[]u16,
    ) TreeError!TreeDraft {
        const n = tokens.len;
        if (n == 0) return TreeError.EmptyTree;
        if (n > MAX_TREE_NODES) return TreeError.TreeFull;
        if (parents.len != n) return TreeError.InvalidShape;
        if (draft_probs) |dp| {
            if (dp.len != n) return TreeError.InvalidShape;
        }
        if (out_old_to_new) |m| {
            if (m.len < n) return TreeError.InvalidShape;
        }
        if (out_new_to_old) |m| {
            if (m.len < n) return TreeError.InvalidShape;
        }

        // 1. Validate parent indices and locate unique root.
        var root_old: ?usize = null;
        for (parents, 0..) |p, i| {
            if (p < 0) {
                if (root_old != null) return TreeError.InvalidParent;
                root_old = i;
            } else {
                const pu: usize = @intCast(p);
                if (pu >= n or pu == i) return TreeError.InvalidParent;
            }
        }
        const root_idx = root_old orelse return TreeError.CycleDetected;

        // 2. Deterministic BFS from root (scanning children in ascending old-index order).
        var old_to_new: [MAX_TREE_NODES]u16 = @splat(NO_PARENT);
        var new_to_old: [MAX_TREE_NODES]u16 = @splat(0);
        var visited: [MAX_TREE_NODES]bool = @splat(false);

        const root_prob: f32 = if (draft_probs) |dp| dp[root_idx] else 1.0;
        var tree = initRootWithProb(tokens[root_idx], root_prob);
        old_to_new[root_idx] = 0;
        new_to_old[0] = @intCast(root_idx);
        visited[root_idx] = true;

        var queue_head: usize = 0;
        while (queue_head < tree.len) : (queue_head += 1) {
            const cur_old: i32 = @intCast(new_to_old[queue_head]);
            const cur_new: u16 = @intCast(queue_head);
            for (0..n) |cand| {
                if (parents[cand] == cur_old) {
                    if (visited[cand]) return TreeError.CycleDetected;
                    visited[cand] = true;
                    const prob: f32 = if (draft_probs) |dp| dp[cand] else 1.0;
                    const new_idx = try tree.addChild(cur_new, tokens[cand], prob);
                    old_to_new[cand] = new_idx;
                    new_to_old[new_idx] = @intCast(cand);
                }
            }
        }

        if (tree.len != n) {
            // Unreached nodes indicate either a cycle or a disconnected component.
            for (0..n) |i| {
                if (!visited[i]) {
                    // Check whether following parent pointers hits a cycle.
                    var slow = i;
                    var fast = i;
                    var steps: usize = 0;
                    while (steps < n) : (steps += 1) {
                        const ps = parents[slow];
                        if (ps < 0) break;
                        slow = @intCast(ps);
                        const pf1 = parents[fast];
                        if (pf1 < 0) break;
                        const pf2 = parents[@intCast(pf1)];
                        if (pf2 < 0) break;
                        fast = @intCast(pf2);
                        if (slow == fast) return TreeError.CycleDetected;
                    }
                    return TreeError.DisconnectedTree;
                }
            }
            return TreeError.DisconnectedTree;
        }

        if (out_old_to_new) |dst| @memcpy(dst[0..n], old_to_new[0..n]);
        if (out_new_to_old) |dst| @memcpy(dst[0..n], new_to_old[0..n]);
        return tree;
    }

    /// Renumber nodes in deterministic depth-first preorder, ordering each node's children
    /// by descending `log_prob` (tie-broken by descending `draft_prob`, then lowest old index).
    /// This places the highest-probability branch on consecutive rows `0, 1, 2, ...`,
    /// minimizing KV-cache row compaction on the common path.
    pub fn preorderFlatten(self: *const TreeDraft, out_new_to_old: ?[]u16) TreeError!TreeDraft {
        const n: usize = self.len;
        if (n == 0) return TreeError.EmptyTree;
        if (out_new_to_old) |m| {
            if (m.len < n) return TreeError.InvalidShape;
        }

        var stack: [MAX_TREE_NODES]u16 = undefined;
        var sp: usize = 0;
        stack[sp] = 0;
        sp += 1;

        var old_to_new: [MAX_TREE_NODES]u16 = @splat(NO_PARENT);
        var new_to_old: [MAX_TREE_NODES]u16 = @splat(0);
        var out_tree: TreeDraft = .{};

        var children_buf: [MAX_TREE_NODES]u16 = undefined;

        while (sp > 0) {
            sp -= 1;
            const old_idx = stack[sp];
            const old_node = self.nodes[old_idx];

            const new_idx: u16 = if (old_node.parent) |old_p|
                try out_tree.addChildWithScore(
                    old_to_new[old_p],
                    old_node.token_id,
                    old_node.draft_prob,
                    old_node.log_prob,
                )
            else blk: {
                out_tree.resetWithProb(old_node.token_id, old_node.draft_prob);
                out_tree.nodes[0].log_prob = old_node.log_prob;
                break :blk 0;
            };

            old_to_new[old_idx] = new_idx;
            new_to_old[new_idx] = old_idx;

            // Collect direct children of `old_idx`.
            var c_len: usize = 0;
            for (@as(usize, old_idx) + 1..n) |ci| {
                if (self.nodes[ci].parent == old_idx) {
                    children_buf[c_len] = @intCast(ci);
                    c_len += 1;
                }
            }

            // Sort children in descending priority (highest log_prob, then draft_prob, then lowest idx).
            var i: usize = 1;
            while (i < c_len) : (i += 1) {
                const key = children_buf[i];
                var j: usize = i;
                while (j > 0 and childBetterThan(self, key, children_buf[j - 1])) : (j -= 1) {
                    children_buf[j] = children_buf[j - 1];
                }
                children_buf[j] = key;
            }

            // Push in reverse order onto LIFO stack so highest-priority child pops first.
            var k: usize = c_len;
            while (k > 0) {
                k -= 1;
                stack[sp] = children_buf[k];
                sp += 1;
            }
        }

        if (out_new_to_old) |dst| @memcpy(dst[0..n], new_to_old[0..n]);
        return out_tree;
    }

    fn childBetterThan(self: *const TreeDraft, a: u16, b: u16) bool {
        const na = self.nodes[a];
        const nb = self.nodes[b];
        if (na.log_prob != nb.log_prob) return na.log_prob > nb.log_prob;
        if (na.draft_prob != nb.draft_prob) return na.draft_prob > nb.draft_prob;
        return a < b;
    }

    pub fn slice(self: *const TreeDraft) []const TreeNode {
        return self.nodes[0..self.len];
    }

    pub inline fn isAncestor(self: *const TreeDraft, ancestor_idx: u16, node_idx: u16) bool {
        if (ancestor_idx >= self.len or node_idx >= self.len) return false;
        return self.nodes[node_idx].hasAncestor(ancestor_idx);
    }

    /// Fill `out_tokens[0..len]` and logical RoPE `out_positions[0..len]` starting at `base_pos`.
    pub fn fillTokenAndPositions(
        self: *const TreeDraft,
        base_pos: i32,
        out_tokens: []i32,
        out_positions: []i32,
    ) TreeError!usize {
        const n: usize = self.len;
        if (n == 0) return TreeError.EmptyTree;
        if (out_tokens.len < n or out_positions.len < n) return TreeError.InvalidShape;
        for (0..n) |i| {
            out_tokens[i] = self.nodes[i].token_id;
            out_positions[i] = std.math.add(i32, base_pos, @as(i32, self.nodes[i].depth)) catch return TreeError.InvalidShape;
        }
        return n;
    }

    /// Export depth offsets and signed parent indices (`-1` for root).
    pub fn fillDepthAndParentArrays(
        self: *const TreeDraft,
        out_depths: []u16,
        out_parents: []i32,
    ) TreeError!usize {
        const n: usize = self.len;
        if (n == 0) return TreeError.EmptyTree;
        if (out_depths.len < n or out_parents.len < n) return TreeError.InvalidShape;
        for (0..n) |i| {
            out_depths[i] = self.nodes[i].depth;
            out_parents[i] = if (self.nodes[i].parent) |p| @as(i32, p) else -1;
        }
        return n;
    }

    /// Fill row-major `[N, N]` `u8` causal tree-attention mask (`1` visible, `0` masked).
    pub fn buildCausalMaskU8(self: *const TreeDraft, out_mask_u8: []u8) TreeError!void {
        const n: usize = self.len;
        if (n == 0) return TreeError.EmptyTree;
        if (out_mask_u8.len < n * n) return TreeError.InvalidShape;
        for (0..n) |i| {
            const node = &self.nodes[i];
            const row = out_mask_u8[i * n .. (i + 1) * n];
            for (0..n) |j| {
                row[j] = if (node.hasAncestor(@intCast(j))) 1 else 0;
            }
        }
    }

    /// Fill row-major `[N, N]` `bool` causal tree-attention mask.
    pub fn buildCausalMaskBool(self: *const TreeDraft, out_mask_bool: []bool) TreeError!void {
        const n: usize = self.len;
        if (n == 0) return TreeError.EmptyTree;
        if (out_mask_bool.len < n * n) return TreeError.InvalidShape;
        for (0..n) |i| {
            const node = &self.nodes[i];
            const row = out_mask_bool[i * n .. (i + 1) * n];
            for (0..n) |j| {
                row[j] = node.hasAncestor(@intCast(j));
            }
        }
    }

    /// Fill packed bitset causal tree-attention mask `[N, words_per_row]`,
    /// where `words_per_row >= (N + 63) / 64`.
    pub fn buildCausalMaskBitset(
        self: *const TreeDraft,
        out_words: []u64,
        words_per_row: usize,
    ) TreeError!void {
        const n: usize = self.len;
        if (n == 0) return TreeError.EmptyTree;
        const min_words = (n + 63) / 64;
        if (words_per_row < min_words or out_words.len < n * words_per_row) {
            return TreeError.InvalidShape;
        }
        for (0..n) |i| {
            const row = out_words[i * words_per_row .. (i + 1) * words_per_row];
            @memset(row, 0);
            const copy_words = @min(words_per_row, ANCESTOR_WORDS);
            @memcpy(row[0..copy_words], self.nodes[i].ancestor_bits[0..copy_words]);
        }
    }

    /// Fill row-major `[N, N]` additive `f32` attention bias (`0.0` visible, `masked_value` hidden).
    pub fn buildCausalMaskAdditiveF32(
        self: *const TreeDraft,
        out_mask_f32: []f32,
        masked_value: f32,
    ) TreeError!void {
        const n: usize = self.len;
        if (n == 0) return TreeError.EmptyTree;
        if (out_mask_f32.len < n * n) return TreeError.InvalidShape;
        for (0..n) |i| {
            const node = &self.nodes[i];
            const row = out_mask_f32[i * n .. (i + 1) * n];
            for (0..n) |j| {
                row[j] = if (node.hasAncestor(@intCast(j))) 0.0 else masked_value;
            }
        }
    }

    /// Fill `[N, stride]` ancestor path table (`stride >= max_depth + 1`), matching GDN/tree-attn kernels:
    /// `out_paths[r * stride + d]` is the ancestor node index of `r` at depth `d` (0 for unused cols > depth[r]).
    pub fn buildAncestorPaths(self: *const TreeDraft, out_paths: []i32, stride: usize) TreeError!void {
        const n: usize = self.len;
        if (n == 0) return TreeError.EmptyTree;
        const req_stride = @as(usize, self.max_depth) + 1;
        if (stride < req_stride or out_paths.len < n * stride) return TreeError.InvalidShape;

        @memset(out_paths[0 .. n * stride], 0);
        for (0..n) |r| {
            var cur: ?u16 = @intCast(r);
            while (cur) |idx| {
                const d: usize = self.nodes[idx].depth;
                out_paths[r * stride + d] = @intCast(idx);
                cur = self.nodes[idx].parent;
            }
        }
    }

    /// Extract root-to-`leaf_idx` node indices in root-first order into `out_nodes`.
    pub fn extractPath(self: *const TreeDraft, leaf_idx: u16, out_nodes: []u16) TreeError!usize {
        if (self.len == 0) return TreeError.EmptyTree;
        if (leaf_idx >= self.len) return TreeError.IndexOutOfBounds;
        const path_len: usize = @as(usize, self.nodes[leaf_idx].depth) + 1;
        if (out_nodes.len < path_len) return TreeError.InvalidShape;

        var cur: ?u16 = leaf_idx;
        var pos: usize = path_len;
        while (cur) |idx| {
            pos -= 1;
            out_nodes[pos] = idx;
            cur = self.nodes[idx].parent;
        }
        return path_len;
    }

    /// Extract root-to-`leaf_idx` token IDs in root-first order into `out_tokens`.
    pub fn extractPathTokens(self: *const TreeDraft, leaf_idx: u16, out_tokens: []i32) TreeError!usize {
        var node_buf: [MAX_TREE_NODES]u16 = undefined;
        const path_len = try self.extractPath(leaf_idx, &node_buf);
        if (out_tokens.len < path_len) return TreeError.InvalidShape;
        for (0..path_len) |i| {
            out_tokens[i] = self.nodes[node_buf[i]].token_id;
        }
        return path_len;
    }

    /// Resolve the longest contiguous root-anchored accepted path given a per-node acceptance mask
    /// `accepted_mask[0..len]` and per-node bonus tokens `bonus_tokens[0..len]`.
    ///
    /// Rules:
    /// - Root (node 0) is always anchored (even if `accepted_mask[0]` is false).
    /// - A non-root node `i` is reachable-accepted iff its parent is reachable-accepted AND
    ///   `accepted_mask[i]` is true AND its parent did not already emit an EOS token.
    /// - Deterministic tie-break among deepest accepted paths:
    ///   1. Greatest `depth`
    ///   2. Highest cumulative `log_prob`
    ///   3. Lowest terminal node index
    /// - Appends `bonus_tokens[terminal_node]` as the guaranteed bonus/correction token.
    pub fn resolveLongestAcceptedPath(
        self: *const TreeDraft,
        accepted_mask: []const bool,
        bonus_tokens: []const i32,
        eos_tokens: []const i32,
    ) TreeError!ResolvedPath {
        const n: usize = self.len;
        if (n == 0) return TreeError.EmptyTree;
        if (accepted_mask.len < n or bonus_tokens.len < n) return TreeError.InvalidShape;

        var reachable: [MAX_TREE_NODES]bool = @splat(false);
        reachable[0] = true;

        var best_leaf: u16 = 0;
        var best_depth: u16 = 0;
        var best_lp: f32 = self.nodes[0].log_prob;

        // Topological invariant (`parent < i`) guarantees parents are evaluated first.
        for (1..n) |i| {
            const node = self.nodes[i];
            const p = node.parent orelse continue;
            if (!reachable[p]) continue;
            // Never walk past an already-accepted EOS draft token.
            if (p != 0 and isEosToken(self.nodes[p].token_id, eos_tokens)) continue;
            if (!accepted_mask[i]) continue;

            reachable[i] = true;
            const better = (node.depth > best_depth) or
                (node.depth == best_depth and node.log_prob > best_lp);
            if (better) {
                best_depth = node.depth;
                best_lp = node.log_prob;
                best_leaf = @intCast(i);
            }
        }

        var res: ResolvedPath = .{};
        const path_len = try self.extractPath(best_leaf, &res.accepted_nodes);
        res.accepted_nodes_len = path_len;
        res.terminal_node = best_leaf;

        var compact = false;
        for (0..path_len) |j| {
            if (res.accepted_nodes[j] != @as(u16, @intCast(j))) compact = true;
        }
        res.kv_compact_needed = compact;

        // Emitted tokens: accepted draft tokens (`path[1..path_len]`) + bonus token (unless last accepted was EOS).
        var emit_idx: usize = 0;
        var hit_eos = false;
        for (1..path_len) |j| {
            const tok = self.nodes[res.accepted_nodes[j]].token_id;
            res.emitted_tokens[emit_idx] = tok;
            emit_idx += 1;
            if (isEosToken(tok, eos_tokens)) {
                hit_eos = true;
                break;
            }
        }

        const bonus = bonus_tokens[best_leaf];
        res.bonus_token = bonus;
        if (!hit_eos) {
            if (emit_idx < MAX_TREE_NODES) {
                res.emitted_tokens[emit_idx] = bonus;
                emit_idx += 1;
            }
            if (isEosToken(bonus, eos_tokens)) hit_eos = true;
        }
        res.emitted_len = emit_idx;
        res.stopped_on_eos = hit_eos;
        return res;
    }
};
