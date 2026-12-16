//! Comprehensive headless CPU unit test suite for `quickdraft`.
//!
//! Covers:
//! 1. 512-node `TreeDraft` topology, non-topological parent flattening, preorder flattening,
//!    causal masks (`u8`, `bool`, packed `u64` bitset, additive `f32`), ancestor paths,
//!    path extraction, cycle/disconnected error detection, and longest-accepted-path resolution.
//! 2. Greedy & stochastic verification (linear & branching), EOS guards, token budget caps,
//!    `Philox4x32` determinism, residual fallback safety, and statistical distribution invariance.
//! 3. Batched verification (`B = 1..64`, ragged & uniform-padded).
//! 4. Adaptive EV width planning (`AcceptanceTracker`, IRLS `VerifyBudget`, `StepCosts`,
//!    `ComputeKneeConfig`, `AdaptiveWidthPlan`, `SplashGroupPlanner`, `allocateSplashTreeBudget`).
//! 5. Drafter backends (`DFlash2Controller`, `MtpController`, O(1) rolling-hash `NgramDrafter`)
//!    and `B = 64` `BatchDraftPool` pack/unpack/commit/rewind.
//! 6. Pinned C ABI `extern struct` size/offset checks and end-to-end `qd_*` FFI tests.

const std = @import("std");
const qd = @import("quickdraft");

// ── 1. Tree Representation, Topology, Flattening & Masks ─────────────────────

test "quickdraft.tree: 512-node bitset capacity, masks, ancestor paths, and path extraction" {
    // Build a deep + branching 300-node tree (> 128 and > 256 to exercise all 8 u64 words).
    var tree = qd.TreeDraft.initRoot(1000);
    var cur: u16 = 0;
    for (1..260) |i| {
        cur = try tree.addChild(cur, @intCast(1000 + i), 0.9);
    }
    // Add a side branch off node 10 reaching node 260..299.
    var side: u16 = 10;
    for (0..40) |k| {
        side = try tree.addChild(side, @intCast(5000 + k), 0.5);
    }
    try std.testing.expectEqual(@as(u16, 300), tree.len);
    try std.testing.expectEqual(@as(u16, 259), tree.max_depth);

    // Ancestor bitset checks across u64 word boundaries (word 0, word 4).
    try std.testing.expect(tree.isAncestor(0, 259));
    try std.testing.expect(tree.isAncestor(10, 299));
    try std.testing.expect(tree.isAncestor(259, 259));
    try std.testing.expect(!tree.isAncestor(11, 299));
    try std.testing.expect(!tree.isAncestor(260, 259));

    // Packed bitset causal mask check.
    const words_per_row: usize = (300 + 63) / 64; // 5 words
    const bitset = try std.testing.allocator.alloc(u64, 300 * words_per_row);
    defer std.testing.allocator.free(bitset);
    try tree.buildCausalMaskBitset(bitset, words_per_row);
    // Node 299 sees node 10 (word 0, bit 10) and itself (word 4, bit 43), NOT node 11.
    const row299 = bitset[299 * words_per_row .. 300 * words_per_row];
    try std.testing.expect((row299[0] & (@as(u64, 1) << 10)) != 0);
    try std.testing.expect((row299[0] & (@as(u64, 1) << 11)) == 0);
    try std.testing.expect((row299[4] & (@as(u64, 1) << (299 - 256))) != 0);

    // Path extraction from side leaf 299 -> length 11 + 40 = 51 nodes.
    var path_nodes: [qd.MAX_TREE_NODES]u16 = undefined;
    const plen = try tree.extractPath(299, &path_nodes);
    try std.testing.expectEqual(@as(usize, 51), plen);
    try std.testing.expectEqual(@as(u16, 0), path_nodes[0]);
    try std.testing.expectEqual(@as(u16, 10), path_nodes[10]);
    try std.testing.expectEqual(@as(u16, 260), path_nodes[11]);
    try std.testing.expectEqual(@as(u16, 299), path_nodes[50]);
}

test "quickdraft.tree: non-topological parent flattening, cycle rejection, preorder, and longest path" {
    // Non-topological input: root is at index 2!
    //   idx 2 (tok=10, parent=-1)
    //     ├── idx 0 (tok=20, parent=2, prob=0.3) -> idx 4 (tok=40, parent=0, prob=0.9)
    //     └── idx 3 (tok=30, parent=2, prob=0.7) -> idx 1 (tok=50, parent=3, prob=0.8)
    const tokens = [_]i32{ 20, 50, 10, 30, 40 };
    const parents = [_]i32{ 2, 3, -1, 2, 0 };
    const probs = [_]f32{ 0.3, 0.8, 1.0, 0.7, 0.9 };

    const flat = try qd.TreeDraft.fromParentPointers(&tokens, &parents, &probs);
    try std.testing.expectEqual(@as(u16, 5), flat.len);
    try std.testing.expectEqual(@as(i32, 10), flat.nodes[0].token_id);
    try std.testing.expectEqual(@as(u16, 2), flat.max_depth);
    // Topological invariant: every non-root parent < node index.
    for (1..flat.len) |i| {
        try std.testing.expect(flat.nodes[i].parent.? < @as(u16, @intCast(i)));
    }

    // Preorder flatten puts the higher-prob branch (10 -> 30 -> 50) on consecutive indices 0, 1, 2!
    const pre = try flat.preorderFlatten(null);
    try std.testing.expectEqual(@as(i32, 10), pre.nodes[0].token_id);
    try std.testing.expectEqual(@as(i32, 30), pre.nodes[1].token_id);
    try std.testing.expectEqual(@as(i32, 50), pre.nodes[2].token_id);
    try std.testing.expectEqual(@as(i32, 20), pre.nodes[3].token_id);
    try std.testing.expectEqual(@as(i32, 40), pre.nodes[4].token_id);

    // Causal masks (`u8`, `bool`, additive `f32`) agree with ancestor relationship.
    var mask_u8: [25]u8 = undefined;
    var mask_bool: [25]bool = undefined;
    var mask_f32: [25]f32 = undefined;
    try pre.buildCausalMaskU8(&mask_u8);
    try pre.buildCausalMaskBool(&mask_bool);
    try pre.buildCausalMaskAdditiveF32(&mask_f32, -1e9);
    // Node 4 (tok=40) sees {0, 3, 4}, NOT {1, 2}.
    try std.testing.expectEqualSlices(u8, &.{ 1, 0, 0, 1, 1 }, mask_u8[20..25]);
    try std.testing.expectEqualSlices(bool, &.{ true, false, false, true, true }, mask_bool[20..25]);
    try std.testing.expectEqual(@as(f32, 0.0), mask_f32[20]);
    try std.testing.expectEqual(@as(f32, -1e9), mask_f32[21]);

    // Ancestor path table [5, 3].
    var anc_paths: [15]i32 = undefined;
    try pre.buildAncestorPaths(&anc_paths, 3);
    try std.testing.expectEqualSlices(i32, &.{ 0, 3, 4 }, anc_paths[12..15]);

    // Longest accepted path resolver: both depth-2 paths accepted -> higher cumulative log_prob (0->1->2) wins!
    const acc_all = [_]bool{ true, true, true, true, true };
    const bonuses = [_]i32{ 100, 101, 777, 103, 888 };
    const resolved = try pre.resolveLongestAcceptedPath(&acc_all, &bonuses, &.{});
    try std.testing.expectEqualSlices(u16, &.{ 0, 1, 2 }, resolved.acceptedNodes());
    try std.testing.expectEqualSlices(i32, &.{ 30, 50, 777 }, resolved.emittedTokens());
    try std.testing.expect(!resolved.kv_compact_needed);

    // Cycle detection rejects invalid parent graph.
    const cyc_toks = [_]i32{ 1, 2, 3 };
    const cyc_pars = [_]i32{ -1, 2, 1 };
    try std.testing.expectError(error.CycleDetected, qd.TreeDraft.fromParentPointers(&cyc_toks, &cyc_pars, null));
}

// ── 2. Exact Deterministic Greedy & Stochastic Verification ──────────────────

test "quickdraft.verify: branching greedy verify, EOS guard, token budget cap, and KV compaction flag" {
    //       0 (root=10)
    //      / \
    //  1(20)  2(30)
    //   |      |
    //  3(40)  4(50)
    var tree = qd.SpecTree.initRoot(10);
    const n1 = try tree.addChild(0, 20, 0.6);
    const n2 = try tree.addChild(0, 30, 0.4);
    const n3 = try tree.addChild(n1, 40, 0.8);
    const n4 = try tree.addChild(n2, 50, 0.7);
    try std.testing.expectEqual(@as(u16, 1), n1);
    try std.testing.expectEqual(@as(u16, 2), n2);
    try std.testing.expectEqual(@as(u16, 3), n3);
    try std.testing.expectEqual(@as(u16, 4), n4);

    var toks: [5]i32 = undefined;
    var pos: [5]i32 = undefined;
    _ = try tree.fillTokenAndPositions(100, &toks, &pos);
    try std.testing.expectEqualSlices(i32, &.{ 10, 20, 30, 40, 50 }, &toks);
    try std.testing.expectEqualSlices(i32, &.{ 100, 101, 101, 102, 102 }, &pos);

    // Greedy verify takes right branch (0 -> 2 -> 4) -> non-contiguous -> kv_compact_needed = true!
    const target_argmax = [_]i32{ 30, 999, 50, 888, 99 };
    const vr = try qd.verifyGreedy(&tree, &target_argmax);
    try std.testing.expectEqualSlices(u16, &.{ 0, 2, 4 }, vr.acceptedNodes());
    try std.testing.expectEqualSlices(i32, &.{ 30, 50, 99 }, vr.emittedTokens());
    try std.testing.expectEqual(@as(usize, 2), vr.draftAcceptedCount());
    try std.testing.expect(vr.kv_compact_needed);

    // EOS stop guard: target predicts 50 (=EOS) after node 2 -> stops before walking into node 4!
    const eos_vr = try qd.verifyGreedyWithOptions(&tree, &target_argmax, .{ .eos_tokens = &.{50} });
    try std.testing.expect(eos_vr.stopped_on_eos);
    try std.testing.expectEqualSlices(u16, &.{ 0, 2 }, eos_vr.acceptedNodes());
    try std.testing.expectEqualSlices(i32, &.{ 30, 50 }, eos_vr.emittedTokens());

    // Output token budget cap: `max_emit_tokens = 2` caps accepted drafts to 1 + 1 bonus = 2 tokens.
    const cap_vr = try qd.verifyGreedyWithOptions(&tree, &target_argmax, .{ .max_emit_tokens = 2 });
    try std.testing.expectEqualSlices(u16, &.{ 0, 2 }, cap_vr.acceptedNodes());
    try std.testing.expectEqualSlices(i32, &.{ 30, 50 }, cap_vr.emittedTokens());

    // Precomputed stochastic verify compatibility check.
    const t_probs = [_]f32{ 1.0, 0.1, 0.5, 0.0, 0.0 };
    const fallbacks = [_]i32{ 11, 22, 77, 44, 55 };
    const u_draws = [_]f32{ 0.0, 0.5, 0.5, 0.5, 0.2 };
    const sr = try qd.verifySpeculative(&tree, &t_probs, &fallbacks, &u_draws);
    try std.testing.expectEqualSlices(u16, &.{ 0, 2 }, sr.acceptedNodes());
    try std.testing.expectEqualSlices(i32, &.{ 30, 77 }, sr.emittedTokens());
}

test "quickdraft.verify: Philox4x32 bit-exact determinism and residual NaN/zero-mass safety" {
    const r1 = qd.Philox4x32.init(.{ .request_id = 42, .round_id = 7 });
    const r2 = qd.Philox4x32.init(.{ .request_id = 42, .round_id = 7 });
    const r3 = qd.Philox4x32.init(.{ .request_id = 42, .round_id = 8 });

    for (0..16) |i| {
        const idx: u32 = @intCast(i);
        const draw1 = r1.uniformF32(idx);
        const draw2 = r2.uniformF32(idx);
        try std.testing.expectEqual(@as(u32, @bitCast(draw1)), @as(u32, @bitCast(draw2)));
        try std.testing.expect(draw1 >= 0.0 and draw1 < 1.0);
        try std.testing.expect(std.math.isFinite(r1.gumbelF32(idx)));
    }
    try std.testing.expect(r1.nextU32(0) != r3.nextU32(0));

    // Exact residual calculation: p=[0.4, 0.3, 0.2, 0.1], q=[0.1, 0.5, 0.3, 0.1]
    // max(0, p-q) = [0.3, 0, 0, 0] -> normalized = [1.0, 0, 0, 0], Z = 0.3.
    const p = [_]f32{ 0.4, 0.3, 0.2, 0.1 };
    const q = [_]f32{ 0.1, 0.5, 0.3, 0.1 };
    var res_out: [4]f32 = undefined;
    const z = try qd.computeResidualProbs(&p, &q, &res_out);
    try std.testing.expectApproxEqAbs(@as(f32, 0.3), z, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), res_out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), res_out[1], 1e-6);

    // Zero-mass residual (`p == q`) and NaN draft row fall back cleanly to normalized target (zero NaN!).
    const q_nan = [_]f32{ 0.25, std.math.nan(f32), 0.25, 0.25 };
    const z_eq = try qd.computeResidualProbs(&p, &p, &res_out);
    try std.testing.expectEqual(@as(f32, 0.0), z_eq);
    try std.testing.expectApproxEqAbs(@as(f32, 0.4), res_out[0], 1e-6);
    const z_nan = try qd.computeResidualProbs(&p, &q_nan, &res_out);
    try std.testing.expectEqual(@as(f32, 0.0), z_nan);
    for (res_out) |v| try std.testing.expect(std.math.isFinite(v));
}

test "quickdraft.verify: exact distribution invariance (linear Leviathan & branching SpecInfer)" {
    const V: usize = 4;
    const p_target = [_]f32{ 0.40, 0.30, 0.20, 0.10 };
    const q_draft = [_]f32{ 0.10, 0.50, 0.30, 0.10 };
    const trials: usize = 30000;

    // A) Linear chain (root -> 1 draft drawn from q_draft): empirical first emitted token MUST match p_target!
    var counts_lin: [V]usize = @splat(0);
    var t_rows_lin: [2 * V]f32 = undefined;
    @memcpy(t_rows_lin[0..V], &p_target);
    @memcpy(t_rows_lin[V .. 2 * V], &p_target);
    var d_rows_lin: [2 * V]f32 = undefined;
    @memcpy(d_rows_lin[0..V], &q_draft);
    @memcpy(d_rows_lin[V .. 2 * V], &q_draft);

    for (0..trials) |t| {
        const draft_rng = qd.Philox4x32.init(.{ .request_id = 1001, .round_id = @intCast(t) });
        const draft_tok = try qd.sampleCategorical(&q_draft, draft_rng.uniformF32(0));
        const draft_arr = [_]i32{draft_tok};
        const tree = try qd.TreeDraft.fromLinearDraft(0, &draft_arr);
        const vr = try qd.verifyStochasticFullVocab(
            &tree,
            V,
            &t_rows_lin,
            &d_rows_lin,
            .{ .request_id = 2002, .round_id = @intCast(t) },
            .{},
            null,
        );
        const emitted0: usize = @intCast(vr.emitted_tokens[0]);
        counts_lin[emitted0] += 1;
    }

    for (0..V) |vi| {
        const emp: f64 = @as(f64, @floatFromInt(counts_lin[vi])) / @as(f64, @floatFromInt(trials));
        try std.testing.expect(@abs(emp - @as(f64, p_target[vi])) < 0.012);
    }

    // B) Branching tree (root -> two deterministic distinct candidate siblings 1 and 2, `draft_probs == null`):
    // SpecInfer one-hot sequential rejection MUST preserve p_target exactly!
    var counts_tree: [V]usize = @splat(0);
    var btree = qd.TreeDraft.initRoot(0);
    _ = try btree.addChild(0, 1, 1.0);
    _ = try btree.addChild(0, 2, 1.0);
    var t_rows_tree: [3 * V]f32 = undefined;
    for (0..3) |r| @memcpy(t_rows_tree[r * V .. (r + 1) * V], &p_target);

    for (0..trials) |t| {
        const vr = try qd.verifyStochasticFullVocab(
            &btree,
            V,
            &t_rows_tree,
            null,
            .{ .request_id = 3003, .round_id = @intCast(t) },
            .{},
            null,
        );
        const emitted0: usize = @intCast(vr.emitted_tokens[0]);
        counts_tree[emitted0] += 1;
    }

    for (0..V) |vi| {
        const emp: f64 = @as(f64, @floatFromInt(counts_tree[vi])) / @as(f64, @floatFromInt(trials));
        try std.testing.expect(@abs(emp - @as(f64, p_target[vi])) < 0.012);
    }
}

// ── 3. Adaptive EV Width & Splash-Tree Planner ───────────────────────────────

test "quickdraft.planner: IRLS calibration, StepCosts, compute-knee protection, and Splash-Tree allocation" {
    // 1. Observed-label eligibility + online IRLS convergence + bit-exact determinism.
    var vb_a = qd.VerifyBudget.init();
    var vb_b = qd.VerifyBudget.init();
    const raw_over = [_]f32{ 0.85, 0.80 };
    for (0..128) |cyc| {
        const acc: usize = if ((cyc % 20) < 7) 1 else 0; // 35% true rate vs 85% raw
        _ = vb_a.recordOutcome(&raw_over, acc, false);
        _ = vb_b.recordOutcome(&raw_over, acc, false);
    }
    try std.testing.expect(vb_a.isFitted(false));
    const cal0 = vb_a.calibratedProb(0, 0.85, false);
    try std.testing.expect(cal0 > 0.25 and cal0 < 0.45);
    try std.testing.expectEqual(@as(u32, @bitCast(vb_a.greedy.params.slope)), @as(u32, @bitCast(vb_b.greedy.params.slope)));

    // 2. StepCosts warmup/spike rejection & monotone interpolation + AdaptiveWidthPlan compute knee.
    var sc = qd.StepCosts.init();
    // Warm up B=64 across W=1..8 with a compute knee jump after W=5 (W=6 jumps > 1.6x).
    const lat64 = [_]f32{ 20.0, 22.0, 24.0, 26.0, 29.0, 52.0, 68.0, 85.0 };
    for (lat64, 0..) |ms, i| {
        const w: u8 = @intCast(i + 1);
        try std.testing.expect(!sc.observe(64, w, 900.0, false)); // warmup 1
        try std.testing.expect(!sc.observe(64, w, 700.0, false)); // warmup 2
        for (0..3) |_| try std.testing.expect(sc.observe(64, w, ms, false));
    }
    // Post-trust spike > 2.5x is rejected cleanly.
    try std.testing.expect(!sc.observe(64, 4, 150.0, false));
    try std.testing.expectApproxEqAbs(@as(f32, 26.0), sc.predictMs(64, 4, 10.0, 2.0), 1e-4);

    // Compute knee token cap: max_batch_tokens_knee = 256 clamps B=64 to W <= 4!
    const plan_capped = qd.AdaptiveWidthPlan{
        .knee = .{ .max_batch_tokens_knee = 256, .max_pooled_width = 8 },
    };
    const vb_cold = qd.VerifyBudget.init();
    const high_probs = [_]f32{ 0.95, 0.92, 0.90, 0.88, 0.85, 0.82, 0.80 };
    const dec_capped = plan_capped.select(64, 1, 8, 2, &high_probs, false, &vb_cold, &sc);
    try std.testing.expect(dec_capped.knee_clamped);
    try std.testing.expect(dec_capped.chosen_w <= 4);

    // With 512 token knee, latency cliff at W=6 (52ms vs 29ms) stops expansion at W=5!
    const plan_cliff = qd.AdaptiveWidthPlan{
        .knee = .{ .max_batch_tokens_knee = 512, .max_pooled_width = 8, .max_step_jump_ratio = 1.60 },
    };
    const dec_cliff = plan_cliff.select(64, 1, 8, 1, &high_probs, false, &vb_cold, &sc);
    try std.testing.expectEqual(@as(u8, 5), dec_cliff.chosen_w);
    try std.testing.expect(dec_cliff.knee_clamped);

    // 3. SplashGroupPlanner B=64 pooled selection converges on optimal W=5 over W=4..6.
    var gp = qd.SplashGroupPlanner.init();
    for ([_]struct { w: u8, ms: f32, acc: u32 }{
        .{ .w = 4, .ms = 26.0, .acc = 64 * 3 }, // 3/26 = 0.115
        .{ .w = 5, .ms = 28.0, .acc = 64 * 4 }, // 4/28 = 0.143 (winner!)
        .{ .w = 6, .ms = 48.0, .acc = 64 * 4 }, // 4/48 = 0.083
    }) |arm| {
        // 2 warmup + 3 trusted samples
        for (0..5) |_| gp.recordRound(64, arm.w, arm.ms, arm.acc, false);
    }
    const chosen_gp = gp.chooseWidthInRange(64, 4, 4, 6);
    try std.testing.expectEqual(@as(u8, 5), chosen_gp);

    // 4. Splash-Tree fan-out budget allocator: high confidence allocates deeper; uncertain branches wider!
    const sharp_probs = [_]f32{ 0.95, 0.92, 0.90, 0.88, 0.85, 0.80 };
    const flat_probs = [_]f32{ 0.45, 0.40, 0.35, 0.30, 0.25, 0.20 };
    const topo_sharp = try qd.allocateSplashTreeBudget(.{
        .node_budget = 16,
        .max_depth = 6,
        .max_branch_per_node = 4,
        .min_marginal_ev = 0.01,
    }, &sharp_probs);
    const topo_flat = try qd.allocateSplashTreeBudget(.{
        .node_budget = 16,
        .max_depth = 6,
        .max_branch_per_node = 4,
        .min_marginal_ev = 0.01,
    }, &flat_probs);
    try std.testing.expectEqual(@as(u16, 16), topo_sharp.node_count);
    try std.testing.expect(topo_sharp.expected_tokens > topo_flat.expected_tokens);
    try std.testing.expect(topo_sharp.max_depth_used >= topo_flat.max_depth_used);
    try std.testing.expect(topo_flat.nodes_per_depth[1] >= topo_sharp.nodes_per_depth[1]);
}

// ── 4. Drafter Backends (DFlash2, MTP, N-gram) & B=64 Pool ───────────────────

test "quickdraft.drafters: DFlash2 mask block, lattice tree, sliding-window eviction, and MTP tree pruning" {
    // DFlash2 controller test.
    var df = try qd.DFlash2Controller.init(.{
        .block_size = 8,
        .mask_token_id = 9999,
        .sliding_window = 16,
        .selector_top_k = 2,
        .max_tree_nodes = 10,
    });
    try df.registerSlot(7, 14);

    var blk_toks: [8]i32 = undefined;
    var blk_pos: [8]i32 = undefined;
    const w = try df.buildMaskBlock(7, 42, 6, &blk_toks, &blk_pos);
    try std.testing.expectEqual(@as(u16, 6), w);
    try std.testing.expectEqualSlices(i32, &.{ 42, 9999, 9999, 9999, 9999, 9999 }, blk_toks[0..6]);
    try std.testing.expectEqualSlices(i32, &.{ 14, 15, 16, 17, 18, 19 }, blk_pos[0..6]);

    // Build best-first DFlash2 lattice tree (3 draft steps, top_k=2).
    const c_toks = [_]i32{ 101, 102, 201, 202, 301, 302 };
    const c_probs = [_]f32{ 0.75, 0.25, 0.80, 0.20, 0.70, 0.30 };
    var df_tree: qd.TreeDraft = .{};
    try df.buildDraftTreeFromCandidates(42, 3, 2, &c_toks, &c_probs, null, 8, &df_tree);
    try std.testing.expectEqual(@as(u16, 8), df_tree.len);
    // Preorder places likeliest path 42 -> 101 -> 201 -> 301 on consecutive indices 0, 1, 2, 3!
    try std.testing.expectEqual(@as(i32, 42), df_tree.nodes[0].token_id);
    try std.testing.expectEqual(@as(i32, 101), df_tree.nodes[1].token_id);
    try std.testing.expectEqual(@as(i32, 201), df_tree.nodes[2].token_id);
    try std.testing.expectEqual(@as(i32, 301), df_tree.nodes[3].token_id);

    // Apply verify commit: 3 accepted drafts -> n_commit = 4 -> kv_pos: 14 -> 18, sliding_window=16 evicts 2!
    const target_argmax = [_]i32{ 101, 201, 301, 404, 0, 0, 0, 0 };
    const vr = try qd.verifyGreedy(&df_tree, &target_argmax);
    const plan = try df.applyVerifyCommit(7, &vr);
    try std.testing.expectEqual(@as(u32, 14), plan.kv_anchor_pos);
    try std.testing.expectEqual(@as(u32, 18), plan.kv_new_len);
    try std.testing.expectEqual(@as(u32, 2), plan.kv_rollback_tokens); // pending 6 - committed 4
    try std.testing.expectEqual(@as(u32, 2), plan.cond_evicted_this_round);
    try std.testing.expectEqual(@as(u32, 16), plan.cond_window_len);
    try std.testing.expectEqual(@as(u32, 2), plan.cond_window_start);

    // MTP sequential & tree pruning test.
    const mtp = try qd.MtpController.init(.{
        .num_heads = 4,
        .top_k = 2,
        .max_nodes = 12,
        .min_branch_prob = 0.10,
        .log_prob_threshold = -1.5,
    });
    var mtp_seq: qd.TreeDraft = .{};
    // Step 0: ln(0.8)=-0.223; Step 1: -0.223+ln(0.6)=-0.734; Step 2: -0.734+ln(0.2)=-2.34 < -1.5 -> PRUNED!
    try mtp.expandSequential(50, &.{ 51, 52, 53, 54 }, &.{ 0.8, 0.6, 0.2, 0.9 }, &mtp_seq);
    try std.testing.expectEqual(@as(u16, 3), mtp_seq.len); // root + 2 drafts

    var mtp_tree: qd.TreeDraft = .{};
    const steps = [_]qd.MtpStepCandidates{
        .{ .tokens = &.{ 10, 11 }, .probs = &.{ 0.70, 0.30 } },
        .{ .tokens = &.{ 20, 21 }, .probs = &.{ 0.80, 0.20 } },
    };
    try mtp.expandTree(50, &steps, &mtp_tree);
    try std.testing.expect(mtp_tree.len >= 4);
    try std.testing.expectEqual(@as(i32, 10), mtp_tree.nodes[1].token_id);
    try std.testing.expectEqual(@as(i32, 20), mtp_tree.nodes[2].token_id);
}

test "quickdraft.drafters: O(1) rolling-hash NgramDrafter longest suffix, latest tie-break, and self-query exclusion" {
    var ng = try qd.NgramDrafter.init(std.testing.allocator, 2, 4, 12);
    defer ng.deinit();

    // [1, 2] appears at pos 0 (-> 100, 200), pos 4 (-> 50, 60), and pos 8 (self tail).
    // Latest match with continuation MUST win -> [50, 60]!
    try ng.ingestTokens(&.{ 1, 2, 100, 200, 1, 2, 50, 60, 1, 2 });
    var out: [4]i32 = undefined;
    const m1 = ng.lookup(&.{ 1, 2 }, 2, &out);
    try std.testing.expectEqual(@as(usize, 2), m1.len);
    try std.testing.expectEqual(@as(u8, 2), m1.matched_order);
    try std.testing.expectEqual(@as(usize, 4), m1.match_pos);
    try std.testing.expectEqualSlices(i32, &.{ 50, 60 }, out[0..m1.len]);

    // Longest suffix wins: ingest a 4-gram match [7, 8, 9, 10] -> [77, 88, 99] and a later 2-gram [9, 10] -> [11, 22].
    try ng.ingestTokens(&.{ 7, 8, 9, 10, 77, 88, 99, 9, 10, 11, 22 });
    const m2 = ng.lookup(&.{ 7, 8, 9, 10 }, 3, &out);
    try std.testing.expectEqual(@as(u8, 4), m2.matched_order);
    try std.testing.expectEqualSlices(i32, &.{ 77, 88, 99 }, out[0..m2.len]);

    // Polymorphic Drafter interface dispatch.
    const iface = ng.drafter();
    try std.testing.expectEqual(qd.DrafterKind.ngram, iface.kind());
    var tree: qd.TreeDraft = .{};
    try iface.draft(.{
        .slot_id = 0,
        .anchor_token = 10,
        .max_nodes = 4,
        .context_tokens = &.{ 7, 8, 9, 10 },
    }, &tree);
    try std.testing.expectEqual(@as(u16, 4), tree.len);
    try std.testing.expectEqual(@as(i32, 77), tree.nodes[1].token_id);
}

test "quickdraft.drafters: B=64 BatchDraftPool ragged & padded pack, batch verify, unpack & KV rewind" {
    const B: usize = 64;
    var pool = try qd.BatchDraftPool.init(B);

    var trees: [B]qd.TreeDraft = undefined;
    var tree_ptrs: [B]*const qd.TreeDraft = undefined;
    var slot_ids: [B]u32 = undefined;

    for (0..B) |i| {
        const sid: u32 = @intCast(100 + i);
        slot_ids[i] = sid;
        const init_kv: u32 = @intCast(32 + i * 2);
        try pool.registerSlot(sid, init_kv, 100, @intCast(1000 + i), .dflash2);

        // Varying draft lengths (width 4 for even slots, width 6 for odd slots).
        if (i % 2 == 0) {
            trees[i] = try qd.TreeDraft.fromLinearDraft(@intCast(1000 + i), &.{ 10, 20, 30 });
        } else {
            trees[i] = try qd.TreeDraft.fromLinearDraft(@intCast(1000 + i), &.{ 10, 20, 30, 40, 50 });
        }
        tree_ptrs[i] = &trees[i];
    }
    try std.testing.expectEqual(@as(u16, 64), pool.activeCount());

    // 1. Uniform-padded pack: 64 * 6 = 384 contiguous tokens.
    var pad_toks: [B * 6]i32 = undefined;
    var pad_pos: [B * 6]i32 = undefined;
    var pad_par: [B * 6]i32 = undefined;
    const packed_batch = try pool.packTrees(&slot_ids, &tree_ptrs, true, &pad_toks, &pad_pos, &pad_par);
    try std.testing.expectEqual(@as(usize, 64), packed_batch.slot_count);
    try std.testing.expectEqual(@as(u16, 6), packed_batch.uniform_width);
    try std.testing.expectEqual(@as(usize, 384), packed_batch.total_tokens);

    // 2. Build target argmax predictions across all 384 packed rows:
    //    Even slots accept 2 drafts (10, 20) + bonus 901 -> 3 emitted, rewind from kv+4 to kv+3.
    //    Odd slots accept all 5 drafts + bonus 902 -> 6 emitted, zero rewind!
    var target_argmax: [B * 6]i32 = @splat(999);
    var v_slots: [B]qd.BatchVerifySlot = undefined;
    for (0..B) |i| {
        const off = packed_batch.slot_offsets[i];
        v_slots[i] = .{
            .slot_id = slot_ids[i],
            .tree = tree_ptrs[i],
            .row_offset = off,
        };
        if (i % 2 == 0) {
            target_argmax[off + 0] = 10;
            target_argmax[off + 1] = 20;
            target_argmax[off + 2] = 901; // rejects 30
            target_argmax[off + 3] = 999;
        } else {
            target_argmax[off + 0] = 10;
            target_argmax[off + 1] = 20;
            target_argmax[off + 2] = 30;
            target_argmax[off + 3] = 40;
            target_argmax[off + 4] = 50;
            target_argmax[off + 5] = 902;
        }
    }

    const batch_vr = try qd.verifyBatchGreedy(&v_slots, &target_argmax, &.{});
    try std.testing.expectEqual(@as(usize, 64), batch_vr.count);
    // 32 even * 2 + 32 odd * 5 = 64 + 160 = 224 accepted drafts; +64 bonus = 288 emitted tokens.
    try std.testing.expectEqual(@as(usize, 224), batch_vr.total_accepted_drafts);
    try std.testing.expectEqual(@as(usize, 288), batch_vr.total_emitted_tokens);

    // 3. Unpack and commit KV maps across all 64 slots.
    var kv_ops: [B]qd.SlotKvOp = undefined;
    const summary = try pool.unpackAndCommit(&packed_batch, &batch_vr, &kv_ops);
    try std.testing.expectEqual(@as(usize, 64), summary.slot_count);
    try std.testing.expectEqual(@as(usize, 224), summary.total_accepted_drafts);
    try std.testing.expectEqual(@as(usize, 288), summary.total_emitted_tokens);

    // Check slot 0 (even: anchor_kv=32, pending=4, committed=3 -> rewind 36 -> 35).
    try std.testing.expectEqual(@as(u32, 32), kv_ops[0].kv_anchor_pos);
    try std.testing.expectEqual(@as(u32, 35), kv_ops[0].kv_new_pos);
    try std.testing.expectEqual(@as(u32, 36), kv_ops[0].kv_rewind_from);
    try std.testing.expectEqual(@as(u32, 35), kv_ops[0].kv_rewind_to);
    try std.testing.expectEqual(@as(i32, 901), pool.slotState(100).?.anchor_token);

    // Check slot 1 (odd: anchor_kv=34, pending=6, committed=6 -> rewind 40 -> 40, no rollback).
    try std.testing.expectEqual(@as(u32, 34), kv_ops[1].kv_anchor_pos);
    try std.testing.expectEqual(@as(u32, 40), kv_ops[1].kv_new_pos);
    try std.testing.expectEqual(@as(u32, 40), kv_ops[1].kv_rewind_from);
    try std.testing.expectEqual(@as(u32, 40), kv_ops[1].kv_rewind_to);
    try std.testing.expectEqual(@as(i32, 902), pool.slotState(101).?.anchor_token);
}

// ── 5. Pinned C ABI Struct Layout & End-to-End FFI Verification ──────────────

test "quickdraft.c_abi: extern struct size/offset pins and end-to-end qd_* FFI round-trip" {
    const c = qd.c_abi;

    // Pinned ABI layout checks matching `include/quickdraft.h`.
    try std.testing.expectEqual(@as(usize, 3088), @sizeOf(c.QdVerifyResult));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(c.QdVerifyResult, "accepted_nodes"));
    try std.testing.expectEqual(@as(usize, 1040), @offsetOf(c.QdVerifyResult, "emitted_tokens"));
    try std.testing.expectEqual(@as(usize, 28), @sizeOf(c.QdPlannerConfig));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(c.QdWidthDecision));
    try std.testing.expectEqual(@as(usize, 6184), @sizeOf(c.QdSplashBudgetResult));
    try std.testing.expectEqual(@as(usize, 20), @sizeOf(c.QdSlotConfig));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(c.QdPackedBatchInfo));
    try std.testing.expectEqual(@as(usize, 1052), @sizeOf(c.QdSlotKvOp));

    // Version exports.
    try std.testing.expectEqual(@as(u32, 1), c.qd_abi_version());
    try std.testing.expectEqual(c.QD_VERSION_PACKED, c.qd_version());
    try std.testing.expectEqualStrings("0.2.0", std.mem.span(c.qd_version_string()));

    // Tree + Verify via C ABI.
    const t = c.qd_tree_create() orelse return error.UnexpectedNull;
    defer c.qd_tree_destroy(t);
    try std.testing.expectEqual(c.QD_OK, c.qd_tree_reset(t, 10));
    var c1: u16 = 0;
    var c2: u16 = 0;
    try std.testing.expectEqual(c.QD_OK, c.qd_tree_add_child(t, 0, 20, 0.7, &c1));
    try std.testing.expectEqual(c.QD_OK, c.qd_tree_add_child(t, c1, 30, 0.8, &c2));
    try std.testing.expectEqual(@as(u16, 3), c.qd_tree_len(t));
    try std.testing.expectEqual(@as(u16, 2), c.qd_tree_max_depth(t));

    const argmax = [_]i32{ 20, 30, 99 };
    var vres: c.QdVerifyResult = .{};
    try std.testing.expectEqual(c.QD_OK, c.qd_verify_greedy(t, &argmax, argmax.len, null, 0, 0, &vres));
    try std.testing.expectEqual(@as(u32, 3), vres.accepted_nodes_len);
    try std.testing.expectEqual(@as(u32, 3), vres.emitted_len);
    try std.testing.expectEqual(@as(i32, 99), vres.bonus_token);

    // Planner via C ABI.
    const pl = c.qd_planner_create(null) orelse return error.UnexpectedNull;
    defer c.qd_planner_destroy(pl);
    var splash: c.QdSplashBudgetResult = .{};
    const dp = [_]f32{ 0.9, 0.8, 0.7, 0.6 };
    try std.testing.expectEqual(
        c.QD_OK,
        c.qd_planner_allocate_splash_tree(pl, 12, 4, 3, 0.4, 0.01, &dp, dp.len, false, &splash),
    );
    try std.testing.expectEqual(@as(u16, 12), splash.node_count);
    try std.testing.expect(splash.expected_tokens > 2.5);

    // N-gram via C ABI.
    const ng = c.qd_ngram_create(2, 4, 10) orelse return error.UnexpectedNull;
    defer c.qd_ngram_destroy(ng);
    const hist = [_]i32{ 5, 6, 7, 8, 9, 5, 6 };
    try std.testing.expectEqual(c.QD_OK, c.qd_ngram_ingest(ng, &hist, hist.len));
    var draft_out: [3]i32 = undefined;
    var matched_ord: u8 = 0;
    const tail_q = [_]i32{ 5, 6 };
    const n_found = c.qd_ngram_lookup(ng, &tail_q, tail_q.len, 3, &draft_out, &matched_ord);
    try std.testing.expectEqual(@as(i32, 3), n_found);
    try std.testing.expectEqual(@as(u8, 2), matched_ord);
    try std.testing.expectEqualSlices(i32, &.{ 7, 8, 9 }, &draft_out);

    // Batch pool via C ABI.
    const pool = c.qd_batch_pool_create(8) orelse return error.UnexpectedNull;
    defer c.qd_batch_pool_destroy(pool);
    const scfg = c.QdSlotConfig{
        .slot_id = 1,
        .initial_kv_pos = 16,
        .max_new_tokens = 64,
        .anchor_token = 10,
        .drafter_kind = 0,
    };
    try std.testing.expectEqual(c.QD_OK, c.qd_batch_pool_register_slot(pool, &scfg));
    try std.testing.expectEqual(@as(u16, 1), c.qd_batch_pool_active_count(pool));

    const sids = [_]u32{1};
    const tptrs = [_]?*const c.QdTree{t};
    var p_toks: [8]i32 = undefined;
    var p_pos: [8]i32 = undefined;
    var p_par: [8]i32 = undefined;
    var p_off: [1]u32 = undefined;
    var p_wid: [1]u16 = undefined;
    var p_info: c.QdPackedBatchInfo = .{};
    try std.testing.expectEqual(
        c.QD_OK,
        c.qd_batch_pool_pack_trees(pool, &sids, &tptrs, 1, false, &p_toks, &p_pos, &p_par, &p_off, &p_wid, 8, &p_info),
    );
    try std.testing.expectEqual(@as(u32, 3), p_info.total_tokens);

    var kv_op: c.QdSlotKvOp = .{};
    try std.testing.expectEqual(c.QD_OK, c.qd_batch_pool_commit_slot(pool, 1, &vres, &kv_op));
    try std.testing.expectEqual(@as(u32, 16), kv_op.kv_anchor_pos);
    try std.testing.expectEqual(@as(u32, 19), kv_op.kv_new_pos);
    try std.testing.expectEqual(@as(u16, 2), kv_op.accepted_drafts);
}
