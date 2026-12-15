//! Headless unit tests for `quicklib` (SpecTree, RadixPrefixCache, BatchScheduler).

const std = @import("std");
const ql = @import("quicklib");

test "quicklib.tree_draft: branching SpecTree ancestor mask, positions, and greedy/speculative verify" {
    // Build branching tree:
    //       0 (root=10)
    //      / \
    //  1(20)  2(30)
    //   |      |
    //  3(40)  4(50)
    var tree = ql.SpecTree.initRoot(10);
    const n1 = try tree.addChild(0, 20, 0.6);
    const n2 = try tree.addChild(0, 30, 0.4);
    const n3 = try tree.addChild(n1, 40, 0.8);
    const n4 = try tree.addChild(n2, 50, 0.7);
    try std.testing.expectEqual(@as(u8, 1), n1);
    try std.testing.expectEqual(@as(u8, 2), n2);
    try std.testing.expectEqual(@as(u8, 3), n3);
    try std.testing.expectEqual(@as(u8, 4), n4);

    var toks: [5]i32 = undefined;
    var pos: [5]i32 = undefined;
    _ = try tree.fillTokenAndPositions(100, &toks, &pos);
    try std.testing.expectEqualSlices(i32, &.{ 10, 20, 30, 40, 50 }, &toks);
    try std.testing.expectEqualSlices(i32, &.{ 100, 101, 101, 102, 102 }, &pos);

    var mask: [25]u8 = undefined;
    try tree.buildTreeAttentionMask(&mask);
    // Node 4 sees {0, 2, 4}, NOT {1, 3}.
    try std.testing.expectEqualSlices(u8, &.{ 1, 0, 1, 0, 1 }, mask[20..25]);

    // Greedy verify: target predicts 30 after root (matches n2), 50 after n2 (matches n4), 99 after n4 (bonus!).
    const target_argmax = [_]i32{ 30, 999, 50, 888, 99 };
    const vr = try ql.verifyGreedy(&tree, &target_argmax);
    try std.testing.expectEqualSlices(u8, &.{ 0, 2, 4 }, vr.acceptedNodes());
    try std.testing.expectEqualSlices(i32, &.{ 30, 50, 99 }, vr.emittedTokens());
    try std.testing.expectEqual(@as(usize, 2), vr.draftAcceptedCount());

    // Speculative verify: reject n1 (p=0.1, q=0.6, u=0.5), accept n2 (p=0.5, q=0.4, u=0.5), reject n4 (p=0.0, u=0.2) -> fallback[2]=77.
    const t_probs = [_]f32{ 1.0, 0.1, 0.5, 0.0, 0.0 };
    const fallbacks = [_]i32{ 11, 22, 77, 44, 55 };
    const u_draws = [_]f32{ 0.0, 0.5, 0.5, 0.5, 0.2 };
    const sr = try ql.verifySpeculative(&tree, &t_probs, &fallbacks, &u_draws);
    try std.testing.expectEqualSlices(u8, &.{ 0, 2 }, sr.acceptedNodes());
    try std.testing.expectEqualSlices(i32, &.{ 30, 77 }, sr.emittedTokens());
}

test "quicklib.radix_cache: prefix sharing, pinning, and deterministic LRU eviction" {
    var cache = try ql.RadixPrefixCache.init(std.testing.allocator, 4);
    defer cache.deinit();

    const p1 = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const ins1 = try cache.insertPrefix(&p1, &.{ 10, 11 });
    try std.testing.expectEqual(@as(usize, 2), ins1.inserted_pages);

    const p2 = [_]i32{ 1, 2, 3, 4, 9, 10, 11, 12 };
    const ins2 = try cache.insertPrefix(&p2, &.{ 99, 12 });
    // First page [1,2,3,4] is shared (keeps page 10!), only second page [9,10,11,12] inserted as page 12.
    try std.testing.expectEqual(@as(usize, 1), ins2.inserted_pages);

    var matched_pages: [4]u32 = undefined;
    const m = cache.matchPrefix(&p2, &matched_pages);
    try std.testing.expectEqual(@as(usize, 2), m.matched_pages);
    try std.testing.expectEqualSlices(u32, &.{ 10, 12 }, matched_pages[0..2]);

    // Pin p2's chain (pages 10 & 12); evicting LRU MUST evict only unpinned leaf page 11!
    cache.pinChain(m.leaf_node);
    var freed: [4]u32 = undefined;
    const n_ev = cache.evictLru(&freed);
    try std.testing.expectEqual(@as(usize, 1), n_ev);
    try std.testing.expectEqual(@as(u32, 11), freed[0]);

    cache.unpinChain(m.leaf_node);
    const n_ev2 = cache.evictLru(&freed);
    try std.testing.expectEqual(@as(usize, 2), n_ev2);
    try std.testing.expectEqual(@as(usize, 0), cache.cachedPageCount());
}

test "quicklib.batch_scheduler: chunked prefill budget, decode lanes, and completion" {
    var sched = try ql.BatchScheduler.init(std.testing.allocator, .{
        .max_batch_size = 2,
        .max_prefill_chunk_tokens = 1024,
        .max_draft_tokens = 4,
    });
    defer sched.deinit();

    try sched.enqueue(1, 2500, 0, 8);
    try sched.enqueue(2, 512, 512, 2); // 100% prefix cache hit -> straight to decode!
    try sched.enqueue(3, 128, 0, 4); // waits in queue until a lane frees

    var plan1 = try sched.planNextStep(std.testing.allocator);
    defer plan1.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 1), plan1.prefill.len);
    try std.testing.expectEqual(@as(usize, 1024), plan1.prefill[0].num_tokens);
    try std.testing.expectEqual(@as(usize, 1), plan1.decode.len);
    try std.testing.expectEqual(@as(u64, 2), plan1.decode[0].request_id);
    try std.testing.expectEqual(@as(usize, 2), plan1.decode[0].draft_budget);

    // Finish request 2 -> frees lane 1 -> request 3 admits on next step!
    sched.commitPrefill(1, 1024);
    sched.commitDecode(2, 2, false);
    try std.testing.expectEqual(@as(usize, 1), sched.activeLaneCount());

    var plan2 = try sched.planNextStep(std.testing.allocator);
    defer plan2.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 2), sched.activeLaneCount());
    try std.testing.expectEqual(@as(usize, 1), plan2.prefill.len);
    try std.testing.expectEqual(@as(usize, 1024), plan2.prefill[0].start_pos);
}
