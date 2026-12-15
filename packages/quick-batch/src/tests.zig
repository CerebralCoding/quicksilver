//! Headless unit tests for `quick-batch` (RadixPrefixCache, BatchScheduler).

const std = @import("std");
const qb = @import("quick_batch");

test "quick-batch.radix_cache: prefix sharing, pinning, and deterministic LRU eviction" {
    var cache = try qb.RadixPrefixCache.init(std.testing.allocator, 4);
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

test "quick-batch.batch_scheduler: chunked prefill budget, decode lanes, and completion" {
    var sched = try qb.BatchScheduler.init(std.testing.allocator, .{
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
