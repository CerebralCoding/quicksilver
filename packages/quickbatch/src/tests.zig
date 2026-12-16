//! Comprehensive headless unit tests for `quickbatch`:
//! - `RadixPrefixCache`: compressed edges, mid-edge split, longest match, pin/unpin,
//!   deterministic LRU eviction, tail-shrinking `trim`, and exact `evictable` vs `reclaimable` invariants.
//! - `SlotPool`: strict lifecycle transitions, ref-counted KV pages, SSM/GDN checkpoint rollback
//!   on speculative rejection, and O(1) dense active-slot compaction.
//! - `Scheduler`: memory admission (`Bill.fitsAfterEviction`), restore-before-evict, chunked
//!   prefill + decode interleaving (count & wall-time share), priority/background fairness +
//!   anti-starvation, exclusive single-flight, B=64 saturated batch packing + cancellation, and
//!   100% page/memory conservation.
//! - `c_abi`: pinned `@sizeOf`/`@offsetOf` assertions and full C ABI functional round-trips.

const std = @import("std");
const qb = @import("quickbatch");
const c_abi = qb.c_abi;

// ── 1. Radix Prefix Cache Tests ──────────────────────────────────────────────

test "quickbatch.radix_cache: compressed insert, mid-edge split, handle stability, and SSM checkpoints" {
    var cache = try qb.RadixPrefixCache.initWithConfig(std.testing.allocator, 4, 1024, 0);
    defer cache.deinit();

    // Insert a 3-page compressed edge [1..12] -> pages [10, 11, 12] with SSM handle 0xA001.
    const p1 = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const ins1 = try cache.insertPrefixWithSsm(&p1, &.{ 10, 11, 12 }, 0xA001);
    try std.testing.expectEqual(@as(u32, 3), ins1.inserted_pages);
    try std.testing.expectEqual(@as(u32, 0), ins1.reused_pages);
    try std.testing.expectEqual(@as(u64, 3072), ins1.inserted_bytes);
    try std.testing.expectEqual(@as(usize, 1), cache.aliveNodeCount());

    // Pin p1 BEFORE splitting to verify existing leaf handle stays valid across mid-edge split.
    cache.pinChain(ins1.leaf_node);
    try std.testing.expectEqual(@as(u64, 3072), cache.evictableBytes());
    try std.testing.expectEqual(@as(u64, 0), cache.reclaimableBytes());
    try std.testing.expectEqual(@as(u64, 3072), cache.pinnedBytes());

    // Insert diverging p2 sharing page 0 [1,2,3,4], diverging at page 1 [90,91,92,93].
    // Must split p1's compressed edge into prefix([1..4], page 10) -> suffix([5..12], pages [11, 12])
    // AND inherit p1's pin_count onto the newly created prefix parent!
    const p2 = [_]i32{ 1, 2, 3, 4, 90, 91, 92, 93 };
    const ins2 = try cache.insertPrefixWithSsm(&p2, &.{ 999, 20 }, 0xB002);
    try std.testing.expectEqual(@as(u32, 1), ins2.reused_pages);
    try std.testing.expectEqual(@as(u32, 1), ins2.inserted_pages);
    try std.testing.expectEqual(@as(usize, 3), cache.aliveNodeCount());
    try std.testing.expectEqual(@as(usize, 4), cache.cachedPageCount());

    // Only p2's new unpinned leaf (page 20, 1024 bytes) is reclaimable; p1's prefix+suffix remain pinned!
    try std.testing.expectEqual(@as(u64, 4096), cache.evictableBytes());
    try std.testing.expectEqual(@as(u64, 1024), cache.reclaimableBytes());
    try std.testing.expectEqual(@as(u64, 3072), cache.pinnedBytes());

    // Match p2: must reuse original page 10 (NOT 999) + page 20, and restore SSM 0xB002.
    var matched: [4]u32 = undefined;
    const m2 = cache.matchPrefix(&p2, &matched);
    try std.testing.expectEqual(@as(u32, 2), m2.matched_pages);
    try std.testing.expectEqual(@as(u32, 8), m2.matched_tokens);
    try std.testing.expectEqual(@as(u8, 1), m2.exact_node_boundary);
    try std.testing.expectEqual(@as(u64, 0xB002), m2.ssm_checkpoint_id);
    try std.testing.expectEqualSlices(u32, &.{ 10, 20 }, matched[0..2]);

    // Match p1: still returns [10, 11, 12] and SSM 0xA001.
    const m1 = cache.matchPrefix(&p1, &matched);
    try std.testing.expectEqual(@as(u32, 3), m1.matched_pages);
    try std.testing.expectEqual(@as(u64, 0xA001), m1.ssm_checkpoint_id);
    try std.testing.expectEqualSlices(u32, &.{ 10, 11, 12 }, matched[0..3]);

    // Unpinning original `ins1.leaf_node` (still valid!) must unpin BOTH suffix AND split prefix!
    cache.unpinChain(ins1.leaf_node);
    try std.testing.expectEqual(@as(u64, 4096), cache.reclaimableBytes());
    try std.testing.expectEqual(@as(u64, 0), cache.pinnedBytes());
}

test "quickbatch.radix_cache: mid-edge pinMatch splits so unmatched suffix stays reclaimable" {
    var cache = try qb.RadixPrefixCache.initWithConfig(std.testing.allocator, 4, 2048, 0);
    defer cache.deinit();

    // 3-page compressed edge [1..12] -> pages [1, 2, 3].
    const long_seq = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    _ = try cache.insertPrefix(&long_seq, &.{ 1, 2, 3 });

    // Query shares only first page [1,2,3,4], diverges on page 2.
    const query = [_]i32{ 1, 2, 3, 4, 77, 78, 79, 80 };
    var out_pages: [4]u32 = undefined;
    const m = cache.matchPrefix(&query, &out_pages);
    try std.testing.expectEqual(@as(u32, 1), m.matched_pages);
    try std.testing.expectEqual(@as(u8, 0), m.exact_node_boundary);
    try std.testing.expectEqual(@as(u32, 1), m.edge_matched_pages);
    try std.testing.expectEqual(@as(u32, 1), out_pages[0]);

    // Prompt-aware reclaimable bytes must withhold ONLY the 1 matched page (2048 B), leaving 4096 B!
    try std.testing.expectEqual(@as(u64, 6144), cache.reclaimableBytes());
    try std.testing.expectEqual(@as(u64, 4096), cache.reclaimableBytesFor(&query));

    // `pinMatch` splits the edge and pins ONLY page 1; pages 2 and 3 remain reclaimable!
    const leaf = try cache.pinMatch(m);
    try std.testing.expect(leaf != 0);
    try std.testing.expectEqual(@as(u64, 2048), cache.pinnedBytes());
    try std.testing.expectEqual(@as(u64, 4096), cache.reclaimableBytes());

    // Trim all reclaimable bytes: must evict pages 3 and 2 (tail-first) and keep pinned page 1.
    var freed: [4]u32 = undefined;
    const tr = cache.trimCollect(std.math.maxInt(u64), &freed);
    try std.testing.expectEqual(@as(u64, 4096), tr.freed_bytes);
    try std.testing.expectEqual(@as(u32, 2), tr.freed_pages);
    try std.testing.expectEqualSlices(u32, &.{ 3, 2 }, freed[0..2]);
    try std.testing.expectEqual(@as(usize, 1), cache.cachedPageCount());
    try std.testing.expectEqual(@as(u64, 0), cache.reclaimableBytes());

    cache.unpinChain(leaf);
    try std.testing.expectEqual(@as(u64, 2048), cache.trim(std.math.maxInt(u64)));
    try std.testing.expectEqual(@as(usize, 0), cache.cachedPageCount());
}

test "quickbatch.radix_cache: deterministic LRU order, partial leaf tail-trim, and reclaimableFor" {
    var cache = try qb.RadixPrefixCache.initWithConfig(std.testing.allocator, 2, 1000, 0);
    defer cache.deinit();

    const a = [_]i32{ 1, 2, 3, 4, 5, 6 }; // 3 pages -> [10, 11, 12], older tick
    const b = [_]i32{ 9, 10, 11, 12 }; // 2 pages -> [20, 21], newer tick
    _ = try cache.insertPrefix(&a, &.{ 10, 11, 12 });
    _ = try cache.insertPrefix(&b, &.{ 20, 21 });

    // `reclaimableBytesFor(a)` must exclude all 3000 bytes of `a`, crediting only `b` (2000 bytes).
    try std.testing.expectEqual(@as(u64, 5000), cache.evictableBytes());
    try std.testing.expectEqual(@as(u64, 5000), cache.reclaimableBytes());
    try std.testing.expectEqual(@as(u64, 2000), cache.reclaimableBytesFor(&a));
    try std.testing.expectEqual(@as(u64, 3000), cache.reclaimableBytesFor(&b));

    // Touch `a` so `b` becomes the LRU victim!
    var tmp: [4]u32 = undefined;
    _ = cache.matchPrefix(&a, &tmp);

    // Partial trim of 1000 bytes must tail-shrink `b` (evicting page 21 only, keeping page 20).
    var freed: [4]u32 = undefined;
    const t1 = cache.trimCollect(1000, &freed);
    try std.testing.expectEqual(@as(u64, 1000), t1.freed_bytes);
    try std.testing.expectEqual(@as(u32, 1), t1.freed_pages);
    try std.testing.expectEqual(@as(u32, 0), t1.evicted_nodes);
    try std.testing.expectEqual(@as(u32, 21), freed[0]);
    try std.testing.expectEqual(@as(usize, 4), cache.cachedPageCount());

    // Prefix [9, 10] of `b` still hits page 20!
    const mb = cache.matchPrefix(&b, &tmp);
    try std.testing.expectEqual(@as(u32, 1), mb.matched_pages);
    try std.testing.expectEqual(@as(u32, 20), tmp[0]);

    // Now `b` was touched more recently than `a`, so next trim evicts `a` first (pages 12, 11, 10).
    const t2 = cache.trimCollect(2500, &freed);
    try std.testing.expectEqual(@as(u64, 3000), t2.freed_bytes);
    try std.testing.expectEqual(@as(u32, 3), t2.freed_pages);
    try std.testing.expectEqual(@as(u32, 1), t2.evicted_nodes);
    try std.testing.expectEqualSlices(u32, &.{ 12, 11, 10 }, freed[0..3]);
}

// ── 2. Slot Pool & KV/SSM Page Manager Tests ─────────────────────────────────

test "quickbatch.slot_pool: strict lifecycle, speculative rollback, SSM restore, and O(1) compaction" {
    var pool = try qb.SlotPool.init(std.testing.allocator, .{
        .max_slots = 4,
        .total_pages = 16,
        .page_size = 4,
        .bytes_per_page = 1024,
    });
    defer pool.deinit();

    const prompt = [_]i32{ 10, 20, 30, 40 }; // 1 full page
    const s0 = try pool.acquire(100, &prompt, 16, 1, 0);
    const s1 = try pool.acquire(101, &prompt, 16, 1, 0);
    const s2 = try pool.acquire(102, &prompt, 16, 1, 0);
    try std.testing.expectEqual(@as(usize, 3), pool.activeSlots().len);
    try std.testing.expectEqual(@as(usize, 3), pool.prefillingSlots().len);
    try std.testing.expectEqual(@as(usize, 0), pool.decodingSlots().len);

    // Illegal transition: cannot release a `.prefilling` slot directly without `.finishing`.
    try std.testing.expectError(error.InvalidTransition, pool.release(s0));

    // Prefill s0 with SSM checkpoint at pos 4, transition to decoding.
    try pool.advancePrefill(s0, 4, 0x1111);
    try pool.transition(s0, .decoding);
    try std.testing.expectEqual(@as(usize, 2), pool.prefillingSlots().len);
    try std.testing.expectEqual(@as(usize, 1), pool.decodingSlots().len);
    try std.testing.expectEqual(@as(u16, s0), pool.decodingSlots()[0]);

    // Decode 6 speculative tokens onto s0 (kv_len: 4 -> 7 -> 10, crossing from 1 page -> 3 pages).
    try pool.appendDecodedTokens(s0, &.{ 50, 51, 52 }, 0x2222); // pos 7 (2 pages)
    try pool.appendDecodedTokens(s0, &.{ 53, 54, 55 }, 0x3333); // pos 10 (3 pages)
    const slot0 = try pool.getConst(s0);
    try std.testing.expectEqual(@as(u32, 10), slot0.kv_len);
    try std.testing.expectEqual(@as(usize, 3), slot0.pageTable().len);
    try std.testing.expectEqual(@as(u32, 13), pool.freePageCount());

    // Speculative rejection: reject last 3 tokens (kv_len 10 -> 7, pages 3 -> 2, SSM -> 0x2222).
    const rb1 = try pool.rewindSpeculative(s0, 3);
    try std.testing.expectEqual(@as(u32, 7), rb1.new_kv_len);
    try std.testing.expectEqual(@as(u32, 3), rb1.rewound_tokens);
    try std.testing.expectEqual(@as(u32, 1), rb1.freed_pages);
    try std.testing.expectEqual(@as(u32, 7), rb1.checkpoint_pos);
    try std.testing.expectEqual(@as(u64, 0x2222), rb1.restored_ssm_handle);
    try std.testing.expectEqual(@as(u32, 14), pool.freePageCount());
    try std.testing.expectEqualSlices(i32, &.{ 10, 20, 30, 40, 50, 51, 52 }, slot0.tokenHistory());

    // Reject 10 more tokens: must clamp safely at `prompt_len` (4), restoring SSM 0x1111 and 1 page!
    const rb2 = try pool.rewindSpeculative(s0, 10);
    try std.testing.expectEqual(@as(u32, 4), rb2.new_kv_len);
    try std.testing.expectEqual(@as(u32, 3), rb2.rewound_tokens);
    try std.testing.expectEqual(@as(u32, 1), rb2.freed_pages);
    try std.testing.expectEqual(@as(u32, 4), rb2.checkpoint_pos);
    try std.testing.expectEqual(@as(u64, 0x1111), rb2.restored_ssm_handle);
    try std.testing.expectEqual(@as(u32, 15), pool.freePageCount());

    // Test O(1) swap-remove compaction when releasing middle slot `s1` and `s0`.
    try pool.transition(s1, .finishing);
    try pool.release(s1);
    try std.testing.expectEqual(@as(usize, 2), pool.activeSlots().len);
    try std.testing.expectEqual(@as(usize, 1), pool.prefillingSlots().len);
    try std.testing.expectEqual(@as(u16, s2), pool.prefillingSlots()[0]);

    try pool.transition(s0, .finishing);
    try pool.release(s0);
    try pool.releaseImmediate(s2);
    try std.testing.expectEqual(@as(usize, 0), pool.activeSlots().len);
    try std.testing.expectEqual(@as(u32, 16), pool.freePageCount());

    // Re-acquiring increments generation so stale handles are distinguishable.
    const s_reused = try pool.acquire(200, &prompt, 4, 1, 0);
    try std.testing.expect((try pool.getConst(s_reused)).generation >= 2);
    try pool.releaseImmediate(s_reused);
}

// ── 3. Scheduler: Admission, Interleaving, Priority, Exclusivity & B=64 ──────

test "quickbatch.scheduler: Bill.fitsAfterEviction credits ONLY reclaimable and restore-before-evict protects own prefix" {
    // Pure Bill unit invariant check (mirrors `admit.zig`).
    const pinned_bill: qb.Bill = .{
        .needed = 14_000,
        .available = 13_000,
        .evictable = 8_000,
        .reclaimable = 0,
        .chunk = 512,
    };
    try std.testing.expect(!pinned_bill.fits());
    try std.testing.expect(!pinned_bill.fitsAfterEviction());
    try std.testing.expectEqual(@as(u64, 0), pinned_bill.evictionCredit());
    try std.testing.expectEqual(@as(u64, 8_000), pinned_bill.pinnedResidentBytes());

    var rec_bill = pinned_bill;
    rec_bill.reclaimable = 2_000;
    try std.testing.expect(rec_bill.fitsAfterEviction());
    try std.testing.expectEqual(@as(u64, 6_000), rec_bill.pinnedResidentBytes());

    // Live scheduler restore-before-evict test:
    // Budget = 6 pages (6 * 1024 = 6144 B), page_size = 4.
    var sched = try qb.Scheduler.init(std.testing.allocator, .{
        .max_batch_size = 4,
        .total_kv_pages = 6,
        .page_size = 4,
        .bytes_per_page = 1024,
        .memory_budget_bytes = 6 * 1024,
        .max_prefill_chunk_tokens = 64,
        .interleave_prefill_chunk_tokens = 64,
    });
    defer sched.deinit();

    // Prompt A (2 pages = 8 tokens) runs and caches in radix_cache (OLDER tick!).
    const pa = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    try sched.submit(.{ .request_id = 1, .prompt_tokens = &pa, .max_new_tokens = 1 });
    _ = try sched.planNextStep();
    try sched.commitPrefill(1, 8, 0xAA);
    _ = try sched.planNextStep();
    try std.testing.expect(try sched.commitDecode(1, &.{100}, true, 0));

    // Prompt B (2 pages = 8 tokens, disjoint) runs and caches in radix_cache (NEWER tick!).
    const pb = [_]i32{ 91, 92, 93, 94, 95, 96, 97, 98 };
    try sched.submit(.{ .request_id = 2, .prompt_tokens = &pb, .max_new_tokens = 1 });
    _ = try sched.planNextStep();
    try sched.commitPrefill(2, 8, 0xBB);
    _ = try sched.planNextStep();
    try std.testing.expect(try sched.commitDecode(2, &.{200}, true, 0));

    // Cache now holds 4 pages (A=2 oldest, B=2 newest); available = 2 pages (2048 B).
    try std.testing.expectEqual(@as(u64, 4096), sched.radix_cache.evictableBytes());
    try std.testing.expectEqual(@as(u64, 2048), sched.availableMemoryBytes());

    // Prompt A2 extends A by 3 more pages (total 5 pages: 2 cached from A + 3 new pages + 1 gen tok = 4 new pages needed!).
    // Wait: 8 cached tokens + 12 new prompt tokens = 20 tokens; + 1 new token = 21 tokens -> 6 total pages - 2 cached = 4 new pages needed (4096 B).
    // Available = 2048 B, reclaimableFor(A2) = 2048 B (ONLY B; A is excluded!) -> 2048 + 2048 = 4096 >= 4096 -> EVICT_AND_ADMIT!
    const pa2 = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22 };
    var bill_a2: qb.Bill = .{};
    const verdict = sched.checkAdmission(&pa2, 1, false, 0, &bill_a2);
    try std.testing.expectEqual(qb.AdmissionVerdict.evict_and_admit, verdict);
    try std.testing.expectEqual(@as(u64, 4096), bill_a2.needed);
    try std.testing.expectEqual(@as(u64, 2048), bill_a2.available);
    try std.testing.expectEqual(@as(u64, 4096), bill_a2.evictable);
    try std.testing.expectEqual(@as(u64, 2048), bill_a2.reclaimable); // A excluded, B credited!

    // Submit & plan A2: restore-before-evict MUST pin A (older!) and evict B (newer!), preserving A's 8-token hit + SSM 0xAA!
    try sched.submit(.{ .request_id = 3, .prompt_tokens = &pa2, .max_new_tokens = 1 });
    const plan = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.prefill_chunk, plan.stepKind());
    try std.testing.expectEqual(@as(u8, 1), plan.item_count);
    try std.testing.expectEqual(@as(u32, 2), plan.evicted_pages);
    try std.testing.expectEqual(@as(u64, 2048), plan.evicted_bytes);
    try std.testing.expectEqual(@as(u32, 8), plan.items[0].cache_restore_offset);
    try std.testing.expectEqual(@as(u32, 8), plan.items[0].token_offset);
    try std.testing.expectEqual(@as(u32, 12), plan.items[0].token_count);
    try std.testing.expectEqual(@as(u64, 0xAA), plan.items[0].ssm_checkpoint_handle);

    // Oversized request (> total 6-page budget) when idle must be refused cleanly.
    const huge: [32]i32 = @splat(5); // 8 pages > 6 pages
    try std.testing.expectError(error.RefusedMemory, sched.submit(.{
        .request_id = 99,
        .prompt_tokens = &huge,
        .max_new_tokens = 4,
    }));

    // Clean up and verify 100% page conservation.
    try std.testing.expect(sched.cancel(3));
    _ = sched.evictFromCache(std.math.maxInt(u64));
    const st = sched.stats();
    try std.testing.expectEqual(@as(u32, 6), st.free_pages);
    try std.testing.expectEqual(@as(u32, 0), st.cached_pages);
    try std.testing.expectEqual(@as(u64, 0), st.live_reserved_bytes);
    try std.testing.expectEqual(@as(u64, 6 * 1024), st.available_memory_bytes);
}

test "quickbatch.scheduler: chunked prefill + decode interleaving (count & wall-time decode share)" {
    var sched = try qb.Scheduler.init(std.testing.allocator, .{
        .max_batch_size = 8,
        .total_kv_pages = 512,
        .page_size = 16,
        .bytes_per_page = 1024,
        .max_prefill_chunk_tokens = 2048,
        .interleave_prefill_chunk_tokens = 512,
        .interleave_decode_rounds = 1,
        .max_interleave_decode_rounds = 4,
        .decode_share_bps = 5000, // 50% decode share -> decode_budget_ns == chunk_ns!
        .max_draft_tokens = 4,
        .batch_spec_max_slots = 1,
    });
    defer sched.deinit();

    // Seed a 16-token prompt into the radix cache so Request 2 enters `.decoding` immediately.
    const warm_p: [16]i32 = @splat(7);
    try sched.submit(.{ .request_id = 1, .prompt_tokens = &warm_p, .max_new_tokens = 1 });
    _ = try sched.planNextStep();
    try sched.commitPrefill(1, 16, 0);
    _ = try sched.planNextStep();
    _ = try sched.commitDecode(1, &.{99}, true, 0);

    // Submit Request 2 (100% cache hit -> straight to `.decoding`, speculative enabled)
    // and Request 3 (1500-token cold prefill).
    const long_p: [1500]i32 = @splat(42);
    try sched.submit(.{
        .request_id = 2,
        .prompt_tokens = &warm_p,
        .max_new_tokens = 10,
        .speculative_enabled = true,
    });
    try sched.submit(.{
        .request_id = 3,
        .prompt_tokens = &long_p,
        .max_new_tokens = 4,
    });

    // Step 1: Both admit (Req 2 -> decoding, Req 3 -> prefilling). No decode owed yet -> prefill_chunk
    // capped at `interleave_prefill_chunk_tokens` (512, NOT 2048) because Req 2 is decoding!
    const p1 = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.prefill_chunk, p1.stepKind());
    try std.testing.expectEqual(@as(u8, 1), p1.item_count);
    try std.testing.expectEqual(@as(u64, 3), p1.items[0].request_id);
    try std.testing.expectEqual(@as(u32, 512), p1.items[0].token_count);
    try sched.commitPrefill(3, 512, 0);
    // Report chunk took 10ms -> at 50% share, decode_budget_ns = 10ms!
    sched.recordStepDuration(.prefill_chunk, 10_000_000);

    // Step 2: Interleaved decode_batch for Req 2 (B=1 -> speculative draft_width = 4!).
    const p2 = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.decode_batch, p2.stepKind());
    try std.testing.expectEqual(@as(u8, 1), p2.item_count);
    try std.testing.expectEqual(@as(u64, 2), p2.items[0].request_id);
    try std.testing.expectEqual(@as(u16, 4), p2.items[0].draft_width);
    try std.testing.expectEqual(@as(u32, 5), p2.items[0].token_count);
    _ = try sched.commitDecode(2, &.{101}, false, 0);
    // Decode tick took 4ms (< 10ms budget) -> wall-time share owes ANOTHER decode round!
    sched.recordStepDuration(.decode_batch, 4_000_000);

    // Step 3: Second interleaved decode round (4ms + 7ms = 11ms >= 10ms budget -> satisfies share!).
    const p3 = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.decode_batch, p3.stepKind());
    _ = try sched.commitDecode(2, &.{102}, false, 0);
    sched.recordStepDuration(.decode_batch, 7_000_000);

    // Step 4: Next prefill chunk of Req 3 (tokens 512..1024).
    const p4 = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.prefill_chunk, p4.stepKind());
    try std.testing.expectEqual(@as(u32, 512), p4.items[0].token_offset);
    try std.testing.expectEqual(@as(u32, 512), p4.items[0].token_count);
    try sched.commitPrefill(3, 512, 0);
}

test "quickbatch.scheduler: priority, anti-starvation aging, and exclusive non-HOL admission" {
    var sched = try qb.Scheduler.init(std.testing.allocator, .{
        .max_batch_size = 2,
        .total_kv_pages = 256,
        .page_size = 8,
        .bytes_per_page = 1024,
        .max_prefill_chunk_tokens = 128,
        .interleave_prefill_chunk_tokens = 128,
    });
    defer sched.deinit();
    sched.starvation_age_steps = 4;

    const p = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };

    // Submit exclusive Req 1, exclusive Req 2, and non-exclusive Req 3.
    // Req 1 and Req 3 MUST admit together (Req 2 held for exclusivity without HOL-blocking Req 3!).
    try sched.submit(.{ .request_id = 1, .prompt_tokens = &p, .max_new_tokens = 2, .exclusive = true });
    try sched.submit(.{ .request_id = 2, .prompt_tokens = &p, .max_new_tokens = 2, .exclusive = true });
    try sched.submit(.{ .request_id = 3, .prompt_tokens = &p, .max_new_tokens = 2, .exclusive = false });

    const plan1 = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.prefill_chunk, plan1.stepKind());
    try std.testing.expectEqual(@as(u8, 2), plan1.item_count);
    try std.testing.expect(sched.slotForRequest(1) != null);
    try std.testing.expect(sched.slotForRequest(3) != null);
    try std.testing.expect(sched.slotForRequest(2) == null); // held for exclusivity

    // Cancel all three and test priority + anti-starvation aging.
    try std.testing.expect(sched.cancel(1));
    try std.testing.expect(sched.cancel(2));
    try std.testing.expect(sched.cancel(3));

    // Fill both slots with active requests, then queue a background request.
    try sched.submit(.{ .request_id = 10, .prompt_tokens = &p, .max_new_tokens = 10 });
    try sched.submit(.{ .request_id = 11, .prompt_tokens = &p, .max_new_tokens = 10 });
    _ = try sched.planNextStep();
    try sched.commitPrefill(10, 8, 0);
    try sched.commitPrefill(11, 8, 0);

    try sched.submit(.{ .request_id = 20, .prompt_tokens = &p, .max_new_tokens = 2, .priority = .background });

    // Advance 5 steps (> starvation_age_steps = 4) while slots 10 & 11 decode.
    for (0..5) |_| {
        _ = try sched.planNextStep();
        _ = try sched.commitDecode(10, &.{1}, false, 0);
        _ = try sched.commitDecode(11, &.{1}, false, 0);
    }

    // Now a fresh HIGH-priority request arrives, and slot 10 finishes freeing 1 slot.
    // Because Req 20 (background) exceeded `starvation_age_steps`, anti-starvation admits Req 20!
    try sched.submit(.{ .request_id = 21, .prompt_tokens = &p, .max_new_tokens = 2, .priority = .high });
    try std.testing.expect(sched.cancel(10));
    _ = try sched.planNextStep();
    try std.testing.expect(sched.slotForRequest(20) != null);
    try std.testing.expect(sched.slotForRequest(21) == null);
}

test "quickbatch.scheduler: B=64 saturated batch packing, deterministic order, cancellation, and zero page leaks" {
    var sched = try qb.Scheduler.init(std.testing.allocator, .{
        .max_batch_size = 64,
        .total_kv_pages = 512,
        .page_size = 16,
        .bytes_per_page = 1024,
        .max_prefill_chunk_tokens = 4096,
        .interleave_prefill_chunk_tokens = 1024,
        .max_draft_tokens = 4,
        .batch_spec_max_slots = 1,
    });
    defer sched.deinit();

    // Submit 70 requests (64 active + 6 queued), each with a distinct 16-token prompt.
    var prompts: [70][16]i32 = undefined;
    for (0..70) |i| {
        for (0..16) |j| {
            prompts[i][j] = @intCast(i * 100 + j + 1);
        }
        try sched.submit(.{
            .request_id = @intCast(i + 1),
            .prompt_tokens = &prompts[i],
            .max_new_tokens = 3,
            .speculative_enabled = true,
        });
    }
    try std.testing.expectEqual(@as(usize, 70), sched.pendingCount());

    // Plan prefill chunk: admits 64 slots, leaves 6 pending, packs all 64 * 16 = 1024 tokens in one chunk!
    const pre_plan = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.prefill_chunk, pre_plan.stepKind());
    try std.testing.expectEqual(@as(u8, 64), pre_plan.item_count);
    try std.testing.expectEqual(@as(u32, 1024), pre_plan.total_tokens);
    try std.testing.expectEqual(@as(usize, 6), sched.pendingCount());
    try std.testing.expectEqual(@as(usize, 64), sched.activeSlotCount());

    for (pre_plan.slice()) |item| {
        try sched.commitPrefill(item.request_id, item.token_count, 0);
    }

    // Saturated B=64 decode_batch: ascending `slot_id`, speculation automatically yielded (`draft_width == 0`)!
    const dec_plan = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.decode_batch, dec_plan.stepKind());
    try std.testing.expectEqual(@as(u8, 64), dec_plan.item_count);
    try std.testing.expectEqual(@as(u32, 64), dec_plan.total_tokens);
    for (dec_plan.slice(), 0..) |item, idx| {
        try std.testing.expectEqual(@as(u16, @intCast(idx)), item.slot_id);
        try std.testing.expectEqual(@as(u16, 0), item.draft_width);
        try std.testing.expectEqual(@as(u32, 1), item.token_count);
    }

    // Cancel 10 active decoding requests + 2 pending requests, plus duplicate/unknown cancel idempotence.
    for (1..11) |rid| {
        try std.testing.expect(sched.cancel(@intCast(rid)));
    }
    try std.testing.expect(!sched.cancel(1)); // idempotent
    try std.testing.expect(sched.cancel(65)); // pending
    try std.testing.expect(sched.cancel(66)); // pending
    try std.testing.expectEqual(@as(usize, 54), sched.activeSlotCount());
    try std.testing.expectEqual(@as(usize, 4), sched.pendingCount());

    // Drain remaining 4 pending + 54 active requests completely to idle.
    var guard: usize = 0;
    while (guard < 100) : (guard += 1) {
        const step = try sched.planNextStep();
        switch (step.stepKind()) {
            .idle => break,
            .prefill_chunk => {
                for (step.slice()) |item| {
                    try sched.commitPrefill(item.request_id, item.token_count, 0);
                }
            },
            .decode_batch => {
                for (step.slice()) |item| {
                    _ = try sched.commitDecode(item.request_id, &.{999}, false, 0);
                }
            },
        }
    }
    try std.testing.expect(guard < 100);
    try std.testing.expectEqual(@as(usize, 0), sched.activeSlotCount());
    try std.testing.expectEqual(@as(usize, 0), sched.pendingCount());

    // Evict entire radix cache and assert ZERO leaked KV pages and ZERO leaked memory bytes!
    _ = sched.evictFromCache(std.math.maxInt(u64));
    const st = sched.stats();
    try std.testing.expectEqual(@as(u32, 512), st.free_pages);
    try std.testing.expectEqual(@as(u32, 0), st.cached_pages);
    try std.testing.expectEqual(@as(u64, 0), st.live_reserved_bytes);
    try std.testing.expectEqual(@as(u64, 0), st.evictable_cache_bytes);
    try std.testing.expectEqual(sched.effectiveMemoryBudget(), st.available_memory_bytes);
}

// ── 4. Pinned C ABI Layout & End-to-End Functional Tests ─────────────────────

test "quickbatch.c_abi: pinned extern struct sizes and offsets match include/quickbatch.h" {
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(c_abi.QbVersion));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(c_abi.QbVersion, "abi_version"));
    try std.testing.expectEqual(@as(usize, 12), @offsetOf(c_abi.QbVersion, "patch"));

    try std.testing.expectEqual(@as(usize, 40), @sizeOf(c_abi.QbBill));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(c_abi.QbBill, "evictable"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(c_abi.QbBill, "reclaimable"));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(c_abi.QbBill, "chunk"));

    try std.testing.expectEqual(@as(usize, 32), @sizeOf(c_abi.QbPrefixMatch));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(c_abi.QbPrefixMatch, "exact_node_boundary"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(c_abi.QbPrefixMatch, "ssm_checkpoint_id"));

    try std.testing.expectEqual(@as(usize, 24), @sizeOf(c_abi.QbInsertResult));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(c_abi.QbInsertResult, "inserted_bytes"));

    try std.testing.expectEqual(@as(usize, 16), @sizeOf(c_abi.QbTrimResult));
    try std.testing.expectEqual(@as(usize, 12), @offsetOf(c_abi.QbTrimResult, "evicted_nodes"));

    try std.testing.expectEqual(@as(usize, 48), @sizeOf(c_abi.QbRadixStats));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(c_abi.QbRadixStats, "page_size"));

    try std.testing.expectEqual(@as(usize, 24), @sizeOf(c_abi.QbRollbackResult));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(c_abi.QbRollbackResult, "restored_ssm_handle"));

    try std.testing.expectEqual(@as(usize, 48), @sizeOf(c_abi.QbSlotInfo));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(c_abi.QbSlotInfo, "slot_id"));
    try std.testing.expectEqual(@as(usize, 44), @offsetOf(c_abi.QbSlotInfo, "kv_page_count"));

    try std.testing.expectEqual(@as(usize, 32), @sizeOf(c_abi.QbSlotPoolStats));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(c_abi.QbSlotPoolStats, "page_size"));

    try std.testing.expectEqual(@as(usize, 64), @sizeOf(c_abi.QbSchedulerConfig));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(c_abi.QbSchedulerConfig, "bytes_per_page"));
    try std.testing.expectEqual(@as(usize, 56), @offsetOf(c_abi.QbSchedulerConfig, "radix_max_bytes"));

    try std.testing.expectEqual(@as(usize, 40), @sizeOf(c_abi.QbStepItem));
    try std.testing.expectEqual(@as(usize, 12), @offsetOf(c_abi.QbStepItem, "token_offset"));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(c_abi.QbStepItem, "ssm_checkpoint_handle"));

    try std.testing.expectEqual(@as(usize, 2584), @sizeOf(c_abi.QbStepPlan));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(c_abi.QbStepPlan, "evicted_bytes"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(c_abi.QbStepPlan, "items"));

    try std.testing.expectEqual(@as(usize, 64), @sizeOf(c_abi.QbSchedulerStats));
    try std.testing.expectEqual(@as(usize, 56), @offsetOf(c_abi.QbSchedulerStats, "available_memory_bytes"));

    if (@sizeOf(usize) == 8) {
        try std.testing.expectEqual(@as(usize, 40), @sizeOf(c_abi.QbSubmitRequest));
        try std.testing.expectEqual(@as(usize, 32), @offsetOf(c_abi.QbSubmitRequest, "transient_extra_bytes"));
    }
}

test "quickbatch.c_abi: end-to-end version, radix, slot pool, and scheduler calls" {
    var ver: c_abi.QbVersion = .{};
    try std.testing.expectEqual(c_abi.QB_ABI_VERSION, c_abi.qb_version(&ver));
    try std.testing.expectEqual(c_abi.QB_ABI_VERSION, ver.abi_version);
    try std.testing.expectEqualStrings("0.2.0", std.mem.span(c_abi.qb_version_string()));

    // Radix C ABI round-trip.
    const rc = c_abi.qb_radix_create(4, 2048, 0) orelse return error.TestUnexpectedResult;
    defer c_abi.qb_radix_destroy(rc);
    const toks = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const pids = [_]u32{ 10, 11 };
    var ins: c_abi.QbInsertResult = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_radix_insert(rc, &toks, 8, &pids, 2, 0xCAFE, &ins));
    try std.testing.expectEqual(@as(u32, 2), ins.inserted_pages);
    try std.testing.expectEqual(@as(u64, 0), c_abi.qb_radix_reclaimable_for(rc, &toks, 8));

    var out_pages: [4]u32 = undefined;
    var m: c_abi.QbPrefixMatch = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_radix_match(rc, &toks, 8, &out_pages, 4, &m));
    try std.testing.expectEqual(@as(u32, 2), m.matched_pages);
    try std.testing.expectEqual(@as(u64, 0xCAFE), m.ssm_checkpoint_id);

    var leaf: u32 = 0;
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_radix_pin_match(rc, &m, &leaf));
    var rstats: c_abi.QbRadixStats = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_radix_stats(rc, &rstats));
    try std.testing.expectEqual(@as(u64, 4096), rstats.pinned_bytes);
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_radix_unpin_chain(rc, leaf));
    var trim_res: c_abi.QbTrimResult = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_radix_trim(rc, 4096, &out_pages, 4, &trim_res));
    try std.testing.expectEqual(@as(u32, 2), trim_res.freed_pages);

    // Slot Pool C ABI round-trip.
    const sp = c_abi.qb_slot_pool_create(8, 32, 4, 1024) orelse return error.TestUnexpectedResult;
    defer c_abi.qb_slot_pool_destroy(sp);
    var sid: u16 = 0;
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_acquire(sp, 77, &toks, 8, 8, 1, 0, &sid));
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_advance_prefill(sp, sid, 8, 0xBEEF));
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_transition(sp, sid, @intFromEnum(qb.SlotPhase.decoding)));
    const gen_toks = [_]i32{ 50, 51, 52 };
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_append_tokens(sp, sid, &gen_toks, 3, 0xDEAD));
    var rb: c_abi.QbRollbackResult = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_rewind_speculative(sp, sid, 3, &rb));
    try std.testing.expectEqual(@as(u32, 8), rb.new_kv_len);
    try std.testing.expectEqual(@as(u64, 0xBEEF), rb.restored_ssm_handle);
    var dec_ids: [8]u16 = undefined;
    try std.testing.expectEqual(@as(u32, 1), c_abi.qb_slot_decoding_ids(sp, &dec_ids, 8));
    try std.testing.expectEqual(sid, dec_ids[0]);
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_release(sp, sid));

    // Scheduler C ABI round-trip.
    var cfg: c_abi.QbSchedulerConfig = undefined;
    c_abi.qb_scheduler_config_default(&cfg);
    cfg.max_batch_size = 8;
    cfg.total_kv_pages = 64;
    cfg.page_size = 4;
    const sched = c_abi.qb_scheduler_create(&cfg) orelse return error.TestUnexpectedResult;
    defer c_abi.qb_scheduler_destroy(sched);

    var bill: c_abi.QbBill = .{};
    try std.testing.expectEqual(@intFromEnum(qb.AdmissionVerdict.admit), c_abi.qb_scheduler_check_admission(sched, &toks, 8, 4, 0, 0, &bill));
    const req: c_abi.QbSubmitRequest = .{
        .request_id = 500,
        .prompt_tokens = &toks,
        .prompt_len = 8,
        .max_new_tokens = 2,
        .priority = @intFromEnum(qb.Priority.high),
        .flags = qb.scheduler.SUBMIT_FLAG_SPECULATIVE,
    };
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_submit(sched, &req));

    var plan: c_abi.QbStepPlan = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_plan_step(sched, &plan));
    try std.testing.expectEqual(@as(u8, @intFromEnum(qb.StepKind.prefill_chunk)), plan.kind);
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_commit_prefill(sched, 500, 8, 0x1234));

    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_plan_step(sched, &plan));
    try std.testing.expectEqual(@as(u8, @intFromEnum(qb.StepKind.decode_batch)), plan.kind);
    var finished: bool = false;
    const acc = [_]i32{ 90, 91 };
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_commit_decode(sched, 500, &acc, 2, false, 0, &finished));
    try std.testing.expect(finished);

    var sstats: c_abi.QbSchedulerStats = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_stats(sched, &sstats));
    try std.testing.expectEqual(@as(u32, 0), sstats.active_slots);
    try std.testing.expectEqual(@as(u32, 2), sstats.cached_pages);

    // Null-argument safety checks.
    try std.testing.expectEqual(c_abi.QB_ERR_INVALID_ARG, c_abi.qb_scheduler_plan_step(null, &plan));
    try std.testing.expect(!c_abi.qb_scheduler_cancel(null, 500));
}
