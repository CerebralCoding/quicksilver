//! Headless unit tests for `quickstream` (ShardIndex, LayerPrefetchPlan/WindowStreamer,
//! HotSlabCache, TransferRing, SpscTokenRing, Utf8StreamBuffer, StopSequenceMatcher, formatSseDelta).

const std = @import("std");
const qst = @import("quickstream");

test "quickstream.weight_stream: ShardIndex.parseJson maps tensors and deduplicates shards" {
    const sample_json =
        \\{
        \\  "metadata": {
        \\    "total_size": 70000000000
        \\  },
        \\  "weight_map": {
        \\    "model.embed_tokens.weight": "model-00001-of-00003.safetensors",
        \\    "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00003.safetensors",
        \\    "model.layers.15.mlp.experts.3.gate_proj.weight": "model-00002-of-00003.safetensors",
        \\    "lm_head.weight": "model-00003-of-00003.safetensors"
        \\  }
        \\}
    ;

    var idx = try qst.ShardIndex.parseJson(std.testing.allocator, sample_json);
    defer idx.deinit();

    try std.testing.expectEqual(@as(usize, 4), idx.tensorCount());
    try std.testing.expectEqual(@as(usize, 3), idx.shardCount());
    try std.testing.expectEqual(@as(?u64, 70_000_000_000), idx.total_size_bytes);

    try std.testing.expectEqualStrings(
        "model-00001-of-00003.safetensors",
        idx.shardForTensor("model.embed_tokens.weight").?,
    );
    try std.testing.expectEqualStrings(
        "model-00002-of-00003.safetensors",
        idx.shardForTensor("model.layers.15.mlp.experts.3.gate_proj.weight").?,
    );
    try std.testing.expectEqualStrings(
        "model-00003-of-00003.safetensors",
        idx.shardForTensor("lm_head.weight").?,
    );
    try std.testing.expect(idx.shardForTensor("nonexistent.weight") == null);

    // Unique shard list is lexicographically sorted.
    const shards = idx.uniqueShards();
    try std.testing.expectEqualStrings("model-00001-of-00003.safetensors", shards[0]);
    try std.testing.expectEqualStrings("model-00002-of-00003.safetensors", shards[1]);
    try std.testing.expectEqualStrings("model-00003-of-00003.safetensors", shards[2]);

    // Malformed / missing weight_map rejects cleanly without leaking.
    try std.testing.expectError(
        error.InvalidIndexJson,
        qst.ShardIndex.parseJson(std.testing.allocator, "{\"metadata\":{}}"),
    );
    try std.testing.expectError(
        error.InvalidIndexJson,
        qst.ShardIndex.parseJson(std.testing.allocator, "{\"weight_map\":{\"a\":123}}"),
    );
}

test "quickstream.weight_stream: LayerPrefetchPlan madvise and WindowStreamer prefetch/evict window" {
    var plan = qst.LayerPrefetchPlan.init(std.testing.allocator);
    defer plan.deinit();

    const layer_bytes: usize = 100;
    for (0..6) |i| {
        try plan.addLayer(@intCast(i), i * layer_bytes, layer_bytes);
    }
    try std.testing.expectEqual(@as(usize, 6), plan.layerCount());
    try std.testing.expectEqual(@as(usize, 600), plan.totalBytes());
    try std.testing.expectEqual(@as(usize, 200), plan.rangeForLayer(2).?.offset);

    // Safe no-op on len == 0 even with arbitrary pointer.
    var dummy: [1]u8 = .{0};
    try qst.LayerPrefetchPlan.adviseWillNeed(&dummy, 0, 0);
    try qst.LayerPrefetchPlan.adviseDontNeed(&dummy, 0, 0);

    // Live page-aligned madvise on a real OS-mapped page buffer (both aligned and unaligned offset).
    const page_sz = std.heap.pageSize();
    const mapped = try std.heap.page_allocator.alloc(u8, page_sz * 2);
    defer std.heap.page_allocator.free(mapped);
    try qst.LayerPrefetchPlan.adviseWillNeed(mapped.ptr, 128, page_sz);
    try qst.LayerPrefetchPlan.adviseDontNeed(mapped.ptr, 128, page_sz);

    // Sliding window: 6 layers * 100 B, lookahead = 2 (wants 3 layers), budget = 300 B.
    var streamer = try qst.WindowStreamer.init(std.testing.allocator, &plan, 2, 300);
    defer streamer.deinit();

    var s0 = try streamer.advanceToLayer(0);
    defer s0.deinit();
    try std.testing.expectEqual(@as(u32, 0), streamer.active_layer);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2 }, s0.prefetch);
    try std.testing.expectEqual(@as(usize, 0), s0.evict.len);
    try std.testing.expectEqual(@as(usize, 300), streamer.resident_bytes);

    var s1 = try streamer.advanceToLayer(1);
    defer s1.deinit();
    try std.testing.expectEqualSlices(u32, &.{0}, s1.evict);
    try std.testing.expectEqualSlices(u32, &.{3}, s1.prefetch);
    try std.testing.expectEqual(@as(usize, 300), streamer.resident_bytes);
    try std.testing.expect(!streamer.isResident(0));
    try std.testing.expect(streamer.isResident(3));

    var s2 = try streamer.advanceToLayer(2);
    defer s2.deinit();
    try std.testing.expectEqualSlices(u32, &.{1}, s2.evict);
    try std.testing.expectEqualSlices(u32, &.{4}, s2.prefetch);

    var s3 = try streamer.advanceToLayer(3);
    defer s3.deinit();
    try std.testing.expectEqualSlices(u32, &.{2}, s3.evict);
    try std.testing.expectEqualSlices(u32, &.{5}, s3.prefetch);

    // Layer 4 window {4, 5} is already completely resident -> no churn.
    var s4 = try streamer.advanceToLayer(4);
    defer s4.deinit();
    try std.testing.expectEqual(@as(usize, 0), s4.evict.len);
    try std.testing.expectEqual(@as(usize, 0), s4.prefetch.len);

    // Next token wraps back to layer 0: evicts {3, 4, 5} in deterministic LRU order and prefetches {0, 1, 2}.
    var wrap = try streamer.advanceToLayer(0);
    defer wrap.deinit();
    try std.testing.expectEqualSlices(u32, &.{ 3, 4, 5 }, wrap.evict);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2 }, wrap.prefetch);
    try std.testing.expectEqual(@as(usize, 300), streamer.resident_bytes);

    // Tight budget (200 B < 3-layer window) still strictly enforces resident_bytes <= max_resident_bytes.
    var tight = try qst.WindowStreamer.init(std.testing.allocator, &plan, 2, 200);
    defer tight.deinit();
    var ts0 = try tight.advanceToLayer(0);
    defer ts0.deinit();
    try std.testing.expectEqualSlices(u32, &.{ 0, 1 }, ts0.prefetch);
    try std.testing.expectEqual(@as(usize, 200), tight.resident_bytes);

    try std.testing.expectError(error.InvalidLayer, streamer.advanceToLayer(99));
}

test "quickstream.weight_stream: HotSlabCache deterministic LRU, pinning, and evictToFit" {
    var cache = qst.HotSlabCache.init(std.testing.allocator, 300);
    defer cache.deinit();

    try std.testing.expectEqual(qst.TouchOutcome.miss_inserted, try cache.touch(10, 100));
    try std.testing.expectEqual(qst.TouchOutcome.miss_inserted, try cache.touch(20, 100));
    try std.testing.expectEqual(qst.TouchOutcome.miss_inserted, try cache.touch(30, 100));
    try std.testing.expectEqual(@as(usize, 300), cache.resident_bytes);
    try std.testing.expectEqual(@as(u64, 0), cache.hits);
    try std.testing.expectEqual(@as(u64, 3), cache.misses);

    // Pin the oldest slab (10) and touch slab (20) so slab (30) is newer than (20)? Wait:
    // After touching (20), LRU order of unpinned slabs is: 30 (oldest) -> 20 (newest).
    try std.testing.expect(cache.pin(10));
    try std.testing.expectEqual(qst.TouchOutcome.hit, try cache.touch(20, 100));
    try std.testing.expectEqual(@as(u64, 1), cache.hits);

    // Inserting slab 40 (100 B) must spare pinned slab 10 and hot slab 20, evicting slab 30!
    try std.testing.expectEqual(qst.TouchOutcome.miss_inserted, try cache.touch(40, 100));
    try std.testing.expect(cache.isResident(10));
    try std.testing.expect(cache.isResident(20));
    try std.testing.expect(!cache.isResident(30));
    try std.testing.expect(cache.isResident(40));
    try std.testing.expectEqual(@as(u64, 1), cache.evictions);

    // Pin all resident slabs -> inserting slab 50 cannot evict anything and returns miss_rejected.
    try std.testing.expect(cache.pin(20));
    try std.testing.expect(cache.pin(40));
    try std.testing.expectEqual(qst.TouchOutcome.miss_rejected, try cache.touch(50, 100));
    try std.testing.expect(!cache.isResident(50));
    try std.testing.expectEqual(@as(usize, 300), cache.resident_bytes);

    // Unpin oldest slab (10) -> explicit evictToFit(100) frees exactly slab 10 (100 B).
    try std.testing.expect(cache.unpin(10));
    const freed = cache.evictToFit(100);
    try std.testing.expectEqual(@as(usize, 100), freed);
    try std.testing.expect(!cache.isResident(10));
    try std.testing.expectEqual(@as(usize, 200), cache.resident_bytes);
    try std.testing.expectEqual(@as(usize, 100), cache.availableBytes());
}

test "quickstream.transfer_ring: double and triple-buffered zero-alloc staging lifecycle" {
    try std.testing.expectError(error.InvalidConfig, qst.TransferRing.init(std.testing.allocator, 0, 64));
    try std.testing.expectError(error.InvalidConfig, qst.TransferRing.init(std.testing.allocator, 2, 0));

    // Double-buffered ring (2 slots x 64 bytes).
    var dbl = try qst.TransferRing.init(std.testing.allocator, 2, 64);
    defer dbl.deinit();

    const a = dbl.acquireStaging().?;
    try std.testing.expectEqual(@as(usize, 0), a.slot_idx);
    try std.testing.expectEqual(qst.SlotState.staging, a.state);
    @memcpy(a.buf[0..5], "alpha");
    try dbl.markInFlight(a.slot_idx, 1, 5);

    const b = dbl.acquireStaging().?;
    try std.testing.expectEqual(@as(usize, 1), b.slot_idx);
    @memcpy(b.buf[0..4], "beta");
    try dbl.markInFlight(b.slot_idx, 2, 4);

    // Both slots in flight -> acquireStaging returns null, releaseSlot rejects in-flight DMA slot.
    try std.testing.expect(dbl.acquireStaging() == null);
    try std.testing.expectEqual(@as(usize, 2), dbl.inFlightCount());
    try std.testing.expectError(error.SlotInFlight, dbl.releaseSlot(0));
    try std.testing.expect(dbl.peekReady() == null);

    // Complete generation 1 -> only slot 0 becomes ready.
    try std.testing.expectEqual(@as(usize, 1), dbl.completeGeneration(1));
    try std.testing.expectEqual(@as(usize, 1), dbl.inFlightCount());
    const r0 = dbl.peekReady().?;
    try std.testing.expectEqual(@as(usize, 0), r0.slot_idx);
    try std.testing.expectEqual(@as(u64, 1), r0.generation);
    try std.testing.expectEqualStrings("alpha", r0.payload());
    try dbl.releaseSlot(r0.slot_idx);

    // Freed slot 0 can immediately be re-acquired for generation 3 while generation 2 is in flight!
    const c = dbl.acquireStaging().?;
    try std.testing.expectEqual(@as(usize, 0), c.slot_idx);
    try std.testing.expectError(error.PayloadTooLarge, dbl.markInFlight(c.slot_idx, 3, 65));
    @memcpy(c.buf[0..5], "gamma");
    try dbl.markInFlight(c.slot_idx, 3, 5);

    // Cumulative fence gen=3 completes both gen 2 (slot 1) and gen 3 (slot 0); peekReady returns FIFO by gen!
    try std.testing.expectEqual(@as(usize, 2), dbl.completeGeneration(3));
    try std.testing.expectEqual(@as(usize, 0), dbl.inFlightCount());

    const r1 = dbl.peekReady().?;
    try std.testing.expectEqual(@as(u64, 2), r1.generation);
    try std.testing.expectEqualStrings("beta", r1.payload());
    try dbl.releaseSlot(r1.slot_idx);

    const r2 = dbl.peekReady().?;
    try std.testing.expectEqual(@as(u64, 3), r2.generation);
    try std.testing.expectEqualStrings("gamma", r2.payload());
    try dbl.releaseSlot(r2.slot_idx);
    try std.testing.expect(dbl.peekReady() == null);

    // Triple-buffered ring (3 slots x 32 bytes): stage 3 concurrent slots and round-robin recycle.
    var tri = try qst.TransferRing.init(std.testing.allocator, 3, 32);
    defer tri.deinit();
    for (0..3) |i| {
        const s = tri.acquireStaging().?;
        try std.testing.expectEqual(i, s.slot_idx);
        try tri.markInFlight(s.slot_idx, @as(u64, @intCast(i + 10)), 8);
    }
    try std.testing.expect(tri.acquireStaging() == null);
    try std.testing.expectEqual(@as(usize, 3), tri.inFlightCount());
    try std.testing.expectEqual(@as(usize, 3), tri.completeGeneration(12));
    for (0..3) |i| {
        const ready = tri.peekReady().?;
        try std.testing.expectEqual(@as(u64, @intCast(i + 10)), ready.generation);
        try tri.releaseSlot(ready.slot_idx);
    }
    try std.testing.expectEqual(@as(usize, 3), tri.idleCount());
}

test "quickstream.token_stream: SpscTokenRing wrap-around, full, empty, and reset" {
    const Ring4 = qst.SpscTokenRing(4);
    var ring = Ring4.init();

    try std.testing.expect(ring.isEmpty());
    try std.testing.expect(!ring.isFull());
    try std.testing.expectEqual(@as(usize, 0), ring.len());
    try std.testing.expect(ring.tryPop() == null);

    // Fill all 4 slots.
    for (0..4) |i| {
        const ok = ring.tryPush(.{
            .token_id = @intCast(100 + i),
            .logprob = -0.25 * @as(f32, @floatFromInt(i)),
            .finish_reason = if (i == 3) .stop else .none,
            .timestamp_ns = @intCast(1000 + i),
        });
        try std.testing.expect(ok);
    }
    try std.testing.expect(ring.isFull());
    try std.testing.expectEqual(@as(usize, 4), ring.len());
    // 5th push fails when full.
    try std.testing.expect(!ring.tryPush(.{ .token_id = 999 }));

    // Pop 2, push 2 to exercise wrap-around across the ring boundary, repeatedly.
    var next_push: u32 = 104;
    var next_expect: u32 = 100;
    for (0..10) |_| {
        for (0..2) |_| {
            const ev = ring.tryPop().?;
            try std.testing.expectEqual(next_expect, ev.token_id);
            next_expect += 1;
        }
        try std.testing.expectEqual(@as(usize, 2), ring.len());
        for (0..2) |_| {
            try std.testing.expect(ring.tryPush(.{ .token_id = next_push, .timestamp_ns = next_push }));
            next_push += 1;
        }
        try std.testing.expect(ring.isFull());
    }

    // Drain remaining 4 items.
    for (0..4) |_| {
        const ev = ring.tryPop().?;
        try std.testing.expectEqual(next_expect, ev.token_id);
        next_expect += 1;
    }
    try std.testing.expect(ring.isEmpty());
    try std.testing.expect(ring.tryPop() == null);

    // Reset clears buffered elements.
    try std.testing.expect(ring.tryPush(.{ .token_id = 7 }));
    ring.reset();
    try std.testing.expect(ring.isEmpty());
    try std.testing.expect(ring.tryPop() == null);
}

test "quickstream.token_stream: Utf8StreamBuffer holds split 4-byte emoji across 3 pushes" {
    var ubuf = qst.Utf8StreamBuffer.init(std.testing.allocator);
    defer ubuf.deinit();

    // U+1F680 ROCKET '🚀' = F0 9F 9A 80, split across 3 chunks: [F0], [9F, 9A], [80, '!'].
    const p1 = try ubuf.push("Go \xF0");
    defer std.testing.allocator.free(p1);
    try std.testing.expectEqualStrings("Go ", p1);
    try std.testing.expectEqual(@as(usize, 1), ubuf.pendingLen());

    const p2 = try ubuf.push("\x9F\x9A");
    defer std.testing.allocator.free(p2);
    try std.testing.expectEqualStrings("", p2);
    try std.testing.expectEqual(@as(usize, 3), ubuf.pendingLen());

    const p3 = try ubuf.push("\x80!");
    defer std.testing.allocator.free(p3);
    try std.testing.expectEqualStrings("🚀!", p3);
    try std.testing.expectEqual(@as(usize, 0), ubuf.pendingLen());

    // Split 2-byte ('é' = C3 A9) and 3-byte ('中' = E4 B8 AD) codepoints.
    const c1 = try ubuf.push("\xC3");
    defer std.testing.allocator.free(c1);
    try std.testing.expectEqualStrings("", c1);

    const c2 = try ubuf.push("\xA9\xE4\xB8");
    defer std.testing.allocator.free(c2);
    try std.testing.expectEqualStrings("é", c2);

    const c3 = try ubuf.push("\xAD");
    defer std.testing.allocator.free(c3);
    try std.testing.expectEqualStrings("中", c3);

    // Stream ending mid-codepoint flushes U+FFFD cleanly via flushRemainder().
    const trunc = try ubuf.push("\xF0\x9F");
    defer std.testing.allocator.free(trunc);
    try std.testing.expectEqualStrings("", trunc);
    try std.testing.expectEqual(@as(usize, 2), ubuf.pendingLen());

    const rem = try ubuf.flushRemainder();
    defer std.testing.allocator.free(rem);
    try std.testing.expectEqualStrings("\u{FFFD}", rem);
    try std.testing.expectEqual(@as(usize, 0), ubuf.pendingLen());

    // Empty flushRemainder returns empty slice.
    const empty_rem = try ubuf.flushRemainder();
    defer std.testing.allocator.free(empty_rem);
    try std.testing.expectEqualStrings("", empty_rem);
}

test "quickstream.token_stream: StopSequenceMatcher holds partial prefix and detects split stop" {
    var matcher = try qst.StopSequenceMatcher.init(std.testing.allocator, &.{ "<|im_end|>", "\nUser:" });
    defer matcher.deinit();

    // False-alarm partial prefix: "<|im" held, then resolved by "age" -> released intact.
    var r1 = try matcher.checkAndHold("Look <|im");
    defer r1.deinit();
    try std.testing.expectEqualStrings("Look ", r1.emit);
    try std.testing.expect(r1.matched_stop == null);
    try std.testing.expectEqual(@as(usize, 4), matcher.pendingLen());

    var r2 = try matcher.checkAndHold("age ok");
    defer r2.deinit();
    try std.testing.expectEqualStrings("<|image ok", r2.emit);
    try std.testing.expect(r2.matched_stop == null);
    try std.testing.expectEqual(@as(usize, 0), matcher.pendingLen());

    // True stop split across 3 chunks: "Done<|im" + "_en" + "d|>ignored".
    var r3 = try matcher.checkAndHold("Done<|im");
    defer r3.deinit();
    try std.testing.expectEqualStrings("Done", r3.emit);
    try std.testing.expect(r3.matched_stop == null);

    var r4 = try matcher.checkAndHold("_en");
    defer r4.deinit();
    try std.testing.expectEqualStrings("", r4.emit);
    try std.testing.expect(r4.matched_stop == null);

    var r5 = try matcher.checkAndHold("d|>ignored");
    defer r5.deinit();
    try std.testing.expectEqualStrings("", r5.emit);
    try std.testing.expectEqualStrings("<|im_end|>", r5.matched_stop.?);
    try std.testing.expect(matcher.isStopped());

    // Subsequent pushes after stop remain suppressed.
    var r6 = try matcher.checkAndHold("more tokens");
    defer r6.deinit();
    try std.testing.expectEqualStrings("", r6.emit);
    try std.testing.expectEqualStrings("<|im_end|>", r6.matched_stop.?);

    // Flush returns held partial prefix when generation ends without matching a stop.
    matcher.reset();
    var r7 = try matcher.checkAndHold("Hi\nUs");
    defer r7.deinit();
    try std.testing.expectEqualStrings("Hi", r7.emit);
    const tail = try matcher.flush();
    defer std.testing.allocator.free(tail);
    try std.testing.expectEqualStrings("\nUs", tail);
}

test "quickstream.token_stream: formatSseDelta escapes JSON and formats OpenAI chunks" {
    const raw_content = "line1\n\"quoted\"\\slash\t\x07🚀";
    const chunk = try qst.formatSseDelta(
        std.testing.allocator,
        "chatcmpl-42",
        "qwen4-35b-hint8",
        raw_content,
        .none,
    );
    defer std.testing.allocator.free(chunk);

    try std.testing.expect(std.mem.startsWith(u8, chunk, "data: "));
    try std.testing.expect(std.mem.endsWith(u8, chunk, "\n\n"));

    // Parse the JSON body to prove strict RFC 8259 validity and exact escaping round-trip.
    const json_body = chunk["data: ".len .. chunk.len - "\n\n".len];
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, json_body, .{});
    defer parsed.deinit();

    const root_obj = parsed.value.object;
    try std.testing.expectEqualStrings("chatcmpl-42", root_obj.get("id").?.string);
    try std.testing.expectEqualStrings("chat.completion.chunk", root_obj.get("object").?.string);
    try std.testing.expectEqualStrings("qwen4-35b-hint8", root_obj.get("model").?.string);

    const choice0 = root_obj.get("choices").?.array.items[0].object;
    try std.testing.expectEqual(@as(i64, 0), choice0.get("index").?.integer);
    try std.testing.expectEqualStrings(raw_content, choice0.get("delta").?.object.get("content").?.string);
    try std.testing.expect(choice0.get("finish_reason").? == .null);

    // Terminal stop chunk with null content and finish_reason="stop".
    const end_chunk = try qst.formatSseDelta(
        std.testing.allocator,
        "chatcmpl-42",
        "qwen4-35b-hint8",
        null,
        .stop,
    );
    defer std.testing.allocator.free(end_chunk);
    const end_body = end_chunk["data: ".len .. end_chunk.len - "\n\n".len];
    var parsed_end = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, end_body, .{});
    defer parsed_end.deinit();

    const end_choice0 = parsed_end.value.object.get("choices").?.array.items[0].object;
    try std.testing.expectEqual(@as(usize, 0), end_choice0.get("delta").?.object.count());
    try std.testing.expectEqualStrings("stop", end_choice0.get("finish_reason").?.string);
}
