//! Comprehensive headless unit & end-to-end contract test suite for `quickengine`.
//!
//! Runs 100% on CPU with a deterministic mock `QsModelVtable` (zero GPU/Metal calls,
//! zero `mlx-serve-kit`, zero `libmlx`).

const std = @import("std");
const qe = @import("quickengine");
const abi = qe.engine_abi;
const mv = qe.model_vtable;
const sampler = qe.sampler;
const runtime = qe.runtime;

const testing = std.testing;

// ── Deterministic Mock Model Backend (`QsModelVtable`) ───────────────────────

const MockSlot = struct {
    in_use: bool = false,
    tokens: [512]u32 = @splat(0),
    len: u32 = 0,
    logits: [MockModel.vocab_size]f32 = @splat(0),
};

const MockModel = struct {
    const vocab_size: usize = 32;
    const max_slots: usize = 8;

    mu: std.Io.Mutex = .init,
    slots: [max_slots]MockSlot = @splat(.{}),
    verify_logits: [runtime.max_draft_cap + 1][vocab_size]f32 = undefined,

    // Prefix cache (single saved sequence for testing cache hits & trim)
    cached_prefix: [512]u32 = @splat(0),
    cached_len: u32 = 0,
    cache_bytes: std.atomic.Value(u64) = .init(4096),

    // Configuration knobs
    context_window: u32 = 256,
    max_concurrent: u32 = 4,
    prefill_chunk_size: u32 = 3,
    max_draft_tokens: u32 = 3,
    draft_mismatch_pos: u32 = 2, // intentionally mismatch at draft index 2 to exercise rewind_slot
    cycle_mod: u32 = 0, // if > 0, next token cycles mod `cycle_mod` (for repetition-loop test)

    // Telemetry counters
    prefill_calls: std.atomic.Value(u32) = .init(0),
    decode_calls: std.atomic.Value(u32) = .init(0),
    max_batch_seen: std.atomic.Value(u32) = .init(0),
    draft_calls: std.atomic.Value(u32) = .init(0),
    verify_calls: std.atomic.Value(u32) = .init(0),
    rewind_calls: std.atomic.Value(u32) = .init(0),

    fn fillLogits(self: *const MockModel, prev_tok: u32, out: *[vocab_size]f32) void {
        const primary: u32 = if (self.cycle_mod > 0)
            (prev_tok + 1) % self.cycle_mod
        else
            (prev_tok + 1) % @as(u32, vocab_size);
        const secondary: u32 = (primary + 3) % @as(u32, vocab_size);
        const tertiary: u32 = (primary + 7) % @as(u32, vocab_size);
        for (out, 0..) |*v, i| {
            const idx: u32 = @intCast(i);
            if (idx == primary) {
                v.* = 4.0;
            } else if (idx == secondary) {
                v.* = 3.2;
            } else if (idx == tertiary) {
                v.* = 2.6;
            } else {
                v.* = -2.0;
            }
        }
    }

    fn cast(raw: *anyopaque) *MockModel {
        return @ptrCast(@alignCast(raw));
    }

    fn probe(model_dir: abi.Str, _: abi.Str, out: *abi.Verdict) callconv(.c) bool {
        const dir = abi.items(u8, model_dir);
        if (std.mem.startsWith(u8, dir, "mock://")) {
            out.* = abi.Verdict.ok;
            return true;
        }
        out.* = abi.Verdict.refuse(.unsupported, "not a mock:// model");
        return false;
    }

    fn loadBytes(_: *const abi.Open, bytes: *u64) callconv(.c) abi.Verdict {
        bytes.* = 16 * 1024 * 1024;
        return abi.Verdict.ok;
    }

    fn contextFor(o: *const abi.Open, out: *u32) callconv(.c) abi.Verdict {
        out.* = if (o.context > 0) o.context else 256;
        return abi.Verdict.ok;
    }

    const default_eos = [_]u32{31};

    fn open(o: *const abi.Open, out_info: *mv.QsModelInfo, out_v: *abi.Verdict) callconv(.c) ?*anyopaque {
        const m = std.heap.smp_allocator.create(MockModel) catch {
            out_v.* = abi.Verdict.refuse(.failed, "out of memory");
            return null;
        };
        m.* = .{};
        m.context_window = if (o.context > 0) o.context else 256;
        const dir = abi.items(u8, o.model_dir);
        if (std.mem.eql(u8, dir, "mock://loop")) {
            m.cycle_mod = 3; // emits 1, 2, 0, 1, 2, 0, ...
            m.max_draft_tokens = 0;
        } else if (std.mem.eql(u8, dir, "mock://nodraft")) {
            m.max_draft_tokens = 0;
        }

        out_info.* = .{
            .name = abi.Str.of("mock-qwen"),
            .version = abi.Str.of("0.1.0"),
            .vocab_size = vocab_size,
            .context_window = m.context_window,
            .max_concurrent = m.max_concurrent,
            .prefill_chunk_size = m.prefill_chunk_size,
            .max_draft_tokens = m.max_draft_tokens,
            .eos = abi.span(u32, &default_eos),
            .has_prefix_cache = true,
            .owns_tokenizer = false,
            .owns_template = false,
        };
        out_v.* = abi.Verdict.ok;
        return @ptrCast(m);
    }

    fn close(raw: *anyopaque) callconv(.c) void {
        const m = cast(raw);
        std.heap.smp_allocator.destroy(m);
    }

    fn allocSlot(
        raw: *anyopaque,
        _: u64,
        prompt: abi.Span(u32),
        hint: *const abi.CacheHint,
        out_slot: *u32,
        out_cached: *u32,
    ) callconv(.c) abi.Verdict {
        const m = cast(raw);
        const p = abi.items(u32, prompt);
        for (&m.slots, 0..) |*slot, i| {
            if (!slot.in_use) {
                slot.in_use = true;
                slot.len = 0;
                var cached: u32 = 0;
                if (!hint.cold and m.cached_len > 0) {
                    const lim = @min(@as(usize, m.cached_len), p.len);
                    var k: usize = 0;
                    while (k < lim and m.cached_prefix[k] == p[k]) : (k += 1) {
                        slot.tokens[k] = p[k];
                    }
                    cached = @intCast(k);
                    slot.len = cached;
                }
                out_slot.* = @intCast(i);
                out_cached.* = cached;
                return abi.Verdict.ok;
            }
        }
        return abi.Verdict.refuse(.busy, "no mock slots available");
    }

    fn freeSlot(raw: *anyopaque, slot_id: u32, keep_prefix: bool, _: u64) callconv(.c) void {
        const m = cast(raw);
        const slot = &m.slots[slot_id];
        if (keep_prefix and slot.len > 0) {
            const n = @min(@as(usize, slot.len), m.cached_prefix.len);
            @memcpy(m.cached_prefix[0..n], slot.tokens[0..n]);
            m.cached_len = @intCast(n);
            m.cache_bytes.store(@as(u64, n) * 256, .release);
        }
        slot.in_use = false;
        slot.len = 0;
    }

    fn rewindSlot(raw: *anyopaque, slot_id: u32, new_len: u32) callconv(.c) abi.Verdict {
        const m = cast(raw);
        const slot = &m.slots[slot_id];
        if (new_len > slot.len) return abi.Verdict.refuse(.failed, "invalid rewind length");
        slot.len = new_len;
        _ = m.rewind_calls.fetchAdd(1, .monotonic);
        return abi.Verdict.ok;
    }

    fn prefill(
        raw: *anyopaque,
        slot_id: u32,
        tokens: abi.Span(u32),
        pos_offset: u32,
        is_last_chunk: bool,
        out_logits: *mv.QsLogitsView,
    ) callconv(.c) abi.Verdict {
        const m = cast(raw);
        const slot = &m.slots[slot_id];
        const toks = abi.items(u32, tokens);
        if (pos_offset != slot.len) return abi.Verdict.refuse(.failed, "prefill offset mismatch");
        var last_tok: u32 = 0;
        for (toks, 0..) |t, i| {
            const idx = pos_offset + @as(u32, @intCast(i));
            if (idx < slot.tokens.len) slot.tokens[idx] = t;
            last_tok = t;
        }
        slot.len = pos_offset + @as(u32, @intCast(toks.len));
        _ = m.prefill_calls.fetchAdd(1, .monotonic);
        if (is_last_chunk and slot.len > 0) {
            const seed_tok = if (toks.len > 0) last_tok else slot.tokens[@min(slot.len - 1, @as(u32, @intCast(slot.tokens.len - 1)))];
            m.fillLogits(seed_tok, &slot.logits);
            out_logits.* = mv.QsLogitsView.fromF32(&slot.logits);
        }
        return abi.Verdict.ok;
    }

    fn decodeStep(
        raw: *anyopaque,
        slots_sp: abi.Span(u32),
        tokens_sp: abi.Span(u32),
        out_logits: [*]mv.QsLogitsView,
    ) callconv(.c) abi.Verdict {
        const m = cast(raw);
        const sids = abi.items(u32, slots_sp);
        const toks = abi.items(u32, tokens_sp);
        _ = m.decode_calls.fetchAdd(1, .monotonic);
        const cur_b: u32 = @intCast(sids.len);
        var prev_max = m.max_batch_seen.load(.monotonic);
        while (cur_b > prev_max) {
            if (m.max_batch_seen.cmpxchgWeak(prev_max, cur_b, .monotonic, .monotonic)) |actual| {
                prev_max = actual;
            } else break;
        }
        for (sids, toks, 0..) |sid, tok, i| {
            const slot = &m.slots[sid];
            if (slot.len < slot.tokens.len) slot.tokens[slot.len] = tok;
            slot.len += 1;
            m.fillLogits(tok, &slot.logits);
            out_logits[i] = mv.QsLogitsView.fromF32(&slot.logits);
        }
        return abi.Verdict.ok;
    }

    fn draftStep(
        raw: *anyopaque,
        _: u32,
        last_token: u32,
        max_draft: u32,
        out_draft_tokens: [*]u32,
        out_draft_probs: ?[*]f32,
        out_n_draft: *u32,
    ) callconv(.c) abi.Verdict {
        const m = cast(raw);
        _ = m.draft_calls.fetchAdd(1, .monotonic);
        var cur = last_token;
        const n = @min(max_draft, m.max_draft_tokens);
        for (0..n) |i| {
            var next = (cur + 1) % @as(u32, vocab_size);
            if (i == m.draft_mismatch_pos) {
                // Deliberately mispredict at `draft_mismatch_pos` so verify rejects & rewinds!
                next = (next + 5) % @as(u32, vocab_size);
            }
            out_draft_tokens[i] = next;
            if (out_draft_probs) |dp| dp[i] = 0.7;
            cur = next;
        }
        out_n_draft.* = n;
        return abi.Verdict.ok;
    }

    fn verifyStep(
        raw: *anyopaque,
        slot_id: u32,
        root_token: u32,
        draft_sp: abi.Span(u32),
        out_logits: [*]mv.QsLogitsView,
    ) callconv(.c) abi.Verdict {
        const m = cast(raw);
        const slot = &m.slots[slot_id];
        const drafts = abi.items(u32, draft_sp);
        _ = m.verify_calls.fetchAdd(1, .monotonic);

        // Append root_token + drafts[0..k] to KV and generate logits for each position.
        if (slot.len < slot.tokens.len) slot.tokens[slot.len] = root_token;
        slot.len += 1;
        m.fillLogits(root_token, &m.verify_logits[0]);
        out_logits[0] = mv.QsLogitsView.fromF32(&m.verify_logits[0]);

        for (drafts, 0..) |dt, i| {
            if (slot.len < slot.tokens.len) slot.tokens[slot.len] = dt;
            slot.len += 1;
            m.fillLogits(dt, &m.verify_logits[i + 1]);
            out_logits[i + 1] = mv.QsLogitsView.fromF32(&m.verify_logits[i + 1]);
        }
        return abi.Verdict.ok;
    }

    fn memoryStats(raw: *anyopaque, out: *abi.Memory) callconv(.c) void {
        const m = cast(raw);
        const c = m.cache_bytes.load(.acquire);
        out.* = .{
            .active = 16 * 1024 * 1024,
            .cache = c,
            .peak = 16 * 1024 * 1024 + c,
        };
    }

    fn trim(raw: *anyopaque, want_bytes: u64) callconv(.c) u64 {
        const m = cast(raw);
        _ = want_bytes;
        const prev = m.cache_bytes.swap(0, .acq_rel);
        m.cached_len = 0;
        return prev;
    }

    const vtable: mv.QsModelVtable = .{
        .name = abi.Str.of("mock-qwen"),
        .model_version = abi.Str.of("0.1.0"),
        .probe = probe,
        .load_bytes = loadBytes,
        .context_for = contextFor,
        .open = open,
        .close = close,
        .alloc_slot = allocSlot,
        .free_slot = freeSlot,
        .rewind_slot = rewindSlot,
        .prefill = prefill,
        .decode_step = decodeStep,
        .draft_step = draftStep,
        .verify_step = verifyStep,
        .memory_stats = memoryStats,
        .trim = trim,
    };
};

// ── Test Host & Sink Collector ───────────────────────────────────────────────

const TestHost = struct {
    todo_net: std.atomic.Value(i64) = .init(0),
    done_net: std.atomic.Value(i64) = .init(0),
    saw_progress: std.atomic.Value(bool) = .init(false),

    fn host(self: *TestHost) abi.Host {
        return .{
            .ctx = self,
            .log = onLog,
            .wake = onWake,
            .progress = onProgress,
        };
    }

    fn onLog(_: *anyopaque, _: u8, _: abi.Str) callconv(.c) void {}
    fn onWake(_: *anyopaque) callconv(.c) void {}
    fn onProgress(ctx: *anyopaque, what: abi.Progress, delta: i64) callconv(.c) void {
        const h: *TestHost = @ptrCast(@alignCast(ctx));
        h.saw_progress.store(true, .release);
        switch (what) {
            .prefill_todo => _ = h.todo_net.fetchAdd(delta, .monotonic),
            .prefill_done => _ = h.done_net.fetchAdd(delta, .monotonic),
            else => {},
        }
    }
};

const CollectedReq = struct {
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    kinds: [256]abi.EventKind = undefined,
    n_events: usize = 0,
    tokens: [512]u32 = undefined,
    n_tokens: usize = 0,
    n_logprobs: usize = 0,
    cached: u32 = 0,
    prompt_tokens: u32 = 0,
    prefilled_count: u32 = 0,
    finished_count: u32 = 0,
    reason: abi.Reason = .stop,
    stats: abi.Stats = .{},
    finish_details_buf: [64]u8 = undefined,
    finish_details_len: usize = 0,
    loop_trim_start: u64 = std.math.maxInt(u64),
    stop_after_tokens: usize = std.math.maxInt(usize),
    gate_callback: bool = false,
    gate_hit: std.atomic.Value(bool) = .init(false),
    gate_release: std.atomic.Value(bool) = .init(false),

    fn sink(self: *CollectedReq) abi.Sink {
        return .{ .ctx = self, .event = onEvent };
    }

    fn onEvent(ctx: *anyopaque, _: u64, ev: *const abi.Event) callconv(.c) abi.Action {
        const c: *CollectedReq = @ptrCast(@alignCast(ctx));

        if (c.gate_callback and ev.kind == .tokens) {
            c.gate_hit.store(true, .release);
            while (!c.gate_release.load(.acquire)) {
                std.atomic.spinLoopHint();
            }
        }

        c.mu.lockUncancelable(runtime.io);
        defer c.mu.unlock(runtime.io);

        if (c.n_events < c.kinds.len) {
            c.kinds[c.n_events] = ev.kind;
            c.n_events += 1;
        }
        switch (ev.kind) {
            .prefilled => {
                c.prefilled_count += 1;
                c.cached = ev.cached;
                c.prompt_tokens = ev.prompt_tokens;
            },
            .tokens => {
                const toks = abi.items(u32, ev.tokens);
                for (toks) |t| {
                    if (c.n_tokens < c.tokens.len) {
                        c.tokens[c.n_tokens] = t;
                        c.n_tokens += 1;
                    }
                }
                c.n_logprobs += ev.logprobs.len;
            },
            .finished => {
                c.finished_count += 1;
                c.reason = ev.reason;
                if (ev.stats) |st| c.stats = st.*;
                const fd = abi.items(u8, ev.finish_details);
                c.finish_details_len = @min(fd.len, c.finish_details_buf.len);
                @memcpy(c.finish_details_buf[0..c.finish_details_len], fd[0..c.finish_details_len]);
                c.loop_trim_start = ev.loop_trim_start;
                c.cond.broadcast(runtime.io);
            },
            .audio => {},
        }
        if (ev.kind == .tokens and c.n_tokens >= c.stop_after_tokens) return .stop;
        return .go;
    }

    fn waitFinished(self: *CollectedReq) void {
        self.mu.lockUncancelable(runtime.io);
        defer self.mu.unlock(runtime.io);
        while (self.finished_count == 0) {
            self.cond.waitUncancelable(runtime.io, &self.mu);
        }
    }

    fn waitStarted(self: *CollectedReq) void {
        while (true) {
            self.mu.lockUncancelable(runtime.io);
            const started = self.prefilled_count > 0 or self.finished_count > 0;
            self.mu.unlock(runtime.io);
            if (started) return;
            std.atomic.spinLoopHint();
        }
    }

    fn emittedTokens(self: *const CollectedReq) []const u32 {
        return self.tokens[0..self.n_tokens];
    }

    fn finishDetails(self: *const CollectedReq) []const u8 {
        return self.finish_details_buf[0..self.finish_details_len];
    }
};

fn ensureMockRegistered() void {
    _ = qe.qs_engine_register_model(&MockModel.vtable);
}

// ── End-to-End Engine Tests ──────────────────────────────────────────────────

test "quickengine e2e: exported symbols, probe, load_bytes, context_for, and Caps contract" {
    ensureMockRegistered();
    defer _ = qe.qs_engine_unregister_model("mock-qwen", "mock-qwen".len);

    const eng: *const abi.Engine = &qe.mlx_serve_engine_v1;
    const alias: *const abi.Engine = qe.qs_engine_get_v1();
    try testing.expectEqual(@as(u32, abi.version), eng.version);
    try testing.expectEqual(@as(u32, @sizeOf(abi.Engine)), eng.size);
    try testing.expectEqual(eng.version, alias.version);
    try testing.expect(eng.step == null);
    try testing.expect(eng.contextFor() != null);

    var v: abi.Verdict = .{};
    try testing.expect(eng.probe(abi.Str.of("mock://default"), .{}, &v));
    try testing.expect(!eng.probe(abi.Str.of("other://nope"), .{}, &v));
    try testing.expectEqual(abi.Verdict.Code.unsupported, v.code);

    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("mock://default"),
        .model_type = abi.Str.of("qwen4"),
        .config_json = .{},
        .context = 128,
        .max_concurrent = 4,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };

    var bytes: u64 = 0;
    try testing.expect(eng.load_bytes(&o, &bytes).isOk());
    try testing.expectEqual(@as(u64, 16 * 1024 * 1024), bytes);

    var would_ctx: u32 = 0;
    try testing.expect(eng.contextFor().?(&o, &would_ctx).isOk());

    var info: abi.Info = undefined;
    const handle = eng.open(&o, &info, &v) orelse return error.OpenFailed;
    defer eng.close(handle);

    try testing.expectEqual(would_ctx, info.context_window);
    try testing.expectEqual(abi.Threading.own_thread, info.threading);
    try testing.expectEqual(@as(u32, 4), info.max_concurrent);
    try testing.expect(info.caps.penalties and info.caps.logit_bias and info.caps.logprobs);
    try testing.expect(info.caps.batches and info.caps.drafts and info.caps.prefix_cache);
    try testing.expect(!info.caps.grammar and !info.caps.images and !info.caps.owns_template);
}

test "quickengine e2e: chunked prefill -> tokens* -> finished ordering, progress balance, and logprobs" {
    ensureMockRegistered();
    defer _ = qe.qs_engine_unregister_model("mock-qwen", "mock-qwen".len);

    const eng: *const abi.Engine = &qe.mlx_serve_engine_v1;
    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("mock://nodraft"),
        .model_type = .{},
        .config_json = .{},
        .context = 128,
        .max_concurrent = 4,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info: abi.Info = undefined;
    var v: abi.Verdict = .{};
    const handle = eng.open(&o, &info, &v) orelse return error.OpenFailed;
    defer eng.close(handle);

    // 7-token prompt with prefill_chunk_size=3 -> 3 prefill chunks.
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 10 };
    var col: CollectedReq = .{};
    const req: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 5,
        .sampling = .{ .temperature = 0.0 },
        .logprobs = 2,
    };
    try testing.expect(eng.submit(handle, 1, &req, col.sink()).isOk());
    col.waitFinished();

    try testing.expectEqual(@as(u32, 1), col.prefilled_count);
    try testing.expectEqual(@as(u32, 1), col.finished_count);
    try testing.expectEqual(@as(u32, 7), col.prompt_tokens);
    try testing.expectEqual(abi.Reason.length, col.reason);
    try testing.expectEqual(abi.EventKind.prefilled, col.kinds[0]);
    try testing.expectEqual(abi.EventKind.finished, col.kinds[col.n_events - 1]);
    try testing.expectEqualSlices(u32, &.{ 11, 12, 13, 14, 15 }, col.emittedTokens());
    try testing.expectEqual(@as(usize, 5), col.n_logprobs);
    try testing.expectEqual(@as(u64, 5), col.stats.rounds);
    // Progress deltas must net back to 0 when prefill ends.
    try testing.expect(th.saw_progress.load(.acquire));
    try testing.expectEqual(@as(i64, 0), th.todo_net.load(.monotonic));
    try testing.expectEqual(@as(i64, 0), th.done_net.load(.monotonic));
}

test "quickengine e2e: concurrent multi-request batching + status/memory safe during callbacks" {
    ensureMockRegistered();
    defer _ = qe.qs_engine_unregister_model("mock-qwen", "mock-qwen".len);

    const eng: *const abi.Engine = &qe.qs_engine_v1;
    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("mock://nodraft"),
        .model_type = .{},
        .config_json = .{},
        .context = 128,
        .max_concurrent = 4,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info: abi.Info = undefined;
    var v: abi.Verdict = .{};
    const handle = eng.open(&o, &info, &v) orelse return error.OpenFailed;
    defer eng.close(handle);

    // 1. Verify status() & memory() never deadlock while a Sink.event callback is blocked.
    {
        var gated: CollectedReq = .{ .gate_callback = true };
        const p = [_]u32{ 2, 3 };
        const req: abi.Request = .{
            .prompt = abi.span(u32, &p),
            .max_tokens = 3,
            .sampling = .{ .temperature = 0.0 },
        };
        try testing.expect(eng.submit(handle, 99, &req, gated.sink()).isOk());
        while (!gated.gate_hit.load(.acquire)) std.atomic.spinLoopHint();
        var st: abi.Status = .{};
        var mem: abi.Memory = .{};
        eng.status(handle, &st);
        eng.memory(handle, &mem);
        try testing.expect(st.running == 1 and mem.active > 0);
        gated.gate_release.store(true, .release);
        gated.waitFinished();
        try testing.expectEqual(abi.Reason.length, gated.reason);
    }

    // 2. Submit 4 concurrent requests simultaneously while polling status/memory.
    var cols: [4]CollectedReq = .{ .{}, .{}, .{}, .{} };
    const prompts = [4][2]u32{
        .{ 1, 2 },
        .{ 1, 6 },
        .{ 1, 10 },
        .{ 1, 14 },
    };
    for (0..4) |i| {
        const req: abi.Request = .{
            .prompt = abi.span(u32, &prompts[i]),
            .max_tokens = @intCast(4 + i),
            .sampling = .{ .temperature = 0.0 },
            .cache = .{ .cold = true, .keep = false },
        };
        try testing.expect(eng.submit(handle, @intCast(100 + i), &req, cols[i].sink()).isOk());
    }
    var st: abi.Status = .{};
    eng.status(handle, &st);
    try testing.expect(st.running + st.waiting <= 4);

    for (0..4) |i| {
        cols[i].waitFinished();
        try testing.expectEqual(abi.Reason.length, cols[i].reason);
        try testing.expectEqual(@as(usize, 4 + i), cols[i].emittedTokens().len);
        try testing.expectEqual(prompts[i][1] + 1, cols[i].emittedTokens()[0]);
    }
}

test "quickengine e2e: EOS, Action.stop, cancellation, close guarantees, and cap refusals" {
    ensureMockRegistered();
    defer _ = qe.qs_engine_unregister_model("mock-qwen", "mock-qwen".len);

    const eng: *const abi.Engine = &qe.mlx_serve_engine_v1;
    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("mock://nodraft"),
        .model_type = .{},
        .config_json = .{},
        .context = 64,
        .max_concurrent = 2,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info: abi.Info = undefined;
    var v: abi.Verdict = .{};
    const handle = eng.open(&o, &info, &v) orelse return error.OpenFailed;

    // 1. Undeclared cap (`grammar`) refused by name with zero events.
    {
        var col: CollectedReq = .{};
        const p = [_]u32{1};
        const g: abi.Grammar = .{ .kind = .json_object, .text = .{} };
        const req: abi.Request = .{ .prompt = abi.span(u32, &p), .max_tokens = 4, .grammar = &g };
        const rv = eng.submit(handle, 1, &req, col.sink());
        try testing.expectEqual(abi.Verdict.Code.unsupported, rv.code);
        try testing.expect(std.mem.indexOf(u8, abi.items(u8, rv.why), "grammar") != null);
        try testing.expectEqual(@as(usize, 0), col.n_events);
    }

    // 2. EOS stops cleanly without emitting the EOS token.
    {
        var col: CollectedReq = .{};
        const p = [_]u32{5};
        const eos = [_]u32{8};
        const req: abi.Request = .{
            .prompt = abi.span(u32, &p),
            .max_tokens = 20,
            .sampling = .{ .temperature = 0.0 },
            .eos = abi.span(u32, &eos),
        };
        try testing.expect(eng.submit(handle, 2, &req, col.sink()).isOk());
        col.waitFinished();
        try testing.expectEqual(abi.Reason.stop, col.reason);
        try testing.expectEqualSlices(u32, &.{ 6, 7 }, col.emittedTokens());
    }

    // 3. Sink returning Action.stop ends cleanly with Reason.stop.
    {
        var col: CollectedReq = .{ .stop_after_tokens = 2 };
        const p = [_]u32{10};
        const req: abi.Request = .{
            .prompt = abi.span(u32, &p),
            .max_tokens = 50,
            .sampling = .{ .temperature = 0.0 },
        };
        try testing.expect(eng.submit(handle, 3, &req, col.sink()).isOk());
        col.waitFinished();
        try testing.expectEqual(abi.Reason.stop, col.reason);
        try testing.expectEqualSlices(u32, &.{ 11, 12 }, col.emittedTokens());
    }

    // 4. Explicit cancel() terminates active request as .cancelled.
    {
        var col: CollectedReq = .{};
        const p = [_]u32{1};
        const req: abi.Request = .{
            .prompt = abi.span(u32, &p),
            .max_tokens = 10_000_000,
            .sampling = .{ .temperature = 0.0 },
        };
        try testing.expect(eng.submit(handle, 4, &req, col.sink()).isOk());
        col.waitStarted();
        eng.cancel(handle, 4);
        col.waitFinished();
        try testing.expectEqual(abi.Reason.cancelled, col.reason);
    }

    // 5. close() cancels all in-flight + queued requests and guarantees every one gets finished(.cancelled).
    var close_cols: [4]CollectedReq = .{ .{}, .{}, .{}, .{} };
    const p_long = [_]u32{1};
    for (0..4) |i| {
        const req: abi.Request = .{
            .prompt = abi.span(u32, &p_long),
            .max_tokens = 10_000_000,
            .sampling = .{ .temperature = 0.0 },
        };
        try testing.expect(eng.submit(handle, @intCast(200 + i), &req, close_cols[i].sink()).isOk());
    }
    close_cols[0].waitStarted();
    eng.close(handle);
    for (0..4) |i| {
        try testing.expectEqual(@as(u32, 1), close_cols[i].finished_count);
        try testing.expectEqual(abi.Reason.cancelled, close_cols[i].reason);
    }
}

test "quickengine e2e: greedy & seeded stochastic determinism + speculative draft/verify exactness" {
    ensureMockRegistered();
    defer _ = qe.qs_engine_unregister_model("mock-qwen", "mock-qwen".len);

    const eng: *const abi.Engine = &qe.mlx_serve_engine_v1;
    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("mock://spec"),
        .model_type = .{},
        .config_json = .{},
        .context = 128,
        .max_concurrent = 2,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info: abi.Info = undefined;
    var v: abi.Verdict = .{};
    const handle = eng.open(&o, &info, &v) orelse return error.OpenFailed;
    defer eng.close(handle);

    const prompt = [_]u32{ 1, 2, 3, 4 };

    // 1. Greedy plain (no_drafts = true) vs Greedy speculative (no_drafts = false) must match BIT-FOR-BIT!
    var plain: CollectedReq = .{};
    var spec: CollectedReq = .{};
    const req_plain: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 12,
        .sampling = .{ .temperature = 0.0 },
        .no_drafts = true,
        .cache = .{ .cold = true, .keep = false },
    };
    const req_spec: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 12,
        .sampling = .{ .temperature = 0.0 },
        .no_drafts = false,
        .cache = .{ .cold = true, .keep = false },
    };
    try testing.expect(eng.submit(handle, 1, &req_plain, plain.sink()).isOk());
    plain.waitFinished();
    try testing.expect(eng.submit(handle, 2, &req_spec, spec.sink()).isOk());
    spec.waitFinished();

    try testing.expectEqualSlices(u32, plain.emittedTokens(), spec.emittedTokens());
    try testing.expect(spec.stats.drafted > 0);
    try testing.expect(spec.stats.accepted > 0);
    try testing.expectEqualStrings("speculative", abi.items(u8, spec.stats.spec_mode));
    // Verify speculative decoded in strictly fewer rounds than plain!
    try testing.expect(spec.stats.rounds < plain.stats.rounds);

    // 2. Seeded stochastic determinism: two runs with identical seed produce identical output.
    var s1: CollectedReq = .{};
    var s2: CollectedReq = .{};
    const req_seeded: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 16,
        .sampling = .{
            .temperature = 0.9,
            .top_k = 3,
            .top_p = 0.95,
            .seed = 0xCAFE_BABE_1337,
            .seeded = true,
            .repeat_penalty = 1.15,
        },
        .no_drafts = true,
        .cache = .{ .cold = true, .keep = false },
    };
    try testing.expect(eng.submit(handle, 3, &req_seeded, s1.sink()).isOk());
    s1.waitFinished();
    try testing.expect(eng.submit(handle, 4, &req_seeded, s2.sink()).isOk());
    s2.waitFinished();
    try testing.expectEqualSlices(u32, s1.emittedTokens(), s2.emittedTokens());

    // 3. Prefix cache hit + trim().
    var c1: CollectedReq = .{};
    var c2: CollectedReq = .{};
    const req_cache: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 2,
        .sampling = .{ .temperature = 0.0 },
        .no_drafts = true,
        .cache = .{ .cold = false, .keep = true },
    };
    try testing.expect(eng.submit(handle, 5, &req_cache, c1.sink()).isOk());
    c1.waitFinished();
    try testing.expect(eng.submit(handle, 6, &req_cache, c2.sink()).isOk());
    c2.waitFinished();
    try testing.expect(c2.cached > 0);
    const trimmed = eng.trim.?(handle, 1024 * 1024);
    try testing.expect(trimmed > 0);
}

test "quickengine e2e: repetition-loop detector terminates cycling generation cleanly" {
    ensureMockRegistered();
    defer _ = qe.qs_engine_unregister_model("mock-qwen", "mock-qwen".len);

    const eng: *const abi.Engine = &qe.mlx_serve_engine_v1;
    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("mock://loop"),
        .model_type = .{},
        .config_json = .{},
        .context = 128,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info: abi.Info = undefined;
    var v: abi.Verdict = .{};
    const handle = eng.open(&o, &info, &v) orelse return error.OpenFailed;
    defer eng.close(handle);

    const prompt = [_]u32{0};
    var col: CollectedReq = .{};
    const req: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 64,
        .sampling = .{ .temperature = 0.0 },
        .options_json = abi.Str.of("{\"detect_repetition_loop\":true,\"loop_min_period\":2,\"loop_max_period\":8,\"loop_min_repeats\":3,\"loop_min_total_tokens\":9}"),
    };
    try testing.expect(eng.submit(handle, 1, &req, col.sink()).isOk());
    col.waitFinished();

    try testing.expectEqual(abi.Reason.stop, col.reason);
    try testing.expectEqualStrings("repetition_loop", col.finishDetails());
    try testing.expectEqual(@as(u64, 0), col.loop_trim_start);
    try testing.expect(col.emittedTokens().len < 64);
}
