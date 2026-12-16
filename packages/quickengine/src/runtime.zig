//! Own-Thread Continuous-Batching Engine Runtime (`Threading.own_thread`) for `quickengine`.
//!
//! Implements the full `mlx_serve_engine_v1` lifecycle on top of any `QsModelVtable` with:
//! - Lock-protected request inbox (`submit`, `cancel`, `close`) with condvar wakeup
//! - Chunked prefill with `Host.progress` deltas and `Event{.kind = .prefilled}` emission
//! - Continuous batched decode (`B >= 1`) + speculative `draft_step`/`verify_step` rounds
//!   with KV slot rewinding on rejection
//! - 100% deterministic CPU logit sampling (`sampler.zig`), EOS, `Action.stop`, and loop detection
//! - Lock-free-of-GPU `status()` and `memory()` queries safe from any thread (including during callbacks)
//! - Guaranteed `finished` delivery for every admitted and queued request on `close()`

const std = @import("std");
const abi = @import("engine_abi.zig");
const mv = @import("model_vtable.zig");
const sampler = @import("sampler.zig");

const Allocator = std.mem.Allocator;

pub const io = std.Io.Threaded.global_single_threaded.io();
pub const max_draft_cap: usize = 64;
pub const default_context_window: u32 = 8192;

pub fn nowNs() u64 {
    return @intCast(std.Io.Clock.awake.now(io).nanoseconds);
}

fn realSeedNs() u64 {
    return @truncate(@as(u128, @bitCast(@as(i128, std.Io.Clock.real.now(io).nanoseconds))));
}

const RequestOptions = struct {
    detect_repetition_loop: bool = false,
    loop_min_period: usize = 1,
    loop_max_period: usize = 64,
    loop_min_repeats: usize = 4,
    loop_min_total_tokens: usize = 16,
};

fn parseRequestOptions(gpa: Allocator, raw: []const u8) RequestOptions {
    if (raw.len == 0) return .{};
    const parsed = std.json.parseFromSlice(RequestOptions, gpa, raw, .{ .ignore_unknown_fields = true }) catch return .{};
    defer parsed.deinit();
    return parsed.value;
}

const ReqState = enum(u8) { waiting, running };

/// Deep-copied request owned by `RequestInbox` from `submit` until `done`.
const Req = struct {
    id: u64,
    sink: abi.Sink,
    prompt: []u32,
    eos: []u32,
    bias: []abi.Bias,
    sampling: abi.Sampling,
    cache: abi.CacheHint,
    max_tokens: u32,
    logprobs: u8,
    no_drafts: bool,
    background: bool,
    loop_cfg: sampler.LoopDetectorConfig,

    cancelled: std.atomic.Value(bool) = .init(false),
    state: ReqState = .waiting, // guarded by inbox.mu

    // Worker-thread-only fields:
    emitted: u32 = 0,
    did_prefill: bool = false,
    t0_ns: u64 = 0,
    prefill_end_ns: u64 = 0,
    stats: abi.Stats = .{},
    finish_details: abi.Str = .{},
    loop_trim_start: u64 = std.math.maxInt(u64),

    fn isCancelled(self: *const Req) bool {
        return self.cancelled.load(.acquire);
    }

    fn effectiveSeed(self: *const Req) u64 {
        if (self.sampling.seeded) return self.sampling.seed;
        return realSeedNs() ^ (self.id *% 0x9e3779b97f4a7c15);
    }

    fn emitFinished(self: *Req, reason: abi.Reason, failure_verdict: abi.Verdict) void {
        const ev: abi.Event = .{
            .kind = .finished,
            .reason = reason,
            .stats = &self.stats,
            .verdict = if (reason == .failed) failure_verdict else .{},
            .finish_details = self.finish_details,
            .loop_trim_start = self.loop_trim_start,
        };
        _ = self.sink.event(self.sink.ctx, self.id, &ev);
    }
};

const RequestInbox = struct {
    gpa: Allocator,
    max_waiting: u32,
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    reqs: std.ArrayListUnmanaged(*Req) = .empty,
    closing: bool = false,
    decode_tps: f64 = 0.0,
    prefill_tps: f64 = 0.0,

    fn deinit(self: *RequestInbox) void {
        std.debug.assert(self.reqs.items.len == 0);
        self.reqs.deinit(self.gpa);
    }

    fn waitingCountLocked(self: *const RequestInbox) u32 {
        var n: u32 = 0;
        for (self.reqs.items) |r| {
            if (r.state == .waiting) n += 1;
        }
        return n;
    }

    fn submit(
        self: *RequestInbox,
        caps: abi.Caps,
        context_window: u32,
        id: u64,
        r: *const abi.Request,
        sink: abi.Sink,
    ) abi.Verdict {
        if (abi.refusal(caps, abi.needs(r))) |v| return v;

        const prompt_slice = abi.items(u32, r.prompt);
        if (prompt_slice.len == 0) {
            return abi.Verdict.refuse(.unsupported, "empty prompt is not supported");
        }
        if (prompt_slice.len > context_window) {
            return abi.Verdict.refuse(.too_large, "prompt exceeds engine context_window");
        }

        const req = self.copyReq(id, r, sink) catch {
            return abi.Verdict.refuse(.failed, "out of memory");
        };

        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        if (self.closing) {
            self.freeReq(req);
            return abi.Verdict.refuse(.busy, "the engine is closing");
        }
        if (self.waitingCountLocked() >= self.max_waiting) {
            self.freeReq(req);
            return abi.Verdict.refuse(.busy, "the engine's queue is full");
        }
        self.reqs.append(self.gpa, req) catch {
            self.freeReq(req);
            return abi.Verdict.refuse(.failed, "out of memory");
        };
        self.cond.broadcast(io);
        return abi.Verdict.ok;
    }

    fn copyReq(self: *RequestInbox, id: u64, r: *const abi.Request, sink: abi.Sink) !*Req {
        const req = try self.gpa.create(Req);
        errdefer self.gpa.destroy(req);

        const prompt = try self.gpa.dupe(u32, abi.items(u32, r.prompt));
        errdefer self.gpa.free(prompt);

        const eos = try self.gpa.dupe(u32, abi.items(u32, r.eos));
        errdefer self.gpa.free(eos);

        const bias = try self.gpa.dupe(abi.Bias, abi.items(abi.Bias, r.sampling.logit_bias));
        errdefer self.gpa.free(bias);

        var sampling_cfg = r.sampling;
        sampling_cfg.logit_bias = abi.span(abi.Bias, bias);

        const opts = parseRequestOptions(self.gpa, abi.items(u8, r.options_json));

        req.* = .{
            .id = id,
            .sink = sink,
            .prompt = prompt,
            .eos = eos,
            .bias = bias,
            .sampling = sampling_cfg,
            .cache = r.cache,
            .max_tokens = r.max_tokens,
            .logprobs = r.logprobs,
            .no_drafts = r.no_drafts,
            .background = r.background,
            .loop_cfg = .{
                .enabled = opts.detect_repetition_loop,
                .min_period = opts.loop_min_period,
                .max_period = opts.loop_max_period,
                .min_repeats = opts.loop_min_repeats,
                .min_total_tokens = opts.loop_min_total_tokens,
            },
            .t0_ns = nowNs(),
        };
        return req;
    }

    fn freeReq(self: *RequestInbox, req: *Req) void {
        self.gpa.free(req.prompt);
        self.gpa.free(req.eos);
        self.gpa.free(req.bias);
        self.gpa.destroy(req);
    }

    /// Takes the oldest waiting request and marks it `.running`.
    /// When `block` is true, waits until a request arrives or `closing` becomes true.
    /// After `close()`, still returns any waiting requests (marked cancelled) so each receives `finished`.
    fn nextWaiting(self: *RequestInbox, block: bool) ?*Req {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        while (true) {
            for (self.reqs.items) |r| {
                if (r.state == .waiting) {
                    r.state = .running;
                    return r;
                }
            }
            if (!block or self.closing) return null;
            self.cond.waitUncancelable(io, &self.mu);
        }
    }

    fn cancel(self: *RequestInbox, id: u64) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        for (self.reqs.items) |r| {
            if (r.id == id) {
                r.cancelled.store(true, .release);
            }
        }
        self.cond.broadcast(io);
    }

    fn markClosing(self: *RequestInbox) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        self.closing = true;
        for (self.reqs.items) |r| {
            r.cancelled.store(true, .release);
        }
        self.cond.broadcast(io);
    }

    /// Records final timing, detaches `req` from the active status counts under the lock,
    /// emits `finished` OUTSIDE the lock, and then frees `req`.
    fn complete(self: *RequestInbox, req: *Req, reason: abi.Reason, failure_verdict: abi.Verdict) void {
        if (req.did_prefill) {
            req.stats.decode_ns = nowNs() -| req.prefill_end_ns;
        }
        {
            self.mu.lockUncancelable(io);
            defer self.mu.unlock(io);
            if (req.stats.prefill_ns > 0) {
                self.prefill_tps = calcTps(req.prompt.len, req.stats.prefill_ns);
            }
            if (req.stats.decode_ns > 0 and req.emitted > 0) {
                self.decode_tps = calcTps(req.emitted, req.stats.decode_ns);
            }
            if (std.mem.indexOfScalar(*Req, self.reqs.items, req)) |idx| {
                _ = self.reqs.orderedRemove(idx);
            }
        }
        req.emitFinished(reason, failure_verdict);
        self.freeReq(req);
    }

    fn status(self: *RequestInbox, out: *abi.Status) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        const waiting = self.waitingCountLocked();
        const total: u32 = @intCast(self.reqs.items.len);
        out.* = .{
            .running = total - waiting,
            .waiting = waiting,
            .decode_tps = self.decode_tps,
            .prefill_tps = self.prefill_tps,
        };
    }

    fn calcTps(count: usize, ns: u64) f64 {
        return @as(f64, @floatFromInt(count)) * 1e9 / @as(f64, @floatFromInt(ns));
    }
};

const LanePhase = enum(u8) { prefilling, decoding };

const ActiveLane = struct {
    req: *Req,
    slot: u32,
    cached: u32,
    prefill_pos: u32,
    kv_len: u32,
    phase: LanePhase,
    last_token: u32 = 0,
    rng: sampler.Philox4x32,
    history: sampler.TokenHistory = .{},
    top_buf: []abi.Bias = &.{},
    progress_todo: u32 = 0,
    progress_done: u32 = 0,

    fn deinit(self: *ActiveLane, gpa: Allocator) void {
        self.history.deinit(gpa);
        if (self.top_buf.len > 0) gpa.free(self.top_buf);
    }
};

pub const EngineRuntime = struct {
    gpa: Allocator,
    vtable: *const mv.QsModelVtable,
    model_handle: *anyopaque,
    host: abi.Host,
    caps: abi.Caps,
    vocab_size: u32,
    context_window: u32,
    max_concurrent: u32,
    prefill_chunk_size: u32,
    max_draft_tokens: u32,

    eos_owned: []u32,
    name_buf: [64]u8 = undefined,
    name_len: usize = 0,
    version_buf: [64]u8 = undefined,
    version_len: usize = 0,
    startup_buf: [256]u8 = undefined,
    startup_len: usize = 0,

    inbox: RequestInbox,
    worker: std.Thread = undefined,

    pub fn openWithVtable(
        gpa: Allocator,
        vtable: *const mv.QsModelVtable,
        o: *const abi.Open,
        out_info: *abi.Info,
        out_verdict: *abi.Verdict,
    ) ?*EngineRuntime {
        if (!vtable.validate()) {
            out_verdict.* = abi.Verdict.refuse(.failed, "invalid QsModelVtable");
            return null;
        }

        var m_info: mv.QsModelInfo = .{};
        var open_v: abi.Verdict = .{};
        const model_handle = vtable.open(o, &m_info, &open_v) orelse {
            out_verdict.* = if (!open_v.isOk()) open_v else abi.Verdict.refuse(.failed, "model open failed");
            return null;
        };

        if (m_info.vocab_size == 0) {
            vtable.close(model_handle);
            out_verdict.* = abi.Verdict.refuse(.failed, "model reported vocab_size == 0");
            return null;
        }

        const ctx_win: u32 = if (m_info.context_window > 0)
            m_info.context_window
        else if (o.context > 0)
            o.context
        else
            default_context_window;

        const model_conc: u32 = @max(m_info.max_concurrent, 1);
        const eff_conc: u32 = if (o.max_concurrent > 0) @min(o.max_concurrent, model_conc) else model_conc;
        const chunk_sz: u32 = @max(m_info.prefill_chunk_size, 1);
        const can_draft = vtable.draft_step != null and vtable.verify_step != null and m_info.max_draft_tokens > 0;
        const draft_cap: u32 = if (can_draft) @min(m_info.max_draft_tokens, @as(u32, max_draft_cap)) else 0;

        const caps: abi.Caps = .{
            .penalties = true,
            .logit_bias = true,
            .logprobs = true,
            .owns_tokenizer = m_info.owns_tokenizer and vtable.tokenize != null and vtable.token_bytes != null,
            .owns_template = false, // `Engine.render` is null; template still exposed via `chat_template`
            .batches = eff_conc > 1,
            .drafts = can_draft,
            .prefix_cache = m_info.has_prefix_cache,
        };

        const eos_owned = gpa.dupe(u32, abi.items(u32, m_info.eos)) catch {
            vtable.close(model_handle);
            out_verdict.* = abi.Verdict.refuse(.failed, "out of memory");
            return null;
        };

        const rt = gpa.create(EngineRuntime) catch {
            gpa.free(eos_owned);
            vtable.close(model_handle);
            out_verdict.* = abi.Verdict.refuse(.failed, "out of memory");
            return null;
        };

        rt.* = .{
            .gpa = gpa,
            .vtable = vtable,
            .model_handle = model_handle,
            .host = o.host.*,
            .caps = caps,
            .vocab_size = m_info.vocab_size,
            .context_window = ctx_win,
            .max_concurrent = eff_conc,
            .prefill_chunk_size = chunk_sz,
            .max_draft_tokens = draft_cap,
            .eos_owned = eos_owned,
            .inbox = .{
                .gpa = gpa,
                .max_waiting = @max(eff_conc * 4, 16),
            },
        };

        // Copy display metadata into owned buffers so `Info` slices stay valid until `close`.
        const raw_name = if (m_info.name.len > 0) abi.items(u8, m_info.name) else abi.items(u8, vtable.name);
        const name_src = if (raw_name.len > 0) raw_name else "quickengine";
        rt.name_len = @min(name_src.len, rt.name_buf.len);
        @memcpy(rt.name_buf[0..rt.name_len], name_src[0..rt.name_len]);

        const raw_ver = if (m_info.version.len > 0) abi.items(u8, m_info.version) else abi.items(u8, vtable.model_version);
        const ver_src = if (raw_ver.len > 0) raw_ver else "0.1.0";
        rt.version_len = @min(ver_src.len, rt.version_buf.len);
        @memcpy(rt.version_buf[0..rt.version_len], ver_src[0..rt.version_len]);

        if (m_info.startup.len > 0) {
            const s = abi.items(u8, m_info.startup);
            rt.startup_len = @min(s.len, rt.startup_buf.len);
            @memcpy(rt.startup_buf[0..rt.startup_len], s[0..rt.startup_len]);
        } else {
            const formatted = std.fmt.bufPrint(
                &rt.startup_buf,
                "quickengine({s}): {d} slots x {d} ctx, chunk={d}, draft={d}",
                .{ rt.name_buf[0..rt.name_len], eff_conc, ctx_win, chunk_sz, draft_cap },
            ) catch "";
            rt.startup_len = formatted.len;
        }

        rt.worker = std.Thread.spawn(.{}, workerMain, .{rt}) catch {
            rt.inbox.deinit();
            gpa.free(rt.eos_owned);
            vtable.close(model_handle);
            gpa.destroy(rt);
            out_verdict.* = abi.Verdict.refuse(.failed, "failed to spawn quickengine worker thread");
            return null;
        };

        out_info.* = .{
            .name = abi.span(u8, rt.name_buf[0..rt.name_len]),
            .version = abi.span(u8, rt.version_buf[0..rt.version_len]),
            .caps = caps,
            .threading = .own_thread,
            .context_window = ctx_win,
            .max_concurrent = eff_conc,
            .embedding_dims = m_info.embedding_dims,
            .eos = abi.span(u32, rt.eos_owned),
            .startup = abi.span(u8, rt.startup_buf[0..rt.startup_len]),
            .vocab_size = m_info.vocab_size,
        };
        out_verdict.* = abi.Verdict.ok;
        return rt;
    }

    pub fn close(self: *EngineRuntime) void {
        self.inbox.markClosing();
        self.worker.join();
        self.inbox.deinit();
        self.vtable.close(self.model_handle);
        self.gpa.free(self.eos_owned);
        self.gpa.destroy(self);
    }

    pub fn submit(self: *EngineRuntime, id: u64, r: *const abi.Request, sink: abi.Sink) abi.Verdict {
        return self.inbox.submit(self.caps, self.context_window, id, r, sink);
    }

    pub fn cancel(self: *EngineRuntime, id: u64) void {
        self.inbox.cancel(id);
    }

    pub fn status(self: *EngineRuntime, out: *abi.Status) void {
        self.inbox.status(out);
    }

    pub fn memory(self: *EngineRuntime, out: *abi.Memory) void {
        self.vtable.memory_stats(self.model_handle, out);
    }

    pub fn trim(self: *EngineRuntime, want_bytes: u64) u64 {
        if (self.vtable.trim) |f| return f(self.model_handle, want_bytes);
        return 0;
    }

    pub fn reportJson(self: *EngineRuntime, what: abi.Report, out: *abi.Str) void {
        if (self.vtable.report_json) |f| {
            f(self.model_handle, what, out);
        } else {
            out.* = .{};
        }
    }

    pub fn tokenize(self: *EngineRuntime, text: abi.Str, specials: bool, out: [*]u32, cap: usize) usize {
        if (self.vtable.tokenize) |f| return f(self.model_handle, text, specials, out, cap);
        return 0;
    }

    pub fn tokenBytes(self: *EngineRuntime, token: u32) abi.Str {
        if (self.vtable.token_bytes) |f| return f(self.model_handle, token);
        return .{};
    }

    pub fn chatTemplate(self: *EngineRuntime) abi.Str {
        if (self.vtable.chat_template) |f| return f(self.model_handle);
        return .{};
    }

    // ── Worker Thread ────────────────────────────────────────────────────────

    fn reportProgress(self: *EngineRuntime, what: abi.Progress, delta: i64) void {
        if (delta == 0) return;
        if (self.host.progress) |cb| {
            cb(self.host.ctx, what, delta);
        }
    }

    fn clearLaneProgress(self: *EngineRuntime, lane: *ActiveLane) void {
        if (lane.progress_todo > 0) {
            self.reportProgress(.prefill_todo, -@as(i64, @intCast(lane.progress_todo)));
            lane.progress_todo = 0;
        }
        if (lane.progress_done > 0) {
            self.reportProgress(.prefill_done, -@as(i64, @intCast(lane.progress_done)));
            lane.progress_done = 0;
        }
    }

    fn finishLane(
        self: *EngineRuntime,
        lanes: *std.ArrayListUnmanaged(ActiveLane),
        idx: usize,
        reason: abi.Reason,
        verdict: abi.Verdict,
    ) void {
        var lane = lanes.orderedRemove(idx);
        self.clearLaneProgress(&lane);
        const keep_prefix = lane.req.cache.keep and reason != .cancelled and reason != .failed;
        self.vtable.free_slot(self.model_handle, lane.slot, keep_prefix, lane.req.cache.key);
        const req = lane.req;
        lane.deinit(self.gpa);
        self.inbox.complete(req, reason, verdict);
    }

    fn commitTokens(
        self: *EngineRuntime,
        lane: *ActiveLane,
        toks: []const u32,
        lps: []const abi.Logprob,
    ) !?abi.Reason {
        const req = lane.req;
        if (req.isCancelled()) return .cancelled;

        var n = toks.len;
        var hit_eos = false;
        for (toks, 0..) |t, i| {
            if (sampler.isEos(req.eos, t)) {
                n = i;
                hit_eos = true;
                break;
            }
        }

        const room: usize = req.max_tokens - req.emitted;
        if (n > room) {
            n = room;
            hit_eos = false;
        }

        var hit_loop = false;
        if (n > 0) {
            for (toks[0..n]) |t| {
                try lane.history.record(self.gpa, t);
            }
            if (req.loop_cfg.enabled) {
                const det: sampler.RepetitionLoopDetector = .{ .cfg = req.loop_cfg };
                if (det.detect(lane.history.sequence.items)) |m| {
                    req.finish_details = abi.Str.of("repetition_loop");
                    req.loop_trim_start = m.trim_start;
                    hit_loop = true;
                }
            }
        }

        var action: abi.Action = .go;
        if (n > 0) {
            const ev: abi.Event = .{
                .kind = .tokens,
                .tokens = abi.span(u32, toks[0..n]),
                .logprobs = if (req.logprobs > 0 and lps.len >= n) abi.span(abi.Logprob, lps[0..n]) else .{},
            };
            action = req.sink.event(req.sink.ctx, req.id, &ev);
            req.emitted += @intCast(n);
            lane.last_token = toks[n - 1];
        }

        if (hit_eos or hit_loop or action == .stop) return .stop;
        if (req.emitted >= req.max_tokens) return .length;
        return null;
    }

    fn workerMain(self: *EngineRuntime) void {
        const vocab: usize = self.vocab_size;
        const max_conc: usize = self.max_concurrent;

        var lanes: std.ArrayListUnmanaged(ActiveLane) = .empty;
        defer {
            while (lanes.items.len > 0) {
                self.finishLane(&lanes, lanes.items.len - 1, .cancelled, .{});
            }
            lanes.deinit(self.gpa);
        }

        var scratch: sampler.SamplerScratch = .{};
        defer scratch.deinit(self.gpa);

        const logits_work = self.gpa.alloc(f32, vocab) catch {
            self.drainAllFailed(abi.Verdict.refuse(.failed, "out of memory allocating logits workspace"));
            return;
        };
        defer self.gpa.free(logits_work);

        const raw_logits_work = self.gpa.alloc(f32, vocab) catch {
            self.drainAllFailed(abi.Verdict.refuse(.failed, "out of memory allocating raw logits workspace"));
            return;
        };
        defer self.gpa.free(raw_logits_work);

        const batch_slots = self.gpa.alloc(u32, max_conc) catch {
            self.drainAllFailed(abi.Verdict.refuse(.failed, "out of memory allocating batch slots"));
            return;
        };
        defer self.gpa.free(batch_slots);

        const batch_tokens = self.gpa.alloc(u32, max_conc) catch {
            self.drainAllFailed(abi.Verdict.refuse(.failed, "out of memory allocating batch tokens"));
            return;
        };
        defer self.gpa.free(batch_tokens);

        const batch_lane_idx = self.gpa.alloc(usize, max_conc) catch {
            self.drainAllFailed(abi.Verdict.refuse(.failed, "out of memory allocating batch indices"));
            return;
        };
        defer self.gpa.free(batch_lane_idx);

        const batch_logits = self.gpa.alloc(mv.QsLogitsView, max_conc) catch {
            self.drainAllFailed(abi.Verdict.refuse(.failed, "out of memory allocating batch logits"));
            return;
        };
        defer self.gpa.free(batch_logits);

        const finish_idx_buf = self.gpa.alloc(usize, max_conc) catch {
            self.drainAllFailed(abi.Verdict.refuse(.failed, "out of memory allocating finish workspace"));
            return;
        };
        defer self.gpa.free(finish_idx_buf);

        const finish_reason_buf = self.gpa.alloc(abi.Reason, max_conc) catch {
            self.drainAllFailed(abi.Verdict.refuse(.failed, "out of memory allocating finish workspace"));
            return;
        };
        defer self.gpa.free(finish_reason_buf);

        const finish_verdict_buf = self.gpa.alloc(abi.Verdict, max_conc) catch {
            self.drainAllFailed(abi.Verdict.refuse(.failed, "out of memory allocating finish workspace"));
            return;
        };
        defer self.gpa.free(finish_verdict_buf);

        // Speculative verification buffers (allocated only if model supports drafting).
        const verify_rows_cap: usize = if (self.max_draft_tokens > 0) @as(usize, self.max_draft_tokens) + 1 else 0;
        const verify_logits_flat: []f32 = if (verify_rows_cap > 0)
            self.gpa.alloc(f32, verify_rows_cap * vocab) catch &[_]f32{}
        else
            &[_]f32{};
        defer if (verify_logits_flat.len > 0) self.gpa.free(verify_logits_flat);

        while (true) {
            // 1. Admit waiting requests into free lanes (block only when idle).
            while (lanes.items.len < max_conc) {
                const req = self.inbox.nextWaiting(lanes.items.len == 0) orelse break;
                self.admitRequest(&lanes, req);
            }

            if (lanes.items.len == 0) {
                // `nextWaiting(true)` returned null => closing and zero waiting/running requests.
                return;
            }

            // 2. Prompt cancellation sweep across active lanes.
            var ci: usize = 0;
            while (ci < lanes.items.len) {
                if (lanes.items[ci].req.isCancelled()) {
                    self.finishLane(&lanes, ci, .cancelled, .{});
                } else {
                    ci += 1;
                }
            }
            if (lanes.items.len == 0) continue;

            // 3. Advance one chunk of prefill for each prefilling lane.
            var pi: usize = 0;
            while (pi < lanes.items.len) {
                if (lanes.items[pi].phase != .prefilling) {
                    pi += 1;
                    continue;
                }
                const ended = self.stepPrefillLane(&lanes, pi, logits_work, raw_logits_work, &scratch);
                if (!ended) pi += 1;
            }
            if (lanes.items.len == 0) continue;

            // 4. Advance decode / speculative verify across all decoding lanes.
            self.stepDecodeLanes(
                &lanes,
                batch_slots,
                batch_tokens,
                batch_lane_idx,
                batch_logits,
                finish_idx_buf,
                finish_reason_buf,
                finish_verdict_buf,
                logits_work,
                raw_logits_work,
                verify_logits_flat,
                &scratch,
            );
        }
    }

    fn drainAllFailed(self: *EngineRuntime, v: abi.Verdict) void {
        while (self.inbox.nextWaiting(false)) |req| {
            const reason: abi.Reason = if (req.isCancelled()) .cancelled else .failed;
            self.inbox.complete(req, reason, v);
        }
    }

    fn admitRequest(self: *EngineRuntime, lanes: *std.ArrayListUnmanaged(ActiveLane), req: *Req) void {
        if (req.isCancelled()) {
            self.inbox.complete(req, .cancelled, .{});
            return;
        }

        var slot: u32 = 0;
        var cached: u32 = 0;
        const alloc_v = self.vtable.alloc_slot(
            self.model_handle,
            req.id,
            abi.span(u32, req.prompt),
            &req.cache,
            &slot,
            &cached,
        );
        if (!alloc_v.isOk()) {
            self.inbox.complete(req, .failed, alloc_v);
            return;
        }

        const prompt_len: u32 = @intCast(req.prompt.len);
        var eff_cached = @min(cached, prompt_len);
        // Ensure at least the last prompt token is evaluated so prefill produces next-token logits.
        if (eff_cached == prompt_len and prompt_len > 0) {
            eff_cached = prompt_len - 1;
            const rw_v = self.vtable.rewind_slot(self.model_handle, slot, eff_cached);
            if (!rw_v.isOk()) {
                self.vtable.free_slot(self.model_handle, slot, false, req.cache.key);
                self.inbox.complete(req, .failed, rw_v);
                return;
            }
        }

        const top_buf: []abi.Bias = if (req.logprobs > 0)
            self.gpa.alloc(abi.Bias, req.logprobs) catch {
                self.vtable.free_slot(self.model_handle, slot, false, req.cache.key);
                self.inbox.complete(req, .failed, abi.Verdict.refuse(.failed, "out of memory"));
                return;
            }
        else
            &.{};

        const todo = prompt_len - eff_cached;
        var lane: ActiveLane = .{
            .req = req,
            .slot = slot,
            .cached = eff_cached,
            .prefill_pos = eff_cached,
            .kv_len = eff_cached,
            .phase = .prefilling,
            .rng = sampler.Philox4x32.init(req.effectiveSeed()),
            .top_buf = top_buf,
            .progress_todo = todo,
        };
        if (todo > 0) {
            self.reportProgress(.prefill_todo, @intCast(todo));
        }

        lanes.append(self.gpa, lane) catch {
            self.clearLaneProgress(&lane);
            lane.deinit(self.gpa);
            self.vtable.free_slot(self.model_handle, slot, false, req.cache.key);
            self.inbox.complete(req, .failed, abi.Verdict.refuse(.failed, "out of memory"));
        };
    }

    /// Runs one prefill chunk for `lanes.items[idx]`. Returns `true` if the lane was removed.
    fn stepPrefillLane(
        self: *EngineRuntime,
        lanes: *std.ArrayListUnmanaged(ActiveLane),
        idx: usize,
        logits_work: []f32,
        raw_logits_work: []f32,
        scratch: *sampler.SamplerScratch,
    ) bool {
        const lane = &lanes.items[idx];
        const req = lane.req;
        if (req.isCancelled()) {
            self.finishLane(lanes, idx, .cancelled, .{});
            return true;
        }

        const prompt_len: u32 = @intCast(req.prompt.len);
        const start = lane.prefill_pos;
        const rem = prompt_len - start;
        const step_len: u32 = @min(rem, self.prefill_chunk_size);
        const is_last = (start + step_len) >= prompt_len;
        const chunk = req.prompt[start .. start + step_len];

        var logits_view: mv.QsLogitsView = .{};
        const pv = self.vtable.prefill(
            self.model_handle,
            lane.slot,
            abi.span(u32, chunk),
            start,
            is_last,
            &logits_view,
        );
        if (!pv.isOk()) {
            self.finishLane(lanes, idx, .failed, pv);
            return true;
        }

        lane.prefill_pos = start + step_len;
        lane.kv_len = lane.prefill_pos;
        lane.progress_done += step_len;
        self.reportProgress(.prefill_done, @intCast(step_len));

        if (!is_last) return false;

        // Prefill finished.
        self.clearLaneProgress(lane);
        if (req.isCancelled()) {
            self.finishLane(lanes, idx, .cancelled, .{});
            return true;
        }

        req.prefill_end_ns = nowNs();
        req.stats.prefill_ns = req.prefill_end_ns -| req.t0_ns;
        req.did_prefill = true;

        const pre_ev: abi.Event = .{
            .kind = .prefilled,
            .cached = lane.cached,
            .prompt_tokens = prompt_len,
        };
        if (req.sink.event(req.sink.ctx, req.id, &pre_ev) == .stop) {
            self.finishLane(lanes, idx, .stop, .{});
            return true;
        }
        if (req.max_tokens == 0) {
            self.finishLane(lanes, idx, .length, .{});
            return true;
        }

        // Sample & commit the first generated token from prefill's final logits.
        const row = logits_view.copyToF32(logits_work) catch {
            self.finishLane(lanes, idx, .failed, abi.Verdict.refuse(.failed, "invalid prefill logits"));
            return true;
        };

        const shaped = sampler.hasShaping(req.sampling);
        const lp_src: []const f32 = if (req.logprobs > 0 and shaped) blk: {
            @memcpy(raw_logits_work[0..row.len], row);
            break :blk raw_logits_work[0..row.len];
        } else row;

        if (shaped) sampler.applyPenaltiesAndBias(row, req.sampling, &lane.history);
        const tok = sampler.sample(self.gpa, row, req.sampling, &lane.rng, scratch) catch {
            self.finishLane(lanes, idx, .failed, abi.Verdict.refuse(.failed, "sampling failed"));
            return true;
        };

        var lp_arr: [1]abi.Logprob = undefined;
        const lps: []const abi.Logprob = if (req.logprobs > 0) blk: {
            lp_arr[0] = sampler.computeLogprob(lp_src, tok, lane.top_buf);
            break :blk &lp_arr;
        } else &.{};

        req.stats.rounds += 1;
        const maybe_reason = self.commitTokens(lane, &.{tok}, lps) catch {
            self.finishLane(lanes, idx, .failed, abi.Verdict.refuse(.failed, "out of memory"));
            return true;
        };
        if (maybe_reason) |reason| {
            self.finishLane(lanes, idx, reason, .{});
            return true;
        }

        lane.phase = .decoding;
        return false;
    }

    fn stepDecodeLanes(
        self: *EngineRuntime,
        lanes: *std.ArrayListUnmanaged(ActiveLane),
        batch_slots: []u32,
        batch_tokens: []u32,
        batch_lane_idx: []usize,
        batch_logits: []mv.QsLogitsView,
        to_finish_idx: []usize,
        to_finish_reason: []abi.Reason,
        to_finish_verdict: []abi.Verdict,
        logits_work: []f32,
        raw_logits_work: []f32,
        verify_logits_flat: []f32,
        scratch: *sampler.SamplerScratch,
    ) void {
        var b: usize = 0;
        for (lanes.items, 0..) |lane, i| {
            if (lane.phase == .decoding) {
                batch_lane_idx[b] = i;
                batch_slots[b] = lane.slot;
                batch_tokens[b] = lane.last_token;
                batch_logits[b] = .{};
                b += 1;
            }
        }
        if (b == 0) return;

        // Speculative draft/verify fast path for a solo eligible decoding lane.
        if (b == 1 and self.max_draft_tokens > 0 and verify_logits_flat.len > 0) {
            const idx = batch_lane_idx[0];
            const lane = &lanes.items[idx];
            const req = lane.req;
            const rem = req.max_tokens - req.emitted;
            if (!req.no_drafts and req.logprobs == 0 and rem > 1) {
                if (self.trySpeculativeRound(lanes, idx, rem, verify_logits_flat, scratch)) {
                    return;
                }
            }
        }

        // Standard continuous-batched decode across all `b` decoding lanes.
        const dv = self.vtable.decode_step(
            self.model_handle,
            abi.span(u32, batch_slots[0..b]),
            abi.span(u32, batch_tokens[0..b]),
            batch_logits.ptr,
        );
        if (!dv.isOk()) {
            // Fail all lanes in the batch in reverse index order so removal stays valid.
            var k = b;
            while (k > 0) {
                k -= 1;
                self.finishLane(lanes, batch_lane_idx[k], .failed, dv);
            }
            return;
        }

        // Sample & commit each lane in deterministic forward order, then remove finished lanes in reverse.
        var n_finish: usize = 0;

        for (0..b) |bi| {
            const idx = batch_lane_idx[bi];
            const lane = &lanes.items[idx];
            const req = lane.req;
            lane.kv_len += 1;
            req.stats.rounds += 1;

            if (req.isCancelled()) {
                to_finish_idx[n_finish] = idx;
                to_finish_reason[n_finish] = .cancelled;
                to_finish_verdict[n_finish] = .{};
                n_finish += 1;
                continue;
            }

            const row = batch_logits[bi].copyToF32(logits_work) catch {
                to_finish_idx[n_finish] = idx;
                to_finish_reason[n_finish] = .failed;
                to_finish_verdict[n_finish] = abi.Verdict.refuse(.failed, "invalid decode logits");
                n_finish += 1;
                continue;
            };

            const shaped = sampler.hasShaping(req.sampling);
            const lp_src: []const f32 = if (req.logprobs > 0 and shaped) blk: {
                @memcpy(raw_logits_work[0..row.len], row);
                break :blk raw_logits_work[0..row.len];
            } else row;

            if (shaped) sampler.applyPenaltiesAndBias(row, req.sampling, &lane.history);
            const tok = sampler.sample(self.gpa, row, req.sampling, &lane.rng, scratch) catch {
                to_finish_idx[n_finish] = idx;
                to_finish_reason[n_finish] = .failed;
                to_finish_verdict[n_finish] = abi.Verdict.refuse(.failed, "sampling failed");
                n_finish += 1;
                continue;
            };

            var lp_arr: [1]abi.Logprob = undefined;
            const lps: []const abi.Logprob = if (req.logprobs > 0) blk: {
                lp_arr[0] = sampler.computeLogprob(lp_src, tok, lane.top_buf);
                break :blk &lp_arr;
            } else &.{};

            const maybe_reason = self.commitTokens(lane, &.{tok}, lps) catch {
                to_finish_idx[n_finish] = idx;
                to_finish_reason[n_finish] = .failed;
                to_finish_verdict[n_finish] = abi.Verdict.refuse(.failed, "out of memory");
                n_finish += 1;
                continue;
            };
            if (maybe_reason) |reason| {
                to_finish_idx[n_finish] = idx;
                to_finish_reason[n_finish] = reason;
                to_finish_verdict[n_finish] = .{};
                n_finish += 1;
            }
        }

        // Remove finished lanes in descending index order so indices remain exact.
        var fi = n_finish;
        while (fi > 0) {
            fi -= 1;
            self.finishLane(lanes, to_finish_idx[fi], to_finish_reason[fi], to_finish_verdict[fi]);
        }
    }

    /// Attempts one speculative draft+verify round for `lanes.items[idx]`.
    /// Returns `true` if handled (including completion/failure); `false` to fall back to plain decode.
    fn trySpeculativeRound(
        self: *EngineRuntime,
        lanes: *std.ArrayListUnmanaged(ActiveLane),
        idx: usize,
        remaining_tokens: u32,
        verify_logits_flat: []f32,
        scratch: *sampler.SamplerScratch,
    ) bool {
        const draft_fn = self.vtable.draft_step orelse return false;
        const verify_fn = self.vtable.verify_step orelse return false;

        const lane = &lanes.items[idx];
        const req = lane.req;

        const draft_budget: u32 = @min(self.max_draft_tokens, remaining_tokens - 1);
        if (draft_budget == 0) return false;

        var draft_toks: [max_draft_cap]u32 = undefined;
        var draft_probs: [max_draft_cap]f32 = @splat(-1.0);
        var n_draft: u32 = 0;

        const dv = draft_fn(
            self.model_handle,
            lane.slot,
            lane.last_token,
            draft_budget,
            &draft_toks,
            &draft_probs,
            &n_draft,
        );
        if (!dv.isOk()) {
            self.finishLane(lanes, idx, .failed, dv);
            return true;
        }
        const k: usize = @min(n_draft, draft_budget);
        if (k == 0) return false;

        var view_buf: [max_draft_cap + 1]mv.QsLogitsView = @splat(.{});
        const vv = verify_fn(
            self.model_handle,
            lane.slot,
            lane.last_token,
            abi.span(u32, draft_toks[0..k]),
            &view_buf,
        );
        if (!vv.isOk()) {
            self.finishLane(lanes, idx, .failed, vv);
            return true;
        }

        const vocab: usize = self.vocab_size;
        var row_slices: [max_draft_cap + 1][]f32 = undefined;
        for (0..k + 1) |ri| {
            const dst = verify_logits_flat[ri * vocab .. (ri + 1) * vocab];
            row_slices[ri] = view_buf[ri].copyToF32(dst) catch {
                self.finishLane(lanes, idx, .failed, abi.Verdict.refuse(.failed, "invalid verify logits"));
                return true;
            };
        }

        // Check if drafter supplied valid positive probabilities for stochastic rejection.
        var has_probs = true;
        for (draft_probs[0..k]) |p| {
            if (!(p > 0.0 and p <= 1.0)) {
                has_probs = false;
                break;
            }
        }

        var out_toks: [max_draft_cap + 1]u32 = undefined;
        const outcome = sampler.verifySpeculative(
            self.gpa,
            draft_toks[0..k],
            if (has_probs) draft_probs[0..k] else null,
            row_slices[0 .. k + 1],
            req.sampling,
            &lane.history,
            &lane.rng,
            scratch,
            &out_toks,
        ) catch {
            self.finishLane(lanes, idx, .failed, abi.Verdict.refuse(.failed, "speculative verify failed"));
            return true;
        };

        // Rewind KV cache if any draft token was rejected.
        const new_kv_len: u32 = lane.kv_len + 1 + @as(u32, @intCast(outcome.accepted));
        if (outcome.accepted < k) {
            const rw_v = self.vtable.rewind_slot(self.model_handle, lane.slot, new_kv_len);
            if (!rw_v.isOk()) {
                self.finishLane(lanes, idx, .failed, rw_v);
                return true;
            }
        }
        lane.kv_len = new_kv_len;

        req.stats.rounds += 1;
        req.stats.drafted += k;
        req.stats.accepted += outcome.accepted;
        req.stats.spec_mode = abi.Str.of("speculative");

        const maybe_reason = self.commitTokens(lane, out_toks[0..outcome.emitted], &.{}) catch {
            self.finishLane(lanes, idx, .failed, abi.Verdict.refuse(.failed, "out of memory"));
            return true;
        };
        if (maybe_reason) |reason| {
            self.finishLane(lanes, idx, reason, .{});
        }
        return true;
    }
};

// ── C-ABI `mlx_serve_engine_v1` / `qs_engine_v1` Dispatch Table ──────────────

fn castRuntime(e: *anyopaque) *EngineRuntime {
    return @ptrCast(@alignCast(e));
}

fn cProbe(model_dir: abi.Str, config_json: abi.Str, out: *abi.Verdict) callconv(.c) bool {
    return mv.global_registry.findForProbe(model_dir, config_json, out) != null;
}

fn cLoadBytes(o: *const abi.Open, bytes: *u64) callconv(.c) abi.Verdict {
    var v: abi.Verdict = .{};
    const vt = mv.global_registry.findForProbe(o.model_dir, o.config_json, &v) orelse return v;
    return vt.load_bytes(o, bytes);
}

fn cContextFor(o: *const abi.Open, out: *u32) callconv(.c) abi.Verdict {
    var v: abi.Verdict = .{};
    const vt = mv.global_registry.findForProbe(o.model_dir, o.config_json, &v) orelse {
        out.* = if (o.context > 0) o.context else default_context_window;
        return abi.Verdict.ok;
    };
    if (vt.context_for) |cf| return cf(o, out);
    out.* = if (o.context > 0) o.context else default_context_window;
    return abi.Verdict.ok;
}

fn cOpen(o: *const abi.Open, info: *abi.Info, out: *abi.Verdict) callconv(.c) ?*anyopaque {
    const vt = mv.global_registry.findForProbe(o.model_dir, o.config_json, out) orelse return null;
    const rt = EngineRuntime.openWithVtable(std.heap.smp_allocator, vt, o, info, out) orelse return null;
    return @ptrCast(rt);
}

fn cClose(e: *anyopaque) callconv(.c) void {
    castRuntime(e).close();
}

fn cSubmit(e: *anyopaque, id: u64, r: *const abi.Request, sink: abi.Sink) callconv(.c) abi.Verdict {
    return castRuntime(e).submit(id, r, sink);
}

fn cCancel(e: *anyopaque, id: u64) callconv(.c) void {
    castRuntime(e).cancel(id);
}

fn cStatus(e: *anyopaque, out: *abi.Status) callconv(.c) void {
    castRuntime(e).status(out);
}

fn cMemory(e: *anyopaque, out: *abi.Memory) callconv(.c) void {
    castRuntime(e).memory(out);
}

fn cReportJson(e: *anyopaque, what: abi.Report, out: *abi.Str) callconv(.c) void {
    castRuntime(e).reportJson(what, out);
}

fn cTrim(e: *anyopaque, want_bytes: u64) callconv(.c) u64 {
    return castRuntime(e).trim(want_bytes);
}

fn cTokenize(e: *anyopaque, text: abi.Str, specials: bool, out: [*]u32, cap: usize) callconv(.c) usize {
    return castRuntime(e).tokenize(text, specials, out, cap);
}

fn cTokenBytes(e: *anyopaque, token: u32) callconv(.c) abi.Str {
    return castRuntime(e).tokenBytes(token);
}

fn cChatTemplate(e: *anyopaque) callconv(.c) abi.Str {
    return castRuntime(e).chatTemplate();
}

pub fn makeEngineTable() abi.Engine {
    return .{
        .probe = cProbe,
        .load_bytes = cLoadBytes,
        .open = cOpen,
        .close = cClose,
        .submit = cSubmit,
        .cancel = cCancel,
        .step = null, // own_thread engine
        .status = cStatus,
        .memory = cMemory,
        .report_json = cReportJson,
        .trim = cTrim,
        .media_rows = null,
        .embed = null,
        .decide = null,
        .tokenize = cTokenize,
        .token_bytes = cTokenBytes,
        .chat_template = cChatTemplate,
        .render = null,
        .admission = null,
        .context_for = cContextFor,
    };
}
