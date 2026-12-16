//! 100% Deterministic CPU Logit Sampler, Philox-4x32-10 PRNG, Speculative Verification,
//! Logprobs, EOS Matching, and Repetition-Loop Detector for `quickengine`.
//!
//! Zero nondeterminism: every tie is broken strictly by ascending `token_id`, all reductions
//! follow a fixed deterministic order in `f64`, and stochastic sampling uses the counter-based
//! Philox-4x32-10 PRNG.

const std = @import("std");
const abi = @import("engine_abi.zig");

const Allocator = std.mem.Allocator;

// ── Philox-4x32-10 Counter-Based PRNG (Salmon et al., SC '11) ────────────────

pub const Philox4x32 = struct {
    const M0: u32 = 0xD2511F53;
    const M1: u32 = 0xCD9E8D57;
    const W0: u32 = 0x9E3779B9;
    const W1: u32 = 0xBB67AE85;

    key: [2]u32,
    counter: [4]u32 = .{ 0, 0, 0, 0 },
    buf: [4]u32 = .{ 0, 0, 0, 0 },
    idx: u8 = 4,

    pub fn init(seed: u64) Philox4x32 {
        return .{
            .key = .{
                @truncate(seed),
                @truncate(seed >> 32),
            },
        };
    }

    pub fn initWithStream(seed: u64, stream_id: u64) Philox4x32 {
        return .{
            .key = .{
                @truncate(seed),
                @truncate(seed >> 32),
            },
            .counter = .{
                0,
                0,
                @truncate(stream_id),
                @truncate(stream_id >> 32),
            },
        };
    }

    pub fn block(ctr: [4]u32, key_in: [2]u32) [4]u32 {
        var c = ctr;
        var k = key_in;
        inline for (0..10) |round| {
            const p0: u64 = @as(u64, M0) * @as(u64, c[0]);
            const p1: u64 = @as(u64, M1) * @as(u64, c[2]);
            const lo0: u32 = @truncate(p0);
            const hi0: u32 = @truncate(p0 >> 32);
            const lo1: u32 = @truncate(p1);
            const hi1: u32 = @truncate(p1 >> 32);
            c = .{
                hi1 ^ c[1] ^ k[0],
                lo1,
                hi0 ^ c[3] ^ k[1],
                lo0,
            };
            if (round < 9) {
                k[0] +%= W0;
                k[1] +%= W1;
            }
        }
        return c;
    }

    fn refill(self: *Philox4x32) void {
        self.buf = block(self.counter, self.key);
        self.idx = 0;
        // Increment 128-bit little-endian counter.
        self.counter[0] +%= 1;
        if (self.counter[0] == 0) {
            self.counter[1] +%= 1;
            if (self.counter[1] == 0) {
                self.counter[2] +%= 1;
                if (self.counter[2] == 0) {
                    self.counter[3] +%= 1;
                }
            }
        }
    }

    pub fn nextU32(self: *Philox4x32) u32 {
        if (self.idx >= 4) self.refill();
        const v = self.buf[self.idx];
        self.idx += 1;
        return v;
    }

    pub fn nextU64(self: *Philox4x32) u64 {
        const lo: u64 = self.nextU32();
        const hi: u64 = self.nextU32();
        return lo | (hi << 32);
    }

    /// Exact 24-bit mantissa uniform `f32` in `[0, 1)`.
    pub fn nextUniformF32(self: *Philox4x32) f32 {
        const bits24: u32 = self.nextU32() >> 8;
        return @as(f32, @floatFromInt(bits24)) * (1.0 / 16777216.0);
    }

    /// Exact 53-bit mantissa uniform `f64` in `[0, 1)`.
    pub fn nextUniformF64(self: *Philox4x32) f64 {
        const bits53: u64 = self.nextU64() >> 11;
        return @as(f64, @floatFromInt(bits53)) * (1.0 / 9007199254740992.0);
    }
};

// ── Token History (Penalties + Generated Sequence) ───────────────────────────

pub const TokenHistory = struct {
    counts: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    sequence: std.ArrayListUnmanaged(u32) = .empty,

    pub fn deinit(self: *TokenHistory, gpa: Allocator) void {
        self.counts.deinit(gpa);
        self.sequence.deinit(gpa);
    }

    pub fn clearRetainingCapacity(self: *TokenHistory) void {
        self.counts.clearRetainingCapacity();
        self.sequence.clearRetainingCapacity();
    }

    pub fn record(self: *TokenHistory, gpa: Allocator, token: u32) !void {
        const gop = try self.counts.getOrPut(gpa, token);
        gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
        try self.sequence.append(gpa, token);
    }

    pub fn generatedLen(self: *const TokenHistory) usize {
        return self.sequence.items.len;
    }
};

// ── EOS & Repetition-Loop Detection ──────────────────────────────────────────

/// Checks whether `token` is in the request's EOS list (empty list disables EOS).
pub fn isEos(eos_tokens: []const u32, token: u32) bool {
    return std.mem.indexOfScalar(u32, eos_tokens, token) != null;
}

pub const LoopDetectorConfig = struct {
    enabled: bool = false,
    min_period: usize = 1,
    max_period: usize = 64,
    /// Minimum consecutive full repetitions of a period before declaring a loop.
    min_repeats: usize = 4,
    /// Minimum total tokens covered by the repeating tail (e.g. prevents 4 repeats of a single
    /// token like "...." from tripping unless at least `min_total_tokens` repeat).
    min_total_tokens: usize = 16,
};

pub const LoopMatch = struct {
    period: usize,
    repeats: usize,
    /// Index in the generated token stream where the repeating span begins.
    trim_start: u64,
};

pub const RepetitionLoopDetector = struct {
    cfg: LoopDetectorConfig = .{},

    /// Deterministic scan of `tokens` suffix for a repeating cycle of length `p` in
    /// `[min_period .. max_period]`. Returns the smallest matching period if found.
    pub fn detect(self: RepetitionLoopDetector, tokens: []const u32) ?LoopMatch {
        if (!self.cfg.enabled) return null;
        const n = tokens.len;
        if (n < self.cfg.min_total_tokens) return null;

        const min_p = @max(self.cfg.min_period, 1);
        const max_p = @min(self.cfg.max_period, n / @max(self.cfg.min_repeats, 2));
        if (max_p < min_p) return null;

        var p: usize = min_p;
        while (p <= max_p) : (p += 1) {
            const need_repeats = @max(self.cfg.min_repeats, (self.cfg.min_total_tokens + p - 1) / p);
            const need_len = p * need_repeats;
            if (n < need_len) continue;

            // Count how many consecutive periods match the trailing period `tokens[n-p .. n]`.
            const pattern = tokens[n - p .. n];
            var repeats: usize = 1;
            var pos: usize = n - p;
            while (pos >= p) {
                const prev = tokens[pos - p .. pos];
                if (!std.mem.eql(u32, prev, pattern)) break;
                repeats += 1;
                pos -= p;
            }
            if (repeats >= need_repeats) {
                // Keep one copy of the period (`pos + p`) or trim from the start of the loop (`pos`).
                return .{
                    .period = p,
                    .repeats = repeats,
                    .trim_start = @intCast(pos),
                };
            }
        }
        return null;
    }
};

// ── Logit Shaping & Logprobs ─────────────────────────────────────────────────

pub fn hasShaping(s: abi.Sampling) bool {
    return s.repeat_penalty != 1.0 or
        s.frequency_penalty != 0.0 or
        s.presence_penalty != 0.0 or
        s.logit_bias.len > 0;
}

/// Applies `repeat_penalty`, `presence_penalty`, `frequency_penalty`, and `logit_bias`
/// in-place on `logits` using the exact semantics of `mlx-serve`.
pub fn applyPenaltiesAndBias(logits: []f32, s: abi.Sampling, history: *const TokenHistory) void {
    const do_repeat = s.repeat_penalty != 1.0 and s.repeat_penalty > 0.0;
    const do_pf = s.presence_penalty != 0.0 or s.frequency_penalty != 0.0;
    if (do_repeat or do_pf) {
        var it = history.counts.iterator();
        while (it.next()) |entry| {
            const id = entry.key_ptr.*;
            if (id >= logits.len) continue;
            var x = logits[id];
            if (std.math.isNan(x)) continue;
            if (do_repeat) {
                x = if (x > 0.0) x / s.repeat_penalty else x * s.repeat_penalty;
            }
            if (do_pf) {
                x -= s.presence_penalty + s.frequency_penalty * @as(f32, @floatFromInt(entry.value_ptr.*));
            }
            logits[id] = x;
        }
    }
    for (abi.items(abi.Bias, s.logit_bias)) |b| {
        if (b.token < logits.len and !std.math.isNan(b.bias)) {
            logits[b.token] += b.bias;
        }
    }
}

/// Computes `token`'s log-probability under the unshaped raw `logits` row (exact `f64`
/// log-sum-exp) and populates `top_buf` with up to `top_buf.len` highest-probability tokens
/// in strictly deterministic descending order (ties broken by ascending `token_id`).
pub fn computeLogprob(raw_logits: []const f32, token: u32, top_buf: []abi.Bias) abi.Logprob {
    if (raw_logits.len == 0 or token >= raw_logits.len) {
        return .{ .token = token, .logprob = -std.math.inf(f32), .top = .{} };
    }
    var max_v: f32 = -std.math.inf(f32);
    for (raw_logits) |v| {
        if (!std.math.isNan(v) and v > max_v) max_v = v;
    }
    if (!std.math.isFinite(max_v)) {
        return .{ .token = token, .logprob = -std.math.inf(f32), .top = .{} };
    }
    var sum: f64 = 0.0;
    for (raw_logits) |v| {
        if (!std.math.isNan(v)) {
            sum += @exp(@as(f64, v) - @as(f64, max_v));
        }
    }
    const lse: f32 = max_v + @as(f32, @floatCast(@log(sum)));

    var n: usize = 0;
    if (top_buf.len > 0) {
        for (raw_logits, 0..) |v, i| {
            const x: f32 = if (std.math.isNan(v)) -std.math.inf(f32) else v;
            const tok_id: u32 = @intCast(i);
            if (n == top_buf.len) {
                const last = top_buf[n - 1];
                if (x < last.bias or (x == last.bias and tok_id > last.token)) continue;
            }
            var j: usize = if (n < top_buf.len) n else n - 1;
            if (n < top_buf.len) n += 1;
            while (j > 0) : (j -= 1) {
                const prev = top_buf[j - 1];
                const beats = (x > prev.bias) or (x == prev.bias and tok_id < prev.token);
                if (!beats) break;
                top_buf[j] = prev;
            }
            top_buf[j] = .{ .token = tok_id, .bias = x };
        }
        for (top_buf[0..n]) |*t| {
            t.bias -= lse;
        }
    }

    const tok_v = raw_logits[token];
    const tok_lp = if (std.math.isNan(tok_v)) -std.math.inf(f32) else tok_v - lse;
    return .{
        .token = token,
        .logprob = tok_lp,
        .top = abi.span(abi.Bias, top_buf[0..n]),
    };
}

// ── Deterministic Sampler ────────────────────────────────────────────────────

pub const Candidate = struct {
    token: u32,
    val: f32,
};

fn candidateDesc(_: void, a: Candidate, b: Candidate) bool {
    if (a.val != b.val) return a.val > b.val;
    return a.token < b.token;
}

/// Reusable scratch buffers to avoid per-step heap allocations during decode.
pub const SamplerScratch = struct {
    candidates: std.ArrayListUnmanaged(Candidate) = .empty,
    probs: std.ArrayListUnmanaged(f64) = .empty,

    pub fn deinit(self: *SamplerScratch, gpa: Allocator) void {
        self.candidates.deinit(gpa);
        self.probs.deinit(gpa);
    }
};

/// Deterministic greedy argmax over `logits` (ties strictly broken by lowest `token_id`).
pub fn argmaxDeterministic(logits: []const f32) u32 {
    if (logits.len == 0) return 0;
    var best_tok: u32 = 0;
    var best_val: f32 = -std.math.inf(f32);
    var found = false;
    for (logits, 0..) |v, i| {
        if (std.math.isNan(v)) continue;
        if (!found or v > best_val) {
            best_val = v;
            best_tok = @intCast(i);
            found = true;
        }
    }
    return best_tok;
}

/// Computes the deterministic filtered probability distribution over `logits` (already shaped
/// with penalties & bias) into `scratch.candidates` and `scratch.probs` (summing to 1.0).
/// Returns the number of active candidates `m >= 1`.
fn buildDistribution(
    gpa: Allocator,
    logits: []const f32,
    s: abi.Sampling,
    scratch: *SamplerScratch,
) !usize {
    scratch.candidates.clearRetainingCapacity();
    scratch.probs.clearRetainingCapacity();

    const inv_temp: f32 = 1.0 / s.temperature;

    // Pass 1: find maximum scaled finite logit.
    var max_scaled: f32 = -std.math.inf(f32);
    var max_tok: u32 = 0;
    var any_finite = false;
    for (logits, 0..) |v, i| {
        if (std.math.isNan(v) or !std.math.isFinite(v)) continue;
        const sv = v * inv_temp;
        if (!any_finite or sv > max_scaled) {
            max_scaled = sv;
            max_tok = @intCast(i);
            any_finite = true;
        }
    }
    if (!any_finite) {
        try scratch.candidates.append(gpa, .{ .token = 0, .val = 0.0 });
        try scratch.probs.append(gpa, 1.0);
        return 1;
    }

    // If min_p >= 1.0 or top_k == 1, distribution collapses deterministically to argmax.
    if (s.min_p >= 1.0 or s.top_k == 1) {
        try scratch.candidates.append(gpa, .{ .token = max_tok, .val = max_scaled });
        try scratch.probs.append(gpa, 1.0);
        return 1;
    }

    // Lower cutoff from min_p: exp(sv - max_scaled) >= min_p  <=>  sv >= max_scaled + ln(min_p).
    const has_min_p = s.min_p > 0.0 and s.min_p < 1.0;
    const min_p_thresh: f32 = if (has_min_p)
        max_scaled + @as(f32, @floatCast(@log(@as(f64, s.min_p))))
    else
        -std.math.inf(f32);

    // Collect surviving finite candidates.
    const use_top_k = s.top_k > 0 and s.top_k < logits.len;
    if (use_top_k and s.top_k <= 256) {
        // Fast bounded sorted insertion for small top_k: O(V * log K) worst-case, O(V) typical.
        const k: usize = @intCast(s.top_k);
        try scratch.candidates.ensureTotalCapacity(gpa, k);
        for (logits, 0..) |v, i| {
            if (std.math.isNan(v) or !std.math.isFinite(v)) continue;
            const sv = v * inv_temp;
            if (has_min_p and sv < min_p_thresh) continue;
            const cand: Candidate = .{ .token = @intCast(i), .val = sv };
            const items = scratch.candidates.items;
            if (items.len == k and !candidateDesc({}, cand, items[k - 1])) continue;
            var pos: usize = if (items.len < k) items.len else k - 1;
            if (items.len < k) {
                scratch.candidates.appendAssumeCapacity(cand);
            }
            const cur = scratch.candidates.items;
            while (pos > 0 and candidateDesc({}, cand, cur[pos - 1])) : (pos -= 1) {
                cur[pos] = cur[pos - 1];
            }
            cur[pos] = cand;
        }
    } else {
        for (logits, 0..) |v, i| {
            if (std.math.isNan(v) or !std.math.isFinite(v)) continue;
            const sv = v * inv_temp;
            if (has_min_p and sv < min_p_thresh) continue;
            // Skip underflowed tail (< exp(-88) ~ 0 in f32) unless top_k needs it.
            if (!use_top_k and (sv - max_scaled) < -80.0) continue;
            try scratch.candidates.append(gpa, .{ .token = @intCast(i), .val = sv });
        }
        if (scratch.candidates.items.len == 0) {
            try scratch.candidates.append(gpa, .{ .token = max_tok, .val = max_scaled });
        }
        std.mem.sort(Candidate, scratch.candidates.items, {}, candidateDesc);
        if (use_top_k and scratch.candidates.items.len > s.top_k) {
            scratch.candidates.shrinkRetainingCapacity(s.top_k);
        }
    }

    if (scratch.candidates.items.len == 0) {
        try scratch.candidates.append(gpa, .{ .token = max_tok, .val = max_scaled });
    }

    // Softmax weights in f64.
    const m = scratch.candidates.items.len;
    try scratch.probs.ensureTotalCapacity(gpa, m);
    var sum: f64 = 0.0;
    const top_val: f64 = scratch.candidates.items[0].val;
    for (scratch.candidates.items) |c| {
        const w = @exp(@as(f64, c.val) - top_val);
        scratch.probs.appendAssumeCapacity(w);
        sum += w;
    }

    // Nucleus (top_p) truncation.
    var keep: usize = m;
    if (s.top_p > 0.0 and s.top_p < 1.0 and sum > 0.0) {
        var cum: f64 = 0.0;
        const limit: f64 = s.top_p;
        keep = 0;
        for (scratch.probs.items) |w| {
            cum += w / sum;
            keep += 1;
            if (cum >= limit) break;
        }
        if (keep == 0) keep = 1;
        scratch.candidates.shrinkRetainingCapacity(keep);
        scratch.probs.shrinkRetainingCapacity(keep);
    }

    // Renormalize surviving probabilities to sum to 1.0.
    var norm_sum: f64 = 0.0;
    for (scratch.probs.items) |w| norm_sum += w;
    if (norm_sum <= 0.0 or !std.math.isFinite(norm_sum)) {
        scratch.candidates.shrinkRetainingCapacity(1);
        scratch.probs.shrinkRetainingCapacity(1);
        scratch.probs.items[0] = 1.0;
        return 1;
    }
    const inv_norm = 1.0 / norm_sum;
    for (scratch.probs.items) |*w| w.* *= inv_norm;
    return scratch.candidates.items.len;
}

/// Samples one token deterministically from `logits` (already shaped by `applyPenaltiesAndBias`).
pub fn sample(
    gpa: Allocator,
    logits: []const f32,
    s: abi.Sampling,
    rng: *Philox4x32,
    scratch: *SamplerScratch,
) !u32 {
    if (logits.len == 0) return error.EmptyLogits;

    // Greedy fast path: temperature <= 0.
    if (s.temperature <= 0.0) {
        return argmaxDeterministic(logits);
    }

    // O(V) zero-sort fast path when no top_k / top_p / min_p truncation is active.
    if (s.top_k == 0 and s.top_p >= 1.0 and s.min_p <= 0.0) {
        const inv_temp: f32 = 1.0 / s.temperature;
        var max_v: f32 = -std.math.inf(f32);
        var any_finite = false;
        for (logits) |v| {
            if (std.math.isNan(v) or !std.math.isFinite(v)) continue;
            const sv = v * inv_temp;
            if (!any_finite or sv > max_v) {
                max_v = sv;
                any_finite = true;
            }
        }
        if (!any_finite) return 0;
        var sum: f64 = 0.0;
        for (logits) |v| {
            if (std.math.isNan(v) or !std.math.isFinite(v)) continue;
            sum += @exp(@as(f64, v * inv_temp) - @as(f64, max_v));
        }
        const target = rng.nextUniformF64() * sum;
        var cum: f64 = 0.0;
        var last_valid: u32 = 0;
        for (logits, 0..) |v, i| {
            if (std.math.isNan(v) or !std.math.isFinite(v)) continue;
            last_valid = @intCast(i);
            cum += @exp(@as(f64, v * inv_temp) - @as(f64, max_v));
            if (cum > target) return last_valid;
        }
        return last_valid;
    }

    const m = try buildDistribution(gpa, logits, s, scratch);
    if (m == 1) return scratch.candidates.items[0].token;

    const u = rng.nextUniformF64();
    var cum: f64 = 0.0;
    for (scratch.candidates.items, scratch.probs.items) |cand, p| {
        cum += p;
        if (u < cum) return cand.token;
    }
    return scratch.candidates.items[m - 1].token;
}

// ── Deterministic Speculative Verification (Greedy + Stochastic) ─────────────

pub const SpecVerifyOutcome = struct {
    /// Number of draft tokens accepted in `0..draft_tokens.len`.
    accepted: usize,
    /// Total tokens emitted in this round (`accepted + 1`: accepted drafts + corrected/bonus token).
    emitted: usize,
};

/// Verifies `draft_tokens[0..k]` against target logits rows `target_logits[0..k+1]` (each row
/// mutable so penalties/bias can be applied incrementally with `history`), writing the accepted
/// prefix plus the final corrected/bonus token into `out_tokens[0..emitted]`.
///
/// Updates `history` with every committed token only when `record_history` is true; callers
/// that apply EOS/max_tokens truncation before recording history pass `record_history = false`
/// and use a temporary copy or record after truncation.
pub fn verifySpeculative(
    gpa: Allocator,
    draft_tokens: []const u32,
    draft_probs: ?[]const f32,
    target_logits_rows: []const []f32,
    s: abi.Sampling,
    history: *const TokenHistory,
    rng: *Philox4x32,
    scratch: *SamplerScratch,
    out_tokens: []u32,
) !SpecVerifyOutcome {
    const k = draft_tokens.len;
    if (target_logits_rows.len < k + 1 or out_tokens.len < k + 1) {
        return error.BufferTooSmall;
    }

    // Track intra-round history deltas cleanly without mutating caller's history.
    var round_hist: TokenHistory = .{};
    defer round_hist.deinit(gpa);
    const shaped = hasShaping(s);
    if (shaped) {
        var it = history.counts.iterator();
        while (it.next()) |e| {
            try round_hist.counts.put(gpa, e.key_ptr.*, e.value_ptr.*);
        }
    }

    var accepted: usize = 0;
    for (0..k) |i| {
        const row = target_logits_rows[i];
        if (shaped) applyPenaltiesAndBias(row, s, &round_hist);

        const draft_tok = draft_tokens[i];
        if (s.temperature <= 0.0) {
            // Greedy verification: exact argmax match.
            const target_tok = argmaxDeterministic(row);
            if (target_tok == draft_tok) {
                out_tokens[i] = draft_tok;
                accepted += 1;
                if (shaped) try round_hist.record(gpa, draft_tok);
            } else {
                out_tokens[i] = target_tok;
                return .{ .accepted = accepted, .emitted = accepted + 1 };
            }
        } else {
            // Stochastic Leviathan/Chen rejection sampling.
            const m = try buildDistribution(gpa, row, s, scratch);
            var p_draft: f64 = 0.0;
            for (scratch.candidates.items, scratch.probs.items) |cand, p| {
                if (cand.token == draft_tok) {
                    p_draft = p;
                    break;
                }
            }
            const q_raw: f64 = if (draft_probs) |qp|
                (if (i < qp.len and qp[i] > 0.0 and std.math.isFinite(qp[i])) @as(f64, qp[i]) else 1.0)
            else
                1.0;

            const accept_prob = @min(1.0, p_draft / @max(q_raw, 1e-12));
            const u = rng.nextUniformF64();
            if (u <= accept_prob and p_draft > 0.0) {
                out_tokens[i] = draft_tok;
                accepted += 1;
                if (shaped) try round_hist.record(gpa, draft_tok);
            } else {
                // Sample corrected token from residual distribution max(0, p - q_at_draft).
                var res_sum: f64 = 0.0;
                for (scratch.candidates.items, scratch.probs.items) |cand, *p| {
                    if (cand.token == draft_tok) {
                        p.* = @max(0.0, p.* - q_raw);
                    }
                    res_sum += p.*;
                }
                var corrected = scratch.candidates.items[0].token;
                if (res_sum > 0.0) {
                    const u_res = rng.nextUniformF64() * res_sum;
                    var cum: f64 = 0.0;
                    for (scratch.candidates.items[0..m], scratch.probs.items[0..m]) |cand, p| {
                        cum += p;
                        if (u_res < cum) {
                            corrected = cand.token;
                            break;
                        }
                        corrected = cand.token;
                    }
                }
                out_tokens[i] = corrected;
                return .{ .accepted = accepted, .emitted = accepted + 1 };
            }
        }
    }

    // All `k` draft tokens accepted -> sample bonus token from row `k`.
    const bonus_row = target_logits_rows[k];
    if (shaped) applyPenaltiesAndBias(bonus_row, s, &round_hist);
    const bonus_tok = try sample(gpa, bonus_row, s, rng, scratch);
    out_tokens[k] = bonus_tok;
    return .{ .accepted = k, .emitted = k + 1 };
}

// ── Unit Tests ───────────────────────────────────────────────────────────────

const testing = std.testing;

test "sampler: Philox-4x32-10 is bit-for-bit deterministic and well-distributed" {
    var r1 = Philox4x32.init(0x1234_5678_9abc_def0);
    var r2 = Philox4x32.init(0x1234_5678_9abc_def0);
    var r3 = Philox4x32.init(0x1234_5678_9abc_def1);

    var same_as_diff: usize = 0;
    var mean: f64 = 0.0;
    const n_draws = 4096;
    for (0..n_draws) |_| {
        const a = r1.nextU32();
        const b = r2.nextU32();
        const c = r3.nextU32();
        try testing.expectEqual(a, b);
        if (a == c) same_as_diff += 1;
    }
    try testing.expect(same_as_diff < 4);

    for (0..n_draws) |_| {
        const u = r1.nextUniformF32();
        try testing.expect(u >= 0.0 and u < 1.0);
        mean += @as(f64, u);
    }
    mean /= @as(f64, n_draws);
    try testing.expectApproxEqAbs(0.5, mean, 0.03);
}

test "sampler: greedy argmax breaks ties by lowest token_id and ignores NaNs" {
    const logits = [_]f32{ std.math.nan(f32), 2.5, 5.0, 5.0, 1.0 };
    var scratch: SamplerScratch = .{};
    defer scratch.deinit(testing.allocator);
    var rng = Philox4x32.init(42);
    const tok = try sample(testing.allocator, &logits, .{ .temperature = 0.0 }, &rng, &scratch);
    try testing.expectEqual(@as(u32, 2), tok);
}

test "sampler: penalties and logit_bias match mlx-serve semantics" {
    var hist: TokenHistory = .{};
    defer hist.deinit(testing.allocator);
    try hist.record(testing.allocator, 1);
    try hist.record(testing.allocator, 1);
    try hist.record(testing.allocator, 2);

    var row = [_]f32{ 1.0, 4.0, -2.0, 3.0 };
    const bias = [_]abi.Bias{ .{ .token = 3, .bias = -10.0 }, .{ .token = 999, .bias = 5.0 } };
    applyPenaltiesAndBias(&row, .{
        .repeat_penalty = 2.0,
        .presence_penalty = 0.5,
        .frequency_penalty = 0.25,
        .logit_bias = abi.span(abi.Bias, &bias),
    }, &hist);

    try testing.expectApproxEqAbs(@as(f32, 1.0), row[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 4.0 / 2.0 - 0.5 - 0.5), row[1], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, -2.0 * 2.0 - 0.5 - 0.25), row[2], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, -7.0), row[3], 1e-6);
}

test "sampler: top_k, top_p, min_p, and seeded sampling are deterministic" {
    const logits = [_]f32{ 0.1, 3.0, 2.8, 0.2, 2.9, -5.0 };
    var scratch: SamplerScratch = .{};
    defer scratch.deinit(testing.allocator);

    // Seeded determinism across two runs.
    var rng_a = Philox4x32.init(9999);
    var rng_b = Philox4x32.init(9999);
    const cfg: abi.Sampling = .{ .temperature = 0.8, .top_k = 3, .top_p = 0.9, .min_p = 0.05 };
    for (0..32) |_| {
        const ta = try sample(testing.allocator, &logits, cfg, &rng_a, &scratch);
        const tb = try sample(testing.allocator, &logits, cfg, &rng_b, &scratch);
        try testing.expectEqual(ta, tb);
        // top_k=3 allows only {1, 4, 2}.
        try testing.expect(ta == 1 or ta == 4 or ta == 2);
    }

    // min_p = 0.95 keeps only token 1 (3.0 vs 2.9 -> exp(-0.1) = 0.9048 < 0.95).
    var rng_c = Philox4x32.init(77);
    for (0..16) |_| {
        const tc = try sample(testing.allocator, &logits, .{ .temperature = 1.0, .min_p = 0.95 }, &rng_c, &scratch);
        try testing.expectEqual(@as(u32, 1), tc);
    }
}

test "sampler: computeLogprob matches log-softmax and orders top-k deterministically" {
    const row = [_]f32{ 0.0, @log(@as(f32, 3.0)), 0.0, @log(@as(f32, 4.0)) }; // probs: 1/9, 3/9, 1/9, 4/9
    var top: [2]abi.Bias = undefined;
    const lp = computeLogprob(&row, 1, &top);
    try testing.expectApproxEqAbs(@log(@as(f32, 3.0 / 9.0)), lp.logprob, 1e-5);
    try testing.expectEqual(@as(usize, 2), lp.top.len);
    try testing.expectEqual(@as(u32, 3), top[0].token);
    try testing.expectApproxEqAbs(@log(@as(f32, 4.0 / 9.0)), top[0].bias, 1e-5);
    try testing.expectEqual(@as(u32, 1), top[1].token);
}

test "sampler: speculative verification (greedy exact accept/reject + bonus)" {
    var r0 = [_]f32{ 0.0, 5.0, 1.0, 0.0 }; // argmax = 1
    var r1 = [_]f32{ 0.0, 1.0, 6.0, 0.0 }; // argmax = 2
    var r2 = [_]f32{ 0.0, 0.0, 0.0, 9.0 }; // argmax = 3
    var r3 = [_]f32{ 7.0, 0.0, 0.0, 0.0 }; // bonus argmax = 0
    const rows = [_][]f32{ &r0, &r1, &r2, &r3 };
    const hist: TokenHistory = .{};
    var scratch: SamplerScratch = .{};
    defer scratch.deinit(testing.allocator);
    var rng = Philox4x32.init(1);
    var out: [4]u32 = undefined;

    // All 3 accepted + bonus token 0.
    const all_ok = try verifySpeculative(
        testing.allocator,
        &.{ 1, 2, 3 },
        null,
        &rows,
        .{ .temperature = 0.0 },
        &hist,
        &rng,
        &scratch,
        &out,
    );
    try testing.expectEqual(@as(usize, 3), all_ok.accepted);
    try testing.expectEqual(@as(usize, 4), all_ok.emitted);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 0 }, out[0..all_ok.emitted]);

    // Reject at draft[1] (drafted 0 instead of 2) -> emit [1, 2].
    const partial = try verifySpeculative(
        testing.allocator,
        &.{ 1, 0, 3 },
        null,
        &rows,
        .{ .temperature = 0.0 },
        &hist,
        &rng,
        &scratch,
        &out,
    );
    try testing.expectEqual(@as(usize, 1), partial.accepted);
    try testing.expectEqual(@as(usize, 2), partial.emitted);
    try testing.expectEqualSlices(u32, &.{ 1, 2 }, out[0..partial.emitted]);
}

test "sampler: repetition loop detector catches periodic cycles and ignores non-loops" {
    const det: RepetitionLoopDetector = .{
        .cfg = .{ .enabled = true, .min_period = 1, .max_period = 16, .min_repeats = 4, .min_total_tokens = 12 },
    };
    const normal = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14 };
    try testing.expect(det.detect(&normal) == null);

    // Prefix [99, 98] followed by 4 repeats of [10, 20, 30] (period=3, len=12).
    const looped = [_]u32{ 99, 98, 10, 20, 30, 10, 20, 30, 10, 20, 30, 10, 20, 30 };
    const m = det.detect(&looped).?;
    try testing.expectEqual(@as(usize, 3), m.period);
    try testing.expectEqual(@as(usize, 4), m.repeats);
    try testing.expectEqual(@as(u64, 2), m.trim_start);

    try testing.expect(isEos(&.{ 2, 151645 }, 151645));
    try testing.expect(!isEos(&.{}, 151645));
}
