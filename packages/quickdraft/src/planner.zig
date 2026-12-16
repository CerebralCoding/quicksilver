//! Adaptive Width & Splash-Tree Expected-Value (EV) Planner.
//!
//! Pure-Zig, zero-allocation hot-path speculative width & tree-budget optimizer combining:
//! - Per-slot & per-depth online EMA acceptance tracker (`AcceptanceTracker`) with strict
//!   observed-label eligibility (never poisons unobserved descendants below a rejected parent).
//! - Deterministic online IRLS calibration (`VerifyBudget`, `CalibStream`, `CalibParams`)
//!   with separate greedy/sampled 4,096-label rolling histories and exact Schur-complement
//!   arrowhead Hessian refits in `f64`.
//! - Exact-shape `(active_lanes, physical_w)` latency table (`StepCosts`) with 2-sample PSO
//!   warmup filtering, `compiled_or_repacked` guards, `>2.5x` spike rejection, and monotone
//!   linear interpolation/extrapolation.
//! - Hardware compute-knee protection (`ComputeKneeConfig`) for `B=1` linear/tree AND `B=64`
//!   pooled `GROUP_W` regimes (e.g. `W=4..8`).
//! - Bucketed `GroupPlanner`, exact-shape conservative `SplashGroupPlanner`, `W45AdaptPlanner`,
//!   and `AdaptiveWidthPlan` (`E[tokens]/verify_ms` optimizer with 5% hysteresis).
//! - Best-first marginal-EV Splash-Tree fan-out budget allocator (`allocateSplashTreeBudget`).

const std = @import("std");
const tree_mod = @import("tree.zig");

pub const MAX_TREE_NODES = tree_mod.MAX_TREE_NODES;
pub const MAX_TRACKED_DEPTH: usize = 16;
pub const MAX_TRACKED_SLOTS: usize = 64;
pub const MAX_SOLO_WIDTH: u8 = 16;
pub const MAX_GROUP_WIDTH: u8 = 8;

pub const history_cap: usize = 4096;
pub const refit_interval: u32 = 64;
pub const min_fit_labels: usize = 64;
pub const irls_iters: usize = 4;
pub const irls_lambda: f64 = 1.0;
pub const prob_eps: f32 = 1e-5;
pub const min_slope: f32 = 0.25;
pub const max_slope: f32 = 4.0;
pub const min_bias: f32 = -4.0;
pub const max_bias: f32 = 4.0;

pub const step_cost_warmup_samples: u32 = 2;
pub const step_cost_min_trusted: u32 = 3;
pub const step_cost_spike_ratio: f32 = 2.5;
pub const step_cost_ewma_alpha: f32 = 0.25;
pub const step_cost_table_cap: usize = 256;

pub const min_width: u8 = 1;
pub const min_samples: u32 = 3;
pub const ring_len: usize = 5;
pub const ewma_alpha: f32 = 0.25;
pub const default_hysteresis_margin: f32 = 0.05;
pub const reprobe_interval: u32 = 64;
pub const outlier_clamp_ratio: f32 = 2.5;
pub const mad_to_sigma: f32 = 1.4826;
pub const low_n_cushion: f32 = 0.10;
pub const num_buckets: usize = 7;
pub const max_lane_entries: usize = 64;

pub const PlannerError = error{
    InvalidConfig,
    InvalidBudget,
    InvalidShape,
};

pub fn clampProb(raw_p: f32) f32 {
    if (!std.math.isFinite(raw_p)) return prob_eps;
    return std.math.clamp(raw_p, prob_eps, 1.0 - prob_eps);
}

pub fn logitF64(p_val: f64) f64 {
    const eps_f64: f64 = @floatCast(prob_eps);
    const pc = std.math.clamp(p_val, eps_f64, 1.0 - eps_f64);
    return @log(pc / (1.0 - pc));
}

pub fn sigmoidF64(x_val: f64) f64 {
    if (!std.math.isFinite(x_val)) return if (x_val > 0.0) 1.0 else 0.0;
    const xc = std.math.clamp(x_val, -30.0, 30.0);
    if (xc >= 0.0) {
        return 1.0 / (1.0 + @exp(-xc));
    }
    const ez = @exp(xc);
    return ez / (1.0 + ez);
}

pub fn logitF32(raw_p: f32) f32 {
    return @floatCast(logitF64(@floatCast(clampProb(raw_p))));
}

pub fn sigmoidF32(x_val: f32) f32 {
    return @floatCast(sigmoidF64(@floatCast(x_val)));
}

// ── Per-Slot & Per-Depth Online EMA Acceptance Tracker ───────────────────────

pub const AcceptanceTracker = struct {
    alpha: f32 = 0.20,
    depth_ema: [MAX_TRACKED_DEPTH]f32 = @splat(0.65),
    depth_samples: [MAX_TRACKED_DEPTH]u32 = @splat(0),
    slot_ema_accepted: [MAX_TRACKED_SLOTS]f32 = @splat(0.0),
    slot_rounds: [MAX_TRACKED_SLOTS]u32 = @splat(0),

    pub fn init(alpha: f32) AcceptanceTracker {
        const a = if (std.math.isFinite(alpha) and alpha > 0.0 and alpha <= 1.0) alpha else 0.20;
        return .{ .alpha = a };
    }

    pub fn reset(self: *AcceptanceTracker) void {
        const a = self.alpha;
        self.* = init(a);
    }

    pub fn resetSlot(self: *AcceptanceTracker, slot_idx: usize) void {
        if (slot_idx >= MAX_TRACKED_SLOTS) return;
        self.slot_ema_accepted[slot_idx] = 0.0;
        self.slot_rounds[slot_idx] = 0;
    }

    /// Record one verification round for `slot_idx` with `drafted_len` proposed drafts
    /// and `accepted_drafts` accepted drafts.
    ///
    /// Strictly respects observed-label eligibility: only depths `0 .. min(accepted_drafts, drafted_len - 1)`
    /// are observed (`d < accepted_drafts` -> 1.0, `d == accepted_drafts` -> 0.0).
    pub fn observeRound(
        self: *AcceptanceTracker,
        slot_idx: usize,
        drafted_len: usize,
        accepted_drafts: usize,
    ) void {
        const acc_clamped = @min(accepted_drafts, drafted_len);
        if (slot_idx < MAX_TRACKED_SLOTS) {
            const acc_f: f32 = @floatFromInt(acc_clamped);
            self.slot_rounds[slot_idx] +|= 1;
            if (self.slot_rounds[slot_idx] == 1) {
                self.slot_ema_accepted[slot_idx] = acc_f;
            } else {
                self.slot_ema_accepted[slot_idx] =
                    (1.0 - self.alpha) * self.slot_ema_accepted[slot_idx] + self.alpha * acc_f;
            }
        }

        if (drafted_len == 0) return;
        const last_eligible = @min(@min(acc_clamped, drafted_len - 1), MAX_TRACKED_DEPTH - 1);
        var d: usize = 0;
        while (d <= last_eligible) : (d += 1) {
            const obs: f32 = if (d < acc_clamped) 1.0 else 0.0;
            self.depth_samples[d] +|= 1;
            if (self.depth_samples[d] == 1) {
                self.depth_ema[d] = obs;
            } else if (self.depth_samples[d] <= min_samples) {
                const n_f: f32 = @floatFromInt(self.depth_samples[d]);
                self.depth_ema[d] += (obs - self.depth_ema[d]) / n_f;
            } else {
                self.depth_ema[d] = (1.0 - self.alpha) * self.depth_ema[d] + self.alpha * obs;
            }
        }
    }

    pub fn depthAcceptRate(self: *const AcceptanceTracker, depth: usize) f32 {
        const idx = @min(depth, MAX_TRACKED_DEPTH - 1);
        return std.math.clamp(self.depth_ema[idx], 0.0, 1.0);
    }

    pub fn slotAcceptedEma(self: *const AcceptanceTracker, slot_idx: usize) f32 {
        if (slot_idx >= MAX_TRACKED_SLOTS) return 0.0;
        return self.slot_ema_accepted[slot_idx];
    }

    /// Expected committed tokens `1 + sum_{d=0}^{width-2} prod_{k=0}^{d} p_accept[k]`
    /// for a linear draft block of total verify width `width` (`1` anchor + `width - 1` drafts).
    pub fn expectedLinearTokens(self: *const AcceptanceTracker, width: u8) f32 {
        if (width == 0) return 0.0;
        var expected: f64 = 1.0;
        var reach: f64 = 1.0;
        const n_drafts = @as(usize, width - 1);
        var d: usize = 0;
        while (d < n_drafts) : (d += 1) {
            reach *= @as(f64, @floatCast(self.depthAcceptRate(d)));
            expected += reach;
        }
        return @floatCast(expected);
    }
};

// ── Online Calibrated Acceptance Budget (Ported from `splash_budget.zig`) ────

pub const ObservedLabel = struct {
    raw_logit: f32 = 0.0,
    pos: u8 = 0,
    accepted: u8 = 0,
};

pub const CalibParams = struct {
    fitted: bool = false,
    slope: f32 = 1.0,
    bias: [MAX_TRACKED_DEPTH]f32 = @splat(0.0),

    pub fn calibratedProb(self: *const CalibParams, pos: usize, raw_prob: f32) f32 {
        if (!std.math.isFinite(raw_prob)) return 0.0;
        const p_bounded = std.math.clamp(raw_prob, 0.0, 1.0);
        if (!self.fitted) return p_bounded;
        const pos_idx = @min(pos, MAX_TRACKED_DEPTH - 1);
        const x_logit = logitF64(@floatCast(clampProb(p_bounded)));
        const eta = @as(f64, @floatCast(self.slope)) * x_logit + @as(f64, @floatCast(self.bias[pos_idx]));
        return @floatCast(sigmoidF64(eta));
    }
};

pub const CalibStream = struct {
    labels: [history_cap]ObservedLabel = @splat(.{}),
    head: usize = 0,
    len: usize = 0,
    total_cycles: u64 = 0,
    cycles_since_refit: u32 = 0,
    refit_count: u32 = 0,
    params: CalibParams = .{},

    pub fn reset(self: *CalibStream) void {
        self.* = .{};
    }

    pub fn recordOutcome(self: *CalibStream, raw_probs: []const f32, accepted_drafts: usize) usize {
        if (raw_probs.len == 0) return 0;
        const last_eligible = @min(@min(accepted_drafts, raw_probs.len - 1), MAX_TRACKED_DEPTH - 1);
        var added: usize = 0;
        var p_idx: usize = 0;
        while (p_idx <= last_eligible) : (p_idx += 1) {
            const rp = raw_probs[p_idx];
            if (!std.math.isFinite(rp)) continue;
            const pc = clampProb(rp);
            self.labels[self.head] = .{
                .raw_logit = @floatCast(logitF64(@floatCast(pc))),
                .pos = @intCast(p_idx),
                .accepted = if (p_idx < accepted_drafts) 1 else 0,
            };
            self.head = (self.head + 1) % history_cap;
            if (self.len < history_cap) self.len += 1;
            added += 1;
        }

        if (added > 0) {
            self.total_cycles +|= 1;
            self.cycles_since_refit +|= 1;
            if (self.cycles_since_refit >= refit_interval and self.len >= min_fit_labels) {
                self.refit();
                self.cycles_since_refit = 0;
            }
        }
        return added;
    }

    /// Deterministic fixed-order L2-regularized Newton/IRLS Schur-complement solver in `f64`.
    pub fn refit(self: *CalibStream) void {
        if (self.len < min_fit_labels) return;
        const n_obs = self.len;
        const start = if (n_obs < history_cap) 0 else self.head;

        var s_cur: f64 = 1.0;
        var b_cur: [MAX_TRACKED_DEPTH]f64 = @splat(0.0);

        var iter: usize = 0;
        while (iter < irls_iters) : (iter += 1) {
            var g_s: f64 = irls_lambda * (s_cur - 1.0);
            var h_ss: f64 = irls_lambda;
            var g_b: [MAX_TRACKED_DEPTH]f64 = @splat(0.0);
            var h_sb: [MAX_TRACKED_DEPTH]f64 = @splat(0.0);
            var h_bb: [MAX_TRACKED_DEPTH]f64 = @splat(irls_lambda);

            for (0..MAX_TRACKED_DEPTH) |pi| {
                g_b[pi] = irls_lambda * b_cur[pi];
            }

            var k_obs: usize = 0;
            while (k_obs < n_obs) : (k_obs += 1) {
                const slot = (start + k_obs) % history_cap;
                const lbl = self.labels[slot];
                const p_i: usize = @min(@as(usize, lbl.pos), MAX_TRACKED_DEPTH - 1);
                const x_val: f64 = @floatCast(lbl.raw_logit);
                const y_val: f64 = if (lbl.accepted != 0) 1.0 else 0.0;
                const eta = s_cur * x_val + b_cur[p_i];
                const p_hat = sigmoidF64(eta);
                const resid = p_hat - y_val;
                const wt = p_hat * (1.0 - p_hat);

                g_s += resid * x_val;
                h_ss += wt * x_val * x_val;
                g_b[p_i] += resid;
                h_sb[p_i] += wt * x_val;
                h_bb[p_i] += wt;
            }

            var schur: f64 = h_ss;
            var rhs_s: f64 = -g_s;
            for (0..MAX_TRACKED_DEPTH) |pi| {
                const inv_hbb = 1.0 / h_bb[pi];
                schur -= (h_sb[pi] * h_sb[pi]) * inv_hbb;
                rhs_s += (h_sb[pi] * g_b[pi]) * inv_hbb;
            }

            if (!std.math.isFinite(schur) or schur < 1e-6 or !std.math.isFinite(rhs_s)) break;
            const delta_s = std.math.clamp(rhs_s / schur, -1.5, 1.5);
            if (!std.math.isFinite(delta_s)) break;

            const next_s = std.math.clamp(s_cur + delta_s, @as(f64, min_slope), @as(f64, max_slope));
            if (!std.math.isFinite(next_s)) break;
            const eff_delta_s = next_s - s_cur;

            var next_b: [MAX_TRACKED_DEPTH]f64 = b_cur;
            var all_ok = true;
            for (0..MAX_TRACKED_DEPTH) |pi| {
                const raw_db = (-g_b[pi] - h_sb[pi] * eff_delta_s) / h_bb[pi];
                if (!std.math.isFinite(raw_db)) {
                    all_ok = false;
                    break;
                }
                const delta_b = std.math.clamp(raw_db, -2.0, 2.0);
                next_b[pi] = std.math.clamp(b_cur[pi] + delta_b, @as(f64, min_bias), @as(f64, max_bias));
            }
            if (!all_ok) break;

            s_cur = next_s;
            b_cur = next_b;
        }

        if (!std.math.isFinite(s_cur)) return;
        for (0..MAX_TRACKED_DEPTH) |pi| {
            if (!std.math.isFinite(b_cur[pi])) return;
        }

        self.params.slope = @floatCast(s_cur);
        for (0..MAX_TRACKED_DEPTH) |pi| {
            self.params.bias[pi] = @floatCast(b_cur[pi]);
        }
        self.params.fitted = true;
        self.refit_count +|= 1;
    }
};

pub const VerifyBudget = struct {
    greedy: CalibStream = .{},
    sampled: CalibStream = .{},
    slot_cycles: u32 = 0,
    slot_accepted_ewma: f32 = 0.0,

    pub fn init() VerifyBudget {
        return .{};
    }

    pub fn resetSlot(self: *VerifyBudget) void {
        self.slot_cycles = 0;
        self.slot_accepted_ewma = 0.0;
    }

    pub fn resetAll(self: *VerifyBudget) void {
        self.* = .{};
    }

    pub fn streamConst(self: *const VerifyBudget, is_sampled: bool) *const CalibStream {
        return if (is_sampled) &self.sampled else &self.greedy;
    }

    pub fn streamMut(self: *VerifyBudget, is_sampled: bool) *CalibStream {
        return if (is_sampled) &self.sampled else &self.greedy;
    }

    pub fn isFitted(self: *const VerifyBudget, is_sampled: bool) bool {
        return self.streamConst(is_sampled).params.fitted;
    }

    pub fn recordOutcome(self: *VerifyBudget, raw_probs: []const f32, accepted_drafts: usize, is_sampled: bool) usize {
        const added = self.streamMut(is_sampled).recordOutcome(raw_probs, accepted_drafts);
        if (added > 0) {
            const acc_f: f32 = @floatFromInt(@min(accepted_drafts, raw_probs.len));
            self.slot_cycles +|= 1;
            if (self.slot_cycles == 1) {
                self.slot_accepted_ewma = acc_f;
            } else {
                self.slot_accepted_ewma = 0.75 * self.slot_accepted_ewma + 0.25 * acc_f;
            }
        }
        return added;
    }

    pub fn calibratedProb(self: *const VerifyBudget, pos: usize, raw_prob: f32, is_sampled: bool) f32 {
        return self.streamConst(is_sampled).params.calibratedProb(pos, raw_prob);
    }

    pub fn expectedCommittedTokens(
        self: *const VerifyBudget,
        raw_probs: []const f32,
        width: u8,
        is_sampled: bool,
    ) f32 {
        if (width == 0) return 0.0;
        var expected: f64 = 1.0;
        var reach: f64 = 1.0;
        const n_drafts = @min(@as(usize, width - 1), raw_probs.len);
        var d_idx: usize = 0;
        while (d_idx < n_drafts) : (d_idx += 1) {
            const p_cal: f64 = @floatCast(self.calibratedProb(d_idx, raw_probs[d_idx], is_sampled));
            reach *= p_cal;
            expected += reach;
        }
        return @floatCast(expected);
    }
};

// ── Exact-Shape Measured Latency Table (`StepCosts`) ─────────────────────────

pub const StepCostEntry = struct {
    occupied: bool = false,
    active_lanes: u16 = 0,
    physical_w: u8 = 0,
    warmup_seen: u32 = 0,
    trusted_count: u32 = 0,
    rejected_spikes: u32 = 0,
    ewma_ms: f32 = 0.0,
    min_ms: f32 = 0.0,
    last_seen_seq: u64 = 0,

    pub fn isTrusted(self: *const StepCostEntry) bool {
        return self.occupied and self.trusted_count >= step_cost_min_trusted and self.ewma_ms > 0.0;
    }
};

pub const StepCosts = struct {
    entries: [step_cost_table_cap]StepCostEntry = @splat(.{}),
    seq: u64 = 0,

    pub fn init() StepCosts {
        return .{};
    }

    pub fn reset(self: *StepCosts) void {
        self.* = .{};
    }

    pub fn entryFor(self: *const StepCosts, active_lanes: u16, physical_w: u8) ?*const StepCostEntry {
        for (&self.entries) |*ent| {
            if (ent.occupied and ent.active_lanes == active_lanes and ent.physical_w == physical_w) {
                return ent;
            }
        }
        return null;
    }

    fn getOrCreateEntry(self: *StepCosts, active_lanes: u16, physical_w: u8) *StepCostEntry {
        var free_idx: ?usize = null;
        var evict_idx: usize = 0;
        var oldest_seq: u64 = std.math.maxInt(u64);

        for (&self.entries, 0..) |*ent, idx| {
            if (ent.occupied) {
                if (ent.active_lanes == active_lanes and ent.physical_w == physical_w) {
                    return ent;
                }
                if (ent.last_seen_seq < oldest_seq) {
                    oldest_seq = ent.last_seen_seq;
                    evict_idx = idx;
                }
            } else if (free_idx == null) {
                free_idx = idx;
            }
        }

        const dst_idx = free_idx orelse evict_idx;
        self.entries[dst_idx] = .{
            .occupied = true,
            .active_lanes = active_lanes,
            .physical_w = physical_w,
        };
        return &self.entries[dst_idx];
    }

    pub fn hasTrusted(self: *const StepCosts, active_lanes: u16, physical_w: u8) bool {
        const ent = self.entryFor(active_lanes, physical_w) orelse return false;
        return ent.isTrusted();
    }

    pub fn hasAnyTrustedForLanes(self: *const StepCosts, active_lanes: u16) bool {
        for (&self.entries) |*ent| {
            if (ent.isTrusted() and ent.active_lanes == active_lanes) return true;
        }
        return false;
    }

    pub fn observe(
        self: *StepCosts,
        active_lanes: u16,
        physical_w: u8,
        round_ms: f32,
        compiled_or_repacked: bool,
    ) bool {
        if (active_lanes == 0 or physical_w == 0 or !std.math.isFinite(round_ms) or round_ms <= 0.0) {
            return false;
        }

        const ent = self.getOrCreateEntry(active_lanes, physical_w);
        self.seq +|= 1;
        ent.last_seen_seq = self.seq;

        if (compiled_or_repacked) {
            ent.rejected_spikes +|= 1;
            return false;
        }

        if (ent.warmup_seen < step_cost_warmup_samples) {
            ent.warmup_seen += 1;
            return false;
        }

        if (ent.trusted_count >= step_cost_min_trusted and round_ms > step_cost_spike_ratio * ent.ewma_ms) {
            ent.rejected_spikes +|= 1;
            return false;
        }

        if (ent.trusted_count == 0) {
            ent.ewma_ms = round_ms;
            ent.min_ms = round_ms;
            ent.trusted_count = 1;
        } else if (ent.trusted_count < step_cost_min_trusted) {
            const next_n: u32 = ent.trusted_count + 1;
            const n_f: f32 = @floatFromInt(next_n);
            ent.ewma_ms += (round_ms - ent.ewma_ms) / n_f;
            ent.min_ms = @min(ent.min_ms, round_ms);
            ent.trusted_count = next_n;
        } else {
            ent.ewma_ms = (1.0 - step_cost_ewma_alpha) * ent.ewma_ms + step_cost_ewma_alpha * round_ms;
            ent.min_ms = @min(ent.min_ms, round_ms);
            ent.trusted_count +|= 1;
        }
        return true;
    }

    pub fn predictMs(
        self: *const StepCosts,
        active_lanes: u16,
        physical_w: u8,
        fallback_base_ms: f32,
        fallback_step_ms: f32,
    ) f32 {
        const safe_base: f32 = if (std.math.isFinite(fallback_base_ms) and fallback_base_ms > 0.0) fallback_base_ms else 1.0;
        const safe_step: f32 = if (std.math.isFinite(fallback_step_ms) and fallback_step_ms >= 0.0) fallback_step_ms else 0.0;
        const w_eff: u8 = @max(physical_w, 1);

        if (self.entryFor(active_lanes, w_eff)) |exact| {
            if (exact.isTrusted()) return exact.ewma_ms;
        }

        var has_lo1 = false;
        var lo1_w: u8 = 0;
        var lo1_ms: f32 = 0.0;
        var has_lo2 = false;
        var lo2_w: u8 = 0;
        var lo2_ms: f32 = 0.0;

        var has_hi1 = false;
        var hi1_w: u8 = 255;
        var hi1_ms: f32 = 0.0;
        var has_hi2 = false;
        var hi2_w: u8 = 255;
        var hi2_ms: f32 = 0.0;

        for (&self.entries) |*ent| {
            if (!ent.isTrusted() or ent.active_lanes != active_lanes) continue;
            if (ent.physical_w < w_eff) {
                if (!has_lo1 or ent.physical_w > lo1_w) {
                    if (has_lo1) {
                        has_lo2 = true;
                        lo2_w = lo1_w;
                        lo2_ms = lo1_ms;
                    }
                    has_lo1 = true;
                    lo1_w = ent.physical_w;
                    lo1_ms = ent.ewma_ms;
                } else if (!has_lo2 or ent.physical_w > lo2_w) {
                    has_lo2 = true;
                    lo2_w = ent.physical_w;
                    lo2_ms = ent.ewma_ms;
                }
            } else if (ent.physical_w > w_eff) {
                if (!has_hi1 or ent.physical_w < hi1_w) {
                    if (has_hi1) {
                        has_hi2 = true;
                        hi2_w = hi1_w;
                        hi2_ms = hi1_ms;
                    }
                    has_hi1 = true;
                    hi1_w = ent.physical_w;
                    hi1_ms = ent.ewma_ms;
                } else if (!has_hi2 or ent.physical_w < hi2_w) {
                    has_hi2 = true;
                    hi2_w = ent.physical_w;
                    hi2_ms = ent.ewma_ms;
                }
            }
        }

        if (has_lo1 and has_hi1) {
            const hi_mono = @max(hi1_ms, lo1_ms);
            const frac: f32 = @as(f32, @floatFromInt(w_eff - lo1_w)) / @as(f32, @floatFromInt(hi1_w - lo1_w));
            return lo1_ms + frac * (hi_mono - lo1_ms);
        }

        if (has_lo1) {
            const slope_ms: f32 = if (has_lo2 and lo1_w > lo2_w)
                @max(@as(f32, 0.0), (lo1_ms - lo2_ms) / @as(f32, @floatFromInt(lo1_w - lo2_w)))
            else
                safe_step;
            return lo1_ms + slope_ms * @as(f32, @floatFromInt(w_eff - lo1_w));
        }

        if (has_hi1) {
            const slope_ms: f32 = if (has_hi2 and hi2_w > hi1_w)
                @max(@as(f32, 0.0), (hi2_ms - hi1_ms) / @as(f32, @floatFromInt(hi2_w - hi1_w)))
            else
                safe_step;
            const dec = slope_ms * @as(f32, @floatFromInt(hi1_w - w_eff));
            return @max(hi1_ms - dec, 0.1 * hi1_ms);
        }

        return safe_base + safe_step * @as(f32, @floatFromInt(w_eff - 1));
    }
};

// ── Compute-Knee Protection ──────────────────────────────────────────────────

pub const ComputeKneeConfig = struct {
    /// Maximum total packed verification tokens `active_lanes * W` before hitting the
    /// hardware GEMM / NAX compute knee (e.g. `512` permits `B=64 x W=8`, `256` clamps `B=64` to `W=4`).
    /// `0` disables the token-product cap.
    max_batch_tokens_knee: u32 = 512,
    /// Hard cap on per-lane width when `active_lanes > 1` (e.g. `GROUP_W` in `4..8`).
    max_pooled_width: u8 = MAX_GROUP_WIDTH,
    /// Hard cap on verify width for solo `B = 1` requests.
    max_solo_width: u8 = MAX_SOLO_WIDTH,
    /// Maximum allowed relative latency jump `ms(W) / ms(W-1)` before declaring a compute knee.
    /// When exceeded, candidate `W` (and wider) is clamped unless its EV gain exceeds the jump.
    max_step_jump_ratio: f32 = 1.60,

    pub fn effectiveMaxWidth(self: ComputeKneeConfig, active_lanes: u16, requested_max_w: u8) u8 {
        const lanes: u32 = @max(@as(u32, active_lanes), 1);
        const mode_cap: u8 = if (lanes == 1) self.max_solo_width else self.max_pooled_width;
        var cap: u8 = @min(@max(requested_max_w, 1), @max(mode_cap, 1));
        if (self.max_batch_tokens_knee > 0) {
            const knee_w_u32 = @max(self.max_batch_tokens_knee / lanes, 1);
            const knee_w: u8 = @intCast(@min(knee_w_u32, 255));
            cap = @min(cap, knee_w);
        }
        return @max(cap, 1);
    }
};

// ── Adaptive EV Width Optimizer (`E[tokens]/verify_ms`) ──────────────────────

pub const AdaptiveWidthResult = struct {
    chosen_w: u8,
    best_w: u8,
    best_score: f32,
    current_score: f32,
    expected_tokens: f32,
    predicted_ms: f32,
    knee_clamped: bool,
    used_cold_fallback: bool,
    switched: bool,
};

pub const AdaptiveWidthPlan = struct {
    fallback_base_ms: f32 = 9.0,
    fallback_step_ms: f32 = 1.4,
    hysteresis: f32 = default_hysteresis_margin,
    knee: ComputeKneeConfig = .{},

    pub fn select(
        self: AdaptiveWidthPlan,
        lanes: u16,
        min_w: u8,
        max_w: u8,
        current_w: u8,
        raw_probs: []const f32,
        is_sampled: bool,
        budget: *const VerifyBudget,
        costs: *const StepCosts,
    ) AdaptiveWidthResult {
        const safe_lanes: u16 = @max(lanes, 1);
        const knee_cap = self.knee.effectiveMaxWidth(safe_lanes, max_w);
        const knee_clamped = knee_cap < max_w;
        const lo: u8 = @min(@max(min_w, 1), knee_cap);
        const hi: u8 = @max(knee_cap, lo);
        const cur_clamped: u8 = if (current_w >= lo and current_w <= hi) current_w else lo;

        const is_warm = budget.isFitted(is_sampled) or costs.hasAnyTrustedForLanes(safe_lanes);
        if (!is_warm) {
            const cur_ev = budget.expectedCommittedTokens(raw_probs, cur_clamped, is_sampled);
            const cur_ms = costs.predictMs(safe_lanes, cur_clamped, self.fallback_base_ms, self.fallback_step_ms);
            const cur_sc: f32 = if (cur_ms > 0.0 and std.math.isFinite(cur_ms)) cur_ev / cur_ms else 0.0;
            return .{
                .chosen_w = cur_clamped,
                .best_w = cur_clamped,
                .best_score = cur_sc,
                .current_score = cur_sc,
                .expected_tokens = cur_ev,
                .predicted_ms = cur_ms,
                .knee_clamped = knee_clamped,
                .used_cold_fallback = true,
                .switched = false,
            };
        }

        var best_w: u8 = lo;
        var best_score: f32 = -1.0;
        var best_ev: f32 = 1.0;
        var best_ms: f32 = self.fallback_base_ms;
        var current_score: f32 = 0.0;
        var cur_ev_saved: f32 = 1.0;
        var cur_ms_saved: f32 = self.fallback_base_ms;
        var prev_ms: f32 = 0.0;
        var hit_latency_knee = knee_clamped;

        var cand_w: u8 = lo;
        while (cand_w <= hi) : (cand_w += 1) {
            const ev_toks = budget.expectedCommittedTokens(raw_probs, cand_w, is_sampled);
            const pred_ms = costs.predictMs(safe_lanes, cand_w, self.fallback_base_ms, self.fallback_step_ms);
            const sc: f32 = if (pred_ms > 0.0 and std.math.isFinite(pred_ms)) ev_toks / pred_ms else 0.0;

            if (cand_w == cur_clamped) {
                current_score = sc;
                cur_ev_saved = ev_toks;
                cur_ms_saved = pred_ms;
            }

            // Compute-knee latency cliff protection: if adding 1 draft token triggers an abrupt
            // latency cliff (`> max_step_jump_ratio`) without beating the best rate, stop widening.
            if (cand_w > lo and prev_ms > 0.0 and self.knee.max_step_jump_ratio > 1.0) {
                if (pred_ms > prev_ms * self.knee.max_step_jump_ratio and sc <= best_score) {
                    hit_latency_knee = true;
                    break;
                }
            }
            prev_ms = pred_ms;

            if (sc > best_score) {
                best_score = sc;
                best_w = cand_w;
                best_ev = ev_toks;
                best_ms = pred_ms;
            }
            if (cand_w == 255) break;
        }

        var chosen_w: u8 = best_w;
        var chosen_ev: f32 = best_ev;
        var chosen_ms: f32 = best_ms;
        if (current_w >= lo and current_w <= hi and best_w != cur_clamped) {
            if (best_score <= current_score * (1.0 + self.hysteresis)) {
                chosen_w = cur_clamped;
                chosen_ev = cur_ev_saved;
                chosen_ms = cur_ms_saved;
            }
        }

        return .{
            .chosen_w = chosen_w,
            .best_w = best_w,
            .best_score = best_score,
            .current_score = current_score,
            .expected_tokens = chosen_ev,
            .predicted_ms = chosen_ms,
            .knee_clamped = hit_latency_knee,
            .used_cold_fallback = false,
            .switched = (chosen_w != cur_clamped),
        };
    }
};

// ── Group Planners (`GroupPlanner`, `SplashGroupPlanner`, `W45AdaptPlanner`) ─

pub const BatchBucket = enum(usize) {
    b2 = 0, // 2..3 lanes
    b4 = 1, // 4..7 lanes
    b8 = 2, // 8..15 lanes
    b16 = 3, // 16..24 lanes
    b32 = 4, // 25..48 lanes
    b64 = 5, // 49..96 lanes
    b128 = 6, // 97..256 lanes
};

pub fn bucketForLanes(n_lanes: usize) ?BatchBucket {
    if (n_lanes < 2 or n_lanes > 256) return null;
    if (n_lanes <= 3) return .b2;
    if (n_lanes <= 7) return .b4;
    if (n_lanes <= 15) return .b8;
    if (n_lanes <= 24) return .b16;
    if (n_lanes <= 48) return .b32;
    if (n_lanes <= 96) return .b64;
    return .b128;
}

pub fn priorWidth(bucket: BatchBucket, max_allowed_w: u8) u8 {
    const capped = std.math.clamp(max_allowed_w, min_width, MAX_GROUP_WIDTH);
    const raw_prior: u8 = switch (bucket) {
        .b2, .b4, .b8, .b16 => 4,
        .b32, .b64 => 4,
        .b128 => 2,
    };
    return @min(raw_prior, capped);
}

fn insertionSortAsc(buf: []f32) void {
    var i: usize = 1;
    while (i < buf.len) : (i += 1) {
        const key = buf[i];
        var j: usize = i;
        while (j > 0 and buf[j - 1] > key) : (j -= 1) {
            buf[j] = buf[j - 1];
        }
        buf[j] = key;
    }
}

fn medianOfSorted(sorted: []const f32) f32 {
    if (sorted.len == 0) return 0.0;
    const mid = sorted.len / 2;
    if (sorted.len % 2 == 1) return sorted[mid];
    return 0.5 * (sorted[mid - 1] + sorted[mid]);
}

pub const WidthStats = struct {
    sample_count: u32 = 0,
    last_sampled_round: u64 = 0,

    recent_ms: [ring_len]f32 = @splat(0.0),
    recent_len: u8 = 0,
    recent_head: u8 = 0,

    median_ms: f32 = 0.0,
    ewma_ms: f32 = 0.0,
    upper_ms: f32 = 0.0,
    ewma_accepted: f32 = 0.0,

    pub fn isTrusted(self: *const WidthStats) bool {
        return self.sample_count >= min_samples;
    }

    pub fn expectedRate(self: *const WidthStats) f32 {
        if (self.sample_count == 0 or self.ewma_ms <= 0.0) return 0.0;
        return self.ewma_accepted / self.ewma_ms;
    }

    pub fn conservativeRate(self: *const WidthStats) f32 {
        if (self.sample_count == 0 or self.upper_ms <= 0.0) return 0.0;
        return self.ewma_accepted / self.upper_ms;
    }

    fn recomputeWindowMetrics(self: *WidthStats) f32 {
        const len: usize = @intCast(self.recent_len);
        var sorted: [ring_len]f32 = undefined;
        @memcpy(sorted[0..len], self.recent_ms[0..len]);
        insertionSortAsc(sorted[0..len]);
        const med = medianOfSorted(sorted[0..len]);
        self.median_ms = med;

        var devs: [ring_len]f32 = undefined;
        for (0..len) |k| {
            devs[k] = @abs(sorted[k] - med);
        }
        insertionSortAsc(devs[0..len]);
        const mad = medianOfSorted(devs[0..len]);
        return mad_to_sigma * mad;
    }

    fn updateUpperBound(self: *WidthStats, sigma_ms: f32) void {
        const n_f: f32 = @floatFromInt(@max(self.sample_count, 1));
        const se_ms: f32 = sigma_ms / @sqrt(n_f);
        const base_ms: f32 = @max(self.ewma_ms, self.median_ms);
        if (self.sample_count < min_samples) {
            self.upper_ms = base_ms * (1.0 + low_n_cushion / @sqrt(n_f)) + 2.0 * se_ms;
        } else {
            self.upper_ms = base_ms + 2.0 * se_ms;
        }
    }

    pub fn observe(self: *WidthStats, round_ms: f32, accepted_per_lane: f32, round_idx: u64) void {
        self.recent_ms[self.recent_head] = round_ms;
        self.recent_head = @intCast((@as(usize, self.recent_head) + 1) % ring_len);
        if (self.recent_len < ring_len) self.recent_len += 1;

        self.sample_count +|= 1;
        self.last_sampled_round = round_idx;

        const sigma_ms = self.recomputeWindowMetrics();

        if (self.sample_count == 1) {
            self.ewma_ms = round_ms;
            self.ewma_accepted = accepted_per_lane;
        } else if (self.sample_count <= min_samples) {
            self.ewma_ms = self.median_ms;
            const n_f: f32 = @floatFromInt(self.sample_count);
            self.ewma_accepted += (accepted_per_lane - self.ewma_accepted) / n_f;
        } else {
            const clamped_ms = if (self.median_ms > 0.0)
                @min(round_ms, outlier_clamp_ratio * self.median_ms)
            else
                round_ms;
            self.ewma_ms = (1.0 - ewma_alpha) * self.ewma_ms + ewma_alpha * clamped_ms;
            self.ewma_accepted = (1.0 - ewma_alpha) * self.ewma_accepted + ewma_alpha * accepted_per_lane;
        }

        self.updateUpperBound(sigma_ms);
    }

    fn applyConfirmedReprobe(
        self: *WidthStats,
        samples_ms: [min_samples]f32,
        samples_acc: [min_samples]f32,
        round_idx: u64,
    ) void {
        self.recent_ms = @splat(0.0);
        for (0..min_samples) |k| {
            self.recent_ms[k] = samples_ms[k];
        }
        self.recent_len = @intCast(min_samples);
        self.recent_head = @intCast(min_samples % ring_len);
        self.sample_count +|= min_samples;
        self.last_sampled_round = round_idx;

        var sorted_acc: [min_samples]f32 = samples_acc;
        insertionSortAsc(&sorted_acc);
        const med_acc = medianOfSorted(&sorted_acc);

        const sigma_ms = self.recomputeWindowMetrics();
        self.ewma_ms = self.median_ms;
        self.ewma_accepted = med_acc;
        self.updateUpperBound(sigma_ms);
    }
};

pub const ReprobeState = struct {
    active: bool = false,
    target_w: u8 = 0,
    samples: u8 = 0,
    incumbent_rate: f32 = 0.0,
    last_rejected_w: u8 = 0,
    ms_buf: [min_samples]f32 = @splat(0.0),
    acc_buf: [min_samples]f32 = @splat(0.0),
};

pub const SplashLaneState = struct {
    occupied: bool = false,
    active_lanes: u16 = 0,
    last_seen_seq: u64 = 0,
    widths: [MAX_GROUP_WIDTH]WidthStats = @splat(.{}),
    total_rounds: u64 = 0,
    rounds_since_reprobe: u32 = 0,
    last_chosen_w: u8 = 0,
    reprobe: ReprobeState = .{},
};

/// Exact-`(active_lanes, realized_w)` conservative group planner supporting `W in 1..8`
/// (`B=2..64` pooled `GROUP_W` with `StepCosts` spike protection and 5% hysteresis).
pub const SplashGroupPlanner = struct {
    lanes: [max_lane_entries]SplashLaneState = @splat(.{}),
    step_costs: StepCosts = StepCosts.init(),
    knee: ComputeKneeConfig = .{},
    hysteresis: f32 = default_hysteresis_margin,
    seq: u64 = 0,

    pub fn init() SplashGroupPlanner {
        return .{};
    }

    pub fn reset(self: *SplashGroupPlanner) void {
        const knee = self.knee;
        const hyst = self.hysteresis;
        self.* = .{ .knee = knee, .hysteresis = hyst };
    }

    pub fn laneStateConst(self: *const SplashGroupPlanner, active_lanes: u16) ?*const SplashLaneState {
        for (&self.lanes) |*ls| {
            if (ls.occupied and ls.active_lanes == active_lanes) return ls;
        }
        return null;
    }

    fn getOrCreateLaneState(self: *SplashGroupPlanner, active_lanes: u16) *SplashLaneState {
        var free_idx: ?usize = null;
        var evict_idx: usize = 0;
        var oldest_seq: u64 = std.math.maxInt(u64);

        for (&self.lanes, 0..) |*ls, idx| {
            if (ls.occupied) {
                if (ls.active_lanes == active_lanes) {
                    self.seq +|= 1;
                    ls.last_seen_seq = self.seq;
                    return ls;
                }
                if (ls.last_seen_seq < oldest_seq) {
                    oldest_seq = ls.last_seen_seq;
                    evict_idx = idx;
                }
            } else if (free_idx == null) {
                free_idx = idx;
            }
        }

        const dst_idx = free_idx orelse evict_idx;
        self.seq +|= 1;
        self.lanes[dst_idx] = .{
            .occupied = true,
            .active_lanes = active_lanes,
            .last_seen_seq = self.seq,
        };
        return &self.lanes[dst_idx];
    }

    fn isWidthTrusted(self: *const SplashGroupPlanner, ls: *const SplashLaneState, w: u8) bool {
        if (w < min_width or w > MAX_GROUP_WIDTH) return false;
        const idx = @as(usize, w - min_width);
        return ls.widths[idx].isTrusted() and self.step_costs.hasTrusted(ls.active_lanes, w);
    }

    fn conservativeRateFromState(self: *const SplashGroupPlanner, ls: *const SplashLaneState, idx: usize, w: u8) f32 {
        const ws = &ls.widths[idx];
        if (ws.sample_count == 0) return 0.0;
        const sc_ms = if (self.step_costs.entryFor(ls.active_lanes, w)) |ent|
            (if (ent.isTrusted()) ent.ewma_ms else 0.0)
        else
            0.0;
        const denom = @max(ws.upper_ms, sc_ms);
        if (denom <= 0.0 or !std.math.isFinite(denom)) return 0.0;
        return ws.ewma_accepted / denom;
    }

    pub fn recordRound(
        self: *SplashGroupPlanner,
        active_lanes: u16,
        realized_w: u8,
        round_ms: f32,
        accepted_toks_sum: u32,
        compiled_or_repacked: bool,
    ) void {
        if (active_lanes == 0 or realized_w < min_width or realized_w > MAX_GROUP_WIDTH) return;
        if (!std.math.isFinite(round_ms) or round_ms <= 0.0) return;

        // First feed StepCosts (handles 2-sample PSO warmup & >2.5x spike filter).
        const cost_ok = self.step_costs.observe(active_lanes, realized_w, round_ms, compiled_or_repacked);
        if (!cost_ok) return;

        const raw_acc: f32 = @as(f32, @floatFromInt(accepted_toks_sum)) / @as(f32, @floatFromInt(active_lanes));
        if (!std.math.isFinite(raw_acc) or raw_acc < 0.0) return;
        const acc_per_lane = @min(raw_acc, @as(f32, @floatFromInt(realized_w)));

        const idx: usize = @as(usize, realized_w - min_width);
        const ls = self.getOrCreateLaneState(active_lanes);
        ls.total_rounds +|= 1;

        if (ls.reprobe.active and ls.reprobe.target_w == realized_w) {
            const rp = &ls.reprobe;
            if (rp.samples == 0) {
                const instant_rate = acc_per_lane / round_ms;
                if (instant_rate <= rp.incumbent_rate * (1.0 + self.hysteresis)) {
                    ls.widths[idx].observe(round_ms, acc_per_lane, ls.total_rounds);
                    rp.active = false;
                    rp.target_w = 0;
                    rp.samples = 0;
                    rp.last_rejected_w = realized_w;
                    ls.rounds_since_reprobe = 0;
                    return;
                }
            }

            const slot: usize = @intCast(rp.samples);
            rp.ms_buf[slot] = round_ms;
            rp.acc_buf[slot] = acc_per_lane;
            rp.samples += 1;

            if (rp.samples >= min_samples) {
                ls.widths[idx].applyConfirmedReprobe(rp.ms_buf, rp.acc_buf, ls.total_rounds);
                const confirmed_rate = self.conservativeRateFromState(ls, idx, realized_w);
                rp.last_rejected_w = if (confirmed_rate <= rp.incumbent_rate * (1.0 + self.hysteresis)) realized_w else 0;
                rp.active = false;
                rp.target_w = 0;
                rp.samples = 0;
                ls.rounds_since_reprobe = 0;
            }
            return;
        }

        ls.widths[idx].observe(round_ms, acc_per_lane, ls.total_rounds);
        if (ls.last_chosen_w != 0 and !ls.reprobe.active) {
            ls.rounds_since_reprobe +|= 1;
        }
    }

    pub fn chooseWidthInRange(
        self: *SplashGroupPlanner,
        active_lanes: u16,
        current_w: u8,
        min_allowed_w: u8,
        max_allowed_w: u8,
    ) u8 {
        const knee_cap = self.knee.effectiveMaxWidth(active_lanes, @min(max_allowed_w, MAX_GROUP_WIDTH));
        const hi = std.math.clamp(knee_cap, min_width, MAX_GROUP_WIDTH);
        const lo = @min(std.math.clamp(min_allowed_w, min_width, MAX_GROUP_WIDTH), hi);
        if (active_lanes == 0) return hi;

        const ls = self.getOrCreateLaneState(active_lanes);

        // 1. Warmup: probe sensible prior, then all eligible widths up to `hi`.
        const raw_prior: u8 = if (active_lanes <= 64) 4 else 2;
        const prior = std.math.clamp(raw_prior, lo, hi);
        if (!self.isWidthTrusted(ls, prior)) return prior;

        var cand_w: u8 = lo;
        while (cand_w <= hi) : (cand_w += 1) {
            if (!self.isWidthTrusted(ls, cand_w)) return cand_w;
        }

        // 2. Continue in-progress confirmation re-probe.
        if (ls.reprobe.active) {
            if (ls.reprobe.target_w >= lo and ls.reprobe.target_w <= hi) {
                return ls.reprobe.target_w;
            }
            ls.reprobe.active = false;
            ls.reprobe.target_w = 0;
            ls.reprobe.samples = 0;
        }

        var incumbent_w: u8 = 0;
        if (current_w >= lo and current_w <= hi) {
            if (current_w == ls.reprobe.last_rejected_w and ls.last_chosen_w >= lo and ls.last_chosen_w <= hi) {
                incumbent_w = ls.last_chosen_w;
            } else {
                incumbent_w = current_w;
            }
        } else if (ls.last_chosen_w >= lo and ls.last_chosen_w <= hi) {
            incumbent_w = ls.last_chosen_w;
        }
        ls.reprobe.last_rejected_w = 0;

        // 3. Steady-state argmax on conservative lower-confidence-bound rate + 5% hysteresis.
        var best_w: u8 = lo;
        var best_rate: f32 = -1.0;
        cand_w = lo;
        while (cand_w <= hi) : (cand_w += 1) {
            const idx = @as(usize, cand_w - min_width);
            const rate = self.conservativeRateFromState(ls, idx, cand_w);
            if (rate > best_rate) {
                best_rate = rate;
                best_w = cand_w;
            }
        }

        var chosen_w: u8 = best_w;
        if (incumbent_w != 0 and incumbent_w != best_w) {
            const inc_idx = @as(usize, incumbent_w - min_width);
            const inc_rate = self.conservativeRateFromState(ls, inc_idx, incumbent_w);
            if (best_rate <= inc_rate * (1.0 + self.hysteresis)) {
                chosen_w = incumbent_w;
            }
        }
        ls.last_chosen_w = chosen_w;

        // 4. Periodic re-probe every 64 steady-state rounds.
        if (hi > lo and ls.rounds_since_reprobe >= reprobe_interval) {
            var stale_w: u8 = 0;
            var oldest_round: u64 = std.math.maxInt(u64);
            cand_w = lo;
            while (cand_w <= hi) : (cand_w += 1) {
                if (cand_w == chosen_w) continue;
                const lr = ls.widths[@as(usize, cand_w - min_width)].last_sampled_round;
                if (stale_w == 0 or lr < oldest_round or (lr == oldest_round and cand_w == prior)) {
                    oldest_round = lr;
                    stale_w = cand_w;
                }
            }
            if (stale_w != 0) {
                const chosen_idx = @as(usize, chosen_w - min_width);
                ls.reprobe = .{
                    .active = true,
                    .target_w = stale_w,
                    .samples = 0,
                    .incumbent_rate = self.conservativeRateFromState(ls, chosen_idx, chosen_w),
                    .last_rejected_w = 0,
                    .ms_buf = @splat(0.0),
                    .acc_buf = @splat(0.0),
                };
                return stale_w;
            }
        }

        return chosen_w;
    }
};

// ── Splash-Tree Fan-Out Budget Allocator ─────────────────────────────────────

pub const SplashTreeBudgetConfig = struct {
    /// Total node budget including root (`1..MAX_TREE_NODES`).
    node_budget: u16 = 16,
    /// Maximum depth from root (`1..MAX_TRACKED_DEPTH`).
    max_depth: u16 = 6,
    /// Maximum fan-out children under any single node (`1..16`).
    max_branch_per_node: u16 = 4,
    /// Geometric decay factor for sibling rank `r >= 1` (`p(rank r) = p_top1 * rank_decay^r`).
    /// Models top-k probability decay when only per-depth top-1 acceptance probabilities are given.
    rank_decay: f32 = 0.42,
    /// Minimum marginal expected-token gain required to add a non-root node (`0.0` fills full budget).
    min_marginal_ev: f32 = 0.01,
};

pub const SplashTreeTopology = struct {
    node_count: u16 = 0,
    max_depth_used: u16 = 0,
    /// Expected committed tokens `1 + sum_{i=1}^{node_count-1} reach_prob[i]`.
    expected_tokens: f32 = 1.0,
    /// Number of nodes allocated at each depth `0..MAX_TRACKED_DEPTH-1` (depth 0 = 1 root).
    nodes_per_depth: [MAX_TRACKED_DEPTH]u16 = @splat(0),
    /// Signed parent index for each allocated node (`-1` for root node 0).
    parents: [MAX_TREE_NODES]i32 = @splat(-1),
    /// Depth of each allocated node (`0` for root).
    depths: [MAX_TREE_NODES]u16 = @splat(0),
    /// Candidate rank (`0 = top-1`, `1 = top-2`, ...) among parent's children.
    rank_in_parent: [MAX_TREE_NODES]u16 = @splat(0),
    /// Marginal reach probability `P(reach node)` = contribution to `E[committed_tokens]`.
    reach_prob: [MAX_TREE_NODES]f32 = @splat(0.0),
};

/// Allocate an optimal Splash-Tree fan-out topology using exact best-first marginal-EV growth.
///
/// Every added node maximizes marginal expected tokens `Delta E[tokens] = P(reach parent) * P(accept child | depth, rank)`.
/// Tie-breaking is 100% deterministic: higher reach_prob -> shallower depth -> lower parent -> lower rank.
pub fn allocateSplashTreeBudget(
    cfg: SplashTreeBudgetConfig,
    depth_top1_probs: []const f32,
) PlannerError!SplashTreeTopology {
    if (cfg.node_budget == 0 or cfg.node_budget > MAX_TREE_NODES) return PlannerError.InvalidBudget;
    if (cfg.max_depth == 0 or cfg.max_branch_per_node == 0) return PlannerError.InvalidConfig;
    const decay: f64 = if (std.math.isFinite(cfg.rank_decay))
        std.math.clamp(@as(f64, @floatCast(cfg.rank_decay)), 0.0, 0.99)
    else
        0.42;
    const min_ev: f64 = if (std.math.isFinite(cfg.min_marginal_ev) and cfg.min_marginal_ev >= 0.0)
        @floatCast(cfg.min_marginal_ev)
    else
        0.0;

    const FrontierItem = struct {
        reach: f64,
        parent: u16,
        depth: u16,
        rank: u16,
    };

    var out: SplashTreeTopology = .{};
    out.node_count = 1;
    out.max_depth_used = 0;
    out.nodes_per_depth[0] = 1;
    out.parents[0] = -1;
    out.depths[0] = 0;
    out.rank_in_parent[0] = 0;
    out.reach_prob[0] = 1.0;

    if (cfg.node_budget == 1) {
        out.expected_tokens = 1.0;
        return out;
    }

    var frontier: [MAX_TREE_NODES * 2]FrontierItem = undefined;
    var frontier_len: usize = 0;

    const pushChild = struct {
        fn run(
            f_buf: *[MAX_TREE_NODES * 2]FrontierItem,
            f_len: *usize,
            parent_idx: u16,
            parent_reach: f64,
            child_depth: u16,
            rank: u16,
            probs: []const f32,
            rank_decay: f64,
        ) void {
            if (f_len.* >= f_buf.len) return;
            const d_idx: usize = @as(usize, child_depth - 1);
            const base_p: f64 = if (probs.len == 0)
                0.65
            else if (d_idx < probs.len)
                std.math.clamp(@as(f64, @floatCast(if (std.math.isFinite(probs[d_idx])) probs[d_idx] else 0.0)), 0.0, 1.0)
            else
                std.math.clamp(@as(f64, @floatCast(if (std.math.isFinite(probs[probs.len - 1])) probs[probs.len - 1] else 0.0)), 0.0, 1.0);

            // Normalized remaining probability share for rank `r` so sibling probabilities sum <= 1.0.
            var rank_p: f64 = base_p;
            if (rank > 0) {
                var rem = @max(1.0 - base_p, 0.0);
                var r: u16 = 1;
                while (r < rank) : (r += 1) {
                    const take = rem * rank_decay;
                    rem -= take;
                }
                rank_p = rem * rank_decay;
            }
            const child_reach = parent_reach * rank_p;
            f_buf[f_len.*] = .{
                .reach = child_reach,
                .parent = parent_idx,
                .depth = child_depth,
                .rank = rank,
            };
            f_len.* += 1;
        }
    }.run;

    // Seed frontier with root's rank-0 child.
    pushChild(&frontier, &frontier_len, 0, 1.0, 1, 0, depth_top1_probs, decay);

    var ev_sum: f64 = 1.0;
    while (out.node_count < cfg.node_budget and frontier_len > 0) {
        // Pick best frontier item deterministically.
        var best_i: usize = 0;
        for (1..frontier_len) |i| {
            const a = frontier[i];
            const b = frontier[best_i];
            const better = (a.reach > b.reach) or
                (a.reach == b.reach and a.depth < b.depth) or
                (a.reach == b.reach and a.depth == b.depth and a.parent < b.parent) or
                (a.reach == b.reach and a.depth == b.depth and a.parent == b.parent and a.rank < b.rank);
            if (better) best_i = i;
        }

        const chosen = frontier[best_i];
        frontier_len -= 1;
        frontier[best_i] = frontier[frontier_len];

        if (chosen.reach < min_ev) break;

        const new_idx: u16 = out.node_count;
        out.parents[new_idx] = @intCast(chosen.parent);
        out.depths[new_idx] = chosen.depth;
        out.rank_in_parent[new_idx] = chosen.rank;
        out.reach_prob[new_idx] = @floatCast(chosen.reach);
        out.node_count += 1;
        if (chosen.depth > out.max_depth_used) out.max_depth_used = chosen.depth;
        if (chosen.depth < MAX_TRACKED_DEPTH) {
            out.nodes_per_depth[chosen.depth] += 1;
        }
        ev_sum += chosen.reach;

        // 1. Expand next sibling rank under the same parent if within `max_branch_per_node`.
        if (chosen.rank + 1 < cfg.max_branch_per_node) {
            const p_reach: f64 = @floatCast(out.reach_prob[chosen.parent]);
            pushChild(&frontier, &frontier_len, chosen.parent, p_reach, chosen.depth, chosen.rank + 1, depth_top1_probs, decay);
        }
        // 2. Expand rank-0 child under the newly added node if within `max_depth`.
        if (chosen.depth < cfg.max_depth) {
            pushChild(&frontier, &frontier_len, new_idx, chosen.reach, chosen.depth + 1, 0, depth_top1_probs, decay);
        }
    }

    out.expected_tokens = @floatCast(ev_sum);
    return out;
}

// ── Unified `SpecPlanner` Facade (Zig + C ABI) ───────────────────────────────

pub const SpecPlannerConfig = struct {
    ema_alpha: f32 = 0.20,
    fallback_base_ms: f32 = 9.0,
    fallback_step_ms: f32 = 1.4,
    hysteresis: f32 = default_hysteresis_margin,
    knee: ComputeKneeConfig = .{},
};

pub const SpecPlanner = struct {
    tracker: AcceptanceTracker,
    budget: VerifyBudget,
    costs: StepCosts,
    group_planner: SplashGroupPlanner,
    width_plan: AdaptiveWidthPlan,

    pub fn init(cfg: SpecPlannerConfig) SpecPlanner {
        var gp = SplashGroupPlanner.init();
        gp.knee = cfg.knee;
        gp.hysteresis = cfg.hysteresis;
        return .{
            .tracker = AcceptanceTracker.init(cfg.ema_alpha),
            .budget = VerifyBudget.init(),
            .costs = StepCosts.init(),
            .group_planner = gp,
            .width_plan = .{
                .fallback_base_ms = cfg.fallback_base_ms,
                .fallback_step_ms = cfg.fallback_step_ms,
                .hysteresis = cfg.hysteresis,
                .knee = cfg.knee,
            },
        };
    }

    pub fn reset(self: *SpecPlanner) void {
        self.tracker.reset();
        self.budget.resetAll();
        self.costs.reset();
        self.group_planner.reset();
    }

    pub fn recordRound(
        self: *SpecPlanner,
        active_lanes: u16,
        width: u8,
        round_ms: f32,
        accepted_tokens_sum: u32,
        compiled_or_repacked: bool,
    ) void {
        _ = self.costs.observe(active_lanes, width, round_ms, compiled_or_repacked);
        if (active_lanes > 1) {
            self.group_planner.recordRound(active_lanes, width, round_ms, accepted_tokens_sum, compiled_or_repacked);
        }
        if (!compiled_or_repacked and active_lanes > 0 and width > 1) {
            const mean_emitted: f32 = @as(f32, @floatFromInt(accepted_tokens_sum)) / @as(f32, @floatFromInt(active_lanes));
            if (std.math.isFinite(mean_emitted)) {
                const clamped_drafts = std.math.clamp(mean_emitted - 1.0, 0.0, @as(f32, @floatFromInt(width - 1)));
                const mean_drafts_acc: usize = @intFromFloat(@round(clamped_drafts));
                self.tracker.observeRound(0, @as(usize, width - 1), mean_drafts_acc);
            }
        }
    }

    pub fn recordDraftOutcome(
        self: *SpecPlanner,
        slot_idx: usize,
        raw_probs: []const f32,
        accepted_drafts: usize,
        is_sampled: bool,
    ) usize {
        self.tracker.observeRound(slot_idx, raw_probs.len, accepted_drafts);
        return self.budget.recordOutcome(raw_probs, accepted_drafts, is_sampled);
    }

    /// Choose optimal width for `active_lanes` (`B=1` or pooled `B=2..64`).
    pub fn chooseWidth(
        self: *SpecPlanner,
        active_lanes: u16,
        current_w: u8,
        min_w: u8,
        max_w: u8,
        is_sampled: bool,
    ) AdaptiveWidthResult {
        const lanes = @max(active_lanes, 1);
        var depth_probs: [MAX_TRACKED_DEPTH]f32 = undefined;
        for (0..MAX_TRACKED_DEPTH) |d| {
            depth_probs[d] = self.tracker.depthAcceptRate(d);
        }

        if (lanes > 1) {
            const chosen_gp = self.group_planner.chooseWidthInRange(lanes, current_w, min_w, max_w);
            const knee_cap = self.width_plan.knee.effectiveMaxWidth(lanes, max_w);
            const pred_ms = self.costs.predictMs(lanes, chosen_gp, self.width_plan.fallback_base_ms, self.width_plan.fallback_step_ms);
            const ev = self.budget.expectedCommittedTokens(&depth_probs, chosen_gp, is_sampled);
            const score = if (pred_ms > 0.0) ev / pred_ms else 0.0;
            const cur_ms = self.costs.predictMs(lanes, @max(current_w, 1), self.width_plan.fallback_base_ms, self.width_plan.fallback_step_ms);
            const cur_ev = self.budget.expectedCommittedTokens(&depth_probs, @max(current_w, 1), is_sampled);
            const cur_score = if (cur_ms > 0.0) cur_ev / cur_ms else 0.0;
            return .{
                .chosen_w = chosen_gp,
                .best_w = chosen_gp,
                .best_score = score,
                .current_score = cur_score,
                .expected_tokens = ev,
                .predicted_ms = pred_ms,
                .knee_clamped = knee_cap < max_w,
                .used_cold_fallback = !self.costs.hasAnyTrustedForLanes(lanes),
                .switched = (chosen_gp != current_w),
            };
        }

        return self.width_plan.select(
            lanes,
            min_w,
            max_w,
            current_w,
            &depth_probs,
            is_sampled,
            &self.budget,
            &self.costs,
        );
    }

    pub fn allocateSplashTree(
        self: *const SpecPlanner,
        cfg: SplashTreeBudgetConfig,
        override_depth_probs: ?[]const f32,
        is_sampled: bool,
    ) PlannerError!SplashTreeTopology {
        var probs_buf: [MAX_TRACKED_DEPTH]f32 = undefined;
        if (override_depth_probs) |ov| {
            const n = @min(ov.len, MAX_TRACKED_DEPTH);
            for (0..n) |d| {
                probs_buf[d] = self.budget.calibratedProb(d, ov[d], is_sampled);
            }
            return allocateSplashTreeBudget(cfg, probs_buf[0..n]);
        }
        for (0..MAX_TRACKED_DEPTH) |d| {
            probs_buf[d] = self.budget.calibratedProb(d, self.tracker.depthAcceptRate(d), is_sampled);
        }
        return allocateSplashTreeBudget(cfg, &probs_buf);
    }
};
