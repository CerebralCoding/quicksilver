//! Model quality & logit divergence evaluators (`quick-quant`).
//!
//! Computes exact, numerically stable `f64` reference-vs-quantized logit divergence
//! (`KL(P_ref || Q_quant)`, symmetric `JSD(P_ref, Q_quant)`, `p95_kld`, `max_kld`,
//! top-1 / top-5 agreement, and max logit error) for both `f32` and `bf16` logits,
//! plus exact cross-entropy negative log-likelihood and perplexity (`evalPerplexity`).

const std = @import("std");
const qs = @import("quicksilver");

const Allocator = std.mem.Allocator;

pub const LogitEvalSummary = struct {
    num_tokens: usize,
    mean_kld: f64,
    max_kld: f64,
    p95_kld: f64,
    mean_jsd: f64,
    top1_agree: f64,
    top5_agree: f64,
    max_logit_abs_err: f64,
};

pub const PplResult = struct {
    num_tokens: usize,
    mean_nll: f64,
    perplexity: f64,
};

inline fn loadLogitF64(comptime T: type, val: T) f64 {
    return switch (T) {
        f32 => @as(f64, @floatCast(val)),
        u16 => @as(f64, @floatCast(qs.bf16ToF32(val))),
        else => @compileError("unsupported logit element type"),
    };
}

fn evalLogitKldImpl(
    comptime T: type,
    allocator: Allocator,
    ref_logits: []const T,
    quant_logits: []const T,
    vocab_size: usize,
) !LogitEvalSummary {
    if (vocab_size == 0) return error.InvalidShape;
    if (ref_logits.len != quant_logits.len) return error.InvalidShape;
    if (ref_logits.len == 0 or (ref_logits.len % vocab_size) != 0) return error.InvalidShape;

    const num_tokens = ref_logits.len / vocab_size;
    const per_token_kld = try allocator.alloc(f64, num_tokens);
    defer allocator.free(per_token_kld);

    var kld_sum: f64 = 0.0;
    var jsd_sum: f64 = 0.0;
    var max_kld: f64 = 0.0;
    var max_logit_abs_err: f64 = 0.0;
    var top1_matches: usize = 0;
    var top5_matches: usize = 0;

    for (0..num_tokens) |t| {
        const base = t * vocab_size;
        const ref_row = ref_logits[base .. base + vocab_size];
        const quant_row = quant_logits[base .. base + vocab_size];

        // Pass 1: locate max logits (stable log-softmax shift), argmax indices, and max abs error.
        var max_r: f64 = -std.math.inf(f64);
        var max_q: f64 = -std.math.inf(f64);
        var ref_top1_idx: usize = 0;
        var quant_top1_idx: usize = 0;

        for (0..vocab_size) |v| {
            const rv = loadLogitF64(T, ref_row[v]);
            const qv = loadLogitF64(T, quant_row[v]);
            if (!std.math.isFinite(rv) or !std.math.isFinite(qv)) return error.NonFiniteLogit;

            if (rv > max_r) {
                max_r = rv;
                ref_top1_idx = v;
            }
            if (qv > max_q) {
                max_q = qv;
                quant_top1_idx = v;
            }
            const abs_err = @abs(rv - qv);
            if (abs_err > max_logit_abs_err) max_logit_abs_err = abs_err;
        }

        if (ref_top1_idx == quant_top1_idx) {
            top1_matches += 1;
        }

        // Pass 2: accumulate shifted exp sums and exact rank of ref_top1_idx in quant_row.
        const q_at_ref_top1 = loadLogitF64(T, quant_row[ref_top1_idx]);
        var better_than_ref_top1: usize = 0;
        var sum_exp_r: f64 = 0.0;
        var sum_exp_q: f64 = 0.0;

        for (0..vocab_size) |v| {
            const rv = loadLogitF64(T, ref_row[v]);
            const qv = loadLogitF64(T, quant_row[v]);
            sum_exp_r += @exp(rv - max_r);
            sum_exp_q += @exp(qv - max_q);
            if (v != ref_top1_idx and (qv > q_at_ref_top1 or (qv == q_at_ref_top1 and v < ref_top1_idx))) {
                better_than_ref_top1 += 1;
            }
        }

        if (better_than_ref_top1 < 5) {
            top5_matches += 1;
        }

        const log_sum_exp_r = @log(sum_exp_r);
        const log_sum_exp_q = @log(sum_exp_q);

        // Pass 3: exact KL(P || Q) and symmetric JSD(P, Q) = 0.5 * (KL(P || M) + KL(Q || M)).
        var token_kld: f64 = 0.0;
        var kl_p_m: f64 = 0.0;
        var kl_q_m: f64 = 0.0;

        for (0..vocab_size) |v| {
            const rv = loadLogitF64(T, ref_row[v]);
            const qv = loadLogitF64(T, quant_row[v]);
            const log_p = (rv - max_r) - log_sum_exp_r;
            const log_q = (qv - max_q) - log_sum_exp_q;
            const p = @exp(log_p);
            const q = @exp(log_q);

            if (p > 0.0) {
                token_kld += p * (log_p - log_q);
            }
            if (p > 0.0 or q > 0.0) {
                // Exact log(0.5 * (P + Q)) in log-space avoids underflow of M.
                const hi = @max(log_p, log_q);
                const lo = @min(log_p, log_q);
                const log_m = hi + std.math.log1p(@exp(lo - hi)) - std.math.ln2;
                if (p > 0.0) kl_p_m += p * (log_p - log_m);
                if (q > 0.0) kl_q_m += q * (log_q - log_m);
            }
        }

        if (token_kld < 0.0) token_kld = 0.0;
        var token_jsd = 0.5 * (kl_p_m + kl_q_m);
        if (token_jsd < 0.0) token_jsd = 0.0;

        per_token_kld[t] = token_kld;
        kld_sum += token_kld;
        jsd_sum += token_jsd;
        if (token_kld > max_kld) max_kld = token_kld;
    }

    std.sort.pdq(f64, per_token_kld, {}, std.sort.asc(f64));
    const p95_pos = 0.95 * @as(f64, @floatFromInt(num_tokens - 1));
    const p95_lo: usize = @intFromFloat(@floor(p95_pos));
    const p95_hi: usize = @min(p95_lo + 1, num_tokens - 1);
    const p95_frac = p95_pos - @as(f64, @floatFromInt(p95_lo));
    const p95_kld = per_token_kld[p95_lo] * (1.0 - p95_frac) + per_token_kld[p95_hi] * p95_frac;

    const n_f64: f64 = @floatFromInt(num_tokens);
    return .{
        .num_tokens = num_tokens,
        .mean_kld = kld_sum / n_f64,
        .max_kld = max_kld,
        .p95_kld = p95_kld,
        .mean_jsd = jsd_sum / n_f64,
        .top1_agree = @as(f64, @floatFromInt(top1_matches)) / n_f64,
        .top5_agree = @as(f64, @floatFromInt(top5_matches)) / n_f64,
        .max_logit_abs_err = max_logit_abs_err,
    };
}

/// Evaluates `f32` reference vs quantized logits (`[num_tokens, vocab_size]` row-major).
pub fn evalLogitKld(
    allocator: Allocator,
    ref_logits: []const f32,
    quant_logits: []const f32,
    vocab_size: usize,
) !LogitEvalSummary {
    return evalLogitKldImpl(f32, allocator, ref_logits, quant_logits, vocab_size);
}

/// Evaluates `bf16` (`u16`) reference vs quantized logits (`[num_tokens, vocab_size]` row-major).
pub fn evalLogitKldBf16(
    allocator: Allocator,
    ref_bf16: []const u16,
    quant_bf16: []const u16,
    vocab_size: usize,
) !LogitEvalSummary {
    return evalLogitKldImpl(u16, allocator, ref_bf16, quant_bf16, vocab_size);
}

fn evalPerplexityImpl(
    comptime T: type,
    logits: []const T,
    target_ids: []const u32,
    vocab_size: usize,
) !PplResult {
    if (vocab_size == 0 or target_ids.len == 0) return error.InvalidShape;
    const expected_len = std.math.mul(usize, target_ids.len, vocab_size) catch return error.InvalidShape;
    if (logits.len != expected_len) return error.InvalidShape;

    var nll_sum: f64 = 0.0;
    for (target_ids, 0..) |target_id, t| {
        const target_idx: usize = @intCast(target_id);
        if (target_idx >= vocab_size) return error.TargetOutOfBounds;

        const base = t * vocab_size;
        const row = logits[base .. base + vocab_size];

        var max_v: f64 = -std.math.inf(f64);
        for (0..vocab_size) |v| {
            const val = loadLogitF64(T, row[v]);
            if (!std.math.isFinite(val)) return error.NonFiniteLogit;
            if (val > max_v) max_v = val;
        }

        var sum_exp: f64 = 0.0;
        for (0..vocab_size) |v| {
            const val = loadLogitF64(T, row[v]);
            sum_exp += @exp(val - max_v);
        }

        const target_logit = loadLogitF64(T, row[target_idx]);
        const log_prob = (target_logit - max_v) - @log(sum_exp);
        var token_nll = -log_prob;
        if (token_nll < 0.0) token_nll = 0.0;
        nll_sum += token_nll;
    }

    const mean_nll = nll_sum / @as(f64, @floatFromInt(target_ids.len));
    return .{
        .num_tokens = target_ids.len,
        .mean_nll = mean_nll,
        .perplexity = @exp(mean_nll),
    };
}

/// Computes exact cross-entropy NLL and perplexity (`exp(mean_nll)`) over `f32` logits.
pub fn evalPerplexity(
    logits: []const f32,
    target_ids: []const u32,
    vocab_size: usize,
) !PplResult {
    return evalPerplexityImpl(f32, logits, target_ids, vocab_size);
}

/// Computes exact cross-entropy NLL and perplexity (`exp(mean_nll)`) over `bf16` (`u16`) logits.
pub fn evalPerplexityBf16(
    logits_bf16: []const u16,
    target_ids: []const u32,
    vocab_size: usize,
) !PplResult {
    return evalPerplexityImpl(u16, logits_bf16, target_ids, vocab_size);
}
