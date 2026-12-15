//! Sensitivity-driven per-layer mixed-precision bit allocation (`quick-quant`).
//!
//! Given measured per-layer error/KLD delta at each candidate bit-width (`4.0`, `4.5`, `6.0`, `8.0`,
//! `16.0` bpw) and a target total byte budget, applies any strictly better 0-extra-byte format swaps
//! first (e.g., `mlx_q4_g64` -> `hint4l_g16_h256` at 4.5 bpw), then greedily upgrades the layer with
//! the highest `delta_loss / delta_bytes` marginal gain until the budget is met.

const std = @import("std");

const Allocator = std.mem.Allocator;

pub const BitOption = struct {
    bits_per_weight: f64,
    /// Measured distortion (e.g., KLD delta vs BF16 or weighted MSE) at this bit-width.
    loss: f64,
};

pub const LayerSensitivity = struct {
    layer_id: u32,
    num_params: u64,
    /// Candidate bit-width options (typically sorted ascending by `bits_per_weight`).
    options: []const BitOption,
};

pub const BitChoice = struct {
    layer_id: u32,
    option_idx: usize,
    bits_per_weight: f64,
    estimated_bytes: u64,
    loss: f64,
};

fn optionBytes(num_params: u64, bpw: f64) !u64 {
    if (!std.math.isFinite(bpw) or bpw < 0.0) return error.InvalidShape;
    const raw = @ceil(@as(f64, @floatFromInt(num_params)) * bpw / 8.0);
    if (!std.math.isFinite(raw) or raw < 0.0 or raw >= @as(f64, @floatFromInt(std.math.maxInt(u64)))) {
        return error.InvalidShape;
    }
    return @intFromFloat(raw);
}

/// Allocates one `BitOption` per layer maximizing total loss reduction within `max_total_bytes`.
pub fn allocateBitBudget(
    allocator: Allocator,
    layers: []const LayerSensitivity,
    max_total_bytes: u64,
) ![]BitChoice {
    const choices = try allocator.alloc(BitChoice, layers.len);
    errdefer allocator.free(choices);

    var total_bytes: u64 = 0;
    for (layers, 0..) |l, i| {
        if (l.options.len == 0) return error.InvalidShape;
        // Start from the cheapest valid option (tie-breaking on lowest loss).
        var base_idx: usize = 0;
        var base_bytes = try optionBytes(l.num_params, l.options[0].bits_per_weight);
        if (!std.math.isFinite(l.options[0].loss)) return error.InvalidShape;
        for (l.options[1..], 1..) |opt, oi| {
            if (!std.math.isFinite(opt.loss)) return error.InvalidShape;
            const ob = try optionBytes(l.num_params, opt.bits_per_weight);
            if (ob < base_bytes or (ob == base_bytes and opt.loss < l.options[base_idx].loss)) {
                base_idx = oi;
                base_bytes = ob;
            }
        }
        const base = l.options[base_idx];
        choices[i] = .{
            .layer_id = l.layer_id,
            .option_idx = base_idx,
            .bits_per_weight = base.bits_per_weight,
            .estimated_bytes = base_bytes,
            .loss = base.loss,
        };
        total_bytes = std.math.add(u64, total_bytes, base_bytes) catch return error.InvalidShape;
    }

    // Marginal-utility greedy upgrades: free same-byte/lower-byte loss reductions first,
    // then highest `(loss_reduction / extra_bytes)` within `max_total_bytes`.
    while (true) {
        var best_layer: ?usize = null;
        var best_next_opt: usize = 0;
        var best_is_free: bool = false;
        var best_gain: f64 = 0.0;
        var best_ratio: f64 = 0.0;
        var best_new_bytes: u64 = 0;

        for (layers, 0..) |l, li| {
            const cur_loss = choices[li].loss;
            const cur_bytes = choices[li].estimated_bytes;

            for (l.options, 0..) |cand, ni| {
                if (ni == choices[li].option_idx) continue;
                const gain = cur_loss - cand.loss;
                if (gain <= 0.0) continue;
                const cand_bytes = try optionBytes(l.num_params, cand.bits_per_weight);
                if (cand_bytes <= cur_bytes) {
                    if (!best_is_free or gain > best_gain) {
                        best_is_free = true;
                        best_gain = gain;
                        best_layer = li;
                        best_next_opt = ni;
                        best_new_bytes = cand_bytes;
                    }
                    continue;
                }
                if (best_is_free) continue;
                const extra = cand_bytes - cur_bytes;
                if (extra > max_total_bytes -| total_bytes) continue;
                const ratio = gain / @as(f64, @floatFromInt(extra));
                if (ratio > best_ratio) {
                    best_ratio = ratio;
                    best_layer = li;
                    best_next_opt = ni;
                    best_new_bytes = cand_bytes;
                }
            }
        }

        const winner = best_layer orelse break;
        const opt = layers[winner].options[best_next_opt];
        const prev_bytes = choices[winner].estimated_bytes;
        total_bytes = total_bytes - prev_bytes + best_new_bytes;
        choices[winner].option_idx = best_next_opt;
        choices[winner].bits_per_weight = opt.bits_per_weight;
        choices[winner].estimated_bytes = best_new_bytes;
        choices[winner].loss = opt.loss;
    }

    return choices;
}
