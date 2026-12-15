//! Calibration activation statistics, Hessian accumulation, and Cholesky inversion (`quick-quant`).
//!
//! Provides numerically stable (`f64` accumulation) calibration primitives shared by GPTQ, AWQ,
//! and SmoothQuant:
//! - `ActivationStats`: per-input-channel (`K`) absmax, sum-of-squares, mean-abs, and RMS across
//!   streaming calibration batches (ignoring non-finite entries safely).
//! - `HessianAccumulator`: symmetric `H = (2 / N) * sum(X^T X)` (`[K, K] f64`) with dead-channel
//!   handling (`diag == 0 -> 1.0`) and diagonal damping (`damp_percent * mean(diag(H))`).
//! - `choleskyInverse`: Cholesky factorization `H = L L^T`, triangular inversion `L^{-1}`, and
//!   symmetric inverse `H^{-1} = L^{-T} L^{-1}` with automatic ridge escalation (`damp * 2^attempt`
//!   up to 8 retries) for near-singular Hessians.
//! - `choleskyUpper`: upper-triangular Cholesky factor `U` (`U^T U = A`) used by block-wise GPTQ
//!   on `H^{-1}` to maintain exact Schur-complement updates across columns.

const std = @import("std");

const Allocator = std.mem.Allocator;

/// Streaming per-input-channel activation statistics over `[num_tokens, channels]` calibration batches.
pub const ActivationStats = struct {
    channels: usize,
    num_samples: u64,
    absmax: []f32,
    sum_abs: []f64,
    sum_sq: []f64,
    mean_abs: []f32,
    rms: []f32,
    valid_counts: []u64,

    pub fn init(allocator: Allocator, channels: usize) !ActivationStats {
        if (channels == 0) return error.InvalidShape;

        const absmax_buf = try allocator.alloc(f32, channels);
        errdefer allocator.free(absmax_buf);
        const sum_abs_buf = try allocator.alloc(f64, channels);
        errdefer allocator.free(sum_abs_buf);
        const sum_sq_buf = try allocator.alloc(f64, channels);
        errdefer allocator.free(sum_sq_buf);
        const mean_abs_buf = try allocator.alloc(f32, channels);
        errdefer allocator.free(mean_abs_buf);
        const rms_buf = try allocator.alloc(f32, channels);
        errdefer allocator.free(rms_buf);
        const valid_buf = try allocator.alloc(u64, channels);
        errdefer allocator.free(valid_buf);

        @memset(absmax_buf, 0.0);
        @memset(sum_abs_buf, 0.0);
        @memset(sum_sq_buf, 0.0);
        @memset(mean_abs_buf, 0.0);
        @memset(rms_buf, 0.0);
        @memset(valid_buf, 0);

        return .{
            .channels = channels,
            .num_samples = 0,
            .absmax = absmax_buf,
            .sum_abs = sum_abs_buf,
            .sum_sq = sum_sq_buf,
            .mean_abs = mean_abs_buf,
            .rms = rms_buf,
            .valid_counts = valid_buf,
        };
    }

    pub fn deinit(self: *ActivationStats, allocator: Allocator) void {
        allocator.free(self.absmax);
        allocator.free(self.sum_abs);
        allocator.free(self.sum_sq);
        allocator.free(self.mean_abs);
        allocator.free(self.rms);
        allocator.free(self.valid_counts);
    }

    pub fn reset(self: *ActivationStats) void {
        self.num_samples = 0;
        @memset(self.absmax, 0.0);
        @memset(self.sum_abs, 0.0);
        @memset(self.sum_sq, 0.0);
        @memset(self.mean_abs, 0.0);
        @memset(self.rms, 0.0);
        @memset(self.valid_counts, 0);
    }

    /// Incrementally observes a `[num_tokens, channels]` row-major activation batch,
    /// safely skipping any NaN/Inf values and updating `absmax`, `sum_sq`, `mean_abs`, and `rms`.
    pub fn observe(self: *ActivationStats, activations: []const f32, num_tokens: usize) !void {
        if (num_tokens == 0) return;
        const k = self.channels;
        const needed = std.math.mul(usize, num_tokens, k) catch return error.InvalidShape;
        if (activations.len < needed) return error.InvalidShape;

        for (0..num_tokens) |tok| {
            const row = activations[tok * k .. (tok + 1) * k];
            for (0..k) |ch| {
                const v = row[ch];
                if (!std.math.isFinite(v)) continue;
                const av: f32 = @abs(v);
                if (av > self.absmax[ch]) self.absmax[ch] = av;
                const vf: f64 = v;
                self.sum_abs[ch] += @abs(vf);
                self.sum_sq[ch] += vf * vf;
                self.valid_counts[ch] += 1;
            }
        }
        self.num_samples +|= @as(u64, @intCast(num_tokens));

        for (0..k) |ch| {
            const cnt_u = self.valid_counts[ch];
            if (cnt_u > 0) {
                const cnt: f64 = @floatFromInt(cnt_u);
                self.mean_abs[ch] = @floatCast(self.sum_abs[ch] / cnt);
                self.rms[ch] = @floatCast(@sqrt(self.sum_sq[ch] / cnt));
            } else {
                self.mean_abs[ch] = 0.0;
                self.rms[ch] = 0.0;
            }
        }
    }
};

/// Symmetric `f64` Hessian accumulator `H = (2 / N) * sum(X^T X)` (`[channels, channels]`).
pub const HessianAccumulator = struct {
    channels: usize,
    num_samples: u64,
    hessian: []f64,
    finalized: bool,

    pub fn init(allocator: Allocator, channels: usize) !HessianAccumulator {
        if (channels == 0) return error.InvalidShape;
        const total = std.math.mul(usize, channels, channels) catch return error.InvalidShape;
        const buf = try allocator.alloc(f64, total);
        @memset(buf, 0.0);
        return .{
            .channels = channels,
            .num_samples = 0,
            .hessian = buf,
            .finalized = false,
        };
    }

    pub fn deinit(self: *HessianAccumulator, allocator: Allocator) void {
        allocator.free(self.hessian);
    }

    pub fn reset(self: *HessianAccumulator) void {
        self.num_samples = 0;
        self.finalized = false;
        @memset(self.hessian, 0.0);
    }

    /// Accumulates `X^T X` for a `[num_tokens, channels]` row-major activation batch.
    /// Non-finite entries are treated as zero so corrupted calibration tokens cannot poison `H`.
    pub fn addBatch(self: *HessianAccumulator, x: []const f32, num_tokens: usize) !void {
        if (self.finalized) return error.AlreadyFinalized;
        if (num_tokens == 0) return;
        const k = self.channels;
        const needed = std.math.mul(usize, num_tokens, k) catch return error.InvalidShape;
        if (x.len < needed) return error.InvalidShape;

        for (0..num_tokens) |tok| {
            const row = x[tok * k .. (tok + 1) * k];
            for (0..k) |i| {
                const vi = row[i];
                if (!std.math.isFinite(vi) or vi == 0.0) continue;
                const xi: f64 = vi;
                const h_row = self.hessian[i * k .. (i + 1) * k];
                for (i..k) |j| {
                    const vj = row[j];
                    if (!std.math.isFinite(vj) or vj == 0.0) continue;
                    h_row[j] += xi * @as(f64, vj);
                }
            }
        }

        // Mirror upper triangle to lower triangle so `hessian` is always symmetric.
        for (0..k) |i| {
            for (i + 1 .. k) |j| {
                self.hessian[j * k + i] = self.hessian[i * k + j];
            }
        }
        self.num_samples +|= @as(u64, @intCast(num_tokens));
    }

    /// Scales accumulated `X^T X` by `2 / N`, replaces dead channels (`diag == 0` -> `1.0` with
    /// zero off-diagonals), and adds `damp_percent * mean(diag(H))` to the diagonal. Idempotent.
    pub fn finalize(self: *HessianAccumulator, damp_percent: f64) void {
        if (self.finalized) return;
        self.finalized = true;
        const k = self.channels;

        if (self.num_samples > 0) {
            const scale: f64 = 2.0 / @as(f64, @floatFromInt(self.num_samples));
            for (0..k) |i| {
                self.hessian[i * k + i] *= scale;
                for (i + 1 .. k) |j| {
                    const v = self.hessian[i * k + j] * scale;
                    self.hessian[i * k + j] = v;
                    self.hessian[j * k + i] = v;
                }
            }
        }

        // Dead channels (`diag <= 0` or non-finite) are decoupled and given unit diagonal.
        var diag_sum: f64 = 0.0;
        for (0..k) |i| {
            const d = self.hessian[i * k + i];
            if (!(d > 0.0) or !std.math.isFinite(d)) {
                for (0..k) |j| {
                    self.hessian[i * k + j] = 0.0;
                    self.hessian[j * k + i] = 0.0;
                }
                self.hessian[i * k + i] = 1.0;
                diag_sum += 1.0;
            } else {
                diag_sum += d;
            }
        }

        const damp_pct: f64 = if (std.math.isFinite(damp_percent) and damp_percent > 0.0) damp_percent else 0.0;
        const mean_diag = diag_sum / @as(f64, @floatFromInt(k));
        const damp = damp_pct * mean_diag;
        if (damp > 0.0) {
            for (0..k) |i| {
                self.hessian[i * k + i] += damp;
            }
        }
    }

    pub fn matrix(self: *const HessianAccumulator) []const f64 {
        return self.hessian;
    }
};

/// Lower-triangular Cholesky decomposition `A = L * L^T`.
/// Writes lower-triangular `L` into `l_out` (upper triangle zeroed). Returns `false` if `A` is
/// not numerically positive definite.
fn choleskyLowerDecompose(a: []const f64, l_out: []f64, k: usize) bool {
    @memset(l_out, 0.0);
    for (0..k) |i| {
        const l_row_i = l_out[i * k .. (i + 1) * k];
        for (0..i) |j| {
            const l_row_j = l_out[j * k .. (j + 1) * k];
            var acc: f64 = a[i * k + j];
            for (0..j) |p| {
                acc -= l_row_i[p] * l_row_j[p];
            }
            const diag_j = l_row_j[j];
            if (!(diag_j > 0.0) or !std.math.isFinite(diag_j)) return false;
            const val = acc / diag_j;
            if (!std.math.isFinite(val)) return false;
            l_row_i[j] = val;
        }
        var diag: f64 = a[i * k + i];
        for (0..i) |p| {
            diag -= l_row_i[p] * l_row_i[p];
        }
        const pivot_tol = @max(a[i * k + i] * 1e-15, std.math.floatMin(f64));
        if (!(diag > pivot_tol) or !std.math.isFinite(diag)) return false;
        l_row_i[i] = @sqrt(diag);
    }
    return true;
}

/// Symmetrizes `src` into `dst`, sanitizing non-finite entries to zero and adding `ridge` to diagonal.
fn prepareSymWithRidge(src: []const f64, dst: []f64, k: usize, ridge: f64) void {
    for (0..k) |i| {
        const raw_d = src[i * k + i];
        const clean_d: f64 = if (std.math.isFinite(raw_d)) raw_d else 0.0;
        dst[i * k + i] = clean_d + ridge;
        for (i + 1 .. k) |j| {
            const a_ij = src[i * k + j];
            const a_ji = src[j * k + i];
            const clean_ij: f64 = if (std.math.isFinite(a_ij)) a_ij else 0.0;
            const clean_ji: f64 = if (std.math.isFinite(a_ji)) a_ji else 0.0;
            const sym = 0.5 * (clean_ij + clean_ji);
            dst[i * k + j] = sym;
            dst[j * k + i] = sym;
        }
    }
}

fn positiveMeanDiag(mat: []const f64, k: usize) f64 {
    var sum_d: f64 = 0.0;
    for (0..k) |i| {
        const d = mat[i * k + i];
        if (std.math.isFinite(d) and d > 0.0) sum_d += d;
    }
    const avg = sum_d / @as(f64, @floatFromInt(k));
    return if (avg > 0.0 and std.math.isFinite(avg)) avg else 1.0;
}

/// Computes the symmetric Cholesky inverse `H^{-1} = L^{-T} * L^{-1}` (where `H = L * L^T`)
/// of a `[k, k]` symmetric matrix `h_in`.
///
/// Applies initial diagonal ridge `damp = damp_percent * mean(diag(H))` (zero when
/// `damp_percent == 0`), and automatically escalates the ridge (`damp * 2^attempt` up to 8
/// retries) if `H` is near-singular or fails Cholesky factorization.
pub fn choleskyInverse(
    allocator: Allocator,
    h_in: []const f64,
    k: usize,
    damp_percent: f64,
) ![]f64 {
    if (k == 0) return error.InvalidShape;
    const total = std.math.mul(usize, k, k) catch return error.InvalidShape;
    if (h_in.len < total) return error.InvalidShape;

    const a_mat = try allocator.alloc(f64, total);
    defer allocator.free(a_mat);
    const l_mat = try allocator.alloc(f64, total);
    defer allocator.free(l_mat);
    const l_inv = try allocator.alloc(f64, total);
    defer allocator.free(l_inv);

    const h_inv = try allocator.alloc(f64, total);
    errdefer allocator.free(h_inv);

    const mean_diag = positiveMeanDiag(h_in, k);
    const damp_pct: f64 = if (std.math.isFinite(damp_percent) and damp_percent > 0.0) damp_percent else 0.0;
    const base_damp = damp_pct * mean_diag;

    const max_retries: usize = 8;
    for (0..max_retries + 1) |attempt| {
        const ridge: f64 = if (attempt == 0)
            base_damp
        else if (base_damp > 0.0)
            base_damp * std.math.ldexp(@as(f64, 1.0), @as(i32, @intCast(attempt)))
        else
            mean_diag * 1e-6 * std.math.ldexp(@as(f64, 1.0), @as(i32, @intCast(attempt - 1)));

        prepareSymWithRidge(h_in, a_mat, k, ridge);
        if (!choleskyLowerDecompose(a_mat, l_mat, k)) continue;

        // Invert lower-triangular `L` into lower-triangular `L_inv` (`L * L_inv = I`).
        @memset(l_inv, 0.0);
        var inv_ok = true;
        for (0..k) |j| {
            const l_jj = l_mat[j * k + j];
            if (!(l_jj > 0.0) or !std.math.isFinite(l_jj)) {
                inv_ok = false;
                break;
            }
            const inv_jj = 1.0 / l_jj;
            if (!std.math.isFinite(inv_jj)) {
                inv_ok = false;
                break;
            }
            l_inv[j * k + j] = inv_jj;
            for (j + 1 .. k) |i| {
                var acc: f64 = 0.0;
                for (j..i) |p| {
                    acc += l_mat[i * k + p] * l_inv[p * k + j];
                }
                const l_ii = l_mat[i * k + i];
                const v = -acc / l_ii;
                if (!std.math.isFinite(v)) {
                    inv_ok = false;
                    break;
                }
                l_inv[i * k + j] = v;
            }
            if (!inv_ok) break;
        }
        if (!inv_ok) continue;

        // Form symmetric inverse `H^{-1} = L^{-T} * L^{-1}`.
        // For `j >= i`, `(L_inv^T * L_inv)[i, j] = sum_{p=j}^{k-1} L_inv[p, i] * L_inv[p, j]`.
        var prod_ok = true;
        for (0..k) |i| {
            for (i..k) |j| {
                var acc: f64 = 0.0;
                for (j..k) |p| {
                    acc += l_inv[p * k + i] * l_inv[p * k + j];
                }
                if (!std.math.isFinite(acc)) {
                    prod_ok = false;
                    break;
                }
                h_inv[i * k + j] = acc;
                h_inv[j * k + i] = acc;
            }
            if (!prod_ok) break;
            if (!(h_inv[i * k + i] > 0.0)) {
                prod_ok = false;
                break;
            }
        }
        if (prod_ok) return h_inv;
    }

    return error.SingularMatrix;
}

/// Computes the upper-triangular Cholesky factor `U` (`[k, k]`) such that `U^T * U = spd_in`
/// (equivalently `U = L_c^T` where `L_c * L_c^T = spd_in`).
///
/// Used by GPTQ on `H^{-1}` so each row `U[j, j..]` encodes the exact Schur-complement inverse
/// Hessian update after columns `0..j-1` have been quantized.
pub fn choleskyUpper(allocator: Allocator, spd_in: []const f64, k: usize) ![]f64 {
    if (k == 0) return error.InvalidShape;
    const total = std.math.mul(usize, k, k) catch return error.InvalidShape;
    if (spd_in.len < total) return error.InvalidShape;

    const a_mat = try allocator.alloc(f64, total);
    defer allocator.free(a_mat);
    const l_mat = try allocator.alloc(f64, total);
    defer allocator.free(l_mat);
    const u_out = try allocator.alloc(f64, total);
    errdefer allocator.free(u_out);

    const mean_diag = positiveMeanDiag(spd_in, k);
    const max_retries: usize = 8;
    for (0..max_retries + 1) |attempt| {
        const ridge: f64 = if (attempt == 0)
            0.0
        else
            mean_diag * 1e-12 * std.math.ldexp(@as(f64, 1.0), @as(i32, @intCast(attempt - 1)));

        prepareSymWithRidge(spd_in, a_mat, k, ridge);
        if (!choleskyLowerDecompose(a_mat, l_mat, k)) continue;

        @memset(u_out, 0.0);
        for (0..k) |i| {
            for (i..k) |j| {
                // `U = L^T` => `U[i, j] = L[j, i]` for `j >= i`.
                u_out[i * k + j] = l_mat[j * k + i];
            }
        }
        return u_out;
    }

    return error.SingularMatrix;
}
