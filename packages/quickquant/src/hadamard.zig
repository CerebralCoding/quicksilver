//! Deterministic orthonormal Fast Walsh-Hadamard Transform (FWHT) for HINT4L / HINT8 / QuIP#.
//!
//! `H_N = (1 / sqrt(N)) * sylvester_hadamard(N)` is symmetric and involutory (`H_N * H_N = I`),
//! so forward and inverse rotations are identical. For `N = 256`, `1 / sqrt(256) = 1 / 16 = 0.0625`
//! is an EXACT power-of-two IEEE-754 scale (zero mantissa rounding error!).

const std = @import("std");

/// In-place orthonormal Fast Walsh-Hadamard Transform for any power-of-two length `len`.
pub fn fwht(data: []f32) void {
    const n = data.len;
    if (n <= 1) return;
    std.debug.assert((n & (n - 1)) == 0);

    var h: usize = 1;
    while (h < n) : (h <<= 1) {
        var i: usize = 0;
        while (i < n) : (i += h << 1) {
            for (0..h) |j| {
                const u = data[i + j];
                const v = data[i + j + h];
                data[i + j] = u + v;
                data[i + j + h] = u - v;
            }
        }
    }

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(n)));
    for (data) |*x| x.* *= scale;
}

/// Fixed-size orthonormal 256-point WHT (`scale = 0.0625` exact power of 2, matching HINT8/HINT4L).
pub fn fwht256(block: *[256]f32) void {
    var h: usize = 1;
    while (h < 256) : (h <<= 1) {
        var i: usize = 0;
        while (i < 256) : (i += h << 1) {
            for (0..h) |j| {
                const u = block[i + j];
                const v = block[i + j + h];
                block[i + j] = u + v;
                block[i + j + h] = u - v;
            }
        }
    }
    const inv_sqrt_256: f32 = 0.0625;
    for (block) |*x| x.* *= inv_sqrt_256;
}
