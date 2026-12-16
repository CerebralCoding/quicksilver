const std = @import("std");
const mlx = @import("mlx_compat/mlx.zig");

test "MLX-C RMSNorm reaches CUDA and reads back after eval" {
    try mlx.initBackend(.cuda);
    defer mlx.shutdown();
    try std.testing.expectEqual(.cuda, (try mlx.getContext()).dev.info.backend);
    const shape = [_]c_int{ 2, 2 };
    const input = [_]f32{ 3, 4, 0, 0 };
    const weights = [_]f32{ 2, 0.5 };
    const x = mlx.mlx_array_new_data(&input, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(x);
    const w = mlx.mlx_array_new_data(&weights, shape[1..].ptr, 1, .float32);
    defer _ = mlx.mlx_array_free(w);
    var y = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y);
    const stream = mlx.mlx_stream_new();
    defer _ = mlx.mlx_stream_free(stream);
    try std.testing.expectEqual(0, mlx.mlx_fast_rms_norm(&y, x, w, 1e-5, stream));
    try std.testing.expectEqual(0, mlx.mlx_array_eval(y));
    const ptr = mlx.mlx_array_data_float32(y) orelse return error.NoReadback;
    for ([_]f32{ 6, 2, 0, 0 }, 0..) |v, i| try std.testing.expectApproxEqAbs(v / @sqrt(@as(f32, 12.50001)), ptr[i], 2e-5);
}

test "MLX-C RMSNorm BF16 optional weights" {
    const types = @import("types.zig");
    try mlx.initBackend(.cuda);
    defer mlx.shutdown();
    const shape = [_]c_int{ 1, 3 };
    const input = [_]u16{ types.f32ToBf16(3), types.f32ToBf16(-4), 0 };
    const weights = [_]u16{ types.f32ToBf16(2), types.f32ToBf16(0.5), 0 };
    const x = mlx.mlx_array_new_data(&input, &shape, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(x);
    const w = mlx.mlx_array_new_data(&weights, shape[1..].ptr, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(w);
    const empty = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(empty);
    const stream = mlx.mlx_stream_new();
    defer _ = mlx.mlx_stream_free(stream);
    for ([_]bool{ false, true }) |weighted| {
        var y = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y);
        try std.testing.expectEqual(0, mlx.mlx_fast_rms_norm(&y, x, if (weighted) w else empty, 1e-5, stream));
        try std.testing.expectEqual(0, mlx.mlx_array_eval(y));
        const ptr = mlx.mlx_array_data_bfloat16(y) orelse return error.NoReadback;
        for (input, weights, 0..) |v, gain, i| {
            const value = types.bf16ToF32(v) * (if (weighted) types.bf16ToF32(gain) else 1);
            try std.testing.expectEqual(types.f32ToBf16(value / @sqrt(@as(f32, 25.0 / 3.0 + 1e-5))), ptr[i]);
        }
    }
}
