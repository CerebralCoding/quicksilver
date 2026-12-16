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
