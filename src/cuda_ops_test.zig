const std = @import("std");
const device = @import("device.zig");
const Buffer = @import("buffer.zig").Buffer;
const CommandBuffer = @import("encoder.zig").CommandBuffer;
const ops = @import("ops.zig");

const llm = @import("ext/llm.zig");

test "CUDA fusedGateUp SwiGLU and GeGLU across rows and tails" {
    const scalar = @import("types.zig");
    const a = std.testing.allocator;
    var dev = try device.Device.initBackend(.cuda);
    defer dev.deinit();
    var stream = try dev.createStream();
    defer stream.deinit();
    var cache = device.PipelineCache.init(a);
    defer cache.deinit();
    const gates = [_]f32{ -96, -80, -21, -4, -2, -0.5, 0, 0.25, 1, 3, 22, 96 };
    for ([_]usize{ 1, 31, 255, 256, 257, 513 }) |width| {
        const input = try a.alloc(u16, 4 * 2 * width);
        defer a.free(input);
        const output = try a.alloc(u16, 4 * width);
        defer a.free(output);
        for (0..4) |row| {
            const offset = row * 2 * width;
            for (0..width) |col| {
                input[offset + col] = scalar.f32ToBf16(gates[(row * 5 + col) % gates.len]);
                input[offset + width + col] = scalar.f32ToBf16(@as(f32, @floatFromInt((row + col) % 9)) * 0.375 - 1.25);
            }
        }
        var xb = try Buffer.alloc(dev, 2 * input.len);
        defer xb.deinit();
        var yb = try Buffer.alloc(dev, 2 * output.len);
        defer yb.deinit();
        try xb.copyFromHost(stream, 0, std.mem.sliceAsBytes(input));
        const x = try xb.asTensor(&.{ 2, 2, @intCast(2 * width) }, .bfloat16);
        const y = try yb.asTensor(&.{ 2, 2, @intCast(width) }, .bfloat16);
        for ([_]bool{ false, true }) |gelu| {
            @memset(output, 0x7fc0);
            try yb.copyFromHost(stream, 0, std.mem.sliceAsBytes(output));
            var cmd = try CommandBuffer.begin(stream, false);
            defer cmd.release();
            {
                var enc = try cmd.beginCompute();
                defer enc.end();
                if (gelu) try llm.fusedGeglu(dev, &cache, &enc, x, y) else try llm.fusedSwiglu(dev, &cache, &enc, x, y);
            }
            _ = try cmd.commitAndWait();
            try yb.copyToHost(stream, std.mem.sliceAsBytes(output), 0);
            for (output, 0..) |bits, i| {
                const j = (i / width) * 2 * width + i % width;
                const g: f64 = scalar.bf16ToF32(input[j]);
                const u: f64 = scalar.bf16ToF32(input[j + width]);
                const activation = if (gelu)
                    0.5 * g * (1 + std.math.tanh(0.7978845608 * (g + 0.044715 * g * g * g)))
                else
                    g / (1 + @exp(-g));
                const expected = activation * u;
                try std.testing.expectApproxEqAbs(expected, @as(f64, scalar.bf16ToF32(bits)), 1e-6 + 0.00392 * @abs(expected));
            }
        }
    }
    try std.testing.expectEqual(1, cache.count());
}

test "CUDA fusedGateUp rejects incompatible shapes, layouts and dtypes" {
    var dev = try device.Device.initBackend(.cuda);
    defer dev.deinit();
    var stream = try dev.createStream();
    defer stream.deinit();
    var cache = device.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();
    var buf = try Buffer.alloc(dev, 32);
    defer buf.deinit();
    const x = try buf.asTensor(&.{ 2, 4 }, .bfloat16);
    const y = try buf.asTensor(&.{ 2, 2 }, .bfloat16);
    var cmd = try CommandBuffer.begin(stream, false);
    defer cmd.release();
    var enc = try cmd.beginCompute();
    defer enc.end();
    const reject = std.testing.expectError;
    try reject(error.InvalidDType, llm.fusedSwiglu(dev, &cache, &enc, try buf.asTensor(&.{ 2, 4 }, .float32), y));
    try reject(error.InvalidDType, llm.fusedGeglu(dev, &cache, &enc, x, try buf.asTensor(&.{ 2, 2 }, .float16)));
    try reject(error.InvalidShape, llm.fusedSwiglu(dev, &cache, &enc, try buf.asTensor(&.{ 2, 3 }, .bfloat16), y));
    try reject(error.InvalidShape, llm.fusedGeglu(dev, &cache, &enc, x, try buf.asTensor(&.{ 1, 4 }, .bfloat16)));
    try reject(error.InvalidShape, llm.fusedSwiglu(dev, &cache, &enc, x, try buf.asTensor(&.{ 2, 1 }, .bfloat16)));
    try reject(error.UnsupportedOperation, llm.fusedGeglu(dev, &cache, &enc, x, y));
    const data = [_]u16{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const inline_x = try @import("types.zig").Tensor.initInline(&data, &.{ 2, 4 }, .bfloat16);
    try reject(error.UnsupportedOperation, llm.fusedSwiglu(dev, &cache, &enc, inline_x, y));
    var strided = x;
    strided.strides[0] = 5;
    try reject(error.InvalidShape, llm.fusedSwiglu(dev, &cache, &enc, strided, y));
    try std.testing.expectEqual(0, cache.count());
}

test "high-level CUDA RMSNorm weighted and unweighted tails" {
    var dev = try device.Device.initBackend(.cuda);
    defer dev.deinit();
    var stream = try dev.createStream();
    defer stream.deinit();
    var cache = device.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();
    for ([_]usize{ 1, 31, 129, 257, 513, 2049, 4096 }) |h| {
        const a = std.testing.allocator;
        const x = try a.alloc(f32, 2 * h);
        defer a.free(x);
        const out = try a.alloc(f32, 2 * h);
        defer a.free(out);
        const w = try a.alloc(f32, h);
        defer a.free(w);
        var sum: f64 = 0;
        for (0..h) |i| {
            x[i] = @as(f32, @floatFromInt(i % 17)) - 8;
            x[h + i] = 0;
            w[i] = @as(f32, @floatFromInt(i % 5)) * 0.25;
            sum += x[i] * x[i];
        }
        var xb = try Buffer.alloc(dev, 8 * h);
        defer xb.deinit();
        var wb = try Buffer.alloc(dev, 4 * h);
        defer wb.deinit();
        var ob = try Buffer.alloc(dev, 8 * h);
        defer ob.deinit();
        try xb.copyFromHost(stream, 0, std.mem.sliceAsBytes(x));
        try wb.copyFromHost(stream, 0, std.mem.sliceAsBytes(w));
        const dims = [_]i32{ 2, @intCast(h) };
        for ([_]bool{ false, true }) |weighted| {
            var cmd = try CommandBuffer.begin(stream, false);
            defer cmd.release();
            {
                var enc = try cmd.beginCompute();
                defer enc.end();
                try ops.rmsNorm(dev, &cache, &enc, try xb.asTensor(&dims, .float32), if (weighted) try wb.asTensor(dims[1..], .float32) else null, try ob.asTensor(&dims, .float32), 1e-5);
            }
            _ = try cmd.commitAndWait();
            try ob.copyToHost(stream, std.mem.sliceAsBytes(out), 0);
            for (out, 0..) |got, i| {
                const ref = x[i] * (if (weighted) w[i % h] else @as(f32, 1)) / @sqrt(sum / @as(f64, @floatFromInt(h)) + 1e-5);
                try std.testing.expectApproxEqAbs(ref, @as(f64, got), 2e-5);
            }
        }
    }
    try std.testing.expectEqual(1, cache.count());
}

const types = @import("types.zig");

test "high-level CUDA BF16 RMSNorm weighted and unweighted recipe boundaries" {
    var dev = try device.Device.initBackend(.cuda);
    defer dev.deinit();
    var stream = try dev.createStream();
    defer stream.deinit();
    const a = std.testing.allocator;
    var cache = device.PipelineCache.init(a);
    defer cache.deinit();
    for ([_]usize{ 1, 31, 32, 33, 128, 129, 257, 512, 513, 2048, 2049, 4096 }) |h| {
        const x = try a.alloc(u16, 3 * h);
        defer a.free(x);
        const w = try a.alloc(u16, h);
        defer a.free(w);
        const y = try a.alloc(u16, x.len);
        defer a.free(y);
        for (w, 0..) |*v, i| v.* = types.f32ToBf16(@as(f32, @floatFromInt(i % 11)) * 0.25 - 1.25);
        for (x, 0..) |*v, i| {
            const scale: f32 = switch (i / h) {
                0 => 0,
                1 => 0.0001,
                else => 0.31,
            };
            v.* = types.f32ToBf16((@as(f32, @floatFromInt(i % 19)) - 9.5) * scale);
        }
        var xb = try Buffer.alloc(dev, x.len * 2);
        defer xb.deinit();
        var wb = try Buffer.alloc(dev, w.len * 2);
        defer wb.deinit();
        var ob = try Buffer.alloc(dev, y.len * 2);
        defer ob.deinit();
        try xb.copyFromHost(stream, 0, std.mem.sliceAsBytes(x));
        try wb.copyFromHost(stream, 0, std.mem.sliceAsBytes(w));
        const dims = [_]i32{ 3, @intCast(h) };
        const input = try xb.asTensor(&dims, .bfloat16);
        const weight = try wb.asTensor(dims[1..], .bfloat16);
        const output = try ob.asTensor(&dims, .bfloat16);
        const eps: f32 = 1e-5;
        for ([_]bool{ false, true }) |weighted| {
            @memset(y, 0x7fc0);
            try ob.copyFromHost(stream, 0, std.mem.sliceAsBytes(y));
            var cmd = try CommandBuffer.begin(stream, false);
            defer cmd.release();
            {
                var enc = try cmd.beginCompute();
                defer enc.end();
                try ops.rmsNorm(dev, &cache, &enc, input, if (weighted) weight else null, output, eps);
            }
            _ = try cmd.commitAndWait();
            try ob.copyToHost(stream, std.mem.sliceAsBytes(y), 0);
            for (0..3) |row| {
                var sum: f64 = 0;
                for (x[row * h ..][0..h]) |bits| {
                    const v: f64 = types.bf16ToF32(bits);
                    sum += v * v;
                }
                const inv = 1 / @sqrt(sum / @as(f64, @floatFromInt(h)) + eps);
                for (0..h) |i| {
                    const j = row * h + i;
                    const gain: f64 = if (weighted) types.bf16ToF32(w[i]) else 1;
                    const ref = types.bf16ToF32(x[j]) * inv * gain;
                    // One BF16 rounding (unit roundoff 2^-8) plus FP32 reduction error.
                    try std.testing.expectApproxEqAbs(ref, @as(f64, types.bf16ToF32(y[j])), @abs(ref) * 0.00392);
                }
            }
        }
    }
    try std.testing.expectEqual(1, cache.count());
}

test "CUDA BF16 RMSNorm rejects invalid weight and inline bindings before encoding" {
    var dev = try device.Device.initBackend(.cuda);
    defer dev.deinit();
    var stream = try dev.createStream();
    defer stream.deinit();
    var cache = device.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();
    var b = try Buffer.alloc(dev, 16);
    defer b.deinit();
    const x = try b.asTensor(&.{ 2, 4 }, .bfloat16);
    var cmd = try CommandBuffer.begin(stream, false);
    defer cmd.release();
    var enc = try cmd.beginCompute();
    defer enc.end();
    try std.testing.expectError(error.InvalidDType, ops.rmsNorm(dev, &cache, &enc, x, try b.asTensor(&.{4}, .float32), x, 1e-5));
    try std.testing.expectError(error.InvalidShape, ops.rmsNorm(dev, &cache, &enc, x, try b.asTensor(&.{3}, .bfloat16), x, 1e-5));
    var w = try b.asTensor(&.{4}, .bfloat16);
    w.mtl_buf = null;
    w.inline_ptr = &[_]u16{ 1, 2, 3, 4 };
    try std.testing.expectError(error.UnsupportedOperation, ops.rmsNorm(dev, &cache, &enc, x, w, x, 1e-5));
    try std.testing.expectEqual(0, cache.count());
}
