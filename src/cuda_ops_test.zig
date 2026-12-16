const std = @import("std");
const device = @import("device.zig");
const Buffer = @import("buffer.zig").Buffer;
const CommandBuffer = @import("encoder.zig").CommandBuffer;
const ops = @import("ops.zig");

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
