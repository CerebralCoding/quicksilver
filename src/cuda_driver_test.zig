//! Opt-in hardware test. Requires the CUDA driver and NVRTC on the loader path.
const std = @import("std");
const Device = @import("device.zig").Device;
const Buffer = @import("buffer.zig").Buffer;
const Command = @import("encoder.zig").CommandBuffer;
const cuda = @import("backend/backend.zig").cuda;
const expect = std.testing.expect;
const expectError = std.testing.expectError;

test "CUDA driver: deferred launches, argument snapshots and managed readback" {
    errdefer std.debug.print("CUDA: {s}\n", .{cuda.vtable.lastError()});
    var dev = try Device.initBackend(.cuda);
    defer dev.deinit();
    std.debug.print("CUDA device: {s}\n", .{dev.info.name()});
    var stream = try dev.createStream();
    defer stream.deinit();
    var pool = try @import("pool.zig").SlabPool.init(std.testing.allocator, dev, stream);
    defer pool.deinit();
    const epoch = pool.nextEpoch();
    try expectError(error.UnsupportedOperation, dev.compileKernel(.msl, "", "bad", .fast));
    try expectError(error.PipelineCompileFailed, dev.compileKernel(.cuda_c, "broken CUDA", "bad", .fast));
    const source =
        \\extern "C" __global__ void affine(float *x, float *y, float scale, unsigned n) {
        \\  unsigned i = threadIdx.x + blockIdx.x * blockDim.x;
        \\  if (i < n) y[i] = scale * x[i] + 1;
        \\}
    ;
    var pipeline = try dev.compileKernel(.cuda_c, source, "affine", .precise);
    defer pipeline.deinit();
    const n: u32 = 259;
    var input: [n]f32 = undefined;
    for (&input, 0..) |*v, i| v.* = @floatFromInt(i);
    var local = try Buffer.allocDomain(dev, @sizeOf(@TypeOf(input)) + 4, .device_local);
    defer local.deinit();
    var shared = try Buffer.allocDomain(dev, @sizeOf(@TypeOf(input)), .unified_shared);
    defer shared.deinit();
    try expect(local.ptr == null);
    const host = shared.sliceAs(f32, n).?;
    @memset(host, -1);
    try expectError(error.InvalidShape, local.copyFromHost(stream, 5, std.mem.asBytes(&input)));
    try local.copyFromHost(stream, 4, std.mem.asBytes(&input));
    var cmd = try Command.begin(stream, false);
    defer cmd.release();
    var enc = try cmd.beginCompute();
    enc.setPipeline(pipeline);
    try enc.setBuffer(local.raw, 4, 0);
    try enc.setBuffer(shared.raw, 0, 1);
    var scale: f32 = 2;
    try enc.setValue(f32, &scale, 2);
    try enc.setValue(u32, &n, 3);
    try enc.dispatchThreads(.{ n, 1, 1 }, .{ 128, 1, 1 });
    scale = -3;
    try enc.setBuffer(shared.raw, 0, 0);
    try enc.setBuffer(local.raw, 4, 1);
    try enc.setValue(f32, &scale, 2);
    try enc.dispatchThreadgroups(.{ 3, 1, 1 }, .{ 128, 1, 1 });
    enc.end();
    try expect(host[0] == -1);
    try cmd.signalSharedEvent(pool.event, epoch);
    try expect(pool.completedEpoch() == 0);
    try cmd.commitAsync();
    try expect(pool.completedEpoch() == epoch);
    pool.event.signalCpu(0);
    try expect(pool.completedEpoch() == epoch);
    try expect(host[0] == 1);
    _ = try cmd.wait();
    var output: [n]f32 = undefined;
    try local.copyToHost(stream, std.mem.asBytes(&output), 4);
    for (input, host, output) |x, h, y| {
        try expect(h == 2 * x + 1);
        try expect(y == -3 * h + 1);
    }
    var other = try dev.createStream();
    defer other.deinit();
    var cross = try Command.begin(other, false);
    defer cross.release();
    try expectError(error.UnsupportedOperation, cross.waitSharedEvent(pool.event, epoch));
    try expectError(error.UnsupportedOperation, cross.signalSharedEvent(pool.event, epoch + 1));
    var bad = try Command.begin(stream, false);
    defer bad.release();
    try bad.waitSharedEvent(pool.event, epoch);
    var incomplete = try bad.beginCompute();
    incomplete.setPipeline(pipeline);
    try incomplete.dispatchThreads(.{ 1, 1, 1 }, .{ 1, 1, 1 });
    incomplete.end();
    try bad.signalSharedEvent(pool.event, epoch + 1);
    try expectError(error.InvalidShape, bad.commitAndWait());
    try expect(pool.completedEpoch() == epoch);
}

test "CUDA driver: synchronous dispatch retains encoded resources" {
    var dev = try Device.initBackend(.cuda);
    defer dev.deinit();
    var stream = try dev.createStream();
    defer stream.deinit();
    var result = try Buffer.allocDomain(dev, 4, .unified_shared);
    defer result.deinit();
    var cmd = try Command.begin(stream, false);
    defer cmd.release();
    {
        var pipeline = try dev.compileKernel(.cuda_c,
            \\extern "C" __global__ void copy_one(unsigned *out, const unsigned *in) {
            \\    out[0] = in[0];
            \\}
        , "copy_one", .fast);
        defer pipeline.deinit();
        var input = try Buffer.allocDomain(dev, 4, .device_local);
        defer input.deinit();
        const value: u32 = 123456;
        try input.copyFromHost(stream, 0, std.mem.asBytes(&value));
        var enc = try cmd.beginCompute();
        enc.setPipeline(pipeline);
        try enc.setBuffer(result.raw, 0, 0);
        try enc.setBuffer(input.raw, 0, 1);
        try enc.dispatchThreads(.{ 1, 1, 1 }, .{ 1, 1, 1 });
        enc.end();
    }
    _ = try cmd.commitAndWait();
    try expect(result.sliceAs(u32, 1).?[0] == 123456);
}

test "CUDA unavailable: missing driver returns a diagnostic" {
    if (std.c.getenv("QS_TEST_NO_CUDA") == null) return error.SkipZigTest;
    try expectError(error.UnsupportedOperation, Device.initBackend(.cuda));
    try expect(cuda.vtable.lastError().len > 0);
}
