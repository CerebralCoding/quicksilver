//! Headless CPU unit tests for Quicksilver (zero Metal / GPU calls — safe in headless CI).

const std = @import("std");
const qs = @import("quicksilver");

test "types: Tensor contiguous shape, strides, reshape, and sliceDim0" {
    const t = try qs.Tensor.initContiguous(null, 256, null, &.{ 4, 8, 2048 }, .bfloat16);
    try std.testing.expectEqual(@as(u8, 3), t.ndim);
    try std.testing.expectEqual(@as(usize, 4 * 8 * 2048), t.elemCount());
    try std.testing.expectEqual(@as(usize, 4 * 8 * 2048 * 2), t.nbytes());
    try std.testing.expectEqual(@as(i64, 8 * 2048), t.strides[0]);
    try std.testing.expectEqual(@as(i64, 2048), t.strides[1]);
    try std.testing.expectEqual(@as(i64, 1), t.strides[2]);
    try std.testing.expect(t.isRowContiguous());

    const r = try t.reshape(&.{ 32, 2048 });
    try std.testing.expectEqual(@as(u8, 2), r.ndim);
    try std.testing.expectEqual(@as(i32, 32), r.shape[0]);
    try std.testing.expectEqual(@as(usize, 256), r.byte_offset);

    const dummy_buf: usize = 0x1000;
    var owned_view = t;
    owned_view.mtl_buf = @ptrFromInt(dummy_buf);
    const s = try owned_view.sliceDim0(2, 2);
    try std.testing.expectEqual(@as(i32, 2), s.shape[0]);
    try std.testing.expectEqual(@as(usize, 256 + 2 * 8 * 2048 * 2), s.byte_offset);
}

test "types: IEEE-754 RNE f32 <-> bf16 round-trip" {
    const cases = [_]f32{ 0.0, -0.0, 1.0, -1.5, 3.140625, 1024.0, -65504.0 };
    for (cases) |v| {
        const bf = qs.f32ToBf16(v);
        const back = qs.bf16ToF32(bf);
        try std.testing.expectEqual(v, back);
    }
    // Round-to-nearest-even tie check: 1.0 + 2^-8 (exact midpoint between 0x3f80 and 0x3f81 -> even 0x3f80)
    const tie_even: f32 = @bitCast(@as(u32, 0x3f80_8000));
    try std.testing.expectEqual(@as(u16, 0x3f80), qs.f32ToBf16(tie_even));
    // Tie to odd -> rounds up to even 0x3f82
    const tie_odd: f32 = @bitCast(@as(u32, 0x3f81_8000));
    try std.testing.expectEqual(@as(u16, 0x3f82), qs.f32ToBf16(tie_odd));
}

test "buffer: WrapCache 16KB page boundary math" {
    const b1 = qs.WrapCache.computePageBounds(0x10004000, 32768);
    try std.testing.expectEqual(@as(usize, 0x10004000), b1.base);
    try std.testing.expectEqual(@as(usize, 0), b1.off);
    try std.testing.expectEqual(@as(usize, 32768), b1.len);

    // Unaligned pointer crossing page boundary
    const b2 = qs.WrapCache.computePageBounds(0x10003f00, 512);
    try std.testing.expectEqual(@as(usize, 0x10000000), b2.base);
    try std.testing.expectEqual(@as(usize, 0x3f00), b2.off);
    try std.testing.expectEqual(@as(usize, 32768), b2.len);
}

test "custom_kernel: MLX-compatible signature, shape_infos, attributes, and 31-slot guard" {
    const allocator = std.testing.allocator;
    const x = try qs.Tensor.initContiguous(null, 0, null, &.{ 4, 2048 }, .bfloat16);
    const meta = try qs.Tensor.initContiguous(null, 0, null, &.{4}, .int32);
    const y = try qs.Tensor.initContiguous(null, 0, null, &.{ 4, 2048 }, .bfloat16);

    const desc: qs.custom_kernel.KernelDesc = .{
        .name = "unit_test_kern",
        .input_names = &.{ "x", "meta" },
        .output_names = &.{"y"},
        .source =
        \\  const int M = x_shape[0];
        \\  const uint tid = thread_position_in_grid.x;
        \\  const uint lane = thread_index_in_simdgroup;
        \\  if (tid < uint(M) && lane == 0) y[tid] = x[tid] + bfloat16_t(meta[0] + K_DIM);
        ,
    };

    var gen = try qs.custom_kernel.generateSource(
        allocator,
        desc,
        &.{ x, meta },
        &.{y},
        &.{
            .{ .name = "K_DIM", .value = .{ .int = 64 } },
            .{ .name = "XT", .value = .{ .dtype = .bfloat16 } },
        },
    );
    defer gen.deinit(allocator);

    try std.testing.expect(gen.shape_infos[0].has_shape);
    try std.testing.expect(!gen.shape_infos[0].has_strides);
    try std.testing.expect(!gen.shape_infos[1].has_shape);
    try std.testing.expect(std.mem.indexOf(u8, gen.source, "const device bfloat16_t* x [[buffer(0)]]") != null);
    try std.testing.expect(std.mem.indexOf(u8, gen.source, "const constant int* x_shape [[buffer(1)]]") != null);
    try std.testing.expect(std.mem.indexOf(u8, gen.source, "const constant int32_t* meta [[buffer(2)]]") != null);
    try std.testing.expect(std.mem.indexOf(u8, gen.source, "device bfloat16_t* y [[buffer(3)]]") != null);
    try std.testing.expect(std.mem.indexOf(u8, gen.source, "uint3 thread_position_in_grid [[thread_position_in_grid]]") != null);
    try std.testing.expect(std.mem.indexOf(u8, gen.source, "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]") != null);
    try std.testing.expect(std.mem.indexOf(u8, gen.source, "constant constexpr int K_DIM = 64;") != null);
    try std.testing.expect(std.mem.indexOf(u8, gen.source, "using XT = bfloat16_t;") != null);
}

test "replay: command recording, inline bytes pool, and patch slot bounds" {
    var g = qs.ReplayGraph.init(std.testing.allocator);
    defer g.deinit();

    const dummy_pso: qs.Pipeline = .{
        .vt = qs.backend.defaultVTable(),
        .raw = @ptrFromInt(0x1234),
        .max_tg_threads = 1024,
        .simd_width = 32,
    };
    var b = g.beginCmd();
    try b.bindBuffer(0, @ptrFromInt(0x2000), 512);
    const param: u32 = 42;
    try b.bindBytes(1, std.mem.asBytes(&param));
    try b.bindPatchSlot(2, 0);
    b.setSharedMem(1024, 0);
    try b.finish(dummy_pso, .{ 16, 1, 1 }, .{ 64, 1, 1 }, true, false);

    try std.testing.expectEqual(@as(usize, 1), g.cmdCount());
    try std.testing.expectEqual(@as(usize, 3), g.bindings.items.len);
    try std.testing.expectEqual(@as(usize, 4), g.bytes_pool.items.len);
    try std.testing.expectEqual(@as(usize, 1024), g.cmds.items[0].tgmem_len);
    try std.testing.expectError(qs.Error.BufferSlotOverflow, b.bindPatchSlot(31, 0));
}

test "backend: HAL VTable selection and KernelBundle multi-target routing" {
    const bundle: qs.KernelBundle = .{
        .fn_name_z = "qs_rms_norm_bf16",
        .msl_source = "kernel void qs_rms_norm_bf16() {}",
        .cuda_source = "__global__ void qs_rms_norm_bf16() {}",
        .hip_source = "__global__ void qs_rms_norm_bf16() {}",
        .hsaco_binary = "HSACO_ELF",
    };
    try std.testing.expectEqual(qs.KernelLanguage.msl, bundle.sourceFor(.metal).?.lang);
    try std.testing.expectEqual(qs.KernelLanguage.cuda_c, bundle.sourceFor(.cuda).?.lang);
    try std.testing.expectEqual(qs.KernelLanguage.hip_c, bundle.sourceFor(.hip).?.lang);
    try std.testing.expectEqual(qs.KernelLanguage.hsaco, bundle.sourceFor(.rdna_hsa).?.lang);

    // Non-native stub backends cleanly return UnsupportedOperation without crashing.
    try std.testing.expectError(qs.Error.UnsupportedOperation, qs.Device.initBackend(.cuda));
    try std.testing.expectError(qs.Error.UnsupportedOperation, qs.Device.initBackend(.hip));
    try std.testing.expectError(qs.Error.UnsupportedOperation, qs.Device.initBackend(.rdna_hsa));
}
