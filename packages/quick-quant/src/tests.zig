//! Headless unit tests for `quick-quant` across ALL 27 major LLM quantization formats,
//! FWHT-256 involution, FP8/FP6/FP4 codecs, universal any-to-any `repackRow`, matrix converters,
//! and sensitivity-driven bit-budget allocation.

const std = @import("std");
const qs = @import("quicksilver");
const qq = @import("quick_quant");

test "quick-quant.hadamard: fwht256 is exact orthonormal involution" {
    var orig: [256]f32 = undefined;
    var work: [256]f32 = undefined;
    for (0..256) |i| {
        const v: f32 = @sin(@as(f32, @floatFromInt(i)) * 0.13) * 3.0;
        orig[i] = v;
        work[i] = v;
    }
    qq.fwht256(&work);
    qq.fwht256(&work);
    for (0..256) |i| {
        try std.testing.expectApproxEqAbs(orig[i], work[i], 1e-5);
    }
}

test "quick-quant.codecs: OCP FP8 E4M3FN, FP8 E5M2, and FP6 E3M2 round-trip accuracy" {
    const samples = [_]f32{ 0.0, -0.0, 0.0078125, 0.125, 0.5, 1.0, 1.5, -3.25, 12.0, -48.0, 224.0, 448.0 };
    for (samples) |v| {
        const e4 = qq.encodeFp8E4M3(v);
        const d4 = qq.decodeFp8E4M3(e4);
        const tol4 = @max(0.01, @abs(v) * 0.15);
        try std.testing.expectApproxEqAbs(v, d4, tol4);

        const e5 = qq.encodeFp8E5M2(v);
        const d5 = qq.decodeFp8E5M2(e5);
        const tol5 = @max(0.01, @abs(v) * 0.28);
        try std.testing.expectApproxEqAbs(v, d5, tol5);
    }
    for ([_]f32{ 0.0, 0.25, -0.5, 1.5, 3.0, -7.0, 14.0, 28.0 }) |v| {
        const c6 = qq.encodeFp6E3M2(v);
        const d6 = qq.decodeFp6E3M2(c6);
        try std.testing.expectApproxEqAbs(v, d6, @max(0.1, @abs(v) * 0.15));
    }
}

test "quick-quant.formats: ALL 27 major formats quantizeRow/dequantizeRow round-trip quality" {
    // Realistic broadband Gaussian-like LLM weight row + heavy outlier channels.
    var x: [512]f32 = undefined;
    var rng: u64 = 0x5153_5155_414e_5431;
    for (0..512) |i| {
        var acc: f32 = 0.0;
        for (0..6) |_| {
            rng = rng *% 6364136223846793005 +% 1442695040888963407;
            const u: f32 = @as(f32, @floatFromInt((rng >> 40) & 0xFFFFFF)) / 16777216.0;
            acc += u - 0.5;
        }
        x[i] = acc * 0.45;
    }
    x[42] = 5.5; // heavy outlier channel to exercise Hadamard/K-quant/FP8 handling
    x[300] = -4.2;

    var buf: [2048]u8 = undefined;
    var deq: [512]f32 = undefined;

    for (qq.QuantFormat.ALL) |fmt| {
        // Verify fromString round-trip on canonical name.
        try std.testing.expectEqual(fmt, qq.QuantFormat.fromString(fmt.name()).?);

        const written = try qq.quantizeRow(fmt, &x, &buf);
        const expected = try qq.serializedBytes(fmt, x.len);
        try std.testing.expectEqual(expected, written);
        try qq.dequantizeRow(fmt, buf[0..written], &deq);
        const m = qq.computeErrorMetrics(&x, &deq);

        // Sanity quality floors per precision tier (handles the 5.5 / -4.2 outlier channels).
        const min_cos: f64 = switch (fmt) {
            .fp16, .bf16, .fp8_e4m3, .fp8_e5m2, .mxfp8_e4m3, .hint8_h256, .mlx_q8_g64, .gguf_q8_0 => 0.995,
            .mxfp6_e3m2, .mlx_q6_g64, .gguf_q6_k, .gguf_q5_k => 0.99,
            .hint4l_g16_h256, .hint4m_g32_h256, .nvfp4, .mlx_q4_g64, .mlx_q4_g32, .gguf_q4_k, .gguf_q4_0, .mxfp4, .awq_int4_g128, .nf4_g64 => 0.95,
            .mlx_q3_g64, .gguf_q3_k => 0.90,
            .mlx_q2_g64, .gguf_q2_k => 0.80,
            .bitnet_i2_s => 0.55,
        };
        try std.testing.expect(m.cosine_sim > min_cos);
    }

    // Verify Hadamard advantage on outlier-heavy row: HINT8 > 40 dB, HINT4L > 18 dB!
    var h8_buf: [1024]u8 = undefined;
    const h8_n = try qq.quantizeRow(.hint8_h256, &x, &h8_buf);
    try qq.dequantizeRow(.hint8_h256, h8_buf[0..h8_n], &deq);
    try std.testing.expect(qq.computeErrorMetrics(&x, &deq).snr_db > 40.0);

    var h4_buf: [512]u8 = undefined;
    const h4_n = try qq.quantizeRow(.hint4l_g16_h256, &x, &h4_buf);
    try qq.dequantizeRow(.hint4l_g16_h256, h4_buf[0..h4_n], &deq);
    try std.testing.expect(qq.computeErrorMetrics(&x, &deq).snr_db > 18.0);
}

test "quick-quant.repack: cross-format conversion (GGUF Q4_K -> HINT4L, FP8 -> NVFP4, AWQ -> MLX Q4)" {
    var x: [256]f32 = undefined;
    for (0..256) |i| x[i] = @sin(@as(f32, @floatFromInt(i)) * 0.19) * 1.2;

    var src_buf: [1024]u8 = undefined;
    var dst_buf: [1024]u8 = undefined;

    // 1. GGUF Q4_K -> HINT4L
    const n1 = try qq.quantizeRow(.gguf_q4_k, &x, &src_buf);
    const r1 = try qq.repackRow(std.testing.allocator, .gguf_q4_k, src_buf[0..n1], .hint4l_g16_h256, &dst_buf, 256);
    try std.testing.expectEqual(@as(usize, 144), r1.bytes_written);
    try std.testing.expect(r1.metrics.cosine_sim > 0.99);

    // 2. FP8 E4M3 -> NVFP4
    const n2 = try qq.quantizeRow(.fp8_e4m3, &x, &src_buf);
    const r2 = try qq.repackRow(std.testing.allocator, .fp8_e4m3, src_buf[0..n2], .nvfp4, &dst_buf, 256);
    try std.testing.expectEqual(@as(usize, 148), r2.bytes_written);
    try std.testing.expect(r2.metrics.cosine_sim > 0.985);

    // 3. AWQ INT4 -> MLX Affine Q4-G64
    const n3 = try qq.quantizeRow(.awq_int4_g128, &x, &src_buf);
    const r3 = try qq.repackRow(std.testing.allocator, .awq_int4_g128, src_buf[0..n3], .mlx_q4_g64, &dst_buf, 256);
    try std.testing.expectEqual(@as(usize, 144), r3.bytes_written);
    try std.testing.expect(r3.metrics.cosine_sim > 0.99);
}

test "quick-quant.converter: BF16 matrix quantizers (Q4-G64 separate buffers & universal QuantizedMatrix)" {
    var bf16_mat: [4 * 256]u16 = undefined;
    for (0..4 * 256) |i| bf16_mat[i] = qs.f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.17));

    var qm = try qq.converter.quantizeBf16MatrixQ4G64(std.testing.allocator, &bf16_mat, 4, 256);
    defer qm.deinit(std.testing.allocator);
    try std.testing.expect(qm.metrics.snr_db > 20.0);

    var qm_nv = try qq.converter.quantizeBf16Matrix(std.testing.allocator, &bf16_mat, 4, 256, .nvfp4);
    defer qm_nv.deinit(std.testing.allocator);
    try std.testing.expect(qm_nv.metrics.cosine_sim > 0.985);

    var qm_q4k = try qq.converter.quantizeBf16Matrix(std.testing.allocator, &bf16_mat, 4, 256, .gguf_q4_k);
    defer qm_q4k.deinit(std.testing.allocator);
    try std.testing.expect(qm_q4k.metrics.cosine_sim > 0.99);
}

test "quick-quant.bit_alloc: upgrades highest marginal loss/byte layer within budget" {
    const opts_low = [_]qq.bit_alloc.BitOption{
        .{ .bits_per_weight = 4.0, .loss = 0.010 },
        .{ .bits_per_weight = 8.0, .loss = 0.008 },
    };
    const opts_high = [_]qq.bit_alloc.BitOption{
        .{ .bits_per_weight = 4.0, .loss = 0.100 },
        .{ .bits_per_weight = 8.0, .loss = 0.010 },
    };
    const layers = [_]qq.LayerSensitivity{
        .{ .layer_id = 0, .num_params = 1000, .options = &opts_low },
        .{ .layer_id = 1, .num_params = 1000, .options = &opts_high },
    };
    const choices = try qq.allocateBitBudget(std.testing.allocator, &layers, 1500);
    defer std.testing.allocator.free(choices);
    try std.testing.expectEqual(@as(usize, 0), choices[0].option_idx);
    try std.testing.expectEqual(@as(usize, 1), choices[1].option_idx);
}

test "quick-quant.edge_cases: AWQ single-sign/constant blocks, subnormal scales, and zero blocks" {
    // 1. AWQ constant positive block (+5.0) & all-positive [10, 11] must reconstruct accurately!
    var awq_const: [128]f32 = @splat(5.0);
    const blk_c = qq.quantizeAwqInt4G128(&awq_const);
    var out_c: [128]f32 = undefined;
    qq.dequantizeAwqInt4G128(blk_c, &out_c);
    for (out_c) |v| try std.testing.expectApproxEqAbs(@as(f32, 5.0), v, 0.2);

    var awq_pos: [128]f32 = undefined;
    for (0..128) |i| awq_pos[i] = 10.0 + @as(f32, @floatFromInt(i)) / 128.0;
    const blk_p = qq.quantizeAwqInt4G128(&awq_pos);
    var out_p: [128]f32 = undefined;
    qq.dequantizeAwqInt4G128(blk_p, &out_p);
    try std.testing.expect(qq.computeErrorMetrics(&awq_pos, &out_p).cosine_sim > 0.995);

    // 2. Subnormal scale & all-zero block must NEVER produce NaN or saturate zeros to max_q!
    var tiny: [256]f32 = @splat(0.0);
    tiny[0] = 1e-37;
    var zeros: [256]f32 = @splat(0.0);
    var buf: [2048]u8 = undefined;
    var deq: [256]f32 = undefined;
    for (qq.QuantFormat.ALL) |fmt| {
        const nt = try qq.quantizeRow(fmt, &tiny, &buf);
        try qq.dequantizeRow(fmt, buf[0..nt], &deq);
        for (deq) |v| {
            try std.testing.expect(std.math.isFinite(v));
            try std.testing.expect(@abs(v) < 1e-30);
        }

        const nz = try qq.quantizeRow(fmt, &zeros, &buf);
        try qq.dequantizeRow(fmt, buf[0..nz], &deq);
        for (deq) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
    }
}
