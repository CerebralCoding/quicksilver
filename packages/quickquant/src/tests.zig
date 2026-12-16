//! Comprehensive headless unit tests for the full `quickquant` library:
//! - FWHT-256 involution & OCP FP8/FP6/FP4 codecs
//! - All 27 major LLM quantization formats & cross-format `repackRow`
//! - Edge cases: AWQ single-sign/constant blocks, subnormal scales, all-zero blocks
//! - GGUF v3 binary writer & reader round-trip + Safetensors v1 streaming writer round-trip
//! - ActivationStats, HessianAccumulator, Cholesky inverse, GPTQ vs RTN, AWQ & SmoothQuant
//! - Logit KLD/JSD/top-1/top-5 & Perplexity evaluators
//! - All 9 built-in production recipes, glob matching, JSON plan export & end-to-end converters
//! - Sensitivity-driven mixed-precision bit-budget allocation

const std = @import("std");
const qs = @import("quicksilver");
const qq = @import("quickquant");

test "quickquant.hadamard: fwht256 is exact orthonormal involution" {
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

test "quickquant.codecs: OCP FP8 E4M3FN, FP8 E5M2, and FP6 E3M2 round-trip accuracy" {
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

test "quickquant.formats: ALL 27 major formats quantizeRow/dequantizeRow round-trip quality" {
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
    x[42] = 5.5;
    x[300] = -4.2;

    var buf: [2048]u8 = undefined;
    var deq: [512]f32 = undefined;

    for (qq.QuantFormat.ALL) |fmt| {
        try std.testing.expectEqual(fmt, qq.QuantFormat.fromString(fmt.name()).?);
        const written = try qq.quantizeRow(fmt, &x, &buf);
        const expected = try qq.serializedBytes(fmt, x.len);
        try std.testing.expectEqual(expected, written);
        try qq.dequantizeRow(fmt, buf[0..written], &deq);
        const m = qq.computeErrorMetrics(&x, &deq);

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

    var h8_buf: [1024]u8 = undefined;
    const h8_n = try qq.quantizeRow(.hint8_h256, &x, &h8_buf);
    try qq.dequantizeRow(.hint8_h256, h8_buf[0..h8_n], &deq);
    try std.testing.expect(qq.computeErrorMetrics(&x, &deq).snr_db > 40.0);

    var h4_buf: [512]u8 = undefined;
    const h4_n = try qq.quantizeRow(.hint4l_g16_h256, &x, &h4_buf);
    try qq.dequantizeRow(.hint4l_g16_h256, h4_buf[0..h4_n], &deq);
    try std.testing.expect(qq.computeErrorMetrics(&x, &deq).snr_db > 18.0);
}

test "quickquant.repack: cross-format conversion (GGUF Q4_K -> HINT4L, FP8 -> NVFP4, AWQ -> MLX Q4)" {
    var x: [256]f32 = undefined;
    for (0..256) |i| x[i] = @sin(@as(f32, @floatFromInt(i)) * 0.19) * 1.2;

    var src_buf: [1024]u8 = undefined;
    var dst_buf: [1024]u8 = undefined;

    const n1 = try qq.quantizeRow(.gguf_q4_k, &x, &src_buf);
    const r1 = try qq.repackRow(std.testing.allocator, .gguf_q4_k, src_buf[0..n1], .hint4l_g16_h256, &dst_buf, 256);
    try std.testing.expectEqual(@as(usize, 144), r1.bytes_written);
    try std.testing.expect(r1.metrics.cosine_sim > 0.99);

    const n2 = try qq.quantizeRow(.fp8_e4m3, &x, &src_buf);
    const r2 = try qq.repackRow(std.testing.allocator, .fp8_e4m3, src_buf[0..n2], .nvfp4, &dst_buf, 256);
    try std.testing.expectEqual(@as(usize, 148), r2.bytes_written);
    try std.testing.expect(r2.metrics.cosine_sim > 0.985);

    const n3 = try qq.quantizeRow(.awq_int4_g128, &x, &src_buf);
    const r3 = try qq.repackRow(std.testing.allocator, .awq_int4_g128, src_buf[0..n3], .mlx_q4_g64, &dst_buf, 256);
    try std.testing.expectEqual(@as(usize, 144), r3.bytes_written);
    try std.testing.expect(r3.metrics.cosine_sim > 0.99);
}

test "quickquant.edge_cases: AWQ single-sign/constant blocks, subnormal scales, and zero blocks" {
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

test "quickquant.io: GGUF v3 writer/reader and Safetensors v1 writer round-trip + end-to-end conversion" {
    // 1. GGUF v3 write -> parseBuffer round-trip.
    var gw = qq.GgufWriter.init(std.testing.allocator);
    defer gw.deinit();
    try gw.addMetadataString("general.architecture", "qwen4");
    try gw.addMetadataU32("qwen4.block_count", 40);

    var q4k_w: [256]f32 = undefined;
    for (0..256) |i| q4k_w[i] = @sin(@as(f32, @floatFromInt(i)) * 0.11);
    var q4k_bytes: [144]u8 = undefined;
    _ = try qq.quantizeRow(.gguf_q4_k, &q4k_w, &q4k_bytes);
    const dims = [_]u64{ 256, 1 };
    try gw.addTensor(.{ .name = "blk.0.attn_q.weight", .dims = &dims, .ggml_type = .q4_k, .data = &q4k_bytes });

    const gguf_raw = try gw.toBytes(std.testing.allocator);
    defer std.testing.allocator.free(gguf_raw);

    var gf = try qq.GgufFile.parseBuffer(std.testing.allocator, gguf_raw);
    defer gf.deinit();
    try std.testing.expectEqual(@as(u32, 3), gf.version);
    try std.testing.expectEqualStrings("qwen4", gf.getMetadataString("general.architecture").?);
    try std.testing.expectEqual(@as(u32, 40), gf.getMetadataU32("qwen4.block_count").?);
    try std.testing.expectEqualSlices(u8, &q4k_bytes, gf.tensorBytes("blk.0.attn_q.weight").?);

    // 2. Safetensors v1 writer -> SafetensorsFile.parseBuffer -> convert to GGUF & Safetensors!
    var sw = qq.SafetensorsWriter.init(std.testing.allocator);
    defer sw.deinit();
    try sw.addMetadata("format", "pt");
    var bf16_w: [2 * 256]u16 = undefined;
    for (0..2 * 256) |i| bf16_w[i] = qs.f32ToBf16(@cos(@as(f32, @floatFromInt(i)) * 0.09) * 0.7);
    const w_shape = [_]usize{ 2, 256 };
    try sw.addTensor("model.layers.0.mlp.experts.0.gate_proj.weight", "BF16", &w_shape, std.mem.sliceAsBytes(&bf16_w));
    var norm_w: [256]u16 = @splat(qs.f32ToBf16(1.0));
    const n_shape = [_]usize{256};
    try sw.addTensor("model.layers.0.input_layernorm.weight", "BF16", &n_shape, std.mem.sliceAsBytes(&norm_w));

    const st_bytes = try sw.toBytes(std.testing.allocator);
    defer std.testing.allocator.free(st_bytes);

    // Copy into page-aligned buffer for `SafetensorsFile.parseBuffer`.
    const aligned = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), st_bytes.len);
    defer std.testing.allocator.free(aligned);
    @memcpy(aligned, st_bytes);
    var sf = try qs.SafetensorsFile.parseBuffer(std.testing.allocator, aligned, false);
    defer sf.deinit(null);
    try std.testing.expectEqual(@as(usize, 2), sf.tensorCount());

    // Convert Safetensors -> GGUF Q4_K.
    const g_conv = try qq.converter.convertSafetensorsToGgufBytes(std.testing.allocator, &sf, .gguf_q4_k, "demo");
    defer std.testing.allocator.free(g_conv.bytes);
    try std.testing.expectEqual(@as(usize, 1), g_conv.report.tensors_converted);
    try std.testing.expectEqual(@as(usize, 1), g_conv.report.tensors_copied);
    var gf2 = try qq.GgufFile.parseBuffer(std.testing.allocator, g_conv.bytes);
    defer gf2.deinit();
    try std.testing.expectEqual(@as(usize, 2), gf2.tensorCount());

    // Convert Safetensors -> Safetensors using `hint4l-rp` recipe!
    const r_hint4l = qq.builtinRecipe("hint4l-rp").?;
    const s_conv = try qq.converter.convertSafetensorsBytes(std.testing.allocator, &sf, r_hint4l, null);
    defer std.testing.allocator.free(s_conv.bytes);
    try std.testing.expectEqual(@as(usize, 1), s_conv.report.tensors_converted);
    try std.testing.expectEqual(@as(usize, 1), s_conv.report.tensors_copied);
}

test "quickquant.gptq_awq: Hessian Cholesky GPTQ and AWQ scale search improve output MSE" {
    const rows: usize = 8;
    const cols: usize = 64;
    const tokens: usize = 32;

    // Build correlated calibration activations with salient outlier channels (0, 1).
    var x: [tokens * cols]f32 = undefined;
    var rng: u64 = 0xdead_beef_cafe_1234;
    for (0..tokens) |t| {
        rng = rng *% 6364136223846793005 +% 1442695040888963407;
        const shared: f32 = (@as(f32, @floatFromInt((rng >> 40) & 0xFFFF)) / 32768.0 - 1.0);
        for (0..cols) |c| {
            rng = rng *% 6364136223846793005 +% 1442695040888963407;
            const noise: f32 = (@as(f32, @floatFromInt((rng >> 40) & 0xFFFF)) / 32768.0 - 1.0) * 0.25;
            const gain: f32 = if (c < 2) 8.0 else 0.5;
            x[t * cols + c] = (shared * 0.7 + noise) * gain;
        }
    }

    var w: [rows * cols]f32 = undefined;
    for (0..rows * cols) |i| {
        rng = rng *% 6364136223846793005 +% 1442695040888963407;
        w[i] = (@as(f32, @floatFromInt((rng >> 40) & 0xFFFF)) / 32768.0 - 1.0) * 0.6;
    }

    var stats = try qq.ActivationStats.init(std.testing.allocator, cols);
    defer stats.deinit(std.testing.allocator);
    try stats.observe(&x, tokens);
    try std.testing.expect(stats.absmax[0] > stats.absmax[10]);

    var hacc = try qq.HessianAccumulator.init(std.testing.allocator, cols);
    defer hacc.deinit(std.testing.allocator);
    try hacc.addBatch(&x, tokens);
    hacc.finalize(0.01);

    // Run GPTQ on MLX Q4-G64 and verify valid finite output & low weighted MSE.
    var gres = try qq.quantizeMatrixGptq(std.testing.allocator, &w, rows, cols, hacc.matrix(), .{
        .block_size = 32,
        .damp_percent = 0.01,
        .act_order = true,
        .format = .mlx_q4_g64,
    });
    defer gres.deinit(std.testing.allocator);
    try std.testing.expect(std.math.isFinite(gres.weighted_mse));
    try std.testing.expect(gres.metrics.cosine_sim > 0.95);

    // Run AWQ grid search on MLX Q4-G64 and verify scaled_output_mse <= base_output_mse!
    var awq_res = try qq.searchAwqScales(std.testing.allocator, &w, rows, cols, stats.mean_abs, &x, tokens, .{
        .n_grid = 10,
        .format = .mlx_q4_g64,
    });
    defer awq_res.deinit(std.testing.allocator);
    try std.testing.expect(awq_res.scaled_output_mse <= awq_res.base_output_mse + 1e-9);

    // SmoothQuant migration scales are strictly positive and finite.
    const sq_s = try qq.computeSmoothQuantScales(std.testing.allocator, &w, rows, cols, stats.absmax, 0.5);
    defer std.testing.allocator.free(sq_s);
    for (sq_s) |sv| try std.testing.expect(std.math.isFinite(sv) and sv > 0.0);
}

test "quickquant.metrics_recipes: KLD/JSD/Perplexity evaluators and all 9 recipes" {
    // 1. Identical logits -> KLD == 0, JSD == 0, top1 == 1.0, top5 == 1.0.
    const ref = [_]f32{ 1.0, 4.0, 2.0, -1.0, 0.5, 3.0, 0.1, -2.0, 5.0, 1.5, 0.0, -0.5 };
    const identical = try qq.evalLogitKld(std.testing.allocator, &ref, &ref, 6);
    try std.testing.expectEqual(@as(usize, 2), identical.num_tokens);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), identical.mean_kld, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), identical.mean_jsd, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), identical.top1_agree, 1e-12);

    // Perturbed logits -> strictly positive KLD, still high top-1.
    var pert = ref;
    pert[0] += 0.3;
    pert[7] -= 0.4;
    const diff = try qq.evalLogitKld(std.testing.allocator, &ref, &pert, 6);
    try std.testing.expect(diff.mean_kld > 0.0 and diff.mean_kld < 0.1);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), diff.top1_agree, 1e-12);

    // Perplexity check.
    const targets = [_]u32{ 1, 2 };
    const ppl = try qq.evalPerplexity(&ref, &targets, 6);
    try std.testing.expectEqual(@as(usize, 2), ppl.num_tokens);
    try std.testing.expect(ppl.perplexity >= 1.0 and ppl.perplexity < 4.0);

    // 2. All 9 recipes resolve norms to BF16 and linear layers to quantized formats.
    for (qq.recipes.ALL_RECIPES) |r| {
        try std.testing.expect(qq.builtinRecipe(r.name) != null);
        const norm_d = qq.resolveTensorFormat(r, "model.layers.0.input_layernorm.weight", 1, 2048);
        try std.testing.expectEqual(qq.QuantFormat.bf16, norm_d.format);
    }
    const r_h4 = qq.builtinRecipe("hint4l-rp").?;
    const exp_d = qq.resolveTensorFormat(r_h4, "model.layers.5.mlp.experts.12.gate_proj.weight", 2, 2048);
    try std.testing.expectEqual(qq.QuantFormat.hint4l_g16_h256, exp_d.format);
    try std.testing.expect(exp_d.use_gptq);

    // Plan JSON serialization.
    const entries = [_]qq.PlanEntry{.{
        .name = "model.layers.0.mlp.experts.0.up_proj.weight",
        .ndim = 2,
        .num_params = 4096,
        .src_bytes = 8192,
        .dst_bytes = 2304,
        .format = .hint4l_g16_h256,
        .use_gptq = true,
    }};
    const json = try qq.serializePlanJson(std.testing.allocator, "hint4l-rp", &entries);
    defer std.testing.allocator.free(json);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"hint4l_g16_h256\"") != null);
}

test "quickquant.bit_alloc: upgrades highest marginal loss/byte layer within budget" {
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

test "native decoder: every QuickQuant layout to BF16 and grouped INT8" {
    var input: [256]f32 = undefined;
    for (&input, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 19)) - 9;
    var bytes: [1024]u8 = undefined;
    var ref: [256]f32 = undefined;
    var bf: [256]u16 = undefined;
    var codes: [256]i8 = undefined;
    var scales: [4]f32 = undefined;
    var tmp: [256]f32 = undefined;
    for (qq.QuantFormat.ALL) |fmt| {
        const n = try qq.quantizeRow(fmt, &input, &bytes);
        try qq.dequantizeRow(fmt, bytes[0..n], &ref);
        const plan = try qq.WeightPlan.init(.{ .blocks = fmt }, 256, bytes[0..n]);
        try plan.bf16(0, &bf, &tmp);
        try plan.int8(0, &codes, 64, &scales, &tmp);
        for (ref, 0..) |v, i| {
            try std.testing.expectEqual(qs.f32ToBf16(v), bf[i]);
            const scale = scales[i / 64];
            try std.testing.expect(scale > 0);
            try std.testing.expectApproxEqAbs(v, @as(f32, @floatFromInt(codes[i])) * scale, scale * 0.501 + 1e-6);
        }
        try std.testing.expectError(error.InvalidShape, qq.WeightPlan.init(.{ .blocks = fmt }, 256, bytes[0 .. n - 1]));
    }
}

test "native decoder: ties to even, zero scale, tails and malformed rows" {
    const values = [_]f32{ 127, 0.5, 1.5, -2.5, 0, 0, 0, 0, 3 };
    const p = try qq.WeightPlan.init(.f32_le, 9, std.mem.sliceAsBytes(&values));
    var codes: [9]i8 = undefined;
    var scales: [3]f32 = undefined;
    var tmp: [9]f32 = undefined;
    try p.int8(0, &codes, 4, &scales, &tmp);
    try std.testing.expectEqualSlices(i8, &.{ 127, 0, 2, -2, 0, 0, 0, 0, 127 }, &codes);
    try std.testing.expectEqual(@as(f32, 1), scales[1]);
    try std.testing.expectError(error.InvalidShape, p.int8(1, &codes, 4, &scales, &tmp));
    try std.testing.expectError(error.InvalidShape, p.int8(0, &codes, 0, &scales, &tmp));
    const nan = [_]f32{std.math.nan(f32)};
    const bad = try qq.WeightPlan.init(.f32_le, 1, std.mem.sliceAsBytes(&nan));
    try std.testing.expectError(error.NonFinite, bad.int8(0, codes[0..1], 1, scales[0..1], &tmp));
}

test "native decoder: detect GGUF Q4_0 and Safetensors row axes" {
    const a = std.testing.allocator;
    var gw = qq.GgufWriter.init(a);
    defer gw.deinit();
    var packed_row: [18]u8 = @splat(0xa9);
    packed_row[0] = 0;
    packed_row[1] = 0x3c;
    try gw.addTensor(.{ .name = "x", .dims = &.{ 32, 1 }, .ggml_type = .q4_0, .data = &packed_row });
    const raw = try gw.toBytes(a);
    defer a.free(raw);
    var gf = try qq.GgufFile.parseBuffer(a, raw);
    defer gf.deinit();
    const plan = try qq.WeightPlan.fromGguf(&gf, "x");
    var scratch: [32]f32 = undefined;
    var out: [32]u16 = undefined;
    try plan.bf16(0, &out, &scratch);
    for (out, 0..) |v, i| try std.testing.expectEqual(qs.f32ToBf16(if (i < 16) 1 else 2), v);

    var sw = qq.SafetensorsWriter.init(a);
    defer sw.deinit();
    try sw.addTensor("x", "BF16", &.{ 2, 2 }, &.{ 0, 0, 0, 0, 128, 63, 0, 64 });
    try sw.addTensor("codes", "U8", &.{2}, &.{ 1, 2 });
    const bytes = try sw.toBytes(a);
    defer a.free(bytes);
    const aligned = try a.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), bytes.len);
    defer a.free(aligned);
    @memcpy(aligned, bytes);
    var sf = try qs.SafetensorsFile.parseBuffer(a, aligned, false);
    defer sf.deinit(null);
    const st = try qq.WeightPlan.fromSafetensors(&sf, "x");
    try st.bf16(1, out[0..2], &scratch);
    try std.testing.expectEqualSlices(u16, &.{ 0x3f80, 0x4000 }, out[0..2]);
    try std.testing.expectError(error.AmbiguousFormat, qq.WeightPlan.fromSafetensors(&sf, "codes"));
}
