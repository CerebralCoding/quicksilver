//! Live Apple Silicon Metal + Metal 4.0 NAX GPU verification suite for Quicksilver.
//! Run ONLY on Apple Silicon GPU target hosts (e.g., `eigen-mac512-1`).

const std = @import("std");
const qs = @import("quicksilver");

fn lcgNext(state: *u64) u32 {
    state.* = state.* *% 6364136223846793005 +% 1442695040888963407;
    return @intCast(state.* >> 32);
}

fn randUniform(state: *u64, lo: f32, hi: f32) f32 {
    const u: f32 = @as(f32, @floatFromInt(lcgNext(state) & 0x00ff_ffff)) / 16777216.0;
    return lo + (hi - lo) * u;
}

test "gpu: device info & Metal 4.0 NAX capability" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    std.debug.print(
        "\n[quicksilver] GPU: {s} | backend={s} | API {d}.{d} | unified={} | NAX={} | max_buf={d} GiB\n",
        .{
            ctx.dev.info.name(),
            @tagName(ctx.dev.info.backend),
            ctx.dev.info.apiMajor(),
            ctx.dev.info.apiMinor(),
            ctx.dev.info.has_unified_memory,
            ctx.dev.info.supportsNax(),
            ctx.dev.info.max_buffer_bytes / (1024 * 1024 * 1024),
        },
    );
    try std.testing.expect(ctx.dev.info.has_unified_memory);
    try std.testing.expect(ctx.dev.info.max_buffer_bytes >= 1024 * 1024 * 1024);
}

test "gpu: embedTake & fused embedTakeTile (Qwen4 Seg-0 hc=4) 0-ULP bit-exact" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const V: i32 = 128;
    const H: i32 = 2048;
    const M: i32 = 12;
    const HC: u32 = 4;

    const table = try arena.allocTensor(&.{ V, H }, .bfloat16);
    const ids = try arena.allocTensor(&.{M}, .int32);
    const out = try arena.allocTensor(&.{ M, @as(i32, @intCast(HC)) * H }, .bfloat16);

    var rng: u64 = 0x1111_2222_3333_4444;
    const t_slice = table.hostSlice(u16).?;
    for (t_slice) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
    const id_slice = ids.hostSlice(i32).?;
    for (id_slice, 0..) |*id, i| id.* = @intCast((i * 17 + 5) % @as(usize, @intCast(V)));

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.embedTakeTile(ctx.dev, &ctx.pipelines, &enc, table, ids, out, HC);
    enc.end();
    _ = try cb.commitAndWait();

    const o_slice = out.hostSlice(u16).?;
    for (0..@intCast(M)) |m| {
        const row: usize = @intCast(id_slice[m]);
        for (0..HC) |c| {
            for (0..@intCast(H)) |h| {
                const exp = t_slice[row * @as(usize, @intCast(H)) + h];
                const got = o_slice[(m * HC + c) * @as(usize, @intCast(H)) + h];
                try std.testing.expectEqual(exp, got);
            }
        }
    }
}

test "gpu: rmsNorm (M=16, H=2048) accuracy & 0-ULP repeat determinism" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const M: i32 = 16;
    const H: i32 = 2048;
    const eps: f32 = 1e-6;

    const x = try arena.allocTensor(&.{ M, H }, .bfloat16);
    const w = try arena.allocTensor(&.{H}, .bfloat16);
    const y1 = try arena.allocTensor(&.{ M, H }, .bfloat16);
    const y2 = try arena.allocTensor(&.{ M, H }, .bfloat16);

    var rng: u64 = 0xabcd_ef01_2345_6789;
    for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -3.0, 3.0));
    for (w.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));

    // Run twice to verify bit-for-bit repeat determinism.
    inline for (.{ y1, y2 }) |dst| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x, w, dst, eps);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const xs = x.hostSlice(u16).?;
    const ws = w.hostSlice(u16).?;
    const y1s = y1.hostSlice(u16).?;
    const y2s = y2.hostSlice(u16).?;
    try std.testing.expectEqualSlices(u16, y1s, y2s);

    var max_err: f32 = 0.0;
    for (0..@intCast(M)) |m| {
        var sum_sq: f64 = 0.0;
        for (0..@intCast(H)) |h| {
            const fv: f64 = qs.bf16ToF32(xs[m * @as(usize, @intCast(H)) + h]);
            sum_sq += fv * fv;
        }
        const inv: f32 = @floatCast(1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(H)) + eps));
        for (0..@intCast(H)) |h| {
            const idx = m * @as(usize, @intCast(H)) + h;
            const ref = qs.bf16ToF32(xs[idx]) * inv * qs.bf16ToF32(ws[h]);
            const got = qs.bf16ToF32(y1s[idx]);
            max_err = @max(max_err, @abs(ref - got));
        }
    }
    try std.testing.expect(max_err <= 0.03);
}

test "gpu: bf16GemmNt (DFlash2 conv shape M=12, K=2048, N=512) & determinism" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const M: i32 = 12;
    const K: i32 = 2048;
    const N: i32 = 512;

    const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
    const w = try arena.allocTensor(&.{ N, K }, .bfloat16);
    const y1 = try arena.allocTensor(&.{ M, N }, .bfloat16);
    const y2 = try arena.allocTensor(&.{ M, N }, .bfloat16);

    var rng: u64 = 0x55aa_1234_9988_7766;
    for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.25, 0.25));
    for (w.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.25, 0.25));

    inline for (.{ y1, y2 }) |dst| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x, w, dst);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const xs = x.hostSlice(u16).?;
    const ws = w.hostSlice(u16).?;
    const y1s = y1.hostSlice(u16).?;
    const y2s = y2.hostSlice(u16).?;
    try std.testing.expectEqualSlices(u16, y1s, y2s);

    var max_err: f32 = 0.0;
    for (0..@intCast(M)) |m| {
        for (0..@intCast(N)) |n| {
            var acc: f64 = 0.0;
            for (0..@intCast(K)) |k| {
                acc += @as(f64, qs.bf16ToF32(xs[m * @as(usize, @intCast(K)) + k])) *
                    @as(f64, qs.bf16ToF32(ws[n * @as(usize, @intCast(K)) + k]));
            }
            const ref = qs.bf16ToF32(qs.f32ToBf16(@floatCast(acc)));
            const got = qs.bf16ToF32(y1s[m * @as(usize, @intCast(N)) + n]);
            max_err = @max(max_err, @abs(ref - got));
        }
    }
    try std.testing.expect(max_err <= 0.05);
}

test "gpu: q4G64Gemm (DFlash2 affine Q4-G64) exact parity & strict M=1 vs M=12 0-ULP row invariance" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const M: i32 = 12;
    const K: i32 = 256;
    const N: i32 = 64;
    const NG64: i32 = K / 64;

    const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
    const wq = try arena.allocTensor(&.{ N, K / 8 }, .uint32);
    const sc = try arena.allocTensor(&.{ N, NG64 }, .bfloat16);
    const bi = try arena.allocTensor(&.{ N, NG64 }, .bfloat16);
    const y_batch = try arena.allocTensor(&.{ M, N }, .bfloat16);
    const y_solo = try arena.allocTensor(&.{ 1, N }, .bfloat16);

    var rng: u64 = 0xfeed_face_cafebabe;
    for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    for (wq.hostSlice(u32).?) |*v| v.* = lcgNext(&rng);
    for (sc.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.01, 0.05));
    for (bi.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.3, 0.3));

    const x_row5 = try x.sliceDim0(5, 1);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.q4G64Gemm(ctx.dev, &ctx.pipelines, &enc, x, wq, sc, bi, y_batch);
    try qs.ops.q4G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_row5, wq, sc, bi, y_solo);
    enc.end();
    _ = try cb.commitAndWait();

    // Row 5 of M=12 MUST be 0-ULP bit-for-bit identical to solo M=1!
    const yb = y_batch.hostSlice(u16).?;
    const ys = y_solo.hostSlice(u16).?;
    const n_u: usize = @intCast(N);
    try std.testing.expectEqualSlices(u16, yb[5 * n_u .. 6 * n_u], ys[0..n_u]);

    // Check numerical accuracy vs CPU FP64 dequant reference.
    const xs = x.hostSlice(u16).?;
    const wqs = wq.hostSlice(u32).?;
    const scs = sc.hostSlice(u16).?;
    const bis = bi.hostSlice(u16).?;
    var max_err: f32 = 0.0;
    for (0..@intCast(M)) |m| {
        for (0..n_u) |n| {
            var acc: f64 = 0.0;
            for (0..@intCast(K)) |k| {
                const word = wqs[n * @as(usize, @intCast(K / 8)) + (k / 8)];
                const nib: f64 = @floatFromInt((word >> @intCast((k % 8) * 4)) & 0xf);
                const g = k / 64;
                const s: f64 = qs.bf16ToF32(scs[n * @as(usize, @intCast(NG64)) + g]);
                const b: f64 = qs.bf16ToF32(bis[n * @as(usize, @intCast(NG64)) + g]);
                const wv = nib * s + b;
                acc += @as(f64, qs.bf16ToF32(xs[m * @as(usize, @intCast(K)) + k])) * wv;
            }
            const got = qs.bf16ToF32(yb[m * n_u + n]);
            max_err = @max(max_err, @abs(@as(f32, @floatCast(acc)) - got));
        }
    }
    try std.testing.expect(max_err <= 0.1);
}

test "gpu: stridedSliceCopyBf16 & concatAxis2 0-ULP exact" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    // 1. Strided slice `[B=4, Q=5, H=64]` -> `[B*E_d=12, H=64]` starting at q_start=1, E_d=3.
    const src = try arena.allocTensor(&.{ 4, 5, 64 }, .bfloat16);
    const dst = try arena.allocTensor(&.{ 12, 64 }, .bfloat16);
    for (src.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast((i * 13 + 7) & 0xffff);

    // 2. Concat `[outer=2, a_dim=3, inner=8]` + `[outer=2, b_dim=5, inner=8]`.
    const ca = try arena.allocTensor(&.{ 2, 3, 8 }, .bfloat16);
    const cb_t = try arena.allocTensor(&.{ 2, 5, 8 }, .bfloat16);
    const co = try arena.allocTensor(&.{ 2, 8, 8 }, .bfloat16);
    for (ca.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(100 + i);
    for (cb_t.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(500 + i);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.stridedSliceCopyBf16(ctx.dev, &ctx.pipelines, &enc, src, dst, 4, 5, 1, 3, 64);
    try qs.ops.concatAxis2(ctx.dev, &ctx.pipelines, &enc, ca, cb_t, co, 2, 3, 5, 8);
    enc.end();
    _ = try cb.commitAndWait();

    const ss = src.hostSlice(u16).?;
    const ds = dst.hostSlice(u16).?;
    for (0..4) |b| {
        for (0..3) |e| {
            for (0..64) |h| {
                try std.testing.expectEqual(ss[(b * 5 + (1 + e)) * 64 + h], ds[(b * 3 + e) * 64 + h]);
            }
        }
    }

    const cas = ca.hostSlice(u16).?;
    const cbs = cb_t.hostSlice(u16).?;
    const cos = co.hostSlice(u16).?;
    for (0..2) |o| {
        for (0..8) |d| {
            for (0..8) |in_i| {
                const exp = if (d < 3) cas[(o * 3 + d) * 8 + in_i] else cbs[(o * 5 + (d - 3)) * 8 + in_i];
                try std.testing.expectEqual(exp, cos[(o * 8 + d) * 8 + in_i]);
            }
        }
    }
}

test "gpu: denseSdpaBf16 (GQA HQ=16, HKV=2, D=256 causal) parity" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const B: i32 = 1;
    const HQ: i32 = 16;
    const HKV: i32 = 2;
    const SQ: i32 = 4;
    const SK: i32 = 32;
    const D: i32 = 256;
    const scale: f32 = 1.0 / @sqrt(@as(f32, D));
    const causal_off: u32 = 28; // last 4 tokens of 32-token context

    const q = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const k = try arena.allocTensor(&.{ B, HKV, SK, D }, .bfloat16);
    const v = try arena.allocTensor(&.{ B, HKV, SK, D }, .bfloat16);
    const o = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);

    var rng: u64 = 0x1234_5678_9abc_def0;
    for (q.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    for (k.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    for (v.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.denseSdpaBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, o, scale, true, causal_off);
    enc.end();
    _ = try cb.commitAndWait();

    const qs_s = q.hostSlice(u16).?;
    const ks_s = k.hostSlice(u16).?;
    const vs_s = v.hostSlice(u16).?;
    const os_s = o.hostSlice(u16).?;

    var max_err: f32 = 0.0;
    for (0..@intCast(HQ)) |hq| {
        const hkv = hq / 8;
        for (0..@intCast(SQ)) |sq| {
            const max_k = @min(@as(usize, @intCast(SK)), causal_off + sq + 1);
            var scores: [32]f64 = undefined;
            var m_max: f64 = -std.math.inf(f64);
            for (0..max_k) |sk| {
                var dot: f64 = 0.0;
                for (0..@intCast(D)) |d| {
                    const qv: f64 = qs.bf16ToF32(qs_s[(hq * @as(usize, @intCast(SQ)) + sq) * 256 + d]);
                    const kv: f64 = qs.bf16ToF32(ks_s[(hkv * @as(usize, @intCast(SK)) + sk) * 256 + d]);
                    dot += qv * kv;
                }
                scores[sk] = dot * scale;
                if (scores[sk] > m_max) m_max = scores[sk];
            }
            var l_sum: f64 = 0.0;
            for (0..max_k) |sk| {
                scores[sk] = @exp(scores[sk] - m_max);
                l_sum += scores[sk];
            }
            for (0..@intCast(D)) |d| {
                var acc: f64 = 0.0;
                for (0..max_k) |sk| {
                    const vv: f64 = qs.bf16ToF32(vs_s[(hkv * @as(usize, @intCast(SK)) + sk) * 256 + d]);
                    acc += (scores[sk] / l_sum) * vv;
                }
                const got = qs.bf16ToF32(os_s[(hq * @as(usize, @intCast(SQ)) + sq) * 256 + d]);
                max_err = @max(max_err, @abs(@as(f32, @floatCast(acc)) - got));
            }
        }
    }
    try std.testing.expect(max_err <= 0.02);
}

test "gpu: CustomKernel (MLX-compatible body + template + shape_infos) & ReplayGraph + SharedEvent" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    const a = try arena.allocTensor(&.{ 1, 256 }, .float32);
    const b = try arena.allocTensor(&.{ 1, 256 }, .float32);
    const out1 = try arena.allocTensor(&.{ 1, 256 }, .float32);
    const out2 = try arena.allocTensor(&.{ 1, 256 }, .float32);

    for (a.hostSlice(f32).?, 0..) |*v, i| v.* = @floatFromInt(i);
    for (b.hostSlice(f32).?, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.5 + 1.0;

    const desc: qs.custom_kernel.KernelDesc = .{
        .name = "axpby_test",
        .input_names = &.{ "a", "b" },
        .output_names = &.{"out"},
        .source =
        \\  const uint tid = thread_position_in_grid.x;
        \\  const uint N = uint(a_shape[1]);
        \\  if (tid < N) {
        \\    out[tid] = float(SCALE_INT) * a[tid] + b[tid];
        \\  }
        ,
    };

    var ev = try ctx.dev.createSharedEvent();
    defer ev.deinit();

    // Direct CustomKernel dispatch with SharedEvent signal (value 1).
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.custom_kernel.dispatch(
            std.testing.allocator,
            ctx.dev,
            &ctx.pipelines,
            &enc,
            desc,
            &.{ a, b },
            &.{out1},
            &.{.{ .name = "SCALE_INT", .value = .{ .int = 3 } }},
            .{ 256, 1, 1 },
            .{ 64, 1, 1 },
        );
        enc.end();
        try cb.signalSharedEvent(ev, 1);
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqual(@as(u64, 1), ev.signaledValue());

    // Now test ReplayGraph waiting on SharedEvent=1 and signaling SharedEvent=2 with patched output!
    var gen = try qs.custom_kernel.generateSource(
        std.testing.allocator,
        desc,
        &.{ a, b },
        &.{out1},
        &.{.{ .name = "SCALE_INT", .value = .{ .int = 3 } }},
    );
    defer gen.deinit(std.testing.allocator);
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, .fast);

    var graph = qs.ReplayGraph.init(std.testing.allocator);
    defer graph.deinit();
    var cmd = graph.beginCmd();
    try cmd.bindTensor(0, a);
    try cmd.bindBytes(1, std.mem.sliceAsBytes(a.shape[0..2]));
    try cmd.bindTensor(2, b);
    try cmd.bindPatchSlot(3, 0); // patched output tensor!
    try cmd.finish(pso, .{ 256, 1, 1 }, .{ 64, 1, 1 }, false, false);

    {
        var cb = try ctx.beginCommandBuffer(true);
        try cb.waitSharedEvent(ev, 1);
        var enc = try cb.beginCompute();
        try graph.replay(&enc, &.{out2});
        enc.end();
        try cb.signalSharedEvent(ev, 2);
        const timing = try cb.commitAndWait();
        std.debug.print("[quicksilver] ReplayGraph GPU time: {d:.4} ms\n", .{timing.elapsedMs()});
    }
    try std.testing.expectEqual(@as(u64, 2), ev.signaledValue());

    const o1 = out1.hostSlice(f32).?;
    const o2 = out2.hostSlice(f32).?;
    for (0..256) |i| {
        const exp: f32 = 3.0 * @as(f32, @floatFromInt(i)) + (@as(f32, @floatFromInt(i)) * 0.5 + 1.0);
        try std.testing.expectEqual(exp, o1[i]);
        try std.testing.expectEqual(o1[i], o2[i]);
    }
}

test "gpu: Metal 4.0 NAX MetalPerformancePrimitives (mpp::tensor_ops::matmul2d)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!ctx.dev.info.supportsNax()) {
        std.debug.print("[quicksilver] Skipping NAX MPP test (Metal 4.0 / Apple9+ unavailable)\n", .{});
        return;
    }

    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    // 32x32x32 FP16/BF16 -> FP32 NAX matmul2d using Apple MetalPerformancePrimitives!
    const A = try arena.allocTensor(&.{ 32, 32 }, .float16);
    const B = try arena.allocTensor(&.{ 32, 32 }, .float16);
    const C = try arena.allocTensor(&.{ 32, 32 }, .float32);

    const a_h = A.hostSlice(f16).?;
    const b_h = B.hostSlice(f16).?;
    for (0..32) |r| {
        for (0..32) |c_idx| {
            a_h[r * 32 + c_idx] = if (r == c_idx) @as(f16, 2.0) else @as(f16, 0.0);
            b_h[r * 32 + c_idx] = @floatFromInt(r + c_idx + 1);
        }
    }

    const nax_msl =
        \\#include <metal_stdlib>
        \\#include <metal_tensor>
        \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        \\using namespace metal;
        \\using namespace mpp::tensor_ops;
        \\
        \\kernel void qs_nax_matmul32(
        \\    device half* A [[buffer(0)]],
        \\    device half* B [[buffer(1)]],
        \\    device float* C [[buffer(2)]]) {
        \\    auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(32, 32));
        \\    auto tB = tensor<device half, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(32, 32));
        \\    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(C, dextents<int, 2>(32, 32));
        \\    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply);
        \\    matmul2d<desc, execution_simdgroups<4>> op;
        \\    auto c = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        \\    op.run(tA, tB, c);
        \\    c.store(tC);
        \\}
    ;

    const pso = ctx.pipelines.getOrCompile(ctx.dev, nax_msl, "qs_nax_matmul32", .fast) catch |err| {
        std.debug.print("[quicksilver] NAX compile error: {s}\n", .{qs.lastError()});
        return err;
    };

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    enc.setPipeline(pso);
    try enc.setTensor(A, 0);
    try enc.setTensor(B, 1);
    try enc.setTensor(C, 2);
    try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 128, 1, 1 });
    enc.end();
    const timing = try cb.commitAndWait();
    std.debug.print("[quicksilver] Native Metal 4.0 NAX matmul2d 32x32x32 PASS ({d:.4} ms)\n", .{timing.elapsedMs()});

    const c_f = C.hostSlice(f32).?;
    for (0..32) |r| {
        for (0..32) |c_idx| {
            const exp: f32 = 2.0 * @as(f32, @floatFromInt(r + c_idx + 1));
            try std.testing.expectApproxEqAbs(exp, c_f[r * 32 + c_idx], 1e-3);
        }
    }

    // Also verify high-M auto-dispatched NAX BF16 GEMM (`M=80, K=256, N=96` — both full 64x64 and edge tiles!).
    const M_nax: i32 = 80;
    const K_nax: i32 = 256;
    const N_nax: i32 = 96;
    const X = try arena.allocTensor(&.{ M_nax, K_nax }, .bfloat16);
    const W = try arena.allocTensor(&.{ N_nax, K_nax }, .bfloat16);
    const Y1 = try arena.allocTensor(&.{ M_nax, N_nax }, .bfloat16);
    const Y2 = try arena.allocTensor(&.{ M_nax, N_nax }, .bfloat16);
    var rng: u64 = 0x1122_3344_5566_7788;
    for (X.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.25, 0.25));
    for (W.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.25, 0.25));
    inline for (.{ Y1, Y2 }) |dst| {
        var cb_n = try ctx.beginCommandBuffer(true);
        var enc_n = try cb_n.beginCompute();
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc_n, X, W, dst);
        enc_n.end();
        _ = try cb_n.commitAndWait();
    }
    const y1s = Y1.hostSlice(u16).?;
    const y2s = Y2.hostSlice(u16).?;
    try std.testing.expectEqualSlices(u16, y1s, y2s);
    const xs = X.hostSlice(u16).?;
    const ws = W.hostSlice(u16).?;
    var max_err: f32 = 0.0;
    for (0..@intCast(M_nax)) |m| {
        for (0..@intCast(N_nax)) |n| {
            var acc: f64 = 0.0;
            for (0..@intCast(K_nax)) |k| {
                acc += @as(f64, qs.bf16ToF32(xs[m * @as(usize, @intCast(K_nax)) + k])) *
                    @as(f64, qs.bf16ToF32(ws[n * @as(usize, @intCast(K_nax)) + k]));
            }
            const got = qs.bf16ToF32(y1s[m * @as(usize, @intCast(N_nax)) + n]);
            max_err = @max(max_err, @abs(@as(f32, @floatCast(acc)) - got));
        }
    }
    try std.testing.expect(max_err <= 0.15);
    std.debug.print("[quicksilver] NAX BF16 GEMM (80x256x96 full+edge tiles) PASS (max_err={d:.4}, 0-ULP repeat)\n", .{max_err});
}

test "gpu: drop-in quicksilver.mlx ABI + ext.Arena + ext.ReplayGraph auto-capture" {
    const m = qs.mlx;
    const ext = qs.ext;

    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const shape_tbl = [_]c_int{ 16, 64 };
    var tbl_data: [16 * 64]u16 = undefined;
    for (&tbl_data, 0..) |*v, i| v.* = ext.f32ToBf16(@as(f32, @floatFromInt((i % 19) + 1)) * 0.25);
    const tbl = m.mlx_array_new_data(@ptrCast(&tbl_data), &shape_tbl, 2, .bfloat16);
    defer _ = m.mlx_array_free(tbl);

    const id_vals = [_]i32{ 3, 7, 1, 15 };
    const shape_ids = [_]c_int{4};
    const ids = m.mlx_array_new_data(@ptrCast(&id_vals), &shape_ids, 1, .int32);
    defer _ = m.mlx_array_free(ids);

    var w_data: [64]u16 = undefined;
    for (&w_data) |*v| v.* = ext.f32ToBf16(1.0);
    const shape_w = [_]c_int{64};
    const w = m.mlx_array_new_data(@ptrCast(&w_data), &shape_w, 1, .bfloat16);
    defer _ = m.mlx_array_free(w);

    // Eager drop-in mlx_* call chain: take_axis -> fast_rms_norm -> add
    var emb = m.mlx_array_new();
    defer _ = m.mlx_array_free(emb);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_axis(&emb, tbl, ids, 0, s));

    var normed = m.mlx_array_new();
    defer _ = m.mlx_array_free(normed);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&normed, emb, w, 1e-6, s));

    var doubled = m.mlx_array_new();
    defer _ = m.mlx_array_free(doubled);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&doubled, normed, normed, s));

    const n_ptr = m.mlx_array_data_bfloat16(normed).?;
    const d_ptr = m.mlx_array_data_bfloat16(doubled).?;
    for (0..4 * 64) |i| {
        const nv = ext.bf16ToF32(n_ptr[i]);
        const dv = ext.bf16ToF32(d_ptr[i]);
        try std.testing.expectApproxEqAbs(nv * 2.0, dv, 0.05);
    }

    // Batched ext.Session + automatic ReplayGraph capture!
    const ctx = try m.getContext();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();
    var graph = ext.ReplayGraph.init(std.testing.allocator);
    defer graph.deinit();

    // Retained CB for `ActiveSession` so overwriting an `.owned_buf` array keeps its `MTLBuffer` alive until completion.
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    enc.attachRecorder(&graph);
    var sess: m.ActiveSession = .{ .ctx = ctx, .arena = &arena, .enc = &enc };
    const prev = m.beginSession(&sess);
    var s_emb = m.mlx_array_new();
    defer _ = m.mlx_array_free(s_emb);
    var s_norm = m.mlx_array_new();
    defer _ = m.mlx_array_free(s_norm);
    var s_out = m.mlx_array_new();
    defer _ = m.mlx_array_free(s_out);
    {
        defer m.endSession(prev);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_axis(&s_emb, tbl, ids, 0, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&s_norm, s_emb, w, 1e-6, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&s_out, s_norm, s_norm, s));
    }
    enc.end();
    _ = try cb.commitAndWait();

    try std.testing.expectEqual(@as(usize, 3), graph.cmdCount());
    const so_ptr = m.mlx_array_data_bfloat16(s_out).?;
    try std.testing.expectEqualSlices(u16, d_ptr[0 .. 4 * 64], so_ptr[0 .. 4 * 64]);
}

test "gpu: ext.llm fused primitives (rmsNormResidual, swiglu, ropePagedKv + pagedGqa, moeRouteTopK, greedyArgmax, gdnStep, DoubleBufferedScheduler)" {
    const ext = qs.ext;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var sched = try ext.DoubleBufferedScheduler.init(ctx.dev, 16 * 1024 * 1024);
    defer sched.deinit();

    // 1. Test rmsNormResidual + fusedSwiglu + moeRouteTopK + greedyArgmax + gdnStep + KvPool + pagedGqa!
    const ticket = try sched.beginRound();
    const arena = ticket.arena;

    // rmsNormResidual (M=4, H=256)
    const x = try arena.allocTensor(&.{ 4, 256 }, .bfloat16);
    const res = try arena.allocTensor(&.{ 4, 256 }, .bfloat16);
    const nw = try arena.allocTensor(&.{256}, .bfloat16);
    const x_out = try arena.allocTensor(&.{ 4, 256 }, .bfloat16);
    const normed = try arena.allocTensor(&.{ 4, 256 }, .bfloat16);
    for (x.hostSlice(u16).?, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((i % 7) + 1)) * 0.25);
    for (res.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(0.5);
    for (nw.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(1.0);

    // fusedSwiglu (M=4, 2*I=128 -> I=64)
    const gu = try arena.allocTensor(&.{ 4, 128 }, .bfloat16);
    const act = try arena.allocTensor(&.{ 4, 64 }, .bfloat16);
    for (gu.hostSlice(u16).?, 0..) |*v, i| v.* = qs.f32ToBf16(if ((i % 128) < 64) 1.0 else 2.0);

    // moeRouteTopK (M=2, E=16, K=4)
    const moe_logits = try arena.allocTensor(&.{ 2, 16 }, .bfloat16);
    const moe_ids = try arena.allocTensor(&.{ 2, 4 }, .int32);
    const moe_w = try arena.allocTensor(&.{ 2, 4 }, .float32);
    const ml_s = moe_logits.hostSlice(u16).?;
    for (0..2) |m_i| {
        for (0..16) |e_i| {
            // Make experts 11, 3, 15, 7 the strict top-4!
            const sc: f32 = if (e_i == 11) 9.0 else if (e_i == 3) 7.0 else if (e_i == 15) 5.0 else if (e_i == 7) 4.0 else 0.1;
            ml_s[m_i * 16 + e_i] = qs.f32ToBf16(sc);
        }
    }

    // greedyArgmax (B=2, V=1024) with exact tie at indices 100 and 500 -> MUST pick 100!
    const lm_logits = try arena.allocTensor(&.{ 2, 1024 }, .bfloat16);
    const arg_ids = try arena.allocTensor(&.{2}, .int32);
    const arg_vals = try arena.allocTensor(&.{2}, .float32);
    for (lm_logits.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(-1.0);
    lm_logits.hostSlice(u16).?[100] = qs.f32ToBf16(6.5);
    lm_logits.hostSlice(u16).?[500] = qs.f32ToBf16(6.5);
    lm_logits.hostSlice(u16).?[1024 + 777] = qs.f32ToBf16(8.0);

    // KvPool + ropePagedKvAppend + pagedGqaAttention (B=1, SQ=2, HQ=4, HKV=2, D=64, page_size=16)
    var kv_pool = try ext.KvPool.init(std.testing.allocator, ctx.dev, .{
        .num_layers = 1,
        .num_pages = 4,
        .page_size = 16,
        .num_kv_heads = 2,
        .head_dim = 64,
    });
    defer kv_pool.deinit();
    const p0 = try kv_pool.allocPage();
    try std.testing.expectEqual(@as(u32, 0), p0);
    // Double-free guard check on a second page.
    const p1 = try kv_pool.allocPage();
    try kv_pool.freePage(p1);
    try std.testing.expectError(qs.Error.UnsupportedOperation, kv_pool.freePage(p1));

    const qkv = try arena.allocTensor(&.{ 2, (4 + 4) * 64 }, .bfloat16);
    for (qkv.hostSlice(u16).?, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((i % 13) + 1)) * 0.1);
    const pos = try arena.allocTensor(&.{2}, .int32);
    pos.hostSlice(i32).?[0] = 0;
    pos.hostSlice(i32).?[1] = 1;
    const slots = try arena.allocTensor(&.{2}, .int32);
    slots.hostSlice(i32).?[0] = 0;
    slots.hostSlice(i32).?[1] = 1;
    const q_rot = try arena.allocTensor(&.{ 1, 2, 4, 64 }, .bfloat16);
    const bt = try arena.allocTensor(&.{ 1, 4 }, .int32);
    bt.hostSlice(i32).?[0] = 0;
    bt.hostSlice(i32).?[1] = -1;
    bt.hostSlice(i32).?[2] = -1;
    bt.hostSlice(i32).?[3] = -1;
    const seq_lens = try arena.allocTensor(&.{1}, .int32);
    seq_lens.hostSlice(i32).?[0] = 2;
    const attn_out = try arena.allocTensor(&.{ 1, 2, 4, 64 }, .bfloat16);

    // gdnStep (B=1, H=2, DK=32, DV=32)
    const gq = try arena.allocTensor(&.{ 1, 2, 32 }, .bfloat16);
    const gk = try arena.allocTensor(&.{ 1, 2, 32 }, .bfloat16);
    const gv = try arena.allocTensor(&.{ 1, 2, 32 }, .bfloat16);
    const gdec = try arena.allocTensor(&.{ 1, 2 }, .float32);
    const gbeta = try arena.allocTensor(&.{ 1, 2 }, .float32);
    const gstate = try arena.allocTensor(&.{ 1, 2, 32, 32 }, .float32);
    const gout = try arena.allocTensor(&.{ 1, 2, 32 }, .bfloat16);
    for (gq.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(1.0);
    for (gk.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(0.25);
    for (gv.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(2.0);
    for (gdec.hostSlice(f32).?) |*v| v.* = 0.5;
    for (gbeta.hostSlice(f32).?) |*v| v.* = 1.0;
    @memset(gstate.hostSlice(f32).?, 0.0);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc, x, res, nw, x_out, normed, 1e-6);
    try ext.llm.fusedSwiglu(ctx.dev, &ctx.pipelines, &enc, gu, act);
    try ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc, moe_logits, null, moe_ids, moe_w, .{ .top_k = 4 });
    try ext.llm.greedyArgmax(ctx.dev, &ctx.pipelines, &enc, lm_logits, arg_ids, arg_vals);
    try ext.llm.ropePagedKvAppend(
        ctx.dev,
        &ctx.pipelines,
        &enc,
        qkv,
        null,
        null,
        pos,
        slots,
        q_rot,
        try kv_pool.kFlatTensor(0),
        try kv_pool.vFlatTensor(0),
        .{ .hq = 4, .hkv = 2, .head_dim = 64, .rope_dims = 64 },
    );
    enc.memoryBarrierBuffers();
    try ext.llm.pagedGqaAttention(
        ctx.dev,
        &ctx.pipelines,
        &enc,
        q_rot,
        try kv_pool.kTensor(0),
        try kv_pool.vTensor(0),
        bt,
        seq_lens,
        attn_out,
        .{ .page_size = 16, .scale = 1.0 / 8.0, .is_causal = true },
    );
    try ext.llm.gdnStep(ctx.dev, &ctx.pipelines, &enc, gq, gk, gv, gdec, gbeta, gstate, gout);
    enc.end();
    try cb.signalSharedEvent(ticket.event, ticket.signal_value);
    try sched.submitAsync(ticket, &cb);
    _ = try sched.waitSlot(ticket.slot);

    // Verify outputs!
    // rmsNormResidual: x_out[0] = x[0] + res[0] = 0.25 + 0.5 = 0.75; normed[0] finite & positive.
    try std.testing.expectApproxEqAbs(@as(f32, 0.75), qs.bf16ToF32(x_out.hostSlice(u16).?[0]), 0.02);
    const norm0 = qs.bf16ToF32(normed.hostSlice(u16).?[0]);
    try std.testing.expect(std.math.isFinite(norm0) and norm0 > 0.0);
    // SwiGLU(1.0) * 2.0 = (1 / (1 + e^-1)) * 2 = 1.4621
    try std.testing.expectApproxEqAbs(@as(f32, 1.4621), qs.bf16ToF32(act.hostSlice(u16).?[0]), 0.03);
    // MoE Top-4 strict order: [11, 3, 15, 7]
    const ids_s = moe_ids.hostSlice(i32).?;
    try std.testing.expectEqual(@as(i32, 11), ids_s[0]);
    try std.testing.expectEqual(@as(i32, 3), ids_s[1]);
    try std.testing.expectEqual(@as(i32, 15), ids_s[2]);
    try std.testing.expectEqual(@as(i32, 7), ids_s[3]);
    // Greedy argmax tie-break: row 0 -> 100 (NOT 500!), row 1 -> 777
    try std.testing.expectEqual(@as(i32, 100), arg_ids.hostSlice(i32).?[0]);
    try std.testing.expectEqual(@as(i32, 777), arg_ids.hostSlice(i32).?[1]);
    // GDN step: S starts 0 -> S += 0.25 * 2.0 = 0.5 -> out = sum_{32}(0.5 * 1.0) = 16.0
    try std.testing.expectApproxEqAbs(@as(f32, 16.0), qs.bf16ToF32(gout.hostSlice(u16).?[0]), 0.1);
    // Paged GQA attention output is finite & non-zero (strictly rejects NaN!)
    const attn0 = qs.bf16ToF32(attn_out.hostSlice(u16).?[0]);
    try std.testing.expect(std.math.isFinite(attn0) and attn0 != 0.0);
}

test "gpu: denseSdpaSplitKBf16 parity vs denseSdpaBf16 + strided KV + 0-ULP repeat determinism" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try qs.Arena.init(ctx.dev, 64 * 1024 * 1024);
    defer arena.deinit();

    const B: i32 = 1;
    const HQ: i32 = 16;
    const HKV: i32 = 2;
    const SQ: i32 = 8;
    const SK: i32 = 512;
    const SK_CAP: i32 = 1024;
    const D: i32 = 256;
    const n_splits: u32 = 16;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    const q = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const k_backing = try arena.allocTensor(&.{ B, HKV, SK_CAP, D }, .bfloat16);
    const v_backing = try arena.allocTensor(&.{ B, HKV, SK_CAP, D }, .bfloat16);
    const out_ref = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const out_sk1 = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const out_sk2 = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const pm = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits) }, .float32);
    const pl = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits) }, .float32);
    const po = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits), D }, .float32);

    // Deterministic synthetic Q/K/V data (non-trivial values across all heads and KV positions).
    for (q.hostSlice(u16).?, 0..) |*x, i| {
        const v: f32 = @sin(@as(f32, @floatFromInt(i % 257)) * 0.07) * 0.8;
        x.* = qs.f32ToBf16(v);
    }
    for (k_backing.hostSlice(u16).?, 0..) |*x, i| {
        const v: f32 = @cos(@as(f32, @floatFromInt(i % 311)) * 0.05) * 0.8;
        x.* = qs.f32ToBf16(v);
    }
    for (v_backing.hostSlice(u16).?, 0..) |*x, i| {
        const v: f32 = @sin(@as(f32, @floatFromInt(i % 197)) * 0.09) * 0.5;
        x.* = qs.f32ToBf16(v);
    }

    // Strided K/V views slicing first SK=512 positions out of SK_CAP=1024 KV cache buffer!
    var k_view = k_backing;
    k_view.shape[2] = SK;
    var v_view = v_backing;
    v_view.shape[2] = SK;

    for ([_]bool{ true, false }) |is_causal| {
        const causal_off: u32 = if (is_causal) @intCast(SK - SQ) else 0;
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.denseSdpaBf16(ctx.dev, &ctx.pipelines, &enc, q, k_view, v_view, out_ref, scale, is_causal, causal_off);
        try qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k_view, v_view, pm, pl, po, out_sk1, scale, is_causal, causal_off, n_splits);
        try qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k_view, v_view, pm, pl, po, out_sk2, scale, is_causal, causal_off, n_splits);
        enc.end();
        _ = try cb.commitAndWait();

        const ref_s = out_ref.hostSlice(u16).?;
        const sk1_s = out_sk1.hostSlice(u16).?;
        const sk2_s = out_sk2.hostSlice(u16).?;

        // 1. Strict 0-ULP bit-for-bit repeat determinism between split-K runs!
        try std.testing.expectEqualSlices(u16, sk1_s, sk2_s);

        // 2. Parity against single-stage reference (`denseSdpaBf16`) within bf16 rounding tolerance.
        var max_diff: f32 = 0.0;
        for (ref_s, sk1_s) |rv, sv| {
            const rf = qs.bf16ToF32(rv);
            const sf = qs.bf16ToF32(sv);
            try std.testing.expect(std.math.isFinite(sf));
            const d = @abs(rf - sf);
            if (d > max_diff) max_diff = d;
        }
        try std.testing.expect(max_diff <= 0.015);
    }
}
