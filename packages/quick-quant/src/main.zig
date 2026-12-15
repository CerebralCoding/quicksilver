//! `qquant` — Quick-Quant CLI for inspecting safetensors models, listing all 27 major LLM
//! quantization formats, and benchmarking round-trip accuracy across every format.

const std = @import("std");
const qs = @import("quicksilver");
const qq = @import("quick_quant");

const VERSION = "0.2.0";

const USAGE =
    \\qquant (quick-quant) — LLM Weight Quantization, Inspection & Format Conversion CLI
    \\
    \\Usage:
    \\  qquant formats                        List all 27 supported quantization formats & bit-rates
    \\  qquant bench                          Run accuracy/SNR benchmark across all 27 major formats
    \\  qquant inspect <model.safetensors>    Inspect tensors & estimate footprints across formats
    \\  qquant --version                      Print version
    \\
;

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    var arg_list: std.ArrayListUnmanaged([]const u8) = .empty;
    defer arg_list.deinit(gpa);
    var it = try init.minimal.args.iterateAllocator(gpa);
    defer it.deinit();
    while (it.next()) |a| try arg_list.append(gpa, a);

    const args = arg_list.items;
    if (args.len < 2 or std.mem.eql(u8, args[1], "help") or std.mem.eql(u8, args[1], "--help")) {
        std.debug.print("{s}", .{USAGE});
        return;
    }
    if (std.mem.eql(u8, args[1], "--version") or std.mem.eql(u8, args[1], "-V")) {
        std.debug.print("qquant {s} (quick-quant for Quicksilver — {d} formats)\n", .{ VERSION, qq.QuantFormat.ALL.len });
        return;
    }
    if (std.mem.eql(u8, args[1], "formats")) {
        std.debug.print("  {s:<20} {s:<20} {s:>8} {s:>10} {s:>10}\n", .{ "FORMAT", "FAMILY", "BLOCK", "BYTES/BLK", "BITS/WT" });
        for (qq.QuantFormat.ALL) |fmt| {
            std.debug.print("  {s:<20} {s:<20} {d:>8} {d:>10} {d:>10.3}\n", .{
                fmt.name(),
                fmt.family().label(),
                fmt.blockSize(),
                fmt.blockBytes(),
                fmt.bitsPerWeight(),
            });
        }
        return;
    }
    if (std.mem.eql(u8, args[1], "bench")) {
        // Realistic LLM weight row (1024 elements, Gaussian-like + 2 heavy outlier channels).
        var row: [1024]f32 = undefined;
        var s: u64 = 0x5153_5155_414e_5431;
        for (0..1024) |i| {
            // Deterministic Box-Muller-like sum of 6 uniforms centered at 0, sigma ~= 0.35.
            var acc: f32 = 0.0;
            for (0..6) |_| {
                s = s *% 6364136223846793005 +% 1442695040888963407;
                const u: f32 = @as(f32, @floatFromInt((s >> 40) & 0xFFFFFF)) / 16777216.0;
                acc += u - 0.5;
            }
            row[i] = acc * 0.5;
        }
        row[42] = 5.5;
        row[777] = -4.8;

        std.debug.print("  {s:<20} {s:>8} {s:>10} {s:>10} {s:>10} {s:>10}\n", .{ "FORMAT", "BPW", "SNR (dB)", "COS_SIM", "RMSE", "MAX_ABS" });
        var scratch_out: [4096]u8 = undefined;
        var deq: [1024]f32 = undefined;
        for (qq.QuantFormat.ALL) |fmt| {
            const written = try qq.quantizeRow(fmt, &row, &scratch_out);
            try qq.dequantizeRow(fmt, scratch_out[0..written], &deq);
            const m = qq.computeErrorMetrics(&row, &deq);
            std.debug.print("  {s:<20} {d:>8.3} {d:>10.2} {d:>10.6} {d:>10.5} {d:>10.5}\n", .{
                fmt.name(),
                fmt.bitsPerWeight(),
                m.snr_db,
                m.cosine_sim,
                m.rmse,
                m.max_abs,
            });
        }
        return;
    }
    if (std.mem.eql(u8, args[1], "inspect")) {
        if (args.len < 3) {
            std.debug.print("qquant inspect: missing <model.safetensors> path\n", .{});
            std.process.exit(1);
        }
        var st = try qs.SafetensorsFile.open(gpa, args[2]);
        defer st.deinit(null);
        const sum = qq.converter.inspectSafetensors(&st);
        const gib: f64 = 1024.0 * 1024.0 * 1024.0;
        std.debug.print("File: {s}\n", .{args[2]});
        std.debug.print("  Tensors:         {d}\n", .{sum.num_tensors});
        std.debug.print("  Total params:    {d}\n", .{sum.total_params});
        std.debug.print("  Current size:    {d:.3} GiB\n", .{@as(f64, @floatFromInt(sum.current_bytes)) / gib});
        for ([_]qq.QuantFormat{
            .fp8_e4m3,
            .hint8_h256,
            .gguf_q8_0,
            .gguf_q6_k,
            .mxfp6_e3m2,
            .gguf_q5_k,
            .mlx_q4_g64,
            .hint4l_g16_h256,
            .gguf_q4_k,
            .nvfp4,
            .mxfp4,
            .nf4_g64,
            .awq_int4_g128,
            .gguf_q3_k,
            .gguf_q2_k,
            .bitnet_i2_s,
        }) |fmt| {
            std.debug.print("  Est. {s:<16} {d:.3} GiB ({d:.3} bpw)\n", .{
                fmt.name(),
                @as(f64, @floatFromInt(sum.estimateBytes(fmt))) / gib,
                fmt.bitsPerWeight(),
            });
        }
        return;
    }
    std.debug.print("qquant: unknown command '{s}'\n", .{args[1]});
    std.process.exit(1);
}
