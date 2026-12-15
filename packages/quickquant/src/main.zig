//! `qquant` — Quickquant CLI for the Quicksilver Ecosystem (`quicksilver-ai/quicksilver`).
//!
//! Commands:
//! - `qquant formats`                                         List all 27 supported formats & bit-rates
//! - `qquant recipes`                                         List all 9 built-in production recipes
//! - `qquant bench`                                           Accuracy/SNR benchmark across all 27 formats
//! - `qquant inspect <model.safetensors|model.gguf>`          Inspect tensors & estimate footprints
//! - `qquant plan <model.safetensors> [--recipe <name>]`      Print JSON mixed-precision quantization plan
//! - `qquant convert <in.safetensors> <out.safetensors|out.gguf> [--format <f> | --recipe <r>]`
//! - `qquant eval-kld <ref.f32> <quant.f32> --vocab <V>`      Evaluate KLD/JSD/top-1/top-5 on logit dumps

const std = @import("std");
const qs = @import("quicksilver");
const qq = @import("quickquant");

const VERSION = "0.2.0";

const USAGE =
    \\qquant (quickquant) — Complete LLM Quantization, Calibration, Conversion & KLD CLI
    \\
    \\Usage:
    \\  qquant formats                                           List all 27 quantization formats
    \\  qquant recipes                                           List all 9 built-in mixed-precision recipes
    \\  qquant bench                                             Benchmark all 27 formats on LLM weights
    \\  qquant inspect <model.safetensors|model.gguf>            Inspect tensors & estimate footprints
    \\  qquant plan <model.safetensors> [--recipe <name>]        Emit JSON mixed-precision quantization plan
    \\  qquant convert <in.safetensors> <out.safetensors|.gguf>  Convert model (--format <fmt> | --recipe <name>)
    \\  qquant eval-kld <ref_f32.bin> <quant_f32.bin> --vocab V  Compute KLD, JSD, top-1 & top-5 agreement
    \\  qquant --version                                         Print version
    \\
;

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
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
    const cmd = args[1];

    if (std.mem.eql(u8, cmd, "--version") or std.mem.eql(u8, cmd, "-V")) {
        std.debug.print("qquant {s} (quickquant for Quicksilver — {d} formats, {d} recipes)\n", .{
            VERSION,
            qq.QuantFormat.ALL.len,
            qq.recipes.ALL_RECIPES.len,
        });
        return;
    }

    if (std.mem.eql(u8, cmd, "formats")) {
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

    if (std.mem.eql(u8, cmd, "recipes")) {
        std.debug.print("  {s:<18} {s:<18} {s}\n", .{ "RECIPE", "DEFAULT", "DESCRIPTION" });
        for (qq.recipes.ALL_RECIPES) |r| {
            std.debug.print("  {s:<18} {s:<18} {s}\n", .{ r.name, r.default_format.name(), r.description });
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "bench")) {
        var row: [1024]f32 = undefined;
        var s: u64 = 0x5153_5155_414e_5431;
        for (0..1024) |i| {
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

    if (std.mem.eql(u8, cmd, "inspect")) {
        if (args.len < 3) {
            std.debug.print("qquant inspect: missing <model.safetensors|model.gguf> path\n", .{});
            std.process.exit(1);
        }
        const path = args[2];
        const gib: f64 = 1024.0 * 1024.0 * 1024.0;
        if (std.mem.endsWith(u8, path, ".gguf")) {
            var gf = try qq.GgufFile.open(gpa, path);
            defer gf.deinit();
            std.debug.print("GGUF File: {s}\n", .{path});
            std.debug.print("  Version:         v{d}\n", .{gf.version});
            std.debug.print("  Metadata KVs:    {d}\n", .{gf.metadataCount()});
            std.debug.print("  Tensors:         {d}\n", .{gf.tensorCount()});
            if (gf.getMetadataString("general.name")) |gn| {
                std.debug.print("  Model Name:      {s}\n", .{gn});
            }
            return;
        }
        var st = try qs.SafetensorsFile.open(gpa, path);
        defer st.deinit(null);
        const sum = qq.converter.inspectSafetensors(&st);
        std.debug.print("Safetensors File: {s}\n", .{path});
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

    if (std.mem.eql(u8, cmd, "plan")) {
        if (args.len < 3) {
            std.debug.print("qquant plan: missing <model.safetensors> path\n", .{});
            std.process.exit(1);
        }
        var recipe_name: []const u8 = "hint4l-rp";
        var i: usize = 3;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--recipe") and i + 1 < args.len) {
                i += 1;
                recipe_name = args[i];
            }
        }
        const recipe = qq.builtinRecipe(recipe_name) orelse {
            std.debug.print("qquant plan: unknown recipe '{s}'\n", .{recipe_name});
            std.process.exit(1);
        };
        var st = try qs.SafetensorsFile.open(gpa, args[2]);
        defer st.deinit(null);
        const entries = try qq.converter.buildRecipePlan(gpa, &st, recipe);
        defer gpa.free(entries);
        const json = try qq.serializePlanJson(gpa, recipe.name, entries);
        defer gpa.free(json);
        std.debug.print("{s}\n", .{json});
        return;
    }

    if (std.mem.eql(u8, cmd, "convert")) {
        if (args.len < 4) {
            std.debug.print("qquant convert: usage: qquant convert <in.safetensors> <out.safetensors|.gguf> [--format <f> | --recipe <r>]\n", .{});
            std.process.exit(1);
        }
        const in_path = args[2];
        const out_path = args[3];
        var fmt_opt: ?qq.QuantFormat = null;
        var recipe_opt: ?qq.QuantRecipe = null;
        var i: usize = 4;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--format") and i + 1 < args.len) {
                i += 1;
                fmt_opt = qq.QuantFormat.fromString(args[i]) orelse {
                    std.debug.print("qquant convert: unknown format '{s}'\n", .{args[i]});
                    std.process.exit(1);
                };
            } else if (std.mem.eql(u8, args[i], "--recipe") and i + 1 < args.len) {
                i += 1;
                recipe_opt = qq.builtinRecipe(args[i]) orelse {
                    std.debug.print("qquant convert: unknown recipe '{s}'\n", .{args[i]});
                    std.process.exit(1);
                };
            }
        }
        var st = try qs.SafetensorsFile.open(gpa, in_path);
        defer st.deinit(null);

        if (std.mem.endsWith(u8, out_path, ".gguf")) {
            const target_fmt = fmt_opt orelse .gguf_q4_k;
            const res = try qq.converter.convertSafetensorsToGgufBytes(gpa, &st, target_fmt, in_path);
            defer gpa.free(res.bytes);
            try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = res.bytes });
            std.debug.print("qquant convert (GGUF {s}): {d} quantized, {d} copied, {d} -> {d} bytes, avg SNR={d:.2} dB\n", .{
                target_fmt.name(),
                res.report.tensors_converted,
                res.report.tensors_copied,
                res.report.src_bytes,
                res.report.dst_bytes,
                res.report.avg_snr_db,
            });
        } else {
            const res = try qq.converter.convertSafetensorsBytes(gpa, &st, recipe_opt, fmt_opt);
            defer gpa.free(res.bytes);
            try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = res.bytes });
            std.debug.print("qquant convert (Safetensors): {d} quantized, {d} copied, {d} -> {d} bytes, avg SNR={d:.2} dB\n", .{
                res.report.tensors_converted,
                res.report.tensors_copied,
                res.report.src_bytes,
                res.report.dst_bytes,
                res.report.avg_snr_db,
            });
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "eval-kld")) {
        if (args.len < 6) {
            std.debug.print("qquant eval-kld: usage: qquant eval-kld <ref_f32.bin> <quant_f32.bin> --vocab <V>\n", .{});
            std.process.exit(1);
        }
        var vocab: usize = 0;
        var i: usize = 4;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--vocab") and i + 1 < args.len) {
                i += 1;
                vocab = try std.fmt.parseInt(usize, args[i], 10);
            }
        }
        if (vocab == 0) {
            std.debug.print("qquant eval-kld: --vocab must be > 0\n", .{});
            std.process.exit(1);
        }
        const ref_raw = try std.Io.Dir.cwd().readFileAlloc(io, args[2], gpa, .limited(512 * 1024 * 1024));
        defer gpa.free(ref_raw);
        const q_raw = try std.Io.Dir.cwd().readFileAlloc(io, args[3], gpa, .limited(512 * 1024 * 1024));
        defer gpa.free(q_raw);
        if (ref_raw.len != q_raw.len or (ref_raw.len % 4) != 0) return error.InvalidShape;
        const n_f32 = ref_raw.len / 4;
        const ref_f = try gpa.alloc(f32, n_f32);
        defer gpa.free(ref_f);
        const q_f = try gpa.alloc(f32, n_f32);
        defer gpa.free(q_f);
        for (0..n_f32) |j| {
            ref_f[j] = @bitCast(std.mem.readInt(u32, ref_raw[j * 4 ..][0..4], .little));
            q_f[j] = @bitCast(std.mem.readInt(u32, q_raw[j * 4 ..][0..4], .little));
        }
        const summary = try qq.evalLogitKld(gpa, ref_f, q_f, vocab);
        std.debug.print("KLD Eval ({d} tokens, vocab={d}): mean_kld={d:.6} p95_kld={d:.6} max_kld={d:.6} mean_jsd={d:.6} top1={d:.2}% top5={d:.2}%\n", .{
            summary.num_tokens,
            vocab,
            summary.mean_kld,
            summary.p95_kld,
            summary.max_kld,
            summary.mean_jsd,
            summary.top1_agree * 100.0,
            summary.top5_agree * 100.0,
        });
        return;
    }

    std.debug.print("qquant: unknown command '{s}'\n", .{cmd});
    std.process.exit(1);
}
