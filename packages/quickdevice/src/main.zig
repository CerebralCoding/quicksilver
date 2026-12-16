//! `quickdevice` CLI — Probe, initialize, inspect, declare, and recipe-check device profiles.
//!
//! Subcommands:
//!   quickdevice probe   [--json|--yaml] [--no-overlay] [--no-metal]
//!   quickdevice init    [--out quickdevice.yaml] [--force] [--no-metal]
//!   quickdevice show    [--file <path>] [--json|--yaml] [--no-metal]
//!   quickdevice check   --recipe <file>... [--file <device.yaml>] [--json] [--no-metal]
//!   quickdevice declare [--file quickdevice.yaml] [--tag <t>]... [--feature <f>]...
//!                       [--endpoint <e>]... [--override <k=v>]... [--name <n>]
//!                       [--device-id <id>] [--chip <c>] [--gpu-family <gf>]
//!                       [--vram-gb <n>] [--gpu-cores <n>] [--no-metal]

const std = @import("std");
const qd = @import("quickdevice");

const VERSION = "0.1.0";

const USAGE =
    \\quickdevice — Hardware capability probe, profile declaration & recipe matcher for Quicksilver
    \\
    \\Usage:
    \\  quickdevice probe   [--json|--yaml] [--no-overlay] [--no-metal]
    \\                      Probe local hardware (with optional ~/.quickdevice/device.yaml & ./quickdevice.yaml overlays)
    \\  quickdevice init    [--out <path>] [--force] [--no-metal]
    \\                      Probe hardware and write a quickdevice.yaml profile (default: quickdevice.yaml)
    \\  quickdevice show    [--file <path>] [--json|--yaml] [--no-metal]
    \\                      Display the active device profile (from --file or probed + declared overlays)
    \\  quickdevice check   --recipe <file>... [--file <device.yaml>] [--json] [--no-metal]
    \\                      Report candidates in order, first wins equal scores (exit 2 if none match)
    \\  quickdevice declare [--file <path>] [--tag <t>]... [--feature <f>]... [--endpoint <e>]...
    \\                      [--override <k=v>]... [--name <n>] [--device-id <id>] [--chip <c>]
    \\                      [--gpu-family <gf>] [--vram-gb <n>] [--gpu-cores <n>] [--no-metal]
    \\                      Add/update declared capabilities in quickdevice.yaml
    \\  quickdevice help | --version
    \\
;

const Format = enum { yaml, json };

fn writeStdout(io: std.Io, bytes: []const u8) !void {
    try std.Io.File.stdout().writeStreamingAll(io, bytes);
}

fn parentDir(path: []const u8) ?[]const u8 {
    const slash = std.mem.lastIndexOfScalar(u8, path, '/') orelse return null;
    if (slash == 0) return "/";
    return path[0..slash];
}

fn emitProfile(allocator: std.mem.Allocator, io: std.Io, p: *const qd.DeviceProfile, fmt: Format) !void {
    const out = switch (fmt) {
        .yaml => try qd.serializeYaml(allocator, p),
        .json => try qd.toJson(allocator, p),
    };
    defer allocator.free(out);
    try writeStdout(io, out);
}

fn loadProfileFromFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !qd.DeviceProfile {
    const raw = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(2 * 1024 * 1024)) catch {
        std.debug.print("quickdevice: failed to read '{s}'\n", .{path});
        return error.IoFailed;
    };
    defer allocator.free(raw);
    return qd.parseProfileYaml(allocator, raw) catch |err| {
        std.debug.print("quickdevice: failed to parse '{s}': {s}\n", .{ path, @errorName(err) });
        return err;
    };
}

fn cmdProbe(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    var fmt: Format = .yaml;
    var opts: qd.ProbeOptions = .{};

    for (args) |arg| {
        if (std.mem.eql(u8, arg, "--json")) {
            fmt = .json;
        } else if (std.mem.eql(u8, arg, "--yaml")) {
            fmt = .yaml;
        } else if (std.mem.eql(u8, arg, "--no-overlay")) {
            opts.load_overlays = false;
        } else if (std.mem.eql(u8, arg, "--no-metal")) {
            opts.query_metal = false;
        } else {
            std.debug.print("quickdevice probe: unknown option '{s}'\n", .{arg});
            std.process.exit(1);
        }
    }

    var prof = try qd.probeHost(allocator, opts);
    defer prof.deinit(allocator);
    try emitProfile(allocator, io, &prof, fmt);
}

fn cmdInit(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    var out_path: []const u8 = "quickdevice.yaml";
    var force = false;
    var query_metal = true;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--out") and i + 1 < args.len) {
            i += 1;
            out_path = args[i];
        } else if (std.mem.eql(u8, arg, "--force") or std.mem.eql(u8, arg, "-f")) {
            force = true;
        } else if (std.mem.eql(u8, arg, "--no-metal")) {
            query_metal = false;
        } else {
            std.debug.print("quickdevice init: unknown option '{s}'\n", .{arg});
            std.process.exit(1);
        }
    }

    const cwd = std.Io.Dir.cwd();
    if (!force) {
        if (cwd.statFile(io, out_path, .{})) |_| {
            std.debug.print("quickdevice init: '{s}' already exists (pass --force to overwrite)\n", .{out_path});
            std.process.exit(1);
        } else |_| {}
    }

    var prof = try qd.probeHost(allocator, .{
        .query_metal = query_metal,
        .load_overlays = false,
    });
    defer prof.deinit(allocator);

    const rendered = try qd.serializeYaml(allocator, &prof);
    defer allocator.free(rendered);

    if (parentDir(out_path)) |parent| {
        if (parent.len > 0 and !std.mem.eql(u8, parent, "/")) {
            cwd.createDirPath(io, parent) catch {};
        }
    }
    try cwd.writeFile(io, .{ .sub_path = out_path, .data = rendered });
    std.debug.print("quickdevice: wrote '{s}' ({s}, {s})\n", .{ out_path, prof.device_id, prof.chip });
}

fn cmdShow(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    var file_path: ?[]const u8 = null;
    var fmt: Format = .yaml;
    var query_metal = true;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--file") and i + 1 < args.len) {
            i += 1;
            file_path = args[i];
        } else if (std.mem.eql(u8, arg, "--json")) {
            fmt = .json;
        } else if (std.mem.eql(u8, arg, "--yaml")) {
            fmt = .yaml;
        } else if (std.mem.eql(u8, arg, "--no-metal")) {
            query_metal = false;
        } else {
            std.debug.print("quickdevice show: unknown option '{s}'\n", .{arg});
            std.process.exit(1);
        }
    }

    var prof = if (file_path) |fp|
        try loadProfileFromFile(allocator, io, fp)
    else
        try qd.probeHost(allocator, .{ .query_metal = query_metal, .load_overlays = true });
    defer prof.deinit(allocator);

    try emitProfile(allocator, io, &prof, fmt);
}

fn cmdCheck(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    var paths: std.ArrayListUnmanaged([]const u8) = .empty;
    defer paths.deinit(allocator);
    var device_file: ?[]const u8 = null;
    var as_json = false;
    var query_metal = true;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--recipe") and i + 1 < args.len) {
            i += 1;
            try paths.append(allocator, args[i]);
        } else if (std.mem.eql(u8, arg, "--file") and i + 1 < args.len) {
            i += 1;
            device_file = args[i];
        } else if (std.mem.eql(u8, arg, "--json")) {
            as_json = true;
        } else if (std.mem.eql(u8, arg, "--no-metal")) {
            query_metal = false;
        } else {
            std.debug.print("quickdevice check: unknown option '{s}'\n", .{arg});
            std.process.exit(1);
        }
    }

    if (paths.items.len == 0) {
        std.debug.print("quickdevice check: missing required --recipe <file>\n", .{});
        std.process.exit(1);
    }

    var prof = if (device_file) |df|
        try loadProfileFromFile(allocator, io, df)
    else
        try qd.probeHost(allocator, .{ .query_metal = query_metal, .load_overlays = true });
    defer prof.deinit(allocator);

    const specs = try allocator.alloc(qd.TargetSpec, paths.items.len);
    defer allocator.free(specs);
    var filled: usize = 0;
    defer for (specs[0..filled]) |*spec| spec.deinit(allocator);
    for (paths.items, 0..) |rpath, idx| {
        const recipe_text = std.Io.Dir.cwd().readFileAlloc(io, rpath, allocator, .limited(2 * 1024 * 1024)) catch {
            std.debug.print("quickdevice check: failed to read recipe '{s}'\n", .{rpath});
            std.process.exit(1);
        };
        defer allocator.free(recipe_text);

        const spec = qd.parseTargetSpecFromYaml(allocator, recipe_text) catch |err| {
            std.debug.print("quickdevice check: failed to parse recipe '{s}': {s}\n", .{ rpath, @errorName(err) });
            std.process.exit(1);
        };
        specs[idx] = spec;
        filled += 1;
    }
    const best = qd.selectBestTarget(&prof, specs);
    const multiple = paths.items.len > 1;
    if (multiple and as_json) try writeStdout(io, "[\n");
    for (paths.items, 0..) |rpath, idx| {
        const selected = best != null and best.? == idx;
        if (multiple and as_json and idx != 0) try writeStdout(io, ",\n");
        try emitDecision(allocator, io, &prof, rpath, qd.match(&prof, &specs[idx]), selected, as_json);
    }
    if (multiple and as_json) try writeStdout(io, "]\n");
    if (best == null) std.process.exit(2);
}

fn emitDecision(allocator: std.mem.Allocator, io: std.Io, prof: *const qd.DeviceProfile, rpath: []const u8, res: qd.MatchResult, selected: bool, as_json: bool) !void {
    if (as_json) {
        var out: std.ArrayListUnmanaged(u8) = .empty;
        defer out.deinit(allocator);
        try out.appendSlice(allocator, "{\n  \"device_id\": ");
        try qd.yaml.writeJsonString(&out, allocator, prof.device_id);
        try out.appendSlice(allocator, ",\n  \"recipe\": ");
        try qd.yaml.writeJsonString(&out, allocator, rpath);
        const mid = try std.fmt.allocPrint(allocator, ",\n  \"matched\": {s},\n  \"specificity_score\": {d}", .{
            if (res.matched) "true" else "false",
            res.specificity_score,
        });
        defer allocator.free(mid);
        try out.appendSlice(allocator, mid);
        try out.appendSlice(allocator, if (selected) ",\n  \"selected\": true" else ",\n  \"selected\": false");
        if (res.mismatch_reason) |reason| {
            try out.appendSlice(allocator, ",\n  \"mismatch_reason\": ");
            try qd.yaml.writeJsonString(&out, allocator, reason);
            if (res.mismatch_detail) |det| {
                try out.appendSlice(allocator, ",\n  \"mismatch_detail\": ");
                try qd.yaml.writeJsonString(&out, allocator, det);
            }
        }
        try out.appendSlice(allocator, "\n}\n");
        try writeStdout(io, out.items);
    } else if (res.matched) {
        if (selected) try writeStdout(io, "SELECTED ");
        const msg = try std.fmt.allocPrint(
            allocator,
            "MATCH device={s} recipe={s} specificity={d}\n",
            .{ prof.device_id, rpath, res.specificity_score },
        );
        defer allocator.free(msg);
        try writeStdout(io, msg);
    } else {
        const reason = res.mismatch_reason orelse "mismatch";
        const msg = if (res.mismatch_detail) |det|
            try std.fmt.allocPrint(
                allocator,
                "MISMATCH device={s} recipe={s} reason=\"{s}\" detail=\"{s}\"\n",
                .{ prof.device_id, rpath, reason, det },
            )
        else
            try std.fmt.allocPrint(
                allocator,
                "MISMATCH device={s} recipe={s} reason=\"{s}\"\n",
                .{ prof.device_id, rpath, reason },
            );
        defer allocator.free(msg);
        try writeStdout(io, msg);
    }
}

fn cmdDeclare(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    var file_path: []const u8 = "quickdevice.yaml";
    var query_metal = true;

    var tags: std.ArrayListUnmanaged([]const u8) = .empty;
    defer tags.deinit(allocator);
    var features: std.ArrayListUnmanaged([]const u8) = .empty;
    defer features.deinit(allocator);
    var endpoints: std.ArrayListUnmanaged([]const u8) = .empty;
    defer endpoints.deinit(allocator);
    var overrides: std.ArrayListUnmanaged([]const u8) = .empty;
    defer overrides.deinit(allocator);

    var set_name: ?[]const u8 = null;
    var set_device_id: ?[]const u8 = null;
    var set_chip: ?[]const u8 = null;
    var set_gpu_family: ?[]const u8 = null;
    var set_vram_gb: ?u32 = null;
    var set_gpu_cores: ?u32 = null;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--file") and i + 1 < args.len) {
            i += 1;
            file_path = args[i];
        } else if (std.mem.eql(u8, arg, "--tag") and i + 1 < args.len) {
            i += 1;
            try tags.append(allocator, args[i]);
        } else if (std.mem.eql(u8, arg, "--feature") and i + 1 < args.len) {
            i += 1;
            try features.append(allocator, args[i]);
        } else if (std.mem.eql(u8, arg, "--endpoint") and i + 1 < args.len) {
            i += 1;
            try endpoints.append(allocator, args[i]);
        } else if (std.mem.eql(u8, arg, "--override") and i + 1 < args.len) {
            i += 1;
            try overrides.append(allocator, args[i]);
        } else if (std.mem.eql(u8, arg, "--name") and i + 1 < args.len) {
            i += 1;
            set_name = args[i];
        } else if (std.mem.eql(u8, arg, "--device-id") and i + 1 < args.len) {
            i += 1;
            set_device_id = args[i];
        } else if (std.mem.eql(u8, arg, "--chip") and i + 1 < args.len) {
            i += 1;
            set_chip = args[i];
        } else if (std.mem.eql(u8, arg, "--gpu-family") and i + 1 < args.len) {
            i += 1;
            set_gpu_family = args[i];
        } else if (std.mem.eql(u8, arg, "--vram-gb") and i + 1 < args.len) {
            i += 1;
            set_vram_gb = std.fmt.parseInt(u32, args[i], 10) catch {
                std.debug.print("quickdevice declare: invalid --vram-gb '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
        } else if (std.mem.eql(u8, arg, "--gpu-cores") and i + 1 < args.len) {
            i += 1;
            set_gpu_cores = std.fmt.parseInt(u32, args[i], 10) catch {
                std.debug.print("quickdevice declare: invalid --gpu-cores '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
        } else if (std.mem.eql(u8, arg, "--no-metal")) {
            query_metal = false;
        } else {
            std.debug.print("quickdevice declare: unknown option '{s}'\n", .{arg});
            std.process.exit(1);
        }
    }

    const cwd = std.Io.Dir.cwd();
    var prof = blk_load: {
        if (cwd.readFileAlloc(io, file_path, allocator, .limited(2 * 1024 * 1024))) |raw| {
            defer allocator.free(raw);
            break :blk_load try qd.parseProfileYaml(allocator, raw);
        } else |_| {
            break :blk_load try qd.probeHost(allocator, .{ .query_metal = query_metal, .load_overlays = false });
        }
    };
    defer prof.deinit(allocator);

    if (set_name) |v| try prof.setName(allocator, v);
    if (set_device_id) |v| try prof.setDeviceId(allocator, v);
    if (set_chip) |v| try prof.setChip(allocator, v);
    if (set_gpu_family) |v| try prof.setGpuFamily(allocator, v);
    if (set_vram_gb) |v| prof.vram_gb = v;
    if (set_gpu_cores) |v| prof.gpu_cores = v;

    for (tags.items) |t| try prof.addTag(allocator, t);
    for (features.items) |f| try prof.addFeature(allocator, f);
    for (endpoints.items) |e| try prof.addEndpoint(allocator, e);
    for (overrides.items) |kv_raw| {
        const eq = std.mem.indexOfScalar(u8, kv_raw, '=') orelse {
            std.debug.print("quickdevice declare: --override expects KEY=VALUE, got '{s}'\n", .{kv_raw});
            std.process.exit(1);
        };
        try prof.setOverride(allocator, kv_raw[0..eq], kv_raw[eq + 1 ..]);
    }
    try prof.normalizeIdentity(allocator);

    const rendered = try qd.serializeYaml(allocator, &prof);
    defer allocator.free(rendered);

    if (parentDir(file_path)) |parent| {
        if (parent.len > 0 and !std.mem.eql(u8, parent, "/")) {
            cwd.createDirPath(io, parent) catch {};
        }
    }
    try cwd.writeFile(io, .{ .sub_path = file_path, .data = rendered });
    std.debug.print("quickdevice: updated '{s}' ({s})\n", .{ file_path, prof.device_id });
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var arg_list: std.ArrayListUnmanaged([]const u8) = .empty;
    defer arg_list.deinit(gpa);
    var it = try init.minimal.args.iterateAllocator(gpa);
    defer it.deinit();
    while (it.next()) |a| {
        try arg_list.append(gpa, a);
    }

    const args = arg_list.items;
    if (args.len < 2) {
        std.debug.print("{s}", .{USAGE});
        return;
    }

    const cmd = args[1];
    const rest = args[2..];

    if (std.mem.eql(u8, cmd, "help") or std.mem.eql(u8, cmd, "--help") or std.mem.eql(u8, cmd, "-h")) {
        std.debug.print("{s}", .{USAGE});
        return;
    }
    if (std.mem.eql(u8, cmd, "--version") or std.mem.eql(u8, cmd, "-V")) {
        std.debug.print("quickdevice {s} (Quicksilver hardware capability profile & matcher)\n", .{VERSION});
        return;
    }
    if (std.mem.eql(u8, cmd, "probe")) {
        try cmdProbe(gpa, io, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "init")) {
        try cmdInit(gpa, io, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "show")) {
        try cmdShow(gpa, io, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "check")) {
        try cmdCheck(gpa, io, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "declare")) {
        try cmdDeclare(gpa, io, rest);
        return;
    }

    std.debug.print("quickdevice: unknown command '{s}' (run `quickdevice help`)\n", .{cmd});
    std.process.exit(1);
}
