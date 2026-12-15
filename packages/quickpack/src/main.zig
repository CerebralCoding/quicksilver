//! `qpk` — Quickpack CLI for Quicksilver (`weights`, `kernels`, `models`, `libs`, `assets`,
//! npm-style `[scripts]`, `.quickpack/` local store, `quickpack.lock`, and Quicksilver toolchain updates).

const std = @import("std");
const manifest = @import("manifest.zig");
const fetcher = @import("fetcher.zig");
const runner = @import("runner.zig");
const runtime_mod = @import("runtime.zig");
const scanner = @import("scanner.zig");

const VERSION = "0.2.0";
const SKILL_MD = @embedFile("quickpack_skill");

const USAGE =
    \\qpk (Quickpack) — Package manager, script runner & runtime updater for Quicksilver
    \\
    \\Usage:
    \\  qpk init [name]                          Create quickpack.toml + .quickpack/
    \\  qpk add <spec> [--name <n>] [--kind <k>] [--sha256 <hex>] [--build <cmd>]
    \\                                           Add backend/weight/kernel/model/lib/asset & install
    \\    Specs:
    \\      backend:<metal|cuda|rdna|hip>[@rev]  Quicksilver GPU engine backend extension
    \\      hf://org/model[@rev]                 Hugging Face repo (weights)
    \\      github:owner/repo[@ref]              GitHub repo/tag (kernels/libs)
    \\      git+https://host/repo.git[@rev]      Custom Git server (HTTPS or SSH)
    \\      https://host/file[#sha256=...]       Direct URL asset
    \\      path:../local-pkg                    Local directory package
    \\  qpk remove <name>                        Remove dependency from quickpack.toml
    \\  qpk install | i                          Install all dependencies into .quickpack/ & write quickpack.lock
    \\  qpk update [name]                        Update dependencies (or `qpk update quicksilver`)
    \\  qpk verify                               Verify every installed file in .quickpack/ against quickpack.lock
    \\  qpk scan [path]                          Paranoid static supply-chain security scan (default: .quickpack)
    \\  qpk skill [print|install [--global|--local]]
    \\                                           Print or install the bundled paranoid `quickpack` agent skill
    \\  qpk list | ls                            List configured dependencies and scripts
    \\  qpk run <script> [-- args...]            Run a [scripts] entry with .quickpack env injected
    \\  qpk runtime <install|use|update|list|which> [ver] [--repo <url>]
    \\                                           Manage Quicksilver runtime versions (like nvm/volta)
    \\  qpk clean                                Remove .quickpack/ local store
    \\  qpk <script> [-- args...]                Shorthand for `qpk run <script>`
    \\
;

fn readManifest(allocator: std.mem.Allocator, io: std.Io) !manifest.Manifest {
    const text = std.Io.Dir.cwd().readFileAlloc(io, manifest.MANIFEST_FILE, allocator, .limited(4 * 1024 * 1024)) catch {
        std.debug.print("qpk: '{s}' not found (run `qpk init` first)\n", .{manifest.MANIFEST_FILE});
        return error.ManifestNotFound;
    };
    defer allocator.free(text);
    return manifest.Manifest.parseFromToml(allocator, text);
}

fn writeManifest(allocator: std.mem.Allocator, io: std.Io, m: *const manifest.Manifest) !void {
    const out = try m.serialize(allocator);
    defer allocator.free(out);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = manifest.MANIFEST_FILE, .data = out });
}

fn writeLockfile(allocator: std.mem.Allocator, io: std.Io, lf: *const manifest.Lockfile) !void {
    const out = try lf.serialize(allocator);
    defer allocator.free(out);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = manifest.LOCK_FILE, .data = out });
}

fn cmdInit(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    const pkg_name = if (args.len > 0) args[0] else "quicksilver-app";
    var m = try manifest.Manifest.initDefault(allocator, pkg_name);
    defer m.deinit();
    try m.scripts.append(allocator, .{
        .name = try allocator.dupe(u8, "info"),
        .cmd = try allocator.dupe(u8, "echo \"QUICKPACK_ROOT=$QUICKPACK_ROOT QUICKSILVER_BACKEND_PATH=$QUICKSILVER_BACKEND_PATH QUICKSILVER_PLUGIN_PATH=$QUICKSILVER_PLUGIN_PATH\""),
    });
    try writeManifest(allocator, io, &m);
    try std.Io.Dir.cwd().createDirPath(io, manifest.STORE_DIR ++ "/backends");
    try std.Io.Dir.cwd().createDirPath(io, manifest.STORE_DIR ++ "/plugins");
    try std.Io.Dir.cwd().createDirPath(io, manifest.STORE_DIR ++ "/bin");
    std.debug.print("qpk: initialized '{s}' and '{s}/'\n", .{ manifest.MANIFEST_FILE, manifest.STORE_DIR });
}

fn cmdAdd(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    if (args.len == 0) {
        std.debug.print("qpk add: missing package spec (e.g. hf://org/model@main or github:owner/repo@v1)\n", .{});
        return error.InvalidArgs;
    }
    const spec_str = args[0];
    var explicit_name: ?[]const u8 = null;
    var explicit_kind: ?manifest.DepKind = null;
    var explicit_sha: ?[]const u8 = null;
    var explicit_build: ?[]const u8 = null;
    var no_install = false;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--name") and i + 1 < args.len) {
            i += 1;
            explicit_name = args[i];
        } else if (std.mem.eql(u8, args[i], "--kind") and i + 1 < args.len) {
            i += 1;
            explicit_kind = manifest.DepKind.fromString(args[i]) orelse return error.InvalidKind;
        } else if (std.mem.eql(u8, args[i], "--sha256") and i + 1 < args.len) {
            i += 1;
            explicit_sha = args[i];
        } else if (std.mem.eql(u8, args[i], "--build") and i + 1 < args.len) {
            i += 1;
            explicit_build = args[i];
        } else if (std.mem.eql(u8, args[i], "--no-install")) {
            no_install = true;
        }
    }

    var m = try readManifest(allocator, io);
    defer m.deinit();

    var dep = try manifest.parseShorthandSpec(allocator, spec_str, explicit_name, explicit_kind);
    var dep_owned = true;
    errdefer if (dep_owned) dep.deinit(allocator);
    if (explicit_sha) |h| {
        const dup = try allocator.dupe(u8, h);
        if (dep.sha256) |old| allocator.free(old);
        dep.sha256 = dup;
    }
    if (explicit_build) |bc| {
        const dup = try allocator.dupe(u8, bc);
        if (dep.build_cmd) |old| allocator.free(old);
        dep.build_cmd = dup;
    }

    const dep_name = try allocator.dupe(u8, dep.name);
    defer allocator.free(dep_name);

    _ = m.removeDep(dep.name);
    try m.deps.append(allocator, dep);
    dep_owned = false;
    try writeManifest(allocator, io, &m);
    std.debug.print("qpk: added '{s}' to {s}\n", .{ dep_name, manifest.MANIFEST_FILE });

    if (!no_install) {
        try cmdInstall(allocator, io, &.{dep_name});
    }
}

fn cmdRemove(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    if (args.len == 0) return error.InvalidArgs;
    var m = try readManifest(allocator, io);
    defer m.deinit();
    if (!m.removeDep(args[0])) {
        std.debug.print("qpk: dependency '{s}' not found\n", .{args[0]});
        return error.NotFound;
    }
    try writeManifest(allocator, io, &m);
    std.debug.print("qpk: removed '{s}' from {s}\n", .{ args[0], manifest.MANIFEST_FILE });
}

fn cmdInstall(allocator: std.mem.Allocator, io: std.Io, filter_names: []const []const u8) !void {
    var m = try readManifest(allocator, io);
    defer m.deinit();

    var lf = blk_lf: {
        const prev = std.Io.Dir.cwd().readFileAlloc(io, manifest.LOCK_FILE, allocator, .limited(4 * 1024 * 1024)) catch null;
        if (prev) |txt| {
            defer allocator.free(txt);
            break :blk_lf manifest.Lockfile.parseFromToml(allocator, txt) catch manifest.Lockfile.init(allocator);
        }
        break :blk_lf manifest.Lockfile.init(allocator);
    };
    defer lf.deinit();

    var installed: usize = 0;
    for (m.deps.items) |*d| {
        if (filter_names.len > 0) {
            var want = false;
            for (filter_names) |fnm| {
                if (std.mem.eql(u8, fnm, d.name)) {
                    want = true;
                    break;
                }
            }
            if (!want) continue;
        }
        std.debug.print("qpk: installing [{s}] {s} ({s})...\n", .{ d.kind.sectionPrefix(), d.name, d.source.asString() });
        var lock_ent = try fetcher.installDep(allocator, io, d);
        var lock_owned = true;
        errdefer if (lock_owned) lock_ent.deinit(allocator);
        std.debug.print("qpk: installed {s} -> {s} (sha256={s})\n", .{ lock_ent.name, lock_ent.install_path, lock_ent.sha256[0..16] });
        try lf.upsert(lock_ent);
        lock_owned = false;
        installed += 1;
    }

    try writeLockfile(allocator, io, &lf);
    std.debug.print("qpk: done ({d} package(s) installed, wrote {s})\n", .{ installed, manifest.LOCK_FILE });
}

fn cmdVerify(allocator: std.mem.Allocator, io: std.Io) !void {
    const text = std.Io.Dir.cwd().readFileAlloc(io, manifest.LOCK_FILE, allocator, .limited(4 * 1024 * 1024)) catch {
        std.debug.print("qpk verify: '{s}' not found (run `qpk install` first)\n", .{manifest.LOCK_FILE});
        return error.LockfileNotFound;
    };
    defer allocator.free(text);
    var lf = try manifest.Lockfile.parseFromToml(allocator, text);
    defer lf.deinit();

    var ok: usize = 0;
    for (lf.entries.items) |e| {
        if (!std.mem.startsWith(u8, e.install_path, manifest.STORE_DIR ++ "/") or !manifest.isSafeRelPath(e.install_path)) {
            std.debug.print("qpk verify: FAIL {s}: unsafe install_path '{s}'\n", .{ e.name, e.install_path });
            return error.InvalidPath;
        }
        const got = try fetcher.sha256Path(allocator, e.install_path);
        if (!std.ascii.eqlIgnoreCase(e.sha256, &got)) {
            std.debug.print("qpk verify: FAIL {s} ({s}): expected {s}, got {s}\n", .{ e.name, e.install_path, e.sha256, got });
            return error.HashMismatch;
        }
        std.debug.print("qpk verify: OK   {s} ({s})\n", .{ e.name, e.sha256[0..16] });
        ok += 1;
    }
    std.debug.print("qpk verify: all {d} package(s) verified bit-for-bit.\n", .{ok});
}

fn cmdList(allocator: std.mem.Allocator, io: std.Io) !void {
    var m = try readManifest(allocator, io);
    defer m.deinit();
    std.debug.print("Package: {s}@{s}\n", .{ m.name, m.version });
    if (m.toolchain) |tc| {
        std.debug.print("Toolchain: quicksilver={s} ({s})\n", .{ tc.quicksilver, tc.repo });
    }
    std.debug.print("Dependencies ({d}):\n", .{m.deps.items.len});
    for (m.deps.items) |d| {
        const rel = try d.installRelPath(allocator);
        defer allocator.free(rel);
        std.debug.print("  [{s}] {s} ({s}) -> {s}\n", .{ d.kind.sectionPrefix(), d.name, d.source.asString(), rel });
    }
    if (m.scripts.items.len > 0) {
        std.debug.print("Scripts ({d}):\n", .{m.scripts.items.len});
        for (m.scripts.items) |s| {
            std.debug.print("  {s}: {s}\n", .{ s.name, s.cmd });
        }
    }
}

fn cmdRuntime(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    if (args.len == 0 or std.mem.eql(u8, args[0], "list") or std.mem.eql(u8, args[0], "ls")) {
        try runtime_mod.listVersions(allocator);
        return;
    }
    const sub = args[0];
    if (std.mem.eql(u8, sub, "which")) {
        const cur = try runtime_mod.activeRuntimeDir(allocator);
        defer allocator.free(cur);
        std.debug.print("{s}\n", .{cur});
        return;
    }
    if (std.mem.eql(u8, sub, "use")) {
        if (args.len < 2) return error.InvalidArgs;
        try runtime_mod.useVersion(allocator, io, args[1]);
        return;
    }
    if (std.mem.eql(u8, sub, "install") or std.mem.eql(u8, sub, "update")) {
        var ver: []const u8 = "main";
        var repo: []const u8 = manifest.DEFAULT_QS_REPO;
        var m_opt: ?manifest.Manifest = readManifest(allocator, io) catch null;
        defer if (m_opt) |*m| m.deinit();
        if (m_opt) |m| {
            if (m.toolchain) |tc| {
                ver = tc.quicksilver;
                repo = tc.repo;
            }
        }
        var i: usize = 1;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--repo") and i + 1 < args.len) {
                i += 1;
                repo = args[i];
            } else {
                ver = args[i];
            }
        }
        const installed_dir = try runtime_mod.installVersion(allocator, io, ver, repo);
        allocator.free(installed_dir);
        try runtime_mod.useVersion(allocator, io, ver);
        return;
    }
    std.debug.print("qpk runtime: unknown subcommand '{s}' (expected install|use|update|list|which)\n", .{sub});
    return error.InvalidArgs;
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
        std.debug.print("qpk {s} (quickpack for Quicksilver)\n", .{VERSION});
        return;
    }
    if (std.mem.eql(u8, cmd, "init")) {
        try cmdInit(gpa, io, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "add")) {
        try cmdAdd(gpa, io, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "remove") or std.mem.eql(u8, cmd, "rm")) {
        try cmdRemove(gpa, io, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "install") or std.mem.eql(u8, cmd, "i")) {
        try cmdInstall(gpa, io, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "update")) {
        if (rest.len > 0 and std.mem.eql(u8, rest[0], "quicksilver")) {
            try cmdRuntime(gpa, io, &.{ "update" });
            return;
        }
        try cmdInstall(gpa, io, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "verify")) {
        try cmdVerify(gpa, io);
        return;
    }
    if (std.mem.eql(u8, cmd, "scan")) {
        const target = if (rest.len > 0) rest[0] else manifest.STORE_DIR;
        var rep = try scanner.scanPath(gpa, target);
        defer rep.deinit();
        for (rep.findings.items) |f| {
            if (f.line > 0) {
                std.debug.print("[{s}] {s}:{d} ({s}): {s}\n", .{ f.severity.label(), f.path, f.line, f.rule, f.detail });
            } else {
                std.debug.print("[{s}] {s} ({s}): {s}\n", .{ f.severity.label(), f.path, f.rule, f.detail });
            }
        }
        std.debug.print("qpk scan: {d} files ({d} bytes) -> {d} HIGH, {d} MED findings\n", .{
            rep.files_scanned,
            rep.bytes_scanned,
            rep.high_count,
            rep.medium_count,
        });
        if (rep.high_count > 0) std.process.exit(2);
        return;
    }
    if (std.mem.eql(u8, cmd, "skill")) {
        if (rest.len == 0 or std.mem.eql(u8, rest[0], "print")) {
            std.debug.print("{s}", .{SKILL_MD});
            return;
        }
        if (std.mem.eql(u8, rest[0], "install")) {
            var local = false;
            for (rest[1..]) |a| {
                if (std.mem.eql(u8, a, "--local")) local = true;
            }
            const dst_dir = if (local)
                try gpa.dupe(u8, ".agents/skills/quickpack")
            else blk_h: {
                const home_c = std.c.getenv("HOME") orelse return error.MissingHome;
                break :blk_h try std.fmt.allocPrint(gpa, "{s}/.agents/skills/quickpack", .{std.mem.span(home_c)});
            };
            defer gpa.free(dst_dir);
            const dst_file = try std.fmt.allocPrint(gpa, "{s}/SKILL.md", .{dst_dir});
            defer gpa.free(dst_file);
            try std.Io.Dir.cwd().createDirPath(io, dst_dir);
            try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = dst_file, .data = SKILL_MD });
            std.debug.print("qpk: installed agent skill to {s}\n", .{dst_file});
            return;
        }
        std.debug.print("qpk skill: unknown subcommand '{s}' (expected print|install)\n", .{rest[0]});
        std.process.exit(1);
    }
    if (std.mem.eql(u8, cmd, "list") or std.mem.eql(u8, cmd, "ls")) {
        try cmdList(gpa, io);
        return;
    }
    if (std.mem.eql(u8, cmd, "clean")) {
        std.Io.Dir.cwd().deleteTree(io, manifest.STORE_DIR) catch {};
        std.debug.print("qpk: removed '{s}/'\n", .{manifest.STORE_DIR});
        return;
    }
    if (std.mem.eql(u8, cmd, "runtime")) {
        try cmdRuntime(gpa, io, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "run")) {
        if (rest.len == 0) return error.InvalidArgs;
        var m = try readManifest(gpa, io);
        defer m.deinit();
        var extra = rest[1..];
        if (extra.len > 0 and std.mem.eql(u8, extra[0], "--")) extra = extra[1..];
        const rc = try runner.runScript(gpa, io, init.environ_map, &m, rest[0], extra);
        if (rc != 0) std.process.exit(rc);
        return;
    }

    // npm-style shorthand: if `cmd` matches a `[scripts]` entry in `quickpack.toml`, run it!
    if (readManifest(gpa, io)) |m_val| {
        var m = m_val;
        defer m.deinit();
        if (m.findScript(cmd) != null) {
            var extra = rest;
            if (extra.len > 0 and std.mem.eql(u8, extra[0], "--")) extra = extra[1..];
            const rc = try runner.runScript(gpa, io, init.environ_map, &m, cmd, extra);
            if (rc != 0) std.process.exit(rc);
            return;
        }
    } else |_| {}

    std.debug.print("qpk: unknown command or script '{s}' (run `qpk help`)\n", .{cmd});
    std.process.exit(1);
}
