//! `qpk` — Quickpack CLI for Quicksilver (`backends`, `weights`, `kernels`, `models`, `libs`, `assets`,
//! per-endpoint `entrypoints:`, npm-style `scripts:`, `.quickpack/` local store, `quickpack.lock`,
//! and Quicksilver toolchain updates).

const std = @import("std");
const yaml = @import("yaml.zig");
const manifest = @import("manifest.zig");
const fetcher = @import("fetcher.zig");
const runner = @import("runner.zig");
const runtime_mod = @import("runtime.zig");
const scanner = @import("scanner.zig");

const VERSION = "0.3.0";
const SKILL_MD = @embedFile("quickpack_skill");

const USAGE =
    \\qpk (Quickpack) — Package manager, script runner & runtime updater for Quicksilver
    \\
    \\Usage:
    \\  qpk init [name]                          Create quickpack.yaml + .quickpack/
    \\  qpk add <spec> [--name <n>] [--kind <k>] [--sha256 <hex>] [--build <cmd>] [--endpoint <ep>] [--no-install]
    \\                                           Add backend/weight/kernel/model/lib/asset & install
    \\    Specs:
    \\      backend:<metal|cuda|rdna4|hip>[@rev] Quicksilver GPU engine backend extension (quickmetal/quickcuda/quickrdna4/quickhip)
    \\      hf://org/model[@rev]                 Hugging Face repo (weights)
    \\      github:owner/repo[@ref]              GitHub repo/tag (kernels/libs)
    \\      git+https://host/repo.git[@rev]      Custom Git server (HTTPS or SSH)
    \\      https://host/file[#sha256=...]       Direct URL asset
    \\      path:../local-pkg                    Local directory package
    \\  qpk remove <name>                        Remove dependency from quickpack.yaml
    \\  qpk install | i [name...] [--endpoint <ep>]
    \\                                           Install dependencies into .quickpack/ & write quickpack.lock
    \\  qpk update [name]                        Update dependencies (or `qpk update quicksilver`)
    \\  qpk resolve [dep] [--endpoint <metal|cuda|rdna4|hip|cpu>]
    \\                                           Resolve per-endpoint module entrypoint (library, symbol, build)
    \\  qpk verify                               Verify every installed file in .quickpack/ against quickpack.lock
    \\  qpk scan [path...]                       Paranoid static supply-chain security scan (default: .quickpack)
    \\  qpk skill [print|install [--global|--local]]
    \\                                           Print or install the bundled paranoid `quickpack` agent skill
    \\  qpk list | ls                            List configured entrypoints, dependencies, and scripts
    \\  qpk run <script> [-- args...]            Run a `scripts:` entry with .quickpack & endpoint env injected
    \\  qpk runtime <install|use|update|list|which> [ver] [--repo <url>]
    \\                                           Manage Quicksilver runtime versions (like nvm/volta)
    \\  qpk clean                                Remove .quickpack/ local store
    \\  qpk <script> [-- args...]                Shorthand for `qpk run <script>`
    \\
;

const INIT_ENTRYPOINTS_COMMENT =
    \\
    \\# Optional per-endpoint module entrypoints (`qpk resolve [--endpoint <metal|cuda|rdna4|hip|cpu>]`):
    \\# entrypoints:
    \\#   default:
    \\#     library: zig-out/lib/libmyplugin.dylib
    \\#     symbol: qs_plugin_init
    \\#     shutdown_symbol: qs_plugin_shutdown
    \\#   metal:
    \\#     library: zig-out/lib/libmyplugin.dylib
    \\#     symbol: qs_plugin_init_metal
    \\#     build: zig build -Doptimize=ReleaseFast
    \\#   rdna4:
    \\#     library: zig-out/lib/libmyplugin_rdna4.so
    \\#     symbol: qs_plugin_init_rdna4
    \\
;

fn readManifest(allocator: std.mem.Allocator, io: std.Io) !manifest.Manifest {
    const text = std.Io.Dir.cwd().readFileAlloc(io, manifest.MANIFEST_FILE, allocator, .limited(4 * 1024 * 1024)) catch {
        std.debug.print("qpk: '{s}' not found (run `qpk init` first)\n", .{manifest.MANIFEST_FILE});
        return error.ManifestNotFound;
    };
    defer allocator.free(text);
    return manifest.Manifest.parseFromYaml(allocator, text) catch |err| {
        if (err == error.UnsupportedBackendRdna) {
            std.debug.print("qpk: generic 'backend:rdna' is not supported; use RDNA 4 specific 'backend:rdna4' (quickrdna4)\n", .{});
        }
        return err;
    };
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
    {
        const script_name = try allocator.dupe(u8, "info");
        errdefer allocator.free(script_name);
        const script_cmd = try allocator.dupe(u8, "echo \"QUICKPACK_ROOT=$QUICKPACK_ROOT QPK_ENDPOINT=$QPK_ENDPOINT QUICKSILVER_BACKEND_PATH=$QUICKSILVER_BACKEND_PATH QUICKSILVER_PLUGIN_PATH=$QUICKSILVER_PLUGIN_PATH\"");
        errdefer allocator.free(script_cmd);
        try m.scripts.append(allocator, .{
            .name = script_name,
            .cmd = script_cmd,
        });
    }
    const base_yaml = try m.serialize(allocator);
    defer allocator.free(base_yaml);
    const full_yaml = try std.fmt.allocPrint(allocator, "{s}{s}", .{ base_yaml, INIT_ENTRYPOINTS_COMMENT });
    defer allocator.free(full_yaml);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = manifest.MANIFEST_FILE, .data = full_yaml });
    try std.Io.Dir.cwd().createDirPath(io, manifest.STORE_DIR ++ "/backends");
    try std.Io.Dir.cwd().createDirPath(io, manifest.STORE_DIR ++ "/plugins");
    try std.Io.Dir.cwd().createDirPath(io, manifest.STORE_DIR ++ "/bin");
    std.debug.print("qpk: initialized '{s}' and '{s}/'\n", .{ manifest.MANIFEST_FILE, manifest.STORE_DIR });
}

fn cmdAdd(
    allocator: std.mem.Allocator,
    io: std.Io,
    env_map: *const std.process.Environ.Map,
    args: []const []const u8,
) !void {
    if (args.len == 0) {
        std.debug.print("qpk add: missing package spec (e.g. backend:rdna4, hf://org/model@main, or github:owner/repo@v1)\n", .{});
        return error.InvalidArgs;
    }
    const spec_str = args[0];
    var explicit_name: ?[]const u8 = null;
    var explicit_kind: ?manifest.DepKind = null;
    var explicit_sha: ?[]const u8 = null;
    var explicit_build: ?[]const u8 = null;
    var explicit_ep: ?[]const u8 = null;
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
        } else if (std.mem.eql(u8, args[i], "--endpoint") and i + 1 < args.len) {
            i += 1;
            explicit_ep = args[i];
        } else if (std.mem.eql(u8, args[i], "--no-install")) {
            no_install = true;
        }
    }

    var m = try readManifest(allocator, io);
    defer m.deinit();

    var dep = manifest.parseShorthandSpec(allocator, spec_str, explicit_name, explicit_kind) catch |err| {
        if (err == error.UnsupportedBackendRdna) {
            std.debug.print("qpk add: generic 'backend:rdna' is not supported; use RDNA 4 specific 'backend:rdna4' (quickrdna4)\n", .{});
        }
        return err;
    };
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
        if (explicit_ep) |ep| {
            try cmdInstall(allocator, io, env_map, &.{ "--endpoint", ep, dep_name });
        } else {
            try cmdInstall(allocator, io, env_map, &.{dep_name});
        }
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

fn cmdInstall(
    allocator: std.mem.Allocator,
    io: std.Io,
    env_map: *const std.process.Environ.Map,
    raw_args: []const []const u8,
) !void {
    var explicit_ep: ?[]const u8 = null;
    var filter_names: std.ArrayListUnmanaged([]const u8) = .empty;
    defer filter_names.deinit(allocator);

    var ai: usize = 0;
    while (ai < raw_args.len) : (ai += 1) {
        const arg = raw_args[ai];
        if (std.mem.eql(u8, arg, "--endpoint")) {
            if (ai + 1 >= raw_args.len) return error.InvalidArgs;
            ai += 1;
            explicit_ep = raw_args[ai];
        } else if (std.mem.startsWith(u8, arg, "--endpoint=")) {
            explicit_ep = arg["--endpoint=".len..];
        } else {
            try filter_names.append(allocator, arg);
        }
    }

    const active_endpoint = try manifest.detectActiveEndpointAlloc(allocator, explicit_ep, env_map);
    defer allocator.free(active_endpoint);

    var m = try readManifest(allocator, io);
    defer m.deinit();

    var lf = blk_lf: {
        const prev = std.Io.Dir.cwd().readFileAlloc(io, manifest.LOCK_FILE, allocator, .limited(4 * 1024 * 1024)) catch null;
        if (prev) |txt| {
            defer allocator.free(txt);
            break :blk_lf manifest.Lockfile.parseFromYaml(allocator, txt) catch manifest.Lockfile.init(allocator);
        }
        break :blk_lf manifest.Lockfile.init(allocator);
    };
    defer lf.deinit();

    var installed: usize = 0;
    for (m.deps.items) |*d| {
        if (filter_names.items.len > 0) {
            var want = false;
            for (filter_names.items) |fnm| {
                if (std.mem.eql(u8, fnm, d.name)) {
                    want = true;
                    break;
                }
            }
            if (!want) continue;
        }
        std.debug.print("qpk: installing [{s}] {s} ({s}, endpoint={s})...\n", .{
            d.kind.sectionPrefix(),
            d.name,
            d.source.asString(),
            active_endpoint,
        });
        var lock_ent = try fetcher.installDep(allocator, io, d, active_endpoint);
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

fn cmdResolve(
    allocator: std.mem.Allocator,
    io: std.Io,
    env_map: *const std.process.Environ.Map,
    args: []const []const u8,
) !void {
    var dep_opt: ?[]const u8 = null;
    var explicit_ep: ?[]const u8 = null;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--endpoint")) {
            if (i + 1 >= args.len) {
                std.debug.print("qpk resolve: --endpoint requires a value\n", .{});
                std.process.exit(1);
            }
            i += 1;
            explicit_ep = args[i];
        } else if (std.mem.startsWith(u8, arg, "--endpoint=")) {
            explicit_ep = arg["--endpoint=".len..];
        } else if (std.mem.startsWith(u8, arg, "-")) {
            std.debug.print("qpk resolve: unknown option '{s}'\n", .{arg});
            std.process.exit(1);
        } else if (dep_opt == null) {
            dep_opt = arg;
        } else {
            std.debug.print("qpk resolve: unexpected argument '{s}'\n", .{arg});
            std.process.exit(1);
        }
    }

    const active_endpoint = manifest.detectActiveEndpointAlloc(allocator, explicit_ep, env_map) catch {
        std.debug.print("qpk resolve: invalid endpoint name\n", .{});
        std.process.exit(1);
    };
    defer allocator.free(active_endpoint);

    var resolved_opt: ?manifest.EntrypointSpec = null;
    defer if (resolved_opt) |*ep_clean| ep_clean.deinit(allocator);

    if (dep_opt) |dep_name| {
        if (!manifest.isSafeName(dep_name)) {
            std.debug.print("qpk resolve: invalid dependency name '{s}'\n", .{dep_name});
            std.process.exit(1);
        }

        // First check root manifest entry (supports consumer overrides + exact store kind).
        var found_via_manifest = false;
        if (std.Io.Dir.cwd().readFileAlloc(io, manifest.MANIFEST_FILE, allocator, .limited(4 * 1024 * 1024))) |root_txt| {
            defer allocator.free(root_txt);
            var root_m = try manifest.Manifest.parseFromYaml(allocator, root_txt);
            defer root_m.deinit();
            if (root_m.findDepConst(dep_name)) |d| {
                found_via_manifest = true;
                const rel = try d.installRelPath(allocator);
                defer allocator.free(rel);
                resolved_opt = try manifest.loadDepEntrypoint(allocator, io, d, rel, active_endpoint);
            }
        } else |_| {}

        // If not in root manifest, probe `.quickpack/<kind>/<dep>/quickpack.yaml`.
        if (!found_via_manifest) {
            for (manifest.DepKind.ALL) |kind| {
                const cand = try std.fmt.allocPrint(allocator, "{s}/{s}/{s}", .{
                    manifest.STORE_DIR,
                    kind.storeSubdir(),
                    dep_name,
                });
                defer allocator.free(cand);
                if (try manifest.loadDepEntrypoint(allocator, io, null, cand, active_endpoint)) |found_ep| {
                    resolved_opt = found_ep;
                    break;
                }
            }
        }
    } else {
        var m = try readManifest(allocator, io);
        defer m.deinit();
        if (m.resolveEntrypoint(active_endpoint)) |root_ep| {
            resolved_opt = try root_ep.clone(allocator);
        }
    }

    const resolved = resolved_opt orelse {
        if (dep_opt) |dn| {
            std.debug.print("qpk resolve: no matching entrypoint for dependency '{s}' on endpoint '{s}'\n", .{ dn, active_endpoint });
        } else {
            std.debug.print("qpk resolve: no matching entrypoint in '{s}' for endpoint '{s}'\n", .{ manifest.MANIFEST_FILE, active_endpoint });
        }
        std.process.exit(1);
    };

    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll("endpoint: ");
    try yaml.writeYamlString(w, active_endpoint);
    try w.writeAll("\nlibrary: ");
    try yaml.writeYamlString(w, resolved.library);
    try w.writeAll("\nsymbol: ");
    try yaml.writeYamlString(w, resolved.symbol);
    try w.writeByte('\n');
    if (resolved.shutdown_symbol) |sh| {
        try w.writeAll("shutdown_symbol: ");
        try yaml.writeYamlString(w, sh);
        try w.writeByte('\n');
    }
    if (resolved.build) |bc| {
        try w.writeAll("build: ");
        try yaml.writeYamlString(w, bc);
        try w.writeByte('\n');
    }
    const out = try aw.toOwnedSlice();
    defer allocator.free(out);
    try std.Io.File.stdout().writeStreamingAll(io, out);
}

fn cmdVerify(allocator: std.mem.Allocator, io: std.Io) !void {
    const text = std.Io.Dir.cwd().readFileAlloc(io, manifest.LOCK_FILE, allocator, .limited(4 * 1024 * 1024)) catch {
        std.debug.print("qpk verify: '{s}' not found (run `qpk install` first)\n", .{manifest.LOCK_FILE});
        return error.LockfileNotFound;
    };
    defer allocator.free(text);
    var lf = try manifest.Lockfile.parseFromYaml(allocator, text);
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
    if (m.entrypoints.count() > 0) {
        std.debug.print("Entrypoints ({d}):\n", .{m.entrypoints.count()});
        var ep_it = m.entrypoints.iterator();
        while (ep_it.next()) |kv| {
            std.debug.print("  {s}: {s} ({s})\n", .{ kv.key_ptr.*, kv.value_ptr.library, kv.value_ptr.symbol });
        }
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
        try cmdAdd(gpa, io, init.environ_map, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "remove") or std.mem.eql(u8, cmd, "rm")) {
        try cmdRemove(gpa, io, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "install") or std.mem.eql(u8, cmd, "i")) {
        try cmdInstall(gpa, io, init.environ_map, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "update")) {
        if (rest.len > 0 and std.mem.eql(u8, rest[0], "quicksilver")) {
            try cmdRuntime(gpa, io, &.{"update"});
            return;
        }
        try cmdInstall(gpa, io, init.environ_map, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "resolve")) {
        try cmdResolve(gpa, io, init.environ_map, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "verify")) {
        try cmdVerify(gpa, io);
        return;
    }
    if (std.mem.eql(u8, cmd, "scan")) {
        const default_targets = [_][]const u8{manifest.STORE_DIR};
        const targets: []const []const u8 = if (rest.len > 0) rest else &default_targets;

        var total_files: usize = 0;
        var total_bytes: u64 = 0;
        var total_high: usize = 0;
        var total_medium: usize = 0;
        var had_error = false;

        for (targets) |target| {
            var rep = scanner.scanPath(gpa, target) catch |err| {
                std.debug.print("qpk scan: failed to scan '{s}': {s}\n", .{ target, @errorName(err) });
                had_error = true;
                continue;
            };
            defer rep.deinit();

            for (rep.findings.items) |f| {
                if (f.line > 0) {
                    std.debug.print("[{s}] {s}:{d} ({s}): {s}\n", .{ f.severity.label(), f.path, f.line, f.rule, f.detail });
                } else {
                    std.debug.print("[{s}] {s} ({s}): {s}\n", .{ f.severity.label(), f.path, f.rule, f.detail });
                }
            }
            total_files += rep.files_scanned;
            total_bytes +|= rep.bytes_scanned;
            total_high += rep.high_count;
            total_medium += rep.medium_count;
        }

        std.debug.print("qpk scan: {d} files ({d} bytes) -> {d} HIGH, {d} MED findings\n", .{
            total_files,
            total_bytes,
            total_high,
            total_medium,
        });
        if (total_high > 0) std.process.exit(2);
        if (had_error) std.process.exit(1);
        return;
    }
    if (std.mem.eql(u8, cmd, "skill")) {
        if (rest.len == 0 or std.mem.eql(u8, rest[0], "print")) {
            if (rest.len > 1) {
                std.debug.print("qpk skill print: unexpected argument '{s}'\n", .{rest[1]});
                std.process.exit(1);
            }
            try std.Io.File.stdout().writeStreamingAll(io, SKILL_MD);
            return;
        }
        if (std.mem.eql(u8, rest[0], "install")) {
            var local = false;
            for (rest[1..]) |a| {
                if (std.mem.eql(u8, a, "--local")) {
                    local = true;
                } else if (std.mem.eql(u8, a, "--global")) {
                    local = false;
                } else {
                    std.debug.print("qpk skill install: unknown option '{s}' (expected --global|--local)\n", .{a});
                    std.process.exit(1);
                }
            }
            const dst_dir = if (local)
                try gpa.dupe(u8, ".agents/skills/quickpack")
            else blk_h: {
                const home_c = std.c.getenv("HOME") orelse return error.MissingHome;
                const home = std.mem.span(home_c);
                if (home.len == 0) return error.MissingHome;
                break :blk_h try std.fmt.allocPrint(gpa, "{s}/.agents/skills/quickpack", .{home});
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

    // npm-style shorthand: if `cmd` matches a `scripts:` entry in `quickpack.yaml`, run it!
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
