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
const semver = @import("semver.zig");
const adapter = @import("adapter.zig");
const license = @import("license.zig");
const recipe = @import("recipe.zig");

const VERSION = "0.6.0";
const SKILL_MD = @embedFile("quickpack_skill");

const USAGE =
    \\qpk (Quickpack) — Package manager, script runner & runtime updater for Quicksilver
    \\
    \\Usage:
    \\  qpk tree                                 Show locked dependency edges and local paths
    \\  qpk why <name>                           Show all parents back to the project
    \\  qpk path <name> [--from <parent>]        Print the selected local installation path
    \\  qpk patch edit <dep> <file>              Copy installed file into patches/<dep>/ for editing
    \\  qpk patch add <dep> <diff>               Register a project-relative unified diff
    \\  qpk patch list <dep>                     Show patches in application order
    \\  qpk patch remove <dep> <path>            Unregister patch, keep file. Reinstall to apply changes
    \\  qpk init [name]                          Create quickpack.yaml + .quickpack/
    \\  qpk add <spec> [--name <n>] [--kind <k>] [--subdir <p>] [--version <range>] [--sha256 <hex>] [--build <cmd>] [--endpoint <ep>] [--no-install]
    \\                                           Add backend/weight/kernel/model/lib/asset & install
    \\    Specs (support monorepo `//<subdir>` and npm SemVer `@^0.2.0`, `@~1.2.3`, `@1.2.x`, `@*`):
    \\      backend:<metal|cuda>[@ref|^range]
    \\                                           Quicksilver GPU engine backend extension (quickmetal/quickcuda)
    \\      hf://org/model[//subdir][@rev]       Hugging Face repo (weights)
    \\      github:owner/repo[//subdir][@ref|^range]
    \\                                           GitHub repo, monorepo subdir & SemVer range/tag (kernels/libs/backends)
    \\      git:https://host/repo.git[//subdir][@ref|^range]
    \\      git+https://host/repo.git[//subdir][@ref|^range]
    \\                                           Custom Git server (HTTPS or SSH)
    \\      https://host/file.tar.gz[//subdir][#sha256=...]
    \\                                           Direct URL asset or archive subdir
    \\      ../local-pkg | /absolute/path | file:///path | path:../local-pkg[//subdir]          Local directory or monorepo subdir package
    \\  qpk remove <name>                        Remove dependency from quickpack.yaml
    \\  qpk approve <name> [--endpoint <ep>] [--recipe <path>]   Grant a local permit for these exact build inputs
    \\  qpk install | i [name|spec...] [--frozen] [--offline] [--endpoint <ep>] [--device <dev>] [--recipe <file>...] [--allow-builds | --no-build]
    \\                                           Install dependencies into .quickpack/ (honoring quickpack.lock & recipes) & write quickpack.lock
    \\  qpk update [name...] [--endpoint <ep>] [--device <dev>] [--recipe <file>...] [--allow-builds | --no-build]
    \\                                           Re-resolve highest satisfying SemVer tags (or `qpk update quicksilver`) & refresh quickpack.lock
    \\  qpk recipe inspect <file> [--endpoint <ep>] [--device <dev>]
    \\                                           Inspect an external device recipe, its target predicates, overrides, patches & host match
    \\  qpk recipe apply <file> [--endpoint <ep>] [--device <dev>] [--no-build]
    \\                                           Install dependencies with an external device recipe applied (alias for `qpk install --recipe <file>`)
    \\  qpk adapt <dir> [--name <n>] [--kind <k>] [--overlay <file>] [--write]
    \\                                           Inspect a non-Quicksilver repo (Cargo/CMake/Zig/Make/HF) & print/write its synthesized quickpack.yaml
    \\  qpk resolve [dep] [--endpoint <metal|cuda|cpu>] [--device <dev>] [--recipe <file>...]
    \\                                           Resolve per-endpoint module entrypoint (library, symbol, build)
    \\  qpk verify [--recipe <file>...] [--device <dev>]
    \\                                           Verify every installed file & locked patch in .quickpack/ against quickpack.lock
    \\  qpk scan [path...]                       Paranoid static supply-chain security + license scan (default: .quickpack)
    \\  qpk licenses [--write-notices [path]]    Audit SPDX licenses & attribution across all installed packages
    \\  qpk notices [--write [path]]             Generate deterministic THIRD_PARTY_NOTICES.md attribution bundle
    \\  qpk publish [dir] [--version <x.y.z> | --bump <patch|minor|major>] [--notices <path>] [--dry-run] [--tag]
    \\                                           Validate, scan, license-check, update notices & compute/create SemVer git tag
    \\  qpk skill [print|install [--global|--local]]
    \\                                           Print or install the bundled paranoid `quickpack` agent skill
    \\  qpk list | ls | status [--endpoint <ep>] [--device <dev>] [--recipe <file>...]
    \\                                           List configured entrypoints, dependencies (subdir + SemVer + recipe + locked state), and scripts
    \\  qpk run [--recipe <file>...] [--device <dev>] [--endpoint <ep>] <script> [-- args...]
    \\                                           Run a `scripts:` entry with .quickpack, endpoint & recipe env/settings injected
    \\  qpk runtime <install|use|update|list|which|rollback> [ver] [--repo <url>] [--allow-builds]
    \\                                           Manage Quicksilver runtime versions (like nvm/volta)
    \\  qpk rollback                             Restore the previous project installation offline
    \\  qpk gc [--dry-run]                       Collect unreachable unpinned history
    \\  qpk clean                                Remove .quickpack/ local store
    \\  qpk <script> [-- args...]                Shorthand for `qpk run <script>`
    \\
;

const INIT_ENTRYPOINTS_COMMENT =
    \\
    \\# Optional per-endpoint module entrypoints (`qpk resolve [--endpoint <metal|cuda|cpu>]`):
    \\# entrypoints:
    \\#   default:
    \\#     library: zig-out/lib/libmyplugin.dylib
    \\#     symbol: qs_plugin_init
    \\#     shutdown_symbol: qs_plugin_shutdown
    \\#   metal:
    \\#     library: zig-out/lib/libmyplugin.dylib
    \\#     symbol: qs_plugin_init_metal
    \\#     build: zig build -Doptimize=ReleaseFast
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
            std.debug.print("qpk: AMD backends are excluded from this release\n", .{});
        } else if (err == error.InvalidSubdir) {
            std.debug.print("qpk: invalid monorepo 'subdir' path in '{s}' (traversal, absolute path, backslash, NUL, or .git rejected)\n", .{manifest.MANIFEST_FILE});
        } else if (err == error.InvalidVersion) {
            std.debug.print("qpk: invalid SemVer version range in '{s}'\n", .{manifest.MANIFEST_FILE});
        } else if (err == error.InvalidAdapter) {
            std.debug.print("qpk: invalid package 'adapter:' configuration in '{s}'\n", .{manifest.MANIFEST_FILE});
        } else if (err == error.InvalidLicensePolicy) {
            std.debug.print("qpk: invalid 'licenses:' policy in '{s}'\n", .{manifest.MANIFEST_FILE});
        } else if (err == error.InvalidPatch) {
            std.debug.print("qpk: invalid 'patches:' entry in '{s}'\n", .{manifest.MANIFEST_FILE});
        } else if (err == error.InvalidLimits) {
            std.debug.print("qpk: invalid 'limits:' entry in '{s}' (expected positive integer 'entries' and/or 'bytes')\n", .{manifest.MANIFEST_FILE});
        }
        return err;
    };
}

const RecipeContext = struct {
    probe: recipe.OwnedHostProbe,
    applied: recipe.AppliedRecipes,

    pub fn deinit(self: *RecipeContext, allocator: std.mem.Allocator) void {
        self.probe.deinit(allocator);
        self.applied.deinit();
    }
};

fn collectAndApplyRecipes(
    allocator: std.mem.Allocator,
    io: std.Io,
    env_map: *const std.process.Environ.Map,
    m: *manifest.Manifest,
    cli_recipes: []const []const u8,
    explicit_ep: ?[]const u8,
    explicit_device: ?[]const u8,
) !RecipeContext {
    var probe = try recipe.detectHostProbeWithIoAlloc(allocator, io, explicit_ep, explicit_device, env_map);
    errdefer probe.deinit(allocator);

    var applied = recipe.AppliedRecipes.init(allocator);
    errdefer applied.deinit();
    try applied.applyProfile(probe.asProbe());

    var paths: std.ArrayListUnmanaged([]const u8) = .empty;
    defer paths.deinit(allocator);

    // 1. Environment variable `QPK_RECIPES` (colon or comma separated).
    if (env_map.get("QPK_RECIPES")) |env_val| {
        var it = std.mem.tokenizeAny(u8, env_val, ":,");
        while (it.next()) |raw| {
            const p = std.mem.trim(u8, raw, " \t\r\n");
            if (p.len > 0) try paths.append(allocator, p);
        }
    }
    // 2. Explicit `--recipe <path>` CLI flags (later wins deterministically).
    for (cli_recipes) |rp| {
        if (rp.len > 0) try paths.append(allocator, rp);
    }

    for (paths.items) |rp| {
        var r = recipe.Recipe.loadFromFile(allocator, io, rp) catch |err| {
            std.debug.print("qpk: failed to load recipe '{s}': {s}\n", .{ rp, @errorName(err) });
            return err;
        };
        defer r.deinit();

        const did_apply = try recipe.applyRecipeToManifest(allocator, m, &r, probe.asProbe(), &applied);
        if (did_apply) {
            std.debug.print("qpk: applied recipe '{s}' ({s}) for endpoint={s}", .{
                r.name,
                rp,
                probe.endpoint,
            });
            if (probe.device) |d| std.debug.print(", device={s}", .{d});
            std.debug.print("\n", .{});
        }
    }

    return .{
        .probe = probe,
        .applied = applied,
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
        std.debug.print("qpk add: missing package spec (e.g. backend:metal, hf://org/model@main, or github:owner/repo@v1)\n", .{});
        return error.InvalidArgs;
    }
    const spec_str = args[0];
    var explicit_name: ?[]const u8 = null;
    var explicit_kind: ?manifest.DepKind = null;
    var explicit_subdir: ?[]const u8 = null;
    var explicit_version: ?[]const u8 = null;
    var explicit_sha: ?[]const u8 = null;
    var explicit_build: ?[]const u8 = null;
    var explicit_ep: ?[]const u8 = null;
    var no_install = false;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--name") and i + 1 < args.len) {
            i += 1;
            explicit_name = args[i];
        } else if (std.mem.startsWith(u8, args[i], "--name=")) {
            explicit_name = args[i]["--name=".len..];
        } else if (std.mem.eql(u8, args[i], "--kind") and i + 1 < args.len) {
            i += 1;
            explicit_kind = manifest.DepKind.fromString(args[i]) orelse return error.InvalidKind;
        } else if (std.mem.startsWith(u8, args[i], "--kind=")) {
            explicit_kind = manifest.DepKind.fromString(args[i]["--kind=".len..]) orelse return error.InvalidKind;
        } else if (std.mem.eql(u8, args[i], "--subdir") and i + 1 < args.len) {
            i += 1;
            explicit_subdir = args[i];
        } else if (std.mem.startsWith(u8, args[i], "--subdir=")) {
            explicit_subdir = args[i]["--subdir=".len..];
        } else if (std.mem.eql(u8, args[i], "--version") and i + 1 < args.len) {
            i += 1;
            explicit_version = args[i];
        } else if (std.mem.startsWith(u8, args[i], "--version=")) {
            explicit_version = args[i]["--version=".len..];
        } else if (std.mem.eql(u8, args[i], "--sha256") and i + 1 < args.len) {
            i += 1;
            explicit_sha = args[i];
        } else if (std.mem.startsWith(u8, args[i], "--sha256=")) {
            explicit_sha = args[i]["--sha256=".len..];
        } else if (std.mem.eql(u8, args[i], "--build") and i + 1 < args.len) {
            i += 1;
            explicit_build = args[i];
        } else if (std.mem.startsWith(u8, args[i], "--build=")) {
            explicit_build = args[i]["--build=".len..];
        } else if (std.mem.eql(u8, args[i], "--endpoint") and i + 1 < args.len) {
            i += 1;
            explicit_ep = args[i];
        } else if (std.mem.startsWith(u8, args[i], "--endpoint=")) {
            explicit_ep = args[i]["--endpoint=".len..];
        } else if (std.mem.eql(u8, args[i], "--no-install")) {
            no_install = true;
        } else return error.InvalidArgs;
    }

    var m = try readManifest(allocator, io);
    defer m.deinit();

    var dep = manifest.parseShorthandSpec(allocator, spec_str, explicit_name, explicit_kind) catch |err| {
        if (err == error.UnsupportedBackendRdna) {
            std.debug.print("qpk add: AMD backends are excluded from this release\n", .{});
        } else if (err == error.InvalidSubdir) {
            std.debug.print("qpk add: invalid monorepo subdir in '{s}' (path traversal, absolute path, backslash, NUL, or .git rejected)\n", .{spec_str});
        } else if (err == error.InvalidVersion) {
            std.debug.print("qpk add: invalid SemVer version range in '{s}'\n", .{spec_str});
        }
        return err;
    };
    var dep_owned = true;
    errdefer if (dep_owned) dep.deinit(allocator);
    if (explicit_subdir) |sd| {
        if (!manifest.isSafeSubdir(sd)) {
            std.debug.print("qpk add: invalid --subdir '{s}' (path traversal, absolute path, backslash, NUL, or .git rejected)\n", .{sd});
            return error.InvalidSubdir;
        }
        const dup = try allocator.dupe(u8, sd);
        if (dep.subdir) |old| allocator.free(old);
        dep.subdir = dup;
    }
    if (explicit_version) |ver| {
        var r = semver.Range.parse(allocator, ver) catch {
            std.debug.print("qpk add: invalid --version SemVer range '{s}'\n", .{ver});
            return error.InvalidVersion;
        };
        r.deinit(allocator);
        const dup = try allocator.dupe(u8, ver);
        if (dep.version) |old| allocator.free(old);
        dep.version = dup;
        if (dep.rev) |old_rev| {
            allocator.free(old_rev);
            dep.rev = null;
        }
    }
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
    const install_args: []const []const u8 = if (explicit_ep) |ep| &.{ "--endpoint", ep, dep_name } else &.{dep_name};
    try saveAndInstall(allocator, io, env_map, &m, if (no_install) null else install_args);
    std.debug.print("qpk: added '{s}' to {s}\n", .{ dep_name, manifest.MANIFEST_FILE });

}

fn saveAndInstall(
    allocator: std.mem.Allocator,
    io: std.Io,
    env_map: *const std.process.Environ.Map,
    m: *const manifest.Manifest,
    args: ?[]const []const u8,
) !void {
    const before = try std.Io.Dir.cwd().readFileAlloc(io, manifest.MANIFEST_FILE, allocator, .limited(4 * 1024 * 1024));
    defer allocator.free(before);
    const proposed = try m.serialize(allocator);
    defer allocator.free(proposed);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = manifest.MANIFEST_FILE, .data = proposed });
    errdefer {
        // Never overwrite edits made while a fetch was in progress.
        if (std.Io.Dir.cwd().readFileAlloc(io, manifest.MANIFEST_FILE, allocator, .limited(4 * 1024 * 1024))) |now| {
            defer allocator.free(now);
            if (std.mem.eql(u8, now, proposed)) {
                std.Io.Dir.cwd().writeFile(io, .{ .sub_path = manifest.MANIFEST_FILE, .data = before }) catch
                    std.debug.print("qpk: failed to restore quickpack.yaml\n", .{});
            }
        } else |_| {}
    }
    if (args) |install_args| try cmdInstallWithMode(allocator, io, env_map, install_args, false);
}

fn cmdRemove(allocator: std.mem.Allocator, io: std.Io, env: *const std.process.Environ.Map, args: []const []const u8) !void {
    if (args.len == 0) return error.InvalidArgs;
    var m = try readManifest(allocator, io);
    defer m.deinit();
    if (!m.removeDep(args[0])) {
        std.debug.print("qpk: dependency '{s}' not found\n", .{args[0]});
        return error.NotFound;
    }
    const resolution = @import("resolution.zig");
    const activation = @import("activation.zig");
    var lock = try resolution.load(allocator, io, false);
    defer lock.deinit();
    const observed_epoch = try activation.readEpoch(allocator, io, ".qpk-history");
    const cwd = std.Io.Dir.cwd();
    const before = try cwd.readFileAlloc(io, manifest.MANIFEST_FILE, allocator, .limited(4 * 1024 * 1024));
    defer allocator.free(before);
    try writeManifest(allocator, io, &m);
    errdefer cwd.writeFile(io, .{ .sub_path = manifest.MANIFEST_FILE, .data = before }) catch {};
    if (lock.findEntry(args[0]) != null) {
        var rc = try collectAndApplyRecipes(allocator, io, env, &m, &.{}, null, null);
        defer rc.deinit(allocator);
        const inputs = try resolution.prepare(&m, env.get("QPK_RECIPES") orelse "", &.{});
        _ = try fetcher.installTransactional(allocator, io, &m, &lock, &.{}, rc.probe.endpoint, .{
            .remove_root = args[0],
            .device = rc.probe.device,
            .expected_epoch = observed_epoch,
            .recipe_digest = inputs,
        });
    }
    std.debug.print("qpk: removed '{s}' from {s}\n", .{ args[0], manifest.MANIFEST_FILE });
}

fn cmdInstall(
    allocator: std.mem.Allocator,
    io: std.Io,
    env_map: *const std.process.Environ.Map,
    raw_args: []const []const u8,
) !void {
    return cmdInstallWithMode(allocator, io, env_map, raw_args, false);
}

fn cmdInstallWithMode(
    allocator: std.mem.Allocator,
    io: std.Io,
    env_map: *const std.process.Environ.Map,
    raw_args: []const []const u8,
    allow_update: bool,
) anyerror!void {
    var explicit_ep: ?[]const u8 = null;
    var explicit_dev: ?[]const u8 = null;
    const resolution = @import("resolution.zig");
    var frozen = false;
    var offline = false;
    var no_build = false;
    var allow_builds = false;
    var request: ?@import("approval.zig").Request = null;
    var cli_recipes: std.ArrayListUnmanaged([]const u8) = .empty;
    defer cli_recipes.deinit(allocator);
    var filter_names: std.ArrayListUnmanaged([]const u8) = .empty;
    defer filter_names.deinit(allocator);
    var inline_specs: std.ArrayListUnmanaged([]const u8) = .empty;
    defer inline_specs.deinit(allocator);

    var ai: usize = 0;
    while (ai < raw_args.len) : (ai += 1) {
        const arg = raw_args[ai];
        if (std.mem.eql(u8, arg, "--endpoint")) {
            if (ai + 1 >= raw_args.len) return error.InvalidArgs;
            ai += 1;
            explicit_ep = raw_args[ai];
        } else if (std.mem.startsWith(u8, arg, "--endpoint=")) {
            explicit_ep = arg["--endpoint=".len..];
        } else if (std.mem.eql(u8, arg, "--device")) {
            if (ai + 1 >= raw_args.len) return error.InvalidArgs;
            ai += 1;
            explicit_dev = raw_args[ai];
        } else if (std.mem.startsWith(u8, arg, "--device=")) {
            explicit_dev = arg["--device=".len..];
        } else if (std.mem.eql(u8, arg, "--recipe")) {
            if (ai + 1 >= raw_args.len) return error.InvalidArgs;
            ai += 1;
            try cli_recipes.append(allocator, raw_args[ai]);
        } else if (std.mem.startsWith(u8, arg, "--recipe=")) {
            try cli_recipes.append(allocator, arg["--recipe=".len..]);
        } else if (std.mem.eql(u8, arg, "--no-build")) {
            no_build = true;
        } else if (std.mem.eql(u8, arg, "--approve-build")) {
            ai += 1;
            if (request != null or ai >= raw_args.len or !manifest.isSafeName(raw_args[ai])) return error.InvalidArgs;
            request = .{ .name = raw_args[ai] };
        } else if (std.mem.eql(u8, arg, "--allow-builds")) {
            allow_builds = true;
        } else if (std.mem.eql(u8, arg, "--frozen")) {
            frozen = true;
        } else if (std.mem.eql(u8, arg, "--offline")) {
            offline = true;
        } else if (std.mem.startsWith(u8, arg, "-")) {
            return error.InvalidArgs;
        } else if (!allow_update and manifest.looksLikeShorthandSpec(arg)) {
            try inline_specs.append(allocator, arg);
        } else {
            try filter_names.append(allocator, arg);
        }
    }

    if (allow_builds and no_build) return error.InvalidArgs;
    if (request != null and (allow_builds or frozen or offline or inline_specs.items.len != 0 or filter_names.items.len != 0)) return error.InvalidArgs;
    const locked_mode = frozen or offline;
    if (locked_mode and (allow_update or inline_specs.items.len != 0 or filter_names.items.len != 0)) return error.InvalidArgs;
    const activation = @import("activation.zig");
    var lf = try resolution.load(allocator, io, locked_mode or allow_update);
    defer lf.deinit();
    const observed_epoch = try activation.readEpoch(allocator, io, ".qpk-history");

    var m = try readManifest(allocator, io);
    defer m.deinit();

    // Resolve the whole batch against one manifest and publish one generation.
    if (inline_specs.items.len > 0) {
        var names: std.StringHashMapUnmanaged(void) = .empty;
        defer names.deinit(allocator);
        for (inline_specs.items) |spec| {
            var dep = try manifest.parseShorthandSpec(allocator, spec, null, null);
            errdefer dep.deinit(allocator);
            if ((try names.getOrPut(allocator, dep.name)).found_existing) return error.DuplicateDependency;
            try filter_names.append(allocator, dep.name);
            _ = m.removeDep(dep.name);
            try m.deps.append(allocator, dep);
        }
        if (explicit_ep) |ep| try filter_names.appendSlice(allocator, &.{ "--endpoint", ep });
        if (explicit_dev) |dev| try filter_names.appendSlice(allocator, &.{ "--device", dev });
        for (cli_recipes.items) |recipe_path| try filter_names.appendSlice(allocator, &.{ "--recipe", recipe_path });
        if (allow_builds) try filter_names.append(allocator, "--allow-builds");
        if (no_build) try filter_names.append(allocator, "--no-build");
        return saveAndInstall(allocator, io, env_map, &m, filter_names.items);
    }

    var rc = try collectAndApplyRecipes(allocator, io, env_map, &m, cli_recipes.items, explicit_ep, explicit_dev);
    defer rc.deinit(allocator);

    // A direct approval should resolve just that root and its dependencies.
    // Transitive approvals still need the full graph to locate their slot.
    if (request) |r| {
        if (m.findDepConst(r.name) != null) try filter_names.append(allocator, r.name);
    }
    for (filter_names.items) |name| {
        const dep = m.findDepConst(name) orelse {
            std.debug.print("qpk: unknown dependency '{s}'\n", .{name});
            return error.UnknownDependency;
        };
        if (!dep.matchesEndpoint(rc.probe.endpoint)) {
            fetcher.reportUnsupportedEndpoint(dep, rc.probe.endpoint);
            fetcher.reportUnsupportedEndpointHint();
            return error.UnsupportedEndpoint;
        }
    }
    const inputs = try resolution.prepare(&m, env_map.get("QPK_RECIPES") orelse "", cli_recipes.items);
    var expected_fingerprint: ?[64]u8 = null;
    var sort_lists = true;
    if (locked_mode) {
        // Locks written before endpoints:/files: were canonicalized carry a
        // fingerprint computed in declaration order. Replay those with the
        // legacy order so an unchanged manifest does not report drift.
        var expected = try lf.fingerprint(&m, rc.probe.endpoint, rc.probe.device, allow_builds, inputs);
        if (lf.resolution) |locked| {
            if (!std.mem.eql(u8, &locked, &expected)) {
                const legacy = try lf.fingerprintOrder(&m, rc.probe.endpoint, rc.probe.device, allow_builds, inputs, false);
                if (std.mem.eql(u8, &locked, &legacy)) {
                    expected = legacy;
                    sort_lists = false;
                }
            }
        }
        switch (try resolution.preflight(io, &lf, &m, rc.probe.endpoint, expected, offline)) {
            .warm => {
                try fetcher.runtimeLibraries(allocator, manifest.STORE_DIR, &lf, null);
                std.debug.print("qpk: verified {d} locked packages from local store\n", .{lf.entries.items.len});
                return;
            },
            .stage => {
                if (offline) return error.StoreMiss;
                expected_fingerprint = expected;
            },
        }
    }

    try fetcher.checkpoint("pause:before-lock");
    const installed = try fetcher.installTransactional(
        allocator,
        io,
        &m,
        &lf,
        filter_names.items,
        rc.probe.endpoint,
        .{
            .allow_update = allow_update,
            .run_builds = allow_builds,
            .request = if (request) |*r| r else null,
            .device = rc.probe.device,
            .recipe_digest = inputs,
            .expected_fingerprint = expected_fingerprint,
            .expected_epoch = observed_epoch,
            .sort_lists = sort_lists,
            .recipe_env = if (rc.applied.env.count() > 0) &rc.applied.env else null,
        },
    );

    if (frozen) {
        std.debug.print("qpk: installed {d} packages matching the frozen lock\n", .{installed});
        return;
    }
    if (request != null) {
        std.debug.print("qpk: approved {s}. No builds executed or packages activated.\n", .{request.?.name});
        return;
    }
    std.debug.print("qpk: done ({d} package(s) {s}, wrote {s})\n", .{
        installed,
        if (allow_update) "updated" else "installed",
        manifest.LOCK_FILE,
    });
}

fn cmdAdapt(
    allocator: std.mem.Allocator,
    io: std.Io,
    args: []const []const u8,
) !void {
    var target_dir: ?[]const u8 = null;
    var explicit_name: ?[]const u8 = null;
    var explicit_kind: manifest.DepKind = .lib;
    var overlay_path: ?[]const u8 = null;
    var write_manifest = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--write")) {
            write_manifest = true;
        } else if (std.mem.eql(u8, arg, "--name") and i + 1 < args.len) {
            i += 1;
            explicit_name = args[i];
        } else if (std.mem.startsWith(u8, arg, "--name=")) {
            explicit_name = arg["--name=".len..];
        } else if (std.mem.eql(u8, arg, "--kind") and i + 1 < args.len) {
            i += 1;
            explicit_kind = manifest.DepKind.fromString(args[i]) orelse return error.InvalidKind;
        } else if (std.mem.startsWith(u8, arg, "--kind=")) {
            explicit_kind = manifest.DepKind.fromString(arg["--kind=".len..]) orelse return error.InvalidKind;
        } else if (std.mem.eql(u8, arg, "--overlay") and i + 1 < args.len) {
            i += 1;
            overlay_path = args[i];
        } else if (std.mem.startsWith(u8, arg, "--overlay=")) {
            overlay_path = arg["--overlay=".len..];
        } else if (std.mem.startsWith(u8, arg, "-")) {
            std.debug.print("qpk adapt: unknown option '{s}'\n", .{arg});
            std.process.exit(1);
        } else if (target_dir == null) {
            target_dir = arg;
        } else {
            std.debug.print("qpk adapt: unexpected argument '{s}'\n", .{arg});
            std.process.exit(1);
        }
    }

    const dir = target_dir orelse ".";
    var loaded_ov: ?adapter.AdapterOverlay = null;
    defer if (loaded_ov) |*ov| ov.deinit(allocator);
    if (overlay_path) |op| {
        loaded_ov = try adapter.AdapterOverlay.loadRecipeFile(allocator, io, op);
    }

    var root_m_opt: ?manifest.Manifest = readManifest(allocator, io) catch null;
    defer if (root_m_opt) |*rm| rm.deinit();
    const policy_opt: ?*const license.LicensePolicy = if (root_m_opt) |*rm|
        (if (rm.license_policy) |*lp| lp else null)
    else
        null;

    // Mandatory fail-closed license compliance check on adapted package directory!
    const detected_lic = try fetcher.runLicenseCheck(allocator, io, dir, explicit_name orelse dir, explicit_kind, policy_opt);
    defer if (detected_lic) |dl| allocator.free(dl);

    var adapted = try adapter.detectAndSynthesize(
        allocator,
        io,
        dir,
        explicit_name orelse "",
        explicit_kind,
        if (loaded_ov) |*ov| ov else null,
    );
    defer adapted.deinit(allocator);

    if (adapted.kind == .native_quickpack) {
        std.debug.print("qpk adapt: '{s}' already has a native '{s}' (license={s})\n", .{
            dir,
            manifest.MANIFEST_FILE,
            detected_lic orelse "UNKNOWN",
        });
        return;
    }

    std.debug.print("# qpk adapt: detected adapter={s}", .{adapted.kind.asString()});
    if (adapted.language) |l| std.debug.print(", language={s}", .{l});
    if (detected_lic) |dl| std.debug.print(", license={s}", .{dl});
    std.debug.print("\n", .{});

    if (adapted.synthesized_yaml) |yaml_text| {
        if (write_manifest) {
            try adapter.writeStandaloneManifest(allocator, io, dir, &adapted);
            std.debug.print("qpk adapt: wrote '{s}/{s}' (adapter={s})\n", .{
                std.mem.trimEnd(u8, dir, "/"),
                manifest.MANIFEST_FILE,
                adapted.kind.asString(),
            });
        } else {
            try std.Io.File.stdout().writeStreamingAll(io, yaml_text);
        }
    }
}

fn cmdResolve(
    allocator: std.mem.Allocator,
    io: std.Io,
    env_map: *const std.process.Environ.Map,
    args: []const []const u8,
) !void {
    var dep_opt: ?[]const u8 = null;
    var explicit_ep: ?[]const u8 = null;
    var explicit_dev: ?[]const u8 = null;
    var cli_recipes: std.ArrayListUnmanaged([]const u8) = .empty;
    defer cli_recipes.deinit(allocator);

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
        } else if (std.mem.eql(u8, arg, "--device")) {
            if (i + 1 >= args.len) {
                std.debug.print("qpk resolve: --device requires a value\n", .{});
                std.process.exit(1);
            }
            i += 1;
            explicit_dev = args[i];
        } else if (std.mem.startsWith(u8, arg, "--device=")) {
            explicit_dev = arg["--device=".len..];
        } else if (std.mem.eql(u8, arg, "--recipe")) {
            if (i + 1 >= args.len) {
                std.debug.print("qpk resolve: --recipe requires a path\n", .{});
                std.process.exit(1);
            }
            i += 1;
            try cli_recipes.append(allocator, args[i]);
        } else if (std.mem.startsWith(u8, arg, "--recipe=")) {
            try cli_recipes.append(allocator, arg["--recipe=".len..]);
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

    var probe = recipe.detectHostProbeWithIoAlloc(allocator, io, explicit_ep, explicit_dev, env_map) catch {
        std.debug.print("qpk resolve: invalid endpoint or device profile\n", .{});
        std.process.exit(1);
    };
    defer probe.deinit(allocator);
    const active_endpoint = probe.endpoint;

    var resolved_opt: ?manifest.EntrypointSpec = null;
    defer if (resolved_opt) |*ep_clean| ep_clean.deinit(allocator);

    if (dep_opt) |dep_name| {
        if (!manifest.isSafeName(dep_name)) {
            std.debug.print("qpk resolve: invalid dependency name '{s}'\n", .{dep_name});
            std.process.exit(1);
        }

        // First check root manifest entry (supports recipe overrides + consumer overrides + exact store kind).
        var found_via_manifest = false;
        if (std.Io.Dir.cwd().readFileAlloc(io, manifest.MANIFEST_FILE, allocator, .limited(4 * 1024 * 1024))) |root_txt| {
            defer allocator.free(root_txt);
            var root_m = try manifest.Manifest.parseFromYaml(allocator, root_txt);
            defer root_m.deinit();
            var rc = try collectAndApplyRecipes(allocator, io, env_map, &root_m, cli_recipes.items, explicit_ep, explicit_dev);
            defer rc.deinit(allocator);
            if (root_m.findDepConst(dep_name)) |d| {
                found_via_manifest = true;
                const rel = try d.installRelPath(allocator);
                defer allocator.free(rel);
                resolved_opt = try manifest.loadDepEntrypoint(allocator, io, d, rel, rc.probe.endpoint);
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
        var m = blk_rm: {
            if (manifest.loadDepManifest(allocator, io, ".")) |maybe_m| {
                if (maybe_m) |loaded| break :blk_rm loaded;
            } else |err| return err;
            break :blk_rm try readManifest(allocator, io);
        };
        defer m.deinit();
        var rc = try collectAndApplyRecipes(allocator, io, env_map, &m, cli_recipes.items, explicit_ep, explicit_dev);
        defer rc.deinit(allocator);
        if (m.resolveEntrypoint(rc.probe.endpoint)) |root_ep| {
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

fn cmdVerify(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    // Accept --recipe / --device cleanly for CLI symmetry across subcommands.
    var ai: usize = 0;
    while (ai < args.len) : (ai += 1) {
        const arg = args[ai];
        if (std.mem.eql(u8, arg, "--recipe") or std.mem.eql(u8, arg, "--device")) {
            if (ai + 1 >= args.len) return error.InvalidArgs;
            ai += 1;
        } else if (std.mem.startsWith(u8, arg, "--recipe=") or std.mem.startsWith(u8, arg, "--device=")) {
            continue;
        } else if (std.mem.startsWith(u8, arg, "-")) {
            std.debug.print("qpk verify: unknown option '{s}'\n", .{arg});
            return error.InvalidArgs;
        }
    }

    const text = std.Io.Dir.cwd().readFileAlloc(io, manifest.LOCK_FILE, allocator, .limited(4 * 1024 * 1024)) catch {
        std.debug.print("qpk verify: '{s}' not found (run `qpk install` first)\n", .{manifest.LOCK_FILE});
        return error.LockfileNotFound;
    };
    defer allocator.free(text);
    var lf = try manifest.Lockfile.parseFromYaml(allocator, text);
    defer lf.deinit();

    var ok: usize = 0;
    for (lf.entries.items) |*e| {
        if (!std.mem.startsWith(u8, e.install_path, manifest.STORE_DIR ++ "/") or !manifest.isSafeRelPath(e.install_path)) {
            std.debug.print("qpk verify: FAIL {s}: unsafe install_path '{s}'\n", .{ e.name, e.install_path });
            return error.InvalidPath;
        }
        const got = try fetcher.sha256Path(allocator, e.install_path);
        if (!std.ascii.eqlIgnoreCase(e.sha256, &got)) {
            std.debug.print("qpk verify: FAIL {s} ({s}): expected {s}, got {s}\n", .{ e.name, e.install_path, e.sha256, got });
            return error.HashMismatch;
        }
        // Verify every locked patch file bit-for-bit so tampered or missing patches fail closed!
        for (e.patches.items) |lp| {
            if (!manifest.isSafePatchSourcePath(lp.path)) {
                std.debug.print("qpk verify: FAIL {s}: unsafe locked patch path '{s}'\n", .{ e.name, lp.path });
                return error.InvalidPath;
            }
            const patch_got = fetcher.sha256File(allocator, lp.path) catch {
                std.debug.print("qpk verify: FAIL {s}: locked patch file '{s}' missing or unreadable\n", .{ e.name, lp.path });
                return error.HashMismatch;
            };
            if (!std.ascii.eqlIgnoreCase(lp.sha256, &patch_got)) {
                std.debug.print("qpk verify: FAIL {s}: tampered patch '{s}' (expected {s}, got {s})\n", .{ e.name, lp.path, lp.sha256, patch_got });
                return error.HashMismatch;
            }
        }
        std.debug.print("qpk verify: OK   {s}{s} ({s}", .{
            e.name,
            if (e.transitive) " [transitive]" else "",
            e.sha256[0..@min(e.sha256.len, 16)],
        });
        if (e.recipe) |rn| std.debug.print(", recipe={s}", .{rn});
        if (e.patches.items.len > 0) std.debug.print(", patches={d}", .{e.patches.items.len});
        std.debug.print(")\n", .{});
        ok += 1;
    }
    try fetcher.runtimeLibraries(allocator, manifest.STORE_DIR, &lf, null);
    std.debug.print("qpk verify: all {d} package(s) verified bit-for-bit.\n", .{ok});
}

fn printStrSlice(label: []const u8, items: []const []const u8) void {
    if (items.len == 0) return;
    std.debug.print("  {s}: [", .{label});
    for (items, 0..) |it, idx| {
        if (idx > 0) std.debug.print(", ", .{});
        std.debug.print("{s}", .{it});
    }
    std.debug.print("]\n", .{});
}

fn printMutStrSlice(label: []const u8, items: []const []u8) void {
    if (items.len == 0) return;
    std.debug.print("  {s}: [", .{label});
    for (items, 0..) |it, idx| {
        if (idx > 0) std.debug.print(", ", .{});
        std.debug.print("{s}", .{it});
    }
    std.debug.print("]\n", .{});
}

fn cmdRecipe(
    allocator: std.mem.Allocator,
    io: std.Io,
    env_map: *const std.process.Environ.Map,
    args: []const []const u8,
) !void {
    if (args.len < 2) {
        std.debug.print("qpk recipe: expected `qpk recipe inspect <file> [--endpoint <ep>] [--device <dev|quickdevice.yaml>]` or `qpk recipe apply <file> [...]`\n", .{});
        return error.InvalidArgs;
    }
    const sub = args[0];
    if (std.mem.eql(u8, sub, "apply")) {
        const recipe_file = args[1];
        var fwd: std.ArrayListUnmanaged([]const u8) = .empty;
        defer fwd.deinit(allocator);
        try fwd.append(allocator, "--recipe");
        try fwd.append(allocator, recipe_file);
        for (args[2..]) |a| try fwd.append(allocator, a);
        try cmdInstallWithMode(allocator, io, env_map, fwd.items, false);
        return;
    }
    if (!std.mem.eql(u8, sub, "inspect")) {
        std.debug.print("qpk recipe: unknown subcommand '{s}' (expected inspect|apply)\n", .{sub});
        return error.InvalidArgs;
    }

    var file_opt: ?[]const u8 = null;
    var explicit_ep: ?[]const u8 = null;
    var explicit_dev: ?[]const u8 = null;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--endpoint") and i + 1 < args.len) {
            i += 1;
            explicit_ep = args[i];
        } else if (std.mem.startsWith(u8, arg, "--endpoint=")) {
            explicit_ep = arg["--endpoint=".len..];
        } else if (std.mem.eql(u8, arg, "--device") and i + 1 < args.len) {
            i += 1;
            explicit_dev = args[i];
        } else if (std.mem.startsWith(u8, arg, "--device=")) {
            explicit_dev = arg["--device=".len..];
        } else if (std.mem.startsWith(u8, arg, "-")) {
            std.debug.print("qpk recipe inspect: unknown option '{s}'\n", .{arg});
            return error.InvalidArgs;
        } else if (file_opt == null) {
            file_opt = arg;
        } else {
            return error.InvalidArgs;
        }
    }

    const recipe_path = file_opt orelse return error.InvalidArgs;
    var r = try recipe.Recipe.loadFromFile(allocator, io, recipe_path);
    defer r.deinit();

    var probe = try recipe.detectHostProbeWithIoAlloc(allocator, io, explicit_ep, explicit_dev, env_map);
    defer probe.deinit(allocator);
    const matched = r.target.matches(probe.asProbe());
    if (r.target.mismatchReason(probe.asProbe())) |reason| std.debug.print("Rejected predicate: {s}\n", .{reason});

    std.debug.print("Recipe: {s}@{s} ({s})\n", .{ r.name, r.version, recipe_path });
    if (r.description) |desc| std.debug.print("Description: {s}\n", .{desc});

    std.debug.print("Host probe: endpoint={s}", .{probe.endpoint});
    if (probe.device_id orelse probe.device) |d| std.debug.print(", device={s}", .{d});
    if (probe.chip) |c| std.debug.print(", chip={s}", .{c});
    if (probe.vendor) |v| std.debug.print(", vendor={s}", .{v});
    if (probe.gpu_family) |gf| std.debug.print(", gpu_family={s}", .{gf});
    if (probe.memory_gib) |m| std.debug.print(", vram_gb={d}", .{m});
    if (probe.gpu_cores) |gc| std.debug.print(", gpu_cores={d}", .{gc});
    if (probe.profile_path) |pp| std.debug.print(", profile={s}", .{pp});
    std.debug.print("\n", .{});
    printStrSlice("probe.features", probe.features.items);
    printStrSlice("probe.tags", probe.tags.items);

    std.debug.print("Target predicates:\n", .{});
    printMutStrSlice("endpoints", r.target.endpoints.items);
    printMutStrSlice("devices", r.target.devices.items);
    printMutStrSlice("chips", r.target.chips.items);
    printMutStrSlice("vendors", r.target.vendors.items);
    printMutStrSlice("arches", r.target.arches.items);
    printMutStrSlice("oses", r.target.oses.items);
    printMutStrSlice("gpu_families", r.target.gpu_families.items);
    if (r.target.min_memory_gib) |mv| std.debug.print("  min_vram_gb: {d}\n", .{mv});
    if (r.target.max_memory_gib) |mv| std.debug.print("  max_vram_gb: {d}\n", .{mv});
    if (r.target.min_gpu_cores) |gc| std.debug.print("  min_gpu_cores: {d}\n", .{gc});
    if (r.target.unified_memory) |um| std.debug.print("  unified_memory: {s}\n", .{if (um) "true" else "false"});
    printMutStrSlice("features", r.target.features.items);
    printMutStrSlice("tags", r.target.tags.items);
    std.debug.print("Matches current host: {s}\n", .{if (matched) "YES" else "NO"});

    if (r.env.count() > 0) {
        std.debug.print("Env ({d}):\n", .{r.env.count()});
        var it = r.env.iterator();
        while (it.next()) |kv| {
            std.debug.print("  {s}={s}\n", .{ kv.key_ptr.*, kv.value_ptr.* });
        }
    }
    if (r.settings.count() > 0) {
        std.debug.print("Settings ({d}):\n", .{r.settings.count()});
        var it = r.settings.iterator();
        while (it.next()) |kv| {
            std.debug.print("  {s}={s}\n", .{ kv.key_ptr.*, kv.value_ptr.* });
        }
    }
    if (r.overrides.items.len > 0) {
        std.debug.print("Overrides ({d}):\n", .{r.overrides.items.len});
        for (r.overrides.items) |*ov| {
            std.debug.print("  [{s}] {s}", .{ ov.kind.sectionPrefix(), ov.name });
            if (ov.source) |src| std.debug.print(" source={s}", .{src.asString()});
            if (ov.repo) |repo| std.debug.print(" repo={s}", .{repo});
            if (ov.path) |path| std.debug.print(" path={s}", .{path});
            if (ov.version) |v| std.debug.print(" version={s}", .{v});
            if (ov.rev) |rv| std.debug.print(" rev={s}", .{rv});
            if (ov.subdir) |sd| std.debug.print(" subdir={s}", .{sd});
            if (ov.adapter_overlay != null or ov.adapter_recipe != null) std.debug.print(" [adapter]", .{});
            if (ov.patches.items.len > 0) std.debug.print(" patches={d}", .{ov.patches.items.len});
            std.debug.print("\n", .{});
            for (ov.patches.items) |p| {
                if (p.replace) |rep| {
                    std.debug.print("    patch(replace -> {s}): {s}\n", .{ rep, p.path });
                } else {
                    std.debug.print("    patch(diff): {s}\n", .{p.path});
                }
            }
        }
    }
}

fn printTransitiveTree(
    lf: *const manifest.Lockfile,
    parent_name: []const u8,
    depth: usize,
    ancestors: *[32][]const u8,
    anc_len: usize,
) void {
    if (depth >= 16 or anc_len >= ancestors.len) return;
    for (lf.entries.items) |*le| {
        if (!le.hasRequester(parent_name)) continue;

        var pad: usize = 0;
        while (pad <= depth) : (pad += 1) {
            std.debug.print("  ", .{});
        }
        std.debug.print("└─ [{s}] {s} ({s}", .{ le.kind.sectionPrefix(), le.name, le.source.asString() });
        if (le.subdir) |sd| {
            std.debug.print(", subdir={s}", .{sd});
        }
        if (le.version) |lv| {
            std.debug.print(", locked={s}", .{lv});
        }
        if (le.transitive) {
            std.debug.print(", transitive", .{});
        }

        var is_cycle = false;
        for (ancestors[0..anc_len]) |anc| {
            if (std.mem.eql(u8, anc, le.name)) {
                is_cycle = true;
                break;
            }
        }
        if (is_cycle) {
            std.debug.print(", cycle)\n", .{});
            continue;
        }
        std.debug.print(") -> {s}\n", .{le.install_path});

        ancestors[anc_len] = le.name;
        printTransitiveTree(lf, le.name, depth + 1, ancestors, anc_len + 1);
    }
}

fn loadOptionalLockfile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) manifest.Lockfile {
    const prev = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(4 * 1024 * 1024)) catch return manifest.Lockfile.init(allocator);
    defer allocator.free(prev);
    return manifest.Lockfile.parseFromYaml(allocator, prev) catch manifest.Lockfile.init(allocator);
}

fn cmdLicenses(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    var write_notices = false;
    var notices_path: []const u8 = "THIRD_PARTY_NOTICES.md";

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--write-notices")) {
            write_notices = true;
            if (i + 1 < args.len and !std.mem.startsWith(u8, args[i + 1], "-")) {
                i += 1;
                notices_path = args[i];
            }
        } else if (std.mem.startsWith(u8, arg, "--write-notices=")) {
            write_notices = true;
            notices_path = arg["--write-notices=".len..];
        }
    }

    var m_opt: ?manifest.Manifest = readManifest(allocator, io) catch null;
    defer if (m_opt) |*m| m.deinit();
    const policy_opt: ?*const license.LicensePolicy = if (m_opt) |*m|
        (if (m.license_policy) |*lp| lp else null)
    else
        null;

    var lf = loadOptionalLockfile(allocator, io, manifest.LOCK_FILE);
    defer lf.deinit();

    std.debug.print("License Compliance & Attribution Audit ({d} locked package(s)):\n", .{lf.entries.items.len});
    var blocked_count: usize = 0;
    for (lf.entries.items) |*e| {
        const is_code = e.kind == .backend or e.kind == .kernel or e.kind == .lib;
        var rep = try license.checkPackageLicense(allocator, io, e.install_path, is_code, policy_opt);
        defer rep.deinit();
        const spdx = rep.primary_license orelse (e.license orelse "MISSING");
        const status = if (rep.blocked) "BLOCKED" else "OK";
        std.debug.print("  [{s}] {s} ({s}): spdx={s}, category={s}, license_file={s}, notice={s} -> {s}\n", .{
            e.kind.sectionPrefix(),
            e.name,
            if (e.transitive) "transitive" else "direct",
            spdx,
            rep.primary_category.asString(),
            if (rep.has_license_file) "yes" else "no",
            if (rep.has_notice_file) "yes" else "no",
            status,
        });
        if (rep.blocked) {
            std.debug.print("    reason ({s}): {s}\n", .{
                rep.block_path orelse e.install_path,
                rep.block_reason orelse "disallowed by licenses policy",
            });
            blocked_count += 1;
        }
    }

    if (write_notices) {
        const proj_name = if (m_opt) |*m| m.name else "quicksilver-app";
        const proj_ver = if (m_opt) |*m| m.version else "0.1.0";
        const notices_md = try lf.generateNotices(allocator, io, proj_name, proj_ver);
        defer allocator.free(notices_md);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = notices_path, .data = notices_md });
        std.debug.print("qpk licenses: wrote attribution notices to '{s}'\n", .{notices_path});
    }

    if (blocked_count > 0) {
        std.debug.print("qpk licenses: FAIL ({d} package(s) blocked by license policy)\n", .{blocked_count});
        std.process.exit(2);
    }
}

fn cmdNotices(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    var write_file = false;
    var out_path: []const u8 = "THIRD_PARTY_NOTICES.md";

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--write")) {
            write_file = true;
            if (i + 1 < args.len and !std.mem.startsWith(u8, args[i + 1], "-")) {
                i += 1;
                out_path = args[i];
            }
        } else if (std.mem.startsWith(u8, arg, "--write=")) {
            write_file = true;
            out_path = arg["--write=".len..];
        }
    }

    var m_opt: ?manifest.Manifest = readManifest(allocator, io) catch null;
    defer if (m_opt) |*m| m.deinit();
    var lf = loadOptionalLockfile(allocator, io, manifest.LOCK_FILE);
    defer lf.deinit();

    const proj_name = if (m_opt) |*m| m.name else "quicksilver-app";
    const proj_ver = if (m_opt) |*m| m.version else "0.1.0";
    const notices_md = try lf.generateNotices(allocator, io, proj_name, proj_ver);
    defer allocator.free(notices_md);

    if (write_file) {
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = notices_md });
        std.debug.print("qpk notices: wrote '{s}' ({d} package(s))\n", .{ out_path, lf.entries.items.len });
    } else {
        try std.Io.File.stdout().writeStreamingAll(io, notices_md);
    }
}

fn isMonorepoSubdirGit(allocator: std.mem.Allocator, io: std.Io, pkg_dir: []const u8) bool {
    const res = std.process.run(allocator, io, .{
        .argv = &.{ "git", "-C", pkg_dir, "rev-parse", "--show-prefix" },
        .stdout_limit = .limited(4096),
        .stderr_limit = .limited(4096),
    }) catch return false;
    defer allocator.free(res.stdout);
    defer allocator.free(res.stderr);
    const ok = switch (res.term) {
        .exited => |code| code == 0,
        else => false,
    };
    if (!ok) return false;
    const prefix = std.mem.trim(u8, res.stdout, " \t\r\n/");
    return prefix.len > 0;
}

fn cmdPublish(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    var pkg_dir: []const u8 = ".";
    var pkg_dir_set = false;
    var explicit_ver: ?[]const u8 = null;
    var bump_kind: ?semver.BumpKind = null;
    var notices_opt: ?[]const u8 = null;
    var dry_run = false;
    var create_tag = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--version") and i + 1 < args.len) {
            i += 1;
            explicit_ver = args[i];
        } else if (std.mem.startsWith(u8, arg, "--version=")) {
            explicit_ver = arg["--version=".len..];
        } else if (std.mem.eql(u8, arg, "--bump") and i + 1 < args.len) {
            i += 1;
            bump_kind = semver.BumpKind.fromString(args[i]) orelse return error.InvalidArgs;
        } else if (std.mem.startsWith(u8, arg, "--bump=")) {
            bump_kind = semver.BumpKind.fromString(arg["--bump=".len..]) orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--notices") and i + 1 < args.len) {
            i += 1;
            notices_opt = args[i];
        } else if (std.mem.startsWith(u8, arg, "--notices=")) {
            notices_opt = arg["--notices=".len..];
        } else if (std.mem.eql(u8, arg, "--dry-run")) {
            dry_run = true;
        } else if (std.mem.eql(u8, arg, "--tag")) {
            create_tag = true;
        } else if (std.mem.startsWith(u8, arg, "-")) {
            std.debug.print("qpk publish: unknown option '{s}'\n", .{arg});
            return error.InvalidArgs;
        } else if (!pkg_dir_set) {
            pkg_dir = arg;
            pkg_dir_set = true;
        } else {
            return error.InvalidArgs;
        }
    }

    const clean_dir = std.mem.trimEnd(u8, pkg_dir, "/");
    const mpath = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ clean_dir, manifest.MANIFEST_FILE });
    defer allocator.free(mpath);
    const mtext = std.Io.Dir.cwd().readFileAlloc(io, mpath, allocator, .limited(4 * 1024 * 1024)) catch {
        std.debug.print("qpk publish: '{s}' not found\n", .{mpath});
        return error.ManifestNotFound;
    };
    defer allocator.free(mtext);
    var m = try manifest.Manifest.parseFromYaml(allocator, mtext);
    defer m.deinit();

    const target_ver = if (explicit_ver) |ev| blk_v: {
        const pv = semver.Version.parse(ev) catch return error.InvalidVersion;
        break :blk_v try pv.formatAlloc(allocator);
    } else if (bump_kind) |bk|
        try semver.bumpVersionAlloc(allocator, m.version, bk)
    else blk_cur: {
        const pv = semver.Version.parse(m.version) catch return error.InvalidVersion;
        break :blk_cur try pv.formatAlloc(allocator);
    };
    defer allocator.free(target_ver);

    // Gate 1: Paranoid security scan on package directory.
    try fetcher.runParanoidScan(allocator, clean_dir, m.name);

    // Gate 2: Fail-closed license compliance check on package + all locked dependencies!
    const policy_opt: ?*const license.LicensePolicy = if (m.license_policy) |*lp| lp else null;
    const pkg_lic = try fetcher.runLicenseCheck(allocator, io, clean_dir, m.name, .lib, policy_opt);
    defer if (pkg_lic) |pl| allocator.free(pl);

    const lock_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ clean_dir, manifest.LOCK_FILE });
    defer allocator.free(lock_path);
    var lf = loadOptionalLockfile(allocator, io, lock_path);
    defer lf.deinit();
    if (lf.entries.items.len == 0 and !std.mem.eql(u8, clean_dir, ".")) {
        lf.deinit();
        lf = loadOptionalLockfile(allocator, io, manifest.LOCK_FILE);
    }

    for (lf.entries.items) |*e| {
        const dep_lic = try fetcher.runLicenseCheck(allocator, io, e.install_path, e.name, e.kind, policy_opt);
        if (dep_lic) |dl| allocator.free(dl);
    }

    // Gate 3: Auto-generate deterministic THIRD_PARTY_NOTICES.md attribution bundle.
    const notices_md = try lf.generateNotices(allocator, io, m.name, target_ver);
    defer allocator.free(notices_md);
    const notices_dest = if (notices_opt) |np|
        try allocator.dupe(u8, np)
    else
        try std.fmt.allocPrint(allocator, "{s}/THIRD_PARTY_NOTICES.md", .{clean_dir});
    defer allocator.free(notices_dest);

    const is_sub = isMonorepoSubdirGit(allocator, io, clean_dir);
    const git_tag = try semver.formatPublishTagAlloc(allocator, m.name, target_ver, is_sub);
    defer allocator.free(git_tag);

    std.debug.print("qpk publish: package={s}@{s}, license={s}, tag={s} ({s})\n", .{
        m.name,
        target_ver,
        pkg_lic orelse "UNKNOWN",
        git_tag,
        if (is_sub) "monorepo-subdir" else "repo-root",
    });
    std.debug.print("qpk publish: notices={s} ({d} locked dep(s), {d} bytes)\n", .{
        notices_dest,
        lf.entries.items.len,
        notices_md.len,
    });

    if (dry_run or !create_tag) {
        std.debug.print("qpk publish: dry-run complete (re-run with `--tag` to write notices and create local annotated git tag; never auto-pushes)\n", .{});
        return;
    }

    // Write attribution notices BEFORE creating the annotated git tag!
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = notices_dest, .data = notices_md });
    std.debug.print("qpk publish: wrote '{s}'\n", .{notices_dest});

    const tag_msg = try std.fmt.allocPrint(allocator, "Release {s}", .{git_tag});
    defer allocator.free(tag_msg);
    var child = try std.process.spawn(io, .{
        .argv = &.{ "git", "-C", clean_dir, "tag", "-a", git_tag, "-m", tag_msg },
        .stdin = .ignore,
        .stdout = .inherit,
        .stderr = .inherit,
    });
    const term = try child.wait(io);
    const ok = switch (term) {
        .exited => |code| code == 0,
        else => false,
    };
    if (!ok) return error.CommandFailed;
    std.debug.print("qpk publish: created annotated git tag '{s}' (push manually when ready)\n", .{git_tag});
}

fn cmdList(
    allocator: std.mem.Allocator,
    io: std.Io,
    env_map: *const std.process.Environ.Map,
    args: []const []const u8,
) !void {
    var explicit_ep: ?[]const u8 = null;
    var explicit_dev: ?[]const u8 = null;
    var cli_recipes: std.ArrayListUnmanaged([]const u8) = .empty;
    defer cli_recipes.deinit(allocator);

    var ai: usize = 0;
    while (ai < args.len) : (ai += 1) {
        const arg = args[ai];
        if (std.mem.eql(u8, arg, "--endpoint") and ai + 1 < args.len) {
            ai += 1;
            explicit_ep = args[ai];
        } else if (std.mem.startsWith(u8, arg, "--endpoint=")) {
            explicit_ep = arg["--endpoint=".len..];
        } else if (std.mem.eql(u8, arg, "--device") and ai + 1 < args.len) {
            ai += 1;
            explicit_dev = args[ai];
        } else if (std.mem.startsWith(u8, arg, "--device=")) {
            explicit_dev = arg["--device=".len..];
        } else if (std.mem.eql(u8, arg, "--recipe") and ai + 1 < args.len) {
            ai += 1;
            try cli_recipes.append(allocator, args[ai]);
        } else if (std.mem.startsWith(u8, arg, "--recipe=")) {
            try cli_recipes.append(allocator, arg["--recipe=".len..]);
        }
    }

    var m = try readManifest(allocator, io);
    defer m.deinit();

    var rc = try collectAndApplyRecipes(allocator, io, env_map, &m, cli_recipes.items, explicit_ep, explicit_dev);
    defer rc.deinit(allocator);

    var lf_opt: ?manifest.Lockfile = blk_lf: {
        const prev = std.Io.Dir.cwd().readFileAlloc(io, manifest.LOCK_FILE, allocator, .limited(4 * 1024 * 1024)) catch break :blk_lf null;
        defer allocator.free(prev);
        break :blk_lf manifest.Lockfile.parseFromYaml(allocator, prev) catch null;
    };
    defer if (lf_opt) |*lf| lf.deinit();

    std.debug.print("Package: {s}@{s}\n", .{ m.name, m.version });
    if (rc.applied.applied_names.items.len > 0) {
        std.debug.print("Active recipes:", .{});
        for (rc.applied.applied_names.items) |rn| std.debug.print(" {s}", .{rn});
        std.debug.print("\n", .{});
    }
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
        const lock_ent = if (lf_opt) |*lf| lf.findEntry(d.name) else null;

        std.debug.print("  [{s}] {s} ({s}", .{ d.kind.sectionPrefix(), d.name, d.source.asString() });
        if (d.subdir) |sd| {
            std.debug.print(", subdir={s}", .{sd});
        }
        if (d.version) |ver_range| {
            std.debug.print(", version={s}", .{ver_range});
        } else if (d.rev) |rv| {
            std.debug.print(", rev={s}", .{rv});
        }
        if (d.applied_recipe) |rn| {
            std.debug.print(", recipe={s}", .{rn});
        }
        if (d.patches.items.len > 0) {
            std.debug.print(", patches={d}", .{d.patches.items.len});
        }
        if (lock_ent) |le| {
            if (le.adapter) |ad| {
                std.debug.print(", adapter={s}", .{ad});
            }
            if (le.license) |lic| {
                std.debug.print(", license={s}", .{lic});
            }
            if (d.applied_recipe == null) {
                if (le.recipe) |lr| std.debug.print(", locked_recipe={s}", .{lr});
            }
            if (d.patches.items.len == 0 and le.patches.items.len > 0) {
                std.debug.print(", locked_patches={d}", .{le.patches.items.len});
            }
            if (le.version) |lv| {
                if (le.commit) |lc| {
                    std.debug.print(", locked={s}@{s}", .{ lv, lc[0..@min(lc.len, 12)] });
                } else {
                    std.debug.print(", locked={s}", .{lv});
                }
            } else if (le.commit) |lc| {
                std.debug.print(", locked={s}", .{lc[0..@min(lc.len, 12)]});
            } else if (le.sha256.len > 0) {
                std.debug.print(", sha256={s}", .{le.sha256[0..@min(le.sha256.len, 12)]});
            }
        } else {
            std.debug.print(", unlocked", .{});
        }
        std.debug.print(") -> {s}\n", .{rel});

        if (lf_opt) |*lf| {
            var ancestors: [32][]const u8 = undefined;
            ancestors[0] = m.name;
            ancestors[1] = d.name;
            printTransitiveTree(lf, d.name, 1, &ancestors, 2);
        }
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
    if (std.mem.eql(u8, sub, "rollback")) {
        if (args.len != 2) return error.InvalidArgs;
        return runtime_mod.rollbackVersion(allocator, io, args[1]);
    }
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
        var approved = false;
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
            } else if (std.mem.eql(u8, args[i], "--allow-builds")) {
                approved = true;
            } else {
                ver = args[i];
            }
        }
        if (!approved) {
            std.debug.print("Runtime compilation requires --allow-builds after source review.\n", .{});
            return error.BuildApprovalRequired;
        }
        const installed_dir = try runtime_mod.installVersion(allocator, io, ver, repo);
        allocator.free(installed_dir);
        try runtime_mod.useVersion(allocator, io, ver);
        return;
    }
    std.debug.print("qpk runtime: unknown subcommand '{s}' (expected install|use|update|list|which|rollback)\n", .{sub});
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
    if (std.mem.eql(u8, cmd, "gc")) {
        const dry = rest.len == 1 and std.mem.eql(u8, rest[0], "--dry-run");
        if (!dry and rest.len != 0) return error.InvalidArgs;
        const report = try @import("gc.zig").collect(gpa, io, dry);
        std.debug.print("qpk gc: eligible={d} removed={d} kept={d}\n", .{ report.eligible, report.removed, report.kept });
        return;
    }
    if (std.mem.eql(u8, cmd, "rollback")) {
        if (rest.len != 0) return error.InvalidArgs;
        return fetcher.rollback(gpa, io);
    }
    if (std.mem.eql(u8, cmd, "tree") or std.mem.eql(u8, cmd, "why") or std.mem.eql(u8, cmd, "path")) {
        return @import("graph.zig").run(gpa, io, cmd, rest);
    }
    if (std.mem.eql(u8, cmd, "patch")) {
        var project = try readManifest(gpa, io);
        defer project.deinit();
        if (try @import("patch_command.zig").run(gpa, io, &project, rest)) {
            try writeManifest(gpa, io, &project);
            std.debug.print("Updated quickpack.yaml. Reinstall {s} to refresh quickpack.lock.\n", .{rest[1]});
        }
        return;
    }
    if (std.mem.eql(u8, cmd, "remove") or std.mem.eql(u8, cmd, "rm")) {
        try cmdRemove(gpa, io, init.environ_map, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "approve")) {
        if (rest.len == 0) return error.InvalidArgs;
        const forwarded = try gpa.alloc([]const u8, rest.len + 1);
        defer gpa.free(forwarded);
        forwarded[0] = "--approve-build";
        @memcpy(forwarded[1..], rest);
        return cmdInstallWithMode(gpa, io, init.environ_map, forwarded, false);
    }
    if (std.mem.eql(u8, cmd, "install") or std.mem.eql(u8, cmd, "i")) {
        try cmdInstall(gpa, io, init.environ_map, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "update")) {
        if (rest.len > 0 and std.mem.eql(u8, rest[0], "quicksilver")) {
            if (rest.len != 2 or !std.mem.eql(u8, rest[1], "--allow-builds")) return error.BuildApprovalRequired;
            try cmdRuntime(gpa, io, &.{"update", "--allow-builds"});
            return;
        }
        try cmdInstallWithMode(gpa, io, init.environ_map, rest, true);
        return;
    }
    if (std.mem.eql(u8, cmd, "recipe")) {
        try cmdRecipe(gpa, io, init.environ_map, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "adapt")) {
        try cmdAdapt(gpa, io, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "resolve")) {
        try cmdResolve(gpa, io, init.environ_map, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "verify")) {
        try cmdVerify(gpa, io, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "licenses")) {
        try cmdLicenses(gpa, io, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "notices")) {
        try cmdNotices(gpa, io, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "publish")) {
        try cmdPublish(gpa, io, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "scan")) {
        const default_targets = [_][]const u8{manifest.STORE_DIR};
        const targets: []const []const u8 = if (rest.len > 0) rest else &default_targets;

        var root_m_opt: ?manifest.Manifest = readManifest(gpa, io) catch null;
        defer if (root_m_opt) |*rm| rm.deinit();
        const policy_opt: ?*const license.LicensePolicy = if (root_m_opt) |*rm|
            (if (rm.license_policy) |*lp| lp else null)
        else
            null;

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

            // Also run fail-closed license compliance check on scanned package directories
            // (for `.quickpack`, check each locked package; otherwise check `target` directly).
            if (std.mem.eql(u8, std.mem.trimEnd(u8, target, "/"), manifest.STORE_DIR)) {
                var lf = loadOptionalLockfile(gpa, io, manifest.LOCK_FILE);
                defer lf.deinit();
                for (lf.entries.items) |*le| {
                    var lrep = try license.checkPackageLicense(gpa, io, le.install_path, true, policy_opt);
                    defer lrep.deinit();
                    if (lrep.blocked) {
                        std.debug.print("[HIGH] {s} (license-compliance): {s} — {s}\n", .{
                            lrep.block_path orelse le.install_path,
                            lrep.block_spdx orelse "UNKNOWN",
                            lrep.block_reason orelse "disallowed license",
                        });
                        total_high += 1;
                    }
                }
            } else {
                var lrep = try license.checkPackageLicense(gpa, io, target, true, policy_opt);
                defer lrep.deinit();
                if (lrep.blocked) {
                    std.debug.print("[HIGH] {s} (license-compliance): {s} — {s}\n", .{
                        lrep.block_path orelse target,
                        lrep.block_spdx orelse "UNKNOWN",
                        lrep.block_reason orelse "disallowed license",
                    });
                    total_high += 1;
                }
            }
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
    if (std.mem.eql(u8, cmd, "list") or std.mem.eql(u8, cmd, "ls") or std.mem.eql(u8, cmd, "status")) {
        try cmdList(gpa, io, init.environ_map, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "clean")) {
        const fd = try @import("activation.zig").acquire(".");
        defer _ = std.c.close(fd);
        try fetcher.recover(gpa, io);
        try std.Io.Dir.cwd().deleteTree(io, manifest.STORE_DIR);
        std.debug.print("qpk: removed '{s}/'\n", .{manifest.STORE_DIR});
        return;
    }
    if (std.mem.eql(u8, cmd, "runtime")) {
        try cmdRuntime(gpa, io, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "run")) {
        if (rest.len == 0) return error.InvalidArgs;
        var explicit_ep: ?[]const u8 = null;
        var explicit_dev: ?[]const u8 = null;
        var cli_recipes: std.ArrayListUnmanaged([]const u8) = .empty;
        defer cli_recipes.deinit(gpa);
        var script_opt: ?[]const u8 = null;
        var extra_args: std.ArrayListUnmanaged([]const u8) = .empty;
        defer extra_args.deinit(gpa);

        var ri: usize = 0;
        var passthrough = false;
        while (ri < rest.len) : (ri += 1) {
            const a = rest[ri];
            if (!passthrough and std.mem.eql(u8, a, "--")) {
                passthrough = true;
                continue;
            }
            if (!passthrough and script_opt == null) {
                if (std.mem.eql(u8, a, "--recipe") and ri + 1 < rest.len) {
                    ri += 1;
                    try cli_recipes.append(gpa, rest[ri]);
                    continue;
                } else if (std.mem.startsWith(u8, a, "--recipe=")) {
                    try cli_recipes.append(gpa, a["--recipe=".len..]);
                    continue;
                } else if (std.mem.eql(u8, a, "--device") and ri + 1 < rest.len) {
                    ri += 1;
                    explicit_dev = rest[ri];
                    continue;
                } else if (std.mem.startsWith(u8, a, "--device=")) {
                    explicit_dev = a["--device=".len..];
                    continue;
                } else if (std.mem.eql(u8, a, "--endpoint") and ri + 1 < rest.len) {
                    ri += 1;
                    explicit_ep = rest[ri];
                    continue;
                } else if (std.mem.startsWith(u8, a, "--endpoint=")) {
                    explicit_ep = a["--endpoint=".len..];
                    continue;
                }
                script_opt = a;
            } else if (!passthrough and (std.mem.eql(u8, a, "--recipe") or std.mem.startsWith(u8, a, "--recipe=") or
                std.mem.eql(u8, a, "--device") or std.mem.startsWith(u8, a, "--device=") or
                std.mem.eql(u8, a, "--endpoint") or std.mem.startsWith(u8, a, "--endpoint=")))
            {
                if (std.mem.eql(u8, a, "--recipe") and ri + 1 < rest.len) {
                    ri += 1;
                    try cli_recipes.append(gpa, rest[ri]);
                } else if (std.mem.startsWith(u8, a, "--recipe=")) {
                    try cli_recipes.append(gpa, a["--recipe=".len..]);
                } else if (std.mem.eql(u8, a, "--device") and ri + 1 < rest.len) {
                    ri += 1;
                    explicit_dev = rest[ri];
                } else if (std.mem.startsWith(u8, a, "--device=")) {
                    explicit_dev = a["--device=".len..];
                } else if (std.mem.eql(u8, a, "--endpoint") and ri + 1 < rest.len) {
                    ri += 1;
                    explicit_ep = rest[ri];
                } else if (std.mem.startsWith(u8, a, "--endpoint=")) {
                    explicit_ep = a["--endpoint=".len..];
                }
            } else {
                try extra_args.append(gpa, a);
            }
        }
        const script_name = script_opt orelse return error.InvalidArgs;
        var m = try readManifest(gpa, io);
        defer m.deinit();
        var rc = try collectAndApplyRecipes(gpa, io, init.environ_map, &m, cli_recipes.items, explicit_ep, explicit_dev);
        defer rc.deinit(gpa);
        const exit_code = try runner.runScriptWithOverrides(
            gpa,
            io,
            init.environ_map,
            &m,
            script_name,
            extra_args.items,
            rc.probe.endpoint,
            rc.probe.device_id orelse rc.probe.device,
            if (rc.applied.env.count() > 0) &rc.applied.env else null,
            if (rc.applied.settings.count() > 0) &rc.applied.settings else null,
        );
        if (exit_code != 0) std.process.exit(exit_code);
        return;
    }

    // npm-style shorthand: if `cmd` matches a `scripts:` entry in `quickpack.yaml`, run it!
    if (readManifest(gpa, io)) |m_val| {
        var m = m_val;
        defer m.deinit();
        if (m.findScript(cmd) != null) {
            var explicit_ep: ?[]const u8 = null;
            var explicit_dev: ?[]const u8 = null;
            var cli_recipes: std.ArrayListUnmanaged([]const u8) = .empty;
            defer cli_recipes.deinit(gpa);
            var extra_args: std.ArrayListUnmanaged([]const u8) = .empty;
            defer extra_args.deinit(gpa);

            var ri: usize = 0;
            var passthrough = false;
            while (ri < rest.len) : (ri += 1) {
                const a = rest[ri];
                if (!passthrough and std.mem.eql(u8, a, "--")) {
                    passthrough = true;
                    continue;
                }
                if (!passthrough and std.mem.eql(u8, a, "--recipe") and ri + 1 < rest.len) {
                    ri += 1;
                    try cli_recipes.append(gpa, rest[ri]);
                } else if (!passthrough and std.mem.startsWith(u8, a, "--recipe=")) {
                    try cli_recipes.append(gpa, a["--recipe=".len..]);
                } else if (!passthrough and std.mem.eql(u8, a, "--device") and ri + 1 < rest.len) {
                    ri += 1;
                    explicit_dev = rest[ri];
                } else if (!passthrough and std.mem.startsWith(u8, a, "--device=")) {
                    explicit_dev = a["--device=".len..];
                } else if (!passthrough and std.mem.eql(u8, a, "--endpoint") and ri + 1 < rest.len) {
                    ri += 1;
                    explicit_ep = rest[ri];
                } else if (!passthrough and std.mem.startsWith(u8, a, "--endpoint=")) {
                    explicit_ep = a["--endpoint=".len..];
                } else {
                    try extra_args.append(gpa, a);
                }
            }
            var rc = try collectAndApplyRecipes(gpa, io, init.environ_map, &m, cli_recipes.items, explicit_ep, explicit_dev);
            defer rc.deinit(gpa);
            const exit_code = try runner.runScriptWithOverrides(
                gpa,
                io,
                init.environ_map,
                &m,
                cmd,
                extra_args.items,
                rc.probe.endpoint,
                rc.probe.device_id orelse rc.probe.device,
                if (rc.applied.env.count() > 0) &rc.applied.env else null,
                if (rc.applied.settings.count() > 0) &rc.applied.settings else null,
            );
            if (exit_code != 0) std.process.exit(exit_code);
            return;
        }
    } else |_| {}

    std.debug.print("qpk: unknown command or script '{s}' (run `qpk help`)\n", .{cmd});
    std.process.exit(1);
}
