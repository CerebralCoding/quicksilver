//! Self-managed Quicksilver runtime toolchain (`qpk runtime install|use|update|list|which`).
//!
//! Manages Quicksilver versions in `~/.quickpack/toolchains/quicksilver/<version>/` with a
//! `~/.quickpack/current` symlink (just like `volta` / `nvm` + `npm` + `node`) and links
//! `.quickpack/runtime` for per-project `toolchain: quicksilver:` pinning.

const std = @import("std");
const activation = @import("activation.zig");
const fetcher = @import("fetcher.zig");
const manifest = @import("manifest.zig");

const Allocator = std.mem.Allocator;

pub fn quickpackHome(allocator: Allocator) ![]u8 {
    if (std.c.getenv("QUICKPACK_HOME")) |h| {
        return allocator.dupe(u8, std.mem.span(h));
    }
    const home = std.c.getenv("HOME") orelse return error.HomeNotSet;
    return std.fmt.allocPrint(allocator, "{s}/.quickpack", .{std.mem.span(home)});
}

pub fn toolchainsRoot(allocator: Allocator) ![]u8 {
    const h = try quickpackHome(allocator);
    defer allocator.free(h);
    return std.fmt.allocPrint(allocator, "{s}/toolchains/quicksilver", .{h});
}

pub fn activeRuntimeDir(allocator: Allocator) ![]u8 {
    const h = try quickpackHome(allocator);
    defer allocator.free(h);
    return std.fmt.allocPrint(allocator, "{s}/current", .{h});
}

fn runProc(io: std.Io, argv: []const []const u8, cwd: std.process.Child.Cwd) !void {
    var child = try std.process.spawn(io, .{
        .argv = argv,
        .cwd = cwd,
        .stdin = .ignore,
        .stdout = .inherit,
        .stderr = .inherit,
    });
    const term = try child.wait(io);
    switch (term) {
        .exited => |code| if (code != 0) return error.RuntimeCommandFailed,
        else => return error.RuntimeCommandFailed,
    }
}

/// Installs & builds a Quicksilver version (`tag`, `branch`, or commit SHA) from `repo_url`
/// into `~/.quickpack/toolchains/quicksilver/<version>/` (`lib/` + `bin/qpk` + `include/`).
pub fn installVersion(
    allocator: Allocator,
    io: std.Io,
    version: []const u8,
    repo_url: []const u8,
) ![]u8 {
    if (!manifest.isSafeName(version) or version[0] == '.' or !manifest.isSafeGitUrl(repo_url)) return error.InvalidArgs;
    const root = try toolchainsRoot(allocator);
    defer allocator.free(root);
    const installed = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ root, version }, 0);
    defer allocator.free(installed);
    const result = try allocator.dupe(u8, installed);
    errdefer allocator.free(result);
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, root);
    const root_z = try allocator.dupeSentinel(u8, root, 0);
    defer allocator.free(root_z);
    const fd = try activation.acquire(root_z);
    defer _ = std.c.close(fd);
    try fetcher.checkpoint("crash:runtime-locked");
    const versions = try std.fmt.allocPrint(allocator, "{s}/.history/{s}", .{ root, version });
    defer allocator.free(versions);
    try cwd.createDirPath(io, versions);
    const dest = try activation.temporary(allocator, versions);
    defer allocator.free(dest);
    errdefer cwd.deleteTree(io, dest) catch {};

    std.debug.print("qpk: installing Quicksilver runtime '{s}' from {s}...\n", .{ version, repo_url });
    try runProc(io, &.{ "git", "clone", "--depth", "1", "--", repo_url, dest }, .inherit);
    if (!std.mem.eql(u8, version, "latest")) {
        if (runProc(io, &.{ "git", "-C", dest, "fetch", "--depth", "1", "origin", "--", version }, .inherit)) {
            try runProc(io, &.{ "git", "-C", dest, "checkout", "--detach", "FETCH_HEAD" }, .inherit);
        } else |_| {
            try runProc(io, &.{ "git", "-C", dest, "fetch", "--unshallow", "origin" }, .inherit);
            try runProc(io, &.{ "git", "-C", dest, "checkout", "--detach", version }, .inherit);
        }
    }

    try fetcher.checkpoint("crash:runtime-fetched");
    try fetcher.runParanoidScan(allocator, dest, version);
    // Build `libquicksilver` (`-Dexport-mlx-abi=true`) and `qpk` directly via argv (zero shell interpolation!).
    const dest_cwd: std.process.Child.Cwd = .{ .path = dest };
    try runProc(io, &.{ "zig", "build", "lib", "-Doptimize=ReleaseFast", "-Dexport-mlx-abi=true" }, dest_cwd);
    try runProc(io, &.{ "zig", "build", "qpk", "-Doptimize=ReleaseFast" }, dest_cwd);
    try runProc(io, &.{ "mkdir", "-p", "bin", "lib" }, dest_cwd);
    try runProc(io, &.{ "cp", "-f", "--", "zig-out/bin/qpk", "bin/qpk" }, dest_cwd);
    try runProc(io, &.{ "/bin/sh", "-c", "cp -f zig-out/lib/libquicksilver.* lib/" }, dest_cwd);
    try fetcher.checkpoint("crash:runtime-built");
    if (cwd.statFile(io, installed, .{})) |_| {
        const digest = try fetcher.sha256Path(allocator, installed);
        const record = try std.fmt.allocPrint(allocator, "{s}\n{s}", .{ std.fs.path.basename(dest), digest });
        defer allocator.free(record);
        const marker = try std.fmt.allocPrint(allocator, "{s}/.qpk-previous", .{dest});
        defer allocator.free(marker);
        cwd.deleteFile(io, marker) catch |err| switch (err) {
            error.FileNotFound => {},
            else => return err,
        };
        try fetcher.checkpoint("enospc:runtime-marker");
        try cwd.writeFile(io, .{ .sub_path = marker, .data = record });
        try fetcher.checkpoint("crash:runtime-prepared");
        try activation.exchange(dest, installed);
    } else |err| {
        if (err != error.FileNotFound) return err;
        try activation.move(dest, installed);
    }
    try fetcher.checkpoint("crash:runtime-activated");
    std.debug.print("qpk: installed Quicksilver '{s}' at {s}\n", .{ version, installed });
    return result;
}

/// Switches `~/.quickpack/current` (and `.quickpack/runtime` if inside a project) to `version`.
pub fn useVersion(allocator: Allocator, io: std.Io, version: []const u8) !void {
    if (!manifest.isSafeName(version) or version[0] == '.') return error.InvalidArgs;
    const root = try toolchainsRoot(allocator);
    defer allocator.free(root);
    const target = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ root, version });
    defer allocator.free(target);
    const current_link = try activeRuntimeDir(allocator);
    defer allocator.free(current_link);

    const cwd = std.Io.Dir.cwd();
    _ = cwd.statFile(io, target, .{}) catch return error.VersionNotInstalled;
    const home = try quickpackHome(allocator);
    defer allocator.free(home);
    try activation.link(allocator, io, home, target, current_link);

    // Also pin `.quickpack/runtime` if `.quickpack` exists in cwd.
    if (cwd.statFile(io, manifest.STORE_DIR, .{})) |_| {
        const fd = try activation.acquire(".");
        defer _ = std.c.close(fd);
        try activation.link(allocator, io, manifest.STORE_DIR, target, manifest.STORE_DIR ++ "/runtime");
    } else |_| {}
    std.debug.print("qpk: active Quicksilver runtime -> {s} ({s})\n", .{ version, target });
}

/// Lists installed Quicksilver runtime versions under `~/.quickpack/toolchains/quicksilver/`.
pub fn listVersions(allocator: Allocator) !void {
    const root = try toolchainsRoot(allocator);
    defer allocator.free(root);
    const root_z = try allocator.dupeSentinel(u8, root, 0);
    defer allocator.free(root_z);

    const dir = std.c.opendir(root_z.ptr) orelse {
        std.debug.print("qpk: no Quicksilver runtimes installed yet (run `qpk runtime install main`)\n", .{});
        return;
    };
    defer _ = std.c.closedir(dir);

    std.debug.print("Installed Quicksilver runtimes ({s}):\n", .{root});
    var found: usize = 0;
    while (std.c.readdir(dir)) |ent| {
        const name = std.mem.sliceTo(&ent.name, 0);
        if (name[0] == '.') continue;
        std.debug.print("  - {s}\n", .{name});
        found += 1;
    }
    if (found == 0) {
        std.debug.print("  (none)\n", .{});
    }
}

/// Revert a same-version update without fetching, building or changing selection.
pub fn rollbackVersion(allocator: Allocator, io: std.Io, version: []const u8) !void {
    if (!manifest.isSafeName(version) or version[0] == '.') return error.InvalidArgs;
    var scratch = std.heap.ArenaAllocator.init(allocator);
    defer scratch.deinit();
    const a = scratch.allocator();
    const root = try toolchainsRoot(a);
    const fd = try activation.acquire(try a.dupeSentinel(u8, root, 0));
    defer _ = std.c.close(fd);
    const installed = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ root, version }, 0);
    const marker = try std.fmt.allocPrint(a, "{s}/.qpk-previous", .{installed});
    const record = try std.Io.Dir.cwd().readFileAlloc(io, marker, a, .limited(256));
    const split = std.mem.indexOfScalar(u8, record, '\n') orelse return error.InvalidSnapshot;
    const id = record[0..split];
    if (!manifest.isSafeName(id) or !std.mem.startsWith(u8, id, "qpk-")) return error.InvalidSnapshot;
    const previous = try std.fmt.allocPrintSentinel(a, "{s}/.history/{s}/{s}", .{ root, version, id }, 0);
    const digest = try fetcher.sha256Path(allocator, previous);
    if (!std.mem.eql(u8, &digest, record[split + 1 ..])) return error.HashMismatch;
    try fetcher.checkpoint("crash:runtime-rollback-ready");
    try activation.exchange(previous, installed);
    try fetcher.checkpoint("crash:runtime-rolled-back");
}
