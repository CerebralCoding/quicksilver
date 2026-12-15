//! Self-managed Quicksilver runtime toolchain (`qpk runtime install|use|update|list|which`).
//!
//! Manages Quicksilver versions in `~/.quickpack/toolchains/quicksilver/<version>/` with a
//! `~/.quickpack/current` symlink (just like `volta` / `nvm` + `npm` + `node`) and links
//! `.quickpack/runtime` for per-project `[toolchain] quicksilver = "..."` pinning.

const std = @import("std");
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

fn runShell(io: std.Io, argv: []const []const u8) !void {
    var child = try std.process.spawn(io, .{
        .argv = argv,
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
    const root = try toolchainsRoot(allocator);
    defer allocator.free(root);
    const dest = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ root, version });
    errdefer allocator.free(dest);

    const cwd = std.Io.Dir.cwd();
    cwd.createDirPath(io, root) catch {};
    cwd.deleteTree(io, dest) catch {};

    std.debug.print("qpk: installing Quicksilver runtime '{s}' from {s}...\n", .{ version, repo_url });
    try runShell(io, &.{ "git", "clone", "--depth", "1", repo_url, dest });
    if (!std.mem.eql(u8, version, "main") and !std.mem.eql(u8, version, "latest")) {
        runShell(io, &.{ "git", "-C", dest, "fetch", "--depth", "1", "origin", version }) catch {};
        try runShell(io, &.{ "git", "-C", dest, "checkout", "FETCH_HEAD" });
    }

    // Build `libquicksilver` (`-Dexport-mlx-abi=true`) and `qpk` into `<dest>/zig-out/`.
    const build_cmd = try std.fmt.allocPrint(
        allocator,
        "cd '{s}' && zig build lib -Doptimize=ReleaseFast -Dexport-mlx-abi=true && zig build qpk -Doptimize=ReleaseFast && mkdir -p bin lib && cp -f zig-out/bin/qpk bin/qpk && cp -f zig-out/lib/libquicksilver.* lib/",
        .{dest},
    );
    defer allocator.free(build_cmd);
    try runShell(io, &.{ "/bin/sh", "-c", build_cmd });
    std.debug.print("qpk: installed Quicksilver '{s}' at {s}\n", .{ version, dest });
    return dest;
}

/// Switches `~/.quickpack/current` (and `.quickpack/runtime` if inside a project) to `version`.
pub fn useVersion(allocator: Allocator, io: std.Io, version: []const u8) !void {
    const root = try toolchainsRoot(allocator);
    defer allocator.free(root);
    const target = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ root, version });
    defer allocator.free(target);
    const current_link = try activeRuntimeDir(allocator);
    defer allocator.free(current_link);

    const cmd = try std.fmt.allocPrint(allocator, "ln -sfn '{s}' '{s}'", .{ target, current_link });
    defer allocator.free(cmd);
    try runShell(io, &.{ "/bin/sh", "-c", cmd });

    // Also pin `.quickpack/runtime` if `.quickpack` exists in cwd.
    const proj_cmd = try std.fmt.allocPrint(
        allocator,
        "if [ -d '{s}' ]; then ln -sfn '{s}' '{s}/runtime'; fi",
        .{ manifest.STORE_DIR, target, manifest.STORE_DIR },
    );
    defer allocator.free(proj_cmd);
    runShell(io, &.{ "/bin/sh", "-c", proj_cmd }) catch {};
    std.debug.print("qpk: active Quicksilver runtime -> {s} ({s})\n", .{ version, target });
}

/// Lists installed Quicksilver runtime versions under `~/.quickpack/toolchains/quicksilver/`.
pub fn listVersions(allocator: Allocator) !void {
    const root = try toolchainsRoot(allocator);
    defer allocator.free(root);
    const root_z = try allocator.dupeZ(u8, root);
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
        if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) continue;
        std.debug.print("  - {s}\n", .{name});
        found += 1;
    }
    if (found == 0) {
        std.debug.print("  (none)\n", .{});
    }
}
