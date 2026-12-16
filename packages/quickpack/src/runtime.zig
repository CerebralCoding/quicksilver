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

fn runtimeJournalConfig(versions: []const u8, installed: []const u8) activation.JournalConfig {
    return .{
        .history_dir = versions,
        .live_dir = installed,
        .marker_name = ".qpk-runtime",
        .external_target = null,
    };
}

fn formatRuntimeRecord(
    a: Allocator,
    version: []const u8,
    epoch: u64,
    bin_sha: [64]u8,
    lib_sha: [64]u8,
) ![]u8 {
    return std.fmt.allocPrint(a, "v1\nversion={s}\nepoch={d}\nbin_sha256={s}\nlib_sha256={s}\n", .{
        version,
        epoch,
        &bin_sha,
        &lib_sha,
    });
}

fn verifyRuntimePayload(ctx: *anyopaque, live_dir: []const u8, payload: []const u8) anyerror!void {
    const alloc_ptr: *const Allocator = @ptrCast(@alignCast(ctx));
    const a = alloc_ptr.*;
    var it = std.mem.splitScalar(u8, payload, '\n');
    const ver = it.next() orelse return error.InvalidSnapshot;
    if (!std.mem.eql(u8, ver, "v1")) return error.InvalidSnapshot;
    var bin_sha: ?[]const u8 = null;
    var lib_sha: ?[]const u8 = null;
    while (it.next()) |line| {
        if (line.len == 0) continue;
        if (std.mem.startsWith(u8, line, "bin_sha256=")) {
            bin_sha = line["bin_sha256=".len..];
        } else if (std.mem.startsWith(u8, line, "lib_sha256=")) {
            lib_sha = line["lib_sha256=".len..];
        }
    }
    const exp_bin = bin_sha orelse return error.InvalidSnapshot;
    const exp_lib = lib_sha orelse return error.InvalidSnapshot;
    const bin_path = try std.fmt.allocPrint(a, "{s}/bin/qpk", .{live_dir});
    defer a.free(bin_path);
    const lib_path = try std.fmt.allocPrint(a, "{s}/lib", .{live_dir});
    defer a.free(lib_path);
    const got_bin = try fetcher.sha256File(a, bin_path);
    if (!std.mem.eql(u8, &got_bin, exp_bin)) return error.HashMismatch;
    const got_lib = try fetcher.sha256Path(a, lib_path);
    if (!std.mem.eql(u8, &got_lib, exp_lib)) return error.HashMismatch;
}

pub fn recoverRuntime(allocator: Allocator, io: std.Io, versions: []const u8, installed: []const u8) !void {
    var alloc = allocator;
    try activation.recoverTransaction(
        allocator,
        io,
        runtimeJournalConfig(versions, installed),
        @ptrCast(&alloc),
        verifyRuntimePayload,
    );
}

fn hookRuntimeExchanged() anyerror!void {
    try fetcher.checkpoint("crash:runtime-exchanged");
}

fn hookRuntimeRollbackExchanged() anyerror!void {
    try fetcher.checkpoint("crash:runtime-rollback-exchanged");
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
    const versions = try std.fmt.allocPrint(allocator, "{s}/.history/{s}", .{ root, version });
    defer allocator.free(versions);
    try cwd.createDirPath(io, versions);
    try recoverRuntime(allocator, io, versions, installed);
    try fetcher.checkpoint("crash:runtime-locked");
    const dest = try activation.temporary(allocator, versions);
    defer allocator.free(dest);
    var retain = false;
    defer if (!retain) cwd.deleteTree(io, dest) catch {};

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
    const current_epoch = try activation.readEpoch(allocator, io, versions);
    const next_epoch = current_epoch + 1;
    const bin_path = try std.fmt.allocPrint(allocator, "{s}/bin/qpk", .{dest});
    defer allocator.free(bin_path);
    const lib_path = try std.fmt.allocPrint(allocator, "{s}/lib", .{dest});
    defer allocator.free(lib_path);
    const bin_sha = try fetcher.sha256File(allocator, bin_path);
    const lib_sha = try fetcher.sha256Path(allocator, lib_path);
    const state_record = try formatRuntimeRecord(allocator, version, next_epoch, bin_sha, lib_sha);
    defer allocator.free(state_record);
    const state_marker = try std.fmt.allocPrint(allocator, "{s}/.qpk-runtime", .{dest});
    defer allocator.free(state_marker);
    try activation.writeFileDurable(allocator, io, state_marker, state_record);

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
        try activation.writeFileDurable(allocator, io, marker, record);
        try fetcher.checkpoint("crash:runtime-prepared");
        activation.publishTransaction(
            allocator,
            io,
            runtimeJournalConfig(versions, installed),
            dest,
            state_record,
            null,
            next_epoch,
            .{ .on_crash_exchanged = hookRuntimeExchanged },
        ) catch |err| {
            retain = err == error.RecoveryRequired;
            return err;
        };
        retain = true;
    } else |err| {
        if (err != error.FileNotFound) return err;
        try activation.syncDir(dest);
        try activation.moveDurable(allocator, dest, installed);
        try activation.writeEpochDurable(allocator, io, versions, next_epoch);
        retain = true;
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
    const cwd = std.Io.Dir.cwd();
    const root = try toolchainsRoot(a);
    try cwd.createDirPath(io, root);
    const fd = try activation.acquire(try a.dupeSentinel(u8, root, 0));
    defer _ = std.c.close(fd);
    const versions = try std.fmt.allocPrint(a, "{s}/.history/{s}", .{ root, version });
    const installed = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ root, version }, 0);
    try recoverRuntime(a, io, versions, installed);
    const current_epoch = try activation.readEpoch(a, io, versions);
    const marker = try std.fmt.allocPrint(a, "{s}/.qpk-previous", .{installed});
    const record = try cwd.readFileAlloc(io, marker, a, .limited(256));
    const split = std.mem.indexOfScalar(u8, record, '\n') orelse return error.InvalidSnapshot;
    const id = record[0..split];
    if (!manifest.isSafeName(id) or !std.mem.startsWith(u8, id, "qpk-")) return error.InvalidSnapshot;
    const previous = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ versions, id }, 0);
    const digest = try fetcher.sha256Path(allocator, previous);
    if (!std.mem.eql(u8, &digest, record[split + 1 ..])) return error.HashMismatch;
    const prev_state_path = try std.fmt.allocPrint(a, "{s}/.qpk-runtime", .{previous});
    const prev_state = cwd.readFileAlloc(io, prev_state_path, a, .limited(4096)) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
    try fetcher.checkpoint("crash:runtime-rollback-ready");
    if (prev_state) |payload| {
        try activation.publishTransaction(
            a,
            io,
            runtimeJournalConfig(versions, installed),
            previous,
            payload,
            null,
            current_epoch + 1,
            .{ .on_crash_exchanged = hookRuntimeRollbackExchanged },
        );
    } else {
        try activation.exchangeDurable(a, previous, installed);
        try activation.writeEpochDurable(a, io, versions, current_epoch + 1);
    }
    try fetcher.checkpoint("crash:runtime-rolled-back");
}
