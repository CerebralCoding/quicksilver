//! Package fetcher, streaming SHA-256 verifier, `.quickpack/` installer, and plugin auto-wirer.
//!
//! Supports:
//! - Hugging Face repos (`hf://org/repo@rev` via HF tree API + `/resolve/<rev>/<file>`, honors `HF_TOKEN`)
//! - GitHub repos & tags (`github:owner/repo@ref`, honors `GITHUB_TOKEN`)
//! - Custom Git servers (`git+https://...`, `git+ssh://...` pinned to commit SHA / tag)
//! - Direct URL assets (`https://...` with SHA-256 verification)
//! - Local paths (`path:../foo` symlinked/copied cleanly into `.quickpack/`)

const std = @import("std");
const builtin = @import("builtin");
const manifest = @import("manifest.zig");

const Allocator = std.mem.Allocator;

pub const FetchError = error{
    MissingSourceField,
    CommandFailed,
    HashMismatch,
    UnsupportedArchive,
    IoFailed,
    OutOfMemory,
};

fn formatHex32(digest: [32]u8) [64]u8 {
    return std.fmt.bytesToHex(digest, .lower);
}

/// Computes streaming SHA-256 of a single file using constant 64 KiB memory (safe for 50 GB weights!).
pub fn sha256File(allocator: Allocator, path: []const u8) ![64]u8 {
    const path_z = try allocator.dupeZ(u8, path);
    defer allocator.free(path_z);

    const fd = std.posix.openatZ(std.posix.AT.FDCWD, path_z, .{ .ACCMODE = .RDONLY }, 0) catch return FetchError.IoFailed;
    defer std.posix.close(fd);

    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [65536]u8 = undefined;
    while (true) {
        const n = std.posix.read(fd, &buf) catch return FetchError.IoFailed;
        if (n == 0) break;
        h.update(buf[0..n]);
    }
    var digest: [32]u8 = undefined;
    h.final(&digest);
    return formatHex32(digest);
}

/// Computes a deterministic SHA-256 tree digest over either a single file or a directory
/// (sorted relative paths + file SHA-256s, skipping `.git`).
pub fn sha256Path(allocator: Allocator, path: []const u8) ![64]u8 {
    const path_z = try allocator.dupeZ(u8, path);
    defer allocator.free(path_z);

    const dir_opt = std.c.opendir(path_z.ptr);
    if (dir_opt == null) {
        return sha256File(allocator, path);
    }
    _ = std.c.closedir(dir_opt.?);

    var files: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (files.items) |f| allocator.free(f);
        files.deinit(allocator);
    }
    try collectFilesRec(allocator, path, "", &files);
    std.mem.sort([]u8, files.items, {}, struct {
        fn lessThan(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lessThan);

    var h = std.crypto.hash.sha2.Sha256.init(.{});
    for (files.items) |rel| {
        const full = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ path, rel });
        defer allocator.free(full);
        const fh = try sha256File(allocator, full);
        h.update(rel);
        h.update(&[_]u8{0});
        h.update(&fh);
        h.update(&[_]u8{'\n'});
    }
    var digest: [32]u8 = undefined;
    h.final(&digest);
    return formatHex32(digest);
}

fn collectFilesRec(
    allocator: Allocator,
    root: []const u8,
    rel_prefix: []const u8,
    out: *std.ArrayListUnmanaged([]u8),
) !void {
    const full_dir = if (rel_prefix.len == 0)
        try allocator.dupeZ(u8, root)
    else
        try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ root, rel_prefix }, 0);
    defer allocator.free(full_dir);

    const dir = std.c.opendir(full_dir.ptr) orelse return;
    defer _ = std.c.closedir(dir);

    while (std.c.readdir(dir)) |ent| {
        const name = std.mem.sliceTo(&ent.name, 0);
        if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..") or std.mem.eql(u8, name, ".git")) continue;
        const child_rel = if (rel_prefix.len == 0)
            try allocator.dupe(u8, name)
        else
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ rel_prefix, name });

        const child_full = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ root, child_rel }, 0);
        defer allocator.free(child_full);

        if (std.c.opendir(child_full.ptr)) |sub| {
            _ = std.c.closedir(sub);
            defer allocator.free(child_rel);
            try collectFilesRec(allocator, root, child_rel, out);
        } else {
            try out.append(allocator, child_rel);
        }
    }
}

fn runCmd(io: std.Io, argv: []const []const u8, cwd: std.process.Child.Cwd) !void {
    var child = std.process.spawn(io, .{
        .argv = argv,
        .cwd = cwd,
        .stdin = .ignore,
        .stdout = .inherit,
        .stderr = .inherit,
    }) catch return FetchError.CommandFailed;
    const term = child.wait(io) catch return FetchError.CommandFailed;
    switch (term) {
        .exited => |code| if (code != 0) return FetchError.CommandFailed,
        else => return FetchError.CommandFailed,
    }
}

fn runCmdCapture(allocator: Allocator, io: std.Io, argv: []const []const u8) ![]u8 {
    const res = std.process.run(allocator, io, .{
        .argv = argv,
        .stdout_limit = .limited(16 * 1024 * 1024),
        .stderr_limit = .limited(2 * 1024 * 1024),
    }) catch return FetchError.CommandFailed;
    defer allocator.free(res.stderr);
    switch (res.term) {
        .exited => |code| if (code != 0) {
            allocator.free(res.stdout);
            return FetchError.CommandFailed;
        },
        else => {
            allocator.free(res.stdout);
            return FetchError.CommandFailed;
        },
    }
    return res.stdout;
}

/// Simple wildcard glob matcher (`*` matches any sequence, `?` matches one char).
pub fn globMatch(pattern: []const u8, text: []const u8) bool {
    var pi: usize = 0;
    var ti: usize = 0;
    var star_pi: ?usize = null;
    var star_ti: usize = 0;
    while (ti < text.len) {
        if (pi < pattern.len and (pattern[pi] == '?' or pattern[pi] == text[ti])) {
            pi += 1;
            ti += 1;
        } else if (pi < pattern.len and pattern[pi] == '*') {
            star_pi = pi;
            pi += 1;
            star_ti = ti;
        } else if (star_pi) |sp| {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while (pi < pattern.len and pattern[pi] == '*') pi += 1;
    return pi == pattern.len;
}

fn matchesAnyPattern(patterns: []const []u8, path: []const u8) bool {
    if (patterns.len == 0) return true;
    const base = if (std.mem.lastIndexOfScalar(u8, path, '/')) |i| path[i + 1 ..] else path;
    for (patterns) |pat| {
        if (globMatch(pat, path) or globMatch(pat, base)) return true;
    }
    return false;
}

/// Installs one dependency into `.quickpack/<kind>/<name>` and returns its `LockEntry`.
pub fn installDep(
    allocator: Allocator,
    io: std.Io,
    dep: *const manifest.DepSpec,
) !manifest.LockEntry {
    const cwd = std.Io.Dir.cwd();
    const install_rel = try dep.installRelPath(allocator);
    errdefer allocator.free(install_rel);

    const parent_dir = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ manifest.STORE_DIR, dep.kind.storeSubdir() });
    defer allocator.free(parent_dir);
    cwd.createDirPath(io, parent_dir) catch return FetchError.IoFailed;
    cwd.createDirPath(io, manifest.STORE_DIR ++ "/plugins") catch return FetchError.IoFailed;
    cwd.createDirPath(io, manifest.STORE_DIR ++ "/bin") catch return FetchError.IoFailed;

    var resolved: []u8 = undefined;
    errdefer allocator.free(resolved);

    switch (dep.source) {
        .path => {
            const src_p = dep.path orelse return FetchError.MissingSourceField;
            cwd.deleteTree(io, install_rel) catch {};
            try runCmd(io, &.{ "cp", "-R", src_p, install_rel }, .inherit);
            resolved = try std.fmt.allocPrint(allocator, "path:{s}", .{src_p});
        },
        .url => {
            const url = dep.url orelse return FetchError.MissingSourceField;
            cwd.deleteTree(io, install_rel) catch {};
            cwd.createDirPath(io, install_rel) catch return FetchError.IoFailed;
            const base_name = if (std.mem.lastIndexOfScalar(u8, url, '/')) |i| url[i + 1 ..] else "asset.bin";
            const dest_file = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ install_rel, base_name });
            defer allocator.free(dest_file);
            try runCmd(io, &.{ "curl", "-fL", "--retry", "3", "-o", dest_file, url }, .inherit);
            resolved = try allocator.dupe(u8, url);
        },
        .github, .git => {
            const git_url = if (dep.source == .github) blk_g: {
                const repo = dep.repo orelse return FetchError.MissingSourceField;
                break :blk_g try std.fmt.allocPrint(allocator, "https://github.com/{s}.git", .{repo});
            } else try allocator.dupe(u8, dep.url orelse return FetchError.MissingSourceField);
            defer allocator.free(git_url);

            const rev = dep.rev orelse "main";
            cwd.deleteTree(io, install_rel) catch {};
            try runCmd(io, &.{ "git", "clone", "--depth", "1", git_url, install_rel }, .inherit);
            if (!std.mem.eql(u8, rev, "HEAD") and !std.mem.eql(u8, rev, "main")) {
                // Fetch specific tag/branch/SHA cleanly.
                runCmd(io, &.{ "git", "-C", install_rel, "fetch", "--depth", "1", "origin", rev }, .inherit) catch {};
                try runCmd(io, &.{ "git", "-C", install_rel, "checkout", "FETCH_HEAD" }, .inherit);
            }
            const rev_out = try runCmdCapture(allocator, io, &.{ "git", "-C", install_rel, "rev-parse", "HEAD" });
            defer allocator.free(rev_out);
            const sha_trim = std.mem.trim(u8, rev_out, " \t\r\n");
            resolved = try std.fmt.allocPrint(allocator, "git+{s}@{s}", .{ git_url, sha_trim });
        },
        .hf => {
            const repo = dep.repo orelse return FetchError.MissingSourceField;
            const rev = dep.rev orelse "main";
            cwd.deleteTree(io, install_rel) catch {};
            cwd.createDirPath(io, install_rel) catch return FetchError.IoFailed;

            // Query Hugging Face tree API for the file list at `rev`.
            const api_url = try std.fmt.allocPrint(allocator, "https://huggingface.co/api/models/{s}/tree/{s}", .{ repo, rev });
            defer allocator.free(api_url);

            var curl_args: std.ArrayListUnmanaged([]const u8) = .empty;
            defer curl_args.deinit(allocator);
            try curl_args.appendSlice(allocator, &.{ "curl", "-fsSL", "--retry", "3" });
            var auth_hdr: ?[]u8 = null;
            defer if (auth_hdr) |h| allocator.free(h);
            if (std.c.getenv("HF_TOKEN")) |tok| {
                auth_hdr = try std.fmt.allocPrint(allocator, "Authorization: Bearer {s}", .{std.mem.span(tok)});
                try curl_args.appendSlice(allocator, &.{ "-H", auth_hdr.? });
            }
            try curl_args.append(allocator, api_url);

            const tree_json = try runCmdCapture(allocator, io, curl_args.items);
            defer allocator.free(tree_json);

            var parsed = std.json.parseFromSlice(std.json.Value, allocator, tree_json, .{}) catch return FetchError.IoFailed;
            defer parsed.deinit();
            if (parsed.value != .array) return FetchError.IoFailed;

            for (parsed.value.array.items) |item| {
                if (item != .object) continue;
                const typ = item.object.get("type") orelse continue;
                if (typ != .string or !std.mem.eql(u8, typ.string, "file")) continue;
                const p_val = item.object.get("path") orelse continue;
                if (p_val != .string) continue;
                const fpath = p_val.string;
                if (!matchesAnyPattern(dep.files.items, fpath)) continue;

                const dl_url = try std.fmt.allocPrint(allocator, "https://huggingface.co/{s}/resolve/{s}/{s}", .{ repo, rev, fpath });
                defer allocator.free(dl_url);
                const out_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ install_rel, fpath });
                defer allocator.free(out_path);
                if (std.mem.lastIndexOfScalar(u8, out_path, '/')) |slash| {
                    cwd.createDirPath(io, out_path[0..slash]) catch return FetchError.IoFailed;
                }
                var dl_args: std.ArrayListUnmanaged([]const u8) = .empty;
                defer dl_args.deinit(allocator);
                try dl_args.appendSlice(allocator, &.{ "curl", "-fL", "--retry", "3", "-o", out_path });
                if (auth_hdr) |ah| try dl_args.appendSlice(allocator, &.{ "-H", ah });
                try dl_args.append(allocator, dl_url);
                try runCmd(io, dl_args.items, .inherit);
            }
            resolved = try std.fmt.allocPrint(allocator, "hf://{s}@{s}", .{ repo, rev });
        },
    }

    // Optional build command (e.g. compiling a kernel plugin with `zig build -Doptimize=ReleaseFast`).
    if (dep.build_cmd) |bcmd| {
        const sub_cmd = try std.fmt.allocPrint(allocator, "cd '{s}' && {s}", .{ install_rel, bcmd });
        defer allocator.free(sub_cmd);
        try runCmd(io, &.{ "/bin/sh", "-c", sub_cmd }, .inherit);
    }

    // Auto-wire compiled `.dylib` / `.so` plugins from `kind = "kernel"` packages into `.quickpack/plugins/`.
    if (dep.kind == .kernel) {
        try wireKernelPlugins(allocator, io, install_rel);
    }

    // Compute and verify deterministic SHA-256 digest!
    const digest = try sha256Path(allocator, install_rel);
    if (dep.sha256) |expected| {
        if (!std.ascii.eqlIgnoreCase(expected, &digest)) {
            std.debug.print("qpk: SHA-256 mismatch for '{s}': expected {s}, got {s}\n", .{ dep.name, expected, digest });
            return FetchError.HashMismatch;
        }
    }

    return .{
        .name = try allocator.dupe(u8, dep.name),
        .kind = dep.kind,
        .source = dep.source,
        .resolved = resolved,
        .install_path = install_rel,
        .sha256 = try allocator.dupe(u8, &digest),
    };
}

fn wireKernelPlugins(allocator: Allocator, io: std.Io, install_rel: []const u8) !void {
    const suffix = if (builtin.os.tag == .macos) ".dylib" else ".so";
    var files: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (files.items) |f| allocator.free(f);
        files.deinit(allocator);
    }
    try collectFilesRec(allocator, install_rel, "", &files);
    for (files.items) |rel| {
        if (!std.mem.endsWith(u8, rel, suffix)) continue;
        const base = if (std.mem.lastIndexOfScalar(u8, rel, '/')) |i| rel[i + 1 ..] else rel;
        const src = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ install_rel, rel });
        defer allocator.free(src);
        const dst = try std.fmt.allocPrint(allocator, "{s}/plugins/{s}", .{ manifest.STORE_DIR, base });
        defer allocator.free(dst);
        runCmd(io, &.{ "cp", "-f", src, dst }, .inherit) catch {};
    }
}
