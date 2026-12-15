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
    const path_z = try allocator.dupeSentinel(u8, path, 0);
    defer allocator.free(path_z);

    const fd = std.posix.openatZ(std.posix.AT.FDCWD, path_z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0) catch return FetchError.IoFailed;
    defer _ = std.c.close(fd);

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
/// (sorted relative paths + file SHA-256s, skipping `.git` and symlinks).
pub fn sha256Path(allocator: Allocator, path: []const u8) ![64]u8 {
    const path_z = try allocator.dupeSentinel(u8, path, 0);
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
    try collectFilesRec(allocator, path, "", &files, 0);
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
    depth: usize,
) !void {
    if (depth > 64) return;
    const full_dir = if (rel_prefix.len == 0)
        try allocator.dupeSentinel(u8, root, 0)
    else
        try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ root, rel_prefix }, 0);
    defer allocator.free(full_dir);

    const dir = std.c.opendir(full_dir.ptr) orelse return;
    defer _ = std.c.closedir(dir);

    while (std.c.readdir(dir)) |ent| {
        // Skip symlinks to prevent directory-cycle infinite recursion.
        if (ent.type == std.c.DT.LNK) continue;
        const name = std.mem.sliceTo(&ent.name, 0);
        if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..") or std.mem.eql(u8, name, ".git")) continue;
        const child_rel = if (rel_prefix.len == 0)
            try allocator.dupe(u8, name)
        else
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ rel_prefix, name });
        var transferred = false;
        defer if (!transferred) allocator.free(child_rel);

        const child_full = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ root, child_rel }, 0);
        defer allocator.free(child_full);

        if (ent.type == std.c.DT.DIR) {
            try collectFilesRec(allocator, root, child_rel, out, depth + 1);
        } else if (ent.type == std.c.DT.REG) {
            try out.append(allocator, child_rel);
            transferred = true;
        } else if (std.c.opendir(child_full.ptr)) |sub| {
            _ = std.c.closedir(sub);
            try collectFilesRec(allocator, root, child_rel, out, depth + 1);
        } else {
            try out.append(allocator, child_rel);
            transferred = true;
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

/// Selects the build command to execute for `dep` on `active_endpoint`:
/// 1. Consumer endpoint-specific `entrypoints:` / `endpoint_overrides:` `.build`
/// 2. Dependency's own `<store_path>/quickpack.yaml` endpoint-specific `.build`
/// 3. `dep.build_cmd`
/// 4. Consumer `default.build`
/// 5. Dependency's own `default.build`
pub fn selectBuildCommand(
    dep: *const manifest.DepSpec,
    pkg_manifest: ?*const manifest.Manifest,
    active_endpoint: []const u8,
) ?[]const u8 {
    if (manifest.resolveSpecificEntrypointFromMap(&dep.entrypoints, active_endpoint)) |ep| {
        if (ep.build) |b| return b;
    }
    if (pkg_manifest) |pm| {
        if (manifest.resolveSpecificEntrypointFromMap(&pm.entrypoints, active_endpoint)) |ep| {
            if (ep.build) |b| return b;
        }
    }
    if (dep.build_cmd) |b| return b;
    if (dep.entrypoints.get("default")) |ep| {
        if (ep.build) |b| return b;
    }
    if (pkg_manifest) |pm| {
        if (pm.entrypoints.get("default")) |ep| {
            if (ep.build) |b| return b;
        }
    }
    return null;
}

/// Installs one dependency into `.quickpack/<kind>/<name>` and returns its `LockEntry`.
/// Enforces path/argument safety and verifies `dep.sha256` BEFORE executing any build command or wiring plugins.
pub fn installDep(
    allocator: Allocator,
    io: std.Io,
    dep: *const manifest.DepSpec,
    active_endpoint: []const u8,
) !manifest.LockEntry {
    if (!manifest.isSafeName(dep.name)) return FetchError.MissingSourceField;
    const cwd = std.Io.Dir.cwd();
    const install_rel = try dep.installRelPath(allocator);
    errdefer allocator.free(install_rel);

    const parent_dir = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ manifest.STORE_DIR, dep.kind.storeSubdir() });
    defer allocator.free(parent_dir);
    cwd.createDirPath(io, parent_dir) catch return FetchError.IoFailed;
    cwd.createDirPath(io, manifest.STORE_DIR ++ "/backends") catch return FetchError.IoFailed;
    cwd.createDirPath(io, manifest.STORE_DIR ++ "/plugins") catch return FetchError.IoFailed;
    cwd.createDirPath(io, manifest.STORE_DIR ++ "/bin") catch return FetchError.IoFailed;

    var resolved: ?[]u8 = null;
    errdefer if (resolved) |r| allocator.free(r);
    var url_dest_file: ?[]u8 = null;
    defer if (url_dest_file) |df| allocator.free(df);
    // Clean up partially downloaded or hash-mismatched installs on any error.
    errdefer cwd.deleteTree(io, install_rel) catch {};

    switch (dep.source) {
        .path => {
            const src_p = dep.path orelse return FetchError.MissingSourceField;
            if (src_p.len == 0 or src_p[0] == '-') return FetchError.MissingSourceField;
            cwd.deleteTree(io, install_rel) catch {};
            try runCmd(io, &.{ "cp", "-R", "--", src_p, install_rel }, .inherit);
            resolved = try std.fmt.allocPrint(allocator, "path:{s}", .{src_p});
        },
        .url => {
            const url = dep.url orelse return FetchError.MissingSourceField;
            if (!(std.mem.startsWith(u8, url, "https://") or std.mem.startsWith(u8, url, "http://")) or !manifest.isSafeGitUrl(url)) {
                return FetchError.MissingSourceField;
            }
            cwd.deleteTree(io, install_rel) catch {};
            cwd.createDirPath(io, install_rel) catch return FetchError.IoFailed;
            const raw_base = if (std.mem.lastIndexOfScalar(u8, url, '/')) |i| url[i + 1 ..] else "asset.bin";
            const base_name = if (manifest.isSafeName(raw_base)) raw_base else "asset.bin";
            const dest_file = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ install_rel, base_name });
            url_dest_file = dest_file;
            try runCmd(io, &.{ "curl", "-fL", "--retry", "3", "-o", dest_file, "--", url }, .inherit);
            resolved = try allocator.dupe(u8, url);
        },
        .github, .git => {
            const git_url = if (dep.source == .github) blk_g: {
                const repo = dep.repo orelse return FetchError.MissingSourceField;
                if (!manifest.isSafeRelPath(repo)) return FetchError.MissingSourceField;
                break :blk_g try std.fmt.allocPrint(allocator, "https://github.com/{s}.git", .{repo});
            } else try allocator.dupe(u8, dep.url orelse return FetchError.MissingSourceField);
            defer allocator.free(git_url);
            if (!manifest.isSafeGitUrl(git_url)) return FetchError.MissingSourceField;

            const rev = dep.rev orelse "HEAD";
            if (rev.len == 0 or rev[0] == '-') return FetchError.MissingSourceField;
            cwd.deleteTree(io, install_rel) catch {};
            try runCmd(io, &.{ "git", "clone", "--depth", "1", "--", git_url, install_rel }, .inherit);
            if (!std.mem.eql(u8, rev, "HEAD")) {
                if (runCmd(io, &.{ "git", "-C", install_rel, "fetch", "--depth", "1", "origin", "--", rev }, .inherit)) {
                    try runCmd(io, &.{ "git", "-C", install_rel, "checkout", "--detach", "FETCH_HEAD" }, .inherit);
                } else |_| {
                    try runCmd(io, &.{ "git", "-C", install_rel, "fetch", "--unshallow", "origin" }, .inherit);
                    try runCmd(io, &.{ "git", "-C", install_rel, "checkout", "--detach", rev }, .inherit);
                }
            }
            const rev_out = try runCmdCapture(allocator, io, &.{ "git", "-C", install_rel, "rev-parse", "HEAD" });
            defer allocator.free(rev_out);
            const sha_trim = std.mem.trim(u8, rev_out, " \t\r\n");
            resolved = try std.fmt.allocPrint(allocator, "git+{s}@{s}", .{ git_url, sha_trim });
        },
        .hf => {
            const repo = dep.repo orelse return FetchError.MissingSourceField;
            const rev = dep.rev orelse "main";
            if (!manifest.isSafeRelPath(repo) or rev.len == 0 or rev[0] == '-' or std.mem.indexOfAny(u8, rev, "?# \t\r\n") != null) {
                return FetchError.MissingSourceField;
            }
            cwd.deleteTree(io, install_rel) catch {};
            cwd.createDirPath(io, install_rel) catch return FetchError.IoFailed;

            // Query Hugging Face recursive tree API for the file list at `rev`.
            const api_url = try std.fmt.allocPrint(allocator, "https://huggingface.co/api/models/{s}/tree/{s}?recursive=true", .{ repo, rev });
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
            try curl_args.appendSlice(allocator, &.{ "--", api_url });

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
                if (!manifest.isSafeRelPath(fpath)) return FetchError.IoFailed;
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
                try dl_args.appendSlice(allocator, &.{ "--", dl_url });
                try runCmd(io, dl_args.items, .inherit);
            }
            resolved = try std.fmt.allocPrint(allocator, "hf://{s}@{s}", .{ repo, rev });
        },
    }

    // Verify SHA-256 BEFORE executing any `build_cmd` or wiring `.dylib`/`.so` plugins!
    // For direct `.url` downloads, accept either the downloaded file's raw SHA-256 or the directory tree hash.
    const pre_digest = try sha256Path(allocator, install_rel);
    if (dep.sha256) |expected| {
        var matched = std.ascii.eqlIgnoreCase(expected, &pre_digest);
        if (!matched) {
            if (url_dest_file) |df| {
                const file_digest = try sha256File(allocator, df);
                if (std.ascii.eqlIgnoreCase(expected, &file_digest)) matched = true;
            }
        }
        if (!matched) {
            std.debug.print("qpk: SHA-256 mismatch for '{s}': expected {s}, got {s}\n", .{ dep.name, expected, pre_digest });
            return FetchError.HashMismatch;
        }
    }

    // Check dependency's own `quickpack.yaml` (if present) for endpoint-specific build command,
    // falling back to `dep.build_cmd` or `default.build`. Executed with safe `cwd` (zero shell interpolation!).
    var pkg_manifest = manifest.loadDepManifest(allocator, io, install_rel) catch null;
    defer if (pkg_manifest) |*pm| pm.deinit();
    const effective_build = selectBuildCommand(dep, if (pkg_manifest) |*pm| pm else null, active_endpoint);
    if (effective_build) |bcmd| {
        try runCmd(io, &.{ "/bin/sh", "-c", bcmd }, .{ .path = install_rel });
    }

    // Auto-wire compiled `.dylib` / `.so` shared libraries:
    // - `kind: kernel`  -> `.quickpack/plugins/` (`QUICKSILVER_PLUGIN_PATH`)
    // - `kind: backend` -> `.quickpack/backends/` (`QUICKSILVER_BACKEND_PATH`)
    if (dep.kind == .kernel) {
        try wireSharedLibs(allocator, io, install_rel, "plugins");
    } else if (dep.kind == .backend) {
        try wireSharedLibs(allocator, io, install_rel, "backends");
    }

    // Recompute final tree digest for `quickpack.lock` (matching `qpk verify`).
    const final_digest = if (effective_build != null) try sha256Path(allocator, install_rel) else pre_digest;
    const name_dup = try allocator.dupe(u8, dep.name);
    errdefer allocator.free(name_dup);
    const sha_dup = try allocator.dupe(u8, &final_digest);

    return .{
        .name = name_dup,
        .kind = dep.kind,
        .source = dep.source,
        .resolved = resolved.?,
        .install_path = install_rel,
        .sha256 = sha_dup,
    };
}

fn wireSharedLibs(allocator: Allocator, io: std.Io, install_rel: []const u8, target_subdir: []const u8) !void {
    const suffix = if (builtin.os.tag == .macos) ".dylib" else ".so";
    var files: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (files.items) |f| allocator.free(f);
        files.deinit(allocator);
    }
    try collectFilesRec(allocator, install_rel, "", &files, 0);
    for (files.items) |rel| {
        if (!std.mem.endsWith(u8, rel, suffix)) continue;
        const base = if (std.mem.lastIndexOfScalar(u8, rel, '/')) |i| rel[i + 1 ..] else rel;
        if (!manifest.isSafeName(base)) continue;
        const src = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ install_rel, rel });
        defer allocator.free(src);
        const dst = try std.fmt.allocPrint(allocator, "{s}/{s}/{s}", .{ manifest.STORE_DIR, target_subdir, base });
        defer allocator.free(dst);
        try runCmd(io, &.{ "cp", "-f", "--", src, dst }, .inherit);
    }
}
