//! Pure-Zig, fail-closed dependency patcher for `quickpack` (`qpk`).
//!
//! Supports:
//! - Standard unified diff `.patch` files (`--- a/path`, `+++ b/path`, `@@ -l,c +l,c @@` hunks),
//!   including file modification, file creation (`--- /dev/null`), and file deletion (`+++ /dev/null`),
//!   with strict context matching and ZERO external shell/patch(1) invocation.
//! - Explicit file overlay replacements (`replace: <rel_path>`).
//!
//! Strict security invariants (fail-closed):
//! - Rejects `..`, leading `/`, `\`, `:`, NUL/control chars, `.git` paths, and symlink escapes
//!   (via `lstat` `AT_SYMLINK_NOFOLLOW` + `realpath` containment inside `pkg_dir`).
//! - Runs the paranoid static security scanner (`scanner.scanPath`) on every patch/overlay file
//!   BEFORE applying it (blocking HIGH findings such as injected `curl | sh` payloads).
//! - Returns the exact SHA-256 of each applied patch file for deterministic `quickpack.lock` locking.

const std = @import("std");
const builtin = @import("builtin");
const manifest = @import("manifest.zig");
const scanner = @import("scanner.zig");

const Allocator = std.mem.Allocator;

const c_sys = struct {
    extern "c" fn realpath(path: [*:0]const u8, resolved_path: ?[*]u8) ?[*:0]u8;
    extern "c" fn free(ptr: ?*anyopaque) void;
};

pub const PatchError = error{
    InvalidPatchPath,
    InvalidPatchFormat,
    PatchTargetEscape,
    PatchContextMismatch,
    PatchSecurityScanFailed,
    IoFailed,
    OutOfMemory,
};

fn lstatFileTypeZ(path_z: [*:0]const u8) ?u32 {
    if (builtin.os.tag == .linux) {
        var stx: std.os.linux.Statx = undefined;
        const rc = std.os.linux.statx(
            std.posix.AT.FDCWD,
            path_z,
            std.os.linux.AT.SYMLINK_NOFOLLOW,
            .{ .TYPE = true },
            &stx,
        );
        if (std.os.linux.errno(rc) != .SUCCESS) return null;
        return stx.mode & std.c.S.IFMT;
    } else {
        var st: std.c.Stat = undefined;
        const rc = std.c.fstatat(std.posix.AT.FDCWD, path_z, &st, std.c.AT.SYMLINK_NOFOLLOW);
        if (std.posix.errno(rc) != .SUCCESS) return null;
        return @as(u32, @intCast(st.mode)) & std.c.S.IFMT;
    }
}

fn realpathAlloc(allocator: Allocator, path: []const u8) PatchError![]u8 {
    const pz = try allocator.dupeSentinel(u8, path, 0);
    defer allocator.free(pz);
    const ptr = c_sys.realpath(pz.ptr, null) orelse return PatchError.PatchTargetEscape;
    defer c_sys.free(@ptrCast(ptr));
    return try allocator.dupe(u8, std.mem.span(ptr));
}

fn isSameOrInside(child: []const u8, parent: []const u8) bool {
    if (std.mem.eql(u8, child, parent)) return true;
    if (std.mem.eql(u8, parent, "/")) return child.len > 1 and child[0] == '/';
    return child.len > parent.len and std.mem.startsWith(u8, child, parent) and child[parent.len] == '/';
}

/// Validates a target path inside a patched package directory (no `..`, leading `/`, `\`, `:`, NUL, or `.git`).
pub fn isSafePatchTargetRel(rel: []const u8) bool {
    return manifest.isSafeSubdir(rel);
}

/// Verifies every existing component along `<pkg_dir>/<rel_path>` has no symlinks and stays strictly
/// inside `realpath(pkg_dir)`.
pub fn validateTargetContained(allocator: Allocator, pkg_dir: []const u8, rel_path: []const u8) PatchError!void {
    if (!isSafePatchTargetRel(rel_path)) return PatchError.PatchTargetEscape;

    const clean_root = std.mem.trimEnd(u8, pkg_dir, "/");
    if (clean_root.len == 0) return PatchError.IoFailed;

    const real_root = try realpathAlloc(allocator, clean_root);
    defer allocator.free(real_root);

    var cur = try allocator.dupe(u8, clean_root);
    defer allocator.free(cur);

    var it = std.mem.splitScalar(u8, rel_path, '/');
    while (it.next()) |seg| {
        const next = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ cur, seg });
        allocator.free(cur);
        cur = next;

        const cz = try allocator.dupeSentinel(u8, cur, 0);
        defer allocator.free(cz);
        if (lstatFileTypeZ(cz.ptr)) |ftype| {
            if (ftype == std.c.S.IFLNK) return PatchError.PatchTargetEscape;
            const real_cur = try realpathAlloc(allocator, cur);
            defer allocator.free(real_cur);
            if (!isSameOrInside(real_cur, real_root)) return PatchError.PatchTargetEscape;
        }
    }
}

fn sha256BytesHex(data: []const u8) [64]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(data);
    var digest: [32]u8 = undefined;
    h.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}

fn scanPatchFileParanoid(allocator: Allocator, patch_path: []const u8, dep_name: []const u8) PatchError!void {
    var rep = scanner.scanPath(allocator, patch_path) catch |err| switch (err) {
        error.OutOfMemory => return PatchError.OutOfMemory,
        else => return PatchError.PatchSecurityScanFailed,
    };
    defer rep.deinit();

    if (rep.high_count > 0) {
        for (rep.findings.items) |f| {
            if (f.severity == .high) {
                std.debug.print("qpk: [PATCH HIGH] {s}:{d} ({s}): {s}\n", .{ f.path, f.line, f.rule, f.detail });
            }
        }
        std.debug.print("qpk: paranoid security scan blocked patch '{s}' for '{s}' ({d} HIGH finding(s))\n", .{
            patch_path,
            dep_name,
            rep.high_count,
        });
        return PatchError.PatchSecurityScanFailed;
    }
}

/// Normalizes a unified diff header path (`a/src/foo.zig\t2026-...` -> `"src/foo.zig"`, `"/dev/null"` -> `null`).
fn parseDiffHeaderPath(raw_in: []const u8) PatchError!?[]const u8 {
    var s = raw_in;
    if (std.mem.indexOfScalar(u8, s, '\t')) |tab| {
        s = s[0..tab];
    }
    s = std.mem.trim(u8, s, " \t\r\"");
    if (s.len == 0) return PatchError.InvalidPatchFormat;
    if (std.mem.eql(u8, s, "/dev/null")) return null;

    if (std.mem.startsWith(u8, s, "a/") or std.mem.startsWith(u8, s, "b/")) {
        s = s[2..];
    }
    if (!isSafePatchTargetRel(s)) return PatchError.PatchTargetEscape;
    return s;
}

const HunkHeader = struct {
    old_start: usize,
    old_count: usize,
    new_start: usize,
    new_count: usize,
};

fn parseRangePair(raw: []const u8) ?struct { start: usize, count: usize } {
    if (std.mem.indexOfScalar(u8, raw, ',')) |comma| {
        const st = std.fmt.parseInt(usize, raw[0..comma], 10) catch return null;
        const ct = std.fmt.parseInt(usize, raw[comma + 1 ..], 10) catch return null;
        return .{ .start = st, .count = ct };
    }
    const st = std.fmt.parseInt(usize, raw, 10) catch return null;
    return .{ .start = st, .count = 1 };
}

fn parseHunkHeader(line: []const u8) PatchError!HunkHeader {
    if (!std.mem.startsWith(u8, line, "@@ -")) return PatchError.InvalidPatchFormat;
    const after_minus = line["@@ -".len..];
    const sp1 = std.mem.indexOfScalar(u8, after_minus, ' ') orelse return PatchError.InvalidPatchFormat;
    const old_pair = parseRangePair(after_minus[0..sp1]) orelse return PatchError.InvalidPatchFormat;

    const rest1 = after_minus[sp1 + 1 ..];
    if (!std.mem.startsWith(u8, rest1, "+")) return PatchError.InvalidPatchFormat;
    const after_plus = rest1[1..];
    const sp2 = std.mem.indexOfScalar(u8, after_plus, ' ') orelse return PatchError.InvalidPatchFormat;
    const new_pair = parseRangePair(after_plus[0..sp2]) orelse return PatchError.InvalidPatchFormat;

    const rest2 = after_plus[sp2 + 1 ..];
    if (!std.mem.startsWith(u8, rest2, "@@")) return PatchError.InvalidPatchFormat;

    return .{
        .old_start = old_pair.start,
        .old_count = old_pair.count,
        .new_start = new_pair.start,
        .new_count = new_pair.count,
    };
}

const HunkOp = union(enum) {
    ctx: []const u8,
    del: []const u8,
    add: []const u8,
};

const Hunk = struct {
    header: HunkHeader,
    ops: std.ArrayListUnmanaged(HunkOp) = .empty,
    no_trailing_newline_new: bool = false,

    fn deinit(self: *Hunk, a: Allocator) void {
        self.ops.deinit(a);
    }
};

const FilePatch = struct {
    old_path: ?[]const u8,
    new_path: ?[]const u8,
    hunks: std.ArrayListUnmanaged(Hunk) = .empty,

    fn deinit(self: *FilePatch, a: Allocator) void {
        for (self.hunks.items) |*h| h.deinit(a);
        self.hunks.deinit(a);
    }
};

fn splitLinesBorrow(allocator: Allocator, text: []const u8) Allocator.Error!struct {
    lines: std.ArrayListUnmanaged([]const u8),
    had_trailing_nl: bool,
} {
    var lines: std.ArrayListUnmanaged([]const u8) = .empty;
    errdefer lines.deinit(allocator);
    if (text.len == 0) return .{ .lines = lines, .had_trailing_nl = false };

    const had_nl = text[text.len - 1] == '\n';
    const body = if (had_nl) text[0 .. text.len - 1] else text;
    var it = std.mem.splitScalar(u8, body, '\n');
    while (it.next()) |raw| {
        const clean = if (raw.len > 0 and raw[raw.len - 1] == '\r') raw[0 .. raw.len - 1] else raw;
        try lines.append(allocator, clean);
    }
    return .{ .lines = lines, .had_trailing_nl = had_nl };
}

fn parseUnifiedDiff(allocator: Allocator, diff_text: []const u8) PatchError!std.ArrayListUnmanaged(FilePatch) {
    var raw_lines: std.ArrayListUnmanaged([]const u8) = .empty;
    defer raw_lines.deinit(allocator);

    var lit = std.mem.splitScalar(u8, diff_text, '\n');
    while (lit.next()) |raw| {
        const clean = if (raw.len > 0 and raw[raw.len - 1] == '\r') raw[0 .. raw.len - 1] else raw;
        try raw_lines.append(allocator, clean);
    }

    var patches: std.ArrayListUnmanaged(FilePatch) = .empty;
    errdefer {
        for (patches.items) |*fp| fp.deinit(allocator);
        patches.deinit(allocator);
    }

    var i: usize = 0;
    while (i < raw_lines.items.len) {
        const line = raw_lines.items[i];
        if (!std.mem.startsWith(u8, line, "--- ")) {
            i += 1;
            continue;
        }
        if (i + 1 >= raw_lines.items.len or !std.mem.startsWith(u8, raw_lines.items[i + 1], "+++ ")) {
            return PatchError.InvalidPatchFormat;
        }

        const old_p = try parseDiffHeaderPath(line[4..]);
        const new_p = try parseDiffHeaderPath(raw_lines.items[i + 1][4..]);
        if (old_p == null and new_p == null) return PatchError.InvalidPatchFormat;

        var fp: FilePatch = .{ .old_path = old_p, .new_path = new_p };
        errdefer fp.deinit(allocator);
        i += 2;

        while (i < raw_lines.items.len) {
            const cur = raw_lines.items[i];
            if (std.mem.startsWith(u8, cur, "--- ") or std.mem.startsWith(u8, cur, "diff --git ")) {
                break;
            }
            if (cur.len == 0) {
                i += 1;
                continue;
            }
            if (!std.mem.startsWith(u8, cur, "@@ ")) {
                break;
            }
            const hdr = try parseHunkHeader(cur);
            var hunk: Hunk = .{ .header = hdr };
            errdefer hunk.deinit(allocator);
            i += 1;

            var old_seen: usize = 0;
            var new_seen: usize = 0;
            var last_was_add = false;
            while (old_seen < hdr.old_count or new_seen < hdr.new_count) {
                if (i >= raw_lines.items.len) return PatchError.InvalidPatchFormat;
                const hline = raw_lines.items[i];
                i += 1;

                if (std.mem.startsWith(u8, hline, "\\ No newline at end of file")) {
                    if (last_was_add) hunk.no_trailing_newline_new = true;
                    continue;
                }
                if (hline.len == 0) {
                    // Blank context line (common when trailing space is stripped).
                    try hunk.ops.append(allocator, .{ .ctx = "" });
                    old_seen += 1;
                    new_seen += 1;
                    last_was_add = false;
                } else if (hline[0] == ' ') {
                    try hunk.ops.append(allocator, .{ .ctx = hline[1..] });
                    old_seen += 1;
                    new_seen += 1;
                    last_was_add = false;
                } else if (hline[0] == '-') {
                    try hunk.ops.append(allocator, .{ .del = hline[1..] });
                    old_seen += 1;
                    last_was_add = false;
                } else if (hline[0] == '+') {
                    try hunk.ops.append(allocator, .{ .add = hline[1..] });
                    new_seen += 1;
                    last_was_add = true;
                } else {
                    return PatchError.InvalidPatchFormat;
                }
            }
            // Handle trailing `\ No newline at end of file` immediately following the last hunk line.
            if (i < raw_lines.items.len and std.mem.startsWith(u8, raw_lines.items[i], "\\ No newline at end of file")) {
                if (last_was_add) hunk.no_trailing_newline_new = true;
                i += 1;
            }
            if (old_seen != hdr.old_count or new_seen != hdr.new_count) {
                return PatchError.InvalidPatchFormat;
            }
            try fp.hunks.append(allocator, hunk);
        }

        if (fp.hunks.items.len == 0 and old_p != null and new_p != null) {
            return PatchError.InvalidPatchFormat;
        }
        try patches.append(allocator, fp);
    }

    if (patches.items.len == 0) return PatchError.InvalidPatchFormat;
    return patches;
}

fn applySingleFilePatch(allocator: Allocator, io: std.Io, pkg_dir: []const u8, fp: *const FilePatch) PatchError!void {
    const clean_root = std.mem.trimEnd(u8, pkg_dir, "/");
    const cwd = std.Io.Dir.cwd();

    // Validate containment of both old and new paths BEFORE touching any file.
    if (fp.old_path) |op| try validateTargetContained(allocator, clean_root, op);
    if (fp.new_path) |np| try validateTargetContained(allocator, clean_root, np);

    // Case 1: File deletion (`+++ /dev/null`).
    if (fp.new_path == null) {
        const rel = fp.old_path.?;
        const full = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ clean_root, rel });
        defer allocator.free(full);
        const full_z = try allocator.dupeSentinel(u8, full, 0);
        defer allocator.free(full_z);
        const ftype = lstatFileTypeZ(full_z.ptr) orelse return PatchError.PatchContextMismatch;
        if (ftype != std.c.S.IFREG) return PatchError.PatchTargetEscape;
        cwd.deleteFile(io, full) catch return PatchError.IoFailed;
        return;
    }

    const target_rel = fp.new_path.?;
    const target_full = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ clean_root, target_rel });
    defer allocator.free(target_full);

    // Load original content (empty for new-file creation `--- /dev/null`).
    var orig_buf: ?[]u8 = null;
    defer if (orig_buf) |b| allocator.free(b);
    if (fp.old_path) |op| {
        const old_full = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ clean_root, op });
        defer allocator.free(old_full);
        const old_z = try allocator.dupeSentinel(u8, old_full, 0);
        defer allocator.free(old_z);
        const ftype = lstatFileTypeZ(old_z.ptr) orelse return PatchError.PatchContextMismatch;
        if (ftype != std.c.S.IFREG) return PatchError.PatchTargetEscape;
        orig_buf = cwd.readFileAlloc(io, old_full, allocator, .limited(32 * 1024 * 1024)) catch return PatchError.IoFailed;
    }

    var split = try splitLinesBorrow(allocator, orig_buf orelse "");
    defer split.lines.deinit(allocator);
    const orig_lines = split.lines.items;

    var out_lines: std.ArrayListUnmanaged([]const u8) = .empty;
    defer out_lines.deinit(allocator);

    var src_idx: usize = 0;
    var suppress_trailing_nl = false;

    for (fp.hunks.items) |*h| {
        const target_start: usize = if (h.header.old_count == 0)
            h.header.old_start
        else blk_s: {
            if (h.header.old_start == 0) return PatchError.InvalidPatchFormat;
            break :blk_s h.header.old_start - 1;
        };
        if (target_start < src_idx or target_start > orig_lines.len) {
            return PatchError.PatchContextMismatch;
        }
        while (src_idx < target_start) : (src_idx += 1) {
            try out_lines.append(allocator, orig_lines[src_idx]);
        }

        for (h.ops.items) |op| {
            switch (op) {
                .ctx => |expected| {
                    if (src_idx >= orig_lines.len or !std.mem.eql(u8, orig_lines[src_idx], expected)) {
                        return PatchError.PatchContextMismatch;
                    }
                    try out_lines.append(allocator, orig_lines[src_idx]);
                    src_idx += 1;
                },
                .del => |expected| {
                    if (src_idx >= orig_lines.len or !std.mem.eql(u8, orig_lines[src_idx], expected)) {
                        return PatchError.PatchContextMismatch;
                    }
                    src_idx += 1;
                },
                .add => |added| {
                    try out_lines.append(allocator, added);
                },
            }
        }
        if (h.no_trailing_newline_new) suppress_trailing_nl = true;
    }

    while (src_idx < orig_lines.len) : (src_idx += 1) {
        try out_lines.append(allocator, orig_lines[src_idx]);
    }

    var aw: std.Io.Writer.Allocating = .init(allocator);
    defer aw.deinit();
    const w = &aw.writer;
    for (out_lines.items, 0..) |ol, idx| {
        if (idx > 0) w.writeByte('\n') catch return PatchError.OutOfMemory;
        w.writeAll(ol) catch return PatchError.OutOfMemory;
    }
    const want_trailing_nl = out_lines.items.len > 0 and !suppress_trailing_nl and (fp.old_path == null or split.had_trailing_nl or orig_lines.len == 0);
    if (want_trailing_nl) {
        w.writeByte('\n') catch return PatchError.OutOfMemory;
    }

    // Ensure parent dirs exist (re-verified symlink-free).
    if (std.mem.lastIndexOfScalar(u8, target_full, '/')) |slash| {
        cwd.createDirPath(io, target_full[0..slash]) catch return PatchError.IoFailed;
    }
    try validateTargetContained(allocator, clean_root, target_rel);

    const out_bytes = aw.toOwnedSlice() catch return PatchError.OutOfMemory;
    defer allocator.free(out_bytes);
    cwd.writeFile(io, .{ .sub_path = target_full, .data = out_bytes }) catch return PatchError.IoFailed;
}

/// Applies an in-memory unified diff string cleanly to `pkg_dir` with full path/symlink containment validation.
pub fn applyUnifiedDiffText(allocator: Allocator, io: std.Io, pkg_dir: []const u8, diff_text: []const u8) PatchError!void {
    var file_patches = try parseUnifiedDiff(allocator, diff_text);
    defer {
        for (file_patches.items) |*fp| fp.deinit(allocator);
        file_patches.deinit(allocator);
    }
    // Pass 1: validate EVERY path in the entire diff before modifying any file.
    for (file_patches.items) |*fp| {
        if (fp.old_path) |op| try validateTargetContained(allocator, pkg_dir, op);
        if (fp.new_path) |np| try validateTargetContained(allocator, pkg_dir, np);
    }
    // Pass 2: apply each file patch deterministically.
    for (file_patches.items) |*fp| {
        try applySingleFilePatch(allocator, io, pkg_dir, fp);
    }
}

/// Validates, paranoid-scans, hashes, and applies a `PatchRef` (unified diff `.patch` file or explicit
/// `replace:` file overlay) to `pkg_dir`. Returns the patch file's 64-hex SHA-256 for `quickpack.lock`.
pub fn applyPatchRef(
    allocator: Allocator,
    io: std.Io,
    pkg_dir: []const u8,
    patch_ref: *const manifest.PatchRef,
    dep_name: []const u8,
) PatchError![64]u8 {
    if (!manifest.isSafePatchSourcePath(patch_ref.path)) return PatchError.InvalidPatchPath;
    const pz = try allocator.dupeSentinel(u8, patch_ref.path, 0);
    defer allocator.free(pz);
    const ftype = lstatFileTypeZ(pz.ptr) orelse return PatchError.InvalidPatchPath;
    if (ftype != std.c.S.IFREG) return PatchError.PatchTargetEscape;

    // Paranoid scan on the patch/overlay file BEFORE applying!
    try scanPatchFileParanoid(allocator, patch_ref.path, dep_name);

    const cwd = std.Io.Dir.cwd();
    const patch_bytes = cwd.readFileAlloc(io, patch_ref.path, allocator, .limited(16 * 1024 * 1024)) catch return PatchError.IoFailed;
    defer allocator.free(patch_bytes);
    const patch_sha = sha256BytesHex(patch_bytes);

    if (patch_ref.replace) |dest_rel| {
        const clean_root = std.mem.trimEnd(u8, pkg_dir, "/");
        try validateTargetContained(allocator, clean_root, dest_rel);
        const dest_full = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ clean_root, dest_rel });
        defer allocator.free(dest_full);
        if (std.mem.lastIndexOfScalar(u8, dest_full, '/')) |slash| {
            cwd.createDirPath(io, dest_full[0..slash]) catch return PatchError.IoFailed;
        }
        try validateTargetContained(allocator, clean_root, dest_rel);
        cwd.writeFile(io, .{ .sub_path = dest_full, .data = patch_bytes }) catch return PatchError.IoFailed;
    } else {
        try applyUnifiedDiffText(allocator, io, pkg_dir, patch_bytes);
    }

    return patch_sha;
}
