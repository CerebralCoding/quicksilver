//! Package fetcher, streaming SHA-256 verifier, monorepo sparse-checkout / archive subdir
//! extractor, SemVer git tag resolver, paranoid security scan gate, `.quickpack/` installer,
//! and plugin auto-wirer.
//!
//! Supports:
//! - Hugging Face repos (`hf://org/repo[//subdir]@rev` via HF tree API + `/resolve/<rev>/<file>`, honors `HF_TOKEN`)
//! - GitHub repos, tags & monorepo subpaths (`github:owner/repo[//subdir][@ref|^range]`, honors `GITHUB_TOKEN`)
//! - Custom Git servers (`git+https://...`, `git:https://...`, `git+ssh://...` with `//subdir` & SemVer ranges)
//! - Direct URL assets & archives (`https://...` and `https://.../pkg.tar.gz//subdir` with SHA-256 verification)
//! - Local paths (`path:../foo[//subdir]` validated, scanned, and copied cleanly into `.quickpack/`)

const std = @import("std");
const builtin = @import("builtin");
const manifest = @import("manifest.zig");
const scanner = @import("scanner.zig");
const semver = @import("semver.zig");
const adapter = @import("adapter.zig");
const license = @import("license.zig");
const approval = @import("approval.zig");
const patcher = @import("patcher.zig");

const Allocator = std.mem.Allocator;

const c_sys = struct {
    extern "c" fn realpath(path: [*:0]const u8, resolved_path: ?[*]u8) ?[*:0]u8;
    extern "c" fn free(ptr: ?*anyopaque) void;
    extern "c" fn getpid() c_int;
    extern "c" fn rmdir(path: [*:0]const u8) c_int;
};

var staging_counter: std.atomic.Value(u64) = .init(0);

pub const FetchError = error{
    MissingSourceField,
    InvalidSubdir,
    SubdirNotFound,
    PathEscape,
    SecurityScanFailed,
    BuildApprovalRequired,
    InvalidVersion,
    VersionResolutionFailed,
    DependencyVersionConflict,
    InvalidTransitiveManifest,
    InvalidAdapter,
    LicenseCheckFailed,
    PatchFailed,
    CommandFailed,
    HashMismatch,
    UnsupportedArchive,
    UnsupportedEndpoint,
    ArchiveTooLarge,
    IoFailed,
    OutOfMemory,
};

pub const InstallOptions = struct {
    /// Existing lockfile entry for this dependency (honored on `qpk install` when still valid).
    store_name: ?[]const u8 = null,
    pinned_lock: ?*const manifest.LockEntry = null,
    /// When true (`qpk update`), ignores `pinned_lock` and re-resolves the highest satisfying SemVer tag.
    allow_update: bool = false,
    /// Override `.quickpack` store root directory (defaults to `manifest.STORE_DIR`).
    store_root: []const u8 = manifest.STORE_DIR,
    /// Preferences for fresh resolutions only. Compatible pins still win.
    peer_ranges: []const semver.Range = &.{},
    /// Mandatory constraints on Git tag resolution.
    extra_version_ranges: []const []const u8 = &.{},
    /// Whether to execute resolved `build:` commands during install (`false` = fetch/scan/adapt only).
    run_builds: bool = false,
    request: ?*approval.Request = null,
    enforce_approval: bool = false,
    defer_wiring: bool = false,
    remove_root: ?[]const u8 = null,
    device: ?[]const u8 = null,
    expected_fingerprint: ?[64]u8 = null,
    expected_epoch: ?u64 = null,
    /// False only for locked replay of a lock written before unordered manifest
    /// lists were sorted, so derived request and identity digests stay valid.
    sort_lists: bool = true,
    recipe_digest: [32]u8 = @splat(0),
    /// Optional license compliance policy (`licenses:` / `license_policy:` from `quickpack.yaml`).
    license_policy: ?*const license.LicensePolicy = null,
    /// Optional extra environment variables from active external device recipes (`--recipe`).
    recipe_env: ?*const std.StringArrayHashMapUnmanaged([]u8) = null,
};

fn formatHex32(digest: [32]u8) [64]u8 {
    return std.fmt.bytesToHex(digest, .lower);
}

fn downloadVerified(a: Allocator, io: std.Io, url: []const u8, path: []const u8, expected: []const u8) FetchError!void {
    try runCmd(io, &.{ "curl", "-q", "-fL", "--proto", "=http,https", "--retry", "3", "-o", path, "--", url }, .inherit);
    const digest = try sha256File(a, path);
    if (!std.ascii.eqlIgnoreCase(expected, &digest)) {
        std.debug.print("qpk: SHA-256 mismatch for download: expected {s}, got {s}\n", .{ expected, digest });
        return FetchError.HashMismatch;
    }
}

/// Computes streaming SHA-256 of a single file using constant 64 KiB memory (safe for 50 GB weights!).
pub fn sha256File(allocator: Allocator, path: []const u8) FetchError![64]u8 {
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
pub fn sha256Path(allocator: Allocator, path: []const u8) FetchError![64]u8 {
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

pub fn pathMode(allocator: Allocator, path: []const u8) ?u32 {
    const path_z = allocator.dupeSentinel(u8, path, 0) catch return null;
    defer allocator.free(path_z);
    if (builtin.os.tag == .linux) {
        var stx: std.os.linux.Statx = undefined;
        const rc = std.os.linux.statx(
            std.posix.AT.FDCWD,
            path_z.ptr,
            std.os.linux.AT.SYMLINK_NOFOLLOW,
            .{ .TYPE = true, .MODE = true },
            &stx,
        );
        if (std.os.linux.errno(rc) != .SUCCESS) return null;
        return @as(u32, stx.mode) & 0o777;
    } else {
        var st: std.c.Stat = undefined;
        const rc = std.c.fstatat(std.posix.AT.FDCWD, path_z.ptr, &st, std.c.AT.SYMLINK_NOFOLLOW);
        if (std.posix.errno(rc) != .SUCCESS) return null;
        return @as(u32, @intCast(st.mode)) & 0o777;
    }
}

fn realpathAlloc(allocator: Allocator, path: []const u8) FetchError![]u8 {
    const path_z = try allocator.dupeSentinel(u8, path, 0);
    defer allocator.free(path_z);
    const resolved_ptr = c_sys.realpath(path_z.ptr, null) orelse return FetchError.PathEscape;
    defer c_sys.free(@ptrCast(resolved_ptr));
    return try allocator.dupe(u8, std.mem.span(resolved_ptr));
}

fn isStrictlyInside(child: []const u8, parent: []const u8) bool {
    if (std.mem.eql(u8, parent, "/")) {
        return child.len > 1 and child[0] == '/';
    }
    return child.len > parent.len and std.mem.startsWith(u8, child, parent) and child[parent.len] == '/';
}

fn isSameOrInside(child: []const u8, parent: []const u8) bool {
    return std.mem.eql(u8, child, parent) or isStrictlyInside(child, parent);
}

fn checkNoEscapingSymlinksRec(
    allocator: Allocator,
    dir_path: []const u8,
    real_subdir_root: []const u8,
    depth: usize,
) FetchError!void {
    if (depth > 64) return FetchError.PathEscape;
    const dir_z = try allocator.dupeSentinel(u8, dir_path, 0);
    defer allocator.free(dir_z);

    const dir_fd = std.posix.openatZ(
        std.posix.AT.FDCWD,
        dir_z.ptr,
        .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true },
        0,
    ) catch |err| {
        return if (err == error.SymLinkLoop) FetchError.PathEscape else FetchError.IoFailed;
    };

    const dir = std.c.fdopendir(dir_fd) orelse {
        _ = std.c.close(dir_fd);
        return FetchError.IoFailed;
    };
    defer _ = std.c.closedir(dir);

    while (std.c.readdir(dir)) |ent| {
        const name = std.mem.sliceTo(&ent.name, 0);
        if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) continue;
        const child = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir_path, name });
        defer allocator.free(child);
        const child_z = try allocator.dupeSentinel(u8, child, 0);
        defer allocator.free(child_z);

        const ftype = lstatFileTypeZ(child_z.ptr) orelse return FetchError.IoFailed;
        if (ftype == std.c.S.IFLNK) {
            // Reject any symlink whose target escapes `real_subdir_root` (or is dangling).
            const target_real = realpathAlloc(allocator, child) catch return FetchError.PathEscape;
            defer allocator.free(target_real);
            if (!isSameOrInside(target_real, real_subdir_root)) {
                return FetchError.PathEscape;
            }
        } else if (ftype == std.c.S.IFDIR) {
            try checkNoEscapingSymlinksRec(allocator, child, real_subdir_root, depth + 1);
        }
    }
}

/// Strictly validates that `<staging_root>/<subdir>`:
/// 1. passes `manifest.isSafeSubdir(subdir)`,
/// 2. has zero symlink components along the path from `staging_root` to `subdir`,
/// 3. exists as a directory whose `realpath` stays strictly inside `realpath(staging_root)`, and
/// 4. contains zero symlinks escaping `<staging_root>/<subdir>`.
/// Returns the owned joined path `<staging_root>/<subdir>`.
pub fn validateSubdirContained(
    allocator: Allocator,
    staging_root: []const u8,
    subdir: []const u8,
) FetchError![]u8 {
    if (!manifest.isSafeSubdir(subdir)) return FetchError.InvalidSubdir;

    const clean_root = std.mem.trimEnd(u8, staging_root, "/");
    if (clean_root.len == 0) return FetchError.IoFailed;

    var cur = try allocator.dupe(u8, clean_root);
    errdefer allocator.free(cur);

    // Check every intermediate and final path component with lstat (AT_SYMLINK_NOFOLLOW).
    var it = std.mem.splitScalar(u8, subdir, '/');
    while (it.next()) |seg| {
        const next = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ cur, seg });
        allocator.free(cur);
        cur = next;

        const cur_z = try allocator.dupeSentinel(u8, cur, 0);
        defer allocator.free(cur_z);
        const ftype = lstatFileTypeZ(cur_z.ptr) orelse return FetchError.SubdirNotFound;
        if (ftype == std.c.S.IFLNK) return FetchError.PathEscape;
        if (ftype != std.c.S.IFDIR) return FetchError.SubdirNotFound;
    }

    const real_root = try realpathAlloc(allocator, clean_root);
    defer allocator.free(real_root);
    const real_sub = try realpathAlloc(allocator, cur);
    defer allocator.free(real_sub);

    if (!isStrictlyInside(real_sub, real_root)) {
        return FetchError.PathEscape;
    }

    try checkNoEscapingSymlinksRec(allocator, cur, real_sub, 0);
    return cur;
}

/// Runs the paranoid static supply-chain security scanner over `target_path` and fails closed on any HIGH finding.
pub fn runParanoidScan(allocator: Allocator, target_path: []const u8, dep_name: []const u8) FetchError!void {
    return scanPackage(allocator, target_path, dep_name, null);
}

// A native entrypoint is expected only after its approved build. All
// pre-build scans and every other binary still use the strict policy.
fn scanPackage(allocator: Allocator, target_path: []const u8, dep_name: []const u8, built_library: ?[]const u8) FetchError!void {
    var rep = scanner.scanPath(allocator, target_path) catch |err| switch (err) {
        error.OutOfMemory => return FetchError.OutOfMemory,
        else => return FetchError.SecurityScanFailed,
    };
    defer rep.deinit();

    if (built_library) |expected| {
        for (rep.findings.items) |f| {
            if (f.severity == .high and std.mem.eql(u8, f.rule, "unexpected-native-binary") and
                std.mem.eql(u8, f.path, expected)) {
                rep.high_count -= 1;
                break;
            }
        }
    }
    if (rep.high_count > 0) {
        for (rep.findings.items) |f| {
            if (f.severity == .high) {
                if (f.line > 0) {
                    std.debug.print("qpk: [HIGH] {s}:{d} ({s}): {s}\n", .{ f.path, f.line, f.rule, f.detail });
                } else {
                    std.debug.print("qpk: [HIGH] {s} ({s}): {s}\n", .{ f.path, f.rule, f.detail });
                }
            }
        }
        std.debug.print("qpk: paranoid security scan blocked '{s}' ({d} HIGH finding(s))\n", .{ dep_name, rep.high_count });
        return FetchError.SecurityScanFailed;
    }
}

fn restrictStagingMode(allocator: Allocator, path: []const u8) FetchError!void {
    const path_z = try allocator.dupeSentinel(u8, path, 0);
    defer allocator.free(path_z);
    if (std.c.chmod(path_z.ptr, 0o700) != 0) return FetchError.IoFailed;
}

fn pruneEmptyDir(allocator: Allocator, path: []const u8) void {
    const path_z = allocator.dupeSentinel(u8, path, 0) catch return;
    defer allocator.free(path_z);
    _ = c_sys.rmdir(path_z.ptr);
}

pub fn makeUniqueStagingDirIn(
    allocator: Allocator,
    io: std.Io,
    staging_parent: []const u8,
    prefix: []const u8,
    dep_name: []const u8,
) FetchError![]u8 {
    const cwd = std.Io.Dir.cwd();
    cwd.createDirPath(io, staging_parent) catch return FetchError.IoFailed;
    try restrictStagingMode(allocator, staging_parent);

    const seq = staging_counter.fetchAdd(1, .monotonic);
    const pid = c_sys.getpid();
    const dir = try std.fmt.allocPrint(allocator, "{s}/{s}-{s}-{d}-{d}", .{ staging_parent, prefix, dep_name, pid, seq });
    errdefer allocator.free(dir);
    cwd.deleteTree(io, dir) catch {};
    cwd.createDirPath(io, dir) catch return FetchError.IoFailed;
    errdefer cwd.deleteTree(io, dir) catch {};
    try restrictStagingMode(allocator, dir);
    return dir;
}

fn makeUniqueStagingDir(allocator: Allocator, io: std.Io, prefix: []const u8, dep_name: []const u8) FetchError![]u8 {
    return makeUniqueStagingDirIn(allocator, io, manifest.STORE_DIR ++ "/.staging", prefix, dep_name);
}

/// Runs the mandatory fail-closed license compliance check over `target_path`, returning the
/// detected primary SPDX license string (owned) or `FetchError.LicenseCheckFailed` if blocked.
pub fn runLicenseCheck(
    allocator: Allocator,
    io: std.Io,
    target_path: []const u8,
    dep_name: []const u8,
    dep_kind: manifest.DepKind,
    policy_opt: ?*const license.LicensePolicy,
) FetchError!?[]u8 {
    const is_code = dep_kind == .backend or dep_kind == .kernel or dep_kind == .lib;
    var rep = try license.checkPackageLicense(allocator, io, target_path, is_code, policy_opt);
    defer rep.deinit();

    for (rep.warnings.items) |wmsg| {
        std.debug.print("qpk: [LICENSE WARN] {s}: {s}\n", .{ dep_name, wmsg });
    }
    if (rep.blocked) {
        std.debug.print("qpk: [LICENSE BLOCKED] '{s}' ({s}): detected '{s}' — {s}\n", .{
            dep_name,
            rep.block_path orelse target_path,
            rep.block_spdx orelse "UNKNOWN",
            rep.block_reason orelse "disallowed by license policy",
        });
        return FetchError.LicenseCheckFailed;
    }
    if (rep.primary_license) |pl| {
        return try allocator.dupe(u8, pl);
    }
    return null;
}

/// Validates `<staging_root>/<subdir>`, runs the paranoid security scanner over it, copies ONLY
/// `<staging_root>/<subdir>` into `install_rel`, preserves monorepo root `LICENSE`/`NOTICE` attribution
/// files when absent in the subdir, and computes the deterministic SHA-256 content hash.
pub fn extractSubdirClean(
    allocator: Allocator,
    io: std.Io,
    staging_root: []const u8,
    subdir: []const u8,
    install_rel: []const u8,
    dep_name: []const u8,
) FetchError![64]u8 {
    const src_sub = try validateSubdirContained(allocator, staging_root, subdir);
    defer allocator.free(src_sub);

    try runParanoidScan(allocator, src_sub, dep_name);

    const cwd = std.Io.Dir.cwd();
    if (std.mem.lastIndexOfScalar(u8, install_rel, '/')) |slash| {
        cwd.createDirPath(io, install_rel[0..slash]) catch return FetchError.IoFailed;
    }
    cwd.deleteTree(io, install_rel) catch {};
    try runCmd(io, &.{ "cp", "-R", "-P", "--", src_sub, install_rel }, .inherit);

    // Never leave any nested `.git` directory inside an extracted subdir install.
    const nested_git = try std.fmt.allocPrint(allocator, "{s}/.git", .{install_rel});
    defer allocator.free(nested_git);
    cwd.deleteTree(io, nested_git) catch {};

    // Always preserve monorepo root `LICENSE` & `NOTICE` attribution files when not shipped in subdir.
    license.preserveMonorepoAttribution(allocator, io, staging_root, install_rel) catch return FetchError.IoFailed;

    return try sha256Path(allocator, install_rel);
}

const ArchiveKind = enum {
    tar_gz,
    tar_xz,
    tar_bz2,
    tar,
    zip,
};

fn detectArchiveKind(raw_path: []const u8) ?ArchiveKind {
    var p = raw_path;
    if (std.mem.indexOfAny(u8, p, "?#")) |q| {
        p = p[0..q];
    }
    if (std.ascii.endsWithIgnoreCase(p, ".tar.gz") or std.ascii.endsWithIgnoreCase(p, ".tgz")) return .tar_gz;
    if (std.ascii.endsWithIgnoreCase(p, ".tar.xz") or std.ascii.endsWithIgnoreCase(p, ".txz")) return .tar_xz;
    if (std.ascii.endsWithIgnoreCase(p, ".tar.bz2") or std.ascii.endsWithIgnoreCase(p, ".tbz2")) return .tar_bz2;
    if (std.ascii.endsWithIgnoreCase(p, ".tar")) return .tar;
    if (std.ascii.endsWithIgnoreCase(p, ".zip")) return .zip;
    return null;
}

/// Extracts an archive/tarball into a temporary staging directory, strictly validates `<staging>/<subdir>`
/// (no traversal or symlink escape), runs the paranoid security scanner, computes the deterministic
/// content SHA-256, and installs ONLY `<staging>/<subdir>` into `install_rel`.
pub fn extractArchiveSubdir(
    allocator: Allocator,
    io: std.Io,
    archive_path: []const u8,
    subdir: []const u8,
    install_rel: []const u8,
    dep_name: []const u8,
) FetchError![64]u8 {
    return extractArchiveSubdirInStaging(
        allocator,
        io,
        archive_path,
        subdir,
        install_rel,
        dep_name,
        manifest.STORE_DIR ++ "/.staging",
    );
}

pub fn extractArchiveSubdirInStaging(
    allocator: Allocator,
    io: std.Io,
    archive_path: []const u8,
    subdir: []const u8,
    install_rel: []const u8,
    dep_name: []const u8,
    staging_parent: []const u8,
) FetchError![64]u8 {
    return extractArchiveSubdirInStagingWithLimits(allocator, io, archive_path, subdir, install_rel, dep_name, staging_parent, .{});
}

pub fn extractArchiveSubdirInStagingWithLimits(
    allocator: Allocator,
    io: std.Io,
    archive_path: []const u8,
    subdir: []const u8,
    install_rel: []const u8,
    dep_name: []const u8,
    staging_parent: []const u8,
    limits: ArchiveLimits,
) FetchError![64]u8 {
    if (!manifest.isSafeSubdir(subdir)) return FetchError.InvalidSubdir;
    const kind = detectArchiveKind(archive_path) orelse return FetchError.UnsupportedArchive;

    const cwd = std.Io.Dir.cwd();

    // Validate the entire archive before any staging or extraction. A link in
    // another package may exist, but no member may write through it.
    try validateArchiveWithLimits(allocator, io, archive_path, kind == .zip, limits);
    defer pruneEmptyDir(allocator, staging_parent);
    const stage_dir = try makeUniqueStagingDirIn(allocator, io, staging_parent, "arc", dep_name);
    defer allocator.free(stage_dir);
    defer cwd.deleteTree(io, stage_dir) catch {};

    switch (kind) {
        .tar_gz => try runCmd(io, &.{ "tar", "-xzf", archive_path, "-C", stage_dir }, .inherit),
        .tar_xz => try runCmd(io, &.{ "tar", "-xJf", archive_path, "-C", stage_dir }, .inherit),
        .tar_bz2 => try runCmd(io, &.{ "tar", "-xjf", archive_path, "-C", stage_dir }, .inherit),
        .tar => try runCmd(io, &.{ "tar", "-xf", archive_path, "-C", stage_dir }, .inherit),
        .zip => try runCmd(io, &.{ "unzip", "-q", "-o", archive_path, "-d", stage_dir }, .inherit),
    }

    return try extractSubdirClean(allocator, io, stage_dir, subdir, install_rel, dep_name);
}

fn runCmd(io: std.Io, argv: []const []const u8, cwd: std.process.Child.Cwd) FetchError!void {
    return runWithEnvironment(io, argv, cwd, null);
}

fn runWithEnvironment(io: std.Io, argv: []const []const u8, cwd: std.process.Child.Cwd, env: ?*const std.process.Environ.Map) FetchError!void {
    var child = std.process.spawn(io, .{
        .argv = argv,
        .environ_map = env,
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

fn runCmdCapture(allocator: Allocator, io: std.Io, argv: []const []const u8) FetchError![]u8 {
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

fn optStrEql(a: ?[]const u8, b: ?[]const u8) bool {
    if (a == null and b == null) return true;
    if (a == null or b == null) return false;
    return std.mem.eql(u8, a.?, b.?);
}

fn canHonorPinnedLock(
    allocator: Allocator,
    dep: *const manifest.DepSpec,
    git_url: []const u8,
    lock: *const manifest.LockEntry,
) bool {
    if (lock.source != dep.source) return false;
    if (!optStrEql(lock.subdir, dep.subdir)) return false;
    const commit = lock.commit orelse return false;
    if (commit.len != 40 and commit.len != 64) return false;
    for (commit) |c| if (!std.ascii.isHex(c)) return false;
    const expected = std.fmt.allocPrint(allocator, "git+{s}{s}{s}@{s}", .{
        git_url, if (dep.subdir != null) "//" else "", dep.subdir orelse "", commit,
    }) catch return false;
    defer allocator.free(expected);
    if (!std.mem.eql(u8, lock.resolved, expected)) return false;
    const ver_range = dep.version orelse
        return std.mem.eql(u8, lock.git_ref orelse return false, dep.rev orelse "HEAD");
    if (lock.git_ref != null) return false;
    const locked_ver = lock.version orelse return false;
    return semver.satisfies(allocator, locked_ver, ver_range) catch false;
}

pub fn cloneAndCheckoutGit(
    allocator: Allocator,
    io: std.Io,
    git_url: []const u8,
    target_ref: []const u8,
    subdir_opt: ?[]const u8,
    install_rel: []const u8,
    dep_name: []const u8,
) FetchError!struct { commit_sha: []u8, pre_digest: ?[64]u8 } {
    return cloneAndCheckoutGitInStaging(
        allocator,
        io,
        git_url,
        target_ref,
        subdir_opt,
        install_rel,
        dep_name,
        manifest.STORE_DIR ++ "/.staging",
    );
}

fn cloneAndCheckoutGitInStaging(
    allocator: Allocator,
    io: std.Io,
    git_url: []const u8,
    target_ref: []const u8,
    subdir_opt: ?[]const u8,
    install_rel: []const u8,
    dep_name: []const u8,
    staging_parent: []const u8,
) FetchError!struct { commit_sha: []u8, pre_digest: ?[64]u8 } {
    const cwd = std.Io.Dir.cwd();
    if (subdir_opt) |subdir| {
        if (!manifest.isSafeSubdir(subdir)) return FetchError.InvalidSubdir;
        const stage_dir = try makeUniqueStagingDirIn(allocator, io, staging_parent, "git", dep_name);
        defer allocator.free(stage_dir);
        defer cwd.deleteTree(io, stage_dir) catch {};

        // Prefer blobless sparse-checkout (`--filter=blob:none --no-checkout` + cone mode)
        // for fast monorepo installs; fall back to standard shallow clone if unsupported.
        var sparse_ok = false;
        if (runCmd(io, &.{ "git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", "--", git_url, stage_dir }, .inherit)) {
            if (runCmd(io, &.{ "git", "-C", stage_dir, "sparse-checkout", "init", "--cone" }, .inherit)) {
                if (runCmd(io, &.{ "git", "-C", stage_dir, "sparse-checkout", "set", "--", subdir }, .inherit)) {
                    if (std.mem.eql(u8, target_ref, "HEAD")) {
                        if (runCmd(io, &.{ "git", "-C", stage_dir, "checkout" }, .inherit)) {
                            sparse_ok = true;
                        } else |_| {}
                    } else {
                        if (runCmd(io, &.{ "git", "-C", stage_dir, "fetch", "--depth", "1", "--filter=blob:none", "origin", "--", target_ref }, .inherit)) {
                            if (runCmd(io, &.{ "git", "-C", stage_dir, "checkout", "--detach", "FETCH_HEAD" }, .inherit)) {
                                sparse_ok = true;
                            } else |_| {}
                        } else |_| {
                            if (runCmd(io, &.{ "git", "-C", stage_dir, "fetch", "--unshallow", "origin" }, .inherit)) {
                                if (runCmd(io, &.{ "git", "-C", stage_dir, "checkout", "--detach", target_ref }, .inherit)) {
                                    sparse_ok = true;
                                } else |_| {}
                            } else |_| {}
                        }
                    }
                } else |_| {}
            } else |_| {}
        } else |_| {}

        if (!sparse_ok) {
            cwd.deleteTree(io, stage_dir) catch {};
            try runCmd(io, &.{ "git", "clone", "--depth", "1", "--", git_url, stage_dir }, .inherit);
            if (!std.mem.eql(u8, target_ref, "HEAD")) {
                if (runCmd(io, &.{ "git", "-C", stage_dir, "fetch", "--depth", "1", "origin", "--", target_ref }, .inherit)) {
                    try runCmd(io, &.{ "git", "-C", stage_dir, "checkout", "--detach", "FETCH_HEAD" }, .inherit);
                } else |_| {
                    try runCmd(io, &.{ "git", "-C", stage_dir, "fetch", "--unshallow", "origin" }, .inherit);
                    try runCmd(io, &.{ "git", "-C", stage_dir, "checkout", "--detach", target_ref }, .inherit);
                }
            }
        }

        const rev_out = try runCmdCapture(allocator, io, &.{ "git", "-C", stage_dir, "rev-parse", "HEAD" });
        defer allocator.free(rev_out);
        const sha_trim = std.mem.trim(u8, rev_out, " \t\r\n");
        const commit_dup = try allocator.dupe(u8, sha_trim);
        errdefer allocator.free(commit_dup);

        const digest = try extractSubdirClean(allocator, io, stage_dir, subdir, install_rel, dep_name);
        return .{ .commit_sha = commit_dup, .pre_digest = digest };
    }

    // Full repository checkout (no `subdir`).
    cwd.deleteTree(io, install_rel) catch {};
    try runCmd(io, &.{ "git", "clone", "--depth", "1", "--", git_url, install_rel }, .inherit);
    if (!std.mem.eql(u8, target_ref, "HEAD")) {
        if (runCmd(io, &.{ "git", "-C", install_rel, "fetch", "--depth", "1", "origin", "--", target_ref }, .inherit)) {
            try runCmd(io, &.{ "git", "-C", install_rel, "checkout", "--detach", "FETCH_HEAD" }, .inherit);
        } else |_| {
            try runCmd(io, &.{ "git", "-C", install_rel, "fetch", "--unshallow", "origin" }, .inherit);
            try runCmd(io, &.{ "git", "-C", install_rel, "checkout", "--detach", target_ref }, .inherit);
        }
    }
    const rev_out = try runCmdCapture(allocator, io, &.{ "git", "-C", install_rel, "rev-parse", "HEAD" });
    defer allocator.free(rev_out);
    const sha_trim = std.mem.trim(u8, rev_out, " \t\r\n");
    const commit_dup = try allocator.dupe(u8, sha_trim);
    errdefer allocator.free(commit_dup);

    try runParanoidScan(allocator, install_rel, dep_name);
    return .{ .commit_sha = commit_dup, .pre_digest = null };
}

// Local and Git manifests select literal source paths. Keep the selected paths
// relative to the root so includes still work. No command from upstream runs.
fn copySelection(a: Allocator, io: std.Io, src: []const u8, dst: []const u8, paths: []const []u8) FetchError!void {
    const cwd = std.Io.Dir.cwd();
    cwd.deleteTree(io, dst) catch return FetchError.IoFailed;
    cwd.createDirPath(io, dst) catch return FetchError.IoFailed;
    for (paths) |rel| {
        patcher.validateTargetContained(a, src, rel) catch return FetchError.PathEscape;
        const from = try childPath(a, src, rel);
        defer a.free(from);
        const kind = lstatFileTypeZ(from.ptr) orelse return FetchError.SubdirNotFound;
        if (kind != std.c.S.IFDIR and kind != std.c.S.IFREG) return FetchError.PathEscape;
        const to = try childPath(a, dst, rel);
        defer a.free(to);
        const parent = to[0..std.mem.lastIndexOfScalar(u8, to, '/').?];
        cwd.createDirPath(io, parent) catch return FetchError.IoFailed;
        try runCmd(io, &.{ "cp", "-R", "-P", "--", from, to }, .inherit);
    }
    license.preserveMonorepoAttribution(a, io, src, dst) catch return FetchError.IoFailed;
}

fn checkoutSelection(a: Allocator, io: std.Io, url: []const u8, ref: []const u8, dep: *const manifest.DepSpec, staging: []const u8, dst: []const u8) FetchError![]u8 {
    const dir = try makeUniqueStagingDirIn(a, io, staging, "selected", dep.name);
    defer a.free(dir);
    defer std.Io.Dir.cwd().deleteTree(io, dir) catch {};
    try runCmd(io, &.{ "git", "init", "-q", dir }, .inherit);
    try runCmd(io, &.{ "git", "-C", dir, "fetch", "--depth=1", "--", url, ref }, .inherit);
    const rev = try runCmdCapture(a, io, &.{ "git", "-C", dir, "rev-parse", "FETCH_HEAD^{commit}" });
    defer a.free(rev);
    const names = try runCmdCapture(a, io, &.{ "git", "-C", dir, "ls-tree", "-z", "--name-only", "FETCH_HEAD" });
    defer a.free(names);
    var args: std.ArrayList([]const u8) = .empty;
    defer args.deinit(a);
    try args.appendSlice(a, &.{ "git", "-C", dir, "--literal-pathspecs", "checkout", "FETCH_HEAD", "--" });
    for (dep.files.items) |rel| try args.append(a, rel);
    var it = std.mem.tokenizeScalar(u8, names, 0);
    while (it.next()) |name| {
        if (license.isLicenseFileName(name) or license.isNoticeFileName(name)) try args.append(a, name);
    }
    try runCmd(io, args.items, .inherit);
    try copySelection(a, io, dir, dst, dep.files.items);
    return a.dupe(u8, std.mem.trim(u8, rev, " \t\r\n"));
}

/// Installs one dependency into `.quickpack/<kind>/<name>` and returns its `LockEntry`.
pub fn installDep(
    allocator: Allocator,
    io: std.Io,
    dep: *const manifest.DepSpec,
    active_endpoint: []const u8,
) FetchError!manifest.LockEntry {
    return installDepWithOptions(allocator, io, dep, active_endpoint, .{});
}

/// Installs one dependency into `<store_root>/<kind>/<name>` with optional lockfile pinning / update controls.
/// Enforces path/argument safety, containment + paranoid security scan, and verifies `dep.sha256`
/// BEFORE executing any build command or wiring plugins.
pub fn installDepWithOptions(
    allocator: Allocator,
    io: std.Io,
    dep: *const manifest.DepSpec,
    active_endpoint: []const u8,
    options: InstallOptions,
) FetchError!manifest.LockEntry {
    if (!manifest.isSafeName(dep.name)) return FetchError.MissingSourceField;
    if (dep.subdir) |sd| {
        if (!manifest.isSafeSubdir(sd)) return FetchError.InvalidSubdir;
    }

    if (dep.files.items.len != 0 and (dep.source == .path or dep.source == .git or dep.source == .github)) {
        if (dep.subdir != null) return FetchError.InvalidSubdir;
        for (dep.files.items, 0..) |rel, i| {
            if (!manifest.isSafeSubdir(rel)) return FetchError.PathEscape;
            for (dep.files.items[0..i]) |prev| {
                if (std.mem.eql(u8, prev, rel) or isStrictlyInside(prev, rel) or isStrictlyInside(rel, prev))
                    return FetchError.InvalidSubdir;
            }
        }
    }
    const cwd = std.Io.Dir.cwd();
    const store_root = std.mem.trimEnd(u8, options.store_root, "/");
    if (store_root.len == 0) return FetchError.IoFailed;

    const install_rel = try std.fmt.allocPrint(allocator, "{s}/{s}/{s}", .{
        store_root,
        dep.kind.storeSubdir(),
        options.store_name orelse dep.name,
    });
    errdefer allocator.free(install_rel);

    const parent_dir = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ store_root, dep.kind.storeSubdir() });
    defer allocator.free(parent_dir);
    const backends_dir = try std.fmt.allocPrint(allocator, "{s}/backends", .{store_root});
    defer allocator.free(backends_dir);
    const plugins_dir = try std.fmt.allocPrint(allocator, "{s}/plugins", .{store_root});
    defer allocator.free(plugins_dir);
    const bin_dir = try std.fmt.allocPrint(allocator, "{s}/bin", .{store_root});
    defer allocator.free(bin_dir);
    const staging_parent = try std.fmt.allocPrint(allocator, "{s}/.staging", .{store_root});
    defer allocator.free(staging_parent);
    defer pruneEmptyDir(allocator, staging_parent);

    cwd.createDirPath(io, parent_dir) catch return FetchError.IoFailed;
    cwd.createDirPath(io, backends_dir) catch return FetchError.IoFailed;
    cwd.createDirPath(io, plugins_dir) catch return FetchError.IoFailed;
    cwd.createDirPath(io, bin_dir) catch return FetchError.IoFailed;

    var resolved: ?[]u8 = null;
    errdefer if (resolved) |r| allocator.free(r);
    var resolved_version: ?[]u8 = null;
    errdefer if (resolved_version) |v| allocator.free(v);
    var resolved_commit: ?[]u8 = null;
    errdefer if (resolved_commit) |c| allocator.free(c);

    var url_dest_file: ?[]u8 = null;
    defer if (url_dest_file) |df| allocator.free(df);
    var computed_pre_digest: ?[64]u8 = null;

    // Clean up partially downloaded or hash-mismatched installs on any error.
    errdefer cwd.deleteTree(io, install_rel) catch {};

    switch (dep.source) {
        .path => {
            const src_p = dep.path orelse return FetchError.MissingSourceField;
            if (src_p.len == 0 or src_p[0] == '-') return FetchError.MissingSourceField;
            if (dep.files.items.len > 0) {
                try copySelection(allocator, io, src_p, install_rel, dep.files.items);
                resolved = try std.fmt.allocPrint(allocator, "path:{s}", .{src_p});
            } else if (dep.subdir) |subdir| {
                computed_pre_digest = try extractSubdirClean(allocator, io, src_p, subdir, install_rel, dep.name);
                resolved = try std.fmt.allocPrint(allocator, "path:{s}//{s}", .{ src_p, subdir });
            } else {
                const src_z = try allocator.dupeSentinel(u8, src_p, 0);
                defer allocator.free(src_z);
                const kind = lstatFileTypeZ(src_z.ptr) orelse {
                    std.debug.print("qpk: local dependency '{s}' not found or inaccessible at '{s}'\n", .{dep.name, src_p});
                    return FetchError.MissingSourceField;
                };
                const source_real = try realpathAlloc(allocator, src_p);
                defer allocator.free(source_real);
                const parent_real = try realpathAlloc(allocator, parent_dir);
                defer allocator.free(parent_real);
                if (std.mem.eql(u8, source_real, parent_real) or isStrictlyInside(parent_real, source_real)) return FetchError.PathEscape;
                cwd.deleteTree(io, install_rel) catch return FetchError.IoFailed;
                if (kind == std.c.S.IFREG) {
                    cwd.createDirPath(io, install_rel) catch return FetchError.IoFailed;
                    const dest = try childPath(allocator, install_rel, std.fs.path.basename(src_p));
                    defer allocator.free(dest);
                    try runCmd(io, &.{ "cp", "-P", "--", src_p, dest }, .inherit);
                    url_dest_file = try allocator.dupe(u8, dest);
                } else if (kind == std.c.S.IFDIR) {
                    try runCmd(io, &.{ "cp", "-R", "-P", "--", src_p, install_rel }, .inherit);
                } else return FetchError.PathEscape;
                try runParanoidScan(allocator, install_rel, dep.name);
                resolved = try std.fmt.allocPrint(allocator, "path:{s}", .{src_p});
            }
        },
        .url => {
            const expected = dep.sha256 orelse "";
            if (!manifest.validDigest(expected)) {
                std.debug.print("qpk: direct download '{s}' requires a 64-digit publisher SHA-256 via --sha256 or #sha256=\n", .{dep.name});
                return FetchError.HashMismatch;
            }
            const url = dep.url orelse return FetchError.MissingSourceField;
            if (!(std.mem.startsWith(u8, url, "https://") or std.mem.startsWith(u8, url, "http://")) or !manifest.isSafeGitUrl(url)) {
                return FetchError.MissingSourceField;
            }
            const url_no_q = if (std.mem.indexOfAny(u8, url, "?#")) |q| url[0..q] else url;
            const raw_base = if (std.mem.lastIndexOfScalar(u8, url_no_q, '/')) |i| url_no_q[i + 1 ..] else "asset.bin";
            const base_name = if (manifest.isSafeName(raw_base)) raw_base else "asset.bin";

            if (dep.subdir) |subdir| {
                if (detectArchiveKind(base_name) == null) return FetchError.UnsupportedArchive;
                const dl_stage = try makeUniqueStagingDirIn(allocator, io, staging_parent, "url", dep.name);
                defer allocator.free(dl_stage);
                defer cwd.deleteTree(io, dl_stage) catch {};

                const archive_file = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dl_stage, base_name });
                defer allocator.free(archive_file);
                try downloadVerified(allocator, io, url, archive_file, expected);
                computed_pre_digest = try extractArchiveSubdirInStagingWithLimits(allocator, io, archive_file, subdir, install_rel, dep.name, staging_parent, archiveLimitsFor(dep));
                resolved = try std.fmt.allocPrint(allocator, "{s}//{s}", .{ url, subdir });
            } else {
                cwd.deleteTree(io, install_rel) catch {};
                cwd.createDirPath(io, install_rel) catch return FetchError.IoFailed;
                const dest_file = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ install_rel, base_name });
                url_dest_file = dest_file;
                try downloadVerified(allocator, io, url, dest_file, expected);
                resolved = try allocator.dupe(u8, url);
            }
        },
        .github, .git => {
            const git_url = if (dep.source == .github) blk_g: {
                const repo = dep.repo orelse return FetchError.MissingSourceField;
                if (!manifest.isSafeRelPath(repo)) return FetchError.MissingSourceField;
                break :blk_g try std.fmt.allocPrint(allocator, "https://github.com/{s}.git", .{repo});
            } else try allocator.dupe(u8, dep.url orelse return FetchError.MissingSourceField);
            defer allocator.free(git_url);
            if (!manifest.isSafeGitUrl(git_url)) return FetchError.MissingSourceField;

            var target_ref_owned: ?[]u8 = null;
            defer if (target_ref_owned) |tr| allocator.free(tr);
            var target_ref: []const u8 = dep.rev orelse "HEAD";

            if (dep.version) |ver_range| {
                // Honor pinned lockfile on `qpk install` when still satisfying the manifest range
                // (and no extra diamond intersection constraints are requested), unless `allow_update` (`qpk update`).
                if (!options.allow_update and options.extra_version_ranges.len == 0 and options.pinned_lock != null and
                    canHonorPinnedLock(allocator, dep, git_url, options.pinned_lock.?))
                {
                    const pin = options.pinned_lock.?;
                    target_ref = pin.commit.?;
                    resolved_version = try allocator.dupe(u8, pin.version.?);
                    std.debug.print("qpk: using locked {s}@{s} ({s})\n", .{
                        dep.name,
                        pin.version.?,
                        pin.commit.?[0..@min(pin.commit.?.len, 12)],
                    });
                } else {
                    var scope_buf: [2][]const u8 = undefined;
                    var scope_len: usize = 0;
                    scope_buf[scope_len] = dep.name;
                    scope_len += 1;
                    if (dep.subdir) |sd| {
                        const sub_base = if (std.mem.lastIndexOfScalar(u8, sd, '/')) |idx| sd[idx + 1 ..] else sd;
                        if (sub_base.len > 0 and !std.mem.eql(u8, sub_base, dep.name)) {
                            scope_buf[scope_len] = sub_base;
                            scope_len += 1;
                        }
                    }

                    var all_ranges: std.ArrayListUnmanaged([]const u8) = .empty;
                    defer all_ranges.deinit(allocator);
                    try all_ranges.append(allocator, ver_range);
                    for (options.extra_version_ranges) |er| {
                        try all_ranges.append(allocator, er);
                    }

                    const ls_out = try runCmdCapture(allocator, io, &.{ "git", "ls-remote", "--tags", "--", git_url });
                    defer allocator.free(ls_out);

                    var match_opt = semver.selectSharedTag(
                        allocator,
                        ls_out,
                        all_ranges.items,
                        scope_buf[0..scope_len],
                        options.peer_ranges,
                    ) catch |err| switch (err) {
                        error.OutOfMemory => return FetchError.OutOfMemory,
                        else => return FetchError.InvalidVersion,
                    };
                    if (match_opt) |*m_tag| {
                        defer m_tag.deinit(allocator);
                        target_ref_owned = try allocator.dupe(u8, m_tag.tag);
                        target_ref = target_ref_owned.?;
                        resolved_version = try allocator.dupe(u8, m_tag.version);
                        std.debug.print("qpk: resolved {s} ({s}) -> tag '{s}' (v{s})\n", .{
                            dep.name,
                            ver_range,
                            m_tag.tag,
                            m_tag.version,
                        });
                    } else {
                        std.debug.print("qpk: no git tag in '{s}' satisfies SemVer range '{s}' for '{s}'\n", .{
                            git_url,
                            ver_range,
                            dep.name,
                        });
                        return FetchError.VersionResolutionFailed;
                    }
                }
            }

            if (dep.version == null and !options.allow_update) {
                if (options.pinned_lock) |pin| {
                    if (canHonorPinnedLock(allocator, dep, git_url, pin)) target_ref = pin.commit.?;
                }
            }
            if (target_ref.len == 0 or target_ref[0] == '-') return FetchError.MissingSourceField;

            if (dep.files.items.len > 0) {
                resolved_commit = try checkoutSelection(allocator, io, git_url, target_ref, dep, staging_parent, install_rel);
            } else {
                const git_res = try cloneAndCheckoutGitInStaging(
                    allocator,
                    io,
                    git_url,
                    target_ref,
                    dep.subdir,
                    install_rel,
                    dep.name,
                    staging_parent,
                );
                resolved_commit = git_res.commit_sha;
                computed_pre_digest = git_res.pre_digest;
            }

            if (dep.subdir) |sd| {
                resolved = try std.fmt.allocPrint(allocator, "git+{s}//{s}@{s}", .{ git_url, sd, resolved_commit.? });
            } else {
                resolved = try std.fmt.allocPrint(allocator, "git+{s}@{s}", .{ git_url, resolved_commit.? });
            }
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

            const subdir_prefix = if (dep.subdir) |sd|
                try std.fmt.allocPrint(allocator, "{s}/", .{sd})
            else
                null;
            defer if (subdir_prefix) |sp| allocator.free(sp);

            var matched_files: usize = 0;
            for (parsed.value.array.items) |item| {
                if (item != .object) continue;
                const typ = item.object.get("type") orelse continue;
                if (typ != .string or !std.mem.eql(u8, typ.string, "file")) continue;
                const p_val = item.object.get("path") orelse continue;
                if (p_val != .string) continue;
                const fpath = p_val.string;
                if (!manifest.isSafeRelPath(fpath)) return FetchError.IoFailed;

                const rel_dest = if (subdir_prefix) |sp| blk_sub: {
                    if (!std.mem.startsWith(u8, fpath, sp)) continue;
                    const trimmed = fpath[sp.len..];
                    if (!manifest.isSafeRelPath(trimmed)) return FetchError.PathEscape;
                    break :blk_sub trimmed;
                } else fpath;

                if (!matchesAnyPattern(dep.files.items, rel_dest)) continue;
                matched_files += 1;

                const dl_url = try std.fmt.allocPrint(allocator, "https://huggingface.co/{s}/resolve/{s}/{s}", .{ repo, rev, fpath });
                defer allocator.free(dl_url);
                const out_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ install_rel, rel_dest });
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
            if (dep.subdir != null and matched_files == 0) {
                return FetchError.SubdirNotFound;
            }
            if (dep.subdir) |sd| {
                try runParanoidScan(allocator, install_rel, dep.name);
                resolved = try std.fmt.allocPrint(allocator, "hf://{s}//{s}@{s}", .{ repo, sd, rev });
            } else {
                resolved = try std.fmt.allocPrint(allocator, "hf://{s}@{s}", .{ repo, rev });
            }
        },
    }

    const real_install = try realpathAlloc(allocator, install_rel);
    defer allocator.free(real_install);
    try checkNoEscapingSymlinksRec(allocator, install_rel, real_install, 0);
    try runParanoidScan(allocator, install_rel, dep.name);

    // Verify SHA-256 BEFORE executing any `build_cmd` or wiring `.dylib`/`.so` plugins!
    // URL downloads have already been checked against their raw bytes.
    const pre_digest = computed_pre_digest orelse try sha256Path(allocator, install_rel);
    if (dep.sha256) |expected| {
        var matched = dep.source == .url or std.ascii.eqlIgnoreCase(expected, &pre_digest);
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

    // Apply deterministic dependency patches (`.patch` unified diffs or `replace:` file overlays)
    // BEFORE license check, adapter synthesis, and build. Each patch file is paranoid-scanned BEFORE
    // applying, and the patched directory is re-scanned + license-checked AFTER applying!
    var applied_patches: std.ArrayListUnmanaged(manifest.LockedPatch) = .empty;
    errdefer {
        for (applied_patches.items) |*lp| lp.deinit(allocator);
        applied_patches.deinit(allocator);
    }
    if (dep.patches.items.len > 0) {
        for (dep.patches.items) |*pref| {
            const p_sha = patcher.applyPatchRef(allocator, io, install_rel, pref, dep.name) catch |err| switch (err) {
                patcher.PatchError.OutOfMemory => return FetchError.OutOfMemory,
                patcher.PatchError.PatchTargetEscape => return FetchError.PathEscape,
                patcher.PatchError.PatchSecurityScanFailed => return FetchError.SecurityScanFailed,
                else => return FetchError.PatchFailed,
            };
            const p_path_dup = try allocator.dupe(u8, pref.path);
            errdefer allocator.free(p_path_dup);
            const p_sha_dup = try allocator.dupe(u8, &p_sha);
            errdefer allocator.free(p_sha_dup);
            try applied_patches.append(allocator, .{ .path = p_path_dup, .sha256 = p_sha_dup });
        }
        // Re-run paranoid scan on the patched dependency directory!
        try runParanoidScan(allocator, install_rel, dep.name);
    }

    // Mandatory License Compliance & Attribution check — runs UNCONDITIONALLY on EVERY package
    // (native Quicksilver, adapted third-party, monorepo subdirs, direct, transitive, and post-patch) BEFORE any build!
    const resolved_license = try runLicenseCheck(
        allocator,
        io,
        install_rel,
        dep.name,
        dep.kind,
        options.license_policy,
    );
    errdefer if (resolved_license) |rl| allocator.free(rl);

    // Package Adapter Layer (Tier 1 native -> Tier 2 explicit overlay/recipe -> Tier 3 auto-detection).
    // Runs AFTER paranoid security scan, license compliance check, and pre-build SHA-256 verification!
    var loaded_recipe_overlay: ?adapter.AdapterOverlay = null;
    defer if (loaded_recipe_overlay) |*ov| ov.deinit(allocator);
    const overlay_ptr: ?*const adapter.AdapterOverlay = if (dep.adapter_overlay) |*ov|
        ov
    else if (dep.adapter_recipe) |recipe_path| blk_rec: {
        loaded_recipe_overlay = adapter.AdapterOverlay.loadRecipeFile(allocator, io, recipe_path) catch |err| switch (err) {
            error.OutOfMemory => return FetchError.OutOfMemory,
            else => return FetchError.InvalidAdapter,
        };
        break :blk_rec &loaded_recipe_overlay.?;
    } else null;

    var adapted = adapter.detectAndSynthesize(
        allocator,
        io,
        install_rel,
        dep.name,
        dep.kind,
        overlay_ptr,
    ) catch |err| switch (err) {
        error.OutOfMemory => return FetchError.OutOfMemory,
        else => return FetchError.InvalidAdapter,
    };
    defer adapted.deinit(allocator);

    // If the overlay specifies a local ABI shim file, validate, paranoid-scan, and copy it into the package dir.
    var wrote_adapter_files = false;
    if (adapted.shim) |shim_src| {
        if (!manifest.isSafeRelPath(shim_src)) return FetchError.InvalidAdapter;
        const shim_z = try allocator.dupeSentinel(u8, shim_src, 0);
        defer allocator.free(shim_z);
        const ftype = lstatFileTypeZ(shim_z.ptr) orelse return FetchError.InvalidAdapter;
        if (ftype != std.c.S.IFREG) return FetchError.PathEscape;
        try runParanoidScan(allocator, shim_src, dep.name);

        const shim_base = if (std.mem.lastIndexOfScalar(u8, shim_src, '/')) |i| shim_src[i + 1 ..] else shim_src;
        if (!manifest.isSafeName(shim_base)) return FetchError.InvalidAdapter;
        const shim_dir = try std.fmt.allocPrint(allocator, "{s}/.quickpack-shim", .{install_rel});
        defer allocator.free(shim_dir);
        cwd.createDirPath(io, shim_dir) catch return FetchError.IoFailed;
        const shim_dst = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ shim_dir, shim_base });
        defer allocator.free(shim_dst);
        try runCmd(io, &.{ "cp", "-f", "--", shim_src, shim_dst }, .inherit);
        wrote_adapter_files = true;
    }

    var resolved_adapter: ?[]u8 = null;
    errdefer if (resolved_adapter) |a_str| allocator.free(a_str);
    if (adapted.kind != .native_quickpack) {
        adapter.writeAdaptedManifest(allocator, io, install_rel, &adapted) catch return FetchError.IoFailed;
        wrote_adapter_files = true;
        resolved_adapter = try allocator.dupe(u8, adapted.kind.asString());
    }

    // Load effective package manifest (synthesized adapter manifest when adapted, else native `quickpack.yaml`).
    var native_pkg_manifest: ?manifest.Manifest = if (adapted.manifest == null)
        (manifest.loadDepManifest(allocator, io, install_rel) catch null)
    else
        null;
    defer if (native_pkg_manifest) |*pm| pm.deinit();
    const effective_pkg_manifest: ?*const manifest.Manifest = if (adapted.manifest) |*am|
        am
    else if (native_pkg_manifest) |*nm|
        nm
    else
        null;

    // Populate resolved SemVer from the installed/adapted package manifest when not resolved via git tag,
    // and enforce any declared `dep.version` range on non-git sources (`path`, `url`, `hf`).
    if (resolved_version == null) {
        if (effective_pkg_manifest) |pm| {
            if (semver.Version.parse(pm.version)) |parsed_v| {
                resolved_version = try parsed_v.formatAlloc(allocator);
            } else |_| {}
        }
    }
    if (dep.version) |ver_range| {
        if (dep.source != .github and dep.source != .git) {
            const got_ver = resolved_version orelse {
                std.debug.print("qpk: dependency '{s}' requires version '{s}', but installed package declares no valid SemVer version\n", .{ dep.name, ver_range });
                return FetchError.VersionResolutionFailed;
            };
            const ok = semver.satisfies(allocator, got_ver, ver_range) catch return FetchError.InvalidVersion;
            if (!ok) {
                std.debug.print("qpk: dependency '{s}' version '{s}' does not satisfy required range '{s}'\n", .{ dep.name, got_ver, ver_range });
                return FetchError.VersionResolutionFailed;
            }
        }
    }

    if (wrote_adapter_files) try runParanoidScan(allocator, install_rel, dep.name);
    const effective_build = selectBuildCommand(dep, effective_pkg_manifest, active_endpoint);
    const prepared = if (wrote_adapter_files or applied_patches.items.len > 0) try sha256Path(allocator, install_rel) else pre_digest;
    const ran_build = effective_build != null and options.run_builds;
    if (effective_build) |bcmd| {
        const slot_name = options.store_name orelse dep.name;
        if (options.request != null or (options.enforce_approval and options.run_builds)) {
            const project = try realpathAlloc(allocator, ".");
            defer allocator.free(project);
            const id = try installIdentity(allocator, dep, options.sort_lists);
            const token = approval.digest(project, slot_name, bcmd, &pre_digest, &prepared, &id, active_endpoint, options.device, &options.recipe_digest, overlay_ptr, options.recipe_env, applied_patches.items);
            if (options.request) |request| {
                if (std.mem.eql(u8, request.name, slot_name)) {
                    request.digest = token;
                    std.debug.print("qpk: {s} build {s} ({s})\n", .{ slot_name, bcmd, &token });
                }
            } else {
                approval.check(allocator, io, token, false) catch {
                    std.debug.print("qpk: unapproved build for {s}. Review inputs and run qpk approve {s} with the same target and recipes.\n", .{ slot_name, slot_name });
                    return FetchError.BuildApprovalRequired;
                };
            }
        }
        if (options.run_builds) {
            const scratch = try makeUniqueStagingDirIn(allocator, io, staging_parent, "build", dep.name);
            defer allocator.free(scratch);
            defer cwd.deleteTree(io, scratch) catch {};
            const home = try realpathAlloc(allocator, scratch);
            defer allocator.free(home);
            var env = std.process.Environ.Map.init(allocator);
            defer env.deinit();
            try env.put("PATH", approval.buildPath());
            if (overlay_ptr) |ov| {
                var it = ov.env.iterator();
                while (it.next()) |kv| try env.put(kv.key_ptr.*, kv.value_ptr.*);
            }
            if (options.recipe_env) |recipe| {
                var it = recipe.iterator();
                while (it.next()) |kv| try env.put(kv.key_ptr.*, kv.value_ptr.*);
            }
            try env.put("HOME", home);
            try env.put("TMPDIR", home);
            try runWithEnvironment(io, &.{ "/bin/sh", "-c", bcmd }, .{ .path = install_rel }, &env);
        }
    }

    if (ran_build or wrote_adapter_files) {
        try checkNoEscapingSymlinksRec(allocator, install_rel, real_install, 0);
        var built_library: ?[]u8 = null;
        defer if (built_library) |path| allocator.free(path);
        if (ran_build and options.enforce_approval and dep.kind == .backend) {
            const entry = dep.resolveEntrypoint(active_endpoint) orelse
                if (effective_pkg_manifest) |pm| pm.resolveEntrypoint(active_endpoint) else null;
            if (entry) |ep| {
                const suffix = if (builtin.os.tag == .macos) ".dylib" else ".so";
                if (manifest.isSafeRelPath(ep.library) and std.mem.endsWith(u8, ep.library, suffix)) {
                    built_library = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ install_rel, ep.library });
                }
            }
        }
        try scanPackage(allocator, install_rel, dep.name, built_library);
    }
    // Standalone API callers have no transaction to publish the runtime copies.
    if (!options.defer_wiring) {
        if (dep.kind == .kernel) try wireSharedLibsIn(allocator, io, store_root, install_rel, "plugins");
        if (dep.kind == .backend) try wireSharedLibsIn(allocator, io, store_root, install_rel, "backends");
    }

    // Recompute final tree digest for `quickpack.lock` (matching `qpk verify`, including post-patch files!).
    const final_digest = if (ran_build) try sha256Path(allocator, install_rel) else prepared;
    const source_sha = try allocator.dupe(u8, &pre_digest);
    errdefer allocator.free(source_sha);
    const prepared_sha = try allocator.dupe(u8, &prepared);
    errdefer allocator.free(prepared_sha);
    const name_dup = try allocator.dupe(u8, options.store_name orelse dep.name);
    errdefer allocator.free(name_dup);
    const subdir_dup = if (dep.subdir) |sd| try allocator.dupe(u8, sd) else null;
    errdefer if (subdir_dup) |sd| allocator.free(sd);
    const recipe_dup = if (dep.applied_recipe) |rn| try allocator.dupe(u8, rn) else null;
    errdefer if (recipe_dup) |rn| allocator.free(rn);
    const sha_dup = try allocator.dupe(u8, &final_digest);

    return .{
        .name = name_dup,
        .kind = dep.kind,
        .source = dep.source,
        .resolved = resolved.?,
        .subdir = subdir_dup,
        .version = resolved_version,
        .commit = resolved_commit,
        .git_ref = if (resolved_commit != null and dep.version == null) try allocator.dupe(u8, dep.rev orelse "HEAD") else null,
        .adapter = resolved_adapter,
        .license = resolved_license,
        .recipe = recipe_dup,
        .patches = applied_patches,
        .limits = dep.archive_limits,
        .install_path = install_rel,
        .sha256 = sha_dup,
        .source_sha256 = source_sha,
        .prepared_sha256 = prepared_sha,
    };
}

// ── Iterative Transitive Dependency Graph Resolver ───────────────────────────

// Lock entries and store slots use a single name. Only ranges and endpoint
// filters may differ once both edges have matched the active target.
// Bind each root independently so a filtered install cannot certify a stale sibling.
fn requestDigest(a: Allocator, dep: *const manifest.DepSpec, endpoint: []const u8, options: InstallOptions) FetchError![64]u8 {
    var buf: [1]manifest.DepSpec = undefined;
    var deps: std.ArrayList(manifest.DepSpec) = .initBuffer(&buf);
    deps.appendAssumeCapacity(dep.*);
    const view: manifest.Manifest = .{ .allocator = a, .name = dep.name, .version = dep.name, .deps = deps };
    const empty: manifest.Lockfile = .{ .allocator = a };
    return empty.fingerprintOrder(&view, endpoint, options.device, options.run_builds, options.recipe_digest, options.sort_lists) catch return FetchError.OutOfMemory;
}

fn installIdentity(a: Allocator, dep: *const manifest.DepSpec, sort_lists: bool) FetchError![32]u8 {
    var input = dep.*;
    input.version = null;
    input.endpoints = .empty;
    var buf: [1]manifest.DepSpec = undefined; var deps: std.ArrayList(manifest.DepSpec) = .initBuffer(&buf); deps.appendAssumeCapacity(input);
    const view: manifest.Manifest = .{
        .allocator = a, .name = input.name, .version = input.name,
        .deps = deps,
    };
    const bytes = view.serializeOrder(a, sort_lists) catch return FetchError.OutOfMemory;
    defer a.free(bytes);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return digest;
}

const DepRequirement = struct {
    requester: []u8,
    version_range: ?[]u8 = null,

    fn deinit(self: *DepRequirement, a: Allocator) void {
        a.free(self.requester);
        if (self.version_range) |vr| a.free(vr);
    }
};

const ResolvedNode = struct {
    identity: [32]u8,
    name: []u8,
    kind: manifest.DepKind,
    source: manifest.SourceKind,
    install_path: []u8,
    resolved_version: ?[]u8 = null,
    requirements: std.ArrayListUnmanaged(DepRequirement) = .empty,

    fn deinit(self: *ResolvedNode, a: Allocator) void {
        a.free(self.name);
        a.free(self.install_path);
        if (self.resolved_version) |rv| a.free(rv);
        for (self.requirements.items) |*r| r.deinit(a);
        self.requirements.deinit(a);
    }

    fn appendRequirement(self: *ResolvedNode, a: Allocator, requester: []const u8, version_range: ?[]const u8) Allocator.Error!void {
        const req_dup = try a.dupe(u8, requester);
        errdefer a.free(req_dup);
        const vr_dup = if (version_range) |vr| try a.dupe(u8, vr) else null;
        errdefer if (vr_dup) |v| a.free(v);
        try self.requirements.append(a, .{
            .requester = req_dup,
            .version_range = vr_dup,
        });
    }
};

fn selected(filter: []const []const u8, name: []const u8) bool {
    for (filter) |item| if (std.mem.eql(u8, item, name)) return true;
    return false;
}

/// Print why `dep` does not apply to `active_endpoint`: its name, allowed endpoints, and active endpoint.
pub fn reportUnsupportedEndpoint(dep: *const manifest.DepSpec, active_endpoint: []const u8) void {
    std.debug.print("qpk: [{s}] {s} does not support active endpoint '{s}' (allowed endpoints: ", .{
        dep.kind.sectionPrefix(),
        dep.name,
        active_endpoint,
    });
    for (dep.endpoints.items, 0..) |ep, i| {
        if (i > 0) std.debug.print(", ", .{});
        std.debug.print("{s}", .{ep});
    }
    std.debug.print(")\n", .{});
}

/// Print the explicit-request hint for an endpoint mismatch.
pub fn reportUnsupportedEndpointHint() void {
    std.debug.print("qpk: pass `--endpoint <name>` with one of the allowed endpoints\n", .{});
}

fn endpointAlreadyListed(deps: []const manifest.DepSpec, upto_dep: usize, upto_ep: usize, ep: []const u8) bool {
    for (deps[0..upto_dep]) |prev| {
        for (prev.endpoints.items) |pep| {
            if (std.mem.eql(u8, pep, ep)) return true;
        }
    }
    for (deps[upto_dep].endpoints.items[0..upto_ep]) |pep| {
        if (std.mem.eql(u8, pep, ep)) return true;
    }
    return false;
}

/// Print every distinct endpoint declared by `deps`, in manifest order.
fn printUniqueAllowedEndpoints(deps: []const manifest.DepSpec) void {
    var first = true;
    for (deps, 0..) |dep, di| {
        for (dep.endpoints.items, 0..) |ep, ei| {
            if (endpointAlreadyListed(deps, di, ei, ep)) continue;
            if (!first) std.debug.print(", ", .{});
            std.debug.print("{s}", .{ep});
            first = false;
        }
    }
}

fn detachRoots(a: Allocator, lf: *manifest.Lockfile, project: []const u8, filter: []const []const u8) Allocator.Error!void {
    var keep: std.StringArrayHashMapUnmanaged(void) = .empty;
    defer keep.deinit(a);
    try keep.put(a, project, {});
    var at: usize = 0;
    while (at < keep.count()) : (at += 1) {
        const parent = keep.keys()[at];
        for (lf.entries.items) |*e| {
            if (at == 0 and selected(filter, e.name)) continue;
            if (e.hasRequester(parent)) try keep.put(a, e.name, {});
        }
    }
    for (lf.entries.items) |*e| {
        var i = e.required_by.items.len;
        while (i != 0) {
            i -= 1;
            const parent = e.required_by.items[i];
            if (!keep.contains(parent) or (std.mem.eql(u8, parent, project) and selected(filter, e.name)))
                lf.allocator.free(e.required_by.orderedRemove(i));
        }
    }
}

const GraphResolver = struct {
    const Frame = struct { project: manifest.Manifest, parent: []const u8, next: usize = 0 };

    allocator: Allocator,
    io: std.Io,
    active_endpoint: []const u8,
    options: InstallOptions,
    lockfile: *manifest.Lockfile,
    frames: std.ArrayListUnmanaged(Frame) = .empty,
    resolved_nodes: std.StringArrayHashMapUnmanaged(ResolvedNode) = .empty,
    installed_count: usize = 0,

    fn deinit(self: *GraphResolver) void {
        for (self.frames.items) |*frame| frame.project.deinit();
        self.frames.deinit(self.allocator);
        var it = self.resolved_nodes.iterator();
        while (it.next()) |kv| {
            self.allocator.free(kv.key_ptr.*);
            kv.value_ptr.deinit(self.allocator);
        }
        self.resolved_nodes.deinit(self.allocator);
    }

    fn drain(self: *GraphResolver) FetchError!void {
        while (self.frames.items.len > 0) {
            const frame = &self.frames.items[self.frames.items.len - 1];
            if (frame.next == frame.project.deps.items.len) {
                frame.project.deinit();
                _ = self.frames.pop();
                continue;
            }
            const child = &frame.project.deps.items[frame.next];
            frame.next += 1;
            try self.visitDep(child, frame.parent, true);
        }
    }

    fn printChain(self: *GraphResolver, requester: []const u8) void {
        var name = requester;
        var remaining = self.resolved_nodes.count();
        std.debug.print("  via {s}", .{name});
        while (remaining > 0) : (remaining -= 1) {
            const node = self.resolved_nodes.get(name) orelse break;
            name = node.requirements.items[0].requester;
            std.debug.print(" <- {s}", .{name});
        }
        std.debug.print("\n", .{});
    }

    fn printVersionConflict(
        dep: *const manifest.DepSpec,
        existing: *const ResolvedNode,
        new_requester: []const u8,
        new_range: []const u8,
    ) void {
        std.debug.print("qpk: dependency version conflict for '{s}/{s}':\n", .{
            dep.kind.sectionPrefix(),
            dep.name,
        });
        for (existing.requirements.items) |req| {
            std.debug.print("  - '{s}' requires '{s}'", .{
                req.requester,
                req.version_range orelse "(unversioned)",
            });
            if (existing.resolved_version) |rv| {
                std.debug.print(" (resolved: {s})", .{rv});
            }
            std.debug.print("\n", .{});
        }
        std.debug.print("  - '{s}' requires '{s}'\n", .{ new_requester, new_range });
    }

    // Never replace a materialized node when a later branch needs a different
    // version. Its outgoing edges describe the version already on disk.
    // Reserve every slot still reachable from an untouched root. Discard
    // stale requester edges but keep unreachable entries as Git pin candidates.
    fn retainOthers(self: *GraphResolver, project: []const u8, filter: []const []const u8) FetchError!void {
        const a = self.allocator;
        try detachRoots(a, self.lockfile, project, filter);
        for (self.lockfile.entries.items) |*e| {
            if (e.required_by.items.len == 0) continue;
            const digest = e.identity_sha256 orelse {
                std.debug.print("qpk: run a full install to refresh legacy dependency identities\n", .{});
                return FetchError.DependencyVersionConflict;
            };
            const key = try a.dupe(u8, e.name);
            errdefer a.free(key);
            var identity: [32]u8 = undefined;
            _ = std.fmt.hexToBytes(&identity, &digest) catch return FetchError.HashMismatch;
            const name = try a.dupe(u8, e.name);
            var node: ResolvedNode = .{
                .name = name, .identity = identity, .kind = e.kind, .source = e.source,
                .install_path = a.dupe(u8, e.install_path) catch |err| {
                    a.free(name);
                    return err;
                },
            };
            errdefer node.deinit(a);
            if (e.version) |v| node.resolved_version = try a.dupe(u8, v);
            for (e.required_by.items) |parent| try node.appendRequirement(a, parent, null);
            try self.resolved_nodes.put(a, key, node);
        }
    }

    fn slot(self: *GraphResolver, dep: *const manifest.DepSpec, identity: [32]u8, requester: []const u8, transitive: bool, buf: *[128]u8) FetchError![]const u8 {
        const marker = "__qpk_";
        if (std.mem.indexOf(u8, dep.name, marker) != null) return FetchError.MissingSourceField;
        // After removing a major version the only compatible slot can be
        // a suffixed one. Direct roots always own their unsuffixed name.
        if (transitive and dep.version != null) {
            var it = self.resolved_nodes.iterator();
            while (it.next()) |item| {
                const n = item.value_ptr;
                if (!std.mem.eql(u8, &identity, &n.identity)) continue;
                const version = n.resolved_version orelse continue;
                if (semver.satisfies(self.allocator, version, dep.version.?) catch return FetchError.InvalidVersion)
                    return item.key_ptr.*;
            }
        }
        const first = self.resolved_nodes.getPtr(dep.name) orelse return dep.name;
        const same = std.mem.eql(u8, &identity, &first.identity);
        const range = dep.version;
        if (same and (range == null or (first.resolved_version != null and
            (semver.satisfies(self.allocator, first.resolved_version.?, range.?) catch return FetchError.InvalidVersion)))) return dep.name;

        if (range != null and first.kind == dep.kind and first.source == dep.source and
            (dep.kind == .lib or dep.kind == .asset or dep.kind == .model or dep.kind == .weight) and
            (dep.source == .git or dep.source == .github or !same))
        {
            var h = std.crypto.hash.sha2.Sha256.init(.{});
            h.update(&identity);
            h.update(range.?);
            var digest: [32]u8 = undefined;
            h.final(&digest);
            const key = std.fmt.bufPrint(buf, "{s}" ++ marker ++ "{x}", .{dep.name, digest[0..12]}) catch return FetchError.MissingSourceField;
            if (!self.resolved_nodes.contains(key)) return key;
        }
        printVersionConflict(dep, first, requester, range orelse "(different install inputs)");
        for (first.requirements.items) |req| self.printChain(req.requester);
        self.printChain(requester);
        return FetchError.DependencyVersionConflict;
    }

    fn visitDep(
        self: *GraphResolver,
        dep: *const manifest.DepSpec,
        requester_name: []const u8,
        is_transitive: bool,
    ) FetchError!void {
        if (!manifest.isSafeName(dep.name)) return FetchError.MissingSourceField;
        if (!dep.matchesEndpoint(self.active_endpoint)) {
            reportUnsupportedEndpoint(dep, self.active_endpoint);
            return;
        }
        if (dep.subdir) |sd| {
            if (!manifest.isSafeSubdir(sd)) return FetchError.InvalidSubdir;
        }
        if (dep.version) |vr| {
            var parsed_r = semver.Range.parse(self.allocator, vr) catch return FetchError.InvalidVersion;
            parsed_r.deinit(self.allocator);
        }

        const identity = try installIdentity(self.allocator, dep, self.options.sort_lists);
        var buf: [128]u8 = undefined;
        const key = try self.slot(dep, identity, requester_name, is_transitive, &buf);
        if (self.resolved_nodes.getPtr(key)) |existing| {
            try existing.appendRequirement(self.allocator, requester_name, dep.version);
            const locked = self.lockfile.findEntryMut(key) orelse return FetchError.IoFailed;
            if (!is_transitive) {
                locked.transitive = false;
                locked.request_sha256 = try requestDigest(self.allocator, dep, self.active_endpoint, self.options);
            }
            try locked.addRequester(self.allocator, requester_name);
            return;
        }

        const verb = if (self.options.allow_update) "updating" else "installing";
        if (dep.subdir) |sd| {
            std.debug.print("qpk: {s} [{s}] {s} ({s}, subdir={s}, endpoint={s}{s})...\n", .{
                verb,
                dep.kind.sectionPrefix(),
                dep.name,
                dep.source.asString(),
                sd,
                self.active_endpoint,
                if (is_transitive) ", transitive" else "",
            });
        } else {
            std.debug.print("qpk: {s} [{s}] {s} ({s}, endpoint={s}{s})...\n", .{
                verb,
                dep.kind.sectionPrefix(),
                dep.name,
                dep.source.asString(),
                self.active_endpoint,
                if (is_transitive) ", transitive" else "",
            });
        }

        // Parent manifests already staged in this walk expose pending
        // diamond edges. Only identical install inputs can share a pin.
        var peers: std.ArrayListUnmanaged(semver.Range) = .empty;
        defer {
            for (peers.items) |*range| range.deinit(self.allocator);
            peers.deinit(self.allocator);
        }
        if (dep.version != null and (dep.source == .git or dep.source == .github)) {
            for (self.frames.items) |frame| {
                for (frame.project.deps.items[frame.next..]) |*other| {
                    if (!std.mem.eql(u8, dep.name, other.name) or !other.matchesEndpoint(self.active_endpoint)) continue;
                    const range = other.version orelse continue;
                    if (!std.mem.eql(u8, &identity, &try installIdentity(self.allocator, other, self.options.sort_lists))) continue;
                    try peers.ensureUnusedCapacity(self.allocator, 1);
                    peers.appendAssumeCapacity(semver.Range.parse(self.allocator, range) catch return FetchError.InvalidVersion);
                }
            }
        }

        const pinned = if (self.options.allow_update) null else self.lockfile.findEntry(key);
        var lock_ent = try installDepWithOptions(self.allocator, self.io, dep, self.active_endpoint, .{
            .store_name = key,
            .pinned_lock = pinned,
            .peer_ranges = peers.items,
            .allow_update = self.options.allow_update,
            .store_root = self.options.store_root,
            .run_builds = self.options.run_builds,
            .enforce_approval = self.options.enforce_approval,
            .defer_wiring = self.options.defer_wiring,
            .request = self.options.request,
            .device = self.options.device,
            .sort_lists = self.options.sort_lists,
            .recipe_digest = self.options.recipe_digest,
            .license_policy = self.options.license_policy,
            .recipe_env = self.options.recipe_env,
        });
        var lock_owned = true;
        errdefer if (lock_owned) lock_ent.deinit(self.allocator);

        lock_ent.transitive = is_transitive;
        lock_ent.identity_sha256 = std.fmt.bytesToHex(identity, .lower);
        if (!is_transitive) lock_ent.request_sha256 = try requestDigest(self.allocator, dep, self.active_endpoint, self.options);
        try lock_ent.addRequester(self.allocator, requester_name);

        // Save node metadata before transferring `lock_ent` ownership into `lockfile`.
        const key_owned = try self.allocator.dupe(u8, key);
        var key_transferred = false;
        errdefer if (!key_transferred) self.allocator.free(key_owned);

        const installed_path_copy = try self.allocator.dupe(u8, lock_ent.install_path);
        defer self.allocator.free(installed_path_copy);

        var node: ResolvedNode = blk_node: {
            const node_name = try self.allocator.dupe(u8, dep.name);
            errdefer self.allocator.free(node_name);
            const node_install_path = try self.allocator.dupe(u8, lock_ent.install_path);
            errdefer self.allocator.free(node_install_path);
            const node_resolved_ver = if (lock_ent.version) |lv| try self.allocator.dupe(u8, lv) else null;
            break :blk_node .{
                .identity = identity,
                .name = node_name,
                .kind = dep.kind,
                .source = dep.source,
                .install_path = node_install_path,
                .resolved_version = node_resolved_ver,
            };
        };
        var node_transferred = false;
        errdefer if (!node_transferred) node.deinit(self.allocator);
        try node.appendRequirement(self.allocator, requester_name, dep.version);

        if (lock_ent.version) |ver| {
            std.debug.print("qpk: installed {s}@{s} -> {s} (sha256={s})\n", .{
                lock_ent.name,
                ver,
                lock_ent.install_path,
                lock_ent.sha256[0..@min(lock_ent.sha256.len, 16)],
            });
        } else {
            std.debug.print("qpk: installed {s} -> {s} (sha256={s})\n", .{
                lock_ent.name,
                lock_ent.install_path,
                lock_ent.sha256[0..@min(lock_ent.sha256.len, 16)],
            });
        }

        try self.lockfile.upsert(lock_ent);
        lock_owned = false;

        try self.resolved_nodes.put(self.allocator, key_owned, node);
        key_transferred = true;
        node_transferred = true;
        self.installed_count += 1;

        // Inspect `<installed_dir>/quickpack.yaml` (or `.quickpack-adapted.yaml`, preferring
        // `.quickpack-adapted.yaml` when an explicit adapter overlay/recipe was applied) for transitive deps.
        const prefer_adapted = dep.adapter_overlay != null or dep.adapter_recipe != null;
        var child_manifest_opt: ?manifest.Manifest = blk_cm: {
            if (prefer_adapted) {
                const apath = try std.fmt.allocPrint(self.allocator, "{s}/{s}", .{ installed_path_copy, manifest.ADAPTED_MANIFEST_FILE });
                defer self.allocator.free(apath);
                if (std.Io.Dir.cwd().readFileAlloc(self.io, apath, self.allocator, .limited(4 * 1024 * 1024))) |atxt| {
                    defer self.allocator.free(atxt);
                    break :blk_cm manifest.Manifest.parseFromYaml(self.allocator, atxt) catch |err| switch (err) {
                        error.OutOfMemory => return FetchError.OutOfMemory,
                        error.InvalidSubdir => return FetchError.InvalidSubdir,
                        error.InvalidVersion => return FetchError.InvalidVersion,
                        else => return FetchError.InvalidTransitiveManifest,
                    };
                } else |_| {}
            }
            break :blk_cm manifest.loadDepManifest(self.allocator, self.io, installed_path_copy) catch |err| switch (err) {
                error.OutOfMemory => return FetchError.OutOfMemory,
                error.InvalidSubdir => return FetchError.InvalidSubdir,
                error.InvalidVersion => return FetchError.InvalidVersion,
                else => return FetchError.InvalidTransitiveManifest,
            };
        };
        if (child_manifest_opt) |*child_m| {
            errdefer child_m.deinit();
            try self.frames.append(self.allocator, .{ .project = child_m.*, .parent = key_owned });
        }
    }
};

/// Iteratively resolves and installs dependencies declared in `root_manifest` (optionally filtered by
/// `filter_names`) plus all transitive dependencies declared in each installed `<pkg>/quickpack.yaml`.
/// Shares compatible diamond edges, splits versioned branches, and checks singleton conflicts,
/// runs the paranoid security scanner on every package, and records `transitive` + `required_by` in `lockfile`.
pub fn installManifestDeps(
    allocator: Allocator,
    io: std.Io,
    root_manifest: *const manifest.Manifest,
    lockfile: *manifest.Lockfile,
    filter_names: []const []const u8,
    active_endpoint: []const u8,
    options: InstallOptions,
) FetchError!usize {
    var eff_opts = options;
    if (eff_opts.license_policy == null) {
        if (root_manifest.license_policy) |*lp| {
            eff_opts.license_policy = lp;
        }
    }
    var resolver: GraphResolver = .{
        .allocator = allocator,
        .io = io,
        .active_endpoint = active_endpoint,
        .options = eff_opts,
        .lockfile = lockfile,
    };
    defer resolver.deinit();

    if (filter_names.len > 0) try resolver.retainOthers(root_manifest.name, filter_names);
    var root_matched: usize = 0;
    for (root_manifest.deps.items) |*d| {
        if (filter_names.len > 0 and !selected(filter_names, d.name)) continue;
        if (!d.matchesEndpoint(active_endpoint)) {
            reportUnsupportedEndpoint(d, active_endpoint);
            if (filter_names.len > 0) {
                reportUnsupportedEndpointHint();
                return FetchError.UnsupportedEndpoint;
            }
            continue;
        }
        root_matched += 1;
        try resolver.visitDep(d, root_manifest.name, false);
    }
    if (filter_names.len == 0 and options.remove_root == null and
        root_manifest.deps.items.len > 0 and root_matched == 0)
    {
        std.debug.print("qpk: no dependency in this project supports active endpoint '{s}' (allowed endpoints: ", .{active_endpoint});
        printUniqueAllowedEndpoints(root_manifest.deps.items);
        std.debug.print(")\n", .{});
        reportUnsupportedEndpointHint();
        return FetchError.UnsupportedEndpoint;
    }
    std.mem.reverse(GraphResolver.Frame, resolver.frames.items);
    try resolver.drain();
    return resolver.installed_count;
}

fn wireSharedLibsIn(
    allocator: Allocator,
    io: std.Io,
    store_root: []const u8,
    install_rel: []const u8,
    target_subdir: []const u8,
) FetchError!void {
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
        const dst = try std.fmt.allocPrint(allocator, "{s}/{s}/{s}", .{ store_root, target_subdir, base });
        defer allocator.free(dst);
        try runCmd(io, &.{ "cp", "-f", "--", src, dst }, .inherit);
    }
}

// Bomb-protection defaults: large enough for whole-repository archives,
// bounded so a decompression bomb fails during validation.
pub const max_archive_entries: usize = 1_000_000;
pub const max_archive_uncompressed_bytes: u64 = 16 * 1024 * 1024 * 1024;

pub const ArchiveLimits = struct {
    max_entries: usize = max_archive_entries,
    max_uncompressed_bytes: u64 = max_archive_uncompressed_bytes,
};

/// Effective extraction limits for a dependency: manifest `limits:` overrides
/// fall back to the bomb-protection defaults.
pub fn archiveLimitsFor(dep: *const manifest.DepSpec) ArchiveLimits {
    var limits: ArchiveLimits = .{};
    if (dep.archive_limits) |over| {
        if (over.entries) |n| limits.max_entries = std.math.cast(usize, n) orelse std.math.maxInt(usize);
        if (over.bytes) |n| limits.max_uncompressed_bytes = n;
    }
    return limits;
}

pub fn validateArchiveWithLimits(a: Allocator, io: std.Io, path: []const u8, zip: bool, limits: ArchiveLimits) FetchError!void {
    if (path.len == 0 or path[0] == '-') return error.PathEscape;
    const names = try runCmdCapture(a, io, if (zip) &.{ "unzip", "-Z1", path } else &.{ "tar", "-tf", path });
    defer a.free(names);
    const listing = try runCmdCapture(a, io, if (zip) &.{ "unzip", "-Z", "-l", path } else &.{ "tar", "-tvf", path });
    defer a.free(listing);
    try validateMembersWithLimits(a, names, listing, zip, limits);
}

fn validateMembers(a: Allocator, names: []const u8, listing: []const u8, zip: bool) FetchError!void {
    return validateMembersWithLimits(a, names, listing, zip, .{});
}

fn parseDecimal(tok: []const u8) ?u64 {
    if (tok.len == 0) return null;
    var value: u64 = 0;
    for (tok) |c| {
        if (c == ',') continue;
        if (!std.ascii.isDigit(c)) return null;
        value = std.math.mul(u64, value, 10) catch return null;
        value = std.math.add(u64, value, @as(u64, c - '0')) catch return null;
    }
    return value;
}

fn isMonthToken(tok: []const u8) bool {
    const months = [_][]const u8{ "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec" };
    for (months) |m| {
        if (std.mem.eql(u8, tok, m)) return true;
    }
    return false;
}

fn isTarDateToken(tok: []const u8) bool {
    if (isMonthToken(tok)) return true;
    return tok.len == 10 and tok[4] == '-' and tok[7] == '-' and
        std.ascii.isDigit(tok[0]) and std.ascii.isDigit(tok[1]) and std.ascii.isDigit(tok[2]) and
        std.ascii.isDigit(tok[3]) and std.ascii.isDigit(tok[5]) and std.ascii.isDigit(tok[6]) and
        std.ascii.isDigit(tok[8]) and std.ascii.isDigit(tok[9]);
}

fn parseTarSize(line: []const u8) ?u64 {
    var it = std.mem.tokenizeAny(u8, line, " \t\r");
    var prev: ?[]const u8 = null;
    while (it.next()) |tok| {
        if (isTarDateToken(tok)) {
            if (prev) |candidate| {
                if (parseDecimal(candidate)) |value| return value;
            }
        }
        prev = tok;
    }
    return null;
}

fn parseZipSize(line: []const u8) ?u64 {
    var it = std.mem.tokenizeAny(u8, line, " \t\r");
    var index: usize = 0;
    while (it.next()) |tok| : (index += 1) {
        if (index == 3) return parseDecimal(tok);
    }
    return null;
}

fn validateMembersWithLimits(a: Allocator, names: []const u8, listing: []const u8, zip: bool, limits: ArchiveLimits) FetchError!void {
    var entries: std.StringArrayHashMapUnmanaged(u8) = .empty;
    defer entries.deinit(a);
    var total_bytes: u64 = 0;
    var entry_count: usize = 0;
    var lines = std.mem.tokenizeScalar(u8, listing, '\n');
    var paths = std.mem.tokenizeScalar(u8, names, '\n');
    while (lines.next()) |line| {
        if (zip and (std.mem.startsWith(u8, line, "Archive:") or
            std.mem.startsWith(u8, line, "Zip file size:") or std.ascii.isDigit(line[0]))) continue;
        const kind = line[0];
        if (kind != '-' and kind != 'd' and kind != 'l' and !(zip and kind == '?')) return error.PathEscape;
        if (zip and kind == 'l') return error.PathEscape;
        const size = if (zip)
            (parseZipSize(line) orelse return error.PathEscape)
        else
            (parseTarSize(line) orelse return error.PathEscape);
        entry_count += 1;
        if (entry_count > limits.max_entries) return error.ArchiveTooLarge;
        total_bytes = std.math.add(u64, total_bytes, size) catch return error.ArchiveTooLarge;
        if (total_bytes > limits.max_uncompressed_bytes) return error.ArchiveTooLarge;
        var name = paths.next() orelse return error.PathEscape;
        while (std.mem.startsWith(u8, name, "./")) name = name[2..];
        name = std.mem.trimEnd(u8, name, "/");
        if (kind == 'd' and (name.len == 0 or std.mem.eql(u8, name, "."))) continue;
        if (!manifest.isSafeRelPath(name) or entries.contains(name)) return error.PathEscape;
        try entries.put(a, name, kind);
    }
    if (paths.next() != null or entries.count() == 0) return error.PathEscape;
    var it = entries.iterator();
    while (it.next()) |entry| {
        const key = entry.key_ptr.*;
        for (key, 0..) |c, i| {
            if (c == '/' and (entries.get(key[0..i]) orelse 'd') != 'd') return error.PathEscape;
        }
    }
}

test "Q3 archive rejects traversal, link descendants, duplicate paths and oversized listings" {
    const a = std.testing.allocator;
    const tar_ok = "drwxr-xr-x 0 0 0 2026-12-16 10:00 root\n-rw-r--r-- 0 0 4 2026-12-16 10:00 file\n";
    try validateMembers(a, "./\n./pkg/file\n", tar_ok, false);
    try std.testing.expectError(error.PathEscape, validateMembers(a, "../out\n", "-rw-r--r-- 0 0 4 2026-12-16 10:00 file\n", false));
    try std.testing.expectError(error.PathEscape, validateMembers(a, "a/x\na\n", "-rw-r--r-- 0 0 4 2026-12-16 10:00 x\nlrwxrwxrwx 0 0 1 2026-12-16 10:00 a\n", false));
    try std.testing.expectError(error.PathEscape, validateMembers(a, "x\n./x\n", "-rw-r--r-- 0 0 4 2026-12-16 10:00 x\n-rw-r--r-- 0 0 4 2026-12-16 10:00 x\n", false));

    const tar_big = "drwxr-xr-x 0 0 0 2026-12-16 10:00 root\n-rw-r--r-- 0 0 40 2026-12-16 10:00 a\n-rw-r--r-- 0 0 40 2026-12-16 10:00 b\n";
    try std.testing.expectError(error.ArchiveTooLarge, validateMembersWithLimits(a, "root\na\nb\n", tar_big, false, .{ .max_entries = 2, .max_uncompressed_bytes = 100 }));
    try std.testing.expectError(error.ArchiveTooLarge, validateMembersWithLimits(a, "root\na\nb\n", tar_big, false, .{ .max_entries = 10, .max_uncompressed_bytes = 79 }));
    try validateMembersWithLimits(a, "root\na\nb\n", tar_big, false, .{ .max_entries = 3, .max_uncompressed_bytes = 80 });

    const zip_ok = "Archive:  x.zip\nZip file size: 100 bytes, number of entries: 2\n" ++
        "-rw-r--r--  3.0 unx       40 tx stor 16-Dec-25 10:00 a\n" ++
        "-rw-r--r--  3.0 unx       40 tx defN 16-Dec-25 10:00 b\n" ++
        "2 files, 80 bytes uncompressed, 50 bytes compressed:  37.5%\n";
    try std.testing.expectError(error.ArchiveTooLarge, validateMembersWithLimits(a, "a\nb\n", zip_ok, true, .{ .max_entries = 1, .max_uncompressed_bytes = 100 }));
    try std.testing.expectError(error.ArchiveTooLarge, validateMembersWithLimits(a, "a\nb\n", zip_ok, true, .{ .max_entries = 10, .max_uncompressed_bytes = 79 }));
    try validateMembersWithLimits(a, "a\nb\n", zip_ok, true, .{ .max_entries = 2, .max_uncompressed_bytes = 80 });
    try std.testing.expect(!(InstallOptions{}).run_builds);
}

test "Q3 archive default limits admit large repositories and cap bombs" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 1_000_000), max_archive_entries);
    try std.testing.expectEqual(@as(u64, 16 * 1024 * 1024 * 1024), max_archive_uncompressed_bytes);

    // A repository listing above 4096 entries passes the defaults and a tight override fails it.
    var names: std.Io.Writer.Allocating = .init(a);
    defer names.deinit();
    var listing: std.Io.Writer.Allocating = .init(a);
    defer listing.deinit();
    try names.writer.writeAll("root/\n");
    try listing.writer.writeAll("drwxr-xr-x 0 0 0 2026-12-16 10:00 root\n");
    for (0..5000) |i| {
        try names.writer.print("root/f{d}\n", .{i});
        try listing.writer.print("-rw-r--r-- 0 0 0 2026-12-16 10:00 f{d}\n", .{i});
    }
    try validateMembersWithLimits(a, names.written(), listing.written(), false, .{});
    try std.testing.expectError(error.ArchiveTooLarge, validateMembersWithLimits(a, names.written(), listing.written(), false, .{ .max_entries = 4096 }));

    // The default byte cap rejects a member declaring more than 16 GiB; the addition
    // stays overflow-safe when a further member would wrap u64.
    const huge = "drwxr-xr-x 0 0 0 2026-12-16 10:00 root\n" ++
        "-rw-r--r-- 0 0 17179869185 2026-12-16 10:00 big\n";
    try std.testing.expectError(error.ArchiveTooLarge, validateMembersWithLimits(a, "root\nbig\n", huge, false, .{}));
    const wrap = "drwxr-xr-x 0 0 0 2026-12-16 10:00 root\n" ++
        "-rw-r--r-- 0 0 18446744073709551615 2026-12-16 10:00 a\n" ++
        "-rw-r--r-- 0 0 1 2026-12-16 10:00 b\n";
    try std.testing.expectError(error.ArchiveTooLarge, validateMembersWithLimits(a, "root\na\nb\n", wrap, false, .{ .max_entries = 10, .max_uncompressed_bytes = std.math.maxInt(u64) }));
}

test "Q3 manifest limits override parse, serialize, and reject invalid values" {
    const a = std.testing.allocator;
    var m = try manifest.Manifest.parseFromYaml(a,
        \\libs:
        \\  big:
        \\    source: url
        \\    url: https://example.org/big.tar.gz//pkg
        \\    sha256: 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
        \\    limits:
        \\      entries: 200
        \\      bytes: 4096
        \\
    );
    defer m.deinit();
    const dep = m.findDepConst("big").?;
    const limits = archiveLimitsFor(dep);
    try std.testing.expectEqual(@as(usize, 200), limits.max_entries);
    try std.testing.expectEqual(@as(u64, 4096), limits.max_uncompressed_bytes);
    const dumped = try m.serialize(a);
    defer a.free(dumped);
    try std.testing.expect(std.mem.indexOf(u8, dumped, "limits:\n") != null);
    var m2 = try manifest.Manifest.parseFromYaml(a, dumped);
    defer m2.deinit();
    const limits2 = archiveLimitsFor(m2.findDepConst("big").?);
    try std.testing.expectEqual(@as(usize, 200), limits2.max_entries);
    try std.testing.expectEqual(@as(u64, 4096), limits2.max_uncompressed_bytes);
    // Defaults apply to a dependency without an override.
    var m3 = try manifest.Manifest.parseFromYaml(a, "libs:\n  plain:\n    source: url\n    url: https://example.org/a.tar.gz\n");
    defer m3.deinit();
    const limits3 = archiveLimitsFor(m3.findDepConst("plain").?);
    try std.testing.expectEqual(max_archive_entries, limits3.max_entries);
    try std.testing.expectEqual(max_archive_uncompressed_bytes, limits3.max_uncompressed_bytes);

    const bad = [_][]const u8{
        "libs:\n  x:\n    source: url\n    limits:\n      entries: 0\n",
        "libs:\n  x:\n    source: url\n    limits:\n      bytes: -1\n",
        "libs:\n  x:\n    source: url\n    limits:\n      entries: many\n",
        "libs:\n  x:\n    source: url\n    limits:\n      entries: 1\n      other: 2\n",
        "libs:\n  x:\n    source: url\n    limits: {}\n",
        "libs:\n  x:\n    source: url\n    limits: 5\n",
    };
    for (bad) |text| {
        try std.testing.expectError(error.InvalidLimits, manifest.Manifest.parseFromYaml(a, text));
    }
}

test "Q3 lock records per-dependency limits and rejects malformed ones" {
    const a = std.testing.allocator;
    const digest = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    var lf = manifest.Lockfile.init(a);
    defer lf.deinit();
    try lf.upsert(.{
        .name = try a.dupe(u8, "big"),
        .kind = .lib,
        .source = .url,
        .resolved = try a.dupe(u8, "https://example.org/big.tar.gz//pkg"),
        .limits = .{ .entries = 2_000_000, .bytes = 32 * 1024 * 1024 * 1024 },
        .install_path = try a.dupe(u8, ".quickpack/libs/big"),
        .sha256 = try a.dupe(u8, digest),
    });
    const text = try lf.serialize(a);
    defer a.free(text);
    try std.testing.expect(std.mem.indexOf(u8, text, "    limits:\n      entries: 2000000\n      bytes: 34359738368\n") != null);
    var parsed = try manifest.Lockfile.parseFromYaml(a, text);
    defer parsed.deinit();
    const entry = parsed.findEntry("big").?;
    try std.testing.expectEqual(@as(?u64, 2_000_000), entry.limits.?.entries);
    try std.testing.expectEqual(@as(?u64, 32 * 1024 * 1024 * 1024), entry.limits.?.bytes);
    const again = try parsed.serialize(a);
    defer a.free(again);
    try std.testing.expectEqualStrings(text, again);

    const base = "version: 1\npackages:\n  big:\n    kind: libs\n    source: url\n    resolved: https://example.org/a.tar.gz\n    install_path: .quickpack/libs/big\n    sha256: " ++ digest ++ "\n";
    for ([_][]const u8{
        "    limits: {}\n",
        "    limits:\n      entries: 0\n",
        "    limits:\n      bytes: -5\n",
        "    limits:\n      entries: text\n",
        "    limits: 4\n",
    }) |extra| {
        const full = try std.fmt.allocPrint(a, "{s}{s}", .{ base, extra });
        defer a.free(full);
        try std.testing.expectError(error.InvalidLockfile, manifest.Lockfile.parseFromYaml(a, full));
    }
}

const activation = @import("activation.zig");
const history = ".qpk-history";
const live = manifest.STORE_DIR;

const pkg_journal_cfg: activation.JournalConfig = .{
    .history_dir = history,
    .live_dir = live,
    .marker_name = ".qpk-lock",
    .external_target = manifest.LOCK_FILE,
};

fn childPath(a: Allocator, root: []const u8, name: []const u8) ![:0]u8 {
    return std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ root, name }, 0);
}

fn readSmall(a: Allocator, io: std.Io, path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(4 * 1024 * 1024));
}

fn verifyPackagePayload(ctx: *anyopaque, live_dir: []const u8, payload: []const u8) anyerror!void {
    const alloc_ptr: *const Allocator = @ptrCast(@alignCast(ctx));
    const a = alloc_ptr.*;
    var lf = try manifest.Lockfile.parseFromYaml(a, payload);
    defer lf.deinit();
    try verifyGeneration(a, live_dir, &lf);
    try runtimeLibraries(a, live_dir, &lf, null);
}

// The lock inside the directory is authoritative during publication. The
// project lock is a regular file so it remains portable through source control.
pub fn recover(a: Allocator, io: std.Io) !void {
    var alloc = a;
    try activation.recoverTransaction(a, io, pkg_journal_cfg, @ptrCast(&alloc), verifyPackagePayload);
}

pub fn checkpoint(comptime point: []const u8) !void {
    const root = @import("root");
    if (@hasDecl(root, "inject")) try root.inject(point);
}

fn hookEnospcDraft() anyerror!void {
    try checkpoint("enospc:draft");
}

fn hookCrashDraft() anyerror!void {
    try checkpoint("crash:draft");
}

fn hookCrashPending() anyerror!void {
    try checkpoint("crash:pending");
}

fn hookCrashExchanged() anyerror!void {
    try checkpoint("crash:exchanged");
}

fn hookEnospcPublish() anyerror!void {
    try checkpoint("enospc:publish");
}

fn hookCrashPublished() anyerror!void {
    try checkpoint("crash:published");
}

fn publish(
    a: Allocator,
    io: std.Io,
    stage: [:0]const u8,
    lock: []const u8,
    prior_lock_path: ?[]const u8,
    target_epoch: u64,
) !void {
    try activation.publishTransaction(a, io, pkg_journal_cfg, stage, lock, prior_lock_path, target_epoch, .{
        .on_enospc_draft = hookEnospcDraft,
        .on_crash_draft = hookCrashDraft,
        .on_crash_pending = hookCrashPending,
        .on_crash_exchanged = hookCrashExchanged,
        .on_enospc_publish = hookEnospcPublish,
        .on_crash_published = hookCrashPublished,
    });
}

// The loader searches a flat directory. Every name must have exactly one
// owner, and every copy must match its locked source, including on rollback.
pub fn runtimeLibraries(allocator: Allocator, root: []const u8, lf: *const manifest.Lockfile, write_io: ?std.Io) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const suffix = if (builtin.os.tag == .macos) ".dylib" else ".so";
    for ([_]manifest.DepKind{ .backend, .kernel }) |kind| {
        const folder = try childPath(a, root, if (kind == .backend) "backends" else "plugins");
        var expected: std.StringArrayHashMapUnmanaged([:0]const u8) = .empty;
        for (lf.entries.items) |e| {
            if (e.kind != kind) continue;
            if (!manifest.isSafeName(e.name)) return error.InvalidPath;
            const package = try childPath(a, try childPath(a, root, kind.storeSubdir()), e.name);
            if (lstatFileTypeZ(package.ptr) != std.c.S.IFDIR) return error.HashMismatch;
            var files: std.ArrayListUnmanaged([]u8) = .empty;
            try collectFilesRec(a, package, "", &files, 0);
            for (files.items) |rel| {
                if (!std.mem.endsWith(u8, rel, suffix)) continue;
                const name = std.fs.path.basename(rel);
                if (!manifest.isSafeName(name)) return error.InvalidPath;
                const slot = try expected.getOrPut(a, name);
                if (slot.found_existing) return error.RuntimeLibraryConflict;
                slot.value_ptr.* = try childPath(a, package, rel);
            }
        }
        if (lstatFileTypeZ(folder.ptr)) |mode| {
            if (mode != std.c.S.IFDIR) return error.PathEscape;
        } else if (expected.count() == 0) continue;
        if (write_io) |io| try std.Io.Dir.cwd().createDirPath(io, folder);
        var stale: std.ArrayListUnmanaged([]const u8) = .empty;
        const dir = std.c.opendir(folder.ptr) orelse return error.HashMismatch;
        defer _ = std.c.closedir(dir);
        while (std.c.readdir(dir)) |ent| {
            const name = std.mem.sliceTo(&ent.name, 0);
            if (!std.mem.endsWith(u8, name, suffix)) continue;
            const path = try childPath(a, folder, name);
            if (kind == .backend and lstatFileTypeZ(path.ptr) == std.c.S.IFDIR) continue;
            if (write_io != null) {
                try stale.append(a, path);
            } else if (!expected.contains(name)) return error.HashMismatch;
        }
        if (write_io) |io| {
            for (stale.items) |path| try std.Io.Dir.cwd().deleteFile(io, path);
        }
        for (expected.keys(), expected.values()) |name, src| {
            const dst = try childPath(a, folder, name);
            if (lstatFileTypeZ(src.ptr) != std.c.S.IFREG) return error.HashMismatch;
            if (write_io) |io| {
                if (lstatFileTypeZ(dst.ptr) != null) return error.RuntimeLibraryConflict;
                try runCmd(io, &.{ "cp", "--", src, dst }, .inherit);
            } else if (lstatFileTypeZ(dst.ptr) != std.c.S.IFREG or
                !std.mem.eql(u8, &try sha256File(a, src), &try sha256File(a, dst))) {
                std.debug.print("qpk: runtime library mismatch: {s}\n", .{dst});
                return error.HashMismatch;
            }
        }
    }
}

fn verifyGeneration(a: Allocator, root: []const u8, lf: *const manifest.Lockfile) !void {
    for (lf.entries.items) |e| {
        const path = try std.fmt.allocPrint(a, "{s}/{s}/{s}", .{ root, e.kind.storeSubdir(), e.name });
        defer a.free(path);
        if (!manifest.isSafeName(e.name)) return error.PathEscape;
        const real = try realpathAlloc(a, path);
        defer a.free(real);
        try checkNoEscapingSymlinksRec(a, path, real, 0);
        const digest = try sha256Path(a, path);
        if (!std.ascii.eqlIgnoreCase(&digest, e.sha256)) return error.HashMismatch;
    }
}

// Compute reachability from project edges, not reference counts. An orphaned
// cycle can still have positive inbound counts at every node.
fn pruneStore(a: Allocator, io: std.Io, lf: *manifest.Lockfile, project: []const u8, removed: []const []const u8, stage: []const u8) !usize {
    try detachRoots(a, lf, project, removed);
    const cwd = std.Io.Dir.cwd();
    for (lf.entries.items) |*e| {
        if (e.required_by.items.len == 0) {
            const path = try childPath(a, try childPath(a, stage, e.kind.storeSubdir()), e.name);
            if (!manifest.isSafeName(e.name)) return error.InvalidPath;
            try cwd.deleteTree(io, path);
        } else {
            e.transitive = !e.hasRequester(project);
        }
    }
    const before = lf.entries.items.len;
    lf.pruneUnvisited();
    return before - lf.entries.items.len;
}

pub fn installTransactional(
    allocator: Allocator,
    io: std.Io,
    m: *const manifest.Manifest,
    lf: *manifest.Lockfile,
    filter: []const []const u8,
    endpoint: []const u8,
    options: InstallOptions,
) !usize {
    var scratch = std.heap.ArenaAllocator.init(allocator);
    defer scratch.deinit();
    const a = scratch.allocator();
    const cwd = std.Io.Dir.cwd();
    const fd = try activation.acquire(".");
    defer _ = std.c.close(fd);
    try cwd.createDirPath(io, history);
    try cwd.createDirPath(io, live);
    if (lstatFileTypeZ(history) != std.c.S.IFDIR or lstatFileTypeZ(live) != std.c.S.IFDIR) return error.PathEscape;
    try recover(a, io);
    try checkpoint("crash:locked");
    // The CLI reads pins and epoch before entering the project writer lock.
    // Reject stale plans if another installer or rollback finished in that interval.
    const current_epoch = try activation.readEpoch(a, io, history);
    if (options.expected_epoch) |expected| {
        if (expected != current_epoch) return error.InstallConflict;
    }
    const old = readSmall(a, io, manifest.LOCK_FILE) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
    if (old) |bytes| {
        const disk = try manifest.Lockfile.parseFromYaml(a, bytes);
        if (!std.mem.eql(u8, try disk.serialize(a), try lf.serialize(a))) return error.InstallConflict;
    } else if (lf.entries.items.len != 0) return error.InstallConflict;
    try checkpoint("enospc:stage");
    const slot = try activation.temporary(a, history);
    const stage = try childPath(a, slot, "store");
    var retain = false;
    defer {
        if (!retain) cwd.deleteTree(io, slot) catch {};
    }

    // Start from pristine sources on every full install, including local
    // dependencies whose patches have already been applied in the live tree.
    if (filter.len != 0 or options.remove_root != null) {
        try runCmd(io, &.{ "cp", "-R", "-P", "--", live, stage }, .inherit);
    } else {
        lf.clearRequesters();
        try cwd.createDirPath(io, stage);
        if (lstatFileTypeZ(live ++ "/runtime") == std.c.S.IFLNK)
            try runCmd(io, &.{ "cp", "-P", "--", live ++ "/runtime", stage }, .inherit);
    }
    var opts = options;
    opts.store_root = stage;
    opts.enforce_approval = true;
    opts.defer_wiring = true;
    const count = if (options.remove_root) |name|
        try pruneStore(a, io, lf, m.name, &.{name}, stage)
    else
        try installManifestDeps(allocator, io, m, lf, filter, endpoint, opts);
    if (filter.len == 0) {
        lf.pruneUnvisited();
    } else if (options.remove_root == null) {
        _ = try pruneStore(a, io, lf, m.name, &.{}, stage);
    }
    try runtimeLibraries(allocator, stage, lf, io);
    try verifyGeneration(allocator, stage, lf);

    if (options.request) |request| {
        try approval.check(allocator, io, request.digest orelse return error.NoMatchingBuild, true);
        return count;
    }

    // Attribute using physical paths, then serialize stable logical paths only.
    for (lf.entries.items) |*e| {
        const physical = try std.fmt.allocPrint(allocator, "{s}/{s}/{s}", .{ stage, e.kind.storeSubdir(), e.name });
        allocator.free(e.install_path);
        e.install_path = physical;
    }
    const notices = try lf.generateNotices(a, io, m.name, m.version);
    try activation.writeFileDurable(a, io, try childPath(a, stage, "THIRD_PARTY_NOTICES.md"), notices);
    for (lf.entries.items) |*e| {
        const logical = try std.fmt.allocPrint(allocator, "{s}/{s}/{s}", .{ live, e.kind.storeSubdir(), e.name });
        allocator.free(e.install_path);
        e.install_path = logical;
    }
    // A filtered operation can still cover the entire active project.
    const no_extra_roots = for (lf.entries.items) |*entry| {
        if (!entry.hasRequester(m.name)) continue;
        const root = m.findDepConst(entry.name) orelse break false;
        if (!root.matchesEndpoint(endpoint)) break false;
    } else true;
    const complete = no_extra_roots and for (m.deps.items) |*d| {
        if (!d.matchesEndpoint(endpoint)) continue;
        const e = lf.findEntry(d.name) orelse break false;
        const request = e.request_sha256 orelse break false;
        if (!std.mem.eql(u8, &request, &try requestDigest(a, d, endpoint, options))) break false;
        if (!e.hasRequester(m.name) or e.kind != d.kind or e.source != d.source) break false;
    } else true;
    lf.resolution = if (complete)
        try lf.fingerprintOrder(m, endpoint, options.device, options.run_builds, options.recipe_digest, options.sort_lists)
    else
        null;
    if (options.expected_fingerprint) |expected| {
        if (lf.resolution == null or !std.mem.eql(u8, &expected, &lf.resolution.?))
            return error.FrozenResolutionMismatch;
    }
    const lock = try lf.serialize(a);
    try activation.writeFileDurable(a, io, try childPath(a, stage, ".qpk-lock"), lock);
    try activation.writeFileDurable(a, io, try childPath(a, stage, ".qpk-previous"), std.fs.path.basename(slot));
    var prior_lock_path: ?[]const u8 = null;
    if (old) |bytes| {
        const slot_lock = try childPath(a, slot, "lock");
        try activation.writeFileDurable(a, io, slot_lock, bytes);
        const hash = try sha256Path(allocator, live);
        try activation.writeFileDurable(a, io, try childPath(a, slot, "digest"), &hash);
        prior_lock_path = slot_lock;
    }
    try checkpoint("crash:staged");
    const next_epoch = current_epoch + 1;
    if (options.expected_fingerprint != null) {
        // Frozen CI only publishes the verified store. Preserve the existing
        // lock bytes, metadata and inode, even for a cold installation.
        if (!std.mem.eql(u8, old orelse return error.MissingLock, lock)) return error.FrozenResolutionMismatch;
        try activation.exchangeDurable(a, stage, live);
        try activation.writeEpochDurable(a, io, history, next_epoch);
        retain = true;
        return count;
    }
    publish(a, io, stage, lock, prior_lock_path, next_epoch) catch |err| {
        retain = err == error.RecoveryRequired;
        return err;
    };
    retain = true;
    return count;
}

pub fn rollback(allocator: Allocator, io: std.Io) !void {
    var scratch = std.heap.ArenaAllocator.init(allocator);
    defer scratch.deinit();
    const a = scratch.allocator();
    const fd = try activation.acquire(".");
    defer _ = std.c.close(fd);
    try recover(a, io);
    const current_epoch = try activation.readEpoch(a, io, history);
    const id = try readSmall(a, io, live ++ "/.qpk-previous");
    if (!manifest.isSafeName(id) or !std.mem.startsWith(u8, id, "qpk-")) return error.PathEscape;
    const slot = try childPath(a, history, id);
    const stage = try childPath(a, slot, "store");
    if (lstatFileTypeZ(history) != std.c.S.IFDIR or lstatFileTypeZ(slot.ptr) != std.c.S.IFDIR or
        lstatFileTypeZ(stage.ptr) != std.c.S.IFDIR) return error.PathEscape;
    const bytes = readSmall(a, io, try childPath(a, slot, "lock")) catch return error.NoPreviousInstallation;
    const digest = try readSmall(a, io, try childPath(a, slot, "digest"));
    const actual = try sha256Path(allocator, stage);
    if (!std.mem.eql(u8, digest, &actual)) return error.HashMismatch;
    const lf = try manifest.Lockfile.parseFromYaml(a, bytes);
    try verifyGeneration(allocator, stage, &lf);
    try runtimeLibraries(allocator, stage, &lf, null);
    try publish(a, io, stage, bytes, try childPath(a, stage, ".qpk-lock"), current_epoch + 1);
}
