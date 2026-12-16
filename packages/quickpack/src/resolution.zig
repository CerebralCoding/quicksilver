//! Validate frozen inputs before choosing local reuse or transactional materialization.
const std = @import("std");
const manifest = @import("manifest.zig");
const fetcher = @import("fetcher.zig");
const Allocator = std.mem.Allocator;

pub fn load(a: Allocator, io: std.Io, required: bool) !manifest.Lockfile {
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, manifest.LOCK_FILE, a, .limited(4 * 1024 * 1024)) catch |err| {
        if (err == error.FileNotFound and !required) return manifest.Lockfile.init(a);
        std.debug.print("qpk: cannot read quickpack.lock ({s})\n", .{@errorName(err)});
        return err;
    };
    defer a.free(bytes);
    return manifest.Lockfile.parseFromYaml(a, bytes);
}

pub fn prepare(m: *manifest.Manifest, env: []const u8, cli: []const []const u8) ![32]u8 {
    std.mem.sort(manifest.DepSpec, m.deps.items, {}, struct {
        fn less(_: void, lhs: manifest.DepSpec, rhs: manifest.DepSpec) bool {
            return std.mem.lessThan(u8, lhs.name, rhs.name);
        }
    }.less);
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    var paths = std.mem.tokenizeAny(u8, env, ":,");
    while (paths.next()) |raw| {
        const path = std.mem.trim(u8, raw, " \t\r\n");
        if (path.len != 0) hash.update(&(try fetcher.sha256File(m.allocator, path)));
    }
    for (cli) |path| {
        if (path.len != 0) hash.update(&(try fetcher.sha256File(m.allocator, path)));
    }
    for (m.deps.items, 0..) |d, i| {
        if (i > 0 and std.mem.eql(u8, d.name, m.deps.items[i - 1].name)) return error.DuplicateDependency;
        if (d.adapter_recipe) |path| hash.update(&(try fetcher.sha256File(m.allocator, path)));
    }
    var digest: [32]u8 = undefined;
    hash.final(&digest);
    return digest;
}

// Walk reverse edges breadth-first. The first route to the project is
// shortest, and a visited slot cannot pull us around a cycle.
fn report(lf: *const manifest.Lockfile, entry: *const manifest.LockEntry, project: []const u8) !void {
    const a = lf.allocator;
    var queue: std.StringArrayHashMapUnmanaged(usize) = .empty;
    defer queue.deinit(a);
    try queue.put(a, entry.name, 0);
    var i: usize = 0;
    while (i < queue.count()) : (i += 1) {
        const node = lf.findEntry(queue.keys()[i]) orelse continue;
        for (node.required_by.items) |parent| {
            if (std.mem.eql(u8, project, parent)) {
                std.debug.print("{s}", .{project});
                var at = i;
                while (true) {
                    std.debug.print(" -> {s}", .{queue.keys()[at]});
                    if (at == 0) return;
                    at = queue.values()[at];
                }
            }
            if (!queue.contains(parent)) try queue.put(a, parent, i);
        }
    }
    std.debug.print("{s} (unreachable from {s})", .{entry.name, project});
}

pub const Replay = enum { warm, stage };

/// Only absence permits a cold install. Check every remaining object and patch
/// before allowing the caller to stage anything, even after the first miss.
pub fn preflight(
    io: std.Io,
    lf: *const manifest.Lockfile,
    m: *const manifest.Manifest,
    endpoint: []const u8,
    expected: [64]u8,
    offline: bool,
) !Replay {
    const locked = lf.resolution orelse {
        std.debug.print("qpk: run a full qpk install to migrate the v1 lock\n", .{});
        return error.LegacyLockfile;
    };
    if (!std.mem.eql(u8, &locked, &expected)) return error.ResolutionDrift;
    // A filtered update may have materialized only a subset of the roots.
    for (m.deps.items) |*dep| {
        if (!dep.matchesEndpoint(endpoint)) continue;
        const entry = lf.findEntry(dep.name) orelse return error.IncompleteLockfile;
        if (entry.kind != dep.kind or entry.source != dep.source or !entry.hasRequester(m.name))
            return error.ResolutionDrift;
    }
    var replay: Replay = .warm;
    for (lf.entries.items) |*e| {
        const path = try std.fmt.allocPrint(lf.allocator, "{s}/{s}/{s}", .{ manifest.STORE_DIR, e.kind.storeSubdir(), e.name });
        defer lf.allocator.free(path);
        if (!std.mem.eql(u8, path, e.install_path)) return error.InvalidLockfile;
        for (e.patches.items) |patch| {
            const actual = fetcher.sha256File(lf.allocator, patch.path) catch {
                std.debug.print("qpk: unavailable patch {s} sha256={s} for ", .{ patch.path, patch.sha256 });
                try report(lf, e, m.name);
                std.debug.print("\n", .{});
                return error.PatchMissing;
            };
            if (!std.ascii.eqlIgnoreCase(&actual, patch.sha256)) return error.PatchDrift;
        }
        _ = std.Io.Dir.cwd().statFile(io, path, .{}) catch |err| {
            if (err != error.FileNotFound) return err;
            if (offline) {
                std.debug.print("qpk: unavailable object sha256={s} for ", .{e.sha256});
                try report(lf, e, m.name);
                std.debug.print("\n", .{});
                return error.StoreMiss;
            }
            replay = .stage;
            continue;
        };
        const got = try fetcher.sha256Path(lf.allocator, path);
        if (!std.ascii.eqlIgnoreCase(&got, e.sha256)) return error.HashMismatch;
    }
    return replay;
}
