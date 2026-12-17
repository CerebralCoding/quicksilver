//! Collect project history only. Mutators and pin writers take the project
//! writer lock. A reader may lease a slot or its store with acquireShared.
//! Store locks follow the directory inode across atomic exchanges.
const std = @import("std");
const activation = @import("activation.zig");
const Allocator = std.mem.Allocator;
const history = ".qpk-history";
const live = ".quickpack";

pub const Report = struct {
    eligible: usize = 0,
    removed: usize = 0,
    kept: usize = 0,
};

const Slot = struct {
    path: [:0]const u8,
    parent: ?[]const u8,
    keep: bool,
};

const Slots = std.StringArrayHashMapUnmanaged(Slot);

fn validId(id: []const u8) bool {
    if (id.len != 10 or !std.mem.startsWith(u8, id, "qpk-")) return false;
    for (id[4..]) |c| if (!std.ascii.isAlphanumeric(c)) return false;
    return true;
}

fn child(a: Allocator, dir: []const u8, name: []const u8) ![:0]u8 {
    return std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir, name }, 0);
}

fn kind(io: std.Io, path: []const u8) !?std.Io.File.Kind {
    const stat = std.Io.Dir.cwd().statFile(io, path, .{ .follow_symlinks = false }) catch |err| switch (err) {
        error.FileNotFound => return null,
        else => return err,
    };
    return stat.kind;
}

fn previous(a: Allocator, io: std.Io, store: []const u8) !?[]const u8 {
    const path = try child(a, store, ".qpk-previous");
    const ty = try kind(io, path) orelse return null;
    if (ty != .file) return error.InvalidHistory;
    const id = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(128));
    if (!validId(id)) return error.InvalidHistory;
    return id;
}

fn protect(slots: *Slots, start: ?[]const u8) !void {
    var next = start;
    while (next) |id| {
        const slot = slots.getPtr(id) orelse return error.BrokenHistory;
        if (slot.keep) return;
        slot.keep = true;
        next = slot.parent;
    }
}

const Locks = struct {
    fds: std.ArrayListUnmanaged(c_int) = .empty,

    fn reserve(self: *Locks, a: Allocator, path: [:0]const u8) !bool {
        const fd = activation.acquireExclusive(path) catch |err| switch (err) {
            error.InstallBusy => return false,
            else => return err,
        };
        errdefer activation.release(fd);
        try self.fds.append(a, fd);
        return true;
    }
};

// A slot with unknown metadata, a pin, or an incomplete staging tree is
// retained. Only published snapshots have an embedded lock. After rollback
// the displaced store can point to its own slot, so reachability starts
// exclusively from real roots, never from every predecessor reference.
fn inspect(a: Allocator, io: std.Io, path: [:0]const u8) !Slot {
    var slot = Slot{ .path = path, .parent = null, .keep = true };
    const store = try child(a, path, "store");
    if (try kind(io, store) != .directory) return slot;
    slot.parent = try previous(a, io, store);
    if (try kind(io, try child(a, store, ".qpk-lock")) != .file) return slot;
    if (try kind(io, try child(a, store, ".pin")) != null) return slot;
    var dir = try std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true });
    defer dir.close(io);
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (std.mem.eql(u8, entry.name, "store")) continue;
        if (entry.kind != .file or (!std.mem.eql(u8, entry.name, "lock") and
            !std.mem.eql(u8, entry.name, "digest"))) return slot;
    }
    slot.keep = false;
    return slot;
}

pub fn collect(allocator: Allocator, io: std.Io, dry_run: bool) !Report {
    const writer = try activation.acquireExclusive(".");
    defer activation.release(writer);
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var locks = Locks{};
    defer {
        for (locks.fds.items) |fd| activation.release(fd);
    }
    const ty = try kind(io, history) orelse return .{};
    if (ty != .directory) return error.InvalidHistory;
    if (try kind(io, history ++ "/pending") != null or try kind(io, history ++ "/journal") != null) return error.RecoveryRequired;
    // No active pointer, no safe basis for deleting history.
    if (try kind(io, live) != .directory) return error.MissingActiveStore;
    const head = try previous(a, io, live) orelse return error.MissingActiveGeneration;
    var slots: Slots = .empty;
    var dir = try std.Io.Dir.cwd().openDir(io, history, .{ .iterate = true });
    defer dir.close(io);
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .directory or !validId(entry.name)) continue;
        const id = try a.dupe(u8, entry.name);
        const path = try child(a, history, id);
        try slots.put(a, id, try inspect(a, io, path));
    }
    // Complete all checks and mark every protected chain before unlinking.
    try protect(&slots, head);
    var roots = slots.iterator();
    while (roots.next()) |entry| {
        if (entry.value_ptr.keep) try protect(&slots, entry.value_ptr.parent);
    }
    // Long active chains need no per-slot descriptors. Hold locks only on
    // candidate paths through the sweep. A busy inode roots its entire chain.
    var candidates = slots.iterator();
    while (candidates.next()) |entry| {
        const slot = entry.value_ptr.*;
        if (slot.keep) continue;
        const store = try child(a, slot.path, "store");
        if (!try locks.reserve(a, slot.path) or !try locks.reserve(a, store)) {
            try protect(&slots, entry.key_ptr.*);
        }
    }
    var report = Report{};
    var sweep = slots.iterator();
    while (sweep.next()) |entry| {
        const slot = entry.value_ptr.*;
        if (slot.keep) {
            report.kept += 1;
            continue;
        }
        report.eligible += 1;
        if (!dry_run) {
            try std.Io.Dir.cwd().deleteTree(io, slot.path);
            report.removed += 1;
        }
        std.debug.print("qpk gc: {s} {s}\n", .{ if (dry_run) "would remove" else "removed", slot.path });
    }
    return report;
}
