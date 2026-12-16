const std = @import("std");
const manifest = @import("manifest.zig");
const patcher = @import("patcher.zig");
const fetcher = @import("fetcher.zig");
const eq = std.mem.eql;

fn capture(a: std.mem.Allocator, io: std.Io, name: []const u8, target: []const u8, path: []const u8) !void {
    const cwd = std.Io.Dir.cwd();
    const bytes = try cwd.readFileAlloc(io, manifest.LOCK_FILE, a, .limited(4 * 1024 * 1024));
    defer a.free(bytes);
    var lock = try manifest.Lockfile.parseFromYaml(a, bytes);
    defer lock.deinit();
    const entry = lock.findEntry(name) orelse return error.InstallDependencyFirst;
    if (!std.mem.startsWith(u8, entry.install_path, manifest.STORE_DIR ++ "/")) return error.InvalidPath;
    const source = try std.fs.path.join(a, &.{ entry.install_path, target });
    defer a.free(source);
    try patcher.validateTargetContained(a, ".", source);
    const hash = try fetcher.sha256Path(a, entry.install_path);
    if (!std.ascii.eqlIgnoreCase(entry.sha256, &hash)) return error.ModifiedInstallation;
    const content = try cwd.readFileAlloc(io, source, a, .limited(16 * 1024 * 1024));
    defer a.free(content);
    try cwd.createDirPath(io, path[0..std.mem.lastIndexOfScalar(u8, path, '/').?]);
    const f = try cwd.createFile(io, path, .{ .exclusive = true });
    defer f.close(io);
    errdefer cwd.deleteFile(io, path) catch {};
    try f.writeStreamingAll(io, content);
}

// Returns true only for manifest mutations. Neither the store nor upstream is edited.
pub fn run(a: std.mem.Allocator, io: std.Io, m: *manifest.Manifest, args: []const []const u8) !bool {
    if (args.len < 2 or !manifest.isSafeName(args[1])) return error.InvalidArgs;
    const op = args[0];
    const name = args[1];
    const dep = m.findDep(name) orelse return error.UnknownDependency;
    const refs = &dep.patches;
    if (eq(u8, op, "list") and args.len == 2) {
        for (refs.items) |ref| std.debug.print("{s} -> {s}\n", .{ ref.path, ref.replace orelse "unified diff" });
        return false;
    }
    const edit = eq(u8, op, "edit");
    const remove = eq(u8, op, "remove");
    if (!edit and !remove and !eq(u8, op, "add")) return error.InvalidArgs;
    if (args.len != 3 or !patcher.isSafePatchTargetRel(args[2])) return error.InvalidArgs;
    const path = if (edit) try std.fmt.allocPrint(a, "patches/{s}/{s}", .{ name, args[2] }) else try a.dupe(u8, args[2]);
    defer a.free(path);
    for (refs.items, 0..) |ref, i| {
        if (!eq(u8, ref.path, path)) continue;
        if (remove) {
            var old = refs.orderedRemove(i);
            old.deinit(a);
            return true;
        }
        std.debug.print("Patch already registered at {s}. Edit it and run qpk install {s}\n", .{ path, name });
        return false;
    }
    if (remove) return error.UnknownPatch;
    try patcher.validateTargetContained(a, ".", path);
    if (edit) {
        try capture(a, io, name, args[2], path);
        std.debug.print("Edit {s}, then run qpk install {s}\n", .{ path, name });
    } else {
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        file.close(io);
    }
    const owned = try a.dupe(u8, path);
    errdefer a.free(owned);
    const replacement = if (edit) try a.dupe(u8, args[2]) else null;
    errdefer if (replacement) |r| a.free(r);
    try refs.append(a, .{ .path = owned, .replace = replacement });
    return true;
}
