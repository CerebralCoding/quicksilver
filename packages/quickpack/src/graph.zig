//! Read only the project lock. Expand each node once, preserving all incoming
//! edges even for diamonds and cycles.
const std = @import("std");
const manifest = @import("manifest.zig");

fn matches(slot: []const u8, name: []const u8) bool {
    return std.mem.eql(u8, slot, name) or
        (std.mem.startsWith(u8, slot, name) and std.mem.startsWith(u8, slot[name.len..], "__qpk_"));
}

pub fn run(a: std.mem.Allocator, io: std.Io, cmd: []const u8, args: []const []const u8) !void {
    const tree = std.mem.eql(u8, cmd, "tree");
    const path = std.mem.eql(u8, cmd, "path");
    if ((tree and args.len != 0) or (!tree and args.len != 1 and !(path and args.len == 3 and std.mem.eql(u8, args[1], "--from")))) return error.InvalidArgs;
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, manifest.LOCK_FILE, a, .limited(4 * 1024 * 1024));
    defer a.free(bytes);
    var lf = try manifest.Lockfile.parseFromYaml(a, bytes);
    defer lf.deinit();
    var pending: std.StringArrayHashMapUnmanaged(void) = .empty;
    defer pending.deinit(a);
    for (lf.entries.items) |*e| {
        if (!tree and !matches(e.name, args[0])) continue;
        if (path and args.len == 3 and !e.hasRequester(args[2])) continue;
        try pending.put(a,e.name,{});
    }
    if (!tree and pending.count()==0) return error.UnknownDependency;
    if (path and pending.count()!=1) {
        std.debug.print("Several versions installed. Use qpk path {s} --from <parent>\n",.{args[0]});
        return error.AmbiguousDependency;
    }
    var i: usize = 0;
    while (i < pending.count()) : (i+=1) {
        const name = pending.keys()[i];
        const e = lf.findEntry(name) orelse continue;
        if (!manifest.isSafeRelPath(e.install_path) or !std.mem.startsWith(u8,e.install_path,manifest.STORE_DIR ++ "/")) return error.InvalidPath;
        if (path) {
            try std.Io.File.stdout().writeStreamingAll(io,e.install_path);
            try std.Io.File.stdout().writeStreamingAll(io,"\n");
            return;
        }
        for (e.required_by.items) |parent| {
            const origin = if (e.source == .path) " [local snapshot]" else "";
            const line = try std.fmt.allocPrint(a, "{s} -> {s}@{s}  {s}{s}\n", .{
                parent, e.name, e.version orelse "unversioned", e.install_path, origin,
            });
            defer a.free(line);
            try std.Io.File.stdout().writeStreamingAll(io,line);
            if (!tree) try pending.put(a,parent,{});
        }
    }
}
