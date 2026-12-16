//! Build permits are local to this user and project. Never accept permits from
//! a downloaded lockfile, manifest or package.
const std = @import("std");
const Sha = std.crypto.hash.sha2.Sha256;
const Allocator = std.mem.Allocator;

pub const Request = struct {
    name: []const u8,
    digest: ?[64]u8 = null,
};

fn field(h: *Sha, bytes: []const u8) void {
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, bytes.len, .little);
    h.update(&len);
    h.update(bytes);
}

pub fn buildPath() []const u8 {
    return if (std.c.getenv("PATH")) |path| std.mem.span(path) else "/usr/bin:/bin";
}

pub fn digest(project: []const u8, name: []const u8, command: []const u8, source: []const u8, prepared: []const u8, identity: []const u8, endpoint: []const u8, device: ?[]const u8, recipes: []const u8, overlay: anytype, recipe_env: anytype, patches: anytype) [64]u8 {
    var hash = Sha.init(.{});
    for ([_][]const u8{ "qpk-build-v2", buildPath(), project, name, command, source, prepared, identity, endpoint, device orelse "", recipes }) |v| field(&hash, v);
    for (patches) |patch| {
        field(&hash, patch.path);
        field(&hash, patch.sha256);
    }
    if (overlay) |ov| {
        var it = ov.env.iterator();
        while (it.next()) |kv| {
            field(&hash, kv.key_ptr.*);
            field(&hash, kv.value_ptr.*);
        }
    }
    field(&hash, "recipe-env");
    if (recipe_env) |env| {
        var it = env.iterator();
        while (it.next()) |kv| {
            field(&hash, kv.key_ptr.*);
            field(&hash, kv.value_ptr.*);
        }
    }
    var raw: [32]u8 = undefined;
    hash.final(&raw);
    return std.fmt.bytesToHex(raw, .lower);
}

pub fn check(a: Allocator, io: std.Io, token: [64]u8, grant: bool) !void {
    const home = try @import("runtime.zig").quickpackHome(a);
    defer a.free(home);
    if (!std.fs.path.isAbsolute(home)) return error.InvalidHome;
    const dir = try std.fmt.allocPrint(a, "{s}/approvals", .{home});
    defer a.free(dir);
    const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ dir, &token });
    defer a.free(path);
    const cwd = std.Io.Dir.cwd();
    if (grant) {
        try cwd.createDirPath(io, dir);
        const file = cwd.createFile(io, path, .{ .exclusive = true }) catch |err| switch (err) {
            error.PathAlreadyExists => null,
            else => return err,
        };
        if (file) |f| {
            defer f.close(io);
            try f.writeStreamingAll(io, &token);
        }
    }
    const got = try cwd.readFileAlloc(io, path, a, .limited(65));
    defer a.free(got);
    if (!std.mem.eql(u8, got, &token)) return error.InvalidPermit;
}
