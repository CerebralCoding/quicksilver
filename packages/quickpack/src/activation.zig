//! Project writer exclusion and same-filesystem atomic publication on Darwin/Linux.
const std = @import("std");
const builtin = @import("builtin");

extern "c" fn flock(fd: c_int, operation: c_int) c_int;
extern "c" fn rename(from: [*:0]const u8, to: [*:0]const u8) c_int;
extern "c" fn renamex_np(from: [*:0]const u8, to: [*:0]const u8, flags: c_uint) c_int;
extern "c" fn mkdtemp(template: [*:0]u8) ?[*:0]u8;
extern "c" fn symlink(target: [*:0]const u8, path: [*:0]const u8) c_int;

pub fn acquire(dir: [:0]const u8) !c_int {
    return acquireExclusive(dir);
}

pub fn acquireExclusive(dir: [:0]const u8) !c_int {
    return acquireMode(dir, 2);
}

/// Hold the project reader lock across path lookup and use. For a longer
/// lease acquire the store directory while still holding the project lock.
pub fn acquireShared(dir: [:0]const u8) !c_int {
    return acquireMode(dir, 1);
}

pub fn release(fd: c_int) void {
    _ = std.c.close(fd);
}

fn acquireMode(dir: [:0]const u8, mode: c_int) !c_int {
    const fd = try std.posix.openatZ(std.posix.AT.FDCWD, dir.ptr, .{
        .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true,
    }, 0);
    errdefer _ = std.c.close(fd);
    if (flock(fd, mode | 4) != 0) return error.InstallBusy;
    return fd;
}

pub fn temporary(a: std.mem.Allocator, parent: []const u8) ![:0]u8 {
    const path = try std.fmt.allocPrintSentinel(a, "{s}/qpk-XXXXXX", .{parent}, 0);
    errdefer a.free(path);
    _ = mkdtemp(path.ptr) orelse return error.StagingFailed;
    return path;
}

pub fn move(from: [:0]const u8, to: [:0]const u8) !void {
    if (rename(from.ptr, to.ptr) != 0) return error.PublishFailed;
}

pub fn exchange(from: [:0]const u8, to: [:0]const u8) !void {
    switch (builtin.os.tag) {
        .macos => if (renamex_np(from.ptr, to.ptr, 2) != 0) return error.SwapFailed,
        .linux => {
            const linux = std.os.linux;
            const cwd: usize = @bitCast(@as(isize, std.posix.AT.FDCWD));
            if (linux.syscall5(.renameat2, cwd, @intFromPtr(from.ptr), cwd, @intFromPtr(to.ptr), 2) != 0)
                return error.SwapFailed;
        },
        else => return error.UnsupportedPlatform,
    }
}

pub fn link(a: std.mem.Allocator, io: std.Io, parent: []const u8, target: []const u8, path: []const u8) !void {
    const tmp = try temporary(a, parent);
    defer a.free(tmp);
    defer std.Io.Dir.cwd().deleteTree(io, tmp) catch {};
    const src = try std.fmt.allocPrintSentinel(a, "{s}/link", .{tmp}, 0);
    defer a.free(src);
    const dst = try a.dupeSentinel(u8, path, 0);
    defer a.free(dst);
    const value = try a.dupeSentinel(u8, target, 0);
    defer a.free(value);
    if (symlink(value.ptr, src.ptr) != 0) return error.LinkFailed;
    try move(src, dst);
}
