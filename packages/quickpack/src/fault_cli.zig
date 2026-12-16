//! Only this test executable has fault injection. Production uses main.zig.
const std = @import("std");
pub const main = @import("main.zig").main;

pub fn inject(point: []const u8) !void {
    const value = std.c.getenv("QPK_TEST_FAILPOINT") orelse return;
    if (!std.mem.eql(u8, std.mem.span(value), point)) return;
    if (std.mem.startsWith(u8, point, "crash:")) std.process.exit(86);
    if (std.mem.startsWith(u8, point, "pause:")) {
        if (std.c.getenv("QPK_TEST_PAUSE_READY")) |ready| {
            const fd = std.posix.openatZ(std.posix.AT.FDCWD, ready, .{
                .ACCMODE = .WRONLY,
                .CREAT = true,
                .TRUNC = true,
                .CLOEXEC = true,
            }, 0o600) catch return error.IoFailed;
            _ = std.c.close(fd);
        }
        if (std.c.getenv("QPK_TEST_PAUSE_GATE")) |gate| {
            const gfd = std.posix.openatZ(std.posix.AT.FDCWD, gate, .{
                .ACCMODE = .RDONLY,
                .CLOEXEC = true,
            }, 0) catch return error.IoFailed;
            defer _ = std.c.close(gfd);
            var byte: [1]u8 = undefined;
            _ = std.posix.read(gfd, &byte) catch return error.IoFailed;
        }
        return;
    }
    return error.NoSpaceLeft;
}
