const std = @import("std");

test "3090 recipe is exact, bounded and covers tails" {
    const formula = "128:32,512:64,2048:128,max:256";
    for ([_]u32{ 1, 128, 129, 512, 513, 2048, 2049, 4096 }, [_]u32{ 32, 32, 64, 64, 128, 128, 256, 256 }) |width, expected| {
        try std.testing.expectEqual(expected, try threads("NVIDIA GeForce RTX 3090", width, formula));
    }
    try std.testing.expectEqual(256, try threads("NVIDIA GeForce RTX 3090 Ti", 1, formula));
    try std.testing.expectEqual(256, try threads("NVIDIA GeForce RTX 3090", 1, null));
    for ([_][]const u8{ "max:33", "max:0", "max:512", "8:32", "max:32,4:64", "4:32,3:64,max:128" }) |bad| {
        try std.testing.expectError(error.InvalidShape, threads("NVIDIA GeForce RTX 3090", 1, bad));
    }
}

pub fn threads(chip: []const u8, width: u32, formula: ?[]const u8) error{InvalidShape}!u32 {
    if (!std.mem.eql(u8, chip, "NVIDIA GeForce RTX 3090")) return 256;
    var parts = std.mem.splitScalar(u8, formula orelse return 256, ',');
    var previous: u32 = 0;
    var selected: ?u32 = null;
    var complete = false;
    while (parts.next()) |part| {
        if (complete) return error.InvalidShape;
        const colon = std.mem.indexOfScalar(u8, part, ':') orelse return error.InvalidShape;
        complete = std.mem.eql(u8, part[0..colon], "max");
        const limit = if (complete) std.math.maxInt(u32) else std.fmt.parseInt(u32, part[0..colon], 10) catch return error.InvalidShape;
        if (limit <= previous) return error.InvalidShape;
        previous = limit;
        const count = std.fmt.parseInt(u32, part[colon + 1 ..], 10) catch return error.InvalidShape;
        if (count < 32 or count > 256 or count % 32 != 0) return error.InvalidShape;
        if (selected == null and width <= limit) selected = count;
    }
    if (!complete) return error.InvalidShape;
    return selected orelse error.InvalidShape;
}
