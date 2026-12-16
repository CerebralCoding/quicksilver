// Preserve operand order in a Lean algebra with fields add/sub/mul/div.
// The adapter controls conversion of leaves, calls and typed casts.
const std = @import("std");
pub fn arithmetic(allocator: std.mem.Allocator, node: anytype, comptime lower: anytype) ![]const u8 {
    const special = std.mem.eql(u8, node.kind, "CXXOperatorCallExpr");
    if (!special and !std.mem.eql(u8, node.kind, "BinaryOperator")) return error.UnsupportedNode;
    const start: usize = @intFromBool(special);
    if (node.children.len != start + 2) return error.Arity;
    const args = node.children[start..];
    const sym = if (special) node.children[0].name else node.op;
    for ([_][3][]const u8{ .{ "+", "operator+", "add" }, .{ "-", "operator-", "sub" }, .{ "*", "operator*", "mul" }, .{ "/", "operator/", "div" } }) |p| {
        if (std.mem.eql(u8, sym, p[0]) or std.mem.eql(u8, sym, p[1]))
            return std.fmt.allocPrint(allocator, "(op.{s} {s} {s})", .{ p[2], lower(args[0]), lower(args[1]) });
    }
    return error.UnsupportedOperator;
}
