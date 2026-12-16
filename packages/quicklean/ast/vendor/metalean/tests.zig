const std = @import("std");
const arithmetic = @import("root.zig").arithmetic;
const Node = struct {
    kind: []const u8 = "DeclRefExpr",
    op: []const u8 = "",
    name: []const u8 = "",
    children: []const Node = &.{},
};
fn leaf(node: Node) []const u8 {
    return node.name;
}
test "ordinary and overloaded arithmetic preserve operand order" {
    const a = std.testing.allocator;
    const args = [_]Node{ .{ .name = "operator-" }, .{ .name = "x" }, .{ .name = "y" } };
    var n = Node{ .kind = "BinaryOperator", .op = "-", .children = args[1..] };
    const term = try arithmetic(a, n, leaf);
    defer a.free(term);
    try std.testing.expectEqualStrings("(op.sub x y)", term);
    n.op = "%";
    try std.testing.expectError(error.UnsupportedOperator, arithmetic(a, n, leaf));
    n.kind = "CXXOperatorCallExpr";
    try std.testing.expectError(error.Arity, arithmetic(a, n, leaf));
    n.children = &args;
    const overloaded = try arithmetic(a, n, leaf);
    defer a.free(overloaded);
    try std.testing.expectEqualStrings(term, overloaded);
}
