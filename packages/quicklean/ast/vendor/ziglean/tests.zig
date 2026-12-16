const std = @import("std");
const Ast = std.zig.Ast;
const predicate = @import("root.zig").predicate;
var tree: Ast = undefined;
fn atom(n: Ast.Node.Index) ![]const u8 {
    if (tree.nodeTag(n) != .identifier) return error.UnknownAtom;
    return tree.getNodeSource(n);
}
test "Boolean precedence and a rejected atomic call" {
    const a = std.testing.allocator;
    tree = try Ast.parse(a, "const x = a and (b or c); const y = call();", .{});
    defer tree.deinit(a);
    try std.testing.expectEqual(0, tree.errors.len);
    const decls = tree.rootDecls();
    const x = tree.fullVarDecl(decls[0]).?.ast.init_node.unwrap().?;
    const y = tree.fullVarDecl(decls[1]).?.ast.init_node.unwrap().?;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const term = try predicate(arena.allocator(), &tree, x, atom);
    try std.testing.expectEqualStrings("(a && (b || c))", term);
    try std.testing.expectError(error.UnknownAtom, predicate(arena.allocator(), &tree, y, atom));
}
