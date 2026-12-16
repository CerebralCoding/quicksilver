// Translate Zig Boolean structure, leaving atomic predicates to the caller.
const std = @import("std");
const Ast = std.zig.Ast;
pub fn predicate(allocator: std.mem.Allocator, tree: *const Ast, n: Ast.Node.Index, comptime atom: anytype) ![]const u8 {
    return switch (tree.nodeTag(n)) {
        .grouped_expression => predicate(allocator, tree, tree.nodeData(n).node_and_token[0], atom),
        .bool_and, .bool_or => blk: {
            const pair = tree.nodeData(n).node_and_node;
            const op: []const u8 = if (tree.nodeTag(n) == .bool_and) "&&" else "||";
            break :blk std.fmt.allocPrint(allocator, "({s} {s} {s})", .{
                try predicate(allocator, tree, pair[0], atom), op, try predicate(allocator, tree, pair[1], atom),
            });
        },
        else => atom(n),
    };
}
