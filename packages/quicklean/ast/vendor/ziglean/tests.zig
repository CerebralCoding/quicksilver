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
    tree = try Ast.parse(a, "const x = a and (b or c); const y = call(); const z = a or b and c;", .{});
    defer tree.deinit(a);
    try std.testing.expectEqual(0, tree.errors.len);
    const decls = tree.rootDecls();
    const x = tree.fullVarDecl(decls[0]).?.ast.init_node.unwrap().?;
    const y = tree.fullVarDecl(decls[1]).?.ast.init_node.unwrap().?;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const term = try predicate(arena.allocator(), &tree, x, atom);
    try std.testing.expectEqualStrings("(a && (b || c))", term);
    const third = tree.fullVarDecl(decls[2]).?.ast.init_node.unwrap().?;
    try std.testing.expectEqualStrings("(a || (b && c))", try predicate(arena.allocator(), &tree, third, atom));
    try std.testing.expectError(error.UnknownAtom, predicate(arena.allocator(), &tree, y, atom));
}

const z = @import("root.zig");
const expect = std.testing.expectError;
test "single return, ordered arithmetic and unsupported operators" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try expect(error.InvalidZig, z.parse(a, "const = ;"));
    tree = try z.parse(a,
        \\pub fn calc() f32 { return (a + b) * (c - d) / e; }
        \\fn wrap() u8 { return x +% y; }
        \\fn sat() u8 { return x *| y; }
        \\fn extra() u8 { const v = a; return v; }
        \\fn empty() void { return; }
        \\fn dup() void {} fn dup() void {}
        \\fn local() void { const x = 1; const x = 2; }
    );
    const root = try z.singleReturn(&tree, "calc");
    try std.testing.expectEqualStrings("(op.div (op.mul (op.add a b) (op.sub c d)) e)", try z.arithmetic(a, &tree, root, atom));
    const pair = try z.binary(&tree, root, "/");
    try std.testing.expectEqualStrings("e", try z.spelling(a, &tree, pair[1]));
    try expect(error.UnsupportedOperator, z.binary(&tree, pair[1], "+"));
    try expect(error.UnexpectedOperator, z.binary(&tree, root, "*"));
    try expect(error.ExpectedInteger, z.number(&tree, root));
    for ([_][]const u8{ "wrap", "sat" }) |name| try expect(error.UnsupportedOperator, z.arithmetic(a, &tree, try z.singleReturn(&tree, name), atom));
    try expect(error.ExpectedSingleReturn, z.singleReturn(&tree, "extra"));
    try expect(error.ExpectedSingleReturn, z.singleReturn(&tree, "empty"));
    try expect(error.MissingFunction, z.singleReturn(&tree, "absent"));
    try expect(error.AmbiguousFunction, z.singleReturn(&tree, "dup"));
    try expect(error.DuplicateBinding, z.initializer(&tree, try z.function(&tree, "local"), "x"));
}

test "guard traversal, holes, ordered literals and shape errors" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    tree = try z.parse(a, "fn ok() bool { const ns = [_]u8{1,2}; if (a) { if (b) {return true;} } return false; }");
    const f = try z.function(&tree, "ok");
    var out = std.Io.Writer.Allocating.init(a);
    var holes: [1]z.Id = undefined;
    try z.emitGuards(a, &tree, f, &out.writer, &.{"ok (a b"}, &holes, atom);
    try std.testing.expectEqualStrings("fnok()bool{constns=[_]u8{1,2};if(a){if(?){returntrue;}}returnfalse;}", try z.skeleton(a, &tree, f, &holes));
    try z.emitNumbers(&tree, try z.initializer(&tree, f, "ns"), &out.writer, "ns");
    try std.testing.expectEqualStrings("def ok (a b : Bool) : Bool := (a && b)\ndef ns : List Nat := [1, 2]\n", out.written());
    try expect(error.MissingInitializer, z.initializer(&tree, f, "absent"));
    try expect(error.ExpectedArray, z.emitNumbers(&tree, holes[0], &out.writer, "bad"));
    try expect(error.GuardCount, z.emitGuards(a, &tree, f, &out.writer, &.{}, &holes, atom));
    try expect(error.UnexpectedGuard, z.emitGuards(a, &tree, f, &out.writer, &.{}, &.{}, atom));
}

test "single argument calls validate the complete callee" {
    const a = std.testing.allocator;
    tree = try z.parse(a, "fn f() f32 { return types.cast(x); } fn g() f32 { return types.cast(x,y); }");
    defer tree.deinit(a);
    const call = try z.singleReturn(&tree, "f");
    const value = try z.unaryArgument(a, &tree, call, "types.cast");
    try std.testing.expectEqualStrings("x", tree.getNodeSource(value));
    try expect(error.WrongCallee, z.unaryArgument(a, &tree, call, "cast"));
    try expect(error.ExpectedCall, z.unaryArgument(a, &tree, value, "types.cast"));
    try expect(error.Arity, z.unaryArgument(a, &tree, try z.singleReturn(&tree, "g"), "types.cast"));
}
