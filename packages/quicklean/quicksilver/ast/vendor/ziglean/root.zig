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

pub const Id = Ast.Node.Index;
const S = []const u8;
const Allocator = std.mem.Allocator;
const eq = struct {
    fn f(a: S, b: S) bool {
        return std.mem.eql(u8, a, b);
    }
}.f;

pub fn parse(a: Allocator, source: [:0]const u8) !Ast {
    var tree = try Ast.parse(a, source, .{});
    errdefer tree.deinit(a);
    if (tree.errors.len != 0) return error.InvalidZig;
    return tree;
}

pub fn index(i: usize) Id {
    return @fromBackingInt(@intCast(i));
}

pub fn function(tree: *const Ast, name: S) !Id {
    if (tree.errors.len != 0) return error.InvalidZig;
    var found: ?Id = null;
    for (0..tree.nodes.len) |i| {
        const n = index(i);
        if (tree.nodeTag(n) != .fn_decl) continue;
        var b: [1]Id = undefined;
        const proto = tree.fullFnProto(&b, n).?;
        if (!eq(tree.tokenSlice(proto.name_token orelse continue), name)) continue;
        if (found != null) return error.AmbiguousFunction;
        found = n;
    }
    return found orelse error.MissingFunction;
}

pub fn singleReturn(tree: *const Ast, name: S) !Id {
    const decl = try function(tree, name);
    var buf: [2]Id = undefined;
    const body = tree.nodeData(decl).node_and_node[1];
    const stmts = tree.blockStatements(&buf, body) orelse return error.ExpectedSingleReturn;
    if (stmts.len != 1 or tree.nodeTag(stmts[0]) != .@"return") return error.ExpectedSingleReturn;
    return tree.nodeData(stmts[0]).opt_node.unwrap() orelse error.ExpectedSingleReturn;
}

pub fn inside(tree: *const Ast, n: Id, parent: Id) bool {
    const t = tree.nodeMainToken(n);
    return t >= tree.firstToken(parent) and t <= tree.lastToken(parent);
}

pub fn initializer(tree: *const Ast, parent: Id, name: S) !Id {
    var found: ?Id = null;
    for (0..tree.nodes.len) |i| {
        const n = index(i);
        const decl = tree.fullVarDecl(n) orelse continue;
        if (!inside(tree, n, parent) or !eq(tree.tokenSlice(decl.ast.mut_token + 1), name)) continue;
        if (found != null) return error.DuplicateBinding;
        found = decl.ast.init_node.unwrap() orelse return error.MissingInitializer;
    }
    return found orelse error.MissingInitializer;
}

pub fn skeleton(a: Allocator, tree: *const Ast, scope: Id, holes: []const Id) !S {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(a);
    var t = tree.firstToken(scope);
    tokens: while (t <= tree.lastToken(scope)) : (t += 1) {
        for (holes) |hole| {
            if (t == tree.firstToken(hole)) {
                try buf.append(a, '?');
                t = tree.lastToken(hole);
                continue :tokens;
            }
        }
        try buf.appendSlice(a, tree.tokenSlice(t));
    }
    return buf.toOwnedSlice(a);
}

pub fn spelling(a: Allocator, tree: *const Ast, n: Id) !S {
    return skeleton(a, tree, n, &.{});
}

pub fn number(tree: *const Ast, n: Id) !u32 {
    if (tree.nodeTag(n) != .number_literal) return error.ExpectedInteger;
    return std.fmt.parseInt(u32, tree.tokenSlice(tree.nodeMainToken(n)), 0);
}

pub fn binary(tree: *const Ast, n: Id, op: S) ![2]Id {
    switch (tree.nodeTag(n)) {
        .add, .sub, .mul, .div, .less_or_equal => {},
        else => return error.UnsupportedOperator,
    }
    if (!eq(tree.tokenSlice(tree.nodeMainToken(n)), op)) return error.UnexpectedOperator;
    const pair = tree.nodeData(n).node_and_node;
    return .{ pair[0], pair[1] };
}

pub fn arithmetic(allocator: std.mem.Allocator, tree: *const std.zig.Ast, n: std.zig.Ast.Node.Index, comptime atom: anytype) ![]const u8 {
    const op: S = switch (tree.nodeTag(n)) {
        .grouped_expression => return arithmetic(allocator, tree, tree.nodeData(n).node_and_token[0], atom),
        .add => "add",
        .sub => "sub",
        .mul => "mul",
        .div => "div",
        .add_wrap, .sub_wrap, .mul_wrap, .add_sat, .sub_sat, .mul_sat => return error.UnsupportedOperator,
        else => return atom(n),
    };
    const pair = tree.nodeData(n).node_and_node;
    return std.fmt.allocPrint(allocator, "(op.{s} {s} {s})", .{
        op, try arithmetic(allocator, tree, pair[0], atom), try arithmetic(allocator, tree, pair[1], atom),
    });
}

pub fn emitGuards(a: Allocator, tree: *const Ast, scope: Id, out: *std.Io.Writer, specs: []const S, conditions: []Id, comptime atom: anytype) !void {
    if (specs.len != conditions.len) return error.GuardCount;
    var count: usize = 0;
    for (0..tree.nodes.len) |i| {
        const n = index(i);
        const branch = tree.fullIf(n) orelse continue;
        if (!inside(tree, n, scope)) continue;
        var buf: [2]Id = undefined;
        const stmts = tree.blockStatements(&buf, branch.ast.then_expr) orelse continue;
        if (stmts.len != 1 or !eq(try spelling(a, tree, stmts[0]), "returntrue")) continue;
        if (count >= specs.len or branch.ast.else_expr.unwrap() != null) return error.UnexpectedGuard;
        conditions[count] = branch.ast.cond_expr;
        var cond = try predicate(a, tree, branch.ast.cond_expr, atom);
        for (0..tree.nodes.len) |j| {
            const parent = index(j);
            const outer = tree.fullIf(parent) orelse continue;
            if (parent != n and inside(tree, n, outer.ast.then_expr) and inside(tree, parent, scope))
                cond = try std.fmt.allocPrint(a, "({s} && {s})", .{ try predicate(a, tree, outer.ast.cond_expr, atom), cond });
        }
        try out.print("def {s} : Bool) : Bool := {s}\n", .{ specs[count], cond });
        count += 1;
    }
    if (count != specs.len) return error.GuardCount;
}

pub fn emitNumbers(tree: *const Ast, n: Id, out: *std.Io.Writer, name: S) !void {
    var tmp: [2]Id = undefined;
    const list = tree.fullArrayInit(&tmp, n) orelse return error.ExpectedArray;
    try out.print("def {s} : List Nat := [", .{name});
    for (list.ast.elements, 0..) |v, i| try out.print("{s}{d}", .{ if (i == 0) @as(S, "") else ", ", try number(tree, v) });
    try out.writeAll("]\n");
}

pub fn unaryArgument(a: Allocator, tree: *const Ast, n: Id, callee: S) !Id {
    var buf: [1]Id = undefined;
    const call = tree.fullCall(&buf, n) orelse return error.ExpectedCall;
    if (call.ast.params.len != 1) return error.Arity;
    const name = try spelling(a, tree, call.ast.fn_expr);
    defer a.free(name);
    if (!eq(name, callee)) return error.WrongCallee;
    return call.ast.params[0];
}
