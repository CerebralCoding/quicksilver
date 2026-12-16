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
    const field = try operator(sym);
    return std.fmt.allocPrint(allocator, "(op.{s} {s} {s})", .{ field, lower(args[0]), lower(args[1]) });
}

fn operator(sym: S) !S {
    for ([_][3][]const u8{ .{ "+", "operator+", "add" }, .{ "-", "operator-", "sub" }, .{ "*", "operator*", "mul" }, .{ "/", "operator/", "div" } }) |p| {
        if (std.mem.eql(u8, sym, p[0]) or std.mem.eql(u8, sym, p[1]))
            return p[2];
    }
    return error.UnsupportedOperator;
}

const S = []const u8;
const Allocator = std.mem.Allocator;
fn eq(a: S, b: S) bool {
    return std.mem.eql(u8, a, b);
}

pub const Node = struct {
    kind: S,
    op: S = "",
    name: S = "",
    ty: S = "",
    value: S = "",
    start: usize = 0,
    stop: usize = 0,
    children: []const Node = &.{},

    pub fn is(n: Node, k: S) bool {
        return eq(n.kind, k);
    }

    pub fn text(n: Node, source: S) !S {
        if (n.stop <= n.start or n.stop > source.len) return error.InvalidSpan;
        return source[n.start..n.stop];
    }

    pub fn only(n: Node) !Node {
        if (n.children.len != 1) return error.Arity;
        return n.children[0];
    }

    pub fn strip(n: Node) !Node {
        var a = n;
        while (a.is("ParenExpr") or a.is("ImplicitCastExpr")) a = try a.only();
        return a;
    }

    pub fn sides(n: Node, op: S) ![]const Node {
        const a = try n.strip();
        if (!a.is("BinaryOperator") or !eq(a.op, op) or a.children.len != 2) return error.InvalidBinary;
        return a.children;
    }

    pub fn int(n: Node) !u32 {
        const a = try n.strip();
        if (!a.is("IntegerLiteral")) return error.ExpectedInteger;
        return std.fmt.parseInt(u32, a.value, 10);
    }

    pub fn refers(n: Node, name: S) bool {
        if (n.is("DeclRefExpr") and eq(n.name, name)) return true;
        for (n.children) |c| if (c.refers(name)) return true;
        return false;
    }

    pub fn findInit(n: Node, name: S, found: *?Node) !void {
        if (n.is("VarDecl") and eq(n.name, name)) {
            if (found.* != null) return error.DuplicateBinding;
            found.* = try n.only();
        }
        for (n.children) |c| try c.findInit(name, found);
    }

    pub fn emitNumbers(n: Node, out: *std.Io.Writer, name: S) !void {
        try out.print("def {s} : List Nat := [", .{name});
        for (n.children, 0..) |v, i| try out.print("{s}{d}", .{ if (i == 0) @as(S, "") else ", ", try v.int() });
        try out.writeAll("]\n");
    }

    pub fn distances(n: Node, accumulator: S, name: S, out: *std.Io.Writer, count: *usize) !void {
        if (n.is("CompoundAssignOperator") and eq(n.op, "+=")) {
            if (n.children.len != 2) return error.Arity;
            const v = try n.children[1].strip();
            if (eq((try n.children[0].strip()).name, accumulator) and v.is("CallExpr")) {
                if (v.children.len < 3 or !eq((try v.children[0].strip()).name, name) or
                    !eq((try v.children[1].strip()).name, accumulator)) return error.InvalidReduction;
                try out.print("{s}{d}", .{ if (count.* == 0) @as(S, "") else ", ", try v.children[2].int() });
                count.* += 1;
            }
        }
        for (n.children) |c| try c.distances(accumulator, name, out, count);
    }
};

pub fn parse(a: Allocator, row: S, source: S) !Node {
    const n = try std.json.parseFromSliceLeaky(Node, a, row, .{});
    _ = try n.text(source);
    if (n.kind.len == 0 or n.name.len == 0) return error.MissingDeclaration;
    return n;
}

pub fn predicate(a: Allocator, node: Node, comptime atom: anytype) !S {
    const n = try node.strip();
    if (n.is("UnaryOperator") and eq(n.op, "!"))
        return std.fmt.allocPrint(a, "(!{s})", .{try predicate(a, try n.only(), atom)});
    if (n.is("BinaryOperator") and (eq(n.op, "&&") or eq(n.op, "||"))) {
        const args = try n.sides(n.op);
        return std.fmt.allocPrint(a, "({s} {s} {s})", .{ try predicate(a, args[0], atom), n.op, try predicate(a, args[1], atom) });
    }
    return atom(n);
}

pub const Call = struct { name: S, arity: usize, field: S };
pub const Rule = struct {
    lhs: S,
    op: S,
    name: S,
    args: S,
    count: usize = 1,
    binary_only: bool = false,
    requires_ref: ?S = null,
    excludes_ref: ?S = null,
};

pub fn rule(lhs: S, op: S, name: S, args: S) Rule {
    return .{ .lhs = lhs, .op = op, .name = name, .args = args };
}

pub const Context = struct {
    allocator: Allocator,
    source: S,
    /// Null enables trusted legacy projection. An empty table denies all leaves.
    leaves: ?[]const [2]S = null,
    spellings: []const [2]S = &.{},
    casts: []const [2]S = &.{},
    calls: []const Call = &.{},
    record: ?*const fn (usize, usize, S) void = null,

    fn compact(ctx: Context, n: Node) !S {
        const raw = try n.text(ctx.source);
        var out: std.ArrayList(u8) = .empty;
        for (raw) |ch| if (!std.ascii.isWhitespace(ch)) {
            try out.append(ctx.allocator, ch);
        };
        return out.items;
    }

    fn apply(ctx: Context, field: S, v: S) !S {
        if (field.len == 0) return v;
        return std.fmt.allocPrint(ctx.allocator, "(op.{s} {s})", .{ field, v });
    }

    fn leaf(ctx: Context, n: Node, fallback: S) !S {
        const allowed = ctx.leaves orelse return fallback;
        const raw = try ctx.compact(n);
        if (n.is("DeclRefExpr") and !eq(raw, fallback)) return error.UnknownLeaf;
        if (n.is("ArraySubscriptExpr") and (!std.mem.startsWith(u8, raw, fallback) or raw.len <= fallback.len or raw[fallback.len] != '[')) return error.UnknownLeaf;
        var found: ?S = null;
        for (allowed) |entry| {
            if (!eq(entry[0], raw)) continue;
            if (found != null) return error.DuplicateLeaf;
            found = entry[1];
        }
        return found orelse error.UnknownLeaf;
    }

    pub fn expr(ctx: Context, node: Node) anyerror!S {
        const n = try node.strip();
        if (n.is("DeclRefExpr") and n.name.len != 0) return ctx.leaf(n, n.name);
        if (n.is("ArraySubscriptExpr")) {
            if (n.children.len != 2) return error.Arity;
            const base = try n.children[0].strip();
            if (!base.is("DeclRefExpr") or base.name.len == 0) return error.InvalidBase;
            return ctx.leaf(n, base.name);
        }
        if (n.is("MemberExpr") or n.is("MetalAsTypeCastExpr")) {
            const raw = try ctx.compact(n);
            for (ctx.spellings) |p| if (eq(raw, p[0])) return p[1];
        }
        if (n.is("CXXStaticCastExpr") or n.is("CXXFunctionalCastExpr") or n.is("CXXUnresolvedConstructExpr")) {
            for (ctx.casts) |p| if (eq(n.ty, p[0])) return ctx.apply(p[1], try ctx.expr(try n.only()));
            return error.UnsupportedCast;
        }
        if (n.is("CallExpr")) {
            if (n.children.len < 2) return error.Arity;
            const callee = (try n.children[0].strip()).name;
            for (ctx.calls) |p| {
                if (eq(callee, p.name) and n.children.len - 1 == p.arity)
                    return ctx.apply(p.field, try ctx.expr(n.children[1]));
            }
            return error.UnsupportedCall;
        }
        if (n.is("BinaryOperator") or n.is("CXXOperatorCallExpr")) {
            const offset: usize = @intFromBool(n.is("CXXOperatorCallExpr"));
            if (n.children.len != offset + 2) return error.Arity;
            const symbol = if (offset == 1) (try n.children[0].strip()).name else n.op;
            const field = try operator(symbol);
            return std.fmt.allocPrint(ctx.allocator, "(op.{s} {s} {s})", .{
                field, try ctx.expr(n.children[offset]), try ctx.expr(n.children[offset + 1]),
            });
        }
        return error.UnsupportedNode;
    }

    const Result = struct { seen: usize = 0, term: ?S = null };
    fn visit(ctx: Context, n: Node, r: Rule, result: *Result) !void {
        for (n.children) |c| try ctx.visit(c, r, result);
        if (eq(r.op, "init")) {
            if (!n.is("VarDecl") or !eq(n.name, r.lhs)) return;
            if (n.children.len == 0) return error.Arity;
        } else {
            if (!eq(n.op, r.op)) return;
            if (n.children.len != 2) return error.Arity;
            if (!eq(try ctx.compact(n.children[0]), r.lhs)) return;
        }
        const rhs = n.children[n.children.len - 1];
        const inner = try rhs.strip();
        if (r.binary_only and !inner.is("BinaryOperator")) return;
        if (r.requires_ref) |ref| if (!rhs.refers(ref)) return;
        if (r.excludes_ref) |ref| if (rhs.refers(ref)) return;
        var term = try ctx.expr(rhs);
        const compound = eq(r.op, "+=") or eq(r.op, "*=");
        if (compound) {
            const field: S = if (eq(r.op, "+=")) "add" else "mul";
            term = try std.fmt.allocPrint(ctx.allocator, "(op.{s} {s} {s})", .{ field, try ctx.expr(n.children[0]), term });
        }
        if (result.term) |old| if (!eq(old, term)) return error.InconsistentSites;
        const site = if (compound) n else inner;
        _ = try site.text(ctx.source);
        if (ctx.record) |record| record(site.start, site.stop, r.name);
        result.term = term;
        result.seen += 1;
    }

    pub fn terms(ctx: Context, out: *std.Io.Writer, root: Node, rules: []const Rule) !void {
        for (rules) |r| {
            if (r.op.len == 0 or r.count == 0) return error.InvalidRule;
            var result: Result = .{};
            try ctx.visit(root, r, &result);
            if (result.seen != r.count) return error.SiteCount;
            try out.print("def {s} (op : Arithmetic α) ({s} : α) := {s}\n", .{ r.name, r.args, result.term.? });
        }
    }
};
