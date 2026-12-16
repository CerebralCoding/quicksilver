// Native source-to-contract adapter. Run through ../extract.sh.
const std = @import("std");
const Ast = std.zig.Ast;
const Id = Ast.Node.Index;
const S = []const u8;
const eq = struct {
    fn f(x: S, y: S) bool {
        return std.mem.eql(u8, x, y);
    }
}.f;
var mem: std.mem.Allocator = undefined;
var io: std.Io = undefined;
var tree: Ast = undefined;
var sites: std.Io.Writer.Allocating = undefined;
var unit: S = undefined;
fn record(start: usize, stop: usize, name: S) void {
    sites.writer.print("{s}\t{d}\t{d}\t{s}\n", .{ std.fs.path.basename(unit), start, stop, name }) catch @panic("site output");
}
fn hostSite(n: Id, name: S) void {
    const start = tree.tokens.items(.start)[tree.firstToken(n)];
    record(start, start + tree.getNodeSource(n).len, name);
}
var lock = std.crypto.hash.sha2.Sha256.init(.{});
fn fmt(comptime f: S, args: anytype) S {
    return std.fmt.allocPrint(mem, f, args) catch @panic("allocation");
}
fn fail(comptime f: S, args: anytype) noreturn {
    std.debug.print(f ++ "\n", args);
    std.process.exit(1);
}
fn read(path: S) !S {
    return std.Io.Dir.cwd().readFileAlloc(io, path, mem, .limited(128 * 1024 * 1024));
}
fn save(dir: S, name: S, bytes: S) !void {
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = fmt("{s}/{s}", .{ dir, name }), .data = bytes });
}
fn index(i: usize) Id {
    return @fromBackingInt(@intCast(i));
}
fn tok(n: Id) S {
    return tree.tokenSlice(tree.nodeMainToken(n));
}
fn spelling(n: Id) S {
    var buf: std.ArrayList(u8) = .empty;
    for (tree.firstToken(n)..tree.lastToken(n) + 1) |t| buf.appendSlice(mem, tree.tokenSlice(@intCast(t))) catch @panic("allocation");
    return buf.items;
}
fn function(name: S) Id {
    var found: ?Id = null;
    for (0..tree.nodes.len) |i| {
        const n = index(i);
        if (tree.nodeTag(n) != .fn_decl) continue;
        var b: [1]Id = undefined;
        const proto = tree.fullFnProto(&b, n).?;
        if (!eq(tree.tokenSlice(proto.name_token orelse continue), name)) continue;
        if (found != null) fail("ambiguous Zig declaration {s}", .{name});
        found = n;
    }
    const n = found orelse fail("missing Zig declaration {s}", .{name});
    lock.update(tree.getNodeSource(n));
    return n;
}
fn inside(n: Id, parent: Id) bool {
    const t = tree.nodeMainToken(n);
    return t >= tree.firstToken(parent) and t <= tree.lastToken(parent);
}
fn initializer(parent: Id, name: S) Id {
    var found: ?Id = null;
    for (0..tree.nodes.len) |i| {
        const n = index(i);
        const decl = tree.fullVarDecl(n) orelse continue;
        if (!inside(n, parent) or !eq(tree.tokenSlice(decl.ast.mut_token + 1), name)) continue;
        if (found != null) fail("duplicate binding {s}", .{name});
        found = decl.ast.init_node.unwrap();
    }
    return found orelse fail("missing initializer {s}", .{name});
}
fn guard(n: Id) S {
    return @import("vendor/ziglean/root.zig").predicate(mem, &tree, n, guardAtom) catch @panic("guard extraction failed");
}
fn guardAtom(n: Id) S {
    const atom = spelling(n);
    for ([_][2]S{ .{ "bi==bj", "same" }, .{ "wi", "writeI" }, .{ "self.input_is_write.items[j]", "writeJ" }, .{ "self.in_alias_id.items[i]!=self.in_alias_id.items[j]", "different" }, .{ "bi==eb", "external" }, .{ "cap_ext!=bi", "uncaptured" }, .{ "bi==rb_buf", "retained" } }) |p| if (eq(atom, p[0])) return p[1];
    fail("unknown guard atom {s}", .{atom});
}
fn alias(out: *std.Io.Writer) !void {
    const scope = function("hasUnmodeledReplayAlias");
    var count: usize = 0;
    var conditions: [3]Id = undefined;
    const specs = [_]S{ "pair (same writeI writeJ different", "ext (external uncaptured", "kept (writeI retained uncaptured" };
    try out.writeAll("-- Generated from Zig AST\nnamespace QuicksilverProofs.Guards\n");
    for (0..tree.nodes.len) |i| {
        const n = index(i);
        const branch = tree.fullIf(n) orelse continue;
        if (!inside(n, scope)) continue;
        var buf: [2]Id = undefined;
        const stmts = tree.blockStatements(&buf, branch.ast.then_expr) orelse continue;
        if (stmts.len != 1 or !eq(spelling(stmts[0]), "returntrue")) continue;
        if (count >= 3 or branch.ast.else_expr.unwrap() != null) fail("unexpected alias branch", .{});
        conditions[count] = branch.ast.cond_expr;
        hostSite(conditions[count], ([_]S{ "pair", "ext", "kept" })[count]);
        var cond = guard(branch.ast.cond_expr);
        for (0..tree.nodes.len) |j| {
            const parent = index(j);
            const outer = tree.fullIf(parent) orelse continue;
            if (parent != n and inside(n, outer.ast.then_expr) and inside(parent, scope))
                cond = fmt("({s} && {s})", .{ guard(outer.ast.cond_expr), cond });
        }
        try out.print("def {s} : Bool) : Bool := {s}\n", .{ specs[count], cond });
        count += 1;
    }
    if (count != 3) fail("expected three alias guards, got {d}", .{count});
    // Reject unreviewed traversal edits even during --write. Only the
    // three extracted predicates may vary under this contract.
    var skeleton: std.ArrayList(u8) = .empty;
    var t = tree.firstToken(scope);
    tokens: while (t <= tree.lastToken(scope)) : (t += 1) {
        for (conditions) |condition| {
            if (t == tree.firstToken(condition)) {
                try skeleton.append(mem, '?');
                t = tree.lastToken(condition);
                continue :tokens;
            }
        }
        try skeleton.appendSlice(mem, tree.tokenSlice(t));
    }
    const reviewed = "fnhasUnmodeledReplayAlias(self:*constNativeGraph,pts:[]constext.Tensor)bool{" ++
        "constn_in=self.in_count;if(n_in==0)returnfalse;for(0..n_in)|i|{" ++
        "constbi=pts[i].mtl_buforelsecontinue;constwi=self.input_is_write.items[i];" ++
        "for(i+1..n_in)|j|{constbj=pts[j].mtl_buforelsecontinue;if(?){returntrue;}}" ++
        "constcap_ext=if(i<self.in_cap_ext_buf.items.len)self.in_cap_ext_buf.items[i]elsenull;" ++
        "for(self.ext_write_bufs.items)|eb|{if(?){returntrue;}}" ++
        "if(wi){for(self.retained_boxes.items)|rb|{constrb_buf=rb.tensor.mtl_buforelsecontinue;" ++
        "if(?){returntrue;}}}}returnfalse;}";
    if (!eq(skeleton.items, reviewed)) fail("unreviewed replay traversal: {s}", .{skeleton.items});
    try out.writeAll("end QuicksilverProofs.Guards\n");
}
fn binary(n: Id, op: S) [2]Id {
    if (!eq(tok(n), op)) fail("expected Zig operator {s} in {s}", .{ op, spelling(n) });
    const operands = tree.nodeData(n).node_and_node;
    return .{ operands[0], operands[1] };
}
fn number(n: Id) u32 {
    if (tree.nodeTag(n) != .number_literal) fail("expected integer: {s}", .{spelling(n)});
    return std.fmt.parseInt(u32, tok(n), 0) catch fail("invalid integer", .{});
}
fn dispatch(out: *std.Io.Writer) !void {
    const decl = initializer(function("dispatchInference"), "size");
    const branch = tree.fullIf(decl) orelse fail("missing dispatch branch", .{});
    hostSite(decl, "threads");
    const cond = binary(branch.ast.cond_expr, "<=");
    const mul = binary(branch.ast.then_expr, "*");
    var buf: [1]Id = undefined;
    const call = tree.fullCall(&buf, mul[0]) orelse fail("expected ceilDiv", .{});
    if (!eq(spelling(cond[0]), "params[0]") or !eq(spelling(call.ast.fn_expr), "ceilDiv") or call.ast.params.len != 2 or !eq(spelling(call.ast.params[0]), "params[0]")) fail("unsupported dispatch", .{});
    const divisor = number(call.ast.params[1]);
    if (divisor == 0) fail("zero dispatch divisor", .{});
    try out.print("def threads (w : Nat) := if w ≤ {d} then (w + {d}) / {d} * {d} else {d}\n", .{ number(cond[1]), divisor - 1, divisor, number(mul[1]), number(branch.ast.else_expr.unwrap().?) });
    const rotations = initializer(function("splitRandomKey"), "rotations");
    var tmp: [2]Id = undefined;
    hostSite(rotations, "hostRotations");
    const list = tree.fullArrayInit(&tmp, rotations).?;
    try out.writeAll("def hostRotations : List Nat := [");
    for (list.ast.elements, 0..) |v, i| try out.print("{s}{d}", .{ if (i == 0) @as(S, "") else ", ", number(v) });
    try out.writeAll("]\n");
    for ([_]S{ "mlx_fast_layer_norm", "mlx_fast_gated_delta_update", "resolveRandomKey", "mlx_random_seed", "mlx_random_key", "mlx_random_split" }) |name| _ = function(name);
}
pub fn main(init: std.process.Init) !void {
    mem = init.arena.allocator();
    io = init.io;
    const args = try init.minimal.args.toSlice(mem);
    tree = try Ast.parse(mem, try std.fmt.allocPrintSentinel(mem, "{s}", .{try read(args[1])}, 0), .{});
    if (tree.errors.len != 0) fail("Zig parse failed at token {d}", .{tree.errors[0].token});
    if (args.len == 4 and eq(args[3], "--zean")) {
        const decl = function("supportsFullNax");
        const body = tree.getNodeSource(decl);
        const prefix = "pub fn ";
        if (!std.mem.startsWith(u8, body, prefix)) fail("expected public NAX helper", .{});
        try save(args[2], "pilot.zig", fmt("export fn {s}\n", .{body[prefix.len..]}));
        return;
    }
    sites = std.Io.Writer.Allocating.init(mem);
    unit = args[1];
    var a = std.Io.Writer.Allocating.init(mem);
    try alias(&a.writer);
    try save(args[2], "GeneratedAlias.lean", a.written());
    var m = std.Io.Writer.Allocating.init(mem);
    try m.writer.writeAll(@embedFile("prelude.lean.in"));
    try dispatch(&m.writer);
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    var i: usize = 3;
    while (i < args.len) : (i += 2) {
        unit = args[i];
        source = try read(unit);
        var rows = std.mem.tokenizeScalar(u8, try read(args[i + 1]), 10);
        while (rows.next()) |row| {
            const root = try std.json.parseFromSliceLeaky(Node, mem, row, .{});
            if ((try seen.getOrPut(mem, root.name)).found_existing) fail("ambiguous declaration {s}", .{root.name});
            try lower(&m.writer, root);
        }
    }
    if (seen.count() != 24) fail("expected 24 Metal declarations, got {d}", .{seen.count()});
    try m.writer.print("-- Audited source spans SHA-256 {x}\nend QuicksilverProofs.MathOrder\n", .{lock.finalResult()});
    try save(args[2], "links.tsv", sites.written());
    try save(args[2], "GeneratedMathOrder.lean", m.written());
}

// The frontend supplies byte spans for diagnostics and review. Only the
// compiler's children and opcodes determine expression structure.
var source: S = undefined;
var current: S = undefined;
const Node = struct {
    kind: S,
    op: S,
    name: S,
    ty: S,
    value: S,
    start: usize,
    stop: usize,
    children: []const Node,
    fn is(n: Node, k: S) bool {
        return eq(n.kind, k);
    }
    fn text(n: Node) S {
        if (n.stop <= n.start or n.stop > source.len) fail("{s}: missing source span for {s}", .{ current, n.kind });
        return source[n.start..n.stop];
    }
    fn reject(n: Node) noreturn {
        fail("{s} byte {d}: unsupported {s} {s} in `{s}`", .{ current, n.start, n.kind, n.ty, n.text() });
    }
    fn only(n: Node) Node {
        if (n.children.len != 1) n.reject();
        return n.children[0];
    }
    fn strip(n: Node) Node {
        var a = n;
        while (a.is("ParenExpr") or a.is("ImplicitCastExpr")) a = a.only();
        return a;
    }
    fn sides(n: Node, op: S) []const Node {
        const a = n.strip();
        if (!a.is("BinaryOperator") or !eq(a.op, op) or a.children.len != 2) n.reject();
        return a.children;
    }
    fn int(n: Node) u32 {
        const a = n.strip();
        if (!a.is("IntegerLiteral")) n.reject();
        return std.fmt.parseInt(u32, a.value, 10) catch n.reject();
    }
    fn compact(n: Node) S {
        const raw = n.text();
        const b = mem.alloc(u8, raw.len) catch @panic("allocation");
        var i: usize = 0;
        for (raw) |c| if (!std.ascii.isWhitespace(c)) {
            b[i] = c;
            i += 1;
        };
        return b[0..i];
    }
    fn refers(n: Node, name: S) bool {
        if (n.is("DeclRefExpr") and eq(n.name, name)) return true;
        for (n.children) |c| if (c.refers(name)) return true;
        return false;
    }
    fn expr(node: Node) S {
        const n = node.strip();
        if (n.is("DeclRefExpr")) return n.name;
        if (n.is("ArraySubscriptExpr")) {
            const base = n.children[0].strip();
            if (!base.is("DeclRefExpr")) n.reject();
            return base.name;
        }
        if (n.is("MemberExpr") and eq(n.children[0].strip().name, "p")) {
            if (eq(n.name, "H")) return "width";
            if (eq(n.name, "eps")) return "eps";
        }
        if (n.is("MetalAsTypeCastExpr") and eq(n.compact(), "as_type<float>(p[1])")) return "eps";
        if (n.is("CXXFunctionalCastExpr") or n.is("CXXUnresolvedConstructExpr")) {
            const v = n.only().expr();
            if (eq(n.ty, "float")) return v;
            if (eq(n.ty, "T") or eq(n.ty, "bfloat16_t")) return fmt("(op.T {s})", .{v});
            n.reject();
        }
        if (n.is("CallExpr")) {
            const callee = n.children[0].strip().name;
            if (eq(callee, "qs_ln_sum") and n.children.len == 6) return n.children[1].expr();
            if (n.children.len == 2 and (eq(callee, "rsqrt") or eq(callee, "exp"))) {
                const op: S = if (eq(callee, "rsqrt")) "rsqrt" else "ex";
                return fmt("(op.{s} {s})", .{ op, n.children[1].expr() });
            }
        }
        if (n.is("BinaryOperator") or n.is("CXXOperatorCallExpr")) {
            return @import("vendor/metalean/root.zig").arithmetic(mem, n, Node.expr) catch n.reject();
        }
        n.reject();
    }
};

const Rule = struct {
    lhs: S,
    op: S,
    name: S,
    args: S,
    count: usize = 1,
    match: S = "",
    seen: usize = 0,
    result: ?S = null,
    fn visit(r: *Rule, n: Node) void {
        for (n.children) |c| r.visit(c);
        const decl = eq(r.op, "init");
        if (decl) {
            if (!n.is("VarDecl") or !eq(n.name, r.lhs)) return;
        } else if (!eq(n.op, r.op) or n.children.len != 2 or !eq(n.children[0].compact(), r.lhs)) return;
        const rhs = n.children[n.children.len - 1];
        if (eq(r.match, "binary") and !rhs.strip().is("BinaryOperator")) return;
        if (eq(r.match, "weighted") and !rhs.refers("w")) return;
        var result = rhs.expr();
        if (eq(r.op, "+=") or eq(r.op, "*=")) {
            const op: S = if (eq(r.op, "+=")) "add" else "mul";
            result = fmt("(op.{s} {s} {s})", .{ op, n.children[0].expr(), result });
        }
        if (r.result) |old| if (!eq(old, result)) n.reject();
        const site = if (eq(r.op, "+=") or eq(r.op, "*=")) n else rhs.strip();
        record(site.start, site.stop, r.name);
        r.result = result;
        r.seen += 1;
    }
};
fn rule(lhs: S, op: S, name: S, args: S) Rule {
    return .{ .lhs = lhs, .op = op, .name = name, .args = args };
}
fn terms(out: *std.Io.Writer, root: Node, rules: []const Rule) !void {
    for (rules) |spec| {
        var r = spec;
        r.visit(root);
        if (r.seen != r.count) fail("{s}.{s}: expected {d} sites, saw {d}", .{ current, r.name, r.count, r.seen });
        try out.print("def {s} (op : Arithmetic α) ({s} : α) := {s}\n", .{ r.name, r.args, r.result.? });
    }
}
fn findInit(n: Node, name: S, found: *?Node) void {
    if (n.is("VarDecl") and eq(n.name, name)) {
        if (found.* != null) n.reject();
        found.* = n.only();
    }
    for (n.children) |c| findInit(c, name, found);
}
fn distances(n: Node, name: S, out: *std.Io.Writer, count: *usize) !void {
    if (n.is("CompoundAssignOperator") and eq(n.op, "+=") and eq(n.children[0].strip().name, "acc")) {
        const v = n.children[1].strip();
        if (v.is("CallExpr")) {
            if (!eq(v.children[0].strip().name, name) or v.children.len < 3 or !eq(v.children[1].strip().name, "acc")) v.reject();
            try out.print("{s}{d}", .{ if (count.* == 0) @as(S, "") else ", ", v.children[2].int() });
            count.* += 1;
        }
    }
    for (n.children) |c| try distances(c, name, out, count);
}
fn lower(out: *std.Io.Writer, n: Node) !void {
    current = n.name;
    lock.update(n.text());
    if (eq(current, "qs_pack_e4")) {
        var rounded: ?Node = null;
        findInit(n, "rounded", &rounded);
        const rounding = (rounded orelse n).strip();
        record(rounding.start, rounding.stop, "roundMantissa");
        const shift = (rounded orelse n).sides(">>");
        const plus = shift[0].sides("+");
        const bias = plus[0].sides("+");
        const mask = plus[1].sides("&");
        const retained = mask[0].sides(">>");
        const bits = shift[1].int();
        if (bits >= 32 or !eq(bias[0].strip().name, "magnitude") or !eq(retained[0].strip().name, "magnitude") or bits != retained[1].int() or mask[1].int() != 1) n.reject();
        const divisor = @as(u32, 1) << @intCast(bits);
        try out.print("def roundMantissa (x : Nat) := (x + {d} + x / {d} % 2) / {d}\n", .{ bias[1].int(), divisor, divisor });
    } else if (eq(current, "qs_rotations")) {
        record(n.only().start, n.only().stop, "metalRotations");
        try out.writeAll("def metalRotations : List Nat := [");
        for (n.only().children, 0..) |v, i| try out.print("{s}{d}", .{ if (i == 0) @as(S, "") else ", ", v.int() });
        try out.writeAll("]\n");
    } else if (eq(current, "qs_ln_row")) {
        try terms(out, n, &.{ rule("mean", "init", "meanStep", "sum width"), rule("ss", "+=", "squareStep", "ss d"), rule("inv", "init", "inverse", "ss width eps"), rule("out[base+j]", "=", "affine", "scale x mean inv bias") });
    } else if (eq(current, "qs_gated_delta")) {
        try terms(out, n, &.{ rule("h[j]", "*=", "decay", "h g"), rule("kv", "+=", "dotStep", "kv h k"), rule("delta", "init", "correction", "v kv beta"), rule("h[j]", "+=", "update", "h k delta"), rule("result", "+=", "project", "result h q") });
    } else if (eq(current, "qs_qq_groups")) {
        try terms(out, n, &.{ rule("decoded", "init", "decodeScale", "scale enc"), rule("v", "init", "decodeValue", "decoded val") });
    } else if (eq(current, "qs_interval_mm")) {
        try terms(out, n, &.{rule("acc", "+=", "segmentStep", "acc a b")});
    } else if (eq(current, "qs_mask_mm")) {
        try terms(out, n, &.{rule("acc", "+=", "maskedStep", "acc a l b r")});
    } else if (eq(current, "qs_qq_dot")) {
        try terms(out, n, &.{rule("acc", "+=", "quantStep", "acc x w")});
    } else if (eq(current, "qs_rms_norm_mlx_bf16")) {
        var scale = rule("o_row[h]", "=", "rmsScale", "w x_row inv_rms");
        scale.match = "weighted";
        try terms(out, n, &.{ rule("local_inv_rms[0]", "=", "rmsInv", "total width eps"), scale });
    } else if (eq(current, "qs_rope_exec_mlx_bf16")) {
        var l = rule("dst[d0+0u]", "=", "rotateLeft", "x0a x0b c0 s0");
        var r = rule("dst[d0+1u]", "=", "rotateRight", "x0a x0b c0 s0");
        l.count = 2;
        r.count = 2;
        try terms(out, n, &.{ l, r });
    } else if (eq(current, "qs_softmax_mlx_precise")) {
        var scale = rule("row_out[i]", "=", "softScale", "ld normalizer");
        scale.count = 2;
        try terms(out, n, &.{ rule("exp_x", "init", "softExp", "ld maxval"), scale });
    } else if (eq(current, "qs_sdpa_masked_mlx")) {
        var sum = rule("sum_exp_score", "=", "attentionSum", "sum_exp_score factor exp_score");
        var val = rule("o[j]", "=", "attentionValue", "o factor exp_score v_row");
        sum.match = "binary";
        val.match = "binary";
        try terms(out, n, &.{ sum, val });
    } else if (eq(current, "qs_bf16_mlx_gemv_nt_m1_bf16") or eq(current, "qs_qmm_affine_gen_bf16")) {
        const gemv = eq(current, "qs_bf16_mlx_gemv_nt_m1_bf16");
        if (gemv) {
            var step = rule("acc", "+=", "gemvStep", "acc w_row x_row");
            step.match = "binary";
            step.count = 2;
            try terms(out, n, &.{step});
        } else try terms(out, n, &.{ rule("wv", "init", "affineWeight", "q s_row b_row"), rule("acc", "=", "qmmStep", "acc x_row wv") });
        try out.writeAll(if (gemv) "def gemvDistances : List Nat := [" else "def qmmDistances : List Nat := [");
        var count: usize = 0;
        try distances(n, if (gemv) "simd_shuffle_down" else "simd_shuffle_xor", out, &count);
        try out.writeAll("]\n");
    }
}
