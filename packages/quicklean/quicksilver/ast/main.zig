// Native source-to-contract adapter. Run through ../extract.sh.
const std = @import("std");
const Ast = std.zig.Ast;
const ziglean = @import("vendor/ziglean/root.zig");
const metalean = @import("vendor/metalean/root.zig");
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
fn spelling(n: Id) S {
    return ziglean.spelling(mem, &tree, n) catch @panic("allocation");
}
fn function(name: S) Id {
    const n = ziglean.function(&tree, name) catch |err| fail("{s}: {s}", .{ name, @errorName(err) });
    lock.update(tree.getNodeSource(n));
    return n;
}
fn initializer(parent: Id, name: S) Id {
    return ziglean.initializer(&tree, parent, name) catch |err| fail("{s}: {s}", .{ name, @errorName(err) });
}
fn guardAtom(n: Id) S {
    const atom = spelling(n);
    for ([_][2]S{ .{ "bi==bj", "same" }, .{ "wi", "writeI" }, .{ "self.input_is_write.items[j]", "writeJ" }, .{ "self.in_alias_id.items[i]!=self.in_alias_id.items[j]", "different" }, .{ "bi==eb", "external" }, .{ "cap_ext!=bi", "uncaptured" }, .{ "bi==rb_buf", "retained" } }) |p| if (eq(atom, p[0])) return p[1];
    fail("unknown guard atom {s}", .{atom});
}
fn alias(out: *std.Io.Writer) !void {
    const scope = function("hasUnmodeledReplayAlias");
    var conditions: [3]Id = undefined;
    const specs = [_]S{ "pair (same writeI writeJ different", "ext (external uncaptured", "kept (writeI retained uncaptured" };
    try out.writeAll("-- Generated from Zig AST\nnamespace QuicksilverProofs.Guards\n");
    try ziglean.emitGuards(mem, &tree, scope, out, &specs, &conditions, guardAtom);
    for (conditions, [_]S{ "pair", "ext", "kept" }) |condition, name| hostSite(condition, name);
    const skeleton = try ziglean.skeleton(mem, &tree, scope, &conditions);
    const reviewed = "fnhasUnmodeledReplayAlias(self:*constNativeGraph,pts:[]constext.Tensor)bool{" ++
        "constn_in=self.in_count;if(n_in==0)returnfalse;for(0..n_in)|i|{" ++
        "constbi=pts[i].mtl_buforelsecontinue;constwi=self.input_is_write.items[i];" ++
        "for(i+1..n_in)|j|{constbj=pts[j].mtl_buforelsecontinue;if(?){returntrue;}}" ++
        "constcap_ext=if(i<self.in_cap_ext_buf.items.len)self.in_cap_ext_buf.items[i]elsenull;" ++
        "for(self.ext_write_bufs.items)|eb|{if(?){returntrue;}}" ++
        "if(wi){for(self.retained_boxes.items)|rb|{constrb_buf=rb.tensor.mtl_buforelsecontinue;" ++
        "if(?){returntrue;}}}}returnfalse;}";
    if (!eq(skeleton, reviewed)) fail("unreviewed replay traversal: {s}", .{skeleton});
    try out.writeAll("end QuicksilverProofs.Guards\n");
}
fn binary(n: Id, op: S) [2]Id {
    return ziglean.binary(&tree, n, op) catch fail("expected Zig operator {s} in {s}", .{ op, spelling(n) });
}
fn number(n: Id) u32 {
    return ziglean.number(&tree, n) catch fail("expected integer: {s}", .{spelling(n)});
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
    hostSite(rotations, "hostRotations");
    try ziglean.emitNumbers(&tree, rotations, out, "hostRotations");
    for ([_]S{ "mlx_fast_layer_norm", "mlx_fast_gated_delta_update", "resolveRandomKey", "mlx_random_seed", "mlx_random_key", "mlx_random_split" }) |name| _ = function(name);
}

// The reference uses an explicit BF16 round trip to specify the cast site.
// Only these scalar inputs and this exact call pair are part of the contract.
fn rmsAtom(n: Id) anyerror!S {
    if (tree.nodeTag(n) == .identifier) {
        const name = try ziglean.spelling(mem, &tree, n);
        if (eq(name, "w") or eq(name, "x") or eq(name, "inv")) return name;
        return error.UnknownRmsInput;
    }
    const cast = try ziglean.unaryArgument(mem, &tree, n, "types.bf16ToF32");
    const inner = try ziglean.unaryArgument(mem, &tree, cast, "types.f32ToBf16");
    return fmt("(op.T {s})", .{try ziglean.arithmetic(mem, &tree, inner, rmsAtom)});
}

fn rmsReference(path: S, out: *std.Io.Writer) !void {
    unit = path;
    tree = try ziglean.parse(mem, try mem.dupeSentinel(u8, try read(path), 0));
    const decl = try ziglean.function(&tree, "weighted");
    const value = try ziglean.singleReturn(&tree, "weighted");
    const shape = try ziglean.skeleton(mem, &tree, decl, &.{value});
    if (!eq(shape, "pubfnweighted(w:f32,x:f32,inv:f32)f32{return?;}")) return error.UnknownRmsSignature;
    lock.update(tree.getNodeSource(decl));
    hostSite(value, "zigRmsScale");
    const term = try ziglean.arithmetic(mem, &tree, value, rmsAtom);
    try out.print("def zigRmsScale (op : Arithmetic α) (w x inv : α) := {s}\n", .{term});
}

// Lower both MLX forward templates. MetaLean checks that full and tail
// writes exist exactly twice and have identical ordered terms.
fn stockRms(path: S, json: S, dir: S) !void {
    source = try read(path);
    var terms_out = std.Io.Writer.Allocating.init(mem);
    const out = &terms_out.writer;
    try out.writeAll("namespace QuicksilverProofs.MathOrder\nvariable {α : Type}\n");
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    var rows = std.mem.tokenizeScalar(u8, try read(json), 10);
    while (rows.next()) |row| {
        const n = try metalean.parse(mem, row, source);
        const single = eq(n.name, "rms_single_row");
        if (!single and !eq(n.name, "rms_looped")) return error.UnknownTemplate;
        if ((try seen.getOrPut(mem, n.name)).found_existing) return error.DuplicateTemplate;
        const ctx: metalean.Context = .{
            .allocator = mem,
            .source = source,
            .leaves = &.{
                .{ "acc", "total" }, .{ "axis_size", "width" }, .{ "eps", "eps" },
                .{ "local_inv_mean[0]", "inv" },
                .{ if (single) "w[w_stride*i]" else "w[w_stride*(i+r)]", "w" },
                .{ if (single) "thread_x[i]" else "x[r+i]", "x" },
            },
            .casts = &.{.{ "T", "T" }},
            .calls = &.{.{ .name = "rsqrt", .arity = 1, .field = "rsqrt" }},
        };
        var scale = rule(if (single) "out[i]" else "out[r+i]", "=", if (single) "stockSingle" else "stockLoop", "w x inv");
        scale.count = 2;
        try ctx.terms(out, n, &.{ rule("local_inv_mean[0]", "=", if (single) "stockSingleInv" else "stockLoopInv", "total width eps"), scale });
    }
    if (seen.count() != 2) return error.MissingTemplate;
    try out.writeAll("end QuicksilverProofs.MathOrder\n");
    try save(dir, "StockRms.lean", terms_out.written());
}

pub fn main(init: std.process.Init) !void {
    mem = init.arena.allocator();
    io = init.io;
    const args = try init.minimal.args.toSlice(mem);
    if (args.len == 5 and eq(args[1], "--stock-rms")) return stockRms(args[2], args[3], args[4]);
    tree = try ziglean.parse(mem, try mem.dupeSentinel(u8, try read(args[1]), 0));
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
    if (args.len != 8) return error.ExpectedSourceInputs;
    try rmsReference(args[7], &m.writer);
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    var i: usize = 3;
    while (i + 1 < args.len) : (i += 2) {
        unit = args[i];
        source = try read(unit);
        var rows = std.mem.tokenizeScalar(u8, try read(args[i + 1]), 10);
        while (rows.next()) |row| {
            const root = try metalean.parse(mem, row, source);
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
const Node = metalean.Node;
const Rule = metalean.Rule;
const rule = metalean.rule;

fn terms(out: *std.Io.Writer, root: Node, rules: []const Rule) !void {
    try termsWithLeaves(out, root, rules, null);
}
fn termsWithLeaves(out: *std.Io.Writer, root: Node, rules: []const Rule, leaves: ?[]const [2]S) !void {
    const ctx: metalean.Context = .{
        .leaves = leaves,
        .allocator = mem,
        .source = source,
        .record = record,
        .spellings = &.{ .{ "p.H", "width" }, .{ "p.eps", "eps" }, .{ "as_type<float>(p[1])", "eps" } },
        .casts = &.{ .{ "float", "" }, .{ "T", "T" }, .{ "bfloat16_t", "T" } },
        .calls = &.{
            .{ .name = "qs_ln_sum", .arity = 5, .field = "" },
            .{ .name = "rsqrt", .arity = 1, .field = "rsqrt" },
            .{ .name = "exp", .arity = 1, .field = "ex" },
        },
    };
    ctx.terms(out, root, rules) catch |err| fail("{s}: {s}", .{ root.name, @errorName(err) });
}
fn lower(out: *std.Io.Writer, n: Node) !void {
    const current = n.name;
    lock.update(try n.text(source));
    if (eq(current, "qs_pack_e4")) {
        var rounded: ?Node = null;
        try n.findInit("rounded", &rounded);
        const rounding = try (rounded orelse return error.MissingRounding).strip();
        record(rounding.start, rounding.stop, "roundMantissa");
        const shift = try rounding.sides(">>");
        const plus = try shift[0].sides("+");
        const bias = try plus[0].sides("+");
        const mask = try plus[1].sides("&");
        const retained = try mask[0].sides(">>");
        const bits = try shift[1].int();
        if (bits >= 32 or !eq((try bias[0].strip()).name, "magnitude") or !eq((try retained[0].strip()).name, "magnitude") or bits != try retained[1].int() or try mask[1].int() != 1) return error.InvalidRounding;
        const divisor = @as(u32, 1) << @intCast(bits);
        try out.print("def roundMantissa (x : Nat) := (x + {d} + x / {d} % 2) / {d}\n", .{ try bias[1].int(), divisor, divisor });
    } else if (eq(current, "qs_rotations")) {
        const list = try n.only();
        record(list.start, list.stop, "metalRotations");
        try list.emitNumbers(out, "metalRotations");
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
        scale.requires_ref = "w";
        var vector = rule("ov[i]", "=", "rmsVectorScale", "wv cached_x inv_rms");
        vector.requires_ref = "wv";
        try termsWithLeaves(out, n, &.{ rule("local_inv_rms[0]", "=", "rmsInv", "total width eps"), scale, vector }, &.{
            .{ "total", "total" }, .{ "inv_rms", "inv_rms" },
            .{ "x_row[h]", "x_row" }, .{ "w[h]", "w" },
            .{ "cached_x[i]", "cached_x" }, .{ "wv[i]", "wv" },
        });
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
        sum.binary_only = true;
        val.binary_only = true;
        try terms(out, n, &.{ sum, val });
    } else if (eq(current, "qs_bf16_mlx_gemv_nt_m1_bf16") or eq(current, "qs_qmm_affine_gen_bf16")) {
        const gemv = eq(current, "qs_bf16_mlx_gemv_nt_m1_bf16");
        if (gemv) {
            var step = rule("acc", "+=", "gemvStep", "acc w_row x_row");
            step.binary_only = true;
            step.count = 2;
            try terms(out, n, &.{step});
        } else try terms(out, n, &.{ rule("wv", "init", "affineWeight", "q s_row b_row"), rule("acc", "=", "qmmStep", "acc x_row wv") });
        try out.writeAll(if (gemv) "def gemvDistances : List Nat := [" else "def qmmDistances : List Nat := [");
        var count: usize = 0;
        try n.distances("acc", if (gemv) "simd_shuffle_down" else "simd_shuffle_xor", out, &count);
        try out.writeAll("]\n");
    }
}
