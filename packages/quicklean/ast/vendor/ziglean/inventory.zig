// Emit parser nodes independently of the proof generator's function list.
const std = @import("std");
const Ast = std.zig.Ast;
pub fn main(init: std.process.Init) !void {
    const mem = init.arena.allocator();
    const args = try init.minimal.args.toSlice(mem);
    var buffer: [65536]u8 = undefined;
    var stream = std.Io.File.stdout().writer(init.io, &buffer);
    const out = &stream.interface;
    for (args[1..]) |path| {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, path, mem, .limited(64 * 1024 * 1024));
        const source = try std.fmt.allocPrintSentinel(mem, "{s}", .{bytes}, 0);
        const tree = try Ast.parse(mem, source, .{});
        if (tree.errors.len != 0) {
            std.debug.print("{s}: invalid Zig source\n", .{path});
            return error.ParseFailed;
        }
        for (1..tree.nodes.len) |i| {
            const n: Ast.Node.Index = @fromBackingInt(@intCast(i));
            const start = tree.tokens.items(.start)[tree.firstToken(n)];
            const last = tree.lastToken(n);
            const end = tree.tokens.items(.start)[last] + tree.tokenSlice(last).len;
            try out.print("{s}\t{d}\t{d}\t{s}\n", .{path,start,end,@tagName(tree.nodeTag(n))});
        }
    }
    try out.flush();
}
