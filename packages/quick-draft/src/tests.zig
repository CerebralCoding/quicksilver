//! Headless unit tests for `quick-draft` (SpecTree, tree-attention masks, greedy & speculative verify).

const std = @import("std");
const qd = @import("quick_draft");

test "quick-draft: branching SpecTree ancestor mask, positions, and greedy/speculative verify" {
    // Build branching tree:
    //       0 (root=10)
    //      / \
    //  1(20)  2(30)
    //   |      |
    //  3(40)  4(50)
    var tree = qd.SpecTree.initRoot(10);
    const n1 = try tree.addChild(0, 20, 0.6);
    const n2 = try tree.addChild(0, 30, 0.4);
    const n3 = try tree.addChild(n1, 40, 0.8);
    const n4 = try tree.addChild(n2, 50, 0.7);
    try std.testing.expectEqual(@as(u8, 1), n1);
    try std.testing.expectEqual(@as(u8, 2), n2);
    try std.testing.expectEqual(@as(u8, 3), n3);
    try std.testing.expectEqual(@as(u8, 4), n4);

    var toks: [5]i32 = undefined;
    var pos: [5]i32 = undefined;
    _ = try tree.fillTokenAndPositions(100, &toks, &pos);
    try std.testing.expectEqualSlices(i32, &.{ 10, 20, 30, 40, 50 }, &toks);
    try std.testing.expectEqualSlices(i32, &.{ 100, 101, 101, 102, 102 }, &pos);

    var mask: [25]u8 = undefined;
    try tree.buildTreeAttentionMask(&mask);
    // Node 4 sees {0, 2, 4}, NOT {1, 3}.
    try std.testing.expectEqualSlices(u8, &.{ 1, 0, 1, 0, 1 }, mask[20..25]);

    // Greedy verify: target predicts 30 after root (matches n2), 50 after n2 (matches n4), 99 after n4 (bonus!).
    const target_argmax = [_]i32{ 30, 999, 50, 888, 99 };
    const vr = try qd.verifyGreedy(&tree, &target_argmax);
    try std.testing.expectEqualSlices(u8, &.{ 0, 2, 4 }, vr.acceptedNodes());
    try std.testing.expectEqualSlices(i32, &.{ 30, 50, 99 }, vr.emittedTokens());
    try std.testing.expectEqual(@as(usize, 2), vr.draftAcceptedCount());

    // Speculative verify: reject n1 (p=0.1, q=0.6, u=0.5), accept n2 (p=0.5, q=0.4, u=0.5), reject n4 (p=0.0, u=0.2) -> fallback[2]=77.
    const t_probs = [_]f32{ 1.0, 0.1, 0.5, 0.0, 0.0 };
    const fallbacks = [_]i32{ 11, 22, 77, 44, 55 };
    const u_draws = [_]f32{ 0.0, 0.5, 0.5, 0.5, 0.2 };
    const sr = try qd.verifySpeculative(&tree, &t_probs, &fallbacks, &u_draws);
    try std.testing.expectEqualSlices(u8, &.{ 0, 2 }, sr.acceptedNodes());
    try std.testing.expectEqualSlices(i32, &.{ 30, 77 }, sr.emittedTokens());
}
