//! `quick-draft` — Speculative & Tree Drafting Package for Quicksilver.
//!
//! Standalone, zero-server-bloat library for linear (MTP / DFlash2) and branching-tree
//! (EAGLE / Medusa / Sequoia) speculative decoding on top of `quicksilver.ext`:
//! - Static 128-node `SpecTree` with `u128` causal ancestor bitmasks
//! - Tree-attention `[N, N]` mask & RoPE logical position generation
//! - Deterministic greedy verification (`verifyGreedy`)
//! - Stochastic Leviathan/Chen rejection verification (`verifySpeculative`)

pub const tree_draft = @import("tree_draft.zig");

pub const MAX_TREE_NODES = tree_draft.MAX_TREE_NODES;
pub const TreeError = tree_draft.TreeError;
pub const TreeNode = tree_draft.TreeNode;
pub const SpecTree = tree_draft.SpecTree;
pub const VerifyResult = tree_draft.VerifyResult;
pub const verifyGreedy = tree_draft.verifyGreedy;
pub const verifySpeculative = tree_draft.verifySpeculative;
