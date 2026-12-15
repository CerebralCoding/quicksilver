//! `quicklib` — High-Level LLM Serving & Speculative Decoding Helper Library for Quicksilver.
//!
//! Built cleanly on top of `quicksilver.ext` so core `libquicksilver` stays a lean, reusable GPU
//! runtime while serving engines (`mlx-serve`, `sushi`, custom servers) share one battle-tested
//! implementation of:
//!   - **Tree Drafting & Speculative Verification** (`SpecTree`, `TreeNode`, `verifyGreedy`, `verifySpeculative`, `buildTreeAttentionMask`)
//!   - **Radix Prefix KV Cache** (`RadixPrefixCache` with ref-counted pinning and deterministic LRU eviction)
//!   - **Continuous Batching Scheduler** (`BatchScheduler` with chunked prefill + active decode lane management)

pub const tree_draft = @import("tree_draft.zig");
pub const radix_cache = @import("radix_cache.zig");
pub const batch_scheduler = @import("batch_scheduler.zig");

pub const MAX_TREE_NODES = tree_draft.MAX_TREE_NODES;
pub const TreeNode = tree_draft.TreeNode;
pub const SpecTree = tree_draft.SpecTree;
pub const VerifyResult = tree_draft.VerifyResult;
pub const verifyGreedy = tree_draft.verifyGreedy;
pub const verifySpeculative = tree_draft.verifySpeculative;

pub const RadixPrefixCache = radix_cache.RadixPrefixCache;
pub const PrefixMatch = radix_cache.PrefixMatch;

pub const BatchScheduler = batch_scheduler.BatchScheduler;
pub const BatchSchedulerConfig = batch_scheduler.BatchSchedulerConfig;
pub const RequestState = batch_scheduler.RequestState;
pub const StepPlan = batch_scheduler.StepPlan;
