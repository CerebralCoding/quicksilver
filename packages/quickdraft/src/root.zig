//! `quickdraft` — Production Deterministic Speculative Decoding & Tree-Drafting Library
//! for the Quicksilver Ecosystem (`quicksilver-ai/quicksilver`).
//!
//! Pure-Zig, zero-server-bloat, 100% deterministic library with a pinned C ABI (`include/quickdraft.h`):
//! - `tree`: 512-node `TreeDraft`, topological & preorder flattening, causal attention masks (`u8`/`bool`/bitset/`f32`),
//!   ancestor path tables, path extraction, and longest-accepted-path + bonus-token resolution
//! - `verify`: Greedy & exact Leviathan/SpecInfer stochastic rejection sampling with `Philox4x32` (4x32-10) PRNG,
//!   exact `f64` residual distribution `norm(max(0, p - q))`, and batched `B=1..64` verification
//! - `planner`: Online EMA `AcceptanceTracker`, IRLS `VerifyBudget`, exact-shape `StepCosts`, compute-knee guard,
//!   `AdaptiveWidthPlan`, `SplashGroupPlanner`, and best-first marginal-EV `allocateSplashTreeBudget`
//! - `drafters`: `Drafter` interface + `DFlash2Controller`, `MtpController`, O(1) rolling-hash `NgramDrafter`,
//!   and `BatchDraftPool` (`B=1..64` pack/unpack/KV-rewind coordinator)
//! - `c_abi`: Pinned `extern struct` + `callconv(.c)` FFI exports (`qd_version`, `qd_tree_*`, `qd_verify_*`,
//!   `qd_planner_*`, `qd_ngram_*`, `qd_batch_pool_*`)

pub const tree = @import("tree.zig");
pub const verify = @import("verify.zig");
pub const planner = @import("planner.zig");
pub const drafters = @import("drafters.zig");
pub const c_abi = @import("c_abi.zig");
pub const tree_draft = @import("tree_draft.zig");

// Ensure C ABI compile-time layout assertions are always checked when importing `quickdraft`.
comptime {
    _ = c_abi;
}

// ── Top-Level Re-Exports ─────────────────────────────────────────────────────

pub const MAX_TREE_NODES = tree.MAX_TREE_NODES;
pub const MAX_BATCH_SLOTS = verify.MAX_BATCH_SLOTS;
pub const MAX_POOL_SLOTS = drafters.MAX_POOL_SLOTS;

pub const TreeError = tree.TreeError;
pub const TreeNode = tree.TreeNode;
pub const TreeDraft = tree.TreeDraft;
pub const SpecTree = tree.TreeDraft;
pub const ResolvedPath = tree.ResolvedPath;

pub const VerifyError = verify.VerifyError;
pub const VerifySeed = verify.VerifySeed;
pub const Philox4x32 = verify.Philox4x32;
pub const VerifyOptions = verify.VerifyOptions;
pub const VerifyResult = verify.VerifyResult;
pub const BatchVerifySlot = verify.BatchVerifySlot;
pub const BatchVerifyResult = verify.BatchVerifyResult;
pub const computeResidualProbs = verify.computeResidualProbs;
pub const sampleCategorical = verify.sampleCategorical;
pub const sampleResidual = verify.sampleResidual;
pub const capAcceptedForTokenBudget = verify.capAcceptedForTokenBudget;
pub const verifyGreedy = verify.verifyGreedy;
pub const verifyGreedyWithOptions = verify.verifyGreedyWithOptions;
pub const verifyStochasticPrecomputed = verify.verifyStochasticPrecomputed;
pub const verifyStochasticFullVocab = verify.verifyStochasticFullVocab;
pub const verifySpeculative = tree_draft.verifySpeculative;
pub const verifyBatchGreedy = verify.verifyBatchGreedy;
pub const verifyBatchStochasticPrecomputed = verify.verifyBatchStochasticPrecomputed;
pub const verifyBatchStochasticFullVocab = verify.verifyBatchStochasticFullVocab;

pub const PlannerError = planner.PlannerError;
pub const AcceptanceTracker = planner.AcceptanceTracker;
pub const VerifyBudget = planner.VerifyBudget;
pub const StepCosts = planner.StepCosts;
pub const ComputeKneeConfig = planner.ComputeKneeConfig;
pub const AdaptiveWidthPlan = planner.AdaptiveWidthPlan;
pub const AdaptiveWidthResult = planner.AdaptiveWidthResult;
pub const SplashGroupPlanner = planner.SplashGroupPlanner;
pub const SplashTreeBudgetConfig = planner.SplashTreeBudgetConfig;
pub const SplashTreeTopology = planner.SplashTreeTopology;
pub const allocateSplashTreeBudget = planner.allocateSplashTreeBudget;
pub const SpecPlannerConfig = planner.SpecPlannerConfig;
pub const SpecPlanner = planner.SpecPlanner;

pub const DrafterError = drafters.DrafterError;
pub const DrafterKind = drafters.DrafterKind;
pub const DraftRequest = drafters.DraftRequest;
pub const CommitFeedback = drafters.CommitFeedback;
pub const Drafter = drafters.Drafter;
pub const DFlash2Config = drafters.DFlash2Config;
pub const DFlash2CommitPlan = drafters.DFlash2CommitPlan;
pub const DFlash2Controller = drafters.DFlash2Controller;
pub const MtpConfig = drafters.MtpConfig;
pub const MtpStepCandidates = drafters.MtpStepCandidates;
pub const MtpController = drafters.MtpController;
pub const NgramMatch = drafters.NgramMatch;
pub const NgramDrafter = drafters.NgramDrafter;
pub const PackedDraftBatch = drafters.PackedDraftBatch;
pub const SlotKvOp = drafters.SlotKvOp;
pub const BatchCommitSummary = drafters.BatchCommitSummary;
pub const BatchDraftPool = drafters.BatchDraftPool;
