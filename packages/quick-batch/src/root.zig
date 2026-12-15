//! `quick-batch` — Continuous Batching & Radix Prefix KV Cache Package for Quicksilver.
//!
//! Standalone serving scheduler package built cleanly on `quicksilver.ext` so servers can
//! adopt chunked prefill, `B=64` continuous batching, and pinned LRU prefix KV sharing
//! independently of speculative drafting (`quick-draft`):
//! - `BatchScheduler` (FIFO admission, chunked prefill budgets, active decode lanes, cancellation)
//! - `RadixPrefixCache` (page-granular token-prefix tree, ref-counted pinning, deterministic LRU eviction)

pub const radix_cache = @import("radix_cache.zig");
pub const batch_scheduler = @import("batch_scheduler.zig");

pub const RadixPrefixCache = radix_cache.RadixPrefixCache;
pub const PrefixMatch = radix_cache.PrefixMatch;

pub const BatchScheduler = batch_scheduler.BatchScheduler;
pub const BatchSchedulerConfig = batch_scheduler.BatchSchedulerConfig;
pub const RequestPhase = batch_scheduler.RequestPhase;
pub const RequestState = batch_scheduler.RequestState;
pub const PrefillSlice = batch_scheduler.PrefillSlice;
pub const DecodeLane = batch_scheduler.DecodeLane;
pub const StepPlan = batch_scheduler.StepPlan;
