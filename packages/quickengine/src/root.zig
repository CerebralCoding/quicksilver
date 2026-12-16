//! `quickengine` — Standalone Zero-MLX-Serve `mlx_serve_engine_v1` C-ABI Engine Package.
//!
//! Zero dependency on `mlx-serve-kit`, `libmlx`, or `libmlxc`.
//! Implements the exact pinned C ABI of `mlx_serve_engine_v1` (`Threading.own_thread`) plus
//! `qs_engine_v1` alias and pluggable `QsModelVtable` so any host (`mlx-serve`, standalone
//! `quickstream`, or C/C++/Rust/Python/Swift/Go via FFI) can drive Quicksilver native models.

const std = @import("std");

pub const engine_abi = @import("engine_abi.zig");
pub const model_vtable = @import("model_vtable.zig");
pub const sampler = @import("sampler.zig");
pub const runtime = @import("runtime.zig");

// Core ABI re-exports
pub const version = engine_abi.version;
pub const no_token = engine_abi.no_token;
pub const kv_configured = engine_abi.kv_configured;
pub const entry_symbol = engine_abi.entry_symbol;
pub const qs_entry_symbol = engine_abi.qs_entry_symbol;
pub const Span = engine_abi.Span;
pub const Str = engine_abi.Str;
pub const Verdict = engine_abi.Verdict;
pub const Caps = engine_abi.Caps;
pub const Threading = engine_abi.Threading;
pub const Progress = engine_abi.Progress;
pub const Host = engine_abi.Host;
pub const Open = engine_abi.Open;
pub const Info = engine_abi.Info;
pub const Bias = engine_abi.Bias;
pub const Sampling = engine_abi.Sampling;
pub const GrammarKind = engine_abi.GrammarKind;
pub const MediaKind = engine_abi.MediaKind;
pub const EventKind = engine_abi.EventKind;
pub const Reason = engine_abi.Reason;
pub const Report = engine_abi.Report;
pub const Grammar = engine_abi.Grammar;
pub const Think = engine_abi.Think;
pub const ToolGate = engine_abi.ToolGate;
pub const Media = engine_abi.Media;
pub const CacheHint = engine_abi.CacheHint;
pub const Request = engine_abi.Request;
pub const Logprob = engine_abi.Logprob;
pub const Stats = engine_abi.Stats;
pub const Event = engine_abi.Event;
pub const Action = engine_abi.Action;
pub const Sink = engine_abi.Sink;
pub const Status = engine_abi.Status;
pub const Memory = engine_abi.Memory;
pub const Bill = engine_abi.Bill;
pub const Admission = engine_abi.Admission;
pub const Engine = engine_abi.Engine;
pub const span = engine_abi.span;
pub const items = engine_abi.items;
pub const needs = engine_abi.needs;
pub const missing = engine_abi.missing;
pub const refusal = engine_abi.refusal;

// Pluggable Model Vtable & Registry re-exports
pub const model_abi_version = model_vtable.model_abi_version;
pub const LogitsDtype = model_vtable.LogitsDtype;
pub const QsLogitsView = model_vtable.QsLogitsView;
pub const QsModelInfo = model_vtable.QsModelInfo;
pub const QsModelVtable = model_vtable.QsModelVtable;
pub const ModelRegistry = model_vtable.ModelRegistry;
pub const global_registry = &model_vtable.global_registry;

// Sampler re-exports
pub const Philox4x32 = sampler.Philox4x32;
pub const TokenHistory = sampler.TokenHistory;
pub const LoopDetectorConfig = sampler.LoopDetectorConfig;
pub const LoopMatch = sampler.LoopMatch;
pub const RepetitionLoopDetector = sampler.RepetitionLoopDetector;
pub const SamplerScratch = sampler.SamplerScratch;
pub const SpecVerifyOutcome = sampler.SpecVerifyOutcome;

// Runtime re-exports
pub const EngineRuntime = runtime.EngineRuntime;
pub const makeEngineTable = runtime.makeEngineTable;

// ── Exported C-ABI Engine Symbols ────────────────────────────────────────────

/// Pinned `mlx_serve_engine_v1` C-ABI dispatch table symbol.
pub export const mlx_serve_engine_v1: Engine = runtime.makeEngineTable();

/// Quicksilver alias to the exact same `Engine` dispatch table.
pub export const qs_engine_v1: Engine = runtime.makeEngineTable();

/// Function accessor returning `&qs_engine_v1` for FFI runtimes that prefer function symbols.
pub export fn qs_engine_get_v1() callconv(.c) *const Engine {
    return &qs_engine_v1;
}

/// Registers a `QsModelVtable` backend into the process-wide `quickengine` registry.
/// Returns `0` on success, `-1` if null/invalid, `-2` if already registered, `-3` if full.
pub export fn qs_engine_register_model(vtable: ?*const QsModelVtable) callconv(.c) c_int {
    const vt = vtable orelse return -1;
    model_vtable.global_registry.register(vt) catch |err| return switch (err) {
        error.InvalidVtable => -1,
        error.AlreadyRegistered => -2,
        error.RegistryFull => -3,
    };
    return 0;
}

/// Unregisters a previously registered model backend by name.
/// Returns `0` if removed, `-1` if not found or invalid args.
pub export fn qs_engine_unregister_model(name_ptr: ?[*]const u8, name_len: usize) callconv(.c) c_int {
    const p = name_ptr orelse return -1;
    if (name_len == 0) return -1;
    return if (model_vtable.global_registry.unregister(p[0..name_len])) 0 else -1;
}

/// Returns the number of currently registered `QsModelVtable` backends.
pub export fn qs_engine_registered_model_count() callconv(.c) usize {
    return model_vtable.global_registry.count();
}

test {
    _ = engine_abi;
    _ = model_vtable;
    _ = sampler;
    _ = runtime;
}
