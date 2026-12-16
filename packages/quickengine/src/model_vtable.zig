//! Pluggable C-ABI Model Backend Vtable (`QsModelVtable`) and thread-safe `ModelRegistry`.
//!
//! Model backends (such as Qwen4-HINT8 Native Metal, Llama, DeepSeek, or GLM running on
//! Quicksilver) implement `QsModelVtable` and register with `quickengine` without touching
//! `mlx-serve-kit`, `libmlx`, or `libmlxc`.

const std = @import("std");
const abi = @import("engine_abi.zig");

pub const model_abi_version: u32 = 1;

pub const LogitsDtype = enum(u8) {
    f32 = 0,
    f16 = 1,
};

/// Borrowed view over a single next-token logits row returned by `prefill`, `decode_step`,
/// or `verify_step`. Valid until the next model call on the same engine thread.
pub const QsLogitsView = extern struct {
    ptr: ?*const anyopaque = null,
    len: u32 = 0,
    dtype: LogitsDtype = .f32,

    /// Copies the logits row into `dst` as `f32`, converting from `f16` when needed.
    pub fn copyToF32(self: QsLogitsView, dst: []f32) error{ InvalidLogits, BufferTooSmall }![]f32 {
        const raw = self.ptr orelse return error.InvalidLogits;
        const n: usize = self.len;
        if (n == 0) return error.InvalidLogits;
        if (dst.len < n) return error.BufferTooSmall;
        switch (self.dtype) {
            .f32 => {
                const src: [*]const f32 = @ptrCast(@alignCast(raw));
                @memcpy(dst[0..n], src[0..n]);
            },
            .f16 => {
                const src: [*]const f16 = @ptrCast(@alignCast(raw));
                for (0..n) |i| {
                    dst[i] = @floatCast(src[i]);
                }
            },
        }
        return dst[0..n];
    }

    pub fn fromF32(slice: []const f32) QsLogitsView {
        return .{
            .ptr = if (slice.len > 0) @ptrCast(slice.ptr) else null,
            .len = @intCast(slice.len),
            .dtype = .f32,
        };
    }

    pub fn fromF16(slice: []const f16) QsLogitsView {
        return .{
            .ptr = if (slice.len > 0) @ptrCast(slice.ptr) else null,
            .len = @intCast(slice.len),
            .dtype = .f16,
        };
    }
};

/// Metadata populated by `QsModelVtable.open`. Borrowed slices remain valid until `close`.
pub const QsModelInfo = extern struct {
    size: u32 = @sizeOf(QsModelInfo),
    name: abi.Str = .{},
    version: abi.Str = .{},
    startup: abi.Str = .{},
    vocab_size: u32 = 0,
    context_window: u32 = 0,
    max_concurrent: u32 = 1,
    prefill_chunk_size: u32 = 512,
    max_draft_tokens: u32 = 0,
    embedding_dims: u32 = 0,
    eos: abi.Span(u32) = .{},
    has_prefix_cache: bool = false,
    owns_tokenizer: bool = false,
    owns_template: bool = false,
};

/// Pure C-ABI model backend vtable plugged into `quickengine`.
pub const QsModelVtable = extern struct {
    size: u32 = @sizeOf(QsModelVtable),
    version: u32 = model_abi_version,

    name: abi.Str = .{},
    model_version: abi.Str = .{},

    // Discovery & lifecycle
    probe: *const fn (model_dir: abi.Str, config_json: abi.Str, out: *abi.Verdict) callconv(.c) bool,
    load_bytes: *const fn (o: *const abi.Open, bytes: *u64) callconv(.c) abi.Verdict,
    context_for: ?*const fn (o: *const abi.Open, out: *u32) callconv(.c) abi.Verdict = null,
    open: *const fn (o: *const abi.Open, out_info: *QsModelInfo, out_verdict: *abi.Verdict) callconv(.c) ?*anyopaque,
    close: *const fn (model: *anyopaque) callconv(.c) void,

    // KV / recurrent slot lifecycle
    alloc_slot: *const fn (
        model: *anyopaque,
        req_id: u64,
        prompt: abi.Span(u32),
        cache_hint: *const abi.CacheHint,
        out_slot: *u32,
        out_cached: *u32,
    ) callconv(.c) abi.Verdict,
    free_slot: *const fn (model: *anyopaque, slot: u32, keep_prefix: bool, cache_key: u64) callconv(.c) void,
    rewind_slot: *const fn (model: *anyopaque, slot: u32, new_len: u32) callconv(.c) abi.Verdict,

    // Execution (called exclusively from the engine's worker thread)
    prefill: *const fn (
        model: *anyopaque,
        slot: u32,
        tokens: abi.Span(u32),
        pos_offset: u32,
        is_last_chunk: bool,
        out_logits: *QsLogitsView,
    ) callconv(.c) abi.Verdict,
    decode_step: *const fn (
        model: *anyopaque,
        slots: abi.Span(u32),
        tokens: abi.Span(u32),
        out_logits: [*]QsLogitsView,
    ) callconv(.c) abi.Verdict,

    // Optional speculative drafting & target verification
    draft_step: ?*const fn (
        model: *anyopaque,
        slot: u32,
        last_token: u32,
        max_draft: u32,
        out_draft_tokens: [*]u32,
        out_draft_probs: ?[*]f32,
        out_n_draft: *u32,
    ) callconv(.c) abi.Verdict = null,
    verify_step: ?*const fn (
        model: *anyopaque,
        slot: u32,
        root_token: u32,
        draft_tokens: abi.Span(u32),
        out_logits: [*]QsLogitsView,
    ) callconv(.c) abi.Verdict = null,

    // Thread-safe host telemetry & pressure trim (memory_stats NEVER touches GPU)
    memory_stats: *const fn (model: *anyopaque, out: *abi.Memory) callconv(.c) void,
    trim: ?*const fn (model: *anyopaque, want_bytes: u64) callconv(.c) u64 = null,

    // Optional tokenizer / chat template / report hooks
    tokenize: ?*const fn (model: *anyopaque, text: abi.Str, specials: bool, out: [*]u32, cap: usize) callconv(.c) usize = null,
    token_bytes: ?*const fn (model: *anyopaque, token: u32) callconv(.c) abi.Str = null,
    chat_template: ?*const fn (model: *anyopaque) callconv(.c) abi.Str = null,
    report_json: ?*const fn (model: *anyopaque, what: abi.Report, out: *abi.Str) callconv(.c) void = null,

    pub fn validate(self: *const QsModelVtable) bool {
        return self.size >= @sizeOf(QsModelVtable) and
            self.version == model_abi_version and
            self.name.len > 0;
    }
};

// ── Thread-Safe Global Model Backend Registry ────────────────────────────────

const reg_io = std.Io.Threaded.global_single_threaded.io();
pub const max_registered_models: usize = 64;

pub const ModelRegistry = struct {
    mu: std.Io.Mutex = .init,
    entries: [max_registered_models]?*const QsModelVtable = @splat(null),
    len: usize = 0,

    pub fn register(self: *ModelRegistry, vt: *const QsModelVtable) error{ InvalidVtable, AlreadyRegistered, RegistryFull }!void {
        if (!vt.validate()) return error.InvalidVtable;
        const name = abi.items(u8, vt.name);
        self.mu.lockUncancelable(reg_io);
        defer self.mu.unlock(reg_io);
        for (self.entries[0..self.len]) |slot| {
            if (slot) |existing| {
                if (std.mem.eql(u8, abi.items(u8, existing.name), name)) {
                    return error.AlreadyRegistered;
                }
            }
        }
        if (self.len >= max_registered_models) return error.RegistryFull;
        self.entries[self.len] = vt;
        self.len += 1;
    }

    pub fn unregister(self: *ModelRegistry, name: []const u8) bool {
        self.mu.lockUncancelable(reg_io);
        defer self.mu.unlock(reg_io);
        var i: usize = 0;
        while (i < self.len) : (i += 1) {
            if (self.entries[i]) |existing| {
                if (std.mem.eql(u8, abi.items(u8, existing.name), name)) {
                    var j = i;
                    while (j + 1 < self.len) : (j += 1) {
                        self.entries[j] = self.entries[j + 1];
                    }
                    self.entries[self.len - 1] = null;
                    self.len -= 1;
                    return true;
                }
            }
        }
        return false;
    }

    pub fn count(self: *ModelRegistry) usize {
        self.mu.lockUncancelable(reg_io);
        defer self.mu.unlock(reg_io);
        return self.len;
    }

    pub fn clear(self: *ModelRegistry) void {
        self.mu.lockUncancelable(reg_io);
        defer self.mu.unlock(reg_io);
        self.entries = @splat(null);
        self.len = 0;
    }

    /// Probes registered model backends in registration order (outside the registry lock
    /// by snapshotting pointers first) and returns the first claiming vtable.
    pub fn findForProbe(self: *ModelRegistry, model_dir: abi.Str, config_json: abi.Str, out_verdict: *abi.Verdict) ?*const QsModelVtable {
        var snapshot: [max_registered_models]*const QsModelVtable = undefined;
        var n: usize = 0;
        {
            self.mu.lockUncancelable(reg_io);
            defer self.mu.unlock(reg_io);
            for (self.entries[0..self.len]) |slot| {
                if (slot) |vt| {
                    snapshot[n] = vt;
                    n += 1;
                }
            }
        }
        if (n == 0) {
            out_verdict.* = abi.Verdict.refuse(.unsupported, "no quickengine model backend registered");
            return null;
        }
        var last_refusal: abi.Verdict = abi.Verdict.refuse(.unsupported, "no registered model backend claimed this model");
        for (snapshot[0..n]) |vt| {
            var v: abi.Verdict = .{};
            if (vt.probe(model_dir, config_json, &v)) {
                out_verdict.* = .{};
                return vt;
            }
            if (!v.isOk()) last_refusal = v;
        }
        out_verdict.* = last_refusal;
        return null;
    }
};

pub var global_registry: ModelRegistry = .{};

// ── Unit Tests ───────────────────────────────────────────────────────────────

const testing = std.testing;

test "model_vtable: QsLogitsView converts f32 and f16 cleanly" {
    const src32 = [_]f32{ 1.25, -2.5, 0.0, 42.0 };
    var dst: [4]f32 = undefined;
    const out32 = try QsLogitsView.fromF32(&src32).copyToF32(&dst);
    try testing.expectEqualSlices(f32, &src32, out32);

    const src16 = [_]f16{ 1.5, -0.5, 3.0, 0.25 };
    const out16 = try QsLogitsView.fromF16(&src16).copyToF32(&dst);
    try testing.expectEqualSlices(f32, &.{ 1.5, -0.5, 3.0, 0.25 }, out16);

    try testing.expectError(error.InvalidLogits, (QsLogitsView{}).copyToF32(&dst));
    var small: [2]f32 = undefined;
    try testing.expectError(error.BufferTooSmall, QsLogitsView.fromF32(&src32).copyToF32(&small));
}

test "model_vtable: registry register, probe, duplicate rejection, and unregister" {
    const Dummy = struct {
        fn probe(model_dir: abi.Str, _: abi.Str, out: *abi.Verdict) callconv(.c) bool {
            if (std.mem.eql(u8, abi.items(u8, model_dir), "/models/dummy")) return true;
            out.* = abi.Verdict.refuse(.unsupported, "not dummy");
            return false;
        }
        fn loadBytes(_: *const abi.Open, bytes: *u64) callconv(.c) abi.Verdict {
            bytes.* = 1024;
            return .{};
        }
        fn open(_: *const abi.Open, _: *QsModelInfo, _: *abi.Verdict) callconv(.c) ?*anyopaque {
            return null;
        }
        fn close(_: *anyopaque) callconv(.c) void {}
        fn allocSlot(_: *anyopaque, _: u64, _: abi.Span(u32), _: *const abi.CacheHint, _: *u32, _: *u32) callconv(.c) abi.Verdict {
            return .{};
        }
        fn freeSlot(_: *anyopaque, _: u32, _: bool, _: u64) callconv(.c) void {}
        fn rewindSlot(_: *anyopaque, _: u32, _: u32) callconv(.c) abi.Verdict {
            return .{};
        }
        fn prefill(_: *anyopaque, _: u32, _: abi.Span(u32), _: u32, _: bool, _: *QsLogitsView) callconv(.c) abi.Verdict {
            return .{};
        }
        fn decodeStep(_: *anyopaque, _: abi.Span(u32), _: abi.Span(u32), _: [*]QsLogitsView) callconv(.c) abi.Verdict {
            return .{};
        }
        fn memStats(_: *anyopaque, out: *abi.Memory) callconv(.c) void {
            out.* = .{};
        }

        const vt: QsModelVtable = .{
            .name = abi.Str.of("dummy-test"),
            .model_version = abi.Str.of("0.1.0"),
            .probe = probe,
            .load_bytes = loadBytes,
            .open = open,
            .close = close,
            .alloc_slot = allocSlot,
            .free_slot = freeSlot,
            .rewind_slot = rewindSlot,
            .prefill = prefill,
            .decode_step = decodeStep,
            .memory_stats = memStats,
        };
    };

    var reg: ModelRegistry = .{};
    var v: abi.Verdict = .{};
    try testing.expect(reg.findForProbe(abi.Str.of("/models/dummy"), .{}, &v) == null);
    try testing.expectEqual(abi.Verdict.Code.unsupported, v.code);

    try reg.register(&Dummy.vt);
    try testing.expectEqual(@as(usize, 1), reg.count());
    try testing.expectError(error.AlreadyRegistered, reg.register(&Dummy.vt));

    const found = reg.findForProbe(abi.Str.of("/models/dummy"), .{}, &v);
    try testing.expect(found == &Dummy.vt);
    try testing.expect(v.isOk());

    const miss = reg.findForProbe(abi.Str.of("/models/other"), .{}, &v);
    try testing.expect(miss == null);
    try testing.expectEqualStrings("not dummy", abi.items(u8, v.why));

    try testing.expect(reg.unregister("dummy-test"));
    try testing.expect(!reg.unregister("dummy-test"));
    try testing.expectEqual(@as(usize, 0), reg.count());
}
