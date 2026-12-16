//! `quicksilver.mlx` — Production-Speed, 100% Native Metal (Zero-MLX) `mlx-c` ABI Runtime.
//!
//! Runs directly on Quicksilver's HAL + epoch-fenced `SlabPool` + auto-pipelined single-queue
//! command stream with ZERO dependency on Apple's `libmlx` or `libmlxc`.
//!
//! Architecture:
//! - Auto-pipelined single-queue `ActiveStream`: keeps an open `CommandBuffer` + `Encoder` on
//!   `ctx.queue`, auto-committing asynchronously (`signalSharedEvent` + `commitAsync`, ZERO wait)
//!   every `N` dispatches (adaptive: default 512 for decode/DFlash2; early-kick 48 then 2048 when CB
//!   contains a heavy prefill op >= 4M elems, env `QS_PREFILL_CB_DISPATCHES` / `QUICKSILVER_PREFILL_CB_DISPATCHES`
//!   and `QS_PREFILL_EARLY_KICK` / `QUICKSILVER_PREFILL_EARLY_KICK`)
//!   and on `mlx_eval` / `mlx_async_eval` so GPU executes Layer `k` while CPU encodes Layer `k+1`.
//! - Host readback (`mlx_array_data_*`, `mlx_array_item_*`) checks the owning box's `write_epoch`
//!   against `pool.completedEpoch()`: static weights (`write_epoch == 0`) and completed tensors
//!   return immediately with ZERO GPU stall; in-flight tensors flush + wait on `last_inflight_cb`.
//! - All temporary/output `ArrayBox` storage allocates from `root.pool.SlabPool` and returns to
//!   `pool.release(pb, last_use_epoch)` on refcount drop — zero `newBufferWithLength` stalls and
//!   zero use-after-free.
//! - Seamless `ActiveSession` (`beginSession`/`endSession`) override for arena/graph capture.
//! - 100% deterministic kernels (zero float atomics, deterministic reductions & Threefry2x32-20).

const std = @import("std");
const builtin = @import("builtin");
const ext = @import("../ext/root.zig");
const root = @import("../root.zig");

pub const ELEM_OPS_MSL = @embedFile("../metal/qs_elem_ops.metal");

// ── Exact `mlx-c` ABI Types (matching `include/mlx/c/*.h`) ───────────────────

pub const mlx_array = extern struct { ctx: ?*anyopaque = null };
pub const mlx_stream = extern struct { ctx: ?*anyopaque = null };
pub const mlx_device = extern struct { ctx: ?*anyopaque = null };
pub const mlx_device_info = extern struct { ctx: ?*anyopaque = null };
pub const mlx_string = extern struct { ctx: ?*anyopaque = null };
pub const mlx_vector_array = extern struct { ctx: ?*anyopaque = null };
pub const mlx_vector_string = extern struct { ctx: ?*anyopaque = null };
pub const mlx_closure = extern struct { ctx: ?*anyopaque = null };
pub const mlx_compile_cache = extern struct { ctx: ?*anyopaque = null };
pub const mlx_map_string_to_array = extern struct { ctx: ?*anyopaque = null };
pub const mlx_map_string_to_string = extern struct { ctx: ?*anyopaque = null };
pub const mlx_map_string_to_array_iterator = extern struct { ctx: ?*anyopaque = null, map_ctx: ?*anyopaque = null };
pub const mlx_fast_metal_kernel = extern struct { ctx: ?*anyopaque = null };
pub const mlx_fast_metal_kernel_config = extern struct { ctx: ?*anyopaque = null };

pub const mlx_error_handler_func = ?*const fn ([*:0]const u8, ?*anyopaque) callconv(.c) void;

pub const mlx_device_type = enum(c_int) {
    cpu = 0,
    gpu = 1,
};

pub const mlx_dtype = enum(c_int) {
    bool_ = 0,
    uint8 = 1,
    uint16 = 2,
    uint32 = 3,
    uint64 = 4,
    int8 = 5,
    int16 = 6,
    int32 = 7,
    int64 = 8,
    float16 = 9,
    float32 = 10,
    float64 = 11,
    bfloat16 = 12,
    complex64 = 13,
};

pub const mlx_optional_int = extern struct {
    value: c_int = 0,
    has_value: bool = false,

    pub fn none() mlx_optional_int {
        return .{ .value = 0, .has_value = false };
    }
    pub fn some(v: c_int) mlx_optional_int {
        return .{ .value = v, .has_value = true };
    }
};

pub const mlx_optional_float = extern struct {
    value: f32 = 0,
    has_value: bool = false,

    pub fn none() mlx_optional_float {
        return .{ .value = 0, .has_value = false };
    }
    pub fn some(v: f32) mlx_optional_float {
        return .{ .value = v, .has_value = true };
    }
};

pub const mlx_optional_dtype = extern struct {
    value: mlx_dtype = .float32,
    has_value: bool = false,

    pub fn none() mlx_optional_dtype {
        return .{ .value = .float32, .has_value = false };
    }
    pub fn some(v: mlx_dtype) mlx_optional_dtype {
        return .{ .value = v, .has_value = true };
    }
};

pub fn toQsDType(dt: mlx_dtype) ext.Error!ext.DType {
    return switch (dt) {
        .bool_ => .bool_,
        .uint8 => .uint8,
        .uint16 => .uint16,
        .uint32 => .uint32,
        .uint64 => .uint64,
        .int8 => .int8,
        .int16 => .int16,
        .int32 => .int32,
        .int64 => .int64,
        .float16 => .float16,
        .float32 => .float32,
        .bfloat16 => .bfloat16,
        .float64, .complex64 => ext.Error.InvalidDType,
    };
}

pub fn fromQsDType(dt: ext.DType) mlx_dtype {
    return switch (dt) {
        .bool_ => .bool_,
        .uint8 => .uint8,
        .uint16 => .uint16,
        .uint32 => .uint32,
        .uint64 => .uint64,
        .int8 => .int8,
        .int16 => .int16,
        .int32 => .int32,
        .int64 => .int64,
        .float16 => .float16,
        .float32 => .float32,
        .bfloat16 => .bfloat16,
    };
}

fn isFloatDType(dt: ext.DType) bool {
    return dt == .float16 or dt == .bfloat16 or dt == .float32;
}

fn promoteDType(a: ext.DType, b: ext.DType) ext.DType {
    if (a == b) return a;
    if (a == .float32 or b == .float32) return .float32;
    if ((a == .float16 and b == .bfloat16) or (a == .bfloat16 and b == .float16)) return .float32;
    if (a == .bfloat16 or b == .bfloat16) return .bfloat16;
    if (a == .float16 or b == .float16) return .float16;
    if (a == .bool_) return b;
    if (b == .bool_) return a;
    if (a == .int64 or b == .int64) return .int64;
    if (a == .uint64 or b == .uint64) {
        if (a == .int8 or a == .int16 or a == .int32 or b == .int8 or b == .int16 or b == .int32) return .float32;
        return .uint64;
    }
    if ((a == .int32 and b == .uint32) or (a == .uint32 and b == .int32)) return .int64;
    if (a == .int32 or b == .int32) return .int32;
    if (a == .uint32 or b == .uint32) return .uint32;
    if (a == .int16 or b == .int16) return .int16;
    if (a == .uint16 or b == .uint16) return .uint16;
    if (a == .int8 or b == .int8) return .int8;
    return .uint8;
}

// ── Diagnostics, Error Latch & `kit.mlx` Helpers ─────────────────────────────

pub var op_count: std.atomic.Value(u64) = .init(0);

var g_err_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_err_latched: std.atomic.Value(bool) = .init(false);
var g_err_buf: [512]u8 = @splat(0);
var g_err_len: usize = 0;
var g_err_handler: mlx_error_handler_func = null;
var g_err_handler_data: ?*anyopaque = null;
var g_err_handler_dtor: ?*const fn (?*anyopaque) callconv(.c) void = null;
var g_latch_fault_rem: u64 = 0;
var g_latch_fault_fired: bool = false;

fn recordError(msg: []const u8) void {
    _ = std.c.pthread_mutex_lock(&g_err_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_err_mu);
    if (!g_err_latched.load(.acquire)) {
        const n = @min(msg.len, g_err_buf.len - 1);
        @memcpy(g_err_buf[0..n], msg[0..n]);
        g_err_buf[n] = 0;
        g_err_len = n;
        g_err_latched.store(true, .release);
    }
    if (g_err_handler) |h| {
        h(@ptrCast(&g_err_buf), g_err_handler_data);
    }
}

fn failErr(msg: []const u8) c_int {
    recordError(msg);
    return -1;
}

pub fn mlx_set_error_handler(
    handler: mlx_error_handler_func,
    data: ?*anyopaque,
    dtor: ?*const fn (?*anyopaque) callconv(.c) void,
) callconv(.c) void {
    var old_data: ?*anyopaque = null;
    var old_dtor: ?*const fn (?*anyopaque) callconv(.c) void = null;
    {
        _ = std.c.pthread_mutex_lock(&g_err_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_err_mu);
        old_data = g_err_handler_data;
        old_dtor = g_err_handler_dtor;
        g_err_handler = handler;
        g_err_handler_data = data;
        g_err_handler_dtor = dtor;
    }
    if (old_dtor) |d| {
        d(old_data);
    }
}

pub fn installErrorHandler() void {}

pub fn errorPending() bool {
    return g_err_latched.load(.acquire);
}

pub fn takeError(buf: []u8) ?[]const u8 {
    if (!g_err_latched.load(.acquire)) return null;
    _ = std.c.pthread_mutex_lock(&g_err_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_err_mu);
    if (!g_err_latched.load(.acquire)) return null;
    const n = @min(g_err_len, buf.len);
    @memcpy(buf[0..n], g_err_buf[0..n]);
    g_err_len = 0;
    g_err_latched.store(false, .release);
    return buf[0..n];
}

pub fn dropLatchedErrorUnless(had_error: bool) void {
    if (!had_error and errorPending()) {
        var tmp: [512]u8 = undefined;
        _ = takeError(&tmp);
    }
}

pub fn latchErrorForTest(msg: [:0]const u8) void {
    recordError(std.mem.span(msg.ptr));
}

pub fn armLatchingFaultForTest(k: u64) void {
    g_latch_fault_rem = k;
    g_latch_fault_fired = false;
}

pub fn latchingFaultFiredForTest() bool {
    return g_latch_fault_fired;
}

pub fn check(ret: c_int) !void {
    _ = op_count.fetchAdd(1, .monotonic);
    if (ret != 0) return error.MlxError;
    if (comptime builtin.is_test) {
        if (g_latch_fault_rem > 0) {
            g_latch_fault_rem -= 1;
            if (g_latch_fault_rem == 0) {
                g_latch_fault_fired = true;
                recordError("injected latching mlx-c raise (test only)");
                return error.MlxError;
            }
        }
    }
}

// ── Auto-Pipelined Single-Queue Stream + 16-Entry Epoch Ring + TinyConstRing ─

const DEFAULT_CB_DISPATCHES: u32 = 48;
const DEFAULT_GRAPH_CB_DISPATCHES: u32 = 2048;
const DEFAULT_PREFILL_EARLY_KICK_DISPATCHES: u32 = 64;
const DEFAULT_PREFILL_CB_DISPATCHES: u32 = 4096;
// True prefill threshold (>= 4M elems, e.g. 2048 tokens * 2048 hidden) so eager decode/commit/draft
// tensors (GDN state_out 524K elems, DFlash2 attn split partials 704K elems) keep 48-dispatch CBs,
// while precompiled NativeGraph decode CBs coalesce up to DEFAULT_GRAPH_CB_DISPATCHES.
const HEAVY_OP_ELEM_THRESHOLD: usize = 4 * 1024 * 1024;
const DEFAULT_ASYNC_EVAL_MIN_DISPATCHES: u32 = 4096;
const DEFAULT_DIRECT_EARLY_KICK: u32 = 64;
const BARRIER_TRACK_CAP: usize = 512;
const INFLIGHT_RING_LEN: usize = 128;
const INFLIGHT_RING_MASK: usize = INFLIGHT_RING_LEN - 1;

const TINY_CONST_MAX_BYTES: usize = 256;
const TINY_CONST_SLOT_BYTES: usize = 256;
const TINY_CONST_RING_BYTES: usize = 4 * 1024 * 1024; // 4 MiB pre-registered shared ring
const TINY_CONST_NUM_SLOTS: usize = TINY_CONST_RING_BYTES / TINY_CONST_SLOT_BYTES; // 16,384 slots
const MED_CONST_MAX_BYTES: usize = 4096;
const MED_CONST_SLOT_BYTES: usize = 4096;
const MED_CONST_RING_BYTES: usize = 4 * 1024 * 1024; // 4 MiB pre-registered shared ring (B=64/128 QSA/DFlash2 metadata)
const MED_CONST_NUM_SLOTS: usize = MED_CONST_RING_BYTES / MED_CONST_SLOT_BYTES; // 1,024 slots
const TINY_CONST_PROBE_LIMIT: usize = 64;

const TinyConstSlot = struct {
    slot_idx: u16,
    byte_offset: usize,
    mtl_buf: *anyopaque,
    host_ptr: [*]u8,
};

const MAX_GPU_STREAMS: usize = root.pool.MAX_STREAMS;
const EpochVec = root.pool.EpochVec;
const ZERO_EPOCHS = root.pool.ZERO_EPOCHS;

/// Pre-registered shared Metal ring buffer for host-created metadata arrays (tier 0: <= 256 B, tier 1: <= 4 KiB).
/// Tracks live references AND per-stream retired GPU epochs per slot so permanent constants
/// are never clobbered and ephemeral per-step arrays never invoke `newBuffer` + `commitResidency`.
fn ConstRing(comptime slot_bytes: usize, comptime num_slots: usize) type {
    comptime {
        std.debug.assert(num_slots > 0 and (num_slots & (num_slots - 1)) == 0);
        std.debug.assert(num_slots <= std.math.maxInt(u16) + 1);
    }
    const ring_bytes: usize = slot_bytes * num_slots;
    return struct {
        const Self = @This();
        mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
        buf: ?ext.Buffer = null,
        queue_raw: ?*anyopaque = null,
        is_metal: bool = false,
        cursor: usize = 0,
        slot_in_use: [num_slots]bool = @splat(false),
        slot_retired_epochs: [num_slots]EpochVec = @splat(ZERO_EPOCHS),

        fn initInPlace(self: *Self, ctx: *root.Context) void {
            self.mu = std.c.PTHREAD_MUTEX_INITIALIZER;
            self.buf = null;
            self.queue_raw = ctx.queue.raw;
            self.is_metal = (ctx.dev.info.backend == .metal);
            self.cursor = 0;
            @memset(&self.slot_in_use, false);
            @memset(&self.slot_retired_epochs, ZERO_EPOCHS);
            if (!ctx.dev.info.has_unified_memory) return;
            const b = ext.Buffer.alloc(ctx.dev, ring_bytes) catch return;
            if (b.ptr == null) {
                var tmp = b;
                tmp.deinit();
                return;
            }
            if (self.is_metal) {
                root.backend.metal.makeBufferResident(ctx.queue.raw, b.raw);
                root.backend.metal.commitResidency(ctx.queue.raw);
            }
            self.buf = b;
        }

        fn deinit(self: *Self) void {
            _ = std.c.pthread_mutex_lock(&self.mu);
            if (self.buf) |*b| {
                if (self.is_metal) {
                    if (self.queue_raw) |qr| {
                        root.backend.metal.evictBufferResident(qr, b.raw);
                        root.backend.metal.commitResidency(qr);
                    }
                }
                b.deinit();
                self.buf = null;
            }
            _ = std.c.pthread_mutex_unlock(&self.mu);
            _ = std.c.pthread_mutex_destroy(&self.mu);
        }

        inline fn slotReady(retired: EpochVec, completed: EpochVec) bool {
            inline for (0..MAX_GPU_STREAMS) |k| {
                if (retired[k] > completed[k]) return false;
            }
            return true;
        }

        fn allocSlot(self: *Self, completed_eps: EpochVec) ?TinyConstSlot {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            const b = self.buf orelse return null;
            const base_ptr = b.ptr orelse return null;

            const start = self.cursor;
            var probe: usize = 0;
            while (probe < TINY_CONST_PROBE_LIMIT) : (probe += 1) {
                const idx = (start + probe) & (num_slots - 1);
                if (!self.slot_in_use[idx] and slotReady(self.slot_retired_epochs[idx], completed_eps)) {
                    self.slot_in_use[idx] = true;
                    self.cursor = (idx + 1) & (num_slots - 1);
                    const off = idx * slot_bytes;
                    return .{
                        .slot_idx = @intCast(idx),
                        .byte_offset = off,
                        .mtl_buf = b.raw,
                        .host_ptr = base_ptr + off,
                    };
                }
            }
            // Advance cursor past a contiguous pinned/in-flight block so immediate retry and
            // subsequent allocations scan free regions instead of re-probing the same 64 busy slots.
            self.cursor = (start + TINY_CONST_PROBE_LIMIT) & (num_slots - 1);
            return null;
        }

        fn releaseSlot(self: *Self, slot_idx: u16, last_use_eps: EpochVec) void {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            const idx: usize = slot_idx;
            if (idx < num_slots) {
                self.slot_retired_epochs[idx] = last_use_eps;
                self.slot_in_use[idx] = false;
            }
        }
    };
}

const TinyConstRing = ConstRing(TINY_CONST_SLOT_BYTES, TINY_CONST_NUM_SLOTS);
const MedConstRing = ConstRing(MED_CONST_SLOT_BYTES, MED_CONST_NUM_SLOTS);

const InflightCb = struct {
    epoch: u64 = 0,
    cb: ?ext.CommandBuffer = null,
};

fn resolveCbDispatchThreshold() u32 {
    if (std.c.getenv("QS_CB_DISPATCHES")) |p| {
        const s = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
        if (std.fmt.parseInt(u32, s, 10)) |v| {
            return std.math.clamp(v, 1, 4096);
        } else |_| {}
    }
    return DEFAULT_CB_DISPATCHES;
}

fn resolveGraphCbDispatchThreshold() u32 {
    if (std.c.getenv("QS_GRAPH_CB_DISPATCHES")) |p| {
        const s = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
        if (std.fmt.parseInt(u32, s, 10)) |v| {
            return std.math.clamp(v, 1, 8192);
        } else |_| {}
    }
    if (std.c.getenv("QS_CB_DISPATCHES")) |p| {
        const s = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
        if (std.fmt.parseInt(u32, s, 10)) |v| {
            return std.math.clamp(v, 1, 8192);
        } else |_| {}
    }
    return DEFAULT_GRAPH_CB_DISPATCHES;
}

fn resolvePrefillCbDispatchThreshold() u32 {
    const env_val = std.c.getenv("QS_PREFILL_CB_DISPATCHES") orelse std.c.getenv("QUICKSILVER_PREFILL_CB_DISPATCHES");
    if (env_val) |p| {
        const s = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
        if (std.fmt.parseInt(u32, s, 10)) |v| {
            return std.math.clamp(v, 1, 8192);
        } else |_| {}
    }
    return DEFAULT_PREFILL_CB_DISPATCHES;
}

fn resolvePrefillEarlyKickThreshold() u32 {
    const env_val = std.c.getenv("QS_PREFILL_EARLY_KICK") orelse std.c.getenv("QUICKSILVER_PREFILL_EARLY_KICK");
    if (env_val) |p| {
        const s = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
        if (std.fmt.parseInt(u32, s, 10)) |v| {
            return std.math.clamp(v, 0, 8192);
        } else |_| {}
    }
    return DEFAULT_PREFILL_EARLY_KICK_DISPATCHES;
}

fn resolveAsyncEvalMinDispatches() u32 {
    if (std.c.getenv("QS_ASYNC_EVAL_MIN_DISPATCHES")) |p| {
        const s = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
        if (std.fmt.parseInt(u32, s, 10)) |v| {
            return std.math.clamp(v, 0, 4096);
        } else |_| {}
    }
    return DEFAULT_ASYNC_EVAL_MIN_DISPATCHES;
}

fn resolveDirectEarlyKick() u32 {
    const env_val = std.c.getenv("QS_DIRECT_EARLY_KICK") orelse std.c.getenv("QUICKSILVER_DIRECT_EARLY_KICK");
    if (env_val) |p| {
        const s = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
        if (std.fmt.parseInt(u32, s, 10)) |v| {
            return std.math.clamp(v, 0, 4096);
        } else |_| {}
    }
    return DEFAULT_DIRECT_EARLY_KICK;
}

var g_concurrent_override: std.atomic.Value(i8) = .init(-1);
var g_concurrent_env: std.atomic.Value(i8) = .init(-1);
var g_weight_residency_env: std.atomic.Value(i8) = .init(-1);
var g_multi_stream_env: std.atomic.Value(i8) = .init(-1);
var g_untracked_env: std.atomic.Value(i8) = .init(-1);
var g_unretained_cb_env: std.atomic.Value(i8) = .init(-1);

const WEIGHT_RESIDENCY_MAX_BYTES: usize = 8 * 1024 * 1024 * 1024; // 8 GiB cap (wires GPU weights/shards, never 38 GiB CPU tables)

fn isUntrackedBuffersEnabled() bool {
    const cached = g_untracked_env.load(.acquire);
    if (cached >= 0) return cached != 0;
    var enabled: bool = false;
    if (std.c.getenv("QUICKSILVER_UNTRACKED")) |p| {
        const s = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true") or std.mem.eql(u8, s, "on")) {
            enabled = true;
        }
    }
    g_untracked_env.store(if (enabled) 1 else 0, .release);
    return enabled;
}

fn isUnretainedCbEnabled() bool {
    const cached = g_unretained_cb_env.load(.acquire);
    if (cached >= 0) return cached != 0;
    var enabled: bool = false;
    if (std.c.getenv("QUICKSILVER_UNRETAINED_CB")) |p| {
        const s = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true") or std.mem.eql(u8, s, "on")) {
            enabled = true;
        }
    }
    g_unretained_cb_env.store(if (enabled) 1 else 0, .release);
    return enabled;
}

fn isMultiStreamEnabled() bool {
    const cached = g_multi_stream_env.load(.acquire);
    if (cached >= 0) return cached != 0;
    var enabled: bool = false;
    if (std.c.getenv("QUICKSILVER_MULTI_STREAM")) |p| {
        const s = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true") or std.mem.eql(u8, s, "on")) {
            enabled = true;
        }
    }
    g_multi_stream_env.store(if (enabled) 1 else 0, .release);
    return enabled;
}

/// Parses a default-ON boolean environment variable (`"0"`, `"false"`, `"off"` disable).
pub fn parseBoolEnvDefaultTrue(raw: ?[]const u8) bool {
    const p = raw orelse return true;
    const s = std.mem.trim(u8, p, " \t\r\n");
    if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false") or std.mem.eql(u8, s, "off")) {
        return false;
    }
    return true;
}

/// Returns whether lazy GPU residency wiring for `.managed_payload` (mmap weights) and `.owned_buf`
/// buffers (`<= WEIGHT_RESIDENCY_MAX_BYTES`) is enabled (default ON; opt-out via
/// `QUICKSILVER_WEIGHT_RESIDENCY=0`/`false`/`off`).
pub fn isWeightResidencyEnabled() bool {
    const cached = g_weight_residency_env.load(.acquire);
    if (cached >= 0) return cached != 0;
    const raw: ?[]const u8 = if (std.c.getenv("QUICKSILVER_WEIGHT_RESIDENCY")) |p| std.mem.span(p) else null;
    const enabled = parseBoolEnvDefaultTrue(raw);
    g_weight_residency_env.store(if (enabled) 1 else 0, .release);
    return enabled;
}

/// Test/diagnostic override for `MTLDispatchTypeConcurrent` encoders (`null` restores env default ON).
pub fn setConcurrentEncoderOverride(opt: ?bool) void {
    const v: i8 = if (opt) |b| (if (b) 1 else 0) else -1;
    g_concurrent_override.store(v, .release);
}

/// Returns whether `ActiveStream` and `NativeDirectSession` use `MTLDispatchTypeConcurrent`
/// (default ON; set `QS_CONCURRENT_ENCODER=0` to revert to serial for A/B testing).
pub fn isConcurrentEncoderEnabled() bool {
    const ov = g_concurrent_override.load(.acquire);
    if (ov >= 0) return ov != 0;
    const cached = g_concurrent_env.load(.acquire);
    if (cached >= 0) return cached != 0;
    var enabled: bool = true;
    if (std.c.getenv("QS_CONCURRENT_ENCODER")) |p| {
        const s = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false") or std.mem.eql(u8, s, "off")) {
            enabled = false;
        }
    }
    g_concurrent_env.store(if (enabled) 1 else 0, .release);
    return enabled;
}

/// Returns true iff input slot `idx` is writable under `write_in_mask`.
/// Critically, when `write_in_mask == 0` (strictly read-only inputs, e.g. 128-way concat),
/// slots `idx >= 31` are read-only rather than spuriously treated as writable.
inline fn isWriteInputSlot(write_in_mask: u32, idx: usize) bool {
    if (write_in_mask == 0) return false;
    if (idx >= 31) return write_in_mask == 0xFFFF_FFFF;
    return ((write_in_mask >> @as(u5, @intCast(idx))) & 1) != 0;
}

/// Dynamic primary-stream CB dispatch override (`0` = use `resolveCbDispatchThreshold()`).
/// Persisted across lazy `getRuntime()` init so pre-init `setStreamCbDispatches()` calls take effect.
var g_cb_dispatch_override: std.atomic.Value(u32) = .init(0);

/// Zero-allocation O(1) RAW/WAW/WAR hazard barrier tracker for `MTLDispatchTypeConcurrent` encoders.
/// Tracks base `mtl_buf` handles read and written since the last `memoryBarrierBuffers()` so
/// independent dispatches overlap across GPU cores while preserving 0-ULP bit-for-bit determinism.
pub const ConcurrentBarrierTracker = struct {
    enabled: bool = false,
    dirty_writes: [BARRIER_TRACK_CAP]*anyopaque = undefined,
    dirty_len: u16 = 0,
    recent_reads: [BARRIER_TRACK_CAP]*anyopaque = undefined,
    reads_len: u16 = 0,
    dirty_has_managed: bool = false,
    read_any_managed: bool = false,
    barrier_count: u32 = 0,

    pub fn reset(self: *ConcurrentBarrierTracker) void {
        self.dirty_len = 0;
        self.reads_len = 0;
        self.dirty_has_managed = false;
        self.read_any_managed = false;
    }

    inline fn containsPtr(slice: []const *anyopaque, ptr: *anyopaque) bool {
        for (slice) |p| {
            if (p == ptr) return true;
        }
        return false;
    }

    inline fn addUnique(arr: *[BARRIER_TRACK_CAP]*anyopaque, len: *u16, ptr: *anyopaque) bool {
        const cur: usize = len.*;
        for (arr[0..cur]) |p| {
            if (p == ptr) return true;
        }
        if (cur >= BARRIER_TRACK_CAP) return false;
        arr[cur] = ptr;
        len.* = @intCast(cur + 1);
        return true;
    }

    pub fn prepareOp(
        self: *ConcurrentBarrierTracker,
        enc: *ext.Encoder,
        inputs: []const *ArrayBox,
        outputs: []const *ArrayBox,
        write_in_mask: u32,
    ) void {
        if (!self.enabled) return;

        var need_barrier = false;
        const dirty_slice = self.dirty_writes[0..self.dirty_len];
        const reads_slice = self.recent_reads[0..self.reads_len];

        // Conservative barrier for custom kernels with unknown/all-inputs writable mask (`0xFFFF_FFFF`).
        if (write_in_mask == 0xFFFF_FFFF and inputs.len > 0 and (self.dirty_len > 0 or self.reads_len > 0 or self.read_any_managed or self.dirty_has_managed)) {
            need_barrier = true;
        }

        if (!need_barrier) {
            // Inputs: RAW against `dirty_writes`; writable inputs also check WAR against `recent_reads`.
            // Read-only `.managed_payload` weight reads skip O(N) `dirty_writes` scans whenever no
            // `.managed_payload` buffer has been written since the last barrier (`!dirty_has_managed`).
            for (inputs, 0..) |ib, idx| {
                const mb = ib.tensor.mtl_buf orelse continue;
                const is_managed = (ib.rootBox().storage == .managed_payload);
                const is_in_write = isWriteInputSlot(write_in_mask, idx);
                if (is_managed and !is_in_write) {
                    if (self.dirty_has_managed and containsPtr(dirty_slice, mb)) {
                        need_barrier = true;
                        break;
                    }
                    continue;
                }
                if (containsPtr(dirty_slice, mb)) {
                    need_barrier = true;
                    break;
                }
                if (is_in_write and ((is_managed and self.read_any_managed) or containsPtr(reads_slice, mb))) {
                    need_barrier = true;
                    break;
                }
            }
        }

        if (!need_barrier) {
            // Outputs: WAW against `dirty_writes` and WAR against `recent_reads` (or prior managed reads).
            for (outputs) |ob| {
                const mb = ob.tensor.mtl_buf orelse continue;
                const is_managed = (ob.rootBox().storage == .managed_payload);
                if ((is_managed and self.read_any_managed) or containsPtr(dirty_slice, mb) or containsPtr(reads_slice, mb)) {
                    need_barrier = true;
                    break;
                }
            }
        }

        if (need_barrier) {
            enc.memoryBarrierBuffers();
            self.barrier_count += 1;
            self.reset();
        }

        // Record this op's reads and writes; read-only `.managed_payload` weights set the 1-bit
        // `read_any_managed` flag instead of consuming `recent_reads[256]` slots.
        var overflow = false;
        for (inputs, 0..) |ib, idx| {
            const mb = ib.tensor.mtl_buf orelse continue;
            const is_managed = (ib.rootBox().storage == .managed_payload);
            const is_in_write = isWriteInputSlot(write_in_mask, idx);
            if (is_managed and !is_in_write) {
                self.read_any_managed = true;
                continue;
            }
            if (is_managed) self.read_any_managed = true;
            if (!addUnique(&self.recent_reads, &self.reads_len, mb)) {
                overflow = true;
                break;
            }
            if (is_in_write) {
                if (is_managed) self.dirty_has_managed = true;
                if (!addUnique(&self.dirty_writes, &self.dirty_len, mb)) {
                    overflow = true;
                    break;
                }
            }
        }
        if (!overflow) {
            for (outputs) |ob| {
                const mb = ob.tensor.mtl_buf orelse continue;
                if (ob.rootBox().storage == .managed_payload) self.dirty_has_managed = true;
                if (!addUnique(&self.dirty_writes, &self.dirty_len, mb)) {
                    overflow = true;
                    break;
                }
            }
        }

        if (overflow) {
            if (!need_barrier) {
                enc.memoryBarrierBuffers();
                self.barrier_count += 1;
            }
            self.reset();
            for (inputs, 0..) |ib, idx| {
                const mb = ib.tensor.mtl_buf orelse continue;
                const is_managed = (ib.rootBox().storage == .managed_payload);
                const is_in_write = isWriteInputSlot(write_in_mask, idx);
                if (is_managed and !is_in_write) {
                    self.read_any_managed = true;
                    continue;
                }
                if (is_managed) self.read_any_managed = true;
                _ = addUnique(&self.recent_reads, &self.reads_len, mb);
                if (is_in_write) {
                    if (is_managed) self.dirty_has_managed = true;
                    _ = addUnique(&self.dirty_writes, &self.dirty_len, mb);
                }
            }
            for (outputs) |ob| {
                const mb = ob.tensor.mtl_buf orelse continue;
                if (ob.rootBox().storage == .managed_payload) self.dirty_has_managed = true;
                _ = addUnique(&self.dirty_writes, &self.dirty_len, mb);
            }
        }
    }

    /// Entry RAW/WAW/WAR check before replaying a `NativeGraph` directly into an open
    /// `MTLDispatchTypeConcurrent` encoder. Covers dynamic inputs (read/write), fresh
    /// output buffers (WAR/WAW against LIFO SlabPool reuse), the graph's persistent
    /// `exec_arena` (prevents same-graph WAW/WAR on back-to-back replays in one CB),
    /// mutable external buffers, and retained external constant/pool boxes.
    pub fn prepareGraphReplay(
        self: *ConcurrentBarrierTracker,
        enc: *ext.Encoder,
        in_boxes: []const *ArrayBox,
        in_is_write: []const bool,
        fresh_outs: []const ?*ArrayBox,
        exec_arena_raw: ?*anyopaque,
        ext_write_bufs: []const *anyopaque,
        mutable_retained_bufs: []const *anyopaque,
        has_managed_retained: bool,
        ext_write_has_managed: bool,
    ) void {
        if (!self.enabled) return;
        if (self.dirty_len == 0 and self.reads_len == 0 and !self.dirty_has_managed and !self.read_any_managed) return;

        var need_barrier = false;
        const dirty_slice = self.dirty_writes[0..self.dirty_len];
        const reads_slice = self.recent_reads[0..self.reads_len];

        if ((has_managed_retained and self.dirty_has_managed) or
            (ext_write_has_managed and self.read_any_managed))
        {
            need_barrier = true;
        }
        if (!need_barrier) {
            if (exec_arena_raw) |er| {
                if (containsPtr(dirty_slice, er) or containsPtr(reads_slice, er)) {
                    need_barrier = true;
                }
            }
        }
        if (!need_barrier) {
            for (in_boxes, 0..) |ib, idx| {
                const mb = ib.tensor.mtl_buf orelse continue;
                const is_managed = (ib.rootBox().storage == .managed_payload);
                const is_w = idx < in_is_write.len and in_is_write[idx];
                if (containsPtr(dirty_slice, mb)) {
                    need_barrier = true;
                    break;
                }
                if (is_w and ((is_managed and self.read_any_managed) or containsPtr(reads_slice, mb))) {
                    need_barrier = true;
                    break;
                }
            }
        }
        if (!need_barrier) {
            for (fresh_outs) |opt_ob| {
                const ob = opt_ob orelse continue;
                const mb = ob.tensor.mtl_buf orelse continue;
                if ((ob.rootBox().storage == .managed_payload and self.read_any_managed) or
                    containsPtr(dirty_slice, mb) or containsPtr(reads_slice, mb))
                {
                    need_barrier = true;
                    break;
                }
            }
        }
        if (!need_barrier) {
            for (ext_write_bufs) |eb| {
                if (containsPtr(dirty_slice, eb) or containsPtr(reads_slice, eb)) {
                    need_barrier = true;
                    break;
                }
            }
        }
        if (!need_barrier) {
            for (mutable_retained_bufs) |mb| {
                if (containsPtr(dirty_slice, mb)) {
                    need_barrier = true;
                    break;
                }
            }
        }

        if (need_barrier) {
            enc.memoryBarrierBuffers();
            self.barrier_count += 1;
            self.reset();
        }
    }

    /// Exit state update after replaying a `NativeGraph` into an open concurrent encoder.
    /// If the graph emitted >= 1 internal `memoryBarrierBuffers()`, earlier pre-graph sets
    /// are cleared first; all graph-touched buffers are then recorded conservatively so
    /// subsequent eager ops or graphs see exact RAW/WAW/WAR barriers.
    pub fn finishGraphReplay(
        self: *ConcurrentBarrierTracker,
        enc: *ext.Encoder,
        internal_barriers: u32,
        in_boxes: []const *ArrayBox,
        in_is_write: []const bool,
        fresh_outs: []const ?*ArrayBox,
        exec_arena_raw: ?*anyopaque,
        ext_write_bufs: []const *anyopaque,
        mutable_retained_bufs: []const *anyopaque,
        has_managed_retained: bool,
        ext_write_has_managed: bool,
    ) void {
        if (!self.enabled) return;
        if (internal_barriers > 0) {
            self.barrier_count += internal_barriers;
            self.reset();
        }

        if (has_managed_retained) self.read_any_managed = true;
        if (ext_write_has_managed) {
            self.read_any_managed = true;
            self.dirty_has_managed = true;
        }

        var overflow = false;
        if (exec_arena_raw) |er| {
            if (!addUnique(&self.recent_reads, &self.reads_len, er) or
                !addUnique(&self.dirty_writes, &self.dirty_len, er))
            {
                overflow = true;
            }
        }
        if (!overflow) {
            for (in_boxes, 0..) |ib, idx| {
                const mb = ib.tensor.mtl_buf orelse continue;
                const is_managed = (ib.rootBox().storage == .managed_payload);
                const is_w = idx < in_is_write.len and in_is_write[idx];
                if (is_managed) self.read_any_managed = true;
                if (!addUnique(&self.recent_reads, &self.reads_len, mb)) {
                    overflow = true;
                    break;
                }
                if (is_w) {
                    if (is_managed) self.dirty_has_managed = true;
                    if (!addUnique(&self.dirty_writes, &self.dirty_len, mb)) {
                        overflow = true;
                        break;
                    }
                }
            }
        }
        if (!overflow) {
            for (fresh_outs) |opt_ob| {
                const ob = opt_ob orelse continue;
                const mb = ob.tensor.mtl_buf orelse continue;
                if (ob.rootBox().storage == .managed_payload) self.dirty_has_managed = true;
                // `dirty_writes` alone triggers both RAW (subsequent read) and WAW (subsequent write)
                // barriers; omit adding `fresh_outs` to `recent_reads` so large batched graphs do not
                // double-count every output buffer and prematurely overflow `BARRIER_TRACK_CAP`.
                if (!addUnique(&self.dirty_writes, &self.dirty_len, mb)) {
                    overflow = true;
                    break;
                }
            }
        }
        if (!overflow) {
            for (ext_write_bufs) |eb| {
                if (!addUnique(&self.recent_reads, &self.reads_len, eb) or
                    !addUnique(&self.dirty_writes, &self.dirty_len, eb))
                {
                    overflow = true;
                    break;
                }
            }
        }
        if (!overflow) {
            for (mutable_retained_bufs) |mb| {
                if (!addUnique(&self.recent_reads, &self.reads_len, mb)) {
                    overflow = true;
                    break;
                }
            }
        }

        if (overflow) {
            // Post-graph barrier orders everything the graph touched before any subsequent op.
            enc.memoryBarrierBuffers();
            self.barrier_count += 1;
            self.reset();
        }
    }
};

const ActiveStream = struct {
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    stream_id: u8 = 0,
    queue: ext.Stream = undefined,
    owns_queue: bool = false,
    residency_queue_raw: ?*anyopaque = null,
    event: ext.Event = undefined,
    owns_event: bool = false,
    is_metal: bool = false,
    fence: ?*anyopaque = null,
    has_prev_fence: bool = false,
    next_epoch_counter: std.atomic.Value(u64) = .init(0),
    open_cb: ?ext.CommandBuffer = null,
    open_enc: ?ext.Encoder = null,
    open_epoch: u64 = 0,
    pending_dispatches: u32 = 0,
    cb_has_heavy_op: bool = false,
    cb_has_graph_replay: bool = false,
    prefill_early_kicked: bool = false,
    max_dispatches_per_cb: u32 = DEFAULT_CB_DISPATCHES,
    graph_dispatches_per_cb: u32 = DEFAULT_GRAPH_CB_DISPATCHES,
    prefill_early_kick_dispatches: u32 = DEFAULT_PREFILL_EARLY_KICK_DISPATCHES,
    prefill_dispatches_per_cb: u32 = DEFAULT_PREFILL_CB_DISPATCHES,
    async_eval_min_dispatches: u32 = DEFAULT_ASYNC_EVAL_MIN_DISPATCHES,
    waited_epochs: EpochVec = ZERO_EPOCHS,
    barrier_tracker: ConcurrentBarrierTracker = .{},
    inflight: [INFLIGHT_RING_LEN]InflightCb = @splat(.{}),
    completed_epoch: std.atomic.Value(u64) = .init(0),
    submitted_epoch: std.atomic.Value(u64) = .init(0),
    reaped_epoch: u64 = 0,
    open_epoch_atomic: std.atomic.Value(u64) = .init(0),
    has_open_cb: std.atomic.Value(bool) = .init(false),

    fn initInPlace(
        self: *ActiveStream,
        stream_id: u8,
        dev_raw: *anyopaque,
        queue: ext.Stream,
        owns_queue: bool,
        residency_queue_raw: *anyopaque,
        event: ext.Event,
        owns_event: bool,
        is_metal: bool,
    ) ext.Error!void {
        var created_fence: ?*anyopaque = null;
        if (is_metal and isUntrackedBuffersEnabled()) {
            created_fence = root.backend.metal.fenceCreate(dev_raw) orelse return ext.Error.SharedEventCreateFailed;
        }
        self.mu = std.c.PTHREAD_MUTEX_INITIALIZER;
        self.stream_id = stream_id;
        self.queue = queue;
        self.owns_queue = owns_queue;
        self.residency_queue_raw = residency_queue_raw;
        self.event = event;
        self.owns_event = owns_event;
        self.is_metal = is_metal;
        self.fence = created_fence;
        self.has_prev_fence = false;
        self.next_epoch_counter = .init(0);
        self.open_cb = null;
        self.open_enc = null;
        self.open_epoch = 0;
        self.pending_dispatches = 0;
        self.cb_has_heavy_op = false;
        self.cb_has_graph_replay = false;
        self.prefill_early_kicked = false;
        const cb_ovr = if (stream_id == 0) g_cb_dispatch_override.load(.acquire) else 0;
        self.max_dispatches_per_cb = if (cb_ovr != 0) cb_ovr else resolveCbDispatchThreshold();
        self.graph_dispatches_per_cb = resolveGraphCbDispatchThreshold();
        self.prefill_dispatches_per_cb = resolvePrefillCbDispatchThreshold();
        self.prefill_early_kick_dispatches = @min(resolvePrefillEarlyKickThreshold(), self.prefill_dispatches_per_cb);
        self.async_eval_min_dispatches = resolveAsyncEvalMinDispatches();
        self.waited_epochs = ZERO_EPOCHS;
        self.barrier_tracker.enabled = false;
        self.barrier_tracker.dirty_len = 0;
        self.barrier_tracker.reads_len = 0;
        self.barrier_tracker.barrier_count = 0;
        @memset(&self.inflight, .{});
        self.completed_epoch = .init(0);
        self.submitted_epoch = .init(0);
        self.reaped_epoch = 0;
        self.open_epoch_atomic = .init(0);
        self.has_open_cb = .init(false);
    }

    fn deinit(self: *ActiveStream) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        self.syncLocked() catch {};
        _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.fence) |f| {
            root.backend.metal.fenceRelease(f);
            self.fence = null;
        }
        self.has_prev_fence = false;
        if (self.owns_event) {
            self.event.deinit();
            self.owns_event = false;
        }
        if (self.owns_queue) {
            self.queue.deinit();
            self.owns_queue = false;
        }
        _ = std.c.pthread_mutex_destroy(&self.mu);
    }

    fn nextEpoch(self: *ActiveStream) u64 {
        return self.next_epoch_counter.fetchAdd(1, .monotonic) + 1;
    }

    fn effectiveCompletedEpoch(self: *const ActiveStream) u64 {
        return @max(self.completed_epoch.load(.acquire), self.event.signaledValue());
    }

    fn isEpochCompleted(self: *ActiveStream, target_epoch: u64) bool {
        if (target_epoch == 0) return true;
        if (target_epoch <= self.completed_epoch.load(.acquire)) return true;
        // Fast-return false for arrays written in the still-open (unsubmitted) CB without
        // paying an Obj-C `[MTLSharedEvent signaledValue]` call (e.g. `round_writes.put`).
        const open_ep = self.open_epoch_atomic.load(.acquire);
        if (open_ep != 0 and target_epoch >= open_ep) return false;
        const hw = self.event.signaledValue();
        if (hw > 0) self.advanceCompletedEpoch(hw);
        return target_epoch <= hw;
    }

    fn advanceCompletedEpoch(self: *ActiveStream, ep: u64) void {
        if (ep > 0) {
            _ = self.completed_epoch.fetchMax(ep, .acq_rel);
        }
    }

    fn reapCompletedSlotsLocked(self: *ActiveStream, completed_ep: u64) void {
        for (&self.inflight) |*slot| {
            if (slot.cb) |cb_val| {
                if (slot.epoch <= completed_ep) {
                    var rel_cb = cb_val;
                    slot.* = .{};
                    rel_cb.release();
                }
            }
        }
    }

    inline fn waitPrevFenceLocked(self: *const ActiveStream, enc: *const ext.Encoder) void {
        if (self.fence) |f| {
            if (self.has_prev_fence) {
                root.backend.metal.encoderWaitFence(enc.raw, f);
            }
        }
    }

    inline fn updateFenceOnEncoder(self: *const ActiveStream, enc: *const ext.Encoder) void {
        if (self.fence) |f| {
            root.backend.metal.encoderUpdateFence(enc.raw, f);
        }
    }

    fn waitPrevFence(self: *ActiveStream, enc: *const ext.Encoder) void {
        if (self.fence == null) return;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.waitPrevFenceLocked(enc);
    }

    fn ensureOpenLocked(self: *ActiveStream) ext.Error!void {
        if (self.open_cb != null) return;
        var cb = try ext.CommandBuffer.begin(self.queue, isUnretainedCbEnabled());
        errdefer cb.release();
        const use_concurrent = isConcurrentEncoderEnabled();
        const enc = if (use_concurrent)
            try cb.beginComputeConcurrent()
        else
            try cb.beginCompute();
        self.waitPrevFenceLocked(&enc);
        self.open_cb = cb;
        self.open_enc = enc;
        self.open_epoch = self.nextEpoch();
        self.open_epoch_atomic.store(self.open_epoch, .release);
        self.pending_dispatches = 0;
        self.cb_has_heavy_op = false;
        self.cb_has_graph_replay = false;
        self.barrier_tracker.enabled = use_concurrent or (self.fence != null);
        self.barrier_tracker.reset();
        self.has_open_cb.store(true, .release);
    }

    /// Opens (or keeps) the active CB on this stream, inserting GPU-side `encodeWaitForEvent`
    /// for any uncompleted cross-stream dependencies in `waits` that exceed `self.waited_epochs`.
    /// When new cross-stream waits are required and a CB is already open, flushes the open CB
    /// first so pre-wait dispatches launch immediately and wait events always precede the encoder.
    fn ensureOpenWithWaitsLocked(self: *ActiveStream, rt: *Runtime, waits: EpochVec) ext.Error!void {
        var eff_waits: EpochVec = ZERO_EPOCHS;
        var need_any = false;
        inline for (0..MAX_GPU_STREAMS) |k| {
            if (k != self.stream_id and waits[k] > self.waited_epochs[k]) {
                if (k == 0 or rt.stream_ready[k].load(.acquire)) {
                    if (!rt.streams[k].isEpochCompleted(waits[k])) {
                        eff_waits[k] = waits[k];
                        need_any = true;
                    }
                }
            }
        }
        if (!need_any) {
            return self.ensureOpenLocked();
        }
        if (self.open_cb != null) {
            try self.flushAsyncLocked();
        }
        var cb = try ext.CommandBuffer.begin(self.queue, isUnretainedCbEnabled());
        errdefer cb.release();
        var next_waited = self.waited_epochs;
        inline for (0..MAX_GPU_STREAMS) |k| {
            if (eff_waits[k] > 0) {
                try cb.waitSharedEvent(rt.streams[k].event, eff_waits[k]);
                next_waited[k] = eff_waits[k];
            }
        }
        const use_concurrent = isConcurrentEncoderEnabled();
        const enc = if (use_concurrent)
            try cb.beginComputeConcurrent()
        else
            try cb.beginCompute();
        self.waitPrevFenceLocked(&enc);
        self.waited_epochs = next_waited;
        self.open_cb = cb;
        self.open_enc = enc;
        self.open_epoch = self.nextEpoch();
        self.open_epoch_atomic.store(self.open_epoch, .release);
        self.pending_dispatches = 0;
        self.cb_has_heavy_op = false;
        self.cb_has_graph_replay = false;
        self.barrier_tracker.enabled = use_concurrent or (self.fence != null);
        self.barrier_tracker.reset();
        self.has_open_cb.store(true, .release);
    }

    inline fn currentCbLimit(self: *const ActiveStream) u32 {
        if (self.cb_has_heavy_op) {
            if (!self.prefill_early_kicked and self.prefill_early_kick_dispatches > 0) {
                return self.prefill_early_kick_dispatches;
            }
            return self.prefill_dispatches_per_cb;
        }
        if (self.cb_has_graph_replay) {
            return self.graph_dispatches_per_cb;
        }
        return self.max_dispatches_per_cb;
    }

    fn commitAndTrackLocked(self: *ActiveStream, cb_ptr: *ext.CommandBuffer, ep: u64) ext.Error!void {
        var cb = cb_ptr.*;
        cb_ptr.raw = null;

        cb.signalSharedEvent(self.event, ep) catch |e| {
            cb.release();
            return e;
        };
        // Commit any batched residency additions once per command buffer (2-ns no-op when clean).
        if (self.is_metal) {
            if (self.residency_queue_raw) |rq| {
                root.backend.metal.commitResidency(rq);
            }
        }

        const slot_idx: usize = @intCast(ep & INFLIGHT_RING_MASK);
        if (self.inflight[slot_idx].cb) |old_cb_val| {
            var old_cb = old_cb_val;
            const old_ep = self.inflight[slot_idx].epoch;
            self.inflight[slot_idx] = .{};
            if (!self.isEpochCompleted(old_ep)) {
                _ = old_cb.wait() catch |e| {
                    cb.release();
                    return e;
                };
                self.advanceCompletedEpoch(old_ep);
            } else {
                old_cb.release();
            }
        }

        cb.commitAsync() catch |e| {
            cb.release();
            return e;
        };
        if (self.fence != null) {
            self.has_prev_fence = true;
        }
        self.inflight[slot_idx] = .{ .epoch = ep, .cb = cb };
        _ = self.submitted_epoch.fetchMax(ep, .release);
        // Reap any already-completed MTLCommandBuffers immediately on commit: retained CBs hold
        // strong references to every MTLBuffer they touched until `[cb release]`, so leaving
        // completed CBs unreaped across the 128-slot ring zombie-retains tens of GB of evicted
        // KV-growth and QSA slabs during 512K/1M async prefill.
        const hw_done = self.event.signaledValue();
        if (hw_done > self.reaped_epoch) {
            self.advanceCompletedEpoch(hw_done);
            self.reapCompletedSlotsLocked(hw_done);
            self.reaped_epoch = hw_done;
        }
    }

    fn flushAsyncLocked(self: *ActiveStream) ext.Error!void {
        if (self.open_cb == null) return;
        if (self.open_enc) |*enc| {
            self.updateFenceOnEncoder(enc);
            enc.end();
            self.open_enc = null;
        }
        var cb = self.open_cb.?;
        self.open_cb = null;
        self.open_epoch_atomic.store(0, .release);
        self.has_open_cb.store(false, .release);
        const ep = self.open_epoch;
        const was_heavy = self.cb_has_heavy_op;
        self.pending_dispatches = 0;
        self.cb_has_heavy_op = false;
        self.cb_has_graph_replay = false;
        if (was_heavy) {
            self.prefill_early_kicked = true;
        }
        self.barrier_tracker.reset();
        self.barrier_tracker.barrier_count = 0;
        try self.commitAndTrackLocked(&cb, ep);
    }

    fn submitExternalAsync(self: *ActiveStream, cb_ptr: *ext.CommandBuffer, ep: u64) ext.Error!void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        try self.commitAndTrackLocked(cb_ptr, ep);
    }

    fn submitExternalAndWait(self: *ActiveStream, cb_ptr: *ext.CommandBuffer, ep: u64) ext.Error!ext.GpuTiming {
        var cb = cb_ptr.*;
        cb_ptr.raw = null;
        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            cb.signalSharedEvent(self.event, ep) catch |e| {
                cb.release();
                return e;
            };
            if (self.is_metal) {
                if (self.residency_queue_raw) |rq| {
                    root.backend.metal.commitResidency(rq);
                }
            }
            cb.commitAsync() catch |e| {
                cb.release();
                return e;
            };
            _ = self.submitted_epoch.fetchMax(ep, .release);
            if (self.fence != null) {
                self.has_prev_fence = true;
            }
        }
        const timing = try cb.wait();
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.prefill_early_kicked = false;
        self.advanceCompletedEpoch(ep);
        self.reapCompletedSlotsLocked(ep);
        if (ep > self.reaped_epoch) self.reaped_epoch = ep;
        return timing;
    }

    fn drainAllInflightLocked(self: *ActiveStream) ext.Error!void {
        var first_err: ?ext.Error = null;
        while (true) {
            var min_idx: ?usize = null;
            var min_ep: u64 = std.math.maxInt(u64);
            for (&self.inflight, 0..) |*slot, idx| {
                if (slot.cb != null and slot.epoch < min_ep) {
                    min_ep = slot.epoch;
                    min_idx = idx;
                }
            }
            const idx = min_idx orelse break;
            var wait_cb = self.inflight[idx].cb.?;
            const ep = self.inflight[idx].epoch;
            self.inflight[idx] = .{};
            _ = wait_cb.wait() catch |e| {
                if (first_err == null) first_err = e;
                continue;
            };
            self.advanceCompletedEpoch(ep);
        }
        if (first_err) |e| return e;
    }

    fn syncLocked(self: *ActiveStream) ext.Error!void {
        try self.flushAsyncLocked();
        self.prefill_early_kicked = false;
        try self.drainAllInflightLocked();
    }

    fn flushAsync(self: *ActiveStream) ext.Error!void {
        if (!self.has_open_cb.load(.acquire)) return;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        try self.flushAsyncLocked();
    }

    fn flushAsyncIfEpoch(self: *ActiveStream, target_epoch: u64) ext.Error!void {
        if (target_epoch == 0) return;
        if (!self.has_open_cb.load(.acquire)) return;
        if (self.isEpochCompleted(target_epoch)) return;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.open_cb != null and target_epoch >= self.open_epoch) {
            try self.flushAsyncLocked();
        }
    }

    fn flushAsyncIfAtLeast(self: *ActiveStream, min_dispatches: u32) ext.Error!void {
        if (!self.has_open_cb.load(.acquire)) return;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.open_cb == null) return;
        if (self.pending_dispatches >= min_dispatches) {
            try self.flushAsyncLocked();
        }
    }

    fn sync(self: *ActiveStream) ext.Error!void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        try self.syncLocked();
    }

    fn syncAll(self: *ActiveStream) ext.Error!void {
        return self.sync();
    }

    fn waitForEpoch(self: *ActiveStream, target_epoch: u64) ext.Error!void {
        if (target_epoch == 0) return;
        if (self.isEpochCompleted(target_epoch)) return;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.isEpochCompleted(target_epoch)) return;
        // Always flush any open CB before blocking on an earlier epoch: otherwise the CPU holds
        // `self.open_cb` open and unsubmitted across `wait_cb.wait()` (e.g. waiting on overlapped
        // DFlash2 draft while `commitRound` sits unsubmitted), leaving a ~0.45 ms dead GPU bubble.
        if (self.open_cb != null) {
            try self.flushAsyncLocked();
        }
        if (self.isEpochCompleted(target_epoch)) {
            const done = self.completed_epoch.load(.acquire);
            self.reapCompletedSlotsLocked(done);
            if (done > self.reaped_epoch) self.reaped_epoch = done;
            return;
        }
        const slot_idx: usize = @intCast(target_epoch & INFLIGHT_RING_MASK);
        if (self.inflight[slot_idx].cb != null and self.inflight[slot_idx].epoch == target_epoch) {
            var wait_cb = self.inflight[slot_idx].cb.?;
            self.inflight[slot_idx] = .{};
            _ = try wait_cb.wait();
            self.prefill_early_kicked = false;
            self.advanceCompletedEpoch(target_epoch);
            self.reapCompletedSlotsLocked(target_epoch);
            if (target_epoch > self.reaped_epoch) self.reaped_epoch = target_epoch;
            return;
        }
        // Defensive fallback: wait only on the earliest inflight CB covering `target_epoch`
        // (never blocking on future CBs queued after it).
        var best_idx: ?usize = null;
        var best_ep: u64 = std.math.maxInt(u64);
        for (&self.inflight, 0..) |*slot, idx| {
            if (slot.cb != null and slot.epoch >= target_epoch and slot.epoch < best_ep) {
                best_ep = slot.epoch;
                best_idx = idx;
            }
        }
        if (best_idx) |idx| {
            var wait_cb = self.inflight[idx].cb.?;
            self.inflight[idx] = .{};
            _ = try wait_cb.wait();
            self.prefill_early_kicked = false;
            self.advanceCompletedEpoch(best_ep);
            self.reapCompletedSlotsLocked(best_ep);
            if (best_ep > self.reaped_epoch) self.reaped_epoch = best_ep;
        }
    }

    /// Wait ONLY on an already-committed GPU epoch (`target_epoch <= submitted_epoch`), without
    /// ever flushing `self.open_cb`. Used by `SlabPool` memory backpressure so dead KV-growth and
    /// long-context transient buffers are reclaimed while newer chunks continue running on the GPU.
    fn waitForCommittedEpoch(self: *ActiveStream, target_epoch: u64) void {
        if (target_epoch == 0) return;
        if (self.isEpochCompleted(target_epoch)) return;
        if (target_epoch > self.submitted_epoch.load(.acquire)) return;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.isEpochCompleted(target_epoch)) return;
        if (target_epoch > self.submitted_epoch.load(.acquire)) return;

        const slot_idx: usize = @intCast(target_epoch & INFLIGHT_RING_MASK);
        if (self.inflight[slot_idx].cb != null and self.inflight[slot_idx].epoch == target_epoch) {
            var wait_cb = self.inflight[slot_idx].cb.?;
            self.inflight[slot_idx] = .{};
            if (wait_cb.wait()) |_| {
                self.advanceCompletedEpoch(target_epoch);
                self.reapCompletedSlotsLocked(target_epoch);
                if (target_epoch > self.reaped_epoch) self.reaped_epoch = target_epoch;
            } else |e| {
                recordError(@errorName(e));
                const hw = self.event.signaledValue();
                if (hw > 0) {
                    self.advanceCompletedEpoch(hw);
                    self.reapCompletedSlotsLocked(hw);
                    if (hw > self.reaped_epoch) self.reaped_epoch = hw;
                }
            }
            return;
        }
        var best_idx: ?usize = null;
        var best_ep: u64 = std.math.maxInt(u64);
        for (&self.inflight, 0..) |*slot, idx| {
            if (slot.cb != null and slot.epoch >= target_epoch and slot.epoch < best_ep) {
                best_ep = slot.epoch;
                best_idx = idx;
            }
        }
        if (best_idx) |idx| {
            var wait_cb = self.inflight[idx].cb.?;
            self.inflight[idx] = .{};
            if (wait_cb.wait()) |_| {
                self.advanceCompletedEpoch(best_ep);
                self.reapCompletedSlotsLocked(best_ep);
                if (best_ep > self.reaped_epoch) self.reaped_epoch = best_ep;
            } else |e| {
                recordError(@errorName(e));
                const hw = self.event.signaledValue();
                if (hw > 0) {
                    self.advanceCompletedEpoch(hw);
                    self.reapCompletedSlotsLocked(hw);
                    if (hw > self.reaped_epoch) self.reaped_epoch = hw;
                }
            }
        }
    }
};

const DeferredFreeKind = enum(u8) {
    managed_payload,
    owned_buf,
};

const DeferredFree = struct {
    id: u64 = 0,
    eps: EpochVec,
    armed_sid: u8 = 0,
    armed_ep: u64 = 0,
    kind: DeferredFreeKind,
    wrapped_raw: ?*anyopaque = null,
    vt: ?*const ext.backend.VTable = null,
    owned_buf: ext.Buffer = undefined,
    evict_residency: bool = false,
    payload: ?*anyopaque = null,
    dtor: ?*const fn (?*anyopaque) callconv(.c) void = null,
};

fn onDeferredEventNotify(ctx: ?*anyopaque) callconv(.c) void {
    const rt: *Runtime = @ptrCast(@alignCast(ctx orelse return));
    rt.reapDeferredFrees(false);
    _ = rt.pending_notifies.fetchSub(1, .acq_rel);
}

const Runtime = struct {
    ctx: root.Context,
    pool: root.pool.SlabPool,
    tiny_ring: TinyConstRing,
    med_ring: MedConstRing,
    streams: [MAX_GPU_STREAMS]ActiveStream,
    stream_ready: [MAX_GPU_STREAMS]std.atomic.Value(bool),
    any_secondary_active: std.atomic.Value(bool),
    stream_init_mu: std.c.pthread_mutex_t,
    deferred_mu: std.c.pthread_mutex_t,
    deferred_frees: std.ArrayListUnmanaged(DeferredFree),
    deferred_next_id: u64,
    max_armed_eps: EpochVec,
    pending_notifies: std.atomic.Value(u32),
    shutting_down: std.atomic.Value(bool),

    fn initInPlace(self: *Runtime, ctx_val: root.Context) ext.Error!void {
        self.ctx = ctx_val;
        errdefer self.ctx.deinit();
        self.pool = try root.pool.SlabPool.init(std.heap.c_allocator, self.ctx.dev, self.ctx.queue);
        errdefer self.pool.deinit();
        _ = self.pool.warmBufferPool(root.pool.resolveDefaultWarmPoolBytes());
        self.tiny_ring.initInPlace(&self.ctx);
        errdefer self.tiny_ring.deinit();
        self.med_ring.initInPlace(&self.ctx);
        errdefer self.med_ring.deinit();
        self.stream_init_mu = std.c.PTHREAD_MUTEX_INITIALIZER;
        self.deferred_mu = std.c.PTHREAD_MUTEX_INITIALIZER;
        self.deferred_frees = .empty;
        self.deferred_next_id = 0;
        self.max_armed_eps = ZERO_EPOCHS;
        self.pending_notifies = .init(0);
        self.shutting_down = .init(false);
        self.any_secondary_active = .init(false);
        inline for (0..MAX_GPU_STREAMS) |k| {
            self.stream_ready[k] = .init(k == 0);
        }
        try self.streams[0].initInPlace(
            0,
            self.ctx.dev.raw,
            self.ctx.queue,
            false,
            self.ctx.queue.raw,
            self.pool.event,
            false,
            self.ctx.dev.info.backend == .metal,
        );
        self.pool.registerStreamSubmittedEpoch(0, &self.streams[0].submitted_epoch);
        self.pool.setBackpressureWaiter(self, &Runtime.backpressureWait);
    }

    fn backpressureWait(ctx: *anyopaque, target_epochs: EpochVec) void {
        if (tls_session != null) return;
        const self: *Runtime = @ptrCast(@alignCast(ctx));
        if (self.shutting_down.load(.acquire)) return;
        if (target_epochs[0] > 0) {
            self.streams[0].waitForCommittedEpoch(target_epochs[0]);
        }
        if (self.any_secondary_active.load(.acquire)) {
            inline for (1..MAX_GPU_STREAMS) |k| {
                if (target_epochs[k] > 0 and self.stream_ready[k].load(.acquire)) {
                    self.streams[k].waitForCommittedEpoch(target_epochs[k]);
                }
            }
        }
    }

    fn deinitInPlace(self: *Runtime) void {
        self.pool.setBackpressureWaiter(null, null);
        self.pool.registerStreamSubmittedEpoch(0, null);
        // 1. Stop new deferred registrations under `deferred_mu` so no thread can increment
        //    `pending_notifies` after we observe it below, then drain all GPU work.
        {
            _ = std.c.pthread_mutex_lock(&self.deferred_mu);
            self.shutting_down.store(true, .release);
            _ = std.c.pthread_mutex_unlock(&self.deferred_mu);
        }
        self.syncAllStreams() catch {};
        // 2. If any pending MTLSharedEventListener callbacks remain (e.g. after a failed CB
        //    commit that never reached an armed value), advance those events on CPU now that
        //    all GPU work is drained so every listener is guaranteed to fire without hanging.
        if (self.pending_notifies.load(.acquire) > 0) {
            _ = std.c.pthread_mutex_lock(&self.deferred_mu);
            const max_armed = self.max_armed_eps;
            _ = std.c.pthread_mutex_unlock(&self.deferred_mu);
            inline for (0..MAX_GPU_STREAMS) |k| {
                if (max_armed[k] > 0 and (k == 0 or self.stream_ready[k].load(.acquire))) {
                    if (self.streams[k].event.signaledValue() < max_armed[k]) {
                        self.streams[k].event.signalCpu(max_armed[k]);
                    }
                }
            }
            while (self.pending_notifies.load(.acquire) > 0) {
                const ts: std.c.timespec = .{ .sec = 0, .nsec = 50_000 };
                _ = std.c.nanosleep(&ts, null);
            }
        }
        // 3. Reap any remaining deferred frees while ctx is still alive.
        self.reapDeferredFrees(true);
        self.deferred_frees.deinit(std.heap.c_allocator);
        _ = std.c.pthread_mutex_destroy(&self.deferred_mu);

        // 4. Tear down secondary queues BEFORE primary queue & shared MTLResidencySet.
        inline for (1..MAX_GPU_STREAMS) |k| {
            if (self.stream_ready[k].load(.acquire)) {
                self.streams[k].sync() catch {};
                self.pool.unregisterStreamEvent(@intCast(k));
                self.streams[k].deinit();
                self.stream_ready[k].store(false, .release);
            }
        }
        self.any_secondary_active.store(false, .release);
        self.streams[0].deinit();
        self.med_ring.deinit();
        self.tiny_ring.deinit();
        self.pool.deinit();
        self.ctx.deinit();
        _ = std.c.pthread_mutex_destroy(&self.stream_init_mu);
    }

    fn areEpochsCompleted(self: *Runtime, eps: EpochVec) bool {
        if (eps[0] > 0 and !self.streams[0].isEpochCompleted(eps[0])) return false;
        if (self.any_secondary_active.load(.acquire)) {
            inline for (1..MAX_GPU_STREAMS) |k| {
                if (eps[k] > 0 and self.stream_ready[k].load(.acquire)) {
                    if (!self.streams[k].isEpochCompleted(eps[k])) return false;
                }
            }
        }
        return true;
    }

    fn executeDeferredFree(self: *Runtime, ent: DeferredFree) void {
        switch (ent.kind) {
            .managed_payload => {
                if (ent.wrapped_raw) |raw| {
                    if (ent.evict_residency) {
                        self.ctx.evictBufferResident(raw);
                        self.ctx.commitResidency();
                    }
                    if (ent.vt) |vt| vt.bufferRelease(raw);
                }
                if (ent.dtor) |d| d(ent.payload);
            },
            .owned_buf => {
                var b = ent.owned_buf;
                if (ent.evict_residency) {
                    self.ctx.evictBufferResident(b.raw);
                    self.ctx.commitResidency();
                }
                noteFreeBytes(b.len);
                b.deinit();
            },
        }
    }

    fn reapDeferredFrees(self: *Runtime, force_all: bool) void {
        while (true) {
            // 1. Drain all completed deferred frees in bounded stack batches without re-arming.
            while (true) {
                var batch: [32]DeferredFree = undefined;
                var n_ready: usize = 0;

                {
                    _ = std.c.pthread_mutex_lock(&self.deferred_mu);
                    defer _ = std.c.pthread_mutex_unlock(&self.deferred_mu);
                    if (self.deferred_frees.items.len == 0) return;

                    const completed: EpochVec = if (force_all)
                        @splat(std.math.maxInt(u64))
                    else
                        self.completedEpochs(true);

                    var i: usize = 0;
                    while (i < self.deferred_frees.items.len) {
                        const ent = self.deferred_frees.items[i];
                        var ready = true;
                        inline for (0..MAX_GPU_STREAMS) |k| {
                            if (ent.eps[k] > completed[k]) {
                                ready = false;
                            }
                        }
                        if (ready) {
                            if (n_ready < batch.len) {
                                batch[n_ready] = self.deferred_frees.swapRemove(i);
                                n_ready += 1;
                            } else {
                                break;
                            }
                        } else {
                            i += 1;
                        }
                    }
                }

                if (n_ready == 0) break;
                for (batch[0..n_ready]) |ent| {
                    self.executeDeferredFree(ent);
                }
            }

            // 2. Multi-stream handoff ONLY: if any remaining unready entry's previously armed
            //    stream has now completed, advance its armed stream to the next uncompleted stream
            //    (at most 1 new listener per stream; single-stream entries never re-arm). If an
            //    entry became fully completed between Step 1 and Step 2, loop back to drain it.
            if (force_all or self.shutting_down.load(.acquire)) return;
            var handoff_eps: EpochVec = ZERO_EPOCHS;
            var any_handoff = false;
            var any_now_ready = false;
            {
                _ = std.c.pthread_mutex_lock(&self.deferred_mu);
                defer _ = std.c.pthread_mutex_unlock(&self.deferred_mu);
                if (self.shutting_down.load(.acquire) or self.deferred_frees.items.len == 0) return;
                const completed = self.completedEpochs(true);
                for (self.deferred_frees.items) |*ent| {
                    const asid: usize = if (ent.armed_sid < MAX_GPU_STREAMS) ent.armed_sid else 0;
                    if (ent.armed_ep > completed[asid]) continue;
                    var found_uncompleted = false;
                    inline for (0..MAX_GPU_STREAMS) |k| {
                        if (ent.eps[k] > completed[k] and (k == 0 or self.stream_ready[k].load(.acquire))) {
                            ent.armed_sid = @intCast(k);
                            ent.armed_ep = ent.eps[k];
                            if (ent.eps[k] > handoff_eps[k]) {
                                handoff_eps[k] = ent.eps[k];
                                any_handoff = true;
                            }
                            if (ent.eps[k] > self.max_armed_eps[k]) {
                                self.max_armed_eps[k] = ent.eps[k];
                            }
                            found_uncompleted = true;
                            break;
                        }
                    }
                    if (!found_uncompleted) {
                        any_now_ready = true;
                    }
                }
                if (any_handoff) {
                    inline for (0..MAX_GPU_STREAMS) |k| {
                        if (handoff_eps[k] > 0) {
                            _ = self.pending_notifies.fetchAdd(1, .acq_rel);
                        }
                    }
                }
            }
            if (any_handoff) {
                inline for (0..MAX_GPU_STREAMS) |k| {
                    if (handoff_eps[k] > 0) {
                        if (!root.backend.metal.notifySharedEvent(
                            self.streams[k].event.raw,
                            handoff_eps[k],
                            onDeferredEventNotify,
                            @ptrCast(self),
                        )) {
                            _ = self.pending_notifies.fetchSub(1, .acq_rel);
                        }
                    }
                }
            }
            if (!any_now_ready) return;
        }
    }

    /// Defer releasing an in-flight `.managed_payload` or `.owned_buf` onto Metal's background
    /// `MTLSharedEventListener` without stalling the CPU or draining the GPU. Returns `true`
    /// if ownership was taken asynchronously; returns `false` if caller should wait & free inline.
    fn deferFreeAsync(self: *Runtime, entry: DeferredFree) bool {
        if (self.ctx.dev.info.backend != .metal) return false;
        if (self.shutting_down.load(.acquire)) return false;
        // Flush any open CB covering `entry.eps` asynchronously (0 CPU wait) so the GPU is
        // guaranteed to execute and signal `entry.eps` even if the caller blocks immediately.
        self.flushEpochs(entry.eps) catch return false;
        if (self.areEpochsCompleted(entry.eps)) return false;

        var wait_sid: ?u8 = null;
        var wait_ep: u64 = 0;
        inline for (0..MAX_GPU_STREAMS) |k| {
            if (wait_sid == null and entry.eps[k] > 0 and (k == 0 or self.stream_ready[k].load(.acquire))) {
                if (!self.streams[k].isEpochCompleted(entry.eps[k])) {
                    wait_sid = @intCast(k);
                    wait_ep = entry.eps[k];
                }
            }
        }
        const sid = wait_sid orelse return false;

        var my_id: u64 = 0;
        {
            _ = std.c.pthread_mutex_lock(&self.deferred_mu);
            defer _ = std.c.pthread_mutex_unlock(&self.deferred_mu);
            if (self.shutting_down.load(.acquire)) return false;
            self.deferred_next_id += 1;
            my_id = self.deferred_next_id;
            var tagged = entry;
            tagged.id = my_id;
            tagged.armed_sid = sid;
            tagged.armed_ep = wait_ep;
            self.deferred_frees.append(std.heap.c_allocator, tagged) catch return false;
            if (wait_ep > self.max_armed_eps[sid]) {
                self.max_armed_eps[sid] = wait_ep;
            }
            _ = self.pending_notifies.fetchAdd(1, .acq_rel);
        }

        if (!root.backend.metal.notifySharedEvent(
            self.streams[sid].event.raw,
            wait_ep,
            onDeferredEventNotify,
            @ptrCast(self),
        )) {
            // Listener registration failed: remove ONLY our exact entry by `my_id` if not
            // already reaped by another callback, and decrement `pending_notifies` AFTER
            // releasing `deferred_mu` so `deinitInPlace` cannot destroy `self` while we hold it.
            _ = std.c.pthread_mutex_lock(&self.deferred_mu);
            var removed_ours = false;
            for (self.deferred_frees.items, 0..) |it, idx| {
                if (it.id == my_id) {
                    _ = self.deferred_frees.swapRemove(idx);
                    removed_ours = true;
                    break;
                }
            }
            _ = std.c.pthread_mutex_unlock(&self.deferred_mu);
            _ = self.pending_notifies.fetchSub(1, .acq_rel);
            // If we removed our entry, return `false` so caller waits & frees inline;
            // if a background callback already reaped it, return `true` to avoid double-free.
            return !removed_ours;
        }
        return true;
    }

    fn getOrInitStream(self: *Runtime, stream_id: u8) ext.Error!*ActiveStream {
        const sid: u8 = if (stream_id < MAX_GPU_STREAMS) stream_id else 0;
        if (sid == 0 or self.stream_ready[sid].load(.acquire)) {
            return &self.streams[sid];
        }
        _ = std.c.pthread_mutex_lock(&self.stream_init_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.stream_init_mu);
        if (self.stream_ready[sid].load(.acquire)) {
            return &self.streams[sid];
        }
        var q: ext.Stream = if (self.ctx.dev.info.backend == .metal) blk: {
            const raw_q = try root.backend.metal.streamCreateSharingResidency(self.ctx.dev.raw, self.ctx.queue.raw);
            break :blk .{ .vt = self.ctx.dev.vt, .raw = raw_q };
        } else try self.ctx.dev.createStream();
        errdefer q.deinit();

        var ev = try self.ctx.dev.createEvent();
        errdefer ev.deinit();

        try self.streams[sid].initInPlace(
            sid,
            self.ctx.dev.raw,
            q,
            true,
            self.ctx.queue.raw,
            ev,
            true,
            self.ctx.dev.info.backend == .metal,
        );
        self.pool.registerStreamEvent(sid, ev);
        self.pool.registerStreamSubmittedEpoch(sid, &self.streams[sid].submitted_epoch);
        self.stream_ready[sid].store(true, .release);
        self.any_secondary_active.store(true, .release);
        return &self.streams[sid];
    }

    fn syncAllStreams(self: *Runtime) ext.Error!void {
        var first_err: ?ext.Error = null;
        self.streams[0].sync() catch |e| {
            first_err = e;
        };
        if (self.any_secondary_active.load(.acquire)) {
            inline for (1..MAX_GPU_STREAMS) |k| {
                if (self.stream_ready[k].load(.acquire)) {
                    self.streams[k].sync() catch |e| {
                        if (first_err == null) first_err = e;
                    };
                }
            }
        }
        if (first_err) |e| return e;
    }

    fn syncSecondaryStreams(self: *Runtime) ext.Error!void {
        if (!self.any_secondary_active.load(.acquire)) return;
        inline for (1..MAX_GPU_STREAMS) |k| {
            if (self.stream_ready[k].load(.acquire)) {
                try self.streams[k].sync();
            }
        }
    }

    fn waitForEpochs(self: *Runtime, eps: EpochVec) ext.Error!void {
        if (eps[0] > 0) {
            try self.streams[0].waitForEpoch(eps[0]);
        }
        if (self.any_secondary_active.load(.acquire)) {
            inline for (1..MAX_GPU_STREAMS) |k| {
                if (eps[k] > 0 and self.stream_ready[k].load(.acquire)) {
                    try self.streams[k].waitForEpoch(eps[k]);
                }
            }
        }
    }

    fn flushEpochs(self: *Runtime, eps: EpochVec) ext.Error!void {
        if (eps[0] > 0) {
            try self.streams[0].flushAsyncIfEpoch(eps[0]);
        }
        if (self.any_secondary_active.load(.acquire)) {
            inline for (1..MAX_GPU_STREAMS) |k| {
                if (eps[k] > 0 and self.stream_ready[k].load(.acquire)) {
                    try self.streams[k].flushAsyncIfEpoch(eps[k]);
                }
            }
        }
    }

    fn completedEpochs(self: *const Runtime, refresh_hw: bool) EpochVec {
        var res: EpochVec = ZERO_EPOCHS;
        res[0] = if (refresh_hw)
            self.streams[0].effectiveCompletedEpoch()
        else
            self.streams[0].completed_epoch.load(.acquire);
        if (self.any_secondary_active.load(.acquire)) {
            inline for (1..MAX_GPU_STREAMS) |k| {
                if (self.stream_ready[k].load(.acquire)) {
                    res[k] = if (refresh_hw)
                        self.streams[k].effectiveCompletedEpoch()
                    else
                        self.streams[k].completed_epoch.load(.acquire);
                }
            }
        }
        return res;
    }
};

var g_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_rt: ?*Runtime = null;
var g_gpu_stream_token: u8 = 1;
var g_cpu_stream_token: u8 = 2;
var g_secondary_stream_tokens: [MAX_GPU_STREAMS - 1]u8 = .{ 11, 12, 13 };
var g_secondary_stream_rr: std.atomic.Value(u32) = .init(0);
var g_gpu_device_token: u8 = 1;
var g_cpu_device_token: u8 = 2;
var g_default_dev_type: mlx_device_type = .gpu;
var g_active_bytes: std.atomic.Value(usize) = .init(0);
var g_peak_bytes: std.atomic.Value(usize) = .init(0);
var g_rng_seed: std.atomic.Value(u64) = .init(0);

threadlocal var tls_op_stream_id: u8 = 0;

inline fn streamIdFromMlxStream(s: mlx_stream) u8 {
    const p = s.ctx orelse return 0;
    inline for (0..MAX_GPU_STREAMS - 1) |i| {
        if (p == @as(*anyopaque, @ptrCast(&g_secondary_stream_tokens[i]))) {
            return @intCast(i + 1);
        }
    }
    return 0;
}

const ScopedOpStream = struct {
    prev: u8,

    inline fn enter(s: mlx_stream) ScopedOpStream {
        const prev = tls_op_stream_id;
        tls_op_stream_id = streamIdFromMlxStream(s);
        return .{ .prev = prev };
    }

    inline fn exit(self: ScopedOpStream) void {
        tls_op_stream_id = self.prev;
    }
};

/// Optional active session on the current thread (set by `beginSession` / `endSession`,
/// `NativeDirectSession`, or `NativeGraph`).
/// When active, all `mlx_*` compute calls encode into `enc` (zero per-op CB flushes) and
/// allocate outputs from `arena` when provided or from `SlabPool` when `arena == null`.
pub const ActiveSession = struct {
    ctx: *root.Context,
    arena: ?*ext.Arena = null,
    const_arena: ?*ext.Arena = null,
    enc: *ext.Encoder,
    epoch: u64 = 0,
    record_only: bool = false,
    non_recordable: bool = false,
    barrier_tracker: ?*ConcurrentBarrierTracker = null,
    direct_session: ?*NativeDirectSession = null,
    capture_allocs: ?*std.ArrayListUnmanaged(ext.replay.ArenaAlloc) = null,
    capture_retained: ?*std.ArrayListUnmanaged(*ArrayBox) = null,
    capture_saw_managed_read: bool = false,
    capture_saw_managed_write: bool = false,
    capture_allocator: std.mem.Allocator = std.heap.c_allocator,
};

threadlocal var tls_session: ?*ActiveSession = null;

pub fn beginSession(sess: *ActiveSession) ?*ActiveSession {
    const prev = tls_session;
    tls_session = sess;
    return prev;
}

pub fn endSession(prev: ?*ActiveSession) void {
    tls_session = prev;
}

pub fn currentSession() ?*ActiveSession {
    return tls_session;
}

/// Wait ONLY for `target_epoch` on stream 0's inflight ring without blocking on
/// newer queued command buffers (e.g. overlapped next-round draft CB at `target_epoch + 1`).
pub fn waitForEpoch(target_epoch: u64) ext.Error!void {
    if (target_epoch == 0) return;
    if (g_rt) |rt| {
        try rt.streams[0].waitForEpoch(target_epoch);
    }
}

/// Flush any open command buffer and drain ALL inflight command buffers on every active GPU stream.
pub fn syncAll() ext.Error!void {
    if (g_rt) |rt| {
        try rt.syncAllStreams();
    }
}

/// Return the stream-0 GPU timeline write epoch of `arr`'s backing buffer (`0` = static / CPU-ready).
pub fn arrayWriteEpoch(arr: mlx_array) u64 {
    const box = boxFromArr(arr) orelse return 0;
    return box.rootBox().write_epochs[0].load(.acquire);
}

fn getRuntime() ext.Error!*Runtime {
    if (g_rt) |r| return r;
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (g_rt) |r| return r;
    const rt = std.heap.c_allocator.create(Runtime) catch return ext.Error.OutOfMemory;
    errdefer std.heap.c_allocator.destroy(rt);
    const ctx_val = try root.Context.init(std.heap.c_allocator);
    try rt.initInPlace(ctx_val);
    g_rt = rt;
    return rt;
}

pub fn getContext() ext.Error!*root.Context {
    if (tls_session) |s| return s.ctx;
    const rt = try getRuntime();
    return &rt.ctx;
}

pub fn initBackend(kind: ext.BackendKind) ext.Error!void {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    const next = std.heap.c_allocator.create(Runtime) catch return ext.Error.OutOfMemory;
    errdefer std.heap.c_allocator.destroy(next);
    const ctx_val = try root.Context.initBackend(std.heap.c_allocator, kind);
    try next.initInPlace(ctx_val);
    const old_opt = g_rt;
    g_rt = next;
    if (old_opt) |old| {
        old.deinitInPlace();
        std.heap.c_allocator.destroy(old);
    }
}

pub fn shutdown() void {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (g_rt) |old| {
        g_rt = null;
        old.deinitInPlace();
        std.heap.c_allocator.destroy(old);
    }
}

fn noteAllocBytes(n: usize) void {
    const cur = g_active_bytes.fetchAdd(n, .monotonic) + n;
    _ = g_peak_bytes.fetchMax(cur, .monotonic);
}

fn noteFreeBytes(n: usize) void {
    _ = g_active_bytes.fetchSub(n, .monotonic);
}

// ── Reference-Counted Array Storage (`ArrayBox`) ─────────────────────────────

const Storage = union(enum) {
    empty: void,
    pooled_buf: struct {
        pb: root.pool.PooledBuf,
        rt: *Runtime,
    },
    tiny_const: struct {
        slot_idx: u16,
        tier: u8 = 0,
        rt: *Runtime,
    },
    owned_buf: ext.Buffer,
    arena_ref: void,
    view_of: *ArrayBox,
    managed_payload: struct {
        payload: ?*anyopaque,
        dtor: ?*const fn (?*anyopaque) callconv(.c) void,
        wrapped_raw: ?*anyopaque,
        vt: *const ext.backend.VTable,
        rt: ?*Runtime,
    },
};

pub const ArrayBox = struct {
    refcount: std.atomic.Value(u32) = .init(1),
    use_epochs: [MAX_GPU_STREAMS]std.atomic.Value(u64) = @splat(.init(0)),
    write_epochs: [MAX_GPU_STREAMS]std.atomic.Value(u64) = @splat(.init(0)),
    resident_rt: std.atomic.Value(?*Runtime) = .init(null),
    tensor: ext.Tensor = .{},
    strides_u: [ext.types.MAX_DIMS]usize = @splat(0),
    storage: Storage = .empty,

    fn rootBox(self: *ArrayBox) *ArrayBox {
        var cur = self;
        while (true) {
            switch (cur.storage) {
                .view_of => |parent| cur = parent,
                else => return cur,
            }
        }
    }

    fn snapshotUseEpochs(self: *const ArrayBox) EpochVec {
        var eps: EpochVec = ZERO_EPOCHS;
        inline for (0..MAX_GPU_STREAMS) |k| {
            eps[k] = self.use_epochs[k].load(.acquire);
        }
        return eps;
    }

    fn snapshotWriteEpochs(self: *const ArrayBox) EpochVec {
        var eps: EpochVec = ZERO_EPOCHS;
        inline for (0..MAX_GPU_STREAMS) |k| {
            eps[k] = self.write_epochs[k].load(.acquire);
        }
        return eps;
    }

    fn hasAnyWriteEpoch(self: *const ArrayBox) bool {
        inline for (0..MAX_GPU_STREAMS) |k| {
            if (self.write_epochs[k].load(.acquire) > 0) return true;
        }
        return false;
    }

    fn hasAnyUseEpoch(self: *const ArrayBox) bool {
        inline for (0..MAX_GPU_STREAMS) |k| {
            if (self.use_epochs[k].load(.acquire) > 0) return true;
        }
        return false;
    }

    /// Lazily wires `.managed_payload` (mmap'd model weights) and `.owned_buf` buffers into
    /// the queue's `MTLResidencySet` on first GPU touch (zero per-CB IOGPU re-wiring, zero
    /// wiring of CPU-only mmap tables like PLE n-gram). Single atomic load on subsequent hits.
    fn ensureGpuResident(self: *ArrayBox) void {
        if (self.resident_rt.load(.acquire) != null) return;
        if (!isWeightResidencyEnabled()) return;
        switch (self.storage) {
            .managed_payload => |m| {
                const raw = m.wrapped_raw orelse return;
                const rt = m.rt orelse return;
                if (g_rt == null or g_rt.? != rt) return;
                if (self.tensor.nbytes() == 0 or self.tensor.nbytes() > WEIGHT_RESIDENCY_MAX_BYTES) return;
                if (self.resident_rt.cmpxchgStrong(null, rt, .acq_rel, .acquire) == null) {
                    rt.ctx.makeBufferResident(raw);
                }
            },
            .owned_buf => |b| {
                const rt = g_rt orelse return;
                if (b.len == 0 or b.len > WEIGHT_RESIDENCY_MAX_BYTES) return;
                if (self.resident_rt.cmpxchgStrong(null, rt, .acq_rel, .acquire) == null) {
                    rt.ctx.makeBufferResident(b.raw);
                }
            },
            else => {},
        }
    }

    fn markUsedOn(self: *ArrayBox, stream_id: u8, ep: u64) void {
        if (ep == 0) return;
        const sid: usize = if (stream_id < MAX_GPU_STREAMS) stream_id else 0;
        const rb = self.rootBox();
        rb.ensureGpuResident();
        _ = rb.use_epochs[sid].fetchMax(ep, .acq_rel);
    }

    fn markWrittenOn(self: *ArrayBox, stream_id: u8, ep: u64) void {
        if (ep == 0) return;
        const sid: usize = if (stream_id < MAX_GPU_STREAMS) stream_id else 0;
        const rb = self.rootBox();
        rb.ensureGpuResident();
        _ = rb.use_epochs[sid].fetchMax(ep, .acq_rel);
        _ = rb.write_epochs[sid].fetchMax(ep, .acq_rel);
    }

    fn markUsed(self: *ArrayBox, ep: u64) void {
        self.markUsedOn(0, ep);
    }

    fn markWritten(self: *ArrayBox, ep: u64) void {
        self.markWrittenOn(0, ep);
    }

    fn syncStridesU(self: *ArrayBox) void {
        for (0..ext.types.MAX_DIMS) |i| {
            self.strides_u[i] = if (i < self.tensor.ndim and self.tensor.strides[i] >= 0)
                @intCast(self.tensor.strides[i])
            else
                0;
        }
    }

    fn retain(self: *ArrayBox) void {
        _ = self.refcount.fetchAdd(1, .monotonic);
    }

    fn release(self: *ArrayBox) void {
        if (self.refcount.fetchSub(1, .acq_rel) == 1) {
            const eps = self.snapshotUseEpochs();
            switch (self.storage) {
                .empty, .arena_ref => {},
                .view_of => |parent| parent.release(),
                .pooled_buf => |p| {
                    noteFreeBytes(p.pb.capacity);
                    p.rt.pool.releaseMulti(p.pb, eps);
                },
                .tiny_const => |tc| {
                    if (tc.tier == 1) {
                        tc.rt.med_ring.releaseSlot(tc.slot_idx, eps);
                    } else {
                        tc.rt.tiny_ring.releaseSlot(tc.slot_idx, eps);
                    }
                },
                .owned_buf => |*b| {
                    const res_rt = self.resident_rt.load(.acquire);
                    const has_res = (res_rt != null and g_rt != null and g_rt.? == res_rt.?);
                    const live_rt: ?*Runtime = if (has_res) res_rt.? else g_rt;
                    if (self.hasAnyUseEpoch()) {
                        if (live_rt) |rt| {
                            if (!rt.areEpochsCompleted(eps)) {
                                if (tls_session) |sess| {
                                    if (sess.direct_session) |ds| {
                                        if (eps[0] >= ds.epoch and ds.epoch > 0) {
                                            ds.flushAndWaitInSession() catch {};
                                        }
                                    }
                                }
                                if (tls_session == null and rt.deferFreeAsync(.{
                                    .eps = eps,
                                    .kind = .owned_buf,
                                    .owned_buf = b.*,
                                    .evict_residency = has_res,
                                })) {
                                    std.heap.c_allocator.destroy(self);
                                    return;
                                }
                                rt.waitForEpochs(eps) catch {};
                            }
                        }
                    }
                    if (has_res) {
                        res_rt.?.ctx.evictBufferResident(b.raw);
                        res_rt.?.ctx.commitResidency();
                    }
                    noteFreeBytes(b.len);
                    b.deinit();
                },
                .managed_payload => |m| {
                    const res_rt = self.resident_rt.load(.acquire);
                    const has_res = (res_rt != null and g_rt != null and g_rt.? == res_rt.?);
                    if (self.hasAnyUseEpoch()) {
                        if (m.rt) |rt| {
                            if (g_rt != null and g_rt.? == rt and !rt.areEpochsCompleted(eps)) {
                                if (tls_session) |sess| {
                                    if (sess.direct_session) |ds| {
                                        if (eps[0] >= ds.epoch and ds.epoch > 0) {
                                            ds.flushAndWaitInSession() catch {};
                                        }
                                    }
                                }
                                if (tls_session == null and rt.deferFreeAsync(.{
                                    .eps = eps,
                                    .kind = .managed_payload,
                                    .wrapped_raw = m.wrapped_raw,
                                    .vt = m.vt,
                                    .evict_residency = has_res,
                                    .payload = m.payload,
                                    .dtor = m.dtor,
                                })) {
                                    std.heap.c_allocator.destroy(self);
                                    return;
                                }
                                rt.waitForEpochs(eps) catch {};
                            }
                        }
                    }
                    if (m.wrapped_raw) |raw| {
                        if (has_res) {
                            res_rt.?.ctx.evictBufferResident(raw);
                            res_rt.?.ctx.commitResidency();
                        }
                        m.vt.bufferRelease(raw);
                    }
                    if (m.dtor) |d| d(m.payload);
                },
            }
            std.heap.c_allocator.destroy(self);
        }
    }
};

fn boxFromArr(arr: mlx_array) ?*ArrayBox {
    const p = arr.ctx orelse return null;
    return @ptrCast(@alignCast(p));
}

fn arrFromBox(box: *ArrayBox) mlx_array {
    return .{ .ctx = @ptrCast(box) };
}

fn ensureHostReadable(box: *ArrayBox) void {
    const rb = box.rootBox();
    if (tls_session) |sess| {
        if (sess.record_only) {
            const in_cap_arena = if (sess.arena) |ar| (rb.tensor.mtl_buf == ar.buf.raw) else false;
            if (in_cap_arena or rb.tensor.patch_id != null or rb.hasAnyWriteEpoch()) {
                sess.non_recordable = true;
            }
            return;
        }
        const wes = rb.snapshotWriteEpochs();
        if (sess.direct_session) |ds| {
            if (wes[0] >= ds.epoch and ds.epoch > 0) {
                ds.flushAndWaitInSession() catch |e| {
                    recordError(@errorName(e));
                };
            }
        }
        if (g_rt) |rt| {
            rt.waitForEpochs(wes) catch |e| {
                recordError(@errorName(e));
            };
        }
        return;
    }
    const wes = rb.snapshotWriteEpochs();
    if (g_rt) |rt| {
        rt.waitForEpochs(wes) catch |e| {
            recordError(@errorName(e));
        };
    }
}

fn allocFreshPooledBox(rt: *Runtime, dims: []const i32, dt: ext.DType, gpu_only: bool) ext.Error!*ArrayBox {
    const target_sid: u8 = if (tls_session != null)
        0
    else if (tls_op_stream_id < MAX_GPU_STREAMS)
        tls_op_stream_id
    else
        0;
    return allocFreshPooledBoxOnStream(rt, dims, dt, gpu_only, target_sid);
}

fn allocFreshPooledBoxWithAvoid(
    rt: *Runtime,
    dims: []const i32,
    dt: ext.DType,
    target_sid: u8,
    avoid_dirty: []const *anyopaque,
    avoid_reads: []const *anyopaque,
) ext.Error!*ArrayBox {
    const box = std.heap.c_allocator.create(ArrayBox) catch return ext.Error.OutOfMemory;
    errdefer std.heap.c_allocator.destroy(box);
    const tmp_t = try ext.Tensor.initContiguous(null, 0, null, dims, dt);
    const need_bytes = @max(tmp_t.nbytes(), 16);
    const sid: u8 = if (target_sid < MAX_GPU_STREAMS) target_sid else 0;
    const pb = try rt.pool.acquireForGpuOnStream(need_bytes, sid, avoid_dirty, avoid_reads);
    errdefer rt.pool.releaseMulti(pb, pb.retired_epochs);
    const t = try pb.buf.asTensor(dims, dt);
    noteAllocBytes(pb.capacity);
    box.* = .{
        .tensor = t,
        .storage = .{ .pooled_buf = .{ .pb = pb, .rt = rt } },
    };
    inline for (0..MAX_GPU_STREAMS) |k| {
        if (pb.retired_epochs[k] > 0) {
            box.use_epochs[k].store(pb.retired_epochs[k], .release);
        }
    }
    box.syncStridesU();
    return box;
}

fn allocFreshPooledBoxOnStream(rt: *Runtime, dims: []const i32, dt: ext.DType, gpu_only: bool, target_sid: u8) ext.Error!*ArrayBox {
    const box = std.heap.c_allocator.create(ArrayBox) catch return ext.Error.OutOfMemory;
    errdefer std.heap.c_allocator.destroy(box);
    const tmp_t = try ext.Tensor.initContiguous(null, 0, null, dims, dt);
    const need_bytes = @max(tmp_t.nbytes(), 16);
    const sid: u8 = if (target_sid < MAX_GPU_STREAMS) target_sid else 0;
    const pb: root.pool.PooledBuf = if (!gpu_only)
        try rt.pool.acquire(need_bytes)
    else if (tls_session) |sess| blk: {
        if (!sess.record_only) {
            if (sess.barrier_tracker) |bt| {
                if (bt.enabled and (bt.dirty_len > 0 or bt.reads_len > 0)) {
                    break :blk try rt.pool.acquireForGpuOnStream(
                        need_bytes,
                        0,
                        bt.dirty_writes[0..bt.dirty_len],
                        bt.recent_reads[0..bt.reads_len],
                    );
                }
            }
        }
        break :blk try rt.pool.acquireForGpuOnStream(need_bytes, 0, &.{}, &.{});
    } else blk: {
        const st = try rt.getOrInitStream(sid);
        if (st.has_open_cb.load(.acquire)) {
            // Snapshot the open concurrent encoder's hazard pointers under `st.mu` and unlock
            // BEFORE locking `rt.pool.mu` inside `acquireForGpuOnStream` — strictly zero nested locks.
            var avoid_dirty: [BARRIER_TRACK_CAP]*anyopaque = undefined;
            var avoid_reads: [BARRIER_TRACK_CAP]*anyopaque = undefined;
            var n_dirty: usize = 0;
            var n_reads: usize = 0;
            {
                _ = std.c.pthread_mutex_lock(&st.mu);
                defer _ = std.c.pthread_mutex_unlock(&st.mu);
                if (st.open_cb != null and st.barrier_tracker.enabled) {
                    n_dirty = st.barrier_tracker.dirty_len;
                    n_reads = st.barrier_tracker.reads_len;
                    if (n_dirty > 0) @memcpy(avoid_dirty[0..n_dirty], st.barrier_tracker.dirty_writes[0..n_dirty]);
                    if (n_reads > 0) @memcpy(avoid_reads[0..n_reads], st.barrier_tracker.recent_reads[0..n_reads]);
                }
            }
            break :blk try rt.pool.acquireForGpuOnStream(
                need_bytes,
                sid,
                avoid_dirty[0..n_dirty],
                avoid_reads[0..n_reads],
            );
        }
        break :blk try rt.pool.acquireForGpuOnStream(need_bytes, sid, &.{}, &.{});
    };
    errdefer rt.pool.releaseMulti(pb, pb.retired_epochs);
    const t = try pb.buf.asTensor(dims, dt);
    noteAllocBytes(pb.capacity);
    box.* = .{
        .tensor = t,
        .storage = .{ .pooled_buf = .{ .pb = pb, .rt = rt } },
    };
    // Preserve any cross-stream retirement fence carried by a reused slab so `encodeOp*`
    // emits an exact GPU `encodeWaitForEvent` before writing to this buffer.
    inline for (0..MAX_GPU_STREAMS) |k| {
        if (pb.retired_epochs[k] > 0) {
            box.use_epochs[k].store(pb.retired_epochs[k], .release);
        }
    }
    box.syncStridesU();
    return box;
}

fn allocBoxWithPolicy(dims: []const i32, dt: ext.DType, gpu_only: bool) ext.Error!*ArrayBox {
    if (tls_session) |sess| {
        if (sess.arena) |ar| {
            const box = std.heap.c_allocator.create(ArrayBox) catch return ext.Error.OutOfMemory;
            errdefer std.heap.c_allocator.destroy(box);
            const t = try ar.allocTensor(dims, dt);
            if (sess.capture_allocs) |al_list| {
                al_list.append(sess.capture_allocator, .{
                    .old_off = t.byte_offset,
                    .size = @max(t.nbytes(), 16),
                }) catch return ext.Error.OutOfMemory;
            }
            box.* = .{ .tensor = t, .storage = .arena_ref };
            box.syncStridesU();
            return box;
        }
    }

    const rt = try getRuntime();
    return allocFreshPooledBox(rt, dims, dt, gpu_only);
}

fn recordCapturedExternalBoxes(sess: *ActiveSession, boxes: []const *ArrayBox, write_mask: u32) void {
    const ret_list = sess.capture_retained orelse return;
    for (boxes, 0..) |b, idx| {
        if (b.tensor.patch_id != null) continue;
        const rb = b.rootBox();
        rb.ensureGpuResident();
        switch (rb.storage) {
            .tiny_const, .pooled_buf, .owned_buf => {
                var exists = false;
                for (ret_list.items) |existing| {
                    if (existing == rb) {
                        exists = true;
                        break;
                    }
                }
                if (!exists) {
                    rb.retain();
                    ret_list.append(sess.capture_allocator, rb) catch {
                        rb.release();
                        sess.non_recordable = true;
                        return;
                    };
                }
            },
            .managed_payload => {
                sess.capture_saw_managed_read = true;
                if (isWriteInputSlot(write_mask, idx)) {
                    sess.capture_saw_managed_write = true;
                }
            },
            .empty, .arena_ref, .view_of => {},
        }
    }
}

fn allocOutputBox(dims: []const i32, dt: ext.DType) ext.Error!*ArrayBox {
    return allocBoxWithPolicy(dims, dt, true);
}

fn allocHostBox(dims: []const i32, dt: ext.DType) ext.Error!*ArrayBox {
    return allocBoxWithPolicy(dims, dt, false);
}

fn makeViewBox(parent: *ArrayBox, t: ext.Tensor) ext.Error!*ArrayBox {
    const box = std.heap.c_allocator.create(ArrayBox) catch return ext.Error.OutOfMemory;
    parent.retain();
    box.* = .{
        .tensor = t,
        .storage = .{ .view_of = parent },
    };
    box.syncStridesU();
    return box;
}

fn assignResult(res: *mlx_array, out_box: *ArrayBox) void {
    if (boxFromArr(res.*)) |old| old.release();
    res.* = arrFromBox(out_box);
}

fn assignRetained(res: *mlx_array, out_box: *ArrayBox) void {
    out_box.retain();
    if (boxFromArr(res.*)) |old| old.release();
    res.* = arrFromBox(out_box);
}

/// Scans `inputs` and `outputs` for cross-stream RAW/WAW/WAR dependencies relative to
/// `target_sid` and asynchronously flushes any producer stream whose open CB contains the
/// required epoch — strictly BEFORE `rt.streams[target_sid].mu` is locked (zero nested locks,
/// zero GPU deadlock). Single atomic load no-op when no secondary stream has been initialized.
fn collectAndFlushCrossStreamWaits(
    rt: *Runtime,
    target_sid: u8,
    inputs: []const *ArrayBox,
    outputs: []const *ArrayBox,
    write_in_mask: u32,
) ext.Error!EpochVec {
    if (!rt.any_secondary_active.load(.acquire)) return ZERO_EPOCHS;

    var waits: EpochVec = ZERO_EPOCHS;
    for (inputs, 0..) |ib, idx| {
        const rb = ib.rootBox();
        const is_in_write = isWriteInputSlot(write_in_mask, idx) and
            rb.storage != .managed_payload;
        inline for (0..MAX_GPU_STREAMS) |k| {
            if (k != target_sid) {
                const dep = if (is_in_write)
                    rb.use_epochs[k].load(.acquire)
                else
                    rb.write_epochs[k].load(.acquire);
                if (dep > waits[k]) waits[k] = dep;
            }
        }
    }
    for (outputs) |ob| {
        const rb = ob.rootBox();
        inline for (0..MAX_GPU_STREAMS) |k| {
            if (k != target_sid) {
                const dep = rb.use_epochs[k].load(.acquire);
                if (dep > waits[k]) waits[k] = dep;
            }
        }
    }

    inline for (0..MAX_GPU_STREAMS) |k| {
        if (k != target_sid and waits[k] > 0) {
            if (k > 0 and !rt.stream_ready[k].load(.acquire)) {
                waits[k] = 0;
            } else if (rt.streams[k].isEpochCompleted(waits[k])) {
                waits[k] = 0;
            } else {
                try rt.streams[k].flushAsyncIfEpoch(waits[k]);
                if (rt.streams[k].isEpochCompleted(waits[k])) {
                    waits[k] = 0;
                }
            }
        }
    }
    return waits;
}

/// Encodes an op onto the active `ActiveSession` encoder or onto the auto-pipelined `ActiveStream`
/// selected by `tls_op_stream_id` (adaptive CB cadence, cross-stream GPU `MTLSharedEvent`
/// dependency waits, and asynchronous CB commits with ZERO host waits).
fn encodeOp(
    inputs: []const *ArrayBox,
    outputs: []const *ArrayBox,
    comptime body: anytype,
    args: anytype,
) ext.Error!void {
    return encodeOpImpl(inputs, outputs, null, body, args);
}

fn encodeOpImpl(
    inputs: []const *ArrayBox,
    outputs: []const *ArrayBox,
    work_elems_override: ?usize,
    comptime body: anytype,
    args: anytype,
) ext.Error!void {
    if (tls_session) |sess| {
        if (sess.record_only) {
            recordCapturedExternalBoxes(sess, inputs, 0);
            recordCapturedExternalBoxes(sess, outputs, 0xFFFF_FFFF);
        } else if (sess.barrier_tracker) |bt| {
            bt.prepareOp(sess.enc, inputs, outputs, 0);
        }
        if (sess.epoch != 0) {
            for (inputs) |ib| ib.markUsedOn(0, sess.epoch);
            for (outputs) |ob| ob.markWrittenOn(0, sess.epoch);
        }
        try @call(.auto, body, .{ sess.ctx, sess.enc } ++ args);
        if (!sess.record_only) {
            if (sess.direct_session) |ds| {
                try ds.maybeEarlyKick();
            }
        }
        return;
    }
    const rt = try getRuntime();
    const sid: u8 = if (tls_op_stream_id < MAX_GPU_STREAMS) tls_op_stream_id else 0;
    const st = try rt.getOrInitStream(sid);
    const waits = try collectAndFlushCrossStreamWaits(rt, sid, inputs, outputs, 0);
    _ = std.c.pthread_mutex_lock(&st.mu);
    defer _ = std.c.pthread_mutex_unlock(&st.mu);
    try st.ensureOpenWithWaitsLocked(rt, waits);
    const ep = st.open_epoch;
    for (inputs) |ib| ib.markUsedOn(sid, ep);
    for (outputs) |ob| {
        ob.markWrittenOn(sid, ep);
        if (work_elems_override == null and ob.tensor.elemCount() >= HEAVY_OP_ELEM_THRESHOLD) {
            st.cb_has_heavy_op = true;
        }
    }
    if (work_elems_override) |we| {
        if (we >= HEAVY_OP_ELEM_THRESHOLD) {
            st.cb_has_heavy_op = true;
        }
    }
    const enc = &st.open_enc.?;
    st.barrier_tracker.prepareOp(enc, inputs, outputs, 0);
    const before = enc.dispatch_count;
    try @call(.auto, body, .{ &rt.ctx, enc } ++ args);
    const added = enc.dispatch_count -| before;
    st.pending_dispatches += @max(added, 1);
    const limit = st.currentCbLimit();
    if (st.pending_dispatches >= limit) {
        try st.flushAsyncLocked();
    }
}

/// Encodes a custom Metal kernel (using `write_in_mask` so read-only inputs only stamp `markUsed`
/// and in-place mutated non-managed inputs stamp `markWritten`) onto the active stream.
fn encodeCustomOp(
    inputs: []const *ArrayBox,
    outputs: []const *ArrayBox,
    write_in_mask: u32,
    comptime body: anytype,
    args: anytype,
) ext.Error!void {
    if (tls_session) |sess| {
        if (sess.record_only) {
            recordCapturedExternalBoxes(sess, inputs, write_in_mask);
            recordCapturedExternalBoxes(sess, outputs, 0xFFFF_FFFF);
        } else if (sess.barrier_tracker) |bt| {
            bt.prepareOp(sess.enc, inputs, outputs, write_in_mask);
        }
        if (sess.epoch != 0) {
            for (inputs, 0..) |ib, idx| {
                const is_in_write = isWriteInputSlot(write_in_mask, idx);
                const rb = ib.rootBox();
                if (is_in_write and rb.storage != .managed_payload) {
                    ib.markWrittenOn(0, sess.epoch);
                } else {
                    ib.markUsedOn(0, sess.epoch);
                }
            }
            for (outputs) |ob| ob.markWrittenOn(0, sess.epoch);
        }
        try @call(.auto, body, .{ sess.ctx, sess.enc } ++ args);
        if (!sess.record_only) {
            if (sess.direct_session) |ds| {
                try ds.maybeEarlyKick();
            }
        }
        return;
    }
    const rt = try getRuntime();
    const sid: u8 = if (tls_op_stream_id < MAX_GPU_STREAMS) tls_op_stream_id else 0;
    const st = try rt.getOrInitStream(sid);
    const waits = try collectAndFlushCrossStreamWaits(rt, sid, inputs, outputs, write_in_mask);
    _ = std.c.pthread_mutex_lock(&st.mu);
    defer _ = std.c.pthread_mutex_unlock(&st.mu);
    try st.ensureOpenWithWaitsLocked(rt, waits);
    const ep = st.open_epoch;
    for (inputs, 0..) |ib, idx| {
        const is_in_write = isWriteInputSlot(write_in_mask, idx);
        const rb = ib.rootBox();
        if (is_in_write and rb.storage != .managed_payload) {
            ib.markWrittenOn(sid, ep);
        } else {
            ib.markUsedOn(sid, ep);
        }
    }
    for (outputs) |ob| {
        ob.markWrittenOn(sid, ep);
        if (ob.tensor.elemCount() >= HEAVY_OP_ELEM_THRESHOLD) {
            st.cb_has_heavy_op = true;
        }
    }
    const enc = &st.open_enc.?;
    st.barrier_tracker.prepareOp(enc, inputs, outputs, write_in_mask);
    const before = enc.dispatch_count;
    try @call(.auto, body, .{ &rt.ctx, enc } ++ args);
    const added = enc.dispatch_count -| before;
    st.pending_dispatches += @max(added, 1);
    const limit = st.currentCbLimit();
    if (st.pending_dispatches >= limit) {
        try st.flushAsyncLocked();
    }
}

// ── Zero-libmlx Single-Queue `NativeDirectSession` & Record-Only `NativeGraph` ─

pub const DEFAULT_GRAPH_CAPTURE_ARENA_BYTES: usize = 512 * 1024 * 1024;
pub const DEFAULT_GRAPH_CONST_ARENA_BYTES: usize = 256 * 1024;

/// Concurrent single-queue direct execution session on `ActiveStream`'s queue.
/// Keeps all `mlx_*` and `mlx_fast_metal_kernel_apply` ops encoding directly into a
/// `MTLDispatchTypeConcurrent` encoder with O(1) RAW/WAW/WAR barrier tracking and optional
/// early GPU kick (`QS_DIRECT_EARLY_KICK`, default 64 dispatches) so the GPU starts Layer 0
/// while CPU encodes remaining layers.
pub const NativeDirectSession = struct {
    rt: ?*Runtime = null,
    cb: ?ext.CommandBuffer = null,
    enc: ?ext.Encoder = null,
    epoch: u64 = 0,
    early_kick_dispatches: u32 = 0,
    early_kicked: bool = false,
    use_concurrent: bool = true,
    total_dispatches: u32 = 0,
    barrier_tracker: ConcurrentBarrierTracker = .{},
    session: ActiveSession = undefined,
    prev_session: ?*ActiveSession = null,
    active: bool = false,

    pub fn init() NativeDirectSession {
        return .{};
    }

    /// Open a concurrent CommandBuffer + Compute Encoder on the runtime's single queue and activate
    /// it on the current thread. Pass `arena = null` to allocate refcounted `SlabPool` outputs
    /// (safe to outlive the session), or pass a scratch `*ext.Arena` for zero-pool-alloc mode.
    pub fn begin(self: *NativeDirectSession, arena: ?*ext.Arena) ext.Error!void {
        if (self.active) return ext.Error.UnsupportedOperation;
        const rt = try getRuntime();
        try rt.syncSecondaryStreams();
        try rt.streams[0].flushAsync();
        const ep = rt.streams[0].nextEpoch();
        var cb = try rt.ctx.beginCommandBuffer(isUnretainedCbEnabled());
        errdefer cb.release();
        const use_concurrent = isConcurrentEncoderEnabled();
        const enc = if (use_concurrent)
            try cb.beginComputeConcurrent()
        else
            try cb.beginCompute();
        rt.streams[0].waitPrevFence(&enc);

        self.rt = rt;
        self.cb = cb;
        self.enc = enc;
        self.epoch = ep;
        self.early_kick_dispatches = resolveDirectEarlyKick();
        self.early_kicked = false;
        self.use_concurrent = use_concurrent;
        self.total_dispatches = 0;
        self.barrier_tracker = .{ .enabled = use_concurrent or (rt.streams[0].fence != null) };
        const enc_ptr: *ext.Encoder = if (self.enc) |*enc_ref| enc_ref else unreachable;
        self.session = .{
            .ctx = &rt.ctx,
            .arena = arena,
            .enc = enc_ptr,
            .epoch = ep,
            .record_only = false,
            .non_recordable = false,
            .barrier_tracker = &self.barrier_tracker,
            .direct_session = self,
        };
        self.prev_session = beginSession(&self.session);
        self.active = true;
    }

    fn openReplacementCb(self: *NativeDirectSession) ext.Error!void {
        const rt = self.rt orelse return ext.Error.CommandBufferBeginFailed;
        const next_ep = rt.streams[0].nextEpoch();
        var next_cb = try rt.ctx.beginCommandBuffer(isUnretainedCbEnabled());
        errdefer next_cb.release();
        const next_enc = if (self.use_concurrent)
            try next_cb.beginComputeConcurrent()
        else
            try next_cb.beginCompute();
        rt.streams[0].waitPrevFence(&next_enc);
        self.cb = next_cb;
        self.enc = next_enc;
        self.epoch = next_ep;
        self.barrier_tracker.reset();
        self.session.epoch = next_ep;
        self.session.enc = if (self.enc) |*enc_ref| enc_ref else unreachable;
    }

    fn maybeEarlyKick(self: *NativeDirectSession) ext.Error!void {
        if (self.early_kicked or self.early_kick_dispatches == 0) return;
        const cur_enc = self.enc orelse return;
        if (cur_enc.dispatch_count < self.early_kick_dispatches) return;
        self.early_kicked = true;
        if (self.enc) |*enc_ref| {
            self.total_dispatches += enc_ref.dispatch_count;
            self.rt.?.streams[0].updateFenceOnEncoder(enc_ref);
            enc_ref.end();
            self.enc = null;
        }
        var cur_cb = self.cb orelse return ext.Error.CommandBufferCommitFailed;
        self.cb = null;
        try self.rt.?.streams[0].submitExternalAsync(&cur_cb, self.epoch);
        try self.openReplacementCb();
    }

    fn flushAndWaitInSession(self: *NativeDirectSession) ext.Error!void {
        if (!self.active) return;
        if (self.enc) |*enc_ref| {
            self.total_dispatches += enc_ref.dispatch_count;
            self.rt.?.streams[0].updateFenceOnEncoder(enc_ref);
            enc_ref.end();
            self.enc = null;
        }
        if (self.cb) |*cb_ref| {
            var cur_cb = cb_ref.*;
            self.cb = null;
            _ = try self.rt.?.streams[0].submitExternalAndWait(&cur_cb, self.epoch);
        }
        try self.openReplacementCb();
    }

    pub fn dispatchCount(self: *const NativeDirectSession) u32 {
        return self.total_dispatches + (if (self.enc) |enc| enc.dispatch_count else 0);
    }

    pub fn barrierCount(self: *const NativeDirectSession) u32 {
        return self.barrier_tracker.barrier_count;
    }

    /// End encoding, signal the timeline event, commit residency, submit asynchronously into
    /// `ActiveStream`'s inflight ring (ZERO host wait), and return the submitted epoch.
    pub fn commitAsync(self: *NativeDirectSession) ext.Error!u64 {
        if (!self.active) return ext.Error.CommandBufferCommitFailed;
        endSession(self.prev_session);
        self.prev_session = null;
        self.active = false;
        if (self.enc) |*enc| {
            self.total_dispatches += enc.dispatch_count;
            self.rt.?.streams[0].updateFenceOnEncoder(enc);
            enc.end();
            self.enc = null;
        }
        var cb = self.cb orelse return ext.Error.CommandBufferCommitFailed;
        self.cb = null;
        const ep = self.epoch;
        try self.rt.?.streams[0].submitExternalAsync(&cb, ep);
        return ep;
    }

    /// End encoding, signal the timeline event, commit residency, submit, and wait for completion.
    pub fn commitAndWait(self: *NativeDirectSession) ext.Error!ext.GpuTiming {
        if (!self.active) return ext.Error.CommandBufferCommitFailed;
        endSession(self.prev_session);
        self.prev_session = null;
        self.active = false;
        if (self.enc) |*enc| {
            self.total_dispatches += enc.dispatch_count;
            self.rt.?.streams[0].updateFenceOnEncoder(enc);
            enc.end();
            self.enc = null;
        }
        var cb = self.cb orelse return ext.Error.CommandBufferCommitFailed;
        self.cb = null;
        return self.rt.?.streams[0].submitExternalAndWait(&cb, self.epoch);
    }

    /// Abort/cleanup if returning early before commit (restores prior session and releases CB).
    pub fn deinit(self: *NativeDirectSession) void {
        if (self.active) {
            endSession(self.prev_session);
            self.prev_session = null;
            self.active = false;
        }
        if (self.enc) |*enc| {
            enc.end();
            self.enc = null;
        }
        if (self.cb) |*cb| {
            cb.release();
            self.cb = null;
        }
    }
};

/// Record-only Metal 4 concurrent capture & replay graph over `ext.replay.ReplayGraph`.
/// Captures `mlx_*` and `mlx_fast_metal_kernel_apply` ops WITHOUT committing, schedules
/// concurrent waves via `scheduleConcurrentGraphWithPatchBufs()`, compacts scratch allocations via
/// `compactGraphArena()` into an exact-sized resident `exec_arena`, and replays inside a
/// SINGLE `MTLDispatchTypeConcurrent` encoder with fresh refcounted `SlabPool` output boxes
/// (zero `exec_arena` output aliasing across segments or rounds).
pub const NativeGraph = struct {
    const CaptureState = struct {
        cap_arena: ext.Arena,
        rec_enc: ext.Encoder,
        allocs: std.ArrayListUnmanaged(ext.replay.ArenaAlloc) = .empty,
        in_bufs: std.ArrayListUnmanaged(?*anyopaque) = .empty,
        retained: std.ArrayListUnmanaged(*ArrayBox) = .empty,
        session: ActiveSession = undefined,
        prev_session: ?*ActiveSession = null,
    };

    const InputSpec = struct {
        dtype: ext.DType,
        ndim: u8,
        shape: [ext.types.MAX_DIMS]i32,
        strides: [ext.types.MAX_DIMS]i64,
    };

    allocator: std.mem.Allocator,
    rt: ?*Runtime = null,
    graph: ext.ReplayGraph,
    const_arena: ?ext.Arena = null,
    exec_arena: ?ext.Arena = null,
    enable_concurrent: bool = true,
    finalized: bool = false,
    n_waves: u32 = 0,
    internal_barriers: u32 = 0,
    compacted_bytes: usize = 0,
    in_count: usize = 0,
    direct_out_count: usize = 0,
    last_replay_epoch: std.atomic.Value(u64) = .init(0),
    input_is_write: std.ArrayListUnmanaged(bool) = .empty,
    in_alias_id: std.ArrayListUnmanaged(u16) = .empty,
    in_cap_ext_buf: std.ArrayListUnmanaged(?*anyopaque) = .empty,
    in_specs: std.ArrayListUnmanaged(InputSpec) = .empty,
    out_specs: std.ArrayListUnmanaged(ext.Tensor) = .empty,
    out_patch_ids: std.ArrayListUnmanaged(?u16) = .empty,
    out_direct_patch_ids: std.ArrayListUnmanaged(?u16) = .empty,
    ext_write_bufs: std.ArrayListUnmanaged(*anyopaque) = .empty,
    mutable_retained_bufs: std.ArrayListUnmanaged(*anyopaque) = .empty,
    has_managed_retained: bool = false,
    ext_write_has_managed: bool = false,
    retained_boxes: std.ArrayListUnmanaged(*ArrayBox) = .empty,
    retained_is_write: std.ArrayListUnmanaged(bool) = .empty,
    cap_state: ?*CaptureState = null,

    pub fn init(allocator: std.mem.Allocator) NativeGraph {
        return .{
            .allocator = allocator,
            .graph = ext.ReplayGraph.init(allocator),
            .enable_concurrent = isConcurrentEncoderEnabled(),
        };
    }

    pub fn initWithOptions(allocator: std.mem.Allocator, enable_concurrent: bool) NativeGraph {
        return .{
            .allocator = allocator,
            .graph = ext.ReplayGraph.init(allocator),
            .enable_concurrent = enable_concurrent,
        };
    }

    fn releaseRetainedBoxes(self: *NativeGraph, ep: u64) void {
        for (self.retained_boxes.items, 0..) |rb, i| {
            if (ep > 0) {
                if (i < self.retained_is_write.items.len and self.retained_is_write.items[i]) {
                    rb.markWritten(ep);
                } else {
                    rb.markUsed(ep);
                }
            }
            rb.release();
        }
        self.retained_boxes.clearRetainingCapacity();
        self.retained_is_write.clearRetainingCapacity();
    }

    pub fn deinit(self: *NativeGraph) void {
        self.abortCapture();
        const last_ep = self.last_replay_epoch.load(.acquire);
        if (last_ep > 0) {
            if (self.rt) |rt| {
                rt.streams[0].waitForEpoch(last_ep) catch {};
            }
            self.last_replay_epoch.store(0, .release);
        }
        self.releaseRetainedBoxes(last_ep);
        self.retained_boxes.deinit(self.allocator);
        self.retained_is_write.deinit(self.allocator);
        self.mutable_retained_bufs.deinit(self.allocator);
        var evicted = false;
        if (self.exec_arena) |*ea| {
            if (self.rt) |rt| {
                rt.ctx.evictBufferResident(ea.buf.raw);
                evicted = true;
            }
            ea.deinit();
            self.exec_arena = null;
        }
        if (self.const_arena) |*ca| {
            if (self.rt) |rt| {
                rt.ctx.evictBufferResident(ca.buf.raw);
                evicted = true;
            }
            ca.deinit();
            self.const_arena = null;
        }
        if (evicted) {
            if (self.rt) |rt| rt.ctx.commitResidency();
        }
        self.input_is_write.deinit(self.allocator);
        self.in_alias_id.deinit(self.allocator);
        self.in_cap_ext_buf.deinit(self.allocator);
        self.in_specs.deinit(self.allocator);
        self.out_specs.deinit(self.allocator);
        self.out_patch_ids.deinit(self.allocator);
        self.out_direct_patch_ids.deinit(self.allocator);
        self.ext_write_bufs.deinit(self.allocator);
        self.graph.deinit();
    }

    pub fn cmdCount(self: *const NativeGraph) usize {
        return self.graph.cmdCount();
    }

    pub fn waveCount(self: *const NativeGraph) u32 {
        return self.n_waves;
    }

    pub fn compactedArenaBytes(self: *const NativeGraph) usize {
        return self.compacted_bytes;
    }

    pub fn isFinalized(self: *const NativeGraph) bool {
        return self.finalized;
    }

    pub fn beginCaptureDefault(self: *NativeGraph) ext.Error!void {
        return self.beginCapture(DEFAULT_GRAPH_CAPTURE_ARENA_BYTES, DEFAULT_GRAPH_CONST_ARENA_BYTES);
    }

    pub fn beginCapture(
        self: *NativeGraph,
        cap_arena_bytes: usize,
        const_arena_bytes: usize,
    ) ext.Error!void {
        if (self.cap_state != null or self.finalized) return ext.Error.UnsupportedOperation;
        const rt = try getRuntime();
        self.rt = rt;
        self.graph.clear();
        self.in_count = 0;
        self.direct_out_count = 0;
        self.internal_barriers = 0;
        self.in_specs.clearRetainingCapacity();
        self.in_cap_ext_buf.clearRetainingCapacity();
        self.n_waves = 0;
        self.compacted_bytes = 0;
        self.input_is_write.clearRetainingCapacity();
        self.in_alias_id.clearRetainingCapacity();
        self.out_specs.clearRetainingCapacity();
        self.out_patch_ids.clearRetainingCapacity();
        self.out_direct_patch_ids.clearRetainingCapacity();
        self.ext_write_bufs.clearRetainingCapacity();
        self.releaseRetainedBoxes(0);

        if (self.const_arena) |*old_ca| {
            rt.ctx.evictBufferResident(old_ca.buf.raw);
            rt.ctx.commitResidency();
            old_ca.deinit();
            self.const_arena = null;
        }

        var const_ar = try rt.ctx.createArena(const_arena_bytes);
        errdefer const_ar.deinit();

        const cs = self.allocator.create(CaptureState) catch return ext.Error.OutOfMemory;
        errdefer self.allocator.destroy(cs);
        cs.* = .{
            .cap_arena = try rt.ctx.createArena(cap_arena_bytes),
            .rec_enc = .{ .vt = rt.ctx.dev.vt, .raw = null },
        };
        cs.rec_enc.attachRecorder(&self.graph);

        rt.ctx.makeBufferResident(const_ar.buf.raw);
        self.const_arena = const_ar;

        const const_ar_ptr: *ext.Arena = if (self.const_arena) |*ca_ref| ca_ref else unreachable;
        cs.session = .{
            .ctx = &rt.ctx,
            .arena = &cs.cap_arena,
            .const_arena = const_ar_ptr,
            .enc = &cs.rec_enc,
            .epoch = 0,
            .record_only = true,
            .non_recordable = false,
            .capture_allocs = &cs.allocs,
            .capture_retained = &cs.retained,
            .capture_allocator = self.allocator,
        };
        cs.prev_session = beginSession(&cs.session);
        self.cap_state = cs;
    }

    /// Register a live dynamic buffer (KV cache, slot inputs, step indices, state buffers, or
    /// double-buffered output) for replay-time binding. Caller frees the returned proxy `mlx_array`
    /// after capture completes.
    pub fn bindDynamic(self: *NativeGraph, template: mlx_array) ext.Error!mlx_array {
        const cs = self.cap_state orelse return ext.Error.UnsupportedOperation;
        const src = boxFromArr(template) orelse return ext.Error.InvalidShape;
        if (src.storage == .empty) return ext.Error.InvalidShape;
        const pid: u16 = std.math.cast(u16, self.in_count) orelse return ext.Error.BufferSlotOverflow;

        cs.in_bufs.append(self.allocator, src.tensor.mtl_buf) catch return ext.Error.OutOfMemory;
        self.in_specs.append(self.allocator, .{
            .dtype = src.tensor.dtype,
            .ndim = src.tensor.ndim,
            .shape = src.tensor.shape,
            .strides = src.tensor.strides,
        }) catch {
            _ = cs.in_bufs.pop();
            return ext.Error.OutOfMemory;
        };

        var t = src.tensor;
        t.patch_id = pid;
        t.patch_rel_offset = 0;

        const proxy = std.heap.c_allocator.create(ArrayBox) catch {
            _ = cs.in_bufs.pop();
            _ = self.in_specs.pop();
            return ext.Error.OutOfMemory;
        };
        proxy.* = .{ .tensor = t, .storage = .arena_ref };
        proxy.syncStridesU();
        self.in_count += 1;
        return arrFromBox(proxy);
    }

    pub fn abortCapture(self: *NativeGraph) void {
        const cs = self.cap_state orelse return;
        self.cap_state = null;
        endSession(cs.prev_session);
        for (cs.retained.items) |rb| rb.release();
        cs.retained.deinit(self.allocator);
        cs.in_bufs.deinit(self.allocator);
        cs.allocs.deinit(self.allocator);
        cs.cap_arena.deinit();
        self.allocator.destroy(cs);
        self.graph.clear();
        self.in_count = 0;
        self.direct_out_count = 0;
        self.internal_barriers = 0;
        self.in_specs.clearRetainingCapacity();
        self.in_cap_ext_buf.clearRetainingCapacity();
        self.out_direct_patch_ids.clearRetainingCapacity();
        self.ext_write_bufs.clearRetainingCapacity();
        self.mutable_retained_bufs.clearRetainingCapacity();
        self.has_managed_retained = false;
        self.ext_write_has_managed = false;
        self.retained_is_write.clearRetainingCapacity();
        if (self.const_arena) |*ca| {
            if (self.rt) |rt| {
                rt.ctx.evictBufferResident(ca.buf.raw);
                rt.ctx.commitResidency();
            }
            ca.deinit();
            self.const_arena = null;
        }
    }

    /// Finalize record-only capture: runs `scheduleConcurrentGraphWithPatchBufs()` +
    /// direct output binding + `compactGraphArena()` into an exact-sized resident `exec_arena`
    /// and frees the capture arena. Fails with `ext.Error.UnsupportedOperation` if any op was
    /// non-recordable so callers cleanly fall back to `NativeDirectSession`.
    pub fn finalizeCapture(self: *NativeGraph, outputs: []const mlx_array) ext.Error!void {
        const cs = self.cap_state orelse return ext.Error.UnsupportedOperation;
        self.cap_state = null;
        endSession(cs.prev_session);
        defer {
            for (cs.retained.items) |rb| rb.release();
            cs.retained.deinit(self.allocator);
            cs.in_bufs.deinit(self.allocator);
            cs.allocs.deinit(self.allocator);
            cs.cap_arena.deinit();
            self.allocator.destroy(cs);
        }
        errdefer {
            self.graph.clear();
            self.in_count = 0;
            self.direct_out_count = 0;
            self.internal_barriers = 0;
            self.out_specs.clearRetainingCapacity();
            self.out_patch_ids.clearRetainingCapacity();
            self.out_direct_patch_ids.clearRetainingCapacity();
            self.ext_write_bufs.clearRetainingCapacity();
            self.mutable_retained_bufs.clearRetainingCapacity();
            self.has_managed_retained = false;
            self.ext_write_has_managed = false;
            self.input_is_write.clearRetainingCapacity();
            self.in_alias_id.clearRetainingCapacity();
            self.in_cap_ext_buf.clearRetainingCapacity();
            self.in_specs.clearRetainingCapacity();
            self.releaseRetainedBoxes(0);
            if (self.const_arena) |*ca| {
                if (self.rt) |rt| {
                    rt.ctx.evictBufferResident(ca.buf.raw);
                    rt.ctx.commitResidency();
                }
                ca.deinit();
                self.const_arena = null;
            }
        }

        if (cs.session.non_recordable or self.graph.cmdCount() == 0) {
            return ext.Error.UnsupportedOperation;
        }

        const rt = self.rt orelse return ext.Error.UnsupportedOperation;
        const cap_raw = cs.cap_arena.buf.raw;

        self.out_specs.ensureTotalCapacity(self.allocator, outputs.len) catch return ext.Error.OutOfMemory;
        self.out_patch_ids.ensureTotalCapacity(self.allocator, outputs.len) catch return ext.Error.OutOfMemory;
        for (outputs) |out_arr| {
            const ob = boxFromArr(out_arr) orelse return ext.Error.InvalidShape;
            if (ob.storage == .empty) return ext.Error.InvalidShape;
            self.out_specs.appendAssumeCapacity(ob.tensor);
            self.out_patch_ids.appendAssumeCapacity(ob.tensor.patch_id);
        }

        var sched = try self.graph.scheduleConcurrentGraphWithPatchBufs(
            cs.allocs.items,
            cap_raw,
            self.in_count,
            cs.in_bufs.items,
            self.enable_concurrent,
        );
        defer sched.deinit(self.allocator);
        self.n_waves = sched.n_waves;

        var int_barriers: u32 = 0;
        for (self.graph.cmds.items) |cmd| {
            if (cmd.barrier_before) int_barriers += 1;
        }
        self.internal_barriers = int_barriers;

        // Direct output binding: convert eligible contiguous non-aliased `cap_raw` output
        // allocations into replay-time `.patch_tensor` slots (`in_count + k`) so the producing
        // kernels write directly into freshly-allocated `SlabPool` output boxes (eliminating
        // both the trailing barrier + `encodeTensorCopy` wave AND reserving 0 `exec_arena` bytes).
        self.out_direct_patch_ids.ensureTotalCapacity(self.allocator, self.out_specs.items.len) catch return ext.Error.OutOfMemory;
        for (0..self.out_specs.items.len) |_| self.out_direct_patch_ids.appendAssumeCapacity(null);
        self.direct_out_count = 0;

        for (self.out_specs.items, 0..) |*os, oi| {
            if (self.out_patch_ids.items[oi] != null) continue;
            if (os.mtl_buf != cap_raw) continue;
            if (!os.isRowContiguous() or os.elemCount() == 0) continue;
            const ai = ext.replay.findArenaAlloc(cs.allocs.items, os.byte_offset) orelse continue;
            const al = cs.allocs.items[ai];
            if (os.byte_offset != al.old_off) continue;
            if (@max(os.nbytes(), 16) != al.size) continue;

            var shared_out = false;
            for (self.out_specs.items, 0..) |other_os, oj| {
                if (oj == oi) continue;
                if (other_os.mtl_buf == cap_raw) {
                    if (ext.replay.findArenaAlloc(cs.allocs.items, other_os.byte_offset)) |other_ai| {
                        if (other_ai == ai) {
                            shared_out = true;
                            break;
                        }
                    }
                }
            }
            if (shared_out) continue;

            var has_write_binding = false;
            for (self.graph.bindings.items) |b| {
                if (b.kind == .buffer and b.mtl_buf == cap_raw and b.is_write) {
                    if (ext.replay.findArenaAlloc(cs.allocs.items, b.offset_or_len) == ai) {
                        has_write_binding = true;
                        break;
                    }
                }
            }
            if (!has_write_binding) continue;

            const next_pid = std.math.cast(u16, self.in_count + self.direct_out_count) orelse continue;
            self.out_direct_patch_ids.items[oi] = next_pid;
            self.direct_out_count += 1;

            for (self.graph.bindings.items) |*b| {
                if (b.kind == .buffer and b.mtl_buf == cap_raw) {
                    if (ext.replay.findArenaAlloc(cs.allocs.items, b.offset_or_len) == ai) {
                        b.kind = .patch_tensor;
                        b.patch_id = next_pid;
                        b.offset_or_len = b.offset_or_len - al.old_off;
                        b.mtl_buf = null;
                    }
                }
            }
            os.mtl_buf = null;
            os.host_ptr = null;
            os.byte_offset = 0;
        }

        var dummy_sentinel: u8 = 0;
        const dummy_raw: *anyopaque = @ptrCast(&dummy_sentinel);
        var sizing_arena: ext.Arena = .{
            .buf = .{
                .vt = rt.ctx.dev.vt,
                .raw = dummy_raw,
                .ptr = null,
                .len = cs.cap_arena.capacity(),
                .domain = .unified_shared,
            },
        };
        const compacted_hw = try self.graph.compactGraphArena(
            self.out_specs.items,
            cs.allocs.items,
            sched.cmd_waves,
            cap_raw,
            &sizing_arena,
        );
        self.compacted_bytes = compacted_hw;

        self.input_is_write.ensureTotalCapacity(self.allocator, self.in_count) catch return ext.Error.OutOfMemory;
        for (0..self.in_count) |_| self.input_is_write.appendAssumeCapacity(false);
        for (self.graph.bindings.items) |b| {
            if (b.kind == .patch_tensor and b.is_write and b.patch_id < self.in_count) {
                self.input_is_write.items[b.patch_id] = true;
            }
        }

        // Record capture-time alias groups so replay can detect any unmodeled runtime buffer aliasing.
        self.in_alias_id.ensureTotalCapacity(self.allocator, self.in_count) catch return ext.Error.OutOfMemory;
        for (0..self.in_count) |pi| {
            var gid: u16 = @intCast(pi);
            if (pi < cs.in_bufs.items.len) {
                if (cs.in_bufs.items[pi]) |mb| {
                    for (0..pi) |pj| {
                        if (cs.in_bufs.items[pj] == mb) {
                            gid = @intCast(pj);
                            break;
                        }
                    }
                }
            }
            self.in_alias_id.appendAssumeCapacity(gid);
        }

        if (compacted_hw > 0) {
            const exec_ar = try rt.ctx.createArena(compacted_hw);
            rt.ctx.makeBufferResident(exec_ar.buf.raw);
            rt.ctx.commitResidency();
            const real_raw = exec_ar.buf.raw;
            const real_ptr = exec_ar.buf.ptr;
            for (self.graph.bindings.items) |*b| {
                if (b.kind == .buffer and b.mtl_buf == dummy_raw) {
                    b.mtl_buf = real_raw;
                }
            }
            for (self.out_specs.items) |*os| {
                if (os.mtl_buf == dummy_raw) {
                    os.mtl_buf = real_raw;
                    os.host_ptr = if (real_ptr) |p| p + os.byte_offset else null;
                }
            }
            self.exec_arena = exec_ar;
        } else {
            rt.ctx.commitResidency();
        }

        // Collect unique external (non-exec_arena) buffers written by `.buffer` bindings so
        // `replayIntoOpenStream` enforces exact RAW/WAW/WAR barriers with surrounding stream ops.
        const exec_raw_opt: ?*anyopaque = if (self.exec_arena) |ea| ea.buf.raw else null;
        for (self.graph.bindings.items) |b| {
            if (b.kind == .buffer and b.is_write) {
                if (b.mtl_buf) |mb| {
                    if (exec_raw_opt == null or mb != exec_raw_opt.?) {
                        var seen = false;
                        for (self.ext_write_bufs.items) |ex| {
                            if (ex == mb) {
                                seen = true;
                                break;
                            }
                        }
                        if (!seen) {
                            self.ext_write_bufs.append(self.allocator, mb) catch return ext.Error.OutOfMemory;
                        }
                    }
                }
            }
        }

        // Precompute `retained_is_write` aligned with `cs.retained` and deduplicated
        // `mutable_retained_bufs` (excluding strictly immutable `.managed_payload` weights)
        // so `ConcurrentBarrierTracker` skips O(N^2) weight scans and false 256-cap overflows.
        self.retained_is_write.clearRetainingCapacity();
        self.retained_is_write.ensureTotalCapacity(self.allocator, cs.retained.items.len) catch return ext.Error.OutOfMemory;
        self.mutable_retained_bufs.clearRetainingCapacity();
        self.has_managed_retained = cs.session.capture_saw_managed_read or cs.session.capture_saw_managed_write;
        self.ext_write_has_managed = cs.session.capture_saw_managed_write;
        for (cs.retained.items) |rb| {
            var is_w = false;
            const is_managed = (rb.rootBox().storage == .managed_payload);
            if (rb.tensor.mtl_buf) |mb| {
                for (self.ext_write_bufs.items) |eb| {
                    if (eb == mb) {
                        is_w = true;
                        break;
                    }
                }
                if (is_managed) {
                    self.has_managed_retained = true;
                    if (is_w) self.ext_write_has_managed = true;
                } else {
                    var seen = false;
                    for (self.mutable_retained_bufs.items) |mrb| {
                        if (mrb == mb) {
                            seen = true;
                            break;
                        }
                    }
                    if (!seen) {
                        self.mutable_retained_bufs.append(self.allocator, mb) catch return ext.Error.OutOfMemory;
                    }
                }
            }
            self.retained_is_write.appendAssumeCapacity(is_w);
        }

        self.in_cap_ext_buf.clearRetainingCapacity();
        self.in_cap_ext_buf.ensureTotalCapacity(self.allocator, self.in_count) catch return ext.Error.OutOfMemory;
        for (0..self.in_count) |pi| {
            var matched_ext: ?*anyopaque = null;
            if (pi < cs.in_bufs.items.len) {
                if (cs.in_bufs.items[pi]) |mb| {
                    for (self.ext_write_bufs.items) |eb| {
                        if (eb == mb) {
                            matched_ext = mb;
                            break;
                        }
                    }
                    if (matched_ext == null) {
                        for (cs.retained.items) |rb| {
                            if (rb.tensor.mtl_buf == mb) {
                                matched_ext = mb;
                                break;
                            }
                        }
                    }
                }
            }
            self.in_cap_ext_buf.appendAssumeCapacity(matched_ext);
        }

        // Pre-bake flat C-ABI replay tables for single-call cached-IMP Metal encoding.
        try self.graph.bakeReplayBatch();

        // Transfer retained external constant/pool boxes to live graph ownership.
        self.retained_boxes = cs.retained;
        cs.retained = .empty;
        self.finalized = true;
    }

    fn resolvePatchTensors(
        self: *const NativeGraph,
        dynamic_inputs: []const mlx_array,
        stack_buf: *[128]ext.Tensor,
        heap_buf: *?[]ext.Tensor,
        stack_boxes: *[128]*ArrayBox,
        heap_boxes: *?[]*ArrayBox,
    ) ext.Error!struct { pts: []ext.Tensor, in_boxes: []*ArrayBox } {
        if (!self.finalized) return ext.Error.UnsupportedOperation;
        if (dynamic_inputs.len != self.in_count) return ext.Error.InvalidShape;
        const total_pts = self.in_count + self.direct_out_count;
        const dst_slice: []ext.Tensor = if (total_pts <= stack_buf.len)
            stack_buf[0..total_pts]
        else blk: {
            const allocd = self.allocator.alloc(ext.Tensor, total_pts) catch return ext.Error.OutOfMemory;
            heap_buf.* = allocd;
            break :blk allocd;
        };
        const box_slice: []*ArrayBox = if (self.in_count <= stack_boxes.len)
            stack_boxes[0..self.in_count]
        else blk: {
            const allocd = self.allocator.alloc(*ArrayBox, self.in_count) catch return ext.Error.OutOfMemory;
            heap_boxes.* = allocd;
            break :blk allocd;
        };
        for (dynamic_inputs, 0..) |arr, i| {
            const b = boxFromArr(arr) orelse return ext.Error.InvalidShape;
            if (b.storage == .empty) return ext.Error.InvalidShape;
            if (i < self.in_specs.items.len) {
                const spec = self.in_specs.items[i];
                if (b.tensor.dtype != spec.dtype) return ext.Error.InvalidShape;
                if (b.tensor.ndim != spec.ndim) return ext.Error.InvalidShape;
                for (0..spec.ndim) |d| {
                    if (b.tensor.shape[d] != spec.shape[d]) return ext.Error.InvalidShape;
                    if (spec.shape[d] > 1 and b.tensor.strides[d] != spec.strides[d]) {
                        return ext.Error.InvalidShape;
                    }
                }
            }
            dst_slice[i] = b.tensor;
            box_slice[i] = b;
        }
        return .{ .pts = dst_slice, .in_boxes = box_slice };
    }

    fn hasUnmodeledReplayAlias(self: *const NativeGraph, pts: []const ext.Tensor) bool {
        const n_in = self.in_count;
        if (n_in == 0) return false;
        for (0..n_in) |i| {
            const bi = pts[i].mtl_buf orelse continue;
            const wi = self.input_is_write.items[i];
            for (i + 1..n_in) |j| {
                const bj = pts[j].mtl_buf orelse continue;
                if (bi == bj and (wi or self.input_is_write.items[j]) and
                    self.in_alias_id.items[i] != self.in_alias_id.items[j])
                {
                    return true;
                }
            }
            const cap_ext = if (i < self.in_cap_ext_buf.items.len) self.in_cap_ext_buf.items[i] else null;
            for (self.ext_write_bufs.items) |eb| {
                if (bi == eb and cap_ext != bi) {
                    return true;
                }
            }
            if (wi) {
                for (self.retained_boxes.items) |rb| {
                    const rb_buf = rb.tensor.mtl_buf orelse continue;
                    if (bi == rb_buf and cap_ext != bi) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    pub fn replayOnEncoder(
        self: *const NativeGraph,
        enc: *ext.Encoder,
        dynamic_inputs: []const mlx_array,
    ) ext.Error!void {
        if (self.direct_out_count > 0) return ext.Error.UnsupportedOperation;
        var stack_pts: [128]ext.Tensor = undefined;
        var heap_pts: ?[]ext.Tensor = null;
        defer if (heap_pts) |hp| self.allocator.free(hp);
        var stack_boxes: [128]*ArrayBox = undefined;
        var heap_boxes: ?[]*ArrayBox = null;
        defer if (heap_boxes) |hb| self.allocator.free(hb);
        const resolved = try self.resolvePatchTensors(dynamic_inputs, &stack_pts, &heap_pts, &stack_boxes, &heap_boxes);
        if (self.enable_concurrent and self.hasUnmodeledReplayAlias(resolved.pts)) {
            return ext.Error.UnsupportedOperation;
        }
        for (resolved.in_boxes) |ib| ib.rootBox().ensureGpuResident();
        const barrier_mode: ext.ReplayGraph.BarrierMode = if (!self.enable_concurrent and isUntrackedBuffersEnabled())
            .every_cmd
        else
            .scheduled;
        try self.graph.replayWithMode(enc, resolved.pts, barrier_mode);
    }

    /// Replays this `NativeGraph` directly into `ActiveStream`'s already-open concurrent
    /// `MTLComputeCommandEncoder` with ZERO command-buffer splits and direct output binding
    /// into freshly-allocated refcounted `SlabPool` boxes (zero `encodeTensorCopy` wave for
    /// direct-bound outputs). Tracks exact entry/exit RAW/WAW/WAR barriers via
    /// `ConcurrentBarrierTracker` (including `exec_arena` so back-to-back replays of the same
    /// graph in one CB are strictly serialized across scratch).
    pub fn replayIntoOpenStream(
        self: *NativeGraph,
        dynamic_inputs: []const mlx_array,
        out_arrays: []mlx_array,
    ) ext.Error!u64 {
        if (!self.finalized) return ext.Error.UnsupportedOperation;
        if (tls_session != null) return ext.Error.UnsupportedOperation;
        const n_outs = self.out_specs.items.len;
        if (out_arrays.len != n_outs) return ext.Error.InvalidShape;
        const rt = self.rt orelse return ext.Error.UnsupportedOperation;

        var stack_pts: [128]ext.Tensor = undefined;
        var heap_pts: ?[]ext.Tensor = null;
        defer if (heap_pts) |hp| self.allocator.free(hp);
        var stack_boxes: [128]*ArrayBox = undefined;
        var heap_boxes: ?[]*ArrayBox = null;
        defer if (heap_boxes) |hb| self.allocator.free(hb);
        const resolved = try self.resolvePatchTensors(dynamic_inputs, &stack_pts, &heap_pts, &stack_boxes, &heap_boxes);
        const pts = resolved.pts;
        const in_boxes = resolved.in_boxes;
        if (self.enable_concurrent and self.hasUnmodeledReplayAlias(pts)) {
            return ext.Error.UnsupportedOperation;
        }

        // Allocate fresh refcounted SlabPool boxes outside `rt.stream.mu` so callers NEVER receive
        // raw `exec_arena` pointers and `SlabPool` lock ordering stays strictly outside `stream.mu`.
        var stack_outs: [128]?*ArrayBox = @splat(null);
        var heap_outs: ?[]?*ArrayBox = null;
        defer if (heap_outs) |ho| self.allocator.free(ho);
        const fresh_outs: []?*ArrayBox = if (n_outs <= stack_outs.len)
            stack_outs[0..n_outs]
        else blk: {
            const allocd = self.allocator.alloc(?*ArrayBox, n_outs) catch return ext.Error.OutOfMemory;
            @memset(allocd, null);
            heap_outs = allocd;
            break :blk allocd;
        };
        defer {
            for (fresh_outs) |opt_b| {
                if (opt_b) |b| b.release();
            }
        }

        // Snapshot stream 0's open-CB hazard pointers ONCE for all fresh outputs of this replay
        // (avoids ~220 redundant 8 KB `@memcpy` + mutex lock/unlock cycles per batched round).
        var avoid_dirty: [BARRIER_TRACK_CAP]*anyopaque = undefined;
        var avoid_reads: [BARRIER_TRACK_CAP]*anyopaque = undefined;
        var n_dirty: usize = 0;
        var n_reads: usize = 0;
        const st0_snap = &rt.streams[0];
        if (st0_snap.has_open_cb.load(.acquire)) {
            _ = std.c.pthread_mutex_lock(&st0_snap.mu);
            defer _ = std.c.pthread_mutex_unlock(&st0_snap.mu);
            if (st0_snap.open_cb != null and st0_snap.barrier_tracker.enabled) {
                n_dirty = st0_snap.barrier_tracker.dirty_len;
                n_reads = st0_snap.barrier_tracker.reads_len;
                if (n_dirty > 0) @memcpy(avoid_dirty[0..n_dirty], st0_snap.barrier_tracker.dirty_writes[0..n_dirty]);
                if (n_reads > 0) @memcpy(avoid_reads[0..n_reads], st0_snap.barrier_tracker.recent_reads[0..n_reads]);
            }
        }
        var any_copy_out = false;
        for (self.out_specs.items, 0..) |*os, i| {
            if (self.out_patch_ids.items[i] == null) {
                const fb = try allocFreshPooledBoxWithAvoid(
                    rt,
                    os.shapeSlice(),
                    os.dtype,
                    0,
                    avoid_dirty[0..n_dirty],
                    avoid_reads[0..n_reads],
                );
                fresh_outs[i] = fb;
                if (self.out_direct_patch_ids.items[i]) |dpid| {
                    pts[dpid] = fb.tensor;
                } else if (os.elemCount() > 0) {
                    any_copy_out = true;
                }
            }
        }

        // Collect any cross-stream waits for dynamic inputs, retained boxes, and reused output slabs.
        var waits: EpochVec = ZERO_EPOCHS;
        if (rt.any_secondary_active.load(.acquire)) {
            for (in_boxes, 0..) |ib, i| {
                const rb = ib.rootBox();
                inline for (1..MAX_GPU_STREAMS) |k| {
                    const dep = if (self.input_is_write.items[i])
                        rb.use_epochs[k].load(.acquire)
                    else
                        rb.write_epochs[k].load(.acquire);
                    if (dep > waits[k]) waits[k] = dep;
                }
            }
            for (self.retained_boxes.items, 0..) |rb, i| {
                const is_w = i < self.retained_is_write.items.len and self.retained_is_write.items[i];
                inline for (1..MAX_GPU_STREAMS) |k| {
                    const dep = if (is_w) rb.use_epochs[k].load(.acquire) else rb.write_epochs[k].load(.acquire);
                    if (dep > waits[k]) waits[k] = dep;
                }
            }
            for (fresh_outs) |opt_fb| {
                if (opt_fb) |fb| {
                    inline for (1..MAX_GPU_STREAMS) |k| {
                        const dep = fb.use_epochs[k].load(.acquire);
                        if (dep > waits[k]) waits[k] = dep;
                    }
                }
            }
            inline for (1..MAX_GPU_STREAMS) |k| {
                if (waits[k] > 0) {
                    if (!rt.stream_ready[k].load(.acquire) or rt.streams[k].isEpochCompleted(waits[k])) {
                        waits[k] = 0;
                    } else {
                        try rt.streams[k].flushAsyncIfEpoch(waits[k]);
                        if (rt.streams[k].isEpochCompleted(waits[k])) waits[k] = 0;
                    }
                }
            }
        }

        var ep: u64 = 0;
        {
            _ = std.c.pthread_mutex_lock(&rt.streams[0].mu);
            defer _ = std.c.pthread_mutex_unlock(&rt.streams[0].mu);

            try rt.streams[0].ensureOpenWithWaitsLocked(rt, waits);
            ep = rt.streams[0].open_epoch;

            for (in_boxes, 0..) |ib, i| {
                if (self.input_is_write.items[i]) {
                    ib.markWrittenOn(0, ep);
                } else {
                    ib.markUsedOn(0, ep);
                }
            }
            for (self.retained_boxes.items, 0..) |rb, i| {
                if (i < self.retained_is_write.items.len and self.retained_is_write.items[i]) {
                    rb.markWrittenOn(0, ep);
                } else {
                    rb.markUsedOn(0, ep);
                }
            }
            for (fresh_outs) |opt_fb| {
                if (opt_fb) |fb| {
                    fb.markWrittenOn(0, ep);
                    if (fb.tensor.elemCount() >= HEAVY_OP_ELEM_THRESHOLD) {
                        rt.streams[0].cb_has_heavy_op = true;
                    }
                }
            }

            const enc = &rt.streams[0].open_enc.?;
            const exec_raw: ?*anyopaque = if (self.exec_arena) |ea| ea.buf.raw else null;
            const bt_enabled = rt.streams[0].barrier_tracker.enabled;

            rt.streams[0].barrier_tracker.prepareGraphReplay(
                enc,
                in_boxes,
                self.input_is_write.items,
                fresh_outs,
                exec_raw,
                self.ext_write_bufs.items,
                self.mutable_retained_bufs.items,
                self.has_managed_retained,
                self.ext_write_has_managed,
            );

            const barrier_mode: ext.ReplayGraph.BarrierMode = if (!bt_enabled)
                .none
            else if (!self.enable_concurrent)
                .every_cmd
            else
                .scheduled;

            const before = enc.dispatch_count;
            self.graph.replayWithMode(enc, pts, barrier_mode) catch |e| {
                if (bt_enabled) {
                    enc.memoryBarrierBuffers();
                    rt.streams[0].barrier_tracker.barrier_count += 1;
                    rt.streams[0].barrier_tracker.reset();
                }
                return e;
            };

            if (any_copy_out) {
                if (bt_enabled) enc.memoryBarrierBuffers();
                for (self.out_specs.items, 0..) |os, i| {
                    if (self.out_direct_patch_ids.items[i] == null) {
                        if (fresh_outs[i]) |fb| {
                            if (os.elemCount() > 0) {
                                encodeTensorCopy(&rt.ctx, enc, os, fb.tensor) catch |e| {
                                    if (bt_enabled) {
                                        enc.memoryBarrierBuffers();
                                        rt.streams[0].barrier_tracker.barrier_count += 1;
                                        rt.streams[0].barrier_tracker.reset();
                                    }
                                    return e;
                                };
                            }
                        }
                    }
                }
            }

            const graph_barriers: u32 = switch (barrier_mode) {
                .none => 0,
                .scheduled => self.internal_barriers,
                .every_cmd => @intCast(self.graph.cmds.items.len -| 1),
            };
            const copy_barriers: u32 = if (any_copy_out and bt_enabled) 1 else 0;
            rt.streams[0].barrier_tracker.finishGraphReplay(
                enc,
                graph_barriers + copy_barriers,
                in_boxes,
                self.input_is_write.items,
                fresh_outs,
                exec_raw,
                self.ext_write_bufs.items,
                self.mutable_retained_bufs.items,
                self.has_managed_retained,
                self.ext_write_has_managed,
            );
            _ = self.last_replay_epoch.fetchMax(ep, .acq_rel);

            const added = enc.dispatch_count -| before;
            rt.streams[0].pending_dispatches += @max(added, 1);
            rt.streams[0].cb_has_graph_replay = true;
            const limit = rt.streams[0].currentCbLimit();
            if (rt.streams[0].pending_dispatches >= limit) {
                try rt.streams[0].flushAsyncLocked();
            }
        }

        // Assign results outside `rt.stream.mu` so releasing any previous `out_arrays[i]` box
        // can never deadlock if it is a `.managed_payload` that calls `waitForEpoch`.
        for (self.out_specs.items, 0..) |os, i| {
            if (self.out_patch_ids.items[i]) |pid| {
                const in_box = in_boxes[pid];
                var t = os;
                t.mtl_buf = in_box.tensor.mtl_buf;
                t.byte_offset = in_box.tensor.byte_offset + os.patch_rel_offset;
                t.host_ptr = if (in_box.tensor.host_ptr) |hp| hp + os.patch_rel_offset else null;
                t.inline_ptr = in_box.tensor.inline_ptr;
                t.patch_id = null;
                t.patch_rel_offset = 0;
                const view = try makeViewBox(in_box, t);
                if (self.input_is_write.items[pid]) {
                    view.markWritten(ep);
                } else {
                    view.markUsed(ep);
                }
                assignResult(&out_arrays[i], view);
            } else {
                const fb = fresh_outs[i].?;
                fresh_outs[i] = null;
                assignResult(&out_arrays[i], fb);
            }
        }
        return ep;
    }

    /// Replays into the open stream and immediately commits the CB asynchronously (for explicit
    /// early-kick callers such as `HYBRID_KICK=1` Segment 0).
    pub fn replayIntoOpenStreamAndFlush(
        self: *NativeGraph,
        dynamic_inputs: []const mlx_array,
        out_arrays: []mlx_array,
    ) ext.Error!u64 {
        const ep = try self.replayIntoOpenStream(dynamic_inputs, out_arrays);
        if (self.rt) |rt| {
            try rt.streams[0].flushAsyncIfEpoch(ep);
        }
        return ep;
    }

    fn replaySubmit(
        self: *NativeGraph,
        dynamic_inputs: []const mlx_array,
        out_arrays: []mlx_array,
        comptime wait: bool,
    ) ext.Error!(if (wait) ext.GpuTiming else u64) {
        if (!self.finalized) return ext.Error.UnsupportedOperation;
        // Reject standalone CB submission while a NativeDirectSession owns an open CB
        // so graph work can never overtake unsubmitted session dispatches.
        if (tls_session != null) return ext.Error.UnsupportedOperation;
        const n_outs = self.out_specs.items.len;
        if (out_arrays.len != n_outs) return ext.Error.InvalidShape;
        const rt = self.rt orelse return ext.Error.UnsupportedOperation;
        try rt.syncSecondaryStreams();
        try rt.streams[0].flushAsync();

        var stack_pts: [128]ext.Tensor = undefined;
        var heap_pts: ?[]ext.Tensor = null;
        defer if (heap_pts) |hp| self.allocator.free(hp);
        var stack_boxes: [128]*ArrayBox = undefined;
        var heap_boxes: ?[]*ArrayBox = null;
        defer if (heap_boxes) |hb| self.allocator.free(hb);
        const resolved = try self.resolvePatchTensors(dynamic_inputs, &stack_pts, &heap_pts, &stack_boxes, &heap_boxes);
        const pts = resolved.pts;
        const in_boxes = resolved.in_boxes;
        if (self.enable_concurrent and self.hasUnmodeledReplayAlias(pts)) {
            return ext.Error.UnsupportedOperation;
        }

        // Allocate fresh refcounted SlabPool boxes for every non-pass-through output so callers
        // NEVER receive raw `exec_arena` pointers (eliminates cross-segment & cross-round aliasing).
        var stack_outs: [128]?*ArrayBox = @splat(null);
        var heap_outs: ?[]?*ArrayBox = null;
        defer if (heap_outs) |ho| self.allocator.free(ho);
        const fresh_outs: []?*ArrayBox = if (n_outs <= stack_outs.len)
            stack_outs[0..n_outs]
        else blk: {
            const allocd = self.allocator.alloc(?*ArrayBox, n_outs) catch return ext.Error.OutOfMemory;
            @memset(allocd, null);
            heap_outs = allocd;
            break :blk allocd;
        };
        defer {
            for (fresh_outs) |opt_b| {
                if (opt_b) |b| b.release();
            }
        }

        var any_copy_out = false;
        for (self.out_specs.items, 0..) |*os, i| {
            if (self.out_patch_ids.items[i] == null) {
                const fb = try allocFreshPooledBoxWithAvoid(
                    rt,
                    os.shapeSlice(),
                    os.dtype,
                    0,
                    &.{},
                    &.{},
                );
                fresh_outs[i] = fb;
                if (self.out_direct_patch_ids.items[i]) |dpid| {
                    pts[dpid] = fb.tensor;
                } else if (os.elemCount() > 0) {
                    any_copy_out = true;
                }
            }
        }

        const use_concurrent = self.enable_concurrent and isConcurrentEncoderEnabled();
        const untracked_active = (rt.streams[0].fence != null);
        const ep = rt.streams[0].nextEpoch();
        var cb = try rt.ctx.beginCommandBuffer(isUnretainedCbEnabled());
        errdefer cb.release();
        var enc = if (use_concurrent)
            try cb.beginComputeConcurrent()
        else
            try cb.beginCompute();
        rt.streams[0].waitPrevFence(&enc);
        const barrier_mode: ext.ReplayGraph.BarrierMode = if (use_concurrent)
            .scheduled
        else if (untracked_active)
            .every_cmd
        else
            .none;
        self.graph.replayWithMode(&enc, pts, barrier_mode) catch |e| {
            enc.end();
            return e;
        };
        if (any_copy_out) {
            // Single barrier after final graph wave so all output copies run concurrently in 1 wave.
            if (use_concurrent or untracked_active) enc.memoryBarrierBuffers();
            for (self.out_specs.items, 0..) |os, i| {
                if (self.out_direct_patch_ids.items[i] == null) {
                    if (fresh_outs[i]) |fb| {
                        if (os.elemCount() > 0) {
                            encodeTensorCopy(&rt.ctx, &enc, os, fb.tensor) catch |e| {
                                enc.end();
                                return e;
                            };
                        }
                    }
                }
            }
        }
        rt.streams[0].updateFenceOnEncoder(&enc);
        enc.end();

        // Ensure first-touch dynamic inputs are registered in MTLResidencySet BEFORE
        // submitExternal* calls commitResidency() and commits the command buffer.
        for (in_boxes) |ib| ib.rootBox().ensureGpuResident();

        const submit_res = if (wait)
            try rt.streams[0].submitExternalAndWait(&cb, ep)
        else blk: {
            try rt.streams[0].submitExternalAsync(&cb, ep);
            break :blk ep;
        };

        for (in_boxes, 0..) |ib, i| {
            if (self.input_is_write.items[i]) {
                ib.markWritten(ep);
            } else {
                ib.markUsed(ep);
            }
        }
        for (self.retained_boxes.items, 0..) |rb, i| {
            if (i < self.retained_is_write.items.len and self.retained_is_write.items[i]) {
                rb.markWritten(ep);
            } else {
                rb.markUsed(ep);
            }
        }
        for (fresh_outs) |opt_fb| {
            if (opt_fb) |fb| fb.markWritten(ep);
        }
        _ = self.last_replay_epoch.fetchMax(ep, .acq_rel);

        for (self.out_specs.items, 0..) |os, i| {
            if (self.out_patch_ids.items[i]) |pid| {
                const in_box = in_boxes[pid];
                var t = os;
                t.mtl_buf = in_box.tensor.mtl_buf;
                t.byte_offset = in_box.tensor.byte_offset + os.patch_rel_offset;
                t.host_ptr = if (in_box.tensor.host_ptr) |hp| hp + os.patch_rel_offset else null;
                t.inline_ptr = in_box.tensor.inline_ptr;
                t.patch_id = null;
                t.patch_rel_offset = 0;
                const view = try makeViewBox(in_box, t);
                if (self.input_is_write.items[pid]) {
                    view.markWritten(ep);
                } else {
                    view.markUsed(ep);
                }
                assignResult(&out_arrays[i], view);
            } else {
                const fb = fresh_outs[i].?;
                fresh_outs[i] = null;
                assignResult(&out_arrays[i], fb);
            }
        }
        return submit_res;
    }

    pub fn replayAsync(
        self: *NativeGraph,
        dynamic_inputs: []const mlx_array,
        out_arrays: []mlx_array,
    ) ext.Error!u64 {
        return self.replayIntoOpenStream(dynamic_inputs, out_arrays);
    }

    pub fn replayAndWait(
        self: *NativeGraph,
        dynamic_inputs: []const mlx_array,
        out_arrays: []mlx_array,
    ) ext.Error!ext.GpuTiming {
        return self.replaySubmit(dynamic_inputs, out_arrays, true);
    }
};

inline fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

fn getElemPso(dev: ext.Device, cache: *ext.PipelineCache, fn_name_z: [:0]const u8) ext.Error!ext.Pipeline {
    const bundle: ext.KernelBundle = .{
        .fn_name_z = fn_name_z,
        .msl_source = ELEM_OPS_MSL,
        .math_mode = .precise,
    };
    return cache.getOrCompileBundle(dev, bundle);
}

// ── Device, DeviceInfo, Stream, Memory & Cache API ───────────────────────────

pub fn mlx_metal_is_available(res: *bool) callconv(.c) c_int {
    if (comptime !builtin.os.tag.isDarwin()) {
        res.* = false;
        return 0;
    }
    const ctx = getContext() catch {
        res.* = false;
        return 0;
    };
    res.* = (ctx.dev.info.backend == .metal);
    return 0;
}

pub fn mlx_device_new() callconv(.c) mlx_device {
    return mlx_device_new_type(g_default_dev_type, 0);
}

pub fn mlx_device_new_type(dtype: mlx_device_type, index: c_int) callconv(.c) mlx_device {
    _ = index;
    return .{ .ctx = if (dtype == .gpu) @ptrCast(&g_gpu_device_token) else @ptrCast(&g_cpu_device_token) };
}

pub fn mlx_device_free(_: mlx_device) callconv(.c) c_int {
    return 0;
}

pub fn mlx_device_is_available(avail: *bool, dev: mlx_device) callconv(.c) c_int {
    if (dev.ctx == @as(?*anyopaque, @ptrCast(&g_cpu_device_token))) {
        avail.* = true;
        return 0;
    }
    return mlx_metal_is_available(avail);
}

pub fn mlx_device_get_type(dtype: *mlx_device_type, dev: mlx_device) callconv(.c) c_int {
    if (dev.ctx == @as(?*anyopaque, @ptrCast(&g_cpu_device_token))) {
        dtype.* = .cpu;
    } else {
        dtype.* = .gpu;
    }
    return 0;
}

pub fn mlx_get_default_device(dev: *mlx_device) callconv(.c) c_int {
    dev.* = mlx_device_new_type(g_default_dev_type, 0);
    return 0;
}

pub fn mlx_set_default_device(dev: mlx_device) callconv(.c) c_int {
    var dt: mlx_device_type = .gpu;
    _ = mlx_device_get_type(&dt, dev);
    g_default_dev_type = dt;
    return 0;
}

const DeviceInfoBox = struct {
    arch_buf: [128]u8 = @splat(0),
    name_buf: [128]u8 = @splat(0),
    max_buffer_length: usize = 0,
    max_recommended_working_set_size: usize = 0,
    max_threadgroup_memory_length: usize = 0,
};

pub fn mlx_device_info_new() callconv(.c) mlx_device_info {
    const info = std.heap.c_allocator.create(DeviceInfoBox) catch return .{ .ctx = null };
    info.* = .{};
    return .{ .ctx = @ptrCast(info) };
}

pub fn mlx_device_info_free(info: mlx_device_info) callconv(.c) c_int {
    const b: *DeviceInfoBox = @ptrCast(@alignCast(info.ctx orelse return 0));
    std.heap.c_allocator.destroy(b);
    return 0;
}

pub fn mlx_device_info_get(info: *mlx_device_info, dev: mlx_device) callconv(.c) c_int {
    _ = dev;
    if (info.ctx == null) info.* = mlx_device_info_new();
    const b: *DeviceInfoBox = @ptrCast(@alignCast(info.ctx orelse return -1));
    const ctx = getContext() catch return -1;
    var tmp_arch: [128]u8 = @splat(0);
    const arch = ctx.deviceArchName(&tmp_arch);
    const alen = @min(arch.len, b.arch_buf.len - 1);
    @memcpy(b.arch_buf[0..alen], arch[0..alen]);
    b.arch_buf[alen] = 0;

    const nm = ctx.dev.info.name();
    const nlen = @min(nm.len, b.name_buf.len - 1);
    @memcpy(b.name_buf[0..nlen], nm[0..nlen]);
    b.name_buf[nlen] = 0;

    b.max_buffer_length = std.math.cast(usize, ctx.dev.info.max_buffer_bytes) orelse std.math.maxInt(usize);
    b.max_recommended_working_set_size = std.math.cast(usize, ctx.dev.info.recommended_working_set_bytes) orelse std.math.maxInt(usize);
    b.max_threadgroup_memory_length = ctx.dev.info.shared_mem_per_block_bytes;
    return 0;
}

pub fn mlx_device_info_get_string(res: *[*:0]const u8, info: mlx_device_info, key: [*:0]const u8) callconv(.c) c_int {
    const b: *DeviceInfoBox = @ptrCast(@alignCast(info.ctx orelse return -1));
    const k = std.mem.span(key);
    if (std.mem.eql(u8, k, "architecture")) {
        res.* = @ptrCast(&b.arch_buf);
        return 0;
    }
    if (std.mem.eql(u8, k, "device_name")) {
        res.* = @ptrCast(&b.name_buf);
        return 0;
    }
    return -1;
}

pub fn mlx_device_info_get_size(res: *usize, info: mlx_device_info, key: [*:0]const u8) callconv(.c) c_int {
    const b: *DeviceInfoBox = @ptrCast(@alignCast(info.ctx orelse return -1));
    const k = std.mem.span(key);
    if (std.mem.eql(u8, k, "max_buffer_length")) {
        res.* = b.max_buffer_length;
        return 0;
    }
    if (std.mem.eql(u8, k, "max_recommended_working_set_size") or std.mem.eql(u8, k, "memory_size") or std.mem.eql(u8, k, "total_memory")) {
        res.* = b.max_recommended_working_set_size;
        return 0;
    }
    if (std.mem.eql(u8, k, "max_threadgroup_memory_length")) {
        res.* = b.max_threadgroup_memory_length;
        return 0;
    }
    return -1;
}

pub fn mlx_default_gpu_stream_new() callconv(.c) mlx_stream {
    return .{ .ctx = @ptrCast(&g_gpu_stream_token) };
}

pub fn mlx_default_cpu_stream_new() callconv(.c) mlx_stream {
    return .{ .ctx = @ptrCast(&g_cpu_stream_token) };
}

pub fn mlx_stream_new() callconv(.c) mlx_stream {
    return mlx_default_gpu_stream_new();
}

pub fn mlx_stream_new_device(dev: mlx_device) callconv(.c) mlx_stream {
    if (dev.ctx == @as(?*anyopaque, @ptrCast(&g_cpu_device_token))) {
        return mlx_default_cpu_stream_new();
    }
    if (!isMultiStreamEnabled()) {
        return mlx_default_gpu_stream_new();
    }
    const rr = g_secondary_stream_rr.fetchAdd(1, .monotonic) % (MAX_GPU_STREAMS - 1);
    return .{ .ctx = @ptrCast(&g_secondary_stream_tokens[rr]) };
}

pub fn mlx_stream_set(dst: *mlx_stream, src: mlx_stream) callconv(.c) c_int {
    dst.* = src;
    return 0;
}

pub fn mlx_stream_equal(lhs: mlx_stream, rhs: mlx_stream) callconv(.c) bool {
    return lhs.ctx == rhs.ctx;
}

pub fn mlx_stream_get_device(dev: *mlx_device, stream: mlx_stream) callconv(.c) c_int {
    if (stream.ctx == @as(?*anyopaque, @ptrCast(&g_cpu_stream_token))) {
        dev.* = mlx_device_new_type(.cpu, 0);
    } else {
        dev.* = mlx_device_new_type(.gpu, 0);
    }
    return 0;
}

pub fn mlx_stream_free(_: mlx_stream) callconv(.c) c_int {
    return 0;
}

pub fn noGpuBackend() bool {
    var avail: bool = false;
    _ = mlx_metal_is_available(&avail);
    return !avail;
}

pub fn streamOnGpuDevice(s: mlx_stream) bool {
    return s.ctx != @as(?*anyopaque, @ptrCast(&g_cpu_stream_token));
}

pub fn streamIsGpu(s: mlx_stream) bool {
    return streamOnGpuDevice(s) and !noGpuBackend();
}

pub fn gpuStream() mlx_stream {
    return if (noGpuBackend()) mlx_default_cpu_stream_new() else mlx_default_gpu_stream_new();
}

pub fn virtualGpu() bool {
    if (noGpuBackend()) return false;
    const ctx = getContext() catch return false;
    var buf: [128]u8 = @splat(0);
    const arch = ctx.deviceArchName(&buf);
    if (arch.len == 0) return false;
    return !std.mem.startsWith(u8, arch, "applegpu");
}

pub fn maxBufferLength() usize {
    const ctx = getContext() catch return 0;
    return std.math.cast(usize, ctx.dev.info.max_buffer_bytes) orelse std.math.maxInt(usize);
}

pub fn maxRecommendedWorkingSet() usize {
    const ctx = getContext() catch return 0;
    return std.math.cast(usize, ctx.dev.info.recommended_working_set_bytes) orelse std.math.maxInt(usize);
}

/// Epoch-aware async flush: commits each stream's open command buffer with ZERO host wait
/// ONLY if at least one array in `vec` was written in that stream's currently open CB.
pub fn mlx_eval(vec: mlx_vector_array) callconv(.c) c_int {
    if (tls_session != null) return 0;
    const rt = g_rt orelse return 0;
    const vb: *VecArrayBox = @ptrCast(@alignCast(vec.ctx orelse return 0));
    var max_we: EpochVec = ZERO_EPOCHS;
    var any: bool = false;
    for (vb.items.items) |a| {
        const box = boxFromArr(a) orelse continue;
        if (box.storage == .empty) continue;
        const rb = box.rootBox();
        inline for (0..MAX_GPU_STREAMS) |k| {
            const we = rb.write_epochs[k].load(.acquire);
            if (we > max_we[k]) {
                max_we[k] = we;
                any = true;
            }
        }
    }
    if (!any) return 0;
    rt.flushEpochs(max_we) catch |e| {
        recordError(@errorName(e));
        return -1;
    };
    return 0;
}

/// Epoch-aware async flush: commits ONLY the stream(s) whose open command buffer wrote an array
/// in `vec` (e.g. flushing Stream 1 after `kickAttentionSplit2` without disturbing Stream 0's
/// concurrent `attn`/`gdn` encoding, and preserving `draft_overlap.dispatch` CB boundaries).
pub fn mlx_async_eval(vec: mlx_vector_array) callconv(.c) c_int {
    if (tls_session != null) return 0;
    const rt = g_rt orelse return 0;
    const vb: *VecArrayBox = @ptrCast(@alignCast(vec.ctx orelse return 0));
    var max_we: EpochVec = ZERO_EPOCHS;
    var any: bool = false;
    for (vb.items.items) |a| {
        const box = boxFromArr(a) orelse continue;
        if (box.storage == .empty) continue;
        const rb = box.rootBox();
        inline for (0..MAX_GPU_STREAMS) |k| {
            const we = rb.write_epochs[k].load(.acquire);
            if (we > max_we[k]) {
                max_we[k] = we;
                any = true;
            }
        }
    }
    if (!any) return 0;
    rt.flushEpochs(max_we) catch |e| {
        recordError(@errorName(e));
        return -1;
    };
    return 0;
}

pub fn mlx_array_eval(arr: mlx_array) callconv(.c) c_int {
    if (tls_session != null) return 0;
    const rt = g_rt orelse return 0;
    const box = boxFromArr(arr) orelse return 0;
    if (box.storage == .empty) return 0;
    const wes = box.rootBox().snapshotWriteEpochs();
    var any = false;
    inline for (0..MAX_GPU_STREAMS) |k| {
        if (wes[k] > 0) any = true;
    }
    if (!any) return 0;
    rt.flushEpochs(wes) catch |e| {
        recordError(@errorName(e));
        return -1;
    };
    return 0;
}

/// GPU synchronization: flushes open CB and waits for committed CBs on the target stream
/// (or all active GPU streams when `s.ctx == null`).
pub fn mlx_synchronize(s: mlx_stream) callconv(.c) c_int {
    if (tls_session != null) return 0;
    if (g_rt) |rt| {
        if (s.ctx == null) {
            rt.syncAllStreams() catch |e| {
                recordError(@errorName(e));
                return -1;
            };
        } else {
            const sid = streamIdFromMlxStream(s);
            if (sid == 0 or rt.stream_ready[sid].load(.acquire)) {
                rt.streams[sid].sync() catch |e| {
                    recordError(@errorName(e));
                    return -1;
                };
            }
        }
    }
    return 0;
}

pub fn mlx_clear_cache() callconv(.c) c_int {
    if (g_rt) |rt| {
        rt.pool.clearCache();
    }
    return 0;
}

pub fn mlx_set_cache_limit(res: *usize, limit: usize) callconv(.c) c_int {
    if (g_rt) |rt| {
        res.* = rt.pool.setCacheLimit(limit);
    } else {
        res.* = root.pool.DEFAULT_MAX_POOL_BYTES;
    }
    return 0;
}

pub fn mlx_set_memory_limit(res: *usize, limit: usize) callconv(.c) c_int {
    res.* = limit;
    return 0;
}

pub fn mlx_set_wired_limit(res: *usize, limit: usize) callconv(.c) c_int {
    res.* = limit;
    return 0;
}

pub fn mlx_get_active_memory(res: *usize) callconv(.c) c_int {
    res.* = g_active_bytes.load(.monotonic);
    return 0;
}

pub fn mlx_get_cache_memory(res: *usize) callconv(.c) c_int {
    res.* = if (g_rt) |rt| rt.pool.pooledBytes() else 0;
    return 0;
}

pub fn mlx_get_peak_memory(res: *usize) callconv(.c) c_int {
    res.* = g_peak_bytes.load(.monotonic);
    return 0;
}

pub fn mlx_reset_peak_memory() callconv(.c) c_int {
    // Like MLX, start a new high-water interval at zero even with live arrays.
    g_peak_bytes.store(0, .monotonic);
    return 0;
}

/// Pre-allocate, page-fault, and register residency for the default balanced slab ladder
/// (`64 KiB .. 64 MiB`) in the active `quicksilver.mlx` runtime's `SlabPool`.
/// Initializes the runtime lazily if needed; returns total bytes warmed (or `0` on error).
pub fn prewarmPool(budget_bytes: usize) usize {
    if (budget_bytes == 0) return 0;
    const rt = getRuntime() catch return 0;
    return rt.pool.warmBufferPool(budget_bytes);
}

/// Pre-allocate, page-fault, and register residency for custom `WarmSpec` slab classes in
/// the active `quicksilver.mlx` runtime's `SlabPool`.
/// Initializes the runtime lazily if needed; returns total bytes warmed (or `0` on error).
pub fn prewarmPoolSpecs(specs: []const root.pool.WarmSpec, budget_bytes: usize) usize {
    if (budget_bytes == 0 or specs.len == 0) return 0;
    const rt = getRuntime() catch return 0;
    return rt.pool.warmSpecs(specs, budget_bytes);
}

/// Top up each custom `WarmSpec` class in the active runtime's `SlabPool` ONLY by the deficit
/// above already-pooled slabs in that class, returning `{ bytes, slabs }` actually added.
pub fn topUpPoolSpecs(specs: []const root.pool.WarmSpec, budget_bytes: usize) root.pool.SlabPool.WarmStats {
    if (budget_bytes == 0 or specs.len == 0) return .{};
    const rt = getRuntime() catch return .{};
    return rt.pool.topUpSpecs(specs, budget_bytes);
}

/// C-ABI entrypoint to prewarm `quicksilver.mlx`'s `SlabPool` up to `budget_bytes`.
/// Initializes the runtime lazily if needed; returns total bytes warmed (or `0` on error).
pub export fn qs_mlx_prewarm_pool(budget_bytes: usize) callconv(.c) usize {
    return prewarmPool(budget_bytes);
}

/// Eagerly register an array's underlying `.managed_payload` or `.owned_buf` GPU buffer into
/// Metal's `MTLResidencySet` (respecting `WEIGHT_RESIDENCY_MAX_BYTES`), without waiting for
/// first GPU dispatch. Follow with `commitResidency()` once after registering model weights.
pub fn makeArrayResident(arr: mlx_array) void {
    const box = boxFromArr(arr) orelse return;
    if (box.storage == .empty) return;
    box.rootBox().ensureGpuResident();
}

/// Commit any pending `MTLResidencySet` additions/evictions on the active primary GPU queue
/// and request residency immediately (2-ns no-op when clean). Calling this once at the end of
/// model load ensures the periodic residency refresh timer keeps all loaded weights, aligned
/// weight slabs, and prewarmed pool slabs wired across idle/cool gaps before Request #1.
pub fn commitResidency() void {
    if (g_rt) |rt| {
        rt.ctx.commitResidency();
    }
}

/// C-ABI entrypoint to commit pending Metal residency updates on the active runtime queue.
pub export fn qs_mlx_commit_residency() callconv(.c) void {
    commitResidency();
}

/// Adjust the primary GPU stream's eager CB dispatch threshold (`max_dispatches_per_cb`) at
/// runtime (e.g. lifting from `48` to `512` during `B >= 2` eager warmup/drain rounds so
/// 600-dispatch batched rounds are not fragmented into ~15 tiny command buffers).
/// Passing `0` restores the startup/env default (`resolveCbDispatchThreshold()`).
/// Returns the previous threshold.
pub fn setStreamCbDispatches(max_dispatches: u32) u32 {
    const clamped: u32 = if (max_dispatches == 0) 0 else std.math.clamp(max_dispatches, 1, 8192);
    const prev_ovr = g_cb_dispatch_override.swap(clamped, .acq_rel);
    const next_eff: u32 = if (clamped == 0) resolveCbDispatchThreshold() else clamped;
    const rt = g_rt orelse return if (prev_ovr != 0) prev_ovr else resolveCbDispatchThreshold();
    const st = &rt.streams[0];
    _ = std.c.pthread_mutex_lock(&st.mu);
    defer _ = std.c.pthread_mutex_unlock(&st.mu);
    const prev = st.max_dispatches_per_cb;
    st.max_dispatches_per_cb = next_eff;
    return prev;
}

/// C-ABI entrypoint to tune primary GPU stream eager CB dispatch coalescing.
pub export fn qs_mlx_set_stream_cb_dispatches(max_dispatches: u32) callconv(.c) u32 {
    return setStreamCbDispatches(max_dispatches);
}

// ── String & Version API ─────────────────────────────────────────────────────

const StringBox = struct {
    data: [:0]u8,
};

pub fn mlx_string_new() callconv(.c) mlx_string {
    return mlx_string_new_data("");
}

pub fn mlx_string_new_data(data: [*:0]const u8) callconv(.c) mlx_string {
    const sb = std.heap.c_allocator.create(StringBox) catch return .{ .ctx = null };
    const dup = std.heap.c_allocator.dupeSentinel(u8, std.mem.span(data), 0) catch {
        std.heap.c_allocator.destroy(sb);
        return .{ .ctx = null };
    };
    sb.* = .{ .data = dup };
    return .{ .ctx = @ptrCast(sb) };
}

pub fn mlx_string_data(str: mlx_string) callconv(.c) [*:0]const u8 {
    const sb: *StringBox = @ptrCast(@alignCast(str.ctx orelse return ""));
    return sb.data.ptr;
}

pub fn mlx_string_free(str: mlx_string) callconv(.c) c_int {
    const sb: *StringBox = @ptrCast(@alignCast(str.ctx orelse return 0));
    std.heap.c_allocator.free(sb.data);
    std.heap.c_allocator.destroy(sb);
    return 0;
}

fn setString(dst: *mlx_string, value: [*:0]const u8) c_int {
    const copy = mlx_string_new_data(value);
    if (copy.ctx == null) return -1;
    _ = mlx_string_free(dst.*);
    dst.* = copy;
    return 0;
}

pub fn mlx_string_set(dst: *mlx_string, src: mlx_string) callconv(.c) c_int {
    return setString(dst, mlx_string_data(src));
}

pub fn mlx_version(str: *mlx_string) callconv(.c) c_int {
    return setString(str, "quicksilver-0.1.0");
}

// ── Array Lifecycle & Inspection API ─────────────────────────────────────────

pub fn mlx_array_new() callconv(.c) mlx_array {
    const box = std.heap.c_allocator.create(ArrayBox) catch return .{ .ctx = null };
    box.* = .{};
    return arrFromBox(box);
}

pub fn mlx_array_free(arr: mlx_array) callconv(.c) c_int {
    if (boxFromArr(arr)) |box| box.release();
    return 0;
}

pub fn mlx_array_set(dst: *mlx_array, src: mlx_array) callconv(.c) c_int {
    if (boxFromArr(src)) |sb| sb.retain();
    if (boxFromArr(dst.*)) |db| db.release();
    dst.* = src;
    return 0;
}

pub fn mlx_array_new_data(
    data: ?*const anyopaque,
    shape: ?[*]const c_int,
    dim: c_int,
    dtype: mlx_dtype,
) callconv(.c) mlx_array {
    if (dim < 0 or dim > ext.types.MAX_DIMS) return .{ .ctx = null };
    const dt = toQsDType(dtype) catch return .{ .ctx = null };
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    const nd: usize = @intCast(dim);
    if (nd > 0) {
        const sp = shape orelse return .{ .ctx = null };
        for (0..nd) |i| dims[i] = @intCast(sp[i]);
    }

    const tmp_t = ext.Tensor.initContiguous(null, 0, null, dims[0..nd], dt) catch return .{ .ctx = null };
    const nb = tmp_t.nbytes();
    const src_ptr: ?[*]const u8 = if (nb > 0) blk: {
        const dp = data orelse return .{ .ctx = null };
        break :blk @ptrCast(dp);
    } else null;

    // During record-only NativeGraph capture, store host constants in the graph's persistent `const_arena`
    // so deferred `mlx_array_free` during capture never recycles memory referenced by the replay graph.
    if (tls_session) |sess| {
        if (sess.record_only) {
            if (sess.const_arena) |ca| {
                if (ca.allocTensor(dims[0..nd], dt)) |ct| {
                    if (nb > 0) {
                        if (ct.host_ptr) |hp| {
                            @memcpy(hp[0..nb], src_ptr.?[0..nb]);
                        }
                    }
                    const box = std.heap.c_allocator.create(ArrayBox) catch return .{ .ctx = null };
                    box.* = .{ .tensor = ct, .storage = .arena_ref };
                    box.syncStridesU();
                    return arrFromBox(box);
                } else |_| {
                    sess.non_recordable = true;
                }
            } else {
                sess.non_recordable = true;
            }
        }
    }

    // Fast path for host-created metadata arrays (tier 0 <= 256 B, tier 1 <= 4 KiB for B=64/128 QSA/DFlash2):
    // sub-allocate from pre-registered shared Metal `ConstRing`s (ZERO newBuffer/residency ioctls!).
    const allow_tiny_ring = if (tls_session) |sess| (!sess.record_only and sess.arena == null and sess.epoch > 0) else true;
    if (allow_tiny_ring and nb <= MED_CONST_MAX_BYTES) {
        if (getRuntime()) |rt| {
            const use_med = (nb > TINY_CONST_MAX_BYTES);
            const tier: u8 = if (use_med) 1 else 0;
            const slot_opt = if (use_med)
                (rt.med_ring.allocSlot(rt.completedEpochs(false)) orelse rt.med_ring.allocSlot(rt.completedEpochs(true)))
            else
                (rt.tiny_ring.allocSlot(rt.completedEpochs(false)) orelse rt.tiny_ring.allocSlot(rt.completedEpochs(true)));
            if (slot_opt) |slot| {
                if (ext.Tensor.initContiguous(slot.mtl_buf, slot.byte_offset, slot.host_ptr, dims[0..nd], dt)) |tt| {
                    if (nb > 0) {
                        @memcpy(slot.host_ptr[0..nb], src_ptr.?[0..nb]);
                    }
                    const box = std.heap.c_allocator.create(ArrayBox) catch {
                        if (use_med) rt.med_ring.releaseSlot(slot.slot_idx, ZERO_EPOCHS) else rt.tiny_ring.releaseSlot(slot.slot_idx, ZERO_EPOCHS);
                        return .{ .ctx = null };
                    };
                    box.* = .{
                        .tensor = tt,
                        .storage = .{ .tiny_const = .{ .slot_idx = slot.slot_idx, .tier = tier, .rt = rt } },
                    };
                    box.syncStridesU();
                    return arrFromBox(box);
                } else |_| {
                    if (use_med) rt.med_ring.releaseSlot(slot.slot_idx, ZERO_EPOCHS) else rt.tiny_ring.releaseSlot(slot.slot_idx, ZERO_EPOCHS);
                }
            }
        } else |_| {}
    }

    const box = allocHostBox(dims[0..nd], dt) catch return .{ .ctx = null };
    if (nb > 0) {
        const src_bytes = src_ptr.?;
        if (box.tensor.host_ptr) |hp| {
            @memcpy(hp[0..nb], src_bytes[0..nb]);
        } else {
            const ctx = getContext() catch {
                box.release();
                return .{ .ctx = null };
            };
            ctx.dev.vt.copyH2D(ctx.queue.raw, box.tensor.mtl_buf.?, box.tensor.byte_offset, src_bytes[0..nb]) catch {
                box.release();
                return .{ .ctx = null };
            };
        }
    }
    return arrFromBox(box);
}

pub fn mlx_array_new_float(val: f32) callconv(.c) mlx_array {
    const v = val;
    const shape = [_]c_int{};
    return mlx_array_new_data(@ptrCast(&v), &shape, 0, .float32);
}

pub fn mlx_array_new_int(val: c_int) callconv(.c) mlx_array {
    const v: i32 = @intCast(val);
    const shape = [_]c_int{};
    return mlx_array_new_data(@ptrCast(&v), &shape, 0, .int32);
}

pub fn mlx_array_new_bool(val: bool) callconv(.c) mlx_array {
    const v: u8 = if (val) 1 else 0;
    const shape = [_]c_int{};
    return mlx_array_new_data(@ptrCast(&v), &shape, 0, .bool_);
}

pub fn mlx_array_new_data_managed_payload(
    data: ?*anyopaque,
    shape: ?[*]const c_int,
    dim: c_int,
    dtype: mlx_dtype,
    payload: ?*anyopaque,
    dtor: ?*const fn (?*anyopaque) callconv(.c) void,
) callconv(.c) mlx_array {
    if (dim < 0 or dim > ext.types.MAX_DIMS) return .{ .ctx = null };
    const dp = data orelse return .{ .ctx = null };
    const dt = toQsDType(dtype) catch return .{ .ctx = null };
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    const nd: usize = @intCast(dim);
    if (nd > 0) {
        const sp = shape orelse return .{ .ctx = null };
        for (0..nd) |i| dims[i] = @intCast(sp[i]);
    }

    const rt = getRuntime() catch return .{ .ctx = null };
    const ctx = &rt.ctx;
    var t = ext.Tensor.initContiguous(null, 0, @ptrCast(dp), dims[0..nd], dt) catch return .{ .ctx = null };
    const bounds = ext.WrapCache.computePageBounds(@intFromPtr(dp), t.nbytes());
    const raw = ctx.dev.vt.bufferWrapHostNoCopy(ctx.dev.raw, @ptrFromInt(bounds.base), bounds.len) catch return .{ .ctx = null };
    t.mtl_buf = raw;
    t.byte_offset = bounds.off;

    const box = std.heap.c_allocator.create(ArrayBox) catch {
        ctx.dev.vt.bufferRelease(raw);
        return .{ .ctx = null };
    };
    box.* = .{
        .tensor = t,
        .storage = .{ .managed_payload = .{ .payload = payload, .dtor = dtor, .wrapped_raw = raw, .vt = ctx.dev.vt, .rt = rt } },
    };
    box.syncStridesU();
    return arrFromBox(box);
}

pub fn mlx_array_dtype(arr: mlx_array) callconv(.c) mlx_dtype {
    const box = boxFromArr(arr) orelse return .float32;
    return fromQsDType(box.tensor.dtype);
}

pub fn mlx_array_ndim(arr: mlx_array) callconv(.c) usize {
    const box = boxFromArr(arr) orelse return 0;
    return box.tensor.ndim;
}

pub fn mlx_array_size(arr: mlx_array) callconv(.c) usize {
    const box = boxFromArr(arr) orelse return 0;
    if (box.storage == .empty) return 0;
    return box.tensor.elemCount();
}

pub fn mlx_array_itemsize(arr: mlx_array) callconv(.c) usize {
    const box = boxFromArr(arr) orelse return 0;
    return box.tensor.dtype.byteSize();
}

pub fn mlx_array_nbytes(arr: mlx_array) callconv(.c) usize {
    const box = boxFromArr(arr) orelse return 0;
    if (box.storage == .empty) return 0;
    return box.tensor.nbytes();
}

pub fn mlx_array_shape(arr: mlx_array) callconv(.c) [*]const c_int {
    const box = boxFromArr(arr) orelse return @ptrCast(&[_]c_int{0});
    return @ptrCast(&box.tensor.shape);
}

pub fn mlx_array_strides(arr: mlx_array) callconv(.c) [*]const usize {
    const box = boxFromArr(arr) orelse return @ptrCast(&[_]usize{0});
    return &box.strides_u;
}

pub fn getShape(arr: mlx_array) []const c_int {
    const nd = mlx_array_ndim(arr);
    if (nd == 0) return &.{};
    return mlx_array_shape(arr)[0..nd];
}

pub fn _mlx_array_is_available(res: *bool, arr: mlx_array) callconv(.c) c_int {
    const box = boxFromArr(arr) orelse {
        res.* = false;
        return 0;
    };
    if (box.storage == .empty) {
        res.* = false;
        return 0;
    }
    const wes = box.rootBox().snapshotWriteEpochs();
    var any = false;
    inline for (0..MAX_GPU_STREAMS) |k| {
        if (wes[k] > 0) any = true;
    }
    if (!any) {
        res.* = true;
        return 0;
    }
    if (g_rt) |rt| {
        var avail = true;
        inline for (0..MAX_GPU_STREAMS) |k| {
            if (wes[k] > 0) {
                if (k == 0 or rt.stream_ready[k].load(.acquire)) {
                    if (!rt.streams[k].isEpochCompleted(wes[k])) avail = false;
                }
            }
        }
        res.* = avail;
    } else {
        res.* = false;
    }
    return 0;
}

pub fn arrayIsAvailable(arr: mlx_array) bool {
    var avail = false;
    return _mlx_array_is_available(&avail, arr) == 0 and avail;
}

pub fn arrayStridesIfAvailable(arr: mlx_array) ?[*]const usize {
    if (!arrayIsAvailable(arr)) return null;
    return mlx_array_strides(arr);
}

pub fn mlx_array_data_raw(arr: mlx_array) callconv(.c) ?[*]u8 {
    const box = boxFromArr(arr) orelse return null;
    if (box.storage == .empty) return null;
    ensureHostReadable(box);
    return box.tensor.host_ptr;
}

pub fn mlx_array_data_bool(arr: mlx_array) callconv(.c) ?[*]const bool {
    const p = mlx_array_data_raw(arr) orelse return null;
    return @ptrCast(p);
}

pub fn mlx_array_data_float32(arr: mlx_array) callconv(.c) ?[*]const f32 {
    const p = mlx_array_data_raw(arr) orelse return null;
    return @ptrCast(@alignCast(p));
}

pub fn mlx_array_data_float16(arr: mlx_array) callconv(.c) ?[*]const f16 {
    const p = mlx_array_data_raw(arr) orelse return null;
    return @ptrCast(@alignCast(p));
}

pub fn mlx_array_data_int32(arr: mlx_array) callconv(.c) ?[*]const i32 {
    const p = mlx_array_data_raw(arr) orelse return null;
    return @ptrCast(@alignCast(p));
}

pub fn mlx_array_data_int64(arr: mlx_array) callconv(.c) ?[*]const i64 {
    const p = mlx_array_data_raw(arr) orelse return null;
    return @ptrCast(@alignCast(p));
}

pub fn _mlx_array_is_row_contiguous(res: *bool, arr: mlx_array) callconv(.c) c_int {
    const box = boxFromArr(arr) orelse {
        res.* = false;
        return 0;
    };
    res.* = box.tensor.isRowContiguous();
    return 0;
}

pub fn mlx_array_data_uint16(arr: mlx_array) callconv(.c) ?[*]const u16 {
    const p = mlx_array_data_raw(arr) orelse return null;
    return @ptrCast(@alignCast(p));
}

pub fn mlx_array_data_bfloat16(arr: mlx_array) callconv(.c) ?[*]const u16 {
    return mlx_array_data_uint16(arr);
}

pub fn mlx_array_data_int8(arr: mlx_array) callconv(.c) ?[*]const i8 {
    const p = mlx_array_data_raw(arr) orelse return null;
    return @ptrCast(p);
}

pub fn mlx_array_data_uint8(arr: mlx_array) callconv(.c) ?[*]const u8 {
    return mlx_array_data_raw(arr);
}

pub fn mlx_array_data_uint32(arr: mlx_array) callconv(.c) ?[*]const u32 {
    const p = mlx_array_data_raw(arr) orelse return null;
    return @ptrCast(@alignCast(p));
}

pub fn mlx_array_data_uint64(arr: mlx_array) callconv(.c) ?[*]const u64 {
    const p = mlx_array_data_raw(arr) orelse return null;
    return @ptrCast(@alignCast(p));
}

fn readScalarF64(box: *ArrayBox) ext.Error!f64 {
    if (box.storage == .empty or box.tensor.elemCount() != 1) return ext.Error.InvalidShape;
    ensureHostReadable(box);
    const p = box.tensor.host_ptr orelse return ext.Error.InvalidShape;
    return switch (box.tensor.dtype) {
        .bool_ => if (p[0] != 0) 1.0 else 0.0,
        .uint8 => @floatFromInt(p[0]),
        .int8 => @floatFromInt(@as(i8, @bitCast(p[0]))),
        .uint16 => @floatFromInt(std.mem.readInt(u16, p[0..2], .little)),
        .int16 => @floatFromInt(std.mem.readInt(i16, p[0..2], .little)),
        .uint32 => @floatFromInt(std.mem.readInt(u32, p[0..4], .little)),
        .int32 => @floatFromInt(std.mem.readInt(i32, p[0..4], .little)),
        .uint64 => @floatFromInt(std.mem.readInt(u64, p[0..8], .little)),
        .int64 => @floatFromInt(std.mem.readInt(i64, p[0..8], .little)),
        .float16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, p[0..2], .little)))),
        .bfloat16 => @floatCast(ext.bf16ToF32(std.mem.readInt(u16, p[0..2], .little))),
        .float32 => @floatCast(@as(f32, @bitCast(std.mem.readInt(u32, p[0..4], .little)))),
    };
}

pub fn mlx_array_item_float32(res: *f32, arr: mlx_array) callconv(.c) c_int {
    const box = boxFromArr(arr) orelse return -1;
    const v = readScalarF64(box) catch return -1;
    res.* = @floatCast(v);
    return 0;
}

fn safeFloatToInt(comptime T: type, v: f64) T {
    if (std.math.isNan(v)) return 0;
    const min_f: f64 = @floatFromInt(std.math.minInt(T));
    const max_f: f64 = @floatFromInt(std.math.maxInt(T));
    if (v <= min_f) return std.math.minInt(T);
    if (v >= max_f) return std.math.maxInt(T);
    return @intFromFloat(v);
}

pub fn mlx_array_item_int32(res: *i32, arr: mlx_array) callconv(.c) c_int {
    const box = boxFromArr(arr) orelse return -1;
    if (box.storage == .empty or box.tensor.elemCount() != 1) return -1;
    ensureHostReadable(box);
    const p = box.tensor.host_ptr orelse return -1;
    res.* = switch (box.tensor.dtype) {
        .int32 => std.mem.readInt(i32, p[0..4], .little),
        .uint32 => @bitCast(std.mem.readInt(u32, p[0..4], .little)),
        .int64 => @truncate(std.mem.readInt(i64, p[0..8], .little)),
        .uint64 => @truncate(@as(i64, @bitCast(std.mem.readInt(u64, p[0..8], .little)))),
        else => safeFloatToInt(i32, readScalarF64(box) catch return -1),
    };
    return 0;
}

pub fn mlx_array_item_bool(res: *bool, arr: mlx_array) callconv(.c) c_int {
    const box = boxFromArr(arr) orelse return -1;
    const v = readScalarF64(box) catch return -1;
    res.* = (v != 0.0);
    return 0;
}

pub fn asTensor(arr: mlx_array) ext.Error!ext.Tensor {
    const box = boxFromArr(arr) orelse return ext.Error.InvalidShape;
    if (box.storage == .empty) return ext.Error.InvalidShape;
    return box.tensor;
}

pub fn fromArenaTensor(t: ext.Tensor) ext.Error!mlx_array {
    const box = std.heap.c_allocator.create(ArrayBox) catch return ext.Error.OutOfMemory;
    box.* = .{ .tensor = t, .storage = .arena_ref };
    box.syncStridesU();
    return arrFromBox(box);
}

// ── Vector Containers, Closures & Maps ───────────────────────────────────────

const VecArrayBox = struct {
    items: std.ArrayListUnmanaged(mlx_array) = .empty,
};

const VecStringBox = struct {
    items: std.ArrayListUnmanaged([:0]u8) = .empty,
};

pub fn mlx_vector_array_new() callconv(.c) mlx_vector_array {
    const v = std.heap.c_allocator.create(VecArrayBox) catch return .{ .ctx = null };
    v.* = .{};
    return .{ .ctx = @ptrCast(v) };
}

pub fn mlx_vector_array_new_data(data: ?[*]const mlx_array, size: usize) callconv(.c) mlx_vector_array {
    const v = std.heap.c_allocator.create(VecArrayBox) catch return .{ .ctx = null };
    v.* = .{};
    if (size > 0) {
        const dp = data orelse {
            std.heap.c_allocator.destroy(v);
            return .{ .ctx = null };
        };
        v.items.ensureTotalCapacity(std.heap.c_allocator, size) catch {
            std.heap.c_allocator.destroy(v);
            return .{ .ctx = null };
        };
        for (0..size) |i| {
            if (boxFromArr(dp[i])) |b| b.retain();
            v.items.appendAssumeCapacity(dp[i]);
        }
    }
    return .{ .ctx = @ptrCast(v) };
}

pub fn mlx_vector_array_new_value(val: mlx_array) callconv(.c) mlx_vector_array {
    const one = [_]mlx_array{val};
    return mlx_vector_array_new_data(&one, 1);
}

pub fn mlx_vector_array_append_value(vec: mlx_vector_array, val: mlx_array) callconv(.c) c_int {
    const v: *VecArrayBox = @ptrCast(@alignCast(vec.ctx orelse return -1));
    v.items.append(std.heap.c_allocator, val) catch return -1;
    if (boxFromArr(val)) |b| b.retain();
    return 0;
}

pub fn mlx_vector_array_size(vec: mlx_vector_array) callconv(.c) usize {
    const v: *VecArrayBox = @ptrCast(@alignCast(vec.ctx orelse return 0));
    return v.items.items.len;
}

pub fn mlx_vector_array_get(res: *mlx_array, vec: mlx_vector_array, idx: usize) callconv(.c) c_int {
    const v: *VecArrayBox = @ptrCast(@alignCast(vec.ctx orelse return -1));
    if (idx >= v.items.items.len) return -1;
    return mlx_array_set(res, v.items.items[idx]);
}

pub fn mlx_vector_array_free(vec: mlx_vector_array) callconv(.c) c_int {
    const v: *VecArrayBox = @ptrCast(@alignCast(vec.ctx orelse return 0));
    for (v.items.items) |a| _ = mlx_array_free(a);
    v.items.deinit(std.heap.c_allocator);
    std.heap.c_allocator.destroy(v);
    return 0;
}

pub fn mlx_depends(res: *mlx_vector_array, inputs: mlx_vector_array, dependencies: mlx_vector_array) callconv(.c) c_int {
    _ = dependencies;
    const iv: *VecArrayBox = @ptrCast(@alignCast(inputs.ctx orelse return -1));
    const out_vec = mlx_vector_array_new_data(iv.items.items.ptr, iv.items.items.len);
    if (out_vec.ctx == null) return -1;
    if (res.ctx != null) _ = mlx_vector_array_free(res.*);
    res.* = out_vec;
    return 0;
}

pub fn mlx_vector_string_new() callconv(.c) mlx_vector_string {
    const v = std.heap.c_allocator.create(VecStringBox) catch return .{ .ctx = null };
    v.* = .{};
    return .{ .ctx = @ptrCast(v) };
}

pub fn mlx_vector_string_new_data(data: ?[*]const ?[*:0]const u8, size: usize) callconv(.c) mlx_vector_string {
    const v = std.heap.c_allocator.create(VecStringBox) catch return .{ .ctx = null };
    v.* = .{};
    if (size > 0) {
        const dp = data orelse {
            _ = mlx_vector_string_free(.{ .ctx = @ptrCast(v) });
            return .{ .ctx = null };
        };
        for (0..size) |i| {
            const s_ptr = dp[i] orelse {
                _ = mlx_vector_string_free(.{ .ctx = @ptrCast(v) });
                return .{ .ctx = null };
            };
            const dup = std.heap.c_allocator.dupeSentinel(u8, std.mem.span(s_ptr), 0) catch {
                _ = mlx_vector_string_free(.{ .ctx = @ptrCast(v) });
                return .{ .ctx = null };
            };
            v.items.append(std.heap.c_allocator, dup) catch {
                std.heap.c_allocator.free(dup);
                _ = mlx_vector_string_free(.{ .ctx = @ptrCast(v) });
                return .{ .ctx = null };
            };
        }
    }
    return .{ .ctx = @ptrCast(v) };
}

pub fn mlx_vector_string_free(vec: mlx_vector_string) callconv(.c) c_int {
    const v: *VecStringBox = @ptrCast(@alignCast(vec.ctx orelse return 0));
    for (v.items.items) |s| std.heap.c_allocator.free(s);
    v.items.deinit(std.heap.c_allocator);
    std.heap.c_allocator.destroy(v);
    return 0;
}

// Closures & compile (eager auto-pipelined execution executes closures directly on ActiveStream)
const ClosureFn = *const fn (*mlx_vector_array, mlx_vector_array, ?*anyopaque) callconv(.c) c_int;
const ClosureBox = struct {
    refcount: std.atomic.Value(u32) = .init(1),
    fun: ClosureFn,
    payload: ?*anyopaque,
    dtor: ?*const fn (?*anyopaque) callconv(.c) void,

    fn retain(self: *ClosureBox) void {
        _ = self.refcount.fetchAdd(1, .monotonic);
    }
    fn release(self: *ClosureBox) void {
        if (self.refcount.fetchSub(1, .acq_rel) == 1) {
            if (self.dtor) |d| d(self.payload);
            std.heap.c_allocator.destroy(self);
        }
    }
};

pub fn mlx_closure_new_func_payload(
    fun: ClosureFn,
    payload: ?*anyopaque,
    dtor: ?*const fn (?*anyopaque) callconv(.c) void,
) callconv(.c) mlx_closure {
    const cb = std.heap.c_allocator.create(ClosureBox) catch return .{ .ctx = null };
    cb.* = .{ .fun = fun, .payload = payload, .dtor = dtor };
    return .{ .ctx = @ptrCast(cb) };
}

pub fn mlx_closure_free(cls: mlx_closure) callconv(.c) c_int {
    const cb: *ClosureBox = @ptrCast(@alignCast(cls.ctx orelse return 0));
    cb.release();
    return 0;
}

pub fn mlx_closure_apply(res: *mlx_vector_array, cls: mlx_closure, input: mlx_vector_array) callconv(.c) c_int {
    const cb: *ClosureBox = @ptrCast(@alignCast(cls.ctx orelse return -1));
    return cb.fun(res, input, cb.payload);
}

pub fn mlx_compile(res: *mlx_closure, fun: mlx_closure, shapeless: bool) callconv(.c) c_int {
    _ = shapeless;
    const cb: *ClosureBox = @ptrCast(@alignCast(fun.ctx orelse return -1));
    cb.retain();
    if (res.ctx != null) _ = mlx_closure_free(res.*);
    res.* = fun;
    return 0;
}

pub fn mlx_detail_compile_clear_cache(_: mlx_compile_cache) callconv(.c) c_int {
    return 0;
}

// String maps & Safetensors loader
const MapStrArrBox = struct {
    entries: std.StringHashMapUnmanaged(mlx_array) = .{},
    keys_z: std.ArrayListUnmanaged([:0]u8) = .empty,
};

const MapStrStrBox = struct {
    entries: std.StringHashMapUnmanaged([:0]u8) = .{},
    keys_z: std.ArrayListUnmanaged([:0]u8) = .empty,
};

pub fn mlx_map_string_to_array_new() callconv(.c) mlx_map_string_to_array {
    const m = std.heap.c_allocator.create(MapStrArrBox) catch return .{ .ctx = null };
    m.* = .{};
    return .{ .ctx = @ptrCast(m) };
}

pub fn mlx_map_string_to_array_free(map: mlx_map_string_to_array) callconv(.c) c_int {
    const m: *MapStrArrBox = @ptrCast(@alignCast(map.ctx orelse return 0));
    var it = m.entries.valueIterator();
    while (it.next()) |v| _ = mlx_array_free(v.*);
    m.entries.deinit(std.heap.c_allocator);
    for (m.keys_z.items) |k| std.heap.c_allocator.free(k);
    m.keys_z.deinit(std.heap.c_allocator);
    std.heap.c_allocator.destroy(m);
    return 0;
}

pub fn mlx_map_string_to_array_insert(map: mlx_map_string_to_array, key: [*:0]const u8, value: mlx_array) callconv(.c) c_int {
    const m: *MapStrArrBox = @ptrCast(@alignCast(map.ctx orelse return -1));
    const k_slice = std.mem.span(key);
    if (m.entries.getPtr(k_slice)) |existing| {
        return mlx_array_set(existing, value);
    }
    const k_dup = std.heap.c_allocator.dupeSentinel(u8, k_slice, 0) catch return -1;
    m.keys_z.append(std.heap.c_allocator, k_dup) catch {
        std.heap.c_allocator.free(k_dup);
        return -1;
    };
    if (boxFromArr(value)) |b| b.retain();
    m.entries.put(std.heap.c_allocator, k_dup, value) catch {
        if (boxFromArr(value)) |b| b.release();
        return -1;
    };
    return 0;
}

pub fn mlx_map_string_to_array_get(value: *mlx_array, map: mlx_map_string_to_array, key: [*:0]const u8) callconv(.c) c_int {
    const m: *MapStrArrBox = @ptrCast(@alignCast(map.ctx orelse return -1));
    const found = m.entries.get(std.mem.span(key)) orelse return -1;
    return mlx_array_set(value, found);
}

pub fn mlx_map_string_to_string_new() callconv(.c) mlx_map_string_to_string {
    const m = std.heap.c_allocator.create(MapStrStrBox) catch return .{ .ctx = null };
    m.* = .{};
    return .{ .ctx = @ptrCast(m) };
}

pub fn mlx_map_string_to_string_free(map: mlx_map_string_to_string) callconv(.c) c_int {
    const m: *MapStrStrBox = @ptrCast(@alignCast(map.ctx orelse return 0));
    var it = m.entries.valueIterator();
    while (it.next()) |v| std.heap.c_allocator.free(v.*);
    m.entries.deinit(std.heap.c_allocator);
    for (m.keys_z.items) |k| std.heap.c_allocator.free(k);
    m.keys_z.deinit(std.heap.c_allocator);
    std.heap.c_allocator.destroy(m);
    return 0;
}

// ── Internal Metal Param Structs (exact 8-byte alignment matching `qs_elem_ops.metal`) ─

const QsUnaryParams = extern struct {
    total: u32,
    ndim: u32,
    op: u32,
    is_contig: u32,
    aux_f: f32 = 0,
    aux_i: i32 = 0,
    shape: [8]i32 = @splat(0),
    strides: [8]i64 = @splat(0),
};

const QsBinaryParams = extern struct {
    total: u32,
    ndim: u32,
    op: u32,
    is_contig: u32,
    shape: [8]i32 = @splat(0),
    a_strides: [8]i64 = @splat(0),
    b_strides: [8]i64 = @splat(0),
};

const QsWhereParams = extern struct {
    total: u32,
    ndim: u32,
    is_contig: u32,
    _pad: u32 = 0,
    shape: [8]i32 = @splat(0),
    c_strides: [8]i64 = @splat(0),
    a_strides: [8]i64 = @splat(0),
    b_strides: [8]i64 = @splat(0),
};

const QsCastAnyParams = extern struct {
    total: u32,
    ndim: u32,
    src_dt: u32,
    dst_dt: u32,
    is_contig: u32,
    _pad: u32 = 0,
    shape: [8]i32 = @splat(0),
    strides: [8]i64 = @splat(0),
};

const QsArangeParams = extern struct {
    count: u32,
    _pad: u32 = 0,
    start: f32 = 0,
    step: f32 = 1,
    start_i: i64 = 0,
    step_i: i64 = 1,
};

const QsFill64Params = extern struct {
    count: u32,
    _pad: u32 = 0,
    val_u64: u64 = 0,
};

const QsStrided64Params = extern struct {
    total: u32,
    ndim: u32,
    shape: [8]i32 = @splat(0),
    strides: [8]i64 = @splat(0),
};

const QsPadParams = extern struct {
    total: u32,
    ndim: u32,
    mode: u32 = 0,
    _pad: u32 = 0,
    pad_bits: u64 = 0,
    out_shape: [8]i32 = @splat(0),
    in_shape: [8]i32 = @splat(0),
    low_pad: [8]i32 = @splat(0),
    in_strides: [8]i64 = @splat(0),
};

const QsSliceUpdateParams = extern struct {
    total: u32,
    ndim: u32,
    upd_shape: [8]i32 = @splat(0),
    starts: [8]i32 = @splat(0),
    steps: [8]i32 = @splat(1),
    upd_strides: [8]i64 = @splat(0),
    out_strides: [8]i64 = @splat(0),
};

const QsDynSliceUpdateParams = extern struct {
    total: u32,
    ndim: u32,
    upd_shape: [8]i32 = @splat(0),
    out_shape: [8]i32 = @splat(0),
    axes_map: [8]i32 = @splat(-1),
    upd_strides: [8]i64 = @splat(0),
    out_strides: [8]i64 = @splat(0),
};

const QsCopySliceParams = extern struct {
    total: u32,
    ndim: u32,
    axis: u32,
    axis_offset: u32,
    in_shape: [8]i32 = @splat(0),
    in_strides: [8]i64 = @splat(0),
    out_strides: [8]i64 = @splat(0),
};

const QsTileGeneralParams = extern struct {
    total: u32,
    ndim: u32,
    out_shape: [8]i32 = @splat(0),
    in_shape: [8]i32 = @splat(0),
    in_strides: [8]i64 = @splat(0),
};

const QsTileVec16Params = extern struct {
    out_inner_v4: u32,
    outer_rows: u32,
    outer_ndim: u32,
    in_inner_v4: u32,
    out_shape: [8]i32 = @splat(0),
    in_shape: [8]i32 = @splat(0),
    in_strides_v4: [8]i64 = @splat(0),
};

const QsBinBf16BcastV8Params = extern struct {
    cols_v8: u32,
    outer_rows: u32,
    outer_ndim: u32,
    op: u32,
    a_stride_last: u32,
    b_stride_last: u32,
    shape: [8]i32 = @splat(0),
    a_strides: [8]i64 = @splat(0),
    b_strides: [8]i64 = @splat(0),
};

const QsReduceParams = extern struct {
    outer: u32,
    axis_len: u32,
    inner: u32,
    op: u32,
};

const QsCumParams = extern struct {
    outer: u32,
    axis_len: u32,
    inner: u32,
    flags: u32,
};

const QsTakeAxisParams = extern struct {
    total: u32,
    outer: u32,
    axis_len: u32,
    idx_len: u32,
    inner: u32,
    idx_is_u32: u32,
};

const QsAlongAxisParams = extern struct {
    outer: u32,
    src_axis: u32,
    idx_axis: u32,
    inner: u32,
    idx_is_u32: u32,
    val_is_scalar: u32,
};

const QsBitonicParams = extern struct {
    n_rows: u32,
    n: u32,
    p2: u32,
    j: u32,
    k: u32,
    dtype: u32,
};

const QsQuantParams = extern struct {
    rows: u32,
    K: u32,
    group_size: u32,
    bits: u32,
};

const QsRandomParams = extern struct {
    total: u32,
    mode: u32,
    dt: u32,
    flags: u32,
    loc: f32 = 0,
    scale: f32 = 1,
};

const QsCatParams = extern struct {
    outer: u32,
    axis_len: u32,
    inner: u32,
    is_bf16: u32,
};

const QsRopeParams = extern struct {
    B: u32,
    H: u32,
    S: u32,
    D: u32,
    dims: u32,
    traditional: u32,
    has_freqs: u32,
    is_dynamic: u32,
    offset: i32,
    base: f32,
    scale: f32,
    offset_stride_b: u32 = 0,
    sb: i64,
    sh: i64,
    ss: i64,
    sd: i64,
};

const QsConv1dParams = extern struct {
    N: u32,
    L_in: u32,
    C_in: u32,
    L_out: u32,
    C_out: u32,
    K_w: u32,
    stride: u32,
    padding: i32,
    dilation: u32,
    groups: u32,
};

const QsMatmulGenParams = extern struct {
    batch: u32,
    M: u32,
    N: u32,
    K: u32,
    a_sb: i64,
    a_sm: i64,
    a_sk: i64,
    b_sb: i64,
    b_sk: i64,
    b_sn: i64,
    alpha: f32 = 1.0,
    beta: f32 = 0.0,
    has_c: u32 = 0,
    _pad: u32 = 0,
};

const QsGatherMmParams = ext.llm.QsGatherMmParams;

const QsMaskedSdpaParams = extern struct {
    B: u32,
    HQ: u32,
    HKV: u32,
    SQ: u32,
    SK: u32,
    D: u32,
    mask_kind: u32,
    has_sinks: u32,
    scale: f32,
    causal_offset: u32,
    n_splits: u32 = 0,
    window_size: u32 = 0,
    k_sb: i64,
    k_sh: i64,
    k_ss: i64,
    v_sb: i64,
    v_sh: i64,
    v_ss: i64,
    m_sb: i64,
    m_sh: i64,
    m_sq: i64,
    m_sk: i64,
};

// ── Internal Tensor Utilities (Contiguous Copy, Cast, Broadcast, Axis) ───────

fn normAxis(axis: c_int, ndim: usize) ?usize {
    if (ndim == 0) return null;
    const nd_i: c_int = @intCast(ndim);
    const norm = if (axis < 0) axis + nd_i else axis;
    if (norm < 0 or norm >= nd_i) return null;
    return @intCast(norm);
}

fn encodeTensorCopy(ctx: *root.Context, enc: *ext.Encoder, src_t: ext.Tensor, dst_t: ext.Tensor) ext.Error!void {
    const total: u32 = std.math.cast(u32, src_t.elemCount()) orelse return ext.Error.InvalidShape;
    if (total == 0) return;

    const eff_ndim: u32 = if (src_t.ndim == 0) 1 else src_t.ndim;
    var t_src = src_t;
    var t_dst = dst_t;
    if (t_src.ndim == 0) {
        t_src.ndim = 1;
        t_src.shape[0] = 1;
        t_src.strides[0] = 1;
        t_dst.ndim = 1;
        t_dst.shape[0] = 1;
        t_dst.strides[0] = 1;
    }

    if (t_src.dtype == .int64 or t_src.dtype == .uint64) {
        const pso = try getElemPso(ctx.dev, &ctx.pipelines, "qs_copy_strided_u64");
        const params: QsStrided64Params = .{ .total = total, .ndim = eff_ndim, .shape = t_src.shape, .strides = t_src.strides };
        enc.setPipeline(pso);
        try enc.setTensorReadOnly(t_src, 0);
        try enc.setTensor(t_dst, 1);
        try enc.setValue(QsStrided64Params, &params, 2);
        try enc.dispatchThreads(.{ total, 1, 1 }, .{ @min(total, 256), 1, 1 });
        return;
    }
    try ext.ops.copyStrided(ctx.dev, &ctx.pipelines, enc, t_src, t_dst);
}

fn copyBoxContiguous(src: *ArrayBox) ext.Error!*ArrayBox {
    const out = try allocOutputBox(src.tensor.shapeSlice(), src.tensor.dtype);
    errdefer out.release();
    const total: u32 = std.math.cast(u32, src.tensor.elemCount()) orelse return ext.Error.InvalidShape;
    if (total == 0) return out;

    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, st: ext.Tensor, dt: ext.Tensor) ext.Error!void {
            return encodeTensorCopy(ctx, enc, st, dt);
        }
    };
    try encodeOp(&.{src}, &.{out}, Runner.run, .{ src.tensor, out.tensor });
    return out;
}

fn ensureContiguousBox(src: *ArrayBox) ext.Error!*ArrayBox {
    if (src.tensor.isRowContiguous()) {
        src.retain();
        return src;
    }
    return copyBoxContiguous(src);
}

fn castBox(src: *ArrayBox, target_dt: ext.DType) ext.Error!*ArrayBox {
    if (src.tensor.dtype == target_dt) {
        src.retain();
        return src;
    }
    const out = try allocOutputBox(src.tensor.shapeSlice(), target_dt);
    errdefer out.release();
    const total: u32 = std.math.cast(u32, src.tensor.elemCount()) orelse return ext.Error.InvalidShape;
    if (total == 0) return out;

    const fast_pair = src.tensor.isRowContiguous() and
        ((src.tensor.dtype == .bfloat16 and target_dt == .float32) or
        (src.tensor.dtype == .float32 and target_dt == .bfloat16) or
        ((src.tensor.dtype == .int32 or src.tensor.dtype == .uint32) and (target_dt == .int32 or target_dt == .uint32)) or
        (src.tensor.dtype == .int32 and target_dt == .float32) or
        (src.tensor.dtype == .float32 and target_dt == .int32) or
        (src.tensor.dtype == .int32 and target_dt == .bfloat16) or
        (src.tensor.dtype == .bfloat16 and target_dt == .int32));

    if (fast_pair) {
        const Runner = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, st: ext.Tensor, dt: ext.Tensor) ext.Error!void {
                return ext.ops.cast(ctx.dev, &ctx.pipelines, enc, st, dt);
            }
        };
        try encodeOp(&.{src}, &.{out}, Runner.run, .{ src.tensor, out.tensor });
        return out;
    }

    var shp = src.tensor.shape;
    var str = src.tensor.strides;
    var nd: u32 = src.tensor.ndim;
    if (nd == 0) {
        nd = 1;
        shp[0] = 1;
        str[0] = 1;
    }
    const params: QsCastAnyParams = .{
        .total = total,
        .ndim = nd,
        .src_dt = @intFromEnum(src.tensor.dtype),
        .dst_dt = @intFromEnum(target_dt),
        .is_contig = if (src.tensor.isRowContiguous()) 1 else 0,
        .shape = shp,
        .strides = str,
    };
    const RunnerAny = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, st: ext.Tensor, dt: ext.Tensor, p: QsCastAnyParams) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, "qs_cast_any");
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(st, 0);
            try enc.setTensor(dt, 1);
            try enc.setValue(QsCastAnyParams, &p, 2);
            try enc.dispatchThreads(.{ p.total, 1, 1 }, .{ @min(p.total, 256), 1, 1 });
        }
    };
    try encodeOp(&.{src}, &.{out}, RunnerAny.run, .{ src.tensor, out.tensor, params });
    return out;
}

const BcastInfo2 = struct {
    ndim: usize,
    shape: [ext.types.MAX_DIMS]i32 = @splat(0),
    a_strides: [ext.types.MAX_DIMS]i64 = @splat(0),
    b_strides: [ext.types.MAX_DIMS]i64 = @splat(0),
    is_contig: bool = false,
};

fn computeBroadcast2(a: ext.Tensor, b: ext.Tensor) ext.Error!BcastInfo2 {
    const out_nd: usize = @max(@as(usize, a.ndim), @as(usize, b.ndim));
    if (out_nd > ext.types.MAX_DIMS) return ext.Error.InvalidShape;
    var info: BcastInfo2 = .{ .ndim = out_nd };
    for (0..out_nd) |i| {
        const has_a = (i + a.ndim >= out_nd);
        const has_b = (i + b.ndim >= out_nd);
        const da: i32 = if (has_a) a.shape[i + a.ndim - out_nd] else 1;
        const db: i32 = if (has_b) b.shape[i + b.ndim - out_nd] else 1;
        if (da == db) {
            info.shape[i] = da;
            info.a_strides[i] = if (has_a) a.strides[i + a.ndim - out_nd] else 0;
            info.b_strides[i] = if (has_b) b.strides[i + b.ndim - out_nd] else 0;
        } else if (da == 1) {
            info.shape[i] = db;
            info.a_strides[i] = 0;
            info.b_strides[i] = if (has_b) b.strides[i + b.ndim - out_nd] else 0;
        } else if (db == 1) {
            info.shape[i] = da;
            info.a_strides[i] = if (has_a) a.strides[i + a.ndim - out_nd] else 0;
            info.b_strides[i] = 0;
        } else {
            return ext.Error.InvalidShape;
        }
    }
    info.is_contig = (a.ndim == out_nd and b.ndim == out_nd and a.isRowContiguous() and b.isRowContiguous() and
        std.mem.eql(i32, a.shape[0..a.ndim], info.shape[0..out_nd]) and
        std.mem.eql(i32, b.shape[0..b.ndim], info.shape[0..out_nd]));
    return info;
}

// ── Shape, View & Movement Ops ───────────────────────────────────────────────

pub fn mlx_reshape(res: *mlx_array, a: mlx_array, shape: ?[*]const c_int, shape_num: usize, _: mlx_stream) callconv(.c) c_int {
    const src = boxFromArr(a) orelse return -1;
    if (src.storage == .empty or shape_num > ext.types.MAX_DIMS) return -1;
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    var infer_idx: ?usize = null;
    var prod: usize = 1;
    if (shape_num > 0) {
        const sp = shape orelse return -1;
        for (0..shape_num) |i| {
            if (sp[i] == -1) {
                if (infer_idx != null) return -1;
                infer_idx = i;
            } else if (sp[i] < 0) {
                return -1;
            } else {
                dims[i] = @intCast(sp[i]);
                prod = std.math.mul(usize, prod, @intCast(sp[i])) catch return -1;
            }
        }
    }
    if (infer_idx) |ii| {
        const total = src.tensor.elemCount();
        if (prod == 0 or (total % prod) != 0) return -1;
        dims[ii] = std.math.cast(i32, total / prod) orelse return -1;
    } else if (prod != src.tensor.elemCount()) {
        return -1;
    }

    if (src.tensor.tryReshapeView(dims[0..shape_num])) |reshaped| {
        const view = makeViewBox(src, reshaped) catch return -1;
        assignResult(res, view);
        return 0;
    }

    const base_box = ensureContiguousBox(src) catch return -1;
    defer base_box.release();
    const reshaped = base_box.tensor.reshape(dims[0..shape_num]) catch return -1;
    const view = makeViewBox(base_box, reshaped) catch return -1;
    assignResult(res, view);
    return 0;
}

pub fn mlx_transpose_axes(res: *mlx_array, a: mlx_array, axes: ?[*]const c_int, axes_num: usize, _: mlx_stream) callconv(.c) c_int {
    const src = boxFromArr(a) orelse return -1;
    if (src.storage == .empty or axes_num != src.tensor.ndim) return -1;
    var t = src.tensor;
    var seen: [ext.types.MAX_DIMS]bool = @splat(false);
    if (axes_num > 0) {
        const ap = axes orelse return -1;
        for (0..axes_num) |i| {
            const ax = normAxis(ap[i], axes_num) orelse return -1;
            if (seen[ax]) return -1;
            seen[ax] = true;
            t.shape[i] = src.tensor.shape[ax];
            t.strides[i] = src.tensor.strides[ax];
        }
    }
    const view = makeViewBox(src, t) catch return -1;
    assignResult(res, view);
    return 0;
}

pub fn mlx_transpose(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const src = boxFromArr(a) orelse return -1;
    if (src.storage == .empty) return -1;
    const nd = src.tensor.ndim;
    var axes: [ext.types.MAX_DIMS]c_int = @splat(0);
    for (0..nd) |i| axes[i] = @intCast(nd - 1 - i);
    return mlx_transpose_axes(res, a, &axes, nd, s);
}

pub fn mlx_swapaxes(res: *mlx_array, a: mlx_array, axis1: c_int, axis2: c_int, s: mlx_stream) callconv(.c) c_int {
    const src = boxFromArr(a) orelse return -1;
    if (src.storage == .empty) return -1;
    const nd = src.tensor.ndim;
    const a1 = normAxis(axis1, nd) orelse return -1;
    const a2 = normAxis(axis2, nd) orelse return -1;
    var axes: [ext.types.MAX_DIMS]c_int = @splat(0);
    for (0..nd) |i| axes[i] = @intCast(i);
    const tmp = axes[a1];
    axes[a1] = axes[a2];
    axes[a2] = tmp;
    return mlx_transpose_axes(res, a, &axes, nd, s);
}

pub fn mlx_expand_dims(res: *mlx_array, a: mlx_array, axis: c_int, _: mlx_stream) callconv(.c) c_int {
    const src = boxFromArr(a) orelse return -1;
    if (src.storage == .empty) return -1;
    const new_nd: usize = @as(usize, src.tensor.ndim) + 1;
    if (new_nd > ext.types.MAX_DIMS) return -1;
    const ax = normAxis(axis, new_nd) orelse return -1;
    var t = src.tensor;
    t.ndim = @intCast(new_nd);
    var si: usize = 0;
    for (0..new_nd) |i| {
        if (i == ax) {
            t.shape[i] = 1;
            t.strides[i] = 0;
        } else {
            t.shape[i] = src.tensor.shape[si];
            t.strides[i] = src.tensor.strides[si];
            si += 1;
        }
    }
    const view = makeViewBox(src, t) catch return -1;
    assignResult(res, view);
    return 0;
}

pub fn mlx_squeeze(res: *mlx_array, a: mlx_array, _: mlx_stream) callconv(.c) c_int {
    const src = boxFromArr(a) orelse return -1;
    if (src.storage == .empty) return -1;
    var t = src.tensor;
    var out_nd: usize = 0;
    for (0..src.tensor.ndim) |i| {
        if (src.tensor.shape[i] != 1) {
            t.shape[out_nd] = src.tensor.shape[i];
            t.strides[out_nd] = src.tensor.strides[i];
            out_nd += 1;
        }
    }
    for (out_nd..ext.types.MAX_DIMS) |i| {
        t.shape[i] = 0;
        t.strides[i] = 0;
    }
    t.ndim = @intCast(out_nd);
    const view = makeViewBox(src, t) catch return -1;
    assignResult(res, view);
    return 0;
}

pub fn mlx_broadcast_to(res: *mlx_array, a: mlx_array, shape: ?[*]const c_int, shape_num: usize, _: mlx_stream) callconv(.c) c_int {
    const src = boxFromArr(a) orelse return -1;
    if (src.storage == .empty or shape_num > ext.types.MAX_DIMS or shape_num < src.tensor.ndim) return -1;
    var t = src.tensor;
    t.ndim = @intCast(shape_num);
    t.shape = @splat(0);
    t.strides = @splat(0);
    if (shape_num > 0) {
        const sp = shape orelse return -1;
        for (0..shape_num) |i| {
            const target_d: i32 = @intCast(sp[i]);
            if (target_d < 0) return -1;
            t.shape[i] = target_d;
            if (i + src.tensor.ndim >= shape_num) {
                const si = i + src.tensor.ndim - shape_num;
                const sd = src.tensor.shape[si];
                if (sd == target_d) {
                    t.strides[i] = src.tensor.strides[si];
                } else if (sd == 1) {
                    t.strides[i] = 0;
                } else {
                    return -1;
                }
            } else {
                t.strides[i] = 0;
            }
        }
    }
    const view = makeViewBox(src, t) catch return -1;
    assignResult(res, view);
    return 0;
}

pub fn mlx_as_strided(
    res: *mlx_array,
    a: mlx_array,
    shape: ?[*]const c_int,
    shape_num: usize,
    strides: ?[*]const i64,
    strides_num: usize,
    offset: usize,
    _: mlx_stream,
) callconv(.c) c_int {
    const src = boxFromArr(a) orelse return -1;
    if (src.storage == .empty or shape_num > ext.types.MAX_DIMS or strides_num != shape_num) return -1;
    const base_box = ensureContiguousBox(src) catch return -1;
    defer base_box.release();
    var t = base_box.tensor;
    const delta_bytes = offset * t.dtype.byteSize();
    if (t.mtl_buf != null) t.byte_offset += delta_bytes;
    if (t.patch_id != null) t.patch_rel_offset += delta_bytes;
    if (t.host_ptr) |hp| t.host_ptr = hp + delta_bytes;
    t.ndim = @intCast(shape_num);
    t.shape = @splat(0);
    t.strides = @splat(0);
    if (shape_num > 0) {
        const sp = shape orelse return -1;
        const stp = strides orelse return -1;
        for (0..shape_num) |i| {
            t.shape[i] = @intCast(sp[i]);
            t.strides[i] = stp[i];
        }
    }
    const view = makeViewBox(base_box, t) catch return -1;
    assignResult(res, view);
    return 0;
}

pub fn mlx_view(res: *mlx_array, a: mlx_array, dtype: mlx_dtype, _: mlx_stream) callconv(.c) c_int {
    const src = boxFromArr(a) orelse return -1;
    if (src.storage == .empty) return -1;
    const new_dt = toQsDType(dtype) catch return -1;
    const base_box = ensureContiguousBox(src) catch return -1;
    defer base_box.release();
    const old_bs = base_box.tensor.dtype.byteSize();
    const new_bs = new_dt.byteSize();
    var dims = base_box.tensor.shape;
    const nd = base_box.tensor.ndim;
    if (nd == 0) {
        if (old_bs != new_bs) return -1;
    } else {
        const last_bytes = @as(usize, @intCast(dims[nd - 1])) * old_bs;
        if ((last_bytes % new_bs) != 0) return -1;
        dims[nd - 1] = @intCast(last_bytes / new_bs);
    }
    var nt = ext.Tensor.initContiguous(
        base_box.tensor.mtl_buf,
        base_box.tensor.byte_offset,
        base_box.tensor.host_ptr,
        dims[0..nd],
        new_dt,
    ) catch return -1;
    nt.inline_ptr = base_box.tensor.inline_ptr;
    nt.patch_id = base_box.tensor.patch_id;
    nt.patch_rel_offset = base_box.tensor.patch_rel_offset;
    const view = makeViewBox(base_box, nt) catch return -1;
    assignResult(res, view);
    return 0;
}

fn isColContiguous(t: ext.Tensor) bool {
    if (t.ndim == 0) return true;
    var expected: i64 = 1;
    for (0..t.ndim) |d| {
        const dim: i64 = t.shape[d];
        if (dim != 1 and t.strides[d] != expected) return false;
        expected *= dim;
    }
    return true;
}

fn boxBufferBytes(box: *ArrayBox) usize {
    const rb = box.rootBox();
    return switch (rb.storage) {
        .owned_buf => |b| @max(b.len, rb.tensor.nbytes()),
        .pooled_buf, .tiny_const, .arena_ref, .managed_payload => rb.tensor.nbytes(),
        .empty, .view_of => 0,
    };
}

pub fn mlx_contiguous(res: *mlx_array, a: mlx_array, allow_col_major: bool, s: mlx_stream) callconv(.c) c_int {
    const scope = ScopedOpStream.enter(s);
    defer scope.exit();
    const src = boxFromArr(a) orelse return -1;
    if (src.storage == .empty) return -1;
    const extra_bytes: usize = 16384;
    const in_buf_len = boxBufferBytes(src);
    const out_nbytes = src.tensor.nbytes();
    if (in_buf_len <= (out_nbytes +| extra_bytes) and
        (src.tensor.isRowContiguous() or (allow_col_major and isColContiguous(src.tensor))))
    {
        return mlx_array_set(res, a);
    }
    const out = copyBoxContiguous(src) catch return -1;
    assignResult(res, out);
    return 0;
}

pub fn mlx_copy(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const scope = ScopedOpStream.enter(s);
    defer scope.exit();
    const src = boxFromArr(a) orelse return -1;
    if (src.storage == .empty) return -1;
    const out = copyBoxContiguous(src) catch return -1;
    assignResult(res, out);
    return 0;
}

fn clampSliceIdx(idx: i64, dim: i64) i64 {
    var v = idx;
    if (v < 0) v += dim;
    return std.math.clamp(v, 0, dim);
}

pub fn mlx_slice(
    res: *mlx_array,
    a: mlx_array,
    start: ?[*]const c_int,
    start_num: usize,
    stop: ?[*]const c_int,
    stop_num: usize,
    strides: ?[*]const c_int,
    strides_num: usize,
    _: mlx_stream,
) callconv(.c) c_int {
    const src = boxFromArr(a) orelse return -1;
    if (src.storage == .empty) return -1;
    const nd: usize = src.tensor.ndim;
    if (start_num != nd or stop_num != nd or strides_num != nd) return -1;
    if (nd == 0) return mlx_array_set(res, a);
    const st_p = start orelse return -1;
    const sp_p = stop orelse return -1;
    const sr_p = strides orelse return -1;

    var t = src.tensor;
    var elem_off: i64 = 0;
    var any_neg_step = false;
    var is_empty = false;
    for (0..nd) |d| {
        const dim: i64 = src.tensor.shape[d];
        const step: i64 = sr_p[d];
        if (step == 0) return -1;
        if (step > 0) {
            const s0 = clampSliceIdx(st_p[d], dim);
            const s1 = clampSliceIdx(sp_p[d], dim);
            const len: i64 = if (s1 > s0) @divTrunc((s1 - s0) + step - 1, step) else 0;
            t.shape[d] = @intCast(len);
            t.strides[d] = src.tensor.strides[d] * step;
            if (len == 0) {
                is_empty = true;
            } else {
                elem_off += s0 * src.tensor.strides[d];
            }
        } else {
            any_neg_step = true;
            var s0: i64 = st_p[d];
            if (s0 < 0) s0 += dim;
            s0 = std.math.clamp(s0, -1, dim - 1);
            var s1: i64 = sp_p[d];
            if (s1 < 0) s1 += dim;
            s1 = std.math.clamp(s1, -1, dim - 1);
            const astep = -step;
            const len: i64 = if (s0 > s1) @divTrunc((s0 - s1) + astep - 1, astep) else 0;
            t.shape[d] = @intCast(len);
            t.strides[d] = src.tensor.strides[d] * step;
            if (len == 0) {
                is_empty = true;
            } else {
                elem_off += s0 * src.tensor.strides[d];
            }
        }
    }

    if (!is_empty) {
        if (elem_off < 0) return -1;
        const byte_delta: usize = @as(usize, @intCast(elem_off)) * t.dtype.byteSize();
        if (t.mtl_buf != null) t.byte_offset += byte_delta;
        if (t.patch_id != null) t.patch_rel_offset += byte_delta;
        if (t.host_ptr) |hp| t.host_ptr = hp + byte_delta;
    }

    const view = makeViewBox(src, t) catch return -1;
    if (any_neg_step) {
        defer view.release();
        const mat = copyBoxContiguous(view) catch return -1;
        assignResult(res, mat);
        return 0;
    }
    assignResult(res, view);
    return 0;
}

pub fn mlx_slice_update(
    res: *mlx_array,
    src_arr: mlx_array,
    update_arr: mlx_array,
    start: ?[*]const c_int,
    start_num: usize,
    stop: ?[*]const c_int,
    stop_num: usize,
    strides: ?[*]const c_int,
    strides_num: usize,
    _: mlx_stream,
) callconv(.c) c_int {
    const src = boxFromArr(src_arr) orelse return -1;
    const upd_raw = boxFromArr(update_arr) orelse return -1;
    if (src.storage == .empty or upd_raw.storage == .empty) return -1;
    const nd: usize = src.tensor.ndim;
    if (start_num != nd or stop_num != nd or strides_num != nd or nd == 0) return -1;
    const st_p = start orelse return -1;
    const sp_p = stop orelse return -1;
    const sr_p = strides orelse return -1;

    var upd_owned: ?*ArrayBox = null;
    defer if (upd_owned) |u| u.release();
    const upd = if (upd_raw.tensor.dtype == src.tensor.dtype)
        upd_raw
    else blk: {
        const c = castBox(upd_raw, src.tensor.dtype) catch return -1;
        upd_owned = c;
        break :blk c;
    };

    var params: QsSliceUpdateParams = .{ .total = 1, .ndim = @intCast(nd) };
    var slice_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    var full_overwrite = true;
    for (0..nd) |d| {
        const dim: i64 = src.tensor.shape[d];
        const step: i64 = sr_p[d];
        if (step <= 0) {
            return -1;
        }
        const s0 = clampSliceIdx(st_p[d], dim);
        const s1 = clampSliceIdx(sp_p[d], dim);
        const len: i64 = if (s1 > s0) @divTrunc((s1 - s0) + step - 1, step) else 0;
        const len_u32 = std.math.cast(u32, len) orelse return -1;
        slice_dims[d] = @intCast(len);
        params.upd_shape[d] = @intCast(len);
        params.starts[d] = @intCast(s0);
        params.steps[d] = @intCast(step);
        params.total = std.math.mul(u32, params.total, len_u32) catch return -1;
        if (step != 1 or s0 != 0 or len != dim) full_overwrite = false;
    }
    if (params.total == 0) {
        const out_empty = copyBoxContiguous(src) catch return -1;
        assignResult(res, out_empty);
        return 0;
    }
    // Broadcast `upd` to `slice_dims`
    for (0..nd) |d| {
        if (d + upd.tensor.ndim >= nd) {
            const ui = d + upd.tensor.ndim - nd;
            const ud = upd.tensor.shape[ui];
            if (ud == slice_dims[d]) {
                params.upd_strides[d] = upd.tensor.strides[ui];
            } else if (ud == 1) {
                params.upd_strides[d] = 0;
            } else {
                return -1;
            }
        } else {
            params.upd_strides[d] = 0;
        }
    }

    // Fast path via Lane 0C `ext.ops.sliceUpdate` (128-bit coalesced uint4 path when steps == 1 and exact shape match)
    var all_step1 = true;
    var exact_upd_shape = (upd.tensor.ndim == nd);
    for (0..nd) |d| {
        if (params.steps[d] != 1) all_step1 = false;
        if (exact_upd_shape and upd.tensor.shape[d] != slice_dims[d]) exact_upd_shape = false;
    }
    var ut_fast = upd.tensor;
    if (all_step1 and !exact_upd_shape and upd.tensor.ndim < nd) {
        const lead = nd - upd.tensor.ndim;
        var can_promote = true;
        for (0..lead) |d| {
            if (slice_dims[d] != 1) {
                can_promote = false;
                break;
            }
        }
        if (can_promote) {
            for (lead..nd) |d| {
                if (upd.tensor.shape[d - lead] != slice_dims[d]) {
                    can_promote = false;
                    break;
                }
            }
        }
        if (can_promote) {
            ut_fast.ndim = @intCast(nd);
            ut_fast.shape = @splat(0);
            ut_fast.strides = @splat(0);
            for (0..lead) |d| {
                ut_fast.shape[d] = 1;
                ut_fast.strides[d] = 0;
            }
            for (lead..nd) |d| {
                ut_fast.shape[d] = upd.tensor.shape[d - lead];
                ut_fast.strides[d] = upd.tensor.strides[d - lead];
            }
            exact_upd_shape = true;
        }
    }

    // Full-overwrite fast path: skip redundant copy of `src` when the slice covers the entire tensor.
    if (full_overwrite and exact_upd_shape) {
        const out_full = allocOutputBox(src.tensor.shapeSlice(), src.tensor.dtype) catch return -1;
        const RunnerCopy = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, st: ext.Tensor, dt: ext.Tensor) ext.Error!void {
                return encodeTensorCopy(ctx, enc, st, dt);
            }
        };
        encodeOp(&.{upd}, &.{out_full}, RunnerCopy.run, .{ ut_fast, out_full.tensor }) catch {
            out_full.release();
            return -1;
        };
        assignResult(res, out_full);
        return 0;
    }

    const out = copyBoxContiguous(src) catch return -1;
    defer out.release();
    for (0..nd) |d| {
        params.out_strides[d] = out.tensor.strides[d];
    }

    if (all_step1 and exact_upd_shape and src.tensor.dtype.byteSize() <= 4) {
        const RunnerFastSlice = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, dt: ext.Tensor, ut: ext.Tensor, st: []const i32) ext.Error!void {
                return ext.ops.sliceUpdate(ctx.dev, &ctx.pipelines, enc, dt, ut, st);
            }
        };
        encodeOp(&.{upd}, &.{out}, RunnerFastSlice.run, .{ out.tensor, ut_fast, params.starts[0..nd] }) catch {
            return -1;
        };
        assignRetained(res, out);
        return 0;
    }

    const fn_name: [:0]const u8 = switch (src.tensor.dtype.byteSize()) {
        1 => "qs_elem_slice_update_u8",
        2 => "qs_elem_slice_update_u16",
        4 => "qs_elem_slice_update_u32",
        8 => "qs_elem_slice_update_u64",
        else => {
            return -1;
        },
    };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, ut: ext.Tensor, ot: ext.Tensor, p: QsSliceUpdateParams, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(ut, 0);
            try enc.setTensor(ot, 1);
            try enc.setValue(QsSliceUpdateParams, &p, 2);
            try enc.dispatchThreads(.{ p.total, 1, 1 }, .{ @min(p.total, 256), 1, 1 });
        }
    };
    encodeOp(&.{upd}, &.{out}, Runner.run, .{ upd.tensor, out.tensor, params, fn_name }) catch {
        return -1;
    };
    assignRetained(res, out);
    return 0;
}

/// Fast in-place slice update: writes ONLY the `[start..stop]` slice directly into `dst`'s existing
/// GPU buffer (zero full-tensor allocation or copy — writes `update.elemCount()` elements instead of
/// `dst.elemCount()`, eliminating 670+ MB/step KV cache copies during decode).
pub fn mlx_slice_update_inplace(
    dst: mlx_array,
    update: mlx_array,
    start: [*]const c_int,
    start_num: usize,
    stop: [*]const c_int,
    stop_num: usize,
    strides: [*]const c_int,
    strides_num: usize,
    _: mlx_stream,
) callconv(.c) c_int {
    const dst_box = boxFromArr(dst) orelse return -1;
    const upd_raw = boxFromArr(update) orelse return -1;
    if (dst_box.storage == .empty or upd_raw.storage == .empty) return -1;
    const nd: usize = dst_box.tensor.ndim;
    if (start_num != nd or stop_num != nd or strides_num != nd or nd == 0) return -1;

    var upd_owned: ?*ArrayBox = null;
    defer if (upd_owned) |u| u.release();
    const upd = if (upd_raw.tensor.dtype == dst_box.tensor.dtype)
        upd_raw
    else blk: {
        const c = castBox(upd_raw, dst_box.tensor.dtype) catch return -1;
        upd_owned = c;
        break :blk c;
    };

    var params: QsSliceUpdateParams = .{ .total = 1, .ndim = @intCast(nd) };
    var slice_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    for (0..nd) |d| {
        const dim: i64 = dst_box.tensor.shape[d];
        const step: i64 = strides[d];
        if (step <= 0) return -1;
        const s0 = clampSliceIdx(start[d], dim);
        const s1 = clampSliceIdx(stop[d], dim);
        const len: i64 = if (s1 > s0) @divTrunc((s1 - s0) + step - 1, step) else 0;
        const len_u32 = std.math.cast(u32, len) orelse return -1;
        slice_dims[d] = @intCast(len);
        params.upd_shape[d] = @intCast(len);
        params.starts[d] = @intCast(s0);
        params.steps[d] = @intCast(step);
        params.out_strides[d] = dst_box.tensor.strides[d];
        params.total = std.math.mul(u32, params.total, len_u32) catch return -1;
    }
    if (params.total == 0) return 0;

    // Broadcast `upd` to `slice_dims`
    for (0..nd) |d| {
        if (d + upd.tensor.ndim >= nd) {
            const ui = d + upd.tensor.ndim - nd;
            const ud = upd.tensor.shape[ui];
            if (ud == slice_dims[d]) {
                params.upd_strides[d] = upd.tensor.strides[ui];
            } else if (ud == 1) {
                params.upd_strides[d] = 0;
            } else {
                return -1;
            }
        } else {
            params.upd_strides[d] = 0;
        }
    }

    // Fast path via `ext.ops.sliceUpdateInplace` (4D BF16 KV append or 128-bit coalesced uint4 kernel)
    var all_step1 = true;
    var exact_upd_shape = (upd.tensor.ndim == nd);
    for (0..nd) |d| {
        if (params.steps[d] != 1) all_step1 = false;
        if (exact_upd_shape and upd.tensor.shape[d] != slice_dims[d]) exact_upd_shape = false;
    }
    var ut_fast = upd.tensor;
    if (all_step1 and !exact_upd_shape and upd.tensor.ndim < nd) {
        const lead = nd - upd.tensor.ndim;
        var can_promote = true;
        for (0..lead) |d| {
            if (slice_dims[d] != 1) {
                can_promote = false;
                break;
            }
        }
        if (can_promote) {
            for (lead..nd) |d| {
                if (upd.tensor.shape[d - lead] != slice_dims[d]) {
                    can_promote = false;
                    break;
                }
            }
        }
        if (can_promote) {
            ut_fast.ndim = @intCast(nd);
            ut_fast.shape = @splat(0);
            ut_fast.strides = @splat(0);
            for (0..lead) |d| {
                ut_fast.shape[d] = 1;
                ut_fast.strides[d] = 0;
            }
            for (lead..nd) |d| {
                ut_fast.shape[d] = upd.tensor.shape[d - lead];
                ut_fast.strides[d] = upd.tensor.strides[d - lead];
            }
            exact_upd_shape = true;
        }
    }
    if (all_step1 and exact_upd_shape and dst_box.tensor.dtype.byteSize() <= 4) {
        const RunnerInplaceFast = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, dt: ext.Tensor, ut: ext.Tensor, st: []const i32) ext.Error!void {
                return ext.ops.sliceUpdateInplace(ctx.dev, &ctx.pipelines, enc, dt, ut, st);
            }
        };
        encodeOpImpl(&.{upd}, &.{dst_box}, params.total, RunnerInplaceFast.run, .{ dst_box.tensor, ut_fast, params.starts[0..nd] }) catch {
            return -1;
        };
        return 0;
    }

    const fn_name: [:0]const u8 = switch (dst_box.tensor.dtype.byteSize()) {
        1 => "qs_elem_slice_update_u8",
        2 => "qs_elem_slice_update_u16",
        4 => "qs_elem_slice_update_u32",
        8 => "qs_elem_slice_update_u64",
        else => return -1,
    };
    const RunnerInplaceGen = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, ut: ext.Tensor, ot: ext.Tensor, p: QsSliceUpdateParams, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(ut, 0);
            try enc.setTensor(ot, 1);
            try enc.setValue(QsSliceUpdateParams, &p, 2);
            try enc.dispatchThreads(.{ p.total, 1, 1 }, .{ @min(p.total, 256), 1, 1 });
        }
    };
    encodeOpImpl(&.{upd}, &.{dst_box}, params.total, RunnerInplaceGen.run, .{ upd.tensor, dst_box.tensor, params, fn_name }) catch {
        return -1;
    };
    return 0;
}

pub fn mlx_slice_update_dynamic(
    res: *mlx_array,
    src_arr: mlx_array,
    update_arr: mlx_array,
    start_arr: mlx_array,
    axes: ?[*]const c_int,
    axes_num: usize,
    _: mlx_stream,
) callconv(.c) c_int {
    const src = boxFromArr(src_arr) orelse return -1;
    const upd_raw = boxFromArr(update_arr) orelse return -1;
    const st_raw = boxFromArr(start_arr) orelse return -1;
    if (src.storage == .empty or upd_raw.storage == .empty or st_raw.storage == .empty) return -1;
    const nd: usize = src.tensor.ndim;
    if (nd == 0 or axes_num > nd) return -1;

    const upd = castBox(upd_raw, src.tensor.dtype) catch return -1;
    defer upd.release();
    const st_i32 = castBox(st_raw, .int32) catch return -1;
    defer st_i32.release();
    const st_contig = ensureContiguousBox(st_i32) catch return -1;
    defer st_contig.release();

    const out = copyBoxContiguous(src) catch return -1;
    defer out.release();

    var params: QsDynSliceUpdateParams = .{
        .total = std.math.cast(u32, upd.tensor.elemCount()) orelse {
            return -1;
        },
        .ndim = @intCast(nd),
        .out_shape = out.tensor.shape,
        .out_strides = out.tensor.strides,
    };
    if (params.total == 0) {
        assignRetained(res, out);
        return 0;
    }
    if (axes_num > 0) {
        const ap = axes orelse {
            return -1;
        };
        for (0..axes_num) |i| {
            const ax = normAxis(ap[i], nd) orelse {
                return -1;
            };
            params.axes_map[ax] = @intCast(i);
        }
    }
    for (0..nd) |d| {
        if (d + upd.tensor.ndim >= nd) {
            const ui = d + upd.tensor.ndim - nd;
            params.upd_shape[d] = upd.tensor.shape[ui];
            params.upd_strides[d] = upd.tensor.strides[ui];
        } else {
            params.upd_shape[d] = 1;
            params.upd_strides[d] = 0;
        }
    }

    const fn_name: [:0]const u8 = switch (src.tensor.dtype.byteSize()) {
        1 => "qs_dyn_slice_update_u8",
        2 => "qs_dyn_slice_update_u16",
        4 => "qs_dyn_slice_update_u32",
        8 => "qs_dyn_slice_update_u64",
        else => {
            return -1;
        },
    };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, ut: ext.Tensor, st: ext.Tensor, ot: ext.Tensor, p: QsDynSliceUpdateParams, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(ut, 0);
            try enc.setTensorReadOnly(st, 1);
            try enc.setTensor(ot, 2);
            try enc.setValue(QsDynSliceUpdateParams, &p, 3);
            try enc.dispatchThreads(.{ p.total, 1, 1 }, .{ @min(p.total, 256), 1, 1 });
        }
    };
    encodeOp(&.{ upd, st_contig }, &.{out}, Runner.run, .{ upd.tensor, st_contig.tensor, out.tensor, params, fn_name }) catch {
        return -1;
    };
    assignRetained(res, out);
    return 0;
}

pub fn mlx_concatenate_axis(res: *mlx_array, arrays: mlx_vector_array, axis: c_int, _: mlx_stream) callconv(.c) c_int {
    const vec: *VecArrayBox = @ptrCast(@alignCast(arrays.ctx orelse return -1));
    if (vec.items.items.len == 0) return -1;
    const first = boxFromArr(vec.items.items[0]) orelse return -1;
    if (first.storage == .empty) return -1;
    const nd: usize = first.tensor.ndim;
    const ax = normAxis(axis, nd) orelse return -1;

    var out_dt = first.tensor.dtype;
    var out_dims = first.tensor.shape;
    var sum_ax: i64 = 0;
    for (vec.items.items) |a| {
        const b = boxFromArr(a) orelse return -1;
        if (b.storage == .empty or b.tensor.ndim != nd) return -1;
        out_dt = promoteDType(out_dt, b.tensor.dtype);
        for (0..nd) |d| {
            if (d != ax and b.tensor.shape[d] != out_dims[d]) return -1;
        }
        sum_ax += b.tensor.shape[ax];
    }
    out_dims[ax] = std.math.cast(i32, sum_ax) orelse return -1;

    const out = allocOutputBox(out_dims[0..nd], out_dt) catch return -1;
    defer out.release();
    if (out.tensor.elemCount() == 0) {
        assignRetained(res, out);
        return 0;
    }

    // Vectorized 128-bit `uint4` coalesced fast path (`ext.ops.concatAxis`) when all inputs are
    // row-contiguous and dtype <= 4 bytes (single dispatch for 2 inputs; concurrent disjoint
    // slices with zero inter-slice barriers for N inputs). Even when inputs are strided, batch
    // up to 64 disjoint slice copies into ONE `encodeOp` call (1 lock, 0 false WAW barriers!).
    const n_in = vec.items.items.len;
    const fn_name: [:0]const u8 = switch (out_dt.byteSize()) {
        1 => "qs_copy_into_slice_u8",
        2 => "qs_copy_into_slice_u16",
        4 => "qs_copy_into_slice_u32",
        8 => "qs_copy_into_slice_u64",
        else => {
            return -1;
        },
    };
    const CONCAT_FAST_MAX: usize = 256;
    if (n_in <= CONCAT_FAST_MAX) {
        var in_boxes: [CONCAT_FAST_MAX]*ArrayBox = undefined;
        var owned_casts: [CONCAT_FAST_MAX]?*ArrayBox = @splat(null);
        var in_tensors: [CONCAT_FAST_MAX]ext.Tensor = undefined;
        var n_prep: usize = 0;
        defer for (owned_casts[0..n_prep]) |opt_cb| {
            if (opt_cb) |cb| cb.release();
        };

        var all_contig = true;
        for (vec.items.items, 0..) |a, i| {
            const b_raw = boxFromArr(a).?;
            const b = if (b_raw.tensor.dtype == out_dt)
                b_raw
            else blk: {
                const c = castBox(b_raw, out_dt) catch return -1;
                owned_casts[i] = c;
                break :blk c;
            };
            in_boxes[i] = b;
            in_tensors[i] = b.tensor;
            n_prep = i + 1;
            if (!b.tensor.isRowContiguous()) all_contig = false;
        }
        if (all_contig and out_dt.byteSize() <= 4 and std.math.cast(u32, out.tensor.elemCount()) != null) {
            const RunnerFast = struct {
                fn run(ctx: *root.Context, enc: *ext.Encoder, ins: []const ext.Tensor, ot: ext.Tensor, axis_u: usize) ext.Error!void {
                    return ext.ops.concatAxis(ctx.dev, &ctx.pipelines, enc, ins, ot, axis_u);
                }
            };
            encodeOp(in_boxes[0..n_in], &.{out}, RunnerFast.run, .{ in_tensors[0..n_in], out.tensor, ax }) catch {
                return -1;
            };
            assignRetained(res, out);
            return 0;
        }
        // Strided (or 8-byte dtype) batch: encode all disjoint output slices in ONE concurrent wave.
        // Compute `QsCopySliceParams` on the fly inside `RunnerBatch` so stack usage stays compact (~41 KiB).
        const is_u16 = (out_dt.byteSize() == 2);
        const out_inner_contig = (out.tensor.strides[nd - 1] == 1);
        var ax_off_check: u32 = 0;
        for (in_tensors[0..n_in]) |it| {
            const raw_tot = it.elemCount();
            const use_u16x4 = is_u16 and
                out_inner_contig and
                it.strides[nd - 1] == 1 and
                it.shape[nd - 1] >= 4 and
                (@as(u32, @intCast(it.shape[nd - 1])) & 3) == 0 and
                (ax != nd - 1 or (ax_off_check & 3) == 0);
            _ = std.math.cast(u32, if (use_u16x4) (raw_tot >> 2) else raw_tot) orelse return -1;
            ax_off_check += @intCast(it.shape[ax]);
        }
        const RunnerBatch = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, ins: []const ext.Tensor, ot: ext.Tensor, nd_u: usize, ax_u: usize, is_u16_b: bool, out_inner_c: bool, nm: [:0]const u8) ext.Error!void {
                var pso_scalar: ?ext.Pipeline = null;
                var pso_v4: ?ext.Pipeline = null;
                var cur_mode: u8 = 0;
                var ax_off_b: u32 = 0;
                for (ins) |st| {
                    const raw_tot = st.elemCount();
                    const use_u16x4 = is_u16_b and
                        out_inner_c and
                        st.strides[nd_u - 1] == 1 and
                        st.shape[nd_u - 1] >= 4 and
                        (@as(u32, @intCast(st.shape[nd_u - 1])) & 3) == 0 and
                        (ax_u != nd_u - 1 or (ax_off_b & 3) == 0);
                    const tot_b: u32 = @intCast(if (use_u16x4) (raw_tot >> 2) else raw_tot);
                    const p: QsCopySliceParams = .{
                        .total = tot_b,
                        .ndim = @intCast(nd_u),
                        .axis = @intCast(ax_u),
                        .axis_offset = ax_off_b,
                        .in_shape = st.shape,
                        .in_strides = st.strides,
                        .out_strides = ot.strides,
                    };
                    ax_off_b += @intCast(st.shape[ax_u]);
                    if (tot_b == 0) continue;
                    if (use_u16x4) {
                        if (cur_mode != 2) {
                            if (pso_v4 == null) pso_v4 = try getElemPso(ctx.dev, &ctx.pipelines, "qs_copy_into_slice_u16x4");
                            enc.setPipeline(pso_v4.?);
                            cur_mode = 2;
                        }
                    } else {
                        if (cur_mode != 1) {
                            if (pso_scalar == null) pso_scalar = try getElemPso(ctx.dev, &ctx.pipelines, nm);
                            enc.setPipeline(pso_scalar.?);
                            cur_mode = 1;
                        }
                    }
                    try enc.setTensorReadOnly(st, 0);
                    try enc.setTensor(ot, 1);
                    try enc.setValue(QsCopySliceParams, &p, 2);
                    try enc.dispatchThreads(.{ p.total, 1, 1 }, .{ @min(p.total, 256), 1, 1 });
                }
            }
        };
        encodeOp(in_boxes[0..n_in], &.{out}, RunnerBatch.run, .{ in_tensors[0..n_in], out.tensor, nd, ax, is_u16, out_inner_contig, fn_name }) catch {
            return -1;
        };
        assignRetained(res, out);
        return 0;
    }

    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, st: ext.Tensor, ot: ext.Tensor, p: QsCopySliceParams, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(st, 0);
            try enc.setTensor(ot, 1);
            try enc.setValue(QsCopySliceParams, &p, 2);
            try enc.dispatchThreads(.{ p.total, 1, 1 }, .{ @min(p.total, 256), 1, 1 });
        }
    };

    const is_u16_fb = (out_dt.byteSize() == 2);
    const out_inner_contig_fb = (out.tensor.strides[nd - 1] == 1);
    var ax_off: u32 = 0;
    for (vec.items.items) |a| {
        const b_raw = boxFromArr(a).?;
        var b_owned: ?*ArrayBox = null;
        defer if (b_owned) |bo| bo.release();
        const b = if (b_raw.tensor.dtype == out_dt)
            b_raw
        else blk: {
            const c = castBox(b_raw, out_dt) catch return -1;
            b_owned = c;
            break :blk c;
        };
        const raw_tot = b.tensor.elemCount();
        const use_u16x4 = is_u16_fb and
            out_inner_contig_fb and
            b.tensor.strides[nd - 1] == 1 and
            b.tensor.shape[nd - 1] >= 4 and
            (@as(u32, @intCast(b.tensor.shape[nd - 1])) & 3) == 0 and
            (ax != nd - 1 or (ax_off & 3) == 0);
        const tot: u32 = std.math.cast(u32, if (use_u16x4) (raw_tot >> 2) else raw_tot) orelse {
            return -1;
        };
        if (tot > 0) {
            const params: QsCopySliceParams = .{
                .total = tot,
                .ndim = @intCast(nd),
                .axis = @intCast(ax),
                .axis_offset = ax_off,
                .in_shape = b.tensor.shape,
                .in_strides = b.tensor.strides,
                .out_strides = out.tensor.strides,
            };
            const eff_fn: [:0]const u8 = if (use_u16x4) "qs_copy_into_slice_u16x4" else fn_name;
            encodeOp(&.{b}, &.{out}, Runner.run, .{ b.tensor, out.tensor, params, eff_fn }) catch {
                return -1;
            };
        }
        ax_off += @intCast(b.tensor.shape[ax]);
    }
    assignRetained(res, out);
    return 0;
}

pub fn mlx_stack_axis(res: *mlx_array, arrays: mlx_vector_array, axis: c_int, s: mlx_stream) callconv(.c) c_int {
    const vec: *VecArrayBox = @ptrCast(@alignCast(arrays.ctx orelse return -1));
    if (vec.items.items.len == 0) return -1;
    const expanded = mlx_vector_array_new();
    if (expanded.ctx == null) return -1;
    defer _ = mlx_vector_array_free(expanded);
    for (vec.items.items) |a| {
        var e = mlx_array_new();
        defer _ = mlx_array_free(e);
        if (mlx_expand_dims(&e, a, axis, s) != 0) return -1;
        if (mlx_vector_array_append_value(expanded, e) != 0) return -1;
    }
    return mlx_concatenate_axis(res, expanded, axis, s);
}

pub fn mlx_split(res: *mlx_vector_array, a: mlx_array, num_splits: c_int, axis: c_int, s: mlx_stream) callconv(.c) c_int {
    const src = boxFromArr(a) orelse return -1;
    if (src.storage == .empty or num_splits <= 0) return -1;
    const nd: usize = src.tensor.ndim;
    const ax = normAxis(axis, nd) orelse return -1;
    const dim = src.tensor.shape[ax];
    if (@rem(dim, num_splits) != 0) return -1;
    const chunk: c_int = @divExact(dim, num_splits);

    const out_vec = mlx_vector_array_new();
    if (out_vec.ctx == null) return -1;

    var starts: [ext.types.MAX_DIMS]c_int = @splat(0);
    var stops: [ext.types.MAX_DIMS]c_int = @splat(0);
    var steps: [ext.types.MAX_DIMS]c_int = @splat(1);
    for (0..nd) |d| stops[d] = @intCast(src.tensor.shape[d]);

    var i: c_int = 0;
    while (i < num_splits) : (i += 1) {
        starts[ax] = i * chunk;
        stops[ax] = (i + 1) * chunk;
        var part = mlx_array_new();
        defer _ = mlx_array_free(part);
        if (mlx_slice(&part, a, &starts, nd, &stops, nd, &steps, nd, s) != 0) {
            _ = mlx_vector_array_free(out_vec);
            return -1;
        }
        if (mlx_vector_array_append_value(out_vec, part) != 0) {
            _ = mlx_vector_array_free(out_vec);
            return -1;
        }
    }
    if (res.ctx != null) _ = mlx_vector_array_free(res.*);
    res.* = out_vec;
    return 0;
}

pub fn mlx_tile(res: *mlx_array, arr: mlx_array, reps: ?[*]const c_int, reps_num: usize, _: mlx_stream) callconv(.c) c_int {
    const src = boxFromArr(arr) orelse return -1;
    if (src.storage == .empty or reps_num > ext.types.MAX_DIMS) return -1;
    const out_nd: usize = @max(@as(usize, src.tensor.ndim), reps_num);
    if (out_nd == 0) return mlx_copy(res, arr, mlx_default_gpu_stream_new());
    if (out_nd > ext.types.MAX_DIMS) return -1;

    var out_dims: [ext.types.MAX_DIMS]i32 = @splat(1);
    var in_dims: [ext.types.MAX_DIMS]i32 = @splat(1);
    var in_strides: [ext.types.MAX_DIMS]i64 = @splat(0);
    const rp = if (reps_num > 0) (reps orelse return -1) else null;

    for (0..out_nd) |d| {
        const rep: i32 = if (d + reps_num >= out_nd) @intCast(rp.?[d + reps_num - out_nd]) else 1;
        if (rep < 0) return -1;
        const id: i32 = if (d + src.tensor.ndim >= out_nd) src.tensor.shape[d + src.tensor.ndim - out_nd] else 1;
        const ist: i64 = if (d + src.tensor.ndim >= out_nd) src.tensor.strides[d + src.tensor.ndim - out_nd] else 0;
        in_dims[d] = id;
        in_strides[d] = ist;
        out_dims[d] = std.math.mul(i32, id, rep) catch return -1;
    }

    const out = allocOutputBox(out_dims[0..out_nd], src.tensor.dtype) catch return -1;
    defer out.release();
    const total: u32 = std.math.cast(u32, out.tensor.elemCount()) orelse {
        return -1;
    };
    if (total == 0) {
        assignRetained(res, out);
        return 0;
    }

    // Fast path: 128-bit coalesced `qs_tile_vec16` when last axis is contiguous and 16-byte aligned
    // across input inner width, offsets, and outer strides (supports `rep[last] >= 1`, e.g. `hcExpand`
    // `[1, S, 2048] -> [1, S, 8192]` with `reps=[1, 1, 4]`; 0-ULP raw byte copy).
    const elem_bytes: usize = src.tensor.dtype.byteSize();
    if (out_nd >= 1 and elem_bytes > 0) blk_v16: {
        const last = out_nd - 1;
        if (in_strides[last] != 1) break :blk_v16;
        if ((src.tensor.byte_offset & 15) != 0 or (out.tensor.byte_offset & 15) != 0) break :blk_v16;
        const in_inner_elems: usize = @intCast(in_dims[last]);
        const out_inner_elems: usize = @intCast(out_dims[last]);
        const in_inner_bytes: usize = std.math.mul(usize, in_inner_elems, elem_bytes) catch break :blk_v16;
        const out_inner_bytes: usize = std.math.mul(usize, out_inner_elems, elem_bytes) catch break :blk_v16;
        if (in_inner_bytes == 0 or (in_inner_bytes & 15) != 0) break :blk_v16;
        if (out_inner_bytes == 0 or (out_inner_bytes & 15) != 0) break :blk_v16;
        const in_inner_v4: u32 = std.math.cast(u32, in_inner_bytes >> 4) orelse break :blk_v16;
        const out_inner_v4: u32 = std.math.cast(u32, out_inner_bytes >> 4) orelse break :blk_v16;
        const outer_rows: u32 = std.math.cast(u32, out.tensor.elemCount() / out_inner_elems) orelse break :blk_v16;
        if (outer_rows == 0) break :blk_v16;
        var strides_v4: [8]i64 = @splat(0);
        const eb_i64: i64 = @intCast(elem_bytes);
        for (0..last) |d| {
            const sb = std.math.mul(i64, in_strides[d], eb_i64) catch break :blk_v16;
            if (@rem(sb, 16) != 0) break :blk_v16;
            strides_v4[d] = @divExact(sb, 16);
        }
        var out_outer: [8]i32 = @splat(1);
        var in_outer: [8]i32 = @splat(1);
        for (0..last) |d| {
            out_outer[d] = out_dims[d];
            in_outer[d] = in_dims[d];
        }
        const v16_params: QsTileVec16Params = .{
            .out_inner_v4 = out_inner_v4,
            .outer_rows = outer_rows,
            .outer_ndim = @intCast(last),
            .in_inner_v4 = in_inner_v4,
            .out_shape = out_outer,
            .in_shape = in_outer,
            .in_strides_v4 = strides_v4,
        };
        const V16Runner = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, st: ext.Tensor, dt: ext.Tensor, p: QsTileVec16Params) ext.Error!void {
                const pso = try getElemPso(ctx.dev, &ctx.pipelines, "qs_tile_vec16");
                enc.setPipeline(pso);
                try enc.setTensorReadOnly(st, 0);
                try enc.setTensor(dt, 1);
                try enc.setValue(QsTileVec16Params, &p, 2);
                const tg_x: u32 = @min(p.out_inner_v4, 256);
                const tg_y: u32 = @min(p.outer_rows, @max(@as(u32, 1), 256 / tg_x));
                try enc.dispatchThreads(.{ p.out_inner_v4, p.outer_rows, 1 }, .{ tg_x, tg_y, 1 });
            }
        };
        encodeOp(&.{src}, &.{out}, V16Runner.run, .{ src.tensor, out.tensor, v16_params }) catch {
            return -1;
        };
        assignRetained(res, out);
        return 0;
    }

    const fn_name: [:0]const u8 = switch (src.tensor.dtype.byteSize()) {
        1 => "qs_tile_general_u8",
        2 => "qs_tile_general_u16",
        4 => "qs_tile_general_u32",
        8 => "qs_tile_general_u64",
        else => {
            return -1;
        },
    };
    const params: QsTileGeneralParams = .{
        .total = total,
        .ndim = @intCast(out_nd),
        .out_shape = out_dims,
        .in_shape = in_dims,
        .in_strides = in_strides,
    };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, st: ext.Tensor, dt: ext.Tensor, p: QsTileGeneralParams, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(st, 0);
            try enc.setTensor(dt, 1);
            try enc.setValue(QsTileGeneralParams, &p, 2);
            try enc.dispatchThreads(.{ p.total, 1, 1 }, .{ @min(p.total, 256), 1, 1 });
        }
    };
    encodeOp(&.{src}, &.{out}, Runner.run, .{ src.tensor, out.tensor, params, fn_name }) catch {
        return -1;
    };
    assignRetained(res, out);
    return 0;
}

pub fn mlx_repeat_axis(res: *mlx_array, arr: mlx_array, repeats: c_int, axis: c_int, s: mlx_stream) callconv(.c) c_int {
    const src = boxFromArr(arr) orelse return -1;
    if (src.storage == .empty or repeats < 0) return -1;
    const nd: usize = src.tensor.ndim;
    const ax = normAxis(axis, nd) orelse return -1;
    var exp_arr = mlx_array_new();
    defer _ = mlx_array_free(exp_arr);
    if (mlx_expand_dims(&exp_arr, arr, @intCast(ax + 1), s) != 0) return -1;
    var b_shape: [ext.types.MAX_DIMS]c_int = @splat(0);
    for (0..nd + 1) |i| {
        if (i <= ax) b_shape[i] = @intCast(src.tensor.shape[i]) else if (i == ax + 1) b_shape[i] = repeats else b_shape[i] = @intCast(src.tensor.shape[i - 1]);
    }
    var bcast = mlx_array_new();
    defer _ = mlx_array_free(bcast);
    if (mlx_broadcast_to(&bcast, exp_arr, &b_shape, nd + 1, s) != 0) return -1;
    var out_shape: [ext.types.MAX_DIMS]c_int = @splat(0);
    for (0..nd) |i| out_shape[i] = @intCast(src.tensor.shape[i]);
    out_shape[ax] *= repeats;
    return mlx_reshape(res, bcast, &out_shape, nd, s);
}

fn fillBoxConstant(out: *ArrayBox, val_f64: f64, raw_bits_opt: ?u64) ext.Error!void {
    const total: u32 = std.math.cast(u32, out.tensor.elemCount()) orelse return ext.Error.InvalidShape;
    if (total == 0) return;
    const dt = out.tensor.dtype;
    const bits: u64 = raw_bits_opt orelse switch (dt) {
        .bool_ => if (val_f64 != 0.0) 1 else 0,
        .uint8 => safeFloatToInt(u8, val_f64),
        .int8 => @as(u8, @bitCast(safeFloatToInt(i8, val_f64))),
        .uint16 => safeFloatToInt(u16, val_f64),
        .int16 => @as(u16, @bitCast(safeFloatToInt(i16, val_f64))),
        .float16 => @as(u16, @bitCast(@as(f16, @floatCast(val_f64)))),
        .bfloat16 => ext.f32ToBf16(@floatCast(val_f64)),
        .uint32 => safeFloatToInt(u32, val_f64),
        .int32 => @as(u32, @bitCast(safeFloatToInt(i32, val_f64))),
        .float32 => @as(u32, @bitCast(@as(f32, @floatCast(val_f64)))),
        .uint64 => safeFloatToInt(u64, val_f64),
        .int64 => @bitCast(safeFloatToInt(i64, val_f64)),
    };

    // Vectorized 128-bit x4 (64 B/thread) or 64-bit fill fast path whenever contiguous.
    const nb = out.tensor.nbytes();
    const elem_bs = dt.byteSize();
    if (out.tensor.mtl_buf != null and out.tensor.isRowContiguous() and
        nb >= 64 and (nb & 7) == 0 and (out.tensor.byte_offset & 7) == 0)
    {
        const pat64: u64 = switch (elem_bs) {
            1 => (bits & 0xFF) * 0x0101_0101_0101_0101,
            2 => (bits & 0xFFFF) * 0x0001_0001_0001_0001,
            4 => (bits & 0xFFFF_FFFF) | ((bits & 0xFFFF_FFFF) << 32),
            8 => bits,
            else => return ext.Error.InvalidDType,
        };
        if (nb >= 256 and (nb & 15) == 0 and (out.tensor.byte_offset & 15) == 0) {
            if (std.math.cast(u32, nb >> 4)) |cnt16| {
                const params128: QsFill64Params = .{ .count = cnt16, .val_u64 = pat64 };
                const Runner128 = struct {
                    fn run(ctx: *root.Context, enc: *ext.Encoder, ot: ext.Tensor, p: QsFill64Params) ext.Error!void {
                        const pso = try getElemPso(ctx.dev, &ctx.pipelines, "qs_fill_u128x4");
                        enc.setPipeline(pso);
                        try enc.setTensor(ot, 0);
                        try enc.setValue(QsFill64Params, &p, 1);
                        const n_thr = (p.count - 1) / 4 + 1;
                        try enc.dispatchThreads(.{ n_thr, 1, 1 }, .{ @min(n_thr, 256), 1, 1 });
                    }
                };
                try encodeOp(&.{}, &.{out}, Runner128.run, .{ out.tensor, params128 });
                return;
            }
        }
        if (std.math.cast(u32, nb >> 3)) |cnt64| {
            const params64: QsFill64Params = .{ .count = cnt64, .val_u64 = pat64 };
            const Runner64 = struct {
                fn run(ctx: *root.Context, enc: *ext.Encoder, ot: ext.Tensor, p: QsFill64Params) ext.Error!void {
                    const pso = try getElemPso(ctx.dev, &ctx.pipelines, "qs_fill_u64");
                    enc.setPipeline(pso);
                    try enc.setTensor(ot, 0);
                    try enc.setValue(QsFill64Params, &p, 1);
                    try enc.dispatchThreads(.{ p.count, 1, 1 }, .{ @min(p.count, 256), 1, 1 });
                }
            };
            try encodeOp(&.{}, &.{out}, Runner64.run, .{ out.tensor, params64 });
            return;
        }
    }

    if (raw_bits_opt == null and (dt == .bfloat16 or dt == .float32 or dt == .int32 or dt == .uint32)) {
        const Runner = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, ot: ext.Tensor, v: f32) ext.Error!void {
                return ext.ops.fillAny(ctx.dev, &ctx.pipelines, enc, ot, v);
            }
        };
        try encodeOp(&.{}, &.{out}, Runner.run, .{ out.tensor, @as(f32, @floatCast(val_f64)) });
        return;
    }

    const fn_name: [:0]const u8 = switch (elem_bs) {
        1 => "qs_fill_u8",
        2 => "qs_fill_u16",
        4 => {
            const RunnerU32 = struct {
                fn run(ctx: *root.Context, enc: *ext.Encoder, ot: ext.Tensor, u: u32) ext.Error!void {
                    var t = ot;
                    t.dtype = .uint32;
                    return ext.ops.fillU32(ctx.dev, &ctx.pipelines, enc, t, u);
                }
            };
            try encodeOp(&.{}, &.{out}, RunnerU32.run, .{ out.tensor, @as(u32, @truncate(bits)) });
            return;
        },
        8 => "qs_fill_u64",
        else => return ext.Error.InvalidDType,
    };
    const params: QsFill64Params = .{ .count = total, .val_u64 = bits };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, ot: ext.Tensor, p: QsFill64Params, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensor(ot, 0);
            try enc.setValue(QsFill64Params, &p, 1);
            try enc.dispatchThreads(.{ p.count, 1, 1 }, .{ @min(p.count, 256), 1, 1 });
        }
    };
    try encodeOp(&.{}, &.{out}, Runner.run, .{ out.tensor, params, fn_name });
}

/// Allocate an uninitialized pooled array with zero GPU fill dispatch.
/// Callers MUST overwrite every read element before exposing slices to consumers
/// (e.g. KV cache growth where `[0..stored]` is copied immediately and `[stored..cap]` is never read).
pub fn mlx_empty(res: *mlx_array, shape: ?[*]const c_int, shape_num: usize, dtype: mlx_dtype, s: mlx_stream) callconv(.c) c_int {
    const scope = ScopedOpStream.enter(s);
    defer scope.exit();
    if (shape_num > ext.types.MAX_DIMS) return -1;
    const dt = toQsDType(dtype) catch return -1;
    if (shape_num == 0) {
        const zero_bytes: [8]u8 = @splat(0);
        const scalar_arr = mlx_array_new_data(&zero_bytes, shape, 0, dtype);
        if (scalar_arr.ctx == null) return -1;
        assignResult(res, boxFromArr(scalar_arr).?);
        return 0;
    }
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    const sp = shape orelse return -1;
    for (0..shape_num) |i| {
        if (sp[i] < 0) return -1;
        dims[i] = @intCast(sp[i]);
    }
    const out = allocOutputBox(dims[0..shape_num], dt) catch return -1;
    assignResult(res, out);
    return 0;
}

pub fn mlx_zeros(res: *mlx_array, shape: ?[*]const c_int, shape_num: usize, dtype: mlx_dtype, s: mlx_stream) callconv(.c) c_int {
    const scope = ScopedOpStream.enter(s);
    defer scope.exit();
    if (shape_num > ext.types.MAX_DIMS) return -1;
    const dt = toQsDType(dtype) catch return -1;
    // Fast path for 0-d scalar zero (e.g. `materializedOwnedCopy`): use TinyConstRing / const_arena
    // with zero GPU fill dispatch and zero RAW barrier on the consumer.
    if (shape_num == 0) {
        const zero_bytes: [8]u8 = @splat(0);
        const scalar_arr = mlx_array_new_data(&zero_bytes, shape, 0, dtype);
        if (scalar_arr.ctx == null) return -1;
        assignResult(res, boxFromArr(scalar_arr).?);
        return 0;
    }
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    const sp = shape orelse return -1;
    for (0..shape_num) |i| dims[i] = @intCast(sp[i]);
    const out = allocOutputBox(dims[0..shape_num], dt) catch return -1;
    fillBoxConstant(out, 0.0, 0) catch {
        out.release();
        return -1;
    };
    assignResult(res, out);
    return 0;
}

pub fn mlx_ones(res: *mlx_array, shape: ?[*]const c_int, shape_num: usize, dtype: mlx_dtype, s: mlx_stream) callconv(.c) c_int {
    const scope = ScopedOpStream.enter(s);
    defer scope.exit();
    if (shape_num > ext.types.MAX_DIMS) return -1;
    const dt = toQsDType(dtype) catch return -1;
    if (shape_num == 0) {
        var one_bytes: [8]u8 = @splat(0);
        switch (dt) {
            .bool_, .uint8, .int8 => one_bytes[0] = 1,
            .uint16, .int16 => std.mem.writeInt(u16, one_bytes[0..2], 1, .little),
            .float16 => std.mem.writeInt(u16, one_bytes[0..2], @bitCast(@as(f16, 1.0)), .little),
            .bfloat16 => std.mem.writeInt(u16, one_bytes[0..2], ext.f32ToBf16(1.0), .little),
            .uint32, .int32 => std.mem.writeInt(u32, one_bytes[0..4], 1, .little),
            .float32 => std.mem.writeInt(u32, one_bytes[0..4], @bitCast(@as(f32, 1.0)), .little),
            .uint64, .int64 => std.mem.writeInt(u64, one_bytes[0..8], 1, .little),
        }
        const scalar_arr = mlx_array_new_data(&one_bytes, shape, 0, dtype);
        if (scalar_arr.ctx == null) return -1;
        assignResult(res, boxFromArr(scalar_arr).?);
        return 0;
    }
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    const sp = shape orelse return -1;
    for (0..shape_num) |i| dims[i] = @intCast(sp[i]);
    const out = allocOutputBox(dims[0..shape_num], dt) catch return -1;
    fillBoxConstant(out, 1.0, null) catch {
        out.release();
        return -1;
    };
    assignResult(res, out);
    return 0;
}

fn isDynamicInRecordOnlySession(vb: *ArrayBox, sess: *const ActiveSession) bool {
    const rb = vb.rootBox();
    const in_cap_arena = if (sess.arena) |ar| (rb.tensor.mtl_buf == ar.buf.raw) else false;
    return in_cap_arena or rb.tensor.patch_id != null or rb.hasAnyWriteEpoch();
}

/// Convert a 1-element scalar `ArrayBox` to raw target-dtype bits on CPU without launching a GPU
/// `castBox` dispatch (eliminates stale GPU memory reads inside `NativeDirectSession` and avoids
/// spurious `non_recordable` aborts inside `NativeGraph`).
fn readScalarBitsAsDType(vb: *ArrayBox, target_dt: ext.DType) ext.Error!u64 {
    if (vb.storage == .empty or vb.tensor.elemCount() != 1) return ext.Error.InvalidShape;
    ensureHostReadable(vb);
    const p = vb.tensor.host_ptr orelse return ext.Error.InvalidShape;
    const src_dt = vb.tensor.dtype;
    if (src_dt == target_dt) {
        var raw_bits: u64 = 0;
        const bs = target_dt.byteSize();
        for (0..bs) |i| raw_bits |= @as(u64, p[i]) << @intCast(i * 8);
        return raw_bits;
    }
    if (!isFloatDType(src_dt) and !isFloatDType(target_dt)) {
        const is_signed_src = (src_dt == .int8 or src_dt == .int16 or src_dt == .int32 or src_dt == .int64);
        if (is_signed_src) {
            const sv: i64 = switch (src_dt) {
                .int8 => @as(i8, @bitCast(p[0])),
                .int16 => std.mem.readInt(i16, p[0..2], .little),
                .int32 => std.mem.readInt(i32, p[0..4], .little),
                .int64 => std.mem.readInt(i64, p[0..8], .little),
                else => unreachable,
            };
            return switch (target_dt) {
                .bool_ => if (sv != 0) 1 else 0,
                .uint8 => @as(u8, @truncate(@as(u64, @bitCast(sv)))),
                .int8 => @as(u8, @bitCast(@as(i8, @truncate(sv)))),
                .uint16 => @as(u16, @truncate(@as(u64, @bitCast(sv)))),
                .int16 => @as(u16, @bitCast(@as(i16, @truncate(sv)))),
                .uint32 => @as(u32, @truncate(@as(u64, @bitCast(sv)))),
                .int32 => @as(u32, @bitCast(@as(i32, @truncate(sv)))),
                .uint64 => @as(u64, @bitCast(sv)),
                .int64 => @as(u64, @bitCast(sv)),
                else => unreachable,
            };
        } else {
            const uv: u64 = switch (src_dt) {
                .bool_ => if (p[0] != 0) 1 else 0,
                .uint8 => p[0],
                .uint16 => std.mem.readInt(u16, p[0..2], .little),
                .uint32 => std.mem.readInt(u32, p[0..4], .little),
                .uint64 => std.mem.readInt(u64, p[0..8], .little),
                else => unreachable,
            };
            return switch (target_dt) {
                .bool_ => if (uv != 0) 1 else 0,
                .uint8 => @as(u8, @truncate(uv)),
                .int8 => @as(u8, @truncate(uv)),
                .uint16 => @as(u16, @truncate(uv)),
                .int16 => @as(u16, @truncate(uv)),
                .uint32 => @as(u32, @truncate(uv)),
                .int32 => @as(u32, @truncate(uv)),
                .uint64 => uv,
                .int64 => uv,
                else => unreachable,
            };
        }
    }
    const vf: f64 = switch (src_dt) {
        .bool_ => if (p[0] != 0) 1.0 else 0.0,
        .uint8 => @floatFromInt(p[0]),
        .int8 => @floatFromInt(@as(i8, @bitCast(p[0]))),
        .uint16 => @floatFromInt(std.mem.readInt(u16, p[0..2], .little)),
        .int16 => @floatFromInt(std.mem.readInt(i16, p[0..2], .little)),
        .uint32 => @floatFromInt(std.mem.readInt(u32, p[0..4], .little)),
        .int32 => @floatFromInt(std.mem.readInt(i32, p[0..4], .little)),
        .uint64 => @floatFromInt(std.mem.readInt(u64, p[0..8], .little)),
        .int64 => @floatFromInt(std.mem.readInt(i64, p[0..8], .little)),
        .float16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, p[0..2], .little)))),
        .bfloat16 => @floatCast(ext.bf16ToF32(std.mem.readInt(u16, p[0..2], .little))),
        .float32 => @floatCast(@as(f32, @bitCast(std.mem.readInt(u32, p[0..4], .little)))),
    };
    return switch (target_dt) {
        .bool_ => if (vf != 0.0) 1 else 0,
        .uint8 => if (std.math.isFinite(vf)) safeFloatToInt(u8, vf) else 0,
        .int8 => if (std.math.isFinite(vf)) @as(u8, @bitCast(safeFloatToInt(i8, vf))) else 0,
        .uint16 => if (std.math.isFinite(vf)) safeFloatToInt(u16, vf) else 0,
        .int16 => if (std.math.isFinite(vf)) @as(u16, @bitCast(safeFloatToInt(i16, vf))) else 0,
        .float16 => @as(u16, @bitCast(@as(f16, @floatCast(vf)))),
        .bfloat16 => ext.f32ToBf16(@floatCast(vf)),
        .uint32 => if (std.math.isFinite(vf)) safeFloatToInt(u32, vf) else 0,
        .int32 => if (std.math.isFinite(vf)) @as(u32, @bitCast(safeFloatToInt(i32, vf))) else 0,
        .float32 => @as(u32, @bitCast(@as(f32, @floatCast(vf)))),
        .uint64 => if (std.math.isFinite(vf)) safeFloatToInt(u64, vf) else 0,
        .int64 => if (std.math.isFinite(vf)) @as(u64, @bitCast(safeFloatToInt(i64, vf))) else 0,
    };
}

pub fn mlx_full(res: *mlx_array, shape: ?[*]const c_int, shape_num: usize, val: mlx_array, dtype: mlx_dtype, s: mlx_stream) callconv(.c) c_int {
    const scope = ScopedOpStream.enter(s);
    defer scope.exit();
    const vb = boxFromArr(val) orelse return -1;
    if (vb.storage == .empty or shape_num > ext.types.MAX_DIMS) return -1;
    const dt = toQsDType(dtype) catch return -1;
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    if (shape_num > 0) {
        const sp = shape orelse return -1;
        for (0..shape_num) |i| dims[i] = @intCast(sp[i]);
    }
    const can_cpu_scalar = (vb.tensor.elemCount() == 1 and vb.tensor.host_ptr != null and
        !(if (tls_session) |sess| (sess.record_only and isDynamicInRecordOnlySession(vb, sess)) else false));
    if (can_cpu_scalar) {
        const bits = readScalarBitsAsDType(vb, dt) catch return -1;
        const out = allocOutputBox(dims[0..shape_num], dt) catch return -1;
        fillBoxConstant(out, 0.0, bits) catch {
            out.release();
            return -1;
        };
        assignResult(res, out);
        return 0;
    }
    // Non-scalar or GPU-dynamic scalar val: cast on GPU then broadcast + copy (100% recordable).
    const v_cast = castBox(vb, dt) catch return -1;
    defer v_cast.release();
    var bcast = mlx_array_new();
    defer _ = mlx_array_free(bcast);
    if (mlx_broadcast_to(&bcast, arrFromBox(v_cast), shape, shape_num, mlx_default_gpu_stream_new()) != 0) return -1;
    return mlx_copy(res, bcast, mlx_default_gpu_stream_new());
}

pub fn mlx_arange(res: *mlx_array, start: f64, stop: f64, step: f64, dtype: mlx_dtype, _: mlx_stream) callconv(.c) c_int {
    if (!std.math.isFinite(start) or !std.math.isFinite(stop) or !std.math.isFinite(step) or step == 0.0) return -1;
    const dt = toQsDType(dtype) catch return -1;
    const diff = (stop - start) / step;
    if (!std.math.isFinite(diff)) return -1;
    const n_i64: i64 = if (diff <= 0.0) 0 else safeFloatToInt(i64, @ceil(diff));
    const count: u32 = std.math.cast(u32, n_i64) orelse return -1;
    const dims = [_]i32{@intCast(count)};
    const out = allocOutputBox(&dims, dt) catch return -1;
    if (count == 0) {
        assignResult(res, out);
        return 0;
    }
    const fn_name: [:0]const u8 = switch (dt) {
        .float32 => "qs_arange_f32",
        .bfloat16 => "qs_arange_bf16",
        .float16 => "qs_arange_f16",
        .int32 => "qs_arange_i32",
        .uint32 => "qs_arange_u32",
        else => {
            out.release();
            return -1;
        },
    };
    const params: QsArangeParams = .{
        .count = count,
        .start = @floatCast(start),
        .step = @floatCast(step),
        .start_i = if (dt == .int32 or dt == .uint32) safeFloatToInt(i64, start) else 0,
        .step_i = if (dt == .int32 or dt == .uint32) safeFloatToInt(i64, step) else 1,
    };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, ot: ext.Tensor, p: QsArangeParams, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensor(ot, 0);
            try enc.setValue(QsArangeParams, &p, 1);
            try enc.dispatchThreads(.{ p.count, 1, 1 }, .{ @min(p.count, 256), 1, 1 });
        }
    };
    encodeOp(&.{}, &.{out}, Runner.run, .{ out.tensor, params, fn_name }) catch {
        out.release();
        return -1;
    };
    assignResult(res, out);
    return 0;
}

pub fn mlx_pad(
    res: *mlx_array,
    a: mlx_array,
    axes: ?[*]const c_int,
    axes_num: usize,
    low_pad: ?[*]const c_int,
    low_pad_num: usize,
    high_pad: ?[*]const c_int,
    high_pad_num: usize,
    pad_value: mlx_array,
    mode: ?[*:0]const u8,
    _: mlx_stream,
) callconv(.c) c_int {
    const src = boxFromArr(a) orelse return -1;
    if (src.storage == .empty) return -1;
    const nd: usize = src.tensor.ndim;
    if (axes_num != low_pad_num or axes_num != high_pad_num or axes_num > nd) return -1;

    var mode_id: u32 = 0;
    if (mode) |m| {
        const ms = std.mem.span(m);
        if (std.mem.eql(u8, ms, "edge")) mode_id = 1 else if (!std.mem.eql(u8, ms, "constant")) return -1;
    }

    var out_dims = src.tensor.shape;
    var low_arr: [ext.types.MAX_DIMS]i32 = @splat(0);
    if (axes_num > 0) {
        const ap = axes orelse return -1;
        const lp = low_pad orelse return -1;
        const hp = high_pad orelse return -1;
        for (0..axes_num) |i| {
            const ax = normAxis(ap[i], nd) orelse return -1;
            const lo: i32 = @intCast(lp[i]);
            const hi: i32 = @intCast(hp[i]);
            if (lo < 0 or hi < 0) return -1;
            low_arr[ax] = lo;
            out_dims[ax] = src.tensor.shape[ax] + lo + hi;
        }
    }

    var pad_bits: u64 = 0;
    if (boxFromArr(pad_value)) |pvb| {
        if (pvb.storage != .empty) {
            if (pvb.tensor.elemCount() == 1 and pvb.tensor.host_ptr != null) {
                pad_bits = readScalarBitsAsDType(pvb, src.tensor.dtype) catch return -1;
            } else {
                const pv_cast = castBox(pvb, src.tensor.dtype) catch return -1;
                defer pv_cast.release();
                ensureHostReadable(pv_cast);
                if (pv_cast.tensor.host_ptr) |pp| {
                    for (0..src.tensor.dtype.byteSize()) |i| pad_bits |= @as(u64, pp[i]) << @intCast(i * 8);
                }
            }
        }
    }

    const out = allocOutputBox(out_dims[0..nd], src.tensor.dtype) catch return -1;
    defer out.release();
    const total: u32 = std.math.cast(u32, out.tensor.elemCount()) orelse {
        return -1;
    };
    if (total == 0) {
        assignRetained(res, out);
        return 0;
    }

    const fn_name: [:0]const u8 = switch (src.tensor.dtype.byteSize()) {
        1 => "qs_pad_u8",
        2 => "qs_pad_u16",
        4 => "qs_pad_u32",
        8 => "qs_pad_u64",
        else => {
            return -1;
        },
    };
    const params: QsPadParams = .{
        .total = total,
        .ndim = @intCast(nd),
        .mode = mode_id,
        .pad_bits = pad_bits,
        .out_shape = out_dims,
        .in_shape = src.tensor.shape,
        .low_pad = low_arr,
        .in_strides = src.tensor.strides,
    };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, st: ext.Tensor, dt: ext.Tensor, p: QsPadParams, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(st, 0);
            try enc.setTensor(dt, 1);
            try enc.setValue(QsPadParams, &p, 2);
            try enc.dispatchThreads(.{ p.total, 1, 1 }, .{ @min(p.total, 256), 1, 1 });
        }
    };
    encodeOp(&.{src}, &.{out}, Runner.run, .{ src.tensor, out.tensor, params, fn_name }) catch {
        return -1;
    };
    assignRetained(res, out);
    return 0;
}

pub fn mlx_astype(res: *mlx_array, a: mlx_array, dtype: mlx_dtype, s: mlx_stream) callconv(.c) c_int {
    const scope = ScopedOpStream.enter(s);
    defer scope.exit();
    const ab = boxFromArr(a) orelse return -1;
    if (ab.storage == .empty) return -1;
    const dt = toQsDType(dtype) catch return -1;
    const out = castBox(ab, dt) catch return -1;
    assignResult(res, out);
    return 0;
}

// ── Table-Driven Unary, Binary, Compare, Logical & Where Ops ─────────────────

fn runUnaryOp(res: *mlx_array, a: mlx_array, op: u32, aux_f: f32, aux_i: i32, require_float: bool) c_int {
    const ab_raw = boxFromArr(a) orelse return -1;
    if (ab_raw.storage == .empty) return -1;
    const target_dt: ext.DType = if (require_float and !isFloatDType(ab_raw.tensor.dtype)) .float32 else ab_raw.tensor.dtype;
    const ab = castBox(ab_raw, target_dt) catch return -1;
    defer ab.release();

    const out = allocOutputBox(ab.tensor.shapeSlice(), target_dt) catch return -1;
    defer out.release();
    const total: u32 = std.math.cast(u32, ab.tensor.elemCount()) orelse {
        return -1;
    };
    if (total == 0) {
        assignRetained(res, out);
        return 0;
    }

    const fn_name: [:0]const u8 = switch (target_dt) {
        .bfloat16 => "qs_unary_bf16",
        .float32 => "qs_unary_f32",
        .float16 => "qs_unary_f16",
        .int32 => "qs_unary_i32",
        .uint32 => "qs_unary_u32",
        .bool_ => "qs_unary_bool",
        else => {
            return -1;
        },
    };
    var shp = ab.tensor.shape;
    var str = ab.tensor.strides;
    var nd: u32 = ab.tensor.ndim;
    if (nd == 0) {
        nd = 1;
        shp[0] = 1;
        str[0] = 1;
    }
    const params: QsUnaryParams = .{
        .total = total,
        .ndim = nd,
        .op = op,
        .is_contig = if (ab.tensor.isRowContiguous()) 1 else 0,
        .aux_f = aux_f,
        .aux_i = aux_i,
        .shape = shp,
        .strides = str,
    };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, st: ext.Tensor, dt: ext.Tensor, p: QsUnaryParams, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(st, 0);
            try enc.setTensor(dt, 1);
            try enc.setValue(QsUnaryParams, &p, 2);
            try enc.dispatchThreads(.{ p.total, 1, 1 }, .{ @min(p.total, 256), 1, 1 });
        }
    };
    encodeOp(&.{ab}, &.{out}, Runner.run, .{ ab.tensor, out.tensor, params, fn_name }) catch {
        return -1;
    };
    assignRetained(res, out);
    return 0;
}

fn runUnaryOpOnStream(res: *mlx_array, a: mlx_array, op: u32, p0: f32, p1: i32, force_float: bool, s: mlx_stream) c_int {
    const scope = ScopedOpStream.enter(s);
    defer scope.exit();
    return runUnaryOp(res, a, op, p0, p1, force_float);
}

pub fn mlx_exp(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int { return runUnaryOpOnStream(res, a, 0, 0, 0, true, s); }
pub fn mlx_log(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int { return runUnaryOpOnStream(res, a, 1, 0, 0, true, s); }
pub fn mlx_log1p(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int { return runUnaryOpOnStream(res, a, 2, 0, 0, true, s); }
pub fn mlx_tanh(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int { return runUnaryOpOnStream(res, a, 3, 0, 0, true, s); }
pub fn mlx_abs(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int { return runUnaryOpOnStream(res, a, 4, 0, 0, false, s); }
pub fn mlx_sqrt(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int { return runUnaryOpOnStream(res, a, 5, 0, 0, true, s); }
pub fn mlx_rsqrt(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int { return runUnaryOpOnStream(res, a, 6, 0, 0, true, s); }
pub fn mlx_sign(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int { return runUnaryOpOnStream(res, a, 7, 0, 0, false, s); }
pub fn mlx_negative(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int { return runUnaryOpOnStream(res, a, 8, 0, 0, false, s); }
pub fn mlx_cos(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int { return runUnaryOpOnStream(res, a, 9, 0, 0, true, s); }
pub fn mlx_sin(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int { return runUnaryOpOnStream(res, a, 10, 0, 0, true, s); }
pub fn mlx_square(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int { return runUnaryOpOnStream(res, a, 11, 0, 0, false, s); }
pub fn mlx_floor(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int { return runUnaryOpOnStream(res, a, 12, 0, 0, true, s); }
pub fn mlx_ceil(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int { return runUnaryOpOnStream(res, a, 13, 0, 0, true, s); }
pub fn mlx_log2(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int { return runUnaryOpOnStream(res, a, 16, 0, 0, true, s); }
pub fn mlx_erf(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int { return runUnaryOpOnStream(res, a, 18, 0, 0, true, s); }

pub fn mlx_round(res: *mlx_array, a: mlx_array, decimals: c_int, s: mlx_stream) callconv(.c) c_int {
    const scale: f32 = if (decimals == 0) 1.0 else std.math.pow(f32, 10.0, @floatFromInt(decimals));
    return runUnaryOpOnStream(res, a, 14, scale, @intCast(decimals), true, s);
}

pub fn mlx_logical_not(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const scope = ScopedOpStream.enter(s);
    defer scope.exit();
    const ab_raw = boxFromArr(a) orelse return -1;
    if (ab_raw.storage == .empty) return -1;
    const ab = castBox(ab_raw, .bool_) catch return -1;
    defer ab.release();
    return runUnaryOp(res, arrFromBox(ab), 15, 0, 0, false);
}

pub fn mlx_sigmoid(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const scope = ScopedOpStream.enter(s);
    defer scope.exit();
    const ab = boxFromArr(a) orelse return -1;
    if (ab.storage == .empty) return -1;
    if (ab.tensor.dtype == .bfloat16 or ab.tensor.dtype == .float32) {
        const use_ops = ab.tensor.isRowContiguous() or (ab.tensor.dtype == .bfloat16 and root.types.isMlxMathOrder());
        if (use_ops) {
            const src_box = if (ab.tensor.isRowContiguous()) blk: {
                ab.retain();
                break :blk ab;
            } else (ensureContiguousBox(ab) catch return -1);
            defer src_box.release();
            const out = allocOutputBox(src_box.tensor.shapeSlice(), src_box.tensor.dtype) catch return -1;
            const Runner = struct {
                fn run(ctx: *root.Context, enc: *ext.Encoder, src: ext.Tensor, dst: ext.Tensor) ext.Error!void {
                    return ext.ops.sigmoid(ctx.dev, &ctx.pipelines, enc, src, dst);
                }
            };
            encodeOp(&.{src_box}, &.{out}, Runner.run, .{ src_box.tensor, out.tensor }) catch {
                out.release();
                return -1;
            };
            assignResult(res, out);
            return 0;
        }
    }
    return runUnaryOp(res, a, 17, 0, 0, true);
}

pub fn mlx_isfinite(res: *mlx_array, a: mlx_array, _: mlx_stream) callconv(.c) c_int {
    const ab = boxFromArr(a) orelse return -1;
    if (ab.storage == .empty) return -1;
    const out = allocOutputBox(ab.tensor.shapeSlice(), .bool_) catch return -1;
    defer out.release();
    const total: u32 = std.math.cast(u32, ab.tensor.elemCount()) orelse {
        return -1;
    };
    if (total == 0) {
        assignRetained(res, out);
        return 0;
    }
    if (!isFloatDType(ab.tensor.dtype)) {
        fillBoxConstant(out, 1.0, 1) catch {
            return -1;
        };
        assignRetained(res, out);
        return 0;
    }
    const fn_name: [:0]const u8 = switch (ab.tensor.dtype) {
        .bfloat16 => "qs_isfinite_bf16",
        .float32 => "qs_isfinite_f32",
        .float16 => "qs_isfinite_f16",
        else => unreachable,
    };
    var shp = ab.tensor.shape;
    var str = ab.tensor.strides;
    var nd: u32 = ab.tensor.ndim;
    if (nd == 0) {
        nd = 1;
        shp[0] = 1;
        str[0] = 1;
    }
    const params: QsUnaryParams = .{
        .total = total,
        .ndim = nd,
        .op = 0,
        .is_contig = if (ab.tensor.isRowContiguous()) 1 else 0,
        .shape = shp,
        .strides = str,
    };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, st: ext.Tensor, dt: ext.Tensor, p: QsUnaryParams, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(st, 0);
            try enc.setTensor(dt, 1);
            try enc.setValue(QsUnaryParams, &p, 2);
            try enc.dispatchThreads(.{ p.total, 1, 1 }, .{ @min(p.total, 256), 1, 1 });
        }
    };
    encodeOp(&.{ab}, &.{out}, Runner.run, .{ ab.tensor, out.tensor, params, fn_name }) catch {
        return -1;
    };
    assignRetained(res, out);
    return 0;
}

fn runBinaryOp(res: *mlx_array, a: mlx_array, b: mlx_array, op: u32, force_float: bool) c_int {
    const ab_raw = boxFromArr(a) orelse return -1;
    const bb_raw = boxFromArr(b) orelse return -1;
    if (ab_raw.storage == .empty or bb_raw.storage == .empty) return -1;

    var dt = promoteDType(ab_raw.tensor.dtype, bb_raw.tensor.dtype);
    if (force_float and !isFloatDType(dt)) dt = .float32;
    if (dt == .bool_ or dt == .uint8 or dt == .int8 or dt == .uint16 or dt == .int16) dt = .int32;

    const ab = castBox(ab_raw, dt) catch return -1;
    defer ab.release();
    const bb = castBox(bb_raw, dt) catch return -1;
    defer bb.release();

    const bc = computeBroadcast2(ab.tensor, bb.tensor) catch return -1;
    const out = allocOutputBox(bc.shape[0..bc.ndim], dt) catch return -1;
    defer out.release();
    const total: u32 = std.math.cast(u32, out.tensor.elemCount()) orelse {
        return -1;
    };
    if (total == 0) {
        assignRetained(res, out);
        return 0;
    }

    // Fast path for contiguous BF16 add/mul via qs_ops.metal
    if (bc.is_contig and dt == .bfloat16 and (op == 0 or op == 2)) {
        const RunnerFast = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, at: ext.Tensor, bt: ext.Tensor, ot: ext.Tensor, is_add: bool) ext.Error!void {
                return ext.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, enc, at, bt, ot, if (is_add) .add else .mul);
            }
        };
        encodeOp(&.{ ab, bb }, &.{out}, RunnerFast.run, .{ ab.tensor, bb.tensor, out.tensor, op == 0 }) catch {
            return -1;
        };
        assignRetained(res, out);
        return 0;
    }

    // Fast 128-bit coalesced (8 bfloat16/thread) broadcast/contiguous BF16 binary path (0-ULP bit-exact).
    if (dt == .bfloat16 and bc.ndim >= 1 and (out.tensor.byte_offset & 7) == 0) blk_bv8: {
        const last = bc.ndim - 1;
        const cols_i = bc.shape[last];
        if (cols_i < 8 or (cols_i & 7) != 0) break :blk_bv8;
        const a_sl = bc.a_strides[last];
        const b_sl = bc.b_strides[last];
        if ((a_sl != 0 and a_sl != 1) or (b_sl != 0 and b_sl != 1)) break :blk_bv8;
        if (a_sl == 1) {
            if ((ab.tensor.byte_offset & 7) != 0) break :blk_bv8;
            for (0..last) |d| {
                if (@rem(bc.a_strides[d], 4) != 0) break :blk_bv8;
            }
        }
        if (b_sl == 1) {
            if ((bb.tensor.byte_offset & 7) != 0) break :blk_bv8;
            for (0..last) |d| {
                if (@rem(bc.b_strides[d], 4) != 0) break :blk_bv8;
            }
        }
        const cols_v8: u32 = @intCast(@divExact(cols_i, 8));
        const outer_rows: u32 = total / @as(u32, @intCast(cols_i));
        if (outer_rows == 0) break :blk_bv8;
        var o_shape: [8]i32 = @splat(1);
        var o_ast: [8]i64 = @splat(0);
        var o_bst: [8]i64 = @splat(0);
        for (0..last) |d| {
            o_shape[d] = bc.shape[d];
            o_ast[d] = bc.a_strides[d];
            o_bst[d] = bc.b_strides[d];
        }
        const v8p: QsBinBf16BcastV8Params = .{
            .cols_v8 = cols_v8,
            .outer_rows = outer_rows,
            .outer_ndim = @intCast(last),
            .op = op,
            .a_stride_last = if (a_sl == 1) 1 else 0,
            .b_stride_last = if (b_sl == 1) 1 else 0,
            .shape = o_shape,
            .a_strides = o_ast,
            .b_strides = o_bst,
        };
        const RunnerV8 = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, at: ext.Tensor, bt: ext.Tensor, ot: ext.Tensor, p: QsBinBf16BcastV8Params) ext.Error!void {
                const pso = try getElemPso(ctx.dev, &ctx.pipelines, "qs_bin_bf16_bcast_v8");
                const tg_x: u32 = @min(p.cols_v8, 256);
                const tg_y: u32 = @min(p.outer_rows, @max(@as(u32, 1), 256 / tg_x));
                enc.setPipeline(pso);
                try enc.setTensorReadOnly(at, 0);
                try enc.setTensorReadOnly(bt, 1);
                try enc.setTensor(ot, 2);
                try enc.setValue(QsBinBf16BcastV8Params, &p, 3);
                try enc.dispatchThreads(.{ p.cols_v8, p.outer_rows, 1 }, .{ tg_x, tg_y, 1 });
            }
        };
        encodeOp(&.{ ab, bb }, &.{out}, RunnerV8.run, .{ ab.tensor, bb.tensor, out.tensor, v8p }) catch {
            return -1;
        };
        assignRetained(res, out);
        return 0;
    }

    const fn_name: [:0]const u8 = switch (dt) {
        .bfloat16 => "qs_bin_bf16",
        .float32 => "qs_bin_f32",
        .float16 => "qs_bin_f16",
        .int32 => "qs_bin_i32",
        .uint32 => "qs_bin_u32",
        .int64 => "qs_bin_i64",
        .uint64 => "qs_bin_u64",
        else => {
            return -1;
        },
    };
    var shp = bc.shape;
    var ast = bc.a_strides;
    var bst = bc.b_strides;
    var nd: u32 = @intCast(bc.ndim);
    if (nd == 0) {
        nd = 1;
        shp[0] = 1;
        ast[0] = 0;
        bst[0] = 0;
    }
    const params: QsBinaryParams = .{
        .total = total,
        .ndim = nd,
        .op = op,
        .is_contig = if (bc.is_contig) 1 else 0,
        .shape = shp,
        .a_strides = ast,
        .b_strides = bst,
    };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, at: ext.Tensor, bt: ext.Tensor, ot: ext.Tensor, p: QsBinaryParams, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(at, 0);
            try enc.setTensorReadOnly(bt, 1);
            try enc.setTensor(ot, 2);
            try enc.setValue(QsBinaryParams, &p, 3);
            try enc.dispatchThreads(.{ p.total, 1, 1 }, .{ @min(p.total, 256), 1, 1 });
        }
    };
    encodeOp(&.{ ab, bb }, &.{out}, Runner.run, .{ ab.tensor, bb.tensor, out.tensor, params, fn_name }) catch {
        return -1;
    };
    assignRetained(res, out);
    return 0;
}

fn runBinaryOpOnStream(res: *mlx_array, a: mlx_array, b: mlx_array, op: u32, force_float: bool, s: mlx_stream) c_int {
    const scope = ScopedOpStream.enter(s);
    defer scope.exit();
    return runBinaryOp(res, a, b, op, force_float);
}

pub fn mlx_add(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int { return runBinaryOpOnStream(res, a, b, 0, false, s); }
pub fn mlx_subtract(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int { return runBinaryOpOnStream(res, a, b, 1, false, s); }
pub fn mlx_multiply(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int { return runBinaryOpOnStream(res, a, b, 2, false, s); }
pub fn mlx_divide(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int { return runBinaryOpOnStream(res, a, b, 3, true, s); }
pub fn mlx_floor_divide(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int { return runBinaryOpOnStream(res, a, b, 4, false, s); }
pub fn mlx_maximum(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int { return runBinaryOpOnStream(res, a, b, 5, false, s); }
pub fn mlx_minimum(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int { return runBinaryOpOnStream(res, a, b, 6, false, s); }
pub fn mlx_logaddexp(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int { return runBinaryOpOnStream(res, a, b, 7, true, s); }
pub fn mlx_power(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int { return runBinaryOpOnStream(res, a, b, 8, true, s); }
pub fn mlx_remainder(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int { return runBinaryOpOnStream(res, a, b, 9, false, s); }
pub fn mlx_bitwise_and(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int { return runBinaryOpOnStream(res, a, b, 10, false, s); }
pub fn mlx_bitwise_xor(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int { return runBinaryOpOnStream(res, a, b, 11, false, s); }
pub fn mlx_left_shift(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int { return runBinaryOpOnStream(res, a, b, 12, false, s); }
pub fn mlx_right_shift(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int { return runBinaryOpOnStream(res, a, b, 13, false, s); }

fn runCompareOp(res: *mlx_array, a: mlx_array, b: mlx_array, op: u32) c_int {
    const ab_raw = boxFromArr(a) orelse return -1;
    const bb_raw = boxFromArr(b) orelse return -1;
    if (ab_raw.storage == .empty or bb_raw.storage == .empty) return -1;
    var dt = promoteDType(ab_raw.tensor.dtype, bb_raw.tensor.dtype);
    if (dt == .int8 or dt == .int16 or dt == .uint16) dt = .int32;

    const ab = castBox(ab_raw, dt) catch return -1;
    defer ab.release();
    const bb = castBox(bb_raw, dt) catch return -1;
    defer bb.release();

    const bc = computeBroadcast2(ab.tensor, bb.tensor) catch return -1;
    const out = allocOutputBox(bc.shape[0..bc.ndim], .bool_) catch return -1;
    defer out.release();
    const total: u32 = std.math.cast(u32, out.tensor.elemCount()) orelse {
        return -1;
    };
    if (total == 0) {
        assignRetained(res, out);
        return 0;
    }

    const fn_name: [:0]const u8 = switch (dt) {
        .bfloat16 => "qs_cmp_bf16",
        .float32 => "qs_cmp_f32",
        .float16 => "qs_cmp_f16",
        .int32 => "qs_cmp_i32",
        .uint32 => "qs_cmp_u32",
        .int64 => "qs_cmp_i64",
        .uint64 => "qs_cmp_u64",
        .uint8, .bool_ => "qs_cmp_u8",
        else => {
            return -1;
        },
    };
    var shp = bc.shape;
    var ast = bc.a_strides;
    var bst = bc.b_strides;
    var nd: u32 = @intCast(bc.ndim);
    if (nd == 0) {
        nd = 1;
        shp[0] = 1;
        ast[0] = 0;
        bst[0] = 0;
    }
    const params: QsBinaryParams = .{
        .total = total,
        .ndim = nd,
        .op = op,
        .is_contig = if (bc.is_contig) 1 else 0,
        .shape = shp,
        .a_strides = ast,
        .b_strides = bst,
    };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, at: ext.Tensor, bt: ext.Tensor, ot: ext.Tensor, p: QsBinaryParams, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(at, 0);
            try enc.setTensorReadOnly(bt, 1);
            try enc.setTensor(ot, 2);
            try enc.setValue(QsBinaryParams, &p, 3);
            try enc.dispatchThreads(.{ p.total, 1, 1 }, .{ @min(p.total, 256), 1, 1 });
        }
    };
    encodeOp(&.{ ab, bb }, &.{out}, Runner.run, .{ ab.tensor, bb.tensor, out.tensor, params, fn_name }) catch {
        return -1;
    };
    assignRetained(res, out);
    return 0;
}

pub fn mlx_equal(res: *mlx_array, a: mlx_array, b: mlx_array, _: mlx_stream) callconv(.c) c_int { return runCompareOp(res, a, b, 0); }
pub fn mlx_greater(res: *mlx_array, a: mlx_array, b: mlx_array, _: mlx_stream) callconv(.c) c_int { return runCompareOp(res, a, b, 1); }
pub fn mlx_greater_equal(res: *mlx_array, a: mlx_array, b: mlx_array, _: mlx_stream) callconv(.c) c_int { return runCompareOp(res, a, b, 2); }
pub fn mlx_less(res: *mlx_array, a: mlx_array, b: mlx_array, _: mlx_stream) callconv(.c) c_int { return runCompareOp(res, a, b, 3); }
pub fn mlx_less_equal(res: *mlx_array, a: mlx_array, b: mlx_array, _: mlx_stream) callconv(.c) c_int { return runCompareOp(res, a, b, 4); }

pub fn mlx_array_equal(res: *mlx_array, a: mlx_array, b: mlx_array, equal_nan: bool, s: mlx_stream) callconv(.c) c_int {
    const ab = boxFromArr(a) orelse return -1;
    const bb = boxFromArr(b) orelse return -1;
    if (ab.storage == .empty or bb.storage == .empty) return -1;
    if (ab.tensor.ndim != bb.tensor.ndim or !std.mem.eql(i32, ab.tensor.shapeSlice(), bb.tensor.shapeSlice())) {
        const f_arr = mlx_array_new_bool(false);
        if (f_arr.ctx == null) return -1;
        assignResult(res, boxFromArr(f_arr).?);
        return 0;
    }
    var eq = mlx_array_new();
    defer _ = mlx_array_free(eq);
    if (runCompareOp(&eq, a, b, if (equal_nan) 6 else 0) != 0) return -1;
    return mlx_all(res, eq, false, s);
}

fn runLogicalOp(res: *mlx_array, a: mlx_array, b: mlx_array, op: u32) c_int {
    const ab_raw = boxFromArr(a) orelse return -1;
    const bb_raw = boxFromArr(b) orelse return -1;
    if (ab_raw.storage == .empty or bb_raw.storage == .empty) return -1;
    const ab = castBox(ab_raw, .bool_) catch return -1;
    defer ab.release();
    const bb = castBox(bb_raw, .bool_) catch return -1;
    defer bb.release();
    const bc = computeBroadcast2(ab.tensor, bb.tensor) catch return -1;
    const out = allocOutputBox(bc.shape[0..bc.ndim], .bool_) catch return -1;
    defer out.release();
    const total: u32 = std.math.cast(u32, out.tensor.elemCount()) orelse {
        return -1;
    };
    if (total == 0) {
        assignRetained(res, out);
        return 0;
    }
    var shp = bc.shape;
    var ast = bc.a_strides;
    var bst = bc.b_strides;
    var nd: u32 = @intCast(bc.ndim);
    if (nd == 0) {
        nd = 1;
        shp[0] = 1;
        ast[0] = 0;
        bst[0] = 0;
    }
    const params: QsBinaryParams = .{
        .total = total,
        .ndim = nd,
        .op = op,
        .is_contig = if (bc.is_contig) 1 else 0,
        .shape = shp,
        .a_strides = ast,
        .b_strides = bst,
    };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, at: ext.Tensor, bt: ext.Tensor, ot: ext.Tensor, p: QsBinaryParams) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, "qs_logical_bool");
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(at, 0);
            try enc.setTensorReadOnly(bt, 1);
            try enc.setTensor(ot, 2);
            try enc.setValue(QsBinaryParams, &p, 3);
            try enc.dispatchThreads(.{ p.total, 1, 1 }, .{ @min(p.total, 256), 1, 1 });
        }
    };
    encodeOp(&.{ ab, bb }, &.{out}, Runner.run, .{ ab.tensor, bb.tensor, out.tensor, params }) catch {
        return -1;
    };
    assignRetained(res, out);
    return 0;
}

pub fn mlx_logical_and(res: *mlx_array, a: mlx_array, b: mlx_array, _: mlx_stream) callconv(.c) c_int { return runLogicalOp(res, a, b, 0); }
pub fn mlx_logical_or(res: *mlx_array, a: mlx_array, b: mlx_array, _: mlx_stream) callconv(.c) c_int { return runLogicalOp(res, a, b, 1); }

pub fn mlx_where(res: *mlx_array, condition: mlx_array, x: mlx_array, y: mlx_array, _: mlx_stream) callconv(.c) c_int {
    const cb_raw = boxFromArr(condition) orelse return -1;
    const xb_raw = boxFromArr(x) orelse return -1;
    const yb_raw = boxFromArr(y) orelse return -1;
    if (cb_raw.storage == .empty or xb_raw.storage == .empty or yb_raw.storage == .empty) return -1;

    const dt = promoteDType(xb_raw.tensor.dtype, yb_raw.tensor.dtype);
    const cb = castBox(cb_raw, .bool_) catch return -1;
    defer cb.release();
    const xb = castBox(xb_raw, dt) catch return -1;
    defer xb.release();
    const yb = castBox(yb_raw, dt) catch return -1;
    defer yb.release();

    const out_nd: usize = @max(@as(usize, cb.tensor.ndim), @max(@as(usize, xb.tensor.ndim), @as(usize, yb.tensor.ndim)));
    if (out_nd > ext.types.MAX_DIMS) return -1;
    var out_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    var c_st: [ext.types.MAX_DIMS]i64 = @splat(0);
    var a_st: [ext.types.MAX_DIMS]i64 = @splat(0);
    var b_st: [ext.types.MAX_DIMS]i64 = @splat(0);

    for (0..out_nd) |i| {
        const dc: i32 = if (i + cb.tensor.ndim >= out_nd) cb.tensor.shape[i + cb.tensor.ndim - out_nd] else 1;
        const da: i32 = if (i + xb.tensor.ndim >= out_nd) xb.tensor.shape[i + xb.tensor.ndim - out_nd] else 1;
        const db: i32 = if (i + yb.tensor.ndim >= out_nd) yb.tensor.shape[i + yb.tensor.ndim - out_nd] else 1;
        const od = @max(dc, @max(da, db));
        if ((dc != 1 and dc != od) or (da != 1 and da != od) or (db != 1 and db != od)) return -1;
        out_dims[i] = od;
        c_st[i] = if (i + cb.tensor.ndim >= out_nd and dc == od) cb.tensor.strides[i + cb.tensor.ndim - out_nd] else 0;
        a_st[i] = if (i + xb.tensor.ndim >= out_nd and da == od) xb.tensor.strides[i + xb.tensor.ndim - out_nd] else 0;
        b_st[i] = if (i + yb.tensor.ndim >= out_nd and db == od) yb.tensor.strides[i + yb.tensor.ndim - out_nd] else 0;
    }

    const out = allocOutputBox(out_dims[0..out_nd], dt) catch return -1;
    defer out.release();
    const total: u32 = std.math.cast(u32, out.tensor.elemCount()) orelse {
        return -1;
    };
    if (total == 0) {
        assignRetained(res, out);
        return 0;
    }

    const fn_name: [:0]const u8 = switch (dt.byteSize()) {
        1 => "qs_where_u8",
        2 => "qs_where_u16",
        4 => "qs_where_u32",
        8 => "qs_where_u64",
        else => {
            return -1;
        },
    };
    var nd: u32 = @intCast(out_nd);
    if (nd == 0) {
        nd = 1;
        out_dims[0] = 1;
    }
    const is_contig = (cb.tensor.ndim == out_nd and xb.tensor.ndim == out_nd and yb.tensor.ndim == out_nd and
        cb.tensor.isRowContiguous() and xb.tensor.isRowContiguous() and yb.tensor.isRowContiguous() and
        std.mem.eql(i32, cb.tensor.shapeSlice(), out_dims[0..out_nd]) and
        std.mem.eql(i32, xb.tensor.shapeSlice(), out_dims[0..out_nd]) and
        std.mem.eql(i32, yb.tensor.shapeSlice(), out_dims[0..out_nd]));

    const params: QsWhereParams = .{
        .total = total,
        .ndim = nd,
        .is_contig = if (is_contig) 1 else 0,
        .shape = out_dims,
        .c_strides = c_st,
        .a_strides = a_st,
        .b_strides = b_st,
    };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, ct: ext.Tensor, at: ext.Tensor, bt: ext.Tensor, ot: ext.Tensor, p: QsWhereParams, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(ct, 0);
            try enc.setTensorReadOnly(at, 1);
            try enc.setTensorReadOnly(bt, 2);
            try enc.setTensor(ot, 3);
            try enc.setValue(QsWhereParams, &p, 4);
            try enc.dispatchThreads(.{ p.total, 1, 1 }, .{ @min(p.total, 256), 1, 1 });
        }
    };
    encodeOp(&.{ cb, xb, yb }, &.{out}, Runner.run, .{ cb.tensor, xb.tensor, yb.tensor, out.tensor, params, fn_name }) catch {
        return -1;
    };
    assignRetained(res, out);
    return 0;
}

pub fn mlx_clip(res: *mlx_array, a: mlx_array, a_min: mlx_array, a_max: mlx_array, s: mlx_stream) callconv(.c) c_int {
    var cur = mlx_array_new();
    defer _ = mlx_array_free(cur);
    if (mlx_array_set(&cur, a) != 0) return -1;
    if (boxFromArr(a_min)) |mb| {
        if (mb.storage != .empty) {
            var tmp = mlx_array_new();
            defer _ = mlx_array_free(tmp);
            if (mlx_maximum(&tmp, cur, a_min, s) != 0) return -1;
            if (mlx_array_set(&cur, tmp) != 0) return -1;
        }
    }
    if (boxFromArr(a_max)) |mb| {
        if (mb.storage != .empty) {
            var tmp = mlx_array_new();
            defer _ = mlx_array_free(tmp);
            if (mlx_minimum(&tmp, cur, a_max, s) != 0) return -1;
            if (mlx_array_set(&cur, tmp) != 0) return -1;
        }
    }
    return mlx_array_set(res, cur);
}

// ── Reductions, Softmax, ArgMax, CumSum & CumMax ─────────────────────────────

fn computeOuterAxisInner(shape: []const i32, ax: usize) struct { outer: u32, axis_len: u32, inner: u32 } {
    var outer: u32 = 1;
    for (0..ax) |i| outer *= @intCast(shape[i]);
    const axis_len: u32 = @intCast(shape[ax]);
    var inner: u32 = 1;
    for (ax + 1..shape.len) |i| inner *= @intCast(shape[i]);
    return .{ .outer = outer, .axis_len = axis_len, .inner = inner };
}

fn reduceOutputShape(shape: []const i32, ax: usize, keepdims: bool, out_dims: *[ext.types.MAX_DIMS]i32) usize {
    if (keepdims) {
        for (shape, 0..) |d, i| out_dims[i] = if (i == ax) 1 else d;
        return shape.len;
    }
    var n: usize = 0;
    for (shape, 0..) |d, i| {
        if (i != ax) {
            out_dims[n] = d;
            n += 1;
        }
    }
    return n;
}

fn runReduceAxis(res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, op: u32) c_int {
    const src_raw = boxFromArr(a) orelse return -1;
    if (src_raw.storage == .empty) return -1;
    const src_c = ensureContiguousBox(src_raw) catch return -1;
    defer src_c.release();

    const nd: usize = src_c.tensor.ndim;
    if (nd == 0) {
        if (op == 5 or op == 6) {
            const b = castBox(src_c, .bool_) catch return -1;
            assignResult(res, b);
            return 0;
        }
        return mlx_copy(res, arrFromBox(src_c), mlx_default_gpu_stream_new());
    }
    const ax = normAxis(axis, nd) orelse return -1;
    const oai = computeOuterAxisInner(src_c.tensor.shapeSlice(), ax);

    var out_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    const out_nd = reduceOutputShape(src_c.tensor.shapeSlice(), ax, keepdims, &out_dims);

    const src_dt = src_raw.tensor.dtype;
    const out_dt: ext.DType = if (op == 5 or op == 6)
        .bool_
    else if (op == 1 or op == 4)
        (if (isFloatDType(src_dt)) src_dt else .float32)
    else if (op == 0)
        switch (src_dt) {
            .bool_, .int8, .int16, .int32 => .int32,
            .uint8, .uint16, .uint32 => .uint32,
            else => src_dt,
        }
    else
        src_dt;

    const work_dt: ext.DType = switch (out_dt) {
        .float16 => .float32,
        .bool_ => if (op == 5 or op == 6) .bool_ else .int32,
        .int8, .int16 => .int32,
        .uint8, .uint16 => .uint32,
        else => out_dt,
    };

    const src = castBox(src_c, work_dt) catch return -1;
    defer src.release();

    const out = allocOutputBox(out_dims[0..out_nd], work_dt) catch return -1;
    defer out.release();
    const lanes = oai.outer * oai.inner;
    if (lanes == 0 or oai.axis_len == 0) {
        if (lanes > 0) fillBoxConstant(out, if (op == 5) 1.0 else 0.0, null) catch {};
        if (work_dt != out_dt) {
            const final_out = castBox(out, out_dt) catch return -1;
            assignResult(res, final_out);
            return 0;
        }
        assignRetained(res, out);
        return 0;
    }

    // Fast path via Lane 0C `ext.ops.reduceAxis` (1-thread unrolled path for reduce_len <= 32, 256T tree for > 32)
    if (op <= 4 and (work_dt == .bfloat16 or work_dt == .float32 or (work_dt == .int32 and op != 4))) {
        const rop: ext.ops.ReduceOp = @enumFromInt(op);
        const RunnerFastRed = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, st: ext.Tensor, dt: ext.Tensor, ax_u: usize, r_op: ext.ops.ReduceOp) ext.Error!void {
                return ext.ops.reduceAxis(ctx.dev, &ctx.pipelines, enc, st, dt, ax_u, r_op);
            }
        };
        encodeOp(&.{src}, &.{out}, RunnerFastRed.run, .{ src.tensor, out.tensor, ax, rop }) catch {
            return -1;
        };
        if (work_dt != out_dt) {
            const final_out = castBox(out, out_dt) catch return -1;
            assignResult(res, final_out);
            return 0;
        }
        assignRetained(res, out);
        return 0;
    }

    const fn_name: [:0]const u8 = switch (work_dt) {
        .float32 => "qs_elem_reduce_axis_f32",
        .bfloat16 => "qs_elem_reduce_axis_bf16",
        .int32 => "qs_elem_reduce_axis_i32",
        .uint32 => "qs_reduce_axis_u32",
        .int64 => "qs_reduce_axis_i64",
        .uint64 => "qs_reduce_axis_u64",
        .bool_ => "qs_reduce_axis_bool",
        else => {
            return -1;
        },
    };
    const params: QsReduceParams = .{ .outer = oai.outer, .axis_len = oai.axis_len, .inner = oai.inner, .op = op };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, st: ext.Tensor, dt: ext.Tensor, p: QsReduceParams, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(st, 0);
            try enc.setTensor(dt, 1);
            try enc.setValue(QsReduceParams, &p, 2);
            try enc.dispatchThreadgroups(.{ p.outer * p.inner, 1, 1 }, .{ 256, 1, 1 });
        }
    };
    encodeOp(&.{src}, &.{out}, Runner.run, .{ src.tensor, out.tensor, params, fn_name }) catch {
        return -1;
    };

    if (work_dt != out_dt) {
        const final_out = castBox(out, out_dt) catch return -1;
        assignResult(res, final_out);
        return 0;
    }
    assignRetained(res, out);
    return 0;
}

fn runReduceAll(res: *mlx_array, a: mlx_array, keepdims: bool, op: u32, s: mlx_stream) c_int {
    const src = boxFromArr(a) orelse return -1;
    if (src.storage == .empty) return -1;
    const total = src.tensor.elemCount();
    const flat_sh = [_]c_int{@intCast(total)};
    var flat = mlx_array_new();
    defer _ = mlx_array_free(flat);
    if (mlx_reshape(&flat, a, &flat_sh, 1, s) != 0) return -1;
    var r = mlx_array_new();
    defer _ = mlx_array_free(r);
    if (runReduceAxis(&r, flat, 0, false, op) != 0) return -1;
    if (keepdims and src.tensor.ndim > 0) {
        var ones_sh: [ext.types.MAX_DIMS]c_int = @splat(1);
        return mlx_reshape(res, r, &ones_sh, src.tensor.ndim, s);
    }
    return mlx_array_set(res, r);
}

fn runReduceAxisOnStream(res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, op: u32, s: mlx_stream) c_int {
    const scope = ScopedOpStream.enter(s);
    defer scope.exit();
    return runReduceAxis(res, a, axis, keepdims, op);
}

pub fn mlx_sum_axis(res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, s: mlx_stream) callconv(.c) c_int { return runReduceAxisOnStream(res, a, axis, keepdims, 0, s); }
pub fn mlx_mean_axis(res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, s: mlx_stream) callconv(.c) c_int { return runReduceAxisOnStream(res, a, axis, keepdims, 1, s); }
pub fn mlx_max_axis(res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, s: mlx_stream) callconv(.c) c_int { return runReduceAxisOnStream(res, a, axis, keepdims, 2, s); }
pub fn mlx_min_axis(res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, s: mlx_stream) callconv(.c) c_int { return runReduceAxisOnStream(res, a, axis, keepdims, 3, s); }
pub fn mlx_logsumexp_axis(res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, s: mlx_stream) callconv(.c) c_int { return runReduceAxisOnStream(res, a, axis, keepdims, 4, s); }
pub fn mlx_sum(res: *mlx_array, a: mlx_array, keepdims: bool, s: mlx_stream) callconv(.c) c_int { return runReduceAll(res, a, keepdims, 0, s); }
pub fn mlx_mean(res: *mlx_array, a: mlx_array, keepdims: bool, s: mlx_stream) callconv(.c) c_int { return runReduceAll(res, a, keepdims, 1, s); }
pub fn mlx_max(res: *mlx_array, a: mlx_array, keepdims: bool, s: mlx_stream) callconv(.c) c_int { return runReduceAll(res, a, keepdims, 2, s); }
pub fn mlx_all(res: *mlx_array, a: mlx_array, keepdims: bool, s: mlx_stream) callconv(.c) c_int { return runReduceAll(res, a, keepdims, 5, s); }

pub fn mlx_mean_axes(res: *mlx_array, a: mlx_array, axes: ?[*]const c_int, axes_num: usize, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    const src = boxFromArr(a) orelse return -1;
    if (src.storage == .empty) return -1;
    const out_dt: ext.DType = if (isFloatDType(src.tensor.dtype)) src.tensor.dtype else .float32;
    if (axes_num == 0) {
        if (src.tensor.dtype == out_dt) return mlx_copy(res, a, s);
        const casted = castBox(src, out_dt) catch return -1;
        assignResult(res, casted);
        return 0;
    }
    const ap = axes orelse return -1;
    const nd: usize = src.tensor.ndim;
    if (axes_num > nd) return -1;
    var norm: [ext.types.MAX_DIMS]usize = @splat(0);
    for (0..axes_num) |i| norm[i] = normAxis(ap[i], nd) orelse return -1;
    // Sort descending so reducing one axis at a time keeps earlier indices valid
    std.sort.insertion(usize, norm[0..axes_num], {}, struct {
        fn gt(_: void, lhs: usize, rhs: usize) bool { return lhs > rhs; }
    }.gt);
    for (1..axes_num) |i| {
        if (norm[i] == norm[i - 1]) return -1;
    }
    if (axes_num == 1) {
        return mlx_mean_axis(res, a, @intCast(norm[0]), keepdims, s);
    }

    // Match Stock MLX `ops.cpp:2318-2335`: `multiply(sum(a, axes, keepdims), normalizer)`
    // where `normalizer = scalar(1.0 / numel, at_least_float(a.dtype()))`.
    var numel_f64: f64 = 1.0;
    var contiguous_axes = true;
    for (0..axes_num) |i| {
        numel_f64 *= @floatFromInt(src.tensor.shape[norm[i]]);
        if (i > 0 and norm[i - 1] != norm[i] + 1) contiguous_axes = false;
    }

    var sum_arr = mlx_array_new();
    defer _ = mlx_array_free(sum_arr);

    if (contiguous_axes) {
        // Collapse the contiguous reduced axes into a single axis so `mlx_sum_axis` runs one
        // exact MLX reduction (matching Stock MLX `collapse_contiguous_dims` + `Reduce::Sum`).
        const lo_ax = norm[axes_num - 1];
        const hi_ax = norm[0];
        var merged_len: i64 = 1;
        for (lo_ax..hi_ax + 1) |d| merged_len *= src.tensor.shape[d];
        const merged_c = std.math.cast(c_int, merged_len) orelse return -1;
        var flat_sh: [ext.types.MAX_DIMS]c_int = @splat(0);
        var f_nd: usize = 0;
        for (0..lo_ax) |d| {
            flat_sh[f_nd] = @intCast(src.tensor.shape[d]);
            f_nd += 1;
        }
        flat_sh[f_nd] = merged_c;
        f_nd += 1;
        for (hi_ax + 1..nd) |d| {
            flat_sh[f_nd] = @intCast(src.tensor.shape[d]);
            f_nd += 1;
        }
        var reshaped = mlx_array_new();
        defer _ = mlx_array_free(reshaped);
        if (mlx_reshape(&reshaped, a, &flat_sh, f_nd, s) != 0) return -1;
        var red_sum = mlx_array_new();
        defer _ = mlx_array_free(red_sum);
        if (mlx_sum_axis(&red_sum, reshaped, @intCast(lo_ax), false, s) != 0) return -1;
        if (keepdims) {
            var kd_sh: [ext.types.MAX_DIMS]c_int = @splat(1);
            for (0..nd) |d| {
                kd_sh[d] = if (d >= lo_ax and d <= hi_ax) 1 else @intCast(src.tensor.shape[d]);
            }
            if (mlx_reshape(&sum_arr, red_sum, &kd_sh, nd, s) != 0) return -1;
        } else {
            if (mlx_array_set(&sum_arr, red_sum) != 0) return -1;
        }
    } else {
        if (mlx_array_set(&sum_arr, a) != 0) return -1;
        for (norm[0..axes_num]) |ax| {
            var next = mlx_array_new();
            defer _ = mlx_array_free(next);
            if (mlx_sum_axis(&next, sum_arr, @intCast(ax), keepdims, s) != 0) return -1;
            if (mlx_array_set(&sum_arr, next) != 0) return -1;
        }
    }

    const inv_f64: f64 = 1.0 / numel_f64;
    const empty_sh = [_]c_int{};
    const norm_arr: mlx_array = switch (out_dt) {
        .bfloat16 => blk_bf: {
            const bits: u16 = ext.types.f32ToBf16(@floatCast(inv_f64));
            break :blk_bf mlx_array_new_data(@ptrCast(&bits), &empty_sh, 0, .bfloat16);
        },
        .float16 => blk_f16: {
            const bits: u16 = @bitCast(@as(f16, @floatCast(inv_f64)));
            break :blk_f16 mlx_array_new_data(@ptrCast(&bits), &empty_sh, 0, .float16);
        },
        else => mlx_array_new_float(@floatCast(inv_f64)),
    };
    if (norm_arr.ctx == null) return -1;
    defer _ = mlx_array_free(norm_arr);
    return mlx_multiply(res, sum_arr, norm_arr, s);
}

pub fn mlx_any_axes(res: *mlx_array, a: mlx_array, axes: ?[*]const c_int, axes_num: usize, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    const src = boxFromArr(a) orelse return -1;
    if (src.storage == .empty) return -1;
    if (axes_num == 0) return mlx_astype(res, a, .bool_, s);
    const ap = axes orelse return -1;
    const nd: usize = src.tensor.ndim;
    var norm: [ext.types.MAX_DIMS]usize = @splat(0);
    for (0..axes_num) |i| norm[i] = normAxis(ap[i], nd) orelse return -1;
    std.sort.insertion(usize, norm[0..axes_num], {}, struct {
        fn gt(_: void, lhs: usize, rhs: usize) bool { return lhs > rhs; }
    }.gt);
    var cur = mlx_array_new();
    defer _ = mlx_array_free(cur);
    if (mlx_array_set(&cur, a) != 0) return -1;
    for (norm[0..axes_num]) |ax| {
        var next = mlx_array_new();
        defer _ = mlx_array_free(next);
        if (runReduceAxis(&next, cur, @intCast(ax), keepdims, 6) != 0) return -1;
        if (mlx_array_set(&cur, next) != 0) return -1;
    }
    return mlx_array_set(res, cur);
}

pub fn mlx_softmax_axis(res: *mlx_array, a: mlx_array, axis: c_int, precise: bool, _: mlx_stream) callconv(.c) c_int {
    const src_raw = boxFromArr(a) orelse return -1;
    if (src_raw.storage == .empty) return -1;
    const src_c = ensureContiguousBox(src_raw) catch return -1;
    defer src_c.release();
    const nd: usize = src_c.tensor.ndim;
    const ax = normAxis(axis, nd) orelse return -1;

    const work_dt: ext.DType = if (src_c.tensor.dtype == .bfloat16) .bfloat16 else .float32;
    const src = castBox(src_c, work_dt) catch return -1;
    defer src.release();
    const out = allocOutputBox(src.tensor.shapeSlice(), work_dt) catch return -1;
    defer out.release();

    const oai = computeOuterAxisInner(src.tensor.shapeSlice(), ax);
    if (oai.outer * oai.inner == 0 or oai.axis_len == 0) {
        assignRetained(res, out);
        return 0;
    }

    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, st: ext.Tensor, ot: ext.Tensor, ax_u: usize, prec: bool) ext.Error!void {
            return ext.ops.softmaxAxisPrecise(ctx.dev, &ctx.pipelines, enc, st, ot, ax_u, prec);
        }
    };
    encodeOp(&.{src}, &.{out}, Runner.run, .{ src.tensor, out.tensor, ax, precise }) catch {
        return -1;
    };
    if (src_raw.tensor.dtype == .float16) {
        const f16_out = castBox(out, .float16) catch return -1;
        assignResult(res, f16_out);
        return 0;
    }
    assignRetained(res, out);
    return 0;
}

pub fn mlx_argmax_axis(res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, _: mlx_stream) callconv(.c) c_int {
    const src_raw = boxFromArr(a) orelse return -1;
    if (src_raw.storage == .empty) return -1;
    const src_c = ensureContiguousBox(src_raw) catch return -1;
    defer src_c.release();
    const nd: usize = src_c.tensor.ndim;
    const ax = normAxis(axis, nd) orelse return -1;
    const oai = computeOuterAxisInner(src_c.tensor.shapeSlice(), ax);

    var out_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    const out_nd = reduceOutputShape(src_c.tensor.shapeSlice(), ax, keepdims, &out_dims);

    const work_dt: ext.DType = switch (src_c.tensor.dtype) {
        .bfloat16 => .bfloat16,
        .float32 => .float32,
        .int32 => .int32,
        else => .float32,
    };
    const src = castBox(src_c, work_dt) catch return -1;
    defer src.release();

    const out = allocOutputBox(out_dims[0..out_nd], .uint32) catch return -1;
    defer out.release();
    if (oai.outer * oai.inner == 0 or oai.axis_len == 0) {
        assignRetained(res, out);
        return 0;
    }
    const fn_name: [:0]const u8 = switch (work_dt) {
        .bfloat16 => "qs_argmax_axis_bf16",
        .float32 => "qs_argmax_axis_f32",
        .int32 => "qs_argmax_axis_i32",
        else => unreachable,
    };
    const params: QsReduceParams = .{ .outer = oai.outer, .axis_len = oai.axis_len, .inner = oai.inner, .op = 7 };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, st: ext.Tensor, ot: ext.Tensor, p: QsReduceParams, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(st, 0);
            try enc.setTensor(ot, 1);
            try enc.setValue(QsReduceParams, &p, 2);
            try enc.dispatchThreadgroups(.{ p.outer * p.inner, 1, 1 }, .{ 256, 1, 1 });
        }
    };
    encodeOp(&.{src}, &.{out}, Runner.run, .{ src.tensor, out.tensor, params, fn_name }) catch {
        return -1;
    };
    assignRetained(res, out);
    return 0;
}

fn runCumAxis(res: *mlx_array, a: mlx_array, axis: c_int, reverse: bool, inclusive: bool, is_max: bool, out_dt_opt: mlx_optional_dtype) c_int {
    const src_raw = boxFromArr(a) orelse return -1;
    if (src_raw.storage == .empty) return -1;
    const src_c = ensureContiguousBox(src_raw) catch return -1;
    defer src_c.release();
    const nd: usize = src_c.tensor.ndim;
    const ax = normAxis(axis, nd) orelse return -1;
    const oai = computeOuterAxisInner(src_c.tensor.shapeSlice(), ax);

    const target_dt: ext.DType = if (out_dt_opt.has_value) (toQsDType(out_dt_opt.value) catch return -1) else src_c.tensor.dtype;
    const work_dt: ext.DType = switch (target_dt) {
        .bfloat16 => .bfloat16,
        .float32 => .float32,
        .int32 => .int32,
        .uint32, .bool_, .int8, .uint8, .int16, .uint16 => .int32,
        else => .float32,
    };
    const src = castBox(src_c, work_dt) catch return -1;
    defer src.release();
    const out = allocOutputBox(src.tensor.shapeSlice(), work_dt) catch return -1;
    defer out.release();
    if (oai.outer * oai.inner == 0 or oai.axis_len == 0) {
        assignRetained(res, out);
        return 0;
    }

    const fn_name: [:0]const u8 = switch (work_dt) {
        .bfloat16 => "qs_cum_axis_bf16",
        .float32 => "qs_cum_axis_f32",
        .int32 => "qs_cum_axis_i32",
        else => unreachable,
    };
    var flags: u32 = 0;
    if (reverse) flags |= 1;
    if (inclusive) flags |= 2;
    if (is_max) flags |= 4;
    const params: QsCumParams = .{ .outer = oai.outer, .axis_len = oai.axis_len, .inner = oai.inner, .flags = flags };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, st: ext.Tensor, ot: ext.Tensor, p: QsCumParams, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(st, 0);
            try enc.setTensor(ot, 1);
            try enc.setValue(QsCumParams, &p, 2);
            try enc.dispatchThreadgroups(.{ p.outer * p.inner, 1, 1 }, .{ 256, 1, 1 });
        }
    };
    encodeOp(&.{src}, &.{out}, Runner.run, .{ src.tensor, out.tensor, params, fn_name }) catch {
        return -1;
    };
    if (work_dt != target_dt) {
        const casted = castBox(out, target_dt) catch return -1;
        assignResult(res, casted);
        return 0;
    }
    assignRetained(res, out);
    return 0;
}

pub fn mlx_cumsum_axis(res: *mlx_array, a: mlx_array, axis: c_int, reverse: bool, inclusive: bool, dtype: mlx_optional_dtype, _: mlx_stream) callconv(.c) c_int {
    return runCumAxis(res, a, axis, reverse, inclusive, false, dtype);
}

pub fn mlx_cummax_axis(res: *mlx_array, a: mlx_array, axis: c_int, reverse: bool, inclusive: bool, _: mlx_stream) callconv(.c) c_int {
    return runCumAxis(res, a, axis, reverse, inclusive, true, mlx_optional_dtype.none());
}

// ── Gather / Scatter Axis Ops (`take`, `take_along`, `put_along`, `scatter_add`) ─

pub fn mlx_take_axis(res: *mlx_array, table: mlx_array, ids: mlx_array, axis: c_int, _: mlx_stream) callconv(.c) c_int {
    const t_raw = boxFromArr(table) orelse return -1;
    const id_raw = boxFromArr(ids) orelse return -1;
    if (t_raw.storage == .empty or id_raw.storage == .empty) return -1;
    const nd: usize = t_raw.tensor.ndim;
    const ax = normAxis(axis, nd) orelse return -1;

    // Fast path 1: vectorized 32B/thread (16 BF16 = 2x uint4) row gather along axis 0
    // Covers embedding lookup [V, 2048] and multi-dim PLE gathers [V, L, D] for int32/uint32 ids.
    if (ax == 0 and nd >= 2 and t_raw.tensor.dtype == .bfloat16 and
        (id_raw.tensor.dtype == .int32 or id_raw.tensor.dtype == .uint32) and
        t_raw.tensor.isRowContiguous() and id_raw.tensor.isRowContiguous() and
        t_raw.tensor.mtl_buf != null)
    {
        var inner_elems: usize = 1;
        var inner_ok = true;
        for (1..nd) |d| {
            inner_elems = std.math.mul(usize, inner_elems, @intCast(t_raw.tensor.shape[d])) catch {
                inner_ok = false;
                break;
            };
        }
        const out_nd_v: usize = nd - 1 + id_raw.tensor.ndim;
        if (inner_ok and inner_elems >= 16 and (inner_elems & 15) == 0 and out_nd_v <= ext.types.MAX_DIMS) {
            var out_dims_v: [ext.types.MAX_DIMS]i32 = @splat(0);
            var pos_v: usize = 0;
            for (0..id_raw.tensor.ndim) |i| {
                out_dims_v[pos_v] = id_raw.tensor.shape[i];
                pos_v += 1;
            }
            for (1..nd) |i| {
                out_dims_v[pos_v] = t_raw.tensor.shape[i];
                pos_v += 1;
            }
            const out_v = allocOutputBox(out_dims_v[0..out_nd_v], .bfloat16) catch return -1;
            const RunnerVec16 = struct {
                fn run(ctx: *root.Context, enc: *ext.Encoder, tbl_t: ext.Tensor, id_t: ext.Tensor, ot: ext.Tensor) ext.Error!void {
                    return ext.ops.takeAxisVec16Bf16(ctx.dev, &ctx.pipelines, enc, tbl_t, id_t, ot);
                }
            };
            encodeOp(&.{ t_raw, id_raw }, &.{out_v}, RunnerVec16.run, .{ t_raw.tensor, id_raw.tensor, out_v.tensor }) catch {
                out_v.release();
                return -1;
            };
            assignResult(res, out_v);
            return 0;
        }
    }

    // Fast path 2: embedding lookup (table 2D, axis 0, int32 ids, bf16/f32)
    if (ax == 0 and nd == 2 and id_raw.tensor.dtype == .int32 and
        t_raw.tensor.isRowContiguous() and id_raw.tensor.isRowContiguous() and
        (t_raw.tensor.dtype == .bfloat16 or t_raw.tensor.dtype == .float32))
    {
        if (@as(usize, id_raw.tensor.ndim) + 1 > ext.types.MAX_DIMS) return -1;
        var out_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
        for (0..id_raw.tensor.ndim) |i| out_dims[i] = id_raw.tensor.shape[i];
        out_dims[id_raw.tensor.ndim] = t_raw.tensor.shape[1];
        const out_nd: usize = @as(usize, id_raw.tensor.ndim) + 1;
        const out = allocOutputBox(out_dims[0..out_nd], t_raw.tensor.dtype) catch return -1;
        const Runner = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, tbl: ext.Tensor, id_t: ext.Tensor, ot: ext.Tensor) ext.Error!void {
                return ext.ops.embedTake(ctx.dev, &ctx.pipelines, enc, tbl, id_t, ot);
            }
        };
        encodeOp(&.{ t_raw, id_raw }, &.{out}, Runner.run, .{ t_raw.tensor, id_raw.tensor, out.tensor }) catch {
            out.release();
            return -1;
        };
        assignResult(res, out);
        return 0;
    }

    const tbl = ensureContiguousBox(t_raw) catch return -1;
    defer tbl.release();
    const idx_dt: ext.DType = if (id_raw.tensor.dtype == .uint32) .uint32 else .int32;
    const id_cast = castBox(id_raw, idx_dt) catch return -1;
    defer id_cast.release();
    const id_c = ensureContiguousBox(id_cast) catch return -1;
    defer id_c.release();

    const out_nd: usize = nd - 1 + id_c.tensor.ndim;
    if (out_nd > ext.types.MAX_DIMS) return -1;
    var out_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    var pos: usize = 0;
    for (0..ax) |i| { out_dims[pos] = tbl.tensor.shape[i]; pos += 1; }
    for (0..id_c.tensor.ndim) |i| { out_dims[pos] = id_c.tensor.shape[i]; pos += 1; }
    for (ax + 1..nd) |i| { out_dims[pos] = tbl.tensor.shape[i]; pos += 1; }

    const out = allocOutputBox(out_dims[0..out_nd], tbl.tensor.dtype) catch return -1;
    defer out.release();
    const total: u32 = std.math.cast(u32, out.tensor.elemCount()) orelse {
        return -1;
    };
    if (total == 0) {
        assignRetained(res, out);
        return 0;
    }

    const oai = computeOuterAxisInner(tbl.tensor.shapeSlice(), ax);
    // Vectorized axis-0 BF16 gather after index cast / contiguity normalization (e.g. int64 ids).
    if (ax == 0 and nd >= 2 and tbl.tensor.dtype == .bfloat16 and tbl.tensor.mtl_buf != null and
        oai.inner >= 16 and (oai.inner & 15) == 0)
    {
        const RunnerVec16Post = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, tbl_t: ext.Tensor, id_t: ext.Tensor, ot: ext.Tensor) ext.Error!void {
                return ext.ops.takeAxisVec16Bf16(ctx.dev, &ctx.pipelines, enc, tbl_t, id_t, ot);
            }
        };
        encodeOp(&.{ tbl, id_c }, &.{out}, RunnerVec16Post.run, .{ tbl.tensor, id_c.tensor, out.tensor }) catch {
            return -1;
        };
        assignRetained(res, out);
        return 0;
    }
    const params: QsTakeAxisParams = .{
        .total = total,
        .outer = oai.outer,
        .axis_len = oai.axis_len,
        .idx_len = @intCast(id_c.tensor.elemCount()),
        .inner = oai.inner,
        .idx_is_u32 = if (idx_dt == .uint32) 1 else 0,
    };
    const fn_name: [:0]const u8 = switch (tbl.tensor.dtype.byteSize()) {
        1 => "qs_take_axis_u8",
        2 => "qs_take_axis_u16",
        4 => "qs_take_axis_u32",
        8 => "qs_take_axis_u64",
        else => {
            return -1;
        },
    };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, st: ext.Tensor, it: ext.Tensor, ot: ext.Tensor, p: QsTakeAxisParams, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(st, 0);
            try enc.setTensorReadOnly(it, 1);
            try enc.setTensor(ot, 2);
            try enc.setValue(QsTakeAxisParams, &p, 3);
            try enc.dispatchThreads(.{ p.total, 1, 1 }, .{ @min(p.total, 256), 1, 1 });
        }
    };
    encodeOp(&.{ tbl, id_c }, &.{out}, Runner.run, .{ tbl.tensor, id_c.tensor, out.tensor, params, fn_name }) catch {
        return -1;
    };
    assignRetained(res, out);
    return 0;
}

/// Fused embedding lookup + last-axis tile (`[V, H]` x `ids [M]` -> `out_dims` with `tile_copies`
/// copies of each row). 0-ULP exact raw byte gather+tile via `qs_embed_take_{bf16,f32}`, saving
/// the intermediate `[M, H]` buffer and dispatch barrier.
pub fn mlx_embed_take_tile(
    res: *mlx_array,
    table: mlx_array,
    ids: mlx_array,
    tile_copies: c_int,
    out_dims_ptr: [*]const c_int,
    out_ndim: usize,
    _: mlx_stream,
) callconv(.c) c_int {
    if (tile_copies < 1 or out_ndim == 0 or out_ndim > ext.types.MAX_DIMS) return -1;
    const t_raw = boxFromArr(table) orelse return -1;
    const id_raw = boxFromArr(ids) orelse return -1;
    if (t_raw.storage == .empty or id_raw.storage == .empty) return -1;
    if (t_raw.tensor.ndim != 2 or !t_raw.tensor.isRowContiguous()) return -1;
    if (t_raw.tensor.dtype != .bfloat16 and t_raw.tensor.dtype != .float32) return -1;
    if (id_raw.tensor.dtype != .int32) return -1;

    const id_c = ensureContiguousBox(id_raw) catch return -1;
    defer id_c.release();
    if (id_c.tensor.elemCount() > std.math.maxInt(u32)) return -1;

    const tc_u32: u32 = @intCast(tile_copies);
    const expected_elems = std.math.mul(
        usize,
        id_c.tensor.elemCount(),
        std.math.mul(usize, @as(usize, tc_u32), @intCast(t_raw.tensor.shape[1])) catch return -1,
    ) catch return -1;

    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    var out_elems: usize = 1;
    for (0..out_ndim) |i| {
        const d: i32 = @intCast(out_dims_ptr[i]);
        if (d < 0) return -1;
        dims[i] = d;
        out_elems = std.math.mul(usize, out_elems, @intCast(d)) catch return -1;
    }
    if (out_elems != expected_elems) return -1;

    const out = allocOutputBox(dims[0..out_ndim], t_raw.tensor.dtype) catch return -1;
    if (out_elems == 0) {
        assignResult(res, out);
        return 0;
    }

    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, tbl: ext.Tensor, id_t: ext.Tensor, ot: ext.Tensor, tc: u32) ext.Error!void {
            return ext.ops.embedTakeTile(ctx.dev, &ctx.pipelines, enc, tbl, id_t, ot, tc);
        }
    };
    encodeOp(&.{ t_raw, id_c }, &.{out}, Runner.run, .{ t_raw.tensor, id_c.tensor, out.tensor, tc_u32 }) catch {
        out.release();
        return -1;
    };
    assignResult(res, out);
    return 0;
}

pub fn mlx_take(res: *mlx_array, a: mlx_array, indices: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const ab = boxFromArr(a) orelse return -1;
    if (ab.storage == .empty) return -1;
    const flat_sh = [_]c_int{@intCast(ab.tensor.elemCount())};
    var flat = mlx_array_new();
    defer _ = mlx_array_free(flat);
    if (mlx_reshape(&flat, a, &flat_sh, 1, s) != 0) return -1;
    return mlx_take_axis(res, flat, indices, 0, s);
}

pub fn mlx_take_along_axis(res: *mlx_array, a: mlx_array, indices: mlx_array, axis: c_int, _: mlx_stream) callconv(.c) c_int {
    const src_raw = boxFromArr(a) orelse return -1;
    const idx_raw = boxFromArr(indices) orelse return -1;
    if (src_raw.storage == .empty or idx_raw.storage == .empty) return -1;
    const src = ensureContiguousBox(src_raw) catch return -1;
    defer src.release();
    const nd: usize = src.tensor.ndim;
    const ax = normAxis(axis, nd) orelse return -1;

    const idx_dt: ext.DType = if (idx_raw.tensor.dtype == .uint32) .uint32 else .int32;
    const idx_cast = castBox(idx_raw, idx_dt) catch return -1;
    defer idx_cast.release();

    // Broadcast indices to match src on non-axis dims
    var idx_target_shape: [ext.types.MAX_DIMS]c_int = @splat(0);
    for (0..nd) |d| {
        const sd = src.tensor.shape[d];
        const id = if (d + idx_cast.tensor.ndim >= nd) idx_cast.tensor.shape[d + idx_cast.tensor.ndim - nd] else 1;
        idx_target_shape[d] = if (d == ax) @intCast(id) else @intCast(@max(sd, id));
    }
    var idx_bcast = mlx_array_new();
    defer _ = mlx_array_free(idx_bcast);
    if (mlx_broadcast_to(&idx_bcast, arrFromBox(idx_cast), &idx_target_shape, nd, mlx_default_gpu_stream_new()) != 0) return -1;
    const idx_c = ensureContiguousBox(boxFromArr(idx_bcast).?) catch return -1;
    defer idx_c.release();

    const out = allocOutputBox(idx_c.tensor.shapeSlice(), src.tensor.dtype) catch return -1;
    defer out.release();
    const total: u32 = std.math.cast(u32, out.tensor.elemCount()) orelse {
        return -1;
    };
    if (total == 0) {
        assignRetained(res, out);
        return 0;
    }

    const oai = computeOuterAxisInner(src.tensor.shapeSlice(), ax);
    const params: QsAlongAxisParams = .{
        .outer = oai.outer,
        .src_axis = oai.axis_len,
        .idx_axis = @intCast(idx_c.tensor.shape[ax]),
        .inner = oai.inner,
        .idx_is_u32 = if (idx_dt == .uint32) 1 else 0,
        .val_is_scalar = 0,
    };
    const fn_name: [:0]const u8 = switch (src.tensor.dtype.byteSize()) {
        1 => "qs_take_along_u8",
        2 => "qs_take_along_u16",
        4 => "qs_take_along_u32",
        8 => "qs_take_along_u64",
        else => {
            return -1;
        },
    };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, st: ext.Tensor, it: ext.Tensor, ot: ext.Tensor, p: QsAlongAxisParams, tot: u32, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(st, 0);
            try enc.setTensorReadOnly(it, 1);
            try enc.setTensor(ot, 2);
            try enc.setValue(QsAlongAxisParams, &p, 3);
            try enc.dispatchThreads(.{ tot, 1, 1 }, .{ @min(tot, 256), 1, 1 });
        }
    };
    encodeOp(&.{ src, idx_c }, &.{out}, Runner.run, .{ src.tensor, idx_c.tensor, out.tensor, params, total, fn_name }) catch {
        return -1;
    };
    assignRetained(res, out);
    return 0;
}

fn runPutOrScatterAlongAxis(res: *mlx_array, a: mlx_array, indices: mlx_array, values: mlx_array, axis: c_int, is_add: bool) c_int {
    const src_raw = boxFromArr(a) orelse return -1;
    const idx_raw = boxFromArr(indices) orelse return -1;
    const val_raw = boxFromArr(values) orelse return -1;
    if (src_raw.storage == .empty or idx_raw.storage == .empty or val_raw.storage == .empty) return -1;
    const nd: usize = src_raw.tensor.ndim;
    const ax = normAxis(axis, nd) orelse return -1;

    const out = copyBoxContiguous(src_raw) catch return -1;
    defer out.release();

    const idx_dt: ext.DType = if (idx_raw.tensor.dtype == .uint32) .uint32 else .int32;
    const idx_cast = castBox(idx_raw, idx_dt) catch {
        return -1;
    };
    defer idx_cast.release();

    var idx_target_shape: [ext.types.MAX_DIMS]c_int = @splat(0);
    for (0..nd) |d| {
        const sd = out.tensor.shape[d];
        const id = if (d + idx_cast.tensor.ndim >= nd) idx_cast.tensor.shape[d + idx_cast.tensor.ndim - nd] else 1;
        idx_target_shape[d] = if (d == ax) @intCast(id) else @intCast(sd);
    }
    var idx_bcast = mlx_array_new();
    defer _ = mlx_array_free(idx_bcast);
    if (mlx_broadcast_to(&idx_bcast, arrFromBox(idx_cast), &idx_target_shape, nd, mlx_default_gpu_stream_new()) != 0) {
        return -1;
    }
    const idx_c = ensureContiguousBox(boxFromArr(idx_bcast).?) catch {
        return -1;
    };
    defer idx_c.release();

    const val_cast = castBox(val_raw, out.tensor.dtype) catch {
        return -1;
    };
    defer val_cast.release();
    const val_is_scalar = (val_cast.tensor.elemCount() == 1);
    var val_box: *ArrayBox = undefined;
    if (val_is_scalar) {
        val_box = ensureContiguousBox(val_cast) catch {
            return -1;
        };
    } else {
        var vb_arr = mlx_array_new();
        defer _ = mlx_array_free(vb_arr);
        if (mlx_broadcast_to(&vb_arr, arrFromBox(val_cast), &idx_target_shape, nd, mlx_default_gpu_stream_new()) != 0) {
            return -1;
        }
        val_box = ensureContiguousBox(boxFromArr(vb_arr).?) catch {
            return -1;
        };
    }
    defer val_box.release();

    const oai = computeOuterAxisInner(out.tensor.shapeSlice(), ax);
    const lanes = oai.outer * oai.inner;
    const idx_axis: u32 = @intCast(idx_c.tensor.shape[ax]);
    if (lanes == 0 or idx_axis == 0) {
        assignRetained(res, out);
        return 0;
    }

    const params: QsAlongAxisParams = .{
        .outer = oai.outer,
        .src_axis = oai.axis_len,
        .idx_axis = idx_axis,
        .inner = oai.inner,
        .idx_is_u32 = if (idx_dt == .uint32) 1 else 0,
        .val_is_scalar = if (val_is_scalar) 1 else 0,
    };
    const fn_name: [:0]const u8 = if (is_add) switch (out.tensor.dtype) {
        .float32 => "qs_scatter_add_f32",
        .bfloat16 => "qs_scatter_add_bf16",
        .int32 => "qs_scatter_add_i32",
        else => {
            return -1;
        },
    } else switch (out.tensor.dtype.byteSize()) {
        1 => "qs_put_along_u8",
        2 => "qs_put_along_u16",
        4 => "qs_put_along_u32",
        else => {
            return -1;
        },
    };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, it: ext.Tensor, vt: ext.Tensor, ot: ext.Tensor, p: QsAlongAxisParams, lns: u32, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(it, 0);
            try enc.setTensorReadOnly(vt, 1);
            try enc.setTensor(ot, 2);
            try enc.setValue(QsAlongAxisParams, &p, 3);
            try enc.dispatchThreads(.{ lns, 1, 1 }, .{ @min(lns, 256), 1, 1 });
        }
    };
    encodeOp(&.{ idx_c, val_box }, &.{out}, Runner.run, .{ idx_c.tensor, val_box.tensor, out.tensor, params, lanes, fn_name }) catch {
        return -1;
    };
    assignRetained(res, out);
    return 0;
}

pub fn mlx_put_along_axis(res: *mlx_array, a: mlx_array, indices: mlx_array, values: mlx_array, axis: c_int, _: mlx_stream) callconv(.c) c_int {
    return runPutOrScatterAlongAxis(res, a, indices, values, axis, false);
}

pub fn mlx_scatter_add_axis(res: *mlx_array, a: mlx_array, indices: mlx_array, values: mlx_array, axis: c_int, _: mlx_stream) callconv(.c) c_int {
    return runPutOrScatterAlongAxis(res, a, indices, values, axis, true);
}

// ── Deterministic Sort, ArgSort, ArgPartition & TopK ─────────────────────────

fn nextPow2(n: u32) u32 {
    if (n <= 1) return 1;
    var p: u32 = 1;
    while (p < n) p <<= 1;
    return p;
}

fn floatToSortKey(v: f32) u32 {
    if (std.math.isNan(v)) return 0xFFFF_FFFF;
    const u: u32 = @bitCast(v);
    const mask: u32 = if ((u & 0x8000_0000) != 0) 0xFFFF_FFFF else 0x8000_0000;
    return u ^ mask;
}

fn loadSortKeyHost(p: [*]const u8, idx: usize, dt: ext.DType) u32 {
    return switch (dt) {
        .float32 => floatToSortKey(@bitCast(std.mem.readInt(u32, p[idx * 4 ..][0..4], .little))),
        .bfloat16 => floatToSortKey(ext.bf16ToF32(std.mem.readInt(u16, p[idx * 2 ..][0..2], .little))),
        .float16 => floatToSortKey(@floatCast(@as(f16, @bitCast(std.mem.readInt(u16, p[idx * 2 ..][0..2], .little))))),
        .int32 => std.mem.readInt(u32, p[idx * 4 ..][0..4], .little) ^ 0x8000_0000,
        .uint32 => std.mem.readInt(u32, p[idx * 4 ..][0..4], .little),
        else => 0,
    };
}

/// Deterministic argsort along the LAST axis of a contiguous tensor `src` -> `uint32` indices.
/// - `n <= 1024`: 1-dispatch GPU threadgroup bitonic sort (ZERO CPU sync!).
/// - `1024 < n <= 524288`: multi-stage GPU bitonic sort (ZERO CPU sync! Covers 16K/32K MoE prefill sorts & 248K vocab!).
/// - `n > 524288`: deterministic CPU sort fallback.
fn argsortLastAxisBox(src: *ArrayBox, kth_opt: ?u32) ext.Error!*ArrayBox {
    _ = kth_opt;
    const nd = src.tensor.ndim;
    const n: u32 = @intCast(src.tensor.shape[nd - 1]);
    const n_rows: u32 = @intCast(src.tensor.elemCount() / @max(n, 1));
    const gpu_bitonic_max: u32 = 524288;
    const out = if (n > gpu_bitonic_max)
        try allocHostBox(src.tensor.shapeSlice(), .uint32)
    else
        try allocOutputBox(src.tensor.shapeSlice(), .uint32);
    errdefer out.release();
    if (n_rows == 0 or n == 0) return out;

    const dt_code: u32 = switch (src.tensor.dtype) {
        .float32 => 0,
        .bfloat16 => 1,
        .float16 => 2,
        .int32 => 3,
        .uint32 => 4,
        else => return ext.Error.InvalidDType,
    };

    // Fast GPU 1-dispatch TG bitonic sort (n <= 1024)
    if (n <= 1024) {
        const p2 = nextPow2(n);
        const tg_x: u32 = @min(@max(p2, 32), 512);
        const params: QsBitonicParams = .{ .n_rows = n_rows, .n = n, .p2 = p2, .j = 0, .k = 0, .dtype = dt_code };
        const RunnerSmall = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, st: ext.Tensor, ot: ext.Tensor, p: QsBitonicParams, tg: u32) ext.Error!void {
                const pso = try getElemPso(ctx.dev, &ctx.pipelines, "qs_argsort_small");
                enc.setPipeline(pso);
                try enc.setTensorReadOnly(st, 0);
                try enc.setTensor(ot, 1);
                try enc.setValue(QsBitonicParams, &p, 2);
                try enc.dispatchThreadgroups(.{ p.n_rows, 1, 1 }, .{ tg, 1, 1 });
            }
        };
        try encodeOp(&.{src}, &.{out}, RunnerSmall.run, .{ src.tensor, out.tensor, params, tg_x });
        return out;
    }

    // GPU multi-stage bitonic sort (1024 < n <= 524288, zero CPU sync!)
    if (n <= gpu_bitonic_max) {
        const p2 = nextPow2(n);
        const scratch_dims = [_]i32{ @intCast(n_rows), @intCast(p2) };
        const keys_box = try allocOutputBox(&scratch_dims, .uint32);
        defer keys_box.release();
        const idxs_box = try allocOutputBox(&scratch_dims, .uint32);
        defer idxs_box.release();

        const RunnerBig = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, st: ext.Tensor, kt: ext.Tensor, it: ext.Tensor, ot: ext.Tensor, rows: u32, nv: u32, pv: u32, dtc: u32) ext.Error!void {
                const pso_init = try getElemPso(ctx.dev, &ctx.pipelines, "qs_bitonic_init");
                const pso_step = try getElemPso(ctx.dev, &ctx.pipelines, "qs_bitonic_step_global");
                const pso_loc = try getElemPso(ctx.dev, &ctx.pipelines, "qs_bitonic_local_block");
                const pso_ext = try getElemPso(ctx.dev, &ctx.pipelines, "qs_bitonic_extract");

                var p: QsBitonicParams = .{ .n_rows = rows, .n = nv, .p2 = pv, .j = 0, .k = 0, .dtype = dtc };
                enc.setPipeline(pso_init);
                try enc.setTensorReadOnly(st, 0);
                try enc.setTensor(kt, 1);
                try enc.setTensor(it, 2);
                try enc.setValue(QsBitonicParams, &p, 3);
                try enc.dispatchThreads(.{ pv, rows, 1 }, .{ @min(pv, 256), 1, 1 });
                if (enc.recorder == null) enc.memoryBarrierBuffers();

                // Initial local sort for blocks of 512 (k=2..512 in 1 dispatch!)
                enc.setPipeline(pso_loc);
                try enc.setTensor(kt, 0);
                try enc.setTensor(it, 1);
                try enc.setValue(QsBitonicParams, &p, 2);
                try enc.dispatchThreadgroups(.{ pv / 512, rows, 1 }, .{ 256, 1, 1 });
                if (enc.recorder == null) enc.memoryBarrierBuffers();

                var k: u32 = 1024;
                while (k <= pv) : (k <<= 1) {
                    var j: u32 = k >> 1;
                    while (j >= 512) : (j >>= 1) {
                        p.k = k;
                        p.j = j;
                        enc.setPipeline(pso_step);
                        try enc.setTensor(kt, 0);
                        try enc.setTensor(it, 1);
                        try enc.setValue(QsBitonicParams, &p, 2);
                        try enc.dispatchThreads(.{ pv, rows, 1 }, .{ @min(pv, 256), 1, 1 });
                        if (enc.recorder == null) enc.memoryBarrierBuffers();
                    }
                    // Finish j=256..1 locally in ONE dispatch
                    p.k = k;
                    p.j = 256;
                    enc.setPipeline(pso_loc);
                    try enc.setTensor(kt, 0);
                    try enc.setTensor(it, 1);
                    try enc.setValue(QsBitonicParams, &p, 2);
                    try enc.dispatchThreadgroups(.{ pv / 512, rows, 1 }, .{ 256, 1, 1 });
                    if (enc.recorder == null) enc.memoryBarrierBuffers();
                }

                enc.setPipeline(pso_ext);
                try enc.setTensorReadOnly(it, 0);
                try enc.setTensor(ot, 1);
                try enc.setValue(QsBitonicParams, &p, 2);
                try enc.dispatchThreads(.{ nv, rows, 1 }, .{ @min(nv, 256), 1, 1 });
            }
        };
        try encodeOp(&.{src}, &.{ keys_box, idxs_box, out }, RunnerBig.run, .{ src.tensor, keys_box.tensor, idxs_box.tensor, out.tensor, n_rows, n, p2, dt_code });
        return out;
    }

    // Large vocab (n > 65536, e.g. 248,320 sampling logits): fast deterministic host sort/partition
    ensureHostReadable(src);
    ensureHostReadable(out);
    const sp = src.tensor.host_ptr orelse return ext.Error.InvalidShape;
    const op_ptr = out.tensor.host_ptr orelse return ext.Error.InvalidShape;
    const out_u32: [*]u32 = @ptrCast(@alignCast(op_ptr));

    const Pair = struct {
        key: u32,
        idx: u32,
        fn less(_: void, a_p: @This(), b_p: @This()) bool {
            return if (a_p.key != b_p.key) a_p.key < b_p.key else a_p.idx < b_p.idx;
        }
    };
    const pairs = std.heap.c_allocator.alloc(Pair, n) catch return ext.Error.OutOfMemory;
    defer std.heap.c_allocator.free(pairs);
    const elem_bs = src.tensor.dtype.byteSize();

    for (0..n_rows) |r| {
        const row_ptr = sp + r * n * elem_bs;
        for (0..n) |c| {
            pairs[c] = .{ .key = loadSortKeyHost(row_ptr, c, src.tensor.dtype), .idx = @intCast(c) };
        }
        std.sort.pdq(Pair, pairs, {}, Pair.less);
        const out_row = out_u32 + r * n;
        for (0..n) |c| out_row[c] = pairs[c].idx;
    }
    return out;
}

fn runArgsortAnyAxis(res: *mlx_array, a: mlx_array, axis: c_int, kth_opt: ?c_int, s: mlx_stream) c_int {
    const src_raw = boxFromArr(a) orelse return -1;
    if (src_raw.storage == .empty) return -1;
    const nd: usize = src_raw.tensor.ndim;
    if (nd == 0) return -1;
    const ax = normAxis(axis, nd) orelse return -1;
    const axis_len: c_int = @intCast(src_raw.tensor.shape[ax]);
    const kth_u: ?u32 = if (kth_opt) |kv| blk: {
        const nk = if (kv < 0) kv + axis_len else kv;
        if (nk < 0 or nk >= axis_len) return -1;
        break :blk @intCast(nk);
    } else null;

    if (ax == nd - 1) {
        const src_c = ensureContiguousBox(src_raw) catch return -1;
        defer src_c.release();
        const out = argsortLastAxisBox(src_c, kth_u) catch return -1;
        assignResult(res, out);
        return 0;
    }
    var swapped = mlx_array_new();
    defer _ = mlx_array_free(swapped);
    if (mlx_swapaxes(&swapped, a, @intCast(ax), @intCast(nd - 1), s) != 0) return -1;
    const sw_c = ensureContiguousBox(boxFromArr(swapped).?) catch return -1;
    defer sw_c.release();
    const sorted_last = argsortLastAxisBox(sw_c, kth_u) catch return -1;
    defer sorted_last.release();
    var swapped_back = mlx_array_new();
    defer _ = mlx_array_free(swapped_back);
    if (mlx_swapaxes(&swapped_back, arrFromBox(sorted_last), @intCast(ax), @intCast(nd - 1), s) != 0) return -1;
    return mlx_contiguous(res, swapped_back, false, s);
}

pub fn mlx_argsort_axis(res: *mlx_array, a: mlx_array, axis: c_int, s: mlx_stream) callconv(.c) c_int {
    return runArgsortAnyAxis(res, a, axis, null, s);
}

pub fn mlx_argpartition_axis(res: *mlx_array, a: mlx_array, kth: c_int, axis: c_int, s: mlx_stream) callconv(.c) c_int {
    return runArgsortAnyAxis(res, a, axis, kth, s);
}

pub fn mlx_sort_axis(res: *mlx_array, a: mlx_array, axis: c_int, s: mlx_stream) callconv(.c) c_int {
    var idx = mlx_array_new();
    defer _ = mlx_array_free(idx);
    if (mlx_argsort_axis(&idx, a, axis, s) != 0) return -1;
    return mlx_take_along_axis(res, a, idx, axis, s);
}

pub fn mlx_topk_axis(res: *mlx_array, a: mlx_array, k: c_int, axis: c_int, s: mlx_stream) callconv(.c) c_int {
    const src = boxFromArr(a) orelse return -1;
    if (src.storage == .empty or k < 0) return -1;
    const nd: usize = src.tensor.ndim;
    const ax = normAxis(axis, nd) orelse return -1;
    const dim: c_int = @intCast(src.tensor.shape[ax]);
    if (k > dim) return -1;
    var sorted = mlx_array_new();
    defer _ = mlx_array_free(sorted);
    if (mlx_sort_axis(&sorted, a, axis, s) != 0) return -1;
    var starts: [ext.types.MAX_DIMS]c_int = @splat(0);
    var stops: [ext.types.MAX_DIMS]c_int = @splat(0);
    var steps: [ext.types.MAX_DIMS]c_int = @splat(1);
    for (0..nd) |d| stops[d] = @intCast(src.tensor.shape[d]);
    starts[ax] = dim - k;
    return mlx_slice(res, sorted, &starts, nd, &stops, nd, &steps, nd, s);
}

pub fn mlx_topk(res: *mlx_array, a: mlx_array, k: c_int, s: mlx_stream) callconv(.c) c_int {
    var flat: mlx_array = .{};
    defer _ = mlx_array_free(flat);
    if (mlx_reshape(&flat, a, &.{-1}, 1, s) != 0) return -1;
    return mlx_topk_axis(res, flat, k, 0, s);
}

// ── Quantize, Dequantize, Matmul, AddMM, QMM, GatherMM, GatherQMM, Conv1D ────

pub fn mlx_quantize(
    res: *mlx_vector_array,
    w: mlx_array,
    group_size: mlx_optional_int,
    bits: mlx_optional_int,
    mode: ?[*:0]const u8,
    global_scale: mlx_array,
    _: mlx_stream,
) callconv(.c) c_int {
    if (boxFromArr(global_scale)) |gs_box| {
        if (gs_box.storage != .empty) return failErr("mlx_quantize: global_scale is unsupported");
    }
    if (mode) |m| {
        if (!std.mem.eql(u8, std.mem.span(m), "affine")) return -1;
    }
    const gs: u32 = @intCast(if (group_size.has_value) group_size.value else 64);
    const b: u32 = @intCast(if (bits.has_value) bits.value else 4);
    if ((b != 2 and b != 4 and b != 8) or gs == 0 or (gs % (32 / b)) != 0) return -1;

    const wb_raw = boxFromArr(w) orelse return -1;
    if (wb_raw.storage == .empty or wb_raw.tensor.ndim == 0) return -1;
    const wb_c = ensureContiguousBox(wb_raw) catch return -1;
    defer wb_c.release();
    const work_dt: ext.DType = if (wb_c.tensor.dtype == .float32) .float32 else .bfloat16;
    const wb = castBox(wb_c, work_dt) catch return -1;
    defer wb.release();

    const nd = wb.tensor.ndim;
    const K: u32 = @intCast(wb.tensor.shape[nd - 1]);
    if (K == 0 or (K % gs) != 0) return -1;
    const rows: u32 = @intCast(wb.tensor.elemCount() / K);
    const pack: u32 = 32 / b;
    const ng: u32 = K / gs;

    var q_dims = wb.tensor.shape;
    q_dims[nd - 1] = @intCast(K / pack);
    var sb_dims = wb.tensor.shape;
    sb_dims[nd - 1] = @intCast(ng);

    const wq = allocOutputBox(q_dims[0..nd], .uint32) catch return -1;
    defer wq.release();
    const sc = allocOutputBox(sb_dims[0..nd], work_dt) catch return -1;
    defer sc.release();
    const bi = allocOutputBox(sb_dims[0..nd], work_dt) catch return -1;
    defer bi.release();

    if (rows > 0) {
        const fn_name: [:0]const u8 = if (work_dt == .bfloat16) "qs_quantize_affine_bf16" else "qs_quantize_affine_f32";
        const params: QsQuantParams = .{ .rows = rows, .K = K, .group_size = gs, .bits = b };
        const Runner = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, wt: ext.Tensor, qt: ext.Tensor, st: ext.Tensor, bt: ext.Tensor, p: QsQuantParams, nm: [:0]const u8) ext.Error!void {
                const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
                enc.setPipeline(pso);
                try enc.setTensorReadOnly(wt, 0);
                try enc.setTensor(qt, 1);
                try enc.setTensor(st, 2);
                try enc.setTensor(bt, 3);
                try enc.setValue(QsQuantParams, &p, 4);
                const ng_v = p.K / p.group_size;
                try enc.dispatchThreads(.{ ng_v, p.rows, 1 }, .{ @min(ng_v, 64), 1, 1 });
            }
        };
        encodeOp(&.{wb}, &.{ wq, sc, bi }, Runner.run, .{ wb.tensor, wq.tensor, sc.tensor, bi.tensor, params, fn_name }) catch return -1;
    }

    const out_arrs = [_]mlx_array{ arrFromBox(wq), arrFromBox(sc), arrFromBox(bi) };
    const out_vec = mlx_vector_array_new_data(&out_arrs, 3);
    if (out_vec.ctx == null) return -1;
    if (res.ctx != null) _ = mlx_vector_array_free(res.*);
    res.* = out_vec;
    return 0;
}

pub fn mlx_dequantize(
    res: *mlx_array,
    w: mlx_array,
    scales: mlx_array,
    biases: mlx_array,
    group_size: mlx_optional_int,
    bits: mlx_optional_int,
    mode: ?[*:0]const u8,
    global_scale: mlx_array,
    dtype: mlx_optional_dtype,
    _: mlx_stream,
) callconv(.c) c_int {
    if (boxFromArr(global_scale)) |gs_box| {
        if (gs_box.storage != .empty) return failErr("mlx_dequantize: global_scale is unsupported");
    }
    if (mode) |m| {
        if (!std.mem.eql(u8, std.mem.span(m), "affine")) return -1;
    }
    const gs: u32 = @intCast(if (group_size.has_value) group_size.value else 64);
    const b: u32 = @intCast(if (bits.has_value) bits.value else 4);
    if ((b != 2 and b != 4 and b != 8) or gs == 0) return -1;

    const wb_raw = boxFromArr(w) orelse return -1;
    const sb_raw = boxFromArr(scales) orelse return -1;
    const bb_raw = boxFromArr(biases) orelse return -1;
    if (wb_raw.storage == .empty or sb_raw.storage == .empty or bb_raw.storage == .empty) return -1;

    const wb = ensureContiguousBox(wb_raw) catch return -1;
    defer wb.release();
    const out_dt: ext.DType = if (dtype.has_value) (toQsDType(dtype.value) catch return -1) else sb_raw.tensor.dtype;
    const work_dt: ext.DType = if (out_dt == .bfloat16) .bfloat16 else .float32;
    const sb = castBox(sb_raw, work_dt) catch return -1;
    defer sb.release();
    const sb_c = ensureContiguousBox(sb) catch return -1;
    defer sb_c.release();
    const bb = castBox(bb_raw, work_dt) catch return -1;
    defer bb.release();
    const bb_c = ensureContiguousBox(bb) catch return -1;
    defer bb_c.release();

    const nd = wb.tensor.ndim;
    if (nd == 0) return -1;
    const pack: u32 = 32 / b;
    const K: u32 = @as(u32, @intCast(wb.tensor.shape[nd - 1])) * pack;
    const rows: u32 = @intCast(wb.tensor.elemCount() / @max(@as(u32, @intCast(wb.tensor.shape[nd - 1])), 1));
    var out_dims = wb.tensor.shape;
    out_dims[nd - 1] = @intCast(K);

    const out = allocOutputBox(out_dims[0..nd], work_dt) catch return -1;
    defer out.release();
    if (rows > 0 and K > 0) {
        const fn_name: [:0]const u8 = if (work_dt == .bfloat16) "qs_dequantize_affine_bf16" else "qs_dequantize_affine_f32";
        const params: QsQuantParams = .{ .rows = rows, .K = K, .group_size = gs, .bits = b };
        const Runner = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, qt: ext.Tensor, st: ext.Tensor, bt: ext.Tensor, ot: ext.Tensor, p: QsQuantParams, nm: [:0]const u8) ext.Error!void {
                const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
                enc.setPipeline(pso);
                try enc.setTensorReadOnly(qt, 0);
                try enc.setTensorReadOnly(st, 1);
                try enc.setTensorReadOnly(bt, 2);
                try enc.setTensor(ot, 3);
                try enc.setValue(QsQuantParams, &p, 4);
                try enc.dispatchThreads(.{ p.K, p.rows, 1 }, .{ @min(p.K, 256), 1, 1 });
            }
        };
        encodeOp(&.{ wb, sb_c, bb_c }, &.{out}, Runner.run, .{ wb.tensor, sb_c.tensor, bb_c.tensor, out.tensor, params, fn_name }) catch return -1;
    }

    if (work_dt != out_dt) {
        const casted = castBox(out, out_dt) catch return -1;
        assignResult(res, casted);
        return 0;
    }
    assignRetained(res, out);
    return 0;
}

pub fn mlx_quantized_matmul(
    res: *mlx_array,
    x: mlx_array,
    w: mlx_array,
    scales: mlx_array,
    biases: mlx_array,
    transpose: bool,
    group_size: mlx_optional_int,
    bits: mlx_optional_int,
    mode: ?[*:0]const u8,
    s: mlx_stream,
) callconv(.c) c_int {
    const scope = ScopedOpStream.enter(s);
    defer scope.exit();
    if (mode) |m_str| {
        if (!std.mem.eql(u8, std.mem.span(m_str), "affine")) return -1;
    }
    const gs: c_int = if (group_size.has_value) group_size.value else 64;
    const b: c_int = if (bits.has_value) bits.value else 4;
    if (!transpose) {
        var wd = mlx_array_new();
        defer _ = mlx_array_free(wd);
        if (mlx_dequantize(&wd, w, scales, biases, group_size, bits, mode, .{ .ctx = null }, mlx_optional_dtype.none(), s) != 0) return -1;
        return mlx_matmul(res, x, wd, s);
    }

    const xb_raw = boxFromArr(x) orelse return -1;
    const wb_raw = boxFromArr(w) orelse return -1;
    const sb_raw = boxFromArr(scales) orelse return -1;
    const bb_raw = boxFromArr(biases) orelse return -1;
    if (xb_raw.storage == .empty or wb_raw.storage == .empty or sb_raw.storage == .empty or bb_raw.storage == .empty) return -1;
    if (xb_raw.tensor.ndim < 2 or wb_raw.tensor.ndim != 2) return -1;

    // Avoid silent precision-loss downcast of f32/f16 inputs to bf16: only use BF16 QMM fast paths
    // when x, scales, and biases are all BF16; otherwise dequantize in x's dtype and matmul.
    const all_bf16 = (xb_raw.tensor.dtype == .bfloat16 and sb_raw.tensor.dtype == .bfloat16 and bb_raw.tensor.dtype == .bfloat16);
    if (!all_bf16) {
        var wd = mlx_array_new();
        defer _ = mlx_array_free(wd);
        const target_dt_opt = mlx_optional_dtype.some(fromQsDType(xb_raw.tensor.dtype));
        if (mlx_dequantize(&wd, w, scales, biases, group_size, bits, mode, .{ .ctx = null }, target_dt_opt, s) != 0) return -1;
        var wd_t = mlx_array_new();
        defer _ = mlx_array_free(wd_t);
        if (mlx_swapaxes(&wd_t, wd, -1, -2, s) != 0) return -1;
        return mlx_matmul(res, x, wd_t, s);
    }

    const xb = ensureContiguousBox(xb_raw) catch return -1;
    defer xb.release();
    const wb = ensureContiguousBox(wb_raw) catch return -1;
    defer wb.release();
    const sb = ensureContiguousBox(sb_raw) catch return -1;
    defer sb.release();
    const bb = ensureContiguousBox(bb_raw) catch return -1;
    defer bb.release();

    const x_bf = castBox(xb, .bfloat16) catch return -1;
    defer x_bf.release();
    const s_bf = castBox(sb, .bfloat16) catch return -1;
    defer s_bf.release();
    const b_bf = castBox(bb, .bfloat16) catch return -1;
    defer b_bf.release();

    var out_dims: [ext.types.MAX_DIMS]i32 = x_bf.tensor.shape;
    out_dims[x_bf.tensor.ndim - 1] = wb.tensor.shape[0];
    const out = allocOutputBox(out_dims[0..x_bf.tensor.ndim], .bfloat16) catch return -1;
    defer out.release();

    if (gs == 64 and (b == 4 or b == 2)) {
        const bits_u: u32 = @intCast(b);
        const pack_u: u32 = 32 / bits_u;
        const N_u: u32 = @intCast(wb.tensor.shape[0]);
        const K_u: u32 = @as(u32, @intCast(wb.tensor.shape[1])) * pack_u;
        const M_u: u32 = if (K_u > 0) @intCast(x_bf.tensor.elemCount() / K_u) else 0;
        const ctx_q = getContext() catch return -1;
        const scratch_bytes = root.mlx_nax_qmm.scratchBytesNeeded(
            ctx_q.dev,
            M_u,
            N_u,
            K_u,
            bits_u,
            x_bf.tensor.byte_offset,
            wb.tensor.byte_offset,
            s_bf.tensor.byte_offset,
        );
        var scratch_box: ?*ArrayBox = null;
        defer if (scratch_box) |sb_box| sb_box.release();
        if (scratch_bytes > 0) {
            const s_len = std.math.cast(i32, scratch_bytes) orelse return -1;
            scratch_box = allocOutputBox(&.{s_len}, .uint8) catch return -1;
        }
        const scratch_opt: ?ext.Tensor = if (scratch_box) |sb_box| sb_box.tensor else null;
        if (b == 4) {
            const Runner = struct {
                fn run(ctx: *root.Context, enc: *ext.Encoder, xt: ext.Tensor, wt: ext.Tensor, st: ext.Tensor, bt: ext.Tensor, ot: ext.Tensor, sc: ?ext.Tensor) ext.Error!void {
                    return ext.ops.q4G64GemmWithScratch(ctx.dev, &ctx.pipelines, enc, xt, wt, st, bt, ot, sc);
                }
            };
            if (scratch_box) |sb_box| {
                encodeOp(&.{ x_bf, wb, s_bf, b_bf }, &.{ sb_box, out }, Runner.run, .{ x_bf.tensor, wb.tensor, s_bf.tensor, b_bf.tensor, out.tensor, scratch_opt }) catch return -1;
            } else {
                encodeOp(&.{ x_bf, wb, s_bf, b_bf }, &.{out}, Runner.run, .{ x_bf.tensor, wb.tensor, s_bf.tensor, b_bf.tensor, out.tensor, null }) catch return -1;
            }
        } else {
            const RunnerQ2 = struct {
                fn run(ctx: *root.Context, enc: *ext.Encoder, xt: ext.Tensor, wt: ext.Tensor, st: ext.Tensor, bt: ext.Tensor, ot: ext.Tensor, sc: ?ext.Tensor) ext.Error!void {
                    return ext.ops.q2G64GemmWithScratch(ctx.dev, &ctx.pipelines, enc, xt, wt, st, bt, ot, sc);
                }
            };
            if (scratch_box) |sb_box| {
                encodeOp(&.{ x_bf, wb, s_bf, b_bf }, &.{ sb_box, out }, RunnerQ2.run, .{ x_bf.tensor, wb.tensor, s_bf.tensor, b_bf.tensor, out.tensor, scratch_opt }) catch return -1;
            } else {
                encodeOp(&.{ x_bf, wb, s_bf, b_bf }, &.{out}, RunnerQ2.run, .{ x_bf.tensor, wb.tensor, s_bf.tensor, b_bf.tensor, out.tensor, null }) catch return -1;
            }
        }
    } else {
        const pack: u32 = 32 / @as(u32, @intCast(b));
        const N: u32 = @intCast(wb.tensor.shape[0]);
        const K: u32 = @as(u32, @intCast(wb.tensor.shape[1])) * pack;
        const M: u32 = @intCast(x_bf.tensor.elemCount() / K);
        if (M > 0 and N > 0) {
            const params: QsGatherMmParams = .{
                .M = M,
                .N = N,
                .K = K,
                .E = 1,
                .lhs_rows = M,
                .has_lhs_idx = 0,
                .has_rhs_idx = 0,
                .transpose_w = 1,
                .group_size = @intCast(gs),
                .bits = @intCast(b),
                .lhs_is_u32 = 0,
                .rhs_is_u32 = 0,
            };
            const RunnerGen = struct {
                fn run(ctx: *root.Context, enc: *ext.Encoder, xt: ext.Tensor, wt: ext.Tensor, st: ext.Tensor, bt: ext.Tensor, ot: ext.Tensor, p: QsGatherMmParams) ext.Error!void {
                    const pso = try getElemPso(ctx.dev, &ctx.pipelines, "qs_qmm_affine_gen_bf16");
                    enc.setPipeline(pso);
                    try enc.setTensorReadOnly(xt, 0);
                    try enc.setTensorReadOnly(wt, 1);
                    try enc.setTensorReadOnly(st, 2);
                    try enc.setTensorReadOnly(bt, 3);
                    try enc.setTensor(ot, 4);
                    try enc.setValue(QsGatherMmParams, &p, 5);
                    try enc.dispatchThreadgroups(.{ p.M, ceilDiv(p.N, 8), 1 }, .{ 64, 1, 1 });
                }
            };
            encodeOp(&.{ x_bf, wb, s_bf, b_bf }, &.{out}, RunnerGen.run, .{ x_bf.tensor, wb.tensor, s_bf.tensor, b_bf.tensor, out.tensor, params }) catch return -1;
        }
    }

    if (xb_raw.tensor.dtype != .bfloat16) {
        const casted = castBox(out, xb_raw.tensor.dtype) catch return -1;
        assignResult(res, casted);
        return 0;
    }
    assignRetained(res, out);
    return 0;
}

fn runMatmulImpl(res: *mlx_array, a: mlx_array, b: mlx_array, c_opt: ?mlx_array, alpha: f32, beta: f32) c_int {
    const ab_raw = boxFromArr(a) orelse return -1;
    const bb_raw = boxFromArr(b) orelse return -1;
    if (ab_raw.storage == .empty or bb_raw.storage == .empty) return -1;
    if (ab_raw.tensor.ndim < 2 or bb_raw.tensor.ndim < 2) return -1;

    const dt = promoteDType(ab_raw.tensor.dtype, bb_raw.tensor.dtype);
    const ab = castBox(ab_raw, dt) catch return -1;
    defer ab.release();
    const bb = castBox(bb_raw, dt) catch return -1;
    defer bb.release();

    const a_nd = ab.tensor.ndim;
    const b_nd = bb.tensor.ndim;
    const M: u32 = @intCast(ab.tensor.shape[a_nd - 2]);
    const K: u32 = @intCast(ab.tensor.shape[a_nd - 1]);
    const bK: u32 = @intCast(bb.tensor.shape[b_nd - 2]);
    const N: u32 = @intCast(bb.tensor.shape[b_nd - 1]);
    if (K != bK) return -1;

    // Fast path: 2D or unit-batch weight `b` (e.g. [K, N], [1, K, N], or zero-copy transposed view of [..., N, K]) -> NAX!
    var b_unit_batch = true;
    for (0..b_nd - 2) |di| {
        if (bb.tensor.shape[di] != 1) {
            b_unit_batch = false;
            break;
        }
    }
    if (c_opt == null and alpha == 1.0 and dt == .bfloat16 and b_unit_batch and K > 0) {
        const a_batch_nd_fast: usize = @as(usize, a_nd) - 2;
        const b_batch_nd_fast: usize = @as(usize, b_nd) - 2;
        const out_batch_nd_fast: usize = @max(a_batch_nd_fast, b_batch_nd_fast);
        const out_nd_fast: usize = out_batch_nd_fast + 2;
        if (out_nd_fast <= ext.types.MAX_DIMS) {
            // Detect zero-copy transposed B view: shape [..., K, N] with last-2 strides [1, K] -> original [N, K] row-major!
            const b_sk_2 = bb.tensor.strides[b_nd - 2];
            const b_sn_2 = bb.tensor.strides[b_nd - 1];
            const b_is_nt = (K > 1 and N > 1 and b_sk_2 == 1 and b_sn_2 == @as(i64, @intCast(K)));
            const b_is_nn = !b_is_nt and bb.tensor.isRowContiguous();
            if (b_is_nt or b_is_nn) {
                var fast_out_dims: [ext.types.MAX_DIMS]i32 = @splat(1);
                for (0..a_batch_nd_fast) |di| {
                    fast_out_dims[out_batch_nd_fast - a_batch_nd_fast + di] = ab.tensor.shape[di];
                }
                fast_out_dims[out_batch_nd_fast] = @intCast(M);
                fast_out_dims[out_batch_nd_fast + 1] = @intCast(N);

                const a_was_transposed = !ab.tensor.isRowContiguous() and M > 1 and K > 1 and
                    ab.tensor.strides[a_nd - 2] == 1 and ab.tensor.strides[a_nd - 1] >= @as(i64, @intCast(M));
                const ab_fast = if (ab.tensor.isRowContiguous()) blk_af: {
                    ab.retain();
                    break :blk_af ab;
                } else (ensureContiguousBox(ab) catch return -1);
                defer ab_fast.release();

                const rt = getRuntime() catch return -1;
                const total_m: u32 = @intCast(ab_fast.tensor.elemCount() / K);
                if (total_m == 0 or N == 0) {
                    const empty_out = allocOutputBox(fast_out_dims[0..out_nd_fast], .bfloat16) catch return -1;
                    assignResult(res, empty_out);
                    return 0;
                }
                if (total_m == 1 and N == 1 and root.types.isMlxMathOrder() and
                    ab_fast.tensor.isRowContiguous() and bb.tensor.isRowContiguous())
                {
                    const out = allocOutputBox(fast_out_dims[0..out_nd_fast], .bfloat16) catch return -1;
                    const RunnerDot = struct {
                        fn run(ctx: *root.Context, enc: *ext.Encoder, at: ext.Tensor, bt: ext.Tensor, ot: ext.Tensor, k_v: u32) ext.Error!void {
                            return ext.ops.bf16DotProductMlx(ctx.dev, &ctx.pipelines, enc, at, bt, ot, k_v);
                        }
                    };
                    encodeOp(&.{ ab_fast, bb }, &.{out}, RunnerDot.run, .{ ab_fast.tensor, bb.tensor, out.tensor, K }) catch {
                        out.release();
                        return -1;
                    };
                    assignResult(res, out);
                    return 0;
                }
                const use_mlx_nax = (root.types.isMlxMathOrder() or rt.ctx.dev.vt.kind == .metal) and rt.ctx.dev.info.supportsNax() and
                    total_m > 1 and N > 1 and
                    !(b_is_nt and !a_was_transposed and ext.ops.canUseBf16GemvWideMlx(total_m, N, K, ab_fast.tensor.byte_offset, bb.tensor.byte_offset, K, K, 0, 0));
                if (use_mlx_nax) {
                    const out = allocOutputBox(fast_out_dims[0..out_nd_fast], .bfloat16) catch return -1;
                    var w_arg = bb.tensor;
                    w_arg.ndim = 2;
                    if (b_is_nt) {
                        w_arg.shape[0] = @intCast(N);
                        w_arg.shape[1] = @intCast(K);
                        w_arg.strides[0] = @intCast(K);
                        w_arg.strides[1] = 1;
                    } else {
                        w_arg.shape[0] = @intCast(K);
                        w_arg.shape[1] = @intCast(N);
                        w_arg.strides[0] = @intCast(N);
                        w_arg.strides[1] = 1;
                    }
                    // Stock MLX `matmul.cpp:995` skips `thin_nax` when `transpose_a == true`, falling through to `fused_nax`.
                    if (a_was_transposed and root.mlx_nax_gemm.selectKind(total_m, N, K, b_is_nt) == .thin) {
                        const lda_f: i32 = @intCast(K);
                        const ldb_f: i32 = @intCast(if (b_is_nt) K else N);
                        const ldd_f: i32 = @intCast(N);
                        const RunnerNaxNoThin = struct {
                            fn run(ctx: *root.Context, enc: *ext.Encoder, at: ext.Tensor, wt: ext.Tensor, ot: ext.Tensor, m_v: u32, n_v: u32, k_v: u32, lda_v: i32, ldb_v: i32, ldd_v: i32, tb: bool) ext.Error!void {
                                return root.mlx_nax_gemm.matmulFusedBatched(ctx.dev, &ctx.pipelines, enc, at, wt, ot, 1, m_v, n_v, k_v, lda_v, ldb_v, ldd_v, 0, 0, 0, tb);
                            }
                        };
                        encodeOp(&.{ ab_fast, bb }, &.{out}, RunnerNaxNoThin.run, .{ ab_fast.tensor, w_arg, out.tensor, total_m, N, K, lda_f, ldb_f, ldd_f, b_is_nt }) catch {
                            out.release();
                            return -1;
                        };
                        assignResult(res, out);
                        return 0;
                    }
                    const scratch_elems = root.mlx_nax_gemm.splitKScratchElemsFor(total_m, N, K, b_is_nt);
                    var scratch_box: ?*ArrayBox = null;
                    defer if (scratch_box) |sb| sb.release();
                    if (scratch_elems > 0) {
                        const s_len = std.math.cast(i32, scratch_elems) orelse {
                            out.release();
                            return -1;
                        };
                        scratch_box = allocOutputBox(&.{s_len}, .float32) catch {
                            out.release();
                            return -1;
                        };
                    }
                    const RunnerMlxNax = struct {
                        fn run(ctx: *root.Context, enc: *ext.Encoder, at: ext.Tensor, wt: ext.Tensor, ot: ext.Tensor, sc_opt: ?ext.Tensor, tb: bool) ext.Error!void {
                            return root.mlx_nax_gemm.bf16GemmMlxNax(ctx.dev, &ctx.pipelines, enc, at, wt, ot, sc_opt, tb);
                        }
                    };
                    if (scratch_box) |sb| {
                        encodeOp(&.{ ab_fast, bb }, &.{ sb, out }, RunnerMlxNax.run, .{ ab_fast.tensor, w_arg, out.tensor, sb.tensor, b_is_nt }) catch {
                            out.release();
                            return -1;
                        };
                    } else {
                        encodeOp(&.{ ab_fast, bb }, &.{out}, RunnerMlxNax.run, .{ ab_fast.tensor, w_arg, out.tensor, null, b_is_nt }) catch {
                            out.release();
                            return -1;
                        };
                    }
                    assignResult(res, out);
                    return 0;
                }
                if (b_is_nt) {
                    const out = allocOutputBox(fast_out_dims[0..out_nd_fast], .bfloat16) catch return -1;
                    var w_nk = bb.tensor;
                    w_nk.ndim = 2;
                    w_nk.shape[0] = @intCast(N);
                    w_nk.shape[1] = @intCast(K);
                    w_nk.strides[0] = @intCast(K);
                    w_nk.strides[1] = 1;
                    const RunnerNt = struct {
                        fn run(ctx: *root.Context, enc: *ext.Encoder, at: ext.Tensor, wt: ext.Tensor, ot: ext.Tensor) ext.Error!void {
                            return ext.ops.matmul(ctx.dev, &ctx.pipelines, enc, at, wt, ot, true);
                        }
                    };
                    encodeOp(&.{ ab_fast, bb }, &.{out}, RunnerNt.run, .{ ab_fast.tensor, w_nk, out.tensor }) catch {
                        out.release();
                        return -1;
                    };
                    assignResult(res, out);
                    return 0;
                }
                if (b_is_nn) {
                    const out = allocOutputBox(fast_out_dims[0..out_nd_fast], .bfloat16) catch return -1;
                    var w_kn = bb.tensor;
                    w_kn.ndim = 2;
                    w_kn.shape[0] = @intCast(K);
                    w_kn.shape[1] = @intCast(N);
                    w_kn.strides[0] = @intCast(N);
                    w_kn.strides[1] = 1;
                    const RunnerNn = struct {
                        fn run(ctx: *root.Context, enc: *ext.Encoder, at: ext.Tensor, bt: ext.Tensor, ot: ext.Tensor) ext.Error!void {
                            return ext.ops.matmul(ctx.dev, &ctx.pipelines, enc, at, bt, ot, false);
                        }
                    };
                    encodeOp(&.{ ab_fast, bb }, &.{out}, RunnerNn.run, .{ ab_fast.tensor, w_kn, out.tensor }) catch {
                        out.release();
                        return -1;
                    };
                    assignResult(res, out);
                    return 0;
                }
            }
        }
    }

    // General batched/strided matmul (`[B..., M, K] @ [B..., K, N]`)
    const a_batch_nd: usize = a_nd - 2;
    const b_batch_nd: usize = b_nd - 2;
    const out_batch_nd: usize = @max(a_batch_nd, b_batch_nd);
    const out_nd: usize = out_batch_nd + 2;
    if (out_nd > ext.types.MAX_DIMS) return -1;

    var out_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    var batch: u32 = 1;
    for (0..out_batch_nd) |i| {
        const da: i32 = if (i + a_batch_nd >= out_batch_nd) ab.tensor.shape[i + a_batch_nd - out_batch_nd] else 1;
        const db: i32 = if (i + b_batch_nd >= out_batch_nd) bb.tensor.shape[i + b_batch_nd - out_batch_nd] else 1;
        if (da != db and da != 1 and db != 1) return -1;
        out_dims[i] = @max(da, db);
        batch *= @intCast(out_dims[i]);
    }
    out_dims[out_batch_nd] = @intCast(M);
    out_dims[out_batch_nd + 1] = @intCast(N);

    const out = allocOutputBox(out_dims[0..out_nd], dt) catch return -1;
    defer out.release();
    if (batch == 0 or M == 0 or N == 0) {
        assignRetained(res, out);
        return 0;
    }

    // Compute batch strides (for multi-dim broadcast batch, materialize contiguous broadcast if needed)
    var a_work = ab;
    var b_work = bb;
    a_work.retain();
    b_work.retain();
    defer a_work.release();
    defer b_work.release();

    var a_sb: i64 = 0;
    var b_sb: i64 = 0;
    if (out_batch_nd == 1) {
        a_sb = if (a_batch_nd == 1 and ab.tensor.shape[0] == out_dims[0]) ab.tensor.strides[0] else 0;
        b_sb = if (b_batch_nd == 1 and bb.tensor.shape[0] == out_dims[0]) bb.tensor.strides[0] else 0;
    } else if (out_batch_nd > 1) {
        // Check if multi-dim batch collapses cleanly into a single linear batch stride `(a_sb, b_sb)`
        // without copying (preserving `b_nt` for `[1, H, M, K] @ [1, H, K, N]` and contiguous `[B, H, ...]`).
        var can_collapse = true;
        var has_stride = false;
        var cur_a_sb: i64 = 0;
        var cur_b_sb: i64 = 0;
        var exp_a_s: i64 = 0;
        var exp_b_s: i64 = 0;
        var b_idx: usize = out_batch_nd;
        while (b_idx > 0) {
            b_idx -= 1;
            const od: i64 = out_dims[b_idx];
            if (od <= 1) continue;
            const a_has = (b_idx + a_batch_nd >= out_batch_nd);
            const b_has = (b_idx + b_batch_nd >= out_batch_nd);
            const a_s: i64 = if (a_has and ab.tensor.shape[b_idx + a_batch_nd - out_batch_nd] == out_dims[b_idx])
                ab.tensor.strides[b_idx + a_batch_nd - out_batch_nd]
            else
                0;
            const b_s: i64 = if (b_has and bb.tensor.shape[b_idx + b_batch_nd - out_batch_nd] == out_dims[b_idx])
                bb.tensor.strides[b_idx + b_batch_nd - out_batch_nd]
            else
                0;
            if (!has_stride) {
                cur_a_sb = a_s;
                cur_b_sb = b_s;
                exp_a_s = a_s * od;
                exp_b_s = b_s * od;
                has_stride = true;
            } else {
                if (a_s != exp_a_s or b_s != exp_b_s) {
                    can_collapse = false;
                    break;
                }
                exp_a_s *= od;
                exp_b_s *= od;
            }
        }
        if (can_collapse) {
            a_sb = cur_a_sb;
            b_sb = cur_b_sb;
        } else {
            var a_bsh: [ext.types.MAX_DIMS]c_int = @splat(0);
            for (0..out_batch_nd) |i| a_bsh[i] = @intCast(out_dims[i]);
            a_bsh[out_batch_nd] = @intCast(M);
            a_bsh[out_batch_nd + 1] = @intCast(K);
            var a_bc = mlx_array_new();
            defer _ = mlx_array_free(a_bc);
            if (mlx_broadcast_to(&a_bc, arrFromBox(ab), &a_bsh, out_nd, mlx_default_gpu_stream_new()) != 0) return -1;
            const a_c = ensureContiguousBox(boxFromArr(a_bc).?) catch return -1;
            a_work.release();
            a_work = a_c;
            a_sb = @as(i64, @intCast(M)) * @as(i64, @intCast(K));

            const bb_was_nt = (N > 1 and bb.tensor.strides[b_nd - 2] == 1 and bb.tensor.strides[b_nd - 1] >= @as(i64, @intCast(K)));
            if (bb_was_nt) {
                var b_bsh_nk: [ext.types.MAX_DIMS]c_int = @splat(0);
                for (0..out_batch_nd) |i| b_bsh_nk[i] = @intCast(out_dims[i]);
                b_bsh_nk[out_batch_nd] = @intCast(N);
                b_bsh_nk[out_batch_nd + 1] = @intCast(K);
                var b_nk = mlx_array_new();
                defer _ = mlx_array_free(b_nk);
                if (mlx_swapaxes(&b_nk, arrFromBox(bb), -1, -2, mlx_default_gpu_stream_new()) != 0) return -1;
                var b_bc = mlx_array_new();
                defer _ = mlx_array_free(b_bc);
                if (mlx_broadcast_to(&b_bc, b_nk, &b_bsh_nk, out_nd, mlx_default_gpu_stream_new()) != 0) return -1;
                const b_c_nk = ensureContiguousBox(boxFromArr(b_bc).?) catch return -1;
                defer b_c_nk.release();
                var b_kn_view = mlx_array_new();
                defer _ = mlx_array_free(b_kn_view);
                if (mlx_swapaxes(&b_kn_view, arrFromBox(b_c_nk), -1, -2, mlx_default_gpu_stream_new()) != 0) return -1;
                const b_kn_box = boxFromArr(b_kn_view).?;
                b_kn_box.retain();
                b_work.release();
                b_work = b_kn_box;
                b_sb = @as(i64, @intCast(K)) * @as(i64, @intCast(N));
            } else {
                var b_bsh: [ext.types.MAX_DIMS]c_int = @splat(0);
                for (0..out_batch_nd) |i| b_bsh[i] = @intCast(out_dims[i]);
                b_bsh[out_batch_nd] = @intCast(K);
                b_bsh[out_batch_nd + 1] = @intCast(N);
                var b_bc = mlx_array_new();
                defer _ = mlx_array_free(b_bc);
                if (mlx_broadcast_to(&b_bc, arrFromBox(bb), &b_bsh, out_nd, mlx_default_gpu_stream_new()) != 0) return -1;
                const b_c = ensureContiguousBox(boxFromArr(b_bc).?) catch return -1;
                b_work.release();
                b_work = b_c;
                b_sb = @as(i64, @intCast(K)) * @as(i64, @intCast(N));
            }
        }
    }

    var c_box: ?*ArrayBox = null;
    defer if (c_box) |cb| cb.release();
    if (c_opt) |ca| {
        const cb_raw = boxFromArr(ca) orelse return -1;
        if (cb_raw.storage != .empty) {
            const c_cast = castBox(cb_raw, dt) catch return -1;
            defer c_cast.release();
            var c_sh: [ext.types.MAX_DIMS]c_int = @splat(0);
            for (0..out_nd) |i| c_sh[i] = @intCast(out_dims[i]);
            var c_bc = mlx_array_new();
            defer _ = mlx_array_free(c_bc);
            if (mlx_broadcast_to(&c_bc, arrFromBox(c_cast), &c_sh, out_nd, mlx_default_gpu_stream_new()) != 0) return -1;
            c_box = ensureContiguousBox(boxFromArr(c_bc).?) catch return -1;
        }
    }

    // Exact MLX MathOrder batched BF16 dispatch matching Stock MLX `matmul.cpp:1621-1683`:
    // 1) `dot_product` (`M == 1 && N == 1 && batch == 1`)
    // 2) `gemv_wide` (`!a_nt && b_nt && canUseBf16GemvWideMlx(...)`, critical for unfused SDPA `Q @ K^T`!)
    // 3) `gemv` (`M == 1 || N == 1`)
    // 4) `steel_matmul_regular_axpby_nax` (`M > 1 && N > 1` on NAX GPUs)
    const is_metal_fast_nax = blk_mn: {
        const rt_mn = getRuntime() catch break :blk_mn false;
        break :blk_mn rt_mn.ctx.dev.vt.kind == .metal;
    };
    if (dt == .bfloat16 and c_box == null and alpha == 1.0 and beta == 0.0 and
        K > 0 and (root.types.isMlxMathOrder() or is_metal_fast_nax))
    {
        var a_t0 = a_work.tensor;
        var a_sm = a_t0.strides[a_t0.ndim - 2];
        var a_sk = a_t0.strides[a_t0.ndim - 1];
        const a_nn_ok = if (M == 1) (K == 1 or a_sk == 1) else (a_sk == 1 and a_sm >= @as(i64, @intCast(K)));
        var a_nt = (!a_nn_ok and M > 1 and a_sm == 1 and a_sk >= @as(i64, @intCast(M)));
        if (!(a_nn_ok or a_nt)) {
            const a_c = ensureContiguousBox(a_work) catch return -1;
            a_work.release();
            a_work = a_c;
            a_t0 = a_work.tensor;
            a_sm = a_t0.strides[a_t0.ndim - 2];
            a_sk = a_t0.strides[a_t0.ndim - 1];
            a_nt = false;
            if (a_sb != 0) a_sb = @as(i64, @intCast(M)) * @as(i64, @intCast(K));
        }

        var b_t0 = b_work.tensor;
        var b_sk = b_t0.strides[b_t0.ndim - 2];
        var b_sn = b_t0.strides[b_t0.ndim - 1];
        const b_nn_ok = if (N == 1) (K == 1 or b_sk == 1) else (b_sn == 1 and (K == 1 or b_sk >= @as(i64, @intCast(N))));
        var b_nt = (!b_nn_ok and N > 1 and b_sk == 1 and b_sn >= @as(i64, @intCast(K)));
        if (!(b_nn_ok or b_nt)) {
            const b_c = ensureContiguousBox(b_work) catch return -1;
            b_work.release();
            b_work = b_c;
            b_t0 = b_work.tensor;
            b_sk = b_t0.strides[b_t0.ndim - 2];
            b_sn = b_t0.strides[b_t0.ndim - 1];
            b_nt = false;
            if (b_sb != 0) b_sb = @as(i64, @intCast(K)) * @as(i64, @intCast(N));
        }

        const a_ld_u: u32 = @intCast(if (a_nt) a_sk else if (M == 1) @as(i64, @intCast(K)) else a_sm);
        const b_ld_u: u32 = @intCast(if (b_nt) b_sn else if (K == 1) @as(i64, @intCast(N)) else b_sk);
        const d_sb: i64 = @as(i64, @intCast(M)) * @as(i64, @intCast(N));

        if (M == 1 and N == 1 and batch == 1) {
            const RunnerDotB = struct {
                fn run(ctx: *root.Context, enc: *ext.Encoder, at: ext.Tensor, bt: ext.Tensor, ot: ext.Tensor, k_v: u32) ext.Error!void {
                    return ext.ops.bf16DotProductMlx(ctx.dev, &ctx.pipelines, enc, at, bt, ot, k_v);
                }
            };
            encodeOp(&.{ a_work, b_work }, &.{out}, RunnerDotB.run, .{ a_t0, b_t0, out.tensor, K }) catch return -1;
            assignRetained(res, out);
            return 0;
        }

        if (!a_nt and b_nt and ext.ops.canUseBf16GemvWideMlx(M, N, K, a_t0.byte_offset, b_t0.byte_offset, a_ld_u, b_ld_u, a_sb, b_sb)) {
            const RunnerGemvWideB = struct {
                fn run(
                    ctx: *root.Context,
                    enc: *ext.Encoder,
                    at: ext.Tensor,
                    bt: ext.Tensor,
                    ot: ext.Tensor,
                    b_cnt: u32,
                    m_v: u32,
                    n_v: u32,
                    k_v: u32,
                    ald: u32,
                    bld: u32,
                    asb: i64,
                    bsb: i64,
                    dsb: i64,
                ) ext.Error!void {
                    return ext.ops.bf16GemvWideBatchedMlx(ctx.dev, &ctx.pipelines, enc, at, bt, ot, b_cnt, m_v, n_v, k_v, ald, bld, asb, bsb, dsb);
                }
            };
            encodeOp(&.{ a_work, b_work }, &.{out}, RunnerGemvWideB.run, .{
                a_t0, b_t0, out.tensor, batch, M, N, K, a_ld_u, b_ld_u, a_sb, b_sb, d_sb,
            }) catch return -1;
            assignRetained(res, out);
            return 0;
        }

        if (M == 1 or N == 1) {
            const is_b_matrix = (N != 1);
            const mat_t = if (is_b_matrix) b_t0 else a_t0;
            const vec_t = if (is_b_matrix) a_t0 else b_t0;
            const out_vec_sz: u32 = if (is_b_matrix) N else M;
            const mat_ld_u: u32 = if (is_b_matrix) b_ld_u else a_ld_u;
            const vec_bs: i64 = if (is_b_matrix) a_sb else b_sb;
            const mat_bs: i64 = if (is_b_matrix) b_sb else a_sb;
            const tr_mat: bool = if (is_b_matrix) !b_nt else a_nt;
            const RunnerGemvB = struct {
                fn run(
                    ctx: *root.Context,
                    enc: *ext.Encoder,
                    mt: ext.Tensor,
                    vt: ext.Tensor,
                    ot: ext.Tensor,
                    b_cnt: u32,
                    in_sz: u32,
                    out_sz: u32,
                    mld: u32,
                    vbs: i64,
                    mbs: i64,
                    obs: i64,
                    tm: bool,
                ) ext.Error!void {
                    return ext.ops.bf16GemvMlx(ctx.dev, &ctx.pipelines, enc, mt, vt, ot, b_cnt, in_sz, out_sz, mld, vbs, mbs, obs, tm);
                }
            };
            encodeOp(&.{ a_work, b_work }, &.{out}, RunnerGemvB.run, .{
                mat_t, vec_t, out.tensor, batch, K, out_vec_sz, mat_ld_u, vec_bs, mat_bs, d_sb, tr_mat,
            }) catch return -1;
            assignRetained(res, out);
            return 0;
        }

        const rt_b = getRuntime() catch return -1;
        if (rt_b.ctx.dev.info.supportsNax()) {
            // `matmulFusedBatched` requires `transpose_a == false`; materialize col-major `a_work` contiguous.
            if (a_nt) {
                const a_c = ensureContiguousBox(a_work) catch return -1;
                a_work.release();
                a_work = a_c;
                a_t0 = a_work.tensor;
                a_sm = a_t0.strides[a_t0.ndim - 2];
                if (a_sb != 0) a_sb = @as(i64, @intCast(M)) * @as(i64, @intCast(K));
            }
            const lda_i: i32 = std.math.cast(i32, a_sm) orelse return -1;
            const ldb_i: i32 = std.math.cast(i32, b_ld_u) orelse return -1;
            const ldd_i: i32 = std.math.cast(i32, N) orelse return -1;
            const RunnerNaxBatched = struct {
                fn run(
                    ctx: *root.Context,
                    enc: *ext.Encoder,
                    at: ext.Tensor,
                    bt: ext.Tensor,
                    ot: ext.Tensor,
                    b_cnt: u32,
                    m_v: u32,
                    n_v: u32,
                    k_v: u32,
                    lda_v: i32,
                    ldb_v: i32,
                    ldd_v: i32,
                    asb: i64,
                    bsb: i64,
                    dsb: i64,
                    tb: bool,
                ) ext.Error!void {
                    return root.mlx_nax_gemm.matmulFusedBatched(
                        ctx.dev,
                        &ctx.pipelines,
                        enc,
                        at,
                        bt,
                        ot,
                        b_cnt,
                        m_v,
                        n_v,
                        k_v,
                        lda_v,
                        ldb_v,
                        ldd_v,
                        asb,
                        bsb,
                        dsb,
                        tb,
                    );
                }
            };
            encodeOp(&.{ a_work, b_work }, &.{out}, RunnerNaxBatched.run, .{
                a_t0, b_t0, out.tensor, batch, M, N, K, lda_i, ldb_i, ldd_i, a_sb, b_sb, d_sb, b_nt,
            }) catch return -1;
            assignRetained(res, out);
            return 0;
        }
    }

    const fn_name: [:0]const u8 = switch (dt) {
        .bfloat16 => "qs_matmul_gen_bf16",
        .float32 => "qs_matmul_gen_f32",
        .float16 => "qs_matmul_gen_f16",
        else => return -1,
    };
    const a_t = a_work.tensor;
    const b_t = b_work.tensor;
    const params: QsMatmulGenParams = .{
        .batch = batch,
        .M = M,
        .N = N,
        .K = K,
        .a_sb = a_sb,
        .a_sm = a_t.strides[a_t.ndim - 2],
        .a_sk = a_t.strides[a_t.ndim - 1],
        .b_sb = b_sb,
        .b_sk = b_t.strides[b_t.ndim - 2],
        .b_sn = b_t.strides[b_t.ndim - 1],
        .alpha = alpha,
        .beta = beta,
        .has_c = if (c_box != null) 1 else 0,
    };
    const c_t = if (c_box) |cb| cb.tensor else a_t;
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, at: ext.Tensor, bt: ext.Tensor, ct: ext.Tensor, ot: ext.Tensor, p: QsMatmulGenParams, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(at, 0);
            try enc.setTensorReadOnly(bt, 1);
            try enc.setTensorReadOnly(ct, 2);
            try enc.setTensor(ot, 3);
            try enc.setValue(QsMatmulGenParams, &p, 4);
            try enc.dispatchThreadgroups(.{ p.M, ceilDiv(p.N, 8), p.batch }, .{ 64, 1, 1 });
        }
    };
    if (c_box) |cb| {
        encodeOp(&.{ a_work, b_work, cb }, &.{out}, Runner.run, .{ a_t, b_t, c_t, out.tensor, params, fn_name }) catch return -1;
    } else {
        encodeOp(&.{ a_work, b_work }, &.{out}, Runner.run, .{ a_t, b_t, c_t, out.tensor, params, fn_name }) catch return -1;
    }
    assignRetained(res, out);
    return 0;
}

pub fn mlx_matmul(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const scope = ScopedOpStream.enter(s);
    defer scope.exit();
    return runMatmulImpl(res, a, b, null, 1.0, 0.0);
}

pub fn mlx_addmm(res: *mlx_array, c: mlx_array, a: mlx_array, b: mlx_array, alpha: f32, beta: f32, s: mlx_stream) callconv(.c) c_int {
    const scope = ScopedOpStream.enter(s);
    defer scope.exit();
    return runMatmulImpl(res, a, b, c, alpha, beta);
}

pub fn mlx_gather_mm(
    res: *mlx_array,
    a: mlx_array,
    b: mlx_array,
    lhs_indices: mlx_array,
    rhs_indices: mlx_array,
    sorted_indices: bool,
    s: mlx_stream,
) callconv(.c) c_int {
    const scope = ScopedOpStream.enter(s);
    defer scope.exit();
    _ = sorted_indices;
    const ab_raw = boxFromArr(a) orelse return -1;
    const bb_raw = boxFromArr(b) orelse return -1;
    if (ab_raw.storage == .empty or bb_raw.storage == .empty or bb_raw.tensor.ndim != 3) return -1;

    const ab_c = ensureContiguousBox(ab_raw) catch return -1;
    defer ab_c.release();
    const bb_c = ensureContiguousBox(bb_raw) catch return -1;
    defer bb_c.release();
    const ab = castBox(ab_c, .bfloat16) catch return -1;
    defer ab.release();
    const bb = castBox(bb_c, .bfloat16) catch return -1;
    defer bb.release();

    const E: u32 = @intCast(bb.tensor.shape[0]);
    const K: u32 = @intCast(bb.tensor.shape[1]);
    const N: u32 = @intCast(bb.tensor.shape[2]);
    if (K == 0 or E == 0 or ab.tensor.ndim < 2 or ab.tensor.shape[ab.tensor.ndim - 1] != @as(i32, @intCast(K))) return -1;
    const lhs_rows: u32 = @intCast(ab.tensor.elemCount() / K);

    const lhs_b_raw = boxFromArr(lhs_indices);
    const rhs_b_raw = boxFromArr(rhs_indices);
    const has_lhs = (lhs_b_raw != null and lhs_b_raw.?.storage != .empty);
    const has_rhs = (rhs_b_raw != null and rhs_b_raw.?.storage != .empty);
    if ((has_lhs or has_rhs) and ab.tensor.shape[ab.tensor.ndim - 2] != 1) {
        return failErr("mlx_gather_mm: indexed gather_mm requires a.shape[-2] == 1");
    }

    var lhs_c: ?*ArrayBox = null;
    defer if (lhs_c) |l| l.release();
    var rhs_c: ?*ArrayBox = null;
    defer if (rhs_c) |r| r.release();
    if (has_lhs) lhs_c = ensureContiguousBox(lhs_b_raw.?) catch return -1;
    if (has_rhs) rhs_c = ensureContiguousBox(rhs_b_raw.?) catch return -1;

    const M: u32 = if (rhs_c) |rc| @intCast(rc.tensor.elemCount()) else if (lhs_c) |lc| @intCast(lc.tensor.elemCount()) else lhs_rows;
    var out_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    var out_nd: usize = 0;
    if (rhs_c) |rc| {
        if (@as(usize, rc.tensor.ndim) + 2 > ext.types.MAX_DIMS) {
            return failErr("mlx_gather_mm: output ndim exceeds MAX_DIMS");
        }
        for (0..rc.tensor.ndim) |i| out_dims[i] = rc.tensor.shape[i];
        out_dims[rc.tensor.ndim] = ab.tensor.shape[ab.tensor.ndim - 2];
        out_dims[rc.tensor.ndim + 1] = @intCast(N);
        out_nd = @as(usize, rc.tensor.ndim) + 2;
    } else {
        out_dims = ab.tensor.shape;
        out_dims[ab.tensor.ndim - 1] = @intCast(N);
        out_nd = ab.tensor.ndim;
    }

    const out = allocOutputBox(out_dims[0..out_nd], .bfloat16) catch return -1;
    defer out.release();
    if (M > 0 and N > 0) {
        if (lhs_rows == 0) return -1;
        const params: QsGatherMmParams = .{
            .M = M,
            .N = N,
            .K = K,
            .E = E,
            .lhs_rows = lhs_rows,
            .has_lhs_idx = if (has_lhs) 1 else 0,
            .has_rhs_idx = if (has_rhs) 1 else 0,
            .transpose_w = 0,
            .group_size = 0,
            .bits = 0,
            .lhs_is_u32 = if (lhs_c != null and lhs_c.?.tensor.dtype == .uint32) 1 else 0,
            .rhs_is_u32 = if (rhs_c != null and rhs_c.?.tensor.dtype == .uint32) 1 else 0,
        };
        const lt = if (lhs_c) |lc| lc.tensor else ab.tensor;
        const rt_t = if (rhs_c) |rc| rc.tensor else ab.tensor;
        const Runner = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, xt: ext.Tensor, wt: ext.Tensor, l_t: ext.Tensor, r_t: ext.Tensor, ot: ext.Tensor, p: QsGatherMmParams) ext.Error!void {
                const pso = try getElemPso(ctx.dev, &ctx.pipelines, "qs_gather_mm_bf16");
                enc.setPipeline(pso);
                try enc.setTensorReadOnly(xt, 0);
                try enc.setTensorReadOnly(wt, 1);
                try enc.setTensorReadOnly(l_t, 2);
                try enc.setTensorReadOnly(r_t, 3);
                try enc.setTensor(ot, 4);
                try enc.setValue(QsGatherMmParams, &p, 5);
                try enc.dispatchThreadgroups(.{ p.M, ceilDiv(p.N, 8), 1 }, .{ 64, 1, 1 });
            }
        };
        var ins_buf: [4]*ArrayBox = undefined;
        var n_ins: usize = 0;
        ins_buf[n_ins] = ab; n_ins += 1;
        ins_buf[n_ins] = bb; n_ins += 1;
        if (lhs_c) |lc| { ins_buf[n_ins] = lc; n_ins += 1; }
        if (rhs_c) |rc| { ins_buf[n_ins] = rc; n_ins += 1; }
        encodeOp(ins_buf[0..n_ins], &.{out}, Runner.run, .{ ab.tensor, bb.tensor, lt, rt_t, out.tensor, params }) catch return -1;
    }

    if (ab_raw.tensor.dtype != .bfloat16) {
        const casted = castBox(out, ab_raw.tensor.dtype) catch return -1;
        assignResult(res, casted);
        return 0;
    }
    assignRetained(res, out);
    return 0;
}

pub fn mlx_gather_qmm(
    res: *mlx_array,
    x: mlx_array,
    w: mlx_array,
    scales: mlx_array,
    biases: mlx_array,
    lhs_indices: mlx_array,
    rhs_indices: mlx_array,
    transpose_w: bool,
    group_size: mlx_optional_int,
    bits: mlx_optional_int,
    mode: ?[*:0]const u8,
    global_scale: mlx_array,
    sorted_indices: bool,
    _: mlx_stream,
) callconv(.c) c_int {
    if (boxFromArr(global_scale)) |gs_box| {
        if (gs_box.storage != .empty) return failErr("mlx_gather_qmm: global_scale is unsupported");
    }
    _ = sorted_indices;
    if (!transpose_w) return -1;
    if (mode) |m| {
        if (!std.mem.eql(u8, std.mem.span(m), "affine")) return -1;
    }
    const gs: u32 = @intCast(if (group_size.has_value) group_size.value else 64);
    const b: u32 = @intCast(if (bits.has_value) bits.value else 4);
    if (b != 2 and b != 4 and b != 8) return -1;

    const xb_raw = boxFromArr(x) orelse return -1;
    const wb_raw = boxFromArr(w) orelse return -1;
    const sb_raw = boxFromArr(scales) orelse return -1;
    const bb_raw = boxFromArr(biases) orelse return -1;
    if (xb_raw.storage == .empty or wb_raw.storage == .empty or sb_raw.storage == .empty or bb_raw.storage == .empty) return -1;
    if (wb_raw.tensor.ndim != 3) return -1;

    const xb_c = ensureContiguousBox(xb_raw) catch return -1;
    defer xb_c.release();
    const xb = castBox(xb_c, .bfloat16) catch return -1;
    defer xb.release();
    const wb = ensureContiguousBox(wb_raw) catch return -1;
    defer wb.release();
    const sb_c = ensureContiguousBox(sb_raw) catch return -1;
    defer sb_c.release();
    const sb = castBox(sb_c, .bfloat16) catch return -1;
    defer sb.release();
    const bb_c = ensureContiguousBox(bb_raw) catch return -1;
    defer bb_c.release();
    const bb = castBox(bb_c, .bfloat16) catch return -1;
    defer bb.release();

    const pack: u32 = 32 / b;
    const E: u32 = @intCast(wb.tensor.shape[0]);
    const N: u32 = @intCast(wb.tensor.shape[1]);
    const K: u32 = @as(u32, @intCast(wb.tensor.shape[2])) * pack;
    if (K == 0 or E == 0 or xb.tensor.ndim < 2 or xb.tensor.shape[xb.tensor.ndim - 1] != @as(i32, @intCast(K))) return -1;
    const lhs_rows: u32 = @intCast(xb.tensor.elemCount() / K);

    const lhs_b_raw = boxFromArr(lhs_indices);
    const rhs_b_raw = boxFromArr(rhs_indices);
    const has_lhs = (lhs_b_raw != null and lhs_b_raw.?.storage != .empty);
    const has_rhs = (rhs_b_raw != null and rhs_b_raw.?.storage != .empty);
    if ((has_lhs or has_rhs) and xb.tensor.shape[xb.tensor.ndim - 2] != 1) {
        return failErr("mlx_gather_qmm: indexed gather_qmm requires x.shape[-2] == 1");
    }

    var lhs_c: ?*ArrayBox = null;
    defer if (lhs_c) |l| l.release();
    var rhs_c: ?*ArrayBox = null;
    defer if (rhs_c) |r| r.release();
    if (has_lhs) lhs_c = ensureContiguousBox(lhs_b_raw.?) catch return -1;
    if (has_rhs) rhs_c = ensureContiguousBox(rhs_b_raw.?) catch return -1;

    const M: u32 = if (rhs_c) |rc| @intCast(rc.tensor.elemCount()) else if (lhs_c) |lc| @intCast(lc.tensor.elemCount()) else lhs_rows;
    var out_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    var out_nd: usize = 0;
    if (rhs_c) |rc| {
        if (@as(usize, rc.tensor.ndim) + 2 > ext.types.MAX_DIMS) {
            return failErr("mlx_gather_qmm: output ndim exceeds MAX_DIMS");
        }
        for (0..rc.tensor.ndim) |i| out_dims[i] = rc.tensor.shape[i];
        out_dims[rc.tensor.ndim] = xb.tensor.shape[xb.tensor.ndim - 2];
        out_dims[rc.tensor.ndim + 1] = @intCast(N);
        out_nd = @as(usize, rc.tensor.ndim) + 2;
    } else {
        out_dims = xb.tensor.shape;
        out_dims[xb.tensor.ndim - 1] = @intCast(N);
        out_nd = xb.tensor.ndim;
    }

    const out = allocOutputBox(out_dims[0..out_nd], .bfloat16) catch return -1;
    defer out.release();
    if (M > 0 and N > 0) {
        if (lhs_rows == 0) return -1;
        const params: QsGatherMmParams = .{
            .M = M,
            .N = N,
            .K = K,
            .E = E,
            .lhs_rows = lhs_rows,
            .has_lhs_idx = if (has_lhs) 1 else 0,
            .has_rhs_idx = if (has_rhs) 1 else 0,
            .transpose_w = 1,
            .group_size = gs,
            .bits = b,
            .lhs_is_u32 = if (lhs_c != null and lhs_c.?.tensor.dtype == .uint32) 1 else 0,
            .rhs_is_u32 = if (rhs_c != null and rhs_c.?.tensor.dtype == .uint32) 1 else 0,
        };
        const lt = if (lhs_c) |lc| lc.tensor else xb.tensor;
        const rt_t = if (rhs_c) |rc| rc.tensor else xb.tensor;
        const Runner = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, xt: ext.Tensor, wt: ext.Tensor, st: ext.Tensor, bt: ext.Tensor, l_t: ext.Tensor, r_t: ext.Tensor, ot: ext.Tensor, p: QsGatherMmParams) ext.Error!void {
                const pso = try getElemPso(ctx.dev, &ctx.pipelines, "qs_gather_qmm_affine_bf16");
                enc.setPipeline(pso);
                try enc.setTensorReadOnly(xt, 0);
                try enc.setTensorReadOnly(wt, 1);
                try enc.setTensorReadOnly(st, 2);
                try enc.setTensorReadOnly(bt, 3);
                try enc.setTensorReadOnly(l_t, 4);
                try enc.setTensorReadOnly(r_t, 5);
                try enc.setTensor(ot, 6);
                try enc.setValue(QsGatherMmParams, &p, 7);
                try enc.dispatchThreadgroups(.{ p.M, ceilDiv(p.N, 8), 1 }, .{ 64, 1, 1 });
            }
        };
        var ins_buf: [6]*ArrayBox = undefined;
        var n_ins: usize = 0;
        ins_buf[n_ins] = xb; n_ins += 1;
        ins_buf[n_ins] = wb; n_ins += 1;
        ins_buf[n_ins] = sb; n_ins += 1;
        ins_buf[n_ins] = bb; n_ins += 1;
        if (lhs_c) |lc| { ins_buf[n_ins] = lc; n_ins += 1; }
        if (rhs_c) |rc| { ins_buf[n_ins] = rc; n_ins += 1; }
        encodeOp(ins_buf[0..n_ins], &.{out}, Runner.run, .{ xb.tensor, wb.tensor, sb.tensor, bb.tensor, lt, rt_t, out.tensor, params }) catch return -1;
    }

    if (xb_raw.tensor.dtype != .bfloat16) {
        const casted = castBox(out, xb_raw.tensor.dtype) catch return -1;
        assignResult(res, casted);
        return 0;
    }
    assignRetained(res, out);
    return 0;
}

pub fn mlx_conv1d(
    res: *mlx_array,
    input: mlx_array,
    weight: mlx_array,
    stride: c_int,
    padding: c_int,
    dilation: c_int,
    groups: c_int,
    _: mlx_stream,
) callconv(.c) c_int {
    if (stride <= 0 or dilation <= 0 or groups <= 0) return failErr("mlx_conv1d: stride, dilation, and groups must be positive");
    const xb_raw = boxFromArr(input) orelse return -1;
    const wb_raw = boxFromArr(weight) orelse return -1;
    if (xb_raw.storage == .empty or wb_raw.storage == .empty) return -1;
    if (xb_raw.tensor.ndim != 3 or wb_raw.tensor.ndim != 3) return -1;

    const work_dt: ext.DType = if (xb_raw.tensor.dtype == .bfloat16 and wb_raw.tensor.dtype == .bfloat16) .bfloat16 else .float32;
    const xb_c = ensureContiguousBox(xb_raw) catch return -1;
    defer xb_c.release();
    const xb = castBox(xb_c, work_dt) catch return -1;
    defer xb.release();
    const wb_c = ensureContiguousBox(wb_raw) catch return -1;
    defer wb_c.release();
    const wb = castBox(wb_c, work_dt) catch return -1;
    defer wb.release();

    const N: i64 = xb.tensor.shape[0];
    const L_in: i64 = xb.tensor.shape[1];
    const C_in: i64 = xb.tensor.shape[2];
    const C_out: i64 = wb.tensor.shape[0];
    const K_w: i64 = wb.tensor.shape[1];
    const g64: i64 = groups;
    if (N < 0 or L_in < 0 or C_in < 0 or C_out < 0 or K_w <= 0) return failErr("mlx_conv1d: invalid input or weight shape");
    if (@rem(C_in, g64) != 0 or @rem(C_out, g64) != 0) return failErr("mlx_conv1d: C_in and C_out must be divisible by groups");
    if (wb.tensor.shape[2] != @divExact(C_in, g64)) return failErr("mlx_conv1d: weight shape[2] must equal C_in / groups");
    const numer = L_in + 2 * @as(i64, padding) - @as(i64, dilation) * (K_w - 1) - 1;
    if (numer < 0) return failErr("mlx_conv1d: output length is negative");
    const L_out: i64 = @divFloor(numer, stride) + 1;

    const out_dims = [_]i32{ @intCast(N), @intCast(L_out), @intCast(C_out) };
    const out = allocOutputBox(&out_dims, work_dt) catch return -1;
    defer out.release();
    if (N > 0 and L_out > 0 and C_out > 0) {
        const fn_name: [:0]const u8 = if (work_dt == .bfloat16) "qs_conv1d_bf16" else "qs_conv1d_f32";
        const params: QsConv1dParams = .{
            .N = @intCast(N),
            .L_in = @intCast(L_in),
            .C_in = @intCast(C_in),
            .L_out = @intCast(L_out),
            .C_out = @intCast(C_out),
            .K_w = @intCast(K_w),
            .stride = @intCast(stride),
            .padding = @intCast(padding),
            .dilation = @intCast(dilation),
            .groups = @intCast(groups),
        };
        const Runner = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, xt: ext.Tensor, wt: ext.Tensor, ot: ext.Tensor, p: QsConv1dParams, nm: [:0]const u8) ext.Error!void {
                const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
                enc.setPipeline(pso);
                try enc.setTensorReadOnly(xt, 0);
                try enc.setTensorReadOnly(wt, 1);
                try enc.setTensor(ot, 2);
                try enc.setValue(QsConv1dParams, &p, 3);
                try enc.dispatchThreads(.{ p.C_out, p.L_out, p.N }, .{ @min(p.C_out, 64), @min(p.L_out, 4), 1 });
            }
        };
        encodeOp(&.{ xb, wb }, &.{out}, Runner.run, .{ xb.tensor, wb.tensor, out.tensor, params, fn_name }) catch return -1;
    }

    if (work_dt != xb_raw.tensor.dtype) {
        const casted = castBox(out, xb_raw.tensor.dtype) catch return -1;
        assignResult(res, casted);
        return 0;
    }
    assignRetained(res, out);
    return 0;
}

// ── Fast NN Ops: RMSNorm, RoPE, RoPE Dynamic, SDPA ───────────────────────────

pub fn mlx_fast_rms_norm(res: *mlx_array, x: mlx_array, weight: mlx_array, eps: f32, s: mlx_stream) callconv(.c) c_int {
    const scope = ScopedOpStream.enter(s);
    defer scope.exit();
    const xb_raw = boxFromArr(x) orelse return -1;
    if (xb_raw.storage == .empty) return -1;
    const xb = ensureContiguousBox(xb_raw) catch return -1;
    defer xb.release();
    const wb_raw = boxFromArr(weight);
    var wb_c: ?*ArrayBox = null;
    defer if (wb_c) |w| w.release();
    if (wb_raw != null and wb_raw.?.storage != .empty) {
        const wc = castBox(wb_raw.?, xb.tensor.dtype) catch return -1;
        defer wc.release();
        wb_c = ensureContiguousBox(wc) catch return -1;
    }
    const w_tensor: ?ext.Tensor = if (wb_c) |w| w.tensor else null;
    const out = allocOutputBox(xb.tensor.shapeSlice(), xb.tensor.dtype) catch return -1;
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, xt: ext.Tensor, wt: ?ext.Tensor, ot: ext.Tensor, e: f32) ext.Error!void {
            return ext.ops.rmsNorm(ctx.dev, &ctx.pipelines, enc, xt, wt, ot, e);
        }
    };
    if (wb_c) |w| {
        encodeOp(&.{ xb, w }, &.{out}, Runner.run, .{ xb.tensor, w_tensor, out.tensor, eps }) catch {
            out.release();
            return -1;
        };
    } else {
        encodeOp(&.{xb}, &.{out}, Runner.run, .{ xb.tensor, w_tensor, out.tensor, eps }) catch {
            out.release();
            return -1;
        };
    }
    assignResult(res, out);
    return 0;
}

fn runRopeImpl(
    res: *mlx_array,
    x: mlx_array,
    dims: c_int,
    traditional: bool,
    base: mlx_optional_float,
    scale: f32,
    static_offset: c_int,
    dyn_offset_opt: ?mlx_array,
    freqs: mlx_array,
) c_int {
    const xb_raw = boxFromArr(x) orelse return -1;
    if (xb_raw.storage == .empty or xb_raw.tensor.ndim < 2 or xb_raw.tensor.ndim > 4 or dims <= 0 or @rem(dims, 2) != 0) return -1;
    const work_dt: ext.DType = if (xb_raw.tensor.dtype == .bfloat16) .bfloat16 else .float32;
    const xb = castBox(xb_raw, work_dt) catch return -1;
    defer xb.release();

    const nd = xb.tensor.ndim;
    const B: u32 = if (nd == 4) @intCast(xb.tensor.shape[0]) else 1;
    const H: u32 = if (nd == 4) @intCast(xb.tensor.shape[1]) else if (nd == 3) @intCast(xb.tensor.shape[0]) else 1;
    const S: u32 = @intCast(xb.tensor.shape[nd - 2]);
    const D: u32 = @intCast(xb.tensor.shape[nd - 1]);
    if (@as(u32, @intCast(dims)) > D) return -1;

    const fb_raw = boxFromArr(freqs);
    const has_freqs = (fb_raw != null and fb_raw.?.storage != .empty);
    var fb_f32: ?*ArrayBox = null;
    defer if (fb_f32) |f| f.release();
    if (has_freqs) {
        const fc = castBox(fb_raw.?, .float32) catch return -1;
        defer fc.release();
        fb_f32 = ensureContiguousBox(fc) catch return -1;
    }

    var off_i32: ?*ArrayBox = null;
    defer if (off_i32) |o| o.release();
    if (dyn_offset_opt) |da| {
        const ob = boxFromArr(da) orelse return -1;
        if (ob.storage == .empty) return -1;
        const oc = castBox(ob, .int32) catch return -1;
        defer oc.release();
        off_i32 = ensureContiguousBox(oc) catch return -1;
    }

    const out = allocOutputBox(xb.tensor.shapeSlice(), work_dt) catch return -1;
    defer out.release();
    if (B > 0 and H > 0 and S > 0 and D > 0) {
        const base_f: f32 = if (base.has_value) base.value else 10000.0;
        const sb: i64 = if (nd == 4) xb.tensor.strides[0] else 0;
        const sh: i64 = if (nd == 4) xb.tensor.strides[1] else if (nd == 3) xb.tensor.strides[0] else 0;
        const ss: i64 = xb.tensor.strides[nd - 2];
        const sd: i64 = xb.tensor.strides[nd - 1];

        const dyn_ok = if (off_i32) |ob| (ob.tensor.elemCount() == 1 or ob.tensor.elemCount() == B) else true;
        if (!dyn_ok) return failErr("mlx_fast_rope_dynamic: offset must have 1 or B elements");
        // Fast vectorized 4-elem/thread RoPE via Lane 0C `ext.ops.rope` / `ext.ops.ropeDynamic`
        if (!has_freqs and sd == 1 and sb >= 0 and sh >= 0 and ss >= 0) {
            if (off_i32) |o_box| {
                const RunnerDyn = struct {
                    fn run(ctx: *root.Context, enc: *ext.Encoder, xt: ext.Tensor, offt: ext.Tensor, out_t: ext.Tensor, d: u32, trad: bool, bf: f32, sc: f32) ext.Error!void {
                        return ext.ops.ropeDynamic(ctx.dev, &ctx.pipelines, enc, xt, offt, out_t, d, trad, bf, sc);
                    }
                };
                encodeOp(&.{ xb, o_box }, &.{out}, RunnerDyn.run, .{ xb.tensor, o_box.tensor, out.tensor, @as(u32, @intCast(dims)), traditional, base_f, scale }) catch return -1;
            } else {
                const RunnerStatic = struct {
                    fn run(ctx: *root.Context, enc: *ext.Encoder, xt: ext.Tensor, out_t: ext.Tensor, d: u32, trad: bool, bf: f32, sc: f32, off_i: i32) ext.Error!void {
                        return ext.ops.rope(ctx.dev, &ctx.pipelines, enc, xt, out_t, d, trad, bf, sc, off_i);
                    }
                };
                encodeOp(&.{xb}, &.{out}, RunnerStatic.run, .{ xb.tensor, out.tensor, @as(u32, @intCast(dims)), traditional, base_f, scale, @as(i32, @intCast(static_offset)) }) catch return -1;
            }
        } else {
            const fn_name: [:0]const u8 = if (work_dt == .bfloat16) "qs_elem_rope_bf16" else "qs_elem_rope_f32";
            const off_stride_b: u32 = if (off_i32) |ob| (if (ob.tensor.elemCount() == 1) 0 else 1) else 0;
            const params: QsRopeParams = .{
                .B = B,
                .H = H,
                .S = S,
                .D = D,
                .dims = @intCast(dims),
                .traditional = if (traditional) 1 else 0,
                .has_freqs = if (has_freqs) 1 else 0,
                .is_dynamic = if (off_i32 != null) 1 else 0,
                .offset = @intCast(static_offset),
                .base = base_f,
                .scale = scale,
                .offset_stride_b = off_stride_b,
                .sb = sb,
                .sh = sh,
                .ss = ss,
                .sd = sd,
            };
            const ft = if (fb_f32) |f| f.tensor else xb.tensor;
            const ot_dyn = if (off_i32) |o| o.tensor else xb.tensor;
            const Runner = struct {
                fn run(ctx: *root.Context, enc: *ext.Encoder, xt: ext.Tensor, f_t: ext.Tensor, d_t: ext.Tensor, out_t: ext.Tensor, p: QsRopeParams, nm: [:0]const u8) ext.Error!void {
                    const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
                    enc.setPipeline(pso);
                    try enc.setTensorReadOnly(xt, 0);
                    try enc.setTensorReadOnly(f_t, 1);
                    try enc.setTensorReadOnly(d_t, 2);
                    try enc.setTensor(out_t, 3);
                    try enc.setValue(QsRopeParams, &p, 4);
                    const gx = p.D - (p.dims >> 1);
                    try enc.dispatchThreads(.{ gx, p.S, p.B * p.H }, .{ @min(gx, 64), @min(p.S, 4), 1 });
                }
            };
            var ins_buf: [3]*ArrayBox = undefined;
            var n_ins: usize = 0;
            ins_buf[n_ins] = xb; n_ins += 1;
            if (fb_f32) |f| { ins_buf[n_ins] = f; n_ins += 1; }
            if (off_i32) |o| { ins_buf[n_ins] = o; n_ins += 1; }
            encodeOp(ins_buf[0..n_ins], &.{out}, Runner.run, .{ xb.tensor, ft, ot_dyn, out.tensor, params, fn_name }) catch return -1;
        }
    }

    if (work_dt != xb_raw.tensor.dtype) {
        const casted = castBox(out, xb_raw.tensor.dtype) catch return -1;
        assignResult(res, casted);
        return 0;
    }
    assignRetained(res, out);
    return 0;
}

pub fn mlx_fast_rope(
    res: *mlx_array,
    x: mlx_array,
    dims: c_int,
    traditional: bool,
    base: mlx_optional_float,
    scale: f32,
    offset: c_int,
    freqs: mlx_array,
    _: mlx_stream,
) callconv(.c) c_int {
    return runRopeImpl(res, x, dims, traditional, base, scale, offset, null, freqs);
}

pub fn mlx_fast_rope_dynamic(
    res: *mlx_array,
    x: mlx_array,
    dims: c_int,
    traditional: bool,
    base: mlx_optional_float,
    scale: f32,
    offset: mlx_array,
    freqs: mlx_array,
    _: mlx_stream,
) callconv(.c) c_int {
    return runRopeImpl(res, x, dims, traditional, base, scale, 0, offset, freqs);
}

/// Exact Stock MLX unfused SDPA fallback (`mlx/fast.cpp:835-926`) for `MathOrder.mlx`
/// when `8 < SQ < 512 and D == 256` (`scaled_dot_product_attention.cpp:1765-1767`):
/// `q_scaled = bfloat16(scale) * q -> scores = q_scaled @ k^T -> causal where(finfo(bf16).min) -> softmax(precise=true) -> @ v`.
fn runUnfusedSdpaMlxBf16(
    res: *mlx_array,
    qb: *ArrayBox,
    kb: *ArrayBox,
    vb: *ArrayBox,
    scale: f32,
    is_causal: bool,
    mask_box_opt: ?*ArrayBox,
) c_int {
    const s = mlx_default_gpu_stream_new();
    const B: c_int = @intCast(qb.tensor.shape[0]);
    const HQ: c_int = @intCast(qb.tensor.shape[1]);
    const SQ: c_int = @intCast(qb.tensor.shape[2]);
    const D: c_int = @intCast(qb.tensor.shape[3]);
    const HKV: c_int = @intCast(kb.tensor.shape[1]);
    const SK: c_int = @intCast(kb.tensor.shape[2]);
    const n_repeats: c_int = @divExact(HQ, HKV);

    const scale_bf16: u16 = ext.types.f32ToBf16(scale);
    const empty_shape = [_]c_int{};
    const scale_arr = mlx_array_new_data(@ptrCast(&scale_bf16), &empty_shape, 0, .bfloat16);
    if (scale_arr.ctx == null) return -1;
    defer _ = mlx_array_free(scale_arr);

    var q_work = mlx_array_new();
    defer _ = mlx_array_free(q_work);
    if (mlx_multiply(&q_work, scale_arr, arrFromBox(qb), s) != 0) return -1;

    var k_work = mlx_array_new();
    defer _ = mlx_array_free(k_work);
    var v_work = mlx_array_new();
    defer _ = mlx_array_free(v_work);
    if (n_repeats > 1) {
        const q_5d = [_]c_int{ B, HKV, n_repeats, SQ, D };
        var q_unflat = mlx_array_new();
        defer _ = mlx_array_free(q_unflat);
        if (mlx_reshape(&q_unflat, q_work, &q_5d, 5, s) != 0) return -1;
        if (mlx_array_set(&q_work, q_unflat) != 0) return -1;
        if (mlx_expand_dims(&k_work, arrFromBox(kb), 2, s) != 0) return -1;
        if (mlx_expand_dims(&v_work, arrFromBox(vb), 2, s) != 0) return -1;
    } else {
        if (mlx_array_set(&k_work, arrFromBox(kb)) != 0) return -1;
        if (mlx_array_set(&v_work, arrFromBox(vb)) != 0) return -1;
    }

    var k_t = mlx_array_new();
    defer _ = mlx_array_free(k_t);
    if (mlx_swapaxes(&k_t, k_work, -1, -2, s) != 0) return -1;

    var scores = mlx_array_new();
    defer _ = mlx_array_free(scores);
    if (mlx_matmul(&scores, q_work, k_t, s) != 0) return -1;

    if (is_causal) {
        const offset_i64: i64 = @as(i64, SK) - @as(i64, SQ);
        var q_idx_1d = mlx_array_new();
        defer _ = mlx_array_free(q_idx_1d);
        if (mlx_arange(&q_idx_1d, @floatFromInt(offset_i64), @floatFromInt(offset_i64 + @as(i64, SQ)), 1.0, .int32, s) != 0) return -1;

        var k_idx_1d = mlx_array_new();
        defer _ = mlx_array_free(k_idx_1d);
        if (mlx_arange(&k_idx_1d, 0.0, @floatFromInt(SK), 1.0, .int32, s) != 0) return -1;

        var q_idx = mlx_array_new();
        defer _ = mlx_array_free(q_idx);
        if (mlx_expand_dims(&q_idx, q_idx_1d, 1, s) != 0) return -1;

        var k_idx = mlx_array_new();
        defer _ = mlx_array_free(k_idx);
        if (mlx_expand_dims(&k_idx, k_idx_1d, 0, s) != 0) return -1;

        var mask = mlx_array_new();
        defer _ = mlx_array_free(mask);
        if (mlx_greater_equal(&mask, q_idx, k_idx, s) != 0) return -1;

        // IEEE-754 bfloat16 lowest finite value (`finfo(bfloat16).min`, bits 0xFF7F).
        const bf16_min_bits: u16 = 0xFF7F;
        const min_arr = mlx_array_new_data(@ptrCast(&bf16_min_bits), &empty_shape, 0, .bfloat16);
        if (min_arr.ctx == null) return -1;
        defer _ = mlx_array_free(min_arr);

        var masked = mlx_array_new();
        defer _ = mlx_array_free(masked);
        if (mlx_where(&masked, mask, scores, min_arr, s) != 0) return -1;
        if (mlx_array_set(&scores, masked) != 0) return -1;
    } else if (mask_box_opt) |mb| {
        var mask_work = mlx_array_new();
        defer _ = mlx_array_free(mask_work);
        if (n_repeats > 1 and mb.tensor.ndim == 4) {
            if (mb.tensor.shape[1] == 1) {
                if (mlx_expand_dims(&mask_work, arrFromBox(mb), 2, s) != 0) return -1;
            } else {
                const m_5d = [_]c_int{
                    @intCast(mb.tensor.shape[0]),
                    HKV,
                    n_repeats,
                    @intCast(mb.tensor.shape[2]),
                    @intCast(mb.tensor.shape[3]),
                };
                if (mlx_reshape(&mask_work, arrFromBox(mb), &m_5d, 5, s) != 0) return -1;
            }
        } else {
            if (mlx_array_set(&mask_work, arrFromBox(mb)) != 0) return -1;
        }
        var masked = mlx_array_new();
        defer _ = mlx_array_free(masked);
        if (mb.tensor.dtype == .bool_) {
            const bf16_min_bits: u16 = 0xFF7F;
            const min_arr = mlx_array_new_data(@ptrCast(&bf16_min_bits), &empty_shape, 0, .bfloat16);
            if (min_arr.ctx == null) return -1;
            defer _ = mlx_array_free(min_arr);
            if (mlx_where(&masked, mask_work, scores, min_arr, s) != 0) return -1;
        } else {
            if (mlx_add(&masked, scores, mask_work, s) != 0) return -1;
        }
        if (mlx_array_set(&scores, masked) != 0) return -1;
    }

    var probs = mlx_array_new();
    defer _ = mlx_array_free(probs);
    if (mlx_softmax_axis(&probs, scores, -1, true, s) != 0) return -1;

    var out_arr = mlx_array_new();
    defer _ = mlx_array_free(out_arr);
    if (mlx_matmul(&out_arr, probs, v_work, s) != 0) return -1;

    if (n_repeats > 1) {
        const out_4d = [_]c_int{ B, HQ, SQ, D };
        return mlx_reshape(res, out_arr, &out_4d, 4, s);
    }
    return mlx_array_set(res, out_arr);
}

fn shouldUseMlxSdpa2Pass(dev_nm: []const u8, hq: u32, hkv: u32, sk: u32) bool {
    const is_max_or_ultra = std.mem.indexOf(u8, dev_nm, "Ultra") != null or std.mem.indexOf(u8, dev_nm, "Max") != null;
    return (is_max_or_ultra and sk >= 1024) or (hkv < hq and sk >= 4096);
}

fn mlxSdpa2PassBlocks(dev_nm: []const u8, gqa_factor: u32, sq: u32, sk: u32) u32 {
    const n_simds: u32 = gqa_factor * sq;
    if (std.mem.indexOf(u8, dev_nm, "Ultra") != null) {
        var b_cnt: u32 = 128;
        if (n_simds <= 2 and sk > 8192) {
            b_cnt = 256;
        } else if (n_simds >= 6) {
            if (sk >= 16384 and sk < 65536) {
                b_cnt = 512;
            } else if (sk >= 65536) {
                b_cnt = 1024;
            }
        }
        return b_cnt;
    } else if (std.mem.indexOf(u8, dev_nm, "Max") != null) {
        var b_cnt: u32 = 64;
        if (sk > 1024 and n_simds > 4) {
            if (sk <= 8192) {
                b_cnt = 128;
            } else if (sk <= 32768) {
                b_cnt = 256;
            } else if (sk <= 65536) {
                b_cnt = 512;
            } else {
                b_cnt = 1024;
            }
        }
        return b_cnt;
    }
    return if (n_simds >= 4) 64 else 32;
}

pub fn mlx_fast_scaled_dot_product_attention(
    res: *mlx_array,
    queries: mlx_array,
    keys: mlx_array,
    values: mlx_array,
    scale: f32,
    mask_mode: ?[*:0]const u8,
    mask_arr: mlx_array,
    sinks: mlx_array,
    force_fused: bool,
    stream: mlx_stream,
) callconv(.c) c_int {
    return mlx_fast_scaled_dot_product_attention_window(res, queries, keys, values, scale, -1, mask_mode, mask_arr, sinks, force_fused, stream);
}

pub fn mlx_fast_scaled_dot_product_attention_window(
    res: *mlx_array,
    queries: mlx_array,
    keys: mlx_array,
    values: mlx_array,
    scale: f32,
    window_size: c_int,
    mask_mode: ?[*:0]const u8,
    mask_arr: mlx_array,
    sinks: mlx_array,
    force_fused: bool,
    _: mlx_stream,
) callconv(.c) c_int {
    if (window_size == 0 or window_size < -1) return failErr("Invalid SDPA window");
    const qb_raw = boxFromArr(queries) orelse return -1;
    const kb_raw = boxFromArr(keys) orelse return -1;
    const vb_raw = boxFromArr(values) orelse return -1;
    if (qb_raw.storage == .empty or kb_raw.storage == .empty or vb_raw.storage == .empty) return -1;
    if (qb_raw.tensor.ndim != 4 or kb_raw.tensor.ndim != 4 or vb_raw.tensor.ndim != 4) return -1;

    const work_dt: ext.DType = if (qb_raw.tensor.dtype == .bfloat16) .bfloat16 else .float32;
    const qb_c = ensureContiguousBox(qb_raw) catch return -1;
    defer qb_c.release();
    const qb = castBox(qb_c, work_dt) catch return -1;
    defer qb.release();

    const kb_cast = castBox(kb_raw, work_dt) catch return -1;
    defer kb_cast.release();
    const vb_cast = castBox(vb_raw, work_dt) catch return -1;
    defer vb_cast.release();
    // Ensure last dim stride == 1 (and 4-element alignment when D == 256 for bfloat4 loads).
    const need_align4 = (work_dt == .bfloat16 and qb.tensor.shape[3] == 256);
    const kb_strided_ok = kb_cast.tensor.strides[3] == 1 and
        kb_cast.tensor.strides[0] >= 0 and kb_cast.tensor.strides[1] >= 0 and kb_cast.tensor.strides[2] >= 0 and
        (!need_align4 or ((kb_cast.tensor.strides[0] | kb_cast.tensor.strides[1] | kb_cast.tensor.strides[2]) & 3) == 0);
    const vb_strided_ok = vb_cast.tensor.strides[3] == 1 and
        vb_cast.tensor.strides[0] >= 0 and vb_cast.tensor.strides[1] >= 0 and vb_cast.tensor.strides[2] >= 0 and
        (!need_align4 or ((vb_cast.tensor.strides[0] | vb_cast.tensor.strides[1] | vb_cast.tensor.strides[2]) & 3) == 0);
    const kb = if (kb_strided_ok) blk: {
        kb_cast.retain();
        break :blk kb_cast;
    } else (ensureContiguousBox(kb_cast) catch return -1);
    defer kb.release();
    const vb = if (vb_strided_ok) blk: {
        vb_cast.retain();
        break :blk vb_cast;
    } else (ensureContiguousBox(vb_cast) catch return -1);
    defer vb.release();

    const B: u32 = @intCast(qb.tensor.shape[0]);
    const HQ: u32 = @intCast(qb.tensor.shape[1]);
    const SQ: u32 = @intCast(qb.tensor.shape[2]);
    const D: u32 = @intCast(qb.tensor.shape[3]);
    const HKV: u32 = @intCast(kb.tensor.shape[1]);
    const SK: u32 = @intCast(kb.tensor.shape[2]);
    if (D == 0 or D > 256 or HKV == 0 or (HQ % HKV) != 0) return -1;

    if (kb.tensor.shape[0] != qb.tensor.shape[0] or vb.tensor.shape[0] != qb.tensor.shape[0] or
        kb.tensor.shape[1] != vb.tensor.shape[1] or kb.tensor.shape[2] != vb.tensor.shape[2] or
        kb.tensor.shape[3] != qb.tensor.shape[3] or vb.tensor.shape[3] != qb.tensor.shape[3]) return -1;
    const m_str: []const u8 = if (mask_mode) |mm| std.mem.span(mm) else "";
    const is_causal = std.mem.eql(u8, m_str, "causal");
    if (!is_causal and m_str.len != 0 and !std.mem.eql(u8, m_str, "array")) return -1;
    const mb_raw = boxFromArr(mask_arr);
    const has_mask_arr = (!is_causal and mb_raw != null and mb_raw.?.storage != .empty);
    const sb_raw = boxFromArr(sinks);
    const has_sinks = (sb_raw != null and sb_raw.?.storage != .empty);

    if (B == 0 or HQ == 0 or SQ == 0 or SK == 0) {
        const empty_out = allocOutputBox(qb.tensor.shapeSlice(), work_dt) catch return -1;
        assignResult(res, empty_out);
        return 0;
    }

    const causal_offset: u32 = if (is_causal and SK >= SQ) SK - SQ else 0;
    const mlx_order = root.types.isMlxMathOrder();

    // Stock MLX `scaled_dot_product_attention.cpp:1233-1271,1736-1776` unfused fallback
    // (applies to BOTH unmasked/causal AND array-masked BF16 SDPA when `!force_fused` and `!has_sinks`):
    // 1) `SQ > 8`: causal with `SQ > SK`, `D == 192`, or `D == 256` when NOT covered by unmasked causal NAX dsplit
    //    (`SQ >= 1024` or `SQ >= 512 && B*HQ >= 8` with `SQ <= SK` and `!has_mask_arr`).
    // 2) `SQ <= 8` when `!use_split` and (`SQ * gqa_factor > 32` or `SQ > SK` or `D == 192`).
    if (window_size < 0 and work_dt == .bfloat16 and mlx_order and !force_fused and !has_sinks) {
        const rt = getRuntime() catch return -1;
        const gqa_factor: u32 = HQ / HKV;
        const use_split_nax = !has_mask_arr and root.mlx_nax_sdpa.shouldUseSplitNax(rt.ctx.dev, HQ, HKV, SQ, SK, D);
        const scores_elems: u64 = @as(u64, B) * @as(u64, HQ) * @as(u64, SQ) * @as(u64, SK);
        const causal_sq_gt_sk = (is_causal and SQ > SK);
        const mlx_full_nax_allowed = rt.ctx.dev.info.supportsNax() and !has_mask_arr and
            is_causal and !causal_sq_gt_sk and
            (SQ >= 1024 or (SQ >= 512 and @as(u64, B) * @as(u64, HQ) >= 8));
        const mlx_unfused_full = (SQ > 8 and (causal_sq_gt_sk or D == 192 or (D == 256 and !mlx_full_nax_allowed)));
        const mlx_unfused_vec = (SQ <= 8 and !use_split_nax and (@as(u64, SQ) * @as(u64, gqa_factor) > 32 or SQ > SK or D == 192));
        if ((mlx_unfused_full or mlx_unfused_vec) and scores_elems <= std.math.maxInt(u32)) {
            return runUnfusedSdpaMlxBf16(res, qb, kb, vb, scale, is_causal, if (has_mask_arr) mb_raw else null);
        }
    }

    // Fast path: BF16 dense / Split-K / MLX-order GQA Flash SDPA (no array mask, no sinks)
    if (window_size < 0 and work_dt == .bfloat16 and !has_mask_arr and !has_sinks) {
        const rt = getRuntime() catch return -1;
        const gqa_factor: u32 = HQ / HKV;
        const use_split_nax = (mlx_order or rt.ctx.dev.vt.kind == .metal) and root.mlx_nax_sdpa.shouldUseSplitNax(rt.ctx.dev, HQ, HKV, SQ, SK, D);

        const out = allocOutputBox(qb.tensor.shapeSlice(), work_dt) catch return -1;
        defer out.release();
        if (use_split_nax) {
            const sb = root.mlx_nax_sdpa.splitNaxBlocks(rt.ctx.dev, B, HQ, HKV, SQ, SK);
            const po_dims = [_]i32{ @intCast(B), @intCast(HQ), @intCast(SQ), @intCast(sb.blocks), @intCast(D) };
            const pm_dims = [_]i32{ @intCast(B), @intCast(HQ), @intCast(SQ), @intCast(sb.blocks) };
            const po = allocOutputBox(&po_dims, .float32) catch return -1;
            defer po.release();
            const ps = allocOutputBox(&pm_dims, .float32) catch return -1;
            defer ps.release();
            const pm = allocOutputBox(&pm_dims, .float32) catch return -1;
            defer pm.release();
            const RunnerSplitNax = struct {
                fn run(ctx: *root.Context, enc: *ext.Encoder, qt: ext.Tensor, kt: ext.Tensor, vt: ext.Tensor, pot: ext.Tensor, pst: ext.Tensor, pmt: ext.Tensor, ot: ext.Tensor, sc: f32, caus: bool) ext.Error!void {
                    return root.mlx_nax_sdpa.splitSdpaMlxNax(ctx.dev, &ctx.pipelines, enc, qt, kt, vt, pot, pst, pmt, ot, sc, caus);
                }
            };
            encodeOp(&.{ qb, kb, vb }, &.{ po, ps, pm, out }, RunnerSplitNax.run, .{ qb.tensor, kb.tensor, vb.tensor, po.tensor, ps.tensor, pm.tensor, out.tensor, scale, is_causal }) catch return -1;
        } else if ((mlx_order or rt.ctx.dev.vt.kind == .metal) and SQ > 8 and (!is_causal or SQ <= SK) and rt.ctx.dev.info.supportsNax() and root.mlx_nax_sdpa.supportsFullNax(D)) {
            const RunnerFullNax = struct {
                fn run(ctx: *root.Context, enc: *ext.Encoder, qt: ext.Tensor, kt: ext.Tensor, vt: ext.Tensor, ot: ext.Tensor, sc: f32, caus: bool) ext.Error!void {
                    return root.mlx_nax_sdpa.fullSdpaMlxNax(ctx.dev, &ctx.pipelines, enc, qt, kt, vt, ot, sc, caus);
                }
            };
            encodeOp(&.{ qb, kb, vb }, &.{out}, RunnerFullNax.run, .{ qb.tensor, kb.tensor, vb.tensor, out.tensor, scale, is_causal }) catch return -1;
        } else if (mlx_order and SQ <= 8 and shouldUseMlxSdpa2Pass(rt.ctx.dev.info.name(), HQ, HKV, SK)) {
            // Match Stock MLX `scaled_dot_product_attention.cpp:833-870` exact block count
            // (Ultra='d', Max='s', Base/Pro=else) for 0-ULP parity and full 80-core occupancy!
            const blocks = mlxSdpa2PassBlocks(rt.ctx.dev.info.name(), gqa_factor, SQ, SK);
            const pm_dims = [_]i32{ @intCast(B * HQ), @intCast(SQ), @intCast(blocks) };
            const po_dims = [_]i32{ @intCast(B * HQ), @intCast(SQ), @intCast(blocks), @intCast(D) };
            const po = allocOutputBox(&po_dims, .bfloat16) catch return -1;
            defer po.release();
            const pm = allocOutputBox(&pm_dims, .float32) catch return -1;
            defer pm.release();
            const pl = allocOutputBox(&pm_dims, .float32) catch return -1;
            defer pl.release();
            const RunnerMlx2P = struct {
                fn run(ctx: *root.Context, enc: *ext.Encoder, qt: ext.Tensor, kt: ext.Tensor, vt: ext.Tensor, pot: ext.Tensor, pmt: ext.Tensor, plt: ext.Tensor, ot: ext.Tensor, sc: f32, caus: bool, coff: u32, blks: u32) ext.Error!void {
                    return ext.ops.denseSdpaMlx2PassBf16(ctx.dev, &ctx.pipelines, enc, qt, kt, vt, pot, pmt, plt, ot, sc, caus, coff, blks);
                }
            };
            encodeOp(&.{ qb, kb, vb }, &.{ po, pm, pl, out }, RunnerMlx2P.run, .{ qb.tensor, kb.tensor, vb.tensor, po.tensor, pm.tensor, pl.tensor, out.tensor, scale, is_causal, causal_offset, blocks }) catch return -1;
        } else if (!mlx_order and B == 1 and SQ <= 16 and SK >= 512) {
            const n_splits: u32 = @min(@as(u32, 32), ceilDiv(SK, 128));
            const pm_dims = [_]i32{ @intCast(B * HQ), @intCast(SQ), @intCast(n_splits) };
            const po_dims = [_]i32{ @intCast(B * HQ), @intCast(SQ), @intCast(n_splits), @intCast(D) };
            const pm = allocOutputBox(&pm_dims, .float32) catch return -1;
            defer pm.release();
            const pl = allocOutputBox(&pm_dims, .float32) catch return -1;
            defer pl.release();
            const po = allocOutputBox(&po_dims, .float32) catch return -1;
            defer po.release();
            const RunnerSk = struct {
                fn run(ctx: *root.Context, enc: *ext.Encoder, qt: ext.Tensor, kt: ext.Tensor, vt: ext.Tensor, pmt: ext.Tensor, plt: ext.Tensor, pot: ext.Tensor, ot: ext.Tensor, sc: f32, caus: bool, coff: u32, ns: u32) ext.Error!void {
                    return ext.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, enc, qt, kt, vt, pmt, plt, pot, ot, sc, caus, coff, ns);
                }
            };
            encodeOp(&.{ qb, kb, vb }, &.{ pm, pl, po, out }, RunnerSk.run, .{ qb.tensor, kb.tensor, vb.tensor, pm.tensor, pl.tensor, po.tensor, out.tensor, scale, is_causal, causal_offset, n_splits }) catch return -1;
        } else {
            const RunnerSdpa = struct {
                fn run(ctx: *root.Context, enc: *ext.Encoder, qt: ext.Tensor, kt: ext.Tensor, vt: ext.Tensor, ot: ext.Tensor, sc: f32, caus: bool, coff: u32) ext.Error!void {
                    return ext.ops.sdpa(ctx.dev, &ctx.pipelines, enc, qt, kt, vt, ot, sc, caus, coff);
                }
            };
            encodeOp(&.{ qb, kb, vb }, &.{out}, RunnerSdpa.run, .{ qb.tensor, kb.tensor, vb.tensor, out.tensor, scale, is_causal, causal_offset }) catch return -1;
        }
        if (qb_raw.tensor.dtype != .bfloat16) {
            const casted = castBox(out, qb_raw.tensor.dtype) catch return -1;
            assignResult(res, casted);
            return 0;
        }
        assignRetained(res, out);
        return 0;
    }

    const out = allocOutputBox(qb.tensor.shapeSlice(), work_dt) catch return -1;
    defer out.release();

    // General masked / sinks / f32 SDPA path (e.g. DFlash2 tree mask!)
    var mask_kind: u32 = if (is_causal) 1 else 0;
    var m_sb: i64 = 0;
    var m_sh: i64 = 0;
    var m_sq: i64 = 0;
    var m_sk: i64 = 0;
    var mask_box: ?*ArrayBox = null;
    defer if (mask_box) |m| m.release();
    if (has_mask_arr) {
        const mb = mb_raw.?;
        if (mb.tensor.dtype == .bool_) {
            mask_kind = 2;
            mb.retain();
            mask_box = mb;
        } else if (mb.tensor.dtype == .bfloat16) {
            mask_kind = 4;
            mb.retain();
            mask_box = mb;
        } else {
            mask_kind = 3;
            mask_box = castBox(mb, .float32) catch return -1;
        }
        const mt = mask_box.?.tensor;
        const m_nd = mt.ndim;
        if (m_nd >= 1) m_sk = if (mt.shape[m_nd - 1] == @as(i32, @intCast(SK))) mt.strides[m_nd - 1] else 0;
        if (m_nd >= 2) m_sq = if (mt.shape[m_nd - 2] == @as(i32, @intCast(SQ))) mt.strides[m_nd - 2] else 0;
        if (m_nd >= 3) m_sh = if (mt.shape[m_nd - 3] == @as(i32, @intCast(HQ))) mt.strides[m_nd - 3] else 0;
        if (m_nd >= 4) m_sb = if (mt.shape[m_nd - 4] == @as(i32, @intCast(B))) mt.strides[m_nd - 4] else 0;
    }

    var sink_box: ?*ArrayBox = null;
    defer if (sink_box) |s_b| s_b.release();
    if (has_sinks) {
        const sc = castBox(sb_raw.?, .float32) catch return -1;
        defer sc.release();
        sink_box = ensureContiguousBox(sc) catch return -1;
    }

    const params: QsMaskedSdpaParams = .{
        .B = B,
        .HQ = HQ,
        .HKV = HKV,
        .SQ = SQ,
        .SK = SK,
        .D = D,
        .mask_kind = mask_kind,
        .window_size = @intCast(@max(window_size, 0)),
        .has_sinks = if (sink_box != null) 1 else 0,
        .scale = scale,
        .causal_offset = causal_offset,
        .k_sb = kb.tensor.strides[0],
        .k_sh = kb.tensor.strides[1],
        .k_ss = kb.tensor.strides[2],
        .v_sb = vb.tensor.strides[0],
        .v_sh = vb.tensor.strides[1],
        .v_ss = vb.tensor.strides[2],
        .m_sb = m_sb,
        .m_sh = m_sh,
        .m_sq = m_sq,
        .m_sk = m_sk,
    };
    const use_mlx_masked = mlx_order and (work_dt == .bfloat16 or (work_dt == .float32 and SQ <= 8));
    const mt = if (mask_box) |m| m.tensor else qb.tensor;
    const st = if (sink_box) |sb| sb.tensor else qb.tensor;
    var ins_buf: [5]*ArrayBox = undefined;
    var n_ins: usize = 0;
    ins_buf[n_ins] = qb; n_ins += 1;
    ins_buf[n_ins] = kb; n_ins += 1;
    ins_buf[n_ins] = vb; n_ins += 1;
    if (mask_box) |m| { ins_buf[n_ins] = m; n_ins += 1; }
    if (sink_box) |sb| { ins_buf[n_ins] = sb; n_ins += 1; }

    // Match Stock MLX `scaled_dot_product_attention.cpp:1934-1936`: use 2-pass vector attention
    // for masked/sinks BF16 SDPA when `SQ <= 8` and `SK >= 1024` (Max/Ultra) or `HKV < HQ && SK >= 4096`.
    const rt_m = getRuntime() catch return -1;
    if (work_dt == .bfloat16 and use_mlx_masked and SQ <= 8 and shouldUseMlxSdpa2Pass(rt_m.ctx.dev.info.name(), HQ, HKV, SK)) {
        const gqa_factor: u32 = HQ / HKV;
        const blocks = mlxSdpa2PassBlocks(rt_m.ctx.dev.info.name(), gqa_factor, SQ, SK);
        var params_2p = params;
        params_2p.n_splits = blocks;
        const pm_dims = [_]i32{ @intCast(B * HQ), @intCast(SQ), @intCast(blocks) };
        const po_dims = [_]i32{ @intCast(B * HQ), @intCast(SQ), @intCast(blocks), @intCast(D) };
        const po = allocOutputBox(&po_dims, .bfloat16) catch return -1;
        defer po.release();
        const pm = allocOutputBox(&pm_dims, .float32) catch return -1;
        defer pm.release();
        const pl = allocOutputBox(&pm_dims, .float32) catch return -1;
        defer pl.release();
        const RunnerMasked2P1 = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, qt: ext.Tensor, kt: ext.Tensor, vt: ext.Tensor, m_t: ext.Tensor, s_t: ext.Tensor, pot: ext.Tensor, pmt: ext.Tensor, plt: ext.Tensor, p: QsMaskedSdpaParams) ext.Error!void {
                const pso = try getElemPso(ctx.dev, &ctx.pipelines, "qs_sdpa_masked_mlx_2pass_1_bf16");
                enc.setPipeline(pso);
                try enc.setTensorReadOnly(qt, 0);
                try enc.setTensorReadOnly(kt, 1);
                try enc.setTensorReadOnly(vt, 2);
                try enc.setTensorReadOnly(m_t, 3);
                try enc.setTensorReadOnly(s_t, 4);
                try enc.setTensor(pot, 5);
                try enc.setTensor(pmt, 6);
                try enc.setTensor(plt, 7);
                try enc.setValue(QsMaskedSdpaParams, &p, 8);
                const gqa_u = p.HQ / p.HKV;
                const tg_y: u32 = @min(gqa_u, 8);
                const gx = ceilDiv(p.HQ, tg_y);
                try enc.dispatchThreadgroups(.{ gx, p.B * p.SQ, p.n_splits }, .{ 32, tg_y, 1 });
            }
        };
        const RunnerMasked2P2 = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, pot: ext.Tensor, pmt: ext.Tensor, plt: ext.Tensor, ot: ext.Tensor, p: QsMaskedSdpaParams) ext.Error!void {
                const pso = try getElemPso(ctx.dev, &ctx.pipelines, "qs_sdpa_masked_mlx_2pass_2_bf16");
                enc.setPipeline(pso);
                try enc.setTensorReadOnly(pot, 0);
                try enc.setTensorReadOnly(pmt, 1);
                try enc.setTensorReadOnly(plt, 2);
                try enc.setTensor(ot, 3);
                try enc.setValue(QsMaskedSdpaParams, &p, 4);
                try enc.dispatchThreadgroups(.{ p.SQ, p.HQ, p.B }, .{ 1024, 1, 1 });
            }
        };
        encodeOp(ins_buf[0..n_ins], &.{ po, pm, pl }, RunnerMasked2P1.run, .{ qb.tensor, kb.tensor, vb.tensor, mt, st, po.tensor, pm.tensor, pl.tensor, params_2p }) catch return -1;
        encodeOp(&.{ po, pm, pl }, &.{out}, RunnerMasked2P2.run, .{ po.tensor, pm.tensor, pl.tensor, out.tensor, params_2p }) catch return -1;
    } else {
        const fn_name: [:0]const u8 = if (use_mlx_masked and work_dt == .float32) "qs_sdpa_masked_mlx_f32" else if (use_mlx_masked) "qs_sdpa_masked_mlx_bf16" else if (work_dt == .bfloat16) "qs_sdpa_masked_bf16" else "qs_sdpa_masked_f32";
        const tg_x: u32 = if (use_mlx_masked) 1024 else 32;
        const RunnerMasked = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, qt: ext.Tensor, kt: ext.Tensor, vt: ext.Tensor, m_t: ext.Tensor, s_t: ext.Tensor, ot: ext.Tensor, p: QsMaskedSdpaParams, nm: [:0]const u8, tgx: u32) ext.Error!void {
                const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
                enc.setPipeline(pso);
                try enc.setTensorReadOnly(qt, 0);
                try enc.setTensorReadOnly(kt, 1);
                try enc.setTensorReadOnly(vt, 2);
                try enc.setTensorReadOnly(m_t, 3);
                try enc.setTensorReadOnly(s_t, 4);
                try enc.setTensor(ot, 5);
                try enc.setValue(QsMaskedSdpaParams, &p, 6);
                try enc.dispatchThreadgroups(.{ p.SQ, p.HQ, p.B }, .{ tgx, 1, 1 });
            }
        };
        encodeOp(ins_buf[0..n_ins], &.{out}, RunnerMasked.run, .{ qb.tensor, kb.tensor, vb.tensor, mt, st, out.tensor, params, fn_name, tg_x }) catch return -1;
    }

    if (work_dt != qb_raw.tensor.dtype) {
        const casted = castBox(out, qb_raw.tensor.dtype) catch return -1;
        assignResult(res, casted);
        return 0;
    }
    assignRetained(res, out);
    return 0;
}

// ── Deterministic Threefry2x32-20 PRNG API ────────────────────────────────────

fn splitRandomKey(key: [2]u32) [4]u32 {
    const rotations = [_]u5{ 13, 15, 26, 6, 17, 29, 16, 24 };
    const keys = [_]u32{ key[0], key[1], key[0] ^ key[1] ^ 0x1bd11bda };
    var result: [4]u32 = undefined;
    for (0..2) |lane| {
        var x = key[0] +% @as(u32, @intCast(lane));
        var y = key[1] +% @as(u32, @intCast(lane + 2));
        for (0..20) |round| {
            x +%= y;
            y = std.math.rotl(u32, y, rotations[round % 8]) ^ x;
            if (round % 4 == 3) {
                const step = round / 4 + 1;
                x +%= keys[step % 3];
                y +%= keys[(step + 1) % 3] +% @as(u32, @intCast(step));
            }
        }
        result[lane] = x;
        result[lane + 2] = y;
    }
    return result;
}

fn resolveRandomKey(key: mlx_array) ext.Error!*ArrayBox {
    if (boxFromArr(key)) |kb| {
        if (kb.storage != .empty) {
            if (kb.tensor.dtype != .uint32 or kb.tensor.ndim != 1 or kb.tensor.shape[0] != 2) return ext.Error.InvalidShape;
            return ensureContiguousBox(kb);
        }
    }
    var current = g_rng_seed.load(.monotonic);
    const words = while (true) {
        const keys = splitRandomKey(.{ @truncate(current >> 32), @truncate(current) });
        const next = (@as(u64, keys[0]) << 32) | keys[1];
        current = g_rng_seed.cmpxchgWeak(current, next, .monotonic, .monotonic) orelse break [_]u32{ keys[2], keys[3] };
    };
    const sh = [_]c_int{2};
    const a = mlx_array_new_data(&words, &sh, 1, .uint32);
    return boxFromArr(a) orelse ext.Error.OutOfMemory;
}

pub fn mlx_random_seed(seed: u64) callconv(.c) c_int {
    g_rng_seed.store(seed, .monotonic);
    return 0;
}

pub fn mlx_random_key(res: *mlx_array, seed: u64) callconv(.c) c_int {
    const words = [_]u32{ @truncate(seed >> 32), @truncate(seed) };
    const sh = [_]c_int{2};
    const arr = mlx_array_new_data(&words, &sh, 1, .uint32);
    if (arr.ctx == null) return -1;
    assignResult(res, boxFromArr(arr).?);
    return 0;
}

pub fn mlx_random_split(res_0: *mlx_array, res_1: *mlx_array, key: mlx_array, _: mlx_stream) callconv(.c) c_int {
    const kb = resolveRandomKey(key) catch return -1;
    defer kb.release();
    ensureHostReadable(kb);
    const p = kb.tensor.host_ptr orelse return -1;
    const k0 = std.mem.readInt(u32, p[0..4], .little);
    const k1 = std.mem.readInt(u32, p[4..8], .little);
    const out4 = splitRandomKey(.{ k0, k1 });
    const sh = [_]c_int{2};
    const a0 = mlx_array_new_data(&[_]u32{ out4[0], out4[1] }, &sh, 1, .uint32);
    if (a0.ctx == null) return -1;
    const a1 = mlx_array_new_data(&[_]u32{ out4[2], out4[3] }, &sh, 1, .uint32);
    if (a1.ctx == null) {
        _ = mlx_array_free(a0);
        return -1;
    }
    assignResult(res_0, boxFromArr(a0).?);
    assignResult(res_1, boxFromArr(a1).?);
    return 0;
}

pub fn mlx_random_bits(res: *mlx_array, shape: ?[*]const c_int, shape_num: usize, width: c_int, key: mlx_array, _: mlx_stream) callconv(.c) c_int {
    if (shape_num > ext.types.MAX_DIMS) return -1;
    const dt: ext.DType = switch (width) {
        1 => .uint8,
        2 => .uint16,
        4 => .uint32,
        else => return -1,
    };
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    if (shape_num > 0) {
        const sp = shape orelse return -1;
        for (0..shape_num) |i| {
            if (sp[i] < 0) return -1;
            dims[i] = sp[i];
        }
    }
    const kb = resolveRandomKey(key) catch return -1;
    defer kb.release();
    const out = allocOutputBox(dims[0..shape_num], dt) catch return -1;
    defer out.release();
    const total: u32 = std.math.cast(u32, out.tensor.elemCount()) orelse return -1;
    if (total > 0) {
        const params: QsRandomParams = .{ .total = total, .mode = 0, .dt = @intFromEnum(dt), .flags = 0 };
        const Runner = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, kt: ext.Tensor, ot: ext.Tensor, p: QsRandomParams) ext.Error!void {
                const pso = try getElemPso(ctx.dev, &ctx.pipelines, "qs_threefry_gen");
                enc.setPipeline(pso);
                try enc.setTensorReadOnly(kt, 0);
                try enc.setTensorReadOnly(kt, 1);
                try enc.setTensorReadOnly(kt, 2);
                try enc.setTensor(ot, 3);
                try enc.setValue(QsRandomParams, &p, 4);
                try enc.dispatchThreads(.{ p.total, 1, 1 }, .{ @min(p.total, 256), 1, 1 });
            }
        };
        encodeOp(&.{kb}, &.{out}, Runner.run, .{ kb.tensor, out.tensor, params }) catch return -1;
    }
    assignRetained(res, out);
    return 0;
}

pub fn mlx_random_uniform(
    res: *mlx_array,
    low: mlx_array,
    high: mlx_array,
    shape: ?[*]const c_int,
    shape_num: usize,
    dtype: mlx_dtype,
    key: mlx_array,
    _: mlx_stream,
) callconv(.c) c_int {
    if (shape_num > ext.types.MAX_DIMS) return -1;
    const dt = toQsDType(dtype) catch return -1;
    if (!isFloatDType(dt)) return -1;
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    if (shape_num > 0) {
        const sp = shape orelse return -1;
        for (0..shape_num) |i| {
            if (sp[i] < 0) return -1;
            dims[i] = sp[i];
        }
    }
    const kb = resolveRandomKey(key) catch return -1;
    defer kb.release();
    const lo_raw = boxFromArr(low) orelse return -1;
    const hi_raw = boxFromArr(high) orelse return -1;
    const lo_f32 = castBox(lo_raw, .float32) catch return -1;
    defer lo_f32.release();
    const hi_f32 = castBox(hi_raw, .float32) catch return -1;
    defer hi_f32.release();
    const lo_c = ensureContiguousBox(lo_f32) catch return -1;
    defer lo_c.release();
    const hi_c = ensureContiguousBox(hi_f32) catch return -1;
    defer hi_c.release();

    const out = allocOutputBox(dims[0..shape_num], dt) catch return -1;
    defer out.release();
    const total: u32 = std.math.cast(u32, out.tensor.elemCount()) orelse return -1;
    if (total > 0) {
        if ((lo_c.tensor.elemCount() != 1 and lo_c.tensor.elemCount() != total) or
            (hi_c.tensor.elemCount() != 1 and hi_c.tensor.elemCount() != total)) return -1;
        var flags: u32 = 0;
        if (lo_c.tensor.elemCount() == 1) flags |= 1;
        if (hi_c.tensor.elemCount() == 1) flags |= 2;
        const params: QsRandomParams = .{ .total = total, .mode = 1, .dt = @intFromEnum(dt), .flags = flags };
        const Runner = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, kt: ext.Tensor, lot: ext.Tensor, hit: ext.Tensor, ot: ext.Tensor, p: QsRandomParams) ext.Error!void {
                const pso = try getElemPso(ctx.dev, &ctx.pipelines, "qs_threefry_gen");
                enc.setPipeline(pso);
                try enc.setTensorReadOnly(kt, 0);
                try enc.setTensorReadOnly(lot, 1);
                try enc.setTensorReadOnly(hit, 2);
                try enc.setTensor(ot, 3);
                try enc.setValue(QsRandomParams, &p, 4);
                try enc.dispatchThreads(.{ p.total, 1, 1 }, .{ @min(p.total, 256), 1, 1 });
            }
        };
        encodeOp(&.{ kb, lo_c, hi_c }, &.{out}, Runner.run, .{ kb.tensor, lo_c.tensor, hi_c.tensor, out.tensor, params }) catch return -1;
    }
    assignRetained(res, out);
    return 0;
}

pub fn mlx_random_normal(
    res: *mlx_array,
    shape: ?[*]const c_int,
    shape_num: usize,
    dtype: mlx_dtype,
    loc: f32,
    scale: f32,
    key: mlx_array,
    _: mlx_stream,
) callconv(.c) c_int {
    if (shape_num > ext.types.MAX_DIMS) return -1;
    const dt = toQsDType(dtype) catch return -1;
    if (!isFloatDType(dt)) return -1;
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    if (shape_num > 0) {
        const sp = shape orelse return -1;
        for (0..shape_num) |i| {
            if (sp[i] < 0) return -1;
            dims[i] = sp[i];
        }
    }
    const kb = resolveRandomKey(key) catch return -1;
    defer kb.release();
    const out = allocOutputBox(dims[0..shape_num], dt) catch return -1;
    defer out.release();
    const total: u32 = std.math.cast(u32, out.tensor.elemCount()) orelse return -1;
    if (total > 0) {
        const samples = total;
        const params: QsRandomParams = .{ .total = total, .mode = 2, .dt = @intFromEnum(dt), .flags = 0, .loc = loc, .scale = scale };
        const Runner = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, kt: ext.Tensor, ot: ext.Tensor, p: QsRandomParams, n_samples: u32) ext.Error!void {
                const pso = try getElemPso(ctx.dev, &ctx.pipelines, "qs_threefry_gen");
                enc.setPipeline(pso);
                try enc.setTensorReadOnly(kt, 0);
                try enc.setTensorReadOnly(kt, 1);
                try enc.setTensorReadOnly(kt, 2);
                try enc.setTensor(ot, 3);
                try enc.setValue(QsRandomParams, &p, 4);
                try enc.dispatchThreads(.{ n_samples, 1, 1 }, .{ @min(n_samples, 256), 1, 1 });
            }
        };
        encodeOp(&.{kb}, &.{out}, Runner.run, .{ kb.tensor, out.tensor, params, samples }) catch return -1;
    }
    assignRetained(res, out);
    return 0;
}

pub fn mlx_random_randint(
    res: *mlx_array,
    low: mlx_array,
    high: mlx_array,
    shape: ?[*]const c_int,
    shape_num: usize,
    dtype: mlx_dtype,
    key: mlx_array,
    _: mlx_stream,
) callconv(.c) c_int {
    if (shape_num > ext.types.MAX_DIMS) return -1;
    const dt = toQsDType(dtype) catch return -1;
    if (dt != .int32 and dt != .uint32) return -1;
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    if (shape_num > 0) {
        const sp = shape orelse return -1;
        for (0..shape_num) |i| {
            if (sp[i] < 0) return -1;
            dims[i] = sp[i];
        }
    }
    const kb = resolveRandomKey(key) catch return -1;
    defer kb.release();
    const lo_raw = boxFromArr(low) orelse return -1;
    const hi_raw = boxFromArr(high) orelse return -1;
    const lo_i = castBox(lo_raw, .int32) catch return -1;
    defer lo_i.release();
    const hi_i = castBox(hi_raw, .int32) catch return -1;
    defer hi_i.release();
    const lo_c = ensureContiguousBox(lo_i) catch return -1;
    defer lo_c.release();
    const hi_c = ensureContiguousBox(hi_i) catch return -1;
    defer hi_c.release();

    const out = allocOutputBox(dims[0..shape_num], dt) catch return -1;
    defer out.release();
    const total: u32 = std.math.cast(u32, out.tensor.elemCount()) orelse return -1;
    if (total > 0) {
        if ((lo_c.tensor.elemCount() != 1 and lo_c.tensor.elemCount() != total) or
            (hi_c.tensor.elemCount() != 1 and hi_c.tensor.elemCount() != total)) return -1;
        var flags: u32 = 0;
        if (lo_c.tensor.elemCount() == 1) flags |= 1;
        if (hi_c.tensor.elemCount() == 1) flags |= 2;
        const params: QsRandomParams = .{ .total = total, .mode = 3, .dt = @intFromEnum(dt), .flags = flags };
        const Runner = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, kt: ext.Tensor, lot: ext.Tensor, hit: ext.Tensor, ot: ext.Tensor, p: QsRandomParams) ext.Error!void {
                const pso = try getElemPso(ctx.dev, &ctx.pipelines, "qs_threefry_gen");
                enc.setPipeline(pso);
                try enc.setTensorReadOnly(kt, 0);
                try enc.setTensorReadOnly(lot, 1);
                try enc.setTensorReadOnly(hit, 2);
                try enc.setTensor(ot, 3);
                try enc.setValue(QsRandomParams, &p, 4);
                try enc.dispatchThreads(.{ p.total, 1, 1 }, .{ @min(p.total, 256), 1, 1 });
            }
        };
        encodeOp(&.{ kb, lo_c, hi_c }, &.{out}, Runner.run, .{ kb.tensor, lo_c.tensor, hi_c.tensor, out.tensor, params }) catch return -1;
    }
    assignRetained(res, out);
    return 0;
}

pub fn mlx_random_categorical(res: *mlx_array, logits: mlx_array, axis: c_int, key: mlx_array, _: mlx_stream) callconv(.c) c_int {
    const lb_raw = boxFromArr(logits) orelse return -1;
    if (lb_raw.storage == .empty or lb_raw.tensor.ndim == 0) return -1;
    const lb_c = ensureContiguousBox(lb_raw) catch return -1;
    defer lb_c.release();
    const work_dt: ext.DType = if (lb_c.tensor.dtype == .bfloat16) .bfloat16 else .float32;
    const lb = castBox(lb_c, work_dt) catch return -1;
    defer lb.release();
    const kb = resolveRandomKey(key) catch return -1;
    defer kb.release();

    const nd: usize = lb.tensor.ndim;
    const ax = normAxis(axis, nd) orelse return -1;
    const oai = computeOuterAxisInner(lb.tensor.shapeSlice(), ax);
    var out_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    const out_nd = reduceOutputShape(lb.tensor.shapeSlice(), ax, false, &out_dims);

    const out = allocOutputBox(out_dims[0..out_nd], .uint32) catch return -1;
    defer out.release();
    if (oai.outer * oai.inner > 0 and oai.axis_len > 0) {
        const params: QsCatParams = .{
            .outer = oai.outer,
            .axis_len = oai.axis_len,
            .inner = oai.inner,
            .is_bf16 = if (work_dt == .bfloat16) 1 else 0,
        };
        const Runner = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, lt: ext.Tensor, kt: ext.Tensor, ot: ext.Tensor, p: QsCatParams) ext.Error!void {
                const pso = try getElemPso(ctx.dev, &ctx.pipelines, "qs_random_categorical");
                enc.setPipeline(pso);
                try enc.setTensorReadOnly(lt, 0);
                try enc.setTensorReadOnly(kt, 1);
                try enc.setTensor(ot, 2);
                try enc.setValue(QsCatParams, &p, 3);
                try enc.dispatchThreadgroups(.{ p.outer * p.inner, 1, 1 }, .{ 256, 1, 1 });
            }
        };
        encodeOp(&.{ lb, kb }, &.{out}, Runner.run, .{ lb.tensor, kb.tensor, out.tensor, params }) catch return -1;
    }
    assignRetained(res, out);
    return 0;
}

// ── Custom Metal Kernel Drop-In ABI (`mlx_fast_metal_kernel*`) ───────────────

const KernelPsoEntry = struct {
    key: u64,
    pipe: ext.device.Pipeline,
};

const KernelBox = struct {
    name: []u8,
    input_names: [][]u8,
    output_names: [][]u8,
    source: []u8,
    header: []u8,
    ensure_row_contiguous: bool,
    atomic_outputs: bool,
    write_in_mask: u32 = 0xFFFF_FFFF,
    shape_infos: [31]ext.custom_kernel.ShapeInfo = @splat(.{}),
    pso_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    pso_cache: std.AutoHashMapUnmanaged(u64, *const KernelPsoEntry) = .empty,
    fast_pso: std.atomic.Value(?*const KernelPsoEntry) = .init(null),
};

const OutSpec = struct {
    shape: [ext.types.MAX_DIMS]i32 = @splat(0),
    ndim: u8 = 0,
    dtype: ext.DType = .bfloat16,
};

const ConfigBox = struct {
    grid: [3]u32 = .{ 1, 1, 1 },
    tg: [3]u32 = .{ 1, 1, 1 },
    outputs: std.ArrayListUnmanaged(OutSpec) = .empty,
    templates: std.ArrayListUnmanaged(ext.custom_kernel.TemplateBinding) = .empty,
    template_names: std.ArrayListUnmanaged([]u8) = .empty,
    init_value: ?f32 = null,
    verbose: bool = false,
};

pub fn mlx_fast_metal_kernel_new(
    name: [*:0]const u8,
    input_names: mlx_vector_string,
    output_names: mlx_vector_string,
    source: [*:0]const u8,
    header: ?[*:0]const u8,
    ensure_row_contiguous: bool,
    atomic_outputs: bool,
) callconv(.c) mlx_fast_metal_kernel {
    const a = std.heap.c_allocator;
    const iv: *VecStringBox = @ptrCast(@alignCast(input_names.ctx orelse return .{ .ctx = null }));
    const ov: *VecStringBox = @ptrCast(@alignCast(output_names.ctx orelse return .{ .ctx = null }));

    const nm = a.dupe(u8, std.mem.span(name)) catch return .{ .ctx = null };
    const src = a.dupe(u8, std.mem.span(source)) catch {
        a.free(nm);
        return .{ .ctx = null };
    };
    const hdr = a.dupe(u8, if (header) |h| std.mem.span(h) else "") catch {
        a.free(src);
        a.free(nm);
        return .{ .ctx = null };
    };
    const in_names = a.alloc([]u8, iv.items.items.len) catch {
        a.free(hdr);
        a.free(src);
        a.free(nm);
        return .{ .ctx = null };
    };
    var in_got: usize = 0;
    for (iv.items.items, 0..) |s, i| {
        in_names[i] = a.dupe(u8, s) catch {
            for (in_names[0..in_got]) |x| a.free(x);
            a.free(in_names);
            a.free(hdr);
            a.free(src);
            a.free(nm);
            return .{ .ctx = null };
        };
        in_got = i + 1;
    }
    const out_names = a.alloc([]u8, ov.items.items.len) catch {
        for (in_names) |x| a.free(x);
        a.free(in_names);
        a.free(hdr);
        a.free(src);
        a.free(nm);
        return .{ .ctx = null };
    };
    var out_got: usize = 0;
    for (ov.items.items, 0..) |s, i| {
        out_names[i] = a.dupe(u8, s) catch {
            for (out_names[0..out_got]) |x| a.free(x);
            a.free(out_names);
            for (in_names) |x| a.free(x);
            a.free(in_names);
            a.free(hdr);
            a.free(src);
            a.free(nm);
            return .{ .ctx = null };
        };
        out_got = i + 1;
    }
    const kb = a.create(KernelBox) catch {
        for (out_names) |x| a.free(x);
        a.free(out_names);
        for (in_names) |x| a.free(x);
        a.free(in_names);
        a.free(hdr);
        a.free(src);
        a.free(nm);
        return .{ .ctx = null };
    };
    kb.* = .{
        .name = nm,
        .input_names = in_names,
        .output_names = out_names,
        .source = src,
        .header = hdr,
        .ensure_row_contiguous = ensure_row_contiguous,
        .atomic_outputs = atomic_outputs,
    };
    var in_const: [31][]const u8 = undefined;
    const n_in_info = @min(in_names.len, in_const.len);
    for (in_names[0..n_in_info], 0..) |s, i| in_const[i] = s;
    ext.custom_kernel.computeShapeInfosWithHeader(hdr, src, in_const[0..n_in_info], kb.shape_infos[0..n_in_info]);
    kb.write_in_mask = ext.custom_kernel.computeWriteInMaskDesc(.{
        .name = nm,
        .input_names = in_const[0..n_in_info],
        .output_names = &.{},
        .source = src,
        .header = hdr,
        .atomic_outputs = atomic_outputs,
    });
    return .{ .ctx = @ptrCast(kb) };
}

pub fn mlx_fast_metal_kernel_free(k: mlx_fast_metal_kernel) callconv(.c) c_int {
    const kb: *KernelBox = @ptrCast(@alignCast(k.ctx orelse return 0));
    const a = std.heap.c_allocator;
    var it = kb.pso_cache.valueIterator();
    while (it.next()) |ep| a.destroy(ep.*);
    kb.pso_cache.deinit(a);
    _ = std.c.pthread_mutex_destroy(&kb.pso_mu);
    a.free(kb.name);
    for (kb.input_names) |s| a.free(s);
    a.free(kb.input_names);
    for (kb.output_names) |s| a.free(s);
    a.free(kb.output_names);
    a.free(kb.source);
    a.free(kb.header);
    a.destroy(kb);
    return 0;
}

pub fn mlx_fast_metal_kernel_config_new() callconv(.c) mlx_fast_metal_kernel_config {
    const cfg = std.heap.c_allocator.create(ConfigBox) catch return .{ .ctx = null };
    cfg.* = .{};
    return .{ .ctx = @ptrCast(cfg) };
}

pub fn mlx_fast_metal_kernel_config_free(c: mlx_fast_metal_kernel_config) callconv(.c) c_int {
    const cfg: *ConfigBox = @ptrCast(@alignCast(c.ctx orelse return 0));
    const a = std.heap.c_allocator;
    cfg.outputs.deinit(a);
    cfg.templates.deinit(a);
    for (cfg.template_names.items) |s| a.free(s);
    cfg.template_names.deinit(a);
    a.destroy(cfg);
    return 0;
}

pub fn mlx_fast_metal_kernel_config_set_grid(c: mlx_fast_metal_kernel_config, x: c_int, y: c_int, z: c_int) callconv(.c) c_int {
    const cfg: *ConfigBox = @ptrCast(@alignCast(c.ctx orelse return -1));
    if (x <= 0 or y <= 0 or z <= 0) return -1;
    cfg.grid = .{ @intCast(x), @intCast(y), @intCast(z) };
    return 0;
}

pub fn mlx_fast_metal_kernel_config_set_thread_group(c: mlx_fast_metal_kernel_config, x: c_int, y: c_int, z: c_int) callconv(.c) c_int {
    const cfg: *ConfigBox = @ptrCast(@alignCast(c.ctx orelse return -1));
    if (x <= 0 or y <= 0 or z <= 0) return -1;
    cfg.tg = .{ @intCast(x), @intCast(y), @intCast(z) };
    return 0;
}

pub fn mlx_fast_metal_kernel_config_set_init_value(c: mlx_fast_metal_kernel_config, val: f32) callconv(.c) c_int {
    const cfg: *ConfigBox = @ptrCast(@alignCast(c.ctx orelse return -1));
    cfg.init_value = val;
    return 0;
}

pub fn mlx_fast_metal_kernel_config_set_verbose(c: mlx_fast_metal_kernel_config, verbose: bool) callconv(.c) c_int {
    const cfg: *ConfigBox = @ptrCast(@alignCast(c.ctx orelse return -1));
    cfg.verbose = verbose;
    return 0;
}

pub fn mlx_fast_metal_kernel_config_add_output_arg(
    c: mlx_fast_metal_kernel_config,
    shape: ?[*]const c_int,
    dim: usize,
    dtype: mlx_dtype,
) callconv(.c) c_int {
    const cfg: *ConfigBox = @ptrCast(@alignCast(c.ctx orelse return -1));
    if (dim > ext.types.MAX_DIMS) return -1;
    var spec: OutSpec = .{
        .ndim = @intCast(dim),
        .dtype = toQsDType(dtype) catch return -1,
    };
    if (dim > 0) {
        const sp = shape orelse return -1;
        for (0..dim) |i| spec.shape[i] = @intCast(sp[i]);
    }
    cfg.outputs.append(std.heap.c_allocator, spec) catch return -1;
    return 0;
}

pub fn mlx_fast_metal_kernel_config_add_template_arg_int(c: mlx_fast_metal_kernel_config, name: [*:0]const u8, val: c_int) callconv(.c) c_int {
    const cfg: *ConfigBox = @ptrCast(@alignCast(c.ctx orelse return -1));
    const nm = std.heap.c_allocator.dupe(u8, std.mem.span(name)) catch return -1;
    cfg.template_names.append(std.heap.c_allocator, nm) catch {
        std.heap.c_allocator.free(nm);
        return -1;
    };
    cfg.templates.append(std.heap.c_allocator, .{ .name = nm, .value = .{ .int = @intCast(val) } }) catch return -1;
    return 0;
}

pub fn mlx_fast_metal_kernel_config_add_template_arg_bool(c: mlx_fast_metal_kernel_config, name: [*:0]const u8, val: bool) callconv(.c) c_int {
    const cfg: *ConfigBox = @ptrCast(@alignCast(c.ctx orelse return -1));
    const nm = std.heap.c_allocator.dupe(u8, std.mem.span(name)) catch return -1;
    cfg.template_names.append(std.heap.c_allocator, nm) catch {
        std.heap.c_allocator.free(nm);
        return -1;
    };
    cfg.templates.append(std.heap.c_allocator, .{ .name = nm, .value = .{ .bool_ = val } }) catch return -1;
    return 0;
}

pub fn mlx_fast_metal_kernel_config_add_template_arg_dtype(c: mlx_fast_metal_kernel_config, name: [*:0]const u8, dt: mlx_dtype) callconv(.c) c_int {
    const cfg: *ConfigBox = @ptrCast(@alignCast(c.ctx orelse return -1));
    const qdt = toQsDType(dt) catch return -1;
    const nm = std.heap.c_allocator.dupe(u8, std.mem.span(name)) catch return -1;
    cfg.template_names.append(std.heap.c_allocator, nm) catch {
        std.heap.c_allocator.free(nm);
        return -1;
    };
    cfg.templates.append(std.heap.c_allocator, .{ .name = nm, .value = .{ .dtype = qdt } }) catch return -1;
    return 0;
}

pub fn mlx_fast_metal_kernel_apply(
    res: *mlx_vector_array,
    k: mlx_fast_metal_kernel,
    inputs: mlx_vector_array,
    c: mlx_fast_metal_kernel_config,
    s: mlx_stream,
) callconv(.c) c_int {
    const scope = ScopedOpStream.enter(s);
    defer scope.exit();
    const kb: *KernelBox = @ptrCast(@alignCast(k.ctx orelse return -1));
    const cfg: *ConfigBox = @ptrCast(@alignCast(c.ctx orelse return -1));
    const iv: *VecArrayBox = @ptrCast(@alignCast(inputs.ctx orelse return -1));

    var in_tensors: [31]ext.Tensor = undefined;
    var in_boxes: [31]*ArrayBox = undefined;
    var out_tensors: [16]ext.Tensor = undefined;
    var out_boxes: [16]*ArrayBox = undefined;
    if (iv.items.items.len != kb.input_names.len or cfg.outputs.items.len != kb.output_names.len or
        iv.items.items.len > in_tensors.len or cfg.outputs.items.len > out_tensors.len) return -1;

    var n_in: usize = 0;
    defer for (in_boxes[0..n_in]) |ib| ib.release();
    for (iv.items.items, 0..) |a, i| {
        const b = boxFromArr(a) orelse return -1;
        if (b.storage == .empty) return -1;
        // Match MLX semantics: `ensure_row_contiguous` materializes non-contiguous inputs!
        if (kb.ensure_row_contiguous and !b.tensor.isRowContiguous()) {
            in_boxes[i] = copyBoxContiguous(b) catch return -1;
        } else {
            b.retain();
            in_boxes[i] = b;
        }
        n_in = i + 1;
        in_tensors[i] = in_boxes[i].tensor;
    }

    var n_alloc: usize = 0;
    for (cfg.outputs.items, 0..) |spec, i| {
        out_boxes[i] = allocOutputBox(spec.shape[0..spec.ndim], spec.dtype) catch {
            for (out_boxes[0..n_alloc]) |ob| ob.release();
            return -1;
        };
        n_alloc = i + 1;
        out_tensors[i] = out_boxes[i].tensor;
    }

    var in_name_slices: [31][]const u8 = undefined;
    var out_name_slices: [16][]const u8 = undefined;
    for (kb.input_names, 0..) |nm, i| in_name_slices[i] = nm;
    for (kb.output_names, 0..) |nm, i| out_name_slices[i] = nm;

    const desc: ext.custom_kernel.KernelDesc = .{
        .name = kb.name,
        .input_names = in_name_slices[0..kb.input_names.len],
        .output_names = out_name_slices[0..kb.output_names.len],
        .source = kb.source,
        .header = kb.header,
        .atomic_outputs = kb.atomic_outputs,
        .math_mode = if (root.types.isMlxMathOrder()) .precise else .fast,
    };

    // Fast O(1) specialization cache on KernelBox: skips 30 KB MSL source generation & scanning on hit!
    var h = std.hash.Wyhash.init(0x9e3779b97f4a7c15);
    const mm_val: c_int = @intFromEnum(desc.math_mode);
    h.update(std.mem.asBytes(&mm_val));
    for (cfg.templates.items) |ta| {
        h.update(ta.name);
        switch (ta.value) {
            .int => |v| {
                const tag_b = [_]u8{1};
                h.update(&tag_b);
                h.update(std.mem.asBytes(&v));
            },
            .bool_ => |b| {
                const tag_b = [_]u8{ 2, @intFromBool(b) };
                h.update(&tag_b);
            },
            .dtype => |dt| {
                const tag_b = [_]u8{ 3, @intFromEnum(dt) };
                h.update(&tag_b);
            },
        }
    }
    for (in_tensors[0..n_in]) |in_t| {
        const flags: u8 = (@as(u8, @intFromBool(in_t.ndim == 0)) << 1) |
            @as(u8, @intFromBool(in_t.ndim > 0 and in_t.elemCount() < ext.custom_kernel.MAX_CONSTANT_ARRAY_SIZE));
        const b2 = [_]u8{ @intFromEnum(in_t.dtype), flags };
        h.update(&b2);
    }
    for (out_tensors[0..n_alloc]) |out_t| {
        const b1 = [_]u8{@intFromEnum(out_t.dtype)};
        h.update(&b1);
    }
    const spec_key = h.final();

    const Runner = struct {
        fn run(
            ctx: *root.Context,
            enc: *ext.Encoder,
            kbox: *KernelBox,
            key: u64,
            d: ext.custom_kernel.KernelDesc,
            ins: []const ext.Tensor,
            outs: []const ext.Tensor,
            tmpls: []const ext.custom_kernel.TemplateBinding,
            grid: [3]u32,
            tg: [3]u32,
            init_v: ?f32,
        ) ext.Error!void {
            const pso: ext.device.Pipeline = if (kbox.fast_pso.load(.acquire)) |fe| blk_fast: {
                if (fe.key == key) break :blk_fast fe.pipe;
                _ = std.c.pthread_mutex_lock(&kbox.pso_mu);
                const cached_opt = kbox.pso_cache.get(key);
                _ = std.c.pthread_mutex_unlock(&kbox.pso_mu);
                if (cached_opt) |ep| {
                    kbox.fast_pso.store(ep, .release);
                    break :blk_fast ep.pipe;
                }
                var gen = try ext.custom_kernel.generateSource(std.heap.c_allocator, d, ins, outs, tmpls);
                defer gen.deinit(std.heap.c_allocator);
                const compiled = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, d.math_mode);
                _ = std.c.pthread_mutex_lock(&kbox.pso_mu);
                defer _ = std.c.pthread_mutex_unlock(&kbox.pso_mu);
                if (kbox.pso_cache.get(key)) |existing| {
                    kbox.fast_pso.store(existing, .release);
                    break :blk_fast existing.pipe;
                }
                const entry = std.heap.c_allocator.create(KernelPsoEntry) catch break :blk_fast compiled;
                entry.* = .{ .key = key, .pipe = compiled };
                kbox.pso_cache.put(std.heap.c_allocator, key, entry) catch {
                    std.heap.c_allocator.destroy(entry);
                    break :blk_fast compiled;
                };
                kbox.fast_pso.store(entry, .release);
                break :blk_fast compiled;
            } else blk_miss: {
                _ = std.c.pthread_mutex_lock(&kbox.pso_mu);
                const cached_opt = kbox.pso_cache.get(key);
                _ = std.c.pthread_mutex_unlock(&kbox.pso_mu);
                if (cached_opt) |ep| {
                    kbox.fast_pso.store(ep, .release);
                    break :blk_miss ep.pipe;
                }
                var gen = try ext.custom_kernel.generateSource(std.heap.c_allocator, d, ins, outs, tmpls);
                defer gen.deinit(std.heap.c_allocator);
                const compiled = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, d.math_mode);
                _ = std.c.pthread_mutex_lock(&kbox.pso_mu);
                defer _ = std.c.pthread_mutex_unlock(&kbox.pso_mu);
                if (kbox.pso_cache.get(key)) |existing| {
                    kbox.fast_pso.store(existing, .release);
                    break :blk_miss existing.pipe;
                }
                const entry = std.heap.c_allocator.create(KernelPsoEntry) catch break :blk_miss compiled;
                entry.* = .{ .key = key, .pipe = compiled };
                kbox.pso_cache.put(std.heap.c_allocator, key, entry) catch {
                    std.heap.c_allocator.destroy(entry);
                    break :blk_miss compiled;
                };
                kbox.fast_pso.store(entry, .release);
                break :blk_miss compiled;
            };
            return ext.custom_kernel.dispatchPsoRw(
                ctx.dev,
                &ctx.pipelines,
                enc,
                pso,
                kbox.shape_infos[0..ins.len],
                ins,
                outs,
                grid,
                tg,
                init_v,
                kbox.write_in_mask,
            );
        }
    };

    encodeCustomOp(in_boxes[0..n_in], out_boxes[0..n_alloc], kb.write_in_mask, Runner.run, .{
        kb,
        spec_key,
        desc,
        in_tensors[0..n_in],
        out_tensors[0..n_alloc],
        cfg.templates.items,
        cfg.grid,
        cfg.tg,
        cfg.init_value,
    }) catch {
        for (out_boxes[0..n_alloc]) |ob| ob.release();
        return -1;
    };

    var out_arrs: [16]mlx_array = undefined;
    for (out_boxes[0..n_alloc], 0..) |ob, i| out_arrs[i] = arrFromBox(ob);
    const out_vec = mlx_vector_array_new_data(&out_arrs, n_alloc);
    for (out_boxes[0..n_alloc]) |ob| ob.release();
    if (out_vec.ctx == null) return -1;
    if (res.ctx != null) _ = mlx_vector_array_free(res.*);
    res.* = out_vec;
    return 0;
}

// Additional MLX-C entry points. Replace destinations only after construction succeeds.
pub fn mlx_array_new_data_managed(data: ?*anyopaque, shape: ?[*]const c_int, dim: c_int, dtype: mlx_dtype, dtor: ?*const fn (?*anyopaque) callconv(.c) void) callconv(.c) mlx_array {
    return mlx_array_new_data_managed_payload(data, shape, dim, dtype, data, dtor);
}

pub fn mlx_array_dim(arr: mlx_array, axis: c_int) callconv(.c) c_int {
    const dims = getShape(arr);
    return dims[normAxis(axis, dims.len) orelse return 0];
}

pub fn mlx_dtype_size(dtype: mlx_dtype) callconv(.c) usize {
    return switch (dtype) {
        .complex64, .float64 => 8,
        else => (toQsDType(dtype) catch return 0).byteSize(),
    };
}

fn replaceArray(dst: *mlx_array, owned: mlx_array) c_int {
    if (owned.ctx == null) return -1;
    _ = mlx_array_free(dst.*);
    dst.* = owned;
    return 0;
}

pub fn mlx_array_set_data(dst: *mlx_array, data: ?*const anyopaque, shape: ?[*]const c_int, dim: c_int, dtype: mlx_dtype) callconv(.c) c_int {
    return replaceArray(dst, mlx_array_new_data(data, shape, dim, dtype));
}

pub fn mlx_array_new_float32(value: f32) callconv(.c) mlx_array {
    return mlx_array_new_float(value);
}

pub fn mlx_array_data_int16(arr: mlx_array) callconv(.c) ?[*]const i16 {
    return @ptrCast(@alignCast(mlx_array_data_raw(arr) orelse return null));
}

fn scalarBits(comptime T: type, res: *T, arr: mlx_array, dtype: mlx_dtype) c_int {
    if (mlx_array_size(arr) != 1 or mlx_array_dtype(arr) != dtype) return -1;
    const bytes = mlx_array_data_raw(arr) orelse return -1;
    @memcpy(std.mem.asBytes(res), bytes[0..@sizeOf(T)]);
    return 0;
}

pub fn mlx_device_equal(a: mlx_device, b: mlx_device) callconv(.c) bool {
    return a.ctx == b.ctx;
}

pub fn mlx_device_set(dst: *mlx_device, src: mlx_device) callconv(.c) c_int {
    dst.* = src;
    return 0;
}

pub fn mlx_device_get_index(index: *c_int, device: mlx_device) callconv(.c) c_int {
    if (device.ctx == null) return -1;
    index.* = 0;
    return 0;
}

pub fn mlx_device_count(count: *c_int, dtype: mlx_device_type) callconv(.c) c_int {
    var available: bool = false;
    if (mlx_device_is_available(&available, mlx_device_new_type(dtype, 0)) != 0) return -1;
    count.* = @intFromBool(available);
    return 0;
}

pub fn mlx_array_set_int(dst: *mlx_array, value: c_int) callconv(.c) c_int {
    return replaceArray(dst, mlx_array_new_int(value));
}

pub fn mlx_array_set_bool(dst: *mlx_array, value: bool) callconv(.c) c_int {
    return replaceArray(dst, mlx_array_new_bool(value));
}

pub fn mlx_array_set_float(dst: *mlx_array, value: f32) callconv(.c) c_int {
    return replaceArray(dst, mlx_array_new_float(value));
}

pub fn mlx_array_set_float32(dst: *mlx_array, value: f32) callconv(.c) c_int {
    return replaceArray(dst, mlx_array_new_float32(value));
}

pub fn mlx_array_item_int8(res: *i8, arr: mlx_array) callconv(.c) c_int {
    return scalarBits(i8, res, arr, .int8);
}

pub fn mlx_array_item_int16(res: *i16, arr: mlx_array) callconv(.c) c_int {
    return scalarBits(i16, res, arr, .int16);
}

pub fn mlx_array_item_int64(res: *i64, arr: mlx_array) callconv(.c) c_int {
    return scalarBits(i64, res, arr, .int64);
}

pub fn mlx_array_item_uint8(res: *u8, arr: mlx_array) callconv(.c) c_int {
    return scalarBits(u8, res, arr, .uint8);
}

pub fn mlx_array_item_uint16(res: *u16, arr: mlx_array) callconv(.c) c_int {
    return scalarBits(u16, res, arr, .uint16);
}

pub fn mlx_array_item_uint32(res: *u32, arr: mlx_array) callconv(.c) c_int {
    return scalarBits(u32, res, arr, .uint32);
}

pub fn mlx_array_item_uint64(res: *u64, arr: mlx_array) callconv(.c) c_int {
    return scalarBits(u64, res, arr, .uint64);
}

pub fn mlx_array_item_float16(res: *f16, arr: mlx_array) callconv(.c) c_int {
    return scalarBits(f16, res, arr, .float16);
}

pub fn mlx_array_item_bfloat16(res: *u16, arr: mlx_array) callconv(.c) c_int {
    return scalarBits(u16, res, arr, .bfloat16);
}

// The plugin kit consumes an integer status. Pinned MLX-C declares a void destructor.
pub fn mlx_fast_metal_kernel_free_c(kernel: mlx_fast_metal_kernel) callconv(.c) void {
    _ = mlx_fast_metal_kernel_free(kernel);
}

// The plugin kit consumes an integer status. Pinned MLX-C declares a void destructor.
pub fn mlx_fast_metal_kernel_config_free_c(config: mlx_fast_metal_kernel_config) callconv(.c) void {
    _ = mlx_fast_metal_kernel_config_free(config);
}

// Metal inference compatibility operations.
pub fn mlx_get_default_stream(out: *mlx_stream, device: mlx_device) callconv(.c) c_int {
    if (device.ctx == null) return -1;
    if (device.ctx == @as(?*anyopaque, @ptrCast(&g_cpu_device_token))) {
        out.* = mlx_default_cpu_stream_new();
    } else {
        out.* = mlx_default_gpu_stream_new();
    }
    return 0;
}

pub fn mlx_synchronize_default() callconv(.c) c_int {
    return mlx_synchronize(.{ .ctx = null });
}

pub fn mlx_metal_is_nax_available(out: *bool) callconv(.c) c_int {
    out.* = false;
    if (comptime !builtin.os.tag.isDarwin()) return 0;
    const ctx = getContext() catch return 0;
    out.* = ctx.dev.info.backend == .metal and ctx.dev.info.supportsNax();
    return 0;
}

fn optionalBox(a: mlx_array) ?*ArrayBox {
    const b = boxFromArr(a) orelse return null;
    return if (b.storage == .empty) null else b;
}

pub fn mlx_fast_layer_norm(out: *mlx_array, a: mlx_array, weight: mlx_array, bias: mlx_array, eps: f32, s: mlx_stream) callconv(.c) c_int {
    const scope = ScopedOpStream.enter(s);
    defer scope.exit();
    const x = optionalBox(a) orelse return -1;
    const shape = getShape(a);
    if (shape.len == 0) return -1;
    const w = optionalBox(weight);
    const b = optionalBox(bias);
    var dtype = x.tensor.dtype;
    for ([_]?*ArrayBox{ w, b }) |opt| {
        const param = opt orelse continue;
        if (param.tensor.ndim != 1 or param.tensor.shape[0] != shape[shape.len - 1]) return -1;
        if (w != null) dtype = promoteDType(dtype, param.tensor.dtype);
    }
    if (!isFloatDType(dtype)) return -1;
    const width: u32 = @intCast(shape[shape.len - 1]);
    if (width == 0 or x.tensor.elemCount() == 0) return mlx_astype(out, a, fromQsDType(dtype), s);
    const input = denseAs(x, dtype) catch return -1;
    defer input.release();
    const scale = denseAs(w orelse x, dtype) catch return -1;
    defer scale.release();
    const offset = denseAs(b orelse x, dtype) catch return -1;
    defer offset.release();
    const y = allocOutputBox(shape, dtype) catch return -1;
    defer y.release();
    var params: InferenceParams = @splat(0);
    params[0] = width;
    params[1] = @bitCast(eps);
    params[2] = @intFromBool(w != null);
    params[3] = @intFromBool(b != null);
    const name: [:0]const u8 = switch (dtype) {
        .float32 => "qs_ln_f32",
        .float16 => "qs_ln_f16",
        .bfloat16 => "qs_ln_bf16",
        else => return -1,
    };
    dispatchInference(name, &.{ input, scale, offset }, &.{y}, params, x.tensor.elemCount() / width) catch return -1;
    assignRetained(out, y);
    return 0;
}

pub fn mlx_softmax(out: *mlx_array, a: mlx_array, precise: bool, s: mlx_stream) callconv(.c) c_int {
    var axes: [ext.types.MAX_DIMS]c_int = undefined;
    const n = mlx_array_ndim(a);
    for (0..n) |i| axes[i] = @intCast(i);
    return mlx_softmax_axes(out, a, &axes, n, precise, s);
}

pub fn mlx_softmax_axes(out: *mlx_array, a: mlx_array, axes: ?[*]const c_int, n: usize, precise: bool, s: mlx_stream) callconv(.c) c_int {
    const x = optionalBox(a) orelse return -1;
    const shape = x.tensor.shapeSlice();
    if (x.tensor.elemCount() == 0) return mlx_array_set(out, a);
    if (n == 0) return mlx_ones(out, shape.ptr, shape.len, mlx_array_dtype(a), s);
    if (n > shape.len) return -1;
    const list = axes orelse return -1;
    if (n == 1) return mlx_softmax_axis(out, a, list[0], precise, s);
    var reduce: [ext.types.MAX_DIMS]bool = @splat(false);
    for (list[0..n]) |axis| {
        const d = normAxis(axis, shape.len) orelse return -1;
        if (reduce[d]) return -1;
        reduce[d] = true;
    }
    if (n == shape.len and x.tensor.dtype == .float32 and root.types.isMlxMathOrder() and
        x.tensor.elemCount() != shape[shape.len - 1]) {
        var parts: [4]mlx_array = @splat(.{});
        defer for (parts) |part| { _ = mlx_array_free(part); };
        if (mlx_max(&parts[0], a, true, s) != 0 or
            mlx_subtract(&parts[1], a, parts[0], s) != 0 or
            mlx_exp(&parts[2], parts[1], s) != 0 or
            mlx_sum(&parts[3], parts[2], true, s) != 0) return -1;
        return mlx_divide(out, parts[2], parts[3], s);
    }
    var order: [ext.types.MAX_DIMS]i32 = undefined;
    var inverse: [ext.types.MAX_DIMS]i32 = undefined;
    var dims: [ext.types.MAX_DIMS]i32 = undefined;
    var cols: i32 = 1;
    var pos: usize = 0;
    for ([_]bool{ false, true }) |selected| {
        for (shape, 0..) |d, i| {
            if (reduce[i] != selected) continue;
            order[pos] = @intCast(i);
            inverse[i] = @intCast(pos);
            dims[pos] = d;
            if (selected) cols = std.math.mul(i32, cols, d) catch return -1;
            pos += 1;
        }
    }
    var tmp: [4]mlx_array = @splat(.{});
    defer for (tmp) |t| { _ = mlx_array_free(t); };
    if (mlx_transpose_axes(&tmp[0], a, &order, shape.len, s) != 0 or
        mlx_reshape(&tmp[1], tmp[0], &.{ -1, cols }, 2, s) != 0 or
        mlx_softmax_axis(&tmp[2], tmp[1], -1, precise, s) != 0 or
        mlx_reshape(&tmp[3], tmp[2], &dims, shape.len, s) != 0) return -1;
    return mlx_transpose_axes(out, tmp[3], &inverse, shape.len, s);
}

pub fn mlx_random_categorical_shape(out: *mlx_array, logits: mlx_array, axis: c_int, shape: ?[*]const c_int, n: usize, key: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const dims = getShape(logits);
    const ax = normAxis(axis, dims.len) orelse return -1;
    if (n >= ext.types.MAX_DIMS or n + 1 < dims.len or dims[ax] <= 0) return -1;
    const insert = n + 1 - dims.len + ax;
    var expanded: [ext.types.MAX_DIMS]i32 = undefined;
    expanded[insert] = dims[ax];
    if (n > 0) {
        const sp = shape orelse return -1;
        for (sp[0..n], 0..) |d, i| expanded[if (i < insert) i else i + 1] = d;
    }
    var view: mlx_array = .{};
    defer _ = mlx_array_free(view);
    if (mlx_broadcast_to(&view, logits, &expanded, n + 1, s) != 0) return -1;
    return mlx_random_categorical(out, view, @intCast(insert), key, s);
}

pub fn mlx_random_categorical_num_samples(out: *mlx_array, logits: mlx_array, axis: c_int, samples: c_int, key: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const dims = getShape(logits);
    const ax = normAxis(axis, dims.len) orelse return -1;
    if (samples < 0 or dims.len >= ext.types.MAX_DIMS) return -1;
    var shape: [ext.types.MAX_DIMS]i32 = undefined;
    for (dims, 0..) |d, i| {
        if (i != ax) shape[if (i < ax) i else i - 1] = d;
    }
    shape[dims.len - 1] = samples;
    var view: mlx_array = .{};
    defer _ = mlx_array_free(view);
    if (mlx_expand_dims(&view, logits, -1, s) != 0) return -1;
    return mlx_random_categorical_shape(out, view, @intCast(ax), &shape, dims.len, key, s);
}

// Shared bindings for the inference kernels. Use encodeOp so replay and async
// submission see every read and write, including optional state tensors.
const InferenceParams = [16]u32;
fn dispatchInference(name: [:0]const u8, inputs: []const *ArrayBox, outputs: []const *ArrayBox, p: InferenceParams, total: usize) ext.Error!void {
    if (total == 0) return;
    const count = std.math.cast(u32, total) orelse return ext.Error.InvalidShape;
    for (inputs) |item| if (item.tensor.elemCount() > std.math.maxInt(u32)) return ext.Error.InvalidShape;
    for (outputs) |item| if (item.tensor.elemCount() > std.math.maxInt(u32)) return ext.Error.InvalidShape;
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, kernel: [:0]const u8, ins: []const *ArrayBox, outs: []const *ArrayBox, params: InferenceParams, threads: u32) ext.Error!void {
            enc.setPipeline(try getElemPso(ctx.dev, &ctx.pipelines, kernel));
            for (ins, 0..) |item, i| try enc.setTensorReadOnly(item.tensor, @intCast(i));
            for (outs, 0..) |item, i| try enc.setTensor(item.tensor, @intCast(ins.len + i));
            try enc.setValue(InferenceParams, &params, @intCast(ins.len + outs.len));
            if (std.mem.startsWith(u8, kernel, "qs_ln_")) {
                const size: u32 = if (params[0] <= 6656) ceilDiv(params[0], 256) * 32 else 1024;
                try enc.dispatchThreadgroups(.{ threads, 1, 1 }, .{ size, 1, 1 });
            } else {
                try enc.dispatchThreads(.{ threads, 1, 1 }, .{ 128, 1, 1 });
            }
        }
    };
    try encodeOp(inputs, outputs, Runner.run, .{ name, inputs, outputs, p, count });
}

fn denseAs(a: *ArrayBox, dt: ext.DType) ext.Error!*ArrayBox {
    const dense = try ensureContiguousBox(a);
    defer dense.release();
    return castBox(dense, dt);
}

fn finishFloat(out: *mlx_array, value: *ArrayBox, dt: ext.DType) c_int {
    const cast = castBox(value, dt) catch return -1;
    assignResult(out, cast);
    return 0;
}

pub fn mlx_to_fp8(out: *mlx_array, a: mlx_array, _: mlx_stream) callconv(.c) c_int {
    const x = optionalBox(a) orelse return -1;
    if (!isFloatDType(x.tensor.dtype)) return -1;
    const src = denseAs(x, .float32) catch return -1;
    defer src.release();
    const dst = allocOutputBox(src.tensor.shapeSlice(), .uint8) catch return -1;
    defer dst.release();
    dispatchInference("qs_encode_fp8", &.{src}, &.{dst}, @splat(0), dst.tensor.elemCount()) catch return -1;
    assignRetained(out, dst);
    return 0;
}

pub fn mlx_from_fp8(out: *mlx_array, a: mlx_array, dtype: mlx_dtype, _: mlx_stream) callconv(.c) c_int {
    const x = optionalBox(a) orelse return -1;
    const dt = toQsDType(dtype) catch return -1;
    if (!isFloatDType(dt) or x.tensor.dtype != .uint8) return -1;
    const src = ensureContiguousBox(x) catch return -1;
    defer src.release();
    const dst = allocOutputBox(src.tensor.shapeSlice(), .float32) catch return -1;
    defer dst.release();
    dispatchInference("qs_decode_fp8", &.{src}, &.{dst}, @splat(0), dst.tensor.elemCount()) catch return -1;
    return finishFloat(out, dst, dt);
}

fn hasDims(x: *ArrayBox, expected: []const i32) bool {
    return std.mem.eql(i32, x.tensor.shapeSlice(), expected);
}

pub fn mlx_fast_gated_delta_update(out: *mlx_vector_array, q: mlx_array, k: mlx_array, v: mlx_array, gates: mlx_array, beta: mlx_array, initial: mlx_array, mask: mlx_array, _: mlx_stream) callconv(.c) c_int {
    const qb = optionalBox(q) orelse return -1;
    const kb = optionalBox(k) orelse return -1;
    const vb = optionalBox(v) orelse return -1;
    const gb = optionalBox(gates) orelse return -1;
    const bb = optionalBox(beta) orelse return -1;
    const init_box = optionalBox(initial);
    const mb = optionalBox(mask);
    const qs_dims = qb.tensor.shapeSlice();
    const vs = vb.tensor.shapeSlice();
    if (qs_dims.len != 4 or vs.len != 4 or !hasDims(kb, qs_dims) or
        !std.mem.eql(i32, qs_dims[0..2], vs[0..2])) return -1;
    const hk = qs_dims[2];
    const dk = qs_dims[3];
    const hv = vs[2];
    const dv = vs[3];
    if (hk <= 0 or hv <= 0 or @rem(hv, hk) != 0 or dv <= 0 or dk <= 0 or vs[1] == 0) return -1;
    const state_shape = [_]i32{ vs[0], hv, dv, dk };
    if (!hasDims(bb, vs[0..3]) or (!hasDims(gb, vs[0..3]) and !hasDims(gb, &.{ vs[0], vs[1], hv, dk }))) return -1;
    if (init_box) |ib| if (!hasDims(ib, &state_shape)) return -1;
    if (mb) |m| if (!hasDims(m, vs[0..2])) return -1;
    const promoted = promoteDType(qb.tensor.dtype, kb.tensor.dtype);
    const dtype: ext.DType = if (isFloatDType(promoted)) promoted else .float32;
    var inputs: [7]*ArrayBox = undefined;
    var used: usize = 0;
    defer for (inputs[0..used]) |item| item.release();
    for ([_]*ArrayBox{ qb, kb, vb, gb, bb, init_box orelse qb, mb orelse qb }, 0..) |item, i| {
        const typed = castBox(item, if (i < 3) dtype else if (i == 6 and mb != null) .bool_ else item.tensor.dtype) catch return -1;
        defer typed.release();
        inputs[i] = denseAs(typed, .float32) catch return -1;
        used += 1;
    }
    const y = allocOutputBox(vs, .float32) catch return -1;
    defer y.release();
    const state = allocOutputBox(&state_shape, .float32) catch return -1;
    defer state.release();
    var p: InferenceParams = @splat(0);
    for ([_]i32{ vs[1], hk, dk, hv, dv }, 0..) |dim, i| p[i] = @intCast(dim);
    p[5] = @intFromBool(gb.tensor.ndim == 4);
    p[6] = @intFromBool(init_box != null);
    p[7] = @intFromBool(mb != null);
    dispatchInference("qs_gated_delta", &inputs, &.{ y, state }, p, state.tensor.elemCount() / p[2]) catch return -1;
    const cast = castBox(y, dtype) catch return -1;
    defer cast.release();
    const pair = [_]mlx_array{ arrFromBox(cast), arrFromBox(state) };
    const result = mlx_vector_array_new_data(&pair, 2);
    if (result.ctx == null) return -1;
    _ = mlx_vector_array_free(out.*);
    out.* = result;
    return 0;
}

const MatrixShape = [ext.types.MAX_DIMS]c_int;

fn matrixBatch(buf: *MatrixShape, a: []const c_int, b: []const c_int) ?usize {
    const rank = @max(a.len, b.len);
    if (rank + 2 > buf.len) return null;
    for (0..rank) |i| {
        const l = if (i + a.len >= rank) a[i + a.len - rank] else 1;
        const r = if (i + b.len >= rank) b[i + b.len - rank] else 1;
        if (l != r and l != 1 and r != 1) return null;
        buf[i] = if (l == 1) r else l;
    }
    return rank;
}

fn matrixView(a: mlx_array, shape: []const c_int, dt: ext.DType, s: mlx_stream) ?*ArrayBox {
    var view: mlx_array = .{};
    defer _ = mlx_array_free(view);
    if (mlx_broadcast_to(&view, a, shape.ptr, shape.len, s) != 0) return null;
    return denseAs(boxFromArr(view) orelse return null, dt) catch null;
}

fn integerIndex(x: *ArrayBox) bool {
    return x.tensor.dtype != .bool_ and !isFloatDType(x.tensor.dtype);
}

pub fn mlx_segmented_mm(out: *mlx_array, a: mlx_array, b: mlx_array, segments: mlx_array, _: mlx_stream) callconv(.c) c_int {
    const x = optionalBox(a) orelse return -1;
    const w = optionalBox(b) orelse return -1;
    const idx = optionalBox(segments) orelse return -1;
    const l = getShape(a);
    const r = getShape(b);
    const ranges = getShape(segments);
    const dt = promoteDType(x.tensor.dtype, w.tensor.dtype);
    if (!isFloatDType(dt) or l.len != 2 or r.len != 2 or l[1] != r[0] or !integerIndex(idx)) return -1;
    if (ranges.len == 0 or ranges.len >= ext.types.MAX_DIMS or ranges[ranges.len - 1] != 2) return -1;
    var shape: MatrixShape = undefined;
    @memcpy(shape[0 .. ranges.len - 1], ranges[0 .. ranges.len - 1]);
    shape[ranges.len - 1] = l[0];
    shape[ranges.len] = r[1];
    const lhs = denseAs(x, .float32) catch return -1;
    defer lhs.release();
    const rhs = denseAs(w, .float32) catch return -1;
    defer rhs.release();
    const bounds = denseAs(idx, .uint32) catch return -1;
    defer bounds.release();
    const y = allocOutputBox(shape[0 .. ranges.len + 1], .float32) catch return -1;
    defer y.release();
    var p: InferenceParams = @splat(0);
    p[0] = @intCast(l[0]);
    p[1] = @intCast(r[1]);
    p[2] = @intCast(l[1]);
    dispatchInference("qs_interval_mm", &.{ lhs, rhs, bounds }, &.{y}, p, y.tensor.elemCount()) catch return -1;
    return finishFloat(out, y, dt);
}

pub fn mlx_block_masked_mm(out: *mlx_array, a: mlx_array, b: mlx_array, block: c_int, om: mlx_array, lm: mlx_array, rm: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const x = optionalBox(a) orelse return -1;
    const w = optionalBox(b) orelse return -1;
    if (optionalBox(om) == null and optionalBox(lm) == null and optionalBox(rm) == null) return mlx_matmul(out, a, b, s);
    const dt = promoteDType(x.tensor.dtype, w.tensor.dtype);
    if ((block != 32 and block != 64) or !isFloatDType(dt)) return -1;
    const l = getShape(a);
    const r = getShape(b);
    if (l.len == 0 or r.len == 0) return -1;
    const k = l[l.len - 1];
    const m = if (l.len == 1) 1 else l[l.len - 2];
    const n = if (r.len == 1) 1 else r[r.len - 1];
    if (k != r[r.len -| 2]) return -1;
    var shape: MatrixShape = undefined;
    const rank = matrixBatch(&shape, l[0..l.len -| 2], r[0..r.len -| 2]) orelse return -1;
    var views: [5]*ArrayBox = undefined;
    var count: usize = 0;
    defer for (views[0..count]) |v| v.release();
    var p: InferenceParams = @splat(0);
    p[0] = @intCast(m);
    p[1] = @intCast(n);
    p[2] = @intCast(k);
    p[3] = @intCast(block);
    const rows = [_]c_int{ m, k, m, m, k };
    const cols = [_]c_int{ k, n, n, k, n };
    for ([_]mlx_array{ a, b, om, lm, rm }, 0..) |item, i| {
        if (optionalBox(item) == null) {
            views[i] = views[0];
            views[i].retain();
        } else {
            const bs = if (i < 2) 1 else block;
            if (i >= 2) p[i + 2] = 1;
            var len = rank;
            if (!(l.len == 1 and i != 1 and i != 4)) {
                shape[len] = @intCast(ceilDiv(@intCast(rows[i]), @intCast(bs)));
                len += 1;
            }
            if (!(r.len == 1 and i != 0 and i != 3)) {
                shape[len] = @intCast(ceilDiv(@intCast(cols[i]), @intCast(bs)));
                len += 1;
            }
            views[i] = matrixView(item, shape[0..len], .float32, s) orelse return -1;
        }
        count += 1;
    }
    shape[rank] = if (l.len == 1) n else m;
    shape[rank + 1] = n;
    const len = rank + @as(usize, @intFromBool(l.len > 1)) + @as(usize, @intFromBool(r.len > 1));
    const y = allocOutputBox(shape[0..len], .float32) catch return -1;
    defer y.release();
    dispatchInference("qs_mask_mm", &views, &.{y}, p, y.tensor.elemCount()) catch return -1;
    return finishFloat(out, y, dt);
}

fn qqGroups(input: *ArrayBox, scales: ?*ArrayBox, global: ?*ArrayBox, size: u32, bits: u32, dt: ext.DType) ?*ArrayBox {
    const data = denseAs(input, if (scales != null) .uint32 else .float32) catch return null;
    defer data.release();
    const codes = ensureContiguousBox(scales orelse data) catch return null;
    defer codes.release();
    const gain = ensureContiguousBox(global orelse data) catch return null;
    defer gain.release();
    const len = data.tensor.elemCount() * (if (scales != null) 32 / bits else 1);
    const result = allocOutputBox(&.{std.math.cast(i32, len) orelse return null}, .float32) catch return null;
    var p: InferenceParams = @splat(0);
    p[0] = size;
    p[1] = bits;
    p[2] = @intFromBool(scales != null);
    p[3] = @intFromBool(global != null);
    p[4] = @backingInt(dt);
    dispatchInference("qs_qq_groups", &.{ data, codes, gain }, &.{result}, p, len / size) catch {
        result.release();
        return null;
    };
    return result;
}

fn qqIndex(index: mlx_array, batch: []const c_int, shape: []const c_int, s: mlx_stream) ?*ArrayBox {
    if (optionalBox(index)) |idx| {
        if (!integerIndex(idx)) return null;
        return matrixView(index, shape, .uint32, s);
    }
    var len: usize = 1;
    for (batch) |d| len *= @intCast(d);
    var ids: mlx_array = .{};
    defer _ = mlx_array_free(ids);
    var view: mlx_array = .{};
    defer _ = mlx_array_free(view);
    if (mlx_arange(&ids, 0, @floatFromInt(len), 1, .uint32, s) != 0 or
        mlx_reshape(&view, ids, batch.ptr, batch.len, s) != 0) return null;
    return matrixView(view, shape, .uint32, s);
}

fn qqProduct(out: *mlx_array, a: mlx_array, b: mlx_array, scales: mlx_array, li: mlx_array, ri: mlx_array, group: mlx_optional_int, bits: mlx_optional_int, mode: ?[*:0]const u8, gx: mlx_array, gw: mlx_array, gather: bool, s: mlx_stream) c_int {
    const x = optionalBox(a) orelse return -1;
    const w = optionalBox(b) orelse return -1;
    const sc = optionalBox(scales);
    const name = if (mode) |str| std.mem.span(str) else "nvfp4";
    const nv = std.mem.eql(u8, name, "nvfp4");
    const eight = std.mem.eql(u8, name, "mxfp8");
    if (!nv and !eight and !std.mem.eql(u8, name, "mxfp4")) return -1;
    const size: u32 = if (nv) 16 else 32;
    const nb: u32 = if (eight) 8 else 4;
    if ((group.has_value and group.value != size) or (bits.has_value and bits.value != nb)) return -1;
    if ((optionalBox(gx) == null) != (optionalBox(gw) == null)) return -1;
    for ([_]mlx_array{ gx, gw }) |item| {
        if (optionalBox(item)) |g| {
            if (!nv or g.tensor.dtype != .float32 or g.tensor.elemCount() != 1) return -1;
        }
    }
    const l = getShape(a);
    const r = getShape(b);
    if (!isFloatDType(x.tensor.dtype) or l.len == 0 or r.len < 2 or
        (gather and l.len < 2) or (!gather and r.len != 2)) return -1;
    const k: u32 = @intCast(l[l.len - 1]);
    const n: u32 = @intCast(r[r.len - 2]);
    if (k == 0 or n == 0 or k % size != 0 or x.tensor.elemCount() == 0 or w.tensor.elemCount() == 0) return -1;
    if (sc) |scale| {
        const dims = getShape(scales);
        if (w.tensor.dtype != .uint32 or scale.tensor.dtype != .uint8 or dims.len != r.len or
            !std.mem.eql(i32, dims[0 .. dims.len - 1], r[0 .. r.len - 1]) or dims[dims.len - 1] != k / size or r[r.len - 1] != k / (32 / nb)) return -1;
    } else if (!isFloatDType(w.tensor.dtype) or r[r.len - 1] != k) return -1;
    const m = std.math.cast(u32, if (gather) @as(usize, @intCast(l[l.len - 2])) else x.tensor.elemCount() / k) orelse return -1;
    const lb = l[0..l.len -| 2];
    const rb = r[0 .. r.len - 2];
    var shape: MatrixShape = undefined;
    var len: usize = l.len;
    var lhs: ?*ArrayBox = null;
    defer if (lhs) |item| item.release();
    var rhs: ?*ArrayBox = null;
    defer if (rhs) |item| item.release();
    if (gather) {
        const rank = matrixBatch(&shape, if (optionalBox(li) != null) getShape(li) else lb, if (optionalBox(ri) != null) getShape(ri) else rb) orelse return -1;
        lhs = qqIndex(li, lb, shape[0..rank], s) orelse return -1;
        rhs = qqIndex(ri, rb, shape[0..rank], s) orelse return -1;
        shape[rank] = @intCast(m);
        len = rank + 2;
    } else @memcpy(shape[0..len], l);
    shape[len - 1] = @intCast(n);
    const dt = x.tensor.dtype;
    const left = qqGroups(x, null, optionalBox(gx), size, nb, dt) orelse return -1;
    defer left.release();
    const right = qqGroups(w, sc, optionalBox(gw), size, nb, dt) orelse return -1;
    defer right.release();
    const y = allocOutputBox(shape[0..len], .float32) catch return -1;
    defer y.release();
    var p: InferenceParams = @splat(0);
    p[0] = m;
    p[1] = n;
    p[2] = k;
    p[3] = @intFromBool(gather);
    p[4] = @intCast(left.tensor.elemCount() / m / k);
    p[5] = @intCast(right.tensor.elemCount() / n / k);
    dispatchInference("qs_qq_dot", &.{ left, right, lhs orelse left, rhs orelse right }, &.{y}, p, y.tensor.elemCount()) catch return -1;
    return finishFloat(out, y, dt);
}

pub fn mlx_qqmm(out: *mlx_array, a: mlx_array, b: mlx_array, scales: mlx_array, group: mlx_optional_int, bits: mlx_optional_int, mode: ?[*:0]const u8, gx: mlx_array, gw: mlx_array, s: mlx_stream) callconv(.c) c_int {
    return qqProduct(out, a, b, scales, .{}, .{}, group, bits, mode, gx, gw, false, s);
}

pub fn mlx_gather_qqmm(out: *mlx_array, a: mlx_array, b: mlx_array, scales: mlx_array, li: mlx_array, ri: mlx_array, group: mlx_optional_int, bits: mlx_optional_int, mode: ?[*:0]const u8, gx: mlx_array, gw: mlx_array, _: bool, s: mlx_stream) callconv(.c) c_int {
    return qqProduct(out, a, b, scales, li, ri, group, bits, mode, gx, gw, true, s);
}
