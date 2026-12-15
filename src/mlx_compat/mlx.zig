//! `quicksilver.mlx` — Drop-in `mlx-c` ABI-compatible GPU compute runtime over Quicksilver.
//!
//! Runs on top of Quicksilver's pluggable HAL (`Metal`, `CUDA`, `HIP`, `Direct RDNA HSA-AQL`)
//! with ZERO dependency on Apple's `libmlx` or `libmlxc`.
//!
//! Features:
//! - Byte-for-byte `mlx-c` ABI types (`mlx_array`, `mlx_dtype`, `mlx_stream`, `mlx_vector_array`,
//!   `mlx_vector_string`, `mlx_fast_metal_kernel`, `mlx_fast_metal_kernel_config`).
//! - Seamless swap: existing `mlx-c` Zig/C model code runs unmodified, while modern serving
//!   extensions (`Arena`, `ReplayGraph`, `Event`, `WrapCache`, fused LLM ops, multi-backend selection)
//!   live in `quicksilver.ext`.
//! - Supports both eager execution (auto-flushing single-op CBs on `mlx_eval` / `mlx_synchronize` /
//!   data readback) and batched `ext` sessions (1 continuous `CommandBuffer` + static `Arena` +
//!   `ReplayGraph` auto-capture).

const std = @import("std");
const ext = @import("../ext/root.zig");
const root = @import("../root.zig");

const Allocator = std.mem.Allocator;

// ── Exact `mlx-c` ABI Types (matching `include/mlx/c/array.h`) ───────────────

pub const mlx_array = extern struct {
    ctx: ?*anyopaque = null,
};

pub const mlx_stream = extern struct {
    ctx: ?*anyopaque = null,
};

pub const mlx_vector_array = extern struct {
    ctx: ?*anyopaque = null,
};

pub const mlx_vector_string = extern struct {
    ctx: ?*anyopaque = null,
};

pub const mlx_fast_metal_kernel = extern struct {
    ctx: ?*anyopaque = null,
};

pub const mlx_fast_metal_kernel_config = extern struct {
    ctx: ?*anyopaque = null,
};

pub const mlx_optional_int = extern struct {
    value: c_int = 0,
    has_value: bool = false,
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

// ── Global Lazy Runtime & Thread-Local Active Batch Session ──────────────────

var g_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_ctx: ?root.Context = null;
var g_default_stream_token: u8 = 0;

/// Optional active session on the current thread (set by `beginSession` / `endSession`).
/// When active, all `mlx_*` compute calls encode into `enc` and allocate outputs from `arena`
/// with zero per-op command-buffer flushes!
pub const ActiveSession = struct {
    ctx: *root.Context,
    arena: *ext.Arena,
    enc: *ext.Encoder,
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

pub fn getContext() ext.Error!*root.Context {
    if (tls_session) |s| return s.ctx;
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (g_ctx == null) {
        g_ctx = try root.Context.init(std.heap.c_allocator);
    }
    return &g_ctx.?;
}

pub fn initBackend(kind: ext.BackendKind) ext.Error!void {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    const next = try root.Context.initBackend(std.heap.c_allocator, kind);
    if (g_ctx) |*old| old.deinit();
    g_ctx = next;
}

pub fn shutdown() void {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (g_ctx) |*c_val| {
        c_val.deinit();
        g_ctx = null;
    }
}

// ── Reference-Counted Array Storage (`ArrayBox`) ─────────────────────────────

const Storage = union(enum) {
    empty: void,
    owned_buf: ext.Buffer,
    arena_ref: void, // non-owning slice inside an `ext.Arena`
    view_of: *ArrayBox, // metadata view retaining parent without touching Metal device
    managed_payload: struct {
        payload: ?*anyopaque,
        dtor: ?*const fn (?*anyopaque) callconv(.c) void,
        wrapped_raw: ?*anyopaque,
        vt: *const ext.backend.VTable,
    },
};

pub const ArrayBox = struct {
    refcount: std.atomic.Value(u32) = .init(1),
    tensor: ext.Tensor = .{},
    strides_u: [ext.types.MAX_DIMS]usize = @splat(0),
    storage: Storage = .empty,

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
            switch (self.storage) {
                .empty, .arena_ref => {},
                .view_of => |parent| parent.release(),
                .owned_buf => |*b| b.deinit(),
                .managed_payload => |m| {
                    if (m.wrapped_raw) |raw| m.vt.bufferRelease(raw);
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

fn allocOutputBox(dims: []const i32, dt: ext.DType) ext.Error!*ArrayBox {
    const box = std.heap.c_allocator.create(ArrayBox) catch return ext.Error.OutOfMemory;
    errdefer std.heap.c_allocator.destroy(box);

    if (tls_session) |sess| {
        const t = try sess.arena.allocTensor(dims, dt);
        box.* = .{ .tensor = t, .storage = .arena_ref };
        box.syncStridesU();
        return box;
    }

    const ctx = try getContext();
    const tmp_t = try ext.Tensor.initContiguous(null, 0, null, dims, dt);
    var buf = try ctx.allocBuffer(@max(tmp_t.nbytes(), 16));
    errdefer buf.deinit();
    const t = try buf.asTensor(dims, dt);
    box.* = .{ .tensor = t, .storage = .{ .owned_buf = buf } };
    box.syncStridesU();
    return box;
}

/// Assigns `out_box` into `res.*`, properly releasing any previously held array in `res.*`.
fn assignResult(res: *mlx_array, out_box: *ArrayBox) void {
    if (boxFromArr(res.*)) |old| old.release();
    res.* = arrFromBox(out_box);
}

/// Executes a single op immediately in its own CB if no `ActiveSession` is open, or encodes
/// directly onto the active session's `Encoder` with zero CB flush!
fn withEncoder(comptime body: anytype, args: anytype) ext.Error!void {
    if (tls_session) |sess| {
        return @call(.auto, body, .{ sess.ctx, sess.enc } ++ args);
    }
    const ctx = try getContext();
    var cb = try ctx.beginCommandBuffer(true);
    errdefer cb.release();
    var enc = try cb.beginCompute();
    var enc_ended = false;
    errdefer if (!enc_ended) enc.end();
    try @call(.auto, body, .{ ctx, &enc } ++ args);
    enc.end();
    enc_ended = true;
    _ = try cb.commitAndWait();
}

// ── Stream API ───────────────────────────────────────────────────────────────

pub fn mlx_default_gpu_stream_new() callconv(.c) mlx_stream {
    return .{ .ctx = @ptrCast(&g_default_stream_token) };
}

pub fn mlx_stream_free(_: mlx_stream) callconv(.c) c_int {
    return 0;
}

pub fn mlx_synchronize(_: mlx_stream) callconv(.c) c_int {
    return 0;
}

pub fn mlx_eval(_: mlx_vector_array) callconv(.c) c_int {
    return 0;
}

pub fn mlx_array_eval(_: mlx_array) callconv(.c) c_int {
    return 0;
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

    const box = allocOutputBox(dims[0..nd], dt) catch return .{ .ctx = null };
    const nb = box.tensor.nbytes();
    if (nb > 0) {
        const dp = data orelse {
            box.release();
            return .{ .ctx = null };
        };
        const src_bytes: [*]const u8 = @ptrCast(dp);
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

    const ctx = getContext() catch return .{ .ctx = null };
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
        .storage = .{ .managed_payload = .{ .payload = payload, .dtor = dtor, .wrapped_raw = raw, .vt = ctx.dev.vt } },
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
    return @ptrCast(&box.tensor.shape[0]);
}

pub fn mlx_array_strides(arr: mlx_array) callconv(.c) [*]const usize {
    const box = boxFromArr(arr) orelse return @ptrCast(&[_]usize{0});
    return &box.strides_u[0];
}

pub fn mlx_array_data_raw(arr: mlx_array) callconv(.c) ?[*]u8 {
    const box = boxFromArr(arr) orelse return null;
    return box.tensor.host_ptr;
}

pub fn mlx_array_data_float32(arr: mlx_array) callconv(.c) ?[*]const f32 {
    const p = mlx_array_data_raw(arr) orelse return null;
    return @ptrCast(@alignCast(p));
}

pub fn mlx_array_data_int32(arr: mlx_array) callconv(.c) ?[*]const i32 {
    const p = mlx_array_data_raw(arr) orelse return null;
    return @ptrCast(@alignCast(p));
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

/// Extract underlying `ext.Tensor` from a Quicksilver `mlx_array` (0-copy bridge to `quicksilver.ext`!).
pub fn asTensor(arr: mlx_array) ext.Error!ext.Tensor {
    const box = boxFromArr(arr) orelse return ext.Error.InvalidShape;
    if (box.storage == .empty) return ext.Error.InvalidShape;
    return box.tensor;
}

/// Wrap an `ext.Tensor` (e.g. from `ext.Arena` or `ext.Buffer`) as a non-owning `mlx_array`.
pub fn fromArenaTensor(t: ext.Tensor) ext.Error!mlx_array {
    const box = std.heap.c_allocator.create(ArrayBox) catch return ext.Error.OutOfMemory;
    box.* = .{ .tensor = t, .storage = .arena_ref };
    box.syncStridesU();
    return arrFromBox(box);
}

// ── Vector Containers (`mlx_vector_array`, `mlx_vector_string`) ──────────────

const VecArrayBox = struct {
    items: std.ArrayListUnmanaged(mlx_array) = .empty,
};

const VecStringBox = struct {
    items: std.ArrayListUnmanaged([]u8) = .empty,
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
            const dup = std.heap.c_allocator.dupe(u8, std.mem.span(s_ptr)) catch {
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

// ── Core Compute & View Ops (Drop-In `mlx-c` ABI) ────────────────────────────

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
    }

    const reshaped = src.tensor.reshape(dims[0..shape_num]) catch return -1;
    const box = std.heap.c_allocator.create(ArrayBox) catch return -1;
    src.retain();
    box.* = .{
        .tensor = reshaped,
        .storage = .{ .view_of = src },
    };
    box.syncStridesU();
    assignResult(res, box);
    return 0;
}

pub fn mlx_take_axis(res: *mlx_array, table: mlx_array, ids: mlx_array, axis: c_int, _: mlx_stream) callconv(.c) c_int {
    if (axis != 0) return -1;
    const t_box = boxFromArr(table) orelse return -1;
    const id_box = boxFromArr(ids) orelse return -1;
    if (t_box.storage == .empty or id_box.storage == .empty) return -1;
    if (t_box.tensor.ndim != 2) return -1;
    if (@as(usize, id_box.tensor.ndim) + 1 > ext.types.MAX_DIMS) return -1;
    var out_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    for (0..id_box.tensor.ndim) |i| out_dims[i] = id_box.tensor.shape[i];
    out_dims[id_box.tensor.ndim] = t_box.tensor.shape[1];
    const out_nd: usize = @as(usize, id_box.tensor.ndim) + 1;
    const out_box = allocOutputBox(out_dims[0..out_nd], t_box.tensor.dtype) catch return -1;

    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, tbl: ext.Tensor, id_t: ext.Tensor, out_t: ext.Tensor) ext.Error!void {
            return ext.ops.embedTake(ctx.dev, &ctx.pipelines, enc, tbl, id_t, out_t);
        }
    };
    withEncoder(Runner.run, .{ t_box.tensor, id_box.tensor, out_box.tensor }) catch {
        out_box.release();
        return -1;
    };
    assignResult(res, out_box);
    return 0;
}

pub fn mlx_fast_rms_norm(res: *mlx_array, x: mlx_array, weight: mlx_array, eps: f32, _: mlx_stream) callconv(.c) c_int {
    const xb = boxFromArr(x) orelse return -1;
    if (xb.storage == .empty) return -1;
    const wb = boxFromArr(weight);
    const w_tensor: ?ext.Tensor = if (wb != null and wb.?.storage != .empty) wb.?.tensor else null;
    const out_box = allocOutputBox(xb.tensor.shapeSlice(), xb.tensor.dtype) catch return -1;
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, xt: ext.Tensor, wt: ?ext.Tensor, ot: ext.Tensor, e: f32) ext.Error!void {
            return ext.ops.rmsNorm(ctx.dev, &ctx.pipelines, enc, xt, wt, ot, e);
        }
    };
    withEncoder(Runner.run, .{ xb.tensor, w_tensor, out_box.tensor, eps }) catch {
        out_box.release();
        return -1;
    };
    assignResult(res, out_box);
    return 0;
}

pub fn mlx_matmul(res: *mlx_array, a: mlx_array, b: mlx_array, _: mlx_stream) callconv(.c) c_int {
    const ab = boxFromArr(a) orelse return -1;
    const bb = boxFromArr(b) orelse return -1;
    if (ab.tensor.ndim < 2 or bb.tensor.ndim != 2) return -1;
    var out_dims: [ext.types.MAX_DIMS]i32 = ab.tensor.shape;
    out_dims[ab.tensor.ndim - 1] = bb.tensor.shape[1];
    const out_box = allocOutputBox(out_dims[0..ab.tensor.ndim], ab.tensor.dtype) catch return -1;

    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, at: ext.Tensor, bt: ext.Tensor, ot: ext.Tensor) ext.Error!void {
            return ext.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, enc, at, bt, ot);
        }
    };
    withEncoder(Runner.run, .{ ab.tensor, bb.tensor, out_box.tensor }) catch {
        out_box.release();
        return -1;
    };
    assignResult(res, out_box);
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
    _: mlx_stream,
) callconv(.c) c_int {
    if (mode) |m_str| {
        if (!std.mem.eql(u8, std.mem.span(m_str), "affine")) return -1;
    }
    const gs: c_int = if (group_size.has_value) group_size.value else 64;
    const b: c_int = if (bits.has_value) bits.value else 4;
    if (!transpose or gs != 64 or b != 4) return -1;
    const xb = boxFromArr(x) orelse return -1;
    const wb = boxFromArr(w) orelse return -1;
    const sb = boxFromArr(scales) orelse return -1;
    const bb = boxFromArr(biases) orelse return -1;
    if (xb.storage == .empty or wb.storage == .empty or sb.storage == .empty or bb.storage == .empty) return -1;
    if (xb.tensor.ndim < 2 or wb.tensor.ndim != 2) return -1;
    var out_dims: [ext.types.MAX_DIMS]i32 = xb.tensor.shape;
    out_dims[xb.tensor.ndim - 1] = wb.tensor.shape[0];
    const out_box = allocOutputBox(out_dims[0..xb.tensor.ndim], xb.tensor.dtype) catch return -1;

    const Runner = struct {
        fn run(
            ctx: *root.Context,
            enc: *ext.Encoder,
            xt: ext.Tensor,
            wt: ext.Tensor,
            st: ext.Tensor,
            bt: ext.Tensor,
            ot: ext.Tensor,
        ) ext.Error!void {
            return ext.ops.q4G64Gemm(ctx.dev, &ctx.pipelines, enc, xt, wt, st, bt, ot);
        }
    };
    withEncoder(Runner.run, .{ xb.tensor, wb.tensor, sb.tensor, bb.tensor, out_box.tensor }) catch {
        out_box.release();
        return -1;
    };
    assignResult(res, out_box);
    return 0;
}

pub fn mlx_add(res: *mlx_array, a: mlx_array, b: mlx_array, _: mlx_stream) callconv(.c) c_int {
    return runElemwise(res, a, b, .add);
}

pub fn mlx_multiply(res: *mlx_array, a: mlx_array, b: mlx_array, _: mlx_stream) callconv(.c) c_int {
    return runElemwise(res, a, b, .mul);
}

fn runElemwise(res: *mlx_array, a: mlx_array, b: mlx_array, op: anytype) c_int {
    const ab = boxFromArr(a) orelse return -1;
    const bb = boxFromArr(b) orelse return -1;
    if (ab.storage == .empty or bb.storage == .empty) return -1;
    const out_box = allocOutputBox(ab.tensor.shapeSlice(), ab.tensor.dtype) catch return -1;
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, at: ext.Tensor, bt: ext.Tensor, ot: ext.Tensor, o: @TypeOf(op)) ext.Error!void {
            return ext.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, enc, at, bt, ot, o);
        }
    };
    withEncoder(Runner.run, .{ ab.tensor, bb.tensor, out_box.tensor, op }) catch {
        out_box.release();
        return -1;
    };
    assignResult(res, out_box);
    return 0;
}

pub fn mlx_zeros(res: *mlx_array, shape: ?[*]const c_int, shape_num: usize, dtype: mlx_dtype, _: mlx_stream) callconv(.c) c_int {
    if (shape_num > ext.types.MAX_DIMS) return -1;
    const dt = toQsDType(dtype) catch return -1;
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    if (shape_num > 0) {
        const sp = shape orelse return -1;
        for (0..shape_num) |i| dims[i] = @intCast(sp[i]);
    }
    const out_box = allocOutputBox(dims[0..shape_num], dt) catch return -1;

    if (dt == .bfloat16 or dt == .float32 or dt == .int32 or dt == .uint32) {
        const Runner = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, ot: ext.Tensor) ext.Error!void {
                return ext.ops.fillAny(ctx.dev, &ctx.pipelines, enc, ot, 0.0);
            }
        };
        withEncoder(Runner.run, .{out_box.tensor}) catch {
            out_box.release();
            return -1;
        };
    } else if (out_box.tensor.host_ptr) |hp| {
        @memset(hp[0..out_box.tensor.nbytes()], 0);
    } else {
        out_box.release();
        return -1;
    }
    assignResult(res, out_box);
    return 0;
}

pub fn mlx_astype(res: *mlx_array, a: mlx_array, dtype: mlx_dtype, _: mlx_stream) callconv(.c) c_int {
    const ab = boxFromArr(a) orelse return -1;
    if (ab.storage == .empty) return -1;
    const dt = toQsDType(dtype) catch return -1;
    if (ab.tensor.dtype == dt) return mlx_array_set(res, a);
    const out_box = allocOutputBox(ab.tensor.shapeSlice(), dt) catch return -1;
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, src: ext.Tensor, dst: ext.Tensor) ext.Error!void {
            return ext.ops.cast(ctx.dev, &ctx.pipelines, enc, src, dst);
        }
    };
    withEncoder(Runner.run, .{ ab.tensor, out_box.tensor }) catch {
        out_box.release();
        return -1;
    };
    assignResult(res, out_box);
    return 0;
}

pub fn mlx_sigmoid(res: *mlx_array, a: mlx_array, _: mlx_stream) callconv(.c) c_int {
    const ab = boxFromArr(a) orelse return -1;
    if (ab.storage == .empty) return -1;
    const out_box = allocOutputBox(ab.tensor.shapeSlice(), ab.tensor.dtype) catch return -1;
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, src: ext.Tensor, dst: ext.Tensor) ext.Error!void {
            return ext.ops.sigmoid(ctx.dev, &ctx.pipelines, enc, src, dst);
        }
    };
    withEncoder(Runner.run, .{ ab.tensor, out_box.tensor }) catch {
        out_box.release();
        return -1;
    };
    assignResult(res, out_box);
    return 0;
}

// ── Custom Metal Kernel Drop-In ABI (`mlx_fast_metal_kernel*`) ───────────────

const KernelBox = struct {
    name: []u8,
    input_names: [][]u8,
    output_names: [][]u8,
    source: []u8,
    header: []u8,
    ensure_row_contiguous: bool,
    atomic_outputs: bool,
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
    return .{ .ctx = @ptrCast(kb) };
}

pub fn mlx_fast_metal_kernel_free(k: mlx_fast_metal_kernel) callconv(.c) c_int {
    const kb: *KernelBox = @ptrCast(@alignCast(k.ctx orelse return 0));
    const a = std.heap.c_allocator;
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
    _: mlx_stream,
) callconv(.c) c_int {
    const kb: *KernelBox = @ptrCast(@alignCast(k.ctx orelse return -1));
    const cfg: *ConfigBox = @ptrCast(@alignCast(c.ctx orelse return -1));
    const iv: *VecArrayBox = @ptrCast(@alignCast(inputs.ctx orelse return -1));

    var in_tensors: [31]ext.Tensor = undefined;
    var out_tensors: [16]ext.Tensor = undefined;
    var out_boxes: [16]*ArrayBox = undefined;
    if (iv.items.items.len != kb.input_names.len or cfg.outputs.items.len != kb.output_names.len or
        iv.items.items.len > in_tensors.len or cfg.outputs.items.len > out_tensors.len) return -1;

    for (iv.items.items, 0..) |a, i| {
        const b = boxFromArr(a) orelse return -1;
        if (b.storage == .empty) return -1;
        if (kb.ensure_row_contiguous and !b.tensor.isRowContiguous()) return -1;
        in_tensors[i] = b.tensor;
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
    for (kb.input_names, 0..) |s, i| in_name_slices[i] = s;
    for (kb.output_names, 0..) |s, i| out_name_slices[i] = s;

    const desc: ext.custom_kernel.KernelDesc = .{
        .name = kb.name,
        .input_names = in_name_slices[0..kb.input_names.len],
        .output_names = out_name_slices[0..kb.output_names.len],
        .source = kb.source,
        .header = kb.header,
        .atomic_outputs = kb.atomic_outputs,
    };

    const Runner = struct {
        fn run(
            ctx: *root.Context,
            enc: *ext.Encoder,
            d: ext.custom_kernel.KernelDesc,
            ins: []const ext.Tensor,
            outs: []const ext.Tensor,
            tmpls: []const ext.custom_kernel.TemplateBinding,
            grid: [3]u32,
            tg: [3]u32,
            init_v: ?f32,
        ) ext.Error!void {
            return ext.custom_kernel.dispatchWithInit(
                std.heap.c_allocator,
                ctx.dev,
                &ctx.pipelines,
                enc,
                d,
                ins,
                outs,
                tmpls,
                grid,
                tg,
                init_v,
            );
        }
    };

    withEncoder(Runner.run, .{
        desc,
        in_tensors[0..iv.items.items.len],
        out_tensors[0..cfg.outputs.items.len],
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
    for (out_boxes[0..n_alloc]) |ob| ob.release(); // vec holds the references now
    if (out_vec.ctx == null) return -1;
    if (res.ctx != null) _ = mlx_vector_array_free(res.*);
    res.* = out_vec;
    return 0;
}
