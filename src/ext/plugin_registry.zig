//! `quicksilver.ext.PluginRegistry` — Dynamic Plugin & Custom Op Registry.
//!
//! Enables third-party kernel libraries (e.g. TurboNAX, custom quantization packs, custom
//! attention/SSM kernels, or C/Swift/Python extensions) to register custom ops either:
//!   1. **In-process** via `PluginRegistry.registerOp` / `qs_ext_register_op`, or
//!   2. **Dynamically at runtime** via `dlopen` (`PluginRegistry.loadPlugin` / `qs_ext_load_plugin`
//!      or directory scan via `QUICKSILVER_PLUGIN_PATH`).
//!
//! Safety & concurrency invariants:
//! - Versioned C ABI (`QS_PLUGIN_ABI_VERSION = 1`): plugins export `qs_plugin_init(host, out_info)`
//!   and optional `qs_plugin_shutdown()`. They receive a `QsHostApi` function table so they never
//!   need circular linkage against `libquicksilver`.
//! - Re-entrant & deadlock-free locking: `self.mu` is NEVER held across user/plugin callbacks
//!   (`invoke`, `deinit`, `qs_plugin_init`, `qs_plugin_shutdown`). State is snapshotted or detached
//!   under lock, unlocked, and then callbacks execute safely.
//! - In-flight invocation drain: `active_invocations` tracks active `invokeOp` calls; `unregisterOp`
//!   and `unloadAll` drain concurrent invocations before running `deinit` / `dlclose` (skipping
//!   wait on the invoking thread itself via `tls_invoke_depth` to preserve recursive safety).
//! - Rollback on failed `loadPlugin`: ops registered during `qs_plugin_init` are tagged with their
//!   owning `dlopen` handle and automatically removed & deinited BEFORE `dlclose` on any error.
//! - Zero-overhead `ReplayGraph` integration: `QsOpContext` carries the active `Encoder` and
//!   `ReplayGraph` pointers so plugin dispatches capture and replay at `< 0.1 ms` just like built-ins.

const std = @import("std");
const builtin = @import("builtin");
const types = @import("../types.zig");
const backend = @import("../backend/backend.zig");
const device = @import("../device.zig");
const encoder = @import("../encoder.zig");
const arena_mod = @import("../arena.zig");
const replay_mod = @import("../replay.zig");

const Allocator = std.mem.Allocator;
const Error = types.Error;

pub const QS_PLUGIN_ABI_VERSION: u32 = 1;

/// Bitmask constants matching `QsBackendKind` (`1 << @intFromEnum(BackendKind)`).
pub const QS_BACKEND_MASK_METAL: u32 = 1 << @intFromEnum(backend.BackendKind.metal);
pub const QS_BACKEND_MASK_CUDA: u32 = 1 << @intFromEnum(backend.BackendKind.cuda);
pub const QS_BACKEND_MASK_HIP: u32 = 1 << @intFromEnum(backend.BackendKind.hip);
pub const QS_BACKEND_MASK_RDNA_HSA: u32 = 1 << @intFromEnum(backend.BackendKind.rdna_hsa);
pub const QS_BACKEND_MASK_ALL: u32 = QS_BACKEND_MASK_METAL | QS_BACKEND_MASK_CUDA | QS_BACKEND_MASK_HIP | QS_BACKEND_MASK_RDNA_HSA;

/// Op capability flags (`QsOpDesc.flags`).
pub const QS_OP_FLAG_DETERMINISTIC: u32 = 1 << 0;
pub const QS_OP_FLAG_INPLACE: u32 = 1 << 1;
pub const QS_OP_FLAG_REPLAYABLE: u32 = 1 << 2;
pub const QS_OP_FLAG_ALLOW_OVERRIDE: u32 = 1 << 3;

/// C-ABI tensor descriptor passed across plugin boundaries (zero heap allocation).
pub const QsTensorView = extern struct {
    mtl_buf: ?*anyopaque = null,
    byte_offset: usize = 0,
    host_ptr: ?[*]u8 = null,
    inline_ptr: ?*const anyopaque = null,
    shape: [types.MAX_DIMS]i32 = @splat(0),
    strides: [types.MAX_DIMS]i64 = @splat(0),
    ndim: u8 = 0,
    dtype: u8 = @intFromEnum(types.DType.bfloat16),
    _pad: [6]u8 = @splat(0),

    pub fn fromTensor(t: types.Tensor) QsTensorView {
        return .{
            .mtl_buf = t.mtl_buf,
            .byte_offset = t.byte_offset,
            .host_ptr = t.host_ptr,
            .inline_ptr = t.inline_ptr,
            .shape = t.shape,
            .strides = t.strides,
            .ndim = t.ndim,
            .dtype = @intFromEnum(t.dtype),
        };
    }

    pub fn toTensor(self: QsTensorView) Error!types.Tensor {
        const dt = std.enums.fromInt(types.DType, self.dtype) orelse return Error.InvalidDType;
        if (self.ndim > types.MAX_DIMS) return Error.InvalidShape;
        var total_elems: usize = 1;
        for (0..self.ndim) |i| {
            if (self.shape[i] < 0) return Error.InvalidShape;
            total_elems = std.math.mul(usize, total_elems, @intCast(self.shape[i])) catch return Error.InvalidShape;
        }
        _ = std.math.mul(usize, total_elems, dt.byteSize()) catch return Error.InvalidShape;
        return .{
            .mtl_buf = self.mtl_buf,
            .byte_offset = self.byte_offset,
            .host_ptr = self.host_ptr,
            .inline_ptr = self.inline_ptr,
            .shape = self.shape,
            .strides = self.strides,
            .ndim = self.ndim,
            .dtype = dt,
        };
    }
};

pub const QsPluginInfo = extern struct {
    abi_version: u32 = QS_PLUGIN_ABI_VERSION,
    supported_backends_mask: u32 = QS_BACKEND_MASK_ALL,
    name: ?[*:0]const u8 = null,
    version: ?[*:0]const u8 = null,
    vendor: ?[*:0]const u8 = null,
};

pub const QsOpInvokeFn = *const fn (ctx: *QsOpContext, userdata: ?*anyopaque) callconv(.c) c_int;
pub const QsOpDeinitFn = *const fn (userdata: ?*anyopaque) callconv(.c) void;

pub const QsOpDesc = extern struct {
    abi_version: u32 = QS_PLUGIN_ABI_VERSION,
    backends_mask: u32 = QS_BACKEND_MASK_ALL,
    min_inputs: u32 = 0,
    max_inputs: u32 = 31,
    num_outputs: u32 = 1,
    flags: u32 = QS_OP_FLAG_DETERMINISTIC | QS_OP_FLAG_REPLAYABLE,
    name: ?[*:0]const u8 = null,
    userdata: ?*anyopaque = null,
    invoke: ?QsOpInvokeFn = null,
    deinit: ?QsOpDeinitFn = null,
};

pub const QsHostApi = extern struct {
    abi_version: u32 = QS_PLUGIN_ABI_VERSION,
    registry: ?*anyopaque = null,
    register_op: *const fn (registry: ?*anyopaque, desc: ?*const QsOpDesc) callconv(.c) c_int,
    unregister_op: *const fn (registry: ?*anyopaque, name: ?[*:0]const u8) callconv(.c) c_int,
    has_op: *const fn (registry: ?*anyopaque, name: ?[*:0]const u8) callconv(.c) bool,
    invoke_op: *const fn (registry: ?*anyopaque, name: ?[*:0]const u8, ctx: ?*QsOpContext) callconv(.c) c_int,
};

pub const QsOpContext = extern struct {
    abi_version: u32 = QS_PLUGIN_ABI_VERSION,
    backend_kind: i32 = @intFromEnum(backend.BackendKind.metal),
    device_raw: ?*anyopaque = null,
    encoder_raw: ?*anyopaque = null,
    arena_raw: ?*anyopaque = null,
    replay_graph_raw: ?*anyopaque = null,
    inputs: ?[*]const QsTensorView = null,
    num_inputs: usize = 0,
    outputs: ?[*]QsTensorView = null,
    num_outputs: usize = 0,
    params_ptr: ?*const anyopaque = null,
    params_len: usize = 0,
    host: ?*const QsHostApi = null,
};

pub const QsPluginInitFn = *const fn (host: *const QsHostApi, out_info: *QsPluginInfo) callconv(.c) c_int;
pub const QsPluginShutdownFn = *const fn () callconv(.c) void;

const OpEntry = struct {
    name_z: [:0]u8,
    backends_mask: u32,
    min_inputs: u32,
    max_inputs: u32,
    num_outputs: u32,
    flags: u32,
    userdata: ?*anyopaque,
    invoke: QsOpInvokeFn,
    deinit: ?QsOpDeinitFn,
    owner_handle: ?*anyopaque = null,
};

const LoadedPlugin = struct {
    handle: *anyopaque,
    path: []u8,
    name: []u8,
    version: []u8,
    vendor: []u8,
    backends_mask: u32,
    shutdown: ?QsPluginShutdownFn,
};

extern "c" fn dlopen(path: [*:0]const u8, mode: c_int) ?*anyopaque;
extern "c" fn dlsym(handle: ?*anyopaque, symbol: [*:0]const u8) ?*anyopaque;
extern "c" fn dlclose(handle: *anyopaque) c_int;
extern "c" fn sched_yield() c_int;

const RTLD_NOW: c_int = if (builtin.os.tag == .macos) 0x2 else 0x2;
const RTLD_LOCAL: c_int = if (builtin.os.tag == .macos) 0x4 else 0x0;

const MAX_TLS_INVOKE_STACK: usize = 32;
threadlocal var tls_invoke_regs: [MAX_TLS_INVOKE_STACK]*PluginRegistry = undefined;
threadlocal var tls_invoke_len: usize = 0;
threadlocal var tls_loading_handle: ?*anyopaque = null;

fn pushTlsInvoke(reg: *PluginRegistry) void {
    if (tls_invoke_len < MAX_TLS_INVOKE_STACK) {
        tls_invoke_regs[tls_invoke_len] = reg;
    }
    tls_invoke_len += 1;
}

fn popTlsInvoke() void {
    if (tls_invoke_len > 0) tls_invoke_len -= 1;
}

fn tlsDepthFor(reg: *PluginRegistry) usize {
    var count: usize = 0;
    const lim = @min(tls_invoke_len, MAX_TLS_INVOKE_STACK);
    for (0..lim) |i| {
        if (tls_invoke_regs[i] == reg) count += 1;
    }
    return count;
}

/// Thread-safe runtime registry for custom ops and dynamically loaded `.dylib`/`.so` plugins.
pub const PluginRegistry = struct {
    allocator: Allocator,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    ops: std.StringHashMapUnmanaged(OpEntry) = .empty,
    plugins: std.ArrayListUnmanaged(LoadedPlugin) = .empty,
    active_invocations: std.atomic.Value(usize) = .init(0),
    require_deterministic: bool = false,

    pub fn init(allocator: Allocator) PluginRegistry {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *PluginRegistry) void {
        self.unloadAll();
        _ = std.c.pthread_mutex_destroy(&self.mu);
    }

    fn waitForActiveInvocations(self: *PluginRegistry) void {
        // Wait until all OTHER threads finish `invokeOp` on THIS registry before running `deinit` / `dlclose`.
        // Counts only our own thread's recursive depth on `self` (immune to cross-registry false positives).
        const self_depth = tlsDepthFor(self);
        while (self.active_invocations.load(.acquire) > self_depth) {
            _ = sched_yield();
        }
    }

    /// Unregister all ops (running `deinit` hooks) and shut down / `dlclose` all plugins in LIFO order.
    /// Detaches state under `self.mu`, unlocks, waits for in-flight invocations, then runs callbacks.
    pub fn unloadAll(self: *PluginRegistry) void {
        var detached_ops: std.StringHashMapUnmanaged(OpEntry) = .empty;
        var detached_plugins: std.ArrayListUnmanaged(LoadedPlugin) = .empty;
        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            detached_ops = self.ops;
            self.ops = .empty;
            detached_plugins = self.plugins;
            self.plugins = .empty;
        }

        self.waitForActiveInvocations();

        var it = detached_ops.iterator();
        while (it.next()) |ent| {
            if (ent.value_ptr.deinit) |dfn| dfn(ent.value_ptr.userdata);
            self.allocator.free(ent.value_ptr.name_z);
        }
        detached_ops.deinit(self.allocator);

        var i = detached_plugins.items.len;
        while (i > 0) {
            i -= 1;
            const p = detached_plugins.items[i];
            if (p.shutdown) |sfn| sfn();
            _ = dlclose(p.handle);
            self.allocator.free(p.path);
            self.allocator.free(p.name);
            self.allocator.free(p.version);
            self.allocator.free(p.vendor);
        }
        detached_plugins.deinit(self.allocator);
    }

    /// Remove and deinit all ops tagged with `owner_handle` (used for clean rollback on failed `loadPlugin`).
    /// Zero heap allocation, never holds `self.mu` across `deinit`, and drains in-flight invocations first.
    fn removeOpsOwnedBy(self: *PluginRegistry, owner_handle: *anyopaque) void {
        var drained = false;
        while (true) {
            var popped: ?OpEntry = null;
            {
                _ = std.c.pthread_mutex_lock(&self.mu);
                defer _ = std.c.pthread_mutex_unlock(&self.mu);
                var found_key: ?[]const u8 = null;
                var it = self.ops.iterator();
                while (it.next()) |ent| {
                    if (ent.value_ptr.owner_handle == owner_handle) {
                        found_key = ent.key_ptr.*;
                        break;
                    }
                }
                if (found_key) |k| {
                    if (self.ops.fetchRemove(k)) |kv| popped = kv.value;
                }
            }
            const ent = popped orelse break;
            if (!drained) {
                self.waitForActiveInvocations();
                drained = true;
            }
            if (ent.deinit) |dfn| dfn(ent.userdata);
            self.allocator.free(ent.name_z);
        }
    }

    pub fn hostApi(self: *PluginRegistry) QsHostApi {
        return .{
            .abi_version = QS_PLUGIN_ABI_VERSION,
            .registry = @ptrCast(self),
            .register_op = &hostRegisterOp,
            .unregister_op = &hostUnregisterOp,
            .has_op = &hostHasOp,
            .invoke_op = &hostInvokeOp,
        };
    }

    pub fn registerOp(self: *PluginRegistry, desc: QsOpDesc) Error!void {
        if (desc.abi_version != QS_PLUGIN_ABI_VERSION) return Error.UnsupportedOperation;
        const name_ptr = desc.name orelse return Error.InvalidShape;
        const invoke_fn = desc.invoke orelse return Error.InvalidShape;
        const name_slice = std.mem.span(name_ptr);
        if (name_slice.len == 0 or name_slice.len > 256) return Error.InvalidShape;
        if (desc.min_inputs > desc.max_inputs) return Error.InvalidShape;

        var old_deinit: ?QsOpDeinitFn = null;
        var old_userdata: ?*anyopaque = null;
        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);

            if (self.require_deterministic and (desc.flags & QS_OP_FLAG_DETERMINISTIC) == 0) {
                return Error.UnsupportedOperation;
            }

            const allow_override = (desc.flags & QS_OP_FLAG_ALLOW_OVERRIDE) != 0;
            if (self.ops.getPtr(name_slice)) |existing| {
                if (!allow_override) return Error.UnsupportedOperation;
                old_deinit = existing.deinit;
                old_userdata = existing.userdata;
                existing.backends_mask = desc.backends_mask;
                existing.min_inputs = desc.min_inputs;
                existing.max_inputs = desc.max_inputs;
                existing.num_outputs = desc.num_outputs;
                existing.flags = desc.flags;
                existing.userdata = desc.userdata;
                existing.invoke = invoke_fn;
                existing.deinit = desc.deinit;
                existing.owner_handle = tls_loading_handle;
            } else {
                const name_z = self.allocator.dupeSentinel(u8, name_slice, 0) catch return Error.OutOfMemory;
                errdefer self.allocator.free(name_z);
                const entry: OpEntry = .{
                    .name_z = name_z,
                    .backends_mask = desc.backends_mask,
                    .min_inputs = desc.min_inputs,
                    .max_inputs = desc.max_inputs,
                    .num_outputs = desc.num_outputs,
                    .flags = desc.flags,
                    .userdata = desc.userdata,
                    .invoke = invoke_fn,
                    .deinit = desc.deinit,
                    .owner_handle = tls_loading_handle,
                };
                self.ops.put(self.allocator, name_z, entry) catch return Error.OutOfMemory;
            }
        }
        if (old_deinit) |dfn| {
            self.waitForActiveInvocations();
            dfn(old_userdata);
        }
    }

    pub fn unregisterOp(self: *PluginRegistry, name: []const u8) bool {
        var removed: OpEntry = undefined;
        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            const kv = self.ops.fetchRemove(name) orelse return false;
            removed = kv.value;
        }
        self.waitForActiveInvocations();
        if (removed.deinit) |dfn| dfn(removed.userdata);
        self.allocator.free(removed.name_z);
        return true;
    }

    pub fn hasOp(self: *PluginRegistry, name: []const u8) bool {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.ops.contains(name);
    }

    pub fn opCount(self: *PluginRegistry) usize {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.ops.count();
    }

    pub fn pluginCount(self: *PluginRegistry) usize {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.plugins.items.len;
    }

    /// Copies up to `out_names.len` registered op name pointers (NUL-terminated) into `out_names`.
    /// Returned pointers remain valid until the op is unregistered or `unloadAll()` is called.
    pub fn listOpNames(self: *PluginRegistry, out_names: [][*:0]const u8) usize {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        var i: usize = 0;
        var it = self.ops.valueIterator();
        while (it.next()) |ent| {
            if (i < out_names.len) {
                out_names[i] = ent.name_z.ptr;
            }
            i += 1;
        }
        return i;
    }

    /// Invoke a registered op by name with full arity, backend-mask, and determinism validation.
    /// Increments `active_invocations` under lock, releases `self.mu`, and restores `ctx.host` on return.
    pub fn invokeOp(self: *PluginRegistry, name: []const u8, ctx: *QsOpContext) Error!void {
        if (ctx.abi_version != QS_PLUGIN_ABI_VERSION) return Error.UnsupportedOperation;
        var snap: OpEntry = undefined;
        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            snap = self.ops.get(name) orelse return Error.FunctionNotFound;
            if (self.require_deterministic and (snap.flags & QS_OP_FLAG_DETERMINISTIC) == 0) {
                return Error.UnsupportedOperation;
            }
            _ = self.active_invocations.fetchAdd(1, .acq_rel);
        }
        pushTlsInvoke(self);
        defer {
            popTlsInvoke();
            _ = self.active_invocations.fetchSub(1, .acq_rel);
        }

        if (ctx.num_inputs < snap.min_inputs or ctx.num_inputs > snap.max_inputs) {
            return Error.InvalidShape;
        }
        if (snap.num_outputs > 0 and ctx.num_outputs != snap.num_outputs) {
            return Error.InvalidShape;
        }
        if (ctx.backend_kind < 0 or ctx.backend_kind >= 32) {
            return Error.BackendUnavailable;
        }
        const bit: u32 = @as(u32, 1) << @intCast(ctx.backend_kind);
        if ((snap.backends_mask & bit) == 0) return Error.BackendUnavailable;

        const prev_host = ctx.host;
        const host = self.hostApi();
        if (ctx.host == null) ctx.host = &host;
        defer ctx.host = prev_host;

        const rc = snap.invoke(ctx, snap.userdata);
        if (rc != 0) return Error.PluginOpFailed;
    }

    /// Ergonomic Zig helper wrapping `Tensor` slices + live Quicksilver `Device`/`Encoder`/`Arena`.
    pub fn invokeTensors(
        self: *PluginRegistry,
        name: []const u8,
        dev: ?device.Device,
        enc: ?*encoder.Encoder,
        arena: ?*arena_mod.Arena,
        replay: ?*replay_mod.ReplayGraph,
        inputs: []const types.Tensor,
        outputs: []types.Tensor,
        params: ?[]const u8,
    ) Error!void {
        if (inputs.len > 31 or outputs.len > 16) return Error.InvalidShape;
        var in_views: [31]QsTensorView = undefined;
        for (inputs, 0..) |t, i| in_views[i] = QsTensorView.fromTensor(t);
        var out_views: [16]QsTensorView = undefined;
        for (outputs, 0..) |t, i| out_views[i] = QsTensorView.fromTensor(t);

        const host = self.hostApi();
        var ctx: QsOpContext = .{
            .abi_version = QS_PLUGIN_ABI_VERSION,
            .backend_kind = if (dev) |d| @intFromEnum(d.vt.kind) else @intFromEnum(backend.defaultVTable().kind),
            .device_raw = if (dev) |d| d.raw else null,
            .encoder_raw = if (enc) |e| @ptrCast(e) else null,
            .arena_raw = if (arena) |a| @ptrCast(a) else null,
            .replay_graph_raw = if (replay) |r| @ptrCast(r) else null,
            .inputs = if (inputs.len > 0) &in_views[0] else null,
            .num_inputs = inputs.len,
            .outputs = if (outputs.len > 0) &out_views[0] else null,
            .num_outputs = outputs.len,
            .params_ptr = if (params) |p| @ptrCast(p.ptr) else null,
            .params_len = if (params) |p| p.len else 0,
            .host = &host,
        };
        try self.invokeOp(name, &ctx);
        for (0..outputs.len) |i| {
            const prev_pid = outputs[i].patch_id;
            const prev_rel = outputs[i].patch_rel_offset;
            var nt = try out_views[i].toTensor();
            nt.patch_id = prev_pid;
            nt.patch_rel_offset = prev_rel;
            outputs[i] = nt;
        }
    }

    /// Dynamically loads a shared library plugin (`.dylib` / `.so`), verifies `QS_PLUGIN_ABI_VERSION`,
    /// and executes its exported `qs_plugin_init(host, out_info)` entry point.
    /// Any ops registered by a failing plugin are rolled back BEFORE `dlclose`.
    pub fn loadPlugin(self: *PluginRegistry, path: []const u8) Error!void {
        if (path.len == 0) return Error.InvalidShape;
        const path_z = self.allocator.dupeSentinel(u8, path, 0) catch return Error.OutOfMemory;
        defer self.allocator.free(path_z);

        const p_path = self.allocator.dupe(u8, path) catch return Error.OutOfMemory;
        errdefer self.allocator.free(p_path);

        const handle = dlopen(path_z.ptr, RTLD_NOW | RTLD_LOCAL) orelse return Error.PluginLoadFailed;
        errdefer _ = dlclose(handle);

        // Reject duplicate load of an already-loaded library BEFORE registering any rollback `errdefer`,
        // so reloading a plugin never wipes active ops owned by the first load or runs `shutdown()` twice.
        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            for (self.plugins.items) |existing_p| {
                if (existing_p.handle == handle) return Error.UnsupportedOperation;
            }
        }

        const init_sym = dlsym(handle, "qs_plugin_init") orelse return Error.FunctionNotFound;
        const init_fn: QsPluginInitFn = @ptrCast(@alignCast(init_sym));
        const shutdown_fn: ?QsPluginShutdownFn = if (dlsym(handle, "qs_plugin_shutdown")) |s|
            @ptrCast(@alignCast(s))
        else
            null;

        const host = self.hostApi();
        var info: QsPluginInfo = .{};
        var init_succeeded = false;
        errdefer {
            self.removeOpsOwnedBy(handle);
            if (init_succeeded) {
                if (shutdown_fn) |sfn| sfn();
            }
        }

        const prev_owner = tls_loading_handle;
        tls_loading_handle = handle;
        const init_rc = init_fn(&host, &info);
        tls_loading_handle = prev_owner;
        if (init_rc != 0) return Error.PluginOpFailed;
        init_succeeded = true;

        if (info.abi_version != QS_PLUGIN_ABI_VERSION) {
            return Error.UnsupportedOperation;
        }

        const p_name = self.allocator.dupe(u8, if (info.name) |n| std.mem.span(n) else "unnamed") catch return Error.OutOfMemory;
        errdefer self.allocator.free(p_name);
        const p_ver = self.allocator.dupe(u8, if (info.version) |v| std.mem.span(v) else "0.0.0") catch return Error.OutOfMemory;
        errdefer self.allocator.free(p_ver);
        const p_vendor = self.allocator.dupe(u8, if (info.vendor) |vd| std.mem.span(vd) else "unknown") catch return Error.OutOfMemory;
        errdefer self.allocator.free(p_vendor);

        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.plugins.append(self.allocator, .{
            .handle = handle,
            .path = p_path,
            .name = p_name,
            .version = p_ver,
            .vendor = p_vendor,
            .backends_mask = info.supported_backends_mask,
            .shutdown = shutdown_fn,
        }) catch return Error.OutOfMemory;
    }

    /// Scans `dir_path` for `.dylib` (macOS) or `.so` (Linux) plugin files and loads each one.
    /// Returns the number of plugins successfully loaded.
    pub fn loadPluginsFromDir(self: *PluginRegistry, dir_path: []const u8) usize {
        const suffix = if (builtin.os.tag == .macos) ".dylib" else ".so";
        const dir_z = self.allocator.dupeSentinel(u8, dir_path, 0) catch return 0;
        defer self.allocator.free(dir_z);

        const dir = std.c.opendir(dir_z.ptr) orelse return 0;
        defer _ = std.c.closedir(dir);

        var loaded: usize = 0;
        while (std.c.readdir(dir)) |ent| {
            const name = std.mem.sliceTo(&ent.name, 0);
            if (!std.mem.endsWith(u8, name, suffix)) continue;
            const full = std.fmt.allocPrint(self.allocator, "{s}/{s}", .{ dir_path, name }) catch continue;
            defer self.allocator.free(full);
            self.loadPlugin(full) catch continue;
            loaded += 1;
        }
        return loaded;
    }

    /// Scans all colon-separated directories in `QUICKSILVER_PLUGIN_PATH`.
    pub fn loadFromEnv(self: *PluginRegistry) usize {
        const raw = std.c.getenv("QUICKSILVER_PLUGIN_PATH") orelse return 0;
        const val = std.mem.span(raw);
        var loaded: usize = 0;
        var it = std.mem.splitScalar(u8, val, ':');
        while (it.next()) |dir| {
            const trimmed = std.mem.trim(u8, dir, " \t\r\n");
            if (trimmed.len == 0) continue;
            loaded += self.loadPluginsFromDir(trimmed);
        }
        return loaded;
    }
};

// ── Global Process-Wide Default Registry (Permanently Valid Mutex) ───────────

var g_reg_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_reg: ?PluginRegistry = null;

pub fn globalRegistry() *PluginRegistry {
    _ = std.c.pthread_mutex_lock(&g_reg_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_reg_mu);
    if (g_reg == null) {
        g_reg = PluginRegistry.init(std.heap.c_allocator);
    }
    return &g_reg.?;
}

/// Unloads all plugins and ops from the global registry without destroying its mutex,
/// keeping concurrent `globalRegistry()` callers safe.
pub fn shutdownGlobalRegistry() void {
    const reg_ptr: ?*PluginRegistry = blk: {
        _ = std.c.pthread_mutex_lock(&g_reg_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_reg_mu);
        break :blk if (g_reg != null) &g_reg.? else null;
    };
    if (reg_ptr) |r| r.unloadAll();
}

// ── C-ABI Host Callbacks Passed to Dynamically Loaded Plugins ────────────────

fn hostRegisterOp(registry: ?*anyopaque, desc: ?*const QsOpDesc) callconv(.c) c_int {
    const reg: *PluginRegistry = @ptrCast(@alignCast(registry orelse return -1));
    const d = desc orelse return -1;
    reg.registerOp(d.*) catch return -1;
    return 0;
}

fn hostUnregisterOp(registry: ?*anyopaque, name: ?[*:0]const u8) callconv(.c) c_int {
    const reg: *PluginRegistry = @ptrCast(@alignCast(registry orelse return -1));
    const nm = name orelse return -1;
    return if (reg.unregisterOp(std.mem.span(nm))) 0 else -1;
}

fn hostHasOp(registry: ?*anyopaque, name: ?[*:0]const u8) callconv(.c) bool {
    const reg: *PluginRegistry = @ptrCast(@alignCast(registry orelse return false));
    const nm = name orelse return false;
    return reg.hasOp(std.mem.span(nm));
}

fn hostInvokeOp(registry: ?*anyopaque, name: ?[*:0]const u8, ctx: ?*QsOpContext) callconv(.c) c_int {
    const reg: *PluginRegistry = @ptrCast(@alignCast(registry orelse return -1));
    const nm = name orelse return -1;
    const c = ctx orelse return -1;
    reg.invokeOp(std.mem.span(nm), c) catch return -1;
    return 0;
}
