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
pub const QS_BACKEND_MASK_RDNA4: u32 = 1 << @intFromEnum(backend.BackendKind.rdna4_hsa);
pub const QS_BACKEND_MASK_ALL: u32 = QS_BACKEND_MASK_METAL | QS_BACKEND_MASK_CUDA | QS_BACKEND_MASK_HIP | QS_BACKEND_MASK_RDNA4;

pub const DEFAULT_INIT_SYMBOL: [:0]const u8 = "qs_plugin_init";
pub const DEFAULT_SHUTDOWN_SYMBOL: [:0]const u8 = "qs_plugin_shutdown";

/// Canonical backend-specific plugin init symbol (`qs_plugin_init_<backend>`).
pub fn initSymbolForBackend(kind: backend.BackendKind) [:0]const u8 {
    return switch (kind) {
        .metal => "qs_plugin_init_metal",
        .cuda => "qs_plugin_init_cuda",
        .hip => "qs_plugin_init_hip",
        .rdna4_hsa => "qs_plugin_init_rdna4",
    };
}

/// Canonical backend-specific plugin shutdown symbol (`qs_plugin_shutdown_<backend>`).
pub fn shutdownSymbolForBackend(kind: backend.BackendKind) [:0]const u8 {
    return switch (kind) {
        .metal => "qs_plugin_shutdown_metal",
        .cuda => "qs_plugin_shutdown_cuda",
        .hip => "qs_plugin_shutdown_hip",
        .rdna4_hsa => "qs_plugin_shutdown_rdna4",
    };
}

fn isAsciiAlnumLower(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= '0' and c <= '9');
}

/// Strict ASCII `[a-z0-9_-]` endpoint validation:
/// non-empty, <= 128 bytes, every `'-'`-delimited segment non-empty and bounded by `[a-z0-9]`.
pub fn isValidEndpointName(endpoint: []const u8) bool {
    if (endpoint.len == 0 or endpoint.len > 128) return false;
    var seg_start: usize = 0;
    for (endpoint, 0..) |c, i| {
        if (c == '-') {
            if (i == seg_start) return false;
            if (!isAsciiAlnumLower(endpoint[seg_start]) or !isAsciiAlnumLower(endpoint[i - 1])) return false;
            seg_start = i + 1;
        } else if (c == '_') {
            if (i == seg_start) return false;
        } else if (!isAsciiAlnumLower(c)) {
            return false;
        }
    }
    if (seg_start >= endpoint.len) return false;
    return isAsciiAlnumLower(endpoint[seg_start]) and isAsciiAlnumLower(endpoint[endpoint.len - 1]);
}

fn formatEndpointSymbol(allocator: Allocator, prefix: []const u8, endpoint: []const u8) Error![:0]u8 {
    if (!isValidEndpointName(endpoint)) return Error.InvalidShape;
    const out = allocator.allocSentinel(u8, prefix.len + endpoint.len, 0) catch return Error.OutOfMemory;
    @memcpy(out[0..prefix.len], prefix);
    for (endpoint, 0..) |c, i| {
        out[prefix.len + i] = if (c == '-') '_' else c;
    }
    return out;
}

/// Builds a sanitized endpoint init symbol (`"cpu"` -> `"qs_plugin_init_cpu"`,
/// `"metal-nax"` -> `"qs_plugin_init_metal_nax"`). Caller owns returned slice.
pub fn initSymbolForEndpoint(allocator: Allocator, endpoint: []const u8) Error![:0]u8 {
    return formatEndpointSymbol(allocator, "qs_plugin_init_", endpoint);
}

/// Builds a sanitized endpoint shutdown symbol (`"metal-nax"` -> `"qs_plugin_shutdown_metal_nax"`).
/// Caller owns returned slice.
pub fn shutdownSymbolForEndpoint(allocator: Allocator, endpoint: []const u8) Error![:0]u8 {
    return formatEndpointSymbol(allocator, "qs_plugin_shutdown_", endpoint);
}

pub const EntrypointCandidate = struct {
    endpoint: []const u8,
    init_symbol: [:0]u8,
    shutdown_symbol: [:0]u8,
};

pub fn freeEndpointCandidates(allocator: Allocator, candidates: []EntrypointCandidate) void {
    for (candidates) |c| {
        allocator.free(c.init_symbol);
        allocator.free(c.shutdown_symbol);
    }
    allocator.free(candidates);
}

/// Resolves hierarchical endpoint entry point candidates from most specific to universal fallback:
/// e.g. `"rdna4-gfx1201"` -> `["qs_plugin_init_rdna4_gfx1201", "qs_plugin_init_rdna4", "qs_plugin_init"]`.
/// Caller frees with `freeEndpointCandidates`.
pub fn resolveEndpointCandidates(allocator: Allocator, endpoint: []const u8) Error![]EntrypointCandidate {
    if (!isValidEndpointName(endpoint)) return Error.InvalidShape;
    var list: std.ArrayListUnmanaged(EntrypointCandidate) = .empty;
    errdefer {
        for (list.items) |c| {
            allocator.free(c.init_symbol);
            allocator.free(c.shutdown_symbol);
        }
        list.deinit(allocator);
    }

    var cur = endpoint;
    while (true) {
        const init_sym = try initSymbolForEndpoint(allocator, cur);
        errdefer allocator.free(init_sym);
        const shut_sym = try shutdownSymbolForEndpoint(allocator, cur);
        errdefer allocator.free(shut_sym);
        list.append(allocator, .{
            .endpoint = cur,
            .init_symbol = init_sym,
            .shutdown_symbol = shut_sym,
        }) catch return Error.OutOfMemory;

        if (std.mem.lastIndexOfScalar(u8, cur, '-')) |dash| {
            cur = cur[0..dash];
            if (cur.len == 0) break;
        } else {
            break;
        }
    }

    {
        const def_init = allocator.dupeSentinel(u8, DEFAULT_INIT_SYMBOL, 0) catch return Error.OutOfMemory;
        errdefer allocator.free(def_init);
        const def_shut = allocator.dupeSentinel(u8, DEFAULT_SHUTDOWN_SYMBOL, 0) catch return Error.OutOfMemory;
        errdefer allocator.free(def_shut);
        list.append(allocator, .{
            .endpoint = "default",
            .init_symbol = def_init,
            .shutdown_symbol = def_shut,
        }) catch return Error.OutOfMemory;
    }

    return list.toOwnedSlice(allocator) catch return Error.OutOfMemory;
}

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
    endpoint: []u8,
    entry_symbol: []u8,
    backends_mask: u32,
    shutdown: ?QsPluginShutdownFn,
};

const LookupCandidate = struct {
    endpoint: []const u8,
    init_symbol: [:0]const u8,
    shutdown_symbol: ?[:0]const u8,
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
    in_flight_handles: std.ArrayListUnmanaged(*anyopaque) = .empty,
    active_invocations: std.atomic.Value(usize) = .init(0),
    require_deterministic: bool = false,

    pub fn init(allocator: Allocator) PluginRegistry {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *PluginRegistry) void {
        self.unloadAll();
        self.in_flight_handles.deinit(self.allocator);
        _ = std.c.pthread_mutex_destroy(&self.mu);
    }

    fn removeInFlightHandleLocked(self: *PluginRegistry, handle: *anyopaque) void {
        for (self.in_flight_handles.items, 0..) |h, i| {
            if (h == handle) {
                _ = self.in_flight_handles.swapRemove(i);
                return;
            }
        }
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
            self.allocator.free(p.endpoint);
            self.allocator.free(p.entry_symbol);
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

    /// Thread-safely copies the resolved endpoint name for loaded plugin `index` into `out_buf`.
    pub fn pluginEndpoint(self: *PluginRegistry, index: usize, out_buf: []u8) ?[]const u8 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (index >= self.plugins.items.len) return null;
        const ep = self.plugins.items[index].endpoint;
        const n = @min(ep.len, out_buf.len);
        @memcpy(out_buf[0..n], ep[0..n]);
        return out_buf[0..n];
    }

    /// Thread-safely copies the resolved init entry symbol for loaded plugin `index` into `out_buf`.
    pub fn pluginEntrySymbol(self: *PluginRegistry, index: usize, out_buf: []u8) ?[]const u8 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (index >= self.plugins.items.len) return null;
        const sym = self.plugins.items[index].entry_symbol;
        const n = @min(sym.len, out_buf.len);
        @memcpy(out_buf[0..n], sym[0..n]);
        return out_buf[0..n];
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
        if ((ctx.num_inputs > 0 and ctx.inputs == null) or
            (ctx.num_outputs > 0 and ctx.outputs == null) or
            (ctx.params_len > 0 and ctx.params_ptr == null))
        {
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
            .inputs = if (inputs.len > 0) &in_views else null,
            .num_inputs = inputs.len,
            .outputs = if (outputs.len > 0) &out_views else null,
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
        return self.loadPluginWithEntrypoint(path, DEFAULT_INIT_SYMBOL, DEFAULT_SHUTDOWN_SYMBOL);
    }

    /// Dynamically loads a shared library plugin using an explicit `init_symbol_z` entry point
    /// (and optional `shutdown_symbol_z`, falling back to optional `qs_plugin_shutdown`).
    /// Preserves all locking, duplicate-load, ABI validation, and rollback invariants.
    pub fn loadPluginWithEntrypoint(
        self: *PluginRegistry,
        path: []const u8,
        init_symbol_z: [:0]const u8,
        shutdown_symbol_z: ?[:0]const u8,
    ) Error!void {
        if (init_symbol_z.len == 0) return Error.InvalidShape;
        if (shutdown_symbol_z) |s| {
            if (s.len == 0) return Error.InvalidShape;
        }
        const ep: []const u8 = if (std.mem.eql(u8, init_symbol_z, DEFAULT_INIT_SYMBOL)) "default" else "custom";
        const candidates = [_]LookupCandidate{
            .{
                .endpoint = ep,
                .init_symbol = init_symbol_z,
                .shutdown_symbol = shutdown_symbol_z,
            },
        };
        return self.loadPluginWithCandidates(path, &candidates);
    }

    /// Dynamically loads a shared library plugin for a specific GPU backend:
    /// first tries `qs_plugin_init_<backend>` (`metal`, `cuda`, `hip`, `rdna4`), and if not
    /// exported, falls back cleanly to the universal `qs_plugin_init` symbol.
    pub fn loadPluginForBackend(self: *PluginRegistry, path: []const u8, kind: backend.BackendKind) Error!void {
        const candidates = [_]LookupCandidate{
            .{
                .endpoint = kind.endpointName(),
                .init_symbol = initSymbolForBackend(kind),
                .shutdown_symbol = shutdownSymbolForBackend(kind),
            },
            .{
                .endpoint = "default",
                .init_symbol = DEFAULT_INIT_SYMBOL,
                .shutdown_symbol = DEFAULT_SHUTDOWN_SYMBOL,
            },
        };
        return self.loadPluginWithCandidates(path, &candidates);
    }

    /// Dynamically loads a shared library plugin using hierarchical endpoint resolution:
    /// e.g. `"rdna4-gfx1201"` tries `qs_plugin_init_rdna4_gfx1201` -> `qs_plugin_init_rdna4` -> `qs_plugin_init`;
    /// `"metal"` tries `qs_plugin_init_metal` -> `qs_plugin_init`.
    pub fn loadPluginForEndpoint(self: *PluginRegistry, path: []const u8, endpoint: []const u8) Error!void {
        const resolved = try resolveEndpointCandidates(self.allocator, endpoint);
        defer freeEndpointCandidates(self.allocator, resolved);

        const lookup = self.allocator.alloc(LookupCandidate, resolved.len) catch return Error.OutOfMemory;
        defer self.allocator.free(lookup);
        for (resolved, 0..) |c, i| {
            lookup[i] = .{
                .endpoint = c.endpoint,
                .init_symbol = c.init_symbol,
                .shutdown_symbol = c.shutdown_symbol,
            };
        }
        return self.loadPluginWithCandidates(path, lookup);
    }

    fn loadPluginWithCandidates(
        self: *PluginRegistry,
        path: []const u8,
        candidates: []const LookupCandidate,
    ) Error!void {
        if (path.len == 0 or candidates.len == 0) return Error.InvalidShape;
        const path_z = self.allocator.dupeSentinel(u8, path, 0) catch return Error.OutOfMemory;
        defer self.allocator.free(path_z);

        const p_path = self.allocator.dupe(u8, path) catch return Error.OutOfMemory;
        errdefer self.allocator.free(p_path);

        const handle = dlopen(path_z.ptr, RTLD_NOW | RTLD_LOCAL) orelse return Error.PluginLoadFailed;
        errdefer _ = dlclose(handle);

        // Reject duplicate load of an already-loaded OR currently-loading library BEFORE registering
        // any rollback `errdefer`, so concurrent/reentrant reloads of the same library handle never
        // race `init_fn`, wipe active ops owned by the first load, or run `shutdown()` twice.
        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            for (self.plugins.items) |existing_p| {
                if (existing_p.handle == handle) return Error.UnsupportedOperation;
            }
            for (self.in_flight_handles.items) |h| {
                if (h == handle) return Error.UnsupportedOperation;
            }
            self.in_flight_handles.append(self.allocator, handle) catch return Error.OutOfMemory;
        }
        var in_flight_claimed = true;
        defer if (in_flight_claimed) {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            self.removeInFlightHandleLocked(handle);
        };

        var matched: ?LookupCandidate = null;
        var init_sym_ptr: ?*anyopaque = null;
        for (candidates) |cand| {
            if (dlsym(handle, cand.init_symbol.ptr)) |sym| {
                matched = cand;
                init_sym_ptr = sym;
                break;
            }
        }
        const cand = matched orelse return Error.FunctionNotFound;
        const init_fn: QsPluginInitFn = @ptrCast(@alignCast(init_sym_ptr.?));

        var shutdown_fn: ?QsPluginShutdownFn = null;
        if (cand.shutdown_symbol) |shut_sym| {
            if (dlsym(handle, shut_sym.ptr)) |s| {
                shutdown_fn = @ptrCast(@alignCast(s));
            }
        }
        if (shutdown_fn == null) {
            if (dlsym(handle, DEFAULT_SHUTDOWN_SYMBOL.ptr)) |s| {
                shutdown_fn = @ptrCast(@alignCast(s));
            }
        }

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
        const p_endpoint = self.allocator.dupe(u8, cand.endpoint) catch return Error.OutOfMemory;
        errdefer self.allocator.free(p_endpoint);
        const p_entry_symbol = self.allocator.dupe(u8, cand.init_symbol) catch return Error.OutOfMemory;
        errdefer self.allocator.free(p_entry_symbol);

        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            self.plugins.append(self.allocator, .{
                .handle = handle,
                .path = p_path,
                .name = p_name,
                .version = p_ver,
                .vendor = p_vendor,
                .endpoint = p_endpoint,
                .entry_symbol = p_entry_symbol,
                .backends_mask = info.supported_backends_mask,
                .shutdown = shutdown_fn,
            }) catch return Error.OutOfMemory;
            self.removeInFlightHandleLocked(handle);
            in_flight_claimed = false;
        }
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

test "plugin_registry: backend & endpoint symbol mapping and hierarchical resolution" {
    const allocator = std.testing.allocator;

    try std.testing.expectEqualStrings("qs_plugin_init_metal", initSymbolForBackend(.metal));
    try std.testing.expectEqualStrings("qs_plugin_init_cuda", initSymbolForBackend(.cuda));
    try std.testing.expectEqualStrings("qs_plugin_init_hip", initSymbolForBackend(.hip));
    try std.testing.expectEqualStrings("qs_plugin_init_rdna4", initSymbolForBackend(.rdna4_hsa));

    try std.testing.expectEqualStrings("qs_plugin_shutdown_metal", shutdownSymbolForBackend(.metal));
    try std.testing.expectEqualStrings("qs_plugin_shutdown_cuda", shutdownSymbolForBackend(.cuda));
    try std.testing.expectEqualStrings("qs_plugin_shutdown_hip", shutdownSymbolForBackend(.hip));
    try std.testing.expectEqualStrings("qs_plugin_shutdown_rdna4", shutdownSymbolForBackend(.rdna4_hsa));

    const cpu_sym = try initSymbolForEndpoint(allocator, "cpu");
    defer allocator.free(cpu_sym);
    try std.testing.expectEqualStrings("qs_plugin_init_cpu", cpu_sym);

    const nax_sym = try initSymbolForEndpoint(allocator, "metal-nax");
    defer allocator.free(nax_sym);
    try std.testing.expectEqualStrings("qs_plugin_init_metal_nax", nax_sym);

    const rdna4_shut = try shutdownSymbolForEndpoint(allocator, "rdna4-gfx1201");
    defer allocator.free(rdna4_shut);
    try std.testing.expectEqualStrings("qs_plugin_shutdown_rdna4_gfx1201", rdna4_shut);

    try std.testing.expectError(Error.InvalidShape, initSymbolForEndpoint(allocator, ""));
    try std.testing.expectError(Error.InvalidShape, initSymbolForEndpoint(allocator, "Metal"));
    try std.testing.expectError(Error.InvalidShape, initSymbolForEndpoint(allocator, "-metal"));
    try std.testing.expectError(Error.InvalidShape, initSymbolForEndpoint(allocator, "metal-"));
    try std.testing.expectError(Error.InvalidShape, initSymbolForEndpoint(allocator, "a--b"));
    try std.testing.expectError(Error.InvalidShape, initSymbolForEndpoint(allocator, "../etc"));

    const rdna4_cands = try resolveEndpointCandidates(allocator, "rdna4-gfx1201");
    defer freeEndpointCandidates(allocator, rdna4_cands);
    try std.testing.expectEqual(@as(usize, 3), rdna4_cands.len);
    try std.testing.expectEqualStrings("rdna4-gfx1201", rdna4_cands[0].endpoint);
    try std.testing.expectEqualStrings("qs_plugin_init_rdna4_gfx1201", rdna4_cands[0].init_symbol);
    try std.testing.expectEqualStrings("qs_plugin_shutdown_rdna4_gfx1201", rdna4_cands[0].shutdown_symbol);
    try std.testing.expectEqualStrings("rdna4", rdna4_cands[1].endpoint);
    try std.testing.expectEqualStrings("qs_plugin_init_rdna4", rdna4_cands[1].init_symbol);
    try std.testing.expectEqualStrings("qs_plugin_shutdown_rdna4", rdna4_cands[1].shutdown_symbol);
    try std.testing.expectEqualStrings("default", rdna4_cands[2].endpoint);
    try std.testing.expectEqualStrings("qs_plugin_init", rdna4_cands[2].init_symbol);
    try std.testing.expectEqualStrings("qs_plugin_shutdown", rdna4_cands[2].shutdown_symbol);

    const metal_cands = try resolveEndpointCandidates(allocator, "metal");
    defer freeEndpointCandidates(allocator, metal_cands);
    try std.testing.expectEqual(@as(usize, 2), metal_cands.len);
    try std.testing.expectEqualStrings("qs_plugin_init_metal", metal_cands[0].init_symbol);
    try std.testing.expectEqualStrings("qs_plugin_init", metal_cands[1].init_symbol);
}

test "plugin_registry: invokeOp rejects null pointers with non-zero counts" {
    const Dummy = struct {
        fn invoke(_: *QsOpContext, _: ?*anyopaque) callconv(.c) c_int {
            return 0;
        }
    };
    var reg = PluginRegistry.init(std.testing.allocator);
    defer reg.deinit();

    try reg.registerOp(.{
        .abi_version = QS_PLUGIN_ABI_VERSION,
        .backends_mask = QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 4,
        .num_outputs = 0,
        .flags = QS_OP_FLAG_DETERMINISTIC,
        .name = "test.null_ptr_guard",
        .invoke = Dummy.invoke,
    });

    var ctx_in: QsOpContext = .{
        .abi_version = QS_PLUGIN_ABI_VERSION,
        .backend_kind = 0,
        .inputs = null,
        .num_inputs = 1,
    };
    try std.testing.expectError(Error.InvalidShape, reg.invokeOp("test.null_ptr_guard", &ctx_in));

    var ctx_out: QsOpContext = .{
        .abi_version = QS_PLUGIN_ABI_VERSION,
        .backend_kind = 0,
        .outputs = null,
        .num_outputs = 1,
    };
    try std.testing.expectError(Error.InvalidShape, reg.invokeOp("test.null_ptr_guard", &ctx_out));

    var ctx_params: QsOpContext = .{
        .abi_version = QS_PLUGIN_ABI_VERSION,
        .backend_kind = 0,
        .params_ptr = null,
        .params_len = 8,
    };
    try std.testing.expectError(Error.InvalidShape, reg.invokeOp("test.null_ptr_guard", &ctx_params));

    var ctx_ok: QsOpContext = .{
        .abi_version = QS_PLUGIN_ABI_VERSION,
        .backend_kind = 0,
    };
    try reg.invokeOp("test.null_ptr_guard", &ctx_ok);
}
