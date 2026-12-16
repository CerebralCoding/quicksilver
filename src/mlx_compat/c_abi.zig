//! Exportable C ABI for `libquicksilver.a` / `libquicksilver.dylib`.
//! Always exports `qs_ext_*` symbols; exports drop-in `mlx_*` symbols when compiled with
//! `-Dexport-mlx-abi=true` (so plugins linking host `libmlxc` never hit duplicate symbols).

const std = @import("std");
const qs = @import("quicksilver");
const mlx = qs.mlx;
const ext = qs.ext;
const build_opts = @import("build_options");

// ── Versioned C ABI Metadata ─────────────────────────────────────────────────

pub const QUICKSILVER_ABI_VERSION: u32 = 1;
pub const QUICKSILVER_VERSION_STRING: [:0]const u8 = "0.1.0";

export fn qs_abi_version() callconv(.c) u32 {
    return QUICKSILVER_ABI_VERSION;
}

export fn qs_version_string() callconv(.c) [*:0]const u8 {
    return QUICKSILVER_VERSION_STRING.ptr;
}

// ── Always-Exported `qs_ext_*` C ABI ─────────────────────────────────────────

export fn qs_ext_init_backend(backend_kind: c_int) callconv(.c) c_int {
    const kind: ext.BackendKind = switch (backend_kind) {
        0 => .metal,
        1 => .cuda,
        2 => .hip,
        3 => .rdna4_hsa,
        else => return -1,
    };
    mlx.initBackend(kind) catch return -1;
    return 0;
}

export fn qs_backend_load(path_z: ?[*:0]const u8) callconv(.c) c_int {
    return qs.BackendRegistry.cBackendLoad(path_z);
}

export fn qs_backend_discover() callconv(.c) c_int {
    return qs.BackendRegistry.cBackendDiscover();
}

export fn qs_backend_is_loaded(kind_u: u8) callconv(.c) c_int {
    return qs.BackendRegistry.cBackendIsLoaded(kind_u);
}

export fn qs_backend_name(kind_u: u8) callconv(.c) ?[*:0]const u8 {
    return qs.BackendRegistry.cBackendName(kind_u);
}

export fn qs_ext_shutdown() callconv(.c) void {
    ext.shutdownGlobalRegistry();
    mlx.shutdown();
}

export fn qs_ext_last_error() callconv(.c) [*:0]const u8 {
    const s = ext.lastError();
    if (s.len == 0) return "";
    return @ptrCast(s.ptr);
}

export fn qs_ext_set_math_order(math_order: c_int) callconv(.c) c_int {
    switch (math_order) {
        -1 => qs.types.setMathOrder(null),
        0 => qs.types.setMathOrder(.fast_lossless),
        1 => qs.types.setMathOrder(.mlx),
        else => return -1,
    }
    return 0;
}

export fn qs_ext_get_math_order() callconv(.c) c_int {
    return @intCast(@intFromEnum(qs.types.getMathOrder()));
}

export fn qs_ext_arena_create(capacity_bytes: usize) callconv(.c) ?*anyopaque {
    const ctx = mlx.getContext() catch return null;
    const a = std.heap.c_allocator.create(ext.Arena) catch return null;
    a.* = ctx.createArena(capacity_bytes) catch {
        std.heap.c_allocator.destroy(a);
        return null;
    };
    return @ptrCast(a);
}

export fn qs_ext_arena_destroy(raw: ?*anyopaque) callconv(.c) void {
    const a: *ext.Arena = @ptrCast(@alignCast(raw orelse return));
    a.deinit();
    std.heap.c_allocator.destroy(a);
}

export fn qs_ext_arena_reset(raw: ?*anyopaque) callconv(.c) void {
    const a: *ext.Arena = @ptrCast(@alignCast(raw orelse return));
    a.reset();
}

export fn qs_ext_arena_used(raw: ?*anyopaque) callconv(.c) usize {
    const a: *ext.Arena = @ptrCast(@alignCast(raw orelse return 0));
    return a.used();
}

export fn qs_ext_arena_high_water(raw: ?*anyopaque) callconv(.c) usize {
    const a: *ext.Arena = @ptrCast(@alignCast(raw orelse return 0));
    return a.high_water;
}

export fn qs_ext_graph_create() callconv(.c) ?*anyopaque {
    const g = std.heap.c_allocator.create(ext.ReplayGraph) catch return null;
    g.* = ext.ReplayGraph.init(std.heap.c_allocator);
    return @ptrCast(g);
}

export fn qs_ext_graph_destroy(raw: ?*anyopaque) callconv(.c) void {
    const g: *ext.ReplayGraph = @ptrCast(@alignCast(raw orelse return));
    g.deinit();
    std.heap.c_allocator.destroy(g);
}

export fn qs_ext_graph_cmd_count(raw: ?*anyopaque) callconv(.c) usize {
    const g: *ext.ReplayGraph = @ptrCast(@alignCast(raw orelse return 0));
    return g.cmdCount();
}

// ── Dynamic Plugin & Custom Op Registry C ABI ────────────────────────────────

export fn qs_ext_register_op(desc: ?*const ext.QsOpDesc) callconv(.c) c_int {
    const d = desc orelse return -1;
    ext.globalRegistry().registerOp(d.*) catch return -1;
    return 0;
}

export fn qs_ext_unregister_op(name: ?[*:0]const u8) callconv(.c) c_int {
    const nm = name orelse return -1;
    return if (ext.globalRegistry().unregisterOp(std.mem.span(nm))) 0 else -1;
}

export fn qs_ext_has_op(name: ?[*:0]const u8) callconv(.c) bool {
    const nm = name orelse return false;
    return ext.globalRegistry().hasOp(std.mem.span(nm));
}

export fn qs_ext_invoke_op(name: ?[*:0]const u8, ctx: ?*ext.QsOpContext) callconv(.c) c_int {
    const nm = name orelse return -1;
    const c = ctx orelse return -1;
    ext.globalRegistry().invokeOp(std.mem.span(nm), c) catch return -1;
    return 0;
}

export fn qs_ext_list_ops(out_names: ?[*][*:0]const u8, max_names: usize) callconv(.c) usize {
    if (out_names == null or max_names == 0) {
        return ext.globalRegistry().opCount();
    }
    return ext.globalRegistry().listOpNames(out_names.?[0..max_names]);
}

export fn qs_ext_op_count() callconv(.c) usize {
    return ext.globalRegistry().opCount();
}

export fn qs_ext_load_plugin(path: ?[*:0]const u8) callconv(.c) c_int {
    const p = path orelse return -1;
    ext.globalRegistry().loadPlugin(std.mem.span(p)) catch return -1;
    return 0;
}

export fn qs_ext_load_plugin_entrypoint(
    path: ?[*:0]const u8,
    init_symbol: ?[*:0]const u8,
    shutdown_symbol: ?[*:0]const u8,
) callconv(.c) c_int {
    const p = path orelse return -1;
    const init_sym = init_symbol orelse return -1;
    const shut_sym: ?[:0]const u8 = if (shutdown_symbol) |s| std.mem.span(s) else null;
    ext.globalRegistry().loadPluginWithEntrypoint(
        std.mem.span(p),
        std.mem.span(init_sym),
        shut_sym,
    ) catch return -1;
    return 0;
}

export fn qs_ext_load_plugin_for_backend(
    path: ?[*:0]const u8,
    backend_kind: c_int,
) callconv(.c) c_int {
    const p = path orelse return -1;
    const kind: ext.BackendKind = switch (backend_kind) {
        0 => .metal,
        1 => .cuda,
        2 => .hip,
        3 => .rdna4_hsa,
        else => return -1,
    };
    ext.globalRegistry().loadPluginForBackend(std.mem.span(p), kind) catch return -1;
    return 0;
}

export fn qs_ext_load_plugin_for_endpoint(
    path: ?[*:0]const u8,
    endpoint: ?[*:0]const u8,
) callconv(.c) c_int {
    const p = path orelse return -1;
    const ep = endpoint orelse return -1;
    ext.globalRegistry().loadPluginForEndpoint(std.mem.span(p), std.mem.span(ep)) catch return -1;
    return 0;
}

export fn qs_ext_load_plugins_dir(dir_path: ?[*:0]const u8) callconv(.c) usize {
    const dp = dir_path orelse return 0;
    return ext.globalRegistry().loadPluginsFromDir(std.mem.span(dp));
}

export fn qs_ext_load_plugins_env() callconv(.c) usize {
    return ext.globalRegistry().loadFromEnv();
}

export fn qs_ext_plugin_count() callconv(.c) usize {
    return ext.globalRegistry().pluginCount();
}

export fn qs_ext_unload_plugins() callconv(.c) void {
    ext.globalRegistry().unloadAll();
}

// ── Optional Drop-In `mlx-c` C ABI Exports (`-Dexport-mlx-abi=true`) ─────────

comptime {
    // Always retain public `qs_mlx_*` C-ABI helpers (`pub export fn` in `quicksilver.mlx`) in `libquicksilver`.
    _ = &mlx.qs_mlx_prewarm_pool;
    _ = &mlx.qs_mlx_commit_residency;
    _ = &mlx.qs_mlx_set_stream_cb_dispatches;
    if (build_opts.export_mlx_abi) {
        @setEvalBranchQuota(50000);
        for (@import("exports.zig").names) |name| {
            const implementation = if (std.mem.eql(u8, name, "mlx_fast_scaled_dot_product_attention"))
                "mlx_fast_scaled_dot_product_attention_window"
            else if (std.mem.eql(u8, name, "mlx_fast_metal_kernel_free"))
                "mlx_fast_metal_kernel_free_c"
            else if (std.mem.eql(u8, name, "mlx_fast_metal_kernel_config_free"))
                "mlx_fast_metal_kernel_config_free_c"
            else
                name;
            @export(&@field(mlx, implementation), .{ .name = name });
        }
        @export(&mlx.mlx_slice_update_inplace, .{ .name = "mlx_slice_update_inplace" });
        @export(&mlx.mlx_empty, .{ .name = "mlx_empty" });
    }
}
