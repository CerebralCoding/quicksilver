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
    if (build_opts.export_mlx_abi) {
        @export(&mlx.mlx_default_gpu_stream_new, .{ .name = "mlx_default_gpu_stream_new" });
        @export(&mlx.mlx_stream_free, .{ .name = "mlx_stream_free" });
        @export(&mlx.mlx_synchronize, .{ .name = "mlx_synchronize" });
        @export(&mlx.mlx_eval, .{ .name = "mlx_eval" });
        @export(&mlx.mlx_array_eval, .{ .name = "mlx_array_eval" });
        @export(&mlx.mlx_array_new, .{ .name = "mlx_array_new" });
        @export(&mlx.mlx_array_free, .{ .name = "mlx_array_free" });
        @export(&mlx.mlx_array_set, .{ .name = "mlx_array_set" });
        @export(&mlx.mlx_array_new_data, .{ .name = "mlx_array_new_data" });
        @export(&mlx.mlx_array_new_float, .{ .name = "mlx_array_new_float" });
        @export(&mlx.mlx_array_new_data_managed_payload, .{ .name = "mlx_array_new_data_managed_payload" });
        @export(&mlx.mlx_array_dtype, .{ .name = "mlx_array_dtype" });
        @export(&mlx.mlx_array_ndim, .{ .name = "mlx_array_ndim" });
        @export(&mlx.mlx_array_size, .{ .name = "mlx_array_size" });
        @export(&mlx.mlx_array_itemsize, .{ .name = "mlx_array_itemsize" });
        @export(&mlx.mlx_array_nbytes, .{ .name = "mlx_array_nbytes" });
        @export(&mlx.mlx_array_shape, .{ .name = "mlx_array_shape" });
        @export(&mlx.mlx_array_strides, .{ .name = "mlx_array_strides" });
        @export(&mlx.mlx_array_data_float32, .{ .name = "mlx_array_data_float32" });
        @export(&mlx.mlx_array_data_int32, .{ .name = "mlx_array_data_int32" });
        @export(&mlx.mlx_array_data_uint16, .{ .name = "mlx_array_data_uint16" });
        @export(&mlx.mlx_array_data_bfloat16, .{ .name = "mlx_array_data_bfloat16" });
        @export(&mlx.mlx_array_data_int8, .{ .name = "mlx_array_data_int8" });
        @export(&mlx.mlx_array_data_uint8, .{ .name = "mlx_array_data_uint8" });
        @export(&mlx.mlx_array_data_uint32, .{ .name = "mlx_array_data_uint32" });
        @export(&mlx.mlx_vector_array_new, .{ .name = "mlx_vector_array_new" });
        @export(&mlx.mlx_vector_array_new_data, .{ .name = "mlx_vector_array_new_data" });
        @export(&mlx.mlx_vector_array_append_value, .{ .name = "mlx_vector_array_append_value" });
        @export(&mlx.mlx_vector_array_size, .{ .name = "mlx_vector_array_size" });
        @export(&mlx.mlx_vector_array_get, .{ .name = "mlx_vector_array_get" });
        @export(&mlx.mlx_vector_array_free, .{ .name = "mlx_vector_array_free" });
        @export(&mlx.mlx_vector_string_new_data, .{ .name = "mlx_vector_string_new_data" });
        @export(&mlx.mlx_vector_string_free, .{ .name = "mlx_vector_string_free" });
        @export(&mlx.mlx_reshape, .{ .name = "mlx_reshape" });
        @export(&mlx.mlx_take_axis, .{ .name = "mlx_take_axis" });
        @export(&mlx.mlx_fast_rms_norm, .{ .name = "mlx_fast_rms_norm" });
        @export(&mlx.mlx_matmul, .{ .name = "mlx_matmul" });
        @export(&mlx.mlx_quantized_matmul, .{ .name = "mlx_quantized_matmul" });
        @export(&mlx.mlx_add, .{ .name = "mlx_add" });
        @export(&mlx.mlx_multiply, .{ .name = "mlx_multiply" });
        @export(&mlx.mlx_zeros, .{ .name = "mlx_zeros" });
        @export(&mlx.mlx_astype, .{ .name = "mlx_astype" });
        @export(&mlx.mlx_sigmoid, .{ .name = "mlx_sigmoid" });
        @export(&mlx.mlx_fast_metal_kernel_new, .{ .name = "mlx_fast_metal_kernel_new" });
        @export(&mlx.mlx_fast_metal_kernel_free, .{ .name = "mlx_fast_metal_kernel_free" });
        @export(&mlx.mlx_fast_metal_kernel_config_new, .{ .name = "mlx_fast_metal_kernel_config_new" });
        @export(&mlx.mlx_fast_metal_kernel_config_free, .{ .name = "mlx_fast_metal_kernel_config_free" });
        @export(&mlx.mlx_fast_metal_kernel_config_set_grid, .{ .name = "mlx_fast_metal_kernel_config_set_grid" });
        @export(&mlx.mlx_fast_metal_kernel_config_set_thread_group, .{ .name = "mlx_fast_metal_kernel_config_set_thread_group" });
        @export(&mlx.mlx_fast_metal_kernel_config_set_init_value, .{ .name = "mlx_fast_metal_kernel_config_set_init_value" });
        @export(&mlx.mlx_fast_metal_kernel_config_add_output_arg, .{ .name = "mlx_fast_metal_kernel_config_add_output_arg" });
        @export(&mlx.mlx_fast_metal_kernel_config_add_template_arg_int, .{ .name = "mlx_fast_metal_kernel_config_add_template_arg_int" });
        @export(&mlx.mlx_fast_metal_kernel_config_add_template_arg_bool, .{ .name = "mlx_fast_metal_kernel_config_add_template_arg_bool" });
        @export(&mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype, .{ .name = "mlx_fast_metal_kernel_config_add_template_arg_dtype" });
        @export(&mlx.mlx_fast_metal_kernel_apply, .{ .name = "mlx_fast_metal_kernel_apply" });
    }
}
