//! MLX `metal_kernel`-compatible CustomKernel wrapper generator & direct Metal dispatcher.
//!
//! Allows existing TurboNAX (`.metal` + `mpp.metal` NAX) and `qwen4_hint8` custom kernel
//! bodies to compile and execute directly on Quicksilver's `Encoder` with zero MSL edits.

const std = @import("std");
const types = @import("types.zig");
const device = @import("device.zig");
const encoder = @import("encoder.zig");
const ops_mod = @import("ops.zig");
const Error = types.Error;
const DType = types.DType;
const MathMode = types.MathMode;
const Tensor = types.Tensor;
const Device = device.Device;
const Pipeline = device.Pipeline;
const PipelineCache = device.PipelineCache;
const Encoder = encoder.Encoder;

pub const PRELUDE_MSL = @embedFile("metal/qs_prelude.h");

/// Matches MLX's `max_constant_array_size = 8` for `constant` vs `device` input address space.
pub const MAX_CONSTANT_ARRAY_SIZE: usize = 8;

pub const TemplateArg = union(enum) {
    int: i32,
    bool_: bool,
    dtype: DType,
};

pub const TemplateBinding = struct {
    name: []const u8,
    value: TemplateArg,
};

pub const ShapeInfo = struct {
    has_shape: bool = false,
    has_strides: bool = false,
    has_ndim: bool = false,
};

const MetalAttr = struct {
    name: []const u8,
    msl_type: []const u8,
};

const METAL_ATTRIBUTES = [_]MetalAttr{
    .{ .name = "dispatch_quadgroups_per_threadgroup", .msl_type = "uint" },
    .{ .name = "dispatch_simdgroups_per_threadgroup", .msl_type = "uint" },
    .{ .name = "dispatch_threads_per_threadgroup", .msl_type = "uint3" },
    .{ .name = "grid_origin", .msl_type = "uint3" },
    .{ .name = "grid_size", .msl_type = "uint3" },
    .{ .name = "quadgroup_index_in_threadgroup", .msl_type = "uint" },
    .{ .name = "quadgroups_per_threadgroup", .msl_type = "uint" },
    .{ .name = "simdgroup_index_in_threadgroup", .msl_type = "uint" },
    .{ .name = "simdgroups_per_threadgroup", .msl_type = "uint" },
    .{ .name = "thread_execution_width", .msl_type = "uint" },
    .{ .name = "thread_index_in_quadgroup", .msl_type = "uint" },
    .{ .name = "thread_index_in_simdgroup", .msl_type = "uint" },
    .{ .name = "thread_index_in_threadgroup", .msl_type = "uint" },
    .{ .name = "thread_position_in_grid", .msl_type = "uint3" },
    .{ .name = "thread_position_in_threadgroup", .msl_type = "uint3" },
    .{ .name = "threadgroup_position_in_grid", .msl_type = "uint3" },
    .{ .name = "threadgroups_per_grid", .msl_type = "uint3" },
    .{ .name = "threads_per_grid", .msl_type = "uint3" },
    .{ .name = "threads_per_simdgroup", .msl_type = "uint" },
    .{ .name = "threads_per_threadgroup", .msl_type = "uint3" },
};

pub const KernelDesc = struct {
    name: []const u8,
    input_names: []const []const u8,
    output_names: []const []const u8,
    source: []const u8,
    header: []const u8 = "",
    atomic_outputs: bool = false,
    /// Matches MLX `fast::CompileOptions::math_mode = MathMode::Safe` for 0-ULP bit-for-bit parity.
    math_mode: MathMode = .precise,
};

pub const GeneratedKernel = struct {
    fn_name_z: [:0]u8,
    source: []u8,
    shape_infos: []ShapeInfo,

    pub fn deinit(self: *GeneratedKernel, allocator: std.mem.Allocator) void {
        allocator.free(self.fn_name_z);
        allocator.free(self.source);
        allocator.free(self.shape_infos);
    }
};

fn isIdentChar(ch: u8) bool {
    return (ch >= 'a' and ch <= 'z') or (ch >= 'A' and ch <= 'Z') or (ch >= '0' and ch <= '9') or ch == '_';
}

/// Identifier-bounded search for `needle` (prevents `threads_per_threadgroup` matching `dispatch_threads_per_threadgroup`).
fn containsIdentifier(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, haystack, pos, needle)) |idx| {
        const before_ok = (idx == 0) or !isIdentChar(haystack[idx - 1]);
        const end = idx + needle.len;
        const after_ok = (end == haystack.len) or !isIdentChar(haystack[end]);
        if (before_ok and after_ok) return true;
        pos = idx + 1;
    }
    return false;
}

/// Identifier-bounded search for `prefix ++ suffix` (prevents `x_shape` matching `aux_shape`).
fn containsIdentConcat(haystack: []const u8, prefix: []const u8, suffix: []const u8) bool {
    const total = prefix.len + suffix.len;
    if (total == 0 or total > haystack.len) return false;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, haystack, pos, prefix)) |idx| {
        const before_ok = (idx == 0) or !isIdentChar(haystack[idx - 1]);
        const after = idx + prefix.len;
        const end = after + suffix.len;
        if (before_ok and end <= haystack.len and std.mem.eql(u8, haystack[after..end], suffix)) {
            const after_ok = (end == haystack.len) or !isIdentChar(haystack[end]);
            if (after_ok) return true;
        }
        pos = idx + 1;
    }
    return false;
}

/// Generate standalone MSL source & mangled entry point for a `KernelDesc`.
pub fn generateSource(
    allocator: std.mem.Allocator,
    desc: KernelDesc,
    inputs: []const Tensor,
    outputs: []const Tensor,
    template_args: []const TemplateBinding,
) Error!GeneratedKernel {
    if (inputs.len != desc.input_names.len or outputs.len != desc.output_names.len or outputs.len == 0) {
        return Error.InvalidShape;
    }

    const shape_infos = allocator.alloc(ShapeInfo, inputs.len) catch return Error.OutOfMemory;
    errdefer allocator.free(shape_infos);
    for (desc.input_names, 0..) |iname, i| {
        shape_infos[i] = .{
            .has_shape = containsIdentConcat(desc.source, iname, "_shape"),
            .has_strides = containsIdentConcat(desc.source, iname, "_strides"),
            .has_ndim = containsIdentConcat(desc.source, iname, "_ndim"),
        };
    }

    // Build deterministic mangled kernel name using Zig 0.17.1 `std.Io.Writer.Allocating`.
    var name_aw: std.Io.Writer.Allocating = .init(allocator);
    defer name_aw.deinit();
    const nw = &name_aw.writer;
    nw.print("qs_ck_{s}", .{desc.name}) catch return Error.OutOfMemory;
    for (template_args) |ta| {
        switch (ta.value) {
            .int => |v| {
                if (v < 0) {
                    nw.print("_m{d}", .{@as(i64, -@as(i64, v))}) catch return Error.OutOfMemory;
                } else {
                    nw.print("_{d}", .{v}) catch return Error.OutOfMemory;
                }
            },
            .bool_ => |b| {
                nw.writeAll(if (b) "_t" else "_f") catch return Error.OutOfMemory;
            },
            .dtype => |dt| {
                nw.print("_{s}", .{dt.mslName()}) catch return Error.OutOfMemory;
            },
        }
    }
    for (inputs) |in_t| {
        nw.print("_{s}", .{in_t.dtype.mslName()}) catch return Error.OutOfMemory;
        if (in_t.ndim == 0) {
            nw.writeAll("s") catch return Error.OutOfMemory;
        } else if (in_t.elemCount() < MAX_CONSTANT_ARRAY_SIZE) {
            nw.writeAll("c") catch return Error.OutOfMemory;
        }
    }
    for (outputs) |out_t| {
        nw.print("_{s}", .{out_t.dtype.mslName()}) catch return Error.OutOfMemory;
    }

    // Build full MSL source.
    var src_aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer src_aw.deinit();
    const sw = &src_aw.writer;

    sw.writeAll(PRELUDE_MSL) catch return Error.OutOfMemory;
    sw.writeAll("\n") catch return Error.OutOfMemory;
    if (desc.header.len > 0) {
        sw.writeAll(desc.header) catch return Error.OutOfMemory;
        sw.writeAll("\n") catch return Error.OutOfMemory;
    }

    const fn_name = name_aw.written();

    var used_attrs: [METAL_ATTRIBUTES.len]usize = undefined;
    var n_attrs: usize = 0;
    for (METAL_ATTRIBUTES, 0..) |attr, idx| {
        if (containsIdentifier(desc.source, attr.name)) {
            used_attrs[n_attrs] = idx;
            n_attrs += 1;
        }
    }

    var params_aw: std.Io.Writer.Allocating = .init(allocator);
    defer params_aw.deinit();
    const pw = &params_aw.writer;

    var inst_params_aw: std.Io.Writer.Allocating = .init(allocator);
    defer inst_params_aw.deinit();
    const ipw = &inst_params_aw.writer;

    var buf_idx: u32 = 0;
    for (inputs, 0..) |in_t, i| {
        const iname = desc.input_names[i];
        const loc = if (in_t.elemCount() < MAX_CONSTANT_ARRAY_SIZE) "constant" else "device";
        const ref_ch: []const u8 = if (in_t.ndim == 0) "&" else "*";
        pw.print("  const {s} {s}{s} {s} [[buffer({d})]],\n", .{
            loc,
            in_t.dtype.mslName(),
            ref_ch,
            iname,
            buf_idx,
        }) catch return Error.OutOfMemory;
        ipw.print("  const {s} {s}{s},\n", .{
            loc,
            in_t.dtype.mslName(),
            ref_ch,
        }) catch return Error.OutOfMemory;
        buf_idx += 1;
        if (in_t.ndim > 0) {
            if (shape_infos[i].has_shape) {
                pw.print("  const constant int* {s}_shape [[buffer({d})]],\n", .{ iname, buf_idx }) catch return Error.OutOfMemory;
                ipw.writeAll("  const constant int*,\n") catch return Error.OutOfMemory;
                buf_idx += 1;
            }
            if (shape_infos[i].has_strides) {
                pw.print("  const constant int64_t* {s}_strides [[buffer({d})]],\n", .{ iname, buf_idx }) catch return Error.OutOfMemory;
                ipw.writeAll("  const constant int64_t*,\n") catch return Error.OutOfMemory;
                buf_idx += 1;
            }
            if (shape_infos[i].has_ndim) {
                pw.print("  const constant int& {s}_ndim [[buffer({d})]],\n", .{ iname, buf_idx }) catch return Error.OutOfMemory;
                ipw.writeAll("  const constant int&,\n") catch return Error.OutOfMemory;
                buf_idx += 1;
            }
        }
    }

    for (outputs, 0..) |out_t, i| {
        const oname = desc.output_names[i];
        if (desc.atomic_outputs) {
            pw.print("  device atomic<{s}>* {s} [[buffer({d})]]", .{
                out_t.dtype.mslName(),
                oname,
                buf_idx,
            }) catch return Error.OutOfMemory;
            ipw.print("  device atomic<{s}>*", .{out_t.dtype.mslName()}) catch return Error.OutOfMemory;
        } else {
            pw.print("  device {s}* {s} [[buffer({d})]]", .{
                out_t.dtype.mslName(),
                oname,
                buf_idx,
            }) catch return Error.OutOfMemory;
            ipw.print("  device {s}*", .{out_t.dtype.mslName()}) catch return Error.OutOfMemory;
        }
        buf_idx += 1;
        if (i + 1 < outputs.len or n_attrs > 0) {
            pw.writeAll(",\n") catch return Error.OutOfMemory;
            ipw.writeAll(",\n") catch return Error.OutOfMemory;
        }
    }

    if (buf_idx > types.MAX_METAL_BUFFERS) {
        return Error.BufferSlotOverflow;
    }

    for (used_attrs[0..n_attrs], 0..) |attr_idx, i| {
        const attr = METAL_ATTRIBUTES[attr_idx];
        pw.print("  {s} {s} [[{s}]]", .{ attr.msl_type, attr.name, attr.name }) catch return Error.OutOfMemory;
        ipw.print("  {s}", .{attr.msl_type}) catch return Error.OutOfMemory;
        if (i + 1 < n_attrs) {
            pw.writeAll(",\n") catch return Error.OutOfMemory;
            ipw.writeAll(",\n") catch return Error.OutOfMemory;
        }
    }

    if (template_args.len > 0) {
        // Emit a real C++ template kernel + explicit `[[host_name]]` instantiation so
        // `if constexpr (sizeof(IN_T) == 2)` inside dependent branches discards untaken branches!
        sw.writeAll("template <") catch return Error.OutOfMemory;
        for (template_args, 0..) |ta, ti| {
            if (ti > 0) sw.writeAll(", ") catch return Error.OutOfMemory;
            switch (ta.value) {
                .int => sw.print("int {s}", .{ta.name}) catch return Error.OutOfMemory,
                .bool_ => sw.print("bool {s}", .{ta.name}) catch return Error.OutOfMemory,
                .dtype => sw.print("typename {s}", .{ta.name}) catch return Error.OutOfMemory,
            }
        }
        sw.print(">\n[[kernel]] void {s}_impl(\n", .{fn_name}) catch return Error.OutOfMemory;
        sw.writeAll(params_aw.written()) catch return Error.OutOfMemory;
        sw.writeAll(") {\n") catch return Error.OutOfMemory;
        sw.writeAll(desc.source) catch return Error.OutOfMemory;
        sw.writeAll("\n}\n") catch return Error.OutOfMemory;

        sw.print("template [[host_name(\"{s}\")]] [[kernel]] void {s}_impl<", .{ fn_name, fn_name }) catch return Error.OutOfMemory;
        for (template_args, 0..) |ta, ti| {
            if (ti > 0) sw.writeAll(", ") catch return Error.OutOfMemory;
            switch (ta.value) {
                .int => |v| sw.print("{d}", .{v}) catch return Error.OutOfMemory,
                .bool_ => |b| sw.writeAll(if (b) "true" else "false") catch return Error.OutOfMemory,
                .dtype => |dt| sw.writeAll(dt.mslName()) catch return Error.OutOfMemory,
            }
        }
        sw.writeAll(">(\n") catch return Error.OutOfMemory;
        sw.writeAll(inst_params_aw.written()) catch return Error.OutOfMemory;
        sw.writeAll(");\n") catch return Error.OutOfMemory;
    } else {
        sw.print("[[kernel]] void {s}(\n", .{fn_name}) catch return Error.OutOfMemory;
        sw.writeAll(params_aw.written()) catch return Error.OutOfMemory;
        sw.writeAll(") {\n") catch return Error.OutOfMemory;
        sw.writeAll(desc.source) catch return Error.OutOfMemory;
        sw.writeAll("\n}\n") catch return Error.OutOfMemory;
    }

    const fn_name_z = allocator.dupeSentinel(u8, fn_name, 0) catch return Error.OutOfMemory;
    errdefer allocator.free(fn_name_z);
    const source_owned = src_aw.toOwnedSlice() catch return Error.OutOfMemory;

    return .{
        .fn_name_z = fn_name_z,
        .source = source_owned,
        .shape_infos = shape_infos,
    };
}

/// Compile (with caching) and encode a `KernelDesc` directly onto `enc`, optionally
/// pre-filling outputs with `init_value` (matches MLX `set_init_value(c, val)`).
pub fn dispatchWithInit(
    allocator: std.mem.Allocator,
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    desc: KernelDesc,
    inputs: []const Tensor,
    outputs: []const Tensor,
    template_args: []const TemplateBinding,
    grid_threads: [3]u32,
    tg_threads: [3]u32,
    init_value: ?f32,
) Error!void {
    if (init_value) |iv| {
        for (outputs) |out_t| {
            try ops_mod.fillAny(dev, cache, enc, out_t, iv);
        }
        enc.memoryBarrierBuffers();
    }

    var gen = try generateSource(allocator, desc, inputs, outputs, template_args);
    defer gen.deinit(allocator);

    const pso: Pipeline = try cache.getOrCompile(dev, gen.source, gen.fn_name_z, desc.math_mode);
    enc.setPipeline(pso);

    var slot: u32 = 0;
    for (inputs, 0..) |in_t, i| {
        try enc.setTensor(in_t, slot);
        slot += 1;
        if (in_t.ndim > 0) {
            if (gen.shape_infos[i].has_shape) {
                try enc.setBytes(@ptrCast(&in_t.shape[0]), @as(usize, in_t.ndim) * @sizeOf(i32), slot);
                slot += 1;
            }
            if (gen.shape_infos[i].has_strides) {
                try enc.setBytes(@ptrCast(&in_t.strides[0]), @as(usize, in_t.ndim) * @sizeOf(i64), slot);
                slot += 1;
            }
            if (gen.shape_infos[i].has_ndim) {
                const nd: i32 = @intCast(in_t.ndim);
                try enc.setValue(i32, &nd, slot);
                slot += 1;
            }
        }
    }
    for (outputs) |out_t| {
        try enc.setTensor(out_t, slot);
        slot += 1;
    }

    try enc.dispatchThreads(grid_threads, tg_threads);
}

pub fn dispatch(
    allocator: std.mem.Allocator,
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    desc: KernelDesc,
    inputs: []const Tensor,
    outputs: []const Tensor,
    template_args: []const TemplateBinding,
    grid_threads: [3]u32,
    tg_threads: [3]u32,
) Error!void {
    return dispatchWithInit(allocator, dev, cache, enc, desc, inputs, outputs, template_args, grid_threads, tg_threads, null);
}
