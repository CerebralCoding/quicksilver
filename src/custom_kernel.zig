//! 100% MLX `metal_kernel`-compatible CustomKernel wrapper generator & direct Metal dispatcher.
//!
//! Allows every existing TurboNAX (`.metal` + `mpp.metal` NAX) and `qwen4_hint8` custom kernel
//! body to compile and execute directly on Quicksilver's `MTLComputeCommandEncoder` with ZERO
//! MSL edits and ZERO MLX dependency.

const std = @import("std");
const types = @import("types.zig");
const device = @import("device.zig");
const encoder = @import("encoder.zig");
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
    math_mode: MathMode = .fast,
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

fn containsConcat(haystack: []const u8, prefix: []const u8, suffix: []const u8) bool {
    if (prefix.len + suffix.len > haystack.len) return false;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, haystack, pos, prefix)) |idx| {
        const after = idx + prefix.len;
        if (after + suffix.len <= haystack.len and std.mem.eql(u8, haystack[after .. after + suffix.len], suffix)) {
            return true;
        }
        pos = idx + 1;
    }
    return false;
}

/// Generate the exact standalone MSL source & mangled kernel entry point for a `KernelDesc`
/// given concrete input/output tensors and template bindings.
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
            .has_shape = containsConcat(desc.source, iname, "_shape"),
            .has_strides = containsConcat(desc.source, iname, "_strides"),
            .has_ndim = containsConcat(desc.source, iname, "_ndim"),
        };
    }

    // Build deterministic mangled kernel name.
    var name_buf: std.ArrayListUnmanaged(u8) = .{};
    defer name_buf.deinit(allocator);
    const nw = name_buf.writer(allocator);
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
    var src_buf: std.ArrayListUnmanaged(u8) = .{};
    errdefer src_buf.deinit(allocator);
    const sw = src_buf.writer(allocator);

    sw.writeAll(PRELUDE_MSL) catch return Error.OutOfMemory;
    sw.writeAll("\n") catch return Error.OutOfMemory;
    if (desc.header.len > 0) {
        sw.writeAll(desc.header) catch return Error.OutOfMemory;
        sw.writeAll("\n") catch return Error.OutOfMemory;
    }

    // Emit template constants / typedefs directly inside a clean kernel wrapper.
    // Using `using T = ...;` / `constexpr ...;` at file scope avoids Metal [[host_name]] quirks
    // while keeping 100% identical semantics to MLX's `template <...>` instantiation!
    for (template_args) |ta| {
        switch (ta.value) {
            .int => |v| sw.print("constant constexpr int {s} = {d};\n", .{ ta.name, v }) catch return Error.OutOfMemory,
            .bool_ => |b| sw.print("constant constexpr bool {s} = {s};\n", .{ ta.name, if (b) "true" else "false" }) catch return Error.OutOfMemory,
            .dtype => |dt| sw.print("using {s} = {s};\n", .{ ta.name, dt.mslName() }) catch return Error.OutOfMemory,
        }
    }

    sw.print("[[kernel]] void {s}(\n", .{name_buf.items}) catch return Error.OutOfMemory;

    // Collect used Metal attributes.
    var used_attrs: [METAL_ATTRIBUTES.len]usize = undefined;
    var n_attrs: usize = 0;
    for (METAL_ATTRIBUTES, 0..) |attr, idx| {
        if (std.mem.indexOf(u8, desc.source, attr.name) != null) {
            used_attrs[n_attrs] = idx;
            n_attrs += 1;
        }
    }

    var buf_idx: u32 = 0;
    // Inputs.
    for (inputs, 0..) |in_t, i| {
        const iname = desc.input_names[i];
        const loc = if (in_t.elemCount() < MAX_CONSTANT_ARRAY_SIZE) "constant" else "device";
        const ref_ch: []const u8 = if (in_t.ndim == 0) "&" else "*";
        sw.print("  const {s} {s}{s} {s} [[buffer({d})]],\n", .{
            loc,
            in_t.dtype.mslName(),
            ref_ch,
            iname,
            buf_idx,
        }) catch return Error.OutOfMemory;
        buf_idx += 1;
        if (in_t.ndim > 0) {
            if (shape_infos[i].has_shape) {
                sw.print("  const constant int* {s}_shape [[buffer({d})]],\n", .{ iname, buf_idx }) catch return Error.OutOfMemory;
                buf_idx += 1;
            }
            if (shape_infos[i].has_strides) {
                sw.print("  const constant int64_t* {s}_strides [[buffer({d})]],\n", .{ iname, buf_idx }) catch return Error.OutOfMemory;
                buf_idx += 1;
            }
            if (shape_infos[i].has_ndim) {
                sw.print("  const constant int& {s}_ndim [[buffer({d})]],\n", .{ iname, buf_idx }) catch return Error.OutOfMemory;
                buf_idx += 1;
            }
        }
    }

    // Outputs.
    for (outputs, 0..) |out_t, i| {
        const oname = desc.output_names[i];
        if (desc.atomic_outputs) {
            sw.print("  device atomic<{s}>* {s} [[buffer({d})]]", .{
                out_t.dtype.mslName(),
                oname,
                buf_idx,
            }) catch return Error.OutOfMemory;
        } else {
            sw.print("  device {s}* {s} [[buffer({d})]]", .{
                out_t.dtype.mslName(),
                oname,
                buf_idx,
            }) catch return Error.OutOfMemory;
        }
        buf_idx += 1;
        if (i + 1 < outputs.len or n_attrs > 0) {
            sw.writeAll(",\n") catch return Error.OutOfMemory;
        } else {
            sw.writeAll(") {\n") catch return Error.OutOfMemory;
        }
    }

    if (buf_idx > types.MAX_METAL_BUFFERS) {
        return Error.BufferSlotOverflow;
    }

    // Attributes.
    for (used_attrs[0..n_attrs], 0..) |attr_idx, i| {
        const attr = METAL_ATTRIBUTES[attr_idx];
        sw.print("  {s} {s} [[{s}]]", .{ attr.msl_type, attr.name, attr.name }) catch return Error.OutOfMemory;
        if (i + 1 < n_attrs) {
            sw.writeAll(",\n") catch return Error.OutOfMemory;
        } else {
            sw.writeAll(") {\n") catch return Error.OutOfMemory;
        }
    }

    sw.writeAll(desc.source) catch return Error.OutOfMemory;
    sw.writeAll("\n}\n") catch return Error.OutOfMemory;

    const fn_name_z = allocator.dupeZ(u8, name_buf.items) catch return Error.OutOfMemory;
    errdefer allocator.free(fn_name_z);
    const source_owned = src_buf.toOwnedSlice(allocator) catch return Error.OutOfMemory;

    return .{
        .fn_name_z = fn_name_z,
        .source = source_owned,
        .shape_infos = shape_infos,
    };
}

/// Compile (with caching) and encode a `KernelDesc` directly onto `enc`.
/// Uses `dispatchThreads` (exact MLX `CustomKernel` grid/threadgroup convention).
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
