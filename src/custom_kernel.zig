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
    /// Matches Stock MLX `CompileOptions{ MathMode::Safe }` (`MTLMathModeSafe`) so custom Metal
    /// kernels compile with IEEE-safe math by default; `mlx_fast_metal_kernel_apply` overrides
    /// to `.fast` under `MathOrder.fast_lossless` and `.precise` under `MathOrder.mlx`.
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
    computeShapeInfosWithHeader(desc.header, desc.source, desc.input_names, shape_infos);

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

/// Precompute `_shape`/`_strides`/`_ndim` usage flags once per kernel definition,
/// scanning ONLY active, non-comment preprocessor branches (`#if`/`#ifdef`/`#ifndef`/`#elif`/`#else`/`#endif`)
/// seeded with macros from `header` + `source` (and conservatively scanning both branches on unknown macros).
/// Prevents inactive `#if` branches in multi-kernel `.metal` files (e.g. `QSA_KERNEL == 37` with
/// `#define QSA_TREE_BATCH_NO_STRIDES 1` at 29 inputs + 2 outputs = 31 Metal buffers) from adding
/// phantom `_shape`/`_strides`/`_ndim` buffer slots that trigger `Error.BufferSlotOverflow`.
fn seedPreludeMacros(macros: *MacroTable) void {
    // Pre-seed macros always defined by `PRELUDE_MSL` (`metal/qs_prelude.h`).
    macros.define("METAL_FUNC", null);
    macros.define("MLX_MTL_PRAGMA_UNROLL", null);
}

fn isBuiltinCompilerMacro(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "__");
}

pub fn computeShapeInfosWithHeader(
    header: []const u8,
    source: []const u8,
    input_names: []const []const u8,
    out: []ShapeInfo,
) void {
    const n = @min(input_names.len, out.len);
    for (out[0..n]) |*si| si.* = .{};
    var macros: MacroTable = .{};
    seedPreludeMacros(&macros);
    if (header.len > 0) {
        // Header runs at file scope: collect macros and scan active `#define` RHS (which may expand
        // inside the kernel body), but do NOT match file-scope helper locals/params like `Q_strides`.
        _ = scanSourceActive(header, input_names[0..n], &macros, true, false, out[0..n], false);
    }
    _ = scanSourceActive(source, input_names[0..n], &macros, true, false, out[0..n], true);
}

/// Precompute `_shape`/`_strides`/`_ndim` usage flags once per kernel definition (no separate header).
pub fn computeShapeInfos(source: []const u8, input_names: []const []const u8, out: []ShapeInfo) void {
    computeShapeInfosWithHeader("", source, input_names, out);
}

/// Infer which input tensor slots may be mutated in place by a custom Metal kernel.
/// Bit `i` is 1 if input `i` must be bound read-write (`setTensor`), or 0 if strictly
/// read-only (`setTensorReadOnly`) for concurrent `ReplayGraph` overlap.
fn isIdentByte(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '_';
}

fn isIdentStart(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '_';
}

const MacroEntry = struct {
    name: []const u8 = "",
    defined: bool = false,
    int_val: ?i64 = null,
};

const MacroTable = struct {
    const MAX_MACROS: usize = 256;
    entries: [MAX_MACROS]MacroEntry = @splat(.{}),
    len: usize = 0,
    overflowed: bool = false,

    fn define(self: *MacroTable, name: []const u8, val: ?i64) void {
        for (self.entries[0..self.len]) |*e| {
            if (std.mem.eql(u8, e.name, name)) {
                e.defined = true;
                e.int_val = val;
                return;
            }
        }
        if (self.len < MAX_MACROS) {
            self.entries[self.len] = .{ .name = name, .defined = true, .int_val = val };
            self.len += 1;
        } else {
            self.overflowed = true;
        }
    }

    fn undef(self: *MacroTable, name: []const u8) void {
        for (self.entries[0..self.len]) |*e| {
            if (std.mem.eql(u8, e.name, name)) {
                e.defined = false;
                e.int_val = null;
                return;
            }
        }
    }

    fn lookup(self: *const MacroTable, name: []const u8) ?MacroEntry {
        for (self.entries[0..self.len]) |e| {
            if (e.defined and std.mem.eql(u8, e.name, name)) return e;
        }
        return null;
    }
};

/// Stack-only recursive-descent C-preprocessor integer expression evaluator (`#if` / `#elif` / `#define`).
/// Returns `null` whenever an expression depends on an unknown/non-integer macro so callers
/// stay 100% conservative (zero false negatives).
const PpExprParser = struct {
    s: []const u8,
    pos: usize = 0,
    macros: *const MacroTable,
    unknown_is_zero: bool,

    fn skipWs(self: *PpExprParser) void {
        while (self.pos < self.s.len) {
            const c = self.s[self.pos];
            if (c == ' ' or c == '\t' or c == '\r' or c == '\n' or c == '\\') {
                self.pos += 1;
            } else if (self.pos + 1 < self.s.len and c == '/' and self.s[self.pos + 1] == '/') {
                self.pos = self.s.len;
            } else if (self.pos + 1 < self.s.len and c == '/' and self.s[self.pos + 1] == '*') {
                self.pos += 2;
                while (self.pos + 1 < self.s.len and !(self.s[self.pos] == '*' and self.s[self.pos + 1] == '/')) {
                    self.pos += 1;
                }
                if (self.pos + 1 < self.s.len) self.pos += 2 else self.pos = self.s.len;
            } else {
                break;
            }
        }
    }

    fn match2(self: *PpExprParser, a: u8, b: u8) bool {
        self.skipWs();
        if (self.pos + 1 < self.s.len and self.s[self.pos] == a and self.s[self.pos + 1] == b) {
            self.pos += 2;
            return true;
        }
        return false;
    }

    fn match1Not(self: *PpExprParser, a: u8, not_next: u8) bool {
        self.skipWs();
        if (self.pos < self.s.len and self.s[self.pos] == a) {
            if (self.pos + 1 < self.s.len and self.s[self.pos + 1] == not_next) return false;
            self.pos += 1;
            return true;
        }
        return false;
    }

    fn eval(self: *PpExprParser) ?i64 {
        const res = self.parseOr();
        self.skipWs();
        if (self.pos < self.s.len) return null;
        return res;
    }

    fn parseOr(self: *PpExprParser) ?i64 {
        var lhs = self.parseAnd();
        while (self.match2('|', '|')) {
            const rhs = self.parseAnd();
            if (lhs) |lv| {
                if (lv != 0) {
                    lhs = 1;
                } else if (rhs) |rv| {
                    lhs = if (rv != 0) 1 else 0;
                } else {
                    lhs = null;
                }
            } else if (rhs) |rv| {
                lhs = if (rv != 0) 1 else null;
            } else {
                lhs = null;
            }
        }
        return lhs;
    }

    fn parseAnd(self: *PpExprParser) ?i64 {
        var lhs = self.parseBitOr();
        while (self.match2('&', '&')) {
            const rhs = self.parseBitOr();
            if (lhs) |lv| {
                if (lv == 0) {
                    lhs = 0;
                } else if (rhs) |rv| {
                    lhs = if (rv != 0) 1 else 0;
                } else {
                    lhs = null;
                }
            } else if (rhs) |rv| {
                lhs = if (rv == 0) 0 else null;
            } else {
                lhs = null;
            }
        }
        return lhs;
    }

    fn parseBitOr(self: *PpExprParser) ?i64 {
        var lhs = self.parseBitXor();
        while (self.match1Not('|', '|')) {
            const rhs = self.parseBitXor();
            lhs = if (lhs != null and rhs != null) (lhs.? | rhs.?) else null;
        }
        return lhs;
    }

    fn parseBitXor(self: *PpExprParser) ?i64 {
        var lhs = self.parseBitAnd();
        while (self.match1Not('^', '=')) {
            const rhs = self.parseBitAnd();
            lhs = if (lhs != null and rhs != null) (lhs.? ^ rhs.?) else null;
        }
        return lhs;
    }

    fn parseBitAnd(self: *PpExprParser) ?i64 {
        var lhs = self.parseEq();
        while (self.match1Not('&', '&')) {
            const rhs = self.parseEq();
            lhs = if (lhs != null and rhs != null) (lhs.? & rhs.?) else null;
        }
        return lhs;
    }

    fn parseEq(self: *PpExprParser) ?i64 {
        var lhs = self.parseRel();
        while (true) {
            if (self.match2('=', '=')) {
                const rhs = self.parseRel();
                lhs = if (lhs != null and rhs != null) @as(i64, @intFromBool(lhs.? == rhs.?)) else null;
            } else if (self.match2('!', '=')) {
                const rhs = self.parseRel();
                lhs = if (lhs != null and rhs != null) @as(i64, @intFromBool(lhs.? != rhs.?)) else null;
            } else break;
        }
        return lhs;
    }

    fn parseRel(self: *PpExprParser) ?i64 {
        var lhs = self.parseShift();
        while (true) {
            if (self.match2('<', '=')) {
                const rhs = self.parseShift();
                lhs = if (lhs != null and rhs != null) @as(i64, @intFromBool(lhs.? <= rhs.?)) else null;
            } else if (self.match2('>', '=')) {
                const rhs = self.parseShift();
                lhs = if (lhs != null and rhs != null) @as(i64, @intFromBool(lhs.? >= rhs.?)) else null;
            } else if (self.match1Not('<', '<')) {
                const rhs = self.parseShift();
                lhs = if (lhs != null and rhs != null) @as(i64, @intFromBool(lhs.? < rhs.?)) else null;
            } else if (self.match1Not('>', '>')) {
                const rhs = self.parseShift();
                lhs = if (lhs != null and rhs != null) @as(i64, @intFromBool(lhs.? > rhs.?)) else null;
            } else break;
        }
        return lhs;
    }

    fn parseShift(self: *PpExprParser) ?i64 {
        var lhs = self.parseAdd();
        while (true) {
            if (self.match2('<', '<')) {
                const rhs = self.parseAdd();
                lhs = if (lhs != null and rhs != null and rhs.? >= 0 and rhs.? < 63)
                    (lhs.? << @as(u6, @intCast(rhs.?)))
                else
                    null;
            } else if (self.match2('>', '>')) {
                const rhs = self.parseAdd();
                lhs = if (lhs != null and rhs != null and rhs.? >= 0 and rhs.? < 63)
                    (lhs.? >> @as(u6, @intCast(rhs.?)))
                else
                    null;
            } else break;
        }
        return lhs;
    }

    fn parseAdd(self: *PpExprParser) ?i64 {
        var lhs = self.parseMul();
        while (true) {
            self.skipWs();
            if (self.pos < self.s.len and self.s[self.pos] == '+') {
                self.pos += 1;
                const rhs = self.parseMul();
                lhs = if (lhs != null and rhs != null) (lhs.? +% rhs.?) else null;
            } else if (self.pos < self.s.len and self.s[self.pos] == '-') {
                self.pos += 1;
                const rhs = self.parseMul();
                lhs = if (lhs != null and rhs != null) (lhs.? -% rhs.?) else null;
            } else break;
        }
        return lhs;
    }

    fn parseMul(self: *PpExprParser) ?i64 {
        var lhs = self.parseUnary();
        while (true) {
            self.skipWs();
            if (self.pos < self.s.len and self.s[self.pos] == '*') {
                self.pos += 1;
                const rhs = self.parseUnary();
                lhs = if (lhs != null and rhs != null) (lhs.? *% rhs.?) else null;
            } else if (self.pos < self.s.len and self.s[self.pos] == '/' and
                !(self.pos + 1 < self.s.len and (self.s[self.pos + 1] == '/' or self.s[self.pos + 1] == '*')))
            {
                self.pos += 1;
                const rhs = self.parseUnary();
                lhs = if (lhs != null and rhs != null and rhs.? != 0) @divTrunc(lhs.?, rhs.?) else null;
            } else if (self.pos < self.s.len and self.s[self.pos] == '%') {
                self.pos += 1;
                const rhs = self.parseUnary();
                lhs = if (lhs != null and rhs != null and rhs.? != 0) @rem(lhs.?, rhs.?) else null;
            } else break;
        }
        return lhs;
    }

    fn parseUnary(self: *PpExprParser) ?i64 {
        self.skipWs();
        if (self.pos >= self.s.len) return null;
        const c = self.s[self.pos];
        if (c == '!' and !(self.pos + 1 < self.s.len and self.s[self.pos + 1] == '=')) {
            self.pos += 1;
            const v = self.parseUnary() orelse return null;
            return if (v == 0) 1 else 0;
        }
        if (c == '~') {
            self.pos += 1;
            const v = self.parseUnary() orelse return null;
            return ~v;
        }
        if (c == '+') {
            self.pos += 1;
            return self.parseUnary();
        }
        if (c == '-') {
            self.pos += 1;
            const v = self.parseUnary() orelse return null;
            return -%v;
        }
        return self.parsePrimary();
    }

    fn parsePrimary(self: *PpExprParser) ?i64 {
        self.skipWs();
        if (self.pos >= self.s.len) return null;
        const c = self.s[self.pos];
        if (c == '(') {
            self.pos += 1;
            const v = self.parseOr();
            self.skipWs();
            if (self.pos < self.s.len and self.s[self.pos] == ')') {
                self.pos += 1;
                return v;
            }
            return null;
        }
        if (c >= '0' and c <= '9') {
            var base: u8 = 10;
            if (c == '0' and self.pos + 1 < self.s.len and (self.s[self.pos + 1] == 'x' or self.s[self.pos + 1] == 'X')) {
                base = 16;
                self.pos += 2;
            }
            const start = self.pos;
            while (self.pos < self.s.len) {
                const ch = self.s[self.pos];
                const ok = (ch >= '0' and ch <= '9') or
                    (base == 16 and ((ch >= 'a' and ch <= 'f') or (ch >= 'A' and ch <= 'F')));
                if (!ok) break;
                self.pos += 1;
            }
            const digits = self.s[start..self.pos];
            // Skip integer suffixes like u/U/l/L.
            while (self.pos < self.s.len and (self.s[self.pos] == 'u' or self.s[self.pos] == 'U' or self.s[self.pos] == 'l' or self.s[self.pos] == 'L')) {
                self.pos += 1;
            }
            if (digits.len == 0) return null;
            return std.fmt.parseInt(i64, digits, base) catch null;
        }
        if (isIdentStart(c)) {
            const start = self.pos;
            while (self.pos < self.s.len and isIdentByte(self.s[self.pos])) : (self.pos += 1) {}
            const ident = self.s[start..self.pos];
            if (std.mem.eql(u8, ident, "defined")) {
                self.skipWs();
                const has_paren = (self.pos < self.s.len and self.s[self.pos] == '(');
                if (has_paren) {
                    self.pos += 1;
                    self.skipWs();
                }
                const ns = self.pos;
                while (self.pos < self.s.len and isIdentByte(self.s[self.pos])) : (self.pos += 1) {}
                const nm = self.s[ns..self.pos];
                if (has_paren) {
                    self.skipWs();
                    if (self.pos < self.s.len and self.s[self.pos] == ')') self.pos += 1 else return null;
                }
                if (nm.len == 0) return null;
                if (self.macros.lookup(nm) != null) return 1;
                if (self.macros.overflowed or isBuiltinCompilerMacro(nm)) return null;
                return if (self.unknown_is_zero) 0 else null;
            }
            if (std.mem.eql(u8, ident, "true")) return 1;
            if (std.mem.eql(u8, ident, "false")) return 0;
            if (self.macros.lookup(ident)) |e| return e.int_val;
            if (self.macros.overflowed or isBuiltinCompilerMacro(ident)) return null;
            return if (self.unknown_is_zero) 0 else null;
        }
        return null;
    }
};

fn evalPpExpr(expr: []const u8, macros: *const MacroTable, unknown_is_zero: bool) ?i64 {
    var p: PpExprParser = .{ .s = expr, .macros = macros, .unknown_is_zero = unknown_is_zero };
    return p.eval();
}

const PpFrame = struct {
    parent_active: bool = true,
    branch_active: bool = true,
    taken_known: bool = false,
    uncertain: bool = false,
};

const ScanResult = struct {
    mask: u32 = 0,
    saw_inplace_state: bool = false,
    saw_inplace_ident: bool = false,
};

/// Returns true if `slice` contains a plain assignment `=` (not `==`, `!=`, `<=`, `>=`) outside comments.
fn sliceHasAssignment(slice: []const u8) bool {
    var i: usize = 0;
    var in_blk = false;
    while (i < slice.len) {
        if (in_blk) {
            if (i + 1 < slice.len and slice[i] == '*' and slice[i + 1] == '/') {
                in_blk = false;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if (i + 1 < slice.len and slice[i] == '/' and slice[i + 1] == '/') {
            while (i < slice.len and slice[i] != '\n') : (i += 1) {}
            continue;
        }
        if (i + 1 < slice.len and slice[i] == '/' and slice[i + 1] == '*') {
            in_blk = true;
            i += 2;
            continue;
        }
        if (slice[i] == '=') {
            const prev = if (i > 0) slice[i - 1] else 0;
            const next = if (i + 1 < slice.len) slice[i + 1] else 0;
            if (next != '=' and prev != '=' and prev != '!' and prev != '<' and prev != '>') {
                return true;
            }
        }
        i += 1;
    }
    return false;
}

/// Checks if `haystack` contains `needle` outside comments, optionally requiring a non-ident char before it.
fn sliceContainsCodeToken(haystack: []const u8, needle: []const u8, require_leading_boundary: bool) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    var i: usize = 0;
    var in_blk = false;
    while (i + needle.len <= haystack.len) {
        if (in_blk) {
            if (i + 1 < haystack.len and haystack[i] == '*' and haystack[i + 1] == '/') {
                in_blk = false;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if (i + 1 < haystack.len and haystack[i] == '/' and haystack[i + 1] == '/') {
            while (i < haystack.len and haystack[i] != '\n') : (i += 1) {}
            continue;
        }
        if (i + 1 < haystack.len and haystack[i] == '/' and haystack[i + 1] == '*') {
            in_blk = true;
            i += 2;
            continue;
        }
        if (std.mem.eql(u8, haystack[i .. i + needle.len], needle)) {
            if (!require_leading_boundary or i == 0 or !isIdentByte(haystack[i - 1])) {
                return true;
            }
        }
        i += 1;
    }
    return false;
}

fn skipQuotedLiteral(s: []const u8, start: usize) usize {
    const quote = s[start];
    var i = start + 1;
    while (i < s.len) {
        if (s[i] == '\\' and i + 1 < s.len) {
            i += 2;
            continue;
        }
        if (s[i] == quote) return i + 1;
        i += 1;
    }
    return s.len;
}

/// Scan `src` for non-const `(device T*)<ident>` pointer casts in active, non-comment code outside
/// Metal 4 `tensor<...>` / typedef'd tensor view constructors and `decltype(...)`, setting bit `i`
/// ONLY for matching `input_names[i]`. Respects `#if`/`#elif`/`#else`/`#endif` directives using
/// `macros` populated from `header` + `src`, while falling back conservatively on unknown macros.
fn scanSourceActive(
    src: []const u8,
    input_names: []const []const u8,
    macros: *MacroTable,
    unknown_is_zero: bool,
    do_cast_scan: bool,
    shape_infos: ?[]ShapeInfo,
    shape_scan_code: bool,
) ScanResult {
    var out: ScanResult = .{};
    var stack: [64]PpFrame = @splat(.{});
    var depth: usize = 0;
    var in_blk = false;

    var line_start: usize = 0;
    while (line_start < src.len) {
        var line_nl = std.mem.indexOfScalarPos(u8, src, line_start, '\n') orelse src.len;
        var line_end = if (line_nl < src.len) line_nl + 1 else src.len;
        var line = src[line_start..line_nl];
        const cur_active = (depth == 0) or stack[depth - 1].branch_active;

        // Check whether this line starts a preprocessor directive (outside a block comment).
        var is_directive = false;
        if (!in_blk) {
            var p: usize = 0;
            while (p < line.len and (line[p] == ' ' or line[p] == '\t' or line[p] == '\r')) : (p += 1) {}
            if (p < line.len and line[p] == '#') {
                is_directive = true;
                // Splice backslash-continued physical lines (`\` immediately before `\n` or `\r\n`)
                // into a single logical preprocessor directive line (C/MSL translation phase 2).
                while (line_nl < src.len) {
                    var last = line_nl;
                    while (last > line_start and src[last - 1] == '\r') : (last -= 1) {}
                    if (last > line_start and src[last - 1] == '\\') {
                        const next_nl = std.mem.indexOfScalarPos(u8, src, line_end, '\n') orelse src.len;
                        line_nl = next_nl;
                        line_end = if (next_nl < src.len) next_nl + 1 else src.len;
                    } else break;
                }
                line = src[line_start..line_nl];
                // Advance block comment state across this directive line (normally unchanged unless /* ... */ opens).
                var ci = p + 1;
                while (ci < line.len) {
                    if (in_blk) {
                        if (ci + 1 < line.len and line[ci] == '*' and line[ci + 1] == '/') {
                            in_blk = false;
                            ci += 2;
                        } else ci += 1;
                    } else if (line[ci] == '"' or line[ci] == '\'') {
                        ci = skipQuotedLiteral(line, ci);
                    } else if (ci + 1 < line.len and line[ci] == '/' and line[ci + 1] == '/') {
                        break;
                    } else if (ci + 1 < line.len and line[ci] == '/' and line[ci + 1] == '*') {
                        in_blk = true;
                        ci += 2;
                    } else {
                        ci += 1;
                    }
                }

                // Parse directive keyword and rest of line.
                var kw_s = p + 1;
                while (kw_s < line.len and (line[kw_s] == ' ' or line[kw_s] == '\t')) : (kw_s += 1) {}
                var kw_e = kw_s;
                while (kw_e < line.len and isIdentByte(line[kw_e])) : (kw_e += 1) {}
                const kw = line[kw_s..kw_e];
                var rest = line[kw_e..];
                while (rest.len > 0 and (rest[0] == ' ' or rest[0] == '\t')) rest = rest[1..];
                // Trim trailing CR/spaces.
                while (rest.len > 0 and (rest[rest.len - 1] == ' ' or rest[rest.len - 1] == '\t' or rest[rest.len - 1] == '\r')) {
                    rest = rest[0 .. rest.len - 1];
                }

                if (std.mem.eql(u8, kw, "if")) {
                    if (depth < stack.len) {
                        if (!cur_active) {
                            stack[depth] = .{ .parent_active = false, .branch_active = false, .taken_known = true, .uncertain = false };
                        } else if (evalPpExpr(rest, macros, unknown_is_zero)) |v| {
                            const take = (v != 0);
                            stack[depth] = .{ .parent_active = true, .branch_active = take, .taken_known = take, .uncertain = false };
                        } else {
                            stack[depth] = .{ .parent_active = true, .branch_active = true, .taken_known = false, .uncertain = true };
                        }
                        depth += 1;
                    }
                } else if (std.mem.eql(u8, kw, "ifdef") or std.mem.eql(u8, kw, "ifndef")) {
                    const is_ifdef = std.mem.eql(u8, kw, "ifdef");
                    var ne: usize = 0;
                    while (ne < rest.len and isIdentByte(rest[ne])) : (ne += 1) {}
                    const mname = rest[0..ne];
                    if (depth < stack.len) {
                        if (!cur_active) {
                            stack[depth] = .{ .parent_active = false, .branch_active = false, .taken_known = true, .uncertain = false };
                        } else if (macros.lookup(mname) != null) {
                            stack[depth] = .{ .parent_active = true, .branch_active = is_ifdef, .taken_known = is_ifdef, .uncertain = false };
                        } else if (unknown_is_zero and !macros.overflowed and !isBuiltinCompilerMacro(mname)) {
                            const take = !is_ifdef;
                            stack[depth] = .{ .parent_active = true, .branch_active = take, .taken_known = take, .uncertain = false };
                        } else {
                            stack[depth] = .{ .parent_active = true, .branch_active = true, .taken_known = false, .uncertain = true };
                        }
                        depth += 1;
                    }
                } else if (std.mem.eql(u8, kw, "elif")) {
                    if (depth > 0) {
                        const f = &stack[depth - 1];
                        if (!f.parent_active or f.taken_known) {
                            f.branch_active = false;
                        } else if (evalPpExpr(rest, macros, unknown_is_zero)) |v| {
                            if (v != 0) {
                                f.branch_active = true;
                                f.taken_known = true;
                            } else {
                                f.branch_active = false;
                            }
                        } else {
                            f.branch_active = true;
                            f.uncertain = true;
                        }
                    }
                } else if (std.mem.eql(u8, kw, "else")) {
                    if (depth > 0) {
                        const f = &stack[depth - 1];
                        if (!f.parent_active or f.taken_known) {
                            f.branch_active = false;
                        } else {
                            f.branch_active = true;
                            f.taken_known = true;
                        }
                    }
                } else if (std.mem.eql(u8, kw, "endif")) {
                    if (depth > 0) depth -= 1;
                } else if (std.mem.eql(u8, kw, "define") and cur_active) {
                    var ne: usize = 0;
                    while (ne < rest.len and isIdentByte(rest[ne])) : (ne += 1) {}
                    const mname = rest[0..ne];
                    const is_func_macro = (ne < rest.len and rest[ne] == '(');
                    // Scan active `#define` RHS for `<iname>_shape`/`_strides`/`_ndim` references
                    // (e.g. `#define TNX_M2_ROW_LIM (int(ORDER_shape[0]) / TOPK)`).
                    if (shape_infos) |sis| {
                        var di: usize = ne;
                        var d_blk = false;
                        while (di < rest.len) {
                            if (d_blk) {
                                if (di + 1 < rest.len and rest[di] == '*' and rest[di + 1] == '/') {
                                    d_blk = false;
                                    di += 2;
                                } else di += 1;
                                continue;
                            }
                            if (rest[di] == '"' or rest[di] == '\'') {
                                di = skipQuotedLiteral(rest, di);
                                continue;
                            }
                            if (di + 1 < rest.len and rest[di] == '/' and rest[di + 1] == '/') break;
                            if (di + 1 < rest.len and rest[di] == '/' and rest[di + 1] == '*') {
                                d_blk = true;
                                di += 2;
                                continue;
                            }
                            if (isIdentStart(rest[di])) {
                                const ds = di;
                                while (di < rest.len and isIdentByte(rest[di])) : (di += 1) {}
                                const dtok = rest[ds..di];
                                if (std.mem.endsWith(u8, dtok, "_shape")) {
                                    const base = dtok[0 .. dtok.len - "_shape".len];
                                    for (input_names, 0..) |in_nm, ii| {
                                        if (ii < sis.len and std.mem.eql(u8, base, in_nm)) sis[ii].has_shape = true;
                                    }
                                } else if (std.mem.endsWith(u8, dtok, "_strides")) {
                                    const base = dtok[0 .. dtok.len - "_strides".len];
                                    for (input_names, 0..) |in_nm, ii| {
                                        if (ii < sis.len and std.mem.eql(u8, base, in_nm)) sis[ii].has_strides = true;
                                    }
                                } else if (std.mem.endsWith(u8, dtok, "_ndim")) {
                                    const base = dtok[0 .. dtok.len - "_ndim".len];
                                    for (input_names, 0..) |in_nm, ii| {
                                        if (ii < sis.len and std.mem.eql(u8, base, in_nm)) sis[ii].has_ndim = true;
                                    }
                                }
                                continue;
                            }
                            di += 1;
                        }
                    }
                    if (mname.len > 0) {
                        if (is_func_macro) {
                            // Record function-like macros as defined (non-integer) so `#ifdef FOO`
                            // and `#if defined(FOO)` evaluate true instead of pruning active branches.
                            macros.define(mname, null);
                        } else {
                            var any_uncertain = false;
                            for (stack[0..depth]) |fr| {
                                if (fr.uncertain) {
                                    any_uncertain = true;
                                    break;
                                }
                            }
                            var val_slice = rest[ne..];
                            while (val_slice.len > 0 and (val_slice[0] == ' ' or val_slice[0] == '\t')) val_slice = val_slice[1..];
                            const val: ?i64 = if (any_uncertain)
                                null
                            else if (val_slice.len == 0)
                                1
                            else
                                evalPpExpr(val_slice, macros, unknown_is_zero);
                            macros.define(mname, val);
                        }
                    }
                } else if (std.mem.eql(u8, kw, "undef") and cur_active) {
                    var ne: usize = 0;
                    while (ne < rest.len and isIdentByte(rest[ne])) : (ne += 1) {}
                    if (ne > 0) macros.undef(rest[0..ne]);
                }
            }
        }

        if (!is_directive) {
            if (!cur_active or (!do_cast_scan and (!shape_scan_code or shape_infos == null))) {
                // Only maintain block-comment state across skipped lines.
                var ci: usize = 0;
                while (ci < line.len) {
                    if (in_blk) {
                        if (ci + 1 < line.len and line[ci] == '*' and line[ci + 1] == '/') {
                            in_blk = false;
                            ci += 2;
                        } else ci += 1;
                    } else if (line[ci] == '"' or line[ci] == '\'') {
                        ci = skipQuotedLiteral(line, ci);
                    } else if (ci + 1 < line.len and line[ci] == '/' and line[ci + 1] == '/') {
                        break;
                    } else if (ci + 1 < line.len and line[ci] == '/' and line[ci + 1] == '*') {
                        in_blk = true;
                        ci += 2;
                    } else {
                        ci += 1;
                    }
                }
            } else {
                // Scan active, non-comment code on this line.
                var ci: usize = 0;
                while (ci < line.len) {
                    if (in_blk) {
                        if (ci + 1 < line.len and line[ci] == '*' and line[ci + 1] == '/') {
                            in_blk = false;
                            ci += 2;
                        } else ci += 1;
                        continue;
                    }
                    if (line[ci] == '"' or line[ci] == '\'') {
                        ci = skipQuotedLiteral(line, ci);
                        continue;
                    }
                    if (ci + 1 < line.len and line[ci] == '/' and line[ci + 1] == '/') break;
                    if (ci + 1 < line.len and line[ci] == '/' and line[ci + 1] == '*') {
                        in_blk = true;
                        ci += 2;
                        continue;
                    }

                    const ch = line[ci];
                    if (isIdentStart(ch)) {
                        const is_s = ci;
                        while (ci < line.len and isIdentByte(line[ci])) : (ci += 1) {}
                        const tok = line[is_s..ci];
                        if (shape_scan_code) if (shape_infos) |sis| {
                            if (std.mem.endsWith(u8, tok, "_shape")) {
                                const base = tok[0 .. tok.len - "_shape".len];
                                for (input_names, 0..) |in_nm, ii| {
                                    if (ii < sis.len and std.mem.eql(u8, base, in_nm)) sis[ii].has_shape = true;
                                }
                            } else if (std.mem.endsWith(u8, tok, "_strides")) {
                                const base = tok[0 .. tok.len - "_strides".len];
                                for (input_names, 0..) |in_nm, ii| {
                                    if (ii < sis.len and std.mem.eql(u8, base, in_nm)) sis[ii].has_strides = true;
                                }
                            } else if (std.mem.endsWith(u8, tok, "_ndim")) {
                                const base = tok[0 .. tok.len - "_ndim".len];
                                for (input_names, 0..) |in_nm, ii| {
                                    if (ii < sis.len and std.mem.eql(u8, base, in_nm)) sis[ii].has_ndim = true;
                                }
                            }
                        };
                        if (!do_cast_scan) continue;
                        if (std.mem.eql(u8, tok, "const_cast")) {
                            out.mask = 0xFFFF_FFFF;
                            return out;
                        }
                        if (std.mem.eql(u8, tok, "reinterpret_cast")) {
                            var rp = line_start + ci;
                            while (rp < src.len and (src[rp] == ' ' or src[rp] == '\t' or src[rp] == '\r' or src[rp] == '\n')) : (rp += 1) {}
                            if (rp < src.len and src[rp] == '<') {
                                var angle_depth: usize = 1;
                                var rq = rp + 1;
                                const rlim = @min(src.len, rp + 256);
                                while (rq < rlim and angle_depth > 0) : (rq += 1) {
                                    if (src[rq] == '<') {
                                        angle_depth += 1;
                                    } else if (src[rq] == '>') {
                                        angle_depth -= 1;
                                    }
                                }
                                if (angle_depth == 0) {
                                    const rinner = src[rp + 1 .. rq - 1];
                                    if (containsIdentifier(rinner, "device") and !containsIdentifier(rinner, "const")) {
                                        out.mask = 0xFFFF_FFFF;
                                        return out;
                                    }
                                } else {
                                    out.mask = 0xFFFF_FFFF;
                                    return out;
                                }
                            }
                        }
                        if (std.mem.eql(u8, tok, "INPLACE_STATE")) {
                            out.saw_inplace_state = true;
                        } else if (std.mem.indexOf(u8, tok, "inplace") != null or std.mem.indexOf(u8, tok, "InPlace") != null) {
                            out.saw_inplace_ident = true;
                        }
                        continue;
                    }

                    if (do_cast_scan and ch == '(') {
                        // Match `(\s*device\s+<type>*)` pointer cast (including multi-line casts).
                        const abs_pos = line_start + ci;
                        var p = abs_pos + 1;
                        while (p < src.len and (src[p] == ' ' or src[p] == '\t' or src[p] == '\r' or src[p] == '\n')) : (p += 1) {}
                        if (p + 7 <= src.len and std.mem.eql(u8, src[p .. p + 6], "device") and
                            (src[p + 6] == ' ' or src[p + 6] == '\t' or src[p + 6] == '\r' or src[p + 6] == '\n'))
                        {
                            const type_start = p + 7;
                            const close_limit = @min(src.len, type_start + 256);
                            if (std.mem.indexOfScalarPos(u8, src[0..close_limit], type_start, ')')) |abs_close| {
                                const inner = src[type_start..abs_close];
                                // Ensure inner has no statement delimiters and ends with `*` (pointer cast, not fn param).
                                const bad_delim = (std.mem.indexOfAny(u8, inner, ";{}") != null);
                                var trim_end = inner.len;
                                while (trim_end > 0 and (inner[trim_end - 1] == ' ' or inner[trim_end - 1] == '\t' or inner[trim_end - 1] == '\r' or inner[trim_end - 1] == '\n')) : (trim_end -= 1) {}
                                const is_ptr_cast = !bad_delim and trim_end > 0 and inner[trim_end - 1] == '*';
                                const is_const_cast_type = containsIdentifier(inner, "const");
                                if (is_ptr_cast and !is_const_cast_type) {
                                    // Bound statement backward/forward to distinguish Metal 4 tensor view ctors
                                    // and `decltype(...)` from real device writes (`((device T*)in)[...] = ...`).
                                    const back_limit: usize = if (abs_pos > 512) abs_pos - 512 else 0;
                                    var stmt_start: usize = back_limit;
                                    var back = abs_pos;
                                    while (back > back_limit) {
                                        back -= 1;
                                        const bc = src[back];
                                        if (bc == ';' or bc == '{' or bc == '}') {
                                            stmt_start = back + 1;
                                            break;
                                        }
                                    }
                                    const fwd_limit: usize = @min(src.len, abs_close + 1 + 1024);
                                    var stmt_end: usize = fwd_limit;
                                    var fwd = abs_close + 1;
                                    while (fwd < fwd_limit) : (fwd += 1) {
                                        const fc = src[fwd];
                                        if (fc == ';' or fc == '{' or fc == '}') {
                                            stmt_end = fwd;
                                            break;
                                        }
                                    }
                                    const prefix = src[stmt_start..abs_pos];
                                    const suffix = src[abs_close + 1 .. stmt_end];
                                    const has_assign = sliceHasAssignment(suffix);
                                    const in_tensor_or_decltype = !has_assign and (sliceContainsCodeToken(prefix, "tensor<", true) or
                                        sliceContainsCodeToken(prefix, "tensor(", true) or
                                        sliceContainsCodeToken(prefix, "decltype(", true) or
                                        sliceContainsCodeToken(suffix, "dextents<", true) or
                                        sliceContainsCodeToken(suffix, "extents<", true) or
                                        sliceContainsCodeToken(suffix, "extents_t(", true) or
                                        sliceContainsCodeToken(suffix, "b_extents(", true) or
                                        sliceContainsCodeToken(suffix, "ext(", true) or
                                        sliceContainsCodeToken(suffix, "ext2(", true));
                                    if (!in_tensor_or_decltype) {
                                        // Scan all identifiers in the cast operand expression (skipping leading `&`/`(`,
                                        // stopping at enclosing `)` or top-level `=`/`,`/`;`).
                                        var j = abs_close + 1;
                                        var paren_depth: usize = 0;
                                        var bracket_depth: usize = 0;
                                        while (j < stmt_end) {
                                            const oc = src[j];
                                            if (oc == '/' and j + 1 < stmt_end and src[j + 1] == '/') {
                                                while (j < stmt_end and src[j] != '\n') : (j += 1) {}
                                                continue;
                                            }
                                            if (oc == '/' and j + 1 < stmt_end and src[j + 1] == '*') {
                                                j += 2;
                                                while (j + 1 < stmt_end and !(src[j] == '*' and src[j + 1] == '/')) : (j += 1) {}
                                                if (j + 1 < stmt_end) j += 2;
                                                continue;
                                            }
                                            if (oc == '(') {
                                                paren_depth += 1;
                                                j += 1;
                                                continue;
                                            }
                                            if (oc == ')') {
                                                if (paren_depth == 0) break;
                                                paren_depth -= 1;
                                                j += 1;
                                                continue;
                                            }
                                            if (oc == '[') {
                                                bracket_depth += 1;
                                                j += 1;
                                                continue;
                                            }
                                            if (oc == ']') {
                                                if (bracket_depth == 0) break;
                                                bracket_depth -= 1;
                                                j += 1;
                                                continue;
                                            }
                                            if (paren_depth == 0 and bracket_depth == 0 and (oc == '=' or oc == ',' or oc == ';')) {
                                                break;
                                            }
                                            if (isIdentStart(oc)) {
                                                const ks = j;
                                                while (j < stmt_end and isIdentByte(src[j])) : (j += 1) {}
                                                if (bracket_depth == 0) {
                                                    const ident = src[ks..j];
                                                    for (input_names, 0..) |in_nm, ii| {
                                                        if (ii < 31 and std.mem.eql(u8, ident, in_nm)) {
                                                            out.mask |= (@as(u32, 1) << @as(u5, @intCast(ii)));
                                                        }
                                                    }
                                                }
                                                continue;
                                            }
                                            j += 1;
                                        }
                                    }
                                    if (abs_close < line_end) {
                                        ci = (abs_close - line_start) + 1;
                                    } else {
                                        ci = line.len;
                                    }
                                    continue;
                                }
                            }
                        }
                    }
                    ci += 1;
                }
            }
        }
        line_start = line_end;
    }
    return out;
}

fn stateInOrAllMask(input_names: []const []const u8) u32 {
    var ip_mask: u32 = 0;
    for (input_names, 0..) |in_nm, ii| {
        if (ii < 31 and std.mem.eql(u8, in_nm, "state_in")) {
            ip_mask |= (@as(u32, 1) << @as(u5, @intCast(ii)));
        }
    }
    return if (ip_mask == 0) 0xFFFF_FFFF else ip_mask;
}

pub fn computeWriteInMask(source: []const u8, input_names: []const []const u8) u32 {
    var macros: MacroTable = .{};
    seedPreludeMacros(&macros);
    const res = scanSourceActive(source, input_names, &macros, false, true, null, false);
    var mask = res.mask;
    if (mask == 0xFFFF_FFFF) return mask;
    const inplace_zero = if (macros.lookup("INPLACE_STATE")) |e| (e.int_val != null and e.int_val.? == 0) else false;
    if ((res.saw_inplace_state and !inplace_zero) or res.saw_inplace_ident) {
        mask |= stateInOrAllMask(input_names);
    }
    return mask;
}

/// Full `KernelDesc` variant checking `desc.header` + `desc.source` (with `#if` / `#elif` / `#else`
/// evaluation from `desc.header` macros) and `desc.name`.
pub fn computeWriteInMaskDesc(desc: KernelDesc) u32 {
    var macros: MacroTable = .{};
    seedPreludeMacros(&macros);
    const hdr_res = scanSourceActive(desc.header, desc.input_names, &macros, true, true, null, false);
    if (hdr_res.mask == 0xFFFF_FFFF) return 0xFFFF_FFFF;
    const src_res = scanSourceActive(desc.source, desc.input_names, &macros, true, true, null, false);
    if (src_res.mask == 0xFFFF_FFFF) return 0xFFFF_FFFF;

    var mask = hdr_res.mask | src_res.mask;
    const inplace_zero = if (macros.lookup("INPLACE_STATE")) |e| (e.int_val != null and e.int_val.? == 0) else false;
    const inplace_macro_on = if (macros.lookup("INPLACE_STATE")) |e| (e.int_val == null or e.int_val.? != 0) else false;
    const name_inplace = (std.mem.indexOf(u8, desc.name, "inplace") != null) or
        (std.mem.indexOf(u8, desc.name, "InPlace") != null);
    if (inplace_macro_on or ((hdr_res.saw_inplace_state or src_res.saw_inplace_state) and !inplace_zero) or
        hdr_res.saw_inplace_ident or src_res.saw_inplace_ident or name_inplace)
    {
        mask |= stateInOrAllMask(desc.input_names);
    }
    return mask;
}

/// Fast-path dispatch for a pre-cached `Pipeline` and precomputed `shape_infos` (zero allocations),
/// binding inputs read-only (`setTensorReadOnly`) unless their bit is set in `write_in_mask`.
pub fn dispatchPsoRw(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    pso: Pipeline,
    shape_infos: []const ShapeInfo,
    inputs: []const Tensor,
    outputs: []const Tensor,
    grid_threads: [3]u32,
    tg_threads: [3]u32,
    init_value: ?f32,
    write_in_mask: u32,
) Error!void {
    if (init_value) |iv| {
        for (outputs) |out_t| {
            try ops_mod.fillAny(dev, cache, enc, out_t, iv);
        }
        // During ReplayGraph capture (`enc.recorder != null`), `replay.zig` tracks WAW edges
        // between `fillAny` (writing each `out_t`) and this dispatch (writing each `out_t`),
        // inserting only the local fill -> kernel edge instead of a full-graph fence.
        if (enc.recorder == null) enc.memoryBarrierBuffers();
    }
    enc.setPipeline(pso);
    var slot: u32 = 0;
    for (inputs, 0..) |in_t, i| {
        const is_in_write = (i >= 31) or (((write_in_mask >> @as(u5, @intCast(i))) & 1) != 0);
        if (is_in_write) {
            try enc.setTensor(in_t, slot);
        } else {
            try enc.setTensorReadOnly(in_t, slot);
        }
        slot += 1;
        if (in_t.ndim > 0) {
            if (shape_infos[i].has_shape) {
                try enc.setBytes(@ptrCast(&in_t.shape[0]), @as(usize, in_t.ndim) * @sizeOf(i32), slot);
                slot += 1;
            }
            if (shape_infos[i].has_strides) {
                try enc.setBytes(@ptrCast(&in_t.strides[0]), @as(usize, in_t.ndim) * @sizeOf(i64), slot);
                slot += 1;
            }
            if (shape_infos[i].has_ndim) {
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

/// Fast-path dispatch for a pre-cached `Pipeline` and precomputed `shape_infos` (zero allocations).
/// Conservatively binds all inputs read-write (`write_in_mask = 0xFFFF_FFFF`); use `dispatchPsoRw`
/// with `computeWriteInMask` / `computeWriteInMaskDesc` for concurrent `ReplayGraph` scheduling.
pub fn dispatchPso(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    pso: Pipeline,
    shape_infos: []const ShapeInfo,
    inputs: []const Tensor,
    outputs: []const Tensor,
    grid_threads: [3]u32,
    tg_threads: [3]u32,
    init_value: ?f32,
) Error!void {
    return dispatchPsoRw(
        dev,
        cache,
        enc,
        pso,
        shape_infos,
        inputs,
        outputs,
        grid_threads,
        tg_threads,
        init_value,
        0xFFFF_FFFF,
    );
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
    var gen = try generateSource(allocator, desc, inputs, outputs, template_args);
    defer gen.deinit(allocator);

    const pso: Pipeline = try cache.getOrCompile(dev, gen.source, gen.fn_name_z, desc.math_mode);
    const write_in_mask = computeWriteInMaskDesc(desc);
    return dispatchPsoRw(
        dev,
        cache,
        enc,
        pso,
        gen.shape_infos,
        inputs,
        outputs,
        grid_threads,
        tg_threads,
        init_value,
        write_in_mask,
    );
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

test "computeWriteInMaskDesc eliminates false positives while catching real in-place writes" {
    // 1. Typedef'd Metal 4 tensor view ctors (`b_tensor`, `w_tensor`, `mat_i8_t`, `w_ab_tensor`) are read-only.
    const tensor_src =
        \\using w_tensor = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
        \\w_tensor tW((device int8_t*)down_q + off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));
        \\b_tensor tB((device int8_t*)wq + off, b_extents(), array<int, 2>{1, K});
        \\auto c0 = decltype(mat_i8_t((device int8_t*)up_q, dextents<int32_t, 2>(K, BN)));
        \\const device bfloat* p = (device const bfloat*)x_rot;
    ;
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "test_tensor_views",
        .input_names = &.{ "down_q", "wq", "up_q", "x_rot" },
        .output_names = &.{"out"},
        .source = tensor_src,
    }));

    // 2. Inactive `#if` / `#elif` branches writing outputs that are inputs in the active mode must NOT mark inputs writable.
    const multimode_src =
        \\#if HC_MODE == 1
        \\*(device vec<bfloat, 4>*)(n4 + off) = out0;
        \\*(device float4*)(inv_rms + m) = v;
        \\*(device vec<bfloat, 4>*)(h_next + off) = w0;
        \\#elif HC_MODE == 2
        \\const float xv = float(n4[idx]) * inv_rms[m];
        \\#elif HC_MODE == 6
        \\a_tensor tX0((device int8_t*)act_q, dextents<int32_t, 2>(256, 32), array<int32_t, 2>({1, 256}));
        \\#endif
    ;
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "hc_mode2",
        .input_names = &.{ "n4", "inv_rms", "h_next", "act_q" },
        .output_names = &.{"inj"},
        .source = multimode_src,
        .header = "#define HC_MODE 2\n",
    }));
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "hc_mode6",
        .input_names = &.{ "n4", "inv_rms", "h_next", "act_q" },
        .output_names = &.{"mixed"},
        .source = multimode_src,
        .header = "#define HC_MODE 6\n",
    }));
    // When HC_MODE == 1 IS active, writes to `n4`, `inv_rms`, `h_next` ARE detected (bits 0, 1, 2 = 0b0111).
    try std.testing.expectEqual(@as(u32, 0b0111), computeWriteInMaskDesc(.{
        .name = "hc_mode1",
        .input_names = &.{ "n4", "inv_rms", "h_next", "act_q" },
        .output_names = &.{"out"},
        .source = multimode_src,
        .header = "#define HC_MODE 1\n",
    }));

    // 3. Real in-place writes (`kv_pool`, `dst_pool`, `const_cast`, `INPLACE_STATE`) are strictly caught.
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "kv_scatter",
        .input_names = &.{ "kv_pool", "src_k" },
        .output_names = &.{"dummy"},
        .source = "((device T*)kv_pool)[dst_idx] = src_k[src_off];",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "const_cast_write",
        .input_names = &.{"x"},
        .output_names = &.{"y"},
        .source = "const_cast<device float*>(x)[0] = 1.0f;",
    }));
    // Comments mentioning `(device T*)x`, `const_cast`, or `InPlace` must NOT cause false positives.
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "comment_only",
        .input_names = &.{"x"},
        .output_names = &.{"y"},
        .source = "// tileInPlace: ((device T*)x)[0] = 1; const_cast\n/* (device T*)x = 0; */\n",
    }));

    // 4. Hardened cast parser catches `&buf[idx]`, multi-line `(device\n T*)`, `reinterpret_cast<device T*>`, and `inplace` ident.
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "addr_cast",
        .input_names = &.{ "kv_pool", "src_k" },
        .output_names = &.{"dummy"},
        .source = "*(device float*)(&kv_pool[dst_idx]) = src_k[0];",
    }));
    try std.testing.expectEqual(@as(u32, 0b0010), computeWriteInMaskDesc(.{
        .name = "multiline_cast",
        .input_names = &.{ "a", "b" },
        .output_names = &.{"out"},
        .source = "((device\n  float*)(off + b))[0] = a[0];",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "reinterpret_device_write",
        .input_names = &.{"x"},
        .output_names = &.{"y"},
        .source = "reinterpret_cast<device float*>(x)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "reinterpret_const_device_read",
        .input_names = &.{"x"},
        .output_names = &.{"y"},
        .source = "y[0] = reinterpret_cast<const device float*>(x)[0];",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "inplace_ident_fallback",
        .input_names = &.{"buf"},
        .output_names = &.{"out"},
        .source = "const int do_inplace = 1; out[0] = buf[0];",
    }));
}
