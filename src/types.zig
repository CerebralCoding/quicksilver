//! Core types for Quicksilver: DType, Tensor descriptors, zero-copy views, and BF16 helpers.

const std = @import("std");

pub const MAX_DIMS: usize = 8;
pub const MAX_METAL_BUFFERS: u32 = 31;
pub const MAX_INLINE_BYTES: usize = 4096;
pub const APPLE_PAGE_SIZE: usize = 16384;

pub const Error = error{
    NoMetalDevice,
    DeviceInfoFailed,
    QueueCreateFailed,
    BufferAllocFailed,
    BufferWrapFailed,
    PipelineCompileFailed,
    SharedEventCreateFailed,
    CommandBufferBeginFailed,
    EncoderBeginFailed,
    CommandBufferCommitFailed,
    CommandBufferExecutionFailed,
    SharedEventOpFailed,
    BufferSlotOverflow,
    ThreadgroupSizeExceeded,
    ArenaOutOfMemory,
    InvalidShape,
    InvalidDType,
    UnsupportedOperation,
    BackendUnavailable,
    FunctionNotFound,
    PluginLoadFailed,
    PluginAbiMismatch,
    PluginOpFailed,
    OutOfMemory,
};

pub const MathMode = enum(c_int) {
    fast = 0,
    precise = 1,
    relaxed = 2,
};

/// Reduction-order policy for deterministic kernels:
/// - `fast_lossless` (0, default): native Quicksilver fixed-order reductions (fastest, 0-ULP repeatable).
/// - `mlx` (1): MLX-matching reduction order for cross-engine parity verification.
pub const MathOrder = enum(u8) {
    fast_lossless = 0,
    mlx = 1,
};

var g_math_order_override: std.atomic.Value(i8) = .init(-1);
var g_math_order_env: std.atomic.Value(i8) = .init(-1);

/// Runtime override for `MathOrder` (`null` restores the `QUICKSILVER_MATH_ORDER` env default).
pub fn setMathOrder(opt: ?MathOrder) void {
    const v: i8 = if (opt) |m| @intCast(@intFromEnum(m)) else -1;
    g_math_order_override.store(v, .release);
}

/// Returns the active `MathOrder`: runtime override if set, else lazily cached `QUICKSILVER_MATH_ORDER`
/// (`"mlx"` -> `.mlx`; `"fast_lossless"`, `"fast"`, or unset -> `.fast_lossless`).
pub fn getMathOrder() MathOrder {
    const ov = g_math_order_override.load(.acquire);
    if (ov >= 0) return if (ov == @intFromEnum(MathOrder.mlx)) .mlx else .fast_lossless;
    const cached = g_math_order_env.load(.acquire);
    if (cached >= 0) return if (cached == @intFromEnum(MathOrder.mlx)) .mlx else .fast_lossless;
    var order: MathOrder = .fast_lossless;
    if (std.c.getenv("QUICKSILVER_MATH_ORDER")) |p| {
        const s = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
        if (std.ascii.eqlIgnoreCase(s, "mlx")) {
            order = .mlx;
        } else if (std.ascii.eqlIgnoreCase(s, "fast_lossless") or std.ascii.eqlIgnoreCase(s, "fast")) {
            order = .fast_lossless;
        }
    }
    g_math_order_env.store(@intCast(@intFromEnum(order)), .release);
    return order;
}

/// Convenience predicate: true when `getMathOrder() == .mlx`.
pub fn isMlxMathOrder() bool {
    return getMathOrder() == .mlx;
}

pub const DType = enum(u8) {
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
    bfloat16 = 11,

    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .bool_, .uint8, .int8 => 1,
            .uint16, .int16, .float16, .bfloat16 => 2,
            .uint32, .int32, .float32 => 4,
            .uint64, .int64 => 8,
        };
    }

    /// Exact MSL type string matching MLX `CustomKernel` (`get_type_string`).
    pub fn mslName(self: DType) []const u8 {
        return switch (self) {
            .bool_ => "bool",
            .uint8 => "uint8_t",
            .uint16 => "uint16_t",
            .uint32 => "uint32_t",
            .uint64 => "uint64_t",
            .int8 => "int8_t",
            .int16 => "int16_t",
            .int32 => "int32_t",
            .int64 => "int64_t",
            .float16 => "half",
            .float32 => "float",
            .bfloat16 => "bfloat16_t",
        };
    }
};

/// Lightweight non-owning view of a Metal buffer (or small inline bytes `<= 4096 B`) + tensor metadata.
/// Copying a `Tensor` is O(1) with zero allocation and zero reference-count traffic.
pub const Tensor = struct {
    /// Raw `id<MTLBuffer>` pointer (retained by `Buffer`, `Arena`, or `WrapCache`), or null if `inline_ptr != null`.
    mtl_buf: ?*anyopaque = null,
    /// Byte offset inside `mtl_buf`.
    byte_offset: usize = 0,
    /// Optional host pointer for small `<= 4096 B` buffers bound via `setBytes` (avoids page-wrap).
    inline_ptr: ?*const anyopaque = null,
    /// Optional host CPU pointer corresponding to `mtl_buf + byte_offset` (for shared unified memory).
    host_ptr: ?[*]u8 = null,

    dtype: DType = .bfloat16,
    ndim: u8 = 0,
    shape: [MAX_DIMS]i32 = @splat(0),
    strides: [MAX_DIMS]i64 = @splat(0),
    /// Optional dynamic patch slot ID for automatic `ReplayGraph` capture (`null` = static buffer/arena).
    patch_id: ?u16 = null,
    /// Additional byte offset applied on top of `patch_tensors[patch_id].byte_offset` during replay.
    patch_rel_offset: usize = 0,

    pub fn initContiguous(
        mtl_buf: ?*anyopaque,
        byte_offset: usize,
        host_ptr: ?[*]u8,
        dims: []const i32,
        dtype: DType,
    ) Error!Tensor {
        if (dims.len > MAX_DIMS) return Error.InvalidShape;
        var t: Tensor = .{
            .mtl_buf = mtl_buf,
            .byte_offset = byte_offset,
            .host_ptr = host_ptr,
            .dtype = dtype,
            .ndim = @intCast(dims.len),
        };
        var stride: i64 = 1;
        var elems: usize = 1;
        var i: usize = dims.len;
        while (i > 0) {
            i -= 1;
            if (dims[i] < 0) return Error.InvalidShape;
            t.shape[i] = dims[i];
            t.strides[i] = stride;
            stride = std.math.mul(i64, stride, @as(i64, dims[i])) catch return Error.InvalidShape;
            elems = std.math.mul(usize, elems, @intCast(dims[i])) catch return Error.InvalidShape;
        }
        _ = std.math.mul(usize, elems, dtype.byteSize()) catch return Error.InvalidShape;
        return t;
    }

    pub fn initInline(
        data_ptr: *const anyopaque,
        dims: []const i32,
        dtype: DType,
    ) Error!Tensor {
        var t = try initContiguous(null, 0, null, dims, dtype);
        if (t.nbytes() > MAX_INLINE_BYTES) return Error.InvalidShape;
        t.inline_ptr = data_ptr;
        return t;
    }

    pub fn elemCount(self: Tensor) usize {
        if (self.ndim == 0) return 1;
        var n: usize = 1;
        for (0..self.ndim) |i| {
            n *= @intCast(self.shape[i]);
        }
        return n;
    }

    pub fn nbytes(self: Tensor) usize {
        return self.elemCount() * self.dtype.byteSize();
    }

    pub fn shapeSlice(self: *const Tensor) []const i32 {
        return self.shape[0..self.ndim];
    }

    pub fn stridesSlice(self: *const Tensor) []const i64 {
        return self.strides[0..self.ndim];
    }

    pub fn isRowContiguous(self: Tensor) bool {
        if (self.ndim == 0) return true;
        var expected: i64 = 1;
        var i: usize = self.ndim;
        while (i > 0) {
            i -= 1;
            if (self.shape[i] != 1 and self.strides[i] != expected) return false;
            expected *%= @as(i64, self.shape[i]);
        }
        return true;
    }

    /// Zero-copy reshape of a row-contiguous tensor.
    pub fn reshape(self: Tensor, new_dims: []const i32) Error!Tensor {
        if (!self.isRowContiguous()) return Error.InvalidShape;
        if (new_dims.len > MAX_DIMS) return Error.InvalidShape;
        var next = try initContiguous(self.mtl_buf, self.byte_offset, self.host_ptr, new_dims, self.dtype);
        next.inline_ptr = self.inline_ptr;
        next.patch_id = self.patch_id;
        next.patch_rel_offset = self.patch_rel_offset;
        if (next.elemCount() != self.elemCount()) return Error.InvalidShape;
        return next;
    }

    /// Zero-copy strided reshape matching MLX/NumPy semantics: coalesces adjacent
    /// contiguous non-unit axes of `self` and splits them along `new_dims` without
    /// materializing a copy whenever every output axis fits inside a single coalesced
    /// block (`b_stride[k-1] == strides[i] * shape[i]`). Returns `null` if a copy is
    /// required (e.g. an output axis spans a non-contiguous stride boundary) or if
    /// `new_dims` is invalid.
    pub fn tryReshapeView(self: Tensor, new_dims: []const i32) ?Tensor {
        if (new_dims.len > MAX_DIMS) return null;
        var new_total: usize = 1;
        for (new_dims) |d| {
            if (d < 0) return null;
            new_total = std.math.mul(usize, new_total, @intCast(d)) catch return null;
        }
        if (new_total != self.elemCount()) return null;

        if (self.isRowContiguous() or new_total == 0) {
            var next = initContiguous(self.mtl_buf, self.byte_offset, self.host_ptr, new_dims, self.dtype) catch return null;
            next.inline_ptr = self.inline_ptr;
            next.patch_id = self.patch_id;
            next.patch_rel_offset = self.patch_rel_offset;
            return next;
        }

        // Coalesce contiguous non-unit dimensions into maximal linear blocks.
        var b_shape: [MAX_DIMS]i64 = @splat(0);
        var b_stride: [MAX_DIMS]i64 = @splat(0);
        var nb: usize = 0;
        for (0..self.ndim) |i| {
            const dim: i64 = self.shape[i];
            if (dim == 1) continue;
            const st: i64 = self.strides[i];
            if (nb > 0) {
                const expected = std.math.mul(i64, st, dim) catch return null;
                if (b_stride[nb - 1] == expected) {
                    b_shape[nb - 1] = std.math.mul(i64, b_shape[nb - 1], dim) catch return null;
                    b_stride[nb - 1] = st;
                    continue;
                }
            }
            b_shape[nb] = dim;
            b_stride[nb] = st;
            nb += 1;
        }
        if (nb == 0) return null;

        var out_shape: [MAX_DIMS]i32 = @splat(0);
        var out_strides: [MAX_DIMS]i64 = @splat(0);
        var bi: usize = 0;
        var rem: i64 = b_shape[0];
        for (new_dims, 0..) |nd_i32, j| {
            out_shape[j] = nd_i32;
            const nd: i64 = nd_i32;
            if (nd == 1) {
                out_strides[j] = if (bi < nb)
                    (std.math.mul(i64, b_stride[bi], rem) catch b_stride[bi])
                else
                    b_stride[nb - 1];
                continue;
            }
            if (bi >= nb) return null;
            if (@rem(rem, nd) != 0) return null;
            rem = @divExact(rem, nd);
            out_strides[j] = std.math.mul(i64, b_stride[bi], rem) catch return null;
            if (rem == 1) {
                bi += 1;
                if (bi < nb) rem = b_shape[bi];
            }
        }
        if (bi != nb) return null;

        var next = self;
        next.ndim = @intCast(new_dims.len);
        next.shape = out_shape;
        next.strides = out_strides;
        return next;
    }

    /// Zero-copy slice along the leading dimension (`[start .. start + count, ...]`).
    pub fn sliceDim0(self: Tensor, start: usize, count: usize) Error!Tensor {
        if (self.ndim == 0 or self.strides[0] < 0) return Error.InvalidShape;
        const dim0: usize = @intCast(self.shape[0]);
        if (start > dim0 or count > dim0 - start) return Error.InvalidShape;
        const delta_elems: usize = start * @as(usize, @intCast(self.strides[0]));
        const delta_bytes = delta_elems * self.dtype.byteSize();
        var next = self;
        next.shape[0] = @intCast(count);
        if (next.mtl_buf != null) {
            next.byte_offset += delta_bytes;
        }
        if (next.patch_id != null) {
            next.patch_rel_offset += delta_bytes;
        }
        if (next.host_ptr) |hp| {
            next.host_ptr = hp + delta_bytes;
        }
        if (next.inline_ptr) |ip| {
            const p: [*]const u8 = @ptrCast(ip);
            next.inline_ptr = @ptrCast(p + delta_bytes);
        }
        return next;
    }

    /// Typed host slice view (valid only for shared `MTLBuffer` tensors after GPU completion).
    pub fn hostSlice(self: Tensor, comptime T: type) ?[]T {
        const ptr = self.host_ptr orelse return null;
        const count = self.nbytes() / @sizeOf(T);
        const aligned: [*]T = @ptrCast(@alignCast(ptr));
        return aligned[0..count];
    }
};

/// Exact IEEE-754 RNE float32 -> bfloat16 (uint16 bit representation).
pub inline fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    // Preserve NaN.
    if ((bits & 0x7fffffff) > 0x7f800000) {
        return @intCast((bits >> 16) | 0x0040);
    }
    const rounding_bias: u32 = 0x7fff + ((bits >> 16) & 1);
    return @intCast((bits +% rounding_bias) >> 16);
}

/// Exact bfloat16 (uint16) -> float32.
pub inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub inline fn alignUp(val: usize, alignment: usize) usize {
    return (val + alignment - 1) & ~(alignment - 1);
}

pub inline fn alignDown(val: usize, alignment: usize) usize {
    return val & ~(alignment - 1);
}
