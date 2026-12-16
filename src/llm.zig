//! Composable model operations. All views borrow their backing storage.
//! Keep the context, inputs and exclusive scratch arena alive through completion.
const std = @import("std");
const qs = @import("root.zig");
const ops = qs.ops;
const fused = qs.ext.llm;
const Tensor = qs.Tensor;
const Error = qs.Error;

pub const Weight = fused.QuantWeight;
pub const Activation = enum { silu, gelu };
pub const Op = enum { gather, rms_norm, linear, gated, add, rope, attention, append_kv, top_k, recurrent, cast };
pub const Requirement = struct { op: Op, dtype: qs.DType = .bfloat16 };

/// Check operator and activation dtype before reserving persistent model state.
/// Weight layout and concrete shapes must also pass the corresponding validators.
pub fn firstUnsupported(backend: qs.BackendKind, order: qs.MathOrder, required: []const Requirement) ?usize {
    for (required, 0..) |r, i| {
        const supported = switch (backend) {
            .metal => switch (r.op) {
                .gather, .rms_norm, .cast => r.dtype == .bfloat16 or r.dtype == .float32,
                else => r.dtype == .bfloat16,
            },
            .cuda => r.op == .rms_norm and r.dtype == .float32 and order == .fast_lossless,
            else => false,
        };
        if (!supported) return i;
    }
    return null;
}

fn dense(t: Tensor) Error!void {
    if (t.ndim == 0 or t.ndim > qs.types.MAX_DIMS or !t.isRowContiguous()) return error.InvalidShape;
    var count: u32 = 1;
    for (t.shapeSlice()) |d| {
        if (d <= 0) return error.InvalidShape;
        count = std.math.mul(u32, count, @intCast(d)) catch return error.InvalidShape;
    }
}

fn same(a: Tensor, b: Tensor) Error!void {
    try dense(a);
    try dense(b);
    if (a.dtype != b.dtype) return error.InvalidDType;
    if (!std.mem.eql(i32, a.shapeSlice(), b.shapeSlice())) return error.InvalidShape;
}

/// Validate the physical layout without touching weight bytes or opening a device.
pub fn outputWidth(w: Weight, k: i32) Error!i32 {
    const t = w.weight;
    try dense(t);
    if (t.ndim != 2 or k <= 0) return error.InvalidShape;
    switch (w.format) {
        .bf16_nt, .bf16_nn => {
            if (t.dtype != .bfloat16) return error.InvalidDType;
            if (w.scales != null or w.biases != null) return error.InvalidShape;
            const axis: usize = if (w.format == .bf16_nt) 1 else 0;
            if (t.shape[axis] != k) return error.InvalidShape;
            return t.shape[1 - axis];
        },
        .q4_g64_affine => {
            if (t.dtype != .uint32) return error.InvalidDType;
            if (@mod(k, 64) != 0 or t.shape[1] != @divExact(k, 8)) return error.InvalidShape;
            const scales = w.scales orelse return error.InvalidShape;
            try same(scales, w.biases orelse return error.InvalidShape);
            if (scales.dtype != .bfloat16) return error.InvalidDType;
            if (scales.ndim != 2 or scales.shape[0] != t.shape[0] or scales.shape[1] != @divExact(k, 64)) return error.InvalidShape;
            return t.shape[0];
        },
    }
}

pub const Step = struct {
    ctx: *qs.Context,
    scratch: *qs.Arena,
    mark: qs.ArenaMark,
    cmd: qs.CommandBuffer,
    enc: qs.Encoder,
    phase: enum { recording, submitted, complete, failed, closed } = .recording,

    pub fn begin(ctx: *qs.Context, scratch: *qs.Arena) Error!Step {
        if (ctx.dev.vt != scratch.buf.vt) return error.UnsupportedOperation;
        var cmd = try ctx.beginCommandBuffer(false);
        errdefer cmd.release();
        return .{ .ctx = ctx, .scratch = scratch, .mark = scratch.mark(), .cmd = cmd, .enc = try cmd.beginCompute() };
    }

    /// Submit once. This step remains the owner of the completion handle.
    pub fn submit(self: *Step) Error!void {
        if (self.phase != .recording) return error.CommandBufferCommitFailed;
        self.enc.end();
        errdefer self.phase = .failed;
        try self.cmd.commitAsync();
        self.phase = .submitted;
    }

    pub fn wait(self: *Step) Error!qs.GpuTiming {
        if (self.phase != .submitted) return error.CommandBufferExecutionFailed;
        errdefer self.phase = .failed;
        const timing = try self.cmd.wait();
        self.phase = .complete;
        return timing;
    }

    /// Cancels unsubmitted work. A submitted step must drain before arena reuse.
    pub fn deinit(self: *Step) void {
        if (self.phase == .closed) return;
        if (self.phase == .submitted) _ = self.wait() catch {};
        self.enc.end();
        self.cmd.release();
        self.scratch.restore(self.mark);
        self.phase = .closed;
    }

    fn check(self: *Step, op: Op, x: Tensor) Error!void {
        if (self.phase != .recording) return error.EncoderBeginFailed;
        try dense(x);
        if (firstUnsupported(self.ctx.dev.vt.kind, qs.getMathOrder(), &.{.{ .op = op, .dtype = x.dtype }}) != null) return error.UnsupportedOperation;
    }

    fn resized(self: *Step, x: Tensor, width: i32) Error!Tensor {
        var dims = x.shape;
        dims[x.ndim - 1] = width;
        return self.scratch.allocTensor(dims[0..x.ndim], x.dtype);
    }

    pub fn rmsNorm(self: *Step, x: Tensor, weight: ?Tensor, eps: f32) Error!Tensor {
        try self.check(.rms_norm, x);
        if (!std.math.isFinite(eps) or eps < 0) return error.InvalidShape;
        if (weight) |w| {
            try dense(w);
            if (w.ndim != 1 or w.shape[0] != x.shape[x.ndim - 1]) return error.InvalidShape;
            if (w.dtype != x.dtype) return error.InvalidDType;
        }
        const y = try self.scratch.allocTensor(x.shapeSlice(), x.dtype);
        errdefer self.phase = .failed;
        try ops.rmsNorm(self.ctx.dev, &self.ctx.pipelines, &self.enc, x, weight, y, eps);
        return y;
    }

    pub fn linear(self: *Step, x: Tensor, w: Weight) Error!Tensor {
        try self.check(.linear, x);
        const width = try outputWidth(w, x.shape[x.ndim - 1]);
        const input = if (x.ndim == 1) try x.reshape(&.{ 1, x.shape[0] }) else x;
        const y = try self.resized(x, width);
        errdefer self.phase = .failed;
        try fused.quantLinear(self.ctx.dev, &self.ctx.pipelines, &self.enc, input, w, y);
        return y;
    }

    pub fn gated(self: *Step, pair: Tensor, activation: Activation) Error!Tensor {
        try self.check(.gated, pair);
        const width = pair.shape[pair.ndim - 1];
        if (@mod(width, 2) != 0) return error.InvalidShape;
        const y = try self.resized(pair, @divExact(width, 2));
        errdefer self.phase = .failed;
        try fused.fusedGateUp(self.ctx.dev, &self.ctx.pipelines, &self.enc, pair, y, if (activation == .silu) .swiglu else .geglu);
        return y;
    }

    pub fn add(self: *Step, a: Tensor, b: Tensor) Error!Tensor {
        try self.check(.add, a);
        try same(a, b);
        const y = try self.scratch.allocTensor(a.shapeSlice(), a.dtype);
        errdefer self.phase = .failed;
        try ops.elemwiseBf16(self.ctx.dev, &self.ctx.pipelines, &self.enc, a, b, y, .add);
        return y;
    }
};
