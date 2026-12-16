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
pub const Op = enum { gather, rms_norm, linear, gated, add, rope, attention, append_kv, top_k, grouped_linear, combine, recurrent, cast };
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
            .cuda => order == .fast_lossless and switch (r.op) {
                .rms_norm => r.dtype == .float32 or r.dtype == .bfloat16,
                .gated => r.dtype == .bfloat16,
                else => false,
            },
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

    pub fn gather(self: *Step, table: Tensor, ids: Tensor) Error!Tensor {
        try self.check(.gather, table);
        try dense(ids);
        if (ids.dtype != .int32) return error.InvalidDType;
        if (table.ndim != 2 or ids.ndim >= qs.types.MAX_DIMS) return error.InvalidShape;
        var dims = ids.shape;
        dims[ids.ndim] = table.shape[1];
        const out = try self.scratch.allocTensor(dims[0 .. ids.ndim + 1], table.dtype);
        errdefer self.phase = .failed;
        try ops.embedTake(self.ctx.dev, &self.ctx.pipelines, &self.enc, table, ids, out);
        return out;
    }

    pub fn cast(self: *Step, x: Tensor, dtype: qs.DType) Error!Tensor {
        try self.check(.cast, x);
        if (x.dtype == dtype) return x;
        if (dtype != .bfloat16 and dtype != .float32) return error.InvalidDType;
        const out = try self.scratch.allocTensor(x.shapeSlice(), dtype);
        errdefer self.phase = .failed;
        try ops.cast(self.ctx.dev, &self.ctx.pipelines, &self.enc, x, out);
        return out;
    }

    pub fn rope(self: *Step, x: Tensor, config: Rope) Error!Tensor {
        try self.check(.rope, x);
        if (!std.math.isFinite(config.base) or config.base <= 0 or !std.math.isFinite(config.scale)) return error.InvalidShape;
        const out = try self.scratch.allocTensor(x.shapeSlice(), x.dtype);
        errdefer self.phase = .failed;
        try ops.rope(self.ctx.dev, &self.ctx.pipelines, &self.enc, x, out, config.dims, config.traditional, config.base, config.scale, config.offset);
        return out;
    }

    /// The caller publishes the returned length only after successful completion.
    pub fn appendKV(self: *Step, cache: KV, k: Tensor, v: Tensor) Error!KV {
        try self.check(.append_kv, k);
        try same(k, v);
        try cache.validate();
        if (k.ndim != 4 or k.shape[0] != cache.key.shape[0] or k.shape[1] != cache.key.shape[1] or k.shape[3] != cache.key.shape[3]) return error.InvalidShape;
        const count: u32 = @intCast(k.shape[2]);
        if (count > @as(u32, @intCast(cache.key.shape[2])) - cache.len) return error.InvalidShape;
        for ([_]Tensor{ k, v }) |src| {
            if (overlap(src, cache.key) or overlap(src, cache.value)) return error.InvalidShape;
        }
        errdefer self.phase = .failed;
        try ops.kvAppendPairBf16(self.ctx.dev, &self.ctx.pipelines, &self.enc, k, v, cache.key, cache.value, cache.len);
        var next = cache;
        next.len += count;
        return next;
    }

    /// Attend to the visible prefix only, retaining physical capacity strides.
    pub fn attention(self: *Step, q: Tensor, cache: KV, config: Attention) Error!Tensor {
        try self.check(.attention, q);
        try cache.validate();
        if (q.ndim != 4 or cache.len == 0 or !std.math.isFinite(config.scale)) return error.InvalidShape;
        const rows: u32 = @intCast(q.shape[2]);
        if (config.causal and rows > cache.len) return error.InvalidShape;
        const offset = if (config.causal) cache.len - rows else 0;
        var k = cache.key;
        var v = cache.value;
        k.shape[2] = @intCast(cache.len);
        v.shape[2] = @intCast(cache.len);
        const out = try self.scratch.allocTensor(q.shapeSlice(), q.dtype);
        errdefer self.phase = .failed;
        try ops.sdpa(self.ctx.dev, &self.ctx.pipelines, &self.enc, q, k, v, out, config.scale, config.causal, offset);
        return out;
    }

    /// [tokens, K] or [tokens, routes, K] times a bank of expert weights.
    /// ids are token-major expert indices returned by topK for that bank.
    pub fn groupedLinear(self: *Step, x: Tensor, bank: Weight, ids: Tensor) Error!Tensor {
        try self.check(.grouped_linear, x);
        try dense(ids);
        if (ids.dtype != .int32) return error.InvalidDType;
        if (ids.ndim != 2 or (x.ndim != 2 and x.ndim != 3) or x.shape[0] != ids.shape[0] or (x.ndim == 3 and x.shape[1] != ids.shape[1])) return error.InvalidShape;
        const experts = bank.weight.shape[0];
        const k = x.shape[x.ndim - 1];
        var sample = bank;
        inline for (.{ "weight", "scales", "biases" }) |name| {
            const t: ?Tensor = @field(bank, name);
            if (t) |v| {
                try dense(v);
                if (v.ndim != 3 or v.shape[0] != experts) return error.InvalidShape;
                @field(sample, name) = try (try v.sliceDim0(0, 1)).reshape(v.shape[1..3]);
            }
        }
        const n = try outputWidth(sample, k);
        if (ids.elemCount() > std.math.maxInt(u32) / @as(u32, @intCast(n))) return error.InvalidShape;
        const out = try self.scratch.allocTensor(&.{ ids.shape[0], ids.shape[1], n }, .bfloat16);
        errdefer self.phase = .failed;
        try fused.dispatchGrouped(self.ctx.dev, &self.ctx.pipelines, &self.enc, x, bank, ids, out);
        return out;
    }

    pub fn combine(self: *Step, x: Tensor, weights: Tensor) Error!Tensor {
        try self.check(.combine, x);
        try dense(weights);
        if (weights.dtype != .float32) return error.InvalidDType;
        if (x.ndim != 3 or !std.mem.eql(i32, x.shape[0..2], weights.shapeSlice())) return error.InvalidShape;
        const out = try self.scratch.allocTensor(&.{ x.shape[0], x.shape[2] }, x.dtype);
        errdefer self.phase = .failed;
        try fused.dispatchCombine(self.ctx.dev, &self.ctx.pipelines, &self.enc, x, weights, out);
        return out;
    }

    pub fn topK(self: *Step, logits: Tensor, bias: ?Tensor, config: fused.MoeRouteConfig) Error!Routes {
        try self.check(.top_k, logits);
        if (logits.ndim != 2 or config.top_k == 0 or config.top_k > 16 or config.top_k > logits.shape[1]) return error.InvalidShape;
        const dims = [_]i32{ logits.shape[0], @intCast(config.top_k) };
        const ids = try self.scratch.allocTensor(&dims, .int32);
        const weights = try self.scratch.allocTensor(&dims, .float32);
        errdefer self.phase = .failed;
        try fused.moeRouteTopK(self.ctx.dev, &self.ctx.pipelines, &self.enc, logits, bias, ids, weights, config);
        return .{ .ids = ids, .weights = weights };
    }

    /// Explicit in-place recurrent update. Discard the state on failed execution.
    pub fn recurrent(self: *Step, q: Tensor, k: Tensor, v: Tensor, decay: Tensor, beta: Tensor, state: Tensor) Error!Tensor {
        try self.check(.recurrent, q);
        try same(q, k);
        for ([_]Tensor{ v, decay, beta, state }) |t| try dense(t);
        if (state.mtl_buf == null) return error.InvalidShape;
        for ([_]Tensor{ q, k, v, decay, beta }) |t| if (overlap(t, state)) return error.InvalidShape;
        const out = try self.scratch.allocTensor(v.shapeSlice(), v.dtype);
        errdefer self.phase = .failed;
        try fused.gdnStep(self.ctx.dev, &self.ctx.pipelines, &self.enc, q, k, v, decay, beta, state, out);
        return out;
    }
};

pub const Rope = struct { dims: u32, offset: i32, traditional: bool = false, base: f32 = 10000, scale: f32 = 1 };
pub const Attention = struct { scale: f32, causal: bool = true };
pub const Routes = struct { ids: Tensor, weights: Tensor };

fn overlap(a: Tensor, b: Tensor) bool {
    if (a.mtl_buf == null or a.mtl_buf != b.mtl_buf) return false;
    return a.byte_offset < b.byte_offset +| b.nbytes() and b.byte_offset < a.byte_offset +| a.nbytes();
}

/// Caller-owned contiguous [batch, kv_heads, capacity, head_dim] buffers.
pub const KV = struct {
    key: Tensor,
    value: Tensor,
    len: u32 = 0,
    fn validate(self: KV) Error!void {
        try same(self.key, self.value);
        if (self.key.dtype != .bfloat16) return error.InvalidDType;
        if (self.key.ndim != 4 or self.len > self.key.shape[2]) return error.InvalidShape;
        if (self.key.mtl_buf == null or self.value.mtl_buf == null or overlap(self.key, self.value)) return error.InvalidShape;
    }
};
