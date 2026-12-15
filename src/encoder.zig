//! Single-CB Compute Encoder & CommandBuffer wrapper with strict 31-buffer slot guards,
//! inline `setBytes` fast path, explicit buffer barriers, and `MTLSharedEvent` synchronization.

const std = @import("std");
const types = @import("types.zig");
const device = @import("device.zig");
const c = device.c;
const Error = types.Error;
const Tensor = types.Tensor;
const Pipeline = device.Pipeline;
const SharedEvent = device.SharedEvent;

pub const GpuTiming = struct {
    start_s: f64 = 0.0,
    end_s: f64 = 0.0,

    pub fn elapsedMs(self: GpuTiming) f64 {
        if (self.end_s <= self.start_s) return 0.0;
        return (self.end_s - self.start_s) * 1000.0;
    }
};

pub const CommandBuffer = struct {
    raw: ?*anyopaque,

    pub fn begin(queue: device.Queue, unretained: bool) Error!CommandBuffer {
        const raw = c.qs_cmdbuf_begin(queue.raw, if (unretained) 1 else 0) orelse
            return Error.CommandBufferBeginFailed;
        return .{ .raw = raw };
    }

    /// Encode a GPU-side wait on `ev` before opening the compute encoder (zero CPU stall!).
    pub fn waitSharedEvent(self: CommandBuffer, ev: SharedEvent, value: u64) Error!void {
        const raw = self.raw orelse return Error.CommandBufferBeginFailed;
        if (c.qs_cmdbuf_wait_shared_event(raw, ev.raw, value) != 0) {
            return Error.SharedEventOpFailed;
        }
    }

    /// Encode a GPU-side signal on `ev` after closing the compute encoder (zero CPU stall!).
    pub fn signalSharedEvent(self: CommandBuffer, ev: SharedEvent, value: u64) Error!void {
        const raw = self.raw orelse return Error.CommandBufferBeginFailed;
        if (c.qs_cmdbuf_signal_shared_event(raw, ev.raw, value) != 0) {
            return Error.SharedEventOpFailed;
        }
    }

    pub fn beginCompute(self: CommandBuffer) Error!Encoder {
        const raw = self.raw orelse return Error.CommandBufferBeginFailed;
        const enc = c.qs_cmdbuf_begin_compute(raw) orelse return Error.EncoderBeginFailed;
        return .{ .raw = enc };
    }

    /// Non-blocking async commit; keep `CommandBuffer` to call `wait()` later, or call `release()`.
    pub fn commitAsync(self: CommandBuffer) Error!void {
        const raw = self.raw orelse return Error.CommandBufferCommitFailed;
        if (c.qs_cmdbuf_commit(raw) != 0) return Error.CommandBufferCommitFailed;
    }

    /// Wait for a previously async-committed command buffer, returning GPU timing and releasing it.
    pub fn wait(self: *CommandBuffer) Error!GpuTiming {
        const raw = self.raw orelse return Error.CommandBufferExecutionFailed;
        self.raw = null;
        var timing: GpuTiming = .{};
        if (c.qs_cmdbuf_wait(raw, &timing.start_s, &timing.end_s) != 0) {
            return Error.CommandBufferExecutionFailed;
        }
        return timing;
    }

    /// Commit and synchronously wait for completion, returning GPU timing and releasing the handle.
    pub fn commitAndWait(self: *CommandBuffer) Error!GpuTiming {
        const raw = self.raw orelse return Error.CommandBufferCommitFailed;
        self.raw = null;
        var timing: GpuTiming = .{};
        if (c.qs_cmdbuf_commit_and_wait(raw, &timing.start_s, &timing.end_s) != 0) {
            return Error.CommandBufferExecutionFailed;
        }
        return timing;
    }

    pub fn release(self: *CommandBuffer) void {
        if (self.raw) |raw| {
            c.qs_cmdbuf_release(raw);
            self.raw = null;
        }
    }
};

pub const Encoder = struct {
    raw: ?*anyopaque,
    current_max_tg: u32 = 1024,
    dispatch_count: u32 = 0,

    pub fn setPipeline(self: *Encoder, pso: Pipeline) void {
        c.qs_encoder_set_pso(self.raw.?, pso.raw);
        self.current_max_tg = pso.max_tg_threads;
    }

    pub fn setBuffer(self: *Encoder, mtl_buf: *anyopaque, offset: usize, index: u32) Error!void {
        if (index >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
        c.qs_encoder_set_buffer(self.raw.?, mtl_buf, offset, index);
    }

    pub fn setBytes(self: *Encoder, ptr: *const anyopaque, len: usize, index: u32) Error!void {
        if (index >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
        if (len > types.MAX_INLINE_BYTES) return Error.InvalidShape;
        c.qs_encoder_set_bytes(self.raw.?, ptr, len, index);
    }

    pub fn setValue(self: *Encoder, comptime T: type, val: *const T, index: u32) Error!void {
        return self.setBytes(@ptrCast(val), @sizeOf(T), index);
    }

    pub fn setTensor(self: *Encoder, tensor: Tensor, index: u32) Error!void {
        if (index >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
        if (tensor.mtl_buf) |b| {
            c.qs_encoder_set_buffer(self.raw.?, b, tensor.byte_offset, index);
        } else if (tensor.inline_ptr) |p| {
            const nb = tensor.nbytes();
            if (nb > types.MAX_INLINE_BYTES) return Error.InvalidShape;
            c.qs_encoder_set_bytes(self.raw.?, p, nb, index);
        } else {
            return Error.InvalidShape;
        }
    }

    pub fn setThreadgroupMemory(self: *Encoder, len: usize, index: u32) void {
        c.qs_encoder_set_tgmem(self.raw.?, len, index);
    }

    pub fn memoryBarrierBuffers(self: *Encoder) void {
        c.qs_encoder_barrier_buffers(self.raw.?);
    }

    pub fn dispatchThreadgroups(
        self: *Encoder,
        grid_tg: [3]u32,
        tg_threads: [3]u32,
    ) Error!void {
        const tg_total: u64 = @as(u64, tg_threads[0]) * @as(u64, tg_threads[1]) * @as(u64, tg_threads[2]);
        if (tg_total == 0 or tg_total > self.current_max_tg) return Error.ThreadgroupSizeExceeded;
        c.qs_encoder_dispatch_threadgroups(
            self.raw.?,
            grid_tg[0],
            grid_tg[1],
            grid_tg[2],
            tg_threads[0],
            tg_threads[1],
            tg_threads[2],
        );
        self.dispatch_count += 1;
    }

    pub fn dispatchThreads(
        self: *Encoder,
        grid_threads: [3]u32,
        tg_threads: [3]u32,
    ) Error!void {
        const cx = @min(tg_threads[0], grid_threads[0]);
        const cy = @min(tg_threads[1], grid_threads[1]);
        const cz = @min(tg_threads[2], grid_threads[2]);
        const tg_total: u64 = @as(u64, cx) * @as(u64, cy) * @as(u64, cz);
        if (tg_total == 0 or tg_total > self.current_max_tg) return Error.ThreadgroupSizeExceeded;
        c.qs_encoder_dispatch_threads(
            self.raw.?,
            grid_threads[0],
            grid_threads[1],
            grid_threads[2],
            tg_threads[0],
            tg_threads[1],
            tg_threads[2],
        );
        self.dispatch_count += 1;
    }

    pub fn end(self: *Encoder) void {
        if (self.raw) |raw| {
            c.qs_encoder_end(raw);
            self.raw = null;
        }
    }
};
