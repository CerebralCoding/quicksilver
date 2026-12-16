//! Backend-Agnostic CommandBuffer & Compute Encoder wrapper over `backend.VTable`.
//! Supports optional zero-boilerplate `ReplayGraph` capture (`attachRecorder`) so any sequence
//! of `ops.*` and `custom_kernel.dispatch` calls both executes AND records into a replayable graph!

const types = @import("types.zig");
const device = @import("device.zig");
const hal = @import("backend/backend.zig");
const replay_mod = @import("replay.zig");
const Error = types.Error;
const Tensor = types.Tensor;
const Pipeline = device.Pipeline;
const Event = device.Event;
const ReplayGraph = replay_mod.ReplayGraph;

pub const GpuTiming = hal.Timing;

pub const CommandBuffer = struct {
    vt: *const hal.VTable,
    raw: ?*anyopaque,

    pub fn begin(stream: device.Stream, unretained: bool) Error!CommandBuffer {
        const raw = try stream.vt.cmdBegin(stream.raw, unretained);
        return .{ .vt = stream.vt, .raw = raw };
    }

    pub fn waitSharedEvent(self: CommandBuffer, ev: Event, value: u64) Error!void {
        if (ev.vt != self.vt) return Error.UnsupportedOperation;
        const raw = self.raw orelse return Error.CommandBufferBeginFailed;
        return self.vt.cmdWaitEvent(raw, ev.raw, value);
    }

    pub fn signalSharedEvent(self: CommandBuffer, ev: Event, value: u64) Error!void {
        if (ev.vt != self.vt) return Error.UnsupportedOperation;
        const raw = self.raw orelse return Error.CommandBufferBeginFailed;
        return self.vt.cmdSignalEvent(raw, ev.raw, value);
    }

    pub fn beginCompute(self: CommandBuffer) Error!Encoder {
        const raw = self.raw orelse return Error.CommandBufferBeginFailed;
        const enc = try self.vt.cmdBeginCompute(raw);
        return .{ .vt = self.vt, .raw = enc };
    }

    /// Begin a concurrent compute encoder (`MTLDispatchTypeConcurrent` on Metal), where independent
    /// dispatches overlap across GPU cores and RAW/WAW/WAR ordering is enforced via explicit
    /// `memoryBarrierBuffers()` barriers. Falls back to `beginCompute()` if unsupported.
    pub fn beginComputeConcurrent(self: CommandBuffer) Error!Encoder {
        const raw = self.raw orelse return Error.CommandBufferBeginFailed;
        const enc = if (self.vt.cmdBeginComputeConcurrent) |f|
            try f(raw)
        else
            try self.vt.cmdBeginCompute(raw);
        return .{ .vt = self.vt, .raw = enc };
    }

    pub fn commitAsync(self: CommandBuffer) Error!void {
        const raw = self.raw orelse return Error.CommandBufferCommitFailed;
        return self.vt.cmdCommitAsync(raw);
    }

    pub fn wait(self: *CommandBuffer) Error!GpuTiming {
        const raw = self.raw orelse return Error.CommandBufferExecutionFailed;
        self.raw = null;
        return self.vt.cmdWait(raw);
    }

    pub fn commitAndWait(self: *CommandBuffer) Error!GpuTiming {
        const raw = self.raw orelse return Error.CommandBufferCommitFailed;
        self.raw = null;
        return self.vt.cmdCommitAndWait(raw);
    }

    pub fn release(self: *CommandBuffer) void {
        if (self.raw) |raw| {
            self.vt.cmdRelease(raw);
            self.raw = null;
        }
    }
};

const StagedSlot = struct {
    active: bool = false,
    kind: replay_mod.BindingKind = .buffer,
    is_write: bool = true,
    mtl_buf: ?*anyopaque = null,
    offset_or_len: usize = 0,
    patch_id: u16 = 0,
    bytes_pool_off: u32 = 0,
};

pub const Encoder = struct {
    vt: *const hal.VTable,
    raw: ?*anyopaque,
    current_max_tg: u32 = 1024,
    dispatch_count: u32 = 0,

    // Optional automatic ReplayGraph recorder (zero overhead when null).
    recorder: ?*ReplayGraph = null,
    staged_pso: ?Pipeline = null,
    staged_barrier: bool = false,
    staged_tgmem_len: usize = 0,
    staged_tgmem_idx: u32 = 0,
    staged_slots: [types.MAX_METAL_BUFFERS]StagedSlot = @splat(.{}),

    pub fn attachRecorder(self: *Encoder, graph: ?*ReplayGraph) void {
        if (graph) |g| g.baked_valid = false;
        self.recorder = graph;
        self.staged_barrier = false;
        self.staged_tgmem_len = 0;
        self.staged_slots = @splat(.{});
    }

    pub fn setPipeline(self: *Encoder, pso: Pipeline) void {
        if (self.raw) |raw| {
            self.vt.encSetKernel(raw, pso.raw);
        }
        if (self.raw != null or self.recorder != null) {
            self.current_max_tg = pso.max_tg_threads;
            if (self.recorder != null) {
                self.staged_pso = pso;
            }
        }
    }

    pub fn setBuffer(self: *Encoder, buf_handle: *anyopaque, offset: usize, index: u32) Error!void {
        if (self.raw == null and self.recorder == null) return Error.EncoderBeginFailed;
        if (index >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
        if (self.raw) |raw| self.vt.encSetBuffer(raw, buf_handle, offset, index);
        if (self.recorder != null) {
            self.staged_slots[index] = .{
                .active = true,
                .kind = .buffer,
                .mtl_buf = buf_handle,
                .offset_or_len = offset,
            };
        }
    }

    pub fn setBytes(self: *Encoder, ptr: *const anyopaque, len: usize, index: u32) Error!void {
        if (self.raw == null and self.recorder == null) return Error.EncoderBeginFailed;
        if (index >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
        if (len == 0 or len > types.MAX_INLINE_BYTES) return Error.InvalidShape;
        if (self.raw) |raw| self.vt.encSetBytes(raw, ptr, len, index);
        if (self.recorder) |graph| {
            const bytes: [*]const u8 = @ptrCast(ptr);
            const pool_off: u32 = @intCast(graph.bytes_pool.items.len);
            graph.bytes_pool.appendSlice(graph.allocator, bytes[0..len]) catch return Error.OutOfMemory;
            self.staged_slots[index] = .{
                .active = true,
                .kind = .inline_bytes,
                .offset_or_len = len,
                .bytes_pool_off = pool_off,
            };
        }
    }

    pub fn setValue(self: *Encoder, comptime T: type, val: *const T, index: u32) Error!void {
        return self.setBytes(@ptrCast(val), @sizeOf(T), index);
    }

    pub fn setTensor(self: *Encoder, tensor: Tensor, index: u32) Error!void {
        return self.setTensorAccess(tensor, index, true);
    }

    pub fn setTensorReadOnly(self: *Encoder, tensor: Tensor, index: u32) Error!void {
        return self.setTensorAccess(tensor, index, false);
    }

    fn setTensorAccess(self: *Encoder, tensor: Tensor, index: u32, is_write: bool) Error!void {
        if (self.raw == null and self.recorder == null) return Error.EncoderBeginFailed;
        if (index >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
        if (tensor.mtl_buf) |b| {
            if (self.raw) |raw| self.vt.encSetBuffer(raw, b, tensor.byte_offset, index);
            if (self.recorder != null) {
                if (tensor.patch_id) |pid| {
                    self.staged_slots[index] = .{
                        .active = true,
                        .kind = .patch_tensor,
                        .is_write = is_write,
                        .patch_id = pid,
                        .offset_or_len = tensor.patch_rel_offset,
                    };
                } else {
                    self.staged_slots[index] = .{
                        .active = true,
                        .kind = .buffer,
                        .is_write = is_write,
                        .mtl_buf = b,
                        .offset_or_len = tensor.byte_offset,
                    };
                }
            }
        } else if (tensor.inline_ptr) |p| {
            const nb = tensor.nbytes();
            if (nb == 0 or nb > types.MAX_INLINE_BYTES) return Error.InvalidShape;
            if (self.raw) |raw| self.vt.encSetBytes(raw, p, nb, index);
            if (self.recorder) |graph| {
                if (tensor.patch_id) |pid| {
                    self.staged_slots[index] = .{
                        .active = true,
                        .kind = .patch_tensor,
                        .is_write = is_write,
                        .patch_id = pid,
                        .offset_or_len = tensor.patch_rel_offset,
                    };
                } else {
                    const bytes: [*]const u8 = @ptrCast(p);
                    const pool_off: u32 = @intCast(graph.bytes_pool.items.len);
                    graph.bytes_pool.appendSlice(graph.allocator, bytes[0..nb]) catch return Error.OutOfMemory;
                    self.staged_slots[index] = .{
                        .active = true,
                        .kind = .inline_bytes,
                        .is_write = false,
                        .offset_or_len = nb,
                        .bytes_pool_off = pool_off,
                    };
                }
            }
        } else {
            return Error.InvalidShape;
        }
    }

    pub fn setThreadgroupMemory(self: *Encoder, len: usize, index: u32) void {
        if (self.raw) |raw| {
            self.vt.encSetSharedMem(raw, len, index);
        }
        if (self.recorder != null) {
            self.staged_tgmem_len = len;
            self.staged_tgmem_idx = index;
        }
    }

    pub fn memoryBarrierBuffers(self: *Encoder) void {
        if (self.raw) |raw| {
            self.vt.encBarrier(raw);
        }
        if (self.recorder != null) {
            self.staged_barrier = true;
        }
    }

    fn flushRecordedCmd(self: *Encoder, grid: [3]u32, tg: [3]u32, use_threadgroups: bool) Error!void {
        const graph = self.recorder orelse return;
        const pso = self.staged_pso orelse return Error.EncoderBeginFailed;
        const binding_start: u32 = @intCast(graph.bindings.items.len);
        graph.baked_valid = false;
        var binding_count: u8 = 0;
        for (self.staged_slots, 0..) |s, idx| {
            if (!s.active) continue;
            graph.bindings.append(graph.allocator, .{
                .slot = @intCast(idx),
                .kind = s.kind,
                .is_write = s.is_write,
                .mtl_buf = s.mtl_buf,
                .offset_or_len = s.offset_or_len,
                .bytes_pool_off = s.bytes_pool_off,
                .patch_id = s.patch_id,
            }) catch return Error.OutOfMemory;
            binding_count += 1;
        }
        graph.cmds.append(graph.allocator, .{
            .pso = pso,
            .binding_start = binding_start,
            .binding_count = binding_count,
            .barrier_before = self.staged_barrier,
            .use_threadgroups = use_threadgroups,
            .grid = grid,
            .tg = tg,
            .tgmem_len = self.staged_tgmem_len,
            .tgmem_idx = self.staged_tgmem_idx,
        }) catch return Error.OutOfMemory;

        self.staged_barrier = false;
        self.staged_tgmem_len = 0;
        self.staged_slots = @splat(.{});
    }

    pub fn dispatchThreadgroups(
        self: *Encoder,
        grid_tg: [3]u32,
        tg_threads: [3]u32,
    ) Error!void {
        if (self.raw == null and self.recorder == null) return Error.EncoderBeginFailed;
        if (grid_tg[0] == 0 or grid_tg[1] == 0 or grid_tg[2] == 0) return Error.InvalidShape;
        const tg_total: u64 = @as(u64, tg_threads[0]) *| @as(u64, tg_threads[1]) *| @as(u64, tg_threads[2]);
        if (tg_total == 0 or tg_total > self.current_max_tg) return Error.ThreadgroupSizeExceeded;
        if (self.raw) |raw| self.vt.encLaunchBlocks(raw, grid_tg, tg_threads);
        try self.flushRecordedCmd(grid_tg, tg_threads, true);
        self.dispatch_count += 1;
    }

    pub fn dispatchThreads(
        self: *Encoder,
        grid_threads: [3]u32,
        tg_threads: [3]u32,
    ) Error!void {
        if (self.raw == null and self.recorder == null) return Error.EncoderBeginFailed;
        if (grid_threads[0] == 0 or grid_threads[1] == 0 or grid_threads[2] == 0) return Error.InvalidShape;
        const cx = @min(tg_threads[0], grid_threads[0]);
        const cy = @min(tg_threads[1], grid_threads[1]);
        const cz = @min(tg_threads[2], grid_threads[2]);
        const tg_total: u64 = @as(u64, cx) *| @as(u64, cy) *| @as(u64, cz);
        if (tg_total == 0 or tg_total > self.current_max_tg) return Error.ThreadgroupSizeExceeded;
        const clamped_tg = [3]u32{ cx, cy, cz };
        if (self.raw) |raw| self.vt.encLaunchThreads(raw, grid_threads, clamped_tg);
        try self.flushRecordedCmd(grid_threads, clamped_tg, false);
        self.dispatch_count += 1;
    }

    pub fn end(self: *Encoder) void {
        if (self.raw) |raw| {
            self.vt.encEnd(raw);
            self.raw = null;
        }
    }
};
