//! Quicksilver `ReplayGraph`: zero-allocation GPU dispatch replay with patchable dynamic I/O slots.
//!
//! Captures a sequence of kernel dispatches (kernel handle + buffer/inline-bytes bindings + grid/block
//! + shared memory + barriers) once per `(B, Q, seq_bucket)` and replays an entire multi-layer pass
//! directly onto an active `Encoder` with zero heap allocations.

const std = @import("std");
const types = @import("types.zig");
const device = @import("device.zig");
const encoder = @import("encoder.zig");
const Error = types.Error;
const Pipeline = device.Pipeline;
const Tensor = types.Tensor;
const Encoder = encoder.Encoder;

pub const BindingKind = enum(u8) {
    buffer = 0,
    inline_bytes = 1,
    patch_tensor = 2,
};

pub const SlotBinding = struct {
    slot: u8 = 0,
    kind: BindingKind = .buffer,
    is_write: bool = true,
    mtl_buf: ?*anyopaque = null,
    offset_or_len: usize = 0,
    bytes_pool_off: u32 = 0,
    patch_id: u16 = 0,
};

pub const DispatchCmd = struct {
    pso: Pipeline,
    binding_start: u32,
    binding_count: u8,
    barrier_before: bool = false,
    use_threadgroups: bool = true,
    grid: [3]u32,
    tg: [3]u32,
    tgmem_len: usize = 0,
    tgmem_idx: u32 = 0,
};

pub const ReplayGraph = struct {
    allocator: std.mem.Allocator,
    cmds: std.ArrayListUnmanaged(DispatchCmd) = .empty,
    bindings: std.ArrayListUnmanaged(SlotBinding) = .empty,
    bytes_pool: std.ArrayListUnmanaged(u8) = .empty,

    pub fn init(allocator: std.mem.Allocator) ReplayGraph {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *ReplayGraph) void {
        self.cmds.deinit(self.allocator);
        self.bindings.deinit(self.allocator);
        self.bytes_pool.deinit(self.allocator);
    }

    pub fn clear(self: *ReplayGraph) void {
        self.cmds.clearRetainingCapacity();
        self.bindings.clearRetainingCapacity();
        self.bytes_pool.clearRetainingCapacity();
    }

    pub fn cmdCount(self: ReplayGraph) usize {
        return self.cmds.items.len;
    }

    pub const CmdBuilder = struct {
        graph: *ReplayGraph,
        binding_start: u32,
        binding_count: u8 = 0,
        tgmem_len: usize = 0,
        tgmem_idx: u32 = 0,

        pub fn bindBuffer(self: *CmdBuilder, slot: u8, buf_handle: *anyopaque, offset: usize) Error!void {
            if (slot >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
            if (self.binding_count == std.math.maxInt(u8)) return Error.BufferSlotOverflow;
            self.graph.bindings.append(self.graph.allocator, .{
                .slot = slot,
                .kind = .buffer,
                .mtl_buf = buf_handle,
                .offset_or_len = offset,
            }) catch return Error.OutOfMemory;
            self.binding_count += 1;
        }

        pub fn bindBytes(self: *CmdBuilder, slot: u8, data: []const u8) Error!void {
            if (slot >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
            if (self.binding_count == std.math.maxInt(u8)) return Error.BufferSlotOverflow;
            if (data.len == 0 or data.len > types.MAX_INLINE_BYTES) return Error.InvalidShape;
            const pool_off: u32 = @intCast(self.graph.bytes_pool.items.len);
            self.graph.bytes_pool.appendSlice(self.graph.allocator, data) catch return Error.OutOfMemory;
            self.graph.bindings.append(self.graph.allocator, .{
                .slot = slot,
                .kind = .inline_bytes,
                .offset_or_len = data.len,
                .bytes_pool_off = pool_off,
            }) catch return Error.OutOfMemory;
            self.binding_count += 1;
        }

        pub fn bindTensor(self: *CmdBuilder, slot: u8, t: Tensor) Error!void {
            if (t.mtl_buf) |b| {
                return self.bindBuffer(slot, b, t.byte_offset);
            } else if (t.inline_ptr) |p| {
                const nb = t.nbytes();
                if (nb == 0 or nb > types.MAX_INLINE_BYTES) return Error.InvalidShape;
                const bytes: [*]const u8 = @ptrCast(p);
                return self.bindBytes(slot, bytes[0..nb]);
            }
            return Error.InvalidShape;
        }

        pub fn bindPatchSlotOffset(self: *CmdBuilder, slot: u8, patch_id: u16, rel_offset: usize) Error!void {
            if (slot >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
            if (self.binding_count == std.math.maxInt(u8)) return Error.BufferSlotOverflow;
            self.graph.bindings.append(self.graph.allocator, .{
                .slot = slot,
                .kind = .patch_tensor,
                .patch_id = patch_id,
                .offset_or_len = rel_offset,
            }) catch return Error.OutOfMemory;
            self.binding_count += 1;
        }

        pub fn bindPatchSlot(self: *CmdBuilder, slot: u8, patch_id: u16) Error!void {
            return self.bindPatchSlotOffset(slot, patch_id, 0);
        }

        pub fn setSharedMem(self: *CmdBuilder, len: usize, idx: u32) void {
            self.tgmem_len = len;
            self.tgmem_idx = idx;
        }

        pub fn finish(
            self: *CmdBuilder,
            pso: Pipeline,
            grid: [3]u32,
            tg: [3]u32,
            use_threadgroups: bool,
            barrier_before: bool,
        ) Error!void {
            self.graph.cmds.append(self.graph.allocator, .{
                .pso = pso,
                .binding_start = self.binding_start,
                .binding_count = self.binding_count,
                .barrier_before = barrier_before,
                .use_threadgroups = use_threadgroups,
                .grid = grid,
                .tg = tg,
                .tgmem_len = self.tgmem_len,
                .tgmem_idx = self.tgmem_idx,
            }) catch return Error.OutOfMemory;
        }
    };

    pub fn beginCmd(self: *ReplayGraph) CmdBuilder {
        return .{
            .graph = self,
            .binding_start = @intCast(self.bindings.items.len),
        };
    }

    /// Replay every recorded dispatch onto `enc` with zero allocations.
    pub fn replay(self: *const ReplayGraph, enc: *Encoder, patch_tensors: []const Tensor) Error!void {
        var last_pso_raw: ?*anyopaque = null;
        for (self.cmds.items) |cmd| {
            if (cmd.pso.vt != enc.vt) return Error.UnsupportedOperation;
            if (cmd.barrier_before) enc.memoryBarrierBuffers();
            if (last_pso_raw != cmd.pso.raw) {
                enc.setPipeline(cmd.pso);
                last_pso_raw = cmd.pso.raw;
            }
            if (cmd.tgmem_len > 0) {
                enc.setThreadgroupMemory(cmd.tgmem_len, cmd.tgmem_idx);
            }
            const start = cmd.binding_start;
            const end = start + cmd.binding_count;
            for (self.bindings.items[start..end]) |b| {
                switch (b.kind) {
                    .buffer => try enc.setBuffer(b.mtl_buf.?, b.offset_or_len, b.slot),
                    .inline_bytes => {
                        const slice = self.bytes_pool.items[b.bytes_pool_off .. b.bytes_pool_off + b.offset_or_len];
                        try enc.setBytes(slice.ptr, slice.len, b.slot);
                    },
                    .patch_tensor => {
                        if (b.patch_id >= patch_tensors.len) return Error.InvalidShape;
                        var pt = patch_tensors[b.patch_id];
                        if (b.offset_or_len > 0) {
                            if (pt.mtl_buf != null) {
                                pt.byte_offset += b.offset_or_len;
                            } else if (pt.inline_ptr) |ip| {
                                const p: [*]const u8 = @ptrCast(ip);
                                pt.inline_ptr = @ptrCast(p + b.offset_or_len);
                            }
                        }
                        try enc.setTensor(pt, b.slot);
                    },
                }
            }
            if (cmd.use_threadgroups) {
                try enc.dispatchThreadgroups(cmd.grid, cmd.tg);
            } else {
                try enc.dispatchThreads(cmd.grid, cmd.tg);
            }
        }
    }
};
