//! Quicksilver `ReplayGraph`: zero-allocation Metal dispatch replay with patchable dynamic I/O slots.
//!
//! Captures a sequence of Metal dispatches (PSO + buffer/inline-bytes bindings + grid/threadgroup +
//! barriers) once per `(B, Q, seq_bucket)` and replays an entire 40-layer decode pass directly into a
//! single `MTLComputeCommandEncoder` in `< 0.10 ms` CPU time — zero MLX, zero graph construction,
//! zero heap allocations!

const std = @import("std");
const types = @import("types.zig");
const device = @import("device.zig");
const encoder = @import("encoder.zig");
const Error = types.Error;
const Pipeline = device.Pipeline;
const Tensor = types.Tensor;
const Encoder = encoder.Encoder;

pub const BindingKind = enum(u8) {
    /// Static `MTLBuffer` + byte offset (weights, static arena activations, KV pool).
    buffer = 0,
    /// Static inline bytes copied into the ReplayGraph's byte pool (`setBytes`).
    inline_bytes = 1,
    /// Dynamic patchable input/output slot resolved from `patch_tensors[patch_id]` at replay time.
    patch_tensor = 2,
};

pub const SlotBinding = struct {
    slot: u8 = 0,
    kind: BindingKind = .buffer,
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
    cmds: std.ArrayListUnmanaged(DispatchCmd) = .{},
    bindings: std.ArrayListUnmanaged(SlotBinding) = .{},
    bytes_pool: std.ArrayListUnmanaged(u8) = .{},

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

        pub fn bindBuffer(self: *CmdBuilder, slot: u8, mtl_buf: *anyopaque, offset: usize) Error!void {
            if (slot >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
            self.graph.bindings.append(self.graph.allocator, .{
                .slot = slot,
                .kind = .buffer,
                .mtl_buf = mtl_buf,
                .offset_or_len = offset,
            }) catch return Error.OutOfMemory;
            self.binding_count += 1;
        }

        pub fn bindBytes(self: *CmdBuilder, slot: u8, data: []const u8) Error!void {
            if (slot >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
            if (data.len > types.MAX_INLINE_BYTES) return Error.InvalidShape;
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
                const bytes: [*]const u8 = @ptrCast(p);
                return self.bindBytes(slot, bytes[0..t.nbytes()]);
            }
            return Error.InvalidShape;
        }

        pub fn bindPatchSlot(self: *CmdBuilder, slot: u8, patch_id: u16) Error!void {
            if (slot >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
            self.graph.bindings.append(self.graph.allocator, .{
                .slot = slot,
                .kind = .patch_tensor,
                .patch_id = patch_id,
            }) catch return Error.OutOfMemory;
            self.binding_count += 1;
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
                        try enc.setTensor(patch_tensors[b.patch_id], b.slot);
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
