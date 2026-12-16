//! Quicksilver `ReplayGraph`: zero-allocation GPU dispatch replay with patchable dynamic I/O slots.
//!
//! Captures a sequence of kernel dispatches (kernel handle + buffer/inline-bytes bindings + grid/block
//! + shared memory + barriers) once per `(B, Q, seq_bucket)` and replays an entire multi-layer pass
//! directly onto an active `Encoder` with zero heap allocations.

const std = @import("std");
const types = @import("types.zig");
const hal = @import("backend/backend.zig");
const device = @import("device.zig");
const encoder = @import("encoder.zig");
const arena_mod = @import("arena.zig");
const Error = types.Error;
const Pipeline = device.Pipeline;
const Tensor = types.Tensor;
const Encoder = encoder.Encoder;
const Arena = arena_mod.Arena;

pub const ArenaAlloc = struct {
    old_off: usize,
    size: usize,
    first_cmd: u32 = std.math.maxInt(u32),
    last_cmd: u32 = 0,
    new_off: usize = 0,
    used: bool = false,
};

pub const ScheduleResult = struct {
    cmd_waves: []u32,
    n_waves: u32,

    pub fn deinit(self: *ScheduleResult, allocator: std.mem.Allocator) void {
        allocator.free(self.cmd_waves);
        self.cmd_waves = &.{};
        self.n_waves = 0;
    }
};

/// Binary search sorted non-overlapping `allocs` for the allocation covering `off`.
pub fn findArenaAlloc(allocs: []const ArenaAlloc, off: usize) ?usize {
    var lo: usize = 0;
    var hi: usize = allocs.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const al = allocs[mid];
        if (off < al.old_off) {
            hi = mid;
        } else if (off >= al.old_off + al.size) {
            lo = mid + 1;
        } else {
            return mid;
        }
    }
    return null;
}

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
    baked_cmds: std.ArrayListUnmanaged(hal.ReplayCmd) = .empty,
    baked_binds: std.ArrayListUnmanaged(hal.ReplayBind) = .empty,
    baked_vt: ?*const hal.VTable = null,
    baked_last_max_tg: u32 = 1024,
    baked_valid: bool = false,

    pub fn init(allocator: std.mem.Allocator) ReplayGraph {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *ReplayGraph) void {
        self.cmds.deinit(self.allocator);
        self.bindings.deinit(self.allocator);
        self.bytes_pool.deinit(self.allocator);
        self.baked_cmds.deinit(self.allocator);
        self.baked_binds.deinit(self.allocator);
    }

    pub fn clear(self: *ReplayGraph) void {
        self.cmds.clearRetainingCapacity();
        self.bindings.clearRetainingCapacity();
        self.bytes_pool.clearRetainingCapacity();
        self.baked_cmds.clearRetainingCapacity();
        self.baked_binds.clearRetainingCapacity();
        self.baked_vt = null;
        self.baked_valid = false;
    }

    /// Pre-bake flat C-ABI command & binding tables for single-call `VTable.encReplayBatch`
    /// replay (zero per-dispatch FFI crossings and cached Objective-C IMP calls on Metal).
    pub fn bakeReplayBatch(self: *ReplayGraph) Error!void {
        self.baked_valid = false;
        self.baked_cmds.clearRetainingCapacity();
        self.baked_binds.clearRetainingCapacity();
        self.baked_vt = null;
        if (self.cmds.items.len == 0) return;
        if (self.cmds.items.len > std.math.maxInt(u32) or self.bindings.items.len > std.math.maxInt(u32)) return;

        const vt = self.cmds.items[0].pso.vt;
        if (vt.encReplayBatch == null) return;

        self.baked_cmds.ensureTotalCapacity(self.allocator, self.cmds.items.len) catch return Error.OutOfMemory;
        self.baked_binds.ensureTotalCapacity(self.allocator, self.bindings.items.len) catch return Error.OutOfMemory;

        for (self.cmds.items) |cmd| {
            if (cmd.pso.vt != vt) return;
            if (@as(u64, cmd.binding_start) + @as(u64, cmd.binding_count) > self.bindings.items.len) return;
            if (cmd.grid[0] == 0 or cmd.grid[1] == 0 or cmd.grid[2] == 0) return;
            const tg: [3]u32 = if (cmd.use_threadgroups)
                cmd.tg
            else
                .{ @min(cmd.tg[0], cmd.grid[0]), @min(cmd.tg[1], cmd.grid[1]), @min(cmd.tg[2], cmd.grid[2]) };
            const tg_total: u64 = @as(u64, tg[0]) *| @as(u64, tg[1]) *| @as(u64, tg[2]);
            if (tg_total == 0 or tg_total > cmd.pso.max_tg_threads) return;
            self.baked_cmds.appendAssumeCapacity(.{
                .pso = cmd.pso.raw,
                .binding_start = cmd.binding_start,
                .binding_count = cmd.binding_count,
                .barrier_before = if (cmd.barrier_before) 1 else 0,
                .use_threadgroups = if (cmd.use_threadgroups) 1 else 0,
                .grid = cmd.grid,
                .tg = tg,
                .tgmem_len = cmd.tgmem_len,
                .tgmem_idx = cmd.tgmem_idx,
            });
        }
        for (self.bindings.items) |b| {
            if (b.slot >= types.MAX_METAL_BUFFERS) return;
            if (b.kind == .buffer and b.mtl_buf == null) return;
            if (b.kind == .inline_bytes) {
                if (b.offset_or_len == 0 or b.offset_or_len > types.MAX_INLINE_BYTES) return;
                if (@as(usize, b.bytes_pool_off) > self.bytes_pool.items.len or
                    b.offset_or_len > self.bytes_pool.items.len - @as(usize, b.bytes_pool_off)) return;
            }
            self.baked_binds.appendAssumeCapacity(.{
                .mtl_buf = b.mtl_buf,
                .offset_or_len = b.offset_or_len,
                .bytes_pool_off = b.bytes_pool_off,
                .patch_id = b.patch_id,
                .slot = b.slot,
                .kind = @intFromEnum(b.kind),
            });
        }
        self.baked_vt = vt;
        self.baked_last_max_tg = self.cmds.items[self.cmds.items.len - 1].pso.max_tg_threads;
        self.baked_valid = true;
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
        self.baked_valid = false;
        return .{
            .graph = self,
            .binding_start = @intCast(self.bindings.items.len),
        };
    }

    pub const BarrierMode = enum(u8) {
        /// Emit `memoryBarrierBuffers()` only on scheduled wave transitions (`cmd.barrier_before`).
        scheduled,
        /// Emit zero barriers (caller owns a serial compute encoder).
        none,
        /// Emit a barrier before every dispatch `ci > 0` (conservative fallback for unmodeled aliasing).
        every_cmd,
    };

    /// Replay every recorded dispatch onto `enc` with zero allocations.
    pub fn replay(self: *const ReplayGraph, enc: *Encoder, patch_tensors: []const Tensor) Error!void {
        return self.replayWithMode(enc, patch_tensors, .scheduled);
    }

    /// Replay every recorded dispatch onto `enc` using the requested barrier emission policy.
    pub fn replayWithMode(
        self: *const ReplayGraph,
        enc: *Encoder,
        patch_tensors: []const Tensor,
        barrier_mode: BarrierMode,
    ) Error!void {
        if (self.baked_valid and
            enc.raw != null and
            enc.recorder == null and
            enc.vt.encReplayBatch != null and
            self.baked_vt == enc.vt and
            self.baked_cmds.items.len == self.cmds.items.len and
            self.baked_binds.items.len == self.bindings.items.len and
            patch_tensors.len <= 128)
        {
            var c_patches: [128]hal.ReplayPatchTensor = undefined;
            var all_buf_patches = true;
            for (patch_tensors, 0..) |pt, i| {
                if (pt.mtl_buf == null) {
                    all_buf_patches = false;
                    break;
                }
                c_patches[i] = .{ .mtl_buf = pt.mtl_buf, .byte_offset = pt.byte_offset };
            }
            if (all_buf_patches) {
                const replay_batch_fn = enc.vt.encReplayBatch.?;
                const mode_u8: u8 = switch (barrier_mode) {
                    .scheduled => 0,
                    .none => 1,
                    .every_cmd => 2,
                };
                try replay_batch_fn(
                    enc.raw.?,
                    self.baked_cmds.items.ptr,
                    @intCast(self.baked_cmds.items.len),
                    self.baked_binds.items.ptr,
                    @intCast(self.baked_binds.items.len),
                    if (self.bytes_pool.items.len > 0) self.bytes_pool.items.ptr else null,
                    self.bytes_pool.items.len,
                    if (patch_tensors.len > 0) &c_patches else null,
                    @intCast(patch_tensors.len),
                    mode_u8,
                );
                enc.current_max_tg = self.baked_last_max_tg;
                enc.dispatch_count += @intCast(self.baked_cmds.items.len);
                return;
            }
        }

        var last_pso_raw: ?*anyopaque = null;
        for (self.cmds.items, 0..) |cmd, ci| {
            if (cmd.pso.vt != enc.vt) return Error.UnsupportedOperation;
            const do_barrier = switch (barrier_mode) {
                .scheduled => cmd.barrier_before,
                .none => false,
                .every_cmd => ci > 0,
            };
            if (do_barrier) enc.memoryBarrierBuffers();
            if (last_pso_raw != cmd.pso.raw) {
                enc.setPipeline(cmd.pso);
                last_pso_raw = cmd.pso.raw;
            }
            if (cmd.tgmem_len > 0) {
                enc.setThreadgroupMemory(cmd.tgmem_len, cmd.tgmem_idx);
            }
            const start = cmd.binding_start;
            const end = start + cmd.binding_count;
            if (enc.raw != null and enc.recorder == null and enc.vt.encSetBuffers != null) {
                const raw_enc = enc.raw.?;
                const set_bufs_fn = enc.vt.encSetBuffers.?;
                var run_bufs: [types.MAX_METAL_BUFFERS]*anyopaque = undefined;
                var run_offs: [types.MAX_METAL_BUFFERS]usize = undefined;
                var run_start: u32 = 0;
                var run_len: u32 = 0;

                for (self.bindings.items[start..end]) |b| {
                    var resolved_buf: ?*anyopaque = null;
                    var resolved_off: usize = 0;
                    switch (b.kind) {
                        .buffer => {
                            resolved_buf = b.mtl_buf.?;
                            resolved_off = b.offset_or_len;
                        },
                        .inline_bytes => {
                            if (run_len > 0) {
                                set_bufs_fn(raw_enc, &run_bufs, &run_offs, run_start, run_len);
                                run_len = 0;
                            }
                            if (b.slot >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
                            const slice = self.bytes_pool.items[b.bytes_pool_off .. b.bytes_pool_off + b.offset_or_len];
                            if (slice.len == 0 or slice.len > types.MAX_INLINE_BYTES) return Error.InvalidShape;
                            enc.vt.encSetBytes(raw_enc, slice.ptr, slice.len, b.slot);
                            continue;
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
                            if (pt.mtl_buf) |mb| {
                                resolved_buf = mb;
                                resolved_off = pt.byte_offset;
                            } else {
                                if (run_len > 0) {
                                    set_bufs_fn(raw_enc, &run_bufs, &run_offs, run_start, run_len);
                                    run_len = 0;
                                }
                                try enc.setTensor(pt, b.slot);
                                continue;
                            }
                        },
                    }
                    if (b.slot >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
                    if (run_len > 0 and b.slot == run_start + run_len and run_len < types.MAX_METAL_BUFFERS) {
                        run_bufs[run_len] = resolved_buf.?;
                        run_offs[run_len] = resolved_off;
                        run_len += 1;
                    } else {
                        if (run_len > 0) {
                            set_bufs_fn(raw_enc, &run_bufs, &run_offs, run_start, run_len);
                        }
                        run_start = b.slot;
                        run_bufs[0] = resolved_buf.?;
                        run_offs[0] = resolved_off;
                        run_len = 1;
                    }
                }
                if (run_len > 0) {
                    set_bufs_fn(raw_enc, &run_bufs, &run_offs, run_start, run_len);
                }
            } else {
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
            }
            if (cmd.use_threadgroups) {
                try enc.dispatchThreadgroups(cmd.grid, cmd.tg);
            } else {
                try enc.dispatchThreads(cmd.grid, cmd.tg);
            }
        }
    }

    /// Optimal deterministic BFS level-order concurrent scheduler with exact RAW/WAW/WAR barriers.
    /// - `cap_raw` arena allocations use recorded read (`!b.is_write`) vs write (`b.is_write`) edges.
    /// - Dynamic `.patch_tensor` slots (`0..in_count-1`) and mutable external `.buffer` bindings track
    ///   hazards on the base `mtl_buf` handle so aliased sub-slices (`byte_offset != 0`) never miss a barrier.
    /// - Static model weights / `const_arena` / `inline_bytes` are immutable read-only (zero barriers).
    /// Stably reorders `self.cmds` by wave level, sets `barrier_before` ONLY on wave transitions,
    /// and returns `cmd_waves` (allocated with `self.allocator`) + `n_waves` for arena compaction.
    pub fn scheduleConcurrentGraph(
        self: *ReplayGraph,
        allocs: []const ArenaAlloc,
        cap_raw: *anyopaque,
        in_count: usize,
        enable_concurrent: bool,
    ) Error!ScheduleResult {
        return self.scheduleConcurrentGraphWithPatchBufs(allocs, cap_raw, in_count, &.{}, enable_concurrent);
    }

    pub fn scheduleConcurrentGraphWithPatchBufs(
        self: *ReplayGraph,
        allocs: []const ArenaAlloc,
        cap_raw: *anyopaque,
        in_count: usize,
        patch_bufs: []const ?*anyopaque,
        enable_concurrent: bool,
    ) Error!ScheduleResult {
        const a_mem = self.allocator;
        self.baked_valid = false;
        const n_cmds = self.cmds.items.len;
        const cmd_waves = a_mem.alloc(u32, n_cmds) catch return Error.OutOfMemory;
        errdefer a_mem.free(cmd_waves);
        if (n_cmds == 0) return .{ .cmd_waves = cmd_waves, .n_waves = 0 };

        if (!enable_concurrent) {
            for (0..n_cmds) |ci| {
                cmd_waves[ci] = @intCast(ci);
                self.cmds.items[ci].barrier_before = (ci > 0);
            }
            return .{ .cmd_waves = cmd_waves, .n_waves = @intCast(n_cmds) };
        }

        // Collect unique external (non-cap_raw) base Metal buffer handles that are either:
        // (1) written by at least one `.buffer` binding, or
        // (2) backing any `.patch_tensor` slot (`patch_bufs`).
        // Unifying on base `mtl_buf` guarantees exact RAW/WAW/WAR barriers for aliased views/slices
        // (`byte_offset != 0`) across patch slots and external buffers while keeping immutable weights zero-barrier.
        var ext_bufs: std.ArrayListUnmanaged(*anyopaque) = .empty;
        defer ext_bufs.deinit(a_mem);
        for (self.bindings.items) |b| {
            if (b.kind == .buffer and b.is_write) {
                if (b.mtl_buf) |mb| {
                    if (mb != cap_raw) {
                        var already_seen = false;
                        for (ext_bufs.items) |existing| {
                            if (existing == mb) {
                                already_seen = true;
                                break;
                            }
                        }
                        if (!already_seen) {
                            ext_bufs.append(a_mem, mb) catch return Error.OutOfMemory;
                        }
                    }
                }
            }
        }
        for (patch_bufs) |pb_opt| {
            if (pb_opt) |mb| {
                if (mb != cap_raw) {
                    var already_seen = false;
                    for (ext_bufs.items) |existing| {
                        if (existing == mb) {
                            already_seen = true;
                            break;
                        }
                    }
                    if (!already_seen) {
                        ext_bufs.append(a_mem, mb) catch return Error.OutOfMemory;
                    }
                }
            }
        }

        const patch_res = a_mem.alloc(usize, in_count) catch return Error.OutOfMemory;
        defer a_mem.free(patch_res);
        for (0..in_count) |pi| {
            var mapped: usize = allocs.len + pi;
            if (pi < patch_bufs.len) {
                if (patch_bufs[pi]) |mb| {
                    if (mb != cap_raw) {
                        for (ext_bufs.items, 0..) |existing, ei| {
                            if (existing == mb) {
                                mapped = allocs.len + in_count + ei;
                                break;
                            }
                        }
                    }
                }
            }
            patch_res[pi] = mapped;
        }

        const n_res = allocs.len + in_count + ext_bufs.items.len;
        const last_write_lvl = a_mem.alloc(i32, n_res) catch return Error.OutOfMemory;
        defer a_mem.free(last_write_lvl);
        @memset(last_write_lvl, -1);

        const max_read_lvl = a_mem.alloc(i32, n_res) catch return Error.OutOfMemory;
        defer a_mem.free(max_read_lvl);
        @memset(max_read_lvl, -1);

        const orig_lvl = a_mem.alloc(i32, n_cmds) catch return Error.OutOfMemory;
        defer a_mem.free(orig_lvl);

        var max_lvl_so_far: i32 = -1;
        for (self.cmds.items, 0..) |cmd, ci| {
            var lvl: i32 = 0;
            if (cmd.barrier_before and max_lvl_so_far >= 0) {
                lvl = @max(lvl, max_lvl_so_far + 1);
            }
            const start = cmd.binding_start;
            const end = start + cmd.binding_count;
            for (self.bindings.items[start..end]) |b| {
                var res_id: usize = undefined;
                var is_w: bool = true;
                if (b.kind == .buffer and b.mtl_buf == cap_raw) {
                    res_id = findArenaAlloc(allocs, b.offset_or_len) orelse return Error.InvalidShape;
                    is_w = b.is_write;
                } else if (b.kind == .patch_tensor) {
                    if (b.patch_id >= in_count) return Error.InvalidShape;
                    res_id = patch_res[b.patch_id];
                    is_w = b.is_write;
                } else if (b.kind == .buffer and ext_bufs.items.len > 0) {
                    const mb = b.mtl_buf orelse continue;
                    var ext_idx: ?usize = null;
                    for (ext_bufs.items, 0..) |existing, ei| {
                        if (existing == mb) {
                            ext_idx = ei;
                            break;
                        }
                    }
                    if (ext_idx) |ei| {
                        res_id = allocs.len + in_count + ei;
                        is_w = b.is_write;
                    } else {
                        continue;
                    }
                } else {
                    continue;
                }
                if (is_w) {
                    if (last_write_lvl[res_id] >= 0) lvl = @max(lvl, last_write_lvl[res_id] + 1);
                    if (max_read_lvl[res_id] >= 0) lvl = @max(lvl, max_read_lvl[res_id] + 1);
                } else {
                    if (last_write_lvl[res_id] >= 0) lvl = @max(lvl, last_write_lvl[res_id] + 1);
                }
            }
            orig_lvl[ci] = lvl;
            if (lvl > max_lvl_so_far) max_lvl_so_far = lvl;
            for (self.bindings.items[start..end]) |b| {
                var res_id: usize = undefined;
                var is_w: bool = true;
                if (b.kind == .buffer and b.mtl_buf == cap_raw) {
                    res_id = findArenaAlloc(allocs, b.offset_or_len) orelse return Error.InvalidShape;
                    is_w = b.is_write;
                } else if (b.kind == .patch_tensor) {
                    res_id = patch_res[b.patch_id];
                    is_w = b.is_write;
                } else if (b.kind == .buffer and ext_bufs.items.len > 0) {
                    const mb = b.mtl_buf orelse continue;
                    var ext_idx: ?usize = null;
                    for (ext_bufs.items, 0..) |existing, ei| {
                        if (existing == mb) {
                            ext_idx = ei;
                            break;
                        }
                    }
                    if (ext_idx) |ei| {
                        res_id = allocs.len + in_count + ei;
                        is_w = b.is_write;
                    } else {
                        continue;
                    }
                } else {
                    continue;
                }
                if (is_w) {
                    if (lvl > last_write_lvl[res_id]) last_write_lvl[res_id] = lvl;
                } else {
                    if (lvl > max_read_lvl[res_id]) max_read_lvl[res_id] = lvl;
                }
            }
        }

        // Stably sort commands by `(orig_lvl[idx], idx)` (BFS level order, 100% deterministic).
        const perm = a_mem.alloc(usize, n_cmds) catch return Error.OutOfMemory;
        defer a_mem.free(perm);
        for (0..n_cmds) |i| perm[i] = i;
        const PermSort = struct {
            lvls: []const i32,
            pub fn lessThan(ctx: @This(), lhs: usize, rhs: usize) bool {
                if (ctx.lvls[lhs] != ctx.lvls[rhs]) return ctx.lvls[lhs] < ctx.lvls[rhs];
                return lhs < rhs;
            }
        };
        std.mem.sort(usize, perm, PermSort{ .lvls = orig_lvl }, PermSort.lessThan);

        const sorted_cmds = a_mem.alloc(DispatchCmd, n_cmds) catch return Error.OutOfMemory;
        defer a_mem.free(sorted_cmds);
        var max_wave: u32 = 0;
        for (perm, 0..) |orig_i, k| {
            var c = self.cmds.items[orig_i];
            const w: u32 = @intCast(orig_lvl[orig_i]);
            c.barrier_before = (k > 0 and orig_lvl[orig_i] > orig_lvl[perm[k - 1]]);
            sorted_cmds[k] = c;
            cmd_waves[k] = w;
            if (w > max_wave) max_wave = w;
        }
        @memcpy(self.cmds.items, sorted_cmds);
        return .{ .cmd_waves = cmd_waves, .n_waves = max_wave + 1 };
    }

    /// Wave-aware first-fit buffer compaction onto a tight resident `target_arena`.
    /// Computes exact `[first_wave, last_wave]` liveness intervals for every `cap_raw` allocation,
    /// packs non-overlapping intervals onto 256-byte-aligned offsets in `target_arena`, and remaps
    /// every matching `ReplayGraph` binding and `out_specs` entry. Returns compacted high-water bytes.
    pub fn compactGraphArena(
        self: *ReplayGraph,
        out_specs: []Tensor,
        allocs: []ArenaAlloc,
        cmd_waves: []const u32,
        cap_raw: *anyopaque,
        target_arena: *Arena,
    ) Error!usize {
        if (cmd_waves.len < self.cmds.items.len) return Error.InvalidShape;
        const a_mem = self.allocator;
        // 1. Compute exact [first_wave, last_wave] liveness interval for every allocation in `cap_raw`.
        for (self.cmds.items, 0..) |cmd, ci| {
            const w_u32: u32 = cmd_waves[ci];
            const start = cmd.binding_start;
            const end = start + cmd.binding_count;
            for (self.bindings.items[start..end]) |b| {
                if (b.kind == .buffer and b.mtl_buf == cap_raw) {
                    const ai = findArenaAlloc(allocs, b.offset_or_len) orelse return Error.InvalidShape;
                    allocs[ai].used = true;
                    if (w_u32 < allocs[ai].first_cmd) allocs[ai].first_cmd = w_u32;
                    if (w_u32 > allocs[ai].last_cmd) allocs[ai].last_cmd = w_u32;
                }
            }
        }
        for (out_specs) |os| {
            if (os.mtl_buf == cap_raw) {
                const ai = findArenaAlloc(allocs, os.byte_offset) orelse return Error.InvalidShape;
                allocs[ai].used = true;
                if (allocs[ai].first_cmd == std.math.maxInt(u32)) allocs[ai].first_cmd = 0;
                allocs[ai].last_cmd = std.math.maxInt(u32);
            }
        }

        // 2. Sort used allocation indices by (first_cmd, old_off) for greedy first-fit interval packing.
        var order: std.ArrayListUnmanaged(usize) = .empty;
        defer order.deinit(a_mem);
        for (allocs, 0..) |al, i| {
            if (al.used) order.append(a_mem, i) catch return Error.OutOfMemory;
        }
        const SortCtx = struct {
            items: []const ArenaAlloc,
            pub fn lessThan(ctx: @This(), lhs: usize, rhs: usize) bool {
                const la = ctx.items[lhs];
                const rb = ctx.items[rhs];
                if (la.first_cmd != rb.first_cmd) return la.first_cmd < rb.first_cmd;
                return la.old_off < rb.old_off;
            }
        };
        std.mem.sort(usize, order.items, SortCtx{ .items = allocs }, SortCtx.lessThan);

        const LiveBlock = struct {
            start: usize,
            end: usize,
            last_cmd: u32,
        };
        var active: std.ArrayListUnmanaged(LiveBlock) = .empty;
        defer active.deinit(a_mem);

        const target_cap = target_arena.capacity();
        var compacted_hw: usize = 0;
        for (order.items) |ai| {
            const cur = &allocs[ai];
            // Expire any block strictly dead BEFORE `cur.first_cmd` (strict `<` prevents aliasing
            // an input and output of the same wave/dispatch).
            var w_idx: usize = 0;
            for (active.items) |blk| {
                if (blk.last_cmd >= cur.first_cmd) {
                    active.items[w_idx] = blk;
                    w_idx += 1;
                }
            }
            active.items.len = w_idx;

            // Find lowest 256-byte-aligned gap `[cand, cand + cur.size)` (active is kept sorted by `start`).
            var cand: usize = 0;
            var insert_pos: usize = active.items.len;
            for (active.items, 0..) |blk, bi| {
                const check_end = std.math.add(usize, cand, cur.size) catch return Error.ArenaOutOfMemory;
                if (check_end <= blk.start) {
                    insert_pos = bi;
                    break;
                }
                if (blk.end > cand) {
                    cand = types.alignUp(blk.end, arena_mod.ARENA_ALIGN);
                }
            }
            const cand_end = std.math.add(usize, cand, cur.size) catch return Error.ArenaOutOfMemory;
            if (cand_end > target_cap) return Error.ArenaOutOfMemory;
            cur.new_off = cand;
            if (cand_end > compacted_hw) compacted_hw = cand_end;
            active.insert(a_mem, insert_pos, .{
                .start = cand,
                .end = cand_end,
                .last_cmd = cur.last_cmd,
            }) catch return Error.OutOfMemory;
        }

        // 3. Remap every ReplayGraph binding + out_spec from `cap_raw` -> `target_arena.buf.raw`.
        self.baked_valid = false;
        const dst_raw = target_arena.buf.raw;
        const dst_ptr = target_arena.buf.ptr;
        for (self.bindings.items) |*b| {
            if (b.kind == .buffer and b.mtl_buf == cap_raw) {
                const ai = findArenaAlloc(allocs, b.offset_or_len) orelse return Error.InvalidShape;
                const delta = b.offset_or_len - allocs[ai].old_off;
                b.mtl_buf = dst_raw;
                b.offset_or_len = allocs[ai].new_off + delta;
            }
        }
        for (out_specs) |*os| {
            if (os.mtl_buf == cap_raw) {
                const ai = findArenaAlloc(allocs, os.byte_offset) orelse return Error.InvalidShape;
                const delta = os.byte_offset - allocs[ai].old_off;
                os.mtl_buf = dst_raw;
                os.byte_offset = allocs[ai].new_off + delta;
                os.host_ptr = if (dst_ptr) |p| p + os.byte_offset else null;
            }
        }
        return compacted_hw;
    }
};
