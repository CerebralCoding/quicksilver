//! `quicksilver.ext.KvPool` — High-Level Paged KV Cache Pool Manager.
//!
//! Pre-allocates paged K/V GPU buffers `[num_pages, page_size, hkv, head_dim]` per attention layer,
//! tracks free physical pages, assigns per-sequence block tables, and generates flat `slot_mapping`
//! indices for `ext.llm.ropePagedKvAppend` and `ext.llm.pagedGqaAttention` with zero runtime mallocs!

const std = @import("std");
const types = @import("../types.zig");
const device = @import("../device.zig");
const buffer = @import("../buffer.zig");
const Error = types.Error;
const DType = types.DType;
const Tensor = types.Tensor;
const Buffer = buffer.Buffer;

pub const KvPoolConfig = struct {
    num_layers: u32,
    num_pages: u32,
    page_size: u32 = 16,
    num_kv_heads: u32,
    head_dim: u32,
    dtype: DType = .bfloat16,
};

pub const KvPool = struct {
    allocator: std.mem.Allocator,
    cfg: KvPoolConfig,
    k_bufs: []Buffer,
    v_bufs: []Buffer,
    free_stack: []u32,
    free_top: usize,

    pub fn init(allocator: std.mem.Allocator, dev: device.Device, cfg: KvPoolConfig) Error!KvPool {
        if (cfg.num_layers == 0 or cfg.num_pages == 0 or cfg.page_size == 0 or cfg.num_kv_heads == 0 or cfg.head_dim == 0) {
            return Error.InvalidShape;
        }
        const elems_per_layer = std.math.mul(usize, cfg.num_pages, std.math.mul(usize, cfg.page_size, std.math.mul(usize, cfg.num_kv_heads, cfg.head_dim) catch return Error.InvalidShape) catch return Error.InvalidShape) catch return Error.InvalidShape;
        const bytes_per_layer = std.math.mul(usize, elems_per_layer, cfg.dtype.byteSize()) catch return Error.InvalidShape;

        const k_bufs = allocator.alloc(Buffer, cfg.num_layers) catch return Error.OutOfMemory;
        errdefer allocator.free(k_bufs);
        const v_bufs = allocator.alloc(Buffer, cfg.num_layers) catch return Error.OutOfMemory;
        errdefer allocator.free(v_bufs);

        var allocated: usize = 0;
        errdefer for (0..allocated) |i| {
            k_bufs[i].deinit();
            v_bufs[i].deinit();
        };
        for (0..cfg.num_layers) |i| {
            k_bufs[i] = try Buffer.alloc(dev, bytes_per_layer);
            v_bufs[i] = Buffer.alloc(dev, bytes_per_layer) catch |err| {
                k_bufs[i].deinit();
                return err;
            };
            allocated = i + 1;
        }

        const free_stack = allocator.alloc(u32, cfg.num_pages) catch return Error.OutOfMemory;
        // Push pages in reverse so pop() hands out 0, 1, 2, ... sequentially.
        for (0..cfg.num_pages) |i| {
            free_stack[i] = @intCast(cfg.num_pages - 1 - i);
        }

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .k_bufs = k_bufs,
            .v_bufs = v_bufs,
            .free_stack = free_stack,
            .free_top = cfg.num_pages,
        };
    }

    pub fn deinit(self: *KvPool) void {
        for (self.k_bufs) |*b| b.deinit();
        for (self.v_bufs) |*b| b.deinit();
        self.allocator.free(self.k_bufs);
        self.allocator.free(self.v_bufs);
        self.allocator.free(self.free_stack);
    }

    pub fn freePageCount(self: KvPool) usize {
        return self.free_top;
    }

    pub fn allocPage(self: *KvPool) Error!u32 {
        if (self.free_top == 0) return Error.ArenaOutOfMemory;
        self.free_top -= 1;
        return self.free_stack[self.free_top];
    }

    pub fn freePage(self: *KvPool, page_id: u32) void {
        std.debug.assert(page_id < self.cfg.num_pages);
        std.debug.assert(self.free_top < self.cfg.num_pages);
        self.free_stack[self.free_top] = page_id;
        self.free_top += 1;
    }

    pub fn kTensor(self: KvPool, layer_idx: usize) Error!Tensor {
        if (layer_idx >= self.k_bufs.len) return Error.InvalidShape;
        return self.k_bufs[layer_idx].asTensor(&.{
            @intCast(self.cfg.num_pages),
            @intCast(self.cfg.page_size),
            @intCast(self.cfg.num_kv_heads),
            @intCast(self.cfg.head_dim),
        }, self.cfg.dtype);
    }

    pub fn vTensor(self: KvPool, layer_idx: usize) Error!Tensor {
        if (layer_idx >= self.v_bufs.len) return Error.InvalidShape;
        return self.v_bufs[layer_idx].asTensor(&.{
            @intCast(self.cfg.num_pages),
            @intCast(self.cfg.page_size),
            @intCast(self.cfg.num_kv_heads),
            @intCast(self.cfg.head_dim),
        }, self.cfg.dtype);
    }

    /// Flat `[total_slots, hkv, head_dim]` view for `ext.llm.ropePagedKvAppend`.
    pub fn kFlatTensor(self: KvPool, layer_idx: usize) Error!Tensor {
        if (layer_idx >= self.k_bufs.len) return Error.InvalidShape;
        return self.k_bufs[layer_idx].asTensor(&.{
            @intCast(self.cfg.num_pages * self.cfg.page_size),
            @intCast(self.cfg.num_kv_heads),
            @intCast(self.cfg.head_dim),
        }, self.cfg.dtype);
    }

    pub fn vFlatTensor(self: KvPool, layer_idx: usize) Error!Tensor {
        if (layer_idx >= self.v_bufs.len) return Error.InvalidShape;
        return self.v_bufs[layer_idx].asTensor(&.{
            @intCast(self.cfg.num_pages * self.cfg.page_size),
            @intCast(self.cfg.num_kv_heads),
            @intCast(self.cfg.head_dim),
        }, self.cfg.dtype);
    }
};
