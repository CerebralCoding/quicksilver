//! Quicksilver — Standalone Zig + Public Apple Metal GPU Compute Runtime.
//!
//! Zero MLX dependency. Provides direct `MTLComputeCommandEncoder` dispatch, static bump-pointer
//! scratch `Arena`, 16 KB zero-copy `WrapCache`, `ReplayGraph`, Metal 4.0 / NAX MPP compilation,
//! `CustomKernel` (100% MLX `metal_kernel` MSL compatible), and foundation `ops`.

const std = @import("std");

pub const types = @import("types.zig");
pub const device = @import("device.zig");
pub const buffer = @import("buffer.zig");
pub const arena = @import("arena.zig");
pub const encoder = @import("encoder.zig");
pub const custom_kernel = @import("custom_kernel.zig");
pub const ops = @import("ops.zig");
pub const replay = @import("replay.zig");

pub const Error = types.Error;
pub const DType = types.DType;
pub const MathMode = types.MathMode;
pub const Tensor = types.Tensor;
pub const Device = device.Device;
pub const DeviceInfo = device.DeviceInfo;
pub const Queue = device.Queue;
pub const SharedEvent = device.SharedEvent;
pub const Pipeline = device.Pipeline;
pub const PipelineCache = device.PipelineCache;
pub const Buffer = buffer.Buffer;
pub const WrapCache = buffer.WrapCache;
pub const Arena = arena.Arena;
pub const ArenaMark = arena.ArenaMark;
pub const CommandBuffer = encoder.CommandBuffer;
pub const Encoder = encoder.Encoder;
pub const GpuTiming = encoder.GpuTiming;
pub const ReplayGraph = replay.ReplayGraph;

pub const lastError = device.lastError;
pub const f32ToBf16 = types.f32ToBf16;
pub const bf16ToF32 = types.bf16ToF32;

/// Convenience runtime context bundling `Device`, `Queue`, `PipelineCache`, and `WrapCache`.
pub const Context = struct {
    allocator: std.mem.Allocator,
    dev: Device,
    queue: Queue,
    pipelines: PipelineCache,
    wraps: WrapCache,

    pub fn init(allocator: std.mem.Allocator) Error!Context {
        var dev = try Device.initDefault();
        errdefer dev.deinit();
        const queue = try dev.createQueue();
        return .{
            .allocator = allocator,
            .dev = dev,
            .queue = queue,
            .pipelines = PipelineCache.init(allocator),
            .wraps = WrapCache.init(allocator),
        };
    }

    pub fn deinit(self: *Context) void {
        self.wraps.deinit();
        self.pipelines.deinit();
        self.queue.deinit();
        self.dev.deinit();
    }

    pub fn beginCommandBuffer(self: *Context, unretained: bool) Error!CommandBuffer {
        return CommandBuffer.begin(self.queue, unretained);
    }

    pub fn createArena(self: *Context, capacity_bytes: usize) Error!Arena {
        return Arena.init(self.dev, capacity_bytes);
    }

    pub fn allocBuffer(self: *Context, length: usize) Error!Buffer {
        return Buffer.alloc(self.dev, length);
    }
};
