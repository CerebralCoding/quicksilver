// SPDX-License-Identifier: Apache-2.0
//! Quicksilver — Standalone Multi-Backend Zig GPU Compute Runtime for LLM Inference.
//!
//! Zero MLX dependency. High-level backend-agnostic API (`Context`, `Device`, `Stream`, `Buffer`,
//! `Arena`, `Tensor`, `Event`, `Encoder`, `ReplayGraph`, `CustomKernel`, `ops`) backed by a
//! pluggable Hardware Abstraction Layer (`backend/backend.zig`):
//!   - Apple Metal 3.2 / 4.0 (NAX MPP) — production backend
//!   - NVIDIA CUDA (NVRTC / Tensor Cores / CUDA Graphs) — portable VTable contract
//!   - AMD ROCm / HIP (hipRTC / MFMA / HIP Graphs) — portable VTable contract

const std = @import("std");

pub const backend = @import("backend/backend.zig");
pub const ext = @import("ext/root.zig");
pub const mlx = @import("mlx_compat/mlx.zig");
pub const types = @import("types.zig");
pub const device = @import("device.zig");
pub const buffer = @import("buffer.zig");
pub const pool = @import("pool.zig");
pub const arena = @import("arena.zig");
pub const encoder = @import("encoder.zig");
pub const custom_kernel = @import("custom_kernel.zig");
pub const ops = @import("ops.zig");
pub const llm = @import("llm.zig");
pub const mlx_nax_gemm = @import("mlx_nax_gemm.zig");
pub const mlx_nax_qmm = @import("mlx_nax_qmm.zig");
pub const mlx_nax_sdpa = @import("mlx_nax_sdpa.zig");
pub const replay = @import("replay.zig");
pub const weights = @import("weights.zig");
pub const SafetensorsFile = weights.SafetensorsFile;
pub const ShardedSafetensors = weights.ShardedSafetensors;
pub const AlignedWeightArena = weights.AlignedWeightArena;

pub const BackendKind = backend.BackendKind;
pub const BackendRegistry = backend.registry;
pub const loadBackendPlugin = backend.registry.loadBackendPlugin;
pub const discoverBackends = backend.registry.discoverBackends;
pub const registerBackendVTable = backend.registry.registerVTable;
pub const MatrixAccel = backend.MatrixAccel;
pub const MemoryDomain = backend.MemoryDomain;
pub const KernelLanguage = backend.KernelLanguage;
pub const KernelBundle = backend.KernelBundle;

pub const Error = types.Error;
pub const DType = types.DType;
pub const MathMode = types.MathMode;
pub const MathOrder = types.MathOrder;
pub const getMathOrder = types.getMathOrder;
pub const setMathOrder = types.setMathOrder;
pub const isMlxMathOrder = types.isMlxMathOrder;
pub const Tensor = types.Tensor;
pub const Device = device.Device;
pub const DeviceInfo = device.DeviceInfo;
pub const Stream = device.Stream;
pub const Queue = device.Queue;
pub const Event = device.Event;
pub const SharedEvent = device.SharedEvent;
pub const Pipeline = device.Pipeline;
pub const PipelineCache = device.PipelineCache;
pub const Buffer = buffer.Buffer;
pub const WrapCache = buffer.WrapCache;
pub const SlabPool = pool.SlabPool;
pub const PooledBuf = pool.PooledBuf;
pub const WarmSpec = pool.WarmSpec;
pub const Arena = arena.Arena;
pub const ArenaMark = arena.ArenaMark;
pub const CommandBuffer = encoder.CommandBuffer;
pub const Encoder = encoder.Encoder;
pub const GpuTiming = encoder.GpuTiming;
pub const ReplayGraph = replay.ReplayGraph;

pub const lastError = device.lastError;
pub const f32ToBf16 = types.f32ToBf16;
pub const bf16ToF32 = types.bf16ToF32;

/// Convenience runtime context bundling `Device`, `Stream` (`Queue`), `PipelineCache`, and `WrapCache`.
pub const Context = struct {
    allocator: std.mem.Allocator,
    dev: Device,
    queue: Stream,
    pipelines: PipelineCache,
    wraps: WrapCache,

    pub fn init(allocator: std.mem.Allocator) Error!Context {
        return initBackend(allocator, backend.defaultVTable().kind);
    }

    pub fn initBackend(allocator: std.mem.Allocator, kind: BackendKind) Error!Context {
        var dev = try Device.initBackend(kind);
        errdefer dev.deinit();
        const stream = try dev.createStream();
        return .{
            .allocator = allocator,
            .dev = dev,
            .queue = stream,
            .pipelines = PipelineCache.init(allocator),
            .wraps = WrapCache.initWithVTable(allocator, dev.vt),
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

    pub fn makeBufferResident(self: *Context, buf_raw: *anyopaque) void {
        if (self.dev.info.backend == .metal) {
            backend.metal.makeBufferResident(self.queue.raw, buf_raw);
        }
    }

    pub fn evictBufferResident(self: *Context, buf_raw: *anyopaque) void {
        if (self.dev.info.backend == .metal) {
            backend.metal.evictBufferResident(self.queue.raw, buf_raw);
        }
    }

    pub fn commitResidency(self: *Context) void {
        if (self.dev.info.backend == .metal) {
            backend.metal.commitResidency(self.queue.raw);
        }
    }

    pub fn invalidateExternalRange(self: *Context, ptr: *const anyopaque, nbytes: usize) void {
        if (self.dev.info.backend == .metal) {
            self.wraps.invalidateRangeWithCallback(ptr, nbytes, self.queue.raw, backend.metal.evictBufferResident);
            backend.metal.commitResidency(self.queue.raw);
        } else {
            self.wraps.invalidateRange(ptr, nbytes);
        }
    }

    pub fn allocBuffer(self: *Context, length: usize) Error!Buffer {
        return Buffer.alloc(self.dev, length);
    }

    pub fn deviceArchName(self: *const Context, out: []u8) []const u8 {
        if (self.dev.info.backend == .metal) {
            return backend.metal.deviceArchName(self.dev.raw, out);
        }
        return "";
    }
};
