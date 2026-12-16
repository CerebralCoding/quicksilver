//! Quicksilver Multi-Backend Hardware Abstraction Layer (HAL).
//!
//! Keeps all high-level Quicksilver primitives (`Context`, `Stream`, `Buffer`, `Arena`, `Tensor`,
//! `Event`, `Encoder`, `ReplayGraph`, `ops`, `weights`, `scheduler`) 100% backend-agnostic so
//! the same LLM engine code runs across:
//!   - Apple Metal 3.2 / 4.0 (NAX / MetalPerformancePrimitives) on macOS / Apple Silicon
//!   - NVIDIA CUDA (NVRTC / Tensor Cores / CUDA Graphs) on Linux & Windows (future / pluggable)
//!   - AMD ROCm / HIP (hipRTC / MFMA / HIP Graphs) on Linux & MI300X / ROCm hosts (future / pluggable)
//!   - Direct AMD RDNA 4 (GFX12: `gfx1200`/`gfx1201`, `/dev/kfd` HSA-AQL + HSACO, Wave32 WMMA v2)

const std = @import("std");
const types = @import("../types.zig");
const Error = types.Error;
const MathMode = types.MathMode;

pub const BackendKind = enum(u8) {
    metal = 0,
    cuda = 1,
    hip = 2,
    rdna4_hsa = 3, // Direct AMD RDNA 4 (GFX12: gfx1200/gfx1201) over /dev/kfd HSA AQL queues + HSACO

    pub fn endpointName(self: BackendKind) []const u8 {
        return switch (self) {
            .metal => "metal",
            .cuda => "cuda",
            .hip => "hip",
            .rdna4_hsa => "rdna4",
        };
    }

    /// Parse a canonical backend endpoint name (`"metal"`, `"cuda"`, `"hip"`, `"rdna4"`, `"rdna4_hsa"`).
    /// Explicitly rejects generic `"rdna"` and older `"rdna3"`.
    pub fn fromEndpointName(name: []const u8) ?BackendKind {
        if (std.mem.eql(u8, name, "metal")) return .metal;
        if (std.mem.eql(u8, name, "cuda")) return .cuda;
        if (std.mem.eql(u8, name, "hip")) return .hip;
        if (std.mem.eql(u8, name, "rdna4") or std.mem.eql(u8, name, "rdna4_hsa")) return .rdna4_hsa;
        return null;
    }
};

pub const MatrixAccel = enum(u8) {
    none = 0,
    apple_simdgroup = 1,
    apple_nax = 2,        // Apple M5 (Apple10) Metal 4.0 MPP matmul2d
    nvidia_wmma = 3,      // NVIDIA Tensor Cores (WMMA / MMA / WGMMA)
    amd_rdna4_wmma = 4,   // AMD RDNA 4 (GFX12) Wave32 WMMA v2 (FP8/BF16/FP16/INT8)
    amd_mfma = 5,         // AMD CDNA (MI300X) Wave64 MFMA
};

pub const MemoryDomain = enum(u8) {
    /// Unified CPU+GPU shared memory (Apple Silicon, Grace Hopper, AMD Strix Halo APU). Zero copy!
    unified_shared = 0,
    /// Discrete GPU VRAM (NVIDIA RTX/H100/B200, AMD MI300X). Requires copyH2D / copyD2H.
    device_local = 1,
    /// Page-locked host staging memory for async DMA transfers.
    host_pinned = 2,
};

pub const KernelLanguage = enum(u8) {
    msl = 0,
    cuda_c = 1,
    ptx = 2,
    hip_c = 3,
    hsaco = 4,
};

/// Multi-target kernel bundle allowing a single high-level op to ship native shader/kernel
/// implementations for Apple Metal, NVIDIA CUDA, and AMD ROCm/HIP side by side.
pub const KernelBundle = struct {
    fn_name_z: [:0]const u8,
    msl_source: ?[]const u8 = null,
    cuda_source: ?[]const u8 = null,
    hip_source: ?[]const u8 = null,
    hsaco_binary: ?[]const u8 = null,
    math_mode: MathMode = .fast,

    pub fn sourceFor(self: KernelBundle, kind: BackendKind) ?struct { lang: KernelLanguage, src: []const u8 } {
        return switch (kind) {
            .metal => if (self.msl_source) |s| .{ .lang = .msl, .src = s } else null,
            .cuda => if (self.cuda_source) |s| .{ .lang = .cuda_c, .src = s } else null,
            .hip => if (self.hip_source) |s| .{ .lang = .hip_c, .src = s } else null,
            .rdna4_hsa => if (self.hsaco_binary) |b| .{ .lang = .hsaco, .src = b } else if (self.hip_source) |s| .{ .lang = .hip_c, .src = s } else null,
        };
    }
};

pub const DeviceInfo = struct {
    backend: BackendKind = .metal,
    name_buf: [128]u8 = @splat(0),
    name_len: usize = 0,
    max_buffer_bytes: u64 = 0,
    recommended_working_set_bytes: u64 = 0,
    shared_mem_per_block_bytes: u32 = 0,
    max_threads_per_block: u32 = 0,
    warp_size: u32 = 32,
    api_version: u32 = 0,
    has_unified_memory: bool = false,
    matrix_accel: MatrixAccel = .none,

    pub fn name(self: *const DeviceInfo) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn apiMajor(self: DeviceInfo) u16 {
        return @intCast(self.api_version >> 16);
    }

    pub fn apiMinor(self: DeviceInfo) u16 {
        return @intCast(self.api_version & 0xffff);
    }

    pub fn supportsNax(self: DeviceInfo) bool {
        return self.matrix_accel == .apple_nax;
    }
};

pub const CompiledKernel = struct {
    raw: *anyopaque,
    max_threads_per_block: u32,
    warp_size: u32,
};

pub const RawBuffer = struct {
    raw: *anyopaque,
    host_ptr: ?[*]u8, // non-null for unified_shared / host_pinned; null for discrete device_local
    len: usize,
    domain: MemoryDomain,
};

pub const Timing = struct {
    start_s: f64 = 0.0,
    end_s: f64 = 0.0,

    pub fn elapsedMs(self: Timing) f64 {
        if (self.end_s <= self.start_s) return 0.0;
        return (self.end_s - self.start_s) * 1000.0;
    }
};

/// Flat C-ABI replay descriptors for single-call backend batch encoding (`VTable.encReplayBatch`).
pub const ReplayCmd = extern struct {
    pso: *anyopaque,
    binding_start: u32,
    binding_count: u8,
    barrier_before: u8,
    use_threadgroups: u8,
    _pad0: u8 = 0,
    grid: [3]u32,
    tg: [3]u32,
    tgmem_len: usize,
    tgmem_idx: u32,
    _pad1: u32 = 0,
};

pub const ReplayBind = extern struct {
    mtl_buf: ?*anyopaque,
    offset_or_len: usize,
    bytes_pool_off: u32,
    patch_id: u16,
    slot: u8,
    kind: u8, // 0=buffer, 1=inline_bytes, 2=patch_tensor
};

pub const ReplayPatchTensor = extern struct {
    mtl_buf: ?*anyopaque,
    byte_offset: usize,
};

/// Backend VTable: 1-to-1 portable abstraction over Apple Metal, NVIDIA CUDA, and AMD ROCm/HIP.
/// Every hot-path operation maps directly to a single native GPU API call (zero dynamic allocation).
pub const VTable = struct {
    kind: BackendKind,

    // Device & Stream lifecycle
    deviceInitDefault: *const fn (out_info: *DeviceInfo) Error!*anyopaque,
    deviceRelease: *const fn (dev: *anyopaque) void,
    streamCreate: *const fn (dev: *anyopaque) Error!*anyopaque,
    streamRelease: *const fn (stream: *anyopaque) void,

    // Buffer allocation, zero-copy wrap, and explicit H2D/D2H transfers (0-copy on unified RAM)
    bufferAlloc: *const fn (dev: *anyopaque, len: usize, domain: MemoryDomain) Error!RawBuffer,
    bufferWrapHostNoCopy: *const fn (dev: *anyopaque, aligned_ptr: *anyopaque, aligned_len: usize) Error!*anyopaque,
    bufferRetain: *const fn (buf: *anyopaque) ?*anyopaque,
    bufferRelease: *const fn (buf: *anyopaque) void,
    copyH2D: *const fn (stream: *anyopaque, dst_buf: *anyopaque, dst_off: usize, src: []const u8) Error!void,
    copyD2H: *const fn (stream: *anyopaque, dst: []u8, src_buf: *anyopaque, src_off: usize) Error!void,

    // Kernel compilation (MSL / NVRTC-PTX / hipRTC-HSACO)
    kernelCompile: *const fn (
        dev: *anyopaque,
        lang: KernelLanguage,
        source: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: MathMode,
    ) Error!CompiledKernel,
    kernelRelease: *const fn (kernel: *anyopaque) void,

    // GPU Timeline Events (MTLSharedEvent / CUevent / hipEvent_t)
    eventCreate: *const fn (dev: *anyopaque) Error!*anyopaque,
    eventRelease: *const fn (ev: *anyopaque) void,
    eventValue: *const fn (ev: *anyopaque) u64,
    eventSignalCpu: *const fn (ev: *anyopaque, value: u64) void,

    // Command Stream & Dispatch Encoding
    cmdBegin: *const fn (stream: *anyopaque, unretained: bool) Error!*anyopaque,
    cmdWaitEvent: *const fn (cmd: *anyopaque, ev: *anyopaque, value: u64) Error!void,
    cmdSignalEvent: *const fn (cmd: *anyopaque, ev: *anyopaque, value: u64) Error!void,
    cmdBeginCompute: *const fn (cmd: *anyopaque) Error!*anyopaque,
    cmdBeginComputeConcurrent: ?*const fn (cmd: *anyopaque) Error!*anyopaque = null,
    encSetKernel: *const fn (enc: *anyopaque, kernel: *anyopaque) void,
    encSetBuffer: *const fn (enc: *anyopaque, buf: *anyopaque, offset: usize, slot: u32) void,
    encSetBuffers: ?*const fn (enc: *anyopaque, bufs: [*]const *anyopaque, offsets: [*]const usize, start_slot: u32, count: u32) void = null,
    encReplayBatch: ?*const fn (
        enc: *anyopaque,
        cmds: [*]const ReplayCmd,
        n_cmds: u32,
        binds: [*]const ReplayBind,
        n_binds: u32,
        bytes_pool: ?[*]const u8,
        bytes_pool_len: usize,
        patches: ?[*]const ReplayPatchTensor,
        n_patches: u32,
        barrier_mode: u8,
    ) Error!void = null,
    encSetBytes: *const fn (enc: *anyopaque, ptr: *const anyopaque, len: usize, slot: u32) void,
    encSetSharedMem: *const fn (enc: *anyopaque, len: usize, slot: u32) void,
    encBarrier: *const fn (enc: *anyopaque) void,
    encLaunchBlocks: *const fn (enc: *anyopaque, grid: [3]u32, block: [3]u32) void,
    encLaunchThreads: *const fn (enc: *anyopaque, grid: [3]u32, block: [3]u32) void,
    encEnd: *const fn (enc: *anyopaque) void,
    cmdCommitAsync: *const fn (cmd: *anyopaque) Error!void,
    cmdWait: *const fn (cmd: *anyopaque) Error!Timing,
    cmdCommitAndWait: *const fn (cmd: *anyopaque) Error!Timing,
    cmdRelease: *const fn (cmd: *anyopaque) void,

    // Optional native hardware graph replay hooks:
    // - Metal: null (flat CPU loop directly into 1 MTLComputeCommandEncoder is optimal)
    // - CUDA:  CUgraph / CUgraphExec (`cuGraphLaunch` + `cuGraphExecKernelNodeSetParams`)
    // - HIP:   hipGraph_t / hipGraphExec_t (`hipGraphLaunch` + `hipGraphExecKernelNodeSetParams`)
    // - RDNA 4: pre-baked GFX12 AQL `hsa_kernel_dispatch_packet_t` ring + single doorbell write
    graphInstantiate: ?*const fn (dev: *anyopaque, replay_graph: *const anyopaque) Error!*anyopaque = null,
    graphLaunch: ?*const fn (stream: *anyopaque, native_graph: *anyopaque, patch_tensors: *const anyopaque) Error!void = null,
    graphRelease: ?*const fn (native_graph: *anyopaque) void = null,

    lastError: *const fn () []const u8,
};

pub const registry = @import("registry.zig");
pub const metal = @import("metal.zig");
pub const cuda = @import("cuda.zig");
pub const hip = @import("hip.zig");
pub const rdna4_hsa = @import("rdna4_hsa.zig");

/// Select the default native backend for the current compilation target.
/// Checks dynamically loaded `quickpack` backend extensions in `.quickpack/backends/`
/// and `QUICKSILVER_BACKEND_PATH` before falling back to builtin static VTables.
pub fn defaultVTable() *const VTable {
    const builtin = @import("builtin");
    if (comptime builtin.os.tag == .macos) {
        return getVTable(.metal);
    }
    if (registry.lookupRegistered(.cuda)) |vt| return vt;
    if (registry.lookupRegistered(.rdna4_hsa)) |vt| return vt;
    if (registry.lookupRegistered(.hip)) |vt| return vt;
    return &cuda.vtable;
}

pub fn getVTable(kind: BackendKind) *const VTable {
    if (registry.lookupRegistered(kind)) |vt| return vt;
    return switch (kind) {
        .metal => &metal.vtable,
        .cuda => &cuda.vtable,
        .hip => &hip.vtable,
        .rdna4_hsa => &rdna4_hsa.vtable,
    };
}
