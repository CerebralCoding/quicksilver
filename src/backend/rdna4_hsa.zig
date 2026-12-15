//! Direct AMD RDNA 4 (GFX12: `gfx1200` / `gfx1201`) Backend VTable contract over HSA / KFD AQL Queues (`libhsa-runtime64` / `/dev/kfd`).
//!
//! Strictly targets **AMD RDNA 4 (GFX12)** hardware — older RDNA 1/2/3/3.5 (`gfx10xx`/`gfx11xx`)
//! and CDNA (`gfx9xx`) GPUs are explicitly rejected by `isSupportedRdna4Isa` (use the `hip` backend
//! for ROCm/CDNA or legacy RDNA deployments).
//!
//! Why direct HSA/KFD + raw RDNA 4 `HSACO` instead of full ROCm/HIP userspace:
//!   - **Zero ROCm userspace bloat**: Does not depend on `libamdhip64`, `rocBLAS`, `MIOpen`, or full ROCm SDK installs.
//!   - **Direct RDNA 4 (GFX12) ISA execution**: Compiles kernels directly to AMDGPU `HSACO` ELF code
//!     objects (`clang --target=amdgcn-amd-amdhsa -mcpu=gfx1201`) and dispatches hardware AQL
//!     (`hsa_kernel_dispatch_packet_t`) packets directly to the GPU ring buffer.
//!   - **RDNA 4 microarchitecture constants**: Native Wave32 (`warp_size = 32`), 64 KiB LDS per CU,
//!     **RDNA 4 WMMA v2** (`MatrixAccel.amd_rdna4_wmma` — FP8 / BF16 / FP16 / INT8), and dynamic VGPR allocation.
//!   - **ReplayGraph mapping**: Pre-baked contiguous ring of AQL `hsa_kernel_dispatch_packet_t` structs with
//!     in-place kernarg pointer patching and single doorbell ring — conceptually identical to Quicksilver's
//!     Metal `ReplayGraph`.

const std = @import("std");
const types = @import("../types.zig");
const hal = @import("backend.zig");
const Error = types.Error;
const MathMode = types.MathMode;

/// Default LLVM AMDGPU target CPU for RDNA 4 (Navi 48 / GFX12).
pub const DEFAULT_MCPU: []const u8 = "gfx1201";
/// RDNA 4 native wavefront width (Wave32).
pub const WAVE_SIZE: u32 = 32;
/// RDNA 4 Local Data Share (LDS) per Compute Unit (64 KiB).
pub const LDS_BYTES_PER_CU: u32 = 64 * 1024;
/// RDNA 4 hardware dynamic VGPR allocation support.
pub const SUPPORTS_DYNAMIC_VGPR: bool = true;

/// Explicit RDNA 4 (GFX12) ISA guard.
/// Accepts `"gfx1200"`, `"gfx1201"`, `"gfx1202"`, `"gfx120x"`, and the `"gfx12"` family prefix
/// (with optional HSA target feature suffix such as `":xnack-"`).
/// Explicitly rejects RDNA 1/2/3/3.5 (`gfx10xx`, `gfx11xx`), CDNA (`gfx9xx`), and malformed IDs.
pub fn isSupportedRdna4Isa(isa: []const u8) bool {
    if (isa.len == 0) return false;
    const base = if (std.mem.indexOfScalar(u8, isa, ':')) |sep| blk: {
        const features = isa[sep + 1 ..];
        if (features.len == 0) return false;
        var seg_it = std.mem.splitScalar(u8, features, ':');
        while (seg_it.next()) |seg| {
            if (seg.len == 0) return false;
            for (seg) |c| {
                const ok = (c >= 'a' and c <= 'z') or
                    (c >= '0' and c <= '9') or
                    c == '_' or c == '+' or c == '-';
                if (!ok) return false;
            }
        }
        break :blk isa[0..sep];
    } else isa;
    if (!std.mem.startsWith(u8, base, "gfx12")) return false;
    if (base.len == 5) return true;
    if (base.len != 7) return false;
    if (base[5] < '0' or base[5] > '9') return false;
    const c6 = base[6];
    return (c6 >= '0' and c6 <= '9') or (c6 >= 'a' and c6 <= 'f') or c6 == 'x';
}

fn unimplDevice(_: *hal.DeviceInfo) Error!*anyopaque {
    return Error.UnsupportedOperation;
}
fn noopRelease(_: *anyopaque) void {}
fn unimplStream(_: *anyopaque) Error!*anyopaque {
    return Error.UnsupportedOperation;
}
fn unimplBufAlloc(_: *anyopaque, _: usize, _: hal.MemoryDomain) Error!hal.RawBuffer {
    return Error.UnsupportedOperation;
}
fn unimplWrap(_: *anyopaque, _: *anyopaque, _: usize) Error!*anyopaque {
    return Error.UnsupportedOperation;
}
fn nullRetain(_: *anyopaque) ?*anyopaque {
    return null;
}
fn unimplCopyH2D(_: *anyopaque, _: *anyopaque, _: usize, _: []const u8) Error!void {
    return Error.UnsupportedOperation;
}
fn unimplCopyD2H(_: *anyopaque, _: []u8, _: *anyopaque, _: usize) Error!void {
    return Error.UnsupportedOperation;
}
fn unimplCompile(_: *anyopaque, _: hal.KernelLanguage, _: []const u8, _: [:0]const u8, _: MathMode) Error!hal.CompiledKernel {
    return Error.UnsupportedOperation;
}
fn unimplEvent(_: *anyopaque) Error!*anyopaque {
    return Error.UnsupportedOperation;
}
fn zeroEventVal(_: *anyopaque) u64 {
    return 0;
}
fn noopEventSig(_: *anyopaque, _: u64) void {}
fn unimplCmd(_: *anyopaque, _: bool) Error!*anyopaque {
    return Error.UnsupportedOperation;
}
fn unimplCmdEv(_: *anyopaque, _: *anyopaque, _: u64) Error!void {
    return Error.UnsupportedOperation;
}
fn unimplEncBegin(_: *anyopaque) Error!*anyopaque {
    return Error.UnsupportedOperation;
}
fn noopSetKernel(_: *anyopaque, _: *anyopaque) void {}
fn noopSetBuf(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {}
fn noopSetBytes(_: *anyopaque, _: *const anyopaque, _: usize, _: u32) void {}
fn noopSetShared(_: *anyopaque, _: usize, _: u32) void {}
fn noopBarrier(_: *anyopaque) void {}
fn noopLaunch(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
fn unimplCommit(_: *anyopaque) Error!void {
    return Error.UnsupportedOperation;
}
fn unimplWait(_: *anyopaque) Error!hal.Timing {
    return Error.UnsupportedOperation;
}
fn lastError() []const u8 {
    return "Direct AMD RDNA 4 (GFX12: gfx1200/gfx1201) HSA-AQL backend is not enabled in this build (compile on Linux RDNA 4 host with /dev/kfd / libhsa-runtime64)";
}

pub const vtable: hal.VTable = .{
    .kind = .rdna4_hsa,
    .deviceInitDefault = unimplDevice,
    .deviceRelease = noopRelease,
    .streamCreate = unimplStream,
    .streamRelease = noopRelease,
    .bufferAlloc = unimplBufAlloc,
    .bufferWrapHostNoCopy = unimplWrap,
    .bufferRetain = nullRetain,
    .bufferRelease = noopRelease,
    .copyH2D = unimplCopyH2D,
    .copyD2H = unimplCopyD2H,
    .kernelCompile = unimplCompile,
    .kernelRelease = noopRelease,
    .eventCreate = unimplEvent,
    .eventRelease = noopRelease,
    .eventValue = zeroEventVal,
    .eventSignalCpu = noopEventSig,
    .cmdBegin = unimplCmd,
    .cmdWaitEvent = unimplCmdEv,
    .cmdSignalEvent = unimplCmdEv,
    .cmdBeginCompute = unimplEncBegin,
    .encSetKernel = noopSetKernel,
    .encSetBuffer = noopSetBuf,
    .encSetBytes = noopSetBytes,
    .encSetSharedMem = noopSetShared,
    .encBarrier = noopBarrier,
    .encLaunchBlocks = noopLaunch,
    .encLaunchThreads = noopLaunch,
    .encEnd = noopRelease,
    .cmdCommitAsync = unimplCommit,
    .cmdWait = unimplWait,
    .cmdCommitAndWait = unimplWait,
    .cmdRelease = noopRelease,
    .lastError = lastError,
};

test "rdna4_hsa: isSupportedRdna4Isa accepts GFX12 and rejects RDNA 1-3.5 / CDNA" {
    try std.testing.expect(isSupportedRdna4Isa("gfx1200"));
    try std.testing.expect(isSupportedRdna4Isa("gfx1201"));
    try std.testing.expect(isSupportedRdna4Isa("gfx1202"));
    try std.testing.expect(isSupportedRdna4Isa("gfx120x"));
    try std.testing.expect(isSupportedRdna4Isa("gfx12"));
    try std.testing.expect(isSupportedRdna4Isa("gfx1201:xnack-"));
    try std.testing.expect(isSupportedRdna4Isa("gfx1201:sramecc+:xnack-"));

    try std.testing.expect(!isSupportedRdna4Isa(""));
    try std.testing.expect(!isSupportedRdna4Isa("gfx1030"));
    try std.testing.expect(!isSupportedRdna4Isa("gfx1100"));
    try std.testing.expect(!isSupportedRdna4Isa("gfx1151"));
    try std.testing.expect(!isSupportedRdna4Isa("gfx90a"));
    try std.testing.expect(!isSupportedRdna4Isa("gfx942"));
    try std.testing.expect(!isSupportedRdna4Isa("gfx1201:"));
    try std.testing.expect(!isSupportedRdna4Isa("gfx1201:xnack-:"));
    try std.testing.expect(!isSupportedRdna4Isa("gfx1201::xnack-"));
    try std.testing.expect(!isSupportedRdna4Isa("gfx1201:foo bar"));
    try std.testing.expect(!isSupportedRdna4Isa("gfx12000"));
    try std.testing.expect(!isSupportedRdna4Isa("GFX1201"));
}
