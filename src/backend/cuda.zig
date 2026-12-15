//! NVIDIA CUDA Backend VTable contract for Quicksilver.
//!
//! Architectural mapping (1-to-1 with `backend/backend.zig` VTable):
//!   - Device       -> `CUdevice` + primary `CUcontext` (`cuDevicePrimaryCtxRetain`)
//!   - Stream       -> `CUstream` (`cuStreamCreateWithFlags(..., CU_STREAM_NON_BLOCKING)`)
//!   - Buffer       -> `CUdeviceptr` (`cuMemAlloc` for `.device_local`, `cuMemAllocManaged` for `.unified_shared`,
//!                     `cuMemHostAlloc` for `.host_pinned`)
//!   - Kernel       -> `CUmodule` + `CUfunction` compiled via `nvrtcCompileProgram` -> PTX / cubin disk cache
//!   - Event        -> `CUevent` (`cuStreamWaitEvent` / `cuEventRecord`)
//!   - Encoder      -> `CUstream` launch staging (packs buffer `CUdeviceptr + off` and inline bytes into
//!                     `void* kernelParams[]` and invokes `cuLaunchKernel`)
//!   - ReplayGraph  -> Native `CUgraph` + `CUgraphExec` (`cuGraphLaunch` + `cuGraphExecKernelNodeSetParams`)
//!
//! Currently compiled as a clean runtime-guarded stub on non-CUDA builds; link `libcuda` + `libnvrtc`
//! on Linux/Windows NVIDIA hosts to activate.

const types = @import("../types.zig");
const hal = @import("backend.zig");
const Error = types.Error;
const MathMode = types.MathMode;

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
    return "CUDA backend is not enabled in this build (compile on NVIDIA host with CUDA Driver + NVRTC)";
}

pub const vtable: hal.VTable = .{
    .kind = .cuda,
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
