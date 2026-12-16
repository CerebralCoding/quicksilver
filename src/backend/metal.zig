//! Apple Metal 3.2 / 4.0 (NAX MPP) implementation of the Quicksilver Backend VTable.
//! Uses explicit `extern "c"` declarations (Zig 0.17.1 compliant; zero `@cImport`).

const std = @import("std");
const builtin = @import("builtin");
const types = @import("../types.zig");
const hal = @import("backend.zig");
const precompiled_metallibs = @import("precompiled_metallibs");
const Error = types.Error;
const MathMode = types.MathMode;

const is_macos = builtin.os.tag == .macos;

pub const c = struct {
    pub const QsDeviceInfo = extern struct {
        name: [128]u8,
        max_buffer_length: u64,
        max_recommended_working_set_size: u64,
        max_threadgroup_memory_length: u32,
        max_threads_per_threadgroup: u32,
        language_version: u32,
        has_unified_memory: u8,
        supports_nax: u8,
    };

    pub extern "c" fn qs_metal_last_error() ?[*:0]const u8;

    pub extern "c" fn qs_device_default() ?*anyopaque;
    pub extern "c" fn qs_device_release(dev: ?*anyopaque) void;
    pub extern "c" fn qs_device_info(dev: ?*anyopaque, out_info: *QsDeviceInfo) c_int;
    pub extern "c" fn qs_device_arch_name(dev: ?*anyopaque, out_buf: [*]u8, cap: usize) c_int;

    pub extern "c" fn qs_queue_create(dev: ?*anyopaque) ?*anyopaque;
    pub extern "c" fn qs_queue_create_sharing_residency(dev: ?*anyopaque, primary_queue: ?*anyopaque) ?*anyopaque;
    pub extern "c" fn qs_queue_release(queue: ?*anyopaque) void;
    pub extern "c" fn qs_queue_make_resident(queue: ?*anyopaque, buf: ?*anyopaque) void;
    pub extern "c" fn qs_queue_evict_resident(queue: ?*anyopaque, buf: ?*anyopaque) void;
    pub extern "c" fn qs_queue_commit_residency(queue: ?*anyopaque) void;

    pub extern "c" fn qs_buffer_alloc(dev: ?*anyopaque, length: usize) ?*anyopaque;
    pub extern "c" fn qs_buffer_wrap_nocopy(dev: ?*anyopaque, page_aligned_ptr: ?*anyopaque, page_aligned_len: usize) ?*anyopaque;
    pub extern "c" fn qs_buffer_retain(buf: ?*anyopaque) ?*anyopaque;
    pub extern "c" fn qs_buffer_purge(buf: ?*anyopaque) void;
    pub extern "c" fn qs_buffer_release(buf: ?*anyopaque) void;
    pub extern "c" fn qs_buffer_contents(buf: ?*anyopaque) ?*anyopaque;
    pub extern "c" fn qs_buffer_length(buf: ?*anyopaque) usize;

    pub extern "c" fn qs_library_register_precompiled(
        source_sha256: *const [32]u8,
        lang_ver: u32,
        math_mode: c_int,
        metallib_bytes: [*]const u8,
        metallib_len: usize,
    ) c_int;
    pub extern "c" fn qs_library_precompiled_count() c_int;

    pub extern "c" fn qs_pipeline_compile(
        dev: ?*anyopaque,
        source: [*]const u8,
        source_len: usize,
        fn_name: [*:0]const u8,
        math_mode: c_int,
        out_max_tg_threads: ?*u32,
        out_simd_width: ?*u32,
    ) ?*anyopaque;
    pub extern "c" fn qs_pipeline_release(pso: ?*anyopaque) void;

    pub const QsEventNotifyFn = *const fn (?*anyopaque) callconv(.c) void;

    pub extern "c" fn qs_shared_event_create(dev: ?*anyopaque) ?*anyopaque;
    pub extern "c" fn qs_shared_event_release(ev: ?*anyopaque) void;
    pub extern "c" fn qs_shared_event_value(ev: ?*anyopaque) u64;
    pub extern "c" fn qs_shared_event_signal_cpu(ev: ?*anyopaque, value: u64) void;
    pub extern "c" fn qs_shared_event_notify(ev: ?*anyopaque, value: u64, fn_ptr: QsEventNotifyFn, ctx: ?*anyopaque) c_int;
    pub extern "c" fn qs_fence_create(dev: ?*anyopaque) ?*anyopaque;
    pub extern "c" fn qs_fence_release(fence: ?*anyopaque) void;
    pub extern "c" fn qs_encoder_wait_fence(enc: ?*anyopaque, fence: ?*anyopaque) void;
    pub extern "c" fn qs_encoder_update_fence(enc: ?*anyopaque, fence: ?*anyopaque) void;

    pub extern "c" fn qs_cmdbuf_begin(queue: ?*anyopaque, unretained: c_int) ?*anyopaque;
    pub extern "c" fn qs_cmdbuf_wait_shared_event(cb: ?*anyopaque, shared_event: ?*anyopaque, value: u64) c_int;
    pub extern "c" fn qs_cmdbuf_signal_shared_event(cb: ?*anyopaque, shared_event: ?*anyopaque, value: u64) c_int;
    pub extern "c" fn qs_cmdbuf_blit_copy(
        cb: ?*anyopaque,
        src_buf: ?*anyopaque,
        src_off: usize,
        dst_buf: ?*anyopaque,
        dst_off: usize,
        len: usize,
    ) c_int;
    pub extern "c" fn qs_cmdbuf_blit_fill(
        cb: ?*anyopaque,
        dst_buf: ?*anyopaque,
        dst_off: usize,
        len: usize,
        value: u8,
    ) c_int;

    pub extern "c" fn qs_cmdbuf_begin_compute(cb: ?*anyopaque) ?*anyopaque;
    pub extern "c" fn qs_cmdbuf_begin_compute_concurrent(cb: ?*anyopaque) ?*anyopaque;
    pub extern "c" fn qs_encoder_set_pso(enc: ?*anyopaque, pso: ?*anyopaque) void;
    pub extern "c" fn qs_encoder_set_buffer(enc: ?*anyopaque, buf: ?*anyopaque, offset: usize, index: u32) void;
    pub extern "c" fn qs_encoder_set_buffers(enc: ?*anyopaque, bufs: [*]const *anyopaque, offsets: [*]const usize, start_index: u32, count: u32) void;
    pub extern "c" fn qs_encoder_set_bytes(enc: ?*anyopaque, bytes: *const anyopaque, length: usize, index: u32) void;
    pub extern "c" fn qs_encoder_set_tgmem(enc: ?*anyopaque, length: usize, index: u32) void;
    pub extern "c" fn qs_encoder_barrier_buffers(enc: ?*anyopaque) void;
    pub extern "c" fn qs_encoder_replay_batch(
        enc: ?*anyopaque,
        cmds: [*]const hal.ReplayCmd,
        n_cmds: u32,
        binds: [*]const hal.ReplayBind,
        n_binds: u32,
        bytes_pool: ?[*]const u8,
        bytes_pool_len: usize,
        patches: ?[*]const hal.ReplayPatchTensor,
        n_patches: u32,
        barrier_mode: u8,
    ) c_int;
    pub extern "c" fn qs_encoder_dispatch_threadgroups(
        enc: ?*anyopaque,
        gx: u32,
        gy: u32,
        gz: u32,
        tx: u32,
        ty: u32,
        tz: u32,
    ) void;
    pub extern "c" fn qs_encoder_dispatch_threads(
        enc: ?*anyopaque,
        gx: u32,
        gy: u32,
        gz: u32,
        tx: u32,
        ty: u32,
        tz: u32,
    ) void;
    pub extern "c" fn qs_encoder_end(enc: ?*anyopaque) void;

    pub extern "c" fn qs_cmdbuf_commit(cb: ?*anyopaque) c_int;
    pub extern "c" fn qs_cmdbuf_wait(cb: ?*anyopaque, out_gpu_start_s: ?*f64, out_gpu_end_s: ?*f64) c_int;
    pub extern "c" fn qs_cmdbuf_commit_and_wait(cb: ?*anyopaque, out_gpu_start_s: ?*f64, out_gpu_end_s: ?*f64) c_int;
    pub extern "c" fn qs_cmdbuf_release(cb: ?*anyopaque) void;
};

var g_precompiled_registered: std.atomic.Value(u8) = .init(0);
var g_precompiled_reg_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;

/// Register all build-time AOT precompiled `.metallib` archives with the Metal C runtime.
/// Zero Metal API calls; safe before `MTLCreateSystemDefaultDevice()`, thread-safe, and idempotent.
pub fn registerPrecompiledLibraries() void {
    if (comptime !is_macos) return;
    if (g_precompiled_registered.load(.acquire) != 0) return;
    _ = std.c.pthread_mutex_lock(&g_precompiled_reg_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_precompiled_reg_mu);
    if (g_precompiled_registered.load(.monotonic) != 0) return;
    for (precompiled_metallibs.entries) |entry| {
        if (entry.metallib.len == 0) continue;
        _ = c.qs_library_register_precompiled(
            &entry.source_sha256,
            entry.lang_ver,
            entry.math_mode,
            entry.metallib.ptr,
            entry.metallib.len,
        );
    }
    g_precompiled_registered.store(1, .release);
}

/// Number of AOT precompiled `.metallib` entries registered in the Metal runtime.
pub fn precompiledLibraryCount() usize {
    if (comptime !is_macos) return 0;
    registerPrecompiledLibraries();
    const n = c.qs_library_precompiled_count();
    return if (n > 0) @intCast(n) else 0;
}

fn deviceInitDefault(out_info: *hal.DeviceInfo) Error!*anyopaque {
    registerPrecompiledLibraries();
    const raw = c.qs_device_default() orelse return Error.NoMetalDevice;
    var raw_info: c.QsDeviceInfo = undefined;
    if (c.qs_device_info(raw, &raw_info) != 0) {
        c.qs_device_release(raw);
        return Error.DeviceInfoFailed;
    }
    out_info.* = .{
        .backend = .metal,
        .max_buffer_bytes = raw_info.max_buffer_length,
        .recommended_working_set_bytes = raw_info.max_recommended_working_set_size,
        .shared_mem_per_block_bytes = raw_info.max_threadgroup_memory_length,
        .max_threads_per_block = raw_info.max_threads_per_threadgroup,
        .warp_size = 32,
        .api_version = raw_info.language_version,
        .has_unified_memory = raw_info.has_unified_memory != 0,
        .matrix_accel = if (raw_info.supports_nax != 0) .apple_nax else .apple_simdgroup,
    };
    const c_name: [*:0]const u8 = @ptrCast(&raw_info.name);
    const span = std.mem.span(c_name);
    const n = @min(span.len, out_info.name_buf.len);
    @memcpy(out_info.name_buf[0..n], span[0..n]);
    out_info.name_len = n;
    return raw;
}

fn deviceRelease(dev: *anyopaque) void {
    c.qs_device_release(dev);
}

fn streamCreate(dev: *anyopaque) Error!*anyopaque {
    return c.qs_queue_create(dev) orelse Error.QueueCreateFailed;
}

pub fn deviceArchName(dev_raw: *anyopaque, out: []u8) []const u8 {
    if (out.len == 0) return "";
    if (comptime is_macos) {
        const n = c.qs_device_arch_name(dev_raw, out.ptr, out.len);
        if (n <= 0) return "";
        const len: usize = @min(@as(usize, @intCast(n)), out.len - 1);
        return out[0..len];
    }
    return "";
}

pub fn blitCopy(
    cb_raw: *anyopaque,
    src_buf: *anyopaque,
    src_off: usize,
    dst_buf: *anyopaque,
    dst_off: usize,
    len: usize,
) Error!void {
    if (comptime is_macos) {
        if (c.qs_cmdbuf_blit_copy(cb_raw, src_buf, src_off, dst_buf, dst_off, len) != 0) {
            return Error.EncoderBeginFailed;
        }
        return;
    }
    return Error.UnsupportedOperation;
}

pub fn blitFill(
    cb_raw: *anyopaque,
    dst_buf: *anyopaque,
    dst_off: usize,
    len: usize,
    value: u8,
) Error!void {
    if (comptime is_macos) {
        if (c.qs_cmdbuf_blit_fill(cb_raw, dst_buf, dst_off, len, value) != 0) {
            return Error.EncoderBeginFailed;
        }
        return;
    }
    return Error.UnsupportedOperation;
}

pub fn streamCreateSharingResidency(dev_raw: *anyopaque, primary_queue_raw: *anyopaque) Error!*anyopaque {
    if (comptime is_macos) {
        return c.qs_queue_create_sharing_residency(dev_raw, primary_queue_raw) orelse Error.QueueCreateFailed;
    }
    return Error.UnsupportedOperation;
}

pub fn notifySharedEvent(ev_raw: *anyopaque, value: u64, fn_ptr: c.QsEventNotifyFn, ctx: ?*anyopaque) bool {
    if (comptime is_macos) {
        return c.qs_shared_event_notify(ev_raw, value, fn_ptr, ctx) == 0;
    }
    return false;
}

pub fn fenceCreate(dev_raw: *anyopaque) ?*anyopaque {
    if (comptime is_macos) return c.qs_fence_create(dev_raw);
    return null;
}

pub fn fenceRelease(fence_raw: ?*anyopaque) void {
    if (comptime is_macos) c.qs_fence_release(fence_raw);
}

pub fn encoderWaitFence(enc_raw: ?*anyopaque, fence_raw: ?*anyopaque) void {
    if (comptime is_macos) c.qs_encoder_wait_fence(enc_raw, fence_raw);
}

pub fn encoderUpdateFence(enc_raw: ?*anyopaque, fence_raw: ?*anyopaque) void {
    if (comptime is_macos) c.qs_encoder_update_fence(enc_raw, fence_raw);
}

pub fn makeBufferResident(stream_raw: *anyopaque, buf_raw: *anyopaque) void {
    if (comptime is_macos) {
        c.qs_queue_make_resident(stream_raw, buf_raw);
    }
}

pub fn purgeBuffer(buf_raw: *anyopaque) void {
    if (comptime is_macos) {
        c.qs_buffer_purge(buf_raw);
    }
}

pub fn evictBufferResident(stream_raw: *anyopaque, buf_raw: *anyopaque) void {
    if (comptime is_macos) {
        c.qs_queue_evict_resident(stream_raw, buf_raw);
    }
}

pub fn commitResidency(stream_raw: *anyopaque) void {
    if (comptime is_macos) {
        c.qs_queue_commit_residency(stream_raw);
    }
}

fn streamRelease(stream: *anyopaque) void {
    c.qs_queue_release(stream);
}

fn bufferAlloc(dev: *anyopaque, len: usize, domain: hal.MemoryDomain) Error!hal.RawBuffer {
    _ = domain;
    const actual_len = if (len == 0) 16 else len;
    const raw = c.qs_buffer_alloc(dev, actual_len) orelse return Error.BufferAllocFailed;
    const contents = c.qs_buffer_contents(raw) orelse {
        c.qs_buffer_release(raw);
        return Error.BufferAllocFailed;
    };
    return .{
        .raw = raw,
        .host_ptr = @ptrCast(contents),
        .len = c.qs_buffer_length(raw),
        .domain = .unified_shared,
    };
}

fn bufferWrapHostNoCopy(dev: *anyopaque, aligned_ptr: *anyopaque, aligned_len: usize) Error!*anyopaque {
    return c.qs_buffer_wrap_nocopy(dev, aligned_ptr, aligned_len) orelse Error.BufferWrapFailed;
}

fn bufferRetain(buf: *anyopaque) ?*anyopaque {
    return c.qs_buffer_retain(buf);
}

fn bufferRelease(buf: *anyopaque) void {
    c.qs_buffer_release(buf);
}

fn copyH2D(_: *anyopaque, dst_buf: *anyopaque, dst_off: usize, src: []const u8) Error!void {
    const contents = c.qs_buffer_contents(dst_buf) orelse return Error.BufferAllocFailed;
    const total_len = c.qs_buffer_length(dst_buf);
    if (dst_off > total_len or src.len > total_len - dst_off) return Error.InvalidShape;
    const dst_ptr: [*]u8 = @ptrCast(contents);
    @memcpy(dst_ptr[dst_off .. dst_off + src.len], src);
}

fn copyD2H(_: *anyopaque, dst: []u8, src_buf: *anyopaque, src_off: usize) Error!void {
    const contents = c.qs_buffer_contents(src_buf) orelse return Error.BufferAllocFailed;
    const total_len = c.qs_buffer_length(src_buf);
    if (src_off > total_len or dst.len > total_len - src_off) return Error.InvalidShape;
    const src_ptr: [*]const u8 = @ptrCast(contents);
    @memcpy(dst, src_ptr[src_off .. src_off + dst.len]);
}

fn kernelCompile(
    dev: *anyopaque,
    lang: hal.KernelLanguage,
    source: []const u8,
    fn_name_z: [:0]const u8,
    math_mode: MathMode,
) Error!hal.CompiledKernel {
    if (lang != .msl) return Error.UnsupportedOperation;
    registerPrecompiledLibraries();
    var max_tg: u32 = 0;
    var simd_w: u32 = 0;
    const pso = c.qs_pipeline_compile(
        dev,
        source.ptr,
        source.len,
        fn_name_z.ptr,
        @intFromEnum(math_mode),
        &max_tg,
        &simd_w,
    ) orelse return Error.PipelineCompileFailed;
    return .{
        .raw = pso,
        .max_threads_per_block = max_tg,
        .warp_size = simd_w,
    };
}

fn kernelRelease(kernel: *anyopaque) void {
    c.qs_pipeline_release(kernel);
}

fn eventCreate(dev: *anyopaque) Error!*anyopaque {
    return c.qs_shared_event_create(dev) orelse Error.SharedEventCreateFailed;
}

fn eventRelease(ev: *anyopaque) void {
    c.qs_shared_event_release(ev);
}

fn eventValue(ev: *anyopaque) u64 {
    return c.qs_shared_event_value(ev);
}

fn eventSignalCpu(ev: *anyopaque, value: u64) void {
    c.qs_shared_event_signal_cpu(ev, value);
}

fn cmdBegin(stream: *anyopaque, unretained: bool) Error!*anyopaque {
    return c.qs_cmdbuf_begin(stream, if (unretained) 1 else 0) orelse Error.CommandBufferBeginFailed;
}

fn cmdWaitEvent(cmd: *anyopaque, ev: *anyopaque, value: u64) Error!void {
    if (c.qs_cmdbuf_wait_shared_event(cmd, ev, value) != 0) return Error.SharedEventOpFailed;
}

fn cmdSignalEvent(cmd: *anyopaque, ev: *anyopaque, value: u64) Error!void {
    if (c.qs_cmdbuf_signal_shared_event(cmd, ev, value) != 0) return Error.SharedEventOpFailed;
}

fn cmdBeginCompute(cmd: *anyopaque) Error!*anyopaque {
    return c.qs_cmdbuf_begin_compute(cmd) orelse Error.EncoderBeginFailed;
}

fn cmdBeginComputeConcurrent(cmd: *anyopaque) Error!*anyopaque {
    return c.qs_cmdbuf_begin_compute_concurrent(cmd) orelse Error.EncoderBeginFailed;
}

fn encSetKernel(enc: *anyopaque, kernel: *anyopaque) void {
    c.qs_encoder_set_pso(enc, kernel);
}

fn encSetBuffer(enc: *anyopaque, buf: *anyopaque, offset: usize, slot: u32) void {
    c.qs_encoder_set_buffer(enc, buf, offset, slot);
}

fn encSetBuffers(enc: *anyopaque, bufs: [*]const *anyopaque, offsets: [*]const usize, start_slot: u32, count: u32) void {
    c.qs_encoder_set_buffers(enc, bufs, offsets, start_slot, count);
}

fn encReplayBatch(
    enc: *anyopaque,
    cmds: [*]const hal.ReplayCmd,
    n_cmds: u32,
    binds: [*]const hal.ReplayBind,
    n_binds: u32,
    bytes_pool: ?[*]const u8,
    bytes_pool_len: usize,
    patches: ?[*]const hal.ReplayPatchTensor,
    n_patches: u32,
    barrier_mode: u8,
) Error!void {
    comptime {
        if (@sizeOf(hal.ReplayCmd) != 56) @compileError("ReplayCmd size mismatch with C QsMetalReplayCmd");
        if (@offsetOf(hal.ReplayCmd, "pso") != 0) @compileError("ReplayCmd.pso offset mismatch");
        if (@offsetOf(hal.ReplayCmd, "binding_start") != 8) @compileError("ReplayCmd.binding_start offset mismatch");
        if (@offsetOf(hal.ReplayCmd, "binding_count") != 12) @compileError("ReplayCmd.binding_count offset mismatch");
        if (@offsetOf(hal.ReplayCmd, "barrier_before") != 13) @compileError("ReplayCmd.barrier_before offset mismatch");
        if (@offsetOf(hal.ReplayCmd, "use_threadgroups") != 14) @compileError("ReplayCmd.use_threadgroups offset mismatch");
        if (@offsetOf(hal.ReplayCmd, "grid") != 16) @compileError("ReplayCmd.grid offset mismatch");
        if (@offsetOf(hal.ReplayCmd, "tg") != 28) @compileError("ReplayCmd.tg offset mismatch");
        if (@offsetOf(hal.ReplayCmd, "tgmem_len") != 40) @compileError("ReplayCmd.tgmem_len offset mismatch");
        if (@offsetOf(hal.ReplayCmd, "tgmem_idx") != 48) @compileError("ReplayCmd.tgmem_idx offset mismatch");
        if (@sizeOf(hal.ReplayBind) != 24) @compileError("ReplayBind size mismatch with C QsMetalReplayBind");
        if (@offsetOf(hal.ReplayBind, "mtl_buf") != 0) @compileError("ReplayBind.mtl_buf offset mismatch");
        if (@offsetOf(hal.ReplayBind, "offset_or_len") != 8) @compileError("ReplayBind.offset_or_len offset mismatch");
        if (@offsetOf(hal.ReplayBind, "bytes_pool_off") != 16) @compileError("ReplayBind.bytes_pool_off offset mismatch");
        if (@offsetOf(hal.ReplayBind, "patch_id") != 20) @compileError("ReplayBind.patch_id offset mismatch");
        if (@offsetOf(hal.ReplayBind, "slot") != 22) @compileError("ReplayBind.slot offset mismatch");
        if (@offsetOf(hal.ReplayBind, "kind") != 23) @compileError("ReplayBind.kind offset mismatch");
        if (@sizeOf(hal.ReplayPatchTensor) != 16) @compileError("ReplayPatchTensor size mismatch with C QsMetalPatchTensor");
        if (@offsetOf(hal.ReplayPatchTensor, "mtl_buf") != 0) @compileError("ReplayPatchTensor.mtl_buf offset mismatch");
        if (@offsetOf(hal.ReplayPatchTensor, "byte_offset") != 8) @compileError("ReplayPatchTensor.byte_offset offset mismatch");
    }
    const rc = c.qs_encoder_replay_batch(
        enc,
        cmds,
        n_cmds,
        binds,
        n_binds,
        bytes_pool,
        bytes_pool_len,
        patches,
        n_patches,
        barrier_mode,
    );
    return switch (rc) {
        0 => {},
        -2 => Error.BufferSlotOverflow,
        -3 => Error.InvalidShape,
        else => Error.EncoderBeginFailed,
    };
}

fn encSetBytes(enc: *anyopaque, ptr: *const anyopaque, len: usize, slot: u32) void {
    c.qs_encoder_set_bytes(enc, ptr, len, slot);
}

fn encSetSharedMem(enc: *anyopaque, len: usize, slot: u32) void {
    c.qs_encoder_set_tgmem(enc, len, slot);
}

fn encBarrier(enc: *anyopaque) void {
    c.qs_encoder_barrier_buffers(enc);
}

fn encLaunchBlocks(enc: *anyopaque, grid: [3]u32, block: [3]u32) void {
    c.qs_encoder_dispatch_threadgroups(enc, grid[0], grid[1], grid[2], block[0], block[1], block[2]);
}

fn encLaunchThreads(enc: *anyopaque, grid: [3]u32, block: [3]u32) void {
    c.qs_encoder_dispatch_threads(enc, grid[0], grid[1], grid[2], block[0], block[1], block[2]);
}

fn encEnd(enc: *anyopaque) void {
    c.qs_encoder_end(enc);
}

fn cmdCommitAsync(cmd: *anyopaque) Error!void {
    if (c.qs_cmdbuf_commit(cmd) != 0) return Error.CommandBufferCommitFailed;
}

fn cmdWait(cmd: *anyopaque) Error!hal.Timing {
    var t: hal.Timing = .{};
    if (c.qs_cmdbuf_wait(cmd, &t.start_s, &t.end_s) != 0) return Error.CommandBufferExecutionFailed;
    return t;
}

fn cmdCommitAndWait(cmd: *anyopaque) Error!hal.Timing {
    var t: hal.Timing = .{};
    if (c.qs_cmdbuf_commit_and_wait(cmd, &t.start_s, &t.end_s) != 0) return Error.CommandBufferExecutionFailed;
    return t;
}

fn cmdRelease(cmd: *anyopaque) void {
    c.qs_cmdbuf_release(cmd);
}

fn lastError() []const u8 {
    const ptr = c.qs_metal_last_error() orelse return "";
    return std.mem.span(ptr);
}

pub const vtable: hal.VTable = if (is_macos) .{
    .kind = .metal,
    .deviceInitDefault = deviceInitDefault,
    .deviceRelease = deviceRelease,
    .streamCreate = streamCreate,
    .streamRelease = streamRelease,
    .bufferAlloc = bufferAlloc,
    .bufferWrapHostNoCopy = bufferWrapHostNoCopy,
    .bufferRetain = bufferRetain,
    .bufferRelease = bufferRelease,
    .copyH2D = copyH2D,
    .copyD2H = copyD2H,
    .kernelCompile = kernelCompile,
    .kernelRelease = kernelRelease,
    .eventCreate = eventCreate,
    .eventRelease = eventRelease,
    .eventValue = eventValue,
    .eventSignalCpu = eventSignalCpu,
    .cmdBegin = cmdBegin,
    .cmdWaitEvent = cmdWaitEvent,
    .cmdSignalEvent = cmdSignalEvent,
    .cmdBeginCompute = cmdBeginCompute,
    .cmdBeginComputeConcurrent = cmdBeginComputeConcurrent,
    .encSetKernel = encSetKernel,
    .encSetBuffer = encSetBuffer,
    .encSetBuffers = encSetBuffers,
    .encReplayBatch = encReplayBatch,
    .encSetBytes = encSetBytes,
    .encSetSharedMem = encSetSharedMem,
    .encBarrier = encBarrier,
    .encLaunchBlocks = encLaunchBlocks,
    .encLaunchThreads = encLaunchThreads,
    .encEnd = encEnd,
    .cmdCommitAsync = cmdCommitAsync,
    .cmdWait = cmdWait,
    .cmdCommitAndWait = cmdCommitAndWait,
    .cmdRelease = cmdRelease,
    .lastError = lastError,
} else stub_vtable;

fn stubDevice(_: *hal.DeviceInfo) Error!*anyopaque {
    return Error.UnsupportedOperation;
}
fn stubRelease(_: *anyopaque) void {}
fn stubStream(_: *anyopaque) Error!*anyopaque {
    return Error.UnsupportedOperation;
}
fn stubBufAlloc(_: *anyopaque, _: usize, _: hal.MemoryDomain) Error!hal.RawBuffer {
    return Error.UnsupportedOperation;
}
fn stubWrap(_: *anyopaque, _: *anyopaque, _: usize) Error!*anyopaque {
    return Error.UnsupportedOperation;
}
fn stubRetain(_: *anyopaque) ?*anyopaque {
    return null;
}
fn stubCopyH2D(_: *anyopaque, _: *anyopaque, _: usize, _: []const u8) Error!void {
    return Error.UnsupportedOperation;
}
fn stubCopyD2H(_: *anyopaque, _: []u8, _: *anyopaque, _: usize) Error!void {
    return Error.UnsupportedOperation;
}
fn stubCompile(_: *anyopaque, _: hal.KernelLanguage, _: []const u8, _: [:0]const u8, _: MathMode) Error!hal.CompiledKernel {
    return Error.UnsupportedOperation;
}
fn stubEvent(_: *anyopaque) Error!*anyopaque {
    return Error.UnsupportedOperation;
}
fn stubEventVal(_: *anyopaque) u64 {
    return 0;
}
fn stubEventSig(_: *anyopaque, _: u64) void {}
fn stubCmd(_: *anyopaque, _: bool) Error!*anyopaque {
    return Error.UnsupportedOperation;
}
fn stubCmdEv(_: *anyopaque, _: *anyopaque, _: u64) Error!void {
    return Error.UnsupportedOperation;
}
fn stubEncBegin(_: *anyopaque) Error!*anyopaque {
    return Error.UnsupportedOperation;
}
fn stubSetKernel(_: *anyopaque, _: *anyopaque) void {}
fn stubSetBuf(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {}
fn stubSetBytes(_: *anyopaque, _: *const anyopaque, _: usize, _: u32) void {}
fn stubSetShared(_: *anyopaque, _: usize, _: u32) void {}
fn stubBarrier(_: *anyopaque) void {}
fn stubLaunch(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
fn stubCommit(_: *anyopaque) Error!void {
    return Error.UnsupportedOperation;
}
fn stubWait(_: *anyopaque) Error!hal.Timing {
    return Error.UnsupportedOperation;
}
fn stubLastError() []const u8 {
    return "Apple Metal backend is only available on macOS";
}

const stub_vtable: hal.VTable = .{
    .kind = .metal,
    .deviceInitDefault = stubDevice,
    .deviceRelease = stubRelease,
    .streamCreate = stubStream,
    .streamRelease = stubRelease,
    .bufferAlloc = stubBufAlloc,
    .bufferWrapHostNoCopy = stubWrap,
    .bufferRetain = stubRetain,
    .bufferRelease = stubRelease,
    .copyH2D = stubCopyH2D,
    .copyD2H = stubCopyD2H,
    .kernelCompile = stubCompile,
    .kernelRelease = stubRelease,
    .eventCreate = stubEvent,
    .eventRelease = stubRelease,
    .eventValue = stubEventVal,
    .eventSignalCpu = stubEventSig,
    .cmdBegin = stubCmd,
    .cmdWaitEvent = stubCmdEv,
    .cmdSignalEvent = stubCmdEv,
    .cmdBeginCompute = stubEncBegin,
    .encSetKernel = stubSetKernel,
    .encSetBuffer = stubSetBuf,
    .encSetBytes = stubSetBytes,
    .encSetSharedMem = stubSetShared,
    .encBarrier = stubBarrier,
    .encLaunchBlocks = stubLaunch,
    .encLaunchThreads = stubLaunch,
    .encEnd = stubRelease,
    .cmdCommitAsync = stubCommit,
    .cmdWait = stubWait,
    .cmdCommitAndWait = stubWait,
    .cmdRelease = stubRelease,
    .lastError = stubLastError,
};
