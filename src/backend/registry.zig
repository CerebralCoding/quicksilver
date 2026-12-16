//! Dynamic Backend Extension Registry & C ABI Bridge (`QS_BACKEND_ABI_VERSION = 1`).
//!
//! Enables every GPU engine backend (`quickmetal`, `quickcuda`, `quickrdna4`,
//! `quickhip`) to be packaged, distributed, and installed independently via `quickpack`
//! (`qpk`) into `.quickpack/backends/` and loaded dynamically at runtime via `dlopen` +
//! `QUICKSILVER_BACKEND_PATH`, while keeping zero-overhead static linking available too.

const std = @import("std");
const builtin = @import("builtin");
const types = @import("../types.zig");
const hal = @import("backend.zig");

const Error = types.Error;
const MathMode = types.MathMode;
const BackendKind = hal.BackendKind;
const DeviceInfo = hal.DeviceInfo;
const RawBuffer = hal.RawBuffer;
const CompiledKernel = hal.CompiledKernel;
const MemoryDomain = hal.MemoryDomain;
const KernelLanguage = hal.KernelLanguage;
const Timing = hal.Timing;
const VTable = hal.VTable;

pub const QS_BACKEND_ABI_VERSION: u32 = 1;

pub const QsBackendDeviceInfo = extern struct {
    backend: u8 = 0,
    name: [128]u8 = @splat(0),
    max_buffer_bytes: u64 = 0,
    recommended_working_set_bytes: u64 = 0,
    shared_mem_per_block_bytes: u32 = 0,
    max_threads_per_block: u32 = 0,
    warp_size: u32 = 32,
    api_version: u32 = 0,
    has_unified_memory: u8 = 0,
    matrix_accel: u8 = 0,
};

pub const QsBackendRawBuffer = extern struct {
    raw: ?*anyopaque = null,
    host_ptr: ?[*]u8 = null,
    len: usize = 0,
    domain: u8 = 0,
};

pub const QsBackendCompiledKernel = extern struct {
    raw: ?*anyopaque = null,
    max_threads_per_block: u32 = 0,
    warp_size: u32 = 32,
};

pub const QsBackendTiming = extern struct {
    start_s: f64 = 0.0,
    end_s: f64 = 0.0,
};

pub const QsBackendVTable = extern struct {
    struct_size: u32 = @sizeOf(QsBackendVTable),
    kind: u8,
    name: [*:0]const u8,
    version: [*:0]const u8,

    device_init_default: *const fn (*QsBackendDeviceInfo, *?*anyopaque) callconv(.c) c_int,
    device_release: *const fn (*anyopaque) callconv(.c) void,
    stream_create: *const fn (*anyopaque, *?*anyopaque) callconv(.c) c_int,
    stream_release: *const fn (*anyopaque) callconv(.c) void,

    buffer_alloc: *const fn (*anyopaque, usize, u8, *QsBackendRawBuffer) callconv(.c) c_int,
    buffer_wrap_host_nocopy: *const fn (*anyopaque, *anyopaque, usize, *?*anyopaque) callconv(.c) c_int,
    buffer_retain: *const fn (*anyopaque) callconv(.c) ?*anyopaque,
    buffer_release: *const fn (*anyopaque) callconv(.c) void,
    copy_h2d: *const fn (*anyopaque, *anyopaque, usize, [*]const u8, usize) callconv(.c) c_int,
    copy_d2h: *const fn (*anyopaque, [*]u8, usize, *anyopaque, usize) callconv(.c) c_int,

    kernel_compile: *const fn (*anyopaque, u8, [*]const u8, usize, [*:0]const u8, i32, *QsBackendCompiledKernel) callconv(.c) c_int,
    kernel_release: *const fn (*anyopaque) callconv(.c) void,

    event_create: *const fn (*anyopaque, *?*anyopaque) callconv(.c) c_int,
    event_release: *const fn (*anyopaque) callconv(.c) void,
    event_value: *const fn (*anyopaque) callconv(.c) u64,
    event_signal_cpu: *const fn (*anyopaque, u64) callconv(.c) void,

    cmd_begin: *const fn (*anyopaque, c_int, *?*anyopaque) callconv(.c) c_int,
    cmd_wait_event: *const fn (*anyopaque, *anyopaque, u64) callconv(.c) c_int,
    cmd_signal_event: *const fn (*anyopaque, *anyopaque, u64) callconv(.c) c_int,
    cmd_begin_compute: *const fn (*anyopaque, *?*anyopaque) callconv(.c) c_int,
    enc_set_kernel: *const fn (*anyopaque, *anyopaque) callconv(.c) void,
    enc_set_buffer: *const fn (*anyopaque, *anyopaque, usize, u32) callconv(.c) void,
    enc_set_bytes: *const fn (*anyopaque, *const anyopaque, usize, u32) callconv(.c) void,
    enc_set_shared_mem: *const fn (*anyopaque, usize, u32) callconv(.c) void,
    enc_barrier: *const fn (*anyopaque) callconv(.c) void,
    enc_launch_blocks: *const fn (*anyopaque, u32, u32, u32, u32, u32, u32) callconv(.c) void,
    enc_launch_threads: *const fn (*anyopaque, u32, u32, u32, u32, u32, u32) callconv(.c) void,
    enc_end: *const fn (*anyopaque) callconv(.c) void,
    cmd_commit_async: *const fn (*anyopaque) callconv(.c) c_int,
    cmd_wait: *const fn (*anyopaque, *QsBackendTiming) callconv(.c) c_int,
    cmd_commit_and_wait: *const fn (*anyopaque, *QsBackendTiming) callconv(.c) c_int,
    cmd_release: *const fn (*anyopaque) callconv(.c) void,

    graph_instantiate: ?*const fn (*anyopaque, *const anyopaque, *?*anyopaque) callconv(.c) c_int = null,
    graph_launch: ?*const fn (*anyopaque, *anyopaque, *const anyopaque) callconv(.c) c_int = null,
    graph_release: ?*const fn (*anyopaque) callconv(.c) void = null,

    last_error: *const fn () callconv(.c) [*:0]const u8,
};

pub const QsBackendPluginInitFn = *const fn (*?*const QsBackendVTable, *u32) callconv(.c) c_int;

const NUM_KINDS = 4;

var g_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_discover_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_discovered: bool = false;
var g_c_vtables: [NUM_KINDS]?*const QsBackendVTable = @splat(null);
var g_dl_handles: [NUM_KINDS]?*anyopaque = @splat(null);
var g_registered_vtables: [NUM_KINDS]?*const VTable = @splat(null);

/// Comptime-generated Zig `hal.VTable` trampoline forwarding directly into the dynamically
/// loaded C ABI `QsBackendVTable` for backend slot `kind`.
fn makeDynamicVTable(comptime kind: BackendKind) VTable {
    const idx = @intFromEnum(kind);
    const Impl = struct {
        inline fn cvt() ?*const QsBackendVTable {
            return @atomicLoad(?*const QsBackendVTable, &g_c_vtables[idx], .acquire);
        }

        fn deviceInitDefault(out_info: *DeviceInfo) Error!*anyopaque {
            const c = cvt() orelse return Error.UnsupportedOperation;
            var ci: QsBackendDeviceInfo = .{};
            var raw: ?*anyopaque = null;
            if (c.device_init_default(&ci, &raw) != 0) return Error.NoMetalDevice;
            out_info.* = .{
                .backend = kind,
                .name_buf = ci.name,
                .name_len = std.mem.indexOfScalar(u8, &ci.name, 0) orelse ci.name.len,
                .max_buffer_bytes = ci.max_buffer_bytes,
                .recommended_working_set_bytes = ci.recommended_working_set_bytes,
                .shared_mem_per_block_bytes = ci.shared_mem_per_block_bytes,
                .max_threads_per_block = ci.max_threads_per_block,
                .warp_size = if (ci.warp_size > 0) ci.warp_size else 32,
                .api_version = ci.api_version,
                .has_unified_memory = ci.has_unified_memory != 0,
                .matrix_accel = std.enums.fromInt(hal.MatrixAccel, ci.matrix_accel) orelse .none,
            };
            return raw orelse Error.NoMetalDevice;
        }
        fn deviceRelease(dev: *anyopaque) void {
            if (cvt()) |c| c.device_release(dev);
        }
        fn streamCreate(dev: *anyopaque) Error!*anyopaque {
            const c = cvt() orelse return Error.UnsupportedOperation;
            var raw: ?*anyopaque = null;
            if (c.stream_create(dev, &raw) != 0) return Error.QueueCreateFailed;
            return raw orelse Error.QueueCreateFailed;
        }
        fn streamRelease(s: *anyopaque) void {
            if (cvt()) |c| c.stream_release(s);
        }
        fn bufferAlloc(dev: *anyopaque, len: usize, domain: MemoryDomain) Error!RawBuffer {
            const c = cvt() orelse return Error.UnsupportedOperation;
            var rb: QsBackendRawBuffer = .{};
            if (c.buffer_alloc(dev, len, @intFromEnum(domain), &rb) != 0) return Error.BufferAllocFailed;
            return .{
                .raw = rb.raw orelse return Error.BufferAllocFailed,
                .host_ptr = rb.host_ptr,
                .len = rb.len,
                .domain = std.enums.fromInt(MemoryDomain, rb.domain) orelse domain,
            };
        }
        fn bufferWrapHostNoCopy(dev: *anyopaque, ptr: *anyopaque, len: usize) Error!*anyopaque {
            const c = cvt() orelse return Error.UnsupportedOperation;
            var raw: ?*anyopaque = null;
            if (c.buffer_wrap_host_nocopy(dev, ptr, len, &raw) != 0) return Error.BufferWrapFailed;
            return raw orelse Error.BufferWrapFailed;
        }
        fn bufferRetain(buf: *anyopaque) ?*anyopaque {
            const c = cvt() orelse return null;
            return c.buffer_retain(buf);
        }
        fn bufferRelease(buf: *anyopaque) void {
            if (cvt()) |c| c.buffer_release(buf);
        }
        fn copyH2D(s: *anyopaque, dst_buf: *anyopaque, dst_off: usize, src: []const u8) Error!void {
            const c = cvt() orelse return Error.UnsupportedOperation;
            if (c.copy_h2d(s, dst_buf, dst_off, src.ptr, src.len) != 0) return Error.CommandBufferExecutionFailed;
        }
        fn copyD2H(s: *anyopaque, dst: []u8, src_buf: *anyopaque, src_off: usize) Error!void {
            const c = cvt() orelse return Error.UnsupportedOperation;
            if (c.copy_d2h(s, dst.ptr, dst.len, src_buf, src_off) != 0) return Error.CommandBufferExecutionFailed;
        }
        fn kernelCompile(dev: *anyopaque, lang: KernelLanguage, src: []const u8, fn_z: [:0]const u8, mm: MathMode) Error!CompiledKernel {
            const c = cvt() orelse return Error.UnsupportedOperation;
            var ck: QsBackendCompiledKernel = .{};
            if (c.kernel_compile(dev, @intFromEnum(lang), src.ptr, src.len, fn_z.ptr, @intFromEnum(mm), &ck) != 0) {
                return Error.PipelineCompileFailed;
            }
            return .{
                .raw = ck.raw orelse return Error.PipelineCompileFailed,
                .max_threads_per_block = ck.max_threads_per_block,
                .warp_size = ck.warp_size,
            };
        }
        fn kernelRelease(k: *anyopaque) void {
            if (cvt()) |c| c.kernel_release(k);
        }
        fn eventCreate(dev: *anyopaque) Error!*anyopaque {
            const c = cvt() orelse return Error.UnsupportedOperation;
            var raw: ?*anyopaque = null;
            if (c.event_create(dev, &raw) != 0) return Error.SharedEventCreateFailed;
            return raw orelse Error.SharedEventCreateFailed;
        }
        fn eventRelease(ev: *anyopaque) void {
            if (cvt()) |c| c.event_release(ev);
        }
        fn eventValue(ev: *anyopaque) u64 {
            const c = cvt() orelse return 0;
            return c.event_value(ev);
        }
        fn eventSignalCpu(ev: *anyopaque, val: u64) void {
            if (cvt()) |c| c.event_signal_cpu(ev, val);
        }
        fn cmdBegin(s: *anyopaque, unretained: bool) Error!*anyopaque {
            const c = cvt() orelse return Error.UnsupportedOperation;
            var raw: ?*anyopaque = null;
            if (c.cmd_begin(s, if (unretained) 1 else 0, &raw) != 0) return Error.CommandBufferBeginFailed;
            return raw orelse Error.CommandBufferBeginFailed;
        }
        fn cmdWaitEvent(cmd: *anyopaque, ev: *anyopaque, val: u64) Error!void {
            const c = cvt() orelse return Error.UnsupportedOperation;
            if (c.cmd_wait_event(cmd, ev, val) != 0) return Error.SharedEventOpFailed;
        }
        fn cmdSignalEvent(cmd: *anyopaque, ev: *anyopaque, val: u64) Error!void {
            const c = cvt() orelse return Error.UnsupportedOperation;
            if (c.cmd_signal_event(cmd, ev, val) != 0) return Error.SharedEventOpFailed;
        }
        fn cmdBeginCompute(cmd: *anyopaque) Error!*anyopaque {
            const c = cvt() orelse return Error.UnsupportedOperation;
            var raw: ?*anyopaque = null;
            if (c.cmd_begin_compute(cmd, &raw) != 0) return Error.EncoderBeginFailed;
            return raw orelse Error.EncoderBeginFailed;
        }
        fn encSetKernel(enc: *anyopaque, k: *anyopaque) void {
            if (cvt()) |c| c.enc_set_kernel(enc, k);
        }
        fn encSetBuffer(enc: *anyopaque, buf: *anyopaque, off: usize, slot: u32) void {
            if (cvt()) |c| c.enc_set_buffer(enc, buf, off, slot);
        }
        fn encSetBytes(enc: *anyopaque, ptr: *const anyopaque, len: usize, slot: u32) void {
            if (cvt()) |c| c.enc_set_bytes(enc, ptr, len, slot);
        }
        fn encSetSharedMem(enc: *anyopaque, len: usize, slot: u32) void {
            if (cvt()) |c| c.enc_set_shared_mem(enc, len, slot);
        }
        fn encBarrier(enc: *anyopaque) void {
            if (cvt()) |c| c.enc_barrier(enc);
        }
        fn encLaunchBlocks(enc: *anyopaque, g: [3]u32, b: [3]u32) void {
            if (cvt()) |c| c.enc_launch_blocks(enc, g[0], g[1], g[2], b[0], b[1], b[2]);
        }
        fn encLaunchThreads(enc: *anyopaque, g: [3]u32, b: [3]u32) void {
            if (cvt()) |c| c.enc_launch_threads(enc, g[0], g[1], g[2], b[0], b[1], b[2]);
        }
        fn encEnd(enc: *anyopaque) void {
            if (cvt()) |c| c.enc_end(enc);
        }
        fn cmdCommitAsync(cmd: *anyopaque) Error!void {
            const c = cvt() orelse return Error.UnsupportedOperation;
            if (c.cmd_commit_async(cmd) != 0) return Error.CommandBufferCommitFailed;
        }
        fn cmdWait(cmd: *anyopaque) Error!Timing {
            const c = cvt() orelse return Error.UnsupportedOperation;
            var t: QsBackendTiming = .{};
            if (c.cmd_wait(cmd, &t) != 0) return Error.CommandBufferExecutionFailed;
            return .{ .start_s = t.start_s, .end_s = t.end_s };
        }
        fn cmdCommitAndWait(cmd: *anyopaque) Error!Timing {
            const c = cvt() orelse return Error.UnsupportedOperation;
            var t: QsBackendTiming = .{};
            if (c.cmd_commit_and_wait(cmd, &t) != 0) return Error.CommandBufferExecutionFailed;
            return .{ .start_s = t.start_s, .end_s = t.end_s };
        }
        fn cmdRelease(cmd: *anyopaque) void {
            if (cvt()) |c| c.cmd_release(cmd);
        }
        fn lastError() []const u8 {
            const c = cvt() orelse return "quicksilver backend extension not loaded";
            return std.mem.span(c.last_error());
        }
    };

    return .{
        .kind = kind,
        .deviceInitDefault = Impl.deviceInitDefault,
        .deviceRelease = Impl.deviceRelease,
        .streamCreate = Impl.streamCreate,
        .streamRelease = Impl.streamRelease,
        .bufferAlloc = Impl.bufferAlloc,
        .bufferWrapHostNoCopy = Impl.bufferWrapHostNoCopy,
        .bufferRetain = Impl.bufferRetain,
        .bufferRelease = Impl.bufferRelease,
        .copyH2D = Impl.copyH2D,
        .copyD2H = Impl.copyD2H,
        .kernelCompile = Impl.kernelCompile,
        .kernelRelease = Impl.kernelRelease,
        .eventCreate = Impl.eventCreate,
        .eventRelease = Impl.eventRelease,
        .eventValue = Impl.eventValue,
        .eventSignalCpu = Impl.eventSignalCpu,
        .cmdBegin = Impl.cmdBegin,
        .cmdWaitEvent = Impl.cmdWaitEvent,
        .cmdSignalEvent = Impl.cmdSignalEvent,
        .cmdBeginCompute = Impl.cmdBeginCompute,
        .encSetKernel = Impl.encSetKernel,
        .encSetBuffer = Impl.encSetBuffer,
        .encSetBytes = Impl.encSetBytes,
        .encSetSharedMem = Impl.encSetSharedMem,
        .encBarrier = Impl.encBarrier,
        .encLaunchBlocks = Impl.encLaunchBlocks,
        .encLaunchThreads = Impl.encLaunchThreads,
        .encEnd = Impl.encEnd,
        .cmdCommitAsync = Impl.cmdCommitAsync,
        .cmdWait = Impl.cmdWait,
        .cmdCommitAndWait = Impl.cmdCommitAndWait,
        .cmdRelease = Impl.cmdRelease,
        .lastError = Impl.lastError,
    };
}

const g_dyn_vtables = [NUM_KINDS]VTable{
    makeDynamicVTable(.metal),
    makeDynamicVTable(.cuda),
    makeDynamicVTable(.hip),
    makeDynamicVTable(.rdna4_hsa),
};

/// Build a C ABI `QsBackendVTable` exporter from any Zig `hal.VTable` (used by all 4
/// standalone backend extension `.dylib`/`.so` packages: `quickmetal`, `quickcuda`, `quickrdna4`, `quickhip`).
pub fn exportZigVTable(
    comptime vt: *const VTable,
    comptime pkg_name: [:0]const u8,
    comptime pkg_version: [:0]const u8,
) QsBackendVTable {
    const Wrap = struct {
        threadlocal var err_buf: [256]u8 = @splat(0);

        fn devInit(out_info: *QsBackendDeviceInfo, out_dev: *?*anyopaque) callconv(.c) c_int {
            var di: DeviceInfo = .{};
            const raw = vt.deviceInitDefault(&di) catch return -1;
            out_info.* = .{
                .backend = @intFromEnum(vt.kind),
                .name = di.name_buf,
                .max_buffer_bytes = di.max_buffer_bytes,
                .recommended_working_set_bytes = di.recommended_working_set_bytes,
                .shared_mem_per_block_bytes = di.shared_mem_per_block_bytes,
                .max_threads_per_block = di.max_threads_per_block,
                .warp_size = di.warp_size,
                .api_version = di.api_version,
                .has_unified_memory = if (di.has_unified_memory) 1 else 0,
                .matrix_accel = @intFromEnum(di.matrix_accel),
            };
            out_dev.* = raw;
            return 0;
        }
        fn devRel(d: *anyopaque) callconv(.c) void {
            vt.deviceRelease(d);
        }
        fn stCreate(d: *anyopaque, out_s: *?*anyopaque) callconv(.c) c_int {
            out_s.* = vt.streamCreate(d) catch return -1;
            return 0;
        }
        fn stRel(s: *anyopaque) callconv(.c) void {
            vt.streamRelease(s);
        }
        fn bufAlloc(d: *anyopaque, len: usize, dom: u8, out_b: *QsBackendRawBuffer) callconv(.c) c_int {
            const md = std.enums.fromInt(MemoryDomain, dom) orelse .unified_shared;
            const rb = vt.bufferAlloc(d, len, md) catch return -1;
            out_b.* = .{ .raw = rb.raw, .host_ptr = rb.host_ptr, .len = rb.len, .domain = @intFromEnum(rb.domain) };
            return 0;
        }
        fn bufWrap(d: *anyopaque, ptr: *anyopaque, len: usize, out_b: *?*anyopaque) callconv(.c) c_int {
            out_b.* = vt.bufferWrapHostNoCopy(d, ptr, len) catch return -1;
            return 0;
        }
        fn bufRet(b: *anyopaque) callconv(.c) ?*anyopaque {
            return vt.bufferRetain(b);
        }
        fn bufRel(b: *anyopaque) callconv(.c) void {
            vt.bufferRelease(b);
        }
        fn cpH2D(s: *anyopaque, dst: *anyopaque, off: usize, src: [*]const u8, len: usize) callconv(.c) c_int {
            vt.copyH2D(s, dst, off, src[0..len]) catch return -1;
            return 0;
        }
        fn cpD2H(s: *anyopaque, dst: [*]u8, len: usize, src: *anyopaque, off: usize) callconv(.c) c_int {
            vt.copyD2H(s, dst[0..len], src, off) catch return -1;
            return 0;
        }
        fn kCompile(d: *anyopaque, lang_u: u8, src: [*]const u8, src_len: usize, fn_z: [*:0]const u8, mm_i: i32, out_k: *QsBackendCompiledKernel) callconv(.c) c_int {
            const lang = std.enums.fromInt(KernelLanguage, lang_u) orelse return -1;
            const mm = std.enums.fromInt(MathMode, mm_i) orelse .fast;
            const ck = vt.kernelCompile(d, lang, src[0..src_len], std.mem.span(fn_z), mm) catch return -1;
            out_k.* = .{ .raw = ck.raw, .max_threads_per_block = ck.max_threads_per_block, .warp_size = ck.warp_size };
            return 0;
        }
        fn kRel(k: *anyopaque) callconv(.c) void {
            vt.kernelRelease(k);
        }
        fn evCreate(d: *anyopaque, out_e: *?*anyopaque) callconv(.c) c_int {
            out_e.* = vt.eventCreate(d) catch return -1;
            return 0;
        }
        fn evRel(e: *anyopaque) callconv(.c) void {
            vt.eventRelease(e);
        }
        fn evVal(e: *anyopaque) callconv(.c) u64 {
            return vt.eventValue(e);
        }
        fn evSig(e: *anyopaque, v: u64) callconv(.c) void {
            vt.eventSignalCpu(e, v);
        }
        fn cBegin(s: *anyopaque, unret: c_int, out_c: *?*anyopaque) callconv(.c) c_int {
            out_c.* = vt.cmdBegin(s, unret != 0) catch return -1;
            return 0;
        }
        fn cWaitEv(c: *anyopaque, e: *anyopaque, v: u64) callconv(.c) c_int {
            vt.cmdWaitEvent(c, e, v) catch return -1;
            return 0;
        }
        fn cSigEv(c: *anyopaque, e: *anyopaque, v: u64) callconv(.c) c_int {
            vt.cmdSignalEvent(c, e, v) catch return -1;
            return 0;
        }
        fn cBeginComp(c: *anyopaque, out_enc: *?*anyopaque) callconv(.c) c_int {
            out_enc.* = vt.cmdBeginCompute(c) catch return -1;
            return 0;
        }
        fn eSetK(e: *anyopaque, k: *anyopaque) callconv(.c) void {
            vt.encSetKernel(e, k);
        }
        fn eSetB(e: *anyopaque, b: *anyopaque, off: usize, slot: u32) callconv(.c) void {
            vt.encSetBuffer(e, b, off, slot);
        }
        fn eSetBy(e: *anyopaque, ptr: *const anyopaque, len: usize, slot: u32) callconv(.c) void {
            vt.encSetBytes(e, ptr, len, slot);
        }
        fn eSetSm(e: *anyopaque, len: usize, slot: u32) callconv(.c) void {
            vt.encSetSharedMem(e, len, slot);
        }
        fn eBar(e: *anyopaque) callconv(.c) void {
            vt.encBarrier(e);
        }
        fn eBlk(e: *anyopaque, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32) callconv(.c) void {
            vt.encLaunchBlocks(e, .{ gx, gy, gz }, .{ bx, by, bz });
        }
        fn eThr(e: *anyopaque, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32) callconv(.c) void {
            vt.encLaunchThreads(e, .{ gx, gy, gz }, .{ bx, by, bz });
        }
        fn eEnd(e: *anyopaque) callconv(.c) void {
            vt.encEnd(e);
        }
        fn cCommit(c: *anyopaque) callconv(.c) c_int {
            vt.cmdCommitAsync(c) catch return -1;
            return 0;
        }
        fn cWait(c: *anyopaque, out_t: *QsBackendTiming) callconv(.c) c_int {
            const t = vt.cmdWait(c) catch return -1;
            out_t.* = .{ .start_s = t.start_s, .end_s = t.end_s };
            return 0;
        }
        fn cCommitWait(c: *anyopaque, out_t: *QsBackendTiming) callconv(.c) c_int {
            const t = vt.cmdCommitAndWait(c) catch return -1;
            out_t.* = .{ .start_s = t.start_s, .end_s = t.end_s };
            return 0;
        }
        fn cRel(c: *anyopaque) callconv(.c) void {
            vt.cmdRelease(c);
        }
        fn lastErr() callconv(.c) [*:0]const u8 {
            const msg = vt.lastError();
            const n = @min(msg.len, err_buf.len - 1);
            @memcpy(err_buf[0..n], msg[0..n]);
            err_buf[n] = 0;
            return @ptrCast(&err_buf);
        }
    };

    return .{
        .struct_size = @sizeOf(QsBackendVTable),
        .kind = @intFromEnum(vt.kind),
        .name = pkg_name.ptr,
        .version = pkg_version.ptr,
        .device_init_default = Wrap.devInit,
        .device_release = Wrap.devRel,
        .stream_create = Wrap.stCreate,
        .stream_release = Wrap.stRel,
        .buffer_alloc = Wrap.bufAlloc,
        .buffer_wrap_host_nocopy = Wrap.bufWrap,
        .buffer_retain = Wrap.bufRet,
        .buffer_release = Wrap.bufRel,
        .copy_h2d = Wrap.cpH2D,
        .copy_d2h = Wrap.cpD2H,
        .kernel_compile = Wrap.kCompile,
        .kernel_release = Wrap.kRel,
        .event_create = Wrap.evCreate,
        .event_release = Wrap.evRel,
        .event_value = Wrap.evVal,
        .event_signal_cpu = Wrap.evSig,
        .cmd_begin = Wrap.cBegin,
        .cmd_wait_event = Wrap.cWaitEv,
        .cmd_signal_event = Wrap.cSigEv,
        .cmd_begin_compute = Wrap.cBeginComp,
        .enc_set_kernel = Wrap.eSetK,
        .enc_set_buffer = Wrap.eSetB,
        .enc_set_bytes = Wrap.eSetBy,
        .enc_set_shared_mem = Wrap.eSetSm,
        .enc_barrier = Wrap.eBar,
        .enc_launch_blocks = Wrap.eBlk,
        .enc_launch_threads = Wrap.eThr,
        .enc_end = Wrap.eEnd,
        .cmd_commit_async = Wrap.cCommit,
        .cmd_wait = Wrap.cWait,
        .cmd_commit_and_wait = Wrap.cCommitWait,
        .cmd_release = Wrap.cRel,
        .last_error = Wrap.lastErr,
    };
}

/// Register an in-process Zig `VTable` override for `vt.kind`.
pub fn registerVTable(vt: *const VTable) void {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    const idx = @intFromEnum(vt.kind);
    g_registered_vtables[idx] = vt;
}

/// Dynamically load a backend extension shared library (`.dylib` / `.so`) exporting
/// `qs_backend_plugin_init` and register its `QsBackendVTable` into the active registry.
pub fn loadBackendPlugin(path_z: [:0]const u8) Error!BackendKind {
    const handle = std.c.dlopen(path_z.ptr, if (comptime builtin.os.tag == .linux) .{ .LAZY = true } else .{ .LAZY = true, .LOCAL = true }) orelse {
        return Error.PluginLoadFailed;
    };
    const sym = std.c.dlsym(handle, "qs_backend_plugin_init") orelse {
        _ = std.c.dlclose(handle);
        return Error.PluginLoadFailed;
    };
    const init_fn: QsBackendPluginInitFn = @ptrCast(@alignCast(sym));
    var c_vt_opt: ?*const QsBackendVTable = null;
    var abi_ver: u32 = 0;
    if (init_fn(&c_vt_opt, &abi_ver) != 0 or abi_ver != QS_BACKEND_ABI_VERSION) {
        _ = std.c.dlclose(handle);
        return Error.PluginAbiMismatch;
    }
    const c_vt = c_vt_opt orelse {
        _ = std.c.dlclose(handle);
        return Error.PluginAbiMismatch;
    };
    if (c_vt.struct_size != @sizeOf(QsBackendVTable)) {
        _ = std.c.dlclose(handle);
        return Error.PluginAbiMismatch;
    }
    const kind = std.enums.fromInt(BackendKind, c_vt.kind) orelse {
        _ = std.c.dlclose(handle);
        return Error.PluginAbiMismatch;
    };

    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    const idx = @intFromEnum(kind);
    @atomicStore(?*const QsBackendVTable, &g_c_vtables[idx], c_vt, .release);
    g_registered_vtables[idx] = &g_dyn_vtables[idx];
    // Keep handle resident for the lifetime of the process (GPUs may hold async callbacks/strings).
    g_dl_handles[idx] = handle;
    return kind;
}

/// Discover and load backend extensions from `QUICKSILVER_BACKEND_PATH` (colon-separated dirs)
/// and `.quickpack/backends/` (installed by `qpk`). Returns count of newly loaded backends.
pub fn discoverBackends() usize {
    _ = std.c.pthread_mutex_lock(&g_discover_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_discover_mu);
    if (g_discovered) return 0;

    var loaded: usize = 0;
    if (std.c.getenv("QUICKSILVER_BACKEND_PATH")) |env_p| {
        const span = std.mem.span(env_p);
        var it = std.mem.splitScalar(u8, span, ':');
        while (it.next()) |dir| {
            if (dir.len > 0) loaded += scanBackendDir(dir);
        }
    }
    loaded += scanBackendDir(".quickpack/backends");
    g_discovered = true;
    return loaded;
}

/// Returns `true` if `name` matches one of the recognized modular backend extension library filenames
/// (`libquickmetal`, `libquickcuda`, `libquickrdna4`, `libquickhip`, with or without `lib` prefix,
/// or `libquicksilver_backend_<metal|cuda|rdna4|hip>`) for the given shared-library `suffix` (`.dylib` or `.so`).
/// Explicitly rejects generic `libquickrdna.{dylib,so}` so only RDNA 4 (`quickrdna4`) extensions are discovered.
pub fn isBackendLibFilename(name: []const u8, suffix: []const u8) bool {
    if (!std.mem.endsWith(u8, name, suffix)) return false;
    const stem = name[0 .. name.len - suffix.len];
    const valid_stems = [_][]const u8{
        "libquickmetal",
        "quickmetal",
        "libquickcuda",
        "quickcuda",
        "libquickrdna4",
        "quickrdna4",
        "libquickhip",
        "quickhip",
        "libquicksilver_backend_metal",
        "libquicksilver_backend_cuda",
        "libquicksilver_backend_rdna4",
        "libquicksilver_backend_hip",
    };
    for (valid_stems) |s| {
        if (std.mem.eql(u8, stem, s)) return true;
    }
    return false;
}

fn scanBackendDir(dir_path: []const u8) usize {
    const suffix = if (builtin.os.tag == .macos) ".dylib" else ".so";
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (dir_path.len >= path_buf.len) return 0;
    @memcpy(path_buf[0..dir_path.len], dir_path);
    path_buf[dir_path.len] = 0;
    const dir = std.c.opendir(@ptrCast(&path_buf)) orelse return 0;
    defer _ = std.c.closedir(dir);

    var count: usize = 0;
    while (std.c.readdir(dir)) |ent| {
        const name = std.mem.sliceTo(&ent.name, 0);
        if (!isBackendLibFilename(name, suffix)) continue;
        if (dir_path.len + 1 + name.len >= path_buf.len) continue;
        @memcpy(path_buf[0..dir_path.len], dir_path);
        path_buf[dir_path.len] = '/';
        @memcpy(path_buf[dir_path.len + 1 .. dir_path.len + 1 + name.len], name);
        path_buf[dir_path.len + 1 + name.len] = 0;
        const full_z: [:0]const u8 = path_buf[0 .. dir_path.len + 1 + name.len :0];
        if (loadBackendPlugin(full_z)) |_| {
            count += 1;
        } else |_| {}
    }
    return count;
}

/// Returns a dynamically registered backend VTable for `kind`, if one has been loaded.
pub fn lookupRegistered(kind: BackendKind) ?*const VTable {
    _ = discoverBackends();
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    return g_registered_vtables[@intFromEnum(kind)];
}

pub fn isDynamicallyLoaded(kind: BackendKind) bool {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    return g_registered_vtables[@intFromEnum(kind)] != null;
}

pub fn loadedBackendName(kind: BackendKind) ?[]const u8 {
    const idx = @intFromEnum(kind);
    if (@atomicLoad(?*const QsBackendVTable, &g_c_vtables[idx], .acquire)) |cvt| {
        return std.mem.span(cvt.name);
    }
    return null;
}

// ── C ABI Helpers (exported via `src/mlx_compat/c_abi.zig` in `libquicksilver`) ──

pub fn cBackendLoad(path_z: ?[*:0]const u8) c_int {
    const p = path_z orelse return -1;
    _ = loadBackendPlugin(std.mem.span(p)) catch return -1;
    return 0;
}

pub fn cBackendDiscover() c_int {
    return @intCast(discoverBackends());
}

pub fn cBackendIsLoaded(kind_u: u8) c_int {
    const kind = std.enums.fromInt(BackendKind, kind_u) orelse return 0;
    return if (isDynamicallyLoaded(kind)) 1 else 0;
}

pub fn cBackendName(kind_u: u8) ?[*:0]const u8 {
    const kind = std.enums.fromInt(BackendKind, kind_u) orelse return null;
    const idx = @intFromEnum(kind);
    if (@atomicLoad(?*const QsBackendVTable, &g_c_vtables[idx], .acquire)) |cvt| {
        return cvt.name;
    }
    return null;
}
