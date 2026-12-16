//! CUDA Driver + NVRTC backend for 64-bit Linux/WSL. Device children hold
//! references to the primary context. Push/pop preserves the caller's context.
const std = @import("std");
const types = @import("../types.zig");
const hal = @import("backend.zig");
const api = @import("cuda_api.zig");
const check = api.check;
const Error = types.Error;
const H = *anyopaque;
const alloc = std.heap.c_allocator;
const Ref = std.atomic.Value(usize);
const slots = types.MAX_METAL_BUFFERS;

fn as(comptime T: type, p: H) *T {
    return @ptrCast(@alignCast(p));
}
fn retain(p: anytype) void {
    _ = p.refs.fetchAdd(1, .monotonic);
}
fn release(p: anytype) void {
    if (p.refs.fetchSub(1, .acq_rel) == 1) {
        p.destroy();
        alloc.destroy(p);
    }
}

const Device = struct {
    refs: Ref = .init(1),
    driver: H,
    cu: api.Driver,
    ordinal: c_int,
    ctx: H,
    major: u32,
    minor: u32,
    warp: u32,

    fn push(d: *Device) Error!void {
        try check(d.cu.cuCtxPushCurrent_v2(d.ctx), "cuCtxPushCurrent", error.BackendUnavailable);
    }
    fn pop(d: *Device) void {
        var prev: H = undefined;
        _ = d.cu.cuCtxPopCurrent_v2(&prev);
    }
    fn destroy(d: *Device) void {
        _ = d.cu.cuDevicePrimaryCtxRelease_v2(d.ordinal);
        api.close(d.driver);
    }
};

fn attribute(cu: *const api.Driver, ordinal: c_int, id: c_int) Error!u32 {
    var value: c_int = 0;
    try check(cu.cuDeviceGetAttribute(&value,id,ordinal),"cuDeviceGetAttribute",error.DeviceInfoFailed);
    return @intCast(value);
}
fn init(info: *hal.DeviceInfo) Error!H {
    const lib = try api.open(&.{"libcuda.so.1"});
    errdefer api.close(lib);
    const cu = try api.bind(api.Driver,lib);
    var ordinal: c_int = undefined;
    try check(cu.cuInit(0),"cuInit",error.UnsupportedOperation);
    try check(cu.cuDeviceGet(&ordinal,0),"cuDeviceGet",error.UnsupportedOperation);
    var version: c_int = 0;
    var mem: usize = 0;
    const major = try attribute(&cu, ordinal, 75);
    const minor = try attribute(&cu, ordinal, 76);
    try check(cu.cuDriverGetVersion(&version),"cuDriverGetVersion",error.DeviceInfoFailed);
    try check(cu.cuDeviceTotalMem_v2(&mem,ordinal),"cuDeviceTotalMem",error.DeviceInfoFailed);
    info.* = .{
        .backend = .cuda,
        .api_version = @intCast(@divTrunc(version,1000)*65536 + @divTrunc(@mod(version,1000),10)),
        .max_buffer_bytes = mem,
        .recommended_working_set_bytes = mem - mem/8,
        .max_threads_per_block = try attribute(&cu,ordinal,1),
        .shared_mem_per_block_bytes = try attribute(&cu,ordinal,8),
        .warp_size = try attribute(&cu,ordinal,10),
        .matrix_accel = if (major >= 7) .nvidia_wmma else .none,
        // Managed allocations are opt-in on discrete devices.
        .has_unified_memory = false,
    };
    try check(cu.cuDeviceGetName(&info.name_buf,info.name_buf.len,ordinal),"cuDeviceGetName",error.DeviceInfoFailed);
    info.name_len = std.mem.sliceTo(&info.name_buf,0).len;
    const d = try alloc.create(Device);
    errdefer alloc.destroy(d);
    var ctx: H = undefined;
    try check(cu.cuDevicePrimaryCtxRetain(&ctx,ordinal),"cuDevicePrimaryCtxRetain",error.BackendUnavailable);
    d.* = .{.driver=lib,.cu=cu,.ctx=ctx,.ordinal=ordinal,.major=major,.minor=minor,.warp=info.warp_size};
    return d;
}
fn deviceRelease(p: H) void { release(as(Device,p)); }

const Stream = struct {
    refs: Ref = .init(1),
    d: *Device,
    raw: H,
    fn sync(s: *Stream) Error!void {
        try check(s.d.cu.cuStreamSynchronize(s.raw),"cuStreamSynchronize",error.CommandBufferExecutionFailed);
    }
    fn destroy(s: *Stream) void {
        defer release(s.d);
        s.d.push() catch return;
        defer s.d.pop();
        _ = s.d.cu.cuStreamDestroy_v2(s.raw);
    }
};
fn streamCreate(p: H) Error!H {
    const d = as(Device,p);
    try d.push();
    defer d.pop();
    const s = try alloc.create(Stream);
    errdefer alloc.destroy(s);
    var raw: H = undefined;
    try check(d.cu.cuStreamCreate(&raw,1),"cuStreamCreate",error.QueueCreateFailed);
    retain(d);
    s.* = .{.d=d,.raw=raw};
    return s;
}
fn streamRelease(p: H) void { release(as(Stream,p)); }

const Buffer = struct {
    refs: Ref = .init(1),
    d: *Device,
    addr: u64,
    len: usize,
    fn destroy(b: *Buffer) void {
        defer release(b.d);
        b.d.push() catch return;
        defer b.d.pop();
        _ = b.d.cu.cuMemFree_v2(b.addr);
    }
    fn range(b: *Buffer,s: *Stream,off: usize,len: usize) Error!u64 {
        if (s.d != b.d or off > b.len or len > b.len-off) return error.InvalidShape;
        return b.addr+off;
    }
};
fn bufferAlloc(p: H,len: usize,domain: hal.MemoryDomain) Error!hal.RawBuffer {
    if (len == 0) return error.InvalidShape;
    const d = as(Device,p);
    try d.push();
    defer d.pop();
    const b = try alloc.create(Buffer);
    errdefer alloc.destroy(b);
    var addr: u64 = 0;
    switch (domain) {
        .device_local => try check(d.cu.cuMemAlloc_v2(&addr,len),"cuMemAlloc",error.BufferAllocFailed),
        .unified_shared => try check(d.cu.cuMemAllocManaged(&addr,len,1),"cuMemAllocManaged",error.BufferAllocFailed),
        .host_pinned => return error.UnsupportedOperation,
    }
    retain(d);
    b.* = .{.d=d,.addr=addr,.len=len};
    return .{.raw=b,.len=len,.domain=domain,.host_ptr=if (domain == .unified_shared) @ptrFromInt(addr) else null};
}
fn bufferRetain(p: H) ?H { retain(as(Buffer,p)); return p; }
fn bufferRelease(p: H) void { release(as(Buffer,p)); }
fn copyH2D(p: H, dst: H, off: usize, src: []const u8) Error!void {
    const s = as(Stream,p);
    const addr = try as(Buffer,dst).range(s,off,src.len);
    if (src.len == 0) return;
    try s.d.push();
    defer s.d.pop();
    try check(s.d.cu.cuMemcpyHtoDAsync_v2(addr,src.ptr,src.len,s.raw),"cuMemcpyHtoDAsync",error.CommandBufferExecutionFailed);
    try s.sync();
}
fn copyD2H(p: H, dst: []u8, src: H, off: usize) Error!void {
    const s = as(Stream,p);
    const addr = try as(Buffer,src).range(s,off,dst.len);
    if (dst.len == 0) return;
    try s.d.push();
    defer s.d.pop();
    try check(s.d.cu.cuMemcpyDtoHAsync_v2(dst.ptr,addr,dst.len,s.raw),"cuMemcpyDtoHAsync",error.CommandBufferExecutionFailed);
    try s.sync();
}

const Kernel = struct {
    refs: Ref = .init(1),
    d: *Device,
    module: H,
    function: H,
    argc: usize = 0,
    sizes: [slots]usize = @splat(0),
    fn destroy(k: *Kernel) void {
        defer release(k.d);
        k.d.push() catch return;
        defer k.d.pop();
        _ = k.d.cu.cuModuleUnload(k.module);
    }
};
fn kernelRelease(p: H) void { release(as(Kernel,p)); }
fn compile(p: H, lang: hal.KernelLanguage, source: []const u8, name: [:0]const u8, mode: types.MathMode) Error!hal.CompiledKernel {
    if (lang != .cuda_c) return error.UnsupportedOperation;
    if (std.mem.indexOfScalar(u8,source,0) != null) return error.PipelineCompileFailed;
    const d = as(Device,p);
    const lib = try api.open(&.{"libnvrtc.so.12","libnvrtc.so.13","libnvrtc.so"});
    defer api.close(lib);
    const rtc = try api.bind(api.Compiler,lib);
    const src = try alloc.dupeSentinel(u8,source,0);
    defer alloc.free(src);
    const failed = error.PipelineCompileFailed;
    var prog: H = undefined;
    try check(rtc.nvrtcCreateProgram(&prog,src.ptr,"quickcuda.cu",0,null,null),"nvrtcCreateProgram",failed);
    defer _ = rtc.nvrtcDestroyProgram(&prog);
    var buf: [64]u8 = undefined;
    const arch = std.fmt.bufPrintSentinel(&buf,"--gpu-architecture=compute_{d}{d}",.{d.major,d.minor},0) catch return failed;
    const opts = [_][*:0]const u8{arch.ptr,if (mode == .precise) "--fmad=false" else "--use_fast_math"};
    var size: usize = 0;
    if (rtc.nvrtcCompileProgram(prog,opts.len,&opts) != 0) {
        try check(rtc.nvrtcGetProgramLogSize(prog,&size),"nvrtcGetProgramLogSize",failed);
        const log = try alloc.alloc(u8,size);
        defer alloc.free(log);
        try check(rtc.nvrtcGetProgramLog(prog,log.ptr),"nvrtcGetProgramLog",failed);
        return api.fail(failed,"NVRTC: {s}",.{std.mem.sliceTo(log,0)});
    }
    try check(rtc.nvrtcGetPTXSize(prog,&size),"nvrtcGetPTXSize",failed);
    const ptx = try alloc.alloc(u8,size);
    defer alloc.free(ptx);
    try check(rtc.nvrtcGetPTX(prog,ptx.ptr),"nvrtcGetPTX",failed);
    try d.push();
    defer d.pop();
    var module: H = undefined;
    try check(d.cu.cuModuleLoadData(&module,ptx.ptr),"cuModuleLoadData",failed);
    errdefer _ = d.cu.cuModuleUnload(module);
    var function: H = undefined;
    try check(d.cu.cuModuleGetFunction(&function,module,name.ptr),"cuModuleGetFunction",error.FunctionNotFound);
    var max_threads: c_int = 0;
    try check(d.cu.cuFuncGetAttribute(&max_threads,0,function),"cuFuncGetAttribute",failed);
    const k = try alloc.create(Kernel);
    errdefer alloc.destroy(k);
    k.* = .{.d=d,.module=module,.function=function};
    // The driver reads exactly the declared argument sizes from kernelParams.
    // Reject missing or undersized bindings before handing it host pointers.
    while (true) {
        var offset: usize = 0;
        const status = d.cu.cuFuncGetParamInfo(function,k.argc,&offset,&size);
        if (status == 1) break; // CUDA_ERROR_INVALID_VALUE at end of parameter list
        try check(status,"cuFuncGetParamInfo",failed);
        if (k.argc == slots) return error.BufferSlotOverflow;
        k.sizes[k.argc] = size;
        k.argc += 1;
    }
    retain(d);
    return .{.raw=k,.max_threads_per_block=@intCast(max_threads),.warp_size=d.warp};
}

// CPU-observable timeline for SlabPool. A single producer stream owns each
// timeline; completing a later value must never retire another stream's work.
const Timeline = struct {
    refs: Ref = .init(1),
    d: *Device,
    producer: std.atomic.Value(?*Stream) = .init(null),
    value: std.atomic.Value(u64) = .init(0),
    fn destroy(ev: *Timeline) void {
        if (ev.producer.load(.acquire)) |s| release(s);
        release(ev.d);
    }
};
const Signal = struct { event: *Timeline, value: u64 };

fn eventCreate(p: H) Error!H {
    const ev = try alloc.create(Timeline);
    const d = as(Device,p);
    retain(d);
    ev.* = .{.d=d};
    return ev;
}
fn eventRelease(p: H) void { release(as(Timeline,p)); }
fn eventValue(p: H) u64 { return as(Timeline,p).value.load(.acquire); }
fn signalCpu(p: H,value: u64) void {
    _ = as(Timeline,p).value.fetchMax(value,.release);
}
fn signalEvent(p: H,raw: H,value: u64) Error!void {
    const c = as(Command,p);
    const ev = as(Timeline,raw);
    if (c.submitted or c.encoding) return error.SharedEventOpFailed;
    if (ev.d != c.stream.d) return error.UnsupportedOperation;
    try c.signals.ensureUnusedCapacity(c.arena.allocator(),1);
    if (ev.producer.cmpxchgStrong(null,c.stream,.acq_rel,.acquire)) |owner| {
        if (owner != c.stream) return error.UnsupportedOperation;
    } else retain(c.stream);
    retain(ev);
    c.signals.appendAssumeCapacity(.{.event=ev,.value=value});
}
fn waitEvent(p: H,raw: H,value: u64) Error!void {
    const c = as(Command,p);
    const ev = as(Timeline,raw);
    if (c.submitted or c.encoding) return error.SharedEventOpFailed;
    if (ev.d != c.stream.d) return error.UnsupportedOperation;
    if (ev.producer.load(.acquire)) |owner| {
        if (owner != c.stream) return error.UnsupportedOperation;
    }
    if (eventValue(raw) < value) return error.UnsupportedOperation;
}

// All captured pointers live in the command arena or retained CUDA resources.
// Even unretained callers get safe lifetimes through completion.
const Launch = struct {
    function: H,
    grid: [3]u32,
    block: [3]u32,
    shared: u32,
    params: [slots]*const anyopaque,
};
const Bindings = struct {
    kernel: ?*Kernel = null,
    args: [slots][]const u8 = @splat(&.{}),
    shared: u32 = 0,
};
const Command = struct {
    stream: *Stream,
    arena: std.heap.ArenaAllocator = .init(alloc),
    kernels: std.ArrayList(*Kernel) = .empty,
    buffers: std.ArrayList(*Buffer) = .empty,
    signals: std.ArrayList(Signal) = .empty,
    completed: bool = false,
    launches: std.ArrayList(Launch) = .empty,
    bindings: Bindings = .{},
    encoding: bool = false,
    submitted: bool = false,
    failure: ?Error = null,

    fn bind(c: *Command, slot: u32, bytes: []const u8) void {
        if (slot >= slots) { c.failure = error.BufferSlotOverflow; return; }
        c.bindings.args[slot] = c.arena.allocator().dupe(u8,bytes) catch {
            c.failure = error.OutOfMemory;
            return;
        };
    }
    fn dispose(c: *Command) void {
        for (c.kernels.items) |k| release(k);
        for (c.buffers.items) |b| release(b);
        for (c.signals.items) |signal| release(signal.event);
        c.arena.deinit();
        release(c.stream);
        alloc.destroy(c);
    }
    fn drain(c: *Command) Error!void {
        if (c.completed) return;
        if (!c.submitted) return error.CommandBufferExecutionFailed;
        const s = c.stream;
        try s.d.push();
        defer s.d.pop();
        try s.sync();
        if (c.failure) |err| return err;
    }
};
fn cmdBegin(p: H, _: bool) Error!H {
    const s = as(Stream,p);
    const c = try alloc.create(Command);
    retain(s);
    c.* = .{.stream=s};
    return c;
}
fn beginCompute(p: H) Error!H {
    const c = as(Command,p);
    if (c.submitted or c.encoding) return error.EncoderBeginFailed;
    c.bindings = .{};
    c.encoding = true;
    return p;
}
fn end(p: H) void { as(Command,p).encoding = false; }
fn setKernel(p: H, raw: H) void {
    const c = as(Command,p);
    const k = as(Kernel,raw);
    if (k.d != c.stream.d) { c.failure = error.UnsupportedOperation; return; }
    c.kernels.append(c.arena.allocator(),k) catch { c.failure = error.OutOfMemory; return; };
    retain(k);
    c.bindings.kernel = k;
}
fn setBuffer(p: H,raw: H,off: usize,slot: u32) void {
    const c = as(Command,p);
    const b = as(Buffer,raw);
    const addr = b.range(c.stream,off,1) catch |err| { c.failure = err; return; };
    c.buffers.append(c.arena.allocator(),b) catch { c.failure = error.OutOfMemory; return; };
    retain(b);
    c.bind(slot,std.mem.asBytes(&addr));
}
fn setBytes(p: H,ptr: *const anyopaque,len: usize,slot: u32) void {
    const bytes: [*]const u8 = @ptrCast(ptr);
    as(Command,p).bind(slot,bytes[0..len]);
}
fn setShared(p: H,len: usize,slot: u32) void {
    const c = as(Command,p);
    if (slot != 0 or len > 0xffffffff) { c.failure = error.UnsupportedOperation; return; }
    c.bindings.shared = @intCast(len);
}
fn launch(p: H,grid: [3]u32,block: [3]u32) void {
    const c = as(Command,p);
    if (c.failure != null) return;
    if (!c.encoding or c.submitted) { c.failure = error.EncoderBeginFailed; return; }
    const k = c.bindings.kernel orelse { c.failure = error.FunctionNotFound; return; };
    for (grid,block) |g,b| {
        if (g == 0 or b == 0) { c.failure = error.InvalidShape; return; }
    }
    var item: Launch = .{.function=k.function,.grid=grid,.block=block,.shared=c.bindings.shared,.params=undefined};
    for (0..k.argc) |i| {
        const arg = c.bindings.args[i];
        if (arg.len != k.sizes[i]) { c.failure = error.InvalidShape; return; }
        item.params[i] = arg.ptr;
    }
    c.launches.append(c.arena.allocator(),item) catch { c.failure = error.OutOfMemory; };
}
fn launchThreads(p: H,threads: [3]u32,block: [3]u32) void {
    var grid: [3]u32 = undefined;
    for (&grid,threads,block) |*g,t,b| {
        if (b == 0 or t == 0) { as(Command,p).failure = error.InvalidShape; return; }
        g.* = 1 + (t-1)/b;
    }
    launch(p,grid,block);
}
fn commit(p: H) Error!void {
    const c = as(Command,p);
    if (c.failure) |err| return err;
    if (c.submitted or c.encoding) return error.CommandBufferCommitFailed;
    const s = c.stream;
    try s.d.push();
    defer s.d.pop();
    c.submitted = true;
    for (c.launches.items) |*item| {
        const g = item.grid;
        const b = item.block;
        check(s.d.cu.cuLaunchKernel(item.function,g[0],g[1],g[2],b[0],b[1],b[2],item.shared,s.raw,&item.params,null),"cuLaunchKernel",error.CommandBufferCommitFailed) catch |err| {
            c.failure = err;
            return err;
        };
    }
    if (c.signals.items.len != 0) {
        s.sync() catch |err| {
            c.failure = err;
            return err;
        };
        c.completed = true;
        for (c.signals.items) |signal| signalCpu(signal.event,signal.value);
    }
}
fn wait(p: H) Error!hal.Timing {
    const c = as(Command,p);
    defer c.dispose();
    try c.drain();
    return .{};
}
fn cmdRelease(p: H) void {
    const c = as(Command,p);
    if (c.submitted) c.drain() catch {};
    c.dispose();
}
fn commitWait(p: H) Error!hal.Timing {
    commit(p) catch |err| { cmdRelease(p); return err; };
    return wait(p);
}
fn unsupportedWrap(_: H,_: H,_: usize) Error!H { return error.UnsupportedOperation; }
fn noop(_: H) void {}

pub const vtable: hal.VTable = .{
    .kind=.cuda,
    .deviceInitDefault=init,.deviceRelease=deviceRelease,
    .streamCreate=streamCreate,.streamRelease=streamRelease,
    .bufferAlloc=bufferAlloc,.bufferWrapHostNoCopy=unsupportedWrap,
    .bufferRetain=bufferRetain,.bufferRelease=bufferRelease,
    .copyH2D=copyH2D,.copyD2H=copyD2H,
    .kernelCompile=compile,.kernelRelease=kernelRelease,
    .eventCreate=eventCreate,.eventRelease=eventRelease,.eventValue=eventValue,.eventSignalCpu=signalCpu,
    .cmdBegin=cmdBegin,.cmdWaitEvent=waitEvent,.cmdSignalEvent=signalEvent,.cmdBeginCompute=beginCompute,
    .encSetKernel=setKernel,.encSetBuffer=setBuffer,.encSetBytes=setBytes,.encSetSharedMem=setShared,
    .encBarrier=noop, // CUDA stream order serializes these launches.
    .encLaunchBlocks=launch,.encLaunchThreads=launchThreads,.encEnd=end,
    .cmdCommitAsync=commit,.cmdWait=wait,.cmdCommitAndWait=commitWait,.cmdRelease=cmdRelease,
    .lastError=api.lastError,
};
