//! Runtime-only Linux CUDA bindings. No CUDA headers, SDK or link-time dependencies.
const std = @import("std");
const Error = @import("../types.zig").Error;
const H = *anyopaque;
const Z = [*:0]const u8;
pub const Driver = struct {
    cuInit: *const fn (u32) callconv(.c) c_int,
    cuDeviceGet: *const fn (*c_int, c_int) callconv(.c) c_int,
    cuDriverGetVersion: *const fn (*c_int) callconv(.c) c_int,
    cuDeviceGetName: *const fn ([*]u8, c_int, c_int) callconv(.c) c_int,
    cuDeviceGetAttribute: *const fn (*c_int, c_int, c_int) callconv(.c) c_int,
    cuDeviceTotalMem_v2: *const fn (*usize, c_int) callconv(.c) c_int,
    cuDevicePrimaryCtxRetain: *const fn (*H, c_int) callconv(.c) c_int,
    cuDevicePrimaryCtxRelease_v2: *const fn (c_int) callconv(.c) c_int,
    cuCtxPushCurrent_v2: *const fn (H) callconv(.c) c_int,
    cuCtxPopCurrent_v2: *const fn (*H) callconv(.c) c_int,
    cuStreamCreate: *const fn (*H, u32) callconv(.c) c_int,
    cuStreamDestroy_v2: *const fn (H) callconv(.c) c_int,
    cuStreamSynchronize: *const fn (H) callconv(.c) c_int,
    cuMemAlloc_v2: *const fn (*u64, usize) callconv(.c) c_int,
    cuMemAllocManaged: *const fn (*u64, usize, u32) callconv(.c) c_int,
    cuMemFree_v2: *const fn (u64) callconv(.c) c_int,
    cuMemcpyHtoDAsync_v2: *const fn (u64, [*]const u8, usize, H) callconv(.c) c_int,
    cuMemcpyDtoHAsync_v2: *const fn ([*]u8, u64, usize, H) callconv(.c) c_int,
    cuModuleLoadData: *const fn (*H, [*]const u8) callconv(.c) c_int,
    cuModuleUnload: *const fn (H) callconv(.c) c_int,
    cuModuleGetFunction: *const fn (*H, H, Z) callconv(.c) c_int,
    cuFuncGetAttribute: *const fn (*c_int, c_int, H) callconv(.c) c_int,
    cuFuncGetParamInfo: *const fn (H, usize, *usize, *usize) callconv(.c) c_int,
    cuLaunchKernel: *const fn (H, u32, u32, u32, u32, u32, u32, u32, H, [*]const *const anyopaque, ?H) callconv(.c) c_int,
};

pub const Compiler = struct {
    nvrtcCreateProgram: *const fn (*H, Z, Z, c_int, ?H, ?H) callconv(.c) c_int,
    nvrtcDestroyProgram: *const fn (*H) callconv(.c) c_int,
    nvrtcCompileProgram: *const fn (H, c_int, [*]const Z) callconv(.c) c_int,
    nvrtcGetProgramLogSize: *const fn (H, *usize) callconv(.c) c_int,
    nvrtcGetProgramLog: *const fn (H, [*]u8) callconv(.c) c_int,
    nvrtcGetPTXSize: *const fn (H, *usize) callconv(.c) c_int,
    nvrtcGetPTX: *const fn (H, [*]u8) callconv(.c) c_int,
};

threadlocal var message: [2048]u8 = @splat(0);
pub fn lastError() []const u8 {
    return std.mem.sliceTo(&message, 0);
}
pub fn fail(err: Error, comptime fmt: []const u8, args: anytype) Error {
    _ = std.fmt.bufPrintSentinel(&message, fmt, args, 0) catch {
        message[message.len - 1] = 0;
    };
    return err;
}
pub fn check(status: c_int, comptime name: []const u8, err: Error) Error!void {
    if (status != 0) return fail(err, "{s} failed ({d})", .{name,status});
}

pub fn open(names: []const Z) Error!H {
    if (comptime @import("builtin").os.tag == .linux and @sizeOf(usize) == 8) {
        for (names) |name| {
            if (std.c.dlopen(name, .{ .LAZY = true })) |lib| return lib;
        }
    }
    return fail(error.UnsupportedOperation, "CUDA library unavailable: {s}", .{names[0]});
}
pub fn close(lib: H) void {
    if (comptime @import("builtin").os.tag == .linux) _ = std.c.dlclose(lib);
}
pub fn bind(comptime T: type, lib: H) Error!T {
    if (comptime @import("builtin").os.tag != .linux) return error.UnsupportedOperation;
    var result: T = undefined;
    inline for (comptime std.meta.fieldNames(T)) |name| {
        const symbol = std.c.dlsym(lib, name) orelse return fail(error.UnsupportedOperation, "Missing CUDA symbol {s}", .{name});
        @field(result, name) = @ptrCast(@alignCast(symbol));
    }
    return result;
}
