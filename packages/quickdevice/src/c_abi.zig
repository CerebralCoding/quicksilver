//! Pinned C11 ABI implementation matching `include/quickdevice.h` bit-for-bit.
//!
//! Uses `std.heap.c_allocator` for opaque `QsDeviceHandle` objects and `std.c.malloc`/`std.c.free`
//! for returned NUL-terminated YAML/JSON strings so FFI callers in C, Swift, Rust, Python, and Go
//! can consume `libquickdevice` safely with zero allocator coupling.

const std = @import("std");
const prof = @import("profile.zig");
const yaml = @import("yaml.zig");
const probe = @import("probe.zig");
const matcher = @import("matcher.zig");

pub const ABI_VERSION: u32 = 1;

pub const PROBE_DEFAULT: u32 = 0;
pub const PROBE_NO_METAL: u32 = 1 << 0;
pub const PROBE_NO_OVERLAY: u32 = 1 << 1;

pub const Status = enum(c_int) {
    ok = 0,
    invalid_arg = -1,
    parse_err = -2,
    io_err = -3,
    nomem = -4,
    probe_err = -5,
};

pub const QsDeviceSummary = extern struct {
    size: u32 = @sizeOf(QsDeviceSummary),
    schema_version: u32 = prof.CURRENT_SCHEMA_VERSION,
    vendor: u8 = 0,
    arch: u8 = 0,
    os: u8 = 0,
    unified_memory: u8 = 0,
    gpu_cores: u32 = 0,
    cpu_cores: u32 = 0,
    vram_gb: u32 = 0,
    memory_bandwidth_gbs: u32 = 0,
    shared_mem_kb: u32 = 0,
    max_threads_per_group: u32 = 0,
    reserved: u32 = 0,
};

pub const QsDeviceMatchResult = extern struct {
    size: u32 = @sizeOf(QsDeviceMatchResult),
    specificity_score: u32 = 0,
    matched: u8 = 0,
    reserved: [7]u8 = @splat(0),
    mismatch_reason: ?[*:0]const u8 = null,
    mismatch_reason_len: usize = 0,
};

/// Opaque handle backing `QsDeviceHandle*` in C.
pub const QsDeviceHandle = struct {
    profile: prof.DeviceProfile,
};

// Compile-time layout assertions mirroring `_Static_assert` guards in `include/quickdevice.h`.
comptime {
    if (@sizeOf(usize) == 8) {
        std.debug.assert(@sizeOf(QsDeviceSummary) == 40);
        std.debug.assert(@offsetOf(QsDeviceSummary, "schema_version") == 4);
        std.debug.assert(@offsetOf(QsDeviceSummary, "vendor") == 8);
        std.debug.assert(@offsetOf(QsDeviceSummary, "gpu_cores") == 12);
        std.debug.assert(@offsetOf(QsDeviceSummary, "vram_gb") == 20);
        std.debug.assert(@offsetOf(QsDeviceSummary, "max_threads_per_group") == 32);

        std.debug.assert(@sizeOf(QsDeviceMatchResult) == 32);
        std.debug.assert(@offsetOf(QsDeviceMatchResult, "specificity_score") == 4);
        std.debug.assert(@offsetOf(QsDeviceMatchResult, "matched") == 8);
        std.debug.assert(@offsetOf(QsDeviceMatchResult, "mismatch_reason") == 16);
        std.debug.assert(@offsetOf(QsDeviceMatchResult, "mismatch_reason_len") == 24);
    }
}

fn allocCStringCopy(bytes: []const u8) ?[*:0]u8 {
    const raw = std.c.malloc(bytes.len + 1) orelse return null;
    const dst: [*]u8 = @ptrCast(raw);
    if (bytes.len > 0) {
        @memcpy(dst[0..bytes.len], bytes);
    }
    dst[bytes.len] = 0;
    const zslice: [:0]u8 = dst[0..bytes.len :0];
    return zslice.ptr;
}

fn wrapProfile(profile_val: prof.DeviceProfile) ?*QsDeviceHandle {
    const alloc = std.heap.c_allocator;
    const h = alloc.create(QsDeviceHandle) catch {
        var mutable = profile_val;
        mutable.deinit(alloc);
        return null;
    };
    h.* = .{ .profile = profile_val };
    return h;
}

pub export fn qs_device_abi_version() callconv(.c) u32 {
    return ABI_VERSION;
}

pub export fn qs_device_probe(flags: u32) callconv(.c) ?*QsDeviceHandle {
    const alloc = std.heap.c_allocator;
    const opts: probe.ProbeOptions = .{
        .query_metal = (flags & PROBE_NO_METAL) == 0,
        .load_overlays = (flags & PROBE_NO_OVERLAY) == 0,
    };
    const p = probe.probeHost(alloc, opts) catch return null;
    return wrapProfile(p);
}

pub export fn qs_device_load_yaml(yaml_ptr: ?[*]const u8, yaml_len: usize) callconv(.c) ?*QsDeviceHandle {
    const ptr = yaml_ptr orelse return null;
    if (yaml_len == 0) return null;
    const alloc = std.heap.c_allocator;
    const p = yaml.parseProfileYaml(alloc, ptr[0..yaml_len]) catch return null;
    return wrapProfile(p);
}

pub export fn qs_device_load_file(path_z: ?[*:0]const u8) callconv(.c) ?*QsDeviceHandle {
    const pz = path_z orelse return null;
    const path = std.mem.span(pz);
    if (path.len == 0) return null;
    const alloc = std.heap.c_allocator;
    const bytes = probe.readFileAllocPosix(alloc, path, 2 * 1024 * 1024) catch return null;
    defer alloc.free(bytes);
    const p = yaml.parseProfileYaml(alloc, bytes) catch return null;
    return wrapProfile(p);
}

pub export fn qs_device_free(handle: ?*QsDeviceHandle) callconv(.c) void {
    const h = handle orelse return;
    const alloc = std.heap.c_allocator;
    h.profile.deinit(alloc);
    alloc.destroy(h);
}

pub export fn qs_device_to_yaml(handle: ?*const QsDeviceHandle, out_len: ?*usize) callconv(.c) ?[*:0]u8 {
    if (out_len) |ol| ol.* = 0;
    const h = handle orelse return null;
    const alloc = std.heap.c_allocator;
    const text = yaml.serializeYaml(alloc, &h.profile) catch return null;
    defer alloc.free(text);
    const cstr = allocCStringCopy(text) orelse return null;
    if (out_len) |ol| ol.* = text.len;
    return cstr;
}

pub export fn qs_device_to_json(handle: ?*const QsDeviceHandle, out_len: ?*usize) callconv(.c) ?[*:0]u8 {
    if (out_len) |ol| ol.* = 0;
    const h = handle orelse return null;
    const alloc = std.heap.c_allocator;
    const text = yaml.toJson(alloc, &h.profile) catch return null;
    defer alloc.free(text);
    const cstr = allocCStringCopy(text) orelse return null;
    if (out_len) |ol| ol.* = text.len;
    return cstr;
}

pub export fn qs_device_free_string(str: ?[*:0]u8) callconv(.c) void {
    const p = str orelse return;
    std.c.free(@ptrCast(p));
}

pub export fn qs_device_has_feature(
    handle: ?*const QsDeviceHandle,
    feature_ptr: ?[*]const u8,
    feature_len: usize,
) callconv(.c) c_int {
    const h = handle orelse return @intFromEnum(Status.invalid_arg);
    const fp = feature_ptr orelse return @intFromEnum(Status.invalid_arg);
    if (feature_len == 0) return @intFromEnum(Status.invalid_arg);
    return if (h.profile.hasFeature(fp[0..feature_len])) 1 else 0;
}

pub export fn qs_device_has_endpoint(
    handle: ?*const QsDeviceHandle,
    endpoint_ptr: ?[*]const u8,
    endpoint_len: usize,
) callconv(.c) c_int {
    const h = handle orelse return @intFromEnum(Status.invalid_arg);
    const ep = endpoint_ptr orelse return @intFromEnum(Status.invalid_arg);
    if (endpoint_len == 0) return @intFromEnum(Status.invalid_arg);
    return if (h.profile.hasEndpoint(ep[0..endpoint_len])) 1 else 0;
}

pub export fn qs_device_has_tag(
    handle: ?*const QsDeviceHandle,
    tag_ptr: ?[*]const u8,
    tag_len: usize,
) callconv(.c) c_int {
    const h = handle orelse return @intFromEnum(Status.invalid_arg);
    const tp = tag_ptr orelse return @intFromEnum(Status.invalid_arg);
    if (tag_len == 0) return @intFromEnum(Status.invalid_arg);
    return if (h.profile.hasTag(tp[0..tag_len])) 1 else 0;
}

pub export fn qs_device_get_summary(
    handle: ?*const QsDeviceHandle,
    out_summary: ?*QsDeviceSummary,
) callconv(.c) c_int {
    const h = handle orelse return @intFromEnum(Status.invalid_arg);
    const out = out_summary orelse return @intFromEnum(Status.invalid_arg);
    out.* = .{
        .size = @sizeOf(QsDeviceSummary),
        .schema_version = h.profile.schema_version,
        .vendor = @intFromEnum(h.profile.vendor),
        .arch = @intFromEnum(h.profile.arch),
        .os = @intFromEnum(h.profile.os),
        .unified_memory = if (h.profile.unified_memory) 1 else 0,
        .gpu_cores = h.profile.gpu_cores,
        .cpu_cores = h.profile.cpu_cores,
        .vram_gb = h.profile.vram_gb,
        .memory_bandwidth_gbs = h.profile.memory_bandwidth_gbs,
        .shared_mem_kb = h.profile.shared_mem_kb,
        .max_threads_per_group = h.profile.max_threads_per_group,
        .reserved = 0,
    };
    return @intFromEnum(Status.ok);
}

pub export fn qs_device_match_yaml(
    handle: ?*const QsDeviceHandle,
    recipe_yaml_ptr: ?[*]const u8,
    recipe_yaml_len: usize,
    out_result: ?*QsDeviceMatchResult,
) callconv(.c) c_int {
    const h = handle orelse return @intFromEnum(Status.invalid_arg);
    const rp = recipe_yaml_ptr orelse return @intFromEnum(Status.invalid_arg);
    const out = out_result orelse return @intFromEnum(Status.invalid_arg);
    if (recipe_yaml_len == 0) return @intFromEnum(Status.invalid_arg);

    const alloc = std.heap.c_allocator;
    var spec = matcher.parseTargetSpecFromYaml(alloc, rp[0..recipe_yaml_len]) catch |err| {
        return switch (err) {
            error.OutOfMemory => @intFromEnum(Status.nomem),
            else => @intFromEnum(Status.parse_err),
        };
    };
    defer spec.deinit(alloc);

    const res = matcher.match(&h.profile, &spec);
    out.* = .{
        .size = @sizeOf(QsDeviceMatchResult),
        .specificity_score = res.specificity_score,
        .matched = if (res.matched) 1 else 0,
        .reserved = @splat(0),
        .mismatch_reason = if (res.mismatch_reason) |r| r.ptr else null,
        .mismatch_reason_len = if (res.mismatch_reason) |r| r.len else 0,
    };
    return @intFromEnum(Status.ok);
}

/// Ensures every `export fn` symbol is referenced and emitted into `libquickdevice`.
pub fn forceExports() void {
    _ = &qs_device_abi_version;
    _ = &qs_device_probe;
    _ = &qs_device_load_yaml;
    _ = &qs_device_load_file;
    _ = &qs_device_free;
    _ = &qs_device_to_yaml;
    _ = &qs_device_to_json;
    _ = &qs_device_free_string;
    _ = &qs_device_has_feature;
    _ = &qs_device_has_endpoint;
    _ = &qs_device_has_tag;
    _ = &qs_device_get_summary;
    _ = &qs_device_match_yaml;
}
