//! External Device Recipe System for `quickpack` (`qpk`).
//!
//! Allows device-specific tuning, dependency overrides (`source`, `version`, `rev`, `subdir`,
//! `adapter`, `patches`), environment variables (`env:`), and engine settings (`settings:`)
//! to live OUTSIDE a repo's `quickpack.yaml` (e.g. `recipes/m5-ultra-512gb.recipe.yaml`,
//! passed via `--recipe <path>` or `QPK_RECIPES=<paths>`).
//!
//! Ordered recipes merge deterministically on top of the in-memory `Manifest` (later recipe wins)
//! WITHOUT modifying `quickpack.yaml` on disk.

const std = @import("std");
const builtin = @import("builtin");
const yaml = @import("yaml.zig");
const manifest = @import("manifest.zig");
const adapter = @import("adapter.zig");
const semver = @import("semver.zig");

const Allocator = std.mem.Allocator;

fn normalizeArch(a: []const u8) []const u8 {
    if (std.ascii.eqlIgnoreCase(a, "aarch64") or std.ascii.eqlIgnoreCase(a, "arm64")) return "arm64";
    if (std.ascii.eqlIgnoreCase(a, "amd64") or std.ascii.eqlIgnoreCase(a, "x86_64") or std.ascii.eqlIgnoreCase(a, "x64")) return "x86_64";
    return a;
}

fn normalizeOs(o: []const u8) []const u8 {
    if (std.ascii.eqlIgnoreCase(o, "darwin") or std.ascii.eqlIgnoreCase(o, "macos") or std.ascii.eqlIgnoreCase(o, "osx")) return "macos";
    if (std.ascii.eqlIgnoreCase(o, "linux")) return "linux";
    if (std.ascii.eqlIgnoreCase(o, "windows") or std.ascii.eqlIgnoreCase(o, "win32")) return "windows";
    return o;
}

fn hostDefaultArch() ?[]const u8 {
    return switch (builtin.cpu.arch) {
        .aarch64 => "arm64",
        .x86_64 => "x86_64",
        else => null,
    };
}

fn hostDefaultOs() ?[]const u8 {
    return switch (builtin.os.tag) {
        .macos => "macos",
        .linux => "linux",
        .windows => "windows",
        else => null,
    };
}

pub const HostProbe = struct {
    endpoint: []const u8,
    endpoints: []const []const u8 = &.{},
    device: ?[]const u8 = null,
    device_id: ?[]const u8 = null,
    chip: ?[]const u8 = null,
    vendor: ?[]const u8 = null,
    arch: ?[]const u8 = null,
    os: ?[]const u8 = null,
    gpu_family: ?[]const u8 = null,
    memory_gib: ?u64 = null,
    gpu_cores: ?u64 = null,
    unified_memory: ?bool = null,
    features: []const []const u8 = &.{},
    tags: []const []const u8 = &.{},
};

pub const OwnedHostProbe = struct {
    endpoint: []u8,
    endpoints: std.ArrayListUnmanaged([]const u8) = .empty,
    device: ?[]u8 = null,
    device_id: ?[]u8 = null,
    chip: ?[]u8 = null,
    vendor: ?[]u8 = null,
    arch: ?[]u8 = null,
    os: ?[]u8 = null,
    gpu_family: ?[]u8 = null,
    memory_gib: ?u64 = null,
    gpu_cores: ?u64 = null,
    unified_memory: ?bool = null,
    features: std.ArrayListUnmanaged([]const u8) = .empty,
    tags: std.ArrayListUnmanaged([]const u8) = .empty,
    profile_path: ?[]u8 = null,

    pub fn deinit(self: *OwnedHostProbe, a: Allocator) void {
        a.free(self.endpoint);
        for (self.endpoints.items) |s| a.free(s);
        self.endpoints.deinit(a);
        if (self.device) |d| a.free(d);
        if (self.device_id) |d| a.free(d);
        if (self.chip) |c| a.free(c);
        if (self.vendor) |v| a.free(v);
        if (self.arch) |ar| a.free(ar);
        if (self.os) |o| a.free(o);
        if (self.gpu_family) |gf| a.free(gf);
        for (self.features.items) |f| a.free(f);
        self.features.deinit(a);
        for (self.tags.items) |t| a.free(t);
        self.tags.deinit(a);
        if (self.profile_path) |pp| a.free(pp);
    }

    pub fn asProbe(self: *const OwnedHostProbe) HostProbe {
        return .{
            .endpoint = self.endpoint,
            .endpoints = self.endpoints.items,
            .device = self.device,
            .device_id = self.device_id,
            .chip = self.chip,
            .vendor = self.vendor,
            .arch = self.arch,
            .os = self.os,
            .gpu_family = self.gpu_family,
            .memory_gib = self.memory_gib,
            .gpu_cores = self.gpu_cores,
            .unified_memory = self.unified_memory,
            .features = self.features.items,
            .tags = self.tags.items,
        };
    }
};

fn getEnvOpt(env_map: ?*const std.process.Environ.Map, key: [:0]const u8) ?[]const u8 {
    if (env_map) |em| {
        if (em.get(key)) |v| {
            if (v.len > 0) return v;
        }
        return null;
    }
    if (std.c.getenv(key.ptr)) |cv| {
        const s = std.mem.span(cv);
        if (s.len > 0) return s;
    }
    return null;
}

fn looksLikeYamlPath(s: []const u8) bool {
    return std.mem.endsWith(u8, s, ".yaml") or std.mem.endsWith(u8, s, ".yml");
}

fn appendConstUnique(a: Allocator, list: *std.ArrayListUnmanaged([]const u8), item: []const u8) Allocator.Error!void {
    const trimmed = std.mem.trim(u8, item, " \t\r\n");
    if (trimmed.len == 0) return;
    for (list.items) |existing| {
        if (std.ascii.eqlIgnoreCase(existing, trimmed)) return;
    }
    const d = try a.dupe(u8, trimmed);
    errdefer a.free(d);
    try list.append(a, d);
}

fn parseStringListOrMapInto(
    a: Allocator,
    v: *const yaml.Value,
    out: *std.ArrayListUnmanaged([]const u8),
) !void {
    switch (v.*) {
        .null_ => {},
        .string => |s| try appendConstUnique(a, out, s),
        .list => |arr| {
            for (arr.items) |item| {
                const s = item.asString() orelse return error.InvalidDeviceProfile;
                try appendConstUnique(a, out, s);
            }
        },
        .map => |*m| {
            var it = m.entries.iterator();
            while (it.next()) |kv| {
                switch (kv.value_ptr.*) {
                    .bool_ => |b| if (b) try appendConstUnique(a, out, kv.key_ptr.*),
                    .int => |n| if (n != 0) try appendConstUnique(a, out, kv.key_ptr.*),
                    .string => |s| if (std.ascii.eqlIgnoreCase(s, "true") or std.mem.eql(u8, s, "1")) {
                        try appendConstUnique(a, out, kv.key_ptr.*);
                    },
                    else => {},
                }
            }
        },
        else => return error.InvalidDeviceProfile,
    }
}

fn parseNonNegU64(v: *const yaml.Value) ?u64 {
    switch (v.*) {
        .int => |iv| return if (iv >= 0) @intCast(iv) else null,
        .string => |s| {
            const trimmed = std.mem.trim(u8, s, " \t");
            if (trimmed.len == 0) return null;
            const dot = std.mem.indexOfScalar(u8, trimmed, '.');
            const int_part = if (dot) |d| trimmed[0..d] else trimmed;
            return std.fmt.parseInt(u64, int_part, 10) catch null;
        },
        else => return null,
    }
}

fn ingestDeviceMap(
    a: Allocator,
    m: *const yaml.Map,
    out: *OwnedHostProbe,
    allow_endpoint_override: bool,
) !void {
    if (m.getString("device_id") orelse m.getString("id")) |did| {
        try setOptDup(a, &out.device_id, did);
        if (out.device == null) try setOptDup(a, &out.device, did);
    }
    if (m.getString("chip") orelse m.getString("model")) |ch| {
        try setOptDup(a, &out.chip, ch);
        if (out.device == null) try setOptDup(a, &out.device, ch);
    }
    if (m.getString("device")) |dv| {
        try setOptDup(a, &out.device, dv);
    }
    if (m.getString("vendor")) |vn| {
        try setOptDup(a, &out.vendor, vn);
    }
    if (m.getString("arch")) |ar| {
        try setOptDup(a, &out.arch, normalizeArch(ar));
    }
    if (m.getString("os")) |os_s| {
        try setOptDup(a, &out.os, normalizeOs(os_s));
    }
    if (m.getString("gpu_family") orelse m.getString("family")) |gf| {
        try setOptDup(a, &out.gpu_family, gf);
    }
    if (m.getString("endpoint") orelse m.getString("default_endpoint")) |ep| {
        if (manifest.isSafeEndpointName(ep)) {
            try appendConstUnique(a, &out.endpoints, ep);
            if (allow_endpoint_override) {
                const ep_dup = try a.dupe(u8, ep);
                a.free(out.endpoint);
                out.endpoint = ep_dup;
            }
        }
    }
    if (m.get("endpoints") orelse m.get("supported_endpoints")) |epv| {
        try parseStringListOrMapInto(a, epv, &out.endpoints);
    }
    const mem_val = m.get("vram_gb") orelse m.get("vram_gib") orelse m.get("memory_gib") orelse m.get("memory_gb") orelse m.get("total_gb");
    if (mem_val) |mv| {
        if (parseNonNegU64(mv)) |u| out.memory_gib = u;
    }
    const cores_val = m.get("gpu_cores") orelse m.get("cores");
    if (cores_val) |cv| {
        if (parseNonNegU64(cv)) |u| out.gpu_cores = u;
    }
    if (m.get("unified_memory")) |uv| {
        if (uv.asBool()) |b| out.unified_memory = b;
    }
    if (m.get("features") orelse m.get("capabilities")) |fv| {
        if (fv.* != .map or fv.asMap().?.get("features") == null) {
            try parseStringListOrMapInto(a, fv, &out.features);
        }
    }
    if (m.get("tags")) |tv| {
        try parseStringListOrMapInto(a, tv, &out.tags);
    }
}

/// Parses a `quickdevice.yaml` capability profile (supports both flat top-level fields and
/// nested `device:`, `host:`, `hardware:`, `gpu:`, `memory:`, `capabilities:` sections).
pub fn parseDeviceProfileYaml(
    allocator: Allocator,
    text: []const u8,
    out: *OwnedHostProbe,
    allow_endpoint_override: bool,
) !void {
    var doc = yaml.parse(allocator, text) catch return error.InvalidDeviceProfile;
    defer doc.deinit();
    if (doc.root.isNull()) return error.InvalidDeviceProfile;
    const root_map = doc.asMap() orelse return error.InvalidDeviceProfile;

    try ingestDeviceMap(allocator, root_map, out, allow_endpoint_override);
    const sub_sections = [_][]const u8{ "host", "hardware", "device", "gpu", "memory", "capabilities" };
    for (sub_sections) |sec| {
        if (root_map.getMap(sec)) |sm| {
            try ingestDeviceMap(allocator, sm, out, allow_endpoint_override);
        }
    }
}

pub fn loadDeviceProfileFile(
    allocator: Allocator,
    io: std.Io,
    file_path: []const u8,
    out: *OwnedHostProbe,
    allow_endpoint_override: bool,
) !void {
    const text = std.Io.Dir.cwd().readFileAlloc(io, file_path, allocator, .limited(1024 * 1024)) catch return error.DeviceProfileNotFound;
    defer allocator.free(text);
    try parseDeviceProfileYaml(allocator, text, out, allow_endpoint_override);
    try setOptDup(allocator, &out.profile_path, file_path);
}

pub fn detectHostProbeAlloc(
    allocator: Allocator,
    explicit_endpoint: ?[]const u8,
    explicit_device: ?[]const u8,
    env_map: ?*const std.process.Environ.Map,
) !OwnedHostProbe {
    return detectHostProbeWithIoAlloc(allocator, null, explicit_endpoint, explicit_device, env_map);
}

pub fn detectHostProbeWithIoAlloc(
    allocator: Allocator,
    io_opt: ?std.Io,
    explicit_endpoint: ?[]const u8,
    explicit_device: ?[]const u8,
    env_map: ?*const std.process.Environ.Map,
) !OwnedHostProbe {
    const ep = try manifest.detectActiveEndpointAlloc(allocator, explicit_endpoint, env_map);
    var out: OwnedHostProbe = .{ .endpoint = ep };
    errdefer out.deinit(allocator);

    if (hostDefaultArch()) |da| out.arch = try allocator.dupe(u8, da);
    if (hostDefaultOs()) |do| out.os = try allocator.dupe(u8, do);

    const has_explicit_ep = (explicit_endpoint != null and explicit_endpoint.?.len > 0) or
        (getEnvOpt(env_map, "QPK_ENDPOINT") != null);

    var explicit_device_is_file = false;
    if (io_opt) |io| {
        if (explicit_device) |ed| {
            if (ed.len > 0 and (looksLikeYamlPath(ed) or (std.mem.indexOfScalar(u8, ed, '/') != null and blk_st: {
                _ = std.Io.Dir.cwd().statFile(io, ed, .{}) catch break :blk_st false;
                break :blk_st true;
            }))) {
                explicit_device_is_file = true;
                try loadDeviceProfileFile(allocator, io, ed, &out, !has_explicit_ep);
            }
        }
        if (!explicit_device_is_file) {
            if (getEnvOpt(env_map, "QPK_DEVICE_FILE") orelse getEnvOpt(env_map, "QUICKDEVICE_FILE")) |df| {
                try loadDeviceProfileFile(allocator, io, df, &out, !has_explicit_ep);
            } else if (std.Io.Dir.cwd().statFile(io, "quickdevice.yaml", .{})) |_| {
                loadDeviceProfileFile(allocator, io, "quickdevice.yaml", &out, !has_explicit_ep) catch {};
            } else |_| {
                if (getEnvOpt(env_map, "HOME")) |home| {
                    const home_prof = try std.fmt.allocPrint(allocator, "{s}/.quickdevice/device.yaml", .{std.mem.trimEnd(u8, home, "/")});
                    defer allocator.free(home_prof);
                    if (std.Io.Dir.cwd().statFile(io, home_prof, .{})) |_| {
                        loadDeviceProfileFile(allocator, io, home_prof, &out, !has_explicit_ep) catch {};
                    } else |_| {}
                }
            }
        }
    }

    if (!explicit_device_is_file) {
        if (explicit_device) |ed| {
            const trimmed = std.mem.trim(u8, ed, " \t\r\n");
            if (trimmed.len > 0) {
                try setOptDup(allocator, &out.device, trimmed);
                try setOptDup(allocator, &out.device_id, trimmed);
            }
        } else if (getEnvOpt(env_map, "QPK_DEVICE") orelse getEnvOpt(env_map, "QUICKSILVER_DEVICE")) |env_dev| {
            const trimmed = std.mem.trim(u8, env_dev, " \t\r\n");
            if (trimmed.len > 0) {
                if (io_opt != null and looksLikeYamlPath(trimmed)) {
                    try loadDeviceProfileFile(allocator, io_opt.?, trimmed, &out, !has_explicit_ep);
                } else {
                    try setOptDup(allocator, &out.device, trimmed);
                    if (out.device_id == null) try setOptDup(allocator, &out.device_id, trimmed);
                }
            }
        }
    }

    if (getEnvOpt(env_map, "QPK_MEMORY_GIB") orelse getEnvOpt(env_map, "QPK_VRAM_GB")) |ms| {
        if (std.fmt.parseInt(u64, std.mem.trim(u8, ms, " \t"), 10) catch null) |v| {
            out.memory_gib = v;
        }
    }
    if (getEnvOpt(env_map, "QPK_GPU_CORES")) |gs| {
        if (std.fmt.parseInt(u64, std.mem.trim(u8, gs, " \t"), 10) catch null) |v| {
            out.gpu_cores = v;
        }
    }
    if (getEnvOpt(env_map, "QPK_GPU_FAMILY")) |gf| {
        try setOptDup(allocator, &out.gpu_family, std.mem.trim(u8, gf, " \t\r\n"));
    }
    if (getEnvOpt(env_map, "QPK_VENDOR")) |vn| {
        try setOptDup(allocator, &out.vendor, std.mem.trim(u8, vn, " \t\r\n"));
    }
    if (getEnvOpt(env_map, "QPK_FEATURES")) |fs| {
        var it = std.mem.tokenizeAny(u8, fs, ",:");
        while (it.next()) |tok| try appendConstUnique(allocator, &out.features, tok);
    }
    if (getEnvOpt(env_map, "QPK_TAGS")) |ts| {
        var it = std.mem.tokenizeAny(u8, ts, ",:");
        while (it.next()) |tok| try appendConstUnique(allocator, &out.tags, tok);
    }

    return out;
}

/// Case-insensitive glob matcher (`*` matches any sequence, `?` matches one character).
pub fn globMatchIgnoreCase(pattern: []const u8, text: []const u8) bool {
    var pi: usize = 0;
    var ti: usize = 0;
    var star_pi: ?usize = null;
    var star_ti: usize = 0;
    while (ti < text.len) {
        if (pi < pattern.len and (pattern[pi] == '?' or std.ascii.toLower(pattern[pi]) == std.ascii.toLower(text[ti]))) {
            pi += 1;
            ti += 1;
        } else if (pi < pattern.len and pattern[pi] == '*') {
            star_pi = pi;
            pi += 1;
            star_ti = ti;
        } else if (star_pi) |sp| {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while (pi < pattern.len and pattern[pi] == '*') pi += 1;
    return pi == pattern.len;
}

fn endpointMatchesOne(pattern: []const u8, candidate: []const u8) bool {
    if (std.ascii.eqlIgnoreCase(pattern, "default") or std.ascii.eqlIgnoreCase(pattern, candidate)) return true;
    if (candidate.len > pattern.len and
        std.ascii.eqlIgnoreCase(candidate[0..pattern.len], pattern) and
        candidate[pattern.len] == '-')
    {
        return true;
    }
    return false;
}

fn anyGlobMatchesAnyValue(patterns: []const []u8, values: []const ?[]const u8) bool {
    for (patterns) |pat| {
        for (values) |val_opt| {
            if (val_opt) |val| {
                if (globMatchIgnoreCase(pat, val)) return true;
            }
        }
    }
    return false;
}

pub const TargetSpec = struct {
    endpoints: std.ArrayListUnmanaged([]u8) = .empty,
    devices: std.ArrayListUnmanaged([]u8) = .empty,
    chips: std.ArrayListUnmanaged([]u8) = .empty,
    vendors: std.ArrayListUnmanaged([]u8) = .empty,
    arches: std.ArrayListUnmanaged([]u8) = .empty,
    oses: std.ArrayListUnmanaged([]u8) = .empty,
    gpu_families: std.ArrayListUnmanaged([]u8) = .empty,
    min_memory_gib: ?u64 = null,
    max_memory_gib: ?u64 = null,
    min_gpu_cores: ?u64 = null,
    unified_memory: ?bool = null,
    features: std.ArrayListUnmanaged([]u8) = .empty,
    tags: std.ArrayListUnmanaged([]u8) = .empty,

    pub fn deinit(self: *TargetSpec, a: Allocator) void {
        for (self.endpoints.items) |s| a.free(s);
        self.endpoints.deinit(a);
        for (self.devices.items) |s| a.free(s);
        self.devices.deinit(a);
        for (self.chips.items) |s| a.free(s);
        self.chips.deinit(a);
        for (self.vendors.items) |s| a.free(s);
        self.vendors.deinit(a);
        for (self.arches.items) |s| a.free(s);
        self.arches.deinit(a);
        for (self.oses.items) |s| a.free(s);
        self.oses.deinit(a);
        for (self.gpu_families.items) |s| a.free(s);
        self.gpu_families.deinit(a);
        for (self.features.items) |s| a.free(s);
        self.features.deinit(a);
        for (self.tags.items) |s| a.free(s);
        self.tags.deinit(a);
    }

    pub fn matches(self: *const TargetSpec, probe: HostProbe) bool {
        if (self.endpoints.items.len > 0) {
            var ep_ok = false;
            for (self.endpoints.items) |ep| {
                if (endpointMatchesOne(ep, probe.endpoint)) {
                    ep_ok = true;
                    break;
                }
                for (probe.endpoints) |pe| {
                    if (endpointMatchesOne(ep, pe)) {
                        ep_ok = true;
                        break;
                    }
                }
                if (ep_ok) break;
            }
            if (!ep_ok) return false;
        }

        if (self.devices.items.len > 0) {
            const vals = [_]?[]const u8{ probe.device_id, probe.device, probe.chip };
            if (!anyGlobMatchesAnyValue(self.devices.items, &vals)) return false;
        }

        if (self.chips.items.len > 0) {
            const vals = [_]?[]const u8{ probe.chip, probe.device_id, probe.device };
            if (!anyGlobMatchesAnyValue(self.chips.items, &vals)) return false;
        }

        if (self.vendors.items.len > 0) {
            const vals = [_]?[]const u8{probe.vendor};
            if (!anyGlobMatchesAnyValue(self.vendors.items, &vals)) return false;
        }

        if (self.arches.items.len > 0) {
            const norm_probe: ?[]const u8 = if (probe.arch) |ar| normalizeArch(ar) else null;
            var ok = false;
            for (self.arches.items) |pat| {
                if (norm_probe) |np| {
                    if (globMatchIgnoreCase(normalizeArch(pat), np)) {
                        ok = true;
                        break;
                    }
                }
            }
            if (!ok) return false;
        }

        if (self.oses.items.len > 0) {
            const norm_probe: ?[]const u8 = if (probe.os) |os_s| normalizeOs(os_s) else null;
            var ok = false;
            for (self.oses.items) |pat| {
                if (norm_probe) |np| {
                    if (globMatchIgnoreCase(normalizeOs(pat), np)) {
                        ok = true;
                        break;
                    }
                }
            }
            if (!ok) return false;
        }

        if (self.gpu_families.items.len > 0) {
            const vals = [_]?[]const u8{probe.gpu_family};
            if (!anyGlobMatchesAnyValue(self.gpu_families.items, &vals)) return false;
        }

        if (self.min_memory_gib) |min_mem| {
            const mem = probe.memory_gib orelse return false;
            if (mem < min_mem) return false;
        }

        if (self.max_memory_gib) |max_mem| {
            const mem = probe.memory_gib orelse return false;
            if (mem > max_mem) return false;
        }

        if (self.min_gpu_cores) |min_cores| {
            const cores = probe.gpu_cores orelse return false;
            if (cores < min_cores) return false;
        }

        if (self.unified_memory) |req_um| {
            const um = probe.unified_memory orelse return false;
            if (um != req_um) return false;
        }

        for (self.features.items) |req_feat| {
            var found = false;
            for (probe.features) |pf| {
                if (globMatchIgnoreCase(req_feat, pf)) {
                    found = true;
                    break;
                }
            }
            if (!found) return false;
        }

        for (self.tags.items) |req_tag| {
            var found = false;
            for (probe.tags) |pt| {
                if (globMatchIgnoreCase(req_tag, pt)) {
                    found = true;
                    break;
                }
            }
            if (!found) return false;
        }

        return true;
    }
};

pub const DepOverride = struct {
    name: []u8,
    kind: manifest.DepKind,
    source: ?manifest.SourceKind = null,
    repo: ?[]u8 = null,
    url: ?[]u8 = null,
    path: ?[]u8 = null,
    subdir: ?[]u8 = null,
    version: ?[]u8 = null,
    rev: ?[]u8 = null,
    sha256: ?[]u8 = null,
    build_cmd: ?[]u8 = null,
    endpoints: ?std.ArrayListUnmanaged([]u8) = null,
    adapter_recipe: ?[]u8 = null,
    adapter_overlay: ?adapter.AdapterOverlay = null,
    patches: std.ArrayListUnmanaged(manifest.PatchRef) = .empty,

    pub fn deinit(self: *DepOverride, a: Allocator) void {
        a.free(self.name);
        if (self.repo) |s| a.free(s);
        if (self.url) |s| a.free(s);
        if (self.path) |s| a.free(s);
        if (self.subdir) |s| a.free(s);
        if (self.version) |s| a.free(s);
        if (self.rev) |s| a.free(s);
        if (self.sha256) |s| a.free(s);
        if (self.build_cmd) |s| a.free(s);
        if (self.endpoints) |*eps| {
            for (eps.items) |e| a.free(e);
            eps.deinit(a);
        }
        if (self.adapter_recipe) |r| a.free(r);
        if (self.adapter_overlay) |*ov| ov.deinit(a);
        for (self.patches.items) |*p| p.deinit(a);
        self.patches.deinit(a);
    }
};

fn isSafeEnvVal(s: []const u8) bool {
    for (s) |c| {
        if (c == 0 or c == '\n' or c == '\r') return false;
    }
    return true;
}

fn setOptDup(a: Allocator, slot: *?[]u8, val: []const u8) Allocator.Error!void {
    const dup = try a.dupe(u8, val);
    if (slot.*) |old| a.free(old);
    slot.* = dup;
}

fn valueToStringAlloc(a: Allocator, v: *const yaml.Value) ![]u8 {
    return switch (v.*) {
        .string => |s| try a.dupe(u8, s),
        .int => |n| try std.fmt.allocPrint(a, "{d}", .{n}),
        .bool_ => |b| try a.dupe(u8, if (b) "true" else "false"),
        else => error.InvalidRecipe,
    };
}

fn resolveRelativeToRecipe(allocator: Allocator, io: ?std.Io, recipe_path: ?[]const u8, raw_rel: []const u8) ![]u8 {
    if (!manifest.isSafeRelPath(raw_rel)) return error.InvalidPatch;
    if (io) |io_val| {
        if (recipe_path) |rp| {
            if (std.mem.lastIndexOfScalar(u8, rp, '/')) |slash| {
                const dir = rp[0..slash];
                if (dir.len > 0) {
                    const candidate = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir, raw_rel });
                    if (std.Io.Dir.cwd().statFile(io_val, candidate, .{})) |_| {
                        return candidate;
                    } else |_| {
                        allocator.free(candidate);
                    }
                }
            }
        }
    }
    return allocator.dupe(u8, raw_rel);
}

fn parseDepOverride(
    a: Allocator,
    io_opt: ?std.Io,
    recipe_path: ?[]const u8,
    name: []const u8,
    kind: manifest.DepKind,
    tbl: *const yaml.Map,
) !DepOverride {
    if (!manifest.isSafeName(name)) return error.InvalidName;
    var ov: DepOverride = .{
        .name = try a.dupe(u8, name),
        .kind = kind,
    };
    errdefer ov.deinit(a);

    if (tbl.getString("source")) |ss| {
        if (manifest.SourceKind.fromString(ss)) |sk| {
            ov.source = sk;
        } else if (manifest.looksLikeShorthandSpec(ss)) {
            var ds = try manifest.parseShorthandSpec(a, ss, name, kind);
            defer ds.deinit(a);
            ov.source = ds.source;
            if (ds.repo) |r| try setOptDup(a, &ov.repo, r);
            if (ds.url) |u| try setOptDup(a, &ov.url, u);
            if (ds.path) |p| try setOptDup(a, &ov.path, p);
            if (ds.subdir) |sd| try setOptDup(a, &ov.subdir, sd);
            if (ds.version) |v| try setOptDup(a, &ov.version, v);
            if (ds.rev) |rv| try setOptDup(a, &ov.rev, rv);
            if (ds.sha256) |sh| try setOptDup(a, &ov.sha256, sh);
            if (ds.build_cmd) |bc| try setOptDup(a, &ov.build_cmd, bc);
        } else {
            return error.InvalidSource;
        }
    }

    if (tbl.getString("repo")) |s| try setOptDup(a, &ov.repo, s);
    if (tbl.getString("url")) |s| try setOptDup(a, &ov.url, s);
    if (tbl.getString("path")) |s| try setOptDup(a, &ov.path, s);
    if (tbl.get("subdir")) |sv| {
        if (!sv.isNull()) {
            const s = sv.asString() orelse return error.InvalidSubdir;
            if (!manifest.isSafeSubdir(s)) return error.InvalidSubdir;
            try setOptDup(a, &ov.subdir, s);
        }
    }
    if (tbl.get("version")) |vv| {
        if (!vv.isNull()) {
            const v = vv.asString() orelse return error.InvalidVersion;
            var pr = semver.Range.parse(a, v) catch return error.InvalidVersion;
            pr.deinit(a);
            try setOptDup(a, &ov.version, v);
            if (tbl.get("rev") == null) {
                if (ov.rev) |old_r| {
                    a.free(old_r);
                    ov.rev = null;
                }
            }
        }
    }
    if (tbl.getString("rev")) |s| {
        try setOptDup(a, &ov.rev, s);
        if (tbl.get("version") == null) {
            if (ov.version) |old_v| {
                a.free(old_v);
                ov.version = null;
            }
        }
    }
    if (tbl.getString("sha256")) |s| try setOptDup(a, &ov.sha256, s);
    if (tbl.getString("build")) |s| try setOptDup(a, &ov.build_cmd, s);

    if (tbl.get("endpoints")) |ev| {
        if (!ev.isNull()) {
            const arr = ev.asList() orelse return error.InvalidEndpoint;
            var eps: std.ArrayListUnmanaged([]u8) = .empty;
            errdefer {
                for (eps.items) |e| a.free(e);
                eps.deinit(a);
            }
            for (arr) |item| {
                const es = item.asString() orelse return error.InvalidEndpoint;
                if (!manifest.isSafeEndpointName(es)) return error.InvalidEndpoint;
                const d = try a.dupe(u8, es);
                errdefer a.free(d);
                try eps.append(a, d);
            }
            ov.endpoints = eps;
        }
    }

    if (tbl.get("adapter")) |av| {
        switch (av.*) {
            .null_ => {},
            .string => |rec| {
                if (!manifest.isSafeRelPath(rec)) return error.InvalidAdapter;
                try setOptDup(a, &ov.adapter_recipe, rec);
            },
            .map => |*amap| {
                ov.adapter_overlay = try adapter.AdapterOverlay.parseFromMap(a, amap);
            },
            else => return error.InvalidAdapter,
        }
    }

    if (tbl.get("patches")) |pv| {
        if (!pv.isNull()) {
            const arr = pv.asList() orelse return error.InvalidPatch;
            var raw_patches: std.ArrayListUnmanaged(manifest.PatchRef) = .empty;
            defer {
                for (raw_patches.items) |*p| p.deinit(a);
                raw_patches.deinit(a);
            }
            try manifest.parsePatchList(a, arr, &raw_patches);
            for (raw_patches.items) |*rp| {
                const resolved_p = try resolveRelativeToRecipe(a, io_opt, recipe_path, rp.path);
                errdefer a.free(resolved_p);
                const rep_d = if (rp.replace) |r| try a.dupe(u8, r) else null;
                errdefer if (rep_d) |r| a.free(r);
                try ov.patches.append(a, .{ .path = resolved_p, .replace = rep_d });
            }
        }
    }

    return ov;
}

fn parseTargetStringOrList(
    allocator: Allocator,
    tm: *const yaml.Map,
    keys: []const []const u8,
    out: *std.ArrayListUnmanaged([]u8),
    validate_endpoint: bool,
) !void {
    for (keys) |key| {
        const val = tm.get(key) orelse continue;
        if (val.isNull()) continue;
        switch (val.*) {
            .string => |s| {
                if (s.len == 0 or s.len > 128) return error.InvalidRecipe;
                if (validate_endpoint and !manifest.isSafeEndpointName(s)) return error.InvalidEndpoint;
                const d = try allocator.dupe(u8, s);
                errdefer allocator.free(d);
                try out.append(allocator, d);
            },
            .list => |arr| {
                for (arr.items) |item| {
                    const s = item.asString() orelse return error.InvalidRecipe;
                    if (s.len == 0 or s.len > 128) return error.InvalidRecipe;
                    if (validate_endpoint and !manifest.isSafeEndpointName(s)) return error.InvalidEndpoint;
                    const d = try allocator.dupe(u8, s);
                    errdefer allocator.free(d);
                    try out.append(allocator, d);
                }
            },
            else => return error.InvalidRecipe,
        }
    }
}

pub const Recipe = struct {
    allocator: Allocator,
    name: []u8,
    version: []u8,
    description: ?[]u8 = null,
    source_path: ?[]u8 = null,
    target: TargetSpec = .{},
    env: std.StringArrayHashMapUnmanaged([]u8) = .empty,
    settings: std.StringArrayHashMapUnmanaged([]u8) = .empty,
    overrides: std.ArrayListUnmanaged(DepOverride) = .empty,

    pub fn deinit(self: *Recipe) void {
        const a = self.allocator;
        a.free(self.name);
        a.free(self.version);
        if (self.description) |d| a.free(d);
        if (self.source_path) |sp| a.free(sp);
        self.target.deinit(a);
        var env_it = self.env.iterator();
        while (env_it.next()) |kv| {
            a.free(kv.key_ptr.*);
            a.free(kv.value_ptr.*);
        }
        self.env.deinit(a);
        var set_it = self.settings.iterator();
        while (set_it.next()) |kv| {
            a.free(kv.key_ptr.*);
            a.free(kv.value_ptr.*);
        }
        self.settings.deinit(a);
        for (self.overrides.items) |*ov| ov.deinit(a);
        self.overrides.deinit(a);
    }

    pub fn parseFromYaml(allocator: Allocator, text: []const u8, source_path_opt: ?[]const u8) !Recipe {
        return parseFromYamlWithIo(allocator, null, text, source_path_opt);
    }

    pub fn parseFromYamlWithIo(
        allocator: Allocator,
        io_opt: ?std.Io,
        text: []const u8,
        source_path_opt: ?[]const u8,
    ) !Recipe {
        var doc = try yaml.parse(allocator, text);
        defer doc.deinit();

        if (doc.root.isNull()) return error.InvalidRecipe;
        const root_map = doc.asMap() orelse return error.InvalidRecipe;

        const meta_map = root_map.getMap("recipe") orelse root_map;
        const raw_name = meta_map.getString("name") orelse "unnamed-recipe";
        if (!manifest.isSafeName(raw_name)) return error.InvalidName;
        const raw_ver = meta_map.getString("version") orelse "0.1.0";

        var r: Recipe = blk_r: {
            const n_d = try allocator.dupe(u8, raw_name);
            errdefer allocator.free(n_d);
            const v_d = try allocator.dupe(u8, raw_ver);
            break :blk_r .{
                .allocator = allocator,
                .name = n_d,
                .version = v_d,
            };
        };
        errdefer r.deinit();

        if (meta_map.getString("description")) |d| {
            r.description = try allocator.dupe(u8, d);
        }
        if (source_path_opt) |sp| {
            r.source_path = try allocator.dupe(u8, sp);
        }

        if (root_map.get("target")) |tv| {
            if (!tv.isNull()) {
                const tm = tv.asMap() orelse return error.InvalidRecipe;
                try parseTargetStringOrList(allocator, tm, &.{ "endpoints", "endpoint", "endpoints_any" }, &r.target.endpoints, true);
                try parseTargetStringOrList(allocator, tm, &.{ "devices", "device_id", "device" }, &r.target.devices, false);
                try parseTargetStringOrList(allocator, tm, &.{ "chip", "chips" }, &r.target.chips, false);
                try parseTargetStringOrList(allocator, tm, &.{ "vendor", "vendors" }, &r.target.vendors, false);
                try parseTargetStringOrList(allocator, tm, &.{ "arch", "arches" }, &r.target.arches, false);
                try parseTargetStringOrList(allocator, tm, &.{ "os", "oses" }, &r.target.oses, false);
                try parseTargetStringOrList(allocator, tm, &.{ "gpu_family", "gpu_families" }, &r.target.gpu_families, false);
                try parseTargetStringOrList(allocator, tm, &.{ "features", "required_features" }, &r.target.features, false);
                try parseTargetStringOrList(allocator, tm, &.{ "tags", "required_tags" }, &r.target.tags, false);

                if (tm.get("min_memory_gib") orelse tm.get("min_vram_gb")) |mv| {
                    if (!mv.isNull()) {
                        r.target.min_memory_gib = parseNonNegU64(mv) orelse return error.InvalidRecipe;
                    }
                }
                if (tm.get("max_memory_gib") orelse tm.get("max_vram_gb")) |mv| {
                    if (!mv.isNull()) {
                        r.target.max_memory_gib = parseNonNegU64(mv) orelse return error.InvalidRecipe;
                    }
                }
                if (tm.get("min_gpu_cores")) |gv| {
                    if (!gv.isNull()) {
                        r.target.min_gpu_cores = parseNonNegU64(gv) orelse return error.InvalidRecipe;
                    }
                }
                if (tm.get("unified_memory")) |uv| {
                    if (!uv.isNull()) {
                        r.target.unified_memory = uv.asBool() orelse return error.InvalidRecipe;
                    }
                }
            }
        }

        if (root_map.get("env")) |ev| {
            if (!ev.isNull()) {
                const em = ev.asMap() orelse return error.InvalidRecipe;
                var it = em.entries.iterator();
                while (it.next()) |kv| {
                    if (!manifest.isSafeCIdent(kv.key_ptr.*)) return error.InvalidRecipe;
                    const val = try valueToStringAlloc(allocator, kv.value_ptr);
                    errdefer allocator.free(val);
                    if (!isSafeEnvVal(val)) return error.InvalidRecipe;
                    const k = try allocator.dupe(u8, kv.key_ptr.*);
                    errdefer allocator.free(k);
                    try r.env.put(allocator, k, val);
                }
            }
        }

        if (root_map.get("settings")) |sv| {
            if (!sv.isNull()) {
                const sm = sv.asMap() orelse return error.InvalidRecipe;
                var it = sm.entries.iterator();
                while (it.next()) |kv| {
                    if (!manifest.isSafeName(kv.key_ptr.*)) return error.InvalidRecipe;
                    const val = try valueToStringAlloc(allocator, kv.value_ptr);
                    errdefer allocator.free(val);
                    if (!isSafeEnvVal(val)) return error.InvalidRecipe;
                    const k = try allocator.dupe(u8, kv.key_ptr.*);
                    errdefer allocator.free(k);
                    try r.settings.put(allocator, k, val);
                }
            }
        }

        if (root_map.get("overrides")) |ov_val| {
            if (!ov_val.isNull()) {
                const ov_root = ov_val.asMap() orelse return error.InvalidRecipe;
                const sections = [_]struct { key: []const u8, kind: manifest.DepKind }{
                    .{ .key = "backends", .kind = .backend },
                    .{ .key = "weights", .kind = .weight },
                    .{ .key = "kernels", .kind = .kernel },
                    .{ .key = "models", .kind = .model },
                    .{ .key = "libs", .kind = .lib },
                    .{ .key = "assets", .kind = .asset },
                };
                for (sections) |sec| {
                    const sec_map = ov_root.getMap(sec.key) orelse continue;
                    var eit = sec_map.entries.iterator();
                    while (eit.next()) |ekv| {
                        switch (ekv.value_ptr.*) {
                            .map => |*dmap| {
                                var dov = try parseDepOverride(allocator, io_opt, source_path_opt, ekv.key_ptr.*, sec.kind, dmap);
                                errdefer dov.deinit(allocator);
                                try r.overrides.append(allocator, dov);
                            },
                            .string => |shorthand| {
                                var ds = try manifest.parseShorthandSpec(allocator, shorthand, ekv.key_ptr.*, sec.kind);
                                defer ds.deinit(allocator);
                                var dov: DepOverride = .{
                                    .name = try allocator.dupe(u8, ds.name),
                                    .kind = sec.kind,
                                    .source = ds.source,
                                };
                                errdefer dov.deinit(allocator);
                                if (ds.repo) |x| try setOptDup(allocator, &dov.repo, x);
                                if (ds.url) |x| try setOptDup(allocator, &dov.url, x);
                                if (ds.path) |x| try setOptDup(allocator, &dov.path, x);
                                if (ds.subdir) |x| try setOptDup(allocator, &dov.subdir, x);
                                if (ds.version) |x| try setOptDup(allocator, &dov.version, x);
                                if (ds.rev) |x| try setOptDup(allocator, &dov.rev, x);
                                if (ds.sha256) |x| try setOptDup(allocator, &dov.sha256, x);
                                if (ds.build_cmd) |x| try setOptDup(allocator, &dov.build_cmd, x);
                                try r.overrides.append(allocator, dov);
                            },
                            else => return error.InvalidRecipe,
                        }
                    }
                }
            }
        }

        return r;
    }

    pub fn loadFromFile(allocator: Allocator, io: std.Io, file_path: []const u8) !Recipe {
        const text = std.Io.Dir.cwd().readFileAlloc(io, file_path, allocator, .limited(4 * 1024 * 1024)) catch return error.RecipeNotFound;
        defer allocator.free(text);
        return parseFromYamlWithIo(allocator, io, text, file_path);
    }
};

// ── Deterministic Merging onto In-Memory Manifest ────────────────────────────

pub const AppliedRecipes = struct {
    allocator: Allocator,
    applied_names: std.ArrayListUnmanaged([]u8) = .empty,
    env: std.StringArrayHashMapUnmanaged([]u8) = .empty,
    settings: std.StringArrayHashMapUnmanaged([]u8) = .empty,

    pub fn init(allocator: Allocator) AppliedRecipes {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *AppliedRecipes) void {
        const a = self.allocator;
        for (self.applied_names.items) |n| a.free(n);
        self.applied_names.deinit(a);
        var eit = self.env.iterator();
        while (eit.next()) |kv| {
            a.free(kv.key_ptr.*);
            a.free(kv.value_ptr.*);
        }
        self.env.deinit(a);
        var sit = self.settings.iterator();
        while (sit.next()) |kv| {
            a.free(kv.key_ptr.*);
            a.free(kv.value_ptr.*);
        }
        self.settings.deinit(a);
    }

    fn putOverwrite(a: Allocator, map: *std.StringArrayHashMapUnmanaged([]u8), key: []const u8, val: []const u8) Allocator.Error!void {
        if (map.getPtr(key)) |existing| {
            const v_dup = try a.dupe(u8, val);
            a.free(existing.*);
            existing.* = v_dup;
            return;
        }
        const k_dup = try a.dupe(u8, key);
        errdefer a.free(k_dup);
        const v_dup = try a.dupe(u8, val);
        errdefer a.free(v_dup);
        try map.put(a, k_dup, v_dup);
    }
};

fn mergeAdapterOverlay(a: Allocator, dst: *?adapter.AdapterOverlay, src: *const adapter.AdapterOverlay) Allocator.Error!void {
    if (dst.* == null) {
        dst.* = try src.clone(a);
        return;
    }
    const target = &dst.*.?;
    if (src.kind) |s| try setOptDup(a, &target.kind, s);
    if (src.language) |s| try setOptDup(a, &target.language, s);
    if (src.build) |s| try setOptDup(a, &target.build, s);
    if (src.library) |s| try setOptDup(a, &target.library, s);
    if (src.symbol) |s| try setOptDup(a, &target.symbol, s);
    if (src.shutdown_symbol) |s| try setOptDup(a, &target.shutdown_symbol, s);
    if (src.include) |s| try setOptDup(a, &target.include, s);
    if (src.header) |s| try setOptDup(a, &target.header, s);
    if (src.shim) |s| try setOptDup(a, &target.shim, s);

    var env_it = src.env.iterator();
    while (env_it.next()) |kv| {
        try AppliedRecipes.putOverwrite(a, &target.env, kv.key_ptr.*, kv.value_ptr.*);
    }
    var ep_it = src.entrypoints.iterator();
    while (ep_it.next()) |kv| {
        if (target.entrypoints.getPtr(kv.key_ptr.*)) |existing_ep| {
            const cloned = try kv.value_ptr.clone(a);
            existing_ep.deinit(a);
            existing_ep.* = cloned;
        } else {
            const k_dup = try a.dupe(u8, kv.key_ptr.*);
            errdefer a.free(k_dup);
            var spec_dup = try kv.value_ptr.clone(a);
            errdefer spec_dup.deinit(a);
            try target.entrypoints.put(a, k_dup, spec_dup);
        }
    }
    for (src.extra_deps.items) |*ed| {
        var cloned = try ed.clone(a);
        errdefer cloned.deinit(a);
        try target.extra_deps.append(a, cloned);
    }
}

fn appendPatchUnique(a: Allocator, dst: *std.ArrayListUnmanaged(manifest.PatchRef), src: *const manifest.PatchRef) Allocator.Error!void {
    for (dst.items) |existing| {
        const same_rep = (existing.replace == null and src.replace == null) or
            (existing.replace != null and src.replace != null and std.mem.eql(u8, existing.replace.?, src.replace.?));
        if (std.mem.eql(u8, existing.path, src.path) and same_rep) return;
    }
    var cloned = try src.clone(a);
    errdefer cloned.deinit(a);
    try dst.append(a, cloned);
}

/// Applies one external `Recipe` onto an in-memory `Manifest` if `r.target.matches(probe)` holds.
/// Never modifies `quickpack.yaml` on disk. Returns `true` if applied, `false` if skipped.
pub fn applyRecipeToManifest(
    allocator: Allocator,
    m: *manifest.Manifest,
    r: *const Recipe,
    probe: HostProbe,
    out_applied: *AppliedRecipes,
) Allocator.Error!bool {
    if (!r.target.matches(probe)) {
        std.debug.print("qpk: skipping recipe '{s}' (target mismatch for endpoint={s}, device={s})\n", .{
            r.name,
            probe.endpoint,
            probe.device orelse "<none>",
        });
        return false;
    }

    const rn_dup = try allocator.dupe(u8, r.name);
    errdefer allocator.free(rn_dup);
    try out_applied.applied_names.append(allocator, rn_dup);

    var env_it = r.env.iterator();
    while (env_it.next()) |kv| {
        try AppliedRecipes.putOverwrite(allocator, &out_applied.env, kv.key_ptr.*, kv.value_ptr.*);
    }
    var set_it = r.settings.iterator();
    while (set_it.next()) |kv| {
        try AppliedRecipes.putOverwrite(allocator, &out_applied.settings, kv.key_ptr.*, kv.value_ptr.*);
    }

    for (r.overrides.items) |*ov| {
        if (m.findDep(ov.name)) |dep| {
            if (ov.source) |sk| dep.source = sk;
            if (ov.repo) |s| try setOptDup(allocator, &dep.repo, s);
            if (ov.url) |s| try setOptDup(allocator, &dep.url, s);
            if (ov.path) |s| try setOptDup(allocator, &dep.path, s);
            if (ov.subdir) |s| try setOptDup(allocator, &dep.subdir, s);
            if (ov.version) |s| {
                try setOptDup(allocator, &dep.version, s);
                if (ov.rev == null) {
                    if (dep.rev) |old_r| {
                        allocator.free(old_r);
                        dep.rev = null;
                    }
                }
            }
            if (ov.rev) |s| {
                try setOptDup(allocator, &dep.rev, s);
                if (ov.version == null) {
                    if (dep.version) |old_v| {
                        allocator.free(old_v);
                        dep.version = null;
                    }
                }
            }
            if (ov.sha256) |s| try setOptDup(allocator, &dep.sha256, s);
            if (ov.build_cmd) |s| try setOptDup(allocator, &dep.build_cmd, s);
            if (ov.endpoints) |*eps| {
                for (dep.endpoints.items) |old_e| allocator.free(old_e);
                dep.endpoints.clearRetainingCapacity();
                for (eps.items) |e| {
                    const d = try allocator.dupe(u8, e);
                    errdefer allocator.free(d);
                    try dep.endpoints.append(allocator, d);
                }
            }
            if (ov.adapter_recipe) |rec| {
                try setOptDup(allocator, &dep.adapter_recipe, rec);
                if (dep.adapter_overlay) |*old_ov| {
                    old_ov.deinit(allocator);
                    dep.adapter_overlay = null;
                }
            }
            if (ov.adapter_overlay) |*aov| {
                try mergeAdapterOverlay(allocator, &dep.adapter_overlay, aov);
            }
            for (ov.patches.items) |*p| {
                try appendPatchUnique(allocator, &dep.patches, p);
            }
            try setOptDup(allocator, &dep.applied_recipe, r.name);
        } else {
            // Recipe introduces a new device-specific dependency!
            var new_dep: manifest.DepSpec = .{
                .name = try allocator.dupe(u8, ov.name),
                .kind = ov.kind,
                .source = ov.source orelse if (ov.path != null) .path else if (ov.url != null) .url else .github,
            };
            errdefer new_dep.deinit(allocator);
            if (ov.repo) |s| new_dep.repo = try allocator.dupe(u8, s);
            if (ov.url) |s| new_dep.url = try allocator.dupe(u8, s);
            if (ov.path) |s| new_dep.path = try allocator.dupe(u8, s);
            if (ov.subdir) |s| new_dep.subdir = try allocator.dupe(u8, s);
            if (ov.version) |s| new_dep.version = try allocator.dupe(u8, s);
            if (ov.rev) |s| new_dep.rev = try allocator.dupe(u8, s);
            if (ov.sha256) |s| new_dep.sha256 = try allocator.dupe(u8, s);
            if (ov.build_cmd) |s| new_dep.build_cmd = try allocator.dupe(u8, s);
            if (ov.endpoints) |*eps| {
                for (eps.items) |e| {
                    const d = try allocator.dupe(u8, e);
                    errdefer allocator.free(d);
                    try new_dep.endpoints.append(allocator, d);
                }
            }
            if (ov.adapter_recipe) |rec| new_dep.adapter_recipe = try allocator.dupe(u8, rec);
            if (ov.adapter_overlay) |*aov| new_dep.adapter_overlay = try aov.clone(allocator);
            for (ov.patches.items) |*p| {
                try appendPatchUnique(allocator, &new_dep.patches, p);
            }
            new_dep.applied_recipe = try allocator.dupe(u8, r.name);
            try m.deps.append(allocator, new_dep);
        }
    }

    return true;
}
