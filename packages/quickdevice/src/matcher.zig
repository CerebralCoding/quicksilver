//! Deterministic recipe `TargetSpec` matcher and specificity ranker for `quickdevice`.
//!
//! Matches a `DeviceProfile` against a recipe's target predicates (`device_id`, `chip`,
//! `vendor`, `arch`, `os`, `endpoint` / `endpoints_any`, `gpu_family`, `min_vram_gb`,
//! `max_vram_gb`, `min_gpu_cores`, `unified_memory`, `required_features`, `required_tags`).
//!
//! When multiple recipes match the same host, `specificity_score` breaks ties deterministically
//! so the most specific recipe always wins.

const std = @import("std");
const prof = @import("profile.zig");
const yaml = @import("yaml.zig");

const Allocator = std.mem.Allocator;
const DeviceProfile = prof.DeviceProfile;
const Vendor = prof.Vendor;
const Arch = prof.Arch;
const Os = prof.Os;

/// Case-insensitive glob matcher (`*` matches any sequence, `?` matches any single char).
pub fn globMatchIgnoreCase(pattern: []const u8, text: []const u8) bool {
    var pi: usize = 0;
    var ti: usize = 0;
    var star_pi: ?usize = null;
    var star_ti: usize = 0;
    while (ti < text.len) {
        if (pi < pattern.len and
            (pattern[pi] == '?' or std.ascii.toLower(pattern[pi]) == std.ascii.toLower(text[ti])))
        {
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

pub fn hasGlobWildcard(pattern: []const u8) bool {
    return std.mem.indexOfAny(u8, pattern, "*?") != null;
}

pub const TargetSpec = struct {
    device_id: ?[]const u8 = null,
    chip: ?[]const u8 = null,
    /// Optional multi-pattern device list (compatible with `qpk` recipes `devices: [...]`).
    devices_any: []const []const u8 = &.{},
    vendor: ?Vendor = null,
    arch: ?Arch = null,
    os: ?Os = null,
    endpoint: ?[]const u8 = null,
    endpoints_any: []const []const u8 = &.{},
    gpu_family: ?[]const u8 = null,
    runtime_abi: ?[]const u8 = null,
    driver_version: ?[]const u8 = null,
    min_driver_version: ?[]const u8 = null,
    min_vram_gb: ?u32 = null,
    max_vram_gb: ?u32 = null,
    min_gpu_cores: ?u32 = null,
    unified_memory: ?bool = null,
    required_features: []const []const u8 = &.{},
    required_tags: []const []const u8 = &.{},

    pub fn deinit(self: *TargetSpec, allocator: Allocator) void {
        if (self.driver_version) |s| prof.freeStr(allocator, s);
        if (self.min_driver_version) |s| prof.freeStr(allocator, s);
        if (self.runtime_abi) |s| prof.freeStr(allocator, s);
        if (self.device_id) |s| prof.freeStr(allocator, s);
        if (self.chip) |s| prof.freeStr(allocator, s);
        prof.freeStrList(allocator, self.devices_any);
        if (self.endpoint) |s| prof.freeStr(allocator, s);
        prof.freeStrList(allocator, self.endpoints_any);
        if (self.gpu_family) |s| prof.freeStr(allocator, s);
        prof.freeStrList(allocator, self.required_features);
        prof.freeStrList(allocator, self.required_tags);
        self.* = .{};
    }
};

pub const MatchResult = struct {
    matched: bool,
    specificity_score: u32,
    mismatch_reason: ?[:0]const u8 = null,
    /// Optional offending predicate token (e.g. missing feature/tag name, borrowed from `TargetSpec`).
    mismatch_detail: ?[]const u8 = null,
};

fn matchesEndpointToken(profile: *const DeviceProfile, want: []const u8) bool {
    if (profile.endpoints.len == 0) return false;
    if (std.ascii.eqlIgnoreCase(want, "default")) return true;
    if (profile.hasEndpoint(want)) return true;
    // Allow prefix match like `metal` matching `metal4` or `macos` matching `macos-arm64`.
    for (profile.endpoints) |ep| {
        if (globMatchIgnoreCase(want, ep)) return true;
    }
    return false;
}

fn reject(reason: [:0]const u8, detail: ?[]const u8) MatchResult {
    return .{ .matched = false, .specificity_score = 0, .mismatch_reason = reason, .mismatch_detail = detail };
}

fn driverParts(raw: []const u8) ?[4]u32 {
    var parts: [4]u32 = @splat(0);
    var it = std.mem.splitScalar(u8, raw, '.');
    var i: usize = 0;
    while (it.next()) |part| : (i += 1) {
        if (i >= parts.len or part.len == 0) return null;
        for (part) |c| if (!std.ascii.isDigit(c)) return null;
        parts[i] = std.fmt.parseInt(u32, part, 10) catch return null;
    }
    return parts;
}

fn driverAtLeast(actual: []const u8, minimum: []const u8) bool {
    const a = if (std.mem.lastIndexOfScalar(u8, actual, ' ')) |i| i + 1 else 0;
    const m = if (std.mem.lastIndexOfScalar(u8, minimum, ' ')) |i| i + 1 else 0;
    if (m != 0 and !std.ascii.eqlIgnoreCase(actual[0..a], minimum[0..m])) return false;
    const have = driverParts(actual[a..]) orelse return false;
    const need = driverParts(minimum[m..]) orelse return false;
    for (have, need) |x, y| {
        if (x != y) return x > y;
    }
    return true;
}

/// Evaluates `profile` against `spec` with zero heap allocation and deterministic specificity scoring.
pub fn match(profile: *const DeviceProfile, spec: *const TargetSpec) MatchResult {
    var score: u32 = 0;

    if (profile.schema_version != prof.CURRENT_SCHEMA_VERSION) return reject("unsupported schema_version", null);
    if (spec.runtime_abi) |abi| {
        if (abi.len == 0 or !std.mem.eql(u8, abi, profile.runtime_abi)) return reject("runtime_abi mismatch", abi);
        score += 100;
    }
    if (spec.driver_version) |driver| {
        if (driver.len == 0 or !std.mem.eql(u8, driver, profile.driver_version)) return reject("driver_version mismatch", driver);
        score += 100;
    }
    if (spec.min_driver_version) |minimum| {
        if (!driverAtLeast(profile.driver_version, minimum)) return reject("min_driver_version unsatisfied", minimum);
        score += 80;
    }

    // 1. `device_id` (exact or glob)
    if (spec.device_id) |pat| {
        if (profile.device_id.len == 0 or !globMatchIgnoreCase(pat, profile.device_id)) {
            return .{
                .matched = false,
                .specificity_score = 0,
                .mismatch_reason = "device_id mismatch",
                .mismatch_detail = pat,
            };
        }
        score += if (hasGlobWildcard(pat)) 400 else 1000;
    }

    // 2. `chip` (exact or glob)
    if (spec.chip) |pat| {
        if (profile.chip.len == 0 or !globMatchIgnoreCase(pat, profile.chip)) {
            return .{
                .matched = false,
                .specificity_score = 0,
                .mismatch_reason = "chip mismatch",
                .mismatch_detail = pat,
            };
        }
        score += if (hasGlobWildcard(pat)) 350 else 800;
    }

    // 3. `devices_any` (matches either `device_id` or `chip` via glob)
    if (spec.devices_any.len > 0) {
        var best_dev_score: u32 = 0;
        var matched_dev = false;
        for (spec.devices_any) |pat| {
            const hit_id = profile.device_id.len > 0 and globMatchIgnoreCase(pat, profile.device_id);
            const hit_chip = profile.chip.len > 0 and globMatchIgnoreCase(pat, profile.chip);
            if (hit_id or hit_chip) {
                matched_dev = true;
                const s: u32 = if (hasGlobWildcard(pat)) 300 else 700;
                if (s > best_dev_score) best_dev_score = s;
            }
        }
        if (!matched_dev) {
            return .{
                .matched = false,
                .specificity_score = 0,
                .mismatch_reason = "device pattern mismatch",
                .mismatch_detail = spec.devices_any[0],
            };
        }
        score += best_dev_score;
    }

    // 4. `vendor`
    if (spec.vendor) |want_vendor| {
        if (profile.vendor == .unknown or profile.vendor != want_vendor) {
            return .{
                .matched = false,
                .specificity_score = 0,
                .mismatch_reason = "vendor mismatch",
                .mismatch_detail = want_vendor.asString(),
            };
        }
        score += 150;
    }

    // 5. `arch`
    if (spec.arch) |want_arch| {
        if (profile.arch == .unknown or profile.arch != want_arch) {
            return .{
                .matched = false,
                .specificity_score = 0,
                .mismatch_reason = "arch mismatch",
                .mismatch_detail = want_arch.asString(),
            };
        }
        score += 100;
    }

    // 6. `os`
    if (spec.os) |want_os| {
        if (profile.os == .unknown or profile.os != want_os) {
            return .{
                .matched = false,
                .specificity_score = 0,
                .mismatch_reason = "os mismatch",
                .mismatch_detail = want_os.asString(),
            };
        }
        score += 100;
    }

    // 7. `endpoint` (single required endpoint)
    if (spec.endpoint) |want_ep| {
        if (!matchesEndpointToken(profile, want_ep)) {
            return .{
                .matched = false,
                .specificity_score = 0,
                .mismatch_reason = "endpoint mismatch",
                .mismatch_detail = want_ep,
            };
        }
        score += if (std.ascii.eqlIgnoreCase(want_ep, "default") or hasGlobWildcard(want_ep)) 50 else 200;
    }

    // 8. `endpoints_any` (at least one must match)
    if (spec.endpoints_any.len > 0) {
        var best_ep_score: u32 = 0;
        var matched_ep = false;
        for (spec.endpoints_any) |ep| {
            if (matchesEndpointToken(profile, ep)) {
                matched_ep = true;
                const s: u32 = if (std.ascii.eqlIgnoreCase(ep, "default") or hasGlobWildcard(ep)) 50 else 200;
                if (s > best_ep_score) best_ep_score = s;
            }
        }
        if (!matched_ep) {
            return .{
                .matched = false,
                .specificity_score = 0,
                .mismatch_reason = "endpoints_any mismatch",
                .mismatch_detail = spec.endpoints_any[0],
            };
        }
        score += best_ep_score;
    }

    // 9. `gpu_family` (exact or glob)
    if (spec.gpu_family) |pat| {
        if (profile.gpu_family.len == 0 or !globMatchIgnoreCase(pat, profile.gpu_family)) {
            return .{
                .matched = false,
                .specificity_score = 0,
                .mismatch_reason = "gpu_family mismatch",
                .mismatch_detail = pat,
            };
        }
        score += if (hasGlobWildcard(pat)) 250 else 500;
    }

    // 10. `min_vram_gb` / `max_vram_gb`
    if (spec.min_vram_gb) |min_vram| {
        if (profile.vram_gb == 0) return reject("vram_gb unknown", "min_vram_gb");
        if (profile.vram_gb < min_vram) {
            return .{
                .matched = false,
                .specificity_score = 0,
                .mismatch_reason = "vram_gb below min_vram_gb",
            };
        }
        score += 60;
    }
    if (spec.max_vram_gb) |max_vram| {
        if (profile.vram_gb == 0) return reject("vram_gb unknown", "max_vram_gb");
        if (profile.vram_gb > max_vram) {
            return .{
                .matched = false,
                .specificity_score = 0,
                .mismatch_reason = "vram_gb above max_vram_gb",
            };
        }
        score += 60;
    }

    // 11. `min_gpu_cores`
    if (spec.min_gpu_cores) |min_cores| {
        if (profile.gpu_cores == 0) return reject("gpu_cores unknown", "min_gpu_cores");
        if (profile.gpu_cores < min_cores) {
            return .{
                .matched = false,
                .specificity_score = 0,
                .mismatch_reason = "gpu_cores below min_gpu_cores",
            };
        }
        score += 60;
    }

    // 12. `unified_memory`
    if (spec.unified_memory) |want_um| {
        if (!profile.unified_memory and profile.provenance.unified_memory == .missing)
            return reject("unified_memory unknown", null);
        if (profile.unified_memory != want_um) {
            return .{
                .matched = false,
                .specificity_score = 0,
                .mismatch_reason = "unified_memory mismatch",
            };
        }
        score += 80;
    }

    // 13. `required_features` (ALL must match)
    for (spec.required_features) |feat| {
        if (!profile.hasFeature(feat)) {
            return .{
                .matched = false,
                .specificity_score = 0,
                .mismatch_reason = "missing required feature",
                .mismatch_detail = feat,
            };
        }
        score += 120;
    }

    // 14. `required_tags` (ALL must match)
    for (spec.required_tags) |tag| {
        if (!profile.hasTag(tag)) {
            return .{
                .matched = false,
                .specificity_score = 0,
                .mismatch_reason = "missing required tag",
                .mismatch_detail = tag,
            };
        }
        score += 150;
    }

    return .{
        .matched = true,
        .specificity_score = score,
        .mismatch_reason = null,
        .mismatch_detail = null,
    };
}

/// Returns the index of the highest-specificity matching `TargetSpec` (first wins on equal score),
/// or `null` if none match.
pub fn selectBestTarget(profile: *const DeviceProfile, specs: []const TargetSpec) ?usize {
    var best_idx: ?usize = null;
    var best_score: u32 = 0;
    for (specs, 0..) |*spec, idx| {
        const res = match(profile, spec);
        if (!res.matched) continue;
        if (best_idx == null or res.specificity_score > best_score) {
            best_idx = idx;
            best_score = res.specificity_score;
        }
    }
    return best_idx;
}

// ── Recipe TargetSpec YAML Parser ────────────────────────────────────────────

const TargetListField = enum {
    none,
    devices_any,
    endpoints_any,
    required_features,
    required_tags,
};

fn appendTargetList(allocator: Allocator, field: *[]const []const u8, item: []const u8) !void {
    const dup = try prof.dupStr(allocator, item);
    errdefer prof.freeStr(allocator, dup);
    const next = try allocator.alloc([]const u8, field.len + 1);
    if (field.len > 0) {
        @memcpy(next[0..field.len], field.*);
        allocator.free(field.*);
    }
    next[field.len] = dup;
    field.* = next;
}

fn setOptStr(allocator: Allocator, slot: *?[]const u8, val: []const u8) !void {
    if (slot.* != null or val.len == 0) return yaml.YamlError.InvalidValue;
    slot.* = try prof.dupStr(allocator, val);
}

/// Parses a `TargetSpec` from either:
/// - a full `quickpack` recipe YAML (extracting its `target:` or `match:` section), OR
/// - a standalone target-predicate YAML document.
pub fn parseTargetSpecFromYaml(allocator: Allocator, yaml_text: []const u8) yaml.YamlError!TargetSpec {
    var spec: TargetSpec = .{};
    errdefer spec.deinit(allocator);

    const body = yaml.stripBom(yaml_text);

    // First scan to detect whether the document has a top-level `target:` or `match:` block.
    var has_target_section = false;
    {
        var scan_it = std.mem.splitScalar(u8, body, '\n');
        while (scan_it.next()) |raw_line| {
            const clean = yaml.stripComment(raw_line);
            const trimmed = std.mem.trim(u8, clean, " \t\r");
            if (trimmed.len == 0) continue;
            const ind = try yaml.leadingIndent(clean);
            if (ind == 0) {
                if (yaml.findKeyColon(trimmed)) |cidx| {
                    const k = std.mem.trim(u8, trimmed[0..cidx], " \t");
                    const v = std.mem.trim(u8, trimmed[cidx + 1 ..], " \t");
                    if ((std.mem.eql(u8, k, "target") or std.mem.eql(u8, k, "match")) and v.len == 0) {
                        if (has_target_section) return yaml.YamlError.InvalidValue;
                        has_target_section = true;
                    }
                }
            }
        }
    }

    var in_target = !has_target_section;
    var target_indent: ?usize = if (has_target_section) null else 0;
    var list_field: TargetListField = .none;
    var list_indent: usize = 0;

    var line_it = std.mem.splitScalar(u8, body, '\n');
    while (line_it.next()) |raw_line| {
        const clean = yaml.stripComment(raw_line);
        const trimmed = std.mem.trim(u8, clean, " \t\r");
        if (trimmed.len == 0) continue;
        if (std.mem.eql(u8, trimmed, "---") or std.mem.eql(u8, trimmed, "...")) continue;

        const indent = try yaml.leadingIndent(clean);

        if (has_target_section) {
            if (!in_target) {
                if (indent == 0) {
                    if (yaml.findKeyColon(trimmed)) |cidx| {
                        const k = std.mem.trim(u8, trimmed[0..cidx], " \t");
                        const v = std.mem.trim(u8, trimmed[cidx + 1 ..], " \t");
                        if ((std.mem.eql(u8, k, "target") or std.mem.eql(u8, k, "match")) and v.len == 0) {
                            in_target = true;
                            target_indent = null;
                            list_field = .none;
                        }
                    }
                }
                continue;
            }
            // Leaving `target:` block when indentation drops back to 0.
            if (indent == 0) {
                break;
            }
            if (target_indent == null) {
                target_indent = indent;
            }
        }

        const expected_indent = target_indent orelse 0;

        if (list_field != .none) {
            const is_seq_item = std.mem.startsWith(u8, trimmed, "- ") or std.mem.eql(u8, trimmed, "-");
            if (indent < list_indent or (indent == list_indent and !is_seq_item)) {
                list_field = .none;
            }
        }

        if (list_field != .none) {
            if (!std.mem.startsWith(u8, trimmed, "-")) return yaml.YamlError.InvalidYaml;
            const item_raw = std.mem.trim(u8, trimmed[1..], " \t");
            const item = try yaml.unquoteScalarAlloc(allocator, item_raw);
            defer allocator.free(item);
            switch (list_field) {
                .devices_any => try appendTargetList(allocator, &spec.devices_any, item),
                .endpoints_any => try appendTargetList(allocator, &spec.endpoints_any, item),
                .required_features => try appendTargetList(allocator, &spec.required_features, item),
                .required_tags => try appendTargetList(allocator, &spec.required_tags, item),
                .none => unreachable,
            }
            continue;
        }

        if (indent != expected_indent) {
            return yaml.YamlError.InvalidYaml;
        }

        const colon = yaml.findKeyColon(trimmed) orelse return yaml.YamlError.InvalidYaml;
        const key_raw = std.mem.trim(u8, trimmed[0..colon], " \t");
        const val_raw = std.mem.trim(u8, trimmed[colon + 1 ..], " \t");
        const key = try yaml.unquoteScalarAlloc(allocator, key_raw);
        defer allocator.free(key);

        if (std.mem.eql(u8, key, "runtime_abi") or std.mem.eql(u8, key, "driver_version") or std.mem.eql(u8, key, "min_driver_version")) {
            const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            if (u.len == 0) return yaml.YamlError.InvalidValue;
            const slot = if (std.mem.eql(u8, key, "runtime_abi")) &spec.runtime_abi else if (std.mem.eql(u8, key, "driver_version")) &spec.driver_version else &spec.min_driver_version;
            if (slot.* != null) return yaml.YamlError.InvalidValue;
            try setOptStr(allocator, slot, u);
        } else if (std.mem.eql(u8, key, "device_id")) {
            const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            try setOptStr(allocator, &spec.device_id, u);
        } else if (std.mem.eql(u8, key, "chip")) {
            const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            try setOptStr(allocator, &spec.chip, u);
        } else if (std.mem.eql(u8, key, "devices") or std.mem.eql(u8, key, "devices_any")) {
            if (val_raw.len == 0) {
                list_field = .devices_any;
                list_indent = indent;
            } else if (val_raw[0] == '[') {
                const items = try yaml.parseFlowListAlloc(allocator, val_raw);
                defer prof.freeStrList(allocator, items);
                for (items) |it| try appendTargetList(allocator, &spec.devices_any, it);
            } else {
                const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
                defer allocator.free(u);
                try appendTargetList(allocator, &spec.devices_any, u);
            }
        } else if (std.mem.eql(u8, key, "vendor")) {
            const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            if (spec.vendor != null) return yaml.YamlError.InvalidValue;
            spec.vendor = Vendor.parse(u) orelse return yaml.YamlError.InvalidValue;
        } else if (std.mem.eql(u8, key, "arch")) {
            const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            if (spec.arch != null) return yaml.YamlError.InvalidValue;
            spec.arch = Arch.parse(u) orelse return yaml.YamlError.InvalidValue;
        } else if (std.mem.eql(u8, key, "os")) {
            const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            if (spec.os != null) return yaml.YamlError.InvalidValue;
            spec.os = Os.parse(u) orelse return yaml.YamlError.InvalidValue;
        } else if (std.mem.eql(u8, key, "endpoint")) {
            const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            try setOptStr(allocator, &spec.endpoint, u);
        } else if (std.mem.eql(u8, key, "endpoints") or std.mem.eql(u8, key, "endpoints_any")) {
            if (val_raw.len == 0) {
                list_field = .endpoints_any;
                list_indent = indent;
            } else if (val_raw[0] == '[') {
                const items = try yaml.parseFlowListAlloc(allocator, val_raw);
                defer prof.freeStrList(allocator, items);
                for (items) |it| try appendTargetList(allocator, &spec.endpoints_any, it);
            } else {
                const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
                defer allocator.free(u);
                try appendTargetList(allocator, &spec.endpoints_any, u);
            }
        } else if (std.mem.eql(u8, key, "gpu_family")) {
            const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            try setOptStr(allocator, &spec.gpu_family, u);
        } else if (std.mem.eql(u8, key, "min_vram_gb") or std.mem.eql(u8, key, "min_memory_gib")) {
            if (spec.min_vram_gb != null) return yaml.YamlError.InvalidValue;
            spec.min_vram_gb = try yaml.parseU32Scalar(val_raw);
        } else if (std.mem.eql(u8, key, "max_vram_gb") or std.mem.eql(u8, key, "max_memory_gib")) {
            if (spec.max_vram_gb != null) return yaml.YamlError.InvalidValue;
            spec.max_vram_gb = try yaml.parseU32Scalar(val_raw);
        } else if (std.mem.eql(u8, key, "min_gpu_cores")) {
            if (spec.min_gpu_cores != null) return yaml.YamlError.InvalidValue;
            spec.min_gpu_cores = try yaml.parseU32Scalar(val_raw);
        } else if (std.mem.eql(u8, key, "unified_memory")) {
            if (spec.unified_memory != null) return yaml.YamlError.InvalidValue;
            spec.unified_memory = try yaml.parseBoolScalar(val_raw);
        } else if (std.mem.eql(u8, key, "required_features") or std.mem.eql(u8, key, "features")) {
            if (val_raw.len == 0) {
                list_field = .required_features;
                list_indent = indent;
            } else if (val_raw[0] == '[') {
                const items = try yaml.parseFlowListAlloc(allocator, val_raw);
                defer prof.freeStrList(allocator, items);
                for (items) |it| try appendTargetList(allocator, &spec.required_features, it);
            } else {
                const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
                defer allocator.free(u);
                try appendTargetList(allocator, &spec.required_features, u);
            }
        } else if (std.mem.eql(u8, key, "required_tags") or std.mem.eql(u8, key, "tags")) {
            if (val_raw.len == 0) {
                list_field = .required_tags;
                list_indent = indent;
            } else if (val_raw[0] == '[') {
                const items = try yaml.parseFlowListAlloc(allocator, val_raw);
                defer prof.freeStrList(allocator, items);
                for (items) |it| try appendTargetList(allocator, &spec.required_tags, it);
            } else {
                const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
                defer allocator.free(u);
                try appendTargetList(allocator, &spec.required_tags, u);
            }
        } else return yaml.YamlError.InvalidValue;
    }

    if (has_target_section and target_indent == null) return yaml.YamlError.InvalidValue;
    return spec;
}
