//! YAML & JSON serialization, parsing, and declared-over-probed overlay merge for `quickdevice`.
//!
//! Format: clean whitespace-indented YAML consistent with `quickpack.yaml`:
//! - Full-line and trailing `#` comments (outside quotes)
//! - Block lists (`- item`) and inline flow lists (`[a, b, "c"]`)
//! - Nested `overrides:` map (`key: value`) and optional top-level `device:` wrapper
//! - Explicit `ProfileOverlay` for deterministic merging of `~/.quickdevice/device.yaml`
//!   and `./quickdevice.yaml` over probed hardware defaults
//! - RFC 8259 JSON emitter (`toJson`)

const std = @import("std");
const prof = @import("profile.zig");

const Allocator = std.mem.Allocator;
const DeviceProfile = prof.DeviceProfile;
const KeyValue = prof.KeyValue;
const Vendor = prof.Vendor;
const Arch = prof.Arch;
const Os = prof.Os;

pub const YamlError = error{
    InvalidYaml,
    TabInIndentation,
    InvalidValue,
    UnterminatedString,
    OutOfMemory,
};

/// Explicit overlay parsed from a user-declared `quickdevice.yaml` / `~/.quickdevice/device.yaml`.
/// Every field tracks whether it was explicitly declared so `mergeDeclared` knows whether to
/// override the probed baseline (including explicit `false` or `0` or empty lists).
pub const ProfileOverlay = struct {
    schema_version: ?u32 = null,
    name: ?[]const u8 = null,
    device_id: ?[]const u8 = null,
    chip: ?[]const u8 = null,
    vendor: ?Vendor = null,
    arch: ?Arch = null,
    os: ?Os = null,
    gpu_family: ?[]const u8 = null,
    gpu_cores: ?u32 = null,
    cpu_cores: ?u32 = null,
    vram_gb: ?u32 = null,
    unified_memory: ?bool = null,
    memory_bandwidth_gbs: ?u32 = null,
    shared_mem_kb: ?u32 = null,
    max_threads_per_group: ?u32 = null,
    runtime_abi: ?[]const u8 = null,
    driver_version: ?[]const u8 = null,
    os_version: ?[]const u8 = null,

    endpoints_set: bool = false,
    endpoints: []const []const u8 = &.{},
    add_endpoints: []const []const u8 = &.{},

    features_set: bool = false,
    features: []const []const u8 = &.{},
    add_features: []const []const u8 = &.{},

    tags_set: bool = false,
    tags: []const []const u8 = &.{},
    add_tags: []const []const u8 = &.{},

    overrides_set: bool = false,
    overrides: []const KeyValue = &.{},

    pub fn deinit(self: *ProfileOverlay, allocator: Allocator) void {
        if (self.name) |s| prof.freeStr(allocator, s);
        if (self.device_id) |s| prof.freeStr(allocator, s);
        if (self.chip) |s| prof.freeStr(allocator, s);
        if (self.gpu_family) |s| prof.freeStr(allocator, s);
        if (self.runtime_abi) |s| prof.freeStr(allocator, s);
        if (self.driver_version) |s| prof.freeStr(allocator, s);
        if (self.os_version) |s| prof.freeStr(allocator, s);
        prof.freeStrList(allocator, self.endpoints);
        prof.freeStrList(allocator, self.add_endpoints);
        prof.freeStrList(allocator, self.features);
        prof.freeStrList(allocator, self.add_features);
        prof.freeStrList(allocator, self.tags);
        prof.freeStrList(allocator, self.add_tags);
        prof.freeKvList(allocator, self.overrides);
        self.* = .{};
    }
};

// ── Shared YAML Scalar / Line Helpers (reused by `matcher.zig`) ──────────────

pub fn stripBom(input: []const u8) []const u8 {
    if (input.len >= 3 and input[0] == 0xEF and input[1] == 0xBB and input[2] == 0xBF) {
        return input[3..];
    }
    return input;
}

/// Counts leading spaces; rejects tabs in indentation.
pub fn leadingIndent(line: []const u8) YamlError!usize {
    var n: usize = 0;
    while (n < line.len) : (n += 1) {
        if (line[n] == ' ') continue;
        if (line[n] == '\t') return YamlError.TabInIndentation;
        break;
    }
    return n;
}

/// Strips trailing `# ...` comment outside single/double quotes (YAML 1.2 whitespace rule).
pub fn stripComment(line: []const u8) []const u8 {
    var in_single = false;
    var in_double = false;
    var escaped = false;
    for (line, 0..) |ch, idx| {
        if (escaped) {
            escaped = false;
            continue;
        }
        if (in_double) {
            if (ch == '\\') {
                escaped = true;
            } else if (ch == '"') {
                in_double = false;
            }
            continue;
        }
        if (in_single) {
            if (ch == '\'') {
                if (idx + 1 < line.len and line[idx + 1] == '\'') {
                    escaped = true;
                } else {
                    in_single = false;
                }
            }
            continue;
        }
        if (ch == '"') {
            in_double = true;
        } else if (ch == '\'') {
            in_single = true;
        } else if (ch == '#' and (idx == 0 or line[idx - 1] == ' ' or line[idx - 1] == '\t')) {
            return std.mem.trimEnd(u8, line[0..idx], " \t\r");
        }
    }
    return std.mem.trimEnd(u8, line, " \t\r");
}

/// Finds the first unquoted `:` that separates a YAML mapping key from its value.
pub fn findKeyColon(trimmed: []const u8) ?usize {
    var in_single = false;
    var in_double = false;
    var escaped = false;
    for (trimmed, 0..) |ch, idx| {
        if (escaped) {
            escaped = false;
            continue;
        }
        if (in_double) {
            if (ch == '\\') {
                escaped = true;
            } else if (ch == '"') {
                in_double = false;
            }
            continue;
        }
        if (in_single) {
            if (ch == '\'') in_single = false;
            continue;
        }
        if (ch == '"') {
            in_double = true;
        } else if (ch == '\'') {
            in_single = true;
        } else if (ch == ':') {
            if (idx + 1 == trimmed.len or trimmed[idx + 1] == ' ' or trimmed[idx + 1] == '\t') {
                return idx;
            }
        }
    }
    return null;
}

/// Unquotes a YAML scalar (double-quoted, single-quoted, or bare) into a freshly allocated slice.
pub fn unquoteScalarAlloc(allocator: Allocator, raw: []const u8) YamlError![]u8 {
    const s = std.mem.trim(u8, raw, " \t\r");
    if (s.len == 0) return allocator.dupe(u8, "");

    if (s[0] == '"') {
        if (s.len < 2 or s[s.len - 1] != '"') return YamlError.UnterminatedString;
        var out: std.ArrayListUnmanaged(u8) = .empty;
        errdefer out.deinit(allocator);
        var idx: usize = 1;
        while (idx + 1 < s.len) : (idx += 1) {
            const ch = s[idx];
            if (ch == '\\' and idx + 2 < s.len) {
                idx += 1;
                const esc = s[idx];
                switch (esc) {
                    'n' => try out.append(allocator, '\n'),
                    'r' => try out.append(allocator, '\r'),
                    't' => try out.append(allocator, '\t'),
                    '\\' => try out.append(allocator, '\\'),
                    '"' => try out.append(allocator, '"'),
                    '/' => try out.append(allocator, '/'),
                    else => {
                        try out.append(allocator, '\\');
                        try out.append(allocator, esc);
                    },
                }
            } else {
                try out.append(allocator, ch);
            }
        }
        return out.toOwnedSlice(allocator);
    }

    if (s[0] == '\'') {
        if (s.len < 2 or s[s.len - 1] != '\'') return YamlError.UnterminatedString;
        var out: std.ArrayListUnmanaged(u8) = .empty;
        errdefer out.deinit(allocator);
        var idx: usize = 1;
        while (idx + 1 < s.len) : (idx += 1) {
            if (s[idx] == '\'' and idx + 2 < s.len and s[idx + 1] == '\'') {
                try out.append(allocator, '\'');
                idx += 1;
            } else {
                try out.append(allocator, s[idx]);
            }
        }
        return out.toOwnedSlice(allocator);
    }

    return allocator.dupe(u8, s);
}

/// Parses an inline YAML flow list `[a, "b", 'c']` into freshly allocated strings.
pub fn parseFlowListAlloc(allocator: Allocator, raw: []const u8) YamlError![]const []const u8 {
    const s = std.mem.trim(u8, raw, " \t\r");
    if (s.len < 2 or s[0] != '[' or s[s.len - 1] != ']') return YamlError.InvalidYaml;
    const inner = std.mem.trim(u8, s[1 .. s.len - 1], " \t\r");
    if (inner.len == 0) return &.{};

    var list: std.ArrayListUnmanaged([]const u8) = .empty;
    errdefer {
        for (list.items) |it| prof.freeStr(allocator, it);
        list.deinit(allocator);
    }

    var start: usize = 0;
    var in_single = false;
    var in_double = false;
    var escaped = false;
    var idx: usize = 0;
    while (idx <= inner.len) : (idx += 1) {
        const at_end = (idx == inner.len);
        const ch: u8 = if (at_end) ',' else inner[idx];
        if (!at_end) {
            if (escaped) {
                escaped = false;
                continue;
            }
            if (in_double) {
                if (ch == '\\') {
                    escaped = true;
                } else if (ch == '"') {
                    in_double = false;
                }
                continue;
            }
            if (in_single) {
                if (ch == '\'') in_single = false;
                continue;
            }
            if (ch == '"') {
                in_double = true;
                continue;
            }
            if (ch == '\'') {
                in_single = true;
                continue;
            }
        }
        if (ch == ',') {
            const elem_raw = std.mem.trim(u8, inner[start..idx], " \t\r");
            if (elem_raw.len > 0) {
                const unq = try unquoteScalarAlloc(allocator, elem_raw);
                errdefer allocator.free(unq);
                try list.append(allocator, unq);
            }
            start = idx + 1;
        }
    }
    if (in_single or in_double) return YamlError.UnterminatedString;
    if (list.items.len == 0) {
        list.deinit(allocator);
        return &.{};
    }
    return list.toOwnedSlice(allocator);
}

pub fn parseBoolScalar(raw: []const u8) YamlError!bool {
    const s = std.mem.trim(u8, raw, " \t\r");
    if (std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "yes") or std.mem.eql(u8, s, "1")) {
        return true;
    }
    if (std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "no") or std.mem.eql(u8, s, "0")) {
        return false;
    }
    return YamlError.InvalidValue;
}

pub fn parseU32Scalar(raw: []const u8) YamlError!u32 {
    const s = std.mem.trim(u8, raw, " \t\r");
    return std.fmt.parseInt(u32, s, 10) catch return YamlError.InvalidValue;
}

// ── Profile & Overlay Parsing ────────────────────────────────────────────────

const Section = enum {
    none,
    endpoints,
    add_endpoints,
    features,
    add_features,
    tags,
    add_tags,
    overrides,
};

fn appendToListField(
    allocator: Allocator,
    field: *[]const []const u8,
    item: []const u8,
) !void {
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

fn appendKvField(
    allocator: Allocator,
    field: *[]const KeyValue,
    key: []const u8,
    val: []const u8,
) !void {
    for (field.*) |kv| {
        if (std.mem.eql(u8, kv.key, key)) return YamlError.InvalidValue;
    }
    const k_dup = try prof.dupStr(allocator, key);
    errdefer prof.freeStr(allocator, k_dup);
    const v_dup = try prof.dupStr(allocator, val);
    errdefer prof.freeStr(allocator, v_dup);
    const next = try allocator.alloc(KeyValue, field.len + 1);
    if (field.len > 0) {
        @memcpy(next[0..field.len], field.*);
        allocator.free(field.*);
    }
    next[field.len] = .{ .key = k_dup, .value = v_dup };
    field.* = next;
}

fn setOptionalStr(allocator: Allocator, slot: *?[]const u8, val: []const u8) !void {
    const dup = try prof.dupStr(allocator, val);
    if (slot.*) |old| prof.freeStr(allocator, old);
    slot.* = dup;
}

/// Parses a `quickdevice.yaml` document into a `ProfileOverlay` (preserving explicit-vs-omitted fields).
pub fn parseOverlayYaml(allocator: Allocator, text: []const u8) YamlError!ProfileOverlay {
    var ov: ProfileOverlay = .{};
    errdefer ov.deinit(allocator);

    const body = stripBom(text);
    var section: Section = .none;
    var section_indent: usize = 0;
    var base_indent: ?usize = null;
    var inside_device_wrapper = false;

    var line_it = std.mem.splitScalar(u8, body, '\n');
    while (line_it.next()) |raw_line| {
        const clean = stripComment(raw_line);
        const trimmed = std.mem.trim(u8, clean, " \t\r");
        if (trimmed.len == 0) continue;
        if (std.mem.eql(u8, trimmed, "---") or std.mem.eql(u8, trimmed, "...")) continue;

        const indent = try leadingIndent(clean);

        // Optional top-level `device:` wrapper support.
        if (base_indent == null and !inside_device_wrapper and indent == 0) {
            if (findKeyColon(trimmed)) |cidx| {
                const k = std.mem.trim(u8, trimmed[0..cidx], " \t");
                const v = std.mem.trim(u8, trimmed[cidx + 1 ..], " \t");
                if (std.mem.eql(u8, k, "device") and v.len == 0) {
                    inside_device_wrapper = true;
                    continue;
                }
            }
        }

        if (base_indent == null) {
            base_indent = indent;
        }
        const root_indent = base_indent.?;

        // If we dropped back to root_indent (and it isn't a same-indent sequence item), exit section.
        if (section != .none) {
            const is_seq_item = std.mem.startsWith(u8, trimmed, "- ") or std.mem.eql(u8, trimmed, "-");
            if (section == .overrides) {
                if (indent <= section_indent) section = .none;
            } else {
                if (indent < section_indent or (indent == section_indent and !is_seq_item)) {
                    section = .none;
                }
            }
        }

        if (section != .none) {
            switch (section) {
                .endpoints, .add_endpoints, .features, .add_features, .tags, .add_tags => {
                    if (!std.mem.startsWith(u8, trimmed, "-")) return YamlError.InvalidYaml;
                    const item_raw = std.mem.trim(u8, trimmed[1..], " \t");
                    const item = try unquoteScalarAlloc(allocator, item_raw);
                    defer allocator.free(item);
                    switch (section) {
                        .endpoints => try appendToListField(allocator, &ov.endpoints, item),
                        .add_endpoints => try appendToListField(allocator, &ov.add_endpoints, item),
                        .features => try appendToListField(allocator, &ov.features, item),
                        .add_features => try appendToListField(allocator, &ov.add_features, item),
                        .tags => try appendToListField(allocator, &ov.tags, item),
                        .add_tags => try appendToListField(allocator, &ov.add_tags, item),
                        else => unreachable,
                    }
                    continue;
                },
                .overrides => {
                    const cidx = findKeyColon(trimmed) orelse return YamlError.InvalidYaml;
                    const k_raw = std.mem.trim(u8, trimmed[0..cidx], " \t");
                    const v_raw = std.mem.trim(u8, trimmed[cidx + 1 ..], " \t");
                    const k_unq = try unquoteScalarAlloc(allocator, k_raw);
                    defer allocator.free(k_unq);
                    const v_unq = try unquoteScalarAlloc(allocator, v_raw);
                    defer allocator.free(v_unq);
                    try appendKvField(allocator, &ov.overrides, k_unq, v_unq);
                    continue;
                },
                .none => unreachable,
            }
        }

        if (indent != root_indent) return YamlError.InvalidYaml;

        const colon = findKeyColon(trimmed) orelse return YamlError.InvalidYaml;
        const key_raw = std.mem.trim(u8, trimmed[0..colon], " \t");
        const val_raw = std.mem.trim(u8, trimmed[colon + 1 ..], " \t");
        const key = try unquoteScalarAlloc(allocator, key_raw);
        defer allocator.free(key);

        inline for (@typeInfo(prof.Provenance).@"struct".field_names) |field| {
            if (std.mem.eql(u8, key, field) and @field(ov, field) != null)
                return YamlError.InvalidValue;
        }
        if (std.mem.eql(u8, key, "schema_version")) {
            if (ov.schema_version != null) return YamlError.InvalidValue;
            ov.schema_version = try parseU32Scalar(val_raw);
            if (ov.schema_version.? != prof.CURRENT_SCHEMA_VERSION) return YamlError.InvalidValue;
        } else if (std.mem.eql(u8, key, "name")) {
            const u = try unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            try setOptionalStr(allocator, &ov.name, u);
        } else if (std.mem.eql(u8, key, "device_id")) {
            const u = try unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            try setOptionalStr(allocator, &ov.device_id, u);
        } else if (std.mem.eql(u8, key, "chip")) {
            const u = try unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            try setOptionalStr(allocator, &ov.chip, u);
        } else if (std.mem.eql(u8, key, "vendor")) {
            const u = try unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            ov.vendor = Vendor.parse(u) orelse return YamlError.InvalidValue;
        } else if (std.mem.eql(u8, key, "arch")) {
            const u = try unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            ov.arch = Arch.parse(u) orelse return YamlError.InvalidValue;
        } else if (std.mem.eql(u8, key, "os")) {
            const u = try unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            ov.os = Os.parse(u) orelse return YamlError.InvalidValue;
        } else if (std.mem.eql(u8, key, "gpu_family")) {
            const u = try unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            try setOptionalStr(allocator, &ov.gpu_family, u);
        } else if (std.mem.eql(u8, key, "gpu_cores")) {
            ov.gpu_cores = try parseU32Scalar(val_raw);
        } else if (std.mem.eql(u8, key, "cpu_cores")) {
            ov.cpu_cores = try parseU32Scalar(val_raw);
        } else if (std.mem.eql(u8, key, "vram_gb")) {
            ov.vram_gb = try parseU32Scalar(val_raw);
        } else if (std.mem.eql(u8, key, "unified_memory")) {
            ov.unified_memory = try parseBoolScalar(val_raw);
        } else if (std.mem.eql(u8, key, "memory_bandwidth_gbs")) {
            ov.memory_bandwidth_gbs = try parseU32Scalar(val_raw);
        } else if (std.mem.eql(u8, key, "shared_mem_kb")) {
            ov.shared_mem_kb = try parseU32Scalar(val_raw);
        } else if (std.mem.eql(u8, key, "max_threads_per_group")) {
            ov.max_threads_per_group = try parseU32Scalar(val_raw);
        } else if (std.mem.eql(u8, key, "runtime_abi")) {
            const u = try unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            try setOptionalStr(allocator, &ov.runtime_abi, u);
        } else if (std.mem.eql(u8, key, "driver_version")) {
            const u = try unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            try setOptionalStr(allocator, &ov.driver_version, u);
        } else if (std.mem.eql(u8, key, "os_version")) {
            const u = try unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            try setOptionalStr(allocator, &ov.os_version, u);
        } else if (std.mem.eql(u8, key, "endpoints")) {
            ov.endpoints_set = true;
            prof.freeStrList(allocator, ov.endpoints);
            ov.endpoints = &.{};
            if (val_raw.len == 0) {
                section = .endpoints;
                section_indent = indent;
            } else if (val_raw[0] == '[') {
                ov.endpoints = try parseFlowListAlloc(allocator, val_raw);
            } else {
                const u = try unquoteScalarAlloc(allocator, val_raw);
                defer allocator.free(u);
                try appendToListField(allocator, &ov.endpoints, u);
            }
        } else if (std.mem.eql(u8, key, "add_endpoints")) {
            if (val_raw.len == 0) {
                section = .add_endpoints;
                section_indent = indent;
            } else if (val_raw[0] == '[') {
                const items = try parseFlowListAlloc(allocator, val_raw);
                defer prof.freeStrList(allocator, items);
                for (items) |it| try appendToListField(allocator, &ov.add_endpoints, it);
            } else {
                const u = try unquoteScalarAlloc(allocator, val_raw);
                defer allocator.free(u);
                try appendToListField(allocator, &ov.add_endpoints, u);
            }
        } else if (std.mem.eql(u8, key, "features")) {
            ov.features_set = true;
            prof.freeStrList(allocator, ov.features);
            ov.features = &.{};
            if (val_raw.len == 0) {
                section = .features;
                section_indent = indent;
            } else if (val_raw[0] == '[') {
                ov.features = try parseFlowListAlloc(allocator, val_raw);
            } else {
                const u = try unquoteScalarAlloc(allocator, val_raw);
                defer allocator.free(u);
                try appendToListField(allocator, &ov.features, u);
            }
        } else if (std.mem.eql(u8, key, "add_features")) {
            if (val_raw.len == 0) {
                section = .add_features;
                section_indent = indent;
            } else if (val_raw[0] == '[') {
                const items = try parseFlowListAlloc(allocator, val_raw);
                defer prof.freeStrList(allocator, items);
                for (items) |it| try appendToListField(allocator, &ov.add_features, it);
            } else {
                const u = try unquoteScalarAlloc(allocator, val_raw);
                defer allocator.free(u);
                try appendToListField(allocator, &ov.add_features, u);
            }
        } else if (std.mem.eql(u8, key, "tags")) {
            ov.tags_set = true;
            prof.freeStrList(allocator, ov.tags);
            ov.tags = &.{};
            if (val_raw.len == 0) {
                section = .tags;
                section_indent = indent;
            } else if (val_raw[0] == '[') {
                ov.tags = try parseFlowListAlloc(allocator, val_raw);
            } else {
                const u = try unquoteScalarAlloc(allocator, val_raw);
                defer allocator.free(u);
                try appendToListField(allocator, &ov.tags, u);
            }
        } else if (std.mem.eql(u8, key, "add_tags")) {
            if (val_raw.len == 0) {
                section = .add_tags;
                section_indent = indent;
            } else if (val_raw[0] == '[') {
                const items = try parseFlowListAlloc(allocator, val_raw);
                defer prof.freeStrList(allocator, items);
                for (items) |it| try appendToListField(allocator, &ov.add_tags, it);
            } else {
                const u = try unquoteScalarAlloc(allocator, val_raw);
                defer allocator.free(u);
                try appendToListField(allocator, &ov.add_tags, u);
            }
        } else if (std.mem.eql(u8, key, "overrides")) {
            ov.overrides_set = true;
            if (val_raw.len == 0) {
                section = .overrides;
                section_indent = indent;
            } else if (std.mem.eql(u8, val_raw, "{}")) {
                // Explicit empty map.
            } else {
                return YamlError.InvalidYaml;
            }
        } else {
            // Forward-compatible: ignore unknown scalar/section keys only if scalar;
            // reject malformed syntax via colon check above.
        }
    }

    return ov;
}

/// Parses a standalone `quickdevice.yaml` document directly into a `DeviceProfile`.
pub fn parseProfileYaml(allocator: Allocator, text: []const u8) YamlError!DeviceProfile {
    var ov = try parseOverlayYaml(allocator, text);
    defer ov.deinit(allocator);
    const empty_base: DeviceProfile = .{};
    return mergeDeclared(allocator, &empty_base, &ov);
}

/// Merges a user-declared `ProfileOverlay` on top of a `probed` baseline.
/// User-declared fields always win; additive lists (`add_features`, `add_tags`, `add_endpoints`)
/// and `overrides` keys merge cleanly without dropping untouched baseline fields.
pub fn mergeDeclared(
    allocator: Allocator,
    probed: *const DeviceProfile,
    declared: *const ProfileOverlay,
) !DeviceProfile {
    return mergeFrom(allocator, probed, declared, .declared);
}

pub fn mergeFrom(allocator: Allocator, probed: *const DeviceProfile, declared: *const ProfileOverlay, source: prof.Origin) !DeviceProfile {
    if (probed.schema_version != prof.CURRENT_SCHEMA_VERSION or (declared.schema_version orelse probed.schema_version) != prof.CURRENT_SCHEMA_VERSION) return YamlError.InvalidValue;
    var merged = try probed.clone(allocator);
    merged.source = source;
    defer merged.source = .declared;
    errdefer merged.deinit(allocator);

    if (declared.schema_version) |v| merged.schema_version = v;
    inline for (@typeInfo(prof.Provenance).@"struct".field_names) |field| {
        if (@field(declared, field) != null) @field(merged.provenance, field) = source;
    }
    if (declared.runtime_abi) |v| {
        const dup = try prof.dupStr(allocator, v);
        prof.freeStr(allocator, merged.runtime_abi);
        merged.runtime_abi = dup;
    }
    if (declared.name) |v| try merged.setName(allocator, v);
    if (declared.device_id) |v| try merged.setDeviceId(allocator, v);
    if (declared.chip) |v| try merged.setChip(allocator, v);
    if (declared.vendor) |v| merged.vendor = v;
    if (declared.arch) |v| merged.arch = v;
    if (declared.os) |v| merged.os = v;
    if (declared.gpu_family) |v| try merged.setGpuFamily(allocator, v);
    if (declared.gpu_cores) |v| merged.gpu_cores = v;
    if (declared.cpu_cores) |v| merged.cpu_cores = v;
    if (declared.vram_gb) |v| merged.vram_gb = v;
    if (declared.unified_memory) |v| merged.unified_memory = v;
    if (declared.memory_bandwidth_gbs) |v| merged.memory_bandwidth_gbs = v;
    if (declared.shared_mem_kb) |v| merged.shared_mem_kb = v;
    if (declared.max_threads_per_group) |v| merged.max_threads_per_group = v;
    if (declared.driver_version) |v| try merged.setDriverVersion(allocator, v);
    if (declared.os_version) |v| try merged.setOsVersion(allocator, v);

    if (declared.endpoints_set) {
        try merged.replaceEndpoints(allocator, &.{});
        for (declared.endpoints) |ep| try merged.addEndpoint(allocator, ep);
    }
    for (declared.add_endpoints) |ep| try merged.addEndpoint(allocator, ep);

    if (declared.features_set) {
        try merged.replaceFeatures(allocator, &.{});
        for (declared.features) |f| try merged.addFeature(allocator, f);
    }
    for (declared.add_features) |f| try merged.addFeature(allocator, f);

    if (declared.tags_set) {
        try merged.replaceTags(allocator, &.{});
        for (declared.tags) |t| try merged.addTag(allocator, t);
    }
    for (declared.add_tags) |t| try merged.addTag(allocator, t);

    for (declared.overrides) |kv| {
        try merged.setOverride(allocator, kv.key, kv.value);
    }

    if (merged.name.len > 0 or merged.device_id.len > 0 or merged.chip.len > 0) {
        try merged.normalizeIdentity(allocator);
    }
    return merged;
}

/// Convenience wrapper: parses `overlay_yaml` and overlays it onto `probed`.
pub fn mergeDeclaredYaml(
    allocator: Allocator,
    probed: *const DeviceProfile,
    overlay_yaml: []const u8,
) YamlError!DeviceProfile {
    var ov = try parseOverlayYaml(allocator, overlay_yaml);
    defer ov.deinit(allocator);
    return mergeDeclared(allocator, probed, &ov);
}

// ── YAML Emitter ─────────────────────────────────────────────────────────────

fn needsYamlQuoting(s: []const u8) bool {
    if (s.len == 0) return true;
    if (s[0] == ' ' or s[s.len - 1] == ' ') return true;
    if (std.ascii.eqlIgnoreCase(s, "true") or
        std.ascii.eqlIgnoreCase(s, "false") or
        std.ascii.eqlIgnoreCase(s, "null") or
        std.ascii.eqlIgnoreCase(s, "yes") or
        std.ascii.eqlIgnoreCase(s, "no") or
        std.mem.eql(u8, s, "~"))
    {
        return true;
    }
    for (s) |ch| {
        if (ch < 0x20 or ch == '"' or ch == '\'' or ch == ':' or ch == '#' or
            ch == '[' or ch == ']' or ch == '{' or ch == '}' or ch == ',' or
            ch == '&' or ch == '*' or ch == '!' or ch == '|' or ch == '>' or
            ch == '%' or ch == '@' or ch == '`')
        {
            return true;
        }
    }
    return false;
}

pub fn writeYamlString(out: *std.ArrayListUnmanaged(u8), allocator: Allocator, s: []const u8) !void {
    if (!needsYamlQuoting(s)) {
        try out.appendSlice(allocator, s);
        return;
    }
    try out.append(allocator, '"');
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            else => try out.append(allocator, ch),
        }
    }
    try out.append(allocator, '"');
}

fn appendFmt(out: *std.ArrayListUnmanaged(u8), allocator: Allocator, comptime fmt: []const u8, args: anytype) !void {
    const tmp = try std.fmt.allocPrint(allocator, fmt, args);
    defer allocator.free(tmp);
    try out.appendSlice(allocator, tmp);
}

fn writeYamlListField(
    out: *std.ArrayListUnmanaged(u8),
    allocator: Allocator,
    key: []const u8,
    items: []const []const u8,
) !void {
    try out.appendSlice(allocator, key);
    if (items.len == 0) {
        try out.appendSlice(allocator, ": []\n");
        return;
    }
    try out.appendSlice(allocator, ":\n");
    for (items) |it| {
        try out.appendSlice(allocator, "  - ");
        try writeYamlString(out, allocator, it);
        try out.append(allocator, '\n');
    }
}

/// Deterministic `quickdevice.yaml` serializer that round-trips byte-for-byte identically.
pub fn serializeYaml(allocator: Allocator, p: *const DeviceProfile) ![]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(allocator);

    try appendFmt(&out, allocator, "schema_version: {d}\n", .{p.schema_version});

    try out.appendSlice(allocator, "name: ");
    try writeYamlString(&out, allocator, p.name);
    try out.append(allocator, '\n');

    try out.appendSlice(allocator, "device_id: ");
    try writeYamlString(&out, allocator, p.device_id);
    try out.append(allocator, '\n');

    try out.appendSlice(allocator, "chip: ");
    try writeYamlString(&out, allocator, p.chip);
    try out.append(allocator, '\n');

    try appendFmt(&out, allocator, "vendor: {s}\n", .{p.vendor.asString()});
    try appendFmt(&out, allocator, "arch: {s}\n", .{p.arch.asString()});
    try appendFmt(&out, allocator, "os: {s}\n", .{p.os.asString()});

    try out.appendSlice(allocator, "gpu_family: ");
    try writeYamlString(&out, allocator, p.gpu_family);
    try out.append(allocator, '\n');

    try writeYamlListField(&out, allocator, "endpoints", p.endpoints);

    try appendFmt(&out, allocator, "gpu_cores: {d}\n", .{p.gpu_cores});
    try appendFmt(&out, allocator, "cpu_cores: {d}\n", .{p.cpu_cores});
    try appendFmt(&out, allocator, "vram_gb: {d}\n", .{p.vram_gb});
    if (p.unified_memory or p.provenance.unified_memory != .missing) try appendFmt(&out, allocator, "unified_memory: {s}\n", .{if (p.unified_memory) "true" else "false"});
    try appendFmt(&out, allocator, "memory_bandwidth_gbs: {d}\n", .{p.memory_bandwidth_gbs});
    try appendFmt(&out, allocator, "shared_mem_kb: {d}\n", .{p.shared_mem_kb});
    try appendFmt(&out, allocator, "max_threads_per_group: {d}\n", .{p.max_threads_per_group});

    try out.appendSlice(allocator, "runtime_abi: ");
    try writeYamlString(&out, allocator, p.runtime_abi);
    try out.append(allocator, '\n');
    try out.appendSlice(allocator, "driver_version: ");
    try writeYamlString(&out, allocator, p.driver_version);
    try out.append(allocator, '\n');

    try out.appendSlice(allocator, "os_version: ");
    try writeYamlString(&out, allocator, p.os_version);
    try out.append(allocator, '\n');

    try writeYamlListField(&out, allocator, "features", p.features);
    try writeYamlListField(&out, allocator, "tags", p.tags);

    if (p.overrides.len == 0) {
        try out.appendSlice(allocator, "overrides: {}\n");
    } else {
        try out.appendSlice(allocator, "overrides:\n");
        for (p.overrides) |kv| {
            try out.appendSlice(allocator, "  ");
            try writeYamlString(&out, allocator, kv.key);
            try out.appendSlice(allocator, ": ");
            try writeYamlString(&out, allocator, kv.value);
            try out.append(allocator, '\n');
        }
    }

    return out.toOwnedSlice(allocator);
}

// ── JSON Emitter ─────────────────────────────────────────────────────────────

pub fn writeJsonString(out: *std.ArrayListUnmanaged(u8), allocator: Allocator, s: []const u8) !void {
    try out.append(allocator, '"');
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            0x08 => try out.appendSlice(allocator, "\\b"),
            0x0c => try out.appendSlice(allocator, "\\f"),
            else => {
                if (ch < 0x20) {
                    try appendFmt(out, allocator, "\\u{x:0>4}", .{ch});
                } else {
                    try out.append(allocator, ch);
                }
            },
        }
    }
    try out.append(allocator, '"');
}

fn writeJsonStrArray(
    out: *std.ArrayListUnmanaged(u8),
    allocator: Allocator,
    items: []const []const u8,
) !void {
    try out.append(allocator, '[');
    for (items, 0..) |it, idx| {
        if (idx > 0) try out.appendSlice(allocator, ", ");
        try writeJsonString(out, allocator, it);
    }
    try out.append(allocator, ']');
}

/// Emits a deterministic, pretty-printed RFC 8259 JSON representation of `DeviceProfile`.
pub fn toJson(allocator: Allocator, p: *const DeviceProfile) ![]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(allocator);

    try out.appendSlice(allocator, "{\n");
    try out.appendSlice(allocator, "  \"provenance\": {");
    inline for (@typeInfo(prof.Provenance).@"struct".field_names) |field| {
        try appendFmt(&out, allocator, "\"{s}\":\"{s}\",", .{ field, @tagName(@field(p.provenance, field)) });
    }
    inline for (.{ "features", "endpoints", "tags" }) |field| {
        try appendFmt(&out, allocator, "\"{s}\":[", .{field});
        const origins = @field(p, field ++ "_origins").items;
        for (@field(p, field), 0..) |_, i| {
            if (i > 0) try out.append(allocator, ',');
            try writeJsonString(&out, allocator, if (i < origins.len) @tagName(origins[i]) else "missing");
        }
        try out.appendSlice(allocator, "],");
    }
    try out.appendSlice(allocator, "\"overrides\":{");
    for (p.overrides, 0..) |kv, i| {
        if (i > 0) try out.append(allocator, ',');
        try writeJsonString(&out, allocator, kv.key);
        try out.append(allocator, ':');
        try writeJsonString(&out, allocator, @tagName(kv.origin));
    }
    try out.appendSlice(allocator, "}},\n  \"runtime_abi\": ");
    try writeJsonString(&out, allocator, p.runtime_abi);
    try out.appendSlice(allocator, ",\n");
    try appendFmt(&out, allocator, "  \"schema_version\": {d},\n", .{p.schema_version});

    try out.appendSlice(allocator, "  \"name\": ");
    try writeJsonString(&out, allocator, p.name);
    try out.appendSlice(allocator, ",\n");

    try out.appendSlice(allocator, "  \"device_id\": ");
    try writeJsonString(&out, allocator, p.device_id);
    try out.appendSlice(allocator, ",\n");

    try out.appendSlice(allocator, "  \"chip\": ");
    try writeJsonString(&out, allocator, p.chip);
    try out.appendSlice(allocator, ",\n");

    try out.appendSlice(allocator, "  \"vendor\": ");
    try writeJsonString(&out, allocator, p.vendor.asString());
    try out.appendSlice(allocator, ",\n");

    try out.appendSlice(allocator, "  \"arch\": ");
    try writeJsonString(&out, allocator, p.arch.asString());
    try out.appendSlice(allocator, ",\n");

    try out.appendSlice(allocator, "  \"os\": ");
    try writeJsonString(&out, allocator, p.os.asString());
    try out.appendSlice(allocator, ",\n");

    try out.appendSlice(allocator, "  \"gpu_family\": ");
    try writeJsonString(&out, allocator, p.gpu_family);
    try out.appendSlice(allocator, ",\n");

    try out.appendSlice(allocator, "  \"endpoints\": ");
    try writeJsonStrArray(&out, allocator, p.endpoints);
    try out.appendSlice(allocator, ",\n");

    try appendFmt(&out, allocator, "  \"gpu_cores\": {d},\n", .{p.gpu_cores});
    try appendFmt(&out, allocator, "  \"cpu_cores\": {d},\n", .{p.cpu_cores});
    try appendFmt(&out, allocator, "  \"vram_gb\": {d},\n", .{p.vram_gb});
    try appendFmt(&out, allocator, "  \"unified_memory\": {s},\n", .{if (p.unified_memory) "true" else if (p.provenance.unified_memory == .missing) "null" else "false"});
    try appendFmt(&out, allocator, "  \"memory_bandwidth_gbs\": {d},\n", .{p.memory_bandwidth_gbs});
    try appendFmt(&out, allocator, "  \"shared_mem_kb\": {d},\n", .{p.shared_mem_kb});
    try appendFmt(&out, allocator, "  \"max_threads_per_group\": {d},\n", .{p.max_threads_per_group});

    try out.appendSlice(allocator, "  \"driver_version\": ");
    try writeJsonString(&out, allocator, p.driver_version);
    try out.appendSlice(allocator, ",\n");

    try out.appendSlice(allocator, "  \"os_version\": ");
    try writeJsonString(&out, allocator, p.os_version);
    try out.appendSlice(allocator, ",\n");

    try out.appendSlice(allocator, "  \"features\": ");
    try writeJsonStrArray(&out, allocator, p.features);
    try out.appendSlice(allocator, ",\n");

    try out.appendSlice(allocator, "  \"tags\": ");
    try writeJsonStrArray(&out, allocator, p.tags);
    try out.appendSlice(allocator, ",\n");

    try out.appendSlice(allocator, "  \"overrides\": {");
    if (p.overrides.len > 0) {
        try out.append(allocator, '\n');
        for (p.overrides, 0..) |kv, idx| {
            try out.appendSlice(allocator, "    ");
            try writeJsonString(&out, allocator, kv.key);
            try out.appendSlice(allocator, ": ");
            try writeJsonString(&out, allocator, kv.value);
            if (idx + 1 < p.overrides.len) try out.append(allocator, ',');
            try out.append(allocator, '\n');
        }
        try out.appendSlice(allocator, "  }\n");
    } else {
        try out.appendSlice(allocator, "}\n");
    }
    try out.appendSlice(allocator, "}\n");

    return out.toOwnedSlice(allocator);
}
