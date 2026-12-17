//! `quickpack.yaml` manifest and `quickpack.lock` lockfile schema, per-endpoint module
//! entrypoint resolution, shorthand spec parser, and deterministic YAML serializer.

const std = @import("std");
const builtin = @import("builtin");
const yaml = @import("yaml.zig");
const semver = @import("semver.zig");
const adapter = @import("adapter.zig");
const license = @import("license.zig");

const Allocator = std.mem.Allocator;

pub const MANIFEST_FILE = "quickpack.yaml";
pub const ADAPTED_MANIFEST_FILE = ".quickpack-adapted.yaml";
pub const LOCK_FILE = "quickpack.lock";
pub const STORE_DIR = ".quickpack";
pub const DEFAULT_QS_REPO = "https://github.com/quicksilver-ai/quicksilver";

pub const DepKind = enum {
    backend,
    weight,
    kernel,
    model,
    lib,
    asset,

    pub const ALL = [_]DepKind{ .backend, .weight, .kernel, .model, .lib, .asset };

    pub fn fromString(s: []const u8) ?DepKind {
        if (std.mem.eql(u8, s, "backend") or std.mem.eql(u8, s, "backends")) return .backend;
        if (std.mem.eql(u8, s, "weight") or std.mem.eql(u8, s, "weights")) return .weight;
        if (std.mem.eql(u8, s, "kernel") or std.mem.eql(u8, s, "kernels")) return .kernel;
        if (std.mem.eql(u8, s, "model") or std.mem.eql(u8, s, "models")) return .model;
        if (std.mem.eql(u8, s, "lib") or std.mem.eql(u8, s, "libs")) return .lib;
        if (std.mem.eql(u8, s, "asset") or std.mem.eql(u8, s, "assets")) return .asset;
        return null;
    }

    pub fn sectionPrefix(self: DepKind) []const u8 {
        return switch (self) {
            .backend => "backends",
            .weight => "weights",
            .kernel => "kernels",
            .model => "models",
            .lib => "libs",
            .asset => "assets",
        };
    }

    pub fn storeSubdir(self: DepKind) []const u8 {
        return self.sectionPrefix();
    }

    pub fn envPrefix(self: DepKind) []const u8 {
        return switch (self) {
            .backend => "QPK_BACKEND_",
            .weight => "QPK_WEIGHT_",
            .kernel => "QPK_KERNEL_",
            .model => "QPK_MODEL_",
            .lib => "QPK_LIB_",
            .asset => "QPK_ASSET_",
        };
    }
};

pub const SourceKind = enum {
    hf,
    github,
    git,
    url,
    path,

    pub fn fromString(s: []const u8) ?SourceKind {
        if (std.mem.eql(u8, s, "hf") or std.mem.eql(u8, s, "huggingface")) return .hf;
        if (std.mem.eql(u8, s, "github") or std.mem.eql(u8, s, "gh")) return .github;
        if (std.mem.eql(u8, s, "git")) return .git;
        if (std.mem.eql(u8, s, "url") or std.mem.eql(u8, s, "https") or std.mem.eql(u8, s, "http")) return .url;
        if (std.mem.eql(u8, s, "path") or std.mem.eql(u8, s, "local")) return .path;
        return null;
    }

    pub fn asString(self: SourceKind) []const u8 {
        return switch (self) {
            .hf => "hf",
            .github => "github",
            .git => "git",
            .url => "url",
            .path => "path",
        };
    }
};

/// Validates safe single-component names (dep names, runtime versions, filenames):
/// non-empty, ASCII `[A-Za-z0-9._-]`, not `.`/`..`, no `..`, not starting with `-`.
pub fn isSafeName(s: []const u8) bool {
    if (s.len == 0 or s.len > 128) return false;
    if (s[0] == '-' or std.mem.eql(u8, s, ".") or std.mem.eql(u8, s, "..")) return false;
    if (std.mem.indexOf(u8, s, "..") != null) return false;
    for (s) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '_' or c == '-' or c == '.')) return false;
    }
    return true;
}

/// Validates safe lowercase endpoint identifiers (`default`, `metal`, `rdna4`, `rdna4-gfx1201`, `cuda`, `hip`, `cpu`):
/// non-empty, `<= 64` chars, lowercase ASCII `[a-z0-9_-]`, not starting with `-`.
pub fn isSafeEndpointName(s: []const u8) bool {
    if (s.len == 0 or s.len > 64) return false;
    if (!isSafeName(s)) return false;
    for (s) |c| {
        const is_lower_alpha = c >= 'a' and c <= 'z';
        const is_digit = c >= '0' and c <= '9';
        if (!(is_lower_alpha or is_digit or c == '_' or c == '-')) return false;
    }
    return true;
}

/// Validates safe C symbol identifiers (`[A-Za-z_][A-Za-z0-9_]*`).
pub fn isSafeCIdent(s: []const u8) bool {
    if (s.len == 0 or s.len > 128) return false;
    if (!(std.ascii.isAlphabetic(s[0]) or s[0] == '_')) return false;
    for (s[1..]) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '_')) return false;
    }
    return true;
}

/// Validates a resolved patch source file path (either safe relative path or clean absolute path
/// produced by resolving a relative patch path against an external `--recipe /abs/path/recipe.yaml`).
/// Strictly rejects `..` / `.` traversal segments, `\`, control chars, NUL, and leading `-`.
pub fn isSafePatchSourcePath(p: []const u8) bool {
    if (p.len == 0 or p[0] == '-') return false;
    for (p) |c| {
        if (c == '\\' or c < 0x20 or c == 0x7f) return false;
    }
    const rest = if (p[0] == '/') p[1..] else p;
    if (rest.len == 0) return false;
    var it = std.mem.splitScalar(u8, rest, '/');
    while (it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) return false;
    }
    return true;
}

/// Validates safe relative paths inside a repo/store (no leading `/` or `-`, no `\`, no control chars, no `.`/`..` components).
pub fn isSafeRelPath(p: []const u8) bool {
    if (p.len == 0 or p[0] == '/' or p[0] == '-') return false;
    for (p) |c| {
        if (c == '\\' or c < 0x20 or c == 0x7f) return false;
    }
    var it = std.mem.splitScalar(u8, p, '/');
    while (it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) return false;
    }
    return true;
}

/// Validates safe monorepo/archive `subdir` paths strictly against path traversal and git pathspec injection:
/// rejects empty/overlong paths, leading `/` or `-`, `\`, NUL/control chars, `:`, empty segments (`//` or trailing `/`),
/// `.` / `..` segments, and `.git` metadata directory targeting.
pub fn isSafeSubdir(p: []const u8) bool {
    if (p.len == 0 or p.len > 512) return false;
    if (p[0] == '/' or p[0] == '-') return false;
    for (p) |c| {
        if (c == 0 or c == '\\' or c == ':' or c < 0x20 or c == 0x7f) return false;
    }
    var it = std.mem.splitScalar(u8, p, '/');
    while (it.next()) |seg| {
        if (seg.len == 0 or
            std.mem.eql(u8, seg, ".") or
            std.mem.eql(u8, seg, "..") or
            std.mem.eql(u8, seg, ".git"))
        {
            return false;
        }
    }
    return true;
}

fn decodeFilePath(a: Allocator, path: []const u8) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    var i: usize = 0;
    while (i < path.len) : (i += 1) {
        var c = path[i];
        if (c == '%') {
            if (i + 2 >= path.len or !std.ascii.isHex(path[i+1]) or !std.ascii.isHex(path[i+2])) return error.InvalidSpec;
            c = std.fmt.parseInt(u8, path[i+1..i+3], 16) catch return error.InvalidSpec;
            if (c == '/') return error.InvalidSpec;
            i += 2;
        }
        if (c < 32 or c == 127) return error.InvalidSpec;
        try buf.append(a, c);
    }
    return buf.toOwnedSlice(a);
}

/// Exact tags always use the tags namespace, even if a branch shares the name.
pub fn exactTag(a: Allocator, fields: *const yaml.Map) !?[]u8 {
    const value = fields.get("tag") orelse return null;
    if (fields.get("rev") != null or fields.get("version") != null) return error.ConflictingRevision;
    const tag = value.asString() orelse return error.InvalidVersion;
    if (!isSafeSubdir(tag) or std.mem.indexOf(u8, tag, "..") != null or
        std.mem.indexOfAny(u8, tag, " ~^?*[") != null) return error.InvalidVersion;
    return try std.fmt.allocPrint(a, "refs/tags/{s}", .{tag});
}

fn localSpec(s: []const u8) ?[]const u8 {
    if (std.mem.startsWith(u8, s, "path:")) return s[5..];
    if (std.mem.startsWith(u8, s, "file:///")) return s[7..];
    if (std.mem.startsWith(u8, s, "file:") and !std.mem.startsWith(u8, s, "file://")) return s[5..];
    if (std.mem.startsWith(u8, s, "./") or std.mem.startsWith(u8, s, "../") or std.mem.startsWith(u8, s, "/")) return s;
    return null;
}

/// Returns true if `s` looks like a quickpack shorthand dependency specifier (used by `qpk add`, `qpk install`, and YAML `source:`).
pub fn looksLikeShorthandSpec(s: []const u8) bool {
    return localSpec(s) != null or std.mem.startsWith(u8, s, "backend:") or
        std.mem.startsWith(u8, s, "hf://") or
        std.mem.startsWith(u8, s, "github:") or
        std.mem.startsWith(u8, s, "git+") or
        std.mem.startsWith(u8, s, "git:") or
        std.mem.startsWith(u8, s, "path:") or
        std.mem.startsWith(u8, s, "https://") or
        std.mem.startsWith(u8, s, "http://");
}

/// Validates safe Git/HTTPS URLs (rejects leading `-`, whitespace/control chars, and `ext::` helper RCE).
pub fn isSafeGitUrl(u: []const u8) bool {
    if (u.len == 0 or u[0] == '-') return false;
    for (u) |c| {
        if (c <= 0x20 or c == 0x7f) return false;
    }
    return std.mem.startsWith(u8, u, "https://") or
        std.mem.startsWith(u8, u, "http://") or
        std.mem.startsWith(u8, u, "ssh://") or
        std.mem.startsWith(u8, u, "git://") or
        std.mem.startsWith(u8, u, "git@");
}

// ── Per-Endpoint Module Entrypoints ──────────────────────────────────────────

pub const EntrypointSpec = struct {
    library: []u8,
    symbol: []u8,
    shutdown_symbol: ?[]u8 = null,
    build: ?[]u8 = null,

    pub fn deinit(self: *EntrypointSpec, a: Allocator) void {
        a.free(self.library);
        a.free(self.symbol);
        if (self.shutdown_symbol) |s| a.free(s);
        if (self.build) |b| a.free(b);
    }

    pub fn clone(self: *const EntrypointSpec, a: Allocator) !EntrypointSpec {
        const lib_d = try a.dupe(u8, self.library);
        errdefer a.free(lib_d);
        const sym_d = try a.dupe(u8, self.symbol);
        errdefer a.free(sym_d);
        const shut_d = if (self.shutdown_symbol) |s| try a.dupe(u8, s) else null;
        errdefer if (shut_d) |s| a.free(s);
        const build_d = if (self.build) |b| try a.dupe(u8, b) else null;
        return .{
            .library = lib_d,
            .symbol = sym_d,
            .shutdown_symbol = shut_d,
            .build = build_d,
        };
    }
};

pub const EntrypointMap = std.StringArrayHashMapUnmanaged(EntrypointSpec);

pub fn deinitEntrypointMap(map: *EntrypointMap, a: Allocator) void {
    var it = map.iterator();
    while (it.next()) |kv| {
        a.free(kv.key_ptr.*);
        kv.value_ptr.deinit(a);
    }
    map.deinit(a);
}

/// Hierarchical entrypoint resolution:
/// 1. Exact match and progressively shorter `'-'`-delimited prefixes (e.g. `"a-b-c"` -> `"a-b"` -> `"a"`)
/// 2. `"default"`
pub fn resolveEntrypointFromMap(map: *const EntrypointMap, endpoint: []const u8) ?EntrypointSpec {
    if (resolveSpecificEntrypointFromMap(map, endpoint)) |spec| return spec;
    return map.get("default");
}

/// Resolves only an endpoint-specific match by iteratively stripping the last `'-'` segment
/// (e.g. `"a-b-c"` -> `"a-b"` -> `"a"`), excluding `"default"` unless `endpoint` is literally `"default"`.
pub fn resolveSpecificEntrypointFromMap(map: *const EntrypointMap, endpoint: []const u8) ?EntrypointSpec {
    var cur = endpoint;
    while (cur.len > 0) {
        if (map.get(cur)) |spec| return spec;
        if (std.mem.lastIndexOfScalar(u8, cur, '-')) |dash| {
            cur = cur[0..dash];
        } else {
            break;
        }
    }
    return null;
}

pub fn defaultHostEndpoint() []const u8 {
    return if (builtin.os.tag == .macos) "metal" else "cpu";
}

pub fn normalizeEndpointAlloc(allocator: Allocator, raw: []const u8) ![]u8 {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    const lower = try allocator.alloc(u8, trimmed.len);
    errdefer allocator.free(lower);
    for (trimmed, 0..) |c, i| {
        lower[i] = std.ascii.toLower(c);
    }
    if (!isSafeEndpointName(lower)) return error.InvalidEndpoint;
    return lower;
}

/// Determines active endpoint from:
/// 1. `explicit` (CLI `--endpoint`)
/// 2. `QUICKSILVER_ENDPOINT` environment variable
/// 3. `QUICKSILVER_BACKEND` environment variable
/// 4. Host default (`metal` on macOS, `cpu` otherwise).
pub fn detectActiveEndpointAlloc(
    allocator: Allocator,
    explicit: ?[]const u8,
    env_map: ?*const std.process.Environ.Map,
) ![]u8 {
    if (explicit) |ep| {
        if (ep.len > 0) return normalizeEndpointAlloc(allocator, ep);
    }
    if (env_map) |em| {
        if (em.get("QUICKSILVER_ENDPOINT")) |ep| {
            if (ep.len > 0) return normalizeEndpointAlloc(allocator, ep);
        }
        if (em.get("QUICKSILVER_BACKEND")) |bk| {
            if (bk.len > 0) return normalizeEndpointAlloc(allocator, bk);
        }
    } else {
        if (std.c.getenv("QUICKSILVER_ENDPOINT")) |ep_c| {
            const ep = std.mem.span(ep_c);
            if (ep.len > 0) return normalizeEndpointAlloc(allocator, ep);
        }
        if (std.c.getenv("QUICKSILVER_BACKEND")) |bk_c| {
            const bk = std.mem.span(bk_c);
            if (bk.len > 0) return normalizeEndpointAlloc(allocator, bk);
        }
    }
    return allocator.dupe(u8, defaultHostEndpoint());
}

pub fn parseEntrypointsMap(a: Allocator, src_map: *const yaml.Map, dst: *EntrypointMap) !void {
    var it = src_map.entries.iterator();
    while (it.next()) |kv| {
        const ep_name = kv.key_ptr.*;
        if (!isSafeEndpointName(ep_name)) return error.InvalidEndpoint;
        if (dst.contains(ep_name)) return error.DuplicateEndpoint;
        const ep_tbl = kv.value_ptr.asMap() orelse return error.InvalidEntrypoint;

        const lib_raw = ep_tbl.getString("library") orelse return error.InvalidEntrypoint;
        const sym_raw = ep_tbl.getString("symbol") orelse return error.InvalidEntrypoint;
        if (!isSafeRelPath(lib_raw)) return error.InvalidEntrypoint;
        if (!isSafeCIdent(sym_raw)) return error.InvalidEntrypoint;

        var shut_opt: ?[]const u8 = null;
        if (ep_tbl.get("shutdown_symbol")) |sh_val| {
            if (!sh_val.isNull()) {
                const sh = sh_val.asString() orelse return error.InvalidEntrypoint;
                if (!isSafeCIdent(sh)) return error.InvalidEntrypoint;
                shut_opt = sh;
            }
        }
        var build_opt: ?[]const u8 = null;
        if (ep_tbl.get("build")) |b_val| {
            if (!b_val.isNull()) {
                build_opt = b_val.asString() orelse return error.InvalidEntrypoint;
            }
        }

        const ep_key = try a.dupe(u8, ep_name);
        errdefer a.free(ep_key);
        const lib_d = try a.dupe(u8, lib_raw);
        errdefer a.free(lib_d);
        const sym_d = try a.dupe(u8, sym_raw);
        errdefer a.free(sym_d);
        const shut_d = if (shut_opt) |sh| try a.dupe(u8, sh) else null;
        errdefer if (shut_d) |s| a.free(s);
        const build_d = if (build_opt) |bc| try a.dupe(u8, bc) else null;
        errdefer if (build_d) |b| a.free(b);

        try dst.put(a, ep_key, .{
            .library = lib_d,
            .symbol = sym_d,
            .shutdown_symbol = shut_d,
            .build = build_d,
        });
    }
}

pub fn writeSortedEntrypoints(
    w: *std.Io.Writer,
    allocator: Allocator,
    map: *const EntrypointMap,
    base_indent: []const u8,
) !void {
    const n = map.count();
    if (n == 0) return;

    const keys = try allocator.alloc([]const u8, n);
    defer allocator.free(keys);
    var idx: usize = 0;
    var it = map.iterator();
    while (it.next()) |kv| {
        keys[idx] = kv.key_ptr.*;
        idx += 1;
    }
    std.mem.sort([]const u8, keys, {}, struct {
        fn lessThan(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lessThan);

    for (keys) |ep_name| {
        const spec = map.get(ep_name).?;
        try w.writeAll(base_indent);
        try w.writeAll("  ");
        try yaml.writeYamlString(w, ep_name);
        try w.writeAll(":\n");
        try w.print("{s}    library: ", .{base_indent});
        try yaml.writeYamlString(w, spec.library);
        try w.print("\n{s}    symbol: ", .{base_indent});
        try yaml.writeYamlString(w, spec.symbol);
        try w.writeByte('\n');
        if (spec.shutdown_symbol) |sh| {
            try w.print("{s}    shutdown_symbol: ", .{base_indent});
            try yaml.writeYamlString(w, sh);
            try w.writeByte('\n');
        }
        if (spec.build) |bc| {
            try w.print("{s}    build: ", .{base_indent});
            try yaml.writeYamlString(w, bc);
            try w.writeByte('\n');
        }
    }
}

/// Emits an unordered manifest string list in canonical byte order, or in
/// declaration order for compatibility with locks written by older releases.
fn writeStringList(w: *std.Io.Writer, allocator: Allocator, items: []const []u8, sort_lists: bool) !void {
    if (!sort_lists) {
        for (items) |item| {
            try w.writeAll("      - ");
            try yaml.writeYamlString(w, item);
            try w.writeByte('\n');
        }
        return;
    }
    const order = try allocator.alloc(usize, items.len);
    defer allocator.free(order);
    for (order, 0..) |*slot, i| slot.* = i;
    std.mem.sort(usize, order, items, struct {
        fn lessThan(all: []const []u8, a: usize, b: usize) bool {
            return std.mem.lessThan(u8, all[a], all[b]);
        }
    }.lessThan);
    for (order) |idx| {
        try w.writeAll("      - ");
        try yaml.writeYamlString(w, items[idx]);
        try w.writeByte('\n');
    }
}

// ── Manifest Schema ──────────────────────────────────────────────────────────

pub const PatchRef = struct {
    /// Relative path to a unified diff `.patch` file OR source overlay file (when `replace != null`).
    path: []u8,
    /// When non-null, copies `path` directly over `<dep_dir>/<replace>` instead of applying a unified diff.
    replace: ?[]u8 = null,

    pub fn deinit(self: *PatchRef, a: Allocator) void {
        a.free(self.path);
        if (self.replace) |r| a.free(r);
    }

    pub fn clone(self: *const PatchRef, a: Allocator) Allocator.Error!PatchRef {
        const p_d = try a.dupe(u8, self.path);
        errdefer a.free(p_d);
        const r_d = if (self.replace) |r| try a.dupe(u8, r) else null;
        return .{ .path = p_d, .replace = r_d };
    }
};

pub const LockedPatch = struct {
    path: []u8,
    sha256: []u8,

    pub fn deinit(self: *LockedPatch, a: Allocator) void {
        a.free(self.path);
        a.free(self.sha256);
    }
};

pub fn parsePatchList(a: Allocator, list: []const yaml.Value, dst: *std.ArrayListUnmanaged(PatchRef)) !void {
    for (list) |item| {
        switch (item) {
            .string => |p_str| {
                if (!isSafeRelPath(p_str)) return error.InvalidPatch;
                const p_d = try a.dupe(u8, p_str);
                errdefer a.free(p_d);
                try dst.append(a, .{ .path = p_d, .replace = null });
            },
            .map => |*pmap| {
                const p_str = pmap.getString("path") orelse pmap.getString("src") orelse return error.InvalidPatch;
                if (!isSafeRelPath(p_str)) return error.InvalidPatch;
                var rep_opt: ?[]const u8 = null;
                if (pmap.get("replace")) |rv| {
                    if (!rv.isNull()) {
                        const rs = rv.asString() orelse return error.InvalidPatch;
                        if (!isSafeRelPath(rs)) return error.InvalidPatch;
                        rep_opt = rs;
                    }
                }
                const p_d = try a.dupe(u8, p_str);
                errdefer a.free(p_d);
                const r_d = if (rep_opt) |rs| try a.dupe(u8, rs) else null;
                errdefer if (r_d) |r| a.free(r);
                try dst.append(a, .{ .path = p_d, .replace = r_d });
            },
            else => return error.InvalidPatch,
        }
    }
}

/// Per-dependency archive extraction bounds. `null` fields fall back to the
/// built-in bomb-protection defaults.
pub const DepLimits = struct {
    entries: ?u64 = null,
    bytes: ?u64 = null,
};

fn parseDepLimitsFromMap(m: *const yaml.Map) error{InvalidLimits}!DepLimits {
    var limits: DepLimits = .{};
    var it = m.entries.iterator();
    while (it.next()) |kv| {
        const key = kv.key_ptr.*;
        if (std.mem.eql(u8, key, "entries")) {
            const n = kv.value_ptr.asInt() orelse return error.InvalidLimits;
            if (n <= 0) return error.InvalidLimits;
            limits.entries = @as(u64, @intCast(n));
        } else if (std.mem.eql(u8, key, "bytes")) {
            const n = kv.value_ptr.asInt() orelse return error.InvalidLimits;
            if (n <= 0) return error.InvalidLimits;
            limits.bytes = @as(u64, @intCast(n));
        } else return error.InvalidLimits;
    }
    if (limits.entries == null and limits.bytes == null) return error.InvalidLimits;
    return limits;
}

pub const DepSpec = struct {
    name: []u8,
    kind: DepKind = .asset,
    source: SourceKind = .github,
    repo: ?[]u8 = null,
    url: ?[]u8 = null,
    path: ?[]u8 = null,
    subdir: ?[]u8 = null,
    version: ?[]u8 = null,
    rev: ?[]u8 = null,
    sha256: ?[]u8 = null,
    build_cmd: ?[]u8 = null,
    archive_limits: ?DepLimits = null,
    endpoints: std.ArrayListUnmanaged([]u8) = .empty,
    adapter_recipe: ?[]u8 = null,
    adapter_overlay: ?adapter.AdapterOverlay = null,
    patches: std.ArrayListUnmanaged(PatchRef) = .empty,
    applied_recipe: ?[]u8 = null,
    files: std.ArrayListUnmanaged([]u8) = .empty,
    entrypoints: EntrypointMap = .empty,

    pub fn deinit(self: *DepSpec, a: Allocator) void {
        a.free(self.name);
        if (self.repo) |s| a.free(s);
        if (self.url) |s| a.free(s);
        if (self.path) |s| a.free(s);
        if (self.subdir) |s| a.free(s);
        if (self.version) |s| a.free(s);
        if (self.rev) |s| a.free(s);
        if (self.sha256) |s| a.free(s);
        if (self.build_cmd) |s| a.free(s);
        for (self.endpoints.items) |ep| a.free(ep);
        self.endpoints.deinit(a);
        if (self.adapter_recipe) |r| a.free(r);
        if (self.adapter_overlay) |*ov| ov.deinit(a);
        for (self.patches.items) |*p| p.deinit(a);
        self.patches.deinit(a);
        if (self.applied_recipe) |rn| a.free(rn);
        for (self.files.items) |f| a.free(f);
        self.files.deinit(a);
        deinitEntrypointMap(&self.entrypoints, a);
    }

    pub fn installRelPath(self: *const DepSpec, a: Allocator) ![]u8 {
        return std.fmt.allocPrint(a, "{s}/{s}/{s}", .{ STORE_DIR, self.kind.storeSubdir(), self.name });
    }

    pub fn resolveEntrypoint(self: *const DepSpec, endpoint: []const u8) ?EntrypointSpec {
        return resolveEntrypointFromMap(&self.entrypoints, endpoint);
    }

    /// Returns true when this dependency applies to `active_endpoint`.
    /// Empty `endpoints:` applies to all endpoints; otherwise matches exact endpoint,
    /// `default`, or hierarchical `'-'` prefix (e.g. `rdna4` matches `rdna4-gfx1201`).
    pub fn matchesEndpoint(self: *const DepSpec, active_endpoint: []const u8) bool {
        if (self.endpoints.items.len == 0) return true;
        for (self.endpoints.items) |ep| {
            if (std.mem.eql(u8, ep, "default") or std.mem.eql(u8, ep, active_endpoint)) return true;
            if (active_endpoint.len > ep.len and
                std.mem.startsWith(u8, active_endpoint, ep) and
                active_endpoint[ep.len] == '-')
            {
                return true;
            }
        }
        return false;
    }
};

pub const ScriptEntry = struct {
    name: []u8,
    cmd: []u8,

    pub fn deinit(self: *ScriptEntry, a: Allocator) void {
        a.free(self.name);
        a.free(self.cmd);
    }
};

pub const ToolchainSpec = struct {
    quicksilver: []u8,
    repo: []u8,
    sha256: ?[]u8 = null,

    pub fn deinit(self: *ToolchainSpec, a: Allocator) void {
        a.free(self.quicksilver);
        a.free(self.repo);
        if (self.sha256) |s| a.free(s);
    }
};

pub const Manifest = struct {
    allocator: Allocator,
    name: []u8,
    version: []u8,
    description: ?[]u8 = null,
    license: ?[]u8 = null,
    license_policy: ?license.LicensePolicy = null,
    toolchain: ?ToolchainSpec = null,
    entrypoints: EntrypointMap = .empty,
    scripts: std.ArrayListUnmanaged(ScriptEntry) = .empty,
    deps: std.ArrayListUnmanaged(DepSpec) = .empty,

    pub fn initDefault(allocator: Allocator, pkg_name: []const u8) !Manifest {
        const name_dup = try allocator.dupe(u8, pkg_name);
        errdefer allocator.free(name_dup);
        const ver_dup = try allocator.dupe(u8, "0.1.0");
        errdefer allocator.free(ver_dup);
        const qs_dup = try allocator.dupe(u8, "main");
        errdefer allocator.free(qs_dup);
        const repo_dup = try allocator.dupe(u8, DEFAULT_QS_REPO);
        return .{
            .allocator = allocator,
            .name = name_dup,
            .version = ver_dup,
            .toolchain = .{
                .quicksilver = qs_dup,
                .repo = repo_dup,
            },
        };
    }

    pub fn deinit(self: *Manifest) void {
        const a = self.allocator;
        a.free(self.name);
        a.free(self.version);
        if (self.description) |d| a.free(d);
        if (self.license) |l| a.free(l);
        if (self.license_policy) |*lp| lp.deinit(a);
        if (self.toolchain) |*tc| tc.deinit(a);
        deinitEntrypointMap(&self.entrypoints, a);
        for (self.scripts.items) |*s| s.deinit(a);
        self.scripts.deinit(a);
        for (self.deps.items) |*d| d.deinit(a);
        self.deps.deinit(a);
    }

    pub fn resolveEntrypoint(self: *const Manifest, endpoint: []const u8) ?EntrypointSpec {
        return resolveEntrypointFromMap(&self.entrypoints, endpoint);
    }

    pub fn findScript(self: *const Manifest, name: []const u8) ?[]const u8 {
        for (self.scripts.items) |s| {
            if (std.mem.eql(u8, s.name, name)) return s.cmd;
        }
        return null;
    }

    pub fn findDep(self: *Manifest, name: []const u8) ?*DepSpec {
        for (self.deps.items) |*d| {
            if (std.mem.eql(u8, d.name, name)) return d;
        }
        return null;
    }

    pub fn findDepConst(self: *const Manifest, name: []const u8) ?*const DepSpec {
        for (self.deps.items) |*d| {
            if (std.mem.eql(u8, d.name, name)) return d;
        }
        return null;
    }

    pub fn removeDep(self: *Manifest, name: []const u8) bool {
        for (self.deps.items, 0..) |*d, i| {
            if (std.mem.eql(u8, d.name, name)) {
                d.deinit(self.allocator);
                _ = self.deps.orderedRemove(i);
                return true;
            }
        }
        return false;
    }

    pub fn parseFromYaml(allocator: Allocator, text: []const u8) !Manifest {
        var doc = try yaml.parse(allocator, text);
        defer doc.deinit();

        var m: Manifest = blk: {
            const default_name = try allocator.dupe(u8, "quicksilver-app");
            errdefer allocator.free(default_name);
            const default_version = try allocator.dupe(u8, "0.1.0");
            break :blk .{
                .allocator = allocator,
                .name = default_name,
                .version = default_version,
            };
        };
        errdefer m.deinit();

        if (doc.root.isNull()) return m;
        const root_map = doc.asMap() orelse return error.InvalidManifest;

        if (root_map.get("schema") != null and (root_map.getInt("schema") orelse 0) != 1)
            return error.InvalidManifest;

        // `package:` section (or optional root-level `name`/`version`/`description`).
        const pkg_map = root_map.getMap("package") orelse root_map;
        if (pkg_map.getString("name")) |n| {
            const dup_n = try allocator.dupe(u8, n);
            allocator.free(m.name);
            m.name = dup_n;
        }
        if (pkg_map.getString("version")) |v| {
            const dup_v = try allocator.dupe(u8, v);
            allocator.free(m.version);
            m.version = dup_v;
        }
        if (pkg_map.getString("description")) |d| {
            m.description = try allocator.dupe(u8, d);
        }
        if (pkg_map.getString("license")) |l| {
            m.license = try allocator.dupe(u8, l);
        }

        if (root_map.get("licenses") orelse root_map.get("license_policy")) |lp_val| {
            if (!lp_val.isNull()) {
                const lp_map = lp_val.asMap() orelse return error.InvalidLicensePolicy;
                m.license_policy = try license.LicensePolicy.parseFromMap(allocator, lp_map);
            }
        }

        if (root_map.getMap("toolchain")) |tc| {
            const qs_ver = tc.getString("quicksilver") orelse "main";
            const repo = tc.getString("repo") orelse DEFAULT_QS_REPO;
            const qs_d = try allocator.dupe(u8, qs_ver);
            errdefer allocator.free(qs_d);
            const repo_d = try allocator.dupe(u8, repo);
            errdefer allocator.free(repo_d);
            const sha_d = if (tc.getString("sha256")) |h| try allocator.dupe(u8, h) else null;
            m.toolchain = .{
                .quicksilver = qs_d,
                .repo = repo_d,
                .sha256 = sha_d,
            };
        }

        if (root_map.get("entrypoints")) |ep_val| {
            if (!ep_val.isNull()) {
                const ep_map = ep_val.asMap() orelse return error.InvalidEntrypoint;
                try parseEntrypointsMap(allocator, ep_map, &m.entrypoints);
            }
        }

        if (root_map.getMap("scripts")) |sc| {
            var it = sc.entries.iterator();
            while (it.next()) |kv| {
                const cmd = kv.value_ptr.asString() orelse continue;
                const sn = try allocator.dupe(u8, kv.key_ptr.*);
                errdefer allocator.free(sn);
                const sc_cmd = try allocator.dupe(u8, cmd);
                errdefer allocator.free(sc_cmd);
                try m.scripts.append(allocator, .{ .name = sn, .cmd = sc_cmd });
            }
        }

        const dep_sections = [_]struct { key: []const u8, kind: DepKind }{
            .{ .key = "backends", .kind = .backend },
            .{ .key = "weights", .kind = .weight },
            .{ .key = "kernels", .kind = .kernel },
            .{ .key = "models", .kind = .model },
            .{ .key = "libs", .kind = .lib },
            .{ .key = "assets", .kind = .asset },
            .{ .key = "dependencies", .kind = .asset },
        };
        for (dep_sections) |sec| {
            const tbl = root_map.getMap(sec.key) orelse continue;
            var ent_it = tbl.entries.iterator();
            while (ent_it.next()) |ekv| {
                switch (ekv.value_ptr.*) {
                    .string => |shorthand| {
                        var dep = try parseShorthandSpec(allocator, shorthand, ekv.key_ptr.*, sec.kind);
                        errdefer dep.deinit(allocator);
                        if (m.findDepConst(dep.name) != null) return error.InvalidManifest;
                        try m.deps.append(allocator, dep);
                    },
                    .map => |*dmap| {
                        var dep = try parseDepFromMap(allocator, ekv.key_ptr.*, sec.kind, dmap);
                        errdefer dep.deinit(allocator);
                        if (m.findDepConst(dep.name) != null) return error.InvalidManifest;
                        try m.deps.append(allocator, dep);
                    },
                    else => return error.InvalidManifest,
                }
            }
        }

        return m;
    }

    pub fn serialize(self: *const Manifest, allocator: Allocator) ![]u8 {
        return self.serializeOrder(allocator, true);
    }

    /// `sort_lists` false reproduces the declaration-order serialization used
    /// by locks written before unordered lists were canonicalized.
    pub fn serializeOrder(self: *const Manifest, allocator: Allocator, sort_lists: bool) ![]u8 {
        var aw: std.Io.Writer.Allocating = .init(allocator);
        errdefer aw.deinit();
        const w = &aw.writer;

        try w.writeAll("schema: 1\npackage:\n  name: ");
        try yaml.writeYamlString(w, self.name);
        try w.writeAll("\n  version: ");
        try yaml.writeYamlString(w, self.version);
        try w.writeByte('\n');
        if (self.description) |d| {
            try w.writeAll("  description: ");
            try yaml.writeYamlString(w, d);
            try w.writeByte('\n');
        }
        if (self.license) |l| {
            try w.writeAll("  license: ");
            try yaml.writeYamlString(w, l);
            try w.writeByte('\n');
        }

        if (self.license_policy) |*lp| {
            try lp.serializeInto(w, allocator);
        }

        if (self.toolchain) |tc| {
            try w.writeAll("\ntoolchain:\n  quicksilver: ");
            try yaml.writeYamlString(w, tc.quicksilver);
            try w.writeAll("\n  repo: ");
            try yaml.writeYamlString(w, tc.repo);
            try w.writeByte('\n');
            if (tc.sha256) |h| {
                try w.writeAll("  sha256: ");
                try yaml.writeYamlString(w, h);
                try w.writeByte('\n');
            }
        }

        if (self.entrypoints.count() > 0) {
            try w.writeAll("\nentrypoints:\n");
            try writeSortedEntrypoints(w, allocator, &self.entrypoints, "");
        }

        if (self.scripts.items.len > 0) {
            const order = try allocator.alloc(usize, self.scripts.items.len);
            defer allocator.free(order);
            for (order, 0..) |*slot, i| slot.* = i;
            std.mem.sort(usize, order, self.scripts.items, struct {
                fn lessThan(items: []const ScriptEntry, a: usize, b: usize) bool {
                    return std.mem.lessThan(u8, items[a].name, items[b].name);
                }
            }.lessThan);

            try w.writeAll("\nscripts:\n");
            for (order) |si| {
                const s = self.scripts.items[si];
                try w.writeAll("  ");
                try yaml.writeYamlString(w, s.name);
                try w.writeAll(": ");
                try yaml.writeYamlString(w, s.cmd);
                try w.writeByte('\n');
            }
        }

        // Group dependencies by `DepKind` in canonical order, sorted by name within each group,
        // so emitted YAML never duplicates top-level mapping keys and is 100% deterministic.
        for (DepKind.ALL) |kind| {
            var indices: std.ArrayListUnmanaged(usize) = .empty;
            defer indices.deinit(allocator);
            for (self.deps.items, 0..) |d, di| {
                if (d.kind == kind) try indices.append(allocator, di);
            }
            if (indices.items.len == 0) continue;
            std.mem.sort(usize, indices.items, self.deps.items, struct {
                fn lessThan(items: []const DepSpec, a: usize, b: usize) bool {
                    return std.mem.lessThan(u8, items[a].name, items[b].name);
                }
            }.lessThan);

            try w.print("\n{s}:\n", .{kind.sectionPrefix()});
            for (indices.items) |di| {
                const d = &self.deps.items[di];
                try w.writeAll("  ");
                try yaml.writeYamlString(w, d.name);
                try w.writeAll(":\n    source: ");
                try yaml.writeYamlString(w, d.source.asString());
                try w.writeByte('\n');
                if (d.repo) |r| {
                    try w.writeAll("    repo: ");
                    try yaml.writeYamlString(w, r);
                    try w.writeByte('\n');
                }
                if (d.url) |u| {
                    try w.writeAll("    url: ");
                    try yaml.writeYamlString(w, u);
                    try w.writeByte('\n');
                }
                if (d.path) |p| {
                    try w.writeAll("    path: ");
                    try yaml.writeYamlString(w, p);
                    try w.writeByte('\n');
                }
                if (d.subdir) |sd| {
                    try w.writeAll("    subdir: ");
                    try yaml.writeYamlString(w, sd);
                    try w.writeByte('\n');
                }
                if (d.version) |ver| {
                    try w.writeAll("    version: ");
                    try yaml.writeYamlString(w, ver);
                    try w.writeByte('\n');
                }
                if (d.rev) |rv| {
                    try w.writeAll("    rev: ");
                    try yaml.writeYamlString(w, rv);
                    try w.writeByte('\n');
                }
                if (d.sha256) |h| {
                    try w.writeAll("    sha256: ");
                    try yaml.writeYamlString(w, h);
                    try w.writeByte('\n');
                }
                if (d.build_cmd) |bc| {
                    try w.writeAll("    build: ");
                    try yaml.writeYamlString(w, bc);
                    try w.writeByte('\n');
                }
                if (d.archive_limits) |limits| {
                    try w.writeAll("    limits:\n");
                    if (limits.entries) |n| try w.print("      entries: {d}\n", .{n});
                    if (limits.bytes) |n| try w.print("      bytes: {d}\n", .{n});
                }
                if (d.endpoints.items.len > 0) {
                    try w.writeAll("    endpoints:\n");
                    try writeStringList(w, allocator, d.endpoints.items, sort_lists);
                }
                if (d.adapter_recipe) |rec| {
                    try w.writeAll("    adapter: ");
                    try yaml.writeYamlString(w, rec);
                    try w.writeByte('\n');
                } else if (d.adapter_overlay) |*ov| {
                    try w.writeAll("    adapter:\n");
                    try ov.serializeInto(w, allocator, "    ");
                }
                if (d.patches.items.len > 0) {
                    try w.writeAll("    patches:\n");
                    for (d.patches.items) |p| {
                        if (p.replace) |rep| {
                            try w.writeAll("      - path: ");
                            try yaml.writeYamlString(w, p.path);
                            try w.writeAll("\n        replace: ");
                            try yaml.writeYamlString(w, rep);
                            try w.writeByte('\n');
                        } else {
                            try w.writeAll("      - ");
                            try yaml.writeYamlString(w, p.path);
                            try w.writeByte('\n');
                        }
                    }
                }
                if (d.files.items.len > 0) {
                    try w.writeAll("    files:\n");
                    try writeStringList(w, allocator, d.files.items, sort_lists);
                }
                if (d.entrypoints.count() > 0) {
                    try w.writeAll("    entrypoints:\n");
                    try writeSortedEntrypoints(w, allocator, &d.entrypoints, "    ");
                }
            }
        }

        return aw.toOwnedSlice();
    }

    /// Deterministically generates `THIRD_PARTY_NOTICES.md` for all direct + transitive entries in this lockfile.
    pub fn generateNotices(
        self: *const Lockfile,
        allocator: Allocator,
        io: std.Io,
        project_name: []const u8,
        project_version: []const u8,
    ) ![]u8 {
        const inputs = try allocator.alloc(license.NoticeEntryInput, self.entries.items.len);
        defer allocator.free(inputs);
        for (self.entries.items, 0..) |*e, i| {
            inputs[i] = .{
                .name = e.name,
                .kind = e.kind.sectionPrefix(),
                .source = e.source.asString(),
                .resolved = e.resolved,
                .subdir = e.subdir,
                .version = e.version,
                .commit = e.commit,
                .license = e.license,
                .install_path = e.install_path,
                .sha256 = e.sha256,
                .transitive = e.transitive,
            };
        }
        return license.generateNotices(allocator, io, project_name, project_version, inputs);
    }
};

fn setOptDup(a: Allocator, slot: *?[]u8, value: []const u8) !void {
    const dup = try a.dupe(u8, value);
    if (slot.*) |old| a.free(old);
    slot.* = dup;
}

fn parseDepFromMap(
    a: Allocator,
    name: []const u8,
    default_kind: DepKind,
    entries: *const yaml.Map,
) !DepSpec {
    if (!isSafeName(name)) return error.InvalidName;
    var kind = default_kind;
    if (entries.getString("kind")) |ks| {
        kind = DepKind.fromString(ks) orelse default_kind;
    }

    var dep: DepSpec = blk_init: {
        if (entries.getString("source")) |ss| {
            if (SourceKind.fromString(ss)) |sk| {
                break :blk_init .{
                    .name = try a.dupe(u8, name),
                    .kind = kind,
                    .source = sk,
                };
            }
            if (looksLikeShorthandSpec(ss)) {
                break :blk_init try parseShorthandSpec(a, ss, name, kind);
            }
            return error.InvalidSource;
        } else if (entries.get("path") != null) {
            break :blk_init .{
                .name = try a.dupe(u8, name),
                .kind = kind,
                .source = .path,
            };
        } else if (entries.get("url") != null) {
            break :blk_init .{
                .name = try a.dupe(u8, name),
                .kind = kind,
                .source = .url,
            };
        } else {
            break :blk_init .{
                .name = try a.dupe(u8, name),
                .kind = kind,
                .source = .github,
            };
        }
    };
    errdefer dep.deinit(a);

    if (entries.getString("repo")) |s| {
        const split = try splitSubdir(s, 0);
        try setOptDup(a, &dep.repo, split.base);
        if (split.subdir) |sd| {
            try setOptDup(a, &dep.subdir, sd);
        }
    }
    if (entries.getString("url")) |s| {
        const start_pos = if (std.mem.indexOf(u8, s, "://")) |si|
            (std.mem.indexOfScalarPos(u8, s, si + 3, '/') orelse s.len)
        else
            0;
        const split = try splitSubdir(s, start_pos);
        try setOptDup(a, &dep.url, split.base);
        if (split.subdir) |sd| {
            try setOptDup(a, &dep.subdir, sd);
        }
    }
    if (entries.getString("path")) |s| try setOptDup(a, &dep.path, s);
    if (entries.get("subdir")) |sub_val| {
        if (!sub_val.isNull()) {
            const s = sub_val.asString() orelse return error.InvalidSubdir;
            if (!isSafeSubdir(s)) return error.InvalidSubdir;
            try setOptDup(a, &dep.subdir, s);
        }
    }
    if (entries.get("version")) |ver_val| {
        if (!ver_val.isNull()) {
            const v = ver_val.asString() orelse return error.InvalidVersion;
            var parsed_range = semver.Range.parse(a, v) catch return error.InvalidVersion;
            parsed_range.deinit(a);
            try setOptDup(a, &dep.version, v);
            if (entries.get("rev") == null) {
                if (dep.rev) |old_rev| {
                    a.free(old_rev);
                    dep.rev = null;
                }
            }
        }
    }
    if (try exactTag(a, entries)) |tag| {
        if (dep.rev) |prev| a.free(prev);
        if (dep.version) |prev| a.free(prev);
        dep.version = null;
        dep.rev = tag;
    } else if (entries.getString("rev")) |s| try setOptDup(a, &dep.rev, s);
    if (entries.getString("sha256")) |s| try setOptDup(a, &dep.sha256, s);
    if (entries.getString("build")) |s| try setOptDup(a, &dep.build_cmd, s);
    if (entries.get("limits")) |lim_val| {
        if (!lim_val.isNull()) {
            const lim_map = lim_val.asMap() orelse return error.InvalidLimits;
            dep.archive_limits = try parseDepLimitsFromMap(lim_map);
        }
    }
    if (entries.get("endpoints")) |eps_val| {
        if (!eps_val.isNull()) {
            const arr = eps_val.asList() orelse return error.InvalidEndpoint;
            for (arr) |item| {
                const ep_s = item.asString() orelse return error.InvalidEndpoint;
                if (!isSafeEndpointName(ep_s)) return error.InvalidEndpoint;
                const ep_dup = try a.dupe(u8, ep_s);
                errdefer a.free(ep_dup);
                try dep.endpoints.append(a, ep_dup);
            }
        }
    }
    if (entries.get("adapter")) |ad_val| {
        switch (ad_val.*) {
            .null_ => {},
            .string => |recipe| {
                if (!isSafeRelPath(recipe)) return error.InvalidAdapter;
                try setOptDup(a, &dep.adapter_recipe, recipe);
            },
            .map => |*amap| {
                dep.adapter_overlay = try adapter.AdapterOverlay.parseFromMap(a, amap);
            },
            else => return error.InvalidAdapter,
        }
    }
    if (entries.get("patches")) |pv| {
        if (!pv.isNull()) {
            const arr = pv.asList() orelse return error.InvalidPatch;
            try parsePatchList(a, arr, &dep.patches);
        }
    }
    if (entries.get("files")) |files_val| {
        if (!files_val.isNull()) {
            const arr = files_val.asList() orelse return error.InvalidManifest;
            for (arr) |item| {
                const fs = item.asString() orelse return error.InvalidManifest;
                const f_dup = try a.dupe(u8, fs);
                errdefer a.free(f_dup);
                try dep.files.append(a, f_dup);
            }
        }
    }
    if (entries.get("entrypoints")) |ep_val| {
        if (!ep_val.isNull()) {
            const ep_m = ep_val.asMap() orelse return error.InvalidEntrypoint;
            try parseEntrypointsMap(a, ep_m, &dep.entrypoints);
        }
    }
    if (entries.get("endpoint_overrides")) |ov_val| {
        if (!ov_val.isNull()) {
            const ov_m = ov_val.asMap() orelse return error.InvalidEntrypoint;
            try parseEntrypointsMap(a, ov_m, &dep.entrypoints);
        }
    }
    return dep;
}

/// Loads an installed dependency's own `<dep_dir>/quickpack.yaml`, falling back to
/// `<dep_dir>/.quickpack-adapted.yaml` (synthesized by the Package Adapter Layer), or `null` if absent.
pub fn loadDepManifest(allocator: Allocator, io: std.Io, dep_dir: []const u8) !?Manifest {
    const mpath = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dep_dir, MANIFEST_FILE });
    defer allocator.free(mpath);
    if (std.Io.Dir.cwd().readFileAlloc(io, mpath, allocator, .limited(4 * 1024 * 1024))) |text| {
        defer allocator.free(text);
        return try Manifest.parseFromYaml(allocator, text);
    } else |_| {}

    const apath = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dep_dir, ADAPTED_MANIFEST_FILE });
    defer allocator.free(apath);
    const atext = std.Io.Dir.cwd().readFileAlloc(io, apath, allocator, .limited(4 * 1024 * 1024)) catch return null;
    defer allocator.free(atext);
    return try Manifest.parseFromYaml(allocator, atext);
}

/// Resolves an entrypoint for a dependency on `endpoint`:
/// 1. Consumer-side specific match (exact or prefix, excluding fallback `default`)
/// 2. Installed dependency's `<dep_dir>/quickpack.yaml` specific match
/// 3. Consumer-side `default` fallback
/// 4. Installed dependency's `default` fallback
/// Returns an owned `EntrypointSpec` clone (caller must call `deinit(allocator)`), or `null` if none matched.
pub fn loadDepEntrypoint(
    allocator: Allocator,
    io: std.Io,
    dep_opt: ?*const DepSpec,
    dep_dir: []const u8,
    endpoint: []const u8,
) !?EntrypointSpec {
    if (dep_opt) |dep| {
        if (resolveSpecificEntrypointFromMap(&dep.entrypoints, endpoint)) |override_ep| {
            return try override_ep.clone(allocator);
        }
    }
    var pkg_m_opt = try loadDepManifest(allocator, io, dep_dir);
    defer if (pkg_m_opt) |*pm| pm.deinit();
    if (pkg_m_opt) |*pm| {
        if (resolveSpecificEntrypointFromMap(&pm.entrypoints, endpoint)) |pkg_ep| {
            return try pkg_ep.clone(allocator);
        }
    }
    if (dep_opt) |dep| {
        if (dep.entrypoints.get("default")) |override_def| {
            return try override_def.clone(allocator);
        }
    }
    if (pkg_m_opt) |*pm| {
        if (pm.entrypoints.get("default")) |pkg_def| {
            return try pkg_def.clone(allocator);
        }
    }
    return null;
}

fn sanitizeName(a: Allocator, raw: []const u8) ![]u8 {
    var trimmed = std.mem.trimEnd(u8, raw, "/");
    if (std.mem.endsWith(u8, trimmed, ".git")) trimmed = trimmed[0 .. trimmed.len - 4];
    const base = if (std.mem.lastIndexOfScalar(u8, trimmed, '/')) |idx| trimmed[idx + 1 ..] else trimmed;
    if (base.len == 0) return error.InvalidName;
    const out = try a.alloc(u8, base.len);
    errdefer a.free(out);
    for (base, 0..) |c, i| {
        out[i] = if (std.ascii.isAlphanumeric(c) or c == '_' or c == '-') std.ascii.toLower(c) else '_';
    }
    if (!isSafeName(out)) return error.InvalidName;
    return out;
}

const SplitSubdir = struct {
    base: []const u8,
    subdir: ?[]const u8,
};

fn splitSubdir(raw: []const u8, start_pos: usize) !SplitSubdir {
    if (start_pos <= raw.len) {
        if (std.mem.indexOfPos(u8, raw, start_pos, "//")) |ds| {
            const base = raw[0..ds];
            const sub = raw[ds + 2 ..];
            if (!isSafeSubdir(sub)) return error.InvalidSubdir;
            return .{ .base = base, .subdir = sub };
        }
    }
    return .{ .base = raw, .subdir = null };
}

fn applyShorthandRef(a: Allocator, dep: *DepSpec, ref_opt: ?[]const u8, default_rev: []const u8) !void {
    const ref_str = ref_opt orelse {
        dep.rev = try a.dupe(u8, default_rev);
        return;
    };
    if (ref_str.len == 0) return error.InvalidSpec;
    const kind = semver.classifyShorthandRef(a, ref_str) catch return error.InvalidVersion;
    switch (kind) {
        .version_range => {
            dep.version = try a.dupe(u8, ref_str);
            dep.rev = null;
        },
        .literal_ref => {
            dep.rev = try a.dupe(u8, ref_str);
            dep.version = null;
        },
    }
}

/// Parses npm/cargo/terraform-style shorthand package specs (with optional `//<subdir>` monorepo subpath
/// and `@<ref_or_semver_range>`):
/// - `backend:<metal|cuda>[@rev|^range]` -> Quicksilver GPU backend extension
/// - `hf://org/model[//subdir][@rev]` -> Hugging Face weight package
/// - `github:owner/repo[//subdir][@ref|^range]` -> GitHub kernel/lib/backend package
/// - `git+https://host/org/repo.git[//subdir][@rev|^range]` or `git:https://...` or `git+ssh://...` -> custom Git server
/// - `https://host/path/file.tar.gz[//subdir][#sha256=<hex>]` -> direct URL asset or archive
/// - `path:../local-pkg[//subdir]` -> local path package
pub fn parseShorthandSpec(
    a: Allocator,
    spec_in: []const u8,
    explicit_name: ?[]const u8,
    explicit_kind: ?DepKind,
) !DepSpec {
    var spec = spec_in;
    var sha_opt: ?[]const u8 = null;
    if (std.mem.indexOf(u8, spec, "#sha256=")) |hash_idx| {
        sha_opt = spec[hash_idx + "#sha256=".len ..];
        spec = spec[0..hash_idx];
    }

    if (explicit_name) |en| {
        if (!isSafeName(en)) return error.InvalidName;
    }

    if (std.mem.startsWith(u8, spec, "backend:")) {
        const rest = spec["backend:".len..];
        const at = std.mem.lastIndexOfScalar(u8, rest, '@');
        const bname = if (at) |i| rest[0..i] else rest;
        const ref_opt: ?[]const u8 = if (at) |i| rest[i + 1 ..] else null;
        if (std.mem.eql(u8, bname, "rdna")) {
            return error.UnsupportedBackendRdna;
        }
        if (!(std.mem.eql(u8, bname, "metal") or std.mem.eql(u8, bname, "cuda"))) {
            return error.InvalidSpec;
        }
        const nm = if (explicit_name) |en| try a.dupe(u8, en) else try std.fmt.allocPrint(a, "quick{s}", .{bname});
        var dep: DepSpec = .{ .name = nm, .kind = explicit_kind orelse .backend, .source = .github };
        errdefer dep.deinit(a);
        dep.repo = try a.dupe(u8, "quicksilver-ai/quicksilver");
        const metal = std.mem.eql(u8, bname, "metal");
        try applyShorthandRef(a, &dep, ref_opt, if (metal) "19ced5edd7dd655f4aa33b7bbeadd1a8863790a9" else "main");
        if (metal) {
            // Keep the root build layout without importing unrelated packages
            // or the root manifest (which declares libquicksilver).
            for ([_][]const u8{ "build.zig", "build.zig.zon", "include", "src", "packages/backends/quickmetal", "scripts/precompile_metallibs.sh", "THIRD-PARTY-MLX.txt" }) |path| {
                const copy = try a.dupe(u8, path);
                errdefer a.free(copy);
                try dep.files.append(a, copy);
            }
            const ep = try a.dupe(u8, "metal");
            errdefer a.free(ep);
            const lib = try a.dupe(u8, "zig-out/lib/libquickmetal.dylib");
            errdefer a.free(lib);
            const symbol = try a.dupe(u8, "qs_backend_plugin_init");
            errdefer a.free(symbol);
            // Keep compiler caches out of the installed package and its scan.
            dep.build_cmd = try a.dupe(u8,
                \\zig build quickmetal -Doptimize=ReleaseFast --cache-dir "$TMPDIR/zig"
            );
            try dep.entrypoints.put(a, ep, .{ .library = lib, .symbol = symbol });
        } else {
            dep.build_cmd = try std.fmt.allocPrint(a, "zig build quick{s} -Doptimize=ReleaseFast", .{bname});
        }
        dep.sha256 = if (sha_opt) |h| try a.dupe(u8, h) else null;
        return dep;
    }

    if (std.mem.startsWith(u8, spec, "hf://")) {
        const rest = spec["hf://".len..];
        const at = std.mem.lastIndexOfScalar(u8, rest, '@');
        const before_ref = if (at) |i| rest[0..i] else rest;
        const rev = if (at) |i| rest[i + 1 ..] else "main";
        if (rev.len == 0) return error.InvalidSpec;
        const split = try splitSubdir(before_ref, 0);
        if (!isSafeRelPath(split.base)) return error.InvalidSpec;
        const nm = if (explicit_name) |en| try a.dupe(u8, en) else try sanitizeName(a, split.subdir orelse split.base);
        var dep: DepSpec = .{ .name = nm, .kind = explicit_kind orelse .weight, .source = .hf };
        errdefer dep.deinit(a);
        dep.repo = try a.dupe(u8, split.base);
        dep.subdir = if (split.subdir) |sd| try a.dupe(u8, sd) else null;
        dep.rev = try a.dupe(u8, rev);
        dep.sha256 = if (sha_opt) |h| try a.dupe(u8, h) else null;
        return dep;
    }

    if (std.mem.startsWith(u8, spec, "github:")) {
        const rest = spec["github:".len..];
        const at = std.mem.lastIndexOfScalar(u8, rest, '@');
        const before_ref = if (at) |i| rest[0..i] else rest;
        const ref_opt: ?[]const u8 = if (at) |i| rest[i + 1 ..] else null;
        const split = try splitSubdir(before_ref, 0);
        if (!isSafeRelPath(split.base)) return error.InvalidSpec;
        const nm = if (explicit_name) |en| try a.dupe(u8, en) else try sanitizeName(a, split.subdir orelse split.base);
        var dep: DepSpec = .{ .name = nm, .kind = explicit_kind orelse .kernel, .source = .github };
        errdefer dep.deinit(a);
        dep.repo = try a.dupe(u8, split.base);
        dep.subdir = if (split.subdir) |sd| try a.dupe(u8, sd) else null;
        try applyShorthandRef(a, &dep, ref_opt, "main");
        dep.sha256 = if (sha_opt) |h| try a.dupe(u8, h) else null;
        return dep;
    }

    if (std.mem.startsWith(u8, spec, "git+") or std.mem.startsWith(u8, spec, "git:")) {
        const rest = spec[4..];
        const path_start: usize = if (std.mem.indexOf(u8, rest, "://")) |si|
            (std.mem.indexOfScalarPos(u8, rest, si + 3, '/') orelse rest.len)
        else if (std.mem.startsWith(u8, rest, "git@"))
            (std.mem.indexOfScalarPos(u8, rest, 4, ':') orelse rest.len)
        else
            return error.InvalidSpec;

        const rev_at: ?usize = if (path_start < rest.len) blk_at: {
            const local_at = std.mem.lastIndexOfScalar(u8, rest[path_start..], '@') orelse break :blk_at null;
            break :blk_at path_start + local_at;
        } else null;

        const before_ref = if (rev_at) |i| rest[0..i] else rest;
        const ref_opt: ?[]const u8 = if (rev_at) |i| rest[i + 1 ..] else null;
        const split = try splitSubdir(before_ref, path_start);
        if (!isSafeGitUrl(split.base)) return error.InvalidSpec;
        const nm = if (explicit_name) |en| try a.dupe(u8, en) else try sanitizeName(a, split.subdir orelse split.base);
        var dep: DepSpec = .{ .name = nm, .kind = explicit_kind orelse .kernel, .source = .git };
        errdefer dep.deinit(a);
        dep.url = try a.dupe(u8, split.base);
        dep.subdir = if (split.subdir) |sd| try a.dupe(u8, sd) else null;
        try applyShorthandRef(a, &dep, ref_opt, "HEAD");
        dep.sha256 = if (sha_opt) |h| try a.dupe(u8, h) else null;
        return dep;
    }

    if (localSpec(spec)) |p| {
        const decoded = if (std.mem.startsWith(u8, spec, "file:")) try decodeFilePath(a, p) else null;
        defer if (decoded) |bytes| a.free(bytes);
        const split = try splitSubdir(decoded orelse p, 0);
        if (split.base.len == 0 or split.base[0] == '-') return error.InvalidSpec;
        const nm = if (explicit_name) |en| try a.dupe(u8, en) else try sanitizeName(a, split.subdir orelse split.base);
        var dep: DepSpec = .{ .name = nm, .kind = explicit_kind orelse .lib, .source = .path };
        errdefer dep.deinit(a);
        dep.path = try a.dupe(u8, split.base);
        dep.sha256 = if (sha_opt) |h| try a.dupe(u8, h) else null;
        dep.subdir = if (split.subdir) |sd| try a.dupe(u8, sd) else null;
        return dep;
    }

    if (std.mem.startsWith(u8, spec, "https://") or std.mem.startsWith(u8, spec, "http://")) {
        const scheme_end = (std.mem.indexOf(u8, spec, "://") orelse 0) + 3;
        const path_start = std.mem.indexOfScalarPos(u8, spec, scheme_end, '/') orelse spec.len;
        const split = try splitSubdir(spec, path_start);
        if (!isSafeGitUrl(split.base)) return error.InvalidSpec;
        const nm = if (explicit_name) |en| try a.dupe(u8, en) else try sanitizeName(a, split.subdir orelse split.base);
        var dep: DepSpec = .{ .name = nm, .kind = explicit_kind orelse .asset, .source = .url };
        errdefer dep.deinit(a);
        dep.url = try a.dupe(u8, split.base);
        dep.subdir = if (split.subdir) |sd| try a.dupe(u8, sd) else null;
        dep.sha256 = if (sha_opt) |h| try a.dupe(u8, h) else null;
        return dep;
    }

    return error.InvalidSpec;
}

// ── Deterministic YAML Lockfile (`quickpack.lock`) ───────────────────────────

pub const LockEntry = struct {
    name: []u8,
    kind: DepKind,
    source: SourceKind,
    resolved: []u8,
    subdir: ?[]u8 = null,
    version: ?[]u8 = null,
    commit: ?[]u8 = null,
    adapter: ?[]u8 = null,
    license: ?[]u8 = null,
    recipe: ?[]u8 = null,
    patches: std.ArrayListUnmanaged(LockedPatch) = .empty,
    limits: ?DepLimits = null,
    install_path: []u8,
    sha256: []u8,
    /// Independently owned hex digests. Legacy locks only record sha256.
    source_sha256: ?[]u8 = null,
    identity_sha256: ?[64]u8 = null,
    request_sha256: ?[64]u8 = null,
    git_ref: ?[]u8 = null,
    prepared_sha256: ?[]u8 = null,
    transitive: bool = false,
    required_by: std.ArrayListUnmanaged([]u8) = .empty,

    pub fn deinit(self: *LockEntry, a: Allocator) void {
        a.free(self.name);
        a.free(self.resolved);
        if (self.subdir) |s| a.free(s);
        if (self.version) |s| a.free(s);
        if (self.commit) |s| a.free(s);
        if (self.adapter) |s| a.free(s);
        if (self.license) |s| a.free(s);
        if (self.recipe) |s| a.free(s);
        for (self.patches.items) |*lp| lp.deinit(a);
        self.patches.deinit(a);
        a.free(self.install_path);
        a.free(self.sha256);
        if (self.source_sha256) |digest| a.free(digest);
        if (self.git_ref) |ref| a.free(ref);
        if (self.prepared_sha256) |digest| a.free(digest);
        for (self.required_by.items) |r| a.free(r);
        self.required_by.deinit(a);
    }

    pub fn addRequester(self: *LockEntry, a: Allocator, requester: []const u8) Allocator.Error!void {
        for (self.required_by.items) |existing| {
            if (std.mem.eql(u8, existing, requester)) return;
        }
        const dup = try a.dupe(u8, requester);
        errdefer a.free(dup);
        try self.required_by.append(a, dup);
        std.mem.sort([]u8, self.required_by.items, {}, struct {
            fn lessThan(_: void, x: []u8, y: []u8) bool {
                return std.mem.lessThan(u8, x, y);
            }
        }.lessThan);
    }

    pub fn hasRequester(self: *const LockEntry, requester: []const u8) bool {
        for (self.required_by.items) |existing| {
            if (std.mem.eql(u8, existing, requester)) return true;
        }
        return false;
    }
};

pub fn validDigest(value: []const u8) bool {
    if (value.len != 64) return false;
    for (value) |c| if (!std.ascii.isHex(c)) return false;
    return true;
}

fn optionalLockDigest(a: Allocator, tbl: *const yaml.Map, key: []const u8) !?[]u8 {
    const value = tbl.get(key) orelse return null;
    const digest = value.asString() orelse return error.InvalidLockfile;
    if (!validDigest(digest)) return error.InvalidLockfile;
    return try a.dupe(u8, digest);
}

pub const Lockfile = struct {
    allocator: Allocator,
    entries: std.ArrayListUnmanaged(LockEntry) = .empty,
    resolution: ?[64]u8 = null,

    // Frame each field so target and device boundaries cannot collide.
    pub fn fingerprint(self: *const Lockfile, m: *const Manifest, endpoint: []const u8, device: ?[]const u8, builds: bool, recipes: [32]u8) ![64]u8 {
        return self.fingerprintOrder(m, endpoint, device, builds, recipes, true);
    }

    pub fn fingerprintOrder(self: *const Lockfile, m: *const Manifest, endpoint: []const u8, device: ?[]const u8, builds: bool, recipes: [32]u8, sort_lists: bool) ![64]u8 {
        const a = self.allocator;
        const project = try m.serializeOrder(a, sort_lists);
        defer a.free(project);
        var graph = self.*;
        graph.resolution = null;
        const packages = try graph.serialize(a);
        defer a.free(packages);
        var hash = std.crypto.hash.sha2.Sha256.init(.{});
        for ([_][]const u8{ "qpk-resolution-v2", project, endpoint, device orelse "", if (builds) "build" else "no-build", &recipes, packages }) |field| {
            var size: [8]u8 = undefined;
            std.mem.writeInt(u64, &size, field.len, .little);
            hash.update(&size);
            hash.update(field);
        }
        var digest: [32]u8 = undefined;
        hash.final(&digest);
        return std.fmt.bytesToHex(digest, .lower);
    }

    pub fn clearRequesters(self: *Lockfile) void {
        for (self.entries.items) |*e| {
            for (e.required_by.items) |name| self.allocator.free(name);
            e.required_by.clearRetainingCapacity();
        }
    }

    pub fn pruneUnvisited(self: *Lockfile) void {
        var i = self.entries.items.len;
        while (i > 0) {
            i -= 1;
            if (self.entries.items[i].required_by.items.len == 0) {
                var stale = self.entries.swapRemove(i);
                stale.deinit(self.allocator);
            }
        }
    }

    pub fn init(allocator: Allocator) Lockfile {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *Lockfile) void {
        for (self.entries.items) |*e| e.deinit(self.allocator);
        self.entries.deinit(self.allocator);
    }

    pub fn findEntry(self: *const Lockfile, name: []const u8) ?*const LockEntry {
        for (self.entries.items) |*e| {
            if (std.mem.eql(u8, e.name, name)) return e;
        }
        return null;
    }

    pub fn findEntryMut(self: *Lockfile, name: []const u8) ?*LockEntry {
        for (self.entries.items) |*e| {
            if (std.mem.eql(u8, e.name, name)) return e;
        }
        return null;
    }

    pub fn upsert(self: *Lockfile, entry: LockEntry) !void {
        for (self.entries.items) |*existing| {
            if (std.mem.eql(u8, existing.name, entry.name)) {
                existing.deinit(self.allocator);
                existing.* = entry;
                return;
            }
        }
        try self.entries.append(self.allocator, entry);
    }

    // Slot names are global across dependency kinds. Treat ASCII case aliases
    // as collisions so a lock remains portable to case-insensitive stores.
    fn validateSlots(self: *const Lockfile, a: Allocator) !void {
        if (self.resolution) |digest| {
            if (!validDigest(&digest)) return error.InvalidLockfile;
        }
        var slots: std.StringArrayHashMapUnmanaged(u8) = .empty;
        defer {
            for (slots.keys()) |key| a.free(key);
            slots.deinit(a);
        }
        for (self.entries.items) |e| {
            if (!isSafeName(e.name) or !std.mem.eql(u8, e.name, std.fs.path.basename(e.install_path)))
                return error.InvalidLockfile;
            if (!validDigest(e.sha256)) return error.InvalidLockfile;
            if (e.source_sha256) |digest| {
                if (!validDigest(digest)) return error.InvalidLockfile;
            }
            if (e.prepared_sha256) |digest| {
                if (!validDigest(digest)) return error.InvalidLockfile;
            }
            for (e.patches.items) |patch| {
                if (!validDigest(patch.sha256)) return error.InvalidLockfile;
            }
            if (e.limits) |limits| {
                if (limits.entries == null and limits.bytes == null) return error.InvalidLockfile;
                if ((limits.entries orelse 1) == 0 or (limits.bytes orelse 1) == 0) return error.InvalidLockfile;
            }
            const key = try a.dupe(u8, e.name);
            errdefer a.free(key);
            for (key) |*c| c.* = std.ascii.toLower(c.*);
            if (slots.contains(key)) return error.InvalidLockfile;
            try slots.put(a, key, 0);
        }
    }

    pub fn parseFromYaml(allocator: Allocator, text: []const u8) !Lockfile {
        var doc = try yaml.parse(allocator, text);
        defer doc.deinit();

        var lf = Lockfile.init(allocator);
        errdefer lf.deinit();

        const root_map = doc.asMap() orelse return error.InvalidLockfile;
        const version = root_map.getInt("version") orelse return error.InvalidLockfile;
        if (version == 2) {
            const value = root_map.getString("resolution") orelse return error.InvalidLockfile;
            if (!validDigest(value)) return error.InvalidLockfile;
            lf.resolution = value[0..64].*;
        } else if (version != 1 or root_map.get("resolution") != null) return error.InvalidLockfile;
        const pkgs = root_map.getMap("packages") orelse return error.InvalidLockfile;

        var it = pkgs.entries.iterator();
        while (it.next()) |kv| {
            const name = kv.key_ptr.*;
            if (!isSafeName(name)) return error.InvalidName;
            const tbl = kv.value_ptr.asMap() orelse return error.InvalidLockfile;
            const kind = DepKind.fromString(tbl.getString("kind") orelse return error.InvalidLockfile) orelse return error.InvalidLockfile;
            const source = SourceKind.fromString(tbl.getString("source") orelse return error.InvalidLockfile) orelse return error.InvalidLockfile;
            const n_d = try allocator.dupe(u8, name);
            errdefer allocator.free(n_d);
            const r_d = try allocator.dupe(u8, tbl.getString("resolved") orelse return error.InvalidLockfile);
            errdefer allocator.free(r_d);

            var sd_d: ?[]u8 = null;
            errdefer if (sd_d) |s| allocator.free(s);
            if (tbl.get("subdir")) |sd_val| {
                if (!sd_val.isNull()) {
                    const sd = sd_val.asString() orelse return error.InvalidSubdir;
                    if (!isSafeSubdir(sd)) return error.InvalidSubdir;
                    sd_d = try allocator.dupe(u8, sd);
                }
            }

            var ver_d: ?[]u8 = null;
            errdefer if (ver_d) |s| allocator.free(s);
            if (tbl.get("version")) |ver_val| {
                if (!ver_val.isNull()) {
                    const ver_s = ver_val.asString() orelse return error.InvalidLockfile;
                    ver_d = try allocator.dupe(u8, ver_s);
                }
            }

            var com_d: ?[]u8 = null;
            errdefer if (com_d) |s| allocator.free(s);
            if (tbl.get("commit")) |com_val| {
                if (!com_val.isNull()) {
                    const com_s = com_val.asString() orelse return error.InvalidLockfile;
                    com_d = try allocator.dupe(u8, com_s);
                }
            }

            var ad_d: ?[]u8 = null;
            errdefer if (ad_d) |s| allocator.free(s);
            if (tbl.get("adapter")) |ad_val| {
                if (!ad_val.isNull()) {
                    const ad_s = ad_val.asString() orelse return error.InvalidLockfile;
                    ad_d = try allocator.dupe(u8, ad_s);
                }
            }

            var lic_d: ?[]u8 = null;
            errdefer if (lic_d) |s| allocator.free(s);
            if (tbl.get("license")) |lic_val| {
                if (!lic_val.isNull()) {
                    const lic_s = lic_val.asString() orelse return error.InvalidLockfile;
                    lic_d = try allocator.dupe(u8, lic_s);
                }
            }

            var rec_d: ?[]u8 = null;
            errdefer if (rec_d) |s| allocator.free(s);
            if (tbl.get("recipe")) |rec_val| {
                if (!rec_val.isNull()) {
                    const rec_s = rec_val.asString() orelse return error.InvalidLockfile;
                    rec_d = try allocator.dupe(u8, rec_s);
                }
            }

            var locked_patches: std.ArrayListUnmanaged(LockedPatch) = .empty;
            errdefer {
                for (locked_patches.items) |*lp| lp.deinit(allocator);
                locked_patches.deinit(allocator);
            }
            if (tbl.get("patches")) |pv| {
                if (!pv.isNull()) {
                    const arr = pv.asList() orelse return error.InvalidLockfile;
                    for (arr) |item| {
                        const pm = item.asMap() orelse return error.InvalidLockfile;
                        const pp = pm.getString("path") orelse return error.InvalidLockfile;
                        if (!isSafePatchSourcePath(pp)) return error.InvalidPatch;
                        const ps = pm.getString("sha256") orelse return error.InvalidLockfile;
                        if (!validDigest(ps)) return error.InvalidLockfile;
                        const pp_d = try allocator.dupe(u8, pp);
                        errdefer allocator.free(pp_d);
                        const ps_d = try allocator.dupe(u8, ps);
                        errdefer allocator.free(ps_d);
                        try locked_patches.append(allocator, .{ .path = pp_d, .sha256 = ps_d });
                    }
                }
            }

            var locked_limits: ?DepLimits = null;
            if (tbl.get("limits")) |lim_val| {
                if (!lim_val.isNull()) {
                    const lim_map = lim_val.asMap() orelse return error.InvalidLockfile;
                    locked_limits = parseDepLimitsFromMap(lim_map) catch return error.InvalidLockfile;
                }
            }

            const ip_d = try allocator.dupe(u8, tbl.getString("install_path") orelse return error.InvalidLockfile);
            errdefer allocator.free(ip_d);
            const s_d = try allocator.dupe(u8, tbl.getString("sha256") orelse return error.InvalidLockfile);
            errdefer allocator.free(s_d);

            if (r_d.len == 0 or ip_d.len == 0 or !validDigest(s_d)) return error.InvalidLockfile;
            const source_digest = try optionalLockDigest(allocator, tbl, "source_sha256");
            errdefer if (source_digest) |digest| allocator.free(digest);
            const identity = try optionalLockDigest(allocator, tbl, "identity_sha256");
            defer if (identity) |digest| allocator.free(digest);
            const request = try optionalLockDigest(allocator, tbl, "request_sha256");
            defer if (request) |digest| allocator.free(digest);
            const git_ref = if (tbl.getString("git_ref")) |ref| try allocator.dupe(u8, ref) else null;
            errdefer if (git_ref) |ref| allocator.free(ref);
            const prepared_digest = try optionalLockDigest(allocator, tbl, "prepared_sha256");
            errdefer if (prepared_digest) |digest| allocator.free(digest);
            var transitive = false;
            if (tbl.get("transitive")) |tr_val| {
                if (!tr_val.isNull()) {
                    transitive = tr_val.asBool() orelse return error.InvalidLockfile;
                }
            }

            var req_by: std.ArrayListUnmanaged([]u8) = .empty;
            errdefer {
                for (req_by.items) |r| allocator.free(r);
                req_by.deinit(allocator);
            }
            if (tbl.get("required_by")) |rb_val| {
                if (!rb_val.isNull()) {
                    const arr = rb_val.asList() orelse return error.InvalidLockfile;
                    for (arr) |item| {
                        const rs = item.asString() orelse return error.InvalidLockfile;
                        const r_dup = try allocator.dupe(u8, rs);
                        errdefer allocator.free(r_dup);
                        try req_by.append(allocator, r_dup);
                    }
                }
            }

            try lf.entries.append(allocator, .{
                .name = n_d,
                .kind = kind,
                .source = source,
                .resolved = r_d,
                .subdir = sd_d,
                .version = ver_d,
                .commit = com_d,
                .adapter = ad_d,
                .license = lic_d,
                .recipe = rec_d,
                .patches = locked_patches,
                .limits = locked_limits,
                .install_path = ip_d,
                .sha256 = s_d,
                .source_sha256 = source_digest,
                .identity_sha256 = if (identity) |digest| digest[0..64].* else null,
                .request_sha256 = if (request) |digest| digest[0..64].* else null,
                .git_ref = git_ref,
                .prepared_sha256 = prepared_digest,
                .transitive = transitive,
                .required_by = req_by,
            });
        }
        try lf.validateSlots(allocator);
        return lf;
    }

    pub fn serialize(self: *const Lockfile, allocator: Allocator) ![]u8 {
        try self.validateSlots(allocator);
        var aw: std.Io.Writer.Allocating = .init(allocator);
        errdefer aw.deinit();
        const w = &aw.writer;

        try w.writeAll("# Auto-generated by quickpack (qpk). Do not edit manually.\n");
        if (self.resolution) |digest| {
            try w.print("version: 2\nresolution: \"{s}\"\n", .{&digest});
        } else {
            try w.writeAll("version: 1\n");
        }
        if (self.entries.items.len == 0) {
            try w.writeAll("packages: {}\n");
            return aw.toOwnedSlice();
        }

        const order = try allocator.alloc(usize, self.entries.items.len);
        defer allocator.free(order);
        for (order, 0..) |*slot, i| slot.* = i;
        std.mem.sort(usize, order, self.entries.items, struct {
            fn lessThan(items: []const LockEntry, a: usize, b: usize) bool {
                return std.mem.lessThan(u8, items[a].name, items[b].name);
            }
        }.lessThan);

        try w.writeAll("packages:\n");
        for (order) |ei| {
            const e = &self.entries.items[ei];
            try w.writeAll("  ");
            try yaml.writeYamlString(w, e.name);
            try w.writeAll(":\n    kind: ");
            try yaml.writeYamlString(w, e.kind.sectionPrefix());
            try w.writeAll("\n    source: ");
            try yaml.writeYamlString(w, e.source.asString());
            try w.writeAll("\n    resolved: ");
            try yaml.writeYamlString(w, e.resolved);
            if (e.subdir) |sd| {
                try w.writeAll("\n    subdir: ");
                try yaml.writeYamlString(w, sd);
            }
            if (e.version) |ver| {
                try w.writeAll("\n    version: ");
                try yaml.writeYamlString(w, ver);
            }
            if (e.identity_sha256) |digest| {
                try w.writeAll("\n    identity_sha256: ");
                try yaml.writeYamlString(w, &digest);
            }
            if (e.request_sha256) |digest| {
                try w.writeAll("\n    request_sha256: ");
                try yaml.writeYamlString(w, &digest);
            }
            if (e.git_ref) |ref| {
                try w.writeAll("\n    git_ref: ");
                try yaml.writeYamlString(w, ref);
            }
            if (e.commit) |com| {
                try w.writeAll("\n    commit: ");
                try yaml.writeYamlString(w, com);
            }
            if (e.adapter) |ad| {
                try w.writeAll("\n    adapter: ");
                try yaml.writeYamlString(w, ad);
            }
            if (e.license) |lic| {
                try w.writeAll("\n    license: ");
                try yaml.writeYamlString(w, lic);
            }
            if (e.recipe) |rec| {
                try w.writeAll("\n    recipe: ");
                try yaml.writeYamlString(w, rec);
            }
            if (e.patches.items.len > 0) {
                try w.writeAll("\n    patches:");
                for (e.patches.items) |lp| {
                    try w.writeAll("\n      - path: ");
                    try yaml.writeYamlString(w, lp.path);
                    try w.writeAll("\n        sha256: ");
                    try yaml.writeYamlString(w, lp.sha256);
                }
            }
            if (e.limits) |limits| {
                try w.writeAll("\n    limits:");
                if (limits.entries) |n| try w.print("\n      entries: {d}", .{n});
                if (limits.bytes) |n| try w.print("\n      bytes: {d}", .{n});
            }
            try w.writeAll("\n    install_path: ");
            try yaml.writeYamlString(w, e.install_path);
            try w.writeAll("\n    sha256: ");
            try yaml.writeYamlString(w, e.sha256);
            if (e.source_sha256) |digest| {
                try w.writeAll("\n    source_sha256: ");
                try yaml.writeYamlString(w, digest);
            }
            if (e.prepared_sha256) |digest| {
                try w.writeAll("\n    prepared_sha256: ");
                try yaml.writeYamlString(w, digest);
            }
            if (e.transitive) {
                try w.writeAll("\n    transitive: true");
            }
            if (e.required_by.items.len > 0) {
                const rb_order = try allocator.alloc(usize, e.required_by.items.len);
                defer allocator.free(rb_order);
                for (rb_order, 0..) |*slot, i| slot.* = i;
                std.mem.sort(usize, rb_order, e.required_by.items, struct {
                    fn lessThan(items: []const []u8, a: usize, b: usize) bool {
                        return std.mem.lessThan(u8, items[a], items[b]);
                    }
                }.lessThan);
                try w.writeAll("\n    required_by:");
                for (rb_order) |ri| {
                    try w.writeAll("\n      - ");
                    try yaml.writeYamlString(w, e.required_by.items[ri]);
                }
            }
            try w.writeByte('\n');
        }
        return aw.toOwnedSlice();
    }

    /// Deterministically generates `THIRD_PARTY_NOTICES.md` for all direct + transitive entries in this lockfile.
    pub fn generateNotices(
        self: *const Lockfile,
        allocator: Allocator,
        io: std.Io,
        project_name: []const u8,
        project_version: []const u8,
    ) ![]u8 {
        const inputs = try allocator.alloc(license.NoticeEntryInput, self.entries.items.len);
        defer allocator.free(inputs);
        for (self.entries.items, 0..) |*e, i| {
            inputs[i] = .{
                .name = e.name,
                .kind = e.kind.sectionPrefix(),
                .source = e.source.asString(),
                .resolved = e.resolved,
                .subdir = e.subdir,
                .version = e.version,
                .commit = e.commit,
                .license = e.license,
                .install_path = e.install_path,
                .sha256 = e.sha256,
                .transitive = e.transitive,
            };
        }
        return license.generateNotices(allocator, io, project_name, project_version, inputs);
    }
};

test "Q1 rejects unsupported schemas and incomplete locks" {
    const a = std.testing.allocator;
    for ([_][]const u8{ "", "version: 1\n", "version: 9\npackages: {}\n", "version: 1\npackages:\n  foo: {}\n" }) |bad| {
        try std.testing.expectError(error.InvalidLockfile, Lockfile.parseFromYaml(a, bad));
    }
    try std.testing.expectError(error.InvalidManifest, Manifest.parseFromYaml(a, "schema: 9\n"));
}

test "Q1 migrate v1, bind target and build mode, canonical round trip" {
    const a = std.testing.allocator;
    var lf = try Lockfile.parseFromYaml(a, "version: 1\npackages: {}\n");
    defer lf.deinit();
    try std.testing.expect(lf.resolution == null);
    var m = try Manifest.parseFromYaml(a, "package:\n  name: demo\n");
    defer m.deinit();
    const recipes: [32]u8 = @splat(0);
    lf.resolution = try lf.fingerprint(&m, "metal", null, true, recipes);
    const bytes = try lf.serialize(a);
    defer a.free(bytes);
    var parsed = try Lockfile.parseFromYaml(a, bytes);
    defer parsed.deinit();
    const again = try parsed.serialize(a);
    defer a.free(again);
    try std.testing.expectEqualStrings(bytes, again);
    const same = try parsed.fingerprint(&m, "metal", null, true, recipes);
    const other = try parsed.fingerprint(&m, "cpu", null, true, recipes);
    const skipped = try parsed.fingerprint(&m, "metal", null, false, recipes);
    try std.testing.expectEqualStrings(&parsed.resolution.?, &same);
    try std.testing.expect(!std.mem.eql(u8, &same, &other));
    try std.testing.expect(!std.mem.eql(u8, &same, &skipped));
}

test "Q1 optional source and prepared digests round trip and reject malformed values" {
    const a = std.testing.allocator;
    const source = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const prepared = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    const base = "version: 1\npackages:\n  demo:\n    kind: libs\n    source: path\n    resolved: upstream\n    install_path: .quickpack/libs/demo\n    sha256: " ++ prepared ++ "\n";
    const with_source = base ++ "    source_sha256: " ++ source ++ "\n";
    const with_both = with_source ++ "    prepared_sha256: " ++ prepared ++ "\n";
    const prepared_only = base ++ "    prepared_sha256: " ++ prepared ++ "\n";
    for ([_][]const u8{ base, with_source, prepared_only, with_both }, 0..) |fixture, i| {
        var lf = try Lockfile.parseFromYaml(a, fixture);
        defer lf.deinit();
        const bytes = try lf.serialize(a);
        defer a.free(bytes);
        var parsed = try Lockfile.parseFromYaml(a, bytes);
        defer parsed.deinit();
        const entry = parsed.findEntry("demo").?;
        try std.testing.expectEqualStrings(if (i == 1 or i == 3) source else "", entry.source_sha256 orelse "");
        try std.testing.expectEqualStrings(if (i > 1) prepared else "", entry.prepared_sha256 orelse "");
        const again = try parsed.serialize(a);
        defer a.free(again);
        try std.testing.expectEqualStrings(bytes, again);
        if (entry.prepared_sha256) |digest| {
            digest[0] = 'x';
            try std.testing.expectError(error.InvalidLockfile, parsed.serialize(a));
        }
    }
    for ([_][]const u8{
        base ++ "    source_sha256: null\n",
        base ++ "    source_sha256: short\n",
        with_source ++ "    prepared_sha256: " ++ source ++ "a\n",
        with_source ++ "    prepared_sha256: z" ++ source[1..] ++ "\n",
        base ++ "  other:\n    kind: libs\n    source: path\n    resolved: other\n    install_path: .quickpack/libs/demo\n    sha256: " ++ source ++ "\n",
        base ++ "  Demo:\n    kind: libs\n    source: path\n    resolved: other\n    install_path: .quickpack/libs/Demo\n    sha256: " ++ source ++ "\n",
    }) |bad| {
        try std.testing.expectError(error.InvalidLockfile, Lockfile.parseFromYaml(a, bad));
    }
}
