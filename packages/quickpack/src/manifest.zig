//! `quickpack.yaml` manifest and `quickpack.lock` lockfile schema, per-endpoint module
//! entrypoint resolution, shorthand spec parser, and deterministic YAML serializer.

const std = @import("std");
const builtin = @import("builtin");
const yaml = @import("yaml.zig");

const Allocator = std.mem.Allocator;

pub const MANIFEST_FILE = "quickpack.yaml";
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

fn deinitEntrypointMap(map: *EntrypointMap, a: Allocator) void {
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

fn parseEntrypointsMap(a: Allocator, src_map: *const yaml.Map, dst: *EntrypointMap) !void {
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

fn writeSortedEntrypoints(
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

// ── Manifest Schema ──────────────────────────────────────────────────────────

pub const DepSpec = struct {
    name: []u8,
    kind: DepKind = .asset,
    source: SourceKind = .github,
    repo: ?[]u8 = null,
    url: ?[]u8 = null,
    path: ?[]u8 = null,
    rev: ?[]u8 = null,
    sha256: ?[]u8 = null,
    build_cmd: ?[]u8 = null,
    files: std.ArrayListUnmanaged([]u8) = .empty,
    entrypoints: EntrypointMap = .empty,

    pub fn deinit(self: *DepSpec, a: Allocator) void {
        a.free(self.name);
        if (self.repo) |s| a.free(s);
        if (self.url) |s| a.free(s);
        if (self.path) |s| a.free(s);
        if (self.rev) |s| a.free(s);
        if (self.sha256) |s| a.free(s);
        if (self.build_cmd) |s| a.free(s);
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
        var aw: std.Io.Writer.Allocating = .init(allocator);
        errdefer aw.deinit();
        const w = &aw.writer;

        try w.writeAll("package:\n  name: ");
        try yaml.writeYamlString(w, self.name);
        try w.writeAll("\n  version: ");
        try yaml.writeYamlString(w, self.version);
        try w.writeByte('\n');
        if (self.description) |d| {
            try w.writeAll("  description: ");
            try yaml.writeYamlString(w, d);
            try w.writeByte('\n');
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
                if (d.files.items.len > 0) {
                    try w.writeAll("    files:\n");
                    for (d.files.items) |f| {
                        try w.writeAll("      - ");
                        try yaml.writeYamlString(w, f);
                        try w.writeByte('\n');
                    }
                }
                if (d.entrypoints.count() > 0) {
                    try w.writeAll("    entrypoints:\n");
                    try writeSortedEntrypoints(w, allocator, &d.entrypoints, "    ");
                }
            }
        }

        return aw.toOwnedSlice();
    }
};

fn parseDepFromMap(
    a: Allocator,
    name: []const u8,
    default_kind: DepKind,
    entries: *const yaml.Map,
) !DepSpec {
    if (!isSafeName(name)) return error.InvalidName;
    var dep: DepSpec = .{
        .name = try a.dupe(u8, name),
        .kind = default_kind,
        .source = .github,
    };
    errdefer dep.deinit(a);

    if (entries.getString("kind")) |ks| {
        dep.kind = DepKind.fromString(ks) orelse default_kind;
    }
    if (entries.getString("source")) |ss| {
        dep.source = SourceKind.fromString(ss) orelse return error.InvalidSource;
    } else if (entries.get("path") != null) {
        dep.source = .path;
    } else if (entries.get("url") != null) {
        dep.source = .url;
    }
    if (entries.getString("repo")) |s| dep.repo = try a.dupe(u8, s);
    if (entries.getString("url")) |s| dep.url = try a.dupe(u8, s);
    if (entries.getString("path")) |s| dep.path = try a.dupe(u8, s);
    if (entries.getString("rev")) |s| dep.rev = try a.dupe(u8, s);
    if (entries.getString("sha256")) |s| dep.sha256 = try a.dupe(u8, s);
    if (entries.getString("build")) |s| dep.build_cmd = try a.dupe(u8, s);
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

/// Loads an installed dependency's own `<dep_dir>/quickpack.yaml`, returning `null` if absent.
pub fn loadDepManifest(allocator: Allocator, io: std.Io, dep_dir: []const u8) !?Manifest {
    const mpath = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dep_dir, MANIFEST_FILE });
    defer allocator.free(mpath);
    const text = std.Io.Dir.cwd().readFileAlloc(io, mpath, allocator, .limited(4 * 1024 * 1024)) catch return null;
    defer allocator.free(text);
    return try Manifest.parseFromYaml(allocator, text);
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

/// Parses npm/cargo-style shorthand package specs:
/// - `backend:<metal|cuda|rdna4|hip>[@rev]` -> Quicksilver GPU backend extension
/// - `hf://org/model@rev` -> Hugging Face weight package
/// - `github:owner/repo@ref` -> GitHub kernel/lib package
/// - `git+https://host/org/repo.git@rev` or `git+ssh://...` -> custom Git server
/// - `https://host/path/file.bin#sha256=<hex>` -> direct URL asset
/// - `path:../local-pkg` -> local path package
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
        const rev = if (at) |i| rest[i + 1 ..] else "main";
        if (std.mem.eql(u8, bname, "rdna")) {
            return error.UnsupportedBackendRdna;
        }
        if (!(std.mem.eql(u8, bname, "metal") or std.mem.eql(u8, bname, "cuda") or
            std.mem.eql(u8, bname, "rdna4") or std.mem.eql(u8, bname, "hip")))
        {
            return error.InvalidSpec;
        }
        const nm = if (explicit_name) |en| try a.dupe(u8, en) else try std.fmt.allocPrint(a, "quick{s}", .{bname});
        var dep: DepSpec = .{ .name = nm, .kind = explicit_kind orelse .backend, .source = .github };
        errdefer dep.deinit(a);
        dep.repo = try a.dupe(u8, "quicksilver-ai/quicksilver");
        dep.rev = try a.dupe(u8, rev);
        dep.build_cmd = try std.fmt.allocPrint(a, "zig build quick{s} -Doptimize=ReleaseFast", .{bname});
        dep.sha256 = if (sha_opt) |h| try a.dupe(u8, h) else null;
        return dep;
    }

    if (std.mem.startsWith(u8, spec, "hf://")) {
        const rest = spec["hf://".len..];
        const at = std.mem.lastIndexOfScalar(u8, rest, '@');
        const repo = if (at) |i| rest[0..i] else rest;
        const rev = if (at) |i| rest[i + 1 ..] else "main";
        const nm = if (explicit_name) |en| try a.dupe(u8, en) else try sanitizeName(a, repo);
        var dep: DepSpec = .{ .name = nm, .kind = explicit_kind orelse .weight, .source = .hf };
        errdefer dep.deinit(a);
        dep.repo = try a.dupe(u8, repo);
        dep.rev = try a.dupe(u8, rev);
        dep.sha256 = if (sha_opt) |h| try a.dupe(u8, h) else null;
        return dep;
    }

    if (std.mem.startsWith(u8, spec, "github:")) {
        const rest = spec["github:".len..];
        const at = std.mem.lastIndexOfScalar(u8, rest, '@');
        const repo = if (at) |i| rest[0..i] else rest;
        const rev = if (at) |i| rest[i + 1 ..] else "main";
        const nm = if (explicit_name) |en| try a.dupe(u8, en) else try sanitizeName(a, repo);
        var dep: DepSpec = .{ .name = nm, .kind = explicit_kind orelse .kernel, .source = .github };
        errdefer dep.deinit(a);
        dep.repo = try a.dupe(u8, repo);
        dep.rev = try a.dupe(u8, rev);
        dep.sha256 = if (sha_opt) |h| try a.dupe(u8, h) else null;
        return dep;
    }

    if (std.mem.startsWith(u8, spec, "git+")) {
        const rest = spec["git+".len..];
        const scheme_end = if (std.mem.indexOf(u8, rest, "://")) |si| si + 3 else 0;
        const first_slash = std.mem.indexOfScalarPos(u8, rest, scheme_end, '/') orelse rest.len;
        const rev_at = if (first_slash < rest.len) std.mem.indexOfScalarPos(u8, rest, first_slash, '@') else null;
        const url = if (rev_at) |i| rest[0..i] else rest;
        const rev = if (rev_at) |i| rest[i + 1 ..] else "HEAD";
        if (!isSafeGitUrl(url)) return error.InvalidSpec;
        const nm = if (explicit_name) |en| try a.dupe(u8, en) else try sanitizeName(a, url);
        var dep: DepSpec = .{ .name = nm, .kind = explicit_kind orelse .kernel, .source = .git };
        errdefer dep.deinit(a);
        dep.url = try a.dupe(u8, url);
        dep.rev = try a.dupe(u8, rev);
        dep.sha256 = if (sha_opt) |h| try a.dupe(u8, h) else null;
        return dep;
    }

    if (std.mem.startsWith(u8, spec, "path:")) {
        const p = spec["path:".len..];
        const nm = if (explicit_name) |en| try a.dupe(u8, en) else try sanitizeName(a, p);
        var dep: DepSpec = .{ .name = nm, .kind = explicit_kind orelse .lib, .source = .path };
        errdefer dep.deinit(a);
        dep.path = try a.dupe(u8, p);
        return dep;
    }

    if (std.mem.startsWith(u8, spec, "https://") or std.mem.startsWith(u8, spec, "http://")) {
        if (!isSafeGitUrl(spec)) return error.InvalidSpec;
        const nm = if (explicit_name) |en| try a.dupe(u8, en) else try sanitizeName(a, spec);
        var dep: DepSpec = .{ .name = nm, .kind = explicit_kind orelse .asset, .source = .url };
        errdefer dep.deinit(a);
        dep.url = try a.dupe(u8, spec);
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
    install_path: []u8,
    sha256: []u8,

    pub fn deinit(self: *LockEntry, a: Allocator) void {
        a.free(self.name);
        a.free(self.resolved);
        a.free(self.install_path);
        a.free(self.sha256);
    }
};

pub const Lockfile = struct {
    allocator: Allocator,
    entries: std.ArrayListUnmanaged(LockEntry) = .empty,

    pub fn init(allocator: Allocator) Lockfile {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *Lockfile) void {
        for (self.entries.items) |*e| e.deinit(self.allocator);
        self.entries.deinit(self.allocator);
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

    pub fn parseFromYaml(allocator: Allocator, text: []const u8) !Lockfile {
        var doc = try yaml.parse(allocator, text);
        defer doc.deinit();

        var lf = Lockfile.init(allocator);
        errdefer lf.deinit();

        if (doc.root.isNull()) return lf;
        const root_map = doc.asMap() orelse return error.InvalidLockfile;
        const pkgs = root_map.getMap("packages") orelse return lf;

        var it = pkgs.entries.iterator();
        while (it.next()) |kv| {
            const name = kv.key_ptr.*;
            if (!isSafeName(name)) return error.InvalidName;
            const tbl = kv.value_ptr.asMap() orelse return error.InvalidLockfile;
            const kind = DepKind.fromString(tbl.getString("kind") orelse "asset") orelse .asset;
            const source = SourceKind.fromString(tbl.getString("source") orelse "url") orelse .url;
            const n_d = try allocator.dupe(u8, name);
            errdefer allocator.free(n_d);
            const r_d = try allocator.dupe(u8, tbl.getString("resolved") orelse "");
            errdefer allocator.free(r_d);
            const ip_d = try allocator.dupe(u8, tbl.getString("install_path") orelse "");
            errdefer allocator.free(ip_d);
            const s_d = try allocator.dupe(u8, tbl.getString("sha256") orelse "");
            errdefer allocator.free(s_d);
            try lf.entries.append(allocator, .{
                .name = n_d,
                .kind = kind,
                .source = source,
                .resolved = r_d,
                .install_path = ip_d,
                .sha256 = s_d,
            });
        }
        return lf;
    }

    pub fn serialize(self: *const Lockfile, allocator: Allocator) ![]u8 {
        var aw: std.Io.Writer.Allocating = .init(allocator);
        errdefer aw.deinit();
        const w = &aw.writer;

        try w.writeAll("# Auto-generated by quickpack (qpk). Do not edit manually.\nversion: 1\n");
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
            const e = self.entries.items[ei];
            try w.writeAll("  ");
            try yaml.writeYamlString(w, e.name);
            try w.writeAll(":\n    kind: ");
            try yaml.writeYamlString(w, e.kind.sectionPrefix());
            try w.writeAll("\n    source: ");
            try yaml.writeYamlString(w, e.source.asString());
            try w.writeAll("\n    resolved: ");
            try yaml.writeYamlString(w, e.resolved);
            try w.writeAll("\n    install_path: ");
            try yaml.writeYamlString(w, e.install_path);
            try w.writeAll("\n    sha256: ");
            try yaml.writeYamlString(w, e.sha256);
            try w.writeByte('\n');
        }
        return aw.toOwnedSlice();
    }
};
