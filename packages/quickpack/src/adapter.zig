//! Package Adapter Layer for `quickpack` (`qpk`).
//!
//! Allows `qpk` to pull in, synthesize manifests for, build, and expose non-Quicksilver
//! upstream packages (Cargo/Rust, CMake/C/C++/HIP/CUDA, Zig `build.zig`/`build.zig.zon`,
//! Make, HuggingFace weights/tokenizers, or raw C-ABI libraries) WITHOUT forking upstream repos.
//!
//! 3-Tier Adaptation Pipeline (`detectAndSynthesize`):
//! - Tier 1: Native `quickpack.yaml` inside the package (when no forced overlay is provided) -> `.native_quickpack`
//! - Tier 2: Explicit `AdapterOverlay` (inline `adapter:` YAML map in `quickpack.yaml` or external recipe YAML)
//! - Tier 3: Zero-config auto-detection (`Cargo.toml`, `CMakeLists.txt`, `build.zig`/`build.zig.zon`,
//!           `Makefile`, HF `config.json` + weights/tokenizer, or `.raw_asset` fallback)

const std = @import("std");
const builtin = @import("builtin");
const yaml = @import("yaml.zig");
const manifest = @import("manifest.zig");
const semver = @import("semver.zig");
const license = @import("license.zig");

const Allocator = std.mem.Allocator;

pub const ADAPTED_MANIFEST_FILE = ".quickpack-adapted.yaml";

pub const AdapterKind = enum {
    native_quickpack,
    overlay,
    cargo,
    cmake,
    zig_pkg,
    make,
    hf_model,
    raw_asset,

    pub fn asString(self: AdapterKind) []const u8 {
        return switch (self) {
            .native_quickpack => "native_quickpack",
            .overlay => "overlay",
            .cargo => "cargo",
            .cmake => "cmake",
            .zig_pkg => "zig_pkg",
            .make => "make",
            .hf_model => "hf_model",
            .raw_asset => "raw_asset",
        };
    }

    pub fn fromString(s: []const u8) ?AdapterKind {
        if (std.mem.eql(u8, s, "native_quickpack") or std.mem.eql(u8, s, "native")) return .native_quickpack;
        if (std.mem.eql(u8, s, "overlay") or std.mem.eql(u8, s, "custom")) return .overlay;
        if (std.mem.eql(u8, s, "cargo") or std.mem.eql(u8, s, "rust")) return .cargo;
        if (std.mem.eql(u8, s, "cmake") or std.mem.eql(u8, s, "cpp") or std.mem.eql(u8, s, "c++")) return .cmake;
        if (std.mem.eql(u8, s, "zig_pkg") or std.mem.eql(u8, s, "zig")) return .zig_pkg;
        if (std.mem.eql(u8, s, "make")) return .make;
        if (std.mem.eql(u8, s, "hf_model") or std.mem.eql(u8, s, "hf")) return .hf_model;
        if (std.mem.eql(u8, s, "raw_asset") or std.mem.eql(u8, s, "raw")) return .raw_asset;
        return null;
    }
};

fn isSafeLanguageName(s: []const u8) bool {
    if (s.len == 0 or s.len > 32) return false;
    for (s) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '_' or c == '-' or c == '+')) return false;
    }
    return true;
}

fn isSafeEnvValue(s: []const u8) bool {
    for (s) |c| {
        if (c == 0 or c == '\n' or c == '\r') return false;
    }
    return true;
}

fn lstatFileTypeZ(path_z: [*:0]const u8) ?u32 {
    if (builtin.os.tag == .linux) {
        var stx: std.os.linux.Statx = undefined;
        const rc = std.os.linux.statx(
            std.posix.AT.FDCWD,
            path_z,
            std.os.linux.AT.SYMLINK_NOFOLLOW,
            .{ .TYPE = true },
            &stx,
        );
        if (std.os.linux.errno(rc) != .SUCCESS) return null;
        return stx.mode & std.c.S.IFMT;
    } else {
        var st: std.c.Stat = undefined;
        const rc = std.c.fstatat(std.posix.AT.FDCWD, path_z, &st, std.c.AT.SYMLINK_NOFOLLOW);
        if (std.posix.errno(rc) != .SUCCESS) return null;
        return @as(u32, @intCast(st.mode)) & std.c.S.IFMT;
    }
}

fn isRegularFileNoFollow(allocator: Allocator, path: []const u8) bool {
    const pz = allocator.dupeSentinel(u8, path, 0) catch return false;
    defer allocator.free(pz);
    const ftype = lstatFileTypeZ(pz.ptr) orelse return false;
    return ftype == std.c.S.IFREG;
}

fn fileInDirIsReg(allocator: Allocator, dir: []const u8, filename: []const u8) bool {
    const full = std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir, filename }) catch return false;
    defer allocator.free(full);
    return isRegularFileNoFollow(allocator, full);
}

fn readRegularFileAlloc(allocator: Allocator, io: std.Io, path: []const u8) ?[]u8 {
    if (!isRegularFileNoFollow(allocator, path)) return null;
    return std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(2 * 1024 * 1024)) catch null;
}

fn dirHasWeightFile(allocator: Allocator, dir_path: []const u8) bool {
    const dir_z = allocator.dupeSentinel(u8, dir_path, 0) catch return false;
    defer allocator.free(dir_z);
    const dir = std.c.opendir(dir_z.ptr) orelse return false;
    defer _ = std.c.closedir(dir);

    while (std.c.readdir(dir)) |ent| {
        const name = std.mem.sliceTo(&ent.name, 0);
        if (std.ascii.endsWithIgnoreCase(name, ".safetensors") or std.ascii.endsWithIgnoreCase(name, ".gguf")) {
            return true;
        }
    }
    return false;
}

// ── Extra Synthetic Transitive Dependencies ──────────────────────────────────

pub const ExtraDep = struct {
    name: []u8,
    kind: manifest.DepKind = .lib,
    source: manifest.SourceKind = .github,
    repo: ?[]u8 = null,
    url: ?[]u8 = null,
    path: ?[]u8 = null,
    subdir: ?[]u8 = null,
    version: ?[]u8 = null,
    rev: ?[]u8 = null,
    sha256: ?[]u8 = null,
    build_cmd: ?[]u8 = null,

    pub fn deinit(self: *ExtraDep, a: Allocator) void {
        a.free(self.name);
        if (self.repo) |s| a.free(s);
        if (self.url) |s| a.free(s);
        if (self.path) |s| a.free(s);
        if (self.subdir) |s| a.free(s);
        if (self.version) |s| a.free(s);
        if (self.rev) |s| a.free(s);
        if (self.sha256) |s| a.free(s);
        if (self.build_cmd) |s| a.free(s);
    }

    pub fn clone(self: *const ExtraDep, a: Allocator) Allocator.Error!ExtraDep {
        const name_d = try a.dupe(u8, self.name);
        errdefer a.free(name_d);
        const repo_d = if (self.repo) |s| try a.dupe(u8, s) else null;
        errdefer if (repo_d) |s| a.free(s);
        const url_d = if (self.url) |s| try a.dupe(u8, s) else null;
        errdefer if (url_d) |s| a.free(s);
        const path_d = if (self.path) |s| try a.dupe(u8, s) else null;
        errdefer if (path_d) |s| a.free(s);
        const sub_d = if (self.subdir) |s| try a.dupe(u8, s) else null;
        errdefer if (sub_d) |s| a.free(s);
        const ver_d = if (self.version) |s| try a.dupe(u8, s) else null;
        errdefer if (ver_d) |s| a.free(s);
        const rev_d = if (self.rev) |s| try a.dupe(u8, s) else null;
        errdefer if (rev_d) |s| a.free(s);
        const sha_d = if (self.sha256) |s| try a.dupe(u8, s) else null;
        errdefer if (sha_d) |s| a.free(s);
        const build_d = if (self.build_cmd) |s| try a.dupe(u8, s) else null;
        return .{
            .name = name_d,
            .kind = self.kind,
            .source = self.source,
            .repo = repo_d,
            .url = url_d,
            .path = path_d,
            .subdir = sub_d,
            .version = ver_d,
            .rev = rev_d,
            .sha256 = sha_d,
            .build_cmd = build_d,
        };
    }

    pub fn toDepSpec(self: *const ExtraDep, a: Allocator) Allocator.Error!manifest.DepSpec {
        const name_d = try a.dupe(u8, self.name);
        errdefer a.free(name_d);
        const repo_d = if (self.repo) |s| try a.dupe(u8, s) else null;
        errdefer if (repo_d) |s| a.free(s);
        const url_d = if (self.url) |s| try a.dupe(u8, s) else null;
        errdefer if (url_d) |s| a.free(s);
        const path_d = if (self.path) |s| try a.dupe(u8, s) else null;
        errdefer if (path_d) |s| a.free(s);
        const sub_d = if (self.subdir) |s| try a.dupe(u8, s) else null;
        errdefer if (sub_d) |s| a.free(s);
        const ver_d = if (self.version) |s| try a.dupe(u8, s) else null;
        errdefer if (ver_d) |s| a.free(s);
        const rev_d = if (self.rev) |s| try a.dupe(u8, s) else null;
        errdefer if (rev_d) |s| a.free(s);
        const sha_d = if (self.sha256) |s| try a.dupe(u8, s) else null;
        errdefer if (sha_d) |s| a.free(s);
        const build_d = if (self.build_cmd) |s| try a.dupe(u8, s) else null;
        return .{
            .name = name_d,
            .kind = self.kind,
            .source = self.source,
            .repo = repo_d,
            .url = url_d,
            .path = path_d,
            .subdir = sub_d,
            .version = ver_d,
            .rev = rev_d,
            .sha256 = sha_d,
            .build_cmd = build_d,
        };
    }

    fn fromDepSpec(a: Allocator, d: *const manifest.DepSpec) Allocator.Error!ExtraDep {
        const name_d = try a.dupe(u8, d.name);
        errdefer a.free(name_d);
        const repo_d = if (d.repo) |s| try a.dupe(u8, s) else null;
        errdefer if (repo_d) |s| a.free(s);
        const url_d = if (d.url) |s| try a.dupe(u8, s) else null;
        errdefer if (url_d) |s| a.free(s);
        const path_d = if (d.path) |s| try a.dupe(u8, s) else null;
        errdefer if (path_d) |s| a.free(s);
        const sub_d = if (d.subdir) |s| try a.dupe(u8, s) else null;
        errdefer if (sub_d) |s| a.free(s);
        const ver_d = if (d.version) |s| try a.dupe(u8, s) else null;
        errdefer if (ver_d) |s| a.free(s);
        const rev_d = if (d.rev) |s| try a.dupe(u8, s) else null;
        errdefer if (rev_d) |s| a.free(s);
        const sha_d = if (d.sha256) |s| try a.dupe(u8, s) else null;
        errdefer if (sha_d) |s| a.free(s);
        const build_d = if (d.build_cmd) |s| try a.dupe(u8, s) else null;
        return .{
            .name = name_d,
            .kind = d.kind,
            .source = d.source,
            .repo = repo_d,
            .url = url_d,
            .path = path_d,
            .subdir = sub_d,
            .version = ver_d,
            .rev = rev_d,
            .sha256 = sha_d,
            .build_cmd = build_d,
        };
    }
};

fn parseExtraDepFromMap(a: Allocator, dep_name: []const u8, dmap: *const yaml.Map) !ExtraDep {
    var kind: manifest.DepKind = .lib;
    if (dmap.getString("kind")) |ks| {
        kind = manifest.DepKind.fromString(ks) orelse .lib;
    }

    var ed: ExtraDep = blk_ed: {
        if (dmap.getString("source")) |ss| {
            if (manifest.SourceKind.fromString(ss)) |sk| {
                break :blk_ed .{
                    .name = try a.dupe(u8, dep_name),
                    .kind = kind,
                    .source = sk,
                };
            }
            if (manifest.looksLikeShorthandSpec(ss)) {
                var ds = try manifest.parseShorthandSpec(a, ss, dep_name, kind);
                defer ds.deinit(a);
                break :blk_ed try ExtraDep.fromDepSpec(a, &ds);
            }
            return error.InvalidSource;
        } else if (dmap.get("path") != null) {
            break :blk_ed .{ .name = try a.dupe(u8, dep_name), .kind = kind, .source = .path };
        } else if (dmap.get("url") != null) {
            break :blk_ed .{ .name = try a.dupe(u8, dep_name), .kind = kind, .source = .url };
        } else {
            break :blk_ed .{ .name = try a.dupe(u8, dep_name), .kind = kind, .source = .github };
        }
    };
    errdefer ed.deinit(a);

    if (dmap.getString("repo")) |s| {
        const d = try a.dupe(u8, s);
        if (ed.repo) |old| a.free(old);
        ed.repo = d;
    }
    if (dmap.getString("url")) |s| {
        const d = try a.dupe(u8, s);
        if (ed.url) |old| a.free(old);
        ed.url = d;
    }
    if (dmap.getString("path")) |s| {
        const d = try a.dupe(u8, s);
        if (ed.path) |old| a.free(old);
        ed.path = d;
    }
    if (dmap.get("subdir")) |sv| {
        if (!sv.isNull()) {
            const s = sv.asString() orelse return error.InvalidSubdir;
            if (!manifest.isSafeSubdir(s)) return error.InvalidSubdir;
            const d = try a.dupe(u8, s);
            if (ed.subdir) |old| a.free(old);
            ed.subdir = d;
        }
    }
    if (dmap.get("version")) |vv| {
        if (!vv.isNull()) {
            const v = vv.asString() orelse return error.InvalidVersion;
            var r = semver.Range.parse(a, v) catch return error.InvalidVersion;
            r.deinit(a);
            const d = try a.dupe(u8, v);
            if (ed.version) |old| a.free(old);
            ed.version = d;
        }
    }
    if (dmap.getString("rev")) |s| {
        const d = try a.dupe(u8, s);
        if (ed.rev) |old| a.free(old);
        ed.rev = d;
    }
    if (dmap.getString("sha256")) |s| {
        const d = try a.dupe(u8, s);
        if (ed.sha256) |old| a.free(old);
        ed.sha256 = d;
    }
    if (dmap.getString("build")) |s| {
        const d = try a.dupe(u8, s);
        if (ed.build_cmd) |old| a.free(old);
        ed.build_cmd = d;
    }
    return ed;
}

// ── AdapterOverlay (Inline YAML Map or External Recipe File) ─────────────────

pub const AdapterOverlay = struct {
    kind: ?[]u8 = null,
    language: ?[]u8 = null,
    build: ?[]u8 = null,
    library: ?[]u8 = null,
    symbol: ?[]u8 = null,
    shutdown_symbol: ?[]u8 = null,
    include: ?[]u8 = null,
    header: ?[]u8 = null,
    shim: ?[]u8 = null,
    env: std.StringArrayHashMapUnmanaged([]u8) = .empty,
    entrypoints: manifest.EntrypointMap = .empty,
    extra_deps: std.ArrayListUnmanaged(ExtraDep) = .empty,

    pub fn deinit(self: *AdapterOverlay, a: Allocator) void {
        if (self.kind) |s| a.free(s);
        if (self.language) |s| a.free(s);
        if (self.build) |s| a.free(s);
        if (self.library) |s| a.free(s);
        if (self.symbol) |s| a.free(s);
        if (self.shutdown_symbol) |s| a.free(s);
        if (self.include) |s| a.free(s);
        if (self.header) |s| a.free(s);
        if (self.shim) |s| a.free(s);
        var env_it = self.env.iterator();
        while (env_it.next()) |kv| {
            a.free(kv.key_ptr.*);
            a.free(kv.value_ptr.*);
        }
        self.env.deinit(a);
        manifest.deinitEntrypointMap(&self.entrypoints, a);
        for (self.extra_deps.items) |*ed| ed.deinit(a);
        self.extra_deps.deinit(a);
    }

    pub fn clone(self: *const AdapterOverlay, a: Allocator) Allocator.Error!AdapterOverlay {
        var out: AdapterOverlay = .{};
        errdefer out.deinit(a);

        if (self.kind) |s| out.kind = try a.dupe(u8, s);
        if (self.language) |s| out.language = try a.dupe(u8, s);
        if (self.build) |s| out.build = try a.dupe(u8, s);
        if (self.library) |s| out.library = try a.dupe(u8, s);
        if (self.symbol) |s| out.symbol = try a.dupe(u8, s);
        if (self.shutdown_symbol) |s| out.shutdown_symbol = try a.dupe(u8, s);
        if (self.include) |s| out.include = try a.dupe(u8, s);
        if (self.header) |s| out.header = try a.dupe(u8, s);
        if (self.shim) |s| out.shim = try a.dupe(u8, s);

        var env_it = self.env.iterator();
        while (env_it.next()) |kv| {
            const k = try a.dupe(u8, kv.key_ptr.*);
            errdefer a.free(k);
            const v = try a.dupe(u8, kv.value_ptr.*);
            errdefer a.free(v);
            try out.env.put(a, k, v);
        }

        var ep_it = self.entrypoints.iterator();
        while (ep_it.next()) |kv| {
            const k = try a.dupe(u8, kv.key_ptr.*);
            errdefer a.free(k);
            var spec = try kv.value_ptr.clone(a);
            errdefer spec.deinit(a);
            try out.entrypoints.put(a, k, spec);
        }

        for (self.extra_deps.items) |*ed| {
            var c = try ed.clone(a);
            errdefer c.deinit(a);
            try out.extra_deps.append(a, c);
        }
        return out;
    }

    pub fn parseFromMap(a: Allocator, map: *const yaml.Map) !AdapterOverlay {
        var ov: AdapterOverlay = .{};
        errdefer ov.deinit(a);

        if (map.get("kind")) |v| {
            if (!v.isNull()) {
                const s = v.asString() orelse return error.InvalidAdapter;
                if (AdapterKind.fromString(s) == null) return error.InvalidAdapter;
                ov.kind = try a.dupe(u8, s);
            }
        }
        if (map.get("language")) |v| {
            if (!v.isNull()) {
                const s = v.asString() orelse return error.InvalidAdapter;
                if (!isSafeLanguageName(s)) return error.InvalidAdapter;
                ov.language = try a.dupe(u8, s);
            }
        }
        if (map.get("build")) |v| {
            if (!v.isNull()) {
                const s = v.asString() orelse return error.InvalidAdapter;
                ov.build = try a.dupe(u8, s);
            }
        }
        if (map.get("library")) |v| {
            if (!v.isNull()) {
                const s = v.asString() orelse return error.InvalidAdapter;
                if (!manifest.isSafeRelPath(s)) return error.InvalidAdapter;
                ov.library = try a.dupe(u8, s);
            }
        }
        if (map.get("symbol")) |v| {
            if (!v.isNull()) {
                const s = v.asString() orelse return error.InvalidAdapter;
                if (!manifest.isSafeCIdent(s)) return error.InvalidAdapter;
                ov.symbol = try a.dupe(u8, s);
            }
        }
        if (map.get("shutdown_symbol")) |v| {
            if (!v.isNull()) {
                const s = v.asString() orelse return error.InvalidAdapter;
                if (!manifest.isSafeCIdent(s)) return error.InvalidAdapter;
                ov.shutdown_symbol = try a.dupe(u8, s);
            }
        }
        if (map.get("include")) |v| {
            if (!v.isNull()) {
                const s = v.asString() orelse return error.InvalidAdapter;
                if (!manifest.isSafeRelPath(s)) return error.InvalidAdapter;
                ov.include = try a.dupe(u8, s);
            }
        }
        if (map.get("header")) |v| {
            if (!v.isNull()) {
                const s = v.asString() orelse return error.InvalidAdapter;
                if (!manifest.isSafeRelPath(s)) return error.InvalidAdapter;
                ov.header = try a.dupe(u8, s);
            }
        }
        if (map.get("shim")) |v| {
            if (!v.isNull()) {
                const s = v.asString() orelse return error.InvalidAdapter;
                if (!manifest.isSafeRelPath(s)) return error.InvalidAdapter;
                ov.shim = try a.dupe(u8, s);
            }
        }
        if (map.get("env")) |env_val| {
            if (!env_val.isNull()) {
                const env_m = env_val.asMap() orelse return error.InvalidAdapter;
                var env_it = env_m.entries.iterator();
                while (env_it.next()) |kv| {
                    const k_raw = kv.key_ptr.*;
                    if (!manifest.isSafeCIdent(k_raw)) return error.InvalidAdapter;
                    const v_raw = kv.value_ptr.asString() orelse return error.InvalidAdapter;
                    if (!isSafeEnvValue(v_raw)) return error.InvalidAdapter;
                    const k_dup = try a.dupe(u8, k_raw);
                    errdefer a.free(k_dup);
                    const v_dup = try a.dupe(u8, v_raw);
                    errdefer a.free(v_dup);
                    try ov.env.put(a, k_dup, v_dup);
                }
            }
        }
        if (map.get("entrypoints")) |ep_val| {
            if (!ep_val.isNull()) {
                const ep_m = ep_val.asMap() orelse return error.InvalidEntrypoint;
                try manifest.parseEntrypointsMap(a, ep_m, &ov.entrypoints);
            }
        }
        if (map.get("extra_deps")) |ed_val| {
            if (!ed_val.isNull()) {
                const ed_map = ed_val.asMap() orelse return error.InvalidAdapter;
                var it = ed_map.entries.iterator();
                while (it.next()) |kv| {
                    const dep_name = kv.key_ptr.*;
                    if (!manifest.isSafeName(dep_name)) return error.InvalidName;
                    switch (kv.value_ptr.*) {
                        .string => |shorthand| {
                            var ds = try manifest.parseShorthandSpec(a, shorthand, dep_name, .lib);
                            defer ds.deinit(a);
                            var ed = try ExtraDep.fromDepSpec(a, &ds);
                            errdefer ed.deinit(a);
                            try ov.extra_deps.append(a, ed);
                        },
                        .map => |*dmap| {
                            var ed = try parseExtraDepFromMap(a, dep_name, dmap);
                            errdefer ed.deinit(a);
                            try ov.extra_deps.append(a, ed);
                        },
                        else => return error.InvalidAdapter,
                    }
                }
            }
        }
        return ov;
    }

    pub fn parseFromYaml(a: Allocator, text: []const u8) !AdapterOverlay {
        var doc = try yaml.parse(a, text);
        defer doc.deinit();
        if (doc.root.isNull()) return error.InvalidAdapter;
        const root_map = doc.asMap() orelse return error.InvalidAdapter;
        if (root_map.get("adapter") != null) {
            const nested = root_map.getMap("adapter") orelse return error.InvalidAdapter;
            return parseFromMap(a, nested);
        }
        // A device recipe in the adapter slot must not silently opt into auto-build.
        if (root_map.get("target") != null or root_map.get("overrides") != null or
            root_map.get("recipe") != null) return error.InvalidAdapter;
        return parseFromMap(a, root_map);
    }

    pub fn loadRecipeFile(a: Allocator, io: std.Io, recipe_path: []const u8) !AdapterOverlay {
        if (!manifest.isSafeRelPath(recipe_path)) return error.InvalidAdapter;
        if (!isRegularFileNoFollow(a, recipe_path)) return error.InvalidAdapter;
        const text = std.Io.Dir.cwd().readFileAlloc(io, recipe_path, a, .limited(2 * 1024 * 1024)) catch return error.InvalidAdapter;
        defer a.free(text);
        return parseFromYaml(a, text);
    }

    pub fn serializeInto(self: *const AdapterOverlay, w: *std.Io.Writer, a: Allocator, base_indent: []const u8) !void {
        if (self.kind) |s| {
            try w.print("{s}  kind: ", .{base_indent});
            try yaml.writeYamlString(w, s);
            try w.writeByte('\n');
        }
        if (self.language) |s| {
            try w.print("{s}  language: ", .{base_indent});
            try yaml.writeYamlString(w, s);
            try w.writeByte('\n');
        }
        if (self.build) |s| {
            try w.print("{s}  build: ", .{base_indent});
            try yaml.writeYamlString(w, s);
            try w.writeByte('\n');
        }
        if (self.library) |s| {
            try w.print("{s}  library: ", .{base_indent});
            try yaml.writeYamlString(w, s);
            try w.writeByte('\n');
        }
        if (self.symbol) |s| {
            try w.print("{s}  symbol: ", .{base_indent});
            try yaml.writeYamlString(w, s);
            try w.writeByte('\n');
        }
        if (self.shutdown_symbol) |s| {
            try w.print("{s}  shutdown_symbol: ", .{base_indent});
            try yaml.writeYamlString(w, s);
            try w.writeByte('\n');
        }
        if (self.include) |s| {
            try w.print("{s}  include: ", .{base_indent});
            try yaml.writeYamlString(w, s);
            try w.writeByte('\n');
        }
        if (self.header) |s| {
            try w.print("{s}  header: ", .{base_indent});
            try yaml.writeYamlString(w, s);
            try w.writeByte('\n');
        }
        if (self.shim) |s| {
            try w.print("{s}  shim: ", .{base_indent});
            try yaml.writeYamlString(w, s);
            try w.writeByte('\n');
        }
        if (self.env.count() > 0) {
            const keys = try a.alloc([]const u8, self.env.count());
            defer a.free(keys);
            var ki: usize = 0;
            var it = self.env.iterator();
            while (it.next()) |kv| {
                keys[ki] = kv.key_ptr.*;
                ki += 1;
            }
            std.mem.sort([]const u8, keys, {}, struct {
                fn lessThan(_: void, x: []const u8, y: []const u8) bool {
                    return std.mem.lessThan(u8, x, y);
                }
            }.lessThan);
            try w.print("{s}  env:\n", .{base_indent});
            for (keys) |k| {
                try w.print("{s}    ", .{base_indent});
                try yaml.writeYamlString(w, k);
                try w.writeAll(": ");
                try yaml.writeYamlString(w, self.env.get(k).?);
                try w.writeByte('\n');
            }
        }
        if (self.entrypoints.count() > 0) {
            try w.print("{s}  entrypoints:\n", .{base_indent});
            const ep_indent = try std.fmt.allocPrint(a, "{s}  ", .{base_indent});
            defer a.free(ep_indent);
            try manifest.writeSortedEntrypoints(w, a, &self.entrypoints, ep_indent);
        }
        if (self.extra_deps.items.len > 0) {
            const order = try a.alloc(usize, self.extra_deps.items.len);
            defer a.free(order);
            for (order, 0..) |*slot, i| slot.* = i;
            std.mem.sort(usize, order, self.extra_deps.items, struct {
                fn lessThan(items: []const ExtraDep, x: usize, y: usize) bool {
                    return std.mem.lessThan(u8, items[x].name, items[y].name);
                }
            }.lessThan);

            try w.print("{s}  extra_deps:\n", .{base_indent});
            for (order) |idx| {
                const ed = &self.extra_deps.items[idx];
                try w.print("{s}    ", .{base_indent});
                try yaml.writeYamlString(w, ed.name);
                try w.print(":\n{s}      kind: ", .{base_indent});
                try yaml.writeYamlString(w, ed.kind.sectionPrefix());
                try w.print("\n{s}      source: ", .{base_indent});
                try yaml.writeYamlString(w, ed.source.asString());
                try w.writeByte('\n');
                if (ed.repo) |r| {
                    try w.print("{s}      repo: ", .{base_indent});
                    try yaml.writeYamlString(w, r);
                    try w.writeByte('\n');
                }
                if (ed.url) |u| {
                    try w.print("{s}      url: ", .{base_indent});
                    try yaml.writeYamlString(w, u);
                    try w.writeByte('\n');
                }
                if (ed.path) |p| {
                    try w.print("{s}      path: ", .{base_indent});
                    try yaml.writeYamlString(w, p);
                    try w.writeByte('\n');
                }
                if (ed.subdir) |sd| {
                    try w.print("{s}      subdir: ", .{base_indent});
                    try yaml.writeYamlString(w, sd);
                    try w.writeByte('\n');
                }
                if (ed.version) |ver| {
                    try w.print("{s}      version: ", .{base_indent});
                    try yaml.writeYamlString(w, ver);
                    try w.writeByte('\n');
                }
                if (ed.rev) |rv| {
                    try w.print("{s}      rev: ", .{base_indent});
                    try yaml.writeYamlString(w, rv);
                    try w.writeByte('\n');
                }
                if (ed.sha256) |sh| {
                    try w.print("{s}      sha256: ", .{base_indent});
                    try yaml.writeYamlString(w, sh);
                    try w.writeByte('\n');
                }
                if (ed.build_cmd) |bc| {
                    try w.print("{s}      build: ", .{base_indent});
                    try yaml.writeYamlString(w, bc);
                    try w.writeByte('\n');
                }
            }
        }
    }
};

// ── Lightweight Ecosystem Metadata Parsers ───────────────────────────────────

const CargoMeta = struct {
    pkg_name: ?[]u8 = null,
    lib_name: ?[]u8 = null,
    version: ?[]u8 = null,
    has_cdylib: bool = false,
    has_dylib: bool = false,
    has_staticlib: bool = false,

    fn deinit(self: *CargoMeta, a: Allocator) void {
        if (self.pkg_name) |s| a.free(s);
        if (self.lib_name) |s| a.free(s);
        if (self.version) |s| a.free(s);
    }
};

fn extractQuotedValue(raw: []const u8) ?[]const u8 {
    const trimmed = std.mem.trim(u8, raw, " \t\r");
    if (trimmed.len < 2) return null;
    if (trimmed[0] == '"') {
        const end = std.mem.indexOfScalarPos(u8, trimmed, 1, '"') orelse return null;
        return trimmed[1..end];
    }
    if (trimmed[0] == '\'') {
        const end = std.mem.indexOfScalarPos(u8, trimmed, 1, '\'') orelse return null;
        return trimmed[1..end];
    }
    return null;
}

fn parseCargoToml(a: Allocator, text: []const u8) Allocator.Error!CargoMeta {
    var meta: CargoMeta = .{};
    errdefer meta.deinit(a);

    const Section = enum { other, package, lib };
    var sec: Section = .other;

    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        if (line[0] == '[') {
            if (std.mem.startsWith(u8, line, "[package]")) {
                sec = .package;
            } else if (std.mem.startsWith(u8, line, "[lib]")) {
                sec = .lib;
            } else {
                sec = .other;
            }
            continue;
        }
        const eq = std.mem.indexOfScalar(u8, line, '=') orelse continue;
        const key = std.mem.trim(u8, line[0..eq], " \t");
        const val = std.mem.trim(u8, line[eq + 1 ..], " \t");

        switch (sec) {
            .package => {
                if (std.mem.eql(u8, key, "name") and meta.pkg_name == null) {
                    if (extractQuotedValue(val)) |q| meta.pkg_name = try a.dupe(u8, q);
                } else if (std.mem.eql(u8, key, "version") and meta.version == null) {
                    if (extractQuotedValue(val)) |q| meta.version = try a.dupe(u8, q);
                }
            },
            .lib => {
                if (std.mem.eql(u8, key, "name") and meta.lib_name == null) {
                    if (extractQuotedValue(val)) |q| meta.lib_name = try a.dupe(u8, q);
                } else if (std.mem.eql(u8, key, "crate-type") or std.mem.eql(u8, key, "crate_type")) {
                    if (std.mem.indexOf(u8, val, "cdylib") != null) meta.has_cdylib = true;
                    if (std.mem.indexOf(u8, val, "\"dylib\"") != null or std.mem.indexOf(u8, val, "'dylib'") != null) meta.has_dylib = true;
                    if (std.mem.indexOf(u8, val, "staticlib") != null) meta.has_staticlib = true;
                }
            },
            .other => {},
        }
    }
    return meta;
}

const CmakeMeta = struct {
    name: ?[]u8 = null,
    version: ?[]u8 = null,

    fn deinit(self: *CmakeMeta, a: Allocator) void {
        if (self.name) |s| a.free(s);
        if (self.version) |s| a.free(s);
    }
};

fn parseCmakeProject(a: Allocator, text: []const u8) Allocator.Error!CmakeMeta {
    var meta: CmakeMeta = .{};
    errdefer meta.deinit(a);

    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        if (line.len > 8 and std.ascii.eqlIgnoreCase(line[0..7], "project")) {
            var pos: usize = 7;
            while (pos < line.len and (line[pos] == ' ' or line[pos] == '\t')) : (pos += 1) {}
            if (pos >= line.len or line[pos] != '(') continue;
            const end = std.mem.indexOfScalarPos(u8, line, pos + 1, ')') orelse line.len;
            const inner = line[pos + 1 .. end];
            var tok_it = std.mem.tokenizeAny(u8, inner, " \t\"'");
            if (tok_it.next()) |proj_name| {
                if (manifest.isSafeName(proj_name)) {
                    meta.name = try a.dupe(u8, proj_name);
                }
            }
            while (tok_it.next()) |tok| {
                if (std.ascii.eqlIgnoreCase(tok, "VERSION")) {
                    if (tok_it.next()) |ver| {
                        if (semver.Version.parse(ver)) |pv| {
                            meta.version = try pv.formatAlloc(a);
                        } else |_| {}
                    }
                    break;
                }
            }
            break;
        }
    }
    return meta;
}

const ZigZonMeta = struct {
    name: ?[]u8 = null,
    version: ?[]u8 = null,

    fn deinit(self: *ZigZonMeta, a: Allocator) void {
        if (self.name) |s| a.free(s);
        if (self.version) |s| a.free(s);
    }
};

fn parseZigZon(a: Allocator, text: []const u8) Allocator.Error!ZigZonMeta {
    var meta: ZigZonMeta = .{};
    errdefer meta.deinit(a);

    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0 or std.mem.startsWith(u8, line, "//")) continue;
        if (std.mem.startsWith(u8, line, ".name") and meta.name == null) {
            const eq = std.mem.indexOfScalar(u8, line, '=') orelse continue;
            const rhs = std.mem.trim(u8, line[eq + 1 ..], " \t,");
            if (extractQuotedValue(rhs)) |q| {
                if (manifest.isSafeName(q)) meta.name = try a.dupe(u8, q);
            } else if (rhs.len > 1 and rhs[0] == '.') {
                const ident = std.mem.trim(u8, rhs[1..], " \t,");
                if (manifest.isSafeName(ident)) meta.name = try a.dupe(u8, ident);
            }
        } else if (std.mem.startsWith(u8, line, ".version") and meta.version == null) {
            const eq = std.mem.indexOfScalar(u8, line, '=') orelse continue;
            const rhs = std.mem.trim(u8, line[eq + 1 ..], " \t,");
            if (extractQuotedValue(rhs)) |q| {
                if (semver.Version.parse(q)) |pv| {
                    meta.version = try pv.formatAlloc(a);
                } else |_| {}
            }
        }
    }
    return meta;
}

fn toSnakeLibNameAlloc(a: Allocator, raw: []const u8) Allocator.Error![]u8 {
    const out = try a.alloc(u8, raw.len);
    for (raw, 0..) |c, i| {
        out[i] = if (std.ascii.isAlphanumeric(c) or c == '_') c else '_';
    }
    return out;
}

fn defaultSharedLibExt() []const u8 {
    return if (builtin.os.tag == .macos) ".dylib" else ".so";
}

// ── Adapted Package Output & 3-Tier Synthesis ────────────────────────────────

pub const AdaptedPackage = struct {
    kind: AdapterKind,
    language: ?[]u8 = null,
    include: ?[]u8 = null,
    header: ?[]u8 = null,
    shim: ?[]u8 = null,
    manifest: ?manifest.Manifest = null,
    synthesized_yaml: ?[]u8 = null,

    pub fn deinit(self: *AdaptedPackage, a: Allocator) void {
        if (self.language) |s| a.free(s);
        if (self.include) |s| a.free(s);
        if (self.header) |s| a.free(s);
        if (self.shim) |s| a.free(s);
        if (self.manifest) |*m| m.deinit();
        if (self.synthesized_yaml) |s| a.free(s);
    }
};

/// Inspects `pkg_dir`, applies any explicit `AdapterOverlay` (Tier 2) or ecosystem auto-detection
/// (Tier 3: Cargo, CMake, Zig, Make, HF model, raw asset), and synthesizes a deterministic
/// `Manifest` + YAML ready to write as `.quickpack-adapted.yaml` or `quickpack.yaml`.
pub fn detectAndSynthesize(
    allocator: Allocator,
    io: std.Io,
    pkg_dir: []const u8,
    dep_name: []const u8,
    dep_kind: manifest.DepKind,
    overlay_opt: ?*const AdapterOverlay,
) !AdaptedPackage {
    _ = dep_kind;
    const clean_dir = std.mem.trimEnd(u8, pkg_dir, "/");
    if (clean_dir.len == 0) return error.InvalidAdapter;

    // Tier 1: Native `quickpack.yaml` wins when no forced overlay was provided.
    if (overlay_opt == null and fileInDirIsReg(allocator, clean_dir, manifest.MANIFEST_FILE)) {
        return .{ .kind = .native_quickpack };
    }

    // Tier 3: Auto-detect upstream build/ecosystem markers in `pkg_dir`.
    var detected_kind: AdapterKind = .raw_asset;
    var pkg_name_owned: ?[]u8 = null;
    defer if (pkg_name_owned) |s| allocator.free(s);
    var version_owned: ?[]u8 = null;
    defer if (version_owned) |s| allocator.free(s);
    var lang_owned: ?[]u8 = null;
    defer if (lang_owned) |s| allocator.free(s);
    var build_owned: ?[]u8 = null;
    defer if (build_owned) |s| allocator.free(s);
    var lib_owned: ?[]u8 = null;
    defer if (lib_owned) |s| allocator.free(s);
    var sym_owned: ?[]u8 = null;
    defer if (sym_owned) |s| allocator.free(s);
    var shut_owned: ?[]u8 = null;
    defer if (shut_owned) |s| allocator.free(s);
    var inc_owned: ?[]u8 = null;
    defer if (inc_owned) |s| allocator.free(s);
    var hdr_owned: ?[]u8 = null;
    defer if (hdr_owned) |s| allocator.free(s);
    var shim_owned: ?[]u8 = null;
    defer if (shim_owned) |s| allocator.free(s);

    const fallback_base = if (dep_name.len > 0 and manifest.isSafeName(dep_name))
        dep_name
    else blk_b: {
        const b = if (std.mem.lastIndexOfScalar(u8, clean_dir, '/')) |idx| clean_dir[idx + 1 ..] else clean_dir;
        break :blk_b if (manifest.isSafeName(b)) b else "external_pkg";
    };

    const lib_ext = defaultSharedLibExt();

    if (acceptsMarker(overlay_opt, .cargo) and
        fileInDirIsReg(allocator, clean_dir, "Cargo.toml")
    ) {
        detected_kind = .cargo;
        const cargo_path = try std.fmt.allocPrint(allocator, "{s}/Cargo.toml", .{clean_dir});
        defer allocator.free(cargo_path);
        var cmeta: CargoMeta = .{};
        defer cmeta.deinit(allocator);
        if (readRegularFileAlloc(allocator, io, cargo_path)) |cargo_txt| {
            defer allocator.free(cargo_txt);
            cmeta = try parseCargoToml(allocator, cargo_txt);
        }
        const raw_crate = cmeta.lib_name orelse cmeta.pkg_name orelse fallback_base;
        const crate_snake = try toSnakeLibNameAlloc(allocator, raw_crate);
        defer allocator.free(crate_snake);
        const ext = if (cmeta.has_staticlib and !cmeta.has_cdylib and !cmeta.has_dylib) ".a" else lib_ext;

        if (cmeta.pkg_name) |pn| {
            if (manifest.isSafeName(pn)) pkg_name_owned = try allocator.dupe(u8, pn);
        }
        if (cmeta.version) |v| {
            if (semver.Version.parse(v)) |pv| {
                version_owned = try pv.formatAlloc(allocator);
            } else |_| {}
        }
        lang_owned = try allocator.dupe(u8, "rust");
        build_owned = try allocator.dupe(u8, "cargo build --release");
        lib_owned = try std.fmt.allocPrint(allocator, "target/release/lib{s}{s}", .{ crate_snake, ext });
        sym_owned = try allocator.dupe(u8, "qs_plugin_init");
    } else if (acceptsMarker(overlay_opt, .cmake) and
        fileInDirIsReg(allocator, clean_dir, "CMakeLists.txt")
    ) {
        detected_kind = .cmake;
        const cm_path = try std.fmt.allocPrint(allocator, "{s}/CMakeLists.txt", .{clean_dir});
        defer allocator.free(cm_path);
        var cm: CmakeMeta = .{};
        defer cm.deinit(allocator);
        if (readRegularFileAlloc(allocator, io, cm_path)) |cm_txt| {
            defer allocator.free(cm_txt);
            cm = try parseCmakeProject(allocator, cm_txt);
        }
        const raw_name = cm.name orelse fallback_base;
        const snake = try toSnakeLibNameAlloc(allocator, raw_name);
        defer allocator.free(snake);
        if (cm.name) |cn| pkg_name_owned = try allocator.dupe(u8, cn);
        if (cm.version) |cv| version_owned = try allocator.dupe(u8, cv);
        lang_owned = try allocator.dupe(u8, "cpp");
        build_owned = try allocator.dupe(u8, "cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build");
        lib_owned = try std.fmt.allocPrint(allocator, "build/lib{s}{s}", .{ snake, lib_ext });
        sym_owned = try allocator.dupe(u8, "qs_plugin_init");
    } else if (acceptsMarker(overlay_opt, .zig_pkg) and
        (fileInDirIsReg(allocator, clean_dir, "build.zig") or fileInDirIsReg(allocator, clean_dir, "build.zig.zon"))
    ) {
        detected_kind = .zig_pkg;
        const zon_path = try std.fmt.allocPrint(allocator, "{s}/build.zig.zon", .{clean_dir});
        defer allocator.free(zon_path);
        var zm: ZigZonMeta = .{};
        defer zm.deinit(allocator);
        if (readRegularFileAlloc(allocator, io, zon_path)) |zon_txt| {
            defer allocator.free(zon_txt);
            zm = try parseZigZon(allocator, zon_txt);
        }
        const raw_name = zm.name orelse fallback_base;
        const snake = try toSnakeLibNameAlloc(allocator, raw_name);
        defer allocator.free(snake);
        if (zm.name) |zn| pkg_name_owned = try allocator.dupe(u8, zn);
        if (zm.version) |zv| version_owned = try allocator.dupe(u8, zv);
        lang_owned = try allocator.dupe(u8, "zig");
        build_owned = try allocator.dupe(u8, "zig build -Doptimize=ReleaseFast");
        lib_owned = try std.fmt.allocPrint(allocator, "zig-out/lib/lib{s}{s}", .{ snake, lib_ext });
        sym_owned = try allocator.dupe(u8, "qs_plugin_init");
    } else if (acceptsMarker(overlay_opt, .make) and
        (fileInDirIsReg(allocator, clean_dir, "Makefile") or fileInDirIsReg(allocator, clean_dir, "GNUmakefile"))
    ) {
        detected_kind = .make;
        const snake = try toSnakeLibNameAlloc(allocator, fallback_base);
        defer allocator.free(snake);
        lang_owned = try allocator.dupe(u8, "c");
        build_owned = try allocator.dupe(u8, "make");
        lib_owned = try std.fmt.allocPrint(allocator, "lib{s}{s}", .{ snake, lib_ext });
        sym_owned = try allocator.dupe(u8, "qs_plugin_init");
    } else if (acceptsMarker(overlay_opt, .hf_model) and
        fileInDirIsReg(allocator, clean_dir, "config.json") and
        (fileInDirIsReg(allocator, clean_dir, "tokenizer.json") or dirHasWeightFile(allocator, clean_dir))
    ) {
        detected_kind = .hf_model;
    }

    // Tier 2: Apply explicit `AdapterOverlay` overrides if supplied.
    var final_kind = detected_kind;
    if (overlay_opt) |ov| {
        if (ov.kind) |k_str| {
            final_kind = AdapterKind.fromString(k_str) orelse .overlay;
        } else {
            final_kind = .overlay;
        }
        if (ov.language) |l| {
            const d = try allocator.dupe(u8, l);
            if (lang_owned) |old| allocator.free(old);
            lang_owned = d;
        }
        if (ov.build) |b| {
            const d = try allocator.dupe(u8, b);
            if (build_owned) |old| allocator.free(old);
            build_owned = d;
        }
        if (ov.library) |lib| {
            if (!manifest.isSafeRelPath(lib)) return error.InvalidAdapter;
            const d = try allocator.dupe(u8, lib);
            if (lib_owned) |old| allocator.free(old);
            lib_owned = d;
        }
        if (ov.symbol) |sym| {
            if (!manifest.isSafeCIdent(sym)) return error.InvalidAdapter;
            const d = try allocator.dupe(u8, sym);
            if (sym_owned) |old| allocator.free(old);
            sym_owned = d;
        }
        if (ov.shutdown_symbol) |sh| {
            if (!manifest.isSafeCIdent(sh)) return error.InvalidAdapter;
            const d = try allocator.dupe(u8, sh);
            if (shut_owned) |old| allocator.free(old);
            shut_owned = d;
        }
        if (ov.include) |inc| {
            if (!manifest.isSafeRelPath(inc)) return error.InvalidAdapter;
            const d = try allocator.dupe(u8, inc);
            if (inc_owned) |old| allocator.free(old);
            inc_owned = d;
        }
        if (ov.header) |hdr| {
            if (!manifest.isSafeRelPath(hdr)) return error.InvalidAdapter;
            const d = try allocator.dupe(u8, hdr);
            if (hdr_owned) |old| allocator.free(old);
            hdr_owned = d;
        }
        if (ov.shim) |sh| {
            if (!manifest.isSafeRelPath(sh)) return error.InvalidAdapter;
            const d = try allocator.dupe(u8, sh);
            if (shim_owned) |old| allocator.free(old);
            shim_owned = d;
        }
    }

    // Build synthesized deterministic `Manifest`.
    const final_name = if (dep_name.len > 0 and manifest.isSafeName(dep_name))
        dep_name
    else
        (pkg_name_owned orelse fallback_base);
    const final_version = version_owned orelse "0.1.0";

    var synth: manifest.Manifest = blk_m: {
        const n_dup = try allocator.dupe(u8, final_name);
        errdefer allocator.free(n_dup);
        const v_dup = try allocator.dupe(u8, final_version);
        break :blk_m .{
            .allocator = allocator,
            .name = n_dup,
            .version = v_dup,
        };
    };
    errdefer synth.deinit();

    // Informative description capturing adapter provenance (kind, language, include, header).
    synth.description = blk_desc: {
        var desc_aw: std.Io.Writer.Allocating = .init(allocator);
        errdefer desc_aw.deinit();
        const dw = &desc_aw.writer;
        try dw.print("Synthesized by quickpack adapter (adapter={s}", .{final_kind.asString()});
        if (lang_owned) |l| try dw.print(", language={s}", .{l});
        if (inc_owned) |inc| try dw.print(", include={s}", .{inc});
        if (hdr_owned) |hdr| try dw.print(", header={s}", .{hdr});
        try dw.writeByte(')');
        break :blk_desc try desc_aw.toOwnedSlice();
    };

    // Synthesize `default` entrypoint whenever a library path is known (code packages / overlays).
    if (lib_owned) |lib_path| {
        const sym_str = sym_owned orelse "qs_plugin_init";
        const ep_key = try allocator.dupe(u8, "default");
        errdefer allocator.free(ep_key);
        var ep_spec: manifest.EntrypointSpec = blk_ep: {
            const lib_d = try allocator.dupe(u8, lib_path);
            errdefer allocator.free(lib_d);
            const sym_d = try allocator.dupe(u8, sym_str);
            errdefer allocator.free(sym_d);
            const shut_d = if (shut_owned) |sh| try allocator.dupe(u8, sh) else null;
            errdefer if (shut_d) |sh| allocator.free(sh);
            const bld_d = if (build_owned) |b| try allocator.dupe(u8, b) else null;
            break :blk_ep .{
                .library = lib_d,
                .symbol = sym_d,
                .shutdown_symbol = shut_d,
                .build = bld_d,
            };
        };
        errdefer ep_spec.deinit(allocator);
        try synth.entrypoints.put(allocator, ep_key, ep_spec);
    }

    // Merge explicit per-endpoint `entrypoints:` and `extra_deps` from `overlay_opt`.
    if (overlay_opt) |ov| {
        var ep_it = ov.entrypoints.iterator();
        while (ep_it.next()) |kv| {
            if (synth.entrypoints.getPtr(kv.key_ptr.*)) |existing_ep| {
                const cloned = try kv.value_ptr.clone(allocator);
                existing_ep.deinit(allocator);
                existing_ep.* = cloned;
            } else {
                const k_dup = try allocator.dupe(u8, kv.key_ptr.*);
                errdefer allocator.free(k_dup);
                var spec_dup = try kv.value_ptr.clone(allocator);
                errdefer spec_dup.deinit(allocator);
                try synth.entrypoints.put(allocator, k_dup, spec_dup);
            }
        }
        for (ov.extra_deps.items) |*ed| {
            var ds = try ed.toDepSpec(allocator);
            errdefer ds.deinit(allocator);
            try synth.deps.append(allocator, ds);
        }
    }

    // Detect SPDX license so synthesized manifests carry accurate `package.license`.
    var lic_rep = try license.checkPackageLicense(allocator, io, clean_dir, true, null);
    defer lic_rep.deinit();
    if (lic_rep.primary_license) |pl| {
        synth.license = try allocator.dupe(u8, pl);
    }

    const yaml_out = try synth.serialize(allocator);
    errdefer allocator.free(yaml_out);

    const out_lang = if (lang_owned) |s| try allocator.dupe(u8, s) else null;
    errdefer if (out_lang) |s| allocator.free(s);
    const out_inc = if (inc_owned) |s| try allocator.dupe(u8, s) else null;
    errdefer if (out_inc) |s| allocator.free(s);
    const out_hdr = if (hdr_owned) |s| try allocator.dupe(u8, s) else null;
    errdefer if (out_hdr) |s| allocator.free(s);
    const out_shim = if (shim_owned) |s| try allocator.dupe(u8, s) else null;

    return .{
        .kind = final_kind,
        .language = out_lang,
        .include = out_inc,
        .header = out_hdr,
        .shim = out_shim,
        .manifest = synth,
        .synthesized_yaml = yaml_out,
    };
}

/// Persists `adapted.synthesized_yaml` to `<pkg_dir>/.quickpack-adapted.yaml`.
pub fn writeAdaptedManifest(allocator: Allocator, io: std.Io, pkg_dir: []const u8, adapted: *const AdaptedPackage) !void {
    const data = adapted.synthesized_yaml orelse return;
    const clean_dir = std.mem.trimEnd(u8, pkg_dir, "/");
    const out_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ clean_dir, ADAPTED_MANIFEST_FILE });
    defer allocator.free(out_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = data });
}

/// Persists `adapted.synthesized_yaml` to `<pkg_dir>/quickpack.yaml` (used by `qpk adapt <dir> --write`).
pub fn writeStandaloneManifest(allocator: Allocator, io: std.Io, pkg_dir: []const u8, adapted: *const AdaptedPackage) !void {
    const data = adapted.synthesized_yaml orelse return;
    const clean_dir = std.mem.trimEnd(u8, pkg_dir, "/");
    const out_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ clean_dir, manifest.MANIFEST_FILE });
    defer allocator.free(out_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = data });
}

test "external adapter rejects device recipes and malformed wrappers" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.InvalidAdapter, AdapterOverlay.parseFromYaml(a, "adapter: invalid\n"));
    try std.testing.expectError(error.InvalidAdapter, AdapterOverlay.parseFromYaml(a, "recipe:\n  name: device\ntarget:\n  endpoint: metal\n"));
}

test "explicit source overlays suppress unrelated build markers" {
    var raw = try AdapterOverlay.parseFromYaml(std.testing.allocator, "adapter:\n  kind: raw_asset\n  include: src\n");
    defer raw.deinit(std.testing.allocator);
    try std.testing.expect(!acceptsMarker(&raw, .make));
    try std.testing.expect(!acceptsMarker(&raw, .zig_pkg));
    var cmake = try AdapterOverlay.parseFromYaml(std.testing.allocator, "kind: cmake\n");
    defer cmake.deinit(std.testing.allocator);
    try std.testing.expect(!acceptsMarker(&cmake, .cargo));
    try std.testing.expect(acceptsMarker(&cmake, .cmake));
    try std.testing.expect(acceptsMarker(null, .cargo));
}

// Generic overlays augment detection. Specific adapters select their own ecosystem,
// including raw assets in trees that also contain developer build scripts.
fn acceptsMarker(overlay: ?*const AdapterOverlay, marker: AdapterKind) bool {
    const ov = overlay orelse return true;
    const name = ov.kind orelse return true;
    const kind = AdapterKind.fromString(name) orelse return false;
    return kind == .overlay or kind == marker;
}
