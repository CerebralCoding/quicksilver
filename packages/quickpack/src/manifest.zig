//! `quickpack.toml` manifest and `quickpack.lock` lockfile schema, shorthand spec parser,
//! and deterministic serializer.

const std = @import("std");
const toml = @import("toml.zig");

const Allocator = std.mem.Allocator;

pub const MANIFEST_FILE = "quickpack.toml";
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
    }

    pub fn installRelPath(self: *const DepSpec, a: Allocator) ![]u8 {
        return std.fmt.allocPrint(a, "{s}/{s}/{s}", .{ STORE_DIR, self.kind.storeSubdir(), self.name });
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
        for (self.scripts.items) |*s| s.deinit(a);
        self.scripts.deinit(a);
        for (self.deps.items) |*d| d.deinit(a);
        self.deps.deinit(a);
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

    pub fn parseFromToml(allocator: Allocator, text: []const u8) !Manifest {
        var doc = try toml.parse(allocator, text);
        defer doc.deinit();

        var m: Manifest = .{
            .allocator = allocator,
            .name = try allocator.dupe(u8, "quicksilver-app"),
            .version = try allocator.dupe(u8, "0.1.0"),
        };
        errdefer m.deinit();

        if (doc.getSection("package")) |pkg| {
            if (pkg.getString("name")) |n| {
                const dup_n = try allocator.dupe(u8, n);
                allocator.free(m.name);
                m.name = dup_n;
            }
            if (pkg.getString("version")) |v| {
                const dup_v = try allocator.dupe(u8, v);
                allocator.free(m.version);
                m.version = dup_v;
            }
            if (pkg.getString("description")) |d| {
                m.description = try allocator.dupe(u8, d);
            }
        }

        if (doc.getSection("toolchain")) |tc| {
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

        if (doc.getSection("scripts")) |sc| {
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

        // Parse `[weights.<name>]`, `[kernels.<name>]`, `[models.<name>]`, `[libs.<name>]`,
        // `[assets.<name>]`, and `[dependencies.<name>]`.
        var sec_it = doc.sections.iterator();
        while (sec_it.next()) |kv| {
            const sec = kv.key_ptr.*;
            const tbl = kv.value_ptr;

            // Inline dependency form: `[dependencies]` with `foo = { source = "hf", ... }`
            if (std.mem.eql(u8, sec, "dependencies") or
                std.mem.eql(u8, sec, "backends") or
                std.mem.eql(u8, sec, "weights") or
                std.mem.eql(u8, sec, "kernels") or
                std.mem.eql(u8, sec, "models") or
                std.mem.eql(u8, sec, "libs") or
                std.mem.eql(u8, sec, "assets"))
            {
                const default_kind = DepKind.fromString(sec) orelse .asset;
                var ent_it = tbl.entries.iterator();
                while (ent_it.next()) |ekv| {
                    switch (ekv.value_ptr.*) {
                        .string => |shorthand| {
                            var dep = try parseShorthandSpec(allocator, shorthand, ekv.key_ptr.*, default_kind);
                            errdefer dep.deinit(allocator);
                            try m.deps.append(allocator, dep);
                        },
                        .inline_table => |*itbl| {
                            var dep = try parseDepFromEntries(allocator, ekv.key_ptr.*, default_kind, itbl);
                            errdefer dep.deinit(allocator);
                            try m.deps.append(allocator, dep);
                        },
                        else => {},
                    }
                }
                continue;
            }

            const dot = std.mem.indexOfScalar(u8, sec, '.') orelse continue;
            const prefix = sec[0..dot];
            const dep_name = sec[dot + 1 ..];
            if (dep_name.len == 0) continue;
            const default_kind: DepKind = if (std.mem.eql(u8, prefix, "dependencies"))
                .asset
            else
                (DepKind.fromString(prefix) orelse continue);

            var dep = try parseDepFromEntries(allocator, dep_name, default_kind, &tbl.entries);
            errdefer dep.deinit(allocator);
            try m.deps.append(allocator, dep);
        }

        return m;
    }

    pub fn serialize(self: *const Manifest, allocator: Allocator) ![]u8 {
        var aw: std.Io.Writer.Allocating = .init(allocator);
        errdefer aw.deinit();
        const w = &aw.writer;

        try w.writeAll("[package]\n");
        try w.writeAll("name = ");
        try toml.writeEscapedString(w, self.name);
        try w.writeAll("\nversion = ");
        try toml.writeEscapedString(w, self.version);
        try w.writeByte('\n');
        if (self.description) |d| {
            try w.writeAll("description = ");
            try toml.writeEscapedString(w, d);
            try w.writeByte('\n');
        }

        if (self.toolchain) |tc| {
            try w.writeAll("\n[toolchain]\nquicksilver = ");
            try toml.writeEscapedString(w, tc.quicksilver);
            try w.writeAll("\nrepo = ");
            try toml.writeEscapedString(w, tc.repo);
            try w.writeByte('\n');
            if (tc.sha256) |h| {
                try w.writeAll("sha256 = ");
                try toml.writeEscapedString(w, h);
                try w.writeByte('\n');
            }
        }

        if (self.scripts.items.len > 0) {
            try w.writeAll("\n[scripts]\n");
            for (self.scripts.items) |s| {
                try w.print("{s} = ", .{s.name});
                try toml.writeEscapedString(w, s.cmd);
                try w.writeByte('\n');
            }
        }

        for (self.deps.items) |d| {
            try w.print("\n[{s}.{s}]\n", .{ d.kind.sectionPrefix(), d.name });
            try w.writeAll("source = ");
            try toml.writeEscapedString(w, d.source.asString());
            try w.writeByte('\n');
            if (d.repo) |r| {
                try w.writeAll("repo = ");
                try toml.writeEscapedString(w, r);
                try w.writeByte('\n');
            }
            if (d.url) |u| {
                try w.writeAll("url = ");
                try toml.writeEscapedString(w, u);
                try w.writeByte('\n');
            }
            if (d.path) |p| {
                try w.writeAll("path = ");
                try toml.writeEscapedString(w, p);
                try w.writeByte('\n');
            }
            if (d.rev) |rv| {
                try w.writeAll("rev = ");
                try toml.writeEscapedString(w, rv);
                try w.writeByte('\n');
            }
            if (d.sha256) |h| {
                try w.writeAll("sha256 = ");
                try toml.writeEscapedString(w, h);
                try w.writeByte('\n');
            }
            if (d.build_cmd) |bc| {
                try w.writeAll("build = ");
                try toml.writeEscapedString(w, bc);
                try w.writeByte('\n');
            }
            if (d.files.items.len > 0) {
                try w.writeAll("files = [");
                for (d.files.items, 0..) |f, i| {
                    if (i > 0) try w.writeAll(", ");
                    try toml.writeEscapedString(w, f);
                }
                try w.writeAll("]\n");
            }
        }

        return aw.toOwnedSlice();
    }
};

fn parseDepFromEntries(
    a: Allocator,
    name: []const u8,
    default_kind: DepKind,
    entries: *const std.StringArrayHashMapUnmanaged(toml.Value),
) !DepSpec {
    if (!isSafeName(name)) return error.InvalidName;
    var dep: DepSpec = .{
        .name = try a.dupe(u8, name),
        .kind = default_kind,
        .source = .github,
    };
    errdefer dep.deinit(a);

    if (entries.get("kind")) |v| {
        if (v.asString()) |ks| dep.kind = DepKind.fromString(ks) orelse default_kind;
    }
    if (entries.get("source")) |v| {
        if (v.asString()) |ss| dep.source = SourceKind.fromString(ss) orelse return error.InvalidSource;
    } else if (entries.get("path") != null) {
        dep.source = .path;
    } else if (entries.get("url") != null) {
        dep.source = .url;
    }
    if (entries.get("repo")) |v| {
        if (v.asString()) |s| dep.repo = try a.dupe(u8, s);
    }
    if (entries.get("url")) |v| {
        if (v.asString()) |s| dep.url = try a.dupe(u8, s);
    }
    if (entries.get("path")) |v| {
        if (v.asString()) |s| dep.path = try a.dupe(u8, s);
    }
    if (entries.get("rev")) |v| {
        if (v.asString()) |s| dep.rev = try a.dupe(u8, s);
    }
    if (entries.get("sha256")) |v| {
        if (v.asString()) |s| dep.sha256 = try a.dupe(u8, s);
    }
    if (entries.get("build")) |v| {
        if (v.asString()) |s| dep.build_cmd = try a.dupe(u8, s);
    }
    if (entries.getPtr("files")) |v| {
        if (v.asArray()) |arr| {
            for (arr) |f| try dep.files.append(a, try a.dupe(u8, f));
        }
    }
    return dep;
}

fn sanitizeName(a: Allocator, raw: []const u8) ![]u8 {
    var trimmed = std.mem.trimEnd(u8, raw, "/");
    if (std.mem.endsWith(u8, trimmed, ".git")) trimmed = trimmed[0 .. trimmed.len - 4];
    const base = if (std.mem.lastIndexOfScalar(u8, trimmed, '/')) |idx| trimmed[idx + 1 ..] else trimmed;
    if (base.len == 0) return error.InvalidName;
    var out = try a.alloc(u8, base.len);
    errdefer a.free(out);
    for (base, 0..) |c, i| {
        out[i] = if (std.ascii.isAlphanumeric(c) or c == '_' or c == '-') std.ascii.toLower(c) else '_';
    }
    if (!isSafeName(out)) return error.InvalidName;
    return out;
}

/// Parses npm/cargo-style shorthand package specs:
/// - `hf://org/model@rev` -> Hugging Face weight package
/// - `github:owner/repo@ref` (or `https://github.com/owner/repo[@ref]`) -> GitHub kernel/lib package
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
        if (!(std.mem.eql(u8, bname, "metal") or std.mem.eql(u8, bname, "cuda") or
            std.mem.eql(u8, bname, "rdna") or std.mem.eql(u8, bname, "hip")))
        {
            return error.InvalidSpec;
        }
        const nm = if (explicit_name) |en| try a.dupe(u8, en) else try std.fmt.allocPrint(a, "quicksilver-{s}", .{bname});
        var dep: DepSpec = .{ .name = nm, .kind = explicit_kind orelse .backend, .source = .github };
        errdefer dep.deinit(a);
        dep.repo = try a.dupe(u8, "quicksilver-ai/quicksilver");
        dep.rev = try a.dupe(u8, rev);
        dep.build_cmd = try std.fmt.allocPrint(a, "zig build backend-{s} -Doptimize=ReleaseFast", .{bname});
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

// ── Deterministic Lockfile (`quickpack.lock`) ────────────────────────────────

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

    pub fn parseFromToml(allocator: Allocator, text: []const u8) !Lockfile {
        var doc = try toml.parse(allocator, text);
        defer doc.deinit();

        var lf = Lockfile.init(allocator);
        errdefer lf.deinit();

        var it = doc.sections.iterator();
        while (it.next()) |kv| {
            const sec = kv.key_ptr.*;
            if (!std.mem.startsWith(u8, sec, "package.")) continue;
            const name = sec["package.".len..];
            const tbl = kv.value_ptr;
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

        try w.writeAll("# Auto-generated by quickpack (`qpk`). Do not edit manually.\nversion = 1\n");
        for (self.entries.items) |e| {
            try w.print("\n[package.{s}]\n", .{e.name});
            try w.writeAll("kind = ");
            try toml.writeEscapedString(w, e.kind.sectionPrefix());
            try w.writeAll("\nsource = ");
            try toml.writeEscapedString(w, e.source.asString());
            try w.writeAll("\nresolved = ");
            try toml.writeEscapedString(w, e.resolved);
            try w.writeAll("\ninstall_path = ");
            try toml.writeEscapedString(w, e.install_path);
            try w.writeAll("\nsha256 = ");
            try toml.writeEscapedString(w, e.sha256);
            try w.writeByte('\n');
        }
        return aw.toOwnedSlice();
    }
};
