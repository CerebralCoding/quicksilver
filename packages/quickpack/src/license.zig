//! Mandatory License Compliance, SPDX Detection & Attribution Preservation for `quickpack` (`qpk`).
//!
//! Ensures `qpk` NEVER copies, vendors, adapts, or installs code without verifying license compatibility:
//! - Detects SPDX licenses from:
//!   1. `quickpack.yaml` (`package.license`)
//!   2. `LICENSE`, `LICENSE.txt`, `LICENSE.md`, `LICENSE-MIT`, `LICENSE-APACHE`, `COPYING`,
//!      `COPYING.txt`, `COPYING.LESSER`, `UNLICENSE` text fingerprinting
//!   3. `Cargo.toml` (`license = "..."`), `package.json`, `pyproject.toml`
//!   4. Per-file `SPDX-License-Identifier:` headers across source files (catches GPL-infected /
//!      mixed-license files hidden inside an otherwise permissive repository!)
//! - Fail-closed enforcement against `license_policy:` (`allow`, `deny`, `allow_unknown`, `allow_copyleft`):
//!   - `.permissive`: MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, Zlib, 0BSD, Unlicense, BSL-1.0, CC0-1.0
//!   - `.weak_copyleft`: MPL-2.0, LGPL-2.1, LGPL-3.0, EPL-2.0 (warn; blocked for vendored copy unless allowlisted)
//!   - `.strong_copyleft`: GPL-2.0, GPL-3.0, AGPL-3.0, SSPL-1.0 (BLOCKED fail-closed unless allowlisted)
//!   - `.proprietary_or_nc`: NonCommercial / Proprietary (BLOCKED fail-closed unless allowlisted)
//!   - `.unknown_or_missing`: missing LICENSE/COPYING/SPDX (BLOCKED fail-closed for code packages by default)
//! - Flags attribution requirements (Apache-2.0 / BSD / MIT / `NOTICE`) and preserves root `LICENSE` & `NOTICE`
//!   files when extracting monorepo subdirs.

const std = @import("std");
const builtin = @import("builtin");
const yaml = @import("yaml.zig");

const Allocator = std.mem.Allocator;

pub const LicenseCategory = enum {
    permissive,
    weak_copyleft,
    strong_copyleft,
    proprietary_or_nc,
    unknown_or_missing,

    pub fn asString(self: LicenseCategory) []const u8 {
        return switch (self) {
            .permissive => "permissive",
            .weak_copyleft => "weak_copyleft",
            .strong_copyleft => "strong_copyleft",
            .proprietary_or_nc => "proprietary",
            .unknown_or_missing => "unknown",
        };
    }

    fn restrictivenessRank(self: LicenseCategory) u8 {
        return switch (self) {
            .permissive => 0,
            .weak_copyleft => 1,
            .unknown_or_missing => 2,
            .strong_copyleft => 3,
            .proprietary_or_nc => 4,
        };
    }
};

pub const LicensePolicy = struct {
    check: bool = true,
    allow: std.ArrayListUnmanaged([]u8) = .empty,
    deny: std.ArrayListUnmanaged([]u8) = .empty,
    allow_unknown: bool = false,
    allow_copyleft: bool = false,

    pub fn deinit(self: *LicensePolicy, a: Allocator) void {
        for (self.allow.items) |s| a.free(s);
        self.allow.deinit(a);
        for (self.deny.items) |s| a.free(s);
        self.deny.deinit(a);
    }

    pub fn allowsWildcard(self: *const LicensePolicy) bool {
        for (self.allow.items) |s| {
            if (std.mem.eql(u8, s, "*")) return true;
        }
        return false;
    }

    pub fn parseFromMap(a: Allocator, map: *const yaml.Map) !LicensePolicy {
        var pol: LicensePolicy = .{};
        errdefer pol.deinit(a);

        if (map.get("check")) |ck| {
            if (!ck.isNull()) {
                pol.check = ck.asBool() orelse return error.InvalidLicensePolicy;
            }
        }

        if (map.get("allow")) |av| {
            if (!av.isNull()) {
                const arr = av.asList() orelse return error.InvalidLicensePolicy;
                for (arr) |item| {
                    const s = item.asString() orelse return error.InvalidLicensePolicy;
                    const trimmed = std.mem.trim(u8, s, " \t");
                    if (trimmed.len == 0) return error.InvalidLicensePolicy;
                    const dup = try a.dupe(u8, trimmed);
                    errdefer a.free(dup);
                    try pol.allow.append(a, dup);
                }
            }
        }
        if (map.get("deny")) |dv| {
            if (!dv.isNull()) {
                const arr = dv.asList() orelse return error.InvalidLicensePolicy;
                for (arr) |item| {
                    const s = item.asString() orelse return error.InvalidLicensePolicy;
                    const trimmed = std.mem.trim(u8, s, " \t");
                    if (trimmed.len == 0) return error.InvalidLicensePolicy;
                    const dup = try a.dupe(u8, trimmed);
                    errdefer a.free(dup);
                    try pol.deny.append(a, dup);
                }
            }
        }
        if (map.get("allow_unknown")) |uv| {
            if (!uv.isNull()) {
                pol.allow_unknown = uv.asBool() orelse return error.InvalidLicensePolicy;
            }
        }
        if (map.get("allow_copyleft")) |cv| {
            if (!cv.isNull()) {
                pol.allow_copyleft = cv.asBool() orelse return error.InvalidLicensePolicy;
            }
        }
        return pol;
    }

    pub fn serializeInto(self: *const LicensePolicy, w: *std.Io.Writer, a: Allocator) !void {
        try w.writeAll("\nlicenses:\n");
        if (!self.check) {
            try w.writeAll("  check: false\n");
        }
        if (self.allow_unknown) {
            try w.writeAll("  allow_unknown: true\n");
        }
        if (self.allow_copyleft) {
            try w.writeAll("  allow_copyleft: true\n");
        }
        if (self.allow.items.len > 0) {
            const order = try a.alloc(usize, self.allow.items.len);
            defer a.free(order);
            for (order, 0..) |*slot, i| slot.* = i;
            std.mem.sort(usize, order, self.allow.items, struct {
                fn lessThan(items: []const []u8, x: usize, y: usize) bool {
                    return std.mem.lessThan(u8, items[x], items[y]);
                }
            }.lessThan);
            try w.writeAll("  allow:\n");
            for (order) |idx| {
                try w.writeAll("    - ");
                try yaml.writeYamlString(w, self.allow.items[idx]);
                try w.writeByte('\n');
            }
        }
        if (self.deny.items.len > 0) {
            const order = try a.alloc(usize, self.deny.items.len);
            defer a.free(order);
            for (order, 0..) |*slot, i| slot.* = i;
            std.mem.sort(usize, order, self.deny.items, struct {
                fn lessThan(items: []const []u8, x: usize, y: usize) bool {
                    return std.mem.lessThan(u8, items[x], items[y]);
                }
            }.lessThan);
            try w.writeAll("  deny:\n");
            for (order) |idx| {
                try w.writeAll("    - ");
                try yaml.writeYamlString(w, self.deny.items[idx]);
                try w.writeByte('\n');
            }
        }
    }

    pub fn isExplicitlyAllowed(self: *const LicensePolicy, spdx: []const u8) bool {
        return spdxAllowedByList(spdx, self.allow.items);
    }

    pub fn isExplicitlyDenied(self: *const LicensePolicy, spdx: []const u8) bool {
        return spdxDeniedByList(spdx, self.deny.items);
    }
};

fn stripSpdxModifiers(raw: []const u8) []const u8 {
    var s = std.mem.trim(u8, raw, " \t\r\n()");
    if (indexOfIgnoreCase(s, " WITH ")) |w_idx| {
        s = std.mem.trimEnd(u8, s[0..w_idx], " \t");
    }
    if (std.ascii.endsWithIgnoreCase(s, "-only")) {
        s = s[0 .. s.len - "-only".len];
    } else if (std.ascii.endsWithIgnoreCase(s, "-or-later")) {
        s = s[0 .. s.len - "-or-later".len];
    } else if (s.len > 1 and s[s.len - 1] == '+') {
        s = s[0 .. s.len - 1];
    }
    return s;
}

fn spdxAtomMatchesRule(atom: []const u8, rule: []const u8) bool {
    const a_trim = std.mem.trim(u8, atom, " \t()");
    const r_trim = std.mem.trim(u8, rule, " \t()");
    if (std.mem.eql(u8, r_trim, "*")) return true;
    if (std.ascii.eqlIgnoreCase(a_trim, r_trim)) return true;
    return std.ascii.eqlIgnoreCase(stripSpdxModifiers(a_trim), stripSpdxModifiers(r_trim));
}

fn spdxAllowedByList(spdx: []const u8, list: []const []u8) bool {
    if (list.len == 0) return false;
    const trimmed = std.mem.trim(u8, spdx, " \t\r\n()");
    if (indexOfIgnoreCase(trimmed, " OR ")) |or_idx| {
        return spdxAllowedByList(trimmed[0..or_idx], list) or spdxAllowedByList(trimmed[or_idx + 4 ..], list);
    }
    if (indexOfIgnoreCase(trimmed, " AND ")) |and_idx| {
        return spdxAllowedByList(trimmed[0..and_idx], list) and spdxAllowedByList(trimmed[and_idx + 5 ..], list);
    }
    if (std.mem.indexOfScalar(u8, trimmed, '/')) |sl| {
        const lhs = trimmed[0..sl];
        const rhs = trimmed[sl + 1 ..];
        if (classifySingleSpdx(lhs) != .unknown_or_missing and classifySingleSpdx(rhs) != .unknown_or_missing) {
            return spdxAllowedByList(lhs, list) or spdxAllowedByList(rhs, list);
        }
    }
    for (list) |entry| {
        if (spdxAtomMatchesRule(trimmed, entry)) return true;
    }
    return false;
}

fn spdxDeniedByList(spdx: []const u8, list: []const []u8) bool {
    if (list.len == 0) return false;
    const trimmed = std.mem.trim(u8, spdx, " \t\r\n()");
    if (indexOfIgnoreCase(trimmed, " OR ")) |or_idx| {
        return spdxDeniedByList(trimmed[0..or_idx], list) and spdxDeniedByList(trimmed[or_idx + 4 ..], list);
    }
    if (indexOfIgnoreCase(trimmed, " AND ")) |and_idx| {
        return spdxDeniedByList(trimmed[0..and_idx], list) or spdxDeniedByList(trimmed[and_idx + 5 ..], list);
    }
    for (list) |entry| {
        if (spdxAtomMatchesRule(trimmed, entry)) return true;
    }
    return false;
}

fn indexOfIgnoreCase(haystack: []const u8, needle: []const u8) ?usize {
    if (needle.len == 0) return 0;
    if (needle.len > haystack.len) return null;
    const first_lo = std.ascii.toLower(needle[0]);
    var i: usize = 0;
    const limit = haystack.len - needle.len;
    while (i <= limit) : (i += 1) {
        if (std.ascii.toLower(haystack[i]) == first_lo and
            std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle))
        {
            return i;
        }
    }
    return null;
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    return indexOfIgnoreCase(haystack, needle) != null;
}

fn classifySingleSpdx(raw: []const u8) LicenseCategory {
    const base = stripSpdxModifiers(raw);
    if (base.len == 0) return .unknown_or_missing;

    const permissive_ids = [_][]const u8{
        "MIT",
        "MIT-0",
        "Apache-2.0",
        "BSD-1-Clause",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "BSD-3-Clause-Clear",
        "ISC",
        "Zlib",
        "0BSD",
        "Unlicense",
        "BSL-1.0",
        "CC0-1.0",
        "WTFPL",
        "BlueOak-1.0.0",
        "NCSA",
        "PostgreSQL",
        "JSON",
    };
    for (permissive_ids) |id| {
        if (std.ascii.eqlIgnoreCase(base, id)) return .permissive;
    }

    const weak_ids = [_][]const u8{
        "MPL-2.0",
        "MPL-1.1",
        "LGPL-2.0",
        "LGPL-2.1",
        "LGPL-3.0",
        "EPL-1.0",
        "EPL-2.0",
        "CDDL-1.0",
        "EUPL-1.2",
    };
    for (weak_ids) |id| {
        if (std.ascii.eqlIgnoreCase(base, id)) return .weak_copyleft;
    }

    const strong_ids = [_][]const u8{
        "GPL-1.0",
        "GPL-2.0",
        "GPL-3.0",
        "AGPL-3.0",
        "AGPL-1.0",
        "SSPL-1.0",
        "OSL-3.0",
        "CPAL-1.0",
    };
    for (strong_ids) |id| {
        if (std.ascii.eqlIgnoreCase(base, id)) return .strong_copyleft;
    }

    if (containsIgnoreCase(base, "NonCommercial") or
        containsIgnoreCase(base, "-NC") or
        containsIgnoreCase(base, "Proprietary") or
        std.ascii.eqlIgnoreCase(base, "BUSL-1.1") or
        std.ascii.eqlIgnoreCase(base, "Elastic-2.0"))
    {
        return .proprietary_or_nc;
    }

    return .unknown_or_missing;
}

/// Classifies an SPDX license ID or compound SPDX expression (`A OR B`, `A AND B`, `A WITH Exc`).
/// - `A OR B` (dual-licensed): least restrictive alternative (consumer may choose the permissive license).
/// - `A AND B` (mixed/conjunctive): most restrictive term (consumer must comply with all terms).
pub fn classifySpdx(expr: []const u8) LicenseCategory {
    const trimmed = std.mem.trim(u8, expr, " \t\r\n()");
    if (trimmed.len == 0) return .unknown_or_missing;

    if (indexOfIgnoreCase(trimmed, " OR ")) |or_idx| {
        const lhs = classifySpdx(trimmed[0..or_idx]);
        const rhs = classifySpdx(trimmed[or_idx + 4 ..]);
        return if (lhs.restrictivenessRank() <= rhs.restrictivenessRank()) lhs else rhs;
    }
    if (indexOfIgnoreCase(trimmed, " AND ")) |and_idx| {
        const lhs = classifySpdx(trimmed[0..and_idx]);
        const rhs = classifySpdx(trimmed[and_idx + 5 ..]);
        return if (lhs.restrictivenessRank() >= rhs.restrictivenessRank()) lhs else rhs;
    }
    // Also handle slash-separated dual licenses found in legacy Cargo.toml (`MIT/Apache-2.0`).
    if (std.mem.indexOfScalar(u8, trimmed, '/')) |sl| {
        const lhs = classifySpdx(trimmed[0..sl]);
        const rhs = classifySpdx(trimmed[sl + 1 ..]);
        if (lhs != .unknown_or_missing and rhs != .unknown_or_missing) {
            return if (lhs.restrictivenessRank() <= rhs.restrictivenessRank()) lhs else rhs;
        }
    }
    return classifySingleSpdx(trimmed);
}

pub fn spdxRequiresAttribution(spdx: []const u8) bool {
    const base = stripSpdxModifiers(spdx);
    if (std.ascii.eqlIgnoreCase(base, "Unlicense") or
        std.ascii.eqlIgnoreCase(base, "CC0-1.0") or
        std.ascii.eqlIgnoreCase(base, "0BSD") or
        std.ascii.eqlIgnoreCase(base, "WTFPL") or
        std.ascii.eqlIgnoreCase(base, "MIT-0"))
    {
        return false;
    }
    return base.len > 0;
}

/// Fingerprints common LICENSE / COPYING file text into a canonical SPDX identifier.
pub fn fingerprintLicenseText(text: []const u8) ?[]const u8 {
    // Check explicit SPDX identifier inside license file first.
    if (extractSpdxFromHeader(text)) |id| {
        if (classifySpdx(id) != .unknown_or_missing) return id;
    }

    if (containsIgnoreCase(text, "Server Side Public License")) return "SSPL-1.0";
    if (containsIgnoreCase(text, "GNU AFFERO GENERAL PUBLIC LICENSE")) return "AGPL-3.0";
    if (containsIgnoreCase(text, "GNU LESSER GENERAL PUBLIC LICENSE")) {
        if (containsIgnoreCase(text, "Version 3")) return "LGPL-3.0";
        if (containsIgnoreCase(text, "Version 2.1")) return "LGPL-2.1";
        return "LGPL-2.1";
    }
    if (containsIgnoreCase(text, "GNU GENERAL PUBLIC LICENSE")) {
        if (containsIgnoreCase(text, "Version 3")) return "GPL-3.0";
        if (containsIgnoreCase(text, "Version 2")) return "GPL-2.0";
        return "GPL-3.0";
    }
    if (containsIgnoreCase(text, "Mozilla Public License Version 2.0") or
        containsIgnoreCase(text, "Mozilla Public License, v. 2.0"))
    {
        return "MPL-2.0";
    }
    if ((containsIgnoreCase(text, "Apache License") and containsIgnoreCase(text, "Version 2.0")) or
        containsIgnoreCase(text, "www.apache.org/licenses/LICENSE-2.0"))
    {
        return "Apache-2.0";
    }
    if (containsIgnoreCase(text, "Boost Software License")) return "BSL-1.0";
    if (containsIgnoreCase(text, "free and unencumbered software released into the public domain") or
        containsIgnoreCase(text, "unlicense.org"))
    {
        return "Unlicense";
    }
    if (containsIgnoreCase(text, "Zero-Clause BSD") or
        (containsIgnoreCase(text, "Permission to use, copy, modify, and/or distribute this software for any purpose with or without fee is hereby granted") and
            !containsIgnoreCase(text, "above copyright notice")))
    {
        return "0BSD";
    }
    if (containsIgnoreCase(text, "ISC License") or
        containsIgnoreCase(text, "Permission to use, copy, modify, and/or distribute this software for any purpose with or without fee is hereby granted, provided that the above copyright notice"))
    {
        return "ISC";
    }
    if (containsIgnoreCase(text, "zlib License") or
        (containsIgnoreCase(text, "This software is provided 'as-is'") and containsIgnoreCase(text, "Altered source versions must be plainly marked")))
    {
        return "Zlib";
    }
    if (containsIgnoreCase(text, "MIT License") or
        (containsIgnoreCase(text, "Permission is hereby granted, free of charge") and containsIgnoreCase(text, "without restriction")))
    {
        return "MIT";
    }
    if (containsIgnoreCase(text, "Redistribution and use in source and binary forms")) {
        if (containsIgnoreCase(text, "Neither the name of") or containsIgnoreCase(text, "nor the names of its contributors")) {
            return "BSD-3-Clause";
        }
        return "BSD-2-Clause";
    }
    if (containsIgnoreCase(text, "CC0 1.0 Universal") or containsIgnoreCase(text, "Creative Commons Zero")) {
        return "CC0-1.0";
    }
    if (containsIgnoreCase(text, "NonCommercial") or
        containsIgnoreCase(text, "non-commercial use only") or
        containsIgnoreCase(text, "Non-Commercial"))
    {
        return "NonCommercial";
    }
    if (containsIgnoreCase(text, "Proprietary") or
        (containsIgnoreCase(text, "All rights reserved") and !containsIgnoreCase(text, "Redistribution")))
    {
        return "Proprietary";
    }
    return null;
}

/// Extracts the SPDX expression from a `SPDX-License-Identifier:` line inside `header_text`.
pub fn extractSpdxFromHeader(header_text: []const u8) ?[]const u8 {
    const marker = "SPDX-License-Identifier:";
    var lines = std.mem.splitScalar(u8, header_text, '\n');
    while (lines.next()) |raw_line| {
        const idx = indexOfIgnoreCase(raw_line, marker) orelse continue;
        var rest = std.mem.trim(u8, raw_line[idx + marker.len ..], " \t\r");
        // Strip trailing C/HTML/Lua/shell comment closers (`*/`, `-->`, `#`).
        if (std.mem.indexOf(u8, rest, "*/")) |end| rest = rest[0..end];
        if (std.mem.indexOf(u8, rest, "-->")) |end| rest = rest[0..end];
        rest = std.mem.trim(u8, rest, " \t\r\"';,");
        if (rest.len > 0 and rest.len <= 128) return rest;
    }
    return null;
}

// ── File Helpers (No-Follow / Symlink Safe) ──────────────────────────────────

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

fn readRegularPrefixAlloc(allocator: Allocator, path: []const u8, max_bytes: usize) ?[]u8 {
    const pz = allocator.dupeSentinel(u8, path, 0) catch return null;
    defer allocator.free(pz);

    const fd = std.posix.openatZ(
        std.posix.AT.FDCWD,
        pz.ptr,
        .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true, .CLOEXEC = true },
        0,
    ) catch return null;
    defer _ = std.c.close(fd);

    const ftype = lstatFileTypeZ(pz.ptr) orelse return null;
    if (ftype != std.c.S.IFREG) return null;

    const buf = allocator.alloc(u8, max_bytes) catch return null;
    defer allocator.free(buf);
    var total: usize = 0;
    while (total < max_bytes) {
        const n = std.posix.read(fd, buf[total..]) catch return null;
        if (n == 0) break;
        total += n;
    }
    return allocator.dupe(u8, buf[0..total]) catch null;
}

const LICENSE_FILENAMES = [_][]const u8{
    "LICENSE",
    "LICENSE.txt",
    "LICENSE.md",
    "LICENSE-MIT",
    "LICENSE-APACHE",
    "LICENSE-APACHE-2.0",
    "COPYING",
    "COPYING.txt",
    "COPYING.md",
    "COPYING.LESSER",
    "UNLICENSE",
    "UNLICENSE.txt",
};

const NOTICE_FILENAMES = [_][]const u8{
    "NOTICE",
    "NOTICE.txt",
    "NOTICE.md",
};

pub fn isLicenseFileName(name: []const u8) bool {
    for (LICENSE_FILENAMES) |cand| {
        if (std.ascii.eqlIgnoreCase(name, cand)) return true;
    }
    return false;
}

pub fn isNoticeFileName(name: []const u8) bool {
    for (NOTICE_FILENAMES) |cand| {
        if (std.ascii.eqlIgnoreCase(name, cand)) return true;
    }
    return false;
}

fn isSourceFileForSpdxScan(name: []const u8) bool {
    const exts = [_][]const u8{
        ".zig", ".c", ".h", ".cpp", ".cc", ".cxx", ".hpp", ".hh", ".hxx",
        ".m", ".mm", ".metal", ".rs", ".py", ".js", ".ts", ".mjs", ".cjs",
        ".sh", ".bash", ".cu", ".cuh", ".hip", ".swift", ".cmake", ".mk", ".txt",
    };
    if (std.ascii.eqlIgnoreCase(name, "CMakeLists.txt") or std.ascii.eqlIgnoreCase(name, "Makefile")) return true;
    for (exts) |ext| {
        if (std.ascii.endsWithIgnoreCase(name, ext)) return true;
    }
    return false;
}

fn extractQuotedFieldFromLine(raw: []const u8) ?[]const u8 {
    const t = std.mem.trim(u8, raw, " \t\r,");
    if (t.len < 2) return null;
    if (t[0] == '"') {
        const end = std.mem.indexOfScalarPos(u8, t, 1, '"') orelse return null;
        return t[1..end];
    }
    if (t[0] == '\'') {
        const end = std.mem.indexOfScalarPos(u8, t, 1, '\'') orelse return null;
        return t[1..end];
    }
    return null;
}

fn parseTomlLicenseField(text: []const u8, section_name: []const u8) ?[]const u8 {
    var in_sec = false;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        if (line[0] == '[') {
            in_sec = std.mem.startsWith(u8, line, section_name);
            continue;
        }
        if (!in_sec) continue;
        const eq = std.mem.indexOfScalar(u8, line, '=') orelse continue;
        const key = std.mem.trim(u8, line[0..eq], " \t");
        if (!std.mem.eql(u8, key, "license")) continue;
        const rhs = std.mem.trim(u8, line[eq + 1 ..], " \t");
        if (extractQuotedFieldFromLine(rhs)) |q| return q;
        // pyproject.toml inline table: `license = { text = "MIT" }`
        if (std.mem.indexOf(u8, rhs, "text")) |ti| {
            if (std.mem.indexOfScalarPos(u8, rhs, ti, '=')) |teq| {
                if (extractQuotedFieldFromLine(rhs[teq + 1 ..])) |q| return q;
            }
        }
    }
    return null;
}

fn parsePackageJsonLicense(allocator: Allocator, text: []const u8) ?[]u8 {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, text, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const lv = parsed.value.object.get("license") orelse return null;
    if (lv != .string or lv.string.len == 0) return null;
    return allocator.dupe(u8, lv.string) catch null;
}

// ── License Findings, Report & Compliance Evaluation ─────────────────────────

pub const LicenseFinding = struct {
    path: []u8,
    spdx: []u8,
    category: LicenseCategory,
    from_source_header: bool = false,

    pub fn deinit(self: *LicenseFinding, a: Allocator) void {
        a.free(self.path);
        a.free(self.spdx);
    }
};

pub const LicenseReport = struct {
    allocator: Allocator,
    primary_license: ?[]u8 = null,
    primary_category: LicenseCategory = .unknown_or_missing,
    requires_attribution: bool = false,
    has_license_file: bool = false,
    has_notice_file: bool = false,
    findings: std.ArrayListUnmanaged(LicenseFinding) = .empty,
    warnings: std.ArrayListUnmanaged([]u8) = .empty,
    blocked: bool = false,
    block_path: ?[]u8 = null,
    block_spdx: ?[]u8 = null,
    block_reason: ?[]u8 = null,

    pub fn init(allocator: Allocator) LicenseReport {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *LicenseReport) void {
        const a = self.allocator;
        if (self.primary_license) |s| a.free(s);
        for (self.findings.items) |*f| f.deinit(a);
        self.findings.deinit(a);
        for (self.warnings.items) |w| a.free(w);
        self.warnings.deinit(a);
        if (self.block_path) |s| a.free(s);
        if (self.block_spdx) |s| a.free(s);
        if (self.block_reason) |s| a.free(s);
    }

    fn addFinding(
        self: *LicenseReport,
        path: []const u8,
        spdx: []const u8,
        from_source_header: bool,
    ) Allocator.Error!void {
        const a = self.allocator;
        const p_dup = try a.dupe(u8, path);
        errdefer a.free(p_dup);
        const s_dup = try a.dupe(u8, spdx);
        errdefer a.free(s_dup);
        try self.findings.append(a, .{
            .path = p_dup,
            .spdx = s_dup,
            .category = classifySpdx(spdx),
            .from_source_header = from_source_header,
        });
    }

    fn addWarning(self: *LicenseReport, msg: []const u8) Allocator.Error!void {
        const dup = try self.allocator.dupe(u8, msg);
        errdefer self.allocator.free(dup);
        try self.warnings.append(self.allocator, dup);
    }

    fn setBlocked(self: *LicenseReport, path: []const u8, spdx: []const u8, reason: []const u8) Allocator.Error!void {
        if (self.blocked) return;
        const a = self.allocator;
        self.block_path = try a.dupe(u8, path);
        self.block_spdx = try a.dupe(u8, spdx);
        self.block_reason = try a.dupe(u8, reason);
        self.blocked = true;
    }
};

fn scanSourceSpdxHeadersRec(
    allocator: Allocator,
    report: *LicenseReport,
    dir_path: []const u8,
    depth: usize,
) Allocator.Error!void {
    if (depth > 32) return;
    const dir_z = try allocator.dupeSentinel(u8, dir_path, 0);
    defer allocator.free(dir_z);

    const dir_fd = std.posix.openatZ(
        std.posix.AT.FDCWD,
        dir_z.ptr,
        .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true },
        0,
    ) catch return;

    const dir = std.c.fdopendir(dir_fd) orelse {
        _ = std.c.close(dir_fd);
        return;
    };
    defer _ = std.c.closedir(dir);

    while (std.c.readdir(dir)) |ent| {
        const name = std.mem.sliceTo(&ent.name, 0);
        if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..") or std.mem.eql(u8, name, ".git")) continue;
        const child = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir_path, name });
        defer allocator.free(child);
        const child_z = try allocator.dupeSentinel(u8, child, 0);
        defer allocator.free(child_z);

        const ftype = lstatFileTypeZ(child_z.ptr) orelse continue;
        if (ftype == std.c.S.IFDIR) {
            try scanSourceSpdxHeadersRec(allocator, report, child, depth + 1);
        } else if (ftype == std.c.S.IFREG and isSourceFileForSpdxScan(name)) {
            if (readRegularPrefixAlloc(allocator, child, 4096)) |hdr| {
                defer allocator.free(hdr);
                if (extractSpdxFromHeader(hdr)) |spdx| {
                    try report.addFinding(child, spdx, true);
                }
            }
        }
    }
}

/// Scans `pkg_dir` for all license declarations (`quickpack.yaml`, `LICENSE*`/`COPYING*`/`NOTICE*`,
/// `Cargo.toml`, `package.json`, `pyproject.toml`, and per-file `SPDX-License-Identifier:` headers)
/// and evaluates fail-closed compliance against `policy_opt`.
/// When `is_code_pkg` is true (`backend`, `kernel`, `lib`), missing license metadata fails closed
/// unless `policy.allow_unknown == true`.
pub fn checkPackageLicense(
    allocator: Allocator,
    io: std.Io,
    pkg_dir: []const u8,
    is_code_pkg: bool,
    policy_opt: ?*const LicensePolicy,
) Allocator.Error!LicenseReport {
    _ = io;
    var report = LicenseReport.init(allocator);
    errdefer report.deinit();

    const clean_dir = std.mem.trimEnd(u8, pkg_dir, "/");
    if (clean_dir.len == 0) return report;

    // 1. Check `quickpack.yaml` (`package.license`).
    const qpk_path = try std.fmt.allocPrint(allocator, "{s}/quickpack.yaml", .{clean_dir});
    defer allocator.free(qpk_path);
    if (readRegularPrefixAlloc(allocator, qpk_path, 256 * 1024)) |qtxt| {
        defer allocator.free(qtxt);
        if (yaml.parse(allocator, qtxt)) |doc_val| {
            var doc = doc_val;
            defer doc.deinit();
            if (doc.asMap()) |rm| {
                const pkg_m = rm.getMap("package") orelse rm;
                if (pkg_m.getString("license")) |lic| {
                    const trimmed = std.mem.trim(u8, lic, " \t");
                    if (trimmed.len > 0) {
                        try report.addFinding(qpk_path, trimmed, false);
                    }
                }
            }
        } else |_| {}
    }

    // 2. Scan top-level directory for `LICENSE*`, `COPYING*`, `UNLICENSE*`, `NOTICE*`, and ecosystem manifests.
    var root_has_mit = false;
    var root_has_apache = false;

    const dir_z = try allocator.dupeSentinel(u8, clean_dir, 0);
    defer allocator.free(dir_z);
    if (std.c.opendir(dir_z.ptr)) |dir| {
        defer _ = std.c.closedir(dir);
        while (std.c.readdir(dir)) |ent| {
            const name = std.mem.sliceTo(&ent.name, 0);
            if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) continue;
            const child = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ clean_dir, name });
            defer allocator.free(child);

            if (isNoticeFileName(name)) {
                report.has_notice_file = true;
                report.requires_attribution = true;
                continue;
            }
            if (isLicenseFileName(name)) {
                report.has_license_file = true;
                if (readRegularPrefixAlloc(allocator, child, 64 * 1024)) |ltxt| {
                    defer allocator.free(ltxt);
                    const fp = fingerprintLicenseText(ltxt) orelse "UNKNOWN";
                    try report.addFinding(child, fp, false);
                    if (std.ascii.eqlIgnoreCase(fp, "MIT")) root_has_mit = true;
                    if (std.ascii.eqlIgnoreCase(fp, "Apache-2.0")) root_has_apache = true;
                }
                continue;
            }
            if (std.mem.eql(u8, name, "Cargo.toml")) {
                if (readRegularPrefixAlloc(allocator, child, 64 * 1024)) |ctxt| {
                    defer allocator.free(ctxt);
                    if (parseTomlLicenseField(ctxt, "[package]")) |lic| {
                        try report.addFinding(child, lic, false);
                    }
                }
            } else if (std.mem.eql(u8, name, "pyproject.toml")) {
                if (readRegularPrefixAlloc(allocator, child, 64 * 1024)) |ptxt| {
                    defer allocator.free(ptxt);
                    if (parseTomlLicenseField(ptxt, "[project]")) |lic| {
                        try report.addFinding(child, lic, false);
                    }
                }
            } else if (std.mem.eql(u8, name, "package.json")) {
                if (readRegularPrefixAlloc(allocator, child, 64 * 1024)) |jtxt| {
                    defer allocator.free(jtxt);
                    if (parsePackageJsonLicense(allocator, jtxt)) |lic| {
                        defer allocator.free(lic);
                        try report.addFinding(child, lic, false);
                    }
                }
            }
        }
    }

    // 3. Scan all source files recursively for `SPDX-License-Identifier:` headers.
    try scanSourceSpdxHeadersRec(allocator, &report, clean_dir, 0);

    // 4. Determine primary license summary (handling dual-license `LICENSE-MIT` + `LICENSE-APACHE` cleanly).
    if (root_has_mit and root_has_apache) {
        report.primary_license = try allocator.dupe(u8, "MIT OR Apache-2.0");
        report.primary_category = .permissive;
    }
    if (report.primary_license == null) {
        for (report.findings.items) |f| {
            if (!f.from_source_header and f.category != .unknown_or_missing) {
                report.primary_license = try allocator.dupe(u8, f.spdx);
                report.primary_category = f.category;
                break;
            }
        }
    }
    if (report.primary_license == null and report.findings.items.len > 0) {
        report.primary_license = try allocator.dupe(u8, report.findings.items[0].spdx);
        report.primary_category = report.findings.items[0].category;
    }

    if (report.primary_license) |pl| {
        if (spdxRequiresAttribution(pl)) report.requires_attribution = true;
    }

    // 5. Evaluate fail-closed compliance uniformly across ALL packages and ALL findings
    // (catching hidden GPL/denied SPDX source headers inside an otherwise permissive repo!).
    // When `licenses.check: false`, skip blocking while still recording SPDX + attribution.
    const default_pol: LicensePolicy = .{};
    const pol = policy_opt orelse &default_pol;
    const has_explicit_allow = pol.allow.items.len > 0;
    const allow_all = pol.allowsWildcard();

    if (pol.check) {
        for (report.findings.items) |f| {
            if (pol.isExplicitlyDenied(f.spdx)) {
                try report.setBlocked(f.path, f.spdx, "explicitly denied by licenses.deny");
                break;
            }
            if (allow_all) continue;
            if (has_explicit_allow) {
                if (pol.isExplicitlyAllowed(f.spdx)) continue;
                if (f.category == .unknown_or_missing and pol.allow_unknown) continue;
                if ((f.category == .weak_copyleft or f.category == .strong_copyleft) and pol.allow_copyleft) continue;
                const reason = if (f.from_source_header)
                    "source SPDX-License-Identifier is not in licenses.allow (fail-closed)"
                else
                    "detected license is not in licenses.allow (fail-closed)";
                try report.setBlocked(f.path, f.spdx, reason);
                break;
            }
            switch (f.category) {
                .permissive => {},
                .weak_copyleft => {
                    if (!pol.allow_copyleft) {
                        try report.addWarning("weak-copyleft license requires explicit licenses.allow entry for vendored/copied packages");
                        try report.setBlocked(f.path, f.spdx, "weak-copyleft license blocked by default (add to licenses.allow to permit)");
                        break;
                    }
                },
                .strong_copyleft => {
                    if (!pol.allow_copyleft) {
                        const reason = if (f.from_source_header)
                            "strong-copyleft SPDX-License-Identifier detected in source file (fail-closed)"
                        else
                            "strong-copyleft license blocked by default (add to licenses.allow to permit)";
                        try report.setBlocked(f.path, f.spdx, reason);
                        break;
                    }
                },
                .proprietary_or_nc => {
                    try report.setBlocked(f.path, f.spdx, "proprietary or non-commercial license blocked by default");
                    break;
                },
                .unknown_or_missing => {
                    if (!pol.allow_unknown) {
                        try report.setBlocked(f.path, f.spdx, "unrecognized license (fail-closed; declare SPDX or add to licenses.allow)");
                        break;
                    }
                },
            }
        }

        // 6. Missing license check: fail-closed uniformly across ALL packages unless `allow_unknown: true` or `allow: ["*"]`!
        if (!report.blocked and report.findings.items.len == 0) {
            if (!pol.allow_unknown and !allow_all) {
                try report.setBlocked(
                    clean_dir,
                    "MISSING",
                    "no LICENSE/COPYING file, package.license, or SPDX-License-Identifier found (fail-closed)",
                );
            } else {
                try report.addWarning("no LICENSE/SPDX metadata found (allowed by licenses policy)");
            }
        }
    }
    _ = is_code_pkg;

    // Attribution advisory when Apache-2.0 / NOTICE is present.
    if (report.has_notice_file) {
        try report.addWarning("NOTICE file present: preserve LICENSE and NOTICE attribution when redistributing");
    }

    return report;
}

/// Preserves root-level `LICENSE*` / `COPYING*` / `UNLICENSE*` and `NOTICE*` files from a monorepo
/// staging root into an extracted subdir install directory when the subdir doesn't ship its own copies.
pub fn preserveMonorepoAttribution(
    allocator: Allocator,
    io: std.Io,
    monorepo_root: []const u8,
    install_dir: []const u8,
) !void {
    const clean_root = std.mem.trimEnd(u8, monorepo_root, "/");
    const clean_dst = std.mem.trimEnd(u8, install_dir, "/");
    if (clean_root.len == 0 or clean_dst.len == 0) return;

    var dst_has_license = false;
    var dst_has_notice = false;
    const dst_z = try allocator.dupeSentinel(u8, clean_dst, 0);
    defer allocator.free(dst_z);
    if (std.c.opendir(dst_z.ptr)) |d| {
        defer _ = std.c.closedir(d);
        while (std.c.readdir(d)) |ent| {
            const name = std.mem.sliceTo(&ent.name, 0);
            if (isLicenseFileName(name)) dst_has_license = true;
            if (isNoticeFileName(name)) dst_has_notice = true;
        }
    }

    if (dst_has_license and dst_has_notice) return;

    const root_z = try allocator.dupeSentinel(u8, clean_root, 0);
    defer allocator.free(root_z);
    const root_d = std.c.opendir(root_z.ptr) orelse return;
    defer _ = std.c.closedir(root_d);

    while (std.c.readdir(root_d)) |ent| {
        const name = std.mem.sliceTo(&ent.name, 0);
        const want = (!dst_has_license and isLicenseFileName(name)) or (!dst_has_notice and isNoticeFileName(name));
        if (!want) continue;

        const src_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ clean_root, name });
        defer allocator.free(src_path);
        const data = readRegularPrefixAlloc(allocator, src_path, 256 * 1024) orelse continue;
        defer allocator.free(data);

        const dst_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ clean_dst, name });
        defer allocator.free(dst_path);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = dst_path, .data = data });
    }
}

// ── Automated Third-Party Attribution (`THIRD_PARTY_NOTICES.md`) ─────────────

pub const NoticeEntryInput = struct {
    name: []const u8,
    kind: []const u8,
    source: []const u8,
    resolved: []const u8,
    subdir: ?[]const u8 = null,
    version: ?[]const u8 = null,
    commit: ?[]const u8 = null,
    license: ?[]const u8 = null,
    install_path: []const u8,
    sha256: []const u8,
    transitive: bool = false,
};

fn collectMatchingFilesSorted(
    allocator: Allocator,
    dir_path: []const u8,
    want_notice: bool,
) Allocator.Error!std.ArrayListUnmanaged([]u8) {
    var names: std.ArrayListUnmanaged([]u8) = .empty;
    errdefer {
        for (names.items) |n| allocator.free(n);
        names.deinit(allocator);
    }

    const dir_z = try allocator.dupeSentinel(u8, dir_path, 0);
    defer allocator.free(dir_z);
    const dir = std.c.opendir(dir_z.ptr) orelse return names;
    defer _ = std.c.closedir(dir);

    while (std.c.readdir(dir)) |ent| {
        const name = std.mem.sliceTo(&ent.name, 0);
        const match = if (want_notice) isNoticeFileName(name) else isLicenseFileName(name);
        if (!match) continue;
        const dup = try allocator.dupe(u8, name);
        errdefer allocator.free(dup);
        try names.append(allocator, dup);
    }
    std.mem.sort([]u8, names.items, {}, struct {
        fn lessThan(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lessThan);
    return names;
}

fn writeCopyrightLines(w: *std.Io.Writer, text: []const u8) !void {
    var wrote_any = false;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0 or line.len > 200) continue;
        if (containsIgnoreCase(line, "Copyright")) {
            if (!wrote_any) {
                try w.writeAll("- Attribution:\n");
                wrote_any = true;
            }
            try w.print("  - {s}\n", .{line});
        }
    }
}

/// Deterministically generates `THIRD_PARTY_NOTICES.md` covering every direct and transitive
/// package in `quickpack.lock` (sorted by name, preserving copyright lines and full `NOTICE` /
/// `LICENSE` file texts).
pub fn generateNotices(
    allocator: Allocator,
    io: std.Io,
    project_name: []const u8,
    project_version: []const u8,
    entries: []const NoticeEntryInput,
) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;

    try w.writeAll("# Third-Party Software Notices\n\n");
    try w.print("Generated automatically by `quickpack` (`qpk`) for **{s}@{s}**.\n\n", .{
        project_name,
        project_version,
    });

    if (entries.len == 0) {
        try w.writeAll("_No third-party dependencies locked._\n");
        return aw.toOwnedSlice();
    }

    const order = try allocator.alloc(usize, entries.len);
    defer allocator.free(order);
    for (order, 0..) |*slot, i| slot.* = i;
    std.mem.sort(usize, order, entries, struct {
        fn lessThan(items: []const NoticeEntryInput, a: usize, b: usize) bool {
            return std.mem.lessThan(u8, items[a].name, items[b].name);
        }
    }.lessThan);

    try w.writeAll("## Summary\n\n");
    try w.writeAll("| Package | Version | SPDX License | Scope | Source | SHA-256 |\n");
    try w.writeAll("| --- | --- | --- | --- | --- | --- |\n");

    for (order) |idx| {
        const e = entries[idx];
        var live_lic_owned: ?[]u8 = null;
        defer if (live_lic_owned) |s| allocator.free(s);
        const spdx = e.license orelse blk_l: {
            var rep = try checkPackageLicense(allocator, io, e.install_path, true, null);
            defer rep.deinit();
            if (rep.primary_license) |pl| {
                live_lic_owned = try allocator.dupe(u8, pl);
                break :blk_l live_lic_owned.?;
            }
            break :blk_l "UNKNOWN";
        };
        const ver = e.version orelse "-";
        const scope = if (e.transitive) "transitive" else "direct";
        const short_sha = e.sha256[0..@min(e.sha256.len, 16)];
        try w.print("| `{s}` | `{s}` | `{s}` | {s} | `{s}` | `{s}` |\n", .{
            e.name, ver, spdx, scope, e.resolved, short_sha,
        });
    }

    try w.writeAll("\n---\n");

    for (order) |idx| {
        const e = entries[idx];
        var live_lic_owned: ?[]u8 = null;
        defer if (live_lic_owned) |s| allocator.free(s);
        const spdx = e.license orelse blk_l: {
            var rep = try checkPackageLicense(allocator, io, e.install_path, true, null);
            defer rep.deinit();
            if (rep.primary_license) |pl| {
                live_lic_owned = try allocator.dupe(u8, pl);
                break :blk_l live_lic_owned.?;
            }
            break :blk_l "UNKNOWN";
        };

        try w.print("\n## {s}\n\n", .{e.name});
        try w.print("- Kind: `{s}` ({s})\n", .{ e.kind, if (e.transitive) "transitive" else "direct" });
        if (e.version) |v| try w.print("- Version: `{s}`\n", .{v});
        try w.print("- SPDX License: `{s}`\n", .{spdx});
        try w.print("- Source: `{s}`\n", .{e.resolved});
        if (e.subdir) |sd| try w.print("- Subdir: `{s}`\n", .{sd});
        if (e.commit) |cm| try w.print("- Commit: `{s}`\n", .{cm});
        try w.print("- Content SHA-256: `{s}`\n", .{e.sha256});

        var notice_files = try collectMatchingFilesSorted(allocator, e.install_path, true);
        defer {
            for (notice_files.items) |n| allocator.free(n);
            notice_files.deinit(allocator);
        }
        var license_files = try collectMatchingFilesSorted(allocator, e.install_path, false);
        defer {
            for (license_files.items) |n| allocator.free(n);
            license_files.deinit(allocator);
        }

        // Emit extracted copyright lines from license/notice files.
        for (license_files.items) |fname| {
            const fp = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ e.install_path, fname });
            defer allocator.free(fp);
            if (readRegularPrefixAlloc(allocator, fp, 64 * 1024)) |txt| {
                defer allocator.free(txt);
                try writeCopyrightLines(w, txt);
            }
        }
        for (notice_files.items) |fname| {
            const fp = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ e.install_path, fname });
            defer allocator.free(fp);
            if (readRegularPrefixAlloc(allocator, fp, 64 * 1024)) |txt| {
                defer allocator.free(txt);
                try writeCopyrightLines(w, txt);
            }
        }

        // Embed full NOTICE files.
        for (notice_files.items) |fname| {
            const fp = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ e.install_path, fname });
            defer allocator.free(fp);
            if (readRegularPrefixAlloc(allocator, fp, 128 * 1024)) |txt| {
                defer allocator.free(txt);
                const trimmed = std.mem.trim(u8, txt, "\r\n");
                try w.print("\n### {s}\n\n```text\n{s}\n```\n", .{ fname, trimmed });
            }
        }

        // Embed full LICENSE / COPYING files.
        for (license_files.items) |fname| {
            const fp = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ e.install_path, fname });
            defer allocator.free(fp);
            if (readRegularPrefixAlloc(allocator, fp, 128 * 1024)) |txt| {
                defer allocator.free(txt);
                const trimmed = std.mem.trim(u8, txt, "\r\n");
                try w.print("\n### {s}\n\n```text\n{s}\n```\n", .{ fname, trimmed });
            }
        }
    }

    return aw.toOwnedSlice();
}
