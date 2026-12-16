//! Full SemVer 2.0 parser, npm-style version range parser & matcher, and
//! deterministic git/monorepo tag resolver for `quickpack` (`qpk`).
//!
//! Supported SemVer 2.0 versions:
//! - `major.minor.patch[-prerelease][+build]` (optional leading `v`/`V`)
//!
//! Supported npm-style range syntax:
//! - Exact: `1.2.3`, `=1.2.3`, `v1.2.3`
//! - Caret: `^1.2.3` (`>=1.2.3 <2.0.0`), `^0.2.3` (`>=0.2.3 <0.3.0`), `^0.0.3` (`>=0.0.3 <0.0.4`), plus partials (`^1.2`, `^1`, `^0.0`, `^0`)
//! - Tilde: `~1.2.3` (`>=1.2.3 <1.3.0`), `~1.2` (`>=1.2.0 <1.3.0`), `~1` (`>=1.0.0 <2.0.0`)
//! - Comparators & AND/OR sets: `>=1.0.0 <2.0.0`, `^1.2.0 || ^2.0.0`
//! - Hyphen ranges: `1.2.3 - 2.3.4`, `1.2 - 2.3`
//! - Wildcards / X-ranges: `*`, `x`, `X`, `1.x`, `1.2.x`, `1.*`, `1.2`, `1`
//! - npm prerelease matching rule: prerelease versions only match a comparator set when at least
//!   one comparator in that same set specifies an explicit prerelease on the same `(major, minor, patch)` tuple.
//!
//! Monorepo tag matching:
//! - Root tags: `v1.2.3`, `1.2.3`
//! - Package-scoped tags: `<pkg>@1.2.3`, `<pkg>@v1.2.3`, `<pkg>-v1.2.3`, `<pkg>-1.2.3`, `<pkg>/v1.2.3`, `<pkg>/1.2.3`

const std = @import("std");

const Allocator = std.mem.Allocator;

pub const SemverError = error{
    InvalidVersion,
    InvalidRange,
    OutOfMemory,
};

fn isAsciiDigits(s: []const u8) bool {
    if (s.len == 0) return false;
    for (s) |c| {
        if (c < '0' or c > '9') return false;
    }
    return true;
}

fn isValidIdentChars(s: []const u8) bool {
    if (s.len == 0) return false;
    for (s) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '-')) return false;
    }
    return true;
}

fn parseUintNoLeadingZero(s: []const u8) ?u64 {
    if (!isAsciiDigits(s)) return null;
    if (s.len > 1 and s[0] == '0') return null;
    return std.fmt.parseInt(u64, s, 10) catch null;
}

fn isValidPrerelease(s: []const u8) bool {
    if (s.len == 0) return false;
    var it = std.mem.splitScalar(u8, s, '.');
    while (it.next()) |seg| {
        if (!isValidIdentChars(seg)) return false;
        // SemVer 2.0 §9: numeric prerelease identifiers MUST NOT include leading zeroes.
        if (isAsciiDigits(seg) and seg.len > 1 and seg[0] == '0') return false;
    }
    return true;
}

fn isValidBuild(s: []const u8) bool {
    if (s.len == 0) return false;
    var it = std.mem.splitScalar(u8, s, '.');
    while (it.next()) |seg| {
        if (!isValidIdentChars(seg)) return false;
    }
    return true;
}

fn comparePrereleaseIdent(a: []const u8, b: []const u8) std.math.Order {
    const a_num = isAsciiDigits(a);
    const b_num = isAsciiDigits(b);
    if (a_num and b_num) {
        // Both are valid SemVer numeric identifiers (no leading zeroes), so longer = larger.
        if (a.len != b.len) return std.math.order(a.len, b.len);
        return std.mem.order(u8, a, b);
    }
    // SemVer 2.0 §11.4.3: numeric identifiers always have lower precedence than non-numeric.
    if (a_num and !b_num) return .lt;
    if (!a_num and b_num) return .gt;
    return std.mem.order(u8, a, b);
}

pub const Version = struct {
    major: u64,
    minor: u64,
    patch: u64,
    prerelease: []const u8 = "",
    build: []const u8 = "",

    pub fn hasPrerelease(self: Version) bool {
        return self.prerelease.len > 0;
    }

    /// Parses a full SemVer 2.0 version (`major.minor.patch[-prerelease][+build]`),
    /// allowing an optional single leading `v` or `V`.
    pub fn parse(raw: []const u8) SemverError!Version {
        if (raw.len == 0) return SemverError.InvalidVersion;
        var s = raw;
        if (s[0] == 'v' or s[0] == 'V') {
            s = s[1..];
        }
        if (s.len == 0) return SemverError.InvalidVersion;

        var build_str: []const u8 = "";
        if (std.mem.indexOfScalar(u8, s, '+')) |plus| {
            build_str = s[plus + 1 ..];
            if (!isValidBuild(build_str)) return SemverError.InvalidVersion;
            s = s[0..plus];
        }

        var pre_str: []const u8 = "";
        if (std.mem.indexOfScalar(u8, s, '-')) |dash| {
            pre_str = s[dash + 1 ..];
            if (!isValidPrerelease(pre_str)) return SemverError.InvalidVersion;
            s = s[0..dash];
        }

        var it = std.mem.splitScalar(u8, s, '.');
        const maj_s = it.next() orelse return SemverError.InvalidVersion;
        const min_s = it.next() orelse return SemverError.InvalidVersion;
        const pat_s = it.next() orelse return SemverError.InvalidVersion;
        if (it.next() != null) return SemverError.InvalidVersion;

        const maj = parseUintNoLeadingZero(maj_s) orelse return SemverError.InvalidVersion;
        const min = parseUintNoLeadingZero(min_s) orelse return SemverError.InvalidVersion;
        const pat = parseUintNoLeadingZero(pat_s) orelse return SemverError.InvalidVersion;

        return .{
            .major = maj,
            .minor = min,
            .patch = pat,
            .prerelease = pre_str,
            .build = build_str,
        };
    }

    /// SemVer 2.0 §11 precedence comparison (build metadata is ignored).
    pub fn order(a: Version, b: Version) std.math.Order {
        const maj_ord = std.math.order(a.major, b.major);
        if (maj_ord != .eq) return maj_ord;
        const min_ord = std.math.order(a.minor, b.minor);
        if (min_ord != .eq) return min_ord;
        const pat_ord = std.math.order(a.patch, b.patch);
        if (pat_ord != .eq) return pat_ord;

        const a_pre = a.prerelease.len > 0;
        const b_pre = b.prerelease.len > 0;
        if (!a_pre and !b_pre) return .eq;
        if (a_pre and !b_pre) return .lt;
        if (!a_pre and b_pre) return .gt;

        var ait = std.mem.splitScalar(u8, a.prerelease, '.');
        var bit = std.mem.splitScalar(u8, b.prerelease, '.');
        while (true) {
            const ao = ait.next();
            const bo = bit.next();
            if (ao == null and bo == null) return .eq;
            if (ao == null) return .lt;
            if (bo == null) return .gt;
            const c = comparePrereleaseIdent(ao.?, bo.?);
            if (c != .eq) return c;
        }
    }

    pub fn eql(a: Version, b: Version) bool {
        return order(a, b) == .eq;
    }

    pub fn lt(a: Version, b: Version) bool {
        return order(a, b) == .lt;
    }

    pub fn lte(a: Version, b: Version) bool {
        const o = order(a, b);
        return o == .lt or o == .eq;
    }

    pub fn gt(a: Version, b: Version) bool {
        return order(a, b) == .gt;
    }

    pub fn gte(a: Version, b: Version) bool {
        const o = order(a, b);
        return o == .gt or o == .eq;
    }

    /// Formats canonical `major.minor.patch[-prerelease][+build]`.
    pub fn formatAlloc(self: Version, allocator: Allocator) Allocator.Error![]u8 {
        if (self.prerelease.len > 0 and self.build.len > 0) {
            return std.fmt.allocPrint(allocator, "{d}.{d}.{d}-{s}+{s}", .{
                self.major, self.minor, self.patch, self.prerelease, self.build,
            });
        }
        if (self.prerelease.len > 0) {
            return std.fmt.allocPrint(allocator, "{d}.{d}.{d}-{s}", .{
                self.major, self.minor, self.patch, self.prerelease,
            });
        }
        if (self.build.len > 0) {
            return std.fmt.allocPrint(allocator, "{d}.{d}.{d}+{s}", .{
                self.major, self.minor, self.patch, self.build,
            });
        }
        return std.fmt.allocPrint(allocator, "{d}.{d}.{d}", .{
            self.major, self.minor, self.patch,
        });
    }
};

// ── npm-style Version Ranges ─────────────────────────────────────────────────

pub const CompOp = enum {
    eq,
    lt,
    lte,
    gt,
    gte,
};

pub const Comparator = struct {
    op: CompOp,
    version: Version,
    /// True only when this comparator was authored with an explicit prerelease tag,
    /// enabling npm's prerelease matching rule on `(version.major, version.minor, version.patch)`.
    has_user_prerelease: bool = false,

    pub fn matches(self: Comparator, v: Version) bool {
        const ord = Version.order(v, self.version);
        return switch (self.op) {
            .eq => ord == .eq,
            .lt => ord == .lt,
            .lte => ord == .lt or ord == .eq,
            .gt => ord == .gt,
            .gte => ord == .gt or ord == .eq,
        };
    }
};

pub const ComparatorSet = struct {
    comps: std.ArrayListUnmanaged(Comparator) = .empty,

    pub fn deinit(self: *ComparatorSet, allocator: Allocator) void {
        self.comps.deinit(allocator);
    }

    pub fn matches(self: *const ComparatorSet, v: Version) bool {
        for (self.comps.items) |c| {
            if (!c.matches(v)) return false;
        }
        if (v.hasPrerelease()) {
            // npm prerelease rule: a prerelease version matches a comparator set ONLY if
            // at least one comparator in that same set specifies a prerelease on the same
            // `[major, minor, patch]` tuple.
            var allowed = false;
            for (self.comps.items) |c| {
                if (c.has_user_prerelease and
                    c.version.major == v.major and
                    c.version.minor == v.minor and
                    c.version.patch == v.patch)
                {
                    allowed = true;
                    break;
                }
            }
            if (!allowed) return false;
        }
        return true;
    }
};

const PartialVersion = struct {
    major: ?u64 = null,
    minor: ?u64 = null,
    patch: ?u64 = null,
    prerelease: []const u8 = "",
    build: []const u8 = "",
};

fn isWildcardSegment(s: []const u8) bool {
    return std.mem.eql(u8, s, "*") or std.mem.eql(u8, s, "x") or std.mem.eql(u8, s, "X");
}

fn parsePartial(raw: []const u8) SemverError!PartialVersion {
    if (raw.len == 0) return SemverError.InvalidRange;
    var s = raw;
    if (s[0] == 'v' or s[0] == 'V') {
        s = s[1..];
    }
    if (s.len == 0) return SemverError.InvalidRange;

    var build_str: []const u8 = "";
    if (std.mem.indexOfScalar(u8, s, '+')) |plus| {
        build_str = s[plus + 1 ..];
        if (!isValidBuild(build_str)) return SemverError.InvalidRange;
        s = s[0..plus];
    }

    var pre_str: []const u8 = "";
    if (std.mem.indexOfScalar(u8, s, '-')) |dash| {
        pre_str = s[dash + 1 ..];
        if (!isValidPrerelease(pre_str)) return SemverError.InvalidRange;
        s = s[0..dash];
    }

    var parts: [3][]const u8 = undefined;
    var count: usize = 0;
    var it = std.mem.splitScalar(u8, s, '.');
    while (it.next()) |seg| {
        if (count >= 3) return SemverError.InvalidRange;
        if (seg.len == 0) return SemverError.InvalidRange;
        parts[count] = seg;
        count += 1;
    }
    if (count == 0) return SemverError.InvalidRange;

    var pv: PartialVersion = .{
        .prerelease = pre_str,
        .build = build_str,
    };

    if (isWildcardSegment(parts[0])) {
        pv.major = null;
    } else {
        pv.major = parseUintNoLeadingZero(parts[0]) orelse return SemverError.InvalidRange;
    }

    if (count >= 2) {
        if (isWildcardSegment(parts[1])) {
            pv.minor = null;
        } else {
            if (pv.major == null) return SemverError.InvalidRange;
            pv.minor = parseUintNoLeadingZero(parts[1]) orelse return SemverError.InvalidRange;
        }
    }

    if (count == 3) {
        if (isWildcardSegment(parts[2])) {
            pv.patch = null;
        } else {
            if (pv.minor == null) return SemverError.InvalidRange;
            pv.patch = parseUintNoLeadingZero(parts[2]) orelse return SemverError.InvalidRange;
        }
    }

    if ((pre_str.len > 0 or build_str.len > 0) and (pv.major == null or pv.minor == null or pv.patch == null)) {
        return SemverError.InvalidRange;
    }
    return pv;
}

fn checkedInc(x: u64) SemverError!u64 {
    return std.math.add(u64, x, 1) catch SemverError.InvalidRange;
}

fn upperExclusive(major: u64, minor: u64, patch: u64) Comparator {
    return .{
        .op = .lt,
        .version = .{ .major = major, .minor = minor, .patch = patch, .prerelease = "0" },
        .has_user_prerelease = false,
    };
}

fn appendCaret(a: Allocator, set: *ComparatorSet, pv: PartialVersion) SemverError!void {
    const maj = pv.major orelse {
        try set.comps.append(a, .{ .op = .gte, .version = .{ .major = 0, .minor = 0, .patch = 0 } });
        return;
    };
    const min = pv.minor orelse {
        try set.comps.append(a, .{ .op = .gte, .version = .{ .major = maj, .minor = 0, .patch = 0 } });
        try set.comps.append(a, upperExclusive(try checkedInc(maj), 0, 0));
        return;
    };
    const pat = pv.patch orelse {
        try set.comps.append(a, .{ .op = .gte, .version = .{ .major = maj, .minor = min, .patch = 0 } });
        if (maj > 0) {
            try set.comps.append(a, upperExclusive(try checkedInc(maj), 0, 0));
        } else {
            try set.comps.append(a, upperExclusive(0, try checkedInc(min), 0));
        }
        return;
    };

    try set.comps.append(a, .{
        .op = .gte,
        .version = .{
            .major = maj,
            .minor = min,
            .patch = pat,
            .prerelease = pv.prerelease,
            .build = pv.build,
        },
        .has_user_prerelease = pv.prerelease.len > 0,
    });
    if (maj > 0) {
        try set.comps.append(a, upperExclusive(try checkedInc(maj), 0, 0));
    } else if (min > 0) {
        try set.comps.append(a, upperExclusive(0, try checkedInc(min), 0));
    } else {
        try set.comps.append(a, upperExclusive(0, 0, try checkedInc(pat)));
    }
}

fn appendTilde(a: Allocator, set: *ComparatorSet, pv: PartialVersion) SemverError!void {
    const maj = pv.major orelse {
        try set.comps.append(a, .{ .op = .gte, .version = .{ .major = 0, .minor = 0, .patch = 0 } });
        return;
    };
    const min = pv.minor orelse {
        try set.comps.append(a, .{ .op = .gte, .version = .{ .major = maj, .minor = 0, .patch = 0 } });
        try set.comps.append(a, upperExclusive(try checkedInc(maj), 0, 0));
        return;
    };
    const pat = pv.patch orelse {
        try set.comps.append(a, .{ .op = .gte, .version = .{ .major = maj, .minor = min, .patch = 0 } });
        try set.comps.append(a, upperExclusive(maj, try checkedInc(min), 0));
        return;
    };

    try set.comps.append(a, .{
        .op = .gte,
        .version = .{
            .major = maj,
            .minor = min,
            .patch = pat,
            .prerelease = pv.prerelease,
            .build = pv.build,
        },
        .has_user_prerelease = pv.prerelease.len > 0,
    });
    try set.comps.append(a, upperExclusive(maj, try checkedInc(min), 0));
}

fn appendExactOrX(a: Allocator, set: *ComparatorSet, pv: PartialVersion) SemverError!void {
    const maj = pv.major orelse {
        try set.comps.append(a, .{ .op = .gte, .version = .{ .major = 0, .minor = 0, .patch = 0 } });
        return;
    };
    const min = pv.minor orelse {
        try set.comps.append(a, .{ .op = .gte, .version = .{ .major = maj, .minor = 0, .patch = 0 } });
        try set.comps.append(a, upperExclusive(try checkedInc(maj), 0, 0));
        return;
    };
    const pat = pv.patch orelse {
        try set.comps.append(a, .{ .op = .gte, .version = .{ .major = maj, .minor = min, .patch = 0 } });
        try set.comps.append(a, upperExclusive(maj, try checkedInc(min), 0));
        return;
    };

    try set.comps.append(a, .{
        .op = .eq,
        .version = .{
            .major = maj,
            .minor = min,
            .patch = pat,
            .prerelease = pv.prerelease,
            .build = pv.build,
        },
        .has_user_prerelease = pv.prerelease.len > 0,
    });
}

fn appendCompareOp(a: Allocator, set: *ComparatorSet, op: CompOp, pv: PartialVersion) SemverError!void {
    switch (op) {
        .eq => try appendExactOrX(a, set, pv),
        .gte => {
            const maj = pv.major orelse 0;
            const min = pv.minor orelse 0;
            const pat = pv.patch orelse 0;
            try set.comps.append(a, .{
                .op = .gte,
                .version = .{
                    .major = maj,
                    .minor = min,
                    .patch = pat,
                    .prerelease = pv.prerelease,
                    .build = pv.build,
                },
                .has_user_prerelease = pv.prerelease.len > 0,
            });
        },
        .gt => {
            const maj = pv.major orelse {
                try set.comps.append(a, upperExclusive(0, 0, 0));
                return;
            };
            const min = pv.minor orelse {
                try set.comps.append(a, .{ .op = .gte, .version = .{ .major = try checkedInc(maj), .minor = 0, .patch = 0 } });
                return;
            };
            const pat = pv.patch orelse {
                try set.comps.append(a, .{ .op = .gte, .version = .{ .major = maj, .minor = try checkedInc(min), .patch = 0 } });
                return;
            };
            try set.comps.append(a, .{
                .op = .gt,
                .version = .{
                    .major = maj,
                    .minor = min,
                    .patch = pat,
                    .prerelease = pv.prerelease,
                    .build = pv.build,
                },
                .has_user_prerelease = pv.prerelease.len > 0,
            });
        },
        .lte => {
            const maj = pv.major orelse {
                try set.comps.append(a, .{ .op = .gte, .version = .{ .major = 0, .minor = 0, .patch = 0 } });
                return;
            };
            const min = pv.minor orelse {
                try set.comps.append(a, upperExclusive(try checkedInc(maj), 0, 0));
                return;
            };
            const pat = pv.patch orelse {
                try set.comps.append(a, upperExclusive(maj, try checkedInc(min), 0));
                return;
            };
            try set.comps.append(a, .{
                .op = .lte,
                .version = .{
                    .major = maj,
                    .minor = min,
                    .patch = pat,
                    .prerelease = pv.prerelease,
                    .build = pv.build,
                },
                .has_user_prerelease = pv.prerelease.len > 0,
            });
        },
        .lt => {
            const maj = pv.major orelse {
                try set.comps.append(a, upperExclusive(0, 0, 0));
                return;
            };
            const min = pv.minor orelse {
                try set.comps.append(a, upperExclusive(maj, 0, 0));
                return;
            };
            const pat = pv.patch orelse {
                try set.comps.append(a, upperExclusive(maj, min, 0));
                return;
            };
            try set.comps.append(a, .{
                .op = .lt,
                .version = .{
                    .major = maj,
                    .minor = min,
                    .patch = pat,
                    .prerelease = pv.prerelease,
                    .build = pv.build,
                },
                .has_user_prerelease = pv.prerelease.len > 0,
            });
        },
    }
}

fn appendHyphenRange(a: Allocator, set: *ComparatorSet, lo: PartialVersion, hi: PartialVersion) SemverError!void {
    try appendCompareOp(a, set, .gte, lo);
    try appendCompareOp(a, set, .lte, hi);
}

const PrefixKind = enum { none, caret, tilde, eq, gt, gte, lt, lte };

fn splitOpPrefix(tok: []const u8) struct { kind: PrefixKind, rest: []const u8 } {
    if (std.mem.startsWith(u8, tok, ">=")) return .{ .kind = .gte, .rest = tok[2..] };
    if (std.mem.startsWith(u8, tok, "<=")) return .{ .kind = .lte, .rest = tok[2..] };
    if (std.mem.startsWith(u8, tok, "~>")) return .{ .kind = .tilde, .rest = tok[2..] };
    if (std.mem.startsWith(u8, tok, "^")) return .{ .kind = .caret, .rest = tok[1..] };
    if (std.mem.startsWith(u8, tok, "~")) return .{ .kind = .tilde, .rest = tok[1..] };
    if (std.mem.startsWith(u8, tok, ">")) return .{ .kind = .gt, .rest = tok[1..] };
    if (std.mem.startsWith(u8, tok, "<")) return .{ .kind = .lt, .rest = tok[1..] };
    if (std.mem.startsWith(u8, tok, "=")) return .{ .kind = .eq, .rest = tok[1..] };
    return .{ .kind = .none, .rest = tok };
}

fn parseComparatorSet(a: Allocator, branch: []const u8) SemverError!ComparatorSet {
    const trimmed = std.mem.trim(u8, branch, " \t\r\n");
    if (trimmed.len == 0) return SemverError.InvalidRange;

    var tokens: std.ArrayListUnmanaged([]const u8) = .empty;
    defer tokens.deinit(a);

    var it = std.mem.tokenizeAny(u8, trimmed, " \t");
    while (it.next()) |tok| {
        try tokens.append(a, tok);
    }
    if (tokens.items.len == 0) return SemverError.InvalidRange;

    var set: ComparatorSet = .{};
    errdefer set.deinit(a);

    var i: usize = 0;
    while (i < tokens.items.len) {
        const tok = tokens.items[i];
        // Hyphen range: `<partial> - <partial>`
        if (i + 2 < tokens.items.len and std.mem.eql(u8, tokens.items[i + 1], "-")) {
            const lo = try parsePartial(tok);
            const hi = try parsePartial(tokens.items[i + 2]);
            try appendHyphenRange(a, &set, lo, hi);
            i += 3;
            continue;
        }
        if (std.mem.eql(u8, tok, "-")) return SemverError.InvalidRange;

        const split = splitOpPrefix(tok);
        const ver_tok = if (split.rest.len > 0) split.rest else blk: {
            if (split.kind == .none or i + 1 >= tokens.items.len) return SemverError.InvalidRange;
            i += 1;
            break :blk tokens.items[i];
        };

        const pv = try parsePartial(ver_tok);
        switch (split.kind) {
            .none => try appendExactOrX(a, &set, pv),
            .caret => try appendCaret(a, &set, pv),
            .tilde => try appendTilde(a, &set, pv),
            .eq => try appendCompareOp(a, &set, .eq, pv),
            .gt => try appendCompareOp(a, &set, .gt, pv),
            .gte => try appendCompareOp(a, &set, .gte, pv),
            .lt => try appendCompareOp(a, &set, .lt, pv),
            .lte => try appendCompareOp(a, &set, .lte, pv),
        }
        i += 1;
    }

    if (set.comps.items.len == 0) return SemverError.InvalidRange;
    return set;
}

pub const Range = struct {
    /// Owned copy of the source range expression so all `Version.prerelease`/`build` slices stay valid.
    source: []u8,
    sets: std.ArrayListUnmanaged(ComparatorSet) = .empty,

    pub fn parse(allocator: Allocator, expr: []const u8) SemverError!Range {
        const src_dup = try allocator.dupe(u8, expr);
        var range: Range = .{ .source = src_dup };
        errdefer range.deinit(allocator);

        var pos: usize = 0;
        while (true) {
            const next_or = std.mem.indexOfPos(u8, range.source, pos, "||");
            const branch = if (next_or) |idx| range.source[pos..idx] else range.source[pos..];
            var set = try parseComparatorSet(allocator, branch);
            errdefer set.deinit(allocator);
            try range.sets.append(allocator, set);
            if (next_or) |idx| {
                pos = idx + 2;
            } else {
                break;
            }
        }
        return range;
    }

    pub fn deinit(self: *Range, allocator: Allocator) void {
        for (self.sets.items) |*s| s.deinit(allocator);
        self.sets.deinit(allocator);
        allocator.free(self.source);
    }

    pub fn matches(self: *const Range, v: Version) bool {
        for (self.sets.items) |*s| {
            if (s.matches(v)) return true;
        }
        return false;
    }
};

/// One-shot convenience check: does `version_str` satisfy npm SemVer `range_expr`?
pub fn satisfies(allocator: Allocator, version_str: []const u8, range_expr: []const u8) SemverError!bool {
    const v = try Version.parse(version_str);
    var r = try Range.parse(allocator, range_expr);
    defer r.deinit(allocator);
    return r.matches(v);
}

/// Returns true when a shorthand `@<ref>` token should be interpreted as an npm SemVer version/range
/// rather than a literal git branch, tag, or commit SHA.
///
/// Specifically:
/// - Range expressions containing operators/wildcards (`^`, `~`, `>`, `<`, `=`, `*`, `x`, `X`, `||`, ` - `)
///   that parse as a valid `Range` -> `true`
/// - Exact 3-part SemVer without leading `v` (e.g. `1.2.3`, `0.2.0-rc.1`) -> `true`
/// - Literal refs like `main`, `feat/foo`, `d9fe6de`, `1234567`, `v1.0`, `v0.1.0` -> `false`
pub fn isShorthandVersionRange(allocator: Allocator, ref_str: []const u8) bool {
    const trimmed = std.mem.trim(u8, ref_str, " \t");
    if (trimmed.len == 0) return false;

    const has_range_syntax =
        std.mem.indexOfAny(u8, trimmed, "^~><=*") != null or
        std.mem.indexOf(u8, trimmed, "||") != null or
        std.mem.indexOf(u8, trimmed, " - ") != null or
        std.mem.indexOf(u8, trimmed, ".x") != null or
        std.mem.indexOf(u8, trimmed, ".X") != null or
        std.mem.eql(u8, trimmed, "x") or
        std.mem.eql(u8, trimmed, "X");

    if (has_range_syntax) {
        var r = Range.parse(allocator, trimmed) catch return false;
        r.deinit(allocator);
        return true;
    }

    // Exact 3-part SemVer without leading `v`/`V` (e.g. `1.2.3`, `0.2.0-rc.1`) -> SemVer version.
    // Literal tags like `v1.0` or `v0.1.0` and all-digit commit SHAs like `1234567` stay as git refs.
    if (trimmed[0] == 'v' or trimmed[0] == 'V') return false;
    _ = Version.parse(trimmed) catch return false;
    return true;
}

pub const ShorthandRefKind = enum {
    version_range,
    literal_ref,
};

/// Classifies a shorthand `@<ref>` token as either an npm SemVer version/range or a literal git ref.
/// Rejects malformed explicit range expressions (e.g. `^bad`, `>=nope`, `1.0.0 || `) with `error.InvalidRange`.
pub fn classifyShorthandRef(allocator: Allocator, ref_str: []const u8) SemverError!ShorthandRefKind {
    const trimmed = std.mem.trim(u8, ref_str, " \t");
    if (trimmed.len == 0) return SemverError.InvalidRange;

    const explicit_range_op =
        trimmed[0] == '^' or trimmed[0] == '~' or trimmed[0] == '>' or
        trimmed[0] == '<' or trimmed[0] == '=' or trimmed[0] == '*' or
        std.mem.indexOf(u8, trimmed, "||") != null or
        std.mem.indexOf(u8, trimmed, " - ") != null;

    if (explicit_range_op) {
        var r = try Range.parse(allocator, trimmed);
        r.deinit(allocator);
        return .version_range;
    }

    if (isShorthandVersionRange(allocator, trimmed)) {
        return .version_range;
    }
    return .literal_ref;
}

// ── Git / Monorepo Tag Matching & Deterministic Resolution ───────────────────

pub const ParsedTag = struct {
    version: Version,
    scoped: bool,
};

/// Parses a git tag name into a SemVer `Version`, supporting:
/// - Root tags: `v1.2.3`, `1.2.3`
/// - Monorepo package-scoped tags (matching any prefix in `scope_names`):
///   `<pkg>@1.2.3`, `<pkg>@v1.2.3`, `<pkg>-v1.2.3`, `<pkg>-1.2.3`, `<pkg>/v1.2.3`, `<pkg>/1.2.3`
pub fn parseTagVersion(tag: []const u8, scope_names: []const []const u8) ?ParsedTag {
    for (scope_names) |scope| {
        if (scope.len == 0) continue;
        if (tag.len > scope.len + 1 and std.mem.startsWith(u8, tag, scope)) {
            const sep = tag[scope.len];
            if (sep == '@' or sep == '-' or sep == '/') {
                const ver_part = tag[scope.len + 1 ..];
                if (Version.parse(ver_part)) |v| {
                    return .{ .version = v, .scoped = true };
                } else |_| {}
            }
        }
    }
    if (Version.parse(tag)) |v| {
        return .{ .version = v, .scoped = false };
    } else |_| {}
    return null;
}

pub const TagMatch = struct {
    tag: []u8,
    version: []u8,
    commit_sha: []u8,

    pub fn deinit(self: *TagMatch, allocator: Allocator) void {
        allocator.free(self.tag);
        allocator.free(self.version);
        allocator.free(self.commit_sha);
    }
};

/// Parses `git ls-remote --tags` stdout, resolves annotated peeled refs (`^{}`),
/// filters tags matching `range_expr` (supporting root tags and monorepo `scope_names`-prefixed tags),
/// and deterministically returns the highest satisfying SemVer tag.
pub fn selectBestTagFromLsRemote(
    allocator: Allocator,
    ls_remote_stdout: []const u8,
    range_expr: []const u8,
    scope_names: []const []const u8,
) SemverError!?TagMatch {
    return selectBestTagSatisfyingAll(allocator, ls_remote_stdout, &.{range_expr}, scope_names);
}

/// Parses `git ls-remote --tags` stdout and deterministically returns the highest SemVer tag
/// satisfying EVERY range in `range_exprs` (used for diamond dependency range intersection).
pub fn selectBestTagSatisfyingAll(
    allocator: Allocator,
    ls_remote_stdout: []const u8,
    range_exprs: []const []const u8,
    scope_names: []const []const u8,
) SemverError!?TagMatch {
    return selectSharedTag(allocator, ls_remote_stdout, range_exprs, scope_names, &.{});
}

/// Enforce all required ranges. Prefer releases that can satisfy more
/// pending requesters, breaking ties by the usual SemVer and scope rules.
pub fn selectSharedTag(
    allocator: Allocator,
    ls_remote_stdout: []const u8,
    range_exprs: []const []const u8,
    scope_names: []const []const u8,
    peers: []const Range,
) SemverError!?TagMatch {
    if (range_exprs.len == 0) return SemverError.InvalidRange;
    var ranges: std.ArrayListUnmanaged(Range) = .empty;
    defer {
        for (ranges.items) |*r| r.deinit(allocator);
        ranges.deinit(allocator);
    }
    for (range_exprs) |expr| {
        var r = try Range.parse(allocator, expr);
        errdefer r.deinit(allocator);
        try ranges.append(allocator, r);
    }

    // Map `tag_name -> commit_sha` (peeled `^{}` entries overwrite unpeeled tag-object SHAs).
    var tag_shas: std.StringArrayHashMapUnmanaged([]const u8) = .empty;
    defer tag_shas.deinit(allocator);

    var line_it = std.mem.splitScalar(u8, ls_remote_stdout, '\n');
    while (line_it.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) continue;
        const tab = std.mem.indexOfAny(u8, line, "\t ") orelse continue;
        const sha = std.mem.trim(u8, line[0..tab], " \t");
        const ref = std.mem.trim(u8, line[tab + 1 ..], " \t");
        if (sha.len < 7) continue;
        if (!std.mem.startsWith(u8, ref, "refs/tags/")) continue;

        const tag_raw = ref["refs/tags/".len..];
        if (std.mem.endsWith(u8, tag_raw, "^{}")) {
            const clean_tag = tag_raw[0 .. tag_raw.len - 3];
            if (clean_tag.len == 0) continue;
            try tag_shas.put(allocator, clean_tag, sha);
        } else {
            if (tag_raw.len == 0) continue;
            // Only insert unpeeled SHA if peeled `^{}` wasn't already recorded.
            const gop = try tag_shas.getOrPut(allocator, tag_raw);
            if (!gop.found_existing) {
                gop.value_ptr.* = sha;
            }
        }
    }

    var best_tag: ?[]const u8 = null;
    var best_sha: []const u8 = "";
    var best_ver: Version = .{ .major = 0, .minor = 0, .patch = 0 };
    var best_scoped = false;
    var best_count: usize = 0;

    var it = tag_shas.iterator();
    while (it.next()) |kv| {
        const tag = kv.key_ptr.*;
        const sha = kv.value_ptr.*;
        const parsed = parseTagVersion(tag, scope_names) orelse continue;

        var satisfies_all = true;
        for (ranges.items) |*r| {
            if (!r.matches(parsed.version)) {
                satisfies_all = false;
                break;
            }
        }
        if (!satisfies_all) continue;

        var count: usize = 0;
        for (peers) |*peer| {
            if (peer.matches(parsed.version)) count += 1;
        }
        const better = if (best_tag == null) true else blk: {
            if (count != best_count) break :blk count > best_count;
            const ord = Version.order(parsed.version, best_ver);
            if (ord == .gt) break :blk true;
            if (ord == .lt) break :blk false;
            // Same SemVer precedence: prefer package-scoped tag over root tag, then deterministic lex order.
            if (parsed.scoped != best_scoped) break :blk parsed.scoped;
            break :blk std.mem.lessThan(u8, tag, best_tag.?);
        };
        if (better) {
            best_count = count;
            best_tag = tag;
            best_sha = sha;
            best_ver = parsed.version;
            best_scoped = parsed.scoped;
        }
    }

    const chosen_tag = best_tag orelse return null;
    const tag_dup = try allocator.dupe(u8, chosen_tag);
    errdefer allocator.free(tag_dup);
    const ver_dup = try best_ver.formatAlloc(allocator);
    errdefer allocator.free(ver_dup);
    const sha_dup = try allocator.dupe(u8, best_sha);
    return .{
        .tag = tag_dup,
        .version = ver_dup,
        .commit_sha = sha_dup,
    };
}

pub const BumpKind = enum {
    patch,
    minor,
    major,

    pub fn fromString(s: []const u8) ?BumpKind {
        if (std.mem.eql(u8, s, "patch")) return .patch;
        if (std.mem.eql(u8, s, "minor")) return .minor;
        if (std.mem.eql(u8, s, "major")) return .major;
        return null;
    }
};

/// Bumps a SemVer 2.0 version (`patch`, `minor`, or `major`) cleanly.
pub fn bumpVersionAlloc(allocator: Allocator, current_ver: []const u8, bump: BumpKind) SemverError![]u8 {
    const v = try Version.parse(current_ver);
    const next: Version = switch (bump) {
        .patch => .{ .major = v.major, .minor = v.minor, .patch = try checkedInc(v.patch) },
        .minor => .{ .major = v.major, .minor = try checkedInc(v.minor), .patch = 0 },
        .major => .{ .major = try checkedInc(v.major), .minor = 0, .patch = 0 },
    };
    return next.formatAlloc(allocator);
}

/// Computes the canonical `qpk publish` git tag:
/// - `<pkg_name>@<version>` when publishing a monorepo subdirectory package
/// - `v<version>` when publishing a repository-root package
pub fn formatPublishTagAlloc(
    allocator: Allocator,
    pkg_name: []const u8,
    version_raw: []const u8,
    is_monorepo_subdir: bool,
) SemverError![]u8 {
    const parsed = try Version.parse(version_raw);
    const canonical = try parsed.formatAlloc(allocator);
    defer allocator.free(canonical);
    if (is_monorepo_subdir) {
        return std.fmt.allocPrint(allocator, "{s}@{s}", .{ pkg_name, canonical });
    }
    return std.fmt.allocPrint(allocator, "v{s}", .{canonical});
}
