//! Pure-Zig YAML 1.2 subset parser & deterministic serializer for `quickpack.yaml` and `quickpack.lock`.
//!
//! Supports the clean indentation-based YAML 1.2 / JSON-superset subset:
//! - Indentation-based nested mappings (`key: value`, `key:` followed by indented map or sequence)
//! - Block sequences (`- item`, `- key: val`, nested sequences, same-indent sequences under keys)
//! - Flow mappings (`{ a: 1, b: "two" }` / JSON objects) and flow sequences (`[a, b]`), single or multi-line
//! - Double-quoted strings (JSON escapes `\n`, `\r`, `\t`, `\"`, `\\`, `\/`, `\b`, `\f`, `\uXXXX` + surrogates)
//! - Single-quoted strings (`''` literal escape) and unquoted scalars (`true`/`false`, integers, `null`/`~`, strings)
//! - Full-line and trailing `#` comments (outside quotes, YAML 1.2 whitespace rule so `#sha256=` in URLs is preserved)
//!
//! Strict safety invariants:
//! - Rejects tabs in leading indentation (`error.TabInIndentation`)
//! - Rejects duplicate keys in the same mapping (`error.DuplicateKey`)
//! - Bounds nesting depth to `MAX_DEPTH = 32` (`error.MaxDepthExceeded`)
//! - OOM-safe `errdefer` cleanup on every allocation path
//! - Deterministic sorted-key YAML emission with safe scalar quoting (`writeYamlString`)

const std = @import("std");

const Allocator = std.mem.Allocator;

pub const MAX_DEPTH: usize = 32;

pub const ParseError = error{
    InvalidYaml,
    InvalidIndentation,
    TabInIndentation,
    DuplicateKey,
    MaxDepthExceeded,
    UnterminatedString,
    InvalidEscape,
    OutOfMemory,
};

pub const Map = struct {
    entries: std.StringArrayHashMapUnmanaged(Value) = .empty,

    pub fn deinit(self: *Map, a: Allocator) void {
        var it = self.entries.iterator();
        while (it.next()) |kv| {
            a.free(kv.key_ptr.*);
            kv.value_ptr.deinit(a);
        }
        self.entries.deinit(a);
    }

    pub fn count(self: *const Map) usize {
        return self.entries.count();
    }

    pub fn get(self: *const Map, key: []const u8) ?*const Value {
        return self.entries.getPtr(key);
    }

    pub fn getMap(self: *const Map, key: []const u8) ?*const Map {
        const v = self.entries.getPtr(key) orelse return null;
        return v.asMap();
    }

    pub fn getString(self: *const Map, key: []const u8) ?[]const u8 {
        const v = self.entries.getPtr(key) orelse return null;
        return v.asString();
    }

    pub fn getInt(self: *const Map, key: []const u8) ?i64 {
        const v = self.entries.getPtr(key) orelse return null;
        return v.asInt();
    }

    pub fn getBool(self: *const Map, key: []const u8) ?bool {
        const v = self.entries.getPtr(key) orelse return null;
        return v.asBool();
    }

    pub fn getList(self: *const Map, key: []const u8) ?[]const Value {
        const v = self.entries.getPtr(key) orelse return null;
        return v.asList();
    }

    pub fn putUnique(self: *Map, a: Allocator, key: []const u8, val: Value) ParseError!void {
        if (self.entries.contains(key)) return ParseError.DuplicateKey;
        const k_dup = try a.dupe(u8, key);
        errdefer a.free(k_dup);
        try self.entries.put(a, k_dup, val);
    }
};

pub const Value = union(enum) {
    null_,
    bool_: bool,
    int: i64,
    string: []u8,
    list: std.ArrayListUnmanaged(Value),
    map: Map,

    pub fn deinit(self: *Value, a: Allocator) void {
        switch (self.*) {
            .null_, .bool_, .int => {},
            .string => |s| a.free(s),
            .list => |*arr| {
                for (arr.items) |*item| item.deinit(a);
                arr.deinit(a);
            },
            .map => |*m| m.deinit(a),
        }
    }

    pub fn isNull(self: Value) bool {
        return self == .null_;
    }

    pub fn asString(self: *const Value) ?[]const u8 {
        return switch (self.*) {
            .string => |s| s,
            else => null,
        };
    }

    pub fn asInt(self: *const Value) ?i64 {
        return switch (self.*) {
            .int => |n| n,
            else => null,
        };
    }

    pub fn asBool(self: *const Value) ?bool {
        return switch (self.*) {
            .bool_ => |b| b,
            else => null,
        };
    }

    pub fn asList(self: *const Value) ?[]const Value {
        return switch (self.*) {
            .list => |arr| arr.items,
            else => null,
        };
    }

    pub fn asMap(self: *const Value) ?*const Map {
        return switch (self.*) {
            .map => |*m| m,
            else => null,
        };
    }

    pub fn getMap(self: *const Value, key: []const u8) ?*const Map {
        const m = self.asMap() orelse return null;
        return m.getMap(key);
    }

    pub fn getString(self: *const Value, key: []const u8) ?[]const u8 {
        const m = self.asMap() orelse return null;
        return m.getString(key);
    }

    pub fn getInt(self: *const Value, key: []const u8) ?i64 {
        const m = self.asMap() orelse return null;
        return m.getInt(key);
    }

    pub fn getBool(self: *const Value, key: []const u8) ?bool {
        const m = self.asMap() orelse return null;
        return m.getBool(key);
    }

    pub fn getList(self: *const Value, key: []const u8) ?[]const Value {
        const m = self.asMap() orelse return null;
        return m.getList(key);
    }
};

pub const Document = struct {
    allocator: Allocator,
    root: Value,

    pub fn deinit(self: *Document) void {
        self.root.deinit(self.allocator);
    }

    pub fn asMap(self: *const Document) ?*const Map {
        return self.root.asMap();
    }

    pub fn getMap(self: *const Document, key: []const u8) ?*const Map {
        return self.root.getMap(key);
    }

    pub fn getString(self: *const Document, key: []const u8) ?[]const u8 {
        return self.root.getString(key);
    }

    pub fn getInt(self: *const Document, key: []const u8) ?i64 {
        return self.root.getInt(key);
    }

    pub fn getBool(self: *const Document, key: []const u8) ?bool {
        return self.root.getBool(key);
    }

    pub fn getList(self: *const Document, key: []const u8) ?[]const Value {
        return self.root.getList(key);
    }
};

// ── Lookup helpers (free-function convenience wrappers) ──────────────────────

pub fn getMap(m: *const Map, key: []const u8) ?*const Map {
    return m.getMap(key);
}

pub fn getString(m: *const Map, key: []const u8) ?[]const u8 {
    return m.getString(key);
}

pub fn getInt(m: *const Map, key: []const u8) ?i64 {
    return m.getInt(key);
}

pub fn getBool(m: *const Map, key: []const u8) ?bool {
    return m.getBool(key);
}

pub fn getList(m: *const Map, key: []const u8) ?[]const Value {
    return m.getList(key);
}

// ── UTF-8 & String Decoding Helpers ──────────────────────────────────────────

fn appendUtf8Codepoint(a: Allocator, out: *std.ArrayListUnmanaged(u8), cp: u21) ParseError!void {
    if (cp <= 0x7F) {
        try out.append(a, @intCast(cp));
    } else if (cp <= 0x7FF) {
        try out.append(a, @intCast(0xC0 | (cp >> 6)));
        try out.append(a, @intCast(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        try out.append(a, @intCast(0xE0 | (cp >> 12)));
        try out.append(a, @intCast(0x80 | ((cp >> 6) & 0x3F)));
        try out.append(a, @intCast(0x80 | (cp & 0x3F)));
    } else {
        try out.append(a, @intCast(0xF0 | (cp >> 18)));
        try out.append(a, @intCast(0x80 | ((cp >> 12) & 0x3F)));
        try out.append(a, @intCast(0x80 | ((cp >> 6) & 0x3F)));
        try out.append(a, @intCast(0x80 | (cp & 0x3F)));
    }
}

fn parseHex4(s: []const u8) ?u16 {
    if (s.len < 4) return null;
    var acc: u16 = 0;
    for (s[0..4]) |c| {
        const nibble: u16 = switch (c) {
            '0'...'9' => c - '0',
            'a'...'f' => c - 'a' + 10,
            'A'...'F' => c - 'A' + 10,
            else => return null,
        };
        acc = (acc << 4) | nibble;
    }
    return acc;
}

const DecodedString = struct {
    slice: []u8,
    next_pos: usize,
};

fn decodeDoubleQuotedAt(a: Allocator, src: []const u8, start_pos: usize) ParseError!DecodedString {
    if (start_pos >= src.len or src[start_pos] != '"') return ParseError.InvalidYaml;
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(a);

    var i: usize = start_pos + 1;
    while (i < src.len) {
        const ch = src[i];
        if (ch == '"') {
            const owned = try out.toOwnedSlice(a);
            return .{ .slice = owned, .next_pos = i + 1 };
        }
        if (ch == '\n' or ch == '\r') {
            return ParseError.UnterminatedString;
        }
        if (ch == '\\') {
            i += 1;
            if (i >= src.len) return ParseError.UnterminatedString;
            switch (src[i]) {
                'n' => {
                    try out.append(a, '\n');
                    i += 1;
                },
                'r' => {
                    try out.append(a, '\r');
                    i += 1;
                },
                't' => {
                    try out.append(a, '\t');
                    i += 1;
                },
                'b' => {
                    try out.append(a, 0x08);
                    i += 1;
                },
                'f' => {
                    try out.append(a, 0x0C);
                    i += 1;
                },
                '0' => {
                    try out.append(a, 0);
                    i += 1;
                },
                '"' => {
                    try out.append(a, '"');
                    i += 1;
                },
                '\\' => {
                    try out.append(a, '\\');
                    i += 1;
                },
                '/' => {
                    try out.append(a, '/');
                    i += 1;
                },
                'u' => {
                    if (i + 5 > src.len) return ParseError.InvalidEscape;
                    const unit = parseHex4(src[i + 1 .. i + 5]) orelse return ParseError.InvalidEscape;
                    i += 5;
                    if (unit >= 0xD800 and unit <= 0xDBFF) {
                        // UTF-16 high surrogate: must be followed by `\uXXXX` low surrogate.
                        if (i + 6 > src.len or src[i] != '\\' or src[i + 1] != 'u') return ParseError.InvalidEscape;
                        const low = parseHex4(src[i + 2 .. i + 6]) orelse return ParseError.InvalidEscape;
                        if (low < 0xDC00 or low > 0xDFFF) return ParseError.InvalidEscape;
                        i += 6;
                        const cp: u21 = 0x10000 + ((@as(u21, unit - 0xD800) << 10) | @as(u21, low - 0xDC00));
                        try appendUtf8Codepoint(a, &out, cp);
                    } else if (unit >= 0xDC00 and unit <= 0xDFFF) {
                        return ParseError.InvalidEscape;
                    } else {
                        try appendUtf8Codepoint(a, &out, @as(u21, unit));
                    }
                },
                else => return ParseError.InvalidEscape,
            }
        } else {
            try out.append(a, ch);
            i += 1;
        }
    }
    return ParseError.UnterminatedString;
}

fn decodeSingleQuotedAt(a: Allocator, src: []const u8, start_pos: usize) ParseError!DecodedString {
    if (start_pos >= src.len or src[start_pos] != '\'') return ParseError.InvalidYaml;
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(a);

    var i: usize = start_pos + 1;
    while (i < src.len) {
        const ch = src[i];
        if (ch == '\'') {
            if (i + 1 < src.len and src[i + 1] == '\'') {
                try out.append(a, '\'');
                i += 2;
                continue;
            }
            const owned = try out.toOwnedSlice(a);
            return .{ .slice = owned, .next_pos = i + 1 };
        }
        if (ch == '\n' or ch == '\r') {
            return ParseError.UnterminatedString;
        }
        try out.append(a, ch);
        i += 1;
    }
    return ParseError.UnterminatedString;
}

fn isDecimalInt(raw: []const u8) bool {
    if (raw.len == 0) return false;
    var i: usize = 0;
    if (raw[0] == '-' or raw[0] == '+') {
        if (raw.len == 1) return false;
        i = 1;
    }
    while (i < raw.len) : (i += 1) {
        if (raw[i] < '0' or raw[i] > '9') return false;
    }
    return true;
}

fn parsePlainScalar(a: Allocator, raw: []const u8) ParseError!Value {
    const trimmed = std.mem.trim(u8, raw, " \t");
    if (trimmed.len == 0) return .null_;
    if (std.mem.eql(u8, trimmed, "null") or std.mem.eql(u8, trimmed, "~")) return .null_;
    if (std.mem.eql(u8, trimmed, "true")) return .{ .bool_ = true };
    if (std.mem.eql(u8, trimmed, "false")) return .{ .bool_ = false };
    if (isDecimalInt(trimmed)) {
        if (std.fmt.parseInt(i64, trimmed, 10)) |iv| {
            return .{ .int = iv };
        } else |_| {}
    }
    return .{ .string = try a.dupe(u8, trimmed) };
}

fn parseBlockScalar(a: Allocator, raw_in: []const u8) ParseError!Value {
    const raw = std.mem.trim(u8, raw_in, " \t");
    if (raw.len == 0) return .null_;
    if (raw[0] == '"') {
        const dec = try decodeDoubleQuotedAt(a, raw, 0);
        errdefer a.free(dec.slice);
        if (std.mem.trim(u8, raw[dec.next_pos..], " \t").len != 0) return ParseError.InvalidYaml;
        return .{ .string = dec.slice };
    }
    if (raw[0] == '\'') {
        const dec = try decodeSingleQuotedAt(a, raw, 0);
        errdefer a.free(dec.slice);
        if (std.mem.trim(u8, raw[dec.next_pos..], " \t").len != 0) return ParseError.InvalidYaml;
        return .{ .string = dec.slice };
    }
    return parsePlainScalar(a, raw);
}

fn parseKey(a: Allocator, key_raw_in: []const u8) ParseError![]u8 {
    const key_raw = std.mem.trim(u8, key_raw_in, " \t");
    if (key_raw.len == 0) return ParseError.InvalidYaml;
    if (key_raw[0] == '"') {
        const dec = try decodeDoubleQuotedAt(a, key_raw, 0);
        errdefer a.free(dec.slice);
        if (std.mem.trim(u8, key_raw[dec.next_pos..], " \t").len != 0) return ParseError.InvalidYaml;
        return dec.slice;
    }
    if (key_raw[0] == '\'') {
        const dec = try decodeSingleQuotedAt(a, key_raw, 0);
        errdefer a.free(dec.slice);
        if (std.mem.trim(u8, key_raw[dec.next_pos..], " \t").len != 0) return ParseError.InvalidYaml;
        return dec.slice;
    }
    return a.dupe(u8, key_raw);
}

// ── Line & Block Inspection Helpers ──────────────────────────────────────────

const LineInfo = struct {
    start: usize,
    end: usize,
    indent: usize,
    content_start: usize,
    is_blank: bool,
    is_doc_start: bool,
    is_doc_end: bool,
};

fn leadingWs(s: []const u8) usize {
    var i: usize = 0;
    while (i < s.len and (s[i] == ' ' or s[i] == '\t')) : (i += 1) {}
    return i;
}

fn isSeqIndicator(s: []const u8) bool {
    if (s.len == 0 or s[0] != '-') return false;
    return s.len == 1 or s[1] == ' ' or s[1] == '\t';
}

/// Strips a trailing `#` comment outside quotes. Per YAML 1.2, `#` starts a comment
/// only at index 0 or when preceded by space/tab (so `https://x/y#sha256=abc` stays intact).
fn stripBlockComment(raw: []const u8) []const u8 {
    var in_double = false;
    var in_single = false;
    var esc = false;
    var i: usize = 0;
    while (i < raw.len) : (i += 1) {
        const ch = raw[i];
        if (in_double) {
            if (esc) {
                esc = false;
            } else if (ch == '\\') {
                esc = true;
            } else if (ch == '"') {
                in_double = false;
            }
        } else if (in_single) {
            if (ch == '\'') {
                if (i + 1 < raw.len and raw[i + 1] == '\'') {
                    i += 1;
                } else {
                    in_single = false;
                }
            }
        } else {
            if (ch == '"') {
                in_double = true;
            } else if (ch == '\'') {
                in_single = true;
            } else if (ch == '#' and (i == 0 or raw[i - 1] == ' ' or raw[i - 1] == '\t')) {
                return std.mem.trimEnd(u8, raw[0..i], " \t");
            }
        }
    }
    return std.mem.trimEnd(u8, raw, " \t");
}

/// Finds the mapping separator `:` in a block line (respecting quoted keys and URLs like `https://...`).
fn findMappingColon(s: []const u8) ?usize {
    if (s.len == 0) return null;
    if (s[0] == '"') {
        var i: usize = 1;
        var esc = false;
        while (i < s.len) : (i += 1) {
            if (esc) {
                esc = false;
            } else if (s[i] == '\\') {
                esc = true;
            } else if (s[i] == '"') {
                var j = i + 1;
                while (j < s.len and (s[j] == ' ' or s[j] == '\t')) : (j += 1) {}
                if (j < s.len and s[j] == ':') return j;
                return null;
            }
        }
        return null;
    }
    if (s[0] == '\'') {
        var i: usize = 1;
        while (i < s.len) : (i += 1) {
            if (s[i] == '\'') {
                if (i + 1 < s.len and s[i + 1] == '\'') {
                    i += 1;
                    continue;
                }
                var j = i + 1;
                while (j < s.len and (s[j] == ' ' or s[j] == '\t')) : (j += 1) {}
                if (j < s.len and s[j] == ':') return j;
                return null;
            }
        }
        return null;
    }
    for (s, 0..) |ch, idx| {
        if (ch == ':' and idx > 0 and (idx + 1 == s.len or s[idx + 1] == ' ' or s[idx + 1] == '\t')) {
            return idx;
        }
    }
    return null;
}

// ── Flow Parser (`{...}` / `[...]` / JSON superset) ──────────────────────────

const FlowParser = struct {
    allocator: Allocator,
    src: []const u8,
    pos: usize,

    fn skipWsAndComments(self: *FlowParser) void {
        while (self.pos < self.src.len) {
            const ch = self.src[self.pos];
            if (ch == ' ' or ch == '\t' or ch == '\r' or ch == '\n') {
                self.pos += 1;
                continue;
            }
            if (ch == '#') {
                const prev_ok = self.pos == 0 or switch (self.src[self.pos - 1]) {
                    ' ', '\t', '\r', '\n', ',', '[', '{' => true,
                    else => false,
                };
                if (prev_ok) {
                    while (self.pos < self.src.len and self.src[self.pos] != '\n') : (self.pos += 1) {}
                    continue;
                }
            }
            break;
        }
    }

    fn parseValue(self: *FlowParser, depth: usize) ParseError!Value {
        if (depth > MAX_DEPTH) return ParseError.MaxDepthExceeded;
        self.skipWsAndComments();
        if (self.pos >= self.src.len) return ParseError.InvalidYaml;

        const ch = self.src[self.pos];
        if (ch == '{') return self.parseFlowMap(depth);
        if (ch == '[') return self.parseFlowList(depth);
        if (ch == '"') {
            const dec = try decodeDoubleQuotedAt(self.allocator, self.src, self.pos);
            self.pos = dec.next_pos;
            return .{ .string = dec.slice };
        }
        if (ch == '\'') {
            const dec = try decodeSingleQuotedAt(self.allocator, self.src, self.pos);
            self.pos = dec.next_pos;
            return .{ .string = dec.slice };
        }
        const start = self.pos;
        while (self.pos < self.src.len) {
            const cur = self.src[self.pos];
            if (cur == ',' or cur == ']' or cur == '}' or cur == '\n' or cur == '\r') break;
            if (cur == '#' and self.pos > start and (self.src[self.pos - 1] == ' ' or self.src[self.pos - 1] == '\t')) break;
            self.pos += 1;
        }
        const slice = std.mem.trim(u8, self.src[start..self.pos], " \t");
        if (slice.len == 0) return ParseError.InvalidYaml;
        return parsePlainScalar(self.allocator, slice);
    }

    fn parseFlowList(self: *FlowParser, depth: usize) ParseError!Value {
        if (depth > MAX_DEPTH) return ParseError.MaxDepthExceeded;
        self.pos += 1; // skip '['
        var items: std.ArrayListUnmanaged(Value) = .empty;
        errdefer {
            for (items.items) |*it| it.deinit(self.allocator);
            items.deinit(self.allocator);
        }

        self.skipWsAndComments();
        if (self.pos < self.src.len and self.src[self.pos] == ']') {
            self.pos += 1;
            return .{ .list = items };
        }

        while (true) {
            self.skipWsAndComments();
            if (self.pos >= self.src.len) return ParseError.InvalidYaml;
            if (self.src[self.pos] == ']') {
                self.pos += 1;
                break;
            }
            {
                var elem = try self.parseValue(depth + 1);
                errdefer elem.deinit(self.allocator);
                try items.append(self.allocator, elem);
            }

            self.skipWsAndComments();
            if (self.pos >= self.src.len) return ParseError.InvalidYaml;
            if (self.src[self.pos] == ',') {
                self.pos += 1;
                continue;
            }
            if (self.src[self.pos] == ']') {
                self.pos += 1;
                break;
            }
            return ParseError.InvalidYaml;
        }
        return .{ .list = items };
    }

    fn parseFlowMapKey(self: *FlowParser) ParseError![]u8 {
        self.skipWsAndComments();
        if (self.pos >= self.src.len) return ParseError.InvalidYaml;
        const ch = self.src[self.pos];
        if (ch == '"') {
            const dec = try decodeDoubleQuotedAt(self.allocator, self.src, self.pos);
            self.pos = dec.next_pos;
            return dec.slice;
        }
        if (ch == '\'') {
            const dec = try decodeSingleQuotedAt(self.allocator, self.src, self.pos);
            self.pos = dec.next_pos;
            return dec.slice;
        }
        const start = self.pos;
        while (self.pos < self.src.len) {
            const cur = self.src[self.pos];
            if (cur == ':') {
                // Unquoted key ends at `:` when followed by whitespace, flow delimiter, quote, or EOF.
                if (self.pos + 1 >= self.src.len) break;
                const nxt = self.src[self.pos + 1];
                if (nxt == ' ' or nxt == '\t' or nxt == '\r' or nxt == '\n' or
                    nxt == ',' or nxt == '}' or nxt == ']' or nxt == '"' or nxt == '\'' or
                    nxt == '[' or nxt == '{')
                {
                    break;
                }
            }
            if (cur == ',' or cur == '}' or cur == ']' or cur == '\n' or cur == '\r') break;
            self.pos += 1;
        }
        const slice = std.mem.trim(u8, self.src[start..self.pos], " \t");
        if (slice.len == 0) return ParseError.InvalidYaml;
        return self.allocator.dupe(u8, slice);
    }

    fn parseFlowMap(self: *FlowParser, depth: usize) ParseError!Value {
        if (depth > MAX_DEPTH) return ParseError.MaxDepthExceeded;
        self.pos += 1; // skip '{'
        var map: Map = .{};
        errdefer map.deinit(self.allocator);

        self.skipWsAndComments();
        if (self.pos < self.src.len and self.src[self.pos] == '}') {
            self.pos += 1;
            return .{ .map = map };
        }

        while (true) {
            self.skipWsAndComments();
            if (self.pos >= self.src.len) return ParseError.InvalidYaml;
            if (self.src[self.pos] == '}') {
                self.pos += 1;
                break;
            }
            {
                const key = try self.parseFlowMapKey();
                errdefer self.allocator.free(key);

                if (map.entries.contains(key)) return ParseError.DuplicateKey;

                self.skipWsAndComments();
                if (self.pos >= self.src.len or self.src[self.pos] != ':') return ParseError.InvalidYaml;
                self.pos += 1;

                self.skipWsAndComments();
                var val: Value = undefined;
                if (self.pos < self.src.len and (self.src[self.pos] == ',' or self.src[self.pos] == '}')) {
                    val = .null_;
                } else {
                    val = try self.parseValue(depth + 1);
                }
                errdefer val.deinit(self.allocator);

                try map.entries.put(self.allocator, key, val);
            }

            self.skipWsAndComments();
            if (self.pos >= self.src.len) return ParseError.InvalidYaml;
            if (self.src[self.pos] == ',') {
                self.pos += 1;
                continue;
            }
            if (self.src[self.pos] == '}') {
                self.pos += 1;
                break;
            }
            return ParseError.InvalidYaml;
        }
        return .{ .map = map };
    }
};

// ── Block Parser ─────────────────────────────────────────────────────────────

const Parser = struct {
    allocator: Allocator,
    src: []const u8,
    lines: []const LineInfo,
    line_idx: usize = 0,

    fn skipBlanks(self: *Parser) void {
        while (self.line_idx < self.lines.len) {
            const ln = self.lines[self.line_idx];
            if (ln.is_blank or ln.is_doc_start) {
                self.line_idx += 1;
                continue;
            }
            break;
        }
    }

    fn isEof(self: *const Parser) bool {
        if (self.line_idx >= self.lines.len) return true;
        return self.lines[self.line_idx].is_doc_end;
    }

    fn parseFlowAt(self: *Parser, start_offset: usize, depth: usize) ParseError!Value {
        var fp: FlowParser = .{
            .allocator = self.allocator,
            .src = self.src,
            .pos = start_offset,
        };
        var val = try fp.parseValue(depth);
        errdefer val.deinit(self.allocator);

        // Verify only whitespace or comment remains on the closing line.
        var scan = fp.pos;
        while (scan < self.src.len and self.src[scan] != '\n') : (scan += 1) {
            const ch = self.src[scan];
            if (ch == ' ' or ch == '\t' or ch == '\r') continue;
            if (ch == '#') break;
            return ParseError.InvalidYaml;
        }

        // Advance `line_idx` past the closing line of the flow collection.
        while (self.line_idx < self.lines.len and self.lines[self.line_idx].start <= fp.pos) {
            self.line_idx += 1;
        }
        return val;
    }

    fn parseBlock(self: *Parser, min_indent: usize, depth: usize) ParseError!Value {
        if (depth > MAX_DEPTH) return ParseError.MaxDepthExceeded;
        self.skipBlanks();
        if (self.isEof()) return .null_;

        const ln = self.lines[self.line_idx];
        if (ln.indent < min_indent) return .null_;

        const raw = self.src[ln.content_start..ln.end];
        const clean = stripBlockComment(raw);
        if (clean.len == 0) {
            self.line_idx += 1;
            return .null_;
        }

        if (clean[0] == '{' or clean[0] == '[') {
            return self.parseFlowAt(ln.content_start, depth);
        }
        if (isSeqIndicator(clean)) {
            return self.parseBlockSeq(ln.indent, depth);
        }
        if (findMappingColon(clean) != null) {
            return self.parseBlockMap(ln.indent, depth);
        }

        const val = try parseBlockScalar(self.allocator, clean);
        self.line_idx += 1;
        return val;
    }

    fn parseMapEntry(
        self: *Parser,
        map: *Map,
        entry_offset: usize,
        entry_raw: []const u8,
        map_indent: usize,
        depth: usize,
    ) ParseError!void {
        const clean = stripBlockComment(entry_raw);
        const colon_pos = findMappingColon(clean) orelse return ParseError.InvalidYaml;
        const key = try parseKey(self.allocator, clean[0..colon_pos]);
        errdefer self.allocator.free(key);

        if (map.entries.contains(key)) return ParseError.DuplicateKey;

        const after_colon_raw = clean[colon_pos + 1 ..];
        const after_colon = std.mem.trim(u8, after_colon_raw, " \t");

        var val: Value = undefined;
        if (after_colon.len > 0) {
            if (after_colon[0] == '[' or after_colon[0] == '{') {
                const sp = leadingWs(after_colon_raw);
                const val_off = entry_offset + colon_pos + 1 + sp;
                val = try self.parseFlowAt(val_off, depth + 1);
            } else {
                val = try parseBlockScalar(self.allocator, after_colon);
                self.line_idx += 1;
            }
        } else {
            self.line_idx += 1;
            self.skipBlanks();
            if (self.isEof()) {
                val = .null_;
            } else {
                const next_ln = self.lines[self.line_idx];
                const next_clean = stripBlockComment(self.src[next_ln.content_start..next_ln.end]);
                if (next_ln.indent > map_indent) {
                    val = try self.parseBlock(next_ln.indent, depth + 1);
                } else if (next_ln.indent == map_indent and isSeqIndicator(next_clean)) {
                    val = try self.parseBlockSeq(next_ln.indent, depth + 1);
                } else {
                    val = .null_;
                }
            }
        }
        errdefer val.deinit(self.allocator);
        try map.entries.put(self.allocator, key, val);
    }

    fn parseBlockMapTail(self: *Parser, map: *Map, map_indent: usize, depth: usize) ParseError!void {
        while (true) {
            self.skipBlanks();
            if (self.isEof()) break;
            const ln = self.lines[self.line_idx];
            if (ln.indent < map_indent) break;
            if (ln.indent > map_indent) return ParseError.InvalidIndentation;

            const raw = self.src[ln.content_start..ln.end];
            const clean = stripBlockComment(raw);
            if (isSeqIndicator(clean)) break;

            try self.parseMapEntry(map, ln.content_start, raw, map_indent, depth);
        }
    }

    fn parseBlockMap(self: *Parser, map_indent: usize, depth: usize) ParseError!Value {
        if (depth > MAX_DEPTH) return ParseError.MaxDepthExceeded;
        var map: Map = .{};
        errdefer map.deinit(self.allocator);

        try self.parseBlockMapTail(&map, map_indent, depth);
        return .{ .map = map };
    }

    fn parseCompactMapInSeq(
        self: *Parser,
        first_offset: usize,
        first_raw: []const u8,
        item_indent: usize,
        depth: usize,
    ) ParseError!Value {
        if (depth > MAX_DEPTH) return ParseError.MaxDepthExceeded;
        var map: Map = .{};
        errdefer map.deinit(self.allocator);

        try self.parseMapEntry(&map, first_offset, first_raw, item_indent, depth);
        try self.parseBlockMapTail(&map, item_indent, depth);
        return .{ .map = map };
    }

    fn parseSeqItemPayload(
        self: *Parser,
        dash_offset: usize,
        dash_raw: []const u8,
        seq_indent: usize,
        depth: usize,
    ) ParseError!Value {
        const clean = stripBlockComment(dash_raw);
        const rest_raw = clean[1..];
        const sp = leadingWs(rest_raw);
        const after_dash = std.mem.trim(u8, rest_raw, " \t");

        if (after_dash.len == 0) {
            self.line_idx += 1;
            self.skipBlanks();
            if (self.isEof() or self.lines[self.line_idx].indent <= seq_indent) {
                return .null_;
            }
            return self.parseBlock(self.lines[self.line_idx].indent, depth + 1);
        }

        const payload_offset = dash_offset + 1 + sp;
        const payload_col = seq_indent + 1 + sp;

        if (after_dash[0] == '[' or after_dash[0] == '{') {
            return self.parseFlowAt(payload_offset, depth + 1);
        }
        if (isSeqIndicator(after_dash)) {
            if (depth + 1 > MAX_DEPTH) return ParseError.MaxDepthExceeded;
            var nested: std.ArrayListUnmanaged(Value) = .empty;
            errdefer {
                for (nested.items) |*it| it.deinit(self.allocator);
                nested.deinit(self.allocator);
            }
            {
                var first_item = try self.parseSeqItemPayload(payload_offset, rest_raw[sp..], payload_col, depth + 1);
                errdefer first_item.deinit(self.allocator);
                try nested.append(self.allocator, first_item);
            }
            try self.parseBlockSeqTail(&nested, payload_col, depth + 1);
            return .{ .list = nested };
        }
        if (findMappingColon(after_dash) != null) {
            return self.parseCompactMapInSeq(payload_offset, rest_raw[sp..], payload_col, depth + 1);
        }

        const val = try parseBlockScalar(self.allocator, after_dash);
        self.line_idx += 1;
        return val;
    }

    fn parseBlockSeqTail(
        self: *Parser,
        items: *std.ArrayListUnmanaged(Value),
        seq_indent: usize,
        depth: usize,
    ) ParseError!void {
        while (true) {
            self.skipBlanks();
            if (self.isEof()) break;
            const ln = self.lines[self.line_idx];
            if (ln.indent < seq_indent) break;
            if (ln.indent > seq_indent) return ParseError.InvalidIndentation;

            const raw = self.src[ln.content_start..ln.end];
            const clean = stripBlockComment(raw);
            if (!isSeqIndicator(clean)) break;

            var item = try self.parseSeqItemPayload(ln.content_start, raw, seq_indent, depth);
            errdefer item.deinit(self.allocator);
            try items.append(self.allocator, item);
        }
    }

    fn parseBlockSeq(self: *Parser, seq_indent: usize, depth: usize) ParseError!Value {
        if (depth > MAX_DEPTH) return ParseError.MaxDepthExceeded;
        var items: std.ArrayListUnmanaged(Value) = .empty;
        errdefer {
            for (items.items) |*it| it.deinit(self.allocator);
            items.deinit(self.allocator);
        }

        try self.parseBlockSeqTail(&items, seq_indent, depth);
        return .{ .list = items };
    }
};

fn indexLines(allocator: Allocator, text: []const u8) ParseError!std.ArrayListUnmanaged(LineInfo) {
    var lines: std.ArrayListUnmanaged(LineInfo) = .empty;
    errdefer lines.deinit(allocator);

    var pos: usize = 0;
    // Strip optional UTF-8 BOM.
    if (text.len >= 3 and text[0] == 0xEF and text[1] == 0xBB and text[2] == 0xBF) {
        pos = 3;
    }

    while (pos <= text.len) {
        const line_start = pos;
        var line_end = pos;
        while (line_end < text.len and text[line_end] != '\n') : (line_end += 1) {}
        const next_pos = if (line_end < text.len) line_end + 1 else text.len + 1;

        var trim_end = line_end;
        if (trim_end > line_start and text[trim_end - 1] == '\r') {
            trim_end -= 1;
        }

        var indent: usize = 0;
        var scan = line_start;
        while (scan < trim_end) : (scan += 1) {
            if (text[scan] == ' ') {
                indent += 1;
            } else if (text[scan] == '\t') {
                return ParseError.TabInIndentation;
            } else {
                break;
            }
        }

        const content = text[scan..trim_end];
        const is_blank = content.len == 0 or content[0] == '#';
        const is_doc_start = indent == 0 and std.mem.eql(u8, std.mem.trimEnd(u8, content, " \t"), "---");
        const is_doc_end = indent == 0 and std.mem.eql(u8, std.mem.trimEnd(u8, content, " \t"), "...");

        try lines.append(allocator, .{
            .start = line_start,
            .end = trim_end,
            .indent = indent,
            .content_start = scan,
            .is_blank = is_blank,
            .is_doc_start = is_doc_start,
            .is_doc_end = is_doc_end,
        });

        if (next_pos > text.len) break;
        pos = next_pos;
    }
    return lines;
}

/// Parses YAML 1.2 (or JSON) text into a `Document`.
pub fn parse(allocator: Allocator, text: []const u8) ParseError!Document {
    var line_list = try indexLines(allocator, text);
    defer line_list.deinit(allocator);

    var p: Parser = .{
        .allocator = allocator,
        .src = text,
        .lines = line_list.items,
    };
    p.skipBlanks();
    if (p.isEof()) {
        return .{ .allocator = allocator, .root = .null_ };
    }
    if (p.lines[p.line_idx].indent != 0) {
        return ParseError.InvalidIndentation;
    }

    var root = try p.parseBlock(0, 0);
    errdefer root.deinit(allocator);

    p.skipBlanks();
    if (!p.isEof()) {
        return ParseError.InvalidYaml;
    }
    return .{ .allocator = allocator, .root = root };
}

// ── Deterministic YAML Serializer ────────────────────────────────────────────

fn isReservedScalar(s: []const u8) bool {
    const reserved = [_][]const u8{
        "true", "false", "null", "~", "yes", "no", "on", "off", ".inf", "+.inf", "-.inf", ".nan", "---", "...",
    };
    for (reserved) |r| {
        if (std.ascii.eqlIgnoreCase(s, r)) return true;
    }
    return false;
}

pub fn needsQuoting(s: []const u8) bool {
    if (s.len == 0) return true;
    if (s[0] == ' ' or s[0] == '\t' or s[s.len - 1] == ' ' or s[s.len - 1] == '\t') return true;
    if (s[s.len - 1] == ':') return true;
    switch (s[0]) {
        '-', '?', ':', ',', '[', ']', '{', '}', '#', '&', '*', '!', '|', '>', '\'', '"', '%', '@', '`' => return true,
        else => {},
    }
    if (isReservedScalar(s)) return true;
    if (isDecimalInt(s)) return true;
    for (s, 0..) |c, idx| {
        if (c < 0x20 or c == 0x7f) return true;
        switch (c) {
            '"', '\'', '\\', '[', ']', '{', '}', ',', '#' => return true,
            ':' => {
                if (idx + 1 < s.len and (s[idx + 1] == ' ' or s[idx + 1] == '\t')) return true;
            },
            else => {},
        }
    }
    return false;
}

pub const SerializeError = std.Io.Writer.Error || Allocator.Error;

/// Always writes a JSON/YAML double-quoted escaped string into `w`.
pub fn writeQuotedString(w: *std.Io.Writer, s: []const u8) std.Io.Writer.Error!void {
    try w.writeByte('"');
    for (s) |c| {
        switch (c) {
            '\\' => try w.writeAll("\\\\"),
            '"' => try w.writeAll("\\\""),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            0x08 => try w.writeAll("\\b"),
            0x0C => try w.writeAll("\\f"),
            else => {
                if (c < 0x20 or c == 0x7f) {
                    try w.print("\\u{x:0>4}", .{c});
                } else {
                    try w.writeByte(c);
                }
            },
        }
    }
    try w.writeByte('"');
}

/// Writes `s` as a clean YAML scalar, automatically double-quoting whenever required for
/// unambiguous YAML 1.2 round-trip fidelity (special chars, reserved literals, numbers, etc.).
pub fn writeYamlString(w: *std.Io.Writer, s: []const u8) std.Io.Writer.Error!void {
    if (needsQuoting(s)) {
        try writeQuotedString(w, s);
    } else {
        try w.writeAll(s);
    }
}

fn writeIndent(w: *std.Io.Writer, spaces: usize) std.Io.Writer.Error!void {
    var i: usize = 0;
    while (i < spaces) : (i += 1) {
        try w.writeByte(' ');
    }
}

fn writeValueRec(w: *std.Io.Writer, allocator: Allocator, val: *const Value, indent: usize) SerializeError!void {
    switch (val.*) {
        .null_ => try w.writeAll("null"),
        .bool_ => |b| try w.writeAll(if (b) "true" else "false"),
        .int => |n| try w.print("{d}", .{n}),
        .string => |s| try writeYamlString(w, s),
        .list => |*arr| {
            if (arr.items.len == 0) {
                try w.writeAll("[]");
                return;
            }
            for (arr.items, 0..) |*item, idx| {
                if (idx > 0) try writeIndent(w, indent);
                switch (item.*) {
                    .map => |*m| {
                        if (m.count() == 0) {
                            try w.writeAll("- {}\n");
                        } else {
                            try w.writeAll("-\n");
                            try writeMapEntries(w, allocator, m, indent + 2);
                        }
                    },
                    .list => |*sub| {
                        if (sub.items.len == 0) {
                            try w.writeAll("- []\n");
                        } else {
                            try w.writeAll("-\n");
                            try writeIndent(w, indent + 2);
                            try writeValueRec(w, allocator, item, indent + 2);
                        }
                    },
                    else => {
                        try w.writeAll("- ");
                        try writeValueRec(w, allocator, item, indent + 2);
                        try w.writeByte('\n');
                    },
                }
            }
        },
        .map => |*m| {
            if (m.count() == 0) {
                try w.writeAll("{}");
                return;
            }
            try writeMapEntries(w, allocator, m, indent);
        },
    }
}

fn writeMapEntries(w: *std.Io.Writer, allocator: Allocator, m: *const Map, indent: usize) SerializeError!void {
    const n = m.count();
    const keys = try allocator.alloc([]const u8, n);
    defer allocator.free(keys);
    var idx: usize = 0;
    var it = m.entries.iterator();
    while (it.next()) |kv| {
        keys[idx] = kv.key_ptr.*;
        idx += 1;
    }
    std.mem.sort([]const u8, keys, {}, struct {
        fn lessThan(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lessThan);

    for (keys) |k| {
        const v = m.entries.getPtr(k).?;
        try writeIndent(w, indent);
        try writeYamlString(w, k);
        switch (v.*) {
            .map => |*sub_m| {
                if (sub_m.count() == 0) {
                    try w.writeAll(": {}\n");
                } else {
                    try w.writeAll(":\n");
                    try writeMapEntries(w, allocator, sub_m, indent + 2);
                }
            },
            .list => |*sub_l| {
                if (sub_l.items.len == 0) {
                    try w.writeAll(": []\n");
                } else {
                    try w.writeAll(":\n");
                    try writeIndent(w, indent + 2);
                    try writeValueRec(w, allocator, v, indent + 2);
                }
            },
            else => {
                try w.writeAll(": ");
                try writeValueRec(w, allocator, v, indent);
                try w.writeByte('\n');
            },
        }
    }
}

/// Deterministically serializes any `Value` as sorted-key YAML 1.2 text.
pub fn serialize(allocator: Allocator, val: *const Value) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;
    try writeValueRec(w, allocator, val, 0);
    switch (val.*) {
        .map => |*m| if (m.count() == 0) try w.writeByte('\n'),
        .list => |*l| if (l.items.len == 0) try w.writeByte('\n'),
        else => try w.writeByte('\n'),
    }
    return aw.toOwnedSlice();
}

// ── Unit Tests ───────────────────────────────────────────────────────────────

test "yaml: nested maps, sequences, quotes, comments, and URL #fragment preservation" {
    const sample =
        \\# Top-level comment
        \\package:
        \\  name: demo-pkg
        \\  version: 0.3.0 # trailing comment
        \\  enabled: true
        \\  retries: 42
        \\  empty_val: null
        \\  tilde_null: ~
        \\  url: https://example.com/weights.bin#sha256=deadbeef
        \\  escaped: "line1\nline2\t\"quoted\"\\end\u0041\u2713"
        \\  single: 'it''s literal \n here'
        \\files:
        \\  - "*.safetensors"
        \\  - config.json
        \\same_indent_seq:
        \\- alpha
        \\- beta
        \\items:
        \\  - name: first
        \\    count: 1
        \\  - name: second
        \\    count: 2
        \\
    ;
    var doc = try parse(std.testing.allocator, sample);
    defer doc.deinit();

    const pkg = doc.getMap("package").?;
    try std.testing.expectEqualStrings("demo-pkg", pkg.getString("name").?);
    try std.testing.expectEqualStrings("0.3.0", pkg.getString("version").?);
    try std.testing.expectEqual(true, pkg.getBool("enabled").?);
    try std.testing.expectEqual(@as(i64, 42), pkg.getInt("retries").?);
    try std.testing.expect(pkg.get("empty_val").?.isNull());
    try std.testing.expect(pkg.get("tilde_null").?.isNull());
    try std.testing.expectEqualStrings("https://example.com/weights.bin#sha256=deadbeef", pkg.getString("url").?);
    try std.testing.expectEqualStrings("line1\nline2\t\"quoted\"\\endA\xE2\x9C\x93", pkg.getString("escaped").?);
    try std.testing.expectEqualStrings("it's literal \\n here", pkg.getString("single").?);

    const files = doc.getList("files").?;
    try std.testing.expectEqual(@as(usize, 2), files.len);
    try std.testing.expectEqualStrings("*.safetensors", files[0].asString().?);
    try std.testing.expectEqualStrings("config.json", files[1].asString().?);

    const sis = doc.getList("same_indent_seq").?;
    try std.testing.expectEqual(@as(usize, 2), sis.len);
    try std.testing.expectEqualStrings("alpha", sis[0].asString().?);
    try std.testing.expectEqualStrings("beta", sis[1].asString().?);

    const items = doc.getList("items").?;
    try std.testing.expectEqual(@as(usize, 2), items.len);
    try std.testing.expectEqualStrings("first", items[0].getString("name").?);
    try std.testing.expectEqual(@as(i64, 1), items[0].getInt("count").?);
    try std.testing.expectEqualStrings("second", items[1].getString("name").?);
    try std.testing.expectEqual(@as(i64, 2), items[1].getInt("count").?);
}

test "yaml: native JSON and multi-line flow collections" {
    const json_doc =
        \\{
        \\  "package": {"name": "json-pkg", "version": "1.0.0"},
        \\  "flags": [true, false, null, -7],
        \\  "nested": { a: 1, b: "two" }
        \\}
    ;
    var doc = try parse(std.testing.allocator, json_doc);
    defer doc.deinit();

    try std.testing.expectEqualStrings("json-pkg", doc.getMap("package").?.getString("name").?);
    const flags = doc.getList("flags").?;
    try std.testing.expectEqual(@as(usize, 4), flags.len);
    try std.testing.expectEqual(true, flags[0].asBool().?);
    try std.testing.expectEqual(false, flags[1].asBool().?);
    try std.testing.expect(flags[2].isNull());
    try std.testing.expectEqual(@as(i64, -7), flags[3].asInt().?);
    try std.testing.expectEqual(@as(i64, 1), doc.getMap("nested").?.getInt("a").?);
    try std.testing.expectEqualStrings("two", doc.getMap("nested").?.getString("b").?);
}

test "yaml: strict safety rejections (tabs, duplicate keys, depth limit)" {
    // 1. Tab in indentation rejected.
    try std.testing.expectError(ParseError.TabInIndentation, parse(std.testing.allocator, "a:\n\tb: 1\n"));
    try std.testing.expectError(ParseError.TabInIndentation, parse(std.testing.allocator, "a:\n  \tb: 1\n"));

    // 2. Duplicate keys rejected in both block and flow mappings.
    try std.testing.expectError(ParseError.DuplicateKey, parse(std.testing.allocator, "a: 1\na: 2\n"));
    try std.testing.expectError(ParseError.DuplicateKey, parse(std.testing.allocator, "{ a: 1, a: 2 }\n"));

    // 3. Nesting depth limit (`MAX_DEPTH = 32`) enforced.
    var deep: std.ArrayListUnmanaged(u8) = .empty;
    defer deep.deinit(std.testing.allocator);
    var d: usize = 0;
    while (d < MAX_DEPTH + 4) : (d += 1) {
        try deep.append(std.testing.allocator, '[');
    }
    try deep.append(std.testing.allocator, '1');
    d = 0;
    while (d < MAX_DEPTH + 4) : (d += 1) {
        try deep.append(std.testing.allocator, ']');
    }
    try std.testing.expectError(ParseError.MaxDepthExceeded, parse(std.testing.allocator, deep.items));
}

test "yaml: deterministic sorted-key serialization and round-trip quoting" {
    const src =
        \\z_key: "true"
        \\a_key: "12345"
        \\m_key:
        \\  glob: "*.safetensors"
        \\  colon: "foo: bar"
        \\  hash: "a # b"
        \\  empty: ""
        \\  plain: zig-out/lib/libturbonax_qs.dylib
        \\
    ;
    var doc1 = try parse(std.testing.allocator, src);
    defer doc1.deinit();

    const emitted = try serialize(std.testing.allocator, &doc1.root);
    defer std.testing.allocator.free(emitted);

    // Keys must be emitted in deterministic sorted order: a_key < m_key < z_key.
    const idx_a = std.mem.indexOf(u8, emitted, "a_key:").?;
    const idx_m = std.mem.indexOf(u8, emitted, "m_key:").?;
    const idx_z = std.mem.indexOf(u8, emitted, "z_key:").?;
    try std.testing.expect(idx_a < idx_m and idx_m < idx_z);

    // Round-trip re-parse must preserve all string types verbatim!
    var doc2 = try parse(std.testing.allocator, emitted);
    defer doc2.deinit();
    try std.testing.expectEqualStrings("true", doc2.getString("z_key").?);
    try std.testing.expectEqualStrings("12345", doc2.getString("a_key").?);
    const m2 = doc2.getMap("m_key").?;
    try std.testing.expectEqualStrings("*.safetensors", m2.getString("glob").?);
    try std.testing.expectEqualStrings("foo: bar", m2.getString("colon").?);
    try std.testing.expectEqualStrings("a # b", m2.getString("hash").?);
    try std.testing.expectEqualStrings("", m2.getString("empty").?);
    try std.testing.expectEqualStrings("zig-out/lib/libturbonax_qs.dylib", m2.getString("plain").?);
}

test "yaml: malformed flow/nested collections free cleanly without double-free or leak" {
    try std.testing.expectError(ParseError.InvalidYaml, parse(std.testing.allocator, "[\"hello\""));
    try std.testing.expectError(ParseError.InvalidYaml, parse(std.testing.allocator, "[\"hello\" x]"));
    try std.testing.expectError(ParseError.InvalidYaml, parse(std.testing.allocator, "{a: \"hello\""));
    try std.testing.expectError(ParseError.InvalidYaml, parse(std.testing.allocator, "{a: \"hello\" b: 2}"));
    try std.testing.expectError(ParseError.UnterminatedString, parse(std.testing.allocator, "- - \"hello\"\n  - \"unterminated"));
}

test "yaml: document marker strings round-trip as strings" {
    for ([_][]const u8{ "...", "---" }) |marker| {
        try std.testing.expect(needsQuoting(marker));
        var val: Value = .{ .string = try std.testing.allocator.dupe(u8, marker) };
        defer val.deinit(std.testing.allocator);
        const emitted = try serialize(std.testing.allocator, &val);
        defer std.testing.allocator.free(emitted);
        var doc = try parse(std.testing.allocator, emitted);
        defer doc.deinit();
        try std.testing.expectEqualStrings(marker, doc.root.asString().?);
    }
}
