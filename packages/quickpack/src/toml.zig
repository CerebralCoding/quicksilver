//! Minimal, strict TOML parser & serializer for `quickpack.toml` and `quickpack.lock`.
//!
//! Supports:
//! - `[table]` and `[table.subtable]` headers
//! - String (`"..."` with escapes, `'...'` literal), integer, boolean values
//! - String arrays `["a", "b"]` (single-line or multi-line)
//! - Inline tables `{ key = "val", files = ["*.safetensors"] }`
//! - `#` line comments

const std = @import("std");

const Allocator = std.mem.Allocator;

pub const Value = union(enum) {
    string: []u8,
    int: i64,
    bool_: bool,
    array: std.ArrayListUnmanaged([]u8),
    inline_table: std.StringArrayHashMapUnmanaged(Value),

    pub fn deinit(self: *Value, a: Allocator) void {
        switch (self.*) {
            .string => |s| a.free(s),
            .int, .bool_ => {},
            .array => |*arr| {
                for (arr.items) |s| a.free(s);
                arr.deinit(a);
            },
            .inline_table => |*tbl| {
                var it = tbl.iterator();
                while (it.next()) |kv| {
                    a.free(kv.key_ptr.*);
                    kv.value_ptr.deinit(a);
                }
                tbl.deinit(a);
            },
        }
    }

    pub fn asString(self: Value) ?[]const u8 {
        return switch (self) {
            .string => |s| s,
            else => null,
        };
    }

    pub fn asBool(self: Value) ?bool {
        return switch (self) {
            .bool_ => |b| b,
            else => null,
        };
    }

    pub fn asArray(self: *const Value) ?[]const []u8 {
        return switch (self.*) {
            .array => |arr| arr.items,
            else => null,
        };
    }
};

pub const Table = struct {
    entries: std.StringArrayHashMapUnmanaged(Value) = .empty,

    pub fn deinit(self: *Table, a: Allocator) void {
        var it = self.entries.iterator();
        while (it.next()) |kv| {
            a.free(kv.key_ptr.*);
            kv.value_ptr.deinit(a);
        }
        self.entries.deinit(a);
    }

    pub fn getString(self: *const Table, key: []const u8) ?[]const u8 {
        const v = self.entries.get(key) orelse return null;
        return v.asString();
    }

    pub fn getArray(self: *const Table, key: []const u8) ?[]const []u8 {
        const v = self.entries.getPtr(key) orelse return null;
        return v.asArray();
    }

    pub fn put(self: *Table, a: Allocator, key: []const u8, val: Value) !void {
        if (self.entries.getPtr(key)) |existing| {
            existing.deinit(a);
            existing.* = val;
            return;
        }
        const k_dup = try a.dupe(u8, key);
        errdefer a.free(k_dup);
        try self.entries.put(a, k_dup, val);
    }
};

pub const Document = struct {
    allocator: Allocator,
    /// Ordered map from section name (`""` for root, `"package"`, `"scripts"`, `"weights.qwen4"`, etc.) to Table.
    sections: std.StringArrayHashMapUnmanaged(Table) = .empty,

    pub fn init(allocator: Allocator) Document {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *Document) void {
        var it = self.sections.iterator();
        while (it.next()) |kv| {
            self.allocator.free(kv.key_ptr.*);
            kv.value_ptr.deinit(self.allocator);
        }
        self.sections.deinit(self.allocator);
    }

    pub fn getOrCreateSection(self: *Document, name: []const u8) !*Table {
        if (self.sections.getPtr(name)) |t| return t;
        const k = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(k);
        try self.sections.put(self.allocator, k, .{});
        return self.sections.getPtr(name).?;
    }

    pub fn getSection(self: *const Document, name: []const u8) ?*const Table {
        return self.sections.getPtr(name);
    }
};

pub const ParseError = error{
    InvalidToml,
    UnterminatedString,
    OutOfMemory,
};

fn stripComment(line: []const u8) []const u8 {
    var in_double = false;
    var in_single = false;
    var esc = false;
    for (line, 0..) |c, i| {
        if (esc) {
            esc = false;
            continue;
        }
        if (in_double) {
            if (c == '\\') esc = true else if (c == '"') in_double = false;
        } else if (in_single) {
            if (c == '\'') in_single = false;
        } else {
            if (c == '"') in_double = true else if (c == '\'') in_single = true else if (c == '#') return line[0..i];
        }
    }
    return line;
}

fn parseQuotedString(a: Allocator, raw: []const u8) ParseError![]u8 {
    if (raw.len < 2) return ParseError.UnterminatedString;
    if (raw[0] == '\'' and raw[raw.len - 1] == '\'') {
        return a.dupe(u8, raw[1 .. raw.len - 1]) catch return ParseError.OutOfMemory;
    }
    if (raw[0] != '"' or raw[raw.len - 1] != '"') return ParseError.InvalidToml;
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(a);
    var i: usize = 1;
    const end = raw.len - 1;
    while (i < end) : (i += 1) {
        if (raw[i] == '\\' and i + 1 < end) {
            i += 1;
            const ch: u8 = switch (raw[i]) {
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                '\\' => '\\',
                '"' => '"',
                else => raw[i],
            };
            try out.append(a, ch);
        } else {
            try out.append(a, raw[i]);
        }
    }
    return out.toOwnedSlice(a) catch return ParseError.OutOfMemory;
}

fn splitTopLevelComma(a: Allocator, input: []const u8) !std.ArrayListUnmanaged([]const u8) {
    var res: std.ArrayListUnmanaged([]const u8) = .empty;
    errdefer res.deinit(a);
    var start: usize = 0;
    var in_d = false;
    var in_s = false;
    var esc = false;
    var depth: usize = 0;
    for (input, 0..) |c, i| {
        if (esc) {
            esc = false;
            continue;
        }
        if (in_d) {
            if (c == '\\') esc = true else if (c == '"') in_d = false;
            continue;
        }
        if (in_s) {
            if (c == '\'') in_s = false;
            continue;
        }
        if (c == '"') {
            in_d = true;
        } else if (c == '\'') {
            in_s = true;
        } else if (c == '[' or c == '{') {
            depth += 1;
        } else if (c == ']' or c == '}') {
            if (depth > 0) depth -= 1;
        } else if (c == ',' and depth == 0) {
            const seg = std.mem.trim(u8, input[start..i], " \t\r\n");
            if (seg.len > 0) try res.append(a, seg);
            start = i + 1;
        }
    }
    const tail = std.mem.trim(u8, input[start..], " \t\r\n");
    if (tail.len > 0) try res.append(a, tail);
    return res;
}

fn parseValue(a: Allocator, raw_in: []const u8) ParseError!Value {
    const raw = std.mem.trim(u8, raw_in, " \t\r\n");
    if (raw.len == 0) return ParseError.InvalidToml;
    if (raw[0] == '"' or raw[0] == '\'') {
        return .{ .string = try parseQuotedString(a, raw) };
    }
    if (std.mem.eql(u8, raw, "true")) return .{ .bool_ = true };
    if (std.mem.eql(u8, raw, "false")) return .{ .bool_ = false };
    if (raw[0] == '[') {
        if (raw[raw.len - 1] != ']') return ParseError.InvalidToml;
        const inner = std.mem.trim(u8, raw[1 .. raw.len - 1], " \t\r\n");
        var arr: std.ArrayListUnmanaged([]u8) = .empty;
        errdefer {
            for (arr.items) |s| a.free(s);
            arr.deinit(a);
        }
        if (inner.len > 0) {
            var split = splitTopLevelComma(a, inner) catch return ParseError.OutOfMemory;
            defer split.deinit(a);
            for (split.items) |elem| {
                const s = try parseQuotedString(a, elem);
                errdefer a.free(s);
                try arr.append(a, s);
            }
        }
        return .{ .array = arr };
    }
    if (raw[0] == '{') {
        if (raw[raw.len - 1] != '}') return ParseError.InvalidToml;
        const inner = std.mem.trim(u8, raw[1 .. raw.len - 1], " \t\r\n");
        var tbl: std.StringArrayHashMapUnmanaged(Value) = .empty;
        errdefer {
            var it = tbl.iterator();
            while (it.next()) |kv| {
                a.free(kv.key_ptr.*);
                kv.value_ptr.deinit(a);
            }
            tbl.deinit(a);
        }
        if (inner.len > 0) {
            var split = splitTopLevelComma(a, inner) catch return ParseError.OutOfMemory;
            defer split.deinit(a);
            for (split.items) |pair| {
                const eq = std.mem.indexOfScalar(u8, pair, '=') orelse return ParseError.InvalidToml;
                const k = std.mem.trim(u8, pair[0..eq], " \t\r\n\"'");
                var v = try parseValue(a, pair[eq + 1 ..]);
                errdefer v.deinit(a);
                if (tbl.getPtr(k)) |existing| {
                    existing.deinit(a);
                    existing.* = v;
                } else {
                    const kd = try a.dupe(u8, k);
                    errdefer a.free(kd);
                    try tbl.put(a, kd, v);
                }
            }
        }
        return .{ .inline_table = tbl };
    }
    const iv = std.fmt.parseInt(i64, raw, 10) catch return ParseError.InvalidToml;
    return .{ .int = iv };
}

fn countUnquotedBracketDelta(s: []const u8) i32 {
    var delta: i32 = 0;
    var in_str = false;
    var quote: u8 = 0;
    var esc = false;
    for (s) |c| {
        if (in_str) {
            if (esc) {
                esc = false;
            } else if (c == '\\' and quote == '"') {
                esc = true;
            } else if (c == quote) {
                in_str = false;
            }
            continue;
        }
        if (c == '"' or c == '\'') {
            in_str = true;
            quote = c;
        } else if (c == '[') {
            delta += 1;
        } else if (c == ']') {
            delta -= 1;
        }
    }
    return delta;
}

pub fn parse(allocator: Allocator, text: []const u8) ParseError!Document {
    var doc = Document.init(allocator);
    errdefer doc.deinit();

    var cur_section = try doc.getOrCreateSection("");
    var line_it = std.mem.splitScalar(u8, text, '\n');

    var pending_key: ?[]const u8 = null;
    var acc: std.ArrayListUnmanaged(u8) = .empty;
    defer acc.deinit(allocator);
    var open_brackets: i32 = 0;

    while (line_it.next()) |raw_line| {
        const clean = std.mem.trim(u8, stripComment(raw_line), " \t\r");
        if (clean.len == 0) continue;

        if (pending_key) |pk| {
            try acc.append(allocator, ' ');
            try acc.appendSlice(allocator, clean);
            open_brackets += countUnquotedBracketDelta(clean);
            if (open_brackets <= 0) {
                var val = try parseValue(allocator, acc.items);
                errdefer val.deinit(allocator);
                try cur_section.put(allocator, pk, val);
                pending_key = null;
                acc.clearRetainingCapacity();
            }
            continue;
        }

        if (clean[0] == '[') {
            if (clean[clean.len - 1] != ']') return ParseError.InvalidToml;
            const sec_name = std.mem.trim(u8, clean[1 .. clean.len - 1], " \t");
            if (sec_name.len == 0) return ParseError.InvalidToml;
            cur_section = try doc.getOrCreateSection(sec_name);
            continue;
        }

        const eq = std.mem.indexOfScalar(u8, clean, '=') orelse return ParseError.InvalidToml;
        const key = std.mem.trim(u8, clean[0..eq], " \t\"'");
        const rhs = std.mem.trim(u8, clean[eq + 1 ..], " \t");
        if (key.len == 0 or rhs.len == 0) return ParseError.InvalidToml;

        // Handle multi-line array values.
        if (rhs[0] == '[') {
            const depth = countUnquotedBracketDelta(rhs);
            if (depth > 0) {
                pending_key = key;
                acc.clearRetainingCapacity();
                try acc.appendSlice(allocator, rhs);
                open_brackets = depth;
                continue;
            }
        }

        var val = try parseValue(allocator, rhs);
        errdefer val.deinit(allocator);
        try cur_section.put(allocator, key, val);
    }

    if (pending_key != null) return ParseError.InvalidToml;
    return doc;
}

/// Write a TOML-escaped double-quoted string into `w`.
pub fn writeEscapedString(w: anytype, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |c| {
        switch (c) {
            '\\' => try w.writeAll("\\\\"),
            '"' => try w.writeAll("\\\""),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            else => try w.writeByte(c),
        }
    }
    try w.writeByte('"');
}
