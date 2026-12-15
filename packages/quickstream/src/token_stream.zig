//! Token & SSE Output Streaming Primitives for `quickstream`:
//! - `FinishReason`, `TokenEvent`: typed per-token decode stream events.
//! - `SpscTokenRing(capacity)`: lock-free power-of-two SPSC ring using `std.atomic.Value(usize)`
//!   with `.acquire`/`.release` ordering.
//! - `Utf8StreamBuffer`: RFC 3629 streaming UTF-8 validator that holds incomplete trailing
//!   multi-byte sequences until complete so SSE clients never see spurious U+FFFD characters.
//! - `StopSequenceMatcher`: streaming multi-pattern stop-sequence holdback & detection engine.
//! - `formatSseDelta`: JSON-escaped OpenAI-compatible Server-Sent Events delta chunk formatter.

const std = @import("std");

const Allocator = std.mem.Allocator;

pub const FinishReason = enum(u8) {
    none,
    stop,
    length,
    cancelled,
    error_,

    pub fn toOpenAiString(self: FinishReason) ?[]const u8 {
        return switch (self) {
            .none => null,
            .stop => "stop",
            .length => "length",
            .cancelled => "cancelled",
            .error_ => "error",
        };
    }
};

pub const TokenEvent = struct {
    token_id: u32,
    logprob: f32 = 0.0,
    finish_reason: FinishReason = .none,
    timestamp_ns: u64 = 0,
};

/// Lock-free single-producer / single-consumer ring buffer for `TokenEvent`.
/// `capacity` must be a non-zero power of two; all `capacity` entries are usable.
pub fn SpscTokenRing(comptime capacity: usize) type {
    if (capacity == 0 or !std.math.isPowerOfTwo(capacity)) {
        @compileError("SpscTokenRing capacity must be a non-zero power of two");
    }

    return struct {
        const Self = @This();
        const index_mask: usize = capacity - 1;

        head: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
        tail: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
        buf: [capacity]TokenEvent = undefined,

        pub fn init() Self {
            return .{};
        }

        /// Producer-only: push one `TokenEvent`. Returns `false` if the ring is full.
        pub fn tryPush(self: *Self, ev: TokenEvent) bool {
            const t = self.tail.load(.monotonic);
            const h = self.head.load(.acquire);
            if ((t -% h) >= capacity) return false;
            self.buf[t & index_mask] = ev;
            self.tail.store(t +% 1, .release);
            return true;
        }

        /// Consumer-only: pop the next `TokenEvent`, or `null` if the ring is empty.
        pub fn tryPop(self: *Self) ?TokenEvent {
            const h = self.head.load(.monotonic);
            const t = self.tail.load(.acquire);
            if (t == h) return null;
            const ev = self.buf[h & index_mask];
            self.head.store(h +% 1, .release);
            return ev;
        }

        pub fn len(self: *const Self) usize {
            const h = self.head.load(.acquire);
            const t = self.tail.load(.acquire);
            return @min(t -% h, capacity);
        }

        pub fn isEmpty(self: *const Self) bool {
            return self.len() == 0;
        }

        pub fn isFull(self: *const Self) bool {
            return self.len() >= capacity;
        }

        /// Reset indices to empty. Caller must ensure no concurrent producer/consumer access.
        pub fn reset(self: *Self) void {
            self.head.store(0, .release);
            self.tail.store(0, .release);
        }
    };
}

/// Streaming UTF-8 codepoint buffer that holds back incomplete trailing 2/3/4-byte sequences
/// across token boundaries and flushes only complete valid UTF-8 sequences.
pub const Utf8StreamBuffer = struct {
    allocator: Allocator,
    pending: std.ArrayListUnmanaged(u8) = .empty,

    pub fn init(allocator: Allocator) Utf8StreamBuffer {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *Utf8StreamBuffer) void {
        self.pending.deinit(self.allocator);
    }

    pub fn reset(self: *Utf8StreamBuffer) void {
        self.pending.clearRetainingCapacity();
    }

    pub fn pendingLen(self: *const Utf8StreamBuffer) usize {
        return self.pending.items.len;
    }

    fn isCont(b: u8) bool {
        return (b & 0b1100_0000) == 0b1000_0000;
    }

    fn validSecondByte(b0: u8, b1: u8) bool {
        return switch (b0) {
            0xE0 => b1 >= 0xA0 and b1 <= 0xBF,
            0xED => b1 >= 0x80 and b1 <= 0x9F,
            0xF0 => b1 >= 0x90 and b1 <= 0xBF,
            0xF4 => b1 >= 0x80 and b1 <= 0x8F,
            else => isCont(b1),
        };
    }

    /// Push raw token bytes and return an owned slice containing all newly completed valid
    /// UTF-8 codepoints. Incomplete trailing multi-byte sequences remain buffered internally.
    pub fn push(self: *Utf8StreamBuffer, raw_bytes: []const u8) Allocator.Error![]u8 {
        const prev_len = self.pending.items.len;
        if (raw_bytes.len > 0) {
            try self.pending.appendSlice(self.allocator, raw_bytes);
        }
        errdefer self.pending.items.len = prev_len;

        var out: std.ArrayListUnmanaged(u8) = .empty;
        errdefer out.deinit(self.allocator);

        const data = self.pending.items;
        var cursor: usize = 0;

        while (cursor < data.len) {
            const b0 = data[cursor];
            if (b0 < 0x80) {
                try out.append(self.allocator, b0);
                cursor += 1;
                continue;
            }

            const seq_len: usize = switch (b0) {
                0xC2...0xDF => 2,
                0xE0...0xEF => 3,
                0xF0...0xF4 => 4,
                else => {
                    // Invalid lead byte (stray continuation, overlong 0xC0/0xC1, or > U+10FFFF).
                    try out.appendSlice(self.allocator, &std.unicode.replacement_character_utf8);
                    cursor += 1;
                    continue;
                },
            };

            const avail = data.len - cursor;
            const check_len = @min(avail, seq_len);

            var bad_at: ?usize = null;
            if (check_len >= 2 and !validSecondByte(b0, data[cursor + 1])) {
                bad_at = 1;
            } else if (check_len >= 3 and !isCont(data[cursor + 2])) {
                bad_at = 2;
            } else if (check_len >= 4 and !isCont(data[cursor + 3])) {
                bad_at = 3;
            }

            if (bad_at) |k| {
                // Sequence is already provably ill-formed; emit U+FFFD for maximal subpart
                // without consuming the offending byte at `cursor + k`.
                try out.appendSlice(self.allocator, &std.unicode.replacement_character_utf8);
                cursor += k;
                continue;
            }

            if (avail < seq_len) {
                // Valid prefix of an incomplete multi-byte codepoint: hold until next push.
                break;
            }

            try out.appendSlice(self.allocator, data[cursor .. cursor + seq_len]);
            cursor += seq_len;
        }

        const owned = try out.toOwnedSlice(self.allocator);

        const rem = data.len - cursor;
        if (rem > 0 and cursor > 0) {
            std.mem.copyForwards(u8, self.pending.items[0..rem], self.pending.items[cursor..]);
        }
        self.pending.items.len = rem;

        return owned;
    }

    /// Flush any incomplete trailing bytes at stream termination, replacing each truncated
    /// multi-byte prefix with U+FFFD so no buffered bytes are silently dropped.
    pub fn flushRemainder(self: *Utf8StreamBuffer) Allocator.Error![]u8 {
        if (self.pending.items.len == 0) {
            return self.allocator.alloc(u8, 0);
        }

        var out: std.ArrayListUnmanaged(u8) = .empty;
        errdefer out.deinit(self.allocator);

        // At this point `pending` holds only a valid incomplete multi-byte prefix (1..3 bytes).
        try out.appendSlice(self.allocator, &std.unicode.replacement_character_utf8);
        self.pending.clearRetainingCapacity();
        return out.toOwnedSlice(self.allocator);
    }
};

pub const CheckResult = struct {
    allocator: Allocator,
    /// Safe non-matching prefix ready to emit to the caller immediately.
    emit: []u8,
    /// Non-null once a stop sequence has completed; references the matcher's owned stop string.
    matched_stop: ?[]const u8 = null,

    pub fn deinit(self: *CheckResult) void {
        self.allocator.free(self.emit);
        self.emit = &.{};
    }
};

/// Streaming multi-pattern stop-sequence detector.
/// Holds back the longest suffix that matches a proper prefix of any stop sequence until resolved,
/// emitting all safe non-matching bytes immediately and signaling `matched_stop` on completion.
pub const StopSequenceMatcher = struct {
    allocator: Allocator,
    stops: std.ArrayListUnmanaged([]u8) = .empty,
    pending: std.ArrayListUnmanaged(u8) = .empty,
    matched_stop: ?[]const u8 = null,

    pub fn init(allocator: Allocator, stop_sequences: []const []const u8) Allocator.Error!StopSequenceMatcher {
        var self: StopSequenceMatcher = .{ .allocator = allocator };
        errdefer self.deinit();

        for (stop_sequences) |s| {
            if (s.len == 0) continue;
            const copy = try allocator.dupe(u8, s);
            errdefer allocator.free(copy);
            try self.stops.append(allocator, copy);
        }
        return self;
    }

    pub fn deinit(self: *StopSequenceMatcher) void {
        for (self.stops.items) |s| {
            self.allocator.free(s);
        }
        self.stops.deinit(self.allocator);
        self.pending.deinit(self.allocator);
        self.matched_stop = null;
    }

    pub fn reset(self: *StopSequenceMatcher) void {
        self.pending.clearRetainingCapacity();
        self.matched_stop = null;
    }

    pub fn pendingLen(self: *const StopSequenceMatcher) usize {
        return self.pending.items.len;
    }

    pub fn isStopped(self: *const StopSequenceMatcher) bool {
        return self.matched_stop != null;
    }

    /// Feed incremental decoded text into the matcher.
    /// - If a stop sequence completes, `emit` contains all bytes strictly before the earliest
    ///   stop match, `matched_stop` is set to the matched stop string, and trailing bytes are dropped.
    /// - Otherwise, `emit` contains the maximal safe prefix and any trailing partial stop prefix
    ///   is held internally until subsequent chunks resolve it.
    pub fn checkAndHold(self: *StopSequenceMatcher, text: []const u8) Allocator.Error!CheckResult {
        if (self.matched_stop) |ms| {
            return .{
                .allocator = self.allocator,
                .emit = try self.allocator.alloc(u8, 0),
                .matched_stop = ms,
            };
        }

        const prev_len = self.pending.items.len;
        if (text.len > 0) {
            try self.pending.appendSlice(self.allocator, text);
        }
        errdefer self.pending.items.len = prev_len;

        const buf = self.pending.items;
        if (self.stops.items.len == 0) {
            const all = try self.allocator.dupe(u8, buf);
            self.pending.clearRetainingCapacity();
            return .{
                .allocator = self.allocator,
                .emit = all,
                .matched_stop = null,
            };
        }

        // 1. Check for any completed stop sequence; choose earliest start index
        //    (tie-break: shortest match so streaming causality is preserved).
        var best_start: ?usize = null;
        var best_stop: ?[]const u8 = null;
        for (self.stops.items) |stop| {
            if (std.mem.indexOf(u8, buf, stop)) |pos| {
                if (best_start == null or
                    pos < best_start.? or
                    (pos == best_start.? and stop.len < best_stop.?.len))
                {
                    best_start = pos;
                    best_stop = stop;
                }
            }
        }

        if (best_start) |stop_pos| {
            const safe_prefix = try self.allocator.dupe(u8, buf[0..stop_pos]);
            self.pending.clearRetainingCapacity();
            self.matched_stop = best_stop;
            return .{
                .allocator = self.allocator,
                .emit = safe_prefix,
                .matched_stop = best_stop,
            };
        }

        // 2. No full match yet: compute the longest suffix of `buf` that is a proper prefix
        //    of at least one configured stop sequence.
        var hold_len: usize = 0;
        for (self.stops.items) |stop| {
            if (stop.len <= 1) continue;
            const max_k = @min(buf.len, stop.len - 1);
            var k: usize = max_k;
            while (k > hold_len) : (k -= 1) {
                if (std.mem.endsWith(u8, buf, stop[0..k])) {
                    hold_len = k;
                    break;
                }
            }
        }

        const safe_len = buf.len - hold_len;
        const emit_slice = try self.allocator.dupe(u8, buf[0..safe_len]);

        if (hold_len > 0 and safe_len > 0) {
            std.mem.copyForwards(u8, self.pending.items[0..hold_len], self.pending.items[safe_len..]);
        }
        self.pending.items.len = hold_len;

        return .{
            .allocator = self.allocator,
            .emit = emit_slice,
            .matched_stop = null,
        };
    }

    /// Flush any held partial-prefix bytes on stream end (when no stop sequence matched).
    pub fn flush(self: *StopSequenceMatcher) Allocator.Error![]u8 {
        if (self.matched_stop != null or self.pending.items.len == 0) {
            self.pending.clearRetainingCapacity();
            return self.allocator.alloc(u8, 0);
        }
        const rem = try self.allocator.dupe(u8, self.pending.items);
        self.pending.clearRetainingCapacity();
        return rem;
    }
};

fn writeJsonString(w: *std.Io.Writer, s: []const u8) std.Io.Writer.Error!void {
    try w.writeByte('"');
    for (s) |c| {
        switch (c) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            0x08 => try w.writeAll("\\b"),
            0x0C => try w.writeAll("\\f"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            0x00...0x07, 0x0B, 0x0E...0x1F => try w.print("\\u00{x:0>2}", .{c}),
            else => try w.writeByte(c),
        }
    }
    try w.writeByte('"');
}

/// Format an OpenAI-compatible Server-Sent Events (SSE) chat completion chunk:
/// `data: {"id":...,"object":"chat.completion.chunk","model":...,"choices":[{"index":0,"delta":{"content":...},"finish_reason":...}]}\n\n`
///
/// Uses `std.Io.Writer.Allocating` and RFC 8259 JSON string escaping.
pub fn formatSseDelta(
    allocator: Allocator,
    id: []const u8,
    model: []const u8,
    content: ?[]const u8,
    finish_reason: FinishReason,
) Allocator.Error![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;

    w.writeAll("data: {\"id\":") catch return error.OutOfMemory;
    writeJsonString(w, id) catch return error.OutOfMemory;
    w.writeAll(",\"object\":\"chat.completion.chunk\",\"model\":") catch return error.OutOfMemory;
    writeJsonString(w, model) catch return error.OutOfMemory;
    w.writeAll(",\"choices\":[{\"index\":0,\"delta\":{") catch return error.OutOfMemory;

    if (content) |text| {
        w.writeAll("\"content\":") catch return error.OutOfMemory;
        writeJsonString(w, text) catch return error.OutOfMemory;
    }

    w.writeAll("},\"finish_reason\":") catch return error.OutOfMemory;
    if (finish_reason.toOpenAiString()) |fr_str| {
        writeJsonString(w, fr_str) catch return error.OutOfMemory;
    } else {
        w.writeAll("null") catch return error.OutOfMemory;
    }
    w.writeAll("}]}\n\n") catch return error.OutOfMemory;

    return aw.toOwnedSlice();
}
