//! Zero-copy GGUF v2 & v3 binary reader (`mmap` / buffer) and GGUF v3 writer for `quick-quant`.
//!
//! Implements the exact llama.cpp GGUF binary specification:
//! - Magic `0x46554747` (`"GGUF"` little-endian), versions 2 & 3
//! - All 13 GGUF metadata value types (including arbitrary-depth arrays & `general.alignment`)
//! - Exact GGML tensor type IDs (`f32`..`q8_k`, `bf16`) with `QuantFormat` conversion
//! - Overflow-checked tensor shape/byte-length and payload bounds validation
//! - Exact alignment padding (default 32 bytes) between header and tensor payloads and between tensors

const std = @import("std");
const formats = @import("formats.zig");

const Allocator = std.mem.Allocator;

pub const GGUF_MAGIC: u32 = 0x46554747; // "GGUF" little-endian
pub const GGUF_VERSION_MIN: u32 = 2;
pub const GGUF_VERSION_MAX: u32 = 3;
pub const GGUF_DEFAULT_ALIGNMENT: u32 = 32;
pub const MAX_GGUF_DIMS: usize = 4;
pub const MAX_ARRAY_DEPTH: u8 = 8;
pub const HEADER_BYTES: usize = 24;

pub const GgufError = error{
    InvalidHeader,
    InvalidMagic,
    UnsupportedVersion,
    TruncatedFile,
    InvalidMetadataType,
    InvalidMetadata,
    InvalidAlignment,
    InvalidTensorDims,
    InvalidTensorShape,
    InvalidTensorType,
    InvalidTensorBounds,
    TensorSizeMismatch,
    DuplicateKey,
    DuplicateTensor,
    MaxNestingDepthExceeded,
    Overflow,
    OpenFailed,
    StatFailed,
    NotRegularFile,
    MmapFailed,
    OutOfMemory,
};

/// Exact GGUF metadata value type IDs (GGUF v2/v3 spec).
pub const GgufType = enum(u32) {
    uint8 = 0,
    int8 = 1,
    uint16 = 2,
    int16 = 3,
    uint32 = 4,
    int32 = 5,
    float32 = 6,
    bool_ = 7,
    string = 8,
    array = 9,
    uint64 = 10,
    int64 = 11,
    float64 = 12,
};

/// Exact llama.cpp GGML tensor type IDs.
pub const GgmlType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q4_1 = 3,
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q8_1 = 9,
    q2_k = 10,
    q3_k = 11,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    q8_k = 15,
    bf16 = 30,

    /// Number of elements per quantization block along `dims[0]`.
    pub fn blockSize(self: GgmlType) usize {
        return switch (self) {
            .f32, .f16, .bf16 => 1,
            .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q8_1 => 32,
            .q2_k, .q3_k, .q4_k, .q5_k, .q6_k, .q8_k => 256,
        };
    }

    /// Serialized byte size per quantization block.
    pub fn blockBytes(self: GgmlType) usize {
        return switch (self) {
            .f32 => 4,
            .f16, .bf16 => 2,
            .q4_0 => 18,
            .q4_1 => 20,
            .q5_0 => 22,
            .q5_1 => 24,
            .q8_0 => 34,
            .q8_1 => 36,
            .q2_k => 84,
            .q3_k => 110,
            .q4_k => 144,
            .q5_k => 176,
            .q6_k => 210,
            .q8_k => 292,
        };
    }

    /// Convert to `quick-quant`'s `QuantFormat` if supported.
    pub fn toQuantFormat(self: GgmlType) ?formats.QuantFormat {
        return switch (self) {
            .f16 => .fp16,
            .bf16 => .bf16,
            .q4_0 => .gguf_q4_0,
            .q8_0 => .gguf_q8_0,
            .q2_k => .gguf_q2_k,
            .q3_k => .gguf_q3_k,
            .q4_k => .gguf_q4_k,
            .q5_k => .gguf_q5_k,
            .q6_k => .gguf_q6_k,
            .f32, .q4_1, .q5_0, .q5_1, .q8_1, .q8_k => null,
        };
    }

    /// Convert from `quick-quant`'s `QuantFormat` if representable in GGUF.
    pub fn fromQuantFormat(fmt: formats.QuantFormat) ?GgmlType {
        return switch (fmt) {
            .fp16 => .f16,
            .bf16 => .bf16,
            .gguf_q4_0 => .q4_0,
            .gguf_q8_0 => .q8_0,
            .gguf_q2_k => .q2_k,
            .gguf_q3_k => .q3_k,
            .gguf_q4_k => .q4_k,
            .gguf_q5_k => .q5_k,
            .gguf_q6_k => .q6_k,
            else => null,
        };
    }
};

/// Compute exact serialized byte length for a GGML tensor (`dims[0]` is the innermost block dimension).
pub fn tensorByteLen(ggml_type: GgmlType, dims: []const u64) GgufError!usize {
    if (dims.len == 0 or dims.len > MAX_GGUF_DIMS) return error.InvalidTensorDims;
    const bs: u64 = @intCast(ggml_type.blockSize());
    const bb: u64 = @intCast(ggml_type.blockBytes());
    if (dims[0] % bs != 0) return error.InvalidTensorShape;

    var total_blocks: u64 = dims[0] / bs;
    for (dims[1..]) |dim_v| {
        total_blocks = std.math.mul(u64, total_blocks, dim_v) catch return error.Overflow;
    }
    const bytes_u64 = std.math.mul(u64, total_blocks, bb) catch return error.Overflow;
    return std.math.cast(usize, bytes_u64) orelse return error.Overflow;
}

pub const ArrayInfo = struct {
    elem_type: GgufType,
    len: u64,
    /// Raw encoded array element bytes inside the backing GGUF buffer.
    raw_bytes: []const u8,
};

pub const MetadataValue = union(enum) {
    uint8: u8,
    int8: i8,
    uint16: u16,
    int16: i16,
    uint32: u32,
    int32: i32,
    float32: f32,
    bool_: bool,
    string: []const u8,
    array: ArrayInfo,
    uint64: u64,
    int64: i64,
    float64: f64,
};

pub const TensorInfo = struct {
    name: []const u8,
    n_dims: u32,
    dims: [MAX_GGUF_DIMS]u64 = .{ 0, 0, 0, 0 },
    ggml_type: GgmlType,
    /// Byte offset relative to `GgufFile.data_offset`.
    offset: u64,
    /// Validated serialized byte length of the tensor payload.
    byte_len: usize,

    pub fn shape(self: *const TensorInfo) []const u64 {
        return self.dims[0..self.n_dims];
    }

    pub fn elementCount(self: *const TensorInfo) ?u64 {
        var prod: u64 = 1;
        for (0..self.n_dims) |idx| {
            prod = std.math.mul(u64, prod, self.dims[idx]) catch return null;
        }
        return prod;
    }
};

fn isPowerOfTwo(v: u32) bool {
    return v != 0 and (v & (v - 1)) == 0;
}

fn alignUpUsize(val: usize, alignment: u32) GgufError!usize {
    if (!isPowerOfTwo(alignment)) return error.InvalidAlignment;
    const align_usize: usize = @intCast(alignment);
    const mask = align_usize - 1;
    const bumped = std.math.add(usize, val, mask) catch return error.Overflow;
    return bumped & ~mask;
}

fn alignUpU64(val: u64, alignment: u32) GgufError!u64 {
    if (!isPowerOfTwo(alignment)) return error.InvalidAlignment;
    const align_u64: u64 = @intCast(alignment);
    const mask = align_u64 - 1;
    const bumped = std.math.add(u64, val, mask) catch return error.Overflow;
    return bumped & ~mask;
}

fn fixedScalarSize(gguf_type: GgufType) ?usize {
    return switch (gguf_type) {
        .uint8, .int8, .bool_ => 1,
        .uint16, .int16 => 2,
        .uint32, .int32, .float32 => 4,
        .uint64, .int64, .float64 => 8,
        .string, .array => null,
    };
}

const BinaryReader = struct {
    buf: []const u8,
    pos: usize = 0,

    fn remaining(self: *const BinaryReader) usize {
        return self.buf.len - self.pos;
    }

    fn readBytes(self: *BinaryReader, n: usize) GgufError![]const u8 {
        const end = std.math.add(usize, self.pos, n) catch return error.TruncatedFile;
        if (end > self.buf.len) return error.TruncatedFile;
        const slice = self.buf[self.pos..end];
        self.pos = end;
        return slice;
    }

    fn readInt(self: *BinaryReader, comptime T: type) GgufError!T {
        const bytes = try self.readBytes(@sizeOf(T));
        return std.mem.readInt(T, bytes[0..@sizeOf(T)], .little);
    }

    fn readF32(self: *BinaryReader) GgufError!f32 {
        return @bitCast(try self.readInt(u32));
    }

    fn readF64(self: *BinaryReader) GgufError!f64 {
        return @bitCast(try self.readInt(u64));
    }

    fn readBool(self: *BinaryReader) GgufError!bool {
        const raw = try self.readInt(u8);
        if (raw > 1) return error.InvalidMetadata;
        return raw == 1;
    }

    fn readString(self: *BinaryReader) GgufError![]const u8 {
        const len_u64 = try self.readInt(u64);
        const len_usize = std.math.cast(usize, len_u64) orelse return error.TruncatedFile;
        return self.readBytes(len_usize);
    }
};

fn skipValue(reader: *BinaryReader, val_type: GgufType, depth: u8) GgufError!void {
    if (depth > MAX_ARRAY_DEPTH) return error.MaxNestingDepthExceeded;
    switch (val_type) {
        .uint8, .int8 => _ = try reader.readBytes(1),
        .bool_ => _ = try reader.readBool(),
        .uint16, .int16 => _ = try reader.readBytes(2),
        .uint32, .int32, .float32 => _ = try reader.readBytes(4),
        .uint64, .int64, .float64 => _ = try reader.readBytes(8),
        .string => _ = try reader.readString(),
        .array => {
            const elem_raw = try reader.readInt(u32);
            const elem_type = std.enums.fromInt(GgufType, elem_raw) orelse return error.InvalidMetadataType;
            const arr_len = try reader.readInt(u64);
            try skipArrayElements(reader, elem_type, arr_len, depth + 1);
        },
    }
}

fn skipArrayElements(reader: *BinaryReader, elem_type: GgufType, arr_len: u64, depth: u8) GgufError!void {
    if (depth > MAX_ARRAY_DEPTH) return error.MaxNestingDepthExceeded;
    if (fixedScalarSize(elem_type)) |elem_sz| {
        const count = std.math.cast(usize, arr_len) orelse return error.TruncatedFile;
        const total = std.math.mul(usize, count, elem_sz) catch return error.TruncatedFile;
        const raw = try reader.readBytes(total);
        if (elem_type == .bool_) {
            for (raw) |b| {
                if (b > 1) return error.InvalidMetadata;
            }
        }
        return;
    }
    // Variable-length element (string >= 8B header, nested array >= 12B header).
    const min_elem_bytes: usize = if (elem_type == .string) 8 else 12;
    if (arr_len > reader.remaining() / min_elem_bytes) return error.TruncatedFile;
    const count: usize = @intCast(arr_len);
    for (0..count) |_| {
        try skipValue(reader, elem_type, depth);
    }
}

fn parseValue(reader: *BinaryReader, val_type: GgufType) GgufError!MetadataValue {
    return switch (val_type) {
        .uint8 => .{ .uint8 = try reader.readInt(u8) },
        .int8 => .{ .int8 = try reader.readInt(i8) },
        .uint16 => .{ .uint16 = try reader.readInt(u16) },
        .int16 => .{ .int16 = try reader.readInt(i16) },
        .uint32 => .{ .uint32 = try reader.readInt(u32) },
        .int32 => .{ .int32 = try reader.readInt(i32) },
        .float32 => .{ .float32 = try reader.readF32() },
        .bool_ => .{ .bool_ = try reader.readBool() },
        .string => .{ .string = try reader.readString() },
        .uint64 => .{ .uint64 = try reader.readInt(u64) },
        .int64 => .{ .int64 = try reader.readInt(i64) },
        .float64 => .{ .float64 = try reader.readF64() },
        .array => {
            const elem_raw = try reader.readInt(u32);
            const elem_type = std.enums.fromInt(GgufType, elem_raw) orelse return error.InvalidMetadataType;
            const arr_len = try reader.readInt(u64);
            const start = reader.pos;
            try skipArrayElements(reader, elem_type, arr_len, 1);
            return .{ .array = .{
                .elem_type = elem_type,
                .len = arr_len,
                .raw_bytes = reader.buf[start..reader.pos],
            } };
        },
    };
}

/// Zero-copy parsed GGUF v2/v3 file (either `mmap`-backed via `open` or buffer-backed via `parseBuffer`).
pub const GgufFile = struct {
    allocator: Allocator,
    buf: []const u8,
    mapped: ?[]align(std.heap.page_size_min) const u8 = null,
    version: u32 = 0,
    alignment: u32 = GGUF_DEFAULT_ALIGNMENT,
    data_offset: usize = 0,
    metadata: std.StringHashMapUnmanaged(MetadataValue) = .empty,
    tensors: std.StringHashMapUnmanaged(TensorInfo) = .empty,

    /// Parse a GGUF v2 or v3 binary image from an in-memory or `mmap`ped byte slice.
    pub fn parseBuffer(allocator: Allocator, buf: []const u8) GgufError!GgufFile {
        if (buf.len < HEADER_BYTES) return error.InvalidHeader;

        var reader: BinaryReader = .{ .buf = buf };
        const magic = try reader.readInt(u32);
        if (magic != GGUF_MAGIC) return error.InvalidMagic;

        const version = try reader.readInt(u32);
        if (version < GGUF_VERSION_MIN or version > GGUF_VERSION_MAX) return error.UnsupportedVersion;

        const tensor_count_u64 = try reader.readInt(u64);
        const kv_count_u64 = try reader.readInt(u64);

        // Quick feasibility checks before looping/allocating.
        if (kv_count_u64 > reader.remaining() / 12) return error.TruncatedFile;
        if (tensor_count_u64 > reader.remaining() / 24) return error.TruncatedFile;
        const tensor_count: usize = @intCast(tensor_count_u64);
        const kv_count: usize = @intCast(kv_count_u64);

        var self: GgufFile = .{
            .allocator = allocator,
            .buf = buf,
            .version = version,
        };
        errdefer self.deinitMapsOnly();

        if (kv_count > 0) {
            const kv_cap = std.math.cast(u32, kv_count) orelse return error.Overflow;
            self.metadata.ensureTotalCapacity(allocator, kv_cap) catch return error.OutOfMemory;
        }
        if (tensor_count > 0) {
            const tensor_cap = std.math.cast(u32, tensor_count) orelse return error.Overflow;
            self.tensors.ensureTotalCapacity(allocator, tensor_cap) catch return error.OutOfMemory;
        }

        // 1. Parse metadata KV table.
        for (0..kv_count) |_| {
            const key = try reader.readString();
            const val_type_raw = try reader.readInt(u32);
            const val_type = std.enums.fromInt(GgufType, val_type_raw) orelse return error.InvalidMetadataType;
            const val = try parseValue(&reader, val_type);

            if (std.mem.eql(u8, key, "general.alignment")) {
                switch (val) {
                    .uint32 => |a| {
                        if (!isPowerOfTwo(a)) return error.InvalidAlignment;
                        self.alignment = a;
                    },
                    else => return error.InvalidAlignment,
                }
            }

            if (self.metadata.contains(key)) return error.DuplicateKey;
            self.metadata.put(allocator, key, val) catch return error.OutOfMemory;
        }

        // 2. Parse tensor info table.
        for (0..tensor_count) |_| {
            const name = try reader.readString();
            const n_dims = try reader.readInt(u32);
            if (n_dims == 0 or n_dims > MAX_GGUF_DIMS) return error.InvalidTensorDims;

            var dims: [MAX_GGUF_DIMS]u64 = .{ 0, 0, 0, 0 };
            for (0..n_dims) |d_idx| {
                dims[d_idx] = try reader.readInt(u64);
            }

            const ggml_raw = try reader.readInt(u32);
            const ggml_type = std.enums.fromInt(GgmlType, ggml_raw) orelse return error.InvalidTensorType;
            const offset = try reader.readInt(u64);
            const byte_len = try tensorByteLen(ggml_type, dims[0..n_dims]);

            if (self.tensors.contains(name)) return error.DuplicateTensor;

            const info: TensorInfo = .{
                .name = name,
                .n_dims = n_dims,
                .dims = dims,
                .ggml_type = ggml_type,
                .offset = offset,
                .byte_len = byte_len,
            };
            self.tensors.put(allocator, name, info) catch return error.OutOfMemory;
        }

        // 3. Compute aligned tensor data base offset.
        const aligned_pos = try alignUpUsize(reader.pos, self.alignment);
        if (tensor_count > 0) {
            if (aligned_pos > buf.len) return error.TruncatedFile;
            self.data_offset = aligned_pos;
        } else {
            self.data_offset = if (aligned_pos <= buf.len) aligned_pos else reader.pos;
        }

        // 4. Validate every tensor's payload bounds with overflow-checked arithmetic.
        var t_it = self.tensors.valueIterator();
        while (t_it.next()) |t| {
            const off_usize = std.math.cast(usize, t.offset) orelse return error.InvalidTensorBounds;
            const abs_start = std.math.add(usize, self.data_offset, off_usize) catch return error.InvalidTensorBounds;
            const abs_end = std.math.add(usize, abs_start, t.byte_len) catch return error.InvalidTensorBounds;
            if (abs_end > buf.len) return error.InvalidTensorBounds;
        }

        return self;
    }

    /// Open and zero-copy `mmap(PROT_READ, MAP_PRIVATE)` a `.gguf` file on disk.
    pub fn open(allocator: Allocator, path: []const u8) GgufError!GgufFile {
        const path_z = allocator.dupeSentinel(u8, path, 0) catch return error.OutOfMemory;
        defer allocator.free(path_z);

        const fd = std.posix.openatZ(
            std.posix.AT.FDCWD,
            path_z,
            .{ .ACCMODE = .RDONLY, .CLOEXEC = true },
            0,
        ) catch return error.OpenFailed;
        defer _ = std.c.close(fd);

        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return error.StatFailed;
        // Verify regular file before mmap (directories/pipes return EINVAL).
        if ((st.mode & std.c.S.IFMT) != std.c.S.IFREG) return error.NotRegularFile;
        if (st.size < HEADER_BYTES) return error.InvalidHeader;
        const file_len: usize = std.math.cast(usize, st.size) orelse return error.Overflow;

        const mapped = std.posix.mmap(
            null,
            file_len,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            fd,
            0,
        ) catch return error.MmapFailed;
        errdefer std.posix.munmap(mapped);

        var file = try parseBuffer(allocator, mapped);
        file.mapped = mapped;
        return file;
    }

    fn deinitMapsOnly(self: *GgufFile) void {
        self.metadata.deinit(self.allocator);
        self.tensors.deinit(self.allocator);
        self.metadata = .empty;
        self.tensors = .empty;
    }

    /// Release metadata/tensor maps and `munmap` if opened via `open`.
    pub fn deinit(self: *GgufFile) void {
        self.deinitMapsOnly();
        if (self.mapped) |m| {
            if (m.len > 0) std.posix.munmap(m);
            self.mapped = null;
        }
        self.buf = &.{};
    }

    pub fn tensorCount(self: *const GgufFile) usize {
        return self.tensors.count();
    }

    pub fn metadataCount(self: *const GgufFile) usize {
        return self.metadata.count();
    }

    pub fn getTensor(self: *const GgufFile, name: []const u8) ?TensorInfo {
        return self.tensors.get(name);
    }

    pub fn tensorBytes(self: *const GgufFile, name: []const u8) ?[]const u8 {
        const info = self.tensors.get(name) orelse return null;
        const start = self.data_offset + @as(usize, @intCast(info.offset));
        return self.buf[start .. start + info.byte_len];
    }

    pub fn getMetadata(self: *const GgufFile, key: []const u8) ?MetadataValue {
        return self.metadata.get(key);
    }

    pub fn getMetadataString(self: *const GgufFile, key: []const u8) ?[]const u8 {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .string => |s| s,
            else => null,
        };
    }

    pub fn getMetadataU32(self: *const GgufFile, key: []const u8) ?u32 {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .uint32 => |v| v,
            else => null,
        };
    }

    pub fn getMetadataU64(self: *const GgufFile, key: []const u8) ?u64 {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .uint64 => |v| v,
            else => null,
        };
    }

    pub fn getMetadataI32(self: *const GgufFile, key: []const u8) ?i32 {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .int32 => |v| v,
            else => null,
        };
    }

    pub fn getMetadataF32(self: *const GgufFile, key: []const u8) ?f32 {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .float32 => |v| v,
            else => null,
        };
    }

    pub fn getMetadataBool(self: *const GgufFile, key: []const u8) ?bool {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .bool_ => |v| v,
            else => null,
        };
    }
};

/// Metadata value variants supported by `GgufWriter`.
pub const MetadataEntryValue = union(enum) {
    string: []const u8,
    u32: u32,
    f32: f32,
    bool_: bool,
    u64: u64,
    i32: i32,
    f64: f64,
};

pub const MetadataEntry = struct {
    key: []const u8,
    value: MetadataEntryValue,
};

pub const TensorSpec = struct {
    name: []const u8,
    dims: []const u64,
    ggml_type: GgmlType,
    data: []const u8,
};

const OwnedMetadataEntry = struct {
    key: []u8,
    value: OwnedMetadataValue,

    fn deinit(self: *OwnedMetadataEntry, allocator: Allocator) void {
        allocator.free(self.key);
        switch (self.value) {
            .string => |s| allocator.free(s),
            else => {},
        }
    }
};

const OwnedMetadataValue = union(enum) {
    string: []u8,
    u32: u32,
    f32: f32,
    bool_: bool,
    u64: u64,
    i32: i32,
    f64: f64,
};

const OwnedTensorSpec = struct {
    name: []u8,
    n_dims: u32,
    dims: [MAX_GGUF_DIMS]u64,
    ggml_type: GgmlType,
    data: []const u8,
};

fn writeGgufString(w: *std.Io.Writer, s: []const u8) std.Io.Writer.Error!void {
    try w.writeInt(u64, @intCast(s.len), .little);
    try w.writeAll(s);
}

fn writeOwnedMetadata(w: *std.Io.Writer, entry: OwnedMetadataEntry) std.Io.Writer.Error!void {
    try writeGgufString(w, entry.key);
    switch (entry.value) {
        .string => |s| {
            try w.writeInt(u32, @intFromEnum(GgufType.string), .little);
            try writeGgufString(w, s);
        },
        .u32 => |v| {
            try w.writeInt(u32, @intFromEnum(GgufType.uint32), .little);
            try w.writeInt(u32, v, .little);
        },
        .f32 => |v| {
            try w.writeInt(u32, @intFromEnum(GgufType.float32), .little);
            try w.writeInt(u32, @bitCast(v), .little);
        },
        .bool_ => |v| {
            try w.writeInt(u32, @intFromEnum(GgufType.bool_), .little);
            try w.writeByte(if (v) 1 else 0);
        },
        .u64 => |v| {
            try w.writeInt(u32, @intFromEnum(GgufType.uint64), .little);
            try w.writeInt(u64, v, .little);
        },
        .i32 => |v| {
            try w.writeInt(u32, @intFromEnum(GgufType.int32), .little);
            try w.writeInt(i32, v, .little);
        },
        .f64 => |v| {
            try w.writeInt(u32, @intFromEnum(GgufType.float64), .little);
            try w.writeInt(u64, @bitCast(v), .little);
        },
    }
}

/// Deterministic GGUF v3 binary serializer with exact alignment padding (default 32 bytes).
pub const GgufWriter = struct {
    allocator: Allocator,
    alignment: u32 = GGUF_DEFAULT_ALIGNMENT,
    metadata: std.ArrayListUnmanaged(OwnedMetadataEntry) = .empty,
    tensors: std.ArrayListUnmanaged(OwnedTensorSpec) = .empty,

    pub fn init(allocator: Allocator) GgufWriter {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *GgufWriter) void {
        for (self.metadata.items) |*m| m.deinit(self.allocator);
        self.metadata.deinit(self.allocator);
        for (self.tensors.items) |t| self.allocator.free(t.name);
        self.tensors.deinit(self.allocator);
    }

    pub fn addMetadata(self: *GgufWriter, entry: MetadataEntry) GgufError!void {
        for (self.metadata.items) |existing| {
            if (std.mem.eql(u8, existing.key, entry.key)) return error.DuplicateKey;
        }
        if (std.mem.eql(u8, entry.key, "general.alignment")) {
            switch (entry.value) {
                .u32 => |a| {
                    if (!isPowerOfTwo(a)) return error.InvalidAlignment;
                },
                else => return error.InvalidAlignment,
            }
        }

        const owned_key = self.allocator.dupe(u8, entry.key) catch return error.OutOfMemory;
        errdefer self.allocator.free(owned_key);

        const owned_val: OwnedMetadataValue = switch (entry.value) {
            .string => |s| .{ .string = self.allocator.dupe(u8, s) catch return error.OutOfMemory },
            .u32 => |v| .{ .u32 = v },
            .f32 => |v| .{ .f32 = v },
            .bool_ => |v| .{ .bool_ = v },
            .u64 => |v| .{ .u64 = v },
            .i32 => |v| .{ .i32 = v },
            .f64 => |v| .{ .f64 = v },
        };
        errdefer switch (owned_val) {
            .string => |s| self.allocator.free(s),
            else => {},
        };

        self.metadata.append(self.allocator, .{
            .key = owned_key,
            .value = owned_val,
        }) catch return error.OutOfMemory;
    }

    pub fn addMetadataString(self: *GgufWriter, key: []const u8, val: []const u8) GgufError!void {
        return self.addMetadata(.{ .key = key, .value = .{ .string = val } });
    }

    pub fn addMetadataU32(self: *GgufWriter, key: []const u8, val: u32) GgufError!void {
        return self.addMetadata(.{ .key = key, .value = .{ .u32 = val } });
    }

    pub fn addMetadataF32(self: *GgufWriter, key: []const u8, val: f32) GgufError!void {
        return self.addMetadata(.{ .key = key, .value = .{ .f32 = val } });
    }

    pub fn addMetadataBool(self: *GgufWriter, key: []const u8, val: bool) GgufError!void {
        return self.addMetadata(.{ .key = key, .value = .{ .bool_ = val } });
    }

    pub fn addTensor(self: *GgufWriter, spec: TensorSpec) GgufError!void {
        for (self.tensors.items) |existing| {
            if (std.mem.eql(u8, existing.name, spec.name)) return error.DuplicateTensor;
        }
        const expected = try tensorByteLen(spec.ggml_type, spec.dims);
        if (spec.data.len != expected) return error.TensorSizeMismatch;

        const owned_name = self.allocator.dupe(u8, spec.name) catch return error.OutOfMemory;
        errdefer self.allocator.free(owned_name);

        var dims_copy: [MAX_GGUF_DIMS]u64 = .{ 0, 0, 0, 0 };
        for (spec.dims, 0..) |d_val, idx| {
            dims_copy[idx] = d_val;
        }

        self.tensors.append(self.allocator, .{
            .name = owned_name,
            .n_dims = @intCast(spec.dims.len),
            .dims = dims_copy,
            .ggml_type = spec.ggml_type,
            .data = spec.data,
        }) catch return error.OutOfMemory;
    }

    /// Serialize into a complete, aligned GGUF v3 binary buffer.
    pub fn toBytes(self: *const GgufWriter, allocator: Allocator) ![]u8 {
        var effective_alignment: u32 = self.alignment;
        var has_alignment_kv = false;
        for (self.metadata.items) |m| {
            if (std.mem.eql(u8, m.key, "general.alignment")) {
                has_alignment_kv = true;
                switch (m.value) {
                    .u32 => |a| effective_alignment = a,
                    else => return error.InvalidAlignment,
                }
            }
        }
        if (!isPowerOfTwo(effective_alignment)) return error.InvalidAlignment;

        const emit_auto_alignment = !has_alignment_kv and effective_alignment != GGUF_DEFAULT_ALIGNMENT;
        const kv_count: u64 = @as(u64, @intCast(self.metadata.items.len)) + (if (emit_auto_alignment) @as(u64, 1) else 0);

        // 1. Precompute relative tensor offsets (each aligned to `effective_alignment`).
        const offsets = try allocator.alloc(u64, self.tensors.items.len);
        defer allocator.free(offsets);

        var rel_offset: u64 = 0;
        for (self.tensors.items, 0..) |t, idx| {
            offsets[idx] = rel_offset;
            const padded = try alignUpU64(@intCast(t.data.len), effective_alignment);
            rel_offset = std.math.add(u64, rel_offset, padded) catch return error.Overflow;
        }
        const total_payload_bytes: usize = std.math.cast(usize, rel_offset) orelse return error.Overflow;

        // 2. Serialize header, metadata KVs, and tensor info entries.
        var aw: std.Io.Writer.Allocating = .init(allocator);
        defer aw.deinit();
        const w = &aw.writer;

        try w.writeInt(u32, GGUF_MAGIC, .little);
        try w.writeInt(u32, GGUF_VERSION_MAX, .little);
        try w.writeInt(u64, @intCast(self.tensors.items.len), .little);
        try w.writeInt(u64, kv_count, .little);

        for (self.metadata.items) |m| {
            try writeOwnedMetadata(w, m);
        }
        if (emit_auto_alignment) {
            try writeGgufString(w, "general.alignment");
            try w.writeInt(u32, @intFromEnum(GgufType.uint32), .little);
            try w.writeInt(u32, effective_alignment, .little);
        }

        for (self.tensors.items, 0..) |t, idx| {
            try writeGgufString(w, t.name);
            try w.writeInt(u32, t.n_dims, .little);
            for (0..t.n_dims) |d_idx| {
                try w.writeInt(u64, t.dims[d_idx], .little);
            }
            try w.writeInt(u32, @intFromEnum(t.ggml_type), .little);
            try w.writeInt(u64, offsets[idx], .little);
        }

        // 3. Assemble aligned output buffer with zero padding between header and tensors, and between tensors.
        const header_raw_len = aw.written().len;
        const data_offset = try alignUpUsize(header_raw_len, effective_alignment);
        const total_bytes = std.math.add(usize, data_offset, total_payload_bytes) catch return error.Overflow;

        const out = try allocator.alloc(u8, total_bytes);
        errdefer allocator.free(out);

        @memcpy(out[0..header_raw_len], aw.written());
        @memset(out[header_raw_len..data_offset], 0);

        for (self.tensors.items, 0..) |t, idx| {
            const start = data_offset + @as(usize, @intCast(offsets[idx]));
            const end = start + t.data.len;
            const padded_len = try alignUpUsize(t.data.len, effective_alignment);
            @memcpy(out[start..end], t.data);
            @memset(out[end .. start + padded_len], 0);
        }

        return out;
    }

    /// Serialize and write a GGUF v3 file to disk via `std.Io`.
    pub fn writeToFile(self: *const GgufWriter, allocator: Allocator, io: std.Io, path: []const u8) !void {
        const bytes = try self.toBytes(allocator);
        defer allocator.free(bytes);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bytes });
    }
};
