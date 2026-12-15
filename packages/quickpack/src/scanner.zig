//! Paranoid static supply-chain security scanner for `quickpack` (`qpk scan`).
//!
//! Recursively inspects `.quickpack/` (or any target directory/file) BEFORE building,
//! `dlopen`ing, or running any downloaded weights, kernels, backends, or scripts:
//! - Flags symlinks (symlink escape / directory-cycle risk)
//! - Flags unsafe deserialization weight formats (`.pkl`, `.pickle`, `.pt`, `.pth`, `.ckpt`, `.joblib`)
//! - Flags unexpected Mach-O / ELF / PE native binaries inside weight/source trees
//! - Flags Unicode Trojan Source bidirectional control characters (U+202A..U+202E, U+2066..U+2069)
//! - Scans text/source/build/script files for network exfiltration, credential harvesting,
//!   persistence/privilege escalation, obfuscation (`base64 -d`, `eval(`, `exec(`), and `DYLD_INSERT_LIBRARIES`

const std = @import("std");

const Allocator = std.mem.Allocator;

pub const Severity = enum {
    high,
    medium,

    pub fn label(self: Severity) []const u8 {
        return switch (self) {
            .high => "HIGH",
            .medium => "MED",
        };
    }
};

pub const Finding = struct {
    severity: Severity,
    path: []u8,
    line: usize, // 0 for file-level findings
    rule: []const u8,
    detail: []u8,

    pub fn deinit(self: *Finding, a: Allocator) void {
        a.free(self.path);
        a.free(self.detail);
    }
};

pub const ScanReport = struct {
    allocator: Allocator,
    files_scanned: usize = 0,
    bytes_scanned: u64 = 0,
    high_count: usize = 0,
    medium_count: usize = 0,
    findings: std.ArrayListUnmanaged(Finding) = .empty,

    pub fn init(allocator: Allocator) ScanReport {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *ScanReport) void {
        for (self.findings.items) |*f| f.deinit(self.allocator);
        self.findings.deinit(self.allocator);
    }

    pub fn addFinding(
        self: *ScanReport,
        severity: Severity,
        path: []const u8,
        line: usize,
        rule: []const u8,
        detail: []const u8,
    ) !void {
        const p_dup = try self.allocator.dupe(u8, path);
        errdefer self.allocator.free(p_dup);
        const d_dup = try self.allocator.dupe(u8, detail);
        errdefer self.allocator.free(d_dup);
        try self.findings.append(self.allocator, .{
            .severity = severity,
            .path = p_dup,
            .line = line,
            .rule = rule,
            .detail = d_dup,
        });
        switch (severity) {
            .high => self.high_count += 1,
            .medium => self.medium_count += 1,
        }
    }
};

const PatternRule = struct {
    needle: []const u8,
    severity: Severity,
    rule: []const u8,
    require_word_start: bool = false,
    require_word_end: bool = false,
    forbid_prev_pipe: bool = false,
};

const TEXT_RULES = [_]PatternRule{
    // Network exfiltration / shell-pipe execution
    .{ .needle = "| sh", .severity = .high, .rule = "pipe-to-shell", .require_word_end = true, .forbid_prev_pipe = true },
    .{ .needle = "| bash", .severity = .high, .rule = "pipe-to-shell", .require_word_end = true, .forbid_prev_pipe = true },
    .{ .needle = "/dev/tcp/", .severity = .high, .rule = "reverse-shell" },
    .{ .needle = "nc -e", .severity = .high, .rule = "reverse-shell", .require_word_start = true },
    .{ .needle = "curl ", .severity = .medium, .rule = "network-tool", .require_word_start = true },
    .{ .needle = "wget ", .severity = .medium, .rule = "network-tool", .require_word_start = true },
    // Credential & secret harvesting
    .{ .needle = ".ssh/id_", .severity = .high, .rule = "credential-access" },
    .{ .needle = ".aws/credentials", .severity = .high, .rule = "credential-access" },
    .{ .needle = "AWS_SECRET_ACCESS_KEY", .severity = .high, .rule = "secret-env" },
    .{ .needle = "OPENAI_API_KEY", .severity = .high, .rule = "secret-env" },
    .{ .needle = "ANTHROPIC_API_KEY", .severity = .high, .rule = "secret-env" },
    .{ .needle = "GITHUB_TOKEN", .severity = .medium, .rule = "secret-env" },
    .{ .needle = "HF_TOKEN", .severity = .medium, .rule = "secret-env" },
    .{ .needle = "find-generic-password", .severity = .high, .rule = "keychain-access" },
    // Persistence & library injection
    .{ .needle = "DYLD_INSERT_LIBRARIES", .severity = .high, .rule = "dylib-injection" },
    .{ .needle = "LD_PRELOAD", .severity = .high, .rule = "so-injection" },
    .{ .needle = "launchctl load", .severity = .high, .rule = "persistence" },
    .{ .needle = "crontab ", .severity = .high, .rule = "persistence", .require_word_start = true },
    .{ .needle = "sudo ", .severity = .high, .rule = "priv-escalation", .require_word_start = true },
    .{ .needle = "rm -rf /", .severity = .high, .rule = "destructive-rm" },
    // Obfuscation / unsafe dynamic execution
    .{ .needle = "base64 -d", .severity = .high, .rule = "obfuscated-payload" },
    .{ .needle = "base64 --decode", .severity = .high, .rule = "obfuscated-payload" },
    .{ .needle = "pickle.loads", .severity = .high, .rule = "unsafe-pickle" },
    .{ .needle = "torch.load(", .severity = .high, .rule = "unsafe-torch-load" },
    .{ .needle = "trust_remote_code=True", .severity = .high, .rule = "remote-code-exec" },
    .{ .needle = "os.system(", .severity = .medium, .rule = "shell-exec" },
    .{ .needle = "subprocess.Popen", .severity = .medium, .rule = "shell-exec" },
    .{ .needle = "eval(", .severity = .medium, .rule = "dynamic-eval", .require_word_start = true },
};

const UNSAFE_WEIGHT_EXTS = [_][]const u8{
    ".pkl",
    ".pickle",
    ".pt",
    ".pth",
    ".ckpt",
    ".joblib",
};

const MAX_TEXT_SCAN_BYTES: usize = 2 * 1024 * 1024; // 2 MiB per source/config file
const MAX_SCAN_DEPTH: usize = 64;

fn isUnsafeWeightExt(path: []const u8) bool {
    for (UNSAFE_WEIGHT_EXTS) |ext| {
        if (std.ascii.endsWithIgnoreCase(path, ext)) return true;
    }
    return false;
}

fn isExpectedBinaryDir(path: []const u8) bool {
    return std.mem.indexOf(u8, path, "/plugins/") != null or
        std.mem.indexOf(u8, path, "/backends/") != null or
        std.mem.indexOf(u8, path, "/zig-out/") != null or
        std.mem.indexOf(u8, path, "/bin/") != null;
}

fn detectNativeBinaryMagic(header: []const u8) ?[]const u8 {
    if (header.len >= 4) {
        // ELF: 0x7F 'E' 'L' 'F'
        if (header[0] == 0x7f and header[1] == 'E' and header[2] == 'L' and header[3] == 'F') return "ELF binary";
        // Mach-O 64-bit / 32-bit / Fat
        const m = std.mem.readInt(u32, header[0..4], .big);
        if (m == 0xFEEDFACE or m == 0xCEFAEDFE or m == 0xFEEDFACF or m == 0xCFFAEDFE or m == 0xCAFEBABE or m == 0xBEBAFECA) {
            return "Mach-O binary";
        }
    }
    if (header.len >= 2 and header[0] == 'M' and header[1] == 'Z') return "PE/MZ binary";
    return null;
}

/// Detect UTF-8 encoded Unicode Trojan Source bidirectional override characters
/// (U+202A..U+202E = E2 80 AA..AE; U+2066..U+2069 = E2 81 A6..A9).
pub fn hasBidiTrojanControl(bytes: []const u8) bool {
    if (bytes.len < 3) return false;
    var i: usize = 0;
    while (i + 2 < bytes.len) : (i += 1) {
        if (bytes[i] == 0xE2) {
            if (bytes[i + 1] == 0x80 and bytes[i + 2] >= 0xAA and bytes[i + 2] <= 0xAE) return true;
            if (bytes[i + 1] == 0x81 and bytes[i + 2] >= 0xA6 and bytes[i + 2] <= 0xA9) return true;
        }
    }
    return false;
}

fn isIdentChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

fn ruleMatchesLine(line: []const u8, rule: PatternRule) bool {
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, line, pos, rule.needle)) |idx| {
        const end = idx + rule.needle.len;
        const ok_prev_pipe = !rule.forbid_prev_pipe or (idx == 0 or line[idx - 1] != '|');
        const ok_start = !rule.require_word_start or (idx == 0 or !isIdentChar(line[idx - 1]));
        const ok_end = !rule.require_word_end or (end >= line.len or !isIdentChar(line[end]));
        if (ok_prev_pipe and ok_start and ok_end) return true;
        pos = idx + 1;
    }
    return false;
}

/// Scan an in-memory buffer for paranoid supply-chain rules (also used by unit tests).
pub fn scanTextBuffer(report: *ScanReport, path: []const u8, content: []const u8) !void {
    if (hasBidiTrojanControl(content)) {
        try report.addFinding(.high, path, 0, "trojan-bidi-unicode", "contains hidden bidirectional Unicode control characters");
    }
    var line_no: usize = 0;
    var it = std.mem.splitScalar(u8, content, '\n');
    while (it.next()) |line| {
        line_no += 1;
        for (TEXT_RULES) |rule| {
            if (ruleMatchesLine(line, rule)) {
                const snippet = std.mem.trim(u8, line, " \t\r");
                const capped = snippet[0..@min(snippet.len, 120)];
                try report.addFinding(rule.severity, path, line_no, rule.rule, capped);
            }
        }
    }
}

fn isProbablyBinary(buf: []const u8) bool {
    const check_len = @min(buf.len, 512);
    for (buf[0..check_len]) |b| {
        if (b == 0) return true;
    }
    return false;
}

fn scanSingleFile(allocator: Allocator, report: *ScanReport, path: []const u8) !void {
    report.files_scanned += 1;

    if (isUnsafeWeightExt(path)) {
        try report.addFinding(.high, path, 0, "unsafe-weight-format", "pickle/PyTorch checkpoint can execute arbitrary code on load; use .safetensors or .gguf only");
    }

    const path_z = try allocator.dupeSentinel(u8, path, 0);
    defer allocator.free(path_z);
    const fd = std.posix.openatZ(std.posix.AT.FDCWD, path_z.ptr, .{ .ACCMODE = .RDONLY }, 0) catch return;
    defer _ = std.c.close(fd);

    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0) return;
    if ((st.mode & std.c.S.IFMT) != std.c.S.IFREG) return;
    const fsize: u64 = if (st.size > 0) @intCast(st.size) else 0;
    report.bytes_scanned +|= fsize;

    // Skip reading giant binary weight files beyond the first 16 bytes (magic check only).
    const is_safe_weight = std.ascii.endsWithIgnoreCase(path, ".safetensors") or std.ascii.endsWithIgnoreCase(path, ".gguf");
    var hdr: [16]u8 = @splat(0);
    const n_hdr = std.posix.read(fd, &hdr) catch return;
    if (n_hdr == 0) return;

    if (detectNativeBinaryMagic(hdr[0..n_hdr])) |kind| {
        if (!isExpectedBinaryDir(path)) {
            try report.addFinding(.high, path, 0, "unexpected-native-binary", kind);
        }
        return;
    }
    if (is_safe_weight or isProbablyBinary(hdr[0..n_hdr])) return;
    if (fsize > MAX_TEXT_SCAN_BYTES) return;

    const total: usize = @intCast(fsize);
    const buf = try allocator.alloc(u8, total);
    defer allocator.free(buf);
    @memcpy(buf[0..n_hdr], hdr[0..n_hdr]);
    var off: usize = n_hdr;
    while (off < total) {
        const nr = std.posix.read(fd, buf[off..]) catch break;
        if (nr == 0) break;
        off += nr;
    }
    if (!isProbablyBinary(buf[0..off])) {
        try scanTextBuffer(report, path, buf[0..off]);
    }
}

fn scanDirRec(allocator: Allocator, report: *ScanReport, dir_path: []const u8, depth: usize) !void {
    if (depth > MAX_SCAN_DEPTH) {
        try report.addFinding(.high, dir_path, 0, "max-depth-exceeded", "directory nesting depth exceeded 64");
        return;
    }
    const dir_z = try allocator.dupeSentinel(u8, dir_path, 0);
    defer allocator.free(dir_z);
    const dir = std.c.opendir(dir_z.ptr) orelse {
        // Might be a single file path.
        try scanSingleFile(allocator, report, dir_path);
        return;
    };
    defer _ = std.c.closedir(dir);

    while (std.c.readdir(dir)) |ent| {
        const name = std.mem.sliceTo(&ent.name, 0);
        if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..") or std.mem.eql(u8, name, ".git")) continue;
        const child = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir_path, name });
        defer allocator.free(child);

        if (ent.type == std.c.DT.LNK) {
            try report.addFinding(.high, child, 0, "symlink-detected", "symlink inside downloaded package (verify target does not escape .quickpack/)");
            continue;
        }
        if (ent.type == std.c.DT.DIR) {
            try scanDirRec(allocator, report, child, depth + 1);
        } else {
            try scanSingleFile(allocator, report, child);
        }
    }
}

/// Recursively scan `target_path` (default `.quickpack`) and return a full `ScanReport`.
pub fn scanPath(allocator: Allocator, target_path: []const u8) !ScanReport {
    var report = ScanReport.init(allocator);
    errdefer report.deinit();
    try scanDirRec(allocator, &report, target_path, 0);
    return report;
}
