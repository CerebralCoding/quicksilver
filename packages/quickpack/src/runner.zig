//! npm-style `scripts:` runner for `quickpack` (`qpk run <script> [-- args...]`).
//!
//! Automatically executes optional `pre<script>` and `post<script>` hooks and injects:
//! - `QUICKPACK_ROOT=<cwd>/.quickpack`
//! - `QUICKSILVER_BACKEND_PATH=<cwd>/.quickpack/backends[:existing]`
//! - `QUICKSILVER_PLUGIN_PATH=<cwd>/.quickpack/plugins[:existing]`
//! - `QUICKSILVER_HOME=<toolchain_dir>`
//! - `QPK_ENDPOINT=<active_endpoint>`
//! - `PATH=<cwd>/.quickpack/bin:<toolchain_dir>/bin:$PATH`
//! - `QPK_<KIND>_<UPPER_NAME>=<cwd>/.quickpack/<kind>/<name>` for every declared dependency
//! - `QPK_ENTRY_<UPPER_NAME>_LIB` and `QPK_ENTRY_<UPPER_NAME>_SYMBOL` for every installed dependency with a resolvable entrypoint!

const std = @import("std");
const manifest = @import("manifest.zig");
const runtime_mod = @import("runtime.zig");

const Allocator = std.mem.Allocator;

fn toEnvIdent(allocator: Allocator, name: []const u8) ![]u8 {
    const out = try allocator.alloc(u8, name.len);
    for (name, 0..) |c, i| {
        out[i] = if (std.ascii.isAlphanumeric(c)) std.ascii.toUpper(c) else '_';
    }
    return out;
}

fn runShellCommand(
    allocator: Allocator,
    io: std.Io,
    cmd: []const u8,
    extra_args: []const []const u8,
    env_map: *const std.process.Environ.Map,
) !u8 {
    var full_cmd: std.ArrayListUnmanaged(u8) = .empty;
    defer full_cmd.deinit(allocator);
    try full_cmd.appendSlice(allocator, cmd);
    for (extra_args) |arg| {
        try full_cmd.appendSlice(allocator, " '");
        for (arg) |ch| {
            if (ch == '\'') {
                try full_cmd.appendSlice(allocator, "'\\''");
            } else {
                try full_cmd.append(allocator, ch);
            }
        }
        try full_cmd.append(allocator, '\'');
    }

    var child = try std.process.spawn(io, .{
        .argv = &.{ "/bin/sh", "-c", full_cmd.items },
        .environ_map = env_map,
        .stdin = .inherit,
        .stdout = .inherit,
        .stderr = .inherit,
    });
    const term = try child.wait(io);
    return switch (term) {
        .exited => |code| code,
        else => 1,
    };
}

/// Runs `script_name` from `m.scripts` (with `pre<script_name>` and `post<script_name>` hooks).
pub fn runScript(
    allocator: Allocator,
    io: std.Io,
    base_env: *const std.process.Environ.Map,
    m: *const manifest.Manifest,
    script_name: []const u8,
    extra_args: []const []const u8,
) !u8 {
    return runScriptWithOverrides(allocator, io, base_env, m, script_name, extra_args, null, null, null, null);
}

/// Runs `script_name` with optional external device recipe `env:` and `settings:` (`QPK_SETTING_<KEY>`)
/// plus optional explicit endpoint/device overrides injected into the child process environment.
pub fn runScriptWithOverrides(
    allocator: Allocator,
    io: std.Io,
    base_env: *const std.process.Environ.Map,
    m: *const manifest.Manifest,
    script_name: []const u8,
    extra_args: []const []const u8,
    explicit_endpoint: ?[]const u8,
    explicit_device: ?[]const u8,
    recipe_env: ?*const std.StringArrayHashMapUnmanaged([]u8),
    recipe_settings: ?*const std.StringArrayHashMapUnmanaged([]u8),
) !u8 {
    const main_cmd = m.findScript(script_name) orelse return error.ScriptNotFound;

    var env = try base_env.clone(allocator);
    defer env.deinit();

    const cwd_path = try std.process.currentPathAlloc(io, allocator);
    defer allocator.free(cwd_path);

    const qp_root = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ cwd_path, manifest.STORE_DIR });
    defer allocator.free(qp_root);
    try env.put("QUICKPACK_ROOT", qp_root);

    const plugin_dir = try std.fmt.allocPrint(allocator, "{s}/plugins", .{qp_root});
    defer allocator.free(plugin_dir);
    if (env.get("QUICKSILVER_PLUGIN_PATH")) |prev| {
        const merged = try std.fmt.allocPrint(allocator, "{s}:{s}", .{ plugin_dir, prev });
        defer allocator.free(merged);
        try env.put("QUICKSILVER_PLUGIN_PATH", merged);
    } else {
        try env.put("QUICKSILVER_PLUGIN_PATH", plugin_dir);
    }

    const backend_dir = try std.fmt.allocPrint(allocator, "{s}/backends", .{qp_root});
    defer allocator.free(backend_dir);
    if (env.get("QUICKSILVER_BACKEND_PATH")) |prev| {
        const merged = try std.fmt.allocPrint(allocator, "{s}:{s}", .{ backend_dir, prev });
        defer allocator.free(merged);
        try env.put("QUICKSILVER_BACKEND_PATH", merged);
    } else {
        try env.put("QUICKSILVER_BACKEND_PATH", backend_dir);
    }

    const active_rt = runtime_mod.activeRuntimeDir(allocator) catch null;
    defer if (active_rt) |r| allocator.free(r);
    if (active_rt) |rt| {
        try env.put("QUICKSILVER_HOME", rt);
    }

    const local_bin = try std.fmt.allocPrint(allocator, "{s}/bin", .{qp_root});
    defer allocator.free(local_bin);
    const old_path = env.get("PATH") orelse "/usr/bin:/bin";
    const new_path = if (active_rt) |rt|
        try std.fmt.allocPrint(allocator, "{s}:{s}/bin:{s}", .{ local_bin, rt, old_path })
    else
        try std.fmt.allocPrint(allocator, "{s}:{s}", .{ local_bin, old_path });
    defer allocator.free(new_path);
    try env.put("PATH", new_path);

    const active_endpoint = manifest.detectActiveEndpointAlloc(allocator, explicit_endpoint, &env) catch
        try allocator.dupe(u8, manifest.defaultHostEndpoint());
    defer allocator.free(active_endpoint);
    try env.put("QPK_ENDPOINT", active_endpoint);
    if (explicit_device) |dev| {
        if (dev.len > 0) try env.put("QPK_DEVICE", dev);
    }

    // Export external recipe `env:` and `settings:` (`QPK_SETTING_<UPPER_KEY>`).
    if (recipe_env) |rmap| {
        var eit = rmap.iterator();
        while (eit.next()) |kv| {
            try env.put(kv.key_ptr.*, kv.value_ptr.*);
        }
    }
    if (recipe_settings) |smap| {
        var sit = smap.iterator();
        while (sit.next()) |kv| {
            const up = try toEnvIdent(allocator, kv.key_ptr.*);
            defer allocator.free(up);
            const skey = try std.fmt.allocPrint(allocator, "QPK_SETTING_{s}", .{up});
            defer allocator.free(skey);
            try env.put(skey, kv.value_ptr.*);
        }
    }

    for (m.deps.items) |*d| {
        const up = try toEnvIdent(allocator, d.name);
        defer allocator.free(up);
        const key = try std.fmt.allocPrint(allocator, "{s}{s}", .{ d.kind.envPrefix(), up });
        defer allocator.free(key);
        const rel = try d.installRelPath(allocator);
        defer allocator.free(rel);
        const abs = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ cwd_path, rel });
        defer allocator.free(abs);
        try env.put(key, abs);

        if (manifest.loadDepEntrypoint(allocator, io, d, rel, active_endpoint) catch null) |ep_val| {
            var ep = ep_val;
            defer ep.deinit(allocator);
            const lib_key = try std.fmt.allocPrint(allocator, "QPK_ENTRY_{s}_LIB", .{up});
            defer allocator.free(lib_key);
            const lib_abs = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ abs, ep.library });
            defer allocator.free(lib_abs);
            try env.put(lib_key, lib_abs);

            const sym_key = try std.fmt.allocPrint(allocator, "QPK_ENTRY_{s}_SYMBOL", .{up});
            defer allocator.free(sym_key);
            try env.put(sym_key, ep.symbol);
        }
    }

    // Run optional `pre<script>` hook.
    const pre_name = try std.fmt.allocPrint(allocator, "pre{s}", .{script_name});
    defer allocator.free(pre_name);
    if (m.findScript(pre_name)) |pre_cmd| {
        std.debug.print("qpk> [{s}] {s}\n", .{ pre_name, pre_cmd });
        const pre_rc = try runShellCommand(allocator, io, pre_cmd, &.{}, &env);
        if (pre_rc != 0) return pre_rc;
    }

    std.debug.print("qpk> [{s}] {s}\n", .{ script_name, main_cmd });
    const rc = try runShellCommand(allocator, io, main_cmd, extra_args, &env);
    if (rc != 0) return rc;

    // Run optional `post<script>` hook.
    const post_name = try std.fmt.allocPrint(allocator, "post{s}", .{script_name});
    defer allocator.free(post_name);
    if (m.findScript(post_name)) |post_cmd| {
        std.debug.print("qpk> [{s}] {s}\n", .{ post_name, post_cmd });
        const post_rc = try runShellCommand(allocator, io, post_cmd, &.{}, &env);
        if (post_rc != 0) return post_rc;
    }

    return 0;
}
