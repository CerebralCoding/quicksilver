//! Quicksilver — Standalone Zig + Public Apple Metal GPU Compute Runtime.
//!
//! Zero dependency on MLX or mlx-serve. Links only public Apple `<Metal/Metal.h>` and
//! `<Foundation/Foundation.h>` frameworks on macOS.
//!
//! Targets:
//! - `quicksilver` module (exported for consumers like `qwen4_hint8`, `turbonax`, or standalone engines)
//! - `zig build test`: headless CPU unit tests (0 Metal device calls — safe on headless CI)
//! - `zig build gpu-test`: live Apple Silicon Metal + NAX (Metal 4.0 MPP) GPU verification suite
//! - `zig build gpu-test-build`: builds `zig-out/bin/quicksilver-gpu-test` without running it

const std = @import("std");

pub fn attachMetal(b: *std.Build, mod: *std.Build.Module, target: std.Build.ResolvedTarget) void {
    mod.addIncludePath(b.path("src/c"));
    if (target.result.os.tag == .macos) {
        mod.addCSourceFile(.{
            .file = b.path("src/c/qs_metal.m"),
            .flags = &.{ "-O2", "-fobjc-arc", "-Wall", "-Wextra" },
        });
        mod.linkFramework("Metal", .{});
        mod.linkFramework("Foundation", .{});
    }
}

pub fn createModule(
    b: *std.Build,
    dep: *std.Build.Dependency,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
) *std.Build.Module {
    const mod = b.createModule(.{
        .root_source_file = dep.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    mod.addIncludePath(dep.path("src/c"));
    if (target.result.os.tag == .macos) {
        mod.addCSourceFile(.{
            .file = dep.path("src/c/qs_metal.m"),
            .flags = &.{ "-O2", "-fobjc-arc", "-Wall", "-Wextra" },
        });
        mod.linkFramework("Metal", .{});
        mod.linkFramework("Foundation", .{});
    }
    return mod;
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const qs_mod = b.addModule("quicksilver", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    attachMetal(b, qs_mod, target);

    // Companion LLM serving helper library (`quicklib`: tree drafting, radix KV cache, continuous batching).
    const ql_mod = b.addModule("quicklib", .{
        .root_source_file = b.path("packages/quicklib/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quicksilver", .module = qs_mod }},
    });

    // Headless unit tests (never call MTLCreateSystemDefaultDevice): core + quicklib + quickpack.
    const test_step = b.step("test", "Run headless CPU unit tests for quicksilver, quicklib, and quickpack");
    const cpu_test_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quicksilver", .module = qs_mod }},
    });
    const cpu_tests = b.addTest(.{
        .name = "quicksilver-test",
        .root_module = cpu_test_mod,
    });
    test_step.dependOn(&b.addRunArtifact(cpu_tests).step);

    const ql_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quicklib/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quicklib", .module = ql_mod }},
    });
    const ql_tests = b.addTest(.{
        .name = "quicklib-test",
        .root_module = ql_test_mod,
    });
    test_step.dependOn(&b.addRunArtifact(ql_tests).step);

    const qpk_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickpack/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const qpk_tests = b.addTest(.{
        .name = "quickpack-test",
        .root_module = qpk_test_mod,
    });
    test_step.dependOn(&b.addRunArtifact(qpk_tests).step);

    // Remote Apple Silicon GPU verification suite (Metal + Metal 4.0 NAX MPP).
    const gpu_test_mod = b.createModule(.{
        .root_source_file = b.path("src/gpu_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quicksilver", .module = qs_mod }},
    });
    const gpu_tests = b.addTest(.{
        .name = "quicksilver-gpu-test",
        .root_module = gpu_test_mod,
    });
    const gpu_build_step = b.step("gpu-test-build", "Build the Apple Silicon Metal GPU test binary");
    const install_gpu = b.addInstallArtifact(gpu_tests, .{});
    gpu_build_step.dependOn(&install_gpu.step);

    const gpu_step = b.step("gpu-test", "Run live Apple Silicon Metal + NAX GPU verification tests");
    gpu_step.dependOn(&b.addRunArtifact(gpu_tests).step);

    // Optional standalone C ABI library (`zig build lib [-Dexport-mlx-abi=true]`).
    const export_mlx_abi = b.option(bool, "export-mlx-abi", "Export drop-in mlx_* C ABI symbols alongside qs_ext_* (default false)") orelse false;
    const opts = b.addOptions();
    opts.addOption(bool, "export_mlx_abi", export_mlx_abi);

    const c_abi_mod = b.createModule(.{
        .root_source_file = b.path("src/mlx_compat/c_abi.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "build_options", .module = opts.createModule() },
        },
    });
    const lib = b.addLibrary(.{
        .name = "quicksilver",
        .linkage = .dynamic,
        .root_module = c_abi_mod,
    });
    const lib_step = b.step("lib", "Build libquicksilver.dylib (C ABI: qs_ext_* + optional drop-in mlx_*)");
    lib_step.dependOn(&b.addInstallArtifact(lib, .{}).step);

    // Quickpack (`qpk`) CLI binary (`zig build qpk` -> `zig-out/bin/qpk`).
    const qpk_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickpack/src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const qpk_exe = b.addExecutable(.{
        .name = "qpk",
        .root_module = qpk_mod,
    });
    const qpk_step = b.step("qpk", "Build the Quickpack (`qpk`) package manager & script runner CLI");
    qpk_step.dependOn(&b.addInstallArtifact(qpk_exe, .{}).step);
}
