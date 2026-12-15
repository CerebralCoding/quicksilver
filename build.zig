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

    // Companion serving packages: `quickdraft` (tree drafting/speculative verify),
    // `quickbatch` (continuous batching + radix prefix KV cache), and `quickquant` (27-format quant suite).
    const qd_mod = b.addModule("quickdraft", .{
        .root_source_file = b.path("packages/quickdraft/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quicksilver", .module = qs_mod }},
    });
    const qb_mod = b.addModule("quickbatch", .{
        .root_source_file = b.path("packages/quickbatch/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quicksilver", .module = qs_mod }},
    });
    const qq_mod = b.addModule("quickquant", .{
        .root_source_file = b.path("packages/quickquant/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quicksilver", .module = qs_mod }},
    });
    const qst_mod = b.addModule("quickstream", .{
        .root_source_file = b.path("packages/quickstream/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quicksilver", .module = qs_mod }},
    });

    // Headless unit tests (never call MTLCreateSystemDefaultDevice): core + quickdraft + quickbatch + quickquant + quickpack.
    const test_step = b.step("test", "Run headless CPU unit tests for quicksilver, quickdraft, quickbatch, quickquant, and quickpack");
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

    const qd_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickdraft/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quickdraft", .module = qd_mod }},
    });
    const qd_tests = b.addTest(.{
        .name = "quickdraft-test",
        .root_module = qd_test_mod,
    });
    test_step.dependOn(&b.addRunArtifact(qd_tests).step);

    const qb_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickbatch/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quickbatch", .module = qb_mod }},
    });
    const qb_tests = b.addTest(.{
        .name = "quickbatch-test",
        .root_module = qb_test_mod,
    });
    test_step.dependOn(&b.addRunArtifact(qb_tests).step);

    const qq_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickquant/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickquant", .module = qq_mod },
        },
    });
    const qq_tests = b.addTest(.{
        .name = "quickquant-test",
        .root_module = qq_test_mod,
    });
    test_step.dependOn(&b.addRunArtifact(qq_tests).step);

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

    const qst_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickstream/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quickstream", .module = qst_mod }},
    });
    const qst_tests = b.addTest(.{
        .name = "quickstream-test",
        .root_module = qst_test_mod,
    });
    test_step.dependOn(&b.addRunArtifact(qst_tests).step);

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
    qpk_mod.addAnonymousImport("quickpack_skill", .{
        .root_source_file = b.path("packages/quickpack/skills/quickpack/SKILL.md"),
    });
    const qpk_exe = b.addExecutable(.{
        .name = "qpk",
        .root_module = qpk_mod,
    });
    const qpk_step = b.step("qpk", "Build the Quickpack (`qpk`) package manager & script runner CLI");
    qpk_step.dependOn(&b.addInstallArtifact(qpk_exe, .{}).step);

    // Quickquant (`qquant`) CLI binary (`zig build qquant` -> `zig-out/bin/qquant`).
    const qquant_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickquant/src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickquant", .module = qq_mod },
        },
    });
    const qquant_exe = b.addExecutable(.{
        .name = "qquant",
        .root_module = qquant_mod,
    });
    const qquant_step = b.step("qquant", "Build the Quickquant (`qquant`) quantization & conversion CLI");
    qquant_step.dependOn(&b.addInstallArtifact(qquant_exe, .{}).step);

    // Modular Dynamic GPU Backend Extensions (`zig build backends` or `zig build quick<metal|cuda|rdna4|hip>`).
    // Each builds a standalone shared library (`libquick<name>.{dylib,so}`) installed by `qpk`
    // into `.quickpack/backends/` and dynamically discovered via `QUICKSILVER_BACKEND_PATH`.
    const backends_step = b.step("backends", "Build all 4 modular GPU backend extensions (quickmetal, quickcuda, quickrdna4, quickhip)");
    const backend_specs = [_]struct {
        cli: []const u8,
        lib_name: []const u8,
        src: []const u8,
        desc: []const u8,
    }{
        .{
            .cli = "quickmetal",
            .lib_name = "quickmetal",
            .src = "packages/backends/quickmetal/src/plugin.zig",
            .desc = "Build the standalone Apple Metal + NAX backend extension (libquickmetal)",
        },
        .{
            .cli = "quickcuda",
            .lib_name = "quickcuda",
            .src = "packages/backends/quickcuda/src/plugin.zig",
            .desc = "Build the standalone NVIDIA CUDA backend extension (libquickcuda)",
        },
        .{
            .cli = "quickrdna4",
            .lib_name = "quickrdna4",
            .src = "packages/backends/quickrdna4/src/plugin.zig",
            .desc = "Build the standalone Direct AMD RDNA 4 (GFX12) HSA-AQL backend extension (libquickrdna4)",
        },
        .{
            .cli = "quickhip",
            .lib_name = "quickhip",
            .src = "packages/backends/quickhip/src/plugin.zig",
            .desc = "Build the standalone AMD ROCm/HIP backend extension (libquickhip)",
        },
    };
    for (backend_specs) |spec| {
        const bmod = b.createModule(.{
            .root_source_file = b.path(spec.src),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{.{ .name = "quicksilver", .module = qs_mod }},
        });
        const blib = b.addLibrary(.{
            .name = spec.lib_name,
            .linkage = .dynamic,
            .root_module = bmod,
        });
        const binstall = b.addInstallArtifact(blib, .{});
        const bstep = b.step(spec.cli, spec.desc);
        bstep.dependOn(&binstall.step);
        backends_step.dependOn(&binstall.step);
    }
}
