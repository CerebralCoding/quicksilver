//! Standalone Zig 0.17.1 build for `quickdevice`.
//!
//! Artifacts:
//! - `zig build`        -> installs `libquickdevice.{dylib,so}`, `libquickdevice.a`, `bin/quickdevice`, and `include/quickdevice.h`
//! - `zig build shared` -> installs `libquickdevice.{dylib,so}` + C header
//! - `zig build static` -> installs `libquickdevice.a` + C header
//! - `zig build cli`    -> installs `bin/quickdevice` CLI
//! - `zig build test`   -> runs full headless CPU unit tests (0 Metal device calls)

const std = @import("std");

pub fn attachMetal(b: *std.Build, mod: *std.Build.Module, target: std.Build.ResolvedTarget) void {
    mod.addIncludePath(b.path("src/c"));
    if (target.result.os.tag == .macos) {
        mod.addCSourceFile(.{
            .file = b.path("src/c/qd_metal.m"),
            .flags = &.{ "-O2", "-fobjc-arc", "-Wall", "-Wextra" },
        });
        mod.linkFramework("Metal", .{});
        mod.linkFramework("Foundation", .{});
    }
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const qd_mod = b.addModule("quickdevice", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    attachMetal(b, qd_mod, target);

    const shared_lib = b.addLibrary(.{
        .name = "quickdevice",
        .linkage = .dynamic,
        .root_module = qd_mod,
    });
    const static_lib = b.addLibrary(.{
        .name = "quickdevice",
        .linkage = .static,
        .root_module = qd_mod,
    });

    const cli_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quickdevice", .module = qd_mod }},
    });
    const cli_exe = b.addExecutable(.{
        .name = "quickdevice",
        .root_module = cli_mod,
    });

    const install_shared = b.addInstallArtifact(shared_lib, .{});
    const install_static = b.addInstallArtifact(static_lib, .{});
    const install_cli = b.addInstallArtifact(cli_exe, .{});
    const install_header = b.addInstallFile(b.path("include/quickdevice.h"), "include/quickdevice.h");

    b.getInstallStep().dependOn(&install_shared.step);
    b.getInstallStep().dependOn(&install_static.step);
    b.getInstallStep().dependOn(&install_cli.step);
    b.getInstallStep().dependOn(&install_header.step);

    const shared_step = b.step("shared", "Build and install libquickdevice shared library and C header");
    shared_step.dependOn(&install_shared.step);
    shared_step.dependOn(&install_header.step);

    const static_step = b.step("static", "Build and install libquickdevice static library and C header");
    static_step.dependOn(&install_static.step);
    static_step.dependOn(&install_header.step);

    const cli_step = b.step("cli", "Build and install the quickdevice CLI binary");
    cli_step.dependOn(&install_cli.step);

    const unit_tests = b.addTest(.{
        .name = "quickdevice-unit-test",
        .root_module = qd_mod,
    });
    const run_unit_tests = b.addRunArtifact(unit_tests);

    const suite_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quickdevice", .module = qd_mod }},
    });
    const suite_tests = b.addTest(.{
        .name = "quickdevice-test",
        .root_module = suite_mod,
    });
    const run_suite_tests = b.addRunArtifact(suite_tests);

    const test_step = b.step("test", "Run headless CPU unit tests for quickdevice");
    test_step.dependOn(&run_unit_tests.step);
    test_step.dependOn(&run_suite_tests.step);
}
