//! Standalone Zig 0.17.1 build for `quickengine` (zero `mlx-serve-kit`, zero `libmlx`).
//!
//! Artifacts:
//! - `zig build`        -> installs `libquickengine.{dylib,so}`, `libquickengine.a`, and `include/quickengine.h`
//! - `zig build shared` -> installs `libquickengine.{dylib,so}` + header
//! - `zig build static` -> installs `libquickengine.a` + header
//! - `zig build test`   -> runs full headless CPU unit + mock `QsModelVtable` end-to-end tests

const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const qe_mod = b.addModule("quickengine", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });

    const shared_lib = b.addLibrary(.{
        .name = "quickengine",
        .linkage = .dynamic,
        .root_module = qe_mod,
    });
    const static_lib = b.addLibrary(.{
        .name = "quickengine",
        .linkage = .static,
        .root_module = qe_mod,
    });

    const install_shared = b.addInstallArtifact(shared_lib, .{});
    const install_static = b.addInstallArtifact(static_lib, .{});
    const install_header = b.addInstallFile(b.path("include/quickengine.h"), "include/quickengine.h");

    b.getInstallStep().dependOn(&install_shared.step);
    b.getInstallStep().dependOn(&install_static.step);
    b.getInstallStep().dependOn(&install_header.step);

    const shared_step = b.step("shared", "Build and install libquickengine shared library and C header");
    shared_step.dependOn(&install_shared.step);
    shared_step.dependOn(&install_header.step);

    const static_step = b.step("static", "Build and install libquickengine static library and C header");
    static_step.dependOn(&install_static.step);
    static_step.dependOn(&install_header.step);

    const unit_tests = b.addTest(.{
        .name = "quickengine-unit-test",
        .root_module = qe_mod,
    });
    const run_unit_tests = b.addRunArtifact(unit_tests);

    const e2e_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quickengine", .module = qe_mod }},
    });
    const e2e_tests = b.addTest(.{
        .name = "quickengine-e2e-test",
        .root_module = e2e_mod,
    });
    const run_e2e_tests = b.addRunArtifact(e2e_tests);

    const test_step = b.step("test", "Run headless CPU unit and end-to-end contract tests for quickengine");
    test_step.dependOn(&run_unit_tests.step);
    test_step.dependOn(&run_e2e_tests.step);
}
