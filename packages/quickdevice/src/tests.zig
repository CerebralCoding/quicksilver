//! Comprehensive headless CPU unit test suite for `quickdevice`.
//!
//! Runs 100% on CPU (0 Metal device calls — safe on headless CI):
//! - YAML parsing (comments, block/flow lists, nested `overrides`, `device:` wrapper, errors)
//! - Deterministic YAML round-trip & RFC 8259 JSON emission
//! - Declared-over-probed overlay merging (`ProfileOverlay` + `mergeDeclared`)
//! - Hardware fixtures (Apple M5 Ultra 512 GB, AMD RX 9070 XT `gfx1201`, NVIDIA B200 `sm_100`)
//! - Linux `/proc/cpuinfo`, `/proc/meminfo`, and AMD KFD topology parsers
//! - Deterministic `TargetSpec` matching, glob/feature/tag/VRAM/core predicates, and specificity ranking
//! - Pinned C11 ABI struct layout guards and full FFI lifecycle

const std = @import("std");
const qd = @import("quickdevice");

const testing = std.testing;

const M5_ULTRA_YAML =
    \\# Host hardware profile for qualification-host-1
    \\schema_version: 1
    \\name: qualification-host-1
    \\device_id: apple-m5-ultra-80c
    \\chip: "Apple M5 Ultra"
    \\vendor: apple
    \\arch: arm64
    \\os: macos
    \\gpu_family: apple10
    \\endpoints: [metal, metal4, cpu]
    \\gpu_cores: 80
    \\cpu_cores: 32
    \\vram_gb: 512
    \\unified_memory: true
    \\memory_bandwidth_gbs: 1228
    \\shared_mem_kb: 32
    \\max_threads_per_group: 1024
    \\driver_version: "Metal 4.0"
    \\os_version: "26.0"
    \\features:
    \\  - metal4
    \\  - nax_int8
    \\  - nax_bf16
    \\  - bf16
    \\  - int8
    \\  - flash_attn
    \\tags:
    \\  - qualification-host
    \\  - studio
    \\  - headless
    \\  - quant-hint8
    \\overrides:
    \\  QWEN4_TILE_M: "64"
    \\  QUICKSILVER_ENDPOINT: metal
    \\
;

const RDNA4_YAML =
    \\schema_version: 1
    \\name: amd-rx-9070-xt-rdna4
    \\device_id: amd-rx-9070-xt-rdna4
    \\chip: "AMD Radeon RX 9070 XT"
    \\vendor: amd
    \\arch: x86_64
    \\os: linux
    \\gpu_family: gfx1201
    \\endpoints:
    \\  - rdna4
    \\  - hip
    \\  - cpu
    \\gpu_cores: 64
    \\cpu_cores: 16
    \\vram_gb: 16
    \\unified_memory: false
    \\memory_bandwidth_gbs: 640
    \\shared_mem_kb: 64
    \\max_threads_per_group: 1024
    \\driver_version: "ROCm 6.4"
    \\os_version: "6.14.0"
    \\features: [rdna4, wmma_bf16, wmma_fp8, fp8, bf16, int8, wave32, flash_attn]
    \\tags: [workstation, rdna4-dev]
    \\overrides: {}
    \\
;

const CUDA_SM100_YAML =
    \\device:
    \\  schema_version: 1
    \\  name: nvidia-b200
    \\  device_id: nvidia-b200
    \\  chip: "NVIDIA B200"
    \\  vendor: nvidia
    \\  arch: x86_64
    \\  os: linux
    \\  gpu_family: sm_100
    \\  endpoints: [cuda, cpu]
    \\  gpu_cores: 148
    \\  cpu_cores: 64
    \\  vram_gb: 192
    \\  unified_memory: false
    \\  memory_bandwidth_gbs: 8000
    \\  shared_mem_kb: 228
    \\  max_threads_per_group: 1024
    \\  driver_version: "570.86"
    \\  os_version: "6.8.0"
    \\  features: [fp4, fp8, bf16, int8, tma, tensor_cores, flash_attn]
    \\  tags: [datacenter, blackwell]
    \\  overrides:
    \\    CUDA_LAUNCH_BLOCKING: "0"
    \\
;

test "quickdevice.yaml: parse, clone, predicates, JSON, and byte-identical YAML round-trip" {
    const alloc = testing.allocator;

    var p = try qd.parseProfileYaml(alloc, M5_ULTRA_YAML);
    defer p.deinit(alloc);

    try testing.expectEqual(@as(u32, 1), p.schema_version);
    try testing.expectEqualStrings("qualification-host-1", p.name);
    try testing.expectEqualStrings("apple-m5-ultra-80c", p.device_id);
    try testing.expectEqualStrings("Apple M5 Ultra", p.chip);
    try testing.expectEqual(qd.Vendor.apple, p.vendor);
    try testing.expectEqual(qd.Arch.arm64, p.arch);
    try testing.expectEqual(qd.Os.macos, p.os);
    try testing.expectEqualStrings("apple10", p.gpu_family);
    try testing.expectEqual(@as(u32, 80), p.gpu_cores);
    try testing.expectEqual(@as(u32, 32), p.cpu_cores);
    try testing.expectEqual(@as(u32, 512), p.vram_gb);
    try testing.expect(p.unified_memory);
    try testing.expectEqual(@as(u32, 1228), p.memory_bandwidth_gbs);
    try testing.expectEqual(@as(u32, 32), p.shared_mem_kb);
    try testing.expectEqual(@as(u32, 1024), p.max_threads_per_group);
    try testing.expectEqualStrings("Metal 4.0", p.driver_version);
    try testing.expectEqualStrings("26.0", p.os_version);

    try testing.expect(p.hasEndpoint("metal"));
    try testing.expect(p.hasEndpoint("METAL4"));
    try testing.expect(!p.hasEndpoint("cuda"));

    try testing.expect(p.hasFeature("nax_int8"));
    try testing.expect(p.hasFeature("NAX_BF16"));
    try testing.expect(!p.hasFeature("fp4"));

    try testing.expect(p.hasTag("qualification-host"));
    try testing.expect(p.hasTag("quant-hint8"));
    try testing.expect(!p.hasTag("rdna4-dev"));

    try testing.expectEqualStrings("64", p.getOverride("QWEN4_TILE_M").?);
    try testing.expectEqualStrings("metal", p.getOverride("QUICKSILVER_ENDPOINT").?);

    // Clone independence check.
    var cloned = try p.clone(alloc);
    defer cloned.deinit(alloc);
    try cloned.addTag(alloc, "ephemeral-clone-tag");
    try testing.expect(cloned.hasTag("ephemeral-clone-tag"));
    try testing.expect(!p.hasTag("ephemeral-clone-tag"));

    // Byte-for-byte YAML round-trip stability.
    const y1 = try qd.serializeYaml(alloc, &p);
    defer alloc.free(y1);
    var p2 = try qd.parseProfileYaml(alloc, y1);
    defer p2.deinit(alloc);
    const y2 = try qd.serializeYaml(alloc, &p2);
    defer alloc.free(y2);
    try testing.expectEqualStrings(y1, y2);

    // JSON emission sanity check.
    const json = try qd.toJson(alloc, &p);
    defer alloc.free(json);
    try testing.expect(std.mem.indexOf(u8, json, "\"device_id\": \"apple-m5-ultra-80c\"") != null);
    try testing.expect(std.mem.indexOf(u8, json, "\"unified_memory\": true") != null);
    try testing.expect(std.mem.indexOf(u8, json, "\"QWEN4_TILE_M\": \"64\"") != null);
}

test "quickdevice.yaml: device wrapper, tab rejection, and declared-over-probed merge" {
    const alloc = testing.allocator;

    // Tab indentation must be rejected.
    const bad_tab = "device_id: foo\n\tchip: bar\n";
    try testing.expectError(qd.YamlError.TabInIndentation, qd.parseProfileYaml(alloc, bad_tab));

    // Unterminated string must be rejected.
    const bad_str = "chip: \"unterminated\n";
    try testing.expectError(qd.YamlError.UnterminatedString, qd.parseProfileYaml(alloc, bad_str));

    // Wrapper `device:` works cleanly.
    var b200 = try qd.parseProfileYaml(alloc, CUDA_SM100_YAML);
    defer b200.deinit(alloc);
    try testing.expectEqualStrings("nvidia-b200", b200.device_id);
    try testing.expectEqualStrings("sm_100", b200.gpu_family);
    try testing.expect(b200.hasFeature("fp4"));
    try testing.expectEqualStrings("0", b200.getOverride("CUDA_LAUNCH_BLOCKING").?);

    // Declared overlay merges on top of probed baseline without losing untouched probed fields.
    var probed = try qd.parseProfileYaml(alloc, M5_ULTRA_YAML);
    defer probed.deinit(alloc);

    const overlay_yaml =
        \\# User host declaration in ~/.quickdevice/device.yaml
        \\name: qualification-host-prod
        \\vram_gb: 512
        \\add_features: [custom_kernel_v2]
        \\add_tags: [ci-primary, deterministic]
        \\overrides:
        \\  QWEN4_TILE_M: "128"
        \\  MLX_SERVE_DIAG: prompt-logits-dump
        \\
    ;
    var merged = try qd.mergeDeclaredYaml(alloc, &probed, overlay_yaml);
    defer merged.deinit(alloc);

    // Overridden scalar & override map key:
    try testing.expectEqualStrings("qualification-host-prod", merged.name);
    try testing.expectEqualStrings("128", merged.getOverride("QWEN4_TILE_M").?);
    // Preserved untouched probed fields:
    try testing.expectEqualStrings("apple-m5-ultra-80c", merged.device_id);
    try testing.expectEqual(@as(u32, 80), merged.gpu_cores);
    try testing.expectEqualStrings("metal", merged.getOverride("QUICKSILVER_ENDPOINT").?);
    try testing.expectEqualStrings("prompt-logits-dump", merged.getOverride("MLX_SERVE_DIAG").?);
    // Additive features & tags preserved originals + added new ones:
    try testing.expect(merged.hasFeature("nax_int8"));
    try testing.expect(merged.hasFeature("custom_kernel_v2"));
    try testing.expect(merged.hasTag("qualification-host"));
    try testing.expect(merged.hasTag("ci-primary"));
    try testing.expect(merged.hasTag("deterministic"));
}

test "quickdevice.probe: Linux /proc + AMD KFD RDNA4 parsers, catalog lookup, and headless host probe" {
    const alloc = testing.allocator;

    const cpuinfo_sample =
        \\processor       : 0
        \\model name      : AMD Ryzen 9 9950X 16-Core Processor
        \\processor       : 1
        \\model name      : AMD Ryzen 9 9950X 16-Core Processor
        \\processor       : 2
        \\model name      : AMD Ryzen 9 9950X 16-Core Processor
        \\
    ;
    const cpu = qd.probe.parseProcCpuinfo(cpuinfo_sample);
    try testing.expectEqual(@as(u32, 3), cpu.cpu_cores);
    try testing.expectEqualStrings("AMD Ryzen 9 9950X 16-Core Processor", cpu.model_name);

    const meminfo_sample =
        \\MemTotal:       65802240 kB
        \\MemFree:        40123456 kB
        \\
    ;
    try testing.expectEqual(@as(u32, 63), qd.probe.parseProcMeminfoGb(meminfo_sample));

    const kfd_rdna4_sample =
        \\cpu_cores_count 0
        \\simd_count 256
        \\simd_per_cu 4
        \\lds_size_in_kb 64
        \\wave_front_size 32
        \\gfx_target_version 120001
        \\
    ;
    const kfd = qd.probe.parseKfdProperties(kfd_rdna4_sample);
    try testing.expectEqual(@as(u32, 120001), kfd.gfx_target_version);
    try testing.expectEqual(@as(u32, 64), kfd.computeUnits());
    try testing.expectEqual(@as(u32, 64), kfd.lds_size_in_kb);

    const fam_rdna4 = try qd.probe.gfxTargetVersionToFamilyAlloc(alloc, kfd.gfx_target_version);
    defer alloc.free(fam_rdna4);
    try testing.expectEqualStrings("gfx1201", fam_rdna4);

    const fam_cdna3 = try qd.probe.gfxTargetVersionToFamilyAlloc(alloc, 90402);
    defer alloc.free(fam_cdna3);
    try testing.expectEqualStrings("gfx942", fam_cdna3);

    // Catalog lookup tests across Apple / AMD / NVIDIA.
    const m5u = qd.probe.lookupCatalogByChip("Apple M5 Ultra").?;
    try testing.expectEqualStrings("apple-m5-ultra-80c", m5u.device_id);
    try testing.expectEqualStrings("apple10", m5u.gpu_family);
    try testing.expectEqual(@as(u32, 80), m5u.default_gpu_cores);

    const rx9070xt = qd.probe.lookupCatalogByPci(0x1002, 0x7550).?;
    try testing.expectEqualStrings("amd-rx-9070-xt-rdna4", rx9070xt.device_id);
    try testing.expectEqualStrings("gfx1201", rx9070xt.gpu_family);

    const rtx5090 = qd.probe.lookupCatalogByChip("NVIDIA GeForce RTX 5090").?;
    try testing.expectEqualStrings("nvidia-rtx-5090", rtx5090.device_id);
    try testing.expectEqualStrings("sm_100", rtx5090.gpu_family);

    // Live headless host probe (no Metal GPU call, no overlays).
    var host = try qd.probeHost(alloc, .{ .query_metal = false, .load_overlays = false });
    defer host.deinit(alloc);
    try testing.expectEqual(@as(u32, 1), host.schema_version);
    try testing.expect(host.hasEndpoint("cpu"));
    try testing.expect(host.device_id.len > 0);
}

test "quickdevice.matcher: glob, feature, VRAM, core, endpoint matching and deterministic specificity" {
    const alloc = testing.allocator;

    var m5 = try qd.parseProfileYaml(alloc, M5_ULTRA_YAML);
    defer m5.deinit(alloc);
    var rdna4 = try qd.parseProfileYaml(alloc, RDNA4_YAML);
    defer rdna4.deinit(alloc);
    var b200 = try qd.parseProfileYaml(alloc, CUDA_SM100_YAML);
    defer b200.deinit(alloc);

    // Recipe 1: generic metal fallback
    const recipe_generic =
        \\recipe: generic-metal
        \\target:
        \\  vendor: apple
        \\  endpoint: metal
        \\env:
        \\  QS_PRESET: generic
        \\
    ;
    // Recipe 2: Apple Silicon M5 family glob with NAX + VRAM floor
    const recipe_m5_family =
        \\recipe: apple-m5-nax
        \\target:
        \\  device_id: "apple-m5-*"
        \\  gpu_family: "apple1*"
        \\  endpoints_any: [metal4, metal]
        \\  min_vram_gb: 128
        \\  min_gpu_cores: 40
        \\  unified_memory: true
        \\  required_features: [nax_int8, nax_bf16]
        \\
    ;
    // Recipe 3: Exact M5 Ultra 512 GB studio host with required tag
    const recipe_m5_exact =
        \\recipe: qualification-host-hint8
        \\target:
        \\  device_id: apple-m5-ultra-80c
        \\  chip: "Apple M5 Ultra"
        \\  vendor: apple
        \\  arch: arm64
        \\  os: macos
        \\  gpu_family: apple10
        \\  endpoint: metal4
        \\  min_vram_gb: 512
        \\  max_vram_gb: 1024
        \\  min_gpu_cores: 80
        \\  unified_memory: true
        \\  required_features: [nax_int8, nax_bf16, flash_attn]
        \\  required_tags: [qualification-host, quant-hint8]
        \\
    ;
    // Recipe 4: AMD RDNA 4 gfx1201 recipe
    const recipe_rdna4 =
        \\recipe: rdna4-gfx1201
        \\target:
        \\  vendor: amd
        \\  os: linux
        \\  gpu_family: "gfx120*"
        \\  endpoint: rdna4
        \\  min_vram_gb: 16
        \\  max_vram_gb: 32
        \\  min_gpu_cores: 56
        \\  unified_memory: false
        \\  required_features: [rdna4, wmma_bf16, fp8]
        \\
    ;
    // Recipe 5: NVIDIA Blackwell sm_100 recipe
    const recipe_sm100 =
        \\recipe: cuda-blackwell
        \\target:
        \\  vendor: nvidia
        \\  gpu_family: sm_100
        \\  endpoint: cuda
        \\  min_vram_gb: 80
        \\  required_features: [fp4, fp8, tma]
        \\  required_tags: [datacenter]
        \\
    ;

    var s_generic = try qd.parseTargetSpecFromYaml(alloc, recipe_generic);
    defer s_generic.deinit(alloc);
    var s_m5_fam = try qd.parseTargetSpecFromYaml(alloc, recipe_m5_family);
    defer s_m5_fam.deinit(alloc);
    var s_m5_exact = try qd.parseTargetSpecFromYaml(alloc, recipe_m5_exact);
    defer s_m5_exact.deinit(alloc);
    var s_rdna4 = try qd.parseTargetSpecFromYaml(alloc, recipe_rdna4);
    defer s_rdna4.deinit(alloc);
    var s_sm100 = try qd.parseTargetSpecFromYaml(alloc, recipe_sm100);
    defer s_sm100.deinit(alloc);

    // Specificity ordering on M5 Ultra: exact > m5_family > generic
    const r_gen = qd.match(&m5, &s_generic);
    const r_fam = qd.match(&m5, &s_m5_fam);
    const r_ex = qd.match(&m5, &s_m5_exact);
    try testing.expect(r_gen.matched);
    try testing.expect(r_fam.matched);
    try testing.expect(r_ex.matched);
    try testing.expect(r_ex.specificity_score > r_fam.specificity_score);
    try testing.expect(r_fam.specificity_score > r_gen.specificity_score);

    const all_specs = [_]qd.TargetSpec{ s_generic, s_m5_fam, s_m5_exact, s_rdna4, s_sm100 };
    try testing.expectEqual(@as(?usize, 2), qd.selectBestTarget(&m5, &all_specs));
    try testing.expectEqual(@as(?usize, 3), qd.selectBestTarget(&rdna4, &all_specs));
    try testing.expectEqual(@as(?usize, 4), qd.selectBestTarget(&b200, &all_specs));

    // Detailed mismatch reasons:
    const bad_vram = qd.match(&rdna4, &s_m5_exact);
    try testing.expect(!bad_vram.matched);
    try testing.expectEqualStrings("device_id mismatch", bad_vram.mismatch_reason.?);

    var missing_feat_spec: qd.TargetSpec = .{
        .required_features = &.{"fp4"},
    };
    const r_feat = qd.match(&m5, &missing_feat_spec);
    try testing.expect(!r_feat.matched);
    try testing.expectEqualStrings("missing required feature", r_feat.mismatch_reason.?);
    try testing.expectEqualStrings("fp4", r_feat.mismatch_detail.?);

    var max_vram_spec: qd.TargetSpec = .{
        .max_vram_gb = 64,
    };
    const r_maxv = qd.match(&m5, &max_vram_spec);
    try testing.expect(!r_maxv.matched);
    try testing.expectEqualStrings("vram_gb above max_vram_gb", r_maxv.mismatch_reason.?);

    var tag_spec: qd.TargetSpec = .{
        .required_tags = &.{"nonexistent-tag"},
    };
    const r_tag = qd.match(&rdna4, &tag_spec);
    try testing.expect(!r_tag.matched);
    try testing.expectEqualStrings("missing required tag", r_tag.mismatch_reason.?);
    try testing.expectEqualStrings("nonexistent-tag", r_tag.mismatch_detail.?);
}

test "quickdevice.c_abi: pinned struct layout and full C ABI lifecycle" {
    try testing.expectEqual(@as(u32, 1), qd.c_abi.qs_device_abi_version());
    if (@sizeOf(usize) == 8) {
        try testing.expectEqual(@as(usize, 40), @sizeOf(qd.c_abi.QsDeviceSummary));
        try testing.expectEqual(@as(usize, 32), @sizeOf(qd.c_abi.QsDeviceMatchResult));
    }

    // Load YAML via C ABI.
    const handle = qd.c_abi.qs_device_load_yaml(M5_ULTRA_YAML.ptr, M5_ULTRA_YAML.len).?;
    defer qd.c_abi.qs_device_free(handle);

    // Feature, endpoint, and tag predicates.
    try testing.expectEqual(@as(c_int, 1), qd.c_abi.qs_device_has_feature(handle, "nax_int8", "nax_int8".len));
    try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_has_feature(handle, "fp4", "fp4".len));
    try testing.expectEqual(@as(c_int, 1), qd.c_abi.qs_device_has_endpoint(handle, "metal4", "metal4".len));
    try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_has_endpoint(handle, "rdna4", "rdna4".len));
    try testing.expectEqual(@as(c_int, 1), qd.c_abi.qs_device_has_tag(handle, "qualification-host", "qualification-host".len));

    // Null argument safety.
    try testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_has_feature(null, "nax_int8", 8));
    try testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_has_endpoint(handle, null, 0));

    // Summary POD struct.
    var summary: qd.c_abi.QsDeviceSummary = .{};
    try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_get_summary(handle, &summary));
    try testing.expectEqual(@as(u32, 40), summary.size);
    try testing.expectEqual(@as(u8, @intFromEnum(qd.Vendor.apple)), summary.vendor);
    try testing.expectEqual(@as(u8, @intFromEnum(qd.Arch.arm64)), summary.arch);
    try testing.expectEqual(@as(u8, @intFromEnum(qd.Os.macos)), summary.os);
    try testing.expectEqual(@as(u8, 1), summary.unified_memory);
    try testing.expectEqual(@as(u32, 80), summary.gpu_cores);
    try testing.expectEqual(@as(u32, 512), summary.vram_gb);

    // Serialize YAML & JSON through C ABI.
    var yaml_len: usize = 0;
    const yaml_c = qd.c_abi.qs_device_to_yaml(handle, &yaml_len).?;
    defer qd.c_abi.qs_device_free_string(yaml_c);
    try testing.expect(yaml_len > 0);
    try testing.expect(std.mem.indexOf(u8, yaml_c[0..yaml_len], "device_id: apple-m5-ultra-80c") != null);

    var json_len: usize = 0;
    const json_c = qd.c_abi.qs_device_to_json(handle, &json_len).?;
    defer qd.c_abi.qs_device_free_string(json_c);
    try testing.expect(json_len > 0);
    try testing.expect(std.mem.indexOf(u8, json_c[0..json_len], "\"gpu_family\": \"apple10\"") != null);

    // Match YAML recipe through C ABI (both match and mismatch).
    const ok_recipe =
        \\target:
        \\  device_id: apple-m5-ultra-80c
        \\  endpoint: metal4
        \\  required_features: [nax_int8]
        \\
    ;
    var mres: qd.c_abi.QsDeviceMatchResult = .{};
    try testing.expectEqual(
        @as(c_int, 0),
        qd.c_abi.qs_device_match_yaml(handle, ok_recipe.ptr, ok_recipe.len, &mres),
    );
    try testing.expectEqual(@as(u8, 1), mres.matched);
    try testing.expect(mres.specificity_score >= 1320);
    try testing.expect(mres.mismatch_reason == null);

    const bad_recipe =
        \\target:
        \\  endpoint: cuda
        \\
    ;
    try testing.expectEqual(
        @as(c_int, 0),
        qd.c_abi.qs_device_match_yaml(handle, bad_recipe.ptr, bad_recipe.len, &mres),
    );
    try testing.expectEqual(@as(u8, 0), mres.matched);
    try testing.expect(mres.mismatch_reason != null);
    try testing.expectEqualStrings("endpoint mismatch", mres.mismatch_reason.?[0..mres.mismatch_reason_len]);

    // Headless C ABI probe (NO_METAL | NO_OVERLAY).
    const probed_h = qd.c_abi.qs_device_probe(qd.c_abi.PROBE_NO_METAL | qd.c_abi.PROBE_NO_OVERLAY).?;
    defer qd.c_abi.qs_device_free(probed_h);
    try testing.expectEqual(@as(c_int, 1), qd.c_abi.qs_device_has_endpoint(probed_h, "cpu", 3));
}

test "Q2 replay standalone targets without host probes or catalog fallback" {
    const targets = [_]qd.TargetSpec{
        .{ .vendor = .apple, .os = .macos, .arch = .arm64, .endpoint = "metal", .required_features = &.{"simdgroup_matrix"} },
        .{ .vendor = .apple, .gpu_family = "apple10", .endpoint = "metal", .required_features = &.{ "metal4", "nax_int8", "nax_bf16" } },
        .{ .vendor = .amd, .os = .linux, .endpoint = "rdna4", .gpu_family = "gfx120*", .min_vram_gb = 16, .required_features = &.{"wmma_bf16"} },
    };
    const cases = [_]struct { data: []const u8, best: ?usize }{
        .{ .data = @embedFile("fixtures/apple10.yaml"), .best = 1 },
        .{ .data = @embedFile("fixtures/apple9.yaml"), .best = 0 },
        .{ .data = @embedFile("fixtures/gfx1201.yaml"), .best = 2 },
        .{ .data = @embedFile("fixtures/unknown.yaml"), .best = null },
    };
    for (cases) |case| {
        var p = try qd.parseProfileYaml(testing.allocator, case.data);
        defer p.deinit(testing.allocator);
        try testing.expectEqual(case.best, qd.selectBestTarget(&p, &targets));
        try testing.expect(p.provenance.device_id == .declared);
    }
}

test "Q2 schema and missing observations fail closed" {
    const a = testing.allocator;
    try testing.expectError(error.InvalidValue, qd.parseProfileYaml(a, "schema_version: 2\n"));
    try testing.expectError(error.InvalidValue, qd.parseTargetSpecFromYaml(a, "target:\n  runtime_abii: qs-1\n"));
    var p = try qd.parseProfileYaml(a, @embedFile("fixtures/unknown.yaml"));
    defer p.deinit(a);
    const text = try qd.serializeYaml(a, &p);
    defer a.free(text);
    var replay = try qd.parseProfileYaml(a, text);
    defer replay.deinit(a);
    for ([_]qd.TargetSpec{
        .{ .max_vram_gb = 64 }, .{ .min_gpu_cores = 0 }, .{ .unified_memory = false },
        .{ .endpoint = "*" }, .{ .runtime_abi = "qs-1" }, .{ .min_driver_version = "1" },
    }) |spec| {
        try testing.expect(!qd.match(&replay, &spec).matched);
    }
    var catalog: qd.DeviceProfile = .{};
    defer catalog.deinit(a);
    try qd.probe.applyCatalogEntry(a, &catalog, qd.probe.lookupCatalogByChip("Apple M5 Ultra").?);
    try testing.expect(!catalog.hasFeature("nax_int8"));
    try testing.expect(catalog.vram_gb == 0);
    try testing.expect(catalog.provenance.gpu_family == .catalog);
}

test "Q2 exact ABI, numeric driver floors, rejection details and explicit ties" {
    const a = testing.allocator;
    var p = try qd.parseProfileYaml(a, @embedFile("fixtures/gfx1201.yaml"));
    defer p.deinit(a);
    var spec = try qd.parseTargetSpecFromYaml(a, "target:\n  runtime_abi: qs-1\n  min_driver_version: ROCm 6.9\n  unified_memory: false\n");
    defer spec.deinit(a);
    try testing.expect(qd.match(&p, &spec).matched);
    const wrong = qd.match(&p, &.{ .runtime_abi = "qs-2" });
    try testing.expectEqualStrings("runtime_abi mismatch", wrong.mismatch_reason.?);
    try testing.expectEqualStrings("qs-2", wrong.mismatch_detail.?);
    for ([_][]const u8{ "ROCm 6.11", "CUDA 6.1", "6.x", "6..2" }) |floor| {
        try testing.expect(!qd.match(&p, &.{ .min_driver_version = floor }).matched);
    }
    const os: qd.TargetSpec = .{ .os = .linux };
    const arch: qd.TargetSpec = .{ .arch = .x86_64 };
    try testing.expectEqual(@as(?usize, 0), qd.selectBestTarget(&p, &.{ os, arch }));
    try testing.expectEqual(@as(?usize, 0), qd.selectBestTarget(&p, &.{ arch, os }));
}

test "Q2 overlays keep individual origins and reject conflicting duplicate keys" {
    const a = testing.allocator;
    try testing.expectError(error.InvalidValue, qd.parseProfileYaml(a, "overrides:\n  tile: 32\n  tile: 64\n"));
    var base = try qd.parseProfileYaml(a, "features: [first]\noverrides:\n  tile: 32\n");
    defer base.deinit(a);
    var ov = try qd.parseOverlayYaml(a, "runtime_abi: qs-2\nadd_features: [second]\noverrides:\n  tile: 64\n");
    defer ov.deinit(a);
    var result = try qd.yaml.mergeFrom(a, &base, &ov, .project);
    defer result.deinit(a);
    try testing.expectEqualStrings("64", result.getOverride("tile").?);
    try testing.expectEqualStrings("32", base.getOverride("tile").?);
    try testing.expect(result.overrides[0].origin == .project);
    try testing.expect(result.provenance.runtime_abi == .project);
    const json = try qd.toJson(a, &result);
    defer a.free(json);
    try testing.expect(std.mem.indexOf(u8, json, "\"features\":[\"declared\",\"project\"]") != null);
}

test "Q2 DRM preference is independent of directory enumeration" {
    const vendors = [_]u16{ 0x8086, 0x10de, 0x1002 };
    for ([_][3]u32{ .{ 0, 1, 2 }, .{ 2, 1, 0 }, .{ 2, 0, 1 }, .{ 1, 2, 0 } }) |order| {
        var vendor: u16 = 0;
        var card: u32 = 0;
        for (order) |index| {
            if (qd.probe.preferCard(vendors[index], index, vendor, card)) {
                vendor = vendors[index];
                card = index;
            }
        }
        try testing.expectEqual(@as(u32, 1), card);
    }
}
