# Adapting external source trees

[Q4 acceptance](QUICKPACK-EPIC.md#q4--prove-adapters-on-external-projects) covers source installation and separate hardware qualification.

## Choose an overlay

Put the overlay under the consumer's recipes directory. Set the dependency's `adapter` to its relative file path. Run previews from the consumer directory without `--write` to leave the upstream tree unchanged.

```sh
qpk adapt upstream --name mlx_serve_primitives --overlay recipes/adapters/mlx-serve-primitives.yaml > preview.yaml
```

- [Metal primitives](../recipes/adapters/mlx-serve-primitives.yaml) keeps the repository root for attribution and exposes src as source metadata. Use this pattern for header trees, loose Zig files or other projects without a package manifest. Explicit raw_asset suppresses inferred commands and libraries even when a developer Makefile exists. Explicit entrypoints or consumer build overrides can still request execution.
- [RDNA4](../recipes/adapters/plasm-rdna4.yaml) exposes arch/gfx1201 as source metadata. The pinned tree has a Makefile and lacks a root CMakeLists.txt. Keeping the repository root preserves LICENSE.
- Generic overlay or omitted kind retains marker inference. A device recipe belongs in the device selection flow. Passing one as an adapter is rejected.

## Reproduce the source checks

Use Bash, shasum and a prebuilt qpk on PATH or set QPK to its absolute path. The default harness generates MIT fixtures, including a project with no build manifest. It compares previews, installed manifests, lockfiles, notices and file hashes across two installs in each of two clean workspaces. It also checks replacement patch hashes, changed patch rejection and unchanged sources.

```sh
QPK_KEEP_EVIDENCE=1 scripts/test-adapters.sh
```

## Verified commit metadata

The [pinned consumer manifest](../recipes/adapters/pinned-example.yaml) uses these GitHub commit and tree records.

| Target | Commit | Source directory |
|---|---|---|
| RDNA4 | [ROCm/plasm 0a5e0404a11459947e997007fc6a9b57749ad80d](https://github.com/ROCm/plasm/commit/0a5e0404a11459947e997007fc6a9b57749ad80d) | [arch/gfx1201](https://github.com/ROCm/plasm/tree/0a5e0404a11459947e997007fc6a9b57749ad80d/arch/gfx1201) |
| Metal | [ddalcu/mlx-serve f988e354617dee7682d27f78a4eb4d4155428f89](https://github.com/ddalcu/mlx-serve/commit/f988e354617dee7682d27f78a4eb4d4155428f89) | [src](https://github.com/ddalcu/mlx-serve/tree/f988e354617dee7682d27f78a4eb4d4155428f89/src) |

For approved local repositories containing these commits, checkout mode exports committed files with git archive, excluding working tree edits and submodule contents. It uses local path dependencies and records revision.txt separately from the path lock. Synthetic patches only apply to synthetic fixtures.

```sh
export QPK_KEEP_EVIDENCE=1
scripts/test-adapters.sh --checkout rdna4 "$PLASM_DIR"
scripts/test-adapters.sh --checkout metal "$MLX_SERVE_DIR"
scripts/test-adapters.sh --pin > external-example.yaml
```

Use the generated manifest as quickpack.yaml in a fresh consumer alongside recipes/adapters. To override both revisions, supply two full lowercase SHAs to --pin in plasm then mlx-serve order. Overrides receive syntax checks only. The shipped rdna4-gfx1201.yaml override selects the same pinned source tree. When using a custom revision, update the recipe too or omit it so the recipe cannot override that choice.

For CI, run `bash scripts/test-adapters.sh` after building qpk. The default path compares --pin output against the checked-in example and uses synthetic sources without GitHub credentials. All harness installs request --no-build. Preserve the printed evidence directories. Record actual hardware, toolchain, compiled library hashes, exported symbols and execution results separately before claiming runtime support.

## Source selection and measured replay

For Git, GitHub and local path sources, `files` is a list of literal root-relative paths. Directories retain their internal layout. Do not combine this list with `subdir`. Missing paths, overlaps, traversal and symlinked roots are rejected. Quickpack preserves root license and notice files and scans the entire installed selection. The adapter's include path only describes the consumer include root.

On eigen-mac512-1 both revisions above passed two clean workspaces with two installs each. Each replay compared the synthesized manifest, lock, notices and complete inventory. A direct GitHub installation for each target also passed verification and offline replay.

| Target | Selection | Inventory entries | Installed SHA-256 |
| --- | --- | ---: | --- |
| RDNA4 | arch/gfx1201 | 292 | `46f9a706cf3dca30045be6beccbf01646496b1f266a076b67ca187e4855528c1` |
| Metal | src/mlx, src/kernels | 246 | `2b8522b3119537482cc4644afc6e22448f931c8208e0163f0db78d33affa8dd8` |

The inventory checks above operate on source packages. Hardware checks run separately.

## Execute an installed Metal primitive

On a Metal-capable Apple Silicon verification host with the macOS 15 SDK or newer, use a local Git repository containing the pinned mlx-serve revision. Build qpk first and run the following from the repository root.

```sh
RUN_METAL_GPU=1 QPK_KEEP_EVIDENCE=1 bash scripts/test-adapters.sh --checkout metal "$MLX_SERVE_DIR"
```

This verifies the reinstalled package and checks the SHA-256 of the installed SwiGLU body before compiling it into a minimal Metal kernel. The CPU reference uses the same half-precision sigmoid table and rounds after each multiplication. The probe checks every output and the unused end of the buffer. The evidence directory contains `metal two/metal-result.txt` alongside the manifest, lock, notices and inventories.

At the pinned revision on eigen-mac512-1 (Apple M5 Ultra), all 2,035 results matched bit-for-bit. Reassociating the two multiplications changed 592 reference results. All 13 guard elements were unchanged and package verification passed after dispatch. This checks one primitive and its operation order. It does not validate the entire model or the upstream runtime.

## Override a kernel from another repository

```yaml
recipe:
  name: alternate-attention
target:
  endpoint: metal
overrides:
  kernels:
    attention:
      source: github
      repo: example/alternative-kernels
      tag: v1.0.0
      files: [src/attention]
```

Use your repository and a published tag. Choose one selector. `tag` resolves an exact Git tag, `rev` specifies a Git revision and `version` selects a SemVer range. Verify the planned repository with `qpk recipe inspect alternate.yaml --endpoint metal`. Run `qpk install --recipe alternate.yaml --endpoint metal` and inspect the commit in quickpack.lock. Repeat the same options for offline or frozen replay. Later matching recipes take precedence. The source manifest stays unchanged.

## QuickMetal installation

On Apple Silicon with Zig 0.17.1 and Xcode available, start in an empty directory with qpk on PATH.

```sh
qpk init consumer
qpk add backend:metal
qpk resolve quickmetal --endpoint metal
# Review the selected source and build command before granting permission.
qpk approve quickmetal --endpoint metal
qpk install --endpoint metal --allow-builds
qpk verify
qpk install --endpoint metal --allow-builds --offline
```

The shorthand selects [Quicksilver 19ced5e](https://github.com/quicksilver-ai/quicksilver/commit/19ced5edd7dd655f4aa33b7bbeadd1a8863790a9) and keeps the root Zig build, Metal shader precompiler, runtime, headers, MLX notices and QuickMetal package. An explicit revision must provide this layout and license metadata. The loader copy at `.quickpack/backends/libquickmetal.dylib` is checked against the locked package during verification, offline replay and rollback.

In the Quicksilver root, use `qpk install quickmetal --endpoint metal`, then approve and run `qpk install quickmetal --endpoint metal --allow-builds` to build only this backend. The offline command above checks a complete consumer project.

Run `bash scripts/test-qpk-metal.sh` from the checkout after building qpk to exercise both installation paths. The consumer probe dispatches a kernel through the installed plugin, removes the backend, rolls back and repeats the dispatch. An optional first argument names a Git mirror containing the pinned commit.
