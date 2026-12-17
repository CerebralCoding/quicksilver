# Quickpack support and layout

[Roadmap](QUICKPACK-EPIC.md) · [Dependency graph](QUICKPACK-GRAPH.md) · [Patching](QUICKPACK-PATCHES.md) · [Adapters](QUICKPACK-ADAPTERS.md) · [Profiles](../packages/quickdevice/README.md) · [Lean contracts](QUICKPACK-VERIFICATION.md)

## Why keep a flat project store?

| Reference | How dependencies are located | Consequence for native packages |
| --- | --- | --- |
| [npm default](https://docs.npmjs.com/cli/v11/commands/npm-install/#install-strategy) | Hoist shared versions and nest duplicates when required | Physical depth can grow with conflicting versions |
| [pnpm isolated layout](https://pnpm.io/symlinked-node-modules-structure) | Share content through hard links and express the graph with symbolic links | Bounded physical depth with link handling required for copying and archiving |
| [Yarn Plug’n’Play](https://yarnpkg.com/features/pnp) | A loader maps each requester to its dependencies | Explicit selection, but native compilers need a filesystem path |
| [Yarn node-modules mode](https://yarnpkg.com/features/linkers) | Conventional directory tree with hoisting | Broad compatibility with tools expecting that tree |
| Quickpack | Real sibling directories under each project-local package kind. Lock records parent edges. | No loader or dependency symlink forest. Use qpk path for a specific requester's files. |

Flatness applies to package roots. Preserve upstream layouts within each package. Keep `quickpack.yaml` and `quickpack.lock` in source control. Ignore `.quickpack/` and the local rollback directory `.qpk-history/`. Shared nodes are reused within a resolution. Different projects do not share a global content store. A directory layout alone does not isolate untrusted build scripts.

## Support matrix

[Native rehearsal 49725827029](https://github.com/quicksilver-ai/quicksilver/actions/runs/49725827029) tested qpk 0.6.0 and Quickdevice 0.1.0 at CI merge commit `c0796f59068691d12b0af5940b1d2c2f9d710303`. Each host passed binary and source installation, version checks, device probe, frozen and offline replay, and project rollback. The qualification job matched all three archives to their native receipts. These digests identify that rehearsal only. Obtain release trust information independently.

| Target | Acceptance artifact ID | Rehearsal archive SHA-256 |
| --- | --- | --- |
| darwin-arm64 | 16965991820 | `db878822aa8be9653721d9713e0d3303b747ceedad3f66c6bf0ab6d2f3e1c8d8` |
| linux-x86_64 | 16965952114 | `5122928bee5dc076479df568d9d040bd775da584b7bc94b854b687f5ea902ded` |
| linux-arm64 | 16965439011 | `4645ac39dfcd05f8ccd271a710a3beab5af483540d4dd2c062f10bbe27c95b37` |

A release requires matching receipts from the same run, attempt and commit. Rerun all jobs together when repeating qualification. The signing job checks the archives again and records the evidence digests in provenance. CI artifacts expire according to repository retention settings.

The release workflow builds qpk 0.6.0 and Quickdevice 0.1.0 with Zig 0.17.1. The release workflow pins the three distribution hashes. If configured, QPK_ZIG_MAC_ARM64_SHA256, QPK_ZIG_LINUX_X64_SHA256 and QPK_ZIG_LINUX_ARM64_SHA256 must match them. Configure the protected `qpk-release` environment with `QPK_SIGNING_KEY_PEM` and `QPK_RELEASE_PUBLIC_PEM`. The signing job writes canonical `dist/release.pem` from `QPK_RELEASE_PUBLIC_PEM`, verifies its SPKI SHA-256 against the pin in `scripts/install-qpk.sh`, signs `install-qpk.sh` and `release.pem` inside `SHA256SUMS`, verifies `SHA256SUMS.sig` with `openssl dgst -verify`, and publishes both assets with the release. Before cutting the next release tag, update the `qpk-release` environment deployment tag policy from single-tag `qpk-v0.6.0` to the `qpk-v*` pattern (manual repository setting).

### Publisher key verification

Verify `release.pem` independently against the pinned `quicksilver-ai/quicksilver` release public key before trusting release assets:

- Public key SPKI DER SHA-256 (pinned in `scripts/install-qpk.sh`): `7b1855a75b5fce05ee98f6effcc7746973a9a70f287806249dbd0a70ec69d97f`
- Canonical `release.pem` file SHA-256 (matching `SHA256SUMS` and the release asset digest): `6ea72ddc5dfa88e57007b3ec12f7fa9751f3f1d477056748c5b85249824fcf57`

```sh
openssl pkey -pubin -in release.pem -outform DER | shasum -a 256
# Expected: 7b1855a75b5fce05ee98f6effcc7746973a9a70f287806249dbd0a70ec69d97f

shasum -a 256 release.pem
# Expected: 6ea72ddc5dfa88e57007b3ec12f7fa9751f3f1d477056748c5b85249824fcf57

# For releases whose SHA256SUMS includes install-qpk.sh and release.pem, verify the
# signed manifest and installer before running it:
openssl dgst -sha256 -verify release.pem -signature SHA256SUMS.sig SHA256SUMS
grep -E '  (install-qpk\.sh|release\.pem)$' SHA256SUMS | shasum -a 256 -c -

QPK_RELEASE_KEY=./release.pem bash scripts/install-qpk.sh --version 0.6.0
```

`scripts/install-qpk.sh` checks the SPKI DER SHA-256 of `QPK_RELEASE_KEY` (or `~/.config/qpk/release.pem`) against the pinned fingerprint before verifying `SHA256SUMS.sig`, and verifies `release.pem` in `SHA256SUMS` when present. `QPK_RELEASE_KEY_SHA256` overrides the pinned fingerprint only for offline `--release-dir` staging rehearsals. Use `QPK_INSTALL_DIR` to override the default `~/.local/bin`. Source builds require `--from-source` and Zig 0.17.1. The installer verifies the signature and digest before unpacking. It requires Python 3 and OpenSSL, plus curl for remote downloads.

## Upgrade and recover

1. Back up or commit the manifest and lock. Use a full `qpk install` to migrate a v1 lock to v2. Review the diff. A named installation may leave a partial lock. Run a full installation before committing it.
2. Run `qpk update` for an intentional refresh. Dependency builds are disabled by default. Review each script and its source, then run `qpk approve <slot>` with the same endpoint and recipes. This stages inputs without running builds or activating them. Run `qpk install --allow-builds` to execute approved builds. Direct and transitive packages each require a local permit. Changing the command, patch, source, target, prepared files or PATH requires fresh approval. Existing permits predate the PATH check and must be renewed. Dependency builds get a temporary HOME and TMPDIR, PATH, and explicitly declared adapter and recipe variables. Review the build scripts and tools before approval. Scripts still have the operating system permissions of the calling user.
3. Check `qpk tree` and `qpk verify`. Use `qpk install --frozen` to reproduce a complete lock. Use `qpk install --offline` to verify a populated store without fetching. A cache miss fails offline.
4. If a replacement fails, inspect the current store before taking action. Use `qpk rollback` to restore a previous complete install and lock without network access. Restore matching manifest, recipe and patch sources from version control and verify again. Runtime versions have a separate `qpk runtime rollback <version>` command.

These checks do not certify execution of arbitrary upstream builds, native AMD or NVIDIA hardware, or isolation between incompatible native libraries in the same process.

## Add local and URL dependencies

```sh
qpk add ../math
qpk add "/opt/project with spaces/codec" --name codec
qpk add file:///opt/my%20libs/audio --name audio
qpk add path:../monorepo//packages/core --name core
qpk add ../assets/terms.txt --kind asset
qpk add "https://example.org/archive.tar.gz//project/pkg#sha256=$SHA256" --name pkg
qpk add "https://example.org/LICENSE#sha256=$LICENSE_SHA256" --name terms
```

Direct HTTP and HTTPS assets require a 64-digit SHA-256 from the publisher. For archives use the digest of the downloaded archive. Quickpack checks it before extraction. Replace older extracted-tree pins with the publisher’s archive digest before upgrading. A direct file needs license evidence, for example an SPDX header in a supported text file. The archive form extracts the named subdirectory. Archive extraction is bounded: a declared member count above 1,000,000 or more than 16 GiB of uncompressed bytes fails during validation with `ArchiveTooLarge`, before any staging directory exists. Set per-dependency `limits: {entries: N, bytes: N}` in `quickpack.yaml` when a source needs different bounds; the values are validated and recorded in `quickpack.lock`. Local directories are copied, so edits to the installed copy do not edit the source. Use a full install before frozen replay when only some roots have been installed.

## Reproduce acceptance

Run `bash scripts/test-qpk-acceptance.sh` after building both tools. To test an unpacked pair, set QPK and QUICKDEVICE to their absolute paths. The script uses a temporary home and project, prints the evidence directory, and records executable digests, versions, source inventories, manifest and lock hashes, build decisions, failed operations and rollback. The CI rehearsal uploads a separate receipt per platform. Staging uses throwaway signing keys and never publishes a release.

Use `qpk gc --dry-run` to inspect unreachable history before `qpk gc`. An active rollback chain remains protected. To keep an unrelated history generation, place a `.pin` marker in that slot. Test crash and disk-full handling with `bash scripts/check-qpk-recovery.sh`, which builds a separate executable with fault injection.
