# Quickpack and Quickdevice epic

[Support and layout](QUICKPACK-SUPPORT.md) · [Roadmap](EPIC.md) · [Installation design](QUICKPACK-DESIGN.md) · [CLI source](../packages/quickpack/src/) · [Probe source](../packages/quickdevice/src/)

**Outcome** A developer can bootstrap qpk, resolve a project for a named target, inspect the selection, reproduce the install offline and undo a failed upgrade. This track ships independently of Qwen4 throughput and Metal kernel development.

## Implementation and verification

[Parent issue #22](https://github.com/quicksilver-ai/quicksilver/issues/22) tracks six epics with 17 implementation issues. Each epic links to its acceptance tests.

The integrated PR stack passed 39 Quickpack unit tests and 11 source tests on qualification-host-1. A repeatable 60-operation fixture compares incremental installs with a reference set and six full reinstalls. The graph fixture includes two major versions, a 71-node cycle and a missing-object diagnostic from the project root. Rollback, GC, direct and transitive approval, patch refresh and kernel overrides have dedicated fixtures.

The [native qualification run](https://github.com/quicksilver-ai/quicksilver/actions/runs/49725827029) passed all three hosts and matched each downloaded archive to its receipt. The [support matrix](QUICKPACK-SUPPORT.md) records the rehearsal identifiers. The release signing key and public tag are separate publication steps.

The [Lean models](QUICKPACK-VERIFICATION.md) passed 23 Quickpack theorem checks and 24 mutation tests. Native filesystem, Git and subprocess behavior remains covered separately. The [external adapter guide](QUICKPACK-ADAPTERS.md) distinguishes installation evidence from GPU execution.

## [Q1](https://github.com/quicksilver-ai/quicksilver/issues/40) · Define reproducibility

Version the manifest, lock and installation record. Specify migrations, target-specific dependency graphs, transitive conflicts and explicit update semantics. Freeze immutable source revisions, subdirectories, digests, adapters, patches and build inputs. Mark mutable local paths as development inputs unless snapshotted.

**Exit** Two clean workspaces resolve the same pinned inputs to byte-identical canonical locks. Frozen mode refuses drift without rewriting files. Offline installation with a warm store makes zero network requests. A missing object reports its digest and dependency chain. A previous-version project has an explicit migration fixture.

## [Q2](https://github.com/quicksilver-ai/quicksilver/issues/41) · Explain device selection

Give Quickdevice a versioned profile and fixture corpus. Record the provenance of each observation. Define deterministic handling for missing probes, ties and overrides. Show rejected candidates and the predicate responsible. Test cross-target planning separately from execution on the host.

**Exit** Add Apple NAX and non-NAX recipes alongside the existing M5 Ultra and RDNA4 examples. Replay profiles for both Apple paths, gfx1201 and unknown hardware. Verify independence from filesystem enumeration and respect explicit recipe order, conflicting overrides and incompatible driver or ABI rejection. Run Quickdevice tests explicitly in CI.

## [Q3](https://github.com/quicksilver-ai/quicksilver/issues/42) · Install and recover

Separate fetch, verification, extraction, policy checks, optional authorized build, staging and atomic activation. Restrict archive contents to staging. Keep dependency scripts disabled without explicit permission. Record license decisions and notices for native and adapted inputs. Protect active generations during concurrent installs and garbage collection.

**Exit** Inject interruption at every transition, disk exhaustion and simultaneous writers. Readers see one complete generation. Tampered content, denied licenses and unauthorized scripts never activate. Rollback works offline. Reclamation preserves pinned and in-use objects.

## [Q4](https://github.com/quicksilver-ai/quicksilver/issues/43) · Prove adapters on external projects

Pin ROCm/plasm with the RDNA4 recipe and ddalcu/mlx-serve primitives through an adapter. Keep the upstream checkouts unchanged. Record the resulting manifest, lock, attribution, applied patch digests and artifact inventory.

**Exit** Exercise adapt, install, verify and repeat installation on clean workspaces. Compare outputs and notices. Record actual execution separately on supported hosts. An unsupported endpoint yields an actionable failure.

## [Q5](https://github.com/quicksilver-ai/quicksilver/issues/44) · Bootstrap and release

Deliver `scripts/install-qpk.sh` and `.github/workflows/release-qpk.yml` for `qpk-v*`. Produce `qpk-<ver>-<os>-<arch>.tar.gz` for darwin-arm64, linux-x86_64 and linux-arm64, plus SHA256SUMS and authenticated provenance. Define the trusted publisher identity independently of the downloaded archive. Include a compatible Quickdevice binary or a pinned companion artifact.

**Exit** Rehearse in staging. Verify before extraction, install to `~/.local/bin` or `QPK_INSTALL_DIR`, and exercise explicit `--from-source` with pinned source and toolchain. Test bad signatures, wrong architecture, partial downloads and paths with spaces. Preserve the old binary on failure. Run version and profile checks on each target. Cross-compilation alone cannot qualify a release.

## [Q6](https://github.com/quicksilver-ai/quicksilver/issues/45) · Publish the support contract

Ship a compatibility matrix, upgrade and rollback guide, adapter author guide and a transcript from a clean host through the [shared fixtures](EPIC.md#shared-boundary). Record CLI versions, target, artifact IDs, trust decisions and CI evidence. Keep repository extraction optional. Publication and pushing to main require separate authorization.

## Verification boundaries

The flat installation layout and cycle handling are described in the [graph guide](QUICKPACK-GRAPH.md). Run a full install when migrating legacy locks. An offline install verifies the current project store. Keep the manifest, recipe files and patch sources under version control to reproduce an older generation.

See the [Lean verification plan and pilot results](LEAN-VERIFICATION.md).
