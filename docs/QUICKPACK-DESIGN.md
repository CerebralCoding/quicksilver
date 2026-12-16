# Quickpack package manager design

**Proposal against qpk 0.6.0.** Quickpack turns project intent into a verified installation for one endpoint. Quickdevice supplies capability facts. The runtime owns execution. A failed update must leave the previous installation usable, and a reviewer must be able to reconstruct why each dependency, patch and entrypoint was selected.

## Plan before mutation

Route install, update and recipe application through one planner in [main.zig](../packages/quickpack/src/main.zig). Read `quickpack.yaml`, the existing lock, endpoint, device profile and ordered recipes once. Keep overrides in memory. Have `resolve` explain the same plan without installing or running code.

Validate the Quickdevice profile schema. Unknown capabilities cannot satisfy required predicates. Apply matching project recipes in declaration order, then explicit recipes in CLI order. Later scalar overrides win. Append patches in order and reject conflicting replacements. Report each winning value and its origin. Preserve [manifest.zig](../packages/quickpack/src/manifest.zig) lookup within each entrypoint map, trying the exact endpoint, successively shorter hyphen prefixes and finally `default`. Reject incompatible OS, architecture, runtime ABI or device requirements even on fallback.

Normalize backend, GitHub, Git, Hugging Face, HTTPS and local path specs with their selected subdirectories. Resolve direct and transitive requirements together. Reuse satisfying pins on install. On named update, unlock only requested packages and necessary dependencies, reporting collateral changes. Select the highest compatible SemVer with deterministic tie breaking. Reject cycles and incompatible constraints with the dependency chains that introduced them.

## Lock and materialize

Extend `LockEntry` with separate source and prepared-tree digests. Preserve existing parent edges, commits, versions, patch hashes and install paths. Write a single-target version 2 lock: one `quickpack.lock` is bound to one endpoint, device, build mode and ordered recipe set by its `resolution` fingerprint (`qpk-resolution-v2`). A different target or changed inputs require a fresh resolution instead of a second grouped lock. Hash canonical manifest inputs, adapter contents, ordered recipes, relevant capability values and chosen entrypoints. Sort unordered maps and dependency lists. Exclude timestamps, credentials and host-specific absolute paths.

Proposed `--frozen` requires a complete matching plan and forbids lock writes or fresh resolution. Proposed `--offline` forbids network access including subprocess downloads. Builds are not run under an operating-system network sandbox: an approved build runs as the calling user with that user's operating system permissions, in a scrubbed environment containing `PATH`, declared adapter and recipe variables, and a disposable `HOME` and `TMPDIR`. Report missing objects by digest. Read legacy locks for inspection and reuse verified pins during explicit migration. Refuse unknown major formats and never silently regenerate a frozen lock.

In [fetcher.zig](../packages/quickpack/src/fetcher.zig), stage downloads privately. Pin immutable revisions, require trusted SHA-256 values for direct assets and snapshot local paths. Bound extraction size and reject escaping paths, unsafe links and duplicate normalized names. Scan before adaptation, apply overlays and verified patches to a private copy, then rescan. Block scanner errors and HIGH findings. Apply license policy to native and adapted dependencies alike. Setting `licenses.check: false` disables policy blocking while retaining SPDX detection, recorded license decisions and `THIRD_PARTY_NOTICES.md` attribution.

The current installer enables builds unless passed `--no-build`. Change this default for unapproved dependencies. Require local approval bound to prepared digest, command, environment and toolchain. A recipe cannot grant permission. Run approved builds with isolated writable output and no inherited secrets. Record output hashes in a machine-local receipt. Mark skipped required builds incomplete so `run` cannot load them.

## Activate and recover

Store verified packages as real sibling directories under `.quickpack/<kind>/<name>`, the flat project store described in [QUICKPACK-SUPPORT.md](QUICKPACK-SUPPORT.md). The earlier `.quickpack/objects/<sha256>` object store is superseded and not used. Assemble a generation containing its lock snapshot, receipt, notices and package paths. Under a project writer lock, recheck input digests and abort stale plans. Persist a journal naming old and new generations, atomically replace the project lockfile, then atomically switch the active pointer and clear the journal. Flush files and parent directories at each boundary.

Readers acquire a shared lock and lease one generation before releasing it. If a journal remains, recover under exclusive ownership first. Finish activation only when the new lock and generation verify, otherwise restore the prior snapshot and pointer. Preserve unrelated user edits by stopping on an unexpected lock digest. Garbage collection excludes active, rollback, staged and leased objects.

## Distribution and verification

Publish `qpk-v*` archives for Darwin arm64 and Linux x86_64 and arm64 with signed SHA256SUMS. The installer verifies the signature against a pinned release key and checks the archive before extraction. Replace the binary atomically in `QPK_INSTALL_DIR` or `~/.local/bin`. Require explicit `--from-source` for source builds. Keep runtime version selection independent of CLI upgrades.

Extend [tests.zig](../packages/quickpack/src/tests.zig) with these acceptance cases.

- Reorder declarations and relocate the workspace. Expect identical locks and offline frozen installs from a populated store.
- Change a patch, adapter, capability or ABI. Expect a specific mismatch before execution. Have `verify` detect missing, extra and modified installed files without repair.
- Interrupt each activation boundary, race two writers and hold a reader through rollback and collection. Observe only complete generations.
- Exercise pinned ROCm/plasm and ddalcu/mlx-serve adapters with recorded RDNA4 and Apple profiles. Check recipe selection, NAX eligibility, notices and resolved symbols. Reject a tampered release without replacing the installed CLI.
