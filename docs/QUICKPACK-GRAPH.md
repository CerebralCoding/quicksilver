# Project-local dependency graphs

Run `qpk install` in the project. Quickpack keeps a flat store per package kind under `.quickpack/`. Commit the resulting `quickpack.lock`. Keep the store local.

- `qpk tree` prints one line per locked edge. A shared package appears once per requester, with the same local path. The `[local snapshot]` label means the upstream path is mutable and the installed copy reflects its contents at installation time.
- `qpk why shared` traces all requesters back to the project. Each node expands once, including cycles.
- `qpk path shared --from a` prints the installation selected for package a. With one installation, `qpk path shared` suffices. Use an exact parent slot from the tree when the parent itself has multiple versions.

For example, if a and b use the same shared 1.x release and c requires 2.x, a and b can share `.quickpack/libs/shared`. The other version occupies a sibling named `shared__qpk_<digest>`. The suffix identifies the request and is reserved. Read the exact version and SHA-256 from the lock. Avoid relying on which branch gets the unsuffixed name.

The resolver considers the requested source, subdirectory, build and patch inputs before sharing an installed version. It reuses compatible pins. When choosing a fresh Git tag, Quickpack requires the current range and favors releases that satisfy the most pending requests from already discovered manifests. The highest SemVer wins a tie. This shares an older compatible tag when a sibling has a narrower range. Requirements discovered later can still create additional slots. The resolver does not globally minimize the graph. A single path containing only 1.x cannot supply 2.x. Provide separate versioned sources or use versioned Git tags. Backend and kernel slots remain singletons. A distinct library directory does not guarantee that a native loader can mix incompatible ABIs in one process.

The graph walk uses a heap stack and has no fixed 32-level recursion limit. The 4 MiB lockfile limit still applies.

## Partial installs and updates

Run `qpk install ../math ../codec` to add both sources in one generation. A missing source or rejected license aborts the batch. Use `qpk add ../codec --name codec_v2` for a second source with the same inferred name.

A named install reserves slots reachable from untouched project roots. Reinstalling a parent reuses compatible shared children even when only a suffixed slot remains. The lock records the installation identity for sharing and each root's request digest for frozen replay. Run an unfiltered `qpk install` to migrate older locks missing identities or reconcile changes to unrelated roots before offline use.

For Git branches and tags, a regular install reuses the recorded commit while the repository, subdirectory and selector match. Run `qpk update` to follow a moved ref. Changing the selector explicitly also requests a fresh resolution.
