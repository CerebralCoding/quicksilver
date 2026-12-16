# Project-local dependency graphs

Run `qpk install` in the project. Quickpack keeps a flat store per package kind under `.quickpack/`. Commit the resulting `quickpack.lock`. Keep the store local.

- `qpk tree` prints one line per locked edge. A shared package appears once per requester, with the same local path.
- `qpk why shared` traces all requesters back to the project. Each node expands once, including cycles.
- `qpk path shared --from a` prints the installation selected for package a. With one installation, `qpk path shared` suffices. Use an exact parent slot from the tree when the parent itself has multiple versions.

For example, if a and b use the same shared 1.x release and c requires 2.x, a and b can share `.quickpack/libs/shared`. The other version occupies a sibling named `shared__qpk_<digest>`. The suffix identifies the request and is reserved. Read the exact version and SHA-256 from the lock. Avoid relying on which branch gets the unsuffixed name.

The resolver considers the requested source, subdirectory, build and patch inputs before sharing an installed version. It reuses already selected compatible versions. It does not globally minimize versions by downgrading earlier selections. A single path containing only 1.x cannot supply 2.x. Provide separate versioned sources or use versioned Git tags. Backend and kernel slots remain singletons. A distinct library directory does not guarantee that a native loader can mix incompatible ABIs in one process.

The graph walk uses a heap stack and has no fixed 32-level recursion limit. The 4 MiB lockfile limit still applies.
