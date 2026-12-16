# HIP client compatibility

Support an explicit subset of HIP host programs over the shared operations and backend. Keep this future AMD work outside the current release.

## Acceptance criteria

- [ ] Pin HIP headers and inspect a real engine for runtime symbols, handles and calling conventions.
- [ ] Specify allocation lifetime, copies, stream defaults, event visibility, launch metadata and errors. Separate direct HIP launches from library calls.
- [ ] Test source builds and binary linking independently. Reject incompatible code objects and unsupported device features.
- [ ] Compare output and synchronization against native HIP on a qualified host. Record architecture, runtime and selected recipe.

## Evidence

Link the tested commit, host profile, recipe digest, input fixtures and reference output. Use Lean for extracted ordering and state invariants where applicable. Hardware behavior requires executed tests. Track shared architecture in #11.
