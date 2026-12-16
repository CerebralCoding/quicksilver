# RDNA device and kernel compatibility

Qualify RDNA 3.5 and RDNA 4 as hardware targets behind the existing backend. Track adapter #56. Keep AMD implementation changes in their own PRs.

## Acceptance criteria

- [ ] Map measured gfx identifiers, wave size, memory topology and capabilities to exact profiles. Reject ambiguous matches.
- [ ] Pin external shim commits and selected files, audit adapter inputs and assign separate recipes to supported targets.
- [ ] Verify code object compatibility, launch geometry, memory operations, queue fences and failure behavior on each physical target.
- [ ] Run generic and specialized kernels against numerical fixtures, then replay an offline install. Record separate evidence per chip before enabling distribution.

## Evidence

Link the tested commit, host profile, recipe digest, input fixtures and reference output. Use Lean for extracted ordering and state invariants where applicable. Hardware behavior requires executed tests. Track shared architecture in #11.
