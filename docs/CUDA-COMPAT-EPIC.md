# CUDA client compatibility

Scope a future compatibility frontend for existing CUDA callers. The native CUDA execution backend can ship independently.

## Acceptance criteria

- [ ] Capture a representative engine call trace and pin header versions. Separate runtime and driver API symbol requirements, including versioned exports.
- [ ] Map device, allocation, transfer, stream and event semantics onto the shared backend. Specify context ownership and error propagation.
- [ ] Inventory kernel launches and libraries separately. Allow only explicitly supported modules. Do not promise PTX translation or cuBLAS coverage implicitly.
- [ ] Compile and link a client fixture, compare execution order and results against the vendor runtime, and reject unknown binaries before launch.

## Evidence

Link the tested commit, host profile, recipe digest, input fixtures and reference output. Use Lean for extracted ordering and state invariants where applicable. Hardware behavior requires executed tests. Track shared architecture in #11.
