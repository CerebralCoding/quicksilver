# Vulkan compute compatibility

Define the supported Vulkan compute entrypoints for inference applications. Graphics and arbitrary shader translation remain out of scope.

## Acceptance criteria

- [ ] Inventory loader, device, extension and SPIR-V requirements from a real compute client. Define supported feature levels.
- [ ] Map storage buffers, memory visibility, descriptor bindings, dispatch dimensions and queue ordering. Specify limits on synchronization and command reuse.
- [ ] Build validation-layer tests for misaligned offsets, missing features, barrier hazards and shader rejection.
- [ ] Compare an unmodified compute fixture against a reference implementation. Record output, validation diagnostics and device limits for each supported driver.

## Evidence

Link the tested commit, host profile, recipe digest, input fixtures and reference output. Use Lean for extracted ordering and state invariants where applicable. Hardware behavior requires executed tests. Track shared architecture in #11.
