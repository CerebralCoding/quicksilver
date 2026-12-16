# MLX-C ABI compatibility

Allow existing engines to relink against the pinned MLX-C ABI and use device recipes without rewriting model code. Keep Apple-specific non-LLM fallback explicit and unavailable on other targets.

## Acceptance criteria

- [ ] Inventory imports against the pinned headers. Track exports, layouts and actually executed calls separately for each platform. Report missing symbols before launch.
- [ ] Verify ownership, lazy evaluation, streams, device selection, error codes and readback against stock MLX. Route shared operations through the native interface.
- [ ] Run one unchanged MLX-C client through Metal and CUDA. Check RMSNorm, projection and a complete decode with identical fixtures and report unsupported paths.
- [ ] Track 95% coverage for the declared shared set and full coverage of required engine calls. Never use the shared denominator as upstream ABI coverage.

## Evidence

Link the tested commit, host profile, recipe digest, input fixtures and reference output. Use Lean for extracted ordering and state invariants where applicable. Hardware behavior requires executed tests. Track shared architecture in #11.
