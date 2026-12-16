# ROCm library compatibility

Track the ROCm library calls engines need beyond HIP. Scope individual libraries and versions explicitly.

## Acceptance criteria

- [ ] Survey engines for rocBLAS, hipBLASLt, MIOpen and other imports. Publish a required symbol and datatype matrix for each selected library.
- [ ] Map eligible GEMM operations into shared projections. Validate descriptor lifetime, strides, transpose, scaling, workspace and stream ownership.
- [ ] Separate native library forwarding from portable implementations. Report unavailable algorithms and numeric modes explicitly.
- [ ] Compare batched and quantized fixtures with the pinned libraries on hardware. Test missing libraries and incompatible versions.

## Evidence

Link the tested commit, host profile, recipe digest, input fixtures and reference output. Use Lean for extracted ordering and state invariants where applicable. Hardware behavior requires executed tests. Track shared architecture in #11.
