# CUDA execution backend

Run Quicksilver operations on NVIDIA hardware through the existing Device, Encoder and KernelBundle interfaces. Start on striker-noir under WSL with the RTX 3090. Track #107 and #109. A CUDA-compatible client API is separate.

## Acceptance criteria

- [ ] Load the driver and NVRTC lazily. Verify device identity, streams, memory domains, bounds, copies and teardown with and without a driver.
- [ ] Validate launch arguments, failure propagation, event epochs, asynchronous readback and cache ownership. Compare FP32 RMSNorm with optional weights, tails and zero rows through both engine entrypoints.
- [ ] Add embeddings, Q2_0 projections, positional encoding, attention, recurrent updates, KV state and logits as required by a pinned Bonsai graph. Inventory missing operators before claiming decode support.
- [ ] Run generic and tuned recipes on the same GPU. Record exact profile, driver, kernel identity and launch shape. Compare token IDs and logits against the pinned reference and repeat with offline replay. Gate timing on correctness.

## Evidence

Link the tested commit, host profile, recipe digest, input fixtures and reference output. Use Lean for extracted ordering and state invariants where applicable. Hardware behavior requires executed tests. Track shared architecture in #11.
