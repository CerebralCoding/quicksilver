# CUDA backend implementation plan

Use the existing backend ABI, Zig 0.17.1 and CUDA Driver API on striker-noir. Follow docs/specs/2026-12-16-cuda-backend-design.md. Keep the model runner independent of tuning decisions.

- [ ] In src/backend/cuda.zig exercise device and stream creation, a buffer round trip and invalid bounds. Replace stub entries with runtime loading, command argument storage and submission. Verify with a real GPU and a missing-driver host.
- [ ] Write selection tests for an exact 3090, a 3090 Ti, a 3080 and varying row widths. Add recipes/rtx-3090.yaml with a bounded width-to-block formula using existing Quickpack settings. Prove selection with qpk run and a nonmatching profile.
- [ ] Route FP32 ops.rmsNorm through a CUDA kernel with the same parameter struct. Verify optional weights, tail widths and unsupported math modes. Test generic and tuned calls on the 3090. Exercise mlx_fast_rms_norm through its existing call into ops.rmsNorm when its context is available.
- [ ] Check native Metal regression tests remotely and review the dispatch trace before merging. Leave Q2_0 decoding and any model runner for later work.
