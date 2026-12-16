# Two ways to bring an LLM engine to Quicksilver

1. Relink an existing MLX-C engine. Compare its imports with the pinned ABI and check that the chosen backend implements its operations. Keep the engine source unchanged where the compatibility matrix permits.
2. Build a new engine on Quicksilver's high-level LLM operations. The engine owns model loading, tokenization and generation policy. It can use the same projections, normalization, attention and KV operations as the MLX-C path.

```text
MLX-C engine -> ABI entrypoint --+
                                 +-> shared operations -> backend vtable -> device
Native LLM engine --------------+          ^                    ^
                                           |                    |
Device profile -> Quickpack recipe -> tuning settings and kernel selection
```

A recipe describes how to tune a specific device. It can select a pinned kernel replacement or choose launch geometry by shape. Keep this decision out of the engine. For example, a candidate RTX 3090 recipe chooses 32 threads through width 128, 64 through 512, 128 through 2048 and 256 above that. A nonmatching card retains the generic plan. These thresholds need performance measurements before becoming a default.

## Acceptance

Run both entrypoints on identical inputs and verify outputs, synchronization and readback. Repeat with the generic recipe and a device-specific recipe. Record the effective settings and selected kernel, verify offline resolution and reject incompatible overrides. For a full engine, compare prompt tokens, generated IDs and logits with a pinned reference. Publish support per operation, dtype and device. An installed plugin alone cannot establish model support.

## Delivery tracks

- [CUDA execution backend](CUDA-BACKEND-EPIC.md) · [Issue #110](https://github.com/quicksilver-ai/quicksilver/issues/110)
- [Native LLM interface](LLM-INTERFACE-EPIC.md) · [Issue #111](https://github.com/quicksilver-ai/quicksilver/issues/111)
- [MLX-C ABI compatibility](MLX-COMPAT-EPIC.md) · [Issue #112](https://github.com/quicksilver-ai/quicksilver/issues/112)
- [CUDA client compatibility](CUDA-COMPAT-EPIC.md) · [Issue #113](https://github.com/quicksilver-ai/quicksilver/issues/113)
- [HIP client compatibility](HIP-COMPAT-EPIC.md) · [Issue #114](https://github.com/quicksilver-ai/quicksilver/issues/114)
- [ROCm library compatibility](ROCM-COMPAT-EPIC.md) · [Issue #116](https://github.com/quicksilver-ai/quicksilver/issues/116)
- [Vulkan compute compatibility](VULKAN-COMPAT-EPIC.md) · [Issue #117](https://github.com/quicksilver-ai/quicksilver/issues/117)
- [RDNA device and kernel compatibility](RDNA-COMPAT-EPIC.md) · [Issue #118](https://github.com/quicksilver-ai/quicksilver/issues/118)

The CUDA execution backend comes first. CUDA, HIP, ROCm and Vulkan client compatibility are future work. RDNA is a hardware target. AMD changes stay isolated until hardware qualification.
