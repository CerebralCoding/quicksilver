# Quicksilver (`quicksilver-ai/quicksilver`)

Standalone, multi-backend Zig GPU compute runtime and modular LLM ecosystem — drop-in `mlx-c` ABI compatible, zero graph overhead, and modular GPU engine extensions installed via `quickpack` (`qpk`).

## Architecture & Ecosystem
- **Core Runtime (`quicksilver`, `libquicksilver`)**: Portable HAL (`BackendRegistry`, `QS_BACKEND_ABI_VERSION = 1`), zero-overhead `ReplayGraph`, `Arena`, `CustomKernel`, `ext.llm` primitives, `PluginRegistry` (`qs_ext_*`), drop-in `mlx-c` ABI (`-Dexport-mlx-abi=true`), zero-copy `mmap` Safetensors loader, and `MTLBinaryArchive` disk PSO cache.
- **Modular GPU Backend Extensions (`packages/backends/`)** — installed via `qpk add backend:<metal|cuda|rdna|hip>` into `.quickpack/backends/` and loaded via `QUICKSILVER_BACKEND_PATH`:
  - `quicksilver-metal` (`libquicksilver_backend_metal.dylib`): Apple Metal 3.2 / 4.0 NAX MPP (`64×64` tiled BF16 GEMM + `MTLSharedEvent`)
  - `quicksilver-cuda` (`libquicksilver_backend_cuda.{so,dylib}`): NVIDIA CUDA Driver API / NVRTC / CUgraph
  - `quicksilver-rdna` (`libquicksilver_backend_rdna.{so,dylib}`): Direct AMD RDNA `/dev/kfd` HSA-AQL queues + HSACO
  - `quicksilver-hip` (`libquicksilver_backend_hip.{so,dylib}`): AMD ROCm/HIP / hipRTC / hipGraph
- **Companion Packages**:
  - `quick-draft` (`packages/quick-draft/`): Speculative & tree drafting (`SpecTree`, `u128` causal masks, RoPE/attention masks, greedy & speculative verify)
  - `quick-batch` (`packages/quick-batch/`): Continuous `BatchScheduler` (`B=64` chunked prefill + decode) & pinned LRU `RadixPrefixCache`
  - `quick-quant` (`packages/quick-quant/`, `qquant` CLI): All **27 major LLM quantization formats** (FP8, MXFP8/6/4, NVFP4, HINT8/4L/4M, MLX Q8–Q2, GGUF Q8_0/Q6_K/Q5_K/Q4_K/Q4_0/Q3_K/Q2_K, AWQ/GPTQ, NF4, BitNet) + universal `repackRow` + sensitivity-driven `allocateBitBudget`
  - `quickpack` (`packages/quickpack/`, `qpk` CLI): npm/volta-style TOML package manager (`quickpack.toml`, SHA-256 `quickpack.lock`, `.quickpack/`, `backend:`/`hf://`/`github:`/`git+`, `[scripts]`, self-managed runtime updater)

## Quickstart (`qpk`)
```sh
qpk init my-llm-app
qpk add backend:metal                 # or backend:cuda / backend:rdna / backend:hip
qpk add hf://Qwen/Qwen3-35B@main
qpk add github:davidtai/turbonax
qpk run serve
```

## Build & Test
```sh
zig build test                        # Headless CPU unit tests across all packages
zig build backends -Doptimize=ReleaseFast  # Build all 4 modular GPU backend extensions
zig build lib -Dexport-mlx-abi=true   # Build libquicksilver (qs_ext_* + drop-in mlx_* C ABI)
zig build qpk -Doptimize=ReleaseFast  # Build Quickpack (qpk) CLI
zig build qquant -Doptimize=ReleaseFast # Build Quick-Quant (qquant) CLI
zig build gpu-test                    # Live Apple Silicon Metal + NAX GPU verification suite
```
