# Quicksilver (`quicksilver-ai/quicksilver`)

Standalone, multi-backend Zig GPU compute runtime and modular hyphen-free `quick*` LLM ecosystem — drop-in `mlx-c` ABI compatible, zero graph overhead, and modular GPU engine extensions installed via `quickpack` (`qpk`).

## Ecosystem
- **`quicksilver`** (`libquicksilver`): Portable HAL (`BackendRegistry`, `QS_BACKEND_ABI_VERSION = 1`), zero-overhead `ReplayGraph`, `Arena`, `CustomKernel`, `ext.llm` primitives, `PluginRegistry` (`qs_ext_*`), drop-in `mlx-c` ABI (`-Dexport-mlx-abi=true`), zero-copy `mmap` Safetensors loader, and `MTLBinaryArchive` disk PSO cache.
- **Modular GPU Backend Extensions** (`packages/backends/`, installed via `qpk add backend:<metal|cuda|rdna4|hip>` into `.quickpack/backends/`):
  - **`quickmetal`** (`libquickmetal.dylib`): Apple Metal 3.2 / 4.0 NAX MPP (`64×64` tiled BF16 GEMM + `MTLSharedEvent`)
  - **`quickcuda`** (`libquickcuda.{so,dylib}`): NVIDIA CUDA Driver API / NVRTC / CUgraph
  - **`quickrdna4`** (`libquickrdna4.{so,dylib}`): Direct AMD RDNA 4 (GFX12: `gfx1200`/`gfx1201`) `/dev/kfd` HSA-AQL queues + HSACO (Wave32, 64 KiB LDS/CU, RDNA 4 WMMA v2)
  - **`quickhip`** (`libquickhip.{so,dylib}`): AMD ROCm/HIP / hipRTC / hipGraph
- **Companion Libraries & CLIs** (`packages/`):
  - **`quickdraft`**: Speculative & tree drafting (`SpecTree`, `u128` causal masks, RoPE/attention masks, greedy & speculative verify)
  - **`quickbatch`**: Continuous `BatchScheduler` (`B=64` chunked prefill + decode) & pinned LRU `RadixPrefixCache`
  - **`quickquant`** (`qquant` CLI): Complete LLM quantization toolkit — all **27 major formats** (FP8, MXFP8/6/4, NVFP4, HINT8/4L/4M, MLX Q8–Q2, GGUF Q8_0/Q6_K/Q5_K/Q4_K/Q4_0/Q3_K/Q2_K, AWQ/GPTQ, NF4, BitNet), GGUF v3 & Safetensors binary I/O, Hessian/GPTQ & AWQ/SmoothQuant calibration, KLD/JSD/Perplexity evaluation, mixed-precision recipes, and sensitivity-driven `allocateBitBudget`
  - **`quickstream`**: Zero-copy multi-shard weight streaming (`ShardIndex`, `madvise` double-buffered `WindowStreamer`, `HotSlabCache`), async DMA `TransferRing`, lock-free `SpscTokenRing`, UTF-8 boundary-safe buffering, streaming stop-sequence matching, and OpenAI SSE formatting
  - **`quickpack`** (`qpk` CLI): npm/volta-style YAML package manager (`quickpack.yaml`, SHA-256 YAML `quickpack.lock`, `.quickpack/`, `backend:`/`hf://`/`github:`/`git+`, per-endpoint `entrypoints:` + `qpk resolve --endpoint`, `scripts:`, self-managed runtime updater), bundled paranoid agent skill (`qpk skill install`), and static supply-chain scanner (`qpk scan`)

## Quickstart (`qpk`)
```sh
qpk init my-llm-app
qpk add backend:metal                 # installs libquickmetal into .quickpack/backends/
qpk add hf://Qwen/Qwen3-35B@main
qpk add github:davidtai/turbonax
qpk run serve
```

## Build & Test
```sh
zig build test                           # Headless CPU unit tests across all packages
zig build backends -Doptimize=ReleaseFast # Build quickmetal, quickcuda, quickrdna4, quickhip
zig build lib -Dexport-mlx-abi=true      # Build libquicksilver (qs_ext_* + drop-in mlx_* C ABI)
zig build qpk -Doptimize=ReleaseFast     # Build Quickpack (qpk) CLI
zig build qquant -Doptimize=ReleaseFast  # Build Quickquant (qquant) CLI
zig build gpu-test                       # Live Apple Silicon Metal + NAX GPU verification suite
```
