# Quicksilver Architecture and ABI Guide

Quicksilver is a standalone GPU compute runtime and large language model (LLM) serving ecosystem written in Zig. It replaces MLX with direct native GPU backends and eliminates lazy graph-tracking overhead.

This document covers four areas:
1. Runtime layers and high-level LLM abstractions.
2. MLX-compatible Application Binary Interface (ABI) in `quicksilver.mlx` and `libquicksilver`.
3. Math parity and determinism rules.
4. The `quick*` package ecosystem (`quickpack`, `quickdevice`, `quickengine`, and companions).

---

See [Qwen4 execution and Metal fallback scope](QWEN4-PORT.md) for the plugin integration.

## 1. Runtime Layers and Abstractions

Quicksilver separates portable LLM code from hardware APIs using four layers.

```mermaid
flowchart TD
    APP["Model Engine or Plugin\n(Zig, C, Swift, Python, or quickengine)"]
    ABI["Compatibility and Extension APIs\nquicksilver.mlx | quicksilver.ext | libquicksilver C ABI"]
    OPS["High-Level Compute Ops\nsrc/ops.zig (36 ops) | src/ext/llm.zig (8 fused LLM ops)"]
    RT["Zero-Overhead Execution Runtime\nContext | SlabPool | Arena | Encoder | ReplayGraph | WrapCache"]
    HAL["Backend HAL (src/backend/backend.zig)\nQsBackendVTable (QS_BACKEND_ABI_VERSION = 1)"]
    B1["quickmetal (live)\nApple Metal 3.2 / 4.x NAX"]
    B2["quickcuda (VTable stub)\nNVIDIA CUDA / NVRTC"]
    B3["quickrdna4 (VTable stub)\nAMD GFX12 HSA-AQL"]
    B4["quickhip (VTable stub)\nAMD ROCm / HIP"]

    APP --> ABI
    ABI --> OPS
    OPS --> RT
    RT --> HAL
    HAL --> B1
    HAL --> B2
    HAL --> B3
    HAL --> B4
```

### Layer 1: Multi-Backend Hardware Abstraction Layer (`src/backend/`)

`src/backend/backend.zig` defines a single `VTable` contract for GPU backends. The contract covers device setup, stream creation, buffer allocation, zero-copy host wrapping, kernel compilation, events, command encoding, and optional native graph replay.

Four backend kinds exist (`BackendKind`):
- `metal` (`quickmetal`): Live production backend for Apple Metal 3.2 and Metal 4.x, including Apple10 Neural Accelerator (NAX) Metal Performance Primitives (MPP).
- `cuda` (`quickcuda`): Portable VTable contract stub for NVIDIA CUDA and NVIDIA Runtime Compilation (NVRTC). Currently returns `Error.UnsupportedOperation`.
- `rdna4_hsa` (`quickrdna4`): Portable VTable contract stub for direct AMD RDNA 4 (`gfx1200`/`gfx1201`) `/dev/kfd` HSA-AQL queues and HSACO binaries. Currently returns `Error.UnsupportedOperation`.
- `hip` (`quickhip`): Portable VTable contract stub for AMD ROCm/HIP and hipRTC. Currently returns `Error.UnsupportedOperation`.

Each backend compiles as an independent shared library (`libquickmetal.dylib`, `libquickcuda.so`, `libquickrdna4.so`, `libquickhip.so`). The core runtime discovers backends from `.quickpack/backends/` or `QUICKSILVER_BACKEND_PATH` through `qs_backend_plugin_init` (`include/quicksilver_backend.h`).

### Layer 2: Core Execution Primitives (`src/*.zig`)

The core runtime avoids per-step heap allocation and lazy graph construction:

| Type or Module | Source File | Purpose |
| :--- | :--- | :--- |
| `Context` | `src/root.zig` | Owns `Device`, `Stream`, `PipelineCache`, and `WrapCache`. |
| `Tensor` | `src/types.zig` | Lightweight view (`<= 8` dims, byte offset, strides, `DType`, host pointer). |
| `Buffer` and `WrapCache` | `src/buffer.zig` | Allocates GPU buffers and wraps 16 KB page-aligned host buffers with zero copies. |
| `SlabPool` | `src/pool.zig` | Recycles GPU buffers using completion epochs to avoid per-step driver allocation. |
| `Arena` | `src/arena.zig` | Provides a 256-byte-aligned bump allocator (`mark`, `restore`, `reset`) for scratch tensors. |
| `Encoder` and `CommandBuffer` | `src/encoder.zig` | Encodes kernel dispatches, constants, threadgroup memory, and memory barriers. |
| `ReplayGraph` | `src/replay.zig` | Records dispatches once and replays them with patched input and output pointers. |
| `custom_kernel` (`KernelDesc`, `GeneratedKernel`) | `src/custom_kernel.zig` | Compiles and caches custom Metal Shading Language (MSL) kernels with MLX template arguments. |
| `KernelBundle` | `src/backend/backend.zig` | Holds multi-target kernel sources (MSL, CUDA C, HIP C, or HSACO) for one operation. |
| `SafetensorsFile` and `ShardedSafetensors` | `src/weights.zig` | Maps single-file and sharded `.safetensors` checkpoints via zero-copy `mmap`. |

### Layer 3: High-Level Compute and Fused LLM Primitives

Quicksilver separates general tensor operations from fused LLM operations. Today, both modules ship MSL shader sources for the live Metal backend.

1. **General Tensor Ops (`src/ops.zig`, 36 functions):**
   - Matrix multiply (GEMM): `matmul`, `matmulBf16NN`, `matmulBf16NT`, `bf16GemmNn`, `bf16GemmNt`, `q4G64Gemm`, `q2G64Gemm`.
   - Attention and KV cache: `sdpa`, `denseSdpaBf16`, `denseSdpaSplitKBf16`, `flashSdpaPrefillBf16`, `kvAppendBf16`, `kvAppendPairBf16`.
   - Normalization and Rotary Position Embedding (RoPE): `rmsNorm`, `rope`, `ropeDynamic`, `softmaxAxis`.
   - Indexing, fills, and elementwise ops: `embedTake`, `embedTakeTile`, `takeAxisVec16Bf16`, `sliceUpdate`, `sliceUpdateInplace`, `stridedSliceCopyBf16`, `concatAxis`, `concatAxis2`, `copyStrided`, `tileBf16`, `cast`, `fillAny`, `fillBf16`, `fillU32`, `fillF32`, `sigmoid`, `elemwiseBf16`, `elemwiseBroadcast`, `reduceAxis`.

2. **Fused LLM Primitives (`src/ext/llm.zig`, 8 operations):**
   - `rmsNormResidual`: computes `x += residual` and `normed = rms_norm(x, weight, eps)` in one pass.
   - `fusedGateUp`: computes split Gate+Up SwiGLU or GeGLU activation.
   - `ropePagedKvAppend`: fuses QK-RMSNorm, RoPE, and in-place paged KV cache append.
   - `pagedGqaAttention`: runs deterministic paged Grouped-Query Attention (GQA) with causal, sliding-window, and softcap support.
   - `moeRouteTopK`: runs deterministic Softmax or Sigmoid+Bias Mixture-of-Experts (MoE) Top-K routing.
   - `greedyArgmax`: runs deterministic parallel argmax with lowest-index tie breaking.
   - `gdnStep`: updates Gated DeltaNet recurrent state in place.
   - `quantLinear`: dispatches quantized linear layers.

3. **Serving Extensions (`src/ext/`):**
   - `KvPool` (`src/ext/kv_pool.zig`): manages paged KV cache blocks.
   - `DoubleBufferedScheduler` (`src/ext/scheduler.zig`): overlaps CPU and GPU decode steps.
   - `PluginRegistry` (`src/ext/plugin_registry.zig`): loads external custom-op shared libraries (`qs_ext_*`).

---

## 2. MLX-Compatible ABI

**Partial coverage.** See the [measured header and export inventory](METAL-EPIC.md#mlx-c-compatibility-gate). Symbol availability alone does not establish ABI or behavioral compatibility.

Quicksilver provides MLX compatibility at two levels: a Zig drop-in module (`quicksilver.mlx`) and an exportable C ABI shared library (`libquicksilver`).

### Build Command

```sh
zig build lib -Doptimize=ReleaseFast -Dexport-mlx-abi=true
```

This command builds `zig-out/lib/libquicksilver.dylib` on macOS or `zig-out/lib/libquicksilver.so` on Linux.

### Exported Symbols

1. **Always-Exported Quicksilver C ABI (33 symbols, `include/quicksilver.h`):**
   - Version metadata: `qs_abi_version`, `qs_version_string` (`QUICKSILVER_ABI_VERSION = 1`).
   - Backend loader (`include/quicksilver_backend.h`): `qs_backend_load`, `qs_backend_discover`, `qs_backend_is_loaded`, `qs_backend_name`.
   - Runtime and extensions (`include/quicksilver_ext.h`): `qs_ext_init_backend`, `qs_ext_shutdown`, `qs_ext_last_error`, `qs_ext_set_math_order`, `qs_ext_get_math_order`, `qs_ext_arena_*`, `qs_ext_graph_*`, `qs_ext_register_op`, `qs_ext_invoke_op`, `qs_ext_load_plugin*`, `qs_ext_unload_plugins`.
   - `DType` note: `QS_DTYPE_BFLOAT16` equals `11` in `include/quicksilver_ext.h`, while `mlx_dtype` assigns `12` to `bfloat16`. The compatibility layer maps between them automatically.

2. **Partial `mlx-c` C ABI (`-Dexport-mlx-abi=true`):**
   - The flag defaults to `false` so plugins loaded into a `libmlxc` host avoid duplicate symbol collisions.
   - When `true`, `src/mlx_compat/c_abi.zig` exports **257 `mlx_*` C symbols**:
     - Streams and sync: `mlx_default_gpu_stream_new`, `mlx_stream_free`, `mlx_synchronize`, `mlx_eval`, `mlx_array_eval`.
     - Arrays and metadata: `mlx_array_new`, `mlx_array_free`, `mlx_array_set`, `mlx_array_new_data`, `mlx_array_new_float`, `mlx_array_new_data_managed_payload`, `mlx_array_dtype`, `mlx_array_ndim`, `mlx_array_size`, `mlx_array_itemsize`, `mlx_array_nbytes`, `mlx_array_shape`, `mlx_array_strides`, `mlx_array_data_*`.
     - Vectors: `mlx_vector_array_*`, `mlx_vector_string_*`.
     - Core ops: `mlx_reshape`, `mlx_slice_update_inplace`, `mlx_take_axis`, `mlx_fast_rms_norm`, `mlx_matmul`, `mlx_quantized_matmul`, `mlx_add`, `mlx_multiply`, `mlx_zeros`, `mlx_astype`, `mlx_sigmoid`.
     - Custom Metal kernels: all 12 `mlx_fast_metal_kernel_*` configuration and apply functions.

3. **Zig Source-Level Drop-In (`quicksilver.mlx`, `src/mlx_compat/mlx.zig`):**
   - Provides MLX-style operations for Zig consumers. The SDK and C signature variants are distinct.
   - Covers `mlx_fast_rope`, `mlx_fast_scaled_dot_product_attention`, indexing, reductions, sorting, math ops, and safetensors I/O.
   - Zig consumers import `quicksilver.mlx` directly with zero `libmlxc` linkage.
   - Run `python3 scripts/abi/generate.py --write` after changing native functions and review the generated exports against the pinned header manifest.

4. **Language Bindings (`bindings/`):**
   - `bindings/swift/`: Swift Package Manager wrapper over `include/quicksilver.h`.
   - `bindings/python/`: Python `ctypes` wrapper over `libquicksilver`.

---

## 3. Math Parity and Determinism Contract

Quicksilver treats numerical accuracy and repeatability as hard gates before speed tuning.

### Precision Rules

- **Strict math mode**: Metal kernels compile with `MathMode.precise` (`MTLMathModeSafe` on macOS 15+) for norms, reductions, RoPE, attention, and quantized GEMMs. This disables fast-math reassociation where it changes rounding.
- **FP32 accumulation**: `bfloat16` inputs promote to `float32` inside `rmsNorm`, `softmaxAxis`, `sdpa`, `sigmoid`, `q4G64Gemm`, `q2G64Gemm`, `bf16GemmNn`, and `bf16GemmNt`. Kernels cast back to `bfloat16` on output.
- **MLX MSL prelude (`src/metal/qs_prelude.h`)**: Defines `bfloat16_t` math overloads (`abs`, `exp`, `log`, `sqrt`, `rsqrt`, `sin`, `cos`, `tanh`, `fma`, `min`, `max`). These match MLX `bf16_math.h` promotion semantics so custom Metal kernels (such as TurboNAX) compile unmodified.

### Determinism Rules

- **Zero float atomics**: Production kernels forbid floating-point atomics and thread-order-dependent reductions.
- **Fixed reduction order**: Every GEMM, quantized GEMM, norm, softmax, and attention kernel uses a fixed reduction order.
- **Mode invariance**: `ReplayGraph`, direct sessions, concurrent encoders, and serial encoders must produce identical bit patterns (0 units in the last place, or 0 ULP). Greedy decode hashes (`text_sha256`) must repeat identically across runs.

### Math Order Selection

`MathOrder` (`quicksilver.MathOrder`, `QsMathOrder`) selects between two deterministic reduction orders. The default mode, `fast_lossless` (`0`), uses Quicksilver's native fixed-order reductions for maximum speed and 0-ULP repeatability. The compatibility mode, `mlx` (`1`), matches MLX reduction order for cross-engine parity verification. Set `QUICKSILVER_MATH_ORDER=mlx` or `QUICKSILVER_MATH_ORDER=fast_lossless` in the environment to choose the default. Call `setMathOrder` (`qs_ext_set_math_order`) at runtime to override the environment value, or pass `-1` (`null`) to restore it.

### Verification Suites

- **Headless CPU tests**: `zig build test` runs unit tests for the core runtime and all 7 companion packages without touching GPU APIs.
- **Live GPU tests**: `zig build gpu-test` runs `src/gpu_tests.zig` on Apple Silicon Metal / NAX hardware to verify ops, quantized GEMMs, `ReplayGraph`, and determinism.

---

## 4. The `quick*` Package Ecosystem

Quicksilver organizes companion packages under `packages/`. Monorepo packages resolve by subpath and canonical SemVer git tag `<pkg>@X.Y.Z` (the parser also accepts `<pkg>/vX.Y.Z`).

| Package | Path | Role |
| :--- | :--- | :--- |
| **`quickpack` (`qpk`)** | `packages/quickpack/` | YAML package manager (`quickpack.yaml`, `quickpack.lock`) with monorepo `subdir:` support, SemVer tag resolution, per-endpoint `entrypoints:`, script runner, scanner (`qpk scan`), and agent skill (`qpk skill install`). |
| **`quickdevice`** | `packages/quickdevice/` | Probes hardware (macOS Metal + `sysctl`, Linux DRM/KFD and NVIDIA PCI), writes `quickdevice.yaml`, matches recipes deterministically, and exposes a C11 ABI (`packages/quickdevice/include/quickdevice.h`). |
| **`quickengine`** | `packages/quickengine/` | Standalone `mlx_serve_engine_v1` and `qs_engine_v1` C-ABI engine (`Threading.own_thread`, zero `libmlx` or `mlx-serve-kit` dependency) with `QsModelVtable` and deterministic sampling. |
| **`quickdraft`** | `packages/quickdraft/` | Speculative and tree drafting (`SpecTree`, up to 512 nodes via `[8]u64` ancestor bitsets, RoPE and attention masks, greedy and speculative verify). |
| **`quickbatch`** | `packages/quickbatch/` | Continuous `BatchScheduler` (chunked prefill and batched decode) and pinned Least Recently Used (LRU) `RadixPrefixCache`. |
| **`quickquant` (`qquant`)** | `packages/quickquant/` | Quantization toolkit across 27 formats (FP8, MXFP, NVFP4, HINT8/4L/4M, MLX Q8–Q2, GGUF K-quants, AWQ/GPTQ, NF4, BitNet), GGUF v3 and Safetensors I/O, calibration, Kullback-Leibler Divergence (KLD) / Perplexity (PPL) eval, and bit-budget allocation. |
| **`quickstream`** | `packages/quickstream/` | Multi-shard zero-copy weight streaming (`ShardIndex`, `WindowStreamer`, `HotSlabCache`), Direct Memory Access (DMA) `TransferRing`, lock-free `SpscTokenRing`, UTF-8 buffering, and OpenAI Server-Sent Events (SSE) formatting. |

### `quickpack` v2 Features

`packages/quickpack` provides four features for managing real deployments:

1. **Package Adapter Layer (`packages/quickpack/src/adapter.zig`)**: Fetches non-Quicksilver repositories (such as `ddalcu/mlx-serve`, `davidtai/turbonax`, or `ROCm/plasm`) from `quickpack.yaml`. Supported `adapter.kind` values are `native_quickpack` (`native`), `overlay` (`custom`), `cargo` (`rust`), `cmake` (`cpp`), `zig_pkg` (`zig`), `make`, `hf_model` (`hf`), and `raw_asset` (`raw`).
2. **License Policy and Attribution (`packages/quickpack/src/license.zig`)**: Applies a root `licenses:` policy (`check`, `allow`, `deny`) across direct and adapted dependencies. Setting `check: false` disables policy blocking while keeping attribution active. Run `qpk notices --write` or `qpk publish --tag` to generate `THIRD_PARTY_NOTICES.md`.
3. **External Device Recipes (`packages/quickpack/src/recipe.zig` and `recipes/*.yaml`)**: Recipe files sit outside `quickpack.yaml`. They override dependency revisions, environment variables, and settings when a host's `quickdevice.yaml` matches `target:` rules (for example, `recipes/m5-ultra-512.yaml` or `recipes/rdna4-gfx1201.yaml`).
4. **Dependency Patcher (`packages/quickpack/src/patcher.zig`)**: Applies fail-closed unified diff `.patch` files and file replacements to fetched dependencies before compilation. `quickpack.lock` records SHA-256 digests for verification.

---

## 5. Build Targets Reference

Run all build and GPU test commands on the target GPU host:

```sh
zig build test                                   # Headless CPU tests for core + all 7 quick* packages
zig build gpu-test -Doptimize=ReleaseFast        # Live Apple Silicon Metal + NAX GPU suite
zig build lib -Doptimize=ReleaseFast \
    -Dexport-mlx-abi=true                        # Build libquicksilver (33 qs_* + 257 mlx_* C symbols)
zig build backends -Doptimize=ReleaseFast        # Build quickmetal, quickcuda, quickrdna4, quickhip
zig build qpk -Doptimize=ReleaseFast             # Build Quickpack CLI
zig build qquant -Doptimize=ReleaseFast          # Build Quickquant CLI
zig build quickdevice -Doptimize=ReleaseFast     # Build Quickdevice CLI
zig build quickdevice-lib -Doptimize=ReleaseFast # Build libquickdevice + zig-out/include/quickdevice.h
```

For design background and benchmark targets, see [DESIGN.md](DESIGN.md).
