# Quicksilver: A Portable Drop-In MLX Alternative for LLM Inference

**Date:** 2026-12-14 | **Source:** `davidtai/quicksilver` (`main` @ `cd55bc4` + HAL & MLX-ABI working tree) | **Authors:** OpensourceWTF / CommunityServe engineering team | **Status:** Design document and Phase 1 reference

---

## Reading guide

This document preserves the original Metal migration rationale and benchmark context. For new work use the [engineering roadmap](EPIC.md), [Lean verification epic](LEAN-EPIC.md), [Metal execution design](METAL-DESIGN.md) and [Quickpack installation design](QUICKPACK-DESIGN.md). The execution design governs asynchronous lifetime and replay safety where the original walkthrough omits details.

## Summary

Quicksilver is a standalone Zig GPU compute runtime built as a drop-in alternative to MLX for large language model (LLM) inference. MLX rebuilds a C++ computation graph and allocates scratch buffers on every decode step, which adds CPU dispatch overhead during high-batch serving. Quicksilver removes the lazy graph layer and encodes compute dispatches directly into GPU streams using static scratch arenas and a replayable command list. It exposes two public namespaces: `quicksilver.mlx` matches the `mlx-c` C ABI for easy swapping, while `quicksilver.ext` adds static arenas, graph replay, GPU events, and fused LLM ops. A hardware abstraction layer (`backend.VTable`) separates high-level code from vendor runtimes so the same engine can target Apple Metal, NVIDIA CUDA, AMD HIP, and direct AMD RDNA 4 (GFX12) HSA-AQL queues. We have built the Phase 1 core runtime, 22 deterministic GPU kernels, 56 drop-in `mlx_*` C ABI functions, and unit and GPU test suites. Remote Apple M5 Ultra GPU verification, full model migration (Phases 2 through 4), and live CUDA/AMD backends remain pending.

---

## 1. Context: Why Build an MLX Alternative Instead of Patching MLX

MLX is an array framework built for general machine learning research on Apple Silicon. Its lazy engine records operations into a directed acyclic graph (DAG), sorts nodes, allocates buffers through a dynamic cache, and submits command buffers on demand. That design suits training scripts and prototypes where tensor shapes change often.

Production LLM serving repeats the same fixed layer stack thousands of times per second across steady batch sizes. During our Qwen4-35B-A3B serving work on an 80-core Apple M5 Ultra (512 GB unified memory), custom Metal kernels in our `turbonax` kernel library and `qwen4_hint8` model plugin replaced nearly all decode compute. Even so, MLX graph construction and buffer allocation still added large CPU overhead at batch size 64 (`B=64`).

We built a C++ `PrecompiledGraph` patch in `mlx` and `mlx-c` inside `mlx-serve` (our HTTP LLM server, `ddalcu/mlx-serve` pull request 1785) to bypass MLX graph overhead. That patch reached 5,049 tokens per second (tok/s) on a 64-stream web-app code generation decode workload (`B=64`, speculative draft width `W=5`) and 99.04 percent GPU compute utilization measured with Apple `xctrace`. Maintaining a C++ fork of `mlx` and `mlx-c` creates three ongoing costs:

- Every upstream MLX release forces a rebase of private C++ hooks against `metal-cpp` internals.
- Downstream deployments must ship a custom `mlx-serve` binary instead of running on stock unpatched `mlx-serve`.
- MLX still controls weight buffers, command-buffer splitting, and memory caching, which limits control over 1-million-token key-value (KV) pools and non-Apple GPUs.

Quicksilver solves the root cause by providing an `mlx-c` ABI-compatible compute runtime (`quicksilver.mlx` and `libquicksilver.dylib`) plus modern serving extensions (`quicksilver.ext`). Model plugins can swap in Quicksilver inside stock unpatched `mlx-serve` or run completely standalone without `mlx-serve`. We will keep pull request 1785 open until Quicksilver matches or beats its speed and bit-for-bit outputs on M5 Ultra.

---

## 2. System Architecture, Drop-In MLX ABI, and Multi-Backend HAL

Quicksilver organizes its stack into four software layers, a pluggable hardware abstraction layer (HAL), and two public API namespaces (`quicksilver.mlx` and `quicksilver.ext`).

![Quicksilver four-layer portable GPU architecture](diagrams/01_architecture.png)

### Public API Namespaces: `quicksilver.mlx` and `quicksilver.ext`

Separating compatibility from modern features shrinks downstream model code. Existing Zig or C engines written for `mlx-c` swap to `quicksilver.mlx` (or link `libquicksilver.dylib` built with `-Dexport-mlx-abi=true`) without rewriting model math. Modern LLM serving features that MLX lacks live cleanly under `quicksilver.ext` (`qs_ext_*` in C): static scratch `Arena`, `ReplayGraph`, `Event`, `WrapCache`, multi-backend `BackendKind` selection, and fused ops such as `embedTakeTile` and row-invariant `q4G64Gemm`.

### Layer 1: Multi-Backend Hardware Abstraction Layer (`src/backend/`)

This layer runs on the host CPU and maps one portable `VTable` (`src/backend/backend.zig`) onto four GPU targets. The `VTable` includes three optional native graph hooks (`graphInstantiate`, `graphLaunch`, `graphRelease`) alongside per-dispatch encoding hooks.

| Backend | Target Hardware | Native Runtime and Graph Replay | Status |
|---|---|---|---|
| **Apple Metal** (`metal.zig`, `qs_metal.{h,m}`) | Apple Silicon M1–M5 Ultra (unified memory) | Public `Metal.framework` and `Foundation.framework`; flat CPU replay into 1 `MTLCommandBuffer` | Phase 1 built |
| **NVIDIA CUDA** (`cuda.zig`) | NVIDIA RTX, Hopper, Blackwell | `libcuda` Driver API, NVRTC (`PTX`), and `CUgraph` (Phase 4 `VTable` hook) | Contract built; live impl Phase 4 |
| **Direct AMD RDNA 4 HSA-AQL** (`rdna4_hsa.zig`, `quickrdna4`) | AMD RDNA 4 (GFX12: `gfx1200`/`gfx1201`) | `/dev/kfd` or `libhsa-runtime64` AQL packet ring and LLVM `HSACO` binaries (`-mcpu=gfx1201`, Wave32, 64 KiB LDS/CU, RDNA 4 WMMA v2, dynamic VGPR; zero ROCm userspace bloat; Phase 4 `VTable` hook) | Contract built; live impl Phase 4 |
| **AMD ROCm / HIP** (`hip.zig`, `quickhip`) | Existing ROCm servers (CDNA MI300X and RDNA) | `libamdhip64` Driver API, `hipRTC` (`HSACO`), and `hipGraph_t` (Phase 4 `VTable` hook) | Contract built; live impl Phase 4 |

RDNA 4 (GFX12: `gfx1200`/`gfx1201`) is AMD's Wave32 GPU architecture with RDNA 4 WMMA v2 (FP8/BF16/FP16/INT8), 64 KiB LDS/CU, and dynamic VGPR allocation, while ROCm/HIP is AMD's general userspace stack. Supporting `rdna4_hsa` (`quickrdna4`) alongside `hip` lets Quicksilver drive RDNA 4 AQL queues directly without heavy ROCm dependencies while preserving `hip` for CDNA and older RDNA ROCm servers.

### Layer 2: Core Zig Runtime (`src/types.zig`, `src/device.zig`, `src/buffer.zig`, `src/arena.zig`, `src/encoder.zig`)

This layer runs on the host CPU and handles tensors, memory domains, and command encoding with zero heap allocation during steady-state decode.

- `Tensor` is a value view with a backend buffer handle, byte offset, optional host pointer, scalar `DType`, and up to 8 dimensions. It also carries an optional inline pointer for read-only metadata up to 4,096 bytes. View ops (`reshape`, `sliceDim0`) copy zero bytes.
- `Buffer` manages GPU memory across three domains (`unified_shared`, `device_local`, `host_pinned`). On unified memory (Apple Silicon and AMD Strix Halo), `copyFromHost` and `copyToHost` run direct `memcpy`. On discrete VRAM (NVIDIA and AMD CDNA), they invoke stream DMA copies.
- `Arena` owns one pre-allocated GPU `Buffer` and serves 256-byte-aligned scratch tensors via a bump pointer (`allocTensor`, `mark`, `restore`, `reset`).
- `WrapCache` wraps external unified-memory allocations (memory-mapped weight files or MLX arrays) into 16 KB page-aligned handles on unified-memory GPUs. Discrete-VRAM backends allocate `device_local` `Buffer` objects and transfer weights via `copyFromHost`.
- `Encoder` binds arguments and dispatches kernels. It returns checked Zig errors when a slot reaches Metal's 31-buffer limit, when `setBytes` is 0 or over 4,096 bytes, or when a grid or threadgroup size is invalid.

### Layer 3: Kernel Compilation and Graph Replay (`src/device.zig`, `src/custom_kernel.zig`, `src/replay.zig`)

This layer runs on the host CPU to compile multi-target kernels and replay recorded command lists.

- `PipelineCache` (`src/device.zig`) compiles `KernelBundle` sources (`.msl`, `.cuda_c`, `.hip_c`, or `.hsaco`) inside a thread-safe Wyhash map. On macOS, `qs_metal.m` picks Metal 4.1 on macOS 27+, Metal 4.0 on macOS 26+, Metal 3.2 on macOS 15, and Metal 3.1 otherwise.
- `custom_kernel` (`src/custom_kernel.zig`) generates MLX-compatible Metal Shading Language (MSL) wrappers (`bfloat16_t`, `float16_t`, `Limits<T>`, `elem_to_loc`, identifier-bounded shape/stride params, and 20 Metal attributes). It also handles MLX's `set_init_value` pre-fill via `dispatchWithInit` so `turbonax` and `qwen4_hint8` kernel bodies run without MSL rewrites.
- `ReplayGraph` (`src/replay.zig`) stores a flat array of `DispatchCmd` records with static buffer slots, inline constants, shared memory sizes, and patchable I/O slot IDs. Calling `enc.attachRecorder(&graph)` records dispatches automatically during step 1, and `graph.replay()` encodes repeat steps with zero allocations.

- `quicksilver.ext.llm` (`src/ext/llm.zig`, `src/metal/qs_llm.metal`), `KvPool` (`src/ext/kv_pool.zig`), and `DoubleBufferedScheduler` (`src/ext/scheduler.zig`) add 8 LLM-specific fused GPU kernels and managers: fused residual-add RMSNorm, fused SwiGLU/GeGLU, fused QK-RMSNorm + RoPE + in-place Paged KV append, deterministic Paged GQA FlashAttention (causal, sliding window, softcap), deterministic Softmax/Sigmoid MoE Top-K router, parallel lowest-index greedy argmax, GDN/DeltaNet recurrent step, paged KV block allocator, and ping-pong async round overlap.

### Layer 4: Deterministic Compute Primitives (`src/metal/qs_ops.metal`, `src/metal/qs_llm.metal`, `src/ops.zig`, `src/ext/llm.zig`)

This layer runs on the GPU. `src/metal/qs_ops.metal` defines 22 deterministic kernels across 8 op groups, exposed through 18 typed Zig wrappers in `src/ops.zig`. The set covers embedding gather with stream replication, root-mean-square normalization (`RMSNorm`), BF16 general matrix multiplication (`GEMM`), and row-invariant 4-bit quantized GEMM (`Q4-G64`, group size 64). It also provides strided 3D slice copy, two-input axis concatenation, elementwise ops, casts, sigmoid, tiling, strided copy, buffer fills, and causal or full Grouped Query Attention (GQA) scaled dot-product attention (`SDPA`).

---

## 3. Core Design Reasoning

Six engineering rules make Quicksilver suitable as a portable LLM inference runtime across Apple, NVIDIA, and AMD GPUs.

1. Direct encoding plus `ReplayGraph` removes runtime DAG overhead. Today, `ReplayGraph` loops over a flat command slice on the CPU into one `MTLCommandBuffer` on Metal. In Phase 4, the optional `VTable` graph hooks map that same recorded list to `CUgraph` on CUDA, `hipGraph_t` on HIP, and a pre-baked AQL ring on RDNA 4 HSA.
2. Static scratch arenas eliminate per-step allocator churn. Placing transient layer activations in `Arena` reuses the same physical GPU pages across every transformer layer with zero allocator locks.
3. Separate writable wrap and read-only inline paths prevent silent faults. On Apple Silicon, `wrapTensor` always produces a writable `MTLBuffer`, while `wrapReadOnlyInline` binds immutable 1 to 4,096 byte metadata through `setBytes` to avoid guard-page faults.
4. Deterministic math prevents decode drift. Every reduction kernel in `qs_ops.metal` accumulates in FP32 with fixed loop order and zero floating-point atomics. GEMM kernels reduce with `simd_shuffle_xor` butterfly trees, `RMSNorm` and `SDPA` use `simd_sum`, and `qs_q4_g64_gemm_bf16` is strictly row-invariant across batch sizes.
5. Hardware timeline events allow zero-stall incremental adoption. Stock unpatched `mlx-serve` provides `HostGpu.event_metal(ctx, start, &ev)` (returning an `id<MTLSharedEvent>` in `Event.object`) alongside `HostGpu.wait` and `HostGpu.signal`. Quicksilver bridges that handle via `Event.fromExternal` so MLX and Quicksilver synchronize on the GPU timeline without stalling the CPU.
6. Kernels query hardware capabilities from `DeviceInfo` instead of hardcoding them. `DeviceInfo` reports `warp_size` (32 on Metal, CUDA, and RDNA 4; 64 on CDNA), `has_unified_memory`, and `matrix_accel` (`apple_nax`, `nvidia_wmma`, `amd_rdna4_wmma`, `amd_mfma`).

---

## 4. Step-by-Step Decode Flow

The diagram and numbered steps below use matching step numbers to trace one decode round on Quicksilver.

![Quicksilver step-by-step decode execution and ReplayGraph flow](diagrams/02_execution_flow.png)

1. The engine binds inputs on the CPU. Persistent weights and KV pools stay resident in `Buffer` objects or cached `WrapCache` entries, while small read-only step inputs (1 to 4,096 bytes) bind inline via `wrapReadOnlyInline`.
2. The engine opens one command buffer with `ctx.beginCommandBuffer(true)`. If prior MLX or prefill work is still running, `cb.waitSharedEvent(ev, v)` orders the GPU queues without blocking the CPU. The engine then opens one compute encoder with `cb.beginCompute()`.
3. On the first step for a `(batch_size, query_len, context_bucket)` shape, the engine attaches `enc.attachRecorder(&graph)` and runs the layer loop once against static `Arena` scratch offsets. Each dispatch compiles missing shaders into `PipelineCache`, encodes immediately onto `enc` to execute step 1 on the GPU, and appends its `DispatchCmd` to `graph`.
4. On repeat steps for the same shape, the engine skips both the layer loop and `Arena` bump allocation. It calls `graph.replay(&enc, patch_tensors)` to patch dynamic I/O slots and encode every kernel directly onto the reused `Arena` offsets.
5. The engine closes the encoder with `enc.end()`, optionally encodes `cb.signalSharedEvent(ev, v + 1)`, and submits work via `cb.commitAsync()` (pipelined overlap) or `cb.commitAndWait()` (synchronous finish).
6. On unified memory, the host reads token IDs or logits directly via `tensor.hostSlice(...)`, or returns a zero-copy array to stock `mlx-serve` via `mlx_array_new_data_managed_payload`. On discrete GPUs, the host calls `Buffer.copyToHost`. The engine calls `arena.reset()` when switching to a different shape so that new shapes reuse the scratch buffer from offset 0.

---

## 5. Hardware and Software Requirements

The shipping Metal backend targets Apple Silicon Macs with unified memory. Intel Macs do not qualify because they lack unified Apple GPUs and Apple matrix units.

| Requirement | Apple Metal Baseline | Apple Metal NAX Tier (Primary) | Planned CUDA / AMD Tier |
|---|---|---|---|
| **Hardware** | Apple M1 (Apple7), M2 (Apple8), M3/M4 (Apple9) | Apple M5, M5 Max, M5 Ultra (Apple10, GPU gen >= 17) | NVIDIA RTX/Hopper/Blackwell; AMD RDNA 4 (GFX12) or CDNA (HIP) |
| **OS / Driver** | macOS 15+ (Metal 3.2); macOS 26+ (Metal 4.0 MPP simdgroup on Apple9) | macOS 26.2+ (Metal 4.0/4.1 hardware NAX) | Linux/Windows `libcuda`; Linux `/dev/kfd` HSA (RDNA 4) or ROCm |
| **Matrix Ops** | `simdgroup_matrix` (and MPP simdgroup on Apple9) | `MetalPerformancePrimitives` hardware NAX `matmul2d` | Tensor Cores (`WMMA`/`WGMMA`); RDNA 4 `WMMA v2` / CDNA `MFMA` |
| **Toolchain** | Zig 0.17.1 + public `Metal` and `Foundation` | Zig 0.17.1 + macOS 26 SDK | Zig 0.17.1 + NVRTC / LLVM AMDGPU (`HSACO`) |

---

## 6. Current Status and Target Baselines

Quicksilver Phase 1 is written and statically audited (`0` `zig_shadow.py` lint hits), and its live Apple M5 Ultra GPU verification is queued. Target speeds below match or beat our 2026-12-14 Qwen4-35B-A3B baselines measured on an 80-core Apple M5 Ultra (512 GB) against the `oMLX 0.8.5 · oQ4e-mtp` control engine.

| Comparable Workload | Control (`oMLX 0.8.5 · oQ4e-mtp`) | Current Patched Target (`PR 1785`) | Quicksilver Target (Stock `mlx-serve`) | Quicksilver Measured |
|---|---|---|---|---|
| **B=64 Web-App Code Decode (`W=5`)** | Not measured | 5,049 tok/s (`qwen4_hint4l.env`) | >= 5,049 tok/s (Phase 3) | Not measured |
| **B=1 16K Decode (Greedy)** | 245.1 tok/s | 278.2 tok/s | >= 278.2 tok/s (Phase 3) | Not measured |
| **16K Prefill (Greedy)** | 9,199 tok/s | 20,409 tok/s | >= 20,409 tok/s (Phase 4) | Not measured |
| **Bit-for-Bit Repeat Gate** | Not applicable | `identical=yes` (257t & 8,192t) | 0-ULP vs `PR 1785` & `identical=yes` | Not measured |

---

## 7. Roadmap, Main Gaps, and Remedies

Six gaps separate today's Phase 1 runtime from production serving across Apple, NVIDIA, and AMD GPUs. Quicksilver ships in four phases. Phase 1 delivers the core runtime, HAL, drop-in MLX-ABI layer, 22 base kernels, and 8 LLM-specific fused primitives. Phase 2 bridges the DFlash2 speculative drafter. Phase 3 moves 40-layer Qwen4 trunk decode onto Quicksilver inside stock `mlx-serve`. Phase 4 adds prefill, C/Swift/Python bindings, and live CUDA, Direct RDNA 4 (GFX12) HSA-AQL, and HIP backends.

| Gap | Impact | Concrete Remedy |
|---|---|---|
| **Remote M5 Ultra GPU test not yet run** | Phase 1 Metal, NAX, and `quicksilver.mlx` tests are only statically audited so far. | Execute the queued M5 Ultra `zig build test`, `zig build lib -Dexport-mlx-abi=true`, and `zig build gpu-test` suite (Issue 2). |
| **No on-disk `MTLBinaryArchive` PSO cache** | Cold server restarts recompile MSL shaders, raising first-request time to first token (TTFT). | Add `MTLBinaryArchive` disk caching in `qs_metal.m` keyed by device, OS build, and source hash (Issue 3). |
| **No high-M tiled NAX BF16 or Q4-G64 GEMM** | Current GEMM kernels use 1 row per threadgroup, underutilizing NAX units at `M = 64..4096`. | Add Metal 4.0 NAX `matmul2d` tiled BF16 and Q4-G64 kernels for `M > 16` in `qs_ops.metal` (Issue 3). |
| **Plugin session bridge not yet GPU-verified** | `quicksilver_bridge.zig` is written and lint-clean on `feat/quicksilver-metal`, but needs live M5 Ultra parity testing. | Run DFlash2 (Phase 2) and 40-layer trunk decode (Phase 3) 0-ULP parity and live throughput tests on stock `mlx-serve` (Issues 4 and 5). |
| **CUDA, Direct RDNA 4 HSA-AQL, and HIP backends are stubs** | Only Apple Metal executes live GPU kernels today. | Implement `cuda.zig`, `rdna4_hsa.zig`, and `hip.zig` (including `VTable` native graph hooks) on target Linux GPUs (Issue 11). |
| **Complete C/Swift/Python bindings pending** | `libquicksilver.dylib` exports 11 `qs_ext_*` and 55 `mlx_*` C symbols, but lacks Swift and Python packages. | Finish `include/quicksilver_ext.h` coverage and add thin Swift and Python zero-copy wrappers (Issue 9). |

---

## Engineering Details (Collapsible Reference)

<details>
<summary>1. Extended M5 Ultra Baseline Table and Run Log IDs</summary>

Additional 2026-12-14 baselines measured on `qualification-host-1` (80-core Apple M5 Ultra, 512 GB):

| Comparable Workload | Control (`oMLX 0.8.5 · oQ4e-mtp`) | Current Patched Target (`PR 1785`) | Quicksilver Target | Source Run IDs |
|---|---|---|---|---|
| **B=64 Web-App Code Decode (pub sweep)** | Pending (`000000883`) | 4,969.8 tok/s | >= 4,969.8 tok/s | `000000875` |
| **B=64 Hard TUI Decode** | Pending (`000000883`) | 3,140 tok/s (`qwen4_hint4l.env`); 3,054.5 tok/s (`875`) | >= 3,140 tok/s | `000000875` |
| **B=1 Short-Context Web Decode** | 354.0 tok/s | 427 tok/s (`qwen4_hint4l.env`) | >= 427 tok/s | `000000877` |
| **1M (`1,032,192`) Prefill (Greedy)** | 5,734 tok/s | 12,764 tok/s | >= 12,764 tok/s | `000000874`, `000000882` |
| **1M (`1,032,192`) Decode (Greedy)** | 83.8 tok/s | 223.9 tok/s | >= 223.9 tok/s | `000000874`, `000000882` |
| **GPU Compute Util (`B=64`)** | Not measured | 99.04% (`xctrace`) | >= 99.0% | `qwen4_hint4l.env` |

Queued Phase 1 remote M5 Ultra test job: `boxq` job `000000901-quicksilver-phase1-gputest`.

</details>

<details>
<summary>2. Exact Stock-MLX Op Elimination Inventory (Qwen4-35B-A3B)</summary>

Auditing `qwen4_hint8` (`opt-wave23-stacked`) and `turbonax` (`opt-gdn-inplace`) identified every remaining stock MLX compute op in decode:

- DFlash2 drafter (`B=1` and `B=2..64`, 5 layers): 5 stock MLX compute ops remain (`mlx_take_axis`, `mlx_fast_rms_norm`, `mlx_matmul` BF16 for conv and selector projections, `mlx_quantized_matmul` Q4-G64, and one 3D strided slice copy). All 9 custom `msv_q4dflash2_*` and TurboNAX stages (`dyn_conv_v2`, `dyn_conv_finish_rmsnorm_v2`, `qkv_norm_rope`, `attn_pool`, `swiglu`, Q2+HINT8 LM head, `greedy_select_fork_batch`, `gather_taps5`, `ring_write_batch`) already run as custom Metal kernels.
- Batched 40-layer trunk decode (`B=2..64` with `MLX_SERVE_QWEN4_GROUP_KV_POOL=1`, `MLX_SERVE_QWEN4_BPG_INPLACE_GDN=1`, `TNX_GDN_EPI11_INPLACE=1`, `MLX_SERVE_QWEN4_QSA_SCORE_POOLED=1`, `MLX_SERVE_QWEN4_PLE_GPU_GATHER=1`, `MLX_SERVE_QWEN4_MOE_H4L_REGDIRECT=1`, and `MLX_SERVE_QWEN4_HC_SMALLM_NAX=1`): only 2 stock MLX compute ops remain across all 40 layers (`mlx_take_axis` plus `mlx_tile` at Segment 0), which fuse into 1 `qs_embed_take_bf16` (`tile_copies=4`, `ops.embedTakeTile`) dispatch. All Hyper-Connection (HC), Per-Layer Embedding (PLE), Gated DeltaNet (GDN), MoE, Query-Sparse Attention (QSA), and LM head ops are already custom Metal.
- Solo 40-layer trunk decode (`B=1`): 3 stock MLX compute ops remain: Segment 0 `embedTakeTile`, PLE `conv_cat` (`qs_concat2_bf16`), and short-context `< 2048` dense QSA fallback (`qs_dense_sdpa_bf16`).

</details>

<details>
<summary>3. Complete Phase 1 Source File Map and Metal Shim Rules</summary>

Apple Metal shim safety rules (`src/c/qs_metal.h`, `src/c/qs_metal.m`):
1. Object-creating, object-releasing, and command-buffer C functions wrap their bodies in `@autoreleasepool` so background threads do not leak Metal objects. Lightweight getters and hot encoder calls omit it to avoid per-dispatch cost.
2. All 34 C shim functions carry hidden visibility (`QS_HIDDEN`) so plugin dynamic libraries never collide with the host binary.
3. Quicksilver initializes a GPU device only when callers create a `Device` or `Context`, so headless unit tests pass without a GPU.
4. `qs_metal.m` enables `supports_nax` on macOS 26+ devices supporting `MTLGPUFamilyApple9` (covering Apple9 MPP simdgroup execution and Apple10 hardware NAX).

| File | Responsibility |
|---|---|
| `build.zig`, `build.zig.zon` | Zig 0.17.1 package exporting `quicksilver`, `test`, `gpu-test`, and `lib` (`-Dexport-mlx-abi=true`). Links `Metal` and `Foundation` on macOS only. |
| `src/root.zig` | Public library root re-exporting `ext`, `mlx`, `backend`, and `Context`. |
| `src/ext/root.zig` | Public `quicksilver.ext` namespace exposing modern LLM serving extensions beyond MLX. |
| `src/mlx_compat/mlx.zig`, `c_abi.zig`, `include/quicksilver_ext.h` | Drop-in `mlx-c` ABI layer (56 `callconv(.c)` `mlx_*` functions) and exportable `qs_ext_*` C ABI. |
| `src/backend/backend.zig`, `metal.zig`, `cuda.zig`, `hip.zig`, `rdna4_hsa.zig` | Multi-backend `VTable` (including optional native graph hooks), macOS-gated Metal implementation, and CUDA / HIP / Direct RDNA 4 (GFX12) HSA-AQL contracts. |
| `src/c/qs_metal.h`, `src/c/qs_metal.m` | 34 hidden-visibility Obj-C ARC functions over public `<Metal/Metal.h>`. |
| `src/metal/qs_prelude.h`, `src/metal/qs_ops.metal` | MLX-compatible MSL prelude and 22 deterministic GPU kernels across 8 op groups (`embed_take`, `rms_norm`, `bf16_gemm`, `q4_g64_gemm`, `strided_slice`, `concat2`, `elemwise/fill/cast/sigmoid/tile/copy_strided`, `dense_sdpa`). |
| `src/types.zig` | Scalar `DType` (packed formats travel as raw `uint32`/`uint8`/`int8` buffers), `Tensor` (`patch_id`, `patch_rel_offset`), and IEEE-754 round-to-nearest-even conversion between float32 and bfloat16. |
| `src/device.zig`, `src/buffer.zig`, `src/arena.zig`, `src/encoder.zig` | `Device`, `Stream`, `Event`, `PipelineCache` (length-prefixed Wyhash), `Buffer` (`copyFromHost`/`copyToHost`), `WrapCache` (`wrapTensor`, `wrapReadOnlyInline`, draining `invalidateRange`), `Arena`, and `Encoder` (with `attachRecorder`). |
| `src/custom_kernel.zig`, `src/ops.zig`, `src/replay.zig` | MLX-compatible MSL wrapper (`dispatchWithInit`), 18 typed `ops` wrappers over `KernelBundle`, and zero-allocation `ReplayGraph`. |
| `src/tests.zig`, `src/gpu_tests.zig` | Headless CPU unit suite and live Apple Silicon Metal + NAX + `quicksilver.mlx` parity suite. |

</details>

<details>
<summary>4. Smaller Gaps and Target LLM Architecture Coverage</summary>

- Supported architectures (Phase 4 target): Dense and GQA Transformers (Llama, Qwen, Gemma, Mistral), Mixture-of-Experts (Qwen4, DeepSeek, Mixtral), Hybrid Linear Attention / State Space Models (GDN, Mamba, KDA), and Speculative Decoding (DFlash2, Multi-Token Prediction / MTP, Eagle) with Rotary Position Embedding (RoPE) and SwiGLU activations.
- FP16 and INT8 kernel variants in `qs_ops.metal`: add `half` instantiations alongside `bfloat16_t` (Issue 8).
- Per-dispatch GPU profiling: add optional `MTLCounterSampleBuffer` timestamp capture gated behind `QUICKSILVER_PROFILE=1` (Issue 10).
- `PipelineCache` memory cap: add an LRU eviction bound and `clear()` hook on model unload (Issue 10).
- Zero-copy `safetensors` loader: add `src/weights.zig` to map 16 KB page-aligned weight files straight into `WrapCache` (Issue 7).

</details>

---

## Terms

| Term | Plain Definition |
|---|---|
| **AQL Packet** | Hardware dispatch packet queued directly to an AMD GPU ring buffer via `/dev/kfd` HSA without ROCm/HIP overhead. |
| **Arena** | One pre-allocated GPU memory block handed out sequentially via a bump pointer and reset between steps. |
| **DAG** | Directed Acyclic Graph of pending tensor operations built by lazy frameworks like MLX before GPU execution. |
| **DFlash2** | Five-layer speculative drafter model that proposes candidate token trees for Qwen4 verification. |
| **GDN** | Gated DeltaNet linear-attention recurrent layer used in 30 of Qwen4-35B-A3B's 40 layers. |
| **HSACO** | AMD GPU compiled ELF code object generated by LLVM for RDNA or CDNA execution. |
| **HINT4L / HINT8** | Hadamard-rotated 4-bit and 8-bit quantized weight formats accelerated by `turbonax`. |
| **MSL** | Apple's C++-based Metal Shading Language compiled to GPU binaries by Metal. |
| **NAX** | Neural Accelerator matrix units on Apple M5 (Apple10) GPUs accessed via Metal 4.0 `MetalPerformancePrimitives`. |
| **PSO** | Compiled GPU compute pipeline binary (`MTLComputePipelineState` on Metal, `CUfunction` on CUDA). |
| **QSA** | Query-Sparse Attention layer used in 10 of Qwen4-35B-A3B's 40 layers. |
| **`ReplayGraph`** | Flat recorded list of GPU dispatches and patchable I/O slots that replays with zero heap allocations. |
| **0-ULP** | Zero Units in the Last Place: bit-for-bit identical floating-point output across implementations or repeated runs. |

---

## Sources

- Quicksilver repository and issues: https://github.com/davidtai/quicksilver (Issues 1 through 11)
- Local Quicksilver tree: `/Users/davidtai/projects/OpensourceWTF/quicksilver/`
- `qwen4_hint8` plugin (`opt-wave23-stacked` & `feat/quicksilver-metal`): `/Users/davidtai/projects/OpensourceWTF/.worktrees/cs/feat-quicksilver-metal/plugins/qwen4_hint8/`
- `turbonax` kernel library (`opt-gdn-inplace`): `/Users/davidtai/projects/OpensourceWTF/.worktrees/turbonax/opt-gdn-inplace/`
- Precedent Obj-C Metal shim in CI: `plugins/turboexl3_glm53f/build.zig` and `plugins/turboexl3_glm53f/src/csrc/glm53f_gpu_warm.m`
- M5 Ultra 512 GB baseline config and runs (`qualification-host-1`, 2026-12-14): `qwen4_hint4l.env` and `qualification-host-1:~/qwen4-work/final-bench/results/` (`000000870`, `000000874`, `000000875`, `000000877`, `000000878`, `000000882`, `000000883`)
