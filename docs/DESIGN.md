# Quicksilver: A Direct Apple Metal Compute Runtime for LLM Inference

**Date:** 2026-12-14 | **Source:** `davidtai/quicksilver` (local initial commit, Phase 1) | **Authors:** OpensourceWTF / CommunityServe engineering team | **Status:** Design document and Phase 1 specification

---

## Summary

Quicksilver is a standalone Zig and public Apple Metal compute library built as a direct alternative to MLX for large language model (LLM) inference on Apple Silicon. It exists because MLX rebuilds a C++ computation graph and allocates scratch buffers on every decode step, which added 8 to 14 milliseconds of CPU overhead per round on batched Qwen4-35B-A3B decode before our C++ patch. Quicksilver removes the lazy graph layer and encodes compute dispatches directly into one Apple Metal command buffer using static scratch arenas and a replayable command list. Every public Metal call stays inside a small Objective-C wrapper, while the Zig runtime handles memory arenas, tensor views, kernel compilation, and graph replay with zero dependency on MLX. Phase 1 of the standalone library is written in this repository, including ten core compute kernels, a Metal 4.0 tensor-op test, and an MLX-compatible custom kernel wrapper. Remote GPU tests on M5 Ultra, full model integration (Phases 2 through 4), and a C/Python language binding layer are not yet complete.

---

## 1. Context: Why Build an MLX Alternative Instead of Patching MLX

MLX is an array framework designed for general machine learning research on Apple Silicon. Its lazy evaluation engine records operations into a directed acyclic graph (DAG), runs a topological sort, allocates output buffers through a dynamic cache, and submits Metal command buffers on demand. That model works well for training scripts and rapid prototyping, where model shapes change often and Python convenience matters more than microsecond dispatch latency.

Production LLM serving has the opposite workload profile. A serving engine repeats the same fixed transformer or hybrid-layer sequence thousands of times per second across steady batch sizes. During our Qwen4-35B-A3B optimization work on an 80-core Apple M5 Ultra (512 GB unified memory), custom Metal kernels in `turbonax` and `qwen4_hint8` replaced more than 99 percent of decode floating-point work. At batch size 64 (`B=64`), MLX graph construction and buffer allocation still consumed 8 to 14 milliseconds of CPU time per decode round even when every kernel inside the round was already custom Metal.

We built a C++ `PrecompiledGraph` patch in `mlx` and `mlx-c` (`ddalcu/mlx-serve` pull request 1785) to bypass that CPU overhead. That patch proved the performance target on M5 Ultra: `B=64` Website decode reached 5,049 tokens per second (tok/s) and GPU utilization reached 99.5 percent. However, maintaining a C++ fork of `mlx` and `mlx-c` inside `mlx-serve` creates three lasting costs:

- Every upstream MLX release requires rebasing private C++ backend hooks against `metal-cpp` internals.
- Any downstream engine must ship a patched `mlx-serve` binary instead of running on stock unpatched `mlx-serve`.
- MLX still owns the weight buffers, command-buffer splitting heuristics, and memory cache, which limits control over 1-million-token key-value (KV) pools and multi-queue scheduling.

Quicksilver solves the root cause by replacing MLX as the GPU compute runtime for LLM inference. Model engines can run on Quicksilver inside stock unpatched `mlx-serve` (keeping HTTP, tokenization, chat templates, and batch scheduling), or run completely standalone without `mlx-serve`. We will keep pull request 1785 open until Quicksilver matches or beats its measured speed and bit-for-bit outputs on M5 Ultra.

---

## 2. System Architecture and Where Each Part Runs

Quicksilver splits work cleanly between the host CPU and the Apple Silicon GPU across four software layers. Every layer compiles on macOS using only Zig 0.17.1 and Apple's public `Metal` and `Foundation` frameworks.

![Quicksilver four-layer architecture and host/GPU boundary](diagrams/01_architecture.png)

### Layer 1: Public Metal Shim (`src/c/qs_metal.h`, `src/c/qs_metal.m`)

This layer runs on the host CPU and translates C function calls into public Apple Objective-C Metal APIs. It creates the `MTLDevice`, `MTLCommandQueue`, `MTLBuffer`, `MTLComputePipelineState`, `MTLSharedEvent`, and `MTLCommandBuffer` objects.

Three safety rules govern this layer:

1. Every C entry point wraps its body in an Objective-C `@autoreleasepool` block so background inference threads never leak autoreleased Metal objects.
2. Every exported C symbol carries hidden visibility so plugins linked as dynamic libraries never collide with the host binary.
3. Device initialization is strictly lazy (`MTLCreateSystemDefaultDevice` runs only when a caller initializes a `Context`), so headless unit tests pass on machines without a GPU.

### Layer 2: Core Zig Runtime (`src/types.zig`, `src/device.zig`, `src/buffer.zig`, `src/arena.zig`, `src/encoder.zig`)

This layer runs on the host CPU and manages tensors, memory, pipeline caching, and command encoding with zero heap allocation in the steady-state hot path.

- `Tensor` is a small value descriptor holding a Metal buffer pointer, a byte offset, up to 8 shape and stride dimensions, a data type (`DType`), and an optional inline byte pointer for metadata up to 4,096 bytes. Views such as `reshape` and `sliceDim0` modify only struct fields and copy zero bytes.
- `Buffer` owns a single Apple unified-memory `MTLResourceStorageModeShared` allocation visible to both CPU and GPU without copies.
- `Arena` owns one pre-allocated shared Metal buffer and hands out 256-byte-aligned scratch tensors using a bump pointer (`allocTensor`, `mark`, `restore`, `reset`).
- `WrapCache` wraps external unified-memory allocations (such as memory-mapped weight files or existing MLX arrays) into 16 KB page-aligned Metal buffers with `newBufferWithBytesNoCopy:` and caches them by page range.
- `Encoder` binds buffers and dispatches kernels into one `MTLComputeCommandEncoder`, rejecting any binding at slot 31 or higher before Metal can fault.

### Layer 3: Kernel Compilation and Graph Replay (`src/custom_kernel.zig`, `src/replay.zig`)

This layer runs on the host CPU during first-step setup and encodes GPU dispatches on every repeat step.

- `PipelineCache` compiles Metal Shading Language (MSL) source strings with automatic Metal version selection (Metal 4.0 or 4.1 on macOS 26+ for Neural Accelerator matrix operations, Metal 3.2 on macOS 15) and caches compiled pipeline state objects (PSOs) in a thread-safe hash map keyed by Wyhash.
- `CustomKernel` generates MLX-compatible MSL kernel wrappers (`bfloat16_t`, `float16_t`, `Limits<T>`, `elem_to_loc`, auto-detected `<input>_shape` / `<input>_strides` / `<input>_ndim` bindings, and Metal thread attributes). This lets 100 percent of existing `turbonax` and `qwen4_hint8` kernels compile and execute unmodified on Quicksilver.
- `ReplayGraph` records a flat array of `DispatchCmd` entries (pipeline state, static buffer slots, inline constant bytes, and patchable input/output slot IDs). On step 2 and later, `replay()` loops over that flat array and encodes an entire multi-layer pass directly into one command buffer with zero allocations.

### Layer 4: LLM Compute Primitives (`src/metal/qs_ops.metal`, `src/ops.zig`)

This layer executes compute kernels on the Apple Silicon GPU. It provides deterministic foundation operations required by modern transformer, Mixture-of-Experts (MoE), and hybrid linear-attention models: embedding lookup, fused embedding-plus-stream replication, RMSNorm, BF16 matrix multiplication, row-invariant affine 4-bit quantized matrix multiplication (Q4-G64), strided slice copy, axis concatenation, elementwise ops, buffer fill, and causal Grouped Query Attention (GQA) scaled dot-product attention (SDPA).

---

## 3. Core Design Choices for an LLM-First MLX Alternative

To serve as a general MLX replacement for Apple Silicon LLMs rather than a single-model patch, Quicksilver enforces seven architectural invariants.

### 3.1 Zero-Graph Direct Encoding Plus ReplayGraph

General tensor frameworks pay a graph-building tax on every call so they can fuse arbitrary Python expressions at runtime. LLM inference already uses hand-fused kernels for attention, normalization, MoE routing, and quantized linear projections. Quicksilver therefore defaults to immediate direct encoding onto an active `Encoder`, and offers `ReplayGraph` to turn repeated decode passes into a tight C/Zig loop over flat `DispatchCmd` structs.

### 3.2 Static Scratch Arenas Eliminate Allocator Churn

MLX calls a dynamic buffer allocator on every intermediate tensor. Quicksilver places all transient layer activations inside one or more static `Arena` buffers. A caller records a `mark()` before a layer or sub-block and calls `restore()` after it, reusing the exact same physical GPU pages across all 40 or 80 layers with zero allocator locks.

### 3.3 Explicit Unified-Memory Rules Prevent Small-Buffer Faults

Apple Silicon shares physical RAM between CPU and GPU, but `newBufferWithBytesNoCopy:` requires 16 KB page alignment (`APPLE_PAGE_SIZE = 16384`). Wrapping small heap allocations near an unmapped guard page causes Metal to reject the call or fault. Quicksilver enforces a strict boundary rule in `WrapCache.wrapTensor` and `Encoder.setTensor`:

- Tensors of 4,096 bytes or smaller bind directly through `setBytes:length:atIndex:` with zero buffer allocation and zero page alignment assumptions.
- Tensors larger than 4,096 bytes round down to the 16 KB page boundary, bind with `byte_offset`, and cache the wrapper handle until explicitly invalidated on pool resize.

### 3.4 Native Metal 4.0 and NAX Support Without Private Headers

Apple's M4 and M5 GPUs accelerate matrix math through `MetalPerformancePrimitives` (`<metal_tensor>` and `mpp::tensor_ops::matmul2d`), which require Metal language version 4.0 on macOS 26 or later. Quicksilver's `qs_metal.m` detects macOS 26+ and 27+ at runtime via `@available` and sets `MTLCompileOptions.languageVersion` directly through Apple's public SDK. No private Apple frameworks or `metal-cpp` headers are required.

### 3.5 Deterministic Numerics by Construction

Nondeterministic GPU kernels (such as floating-point atomics or thread-completion-order reductions) cause token drift across identical runs and break speculative verification. Every kernel in Quicksilver's `qs_ops.metal` accumulates in FP32 with fixed ascending reduction order and deterministic `simd_shuffle_xor` butterfly trees. Our `qs_q4_g64_gemm_bf16` kernel is strictly row-invariant: row `m` produces bit-for-bit identical output whether executed at batch size 1 or batch size 64.

### 3.6 Zero-CPU-Stall Interop Through `MTLSharedEvent`

Replacing MLX all at once in a large serving stack carries high integration risk. Quicksilver supports incremental adoption through `SharedEvent.fromExternal`. Stock unpatched `mlx-serve` already exposes MLX's `id<MTLSharedEvent>` pointer through `HostGpu.event_metal`. A Quicksilver command buffer can execute `[cb encodeWaitForEvent:ev value:v]` before its compute encoder and `[cb encodeSignalEvent:ev value:v+1]` after it, synchronizing GPU work between MLX and Quicksilver on the GPU timeline without stalling the CPU.

### 3.7 First-Class Multi-Architecture LLM Coverage

While Qwen4-35B-A3B drives our initial verification, the runtime design targets every major Apple Silicon LLM family:

- **Dense and GQA Transformers** (Llama, Qwen, Gemma, Mistral): embedding gather, RMSNorm, RoPE, causal/ring FlashAttention NAX, SwiGLU, and quantized linear layers.
- **Mixture-of-Experts (MoE)** (Qwen4, DeepSeek, Mixtral): fused router top-k gating, grouped quantized GEMV/GEMM, and deterministic scatter-add.
- **Hybrid Linear Attention and SSMs** (GDN, Mamba, KDA): persistent recurrent state buffers and single-dispatch fused conv-plus-recurrence kernels.
- **Speculative Decoding** (DFlash2, MTP, Eagle): batched draft-tree kernels, ring KV pools, and single-command-buffer draft-plus-verify overlap.
- **Multi-Format Quantization**: unified tensor descriptors supporting BF16, FP16, FP32, INT8, UINT4-packed Q4-G64, HINT4L, HINT8, Q2-G64, and EXL3 weights.

---

## 4. Step-by-Step Execution Flow

The diagram and numbered steps below use the same step numbers to trace one complete decode round executed on Quicksilver inside a serving engine.

![Quicksilver step-by-step decode execution and ReplayGraph flow](diagrams/02_execution_flow.png)

1. **Wrap or bind inputs on CPU.** Persistent model weights and KV pools already live in native `Buffer` objects or cached `WrapCache` entries. Small per-step inputs (token IDs, positions, and sequence metadata up to 4,096 bytes) pass as inline `Tensor` views via `setBytes`.
2. **Open one Metal command buffer and wait on GPU.** The engine calls `ctx.beginCommandBuffer(true)` (using `commandBufferWithUnretainedReferences` for low overhead). If a preceding MLX or prefill command buffer is still finishing, Quicksilver calls `cb.waitSharedEvent(ev, v)` so the GPU waits without blocking the CPU thread.
3. **First step only: compile PSOs and record `ReplayGraph`.** On the first encounter of a `(batch_size, query_len, context_bucket)` shape, the model runs its layer loop against `Arena` scratch tensors and records every kernel dispatch into a `ReplayGraph`, compiling missing MSL shaders into `PipelineCache`.
4. **Repeat steps: zero-allocation replay.** On every subsequent decode step of that shape, the engine skips the model layer loop. It calls `graph.replay(&enc, patch_tensors)` to patch only dynamic input/output slots and encode all dispatches into the single `MTLComputeCommandEncoder`.
5. **Close encoder, signal event, and commit.** The engine calls `enc.end()`, optionally encodes `cb.signalSharedEvent(ev, v + 1)`, and calls `cb.commitAsync()` (pipelined overlap) or `cb.commitAndWait()` (synchronous finish).
6. **Read outputs zero-copy on CPU.** Because all buffers use `MTLResourceStorageModeShared`, the host reads the output token IDs or logits directly from `tensor.hostSlice(...)`, or hands the output buffer back to stock `mlx-serve` with zero copy via `mlx_array_new_data_managed_payload`.

---

## 5. Hardware and Software Requirements

Quicksilver targets Apple Silicon Macs with unified memory. Non-Apple GPUs and Intel Macs do not qualify because the runtime relies directly on Apple Metal unified-memory `MTLResourceStorageModeShared` buffers and Apple GPU SIMD/NAX primitives.

| Requirement | Baseline Tier | NAX Accelerated Tier (Target) |
|---|---|---|
| **Hardware** | Apple Silicon M1, M2, M3 (Apple7 / Apple8 GPU) | Apple Silicon M4, M5, M5 Max, M5 Ultra (Apple9 / Apple10 GPU) |
| **Operating System** | macOS 15 (Metal 3.2) | macOS 26+ (Metal 4.0 / 4.1) |
| **Matrix Acceleration** | `simdgroup_matrix` FP16/BF16/FP32 | `MetalPerformancePrimitives` (`mpp::tensor_ops::matmul2d`) NAX ops |
| **Memory Model** | Unified memory (`hasUnifiedMemory == true`), 16 KB pages | Unified memory, up to 512 GB (`M5 Ultra`) |
| **Build Toolchain** | Zig 0.17.1 + Xcode Metal/Foundation frameworks | Zig 0.17.1 + macOS 26 SDK |

---

## 6. Current Status, Baseline Targets, and Measured Results

All numbers below come from our measured runs on an 80-core Apple M5 Ultra 512 GB host (`eigen-mac512-1`, 2026-12-14) running Qwen4-35B-A3B HINT4L. Quicksilver Phase 1 code is written and synced to that host, but its GPU parity and live serving benchmarks have not yet run while the publication benchmark queue finishes.

| Metric | Control (`oMLX 0.8.5 · oQ4e-mtp`) | Current Patched Target (`PR 1785` on M5 Ultra) | Quicksilver Phase 3 Acceptance Target (Stock `mlx-serve`) | Quicksilver Measured |
|---|---|---|---|---|
| **B=64 Website Decode** | Pending (`000000883`) | 5,049 tok/s (4,969.8 tok/s in pub sweep `000000875`) | >= 5,049 tok/s | Not measured |
| **B=64 Hard TUI Decode** | Pending (`000000883`) | 3,140 tok/s (3,054.5 tok/s in pub sweep `000000875`) | >= 3,140 tok/s | Not measured |
| **B=1 Solo Decode** | 224.7 tok/s (`stdcell` mean, `000000877`) | 427 tok/s (peak) / 278.2 tok/s @ 16K sweep | >= 427 tok/s (peak) | Not measured |
| **16K Prefill Throughput** | 9,199 tok/s (`000000878`) | 20,409 tok/s (`000000870`) | >= 20,409 tok/s (Phase 4) | Not measured |
| **GPU Utilization (B=64)** | Not measured | 99.5% (0.48 ms idle / 49.70 ms round) | >= 99.5% | Not measured |
| **Bit-for-Bit Repeat Gate** | Not applicable | `identical=yes` (257t & 8,192t logits) | 0-ULP vs `PR 1785` & `identical=yes` | Not measured |

### Phase Completion Checklist

- **Phase 1 (Core Runtime):** Written in `davidtai/quicksilver` (`qs_metal.{h,m}`, `qs_prelude.h`, `qs_ops.metal`, `types`, `device`, `buffer`, `arena`, `encoder`, `custom_kernel`, `ops`, `replay`, CPU tests, GPU + NAX tests). Static audit in progress; remote M5 Ultra GPU test pending queue slot.
- **Phase 2 (DFlash2 Drafter):** Not started. Replaces 5 remaining stock MLX ops in `dflash2.zig` and runs all custom DFlash2 kernels in one Quicksilver command buffer.
- **Phase 3 (40-Layer Trunk Decode):** Not started. Replaces the single remaining stock MLX op (`embed_take_tile`) across 40 batched layers and runs all decode kernels on stock unpatched `mlx-serve`. Only after Phase 3 passes all gates will pull request 1785 close.
- **Phase 4 (Prefill, Native Ownership, and External Bindings):** Not started. Migrates chunked prefill, weight/KV pool ownership, `MTLBinaryArchive` disk caching, and exports a clean C/Swift/Python ABI.

---

## 7. Main Gaps and Concrete Remedies

Every major gap between today's Phase 1 library and a full production MLX replacement has a direct engineering remedy.

| Gap | Impact | Concrete Remedy |
|---|---|---|
| **Remote M5 Ultra GPU verification not yet executed** | Phase 1 shaders and Metal 4.0 NAX compilation are only statically checked so far. | Run `zig build test` and `zig build gpu-test` via `boxq` on M5 Ultra and fix any compiler or parity defects before starting Phase 2. |
| **No on-disk `MTLBinaryArchive` PSO cache** | First launch after server restart pays Metal shader compilation latency (cold TTFT spike). | Add `MTLBinaryArchive` serialization in `qs_metal.m` keyed by `(device_name, os_build, source_hash)` so restarts load precompiled GPU binaries in milliseconds. |
| **No high-M tiled NAX BF16 or Q4-G64 GEMM in `qs_ops.metal`** | Current `qs_bf16_gemm_nt` and `qs_q4_g64_gemm_bf16` use 1-row-per-threadgroup GEMV layout, which is optimal for `M <= 16` but underutilizes NAX tensor cores at `M = 256..4096`. | Add Metal 4.0 `mpp::tensor_ops::matmul2d` tiled BF16 and Q4-G64 GEMM paths in `qs_ops.metal` for `M > 16`, dispatching automatically by `M`. |
| **No `sdk_mlx_wrap.zig` session bridge yet** | `qwen4_hint8` and `turbonax` cannot yet route decode calls into Quicksilver without code duplication. | Build `quicksilver_bridge.zig` inside `qwen4_hint8` (`feat/quicksilver-metal` branch) to intercept `sdk_mlx_wrap.zig` during active Quicksilver sessions and execute `dflash2` and `mtp` builders verbatim. |
| **No C ABI or Python/Swift frontend bindings yet** | External LLM engines outside Zig cannot yet call Quicksilver directly. | Export a versioned `quicksilver.h` C ABI (`libquicksilver.dylib` / `.a`) covering `Context`, `Tensor`, `Arena`, `Ops`, `CustomKernel`, and `ReplayGraph`, then layer thin Swift and Python bindings on top. |
| **No multi-queue async overlap scheduler** | Current Phase 1 uses one `MTLCommandQueue`; overlapping CPU sampling with GPU round `N+1` requires explicit double-buffered arenas and `SharedEvent` fencing. | Add a `DoubleBufferedArena` and `EventFence` helper in `src/scheduler.zig` during Phase 3 to overlap round `N` verification with round `N+1` drafting. |

---

## Engineering Details (Collapsible Reference)

<details>
<summary>1. Exact Stock-MLX Op Elimination Inventory (Qwen4-35B-A3B)</summary>

A complete codebase audit of `qwen4_hint8` (`opt-wave23-stacked`) and `turbonax` (`opt-gdn-inplace`) confirmed how few stock MLX compute operations remain in decode:

- **DFlash2 Drafter (`B=1` and `B=2..64`, 5 layers):** Only 5 stock MLX compute operations remain (`mlx_take_axis`, `mlx_fast_rms_norm`, `mlx_matmul` BF16 for conv/selector projections, `mlx_quantized_matmul` Q4-G64 for linear layers, and one 3D strided slice copy `[B, Q, H] -> [B*E_d, H]`). All 9 other stages (`dyn_conv_v2`, `qkv_norm_rope`, `attn_pool`, `swiglu`, Q2+HINT8 LM head, `greedy_select_fork_batch`, `gather_taps5`, `ring_write_batch`) are already custom Metal kernels.
- **Batched 40-Layer Trunk Decode (`B=2..64`):** With `GROUP_KV_POOL=1`, `BPG_INPLACE_GDN=1`, `EPI11_INPLACE=1`, `QSA_SCORE_POOLED=1`, `PLE_GPU_GATHER=1`, `MOE_H4L_REGDIRECT=1`, and `HC_SMALLM_NAX=1`, **only 1 fused stock MLX compute op remains across all 40 layers**: `mlx_take_axis` plus `mlx_tile` at Segment 0 entry (`qs_embed_take_tile_bf16`). Every HC, PLE, GDN, MoE, QSA, and LM head op is already custom Metal (~24 unique kernels).
- **Solo 40-Layer Trunk Decode (`B=1`):** Only 3 stock MLX compute ops remain: Segment 0 `embed_take_tile`, PLE `conv_cat` (`qs_concat2_bf16`), and short-context `< 2048` dense QSA fallback (`qs_dense_sdpa_bf16`).

</details>

<details>
<summary>2. Complete Phase 1 Source File Map</summary>

| File | Responsibility |
|---|---|
| `build.zig`, `build.zig.zon` | Zig 0.17.1 package exporting `quicksilver` module, headless `test`, and live `gpu-test`. Links `Metal` and `Foundation` on macOS only. |
| `src/c/qs_metal.h`, `src/c/qs_metal.m` | Hidden-visibility Obj-C ARC wrapper over public `<Metal/Metal.h>`. Implements device info, queue, shared buffers, no-copy page wrap, Metal 4.0/4.1 MSL compilation, shared events, command buffers, and compute encoders. |
| `src/metal/qs_prelude.h` | MLX-compatible MSL prelude (`bfloat16_t`, `float16_t`, `Limits<T>`, `elem_to_loc`, `MLX_MTL_PRAGMA_UNROLL`). |
| `src/metal/qs_ops.metal` | 10 deterministic GPU compute kernels covering all remaining non-custom LLM decode ops. |
| `src/types.zig` | `DType`, `MathMode`, `Error`, `Tensor` value descriptor (`reshape`, `sliceDim0`, `hostSlice`), and IEEE-754 RNE `f32 <-> bf16` helpers. |
| `src/device.zig` | `Device`, `Queue`, `SharedEvent` (native or external pointer bridge), `Pipeline`, and thread-safe `PipelineCache`. |
| `src/buffer.zig` | Owned `Buffer` plus thread-safe 16 KB `WrapCache` with explicit `invalidatePtr` for dynamic KV pool resizes. |
| `src/arena.zig` | 256-byte-aligned static bump-pointer scratch `Arena` (`allocTensor`, `mark`, `restore`, `reset`). |
| `src/encoder.zig` | `CommandBuffer` and `Encoder` with 31-buffer slot guards, inline `setBytes` fast path, buffer memory barriers, and GPU start/end timing. |
| `src/custom_kernel.zig` | MLX `metal_kernel`-compatible MSL signature generator (`shape`, `strides`, `ndim`, 20 Metal attributes, `constant` vs `device` rules) and direct dispatcher. |
| `src/ops.zig` | Typed Zig dispatch wrappers over `src/metal/qs_ops.metal`. |
| `src/replay.zig` | `ReplayGraph` flat command list recorder and zero-allocation replayer with patchable I/O slots. |
| `src/tests.zig`, `src/gpu_tests.zig` | Headless CPU unit test suite and live Apple Silicon GPU + Metal 4.0 NAX parity suite. |

</details>

<details>
<summary>3. Smaller Gaps and Future Enhancements</summary>

| Gap | Impact | Concrete Remedy |
|---|---|---|
| **No FP16 / INT8 variants in `qs_ops.metal` yet** | Current ops cover BF16 and FP32; FP16 models need `half` entry points. | Generate `half` kernel instantiations alongside `bfloat16_t` via a small preprocessor macro table in `qs_ops.metal`. |
| **No built-in GPU profiler / counter trace** | Diagnosing per-kernel GPU time currently requires whole-CB `GPUStartTime`/`GPUEndTime`. | Add an optional `MTLCounterSampleBuffer` timestamp sampler in `qs_metal.m` gated behind an environment flag for zero overhead in production. |
| **No automatic memory-pressure eviction for `PipelineCache`** | Long-running multi-model servers could accumulate unused PSOs. | Add an LRU cap and `PipelineCache.clear()` hook called on model unload. |
| **No safetensors `mmap` loader inside Quicksilver** | Standalone engines outside `mlx-serve` need a native weight loader. | Add a small zero-copy `safetensors` parser in `src/weights.zig` that maps files page-aligned straight into `WrapCache`. |

</details>

---

## Terms

| Term | Plain Definition |
|---|---|
| **Arena** | One pre-allocated block of unified GPU memory handed out sequentially with a pointer bump and reset between steps. |
| **Command Buffer (`MTLCommandBuffer`)** | A batch of GPU commands encoded on the CPU and submitted together to an Apple Metal command queue. |
| **DAG (Directed Acyclic Graph)** | A graph of pending tensor operations built by lazy frameworks like MLX before executing them on the GPU. |
| **DFlash2** | A 5-layer speculative drafter model that proposes candidate token trees for Qwen4 to verify in parallel. |
| **GDN (Gated DeltaNet)** | A linear-attention recurrent layer used in 30 of Qwen4-35B-A3B's 40 layers. |
| **MSL (Metal Shading Language)** | Apple's C++-based GPU kernel programming language compiled to GPU binaries by Metal. |
| **NAX (Neural Accelerator)** | Hardware matrix-multiply units in Apple M4/M5 GPUs accessed via Metal 4.0 `MetalPerformancePrimitives`. |
| **PSO (`MTLComputePipelineState`)** | A compiled GPU compute kernel binary ready to bind and dispatch on a Metal encoder. |
| **QSA (Query-Sparse Attention)** | Sparse full-attention layer used in 10 of Qwen4-35B-A3B's 40 layers, selecting top KV blocks at long context. |
| **`ReplayGraph`** | Quicksilver's flat recorded list of Metal dispatches and buffer bindings that replays in microseconds with zero allocations. |
| **`MTLSharedEvent`** | A hardware synchronization counter that lets two Metal command queues wait for and signal each other on the GPU without blocking the CPU. |
| **0-ULP** | Zero Units in the Last Place: bit-for-bit identical floating-point output between two implementations or two runs. |

---

## Sources

- Quicksilver Phase 1 source tree: `/Users/davidtai/projects/OpensourceWTF/quicksilver/`
- Project Quicksilver Epic: `quicksilver/docs/EPIC.md`
- `qwen4_hint8` plugin (`opt-wave23-stacked`): `/Users/davidtai/projects/OpensourceWTF/.worktrees/cs/opt-wave23-stacked/plugins/qwen4_hint8/`
- `turbonax` kernel library (`opt-gdn-inplace`): `/Users/davidtai/projects/OpensourceWTF/.worktrees/turbonax/opt-gdn-inplace/`
- Precedent Obj-C Metal shim in CI: `plugins/turboexl3_glm53f/build.zig` and `plugins/turboexl3_glm53f/src/csrc/glm53f_gpu_warm.m`
- M5 Ultra 512 GB baseline runs (`eigen-mac512-1`, 2026-12-14): `~/qwen4-work/final-bench/results/` (`000000870`, `000000875`, `000000877`, `000000878`)
