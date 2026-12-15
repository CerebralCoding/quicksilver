# Epic: Project Quicksilver (`davidtai/quicksilver`) — Direct Apple Metal Compute Runtime

> [!IMPORTANT]
> **Standing Guardrail**: Keep `ddalcu/mlx-serve#1785` **OPEN** throughout Phases 1–3. Only retire `#1785` once Phase 3 (`Quicksilver` 40-layer trunk decode + DFlash2) passes 0-ULP bit-for-bit parity, repeat determinism (`identical=yes`), and matches/beats `#1785` live throughput on **`eigen-mac512-1`** running **100% stock, unpatched `mlx-serve`**.

---

## 1. Mission & Strategic Context

During our Qwen4-35B-A3B HINT4L / HINT8 optimization campaign on M5 Ultra 512 GB (`eigen-mac512-1`), we already replaced >99% of decode compute FLOPs with custom Apple Silicon NAX / Metal kernels (`turbonax` + `qwen4_hint8`), pushing `B=64` Website decode to **5,049 tok/s**, Hard TUI to **3,140 tok/s**, and solo `B=1` to **427 tok/s** at **99.5% GPU utilization**.

The **only** remaining reason we needed a C++ patch in `mlx` / `mlx-c` (`ddalcu/mlx-serve#1785`) was to bypass MLX's eager graph-builder, `allocator::malloc` churn, and per-op CPU dispatch overhead (`~8–14 ms/round`) when re-issuing our own custom Metal kernels.

**Decision**: Rather than maintaining a fork of `ml-explore/mlx` or waiting on upstream review, we will build **`Quicksilver`** (`davidtai/quicksilver`) — a standalone, zero-bloat **Zig + Public Apple `<Metal/Metal.h>` GPU compute runtime** engineered from first principles for Apple Silicon LLM inference.

### Architecture: Before vs. After

```mermaid
flowchart LR
  subgraph Before["Before (Patched MLX Stack — PR #1785)"]
    MS1["Patched mlx-serve (#1785)"] --> Q4_1["qwen4_hint8 plugin"]
    Q4_1 --> TNX1["turbonax (MSL via mlx_fast_metal_kernel)"]
    Q4_1 --> MLX1["Patched mlx + mlx-c (PrecompiledGraph)"]
    TNX1 --> MLX1
    MLX1 --> MTL1["Apple Metal GPU"]
  end

  subgraph After["After (Stock mlx-serve + Project Quicksilver)"]
    MS2["100% Stock Unpatched mlx-serve<br/>(HTTP/SSE, Tokenizer, Scheduler, Sampler)"] --> Q4_2["qwen4_hint8 plugin"]
    Q4_2 --> TNX2["turbonax (exact same .metal kernels)"]
    Q4_2 --> QS["Quicksilver (davidtai/quicksilver)<br/>Zig + Public Metal/Foundation<br/>Zero-Graph Direct Encoder + Static Arenas + PSO Cache"]
    TNX2 --> QS
    QS --> MTL2["Apple Metal GPU (Metal 4.0 / NAX / MPP)"]
  end
```

### Why `Quicksilver` Beats MLX for Serving
| Dimension | Stock MLX (`mlx` + `mlx-c`) | `Quicksilver` (`davidtai/quicksilver`) |
|---|---|---|
| **Graph Construction** | Builds C++ DAG nodes + topological sort + eval schedule every step (`8–14 ms/rd` CPU at `B=64`) | **Zero graph overhead**: direct `MTLComputeCommandEncoder` dispatch (`< 0.15 ms/rd` CPU!) |
| **Memory Allocation** | Per-op `allocator::malloc` / free + buffer cache hashing | **Static `QsArena` bump/ring scratch buffers** + zero-malloc steady-state decode |
| **Command Buffer Batching** | Heuristics split CBs on op-count thresholds | **1 continuous `MTLCommandBuffer`** per decode round (explicit memory barriers only when required) |
| **Kernel Compilation** | Lazy JIT on first shape hit (causes cold spikes) | **Explicit ahead-of-time PSO pre-warm + Metal 4.0 / NAX + `MTLBinaryArchive` cache** |
| **MLX Dependency** | Tight C++ ABI coupling (`mlx-c` + `mlx` forks) | **Zero MLX dependency in core**; optional zero-copy `mlx_bridge` + `MTLSharedEvent` handoff |
| **TurboNAX Compatibility** | Via `mlx_fast_metal_kernel` | **100% verbatim MSL compatibility** via `QsCustomKernel` (zero kernel duplication/fork drift) |

---

## 2. Verified Technical Foundation (From Codebase Scout)

Every ABI requirement has been verified against the live `CommunityServe/plugins` + `mlx-serve` + `turbonax` codebases:

1. **Zig `0.17.1` + Objective-C ARC + Metal in CI (`macos-26`)**:
   - Proven precedent in `plugins/turboexl3_glm53f/build.zig:40-44`: compiles `.m` with `-O2 -fobjc-arc -Wall -Wextra` + `linkFramework("Metal", .{})` + `linkFramework("Foundation", .{})`.
   - All C bridge symbols use `__attribute__((visibility("hidden")))`, every entry point drains `@autoreleasepool`, and `MTLCreateSystemDefaultDevice()` is strictly lazy so `zig build mlx-free-test` passes in headless CI.
   - `scripts/lint.sh` imposes zero restrictions on `.m`/`.h`/`.c`; Zig interop uses `.{ .ctx = arr.ctx }` struct literals (never `@ptrCast` into `mlx_c.*`).
2. **Metal 4.0 / NAX (`MetalPerformancePrimitives`) Support**:
   - `MTLCompileOptions.languageVersion` dynamically selects Metal 4.1 (`macOS 27+`), Metal 4.0 (`macOS 26+` — required for `<metal_tensor>` & `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>`), or Metal 3.2 (`macOS 15+`).
3. **Zero-Copy `mlx_array <-> MTLBuffer` & Zero-Stall `MTLSharedEvent` Seam**:
   - **MLX → Quicksilver**: Unified memory pointer via `mlx_array_data_<T>` (`mlx_c.mlx_array_data_int8` for HINT8/HINT4L weights, `mlx_serve.mlx` `HALF_ACCESSORS` for `bf16`/`f16`), 16 KB page-aligned via `[dev newBufferWithBytesNoCopy:base length:len options:MTLResourceStorageModeShared deallocator:nil]` + byte offset, cached per weight tensor. Small metadata (`<= 4096 B`) uses `[enc setBytes:ptr length:nbytes atIndex:slot]` directly (zero allocation, immune to non-page-aligned small heap buffers).
   - **Quicksilver → MLX**: Proven in `ple_gpu_gather.zig:164-171` via `mlx_array_new_data_managed_payload` + `CFBridgingRetain`/`CFBridgingRelease`.
   - **Zero-CPU-Stall GPU Sync**: `abi/host.zig:127-135` (`HostGpu.{event_metal, wait, signal}`, proven in `glm53f_gpu_warm.m:145-149`) ALREADY exposes MLX's `id<MTLSharedEvent>` on **100% stock unpatched `mlx-serve`**, enabling `[cb encodeWaitForEvent:ev value:v]` and `[cb encodeSignalEvent:ev value:v+1]` with zero CPU stall!
4. **Verbatim TurboNAX MSL Reuse (`QsCustomKernel`)**:
   - Reproduces MLX's exact `CustomKernel` MSL prelude (`typedef bfloat bfloat16_t;`, `typedef half float16_t;`, `Limits<T>`, `elem_to_loc`, `MLX_MTL_PRAGMA_UNROLL`) and signature generator (`header` + `template <...>` + `[[kernel]] void ...` + `<in>_shape`/`<in>_strides`/`<in>_ndim` `setBytes` + auto-detected Metal attributes).
   - **Result**: 100% of `turbonax` (HC, GDN, QSA, MoE HINT4L/HINT8, PLE, Q2 LM Head, Q4-G64 GEMV) and `qwen4_hint8` custom kernels compile and execute unmodified!

---

## 3. Phased Execution Plan & Acceptance Criteria

### Phase 1 — Standalone `Quicksilver` Core Runtime (`davidtai/quicksilver`)
**Goal**: Build, unit-test, and GPU-verify the standalone Zig + Objective-C Metal compute library.

- **Deliverables**:
  - Repository `/Users/davidtai/projects/OpensourceWTF/quicksilver` (`davidtai/quicksilver`), clean Zig `0.17.1` package (`build.zig`, `build.zig.zon`, `README.md`, `docs/EPIC.md`).
  - **C/Obj-C Public Metal Shim** (`src/c/qs_metal.h`, `src/c/qs_metal.m`):
    - `QsDevice` (lazy `MTLCreateSystemDefaultDevice`, device info: arch/max buffer/recommended working set, Metal 4.0/4.1 language version auto-detect).
    - `QsQueue` (dedicated `MTLCommandQueue`, `commandBufferWithUnretainedReferences`).
    - `QsLibraryCache` / `QsPipeline` (compile MSL with math mode + language version, thread-safe hash map keyed by source hash + fn name, optional `MTLBinaryArchive` disk cache).
    - `QsBuffer` & `QsArena` (native `MTLResourceStorageModeShared` buffers, 16 KB page-aligned allocation, bump-pointer scratch arena with `reset()` / `mark()` / `restore()`).
    - `QsWrapCache` (thread-safe `(page_base, page_len) -> id<MTLBuffer>` no-copy cache for MLX weight tensors + `setBytes` fast path for `<= 4096 B`).
    - `QsCommandBuffer` / `QsEncoder` (`begin`, `waitSharedEvent`, `setPipeline`, `setBuffer`, `setBytes`, `setThreadgroupMemoryLength`, `memoryBarrier`, `dispatchThreadgroups`, `dispatchThreads`, `signalSharedEvent`, `commitAsync`, `commitAndWait`, GPU start/end timestamps).
  - **Zig High-Level API** (`src/root.zig`, `src/types.zig`, `src/device.zig`, `src/arena.zig`, `src/buffer.zig`, `src/encoder.zig`, `src/custom_kernel.zig`, `src/ops.zig`, `src/mlx_bridge.zig`):
    - `Tensor` descriptor (`buf`, `byte_offset`, `shape[8]`, `strides[8]`, `ndim`, `dtype`, `inline_data` for `<= 4096 B`). Zero-copy view ops (`reshape`, `sliceContiguous`, `subview`).
    - `CustomKernel` (100% MLX `metal_kernel` MSL compatibility: prelude + header + template instantiation + `shape`/`strides`/`ndim` + Metal attribute auto-scan + PSO caching).
  - **Foundation MSL Ops** (`src/metal/qs_prelude.h`, `src/metal/qs_ops.metal`):
    - `qs_embed_take` (bf16/f16/f32 gather `[V, H]` by `ids [M]`)
    - `qs_embed_take_tile` (fused gather + replicate `hc_count` streams `[M, H] -> [M, hc*H]` for Qwen4 Seg 0)
    - `qs_rms_norm` (FP32 accumulation RMSNorm bf16/f16/f32, 0-ULP deterministic)
    - `qs_bf16_gemm` (small-M/small-N BF16×BF16^T tiled simdgroup/NAX GEMV+GEMM for DFlash2 conv/selector projections)
    - `qs_q4_g64_gemm` (deterministic affine Q4-G64 GEMV for `M<=16` + tiled GEMM for `M>16`)
    - `qs_strided_slice_copy` (`[B, Q, H]` -> `[B, E_d, H]` draft-row extractor)
    - `qs_concat_axis` (2-input axis concatenation for PLE `conv_cat` & dense KV)
    - `qs_elemwise` (`add`, `mul`, `silu`, `fill`, `copy_strided`)
    - `qs_dense_sdpa` (deterministic causal/tree dense GQA SDPA for short-context `< 2048` QSA)
  - **Verification Gate (Remote `eigen-mac512-1` ONLY)**:
    - Headless `zig build test` (all CPU/metadata/signature-gen/arena tests pass without GPU).
    - Remote GPU `zig build gpu-test` on `eigen-mac512-1`: compiles & executes both `qs_ops.metal` AND a real NAX `MetalPerformancePrimitives` (`mpp::tensor_ops::matmul2d`) kernel under Metal 4.0, verifying **0-ULP / bit-exact** outputs and repeated determinism (`identical=yes`).

---

### Phase 2 — 100% Direct-Metal DFlash2 Drafter (`MLX_SERVE_QWEN4_QUICKSILVER_DF2=1`)
**Goal**: Eliminate 100% of MLX compute calls from DFlash2 (`B=1` solo AND `B=2..64` batched + context append), running the entire draft step in **1 single `MTLCommandBuffer`**.

- **Stock MLX Ops Replaced (Complete Inventory — Only 5 Compute Ops!)**:
  1. `mlx_take_axis` (embed lookup) → `qs.ops.embedTake`
  2. `mlx_fast_rms_norm` (layer/final/hidden norm) → `qs.ops.rmsNorm`
  3. `mlx_matmul` (BF16 `conv.kernel_projection` `[M,2048]×[512,2048]^T`, `selector.hidden_projection` `[M,2048]×[256,2048]^T`) → `qs.ops.bf16Gemm`
  4. `mlx_quantized_matmul` (`DFLASH2_BITS=4` Q4-G64 `fc`, `kv_proj`, `qkv_proj`, `o_proj`, `gate_up_proj`, `mlp_down`) → `turbonax` `q4_gemv.metal` (`M<=16`) + `qs.ops.q4G64Gemm` (`M>16`)
  5. Strided 3D draft-row slice `[B, 1:1+E_d, 2048]` → `qs.ops.stridedSliceCopy`
  - All 9 existing custom Metal kernels (`dyn_conv_v2`, `dyn_conv_finish_rmsnorm_v2`, `qkv_norm_rope[_batch]`, `attn_{sp,part,pool,merge}`, `swiglu`, `tnx_q2_g64_nax*` + `rerank`, `greedy_select[_fork]_batch`, `gather_taps5`, `ring_write_batch`) dispatch verbatim via `qs.CustomKernel` inside the **same `QsEncoder`**!
  - Contiguous slices (`kv_buf`, LM head chunking) become **0-LOC byte-offset subviews**!
- **Acceptance Gate (Remote `eigen-mac512-1`)**:
  - `gpu-test` DFlash2 parity (`B=1` & `B=64`): **0-ULP / exact candidate token match** vs MLX reference.
  - CPU submission time `< 0.05 ms` per draft round (vs `~1.8–4.0 ms` in stock MLX).
  - Zero regression on live `B=1` and `B=64` decode.

---

### Phase 3 — 100% Direct-Metal 40-Layer Trunk Decode (`MLX_SERVE_QWEN4_QUICKSILVER=1`)
**Goal**: Eliminate 100% of MLX compute calls from the entire 40-layer Qwen4-35B-A3B decode forward pass (`B=1` solo AND `B=2..64` batched), running **all 40 layers + final mixer + LM head in 1 continuous `MTLCommandBuffer`** on **100% stock unpatched `mlx-serve`**.

- **Remaining Stock MLX Compute Ops Across All 40 Layers (Complete Inventory)**:
  - **Batched `B=2..64`** (with `GROUP_KV_POOL=1`, `BPG_INPLACE_GDN=1`, `EPI11_INPLACE=1`, `QSA_SCORE_POOLED=1`, `PLE_GPU_GATHER=1`, `MOE_H4L_REGDIRECT=1`, `HC_SMALLM_NAX=1`):
    - **ONLY 1 fused compute op** across all 40 layers: Seg 0 `mlx_take_axis` + `mlx_tile` → `qs.ops.embedTakeTile`!
    - All ~24 custom Metal kernels (HC `3`, PLE `3`, GDN `3`, MoE HINT4L RegDirect `5`, QSA `6`, Q2+HINT8 LM Head `3`) execute verbatim via `qs.CustomKernel` over `QsArena` scratch buffers.
  - **Solo `B=1`**:
    - Seg 0 `embed_take_tile`, PLE `conv_cat` (`qs.ops.concatAxis`), and dense `< 2048` QSA fallback (`qs.ops.denseSdpa` or `qsaGatherSdpaTreeExact`).
    - All ~22 solo custom Metal kernels execute verbatim via `qs.CustomKernel`.
- **Async CPU/GPU Overlap**:
  - Uses `HostGpu.event_metal` (`MTLSharedEvent`) on stock `mlx-serve` for zero-CPU-stall boundary handoff with tokenizer/sampler, and preserves our pipelined `N -> N+1` round overlap (drafting/verifying in 1 continuous CB with zero CPU drain bubbles!).
- **Acceptance Gate (Remote `eigen-mac512-1`, 100% Stock Unpatched `mlx-serve`)**:
  - **0-ULP / bit-exact logits** on 257-token & 8,192-token prompt dumps (`identical=yes` across repeats).
  - **Bit-for-bit identical greedy decode `text_sha256`** vs `#1785` across `p01/p14/p21`, `simple_web`, Hard TUI, and Website.
  - **Live Speed Parity / Win on Stock `mlx-serve`**:
    - `B=64` Website: **`>= 5,049 tok/s`**
    - `B=64` Hard TUI: **`>= 3,140 tok/s`**
    - `B=1` Solo Decode: **`>= 427 tok/s`**
    - GPU Utilization: **`>= 99.5%`** (targeting elimination of even the remaining `0.48 ms` `#1785` final idle gap!).
  - **Adversarial Code Audit**: Read-only audit rounds to `CLEAN` (zero P0/P1/P2 findings).
  - **Milestone**: Only AFTER all gates pass on `eigen-mac512-1` do we close/retire `ddalcu/mlx-serve#1785`!

---

### Phase 4 — 100% Direct-Metal Prefill & Native Tensor Ownership
**Goal**: Migrate Qwen4 chunked prefill (`1K → 1M` context) and weight/KV/state buffer ownership directly onto `Quicksilver`, removing the last MLX compute dependency from `qwen4_hint8`.

- **Scope**:
  - Migrate prefill HC (`hcNormWriteDownSiluQuantRfPrefill` / `hcUpMixPrefill`), GDN chunked recurrence (`gdnPrefill*`), MoE prefill NAX (`moePrefill*`), QSA prefill (`qsaScorePrefill` / `qsaGatherSdpaPrefill` / dense causal FlashAttention NAX), and PLE prefill onto `Quicksilver`.
  - Own persistent weight tensors (`mmap` safetensors -> 16 KB page-aligned zero-copy `QsBuffer`), KV pools (`GROUP_KV_POOL`), GDN conv/state pools, and DFlash2 ring pools directly in `Quicksilver` (no MLX buffer cache fragmentation at `512K–1M` context!).
  - Keep a tiny 1-tensor zero-copy `mlx_array_new_data_managed_payload` adapter ONLY at the `mlx-serve` plugin ABI boundary (returning logits/token IDs to stock `mlx-serve`'s sampler).
- **Acceptance Gate (Remote `eigen-mac512-1`)**:
  - Full `1K → 1M` prefill sweep matches or beats `#1785` (`>= 20,409 tok/s` @ `16K`, `>= 12,764 tok/s` @ `1M`) with equal or lower peak memory (`<= 170.1 GB` @ `1M`), 0-ULP logits match, and `identical=yes` repeat determinism.

---

## 4. Risk Register & Mandatory Guardrails

| Risk | Mitigation Built Into `Quicksilver` |
|---|---|
| **Non-page-aligned small MLX buffers fail `newBufferWithBytesNoCopy:`** | Strict fast path: tensors `<= 4096 B` ALWAYS bind via `[enc setBytes:ptr length:nbytes atIndex:slot]` — zero page wrap, zero guard-page fault. Larger buffers check 16 KB page alignment & cache `(base, len)`. |
| **Metal 31-buffer argument table limit** | `QsEncoder` explicitly asserts `slot < 31` before binding and counts `<in>_shape`/`<in>_strides`/`<in>_ndim` slots deterministically. |
| **Autorelease memory leak on long-running server threads** | Every C/Obj-C entry point in `qs_metal.m` wraps body in `@autoreleasepool { ... }`; `commandBufferWithUnretainedReferences` used for hot-path CBs with explicit host lifetime pinning of arena/weight buffers. |
| **Headless CI (`macos-26`) fails if Metal init runs at load time** | `MTLCreateSystemDefaultDevice()` is strictly lazy (never called in `init`/ctor/`mlx-free-test`). |
| **KV pool resize invalidates cached buffer pointers** | `QsWrapCache` keys by `(base_ptr, byte_len, generation)` and supports explicit `invalidate(ptr)` on pool growth/realloc. |
| **Hidden nondeterminism (float atomics / unordered reductions)** | Zero float atomics allowed in any promoted kernel; mandatory repeat-run bit-for-bit gate (`identical=yes` on 257t & 8192t logits + greedy `text_sha256`). |
| **Host discipline (`GEMINI.md`)** | **ZERO local builds/tests/benchmarks** — 100% remote on **`eigen-mac512-1`** (`eigen-mac512-2` strictly untouched). |
