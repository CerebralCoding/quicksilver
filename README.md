# Quicksilver (`quicksilver-ai/quicksilver`)

Quicksilver is a standalone multi-backend Zig GPU compute runtime and modular `quick*` large language model (LLM) serving ecosystem. It replaces MLX with direct native GPU backends, zero graph overhead, strict math parity, and an optional partial `mlx-c` Application Binary Interface (ABI).

Start with the [Metal, Quickpack and Lean epics](docs/EPIC.md). Run the compiler-backed verification gate through [QuickLean](packages/quicklean/README.md). Read the full architecture and ABI guide in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). See [docs/DESIGN.md](docs/DESIGN.md) for design background and target baselines.

See [NEON’s Qwen4 port](docs/QWEN4-PORT.md) for the architecture diagram, execution paths and Metal-only fallback policy.

## Core Runtime and MLX-Compatible ABI

- **`quicksilver`** (`src/root.zig`, `libquicksilver`):
  - **Multi-Backend Hardware Abstraction Layer (HAL, `src/backend/`)**: Portable `QsBackendVTable` (`QS_BACKEND_ABI_VERSION = 1`) with dynamic backend discovery.
  - **Zero-Overhead Execution**: `SlabPool`, 256-byte-aligned `Arena`, 16 KB zero-copy `WrapCache`, `Encoder`, `ReplayGraph`, `custom_kernel` (`KernelDesc`/`GeneratedKernel`), `KernelBundle`, and zero-copy `mmap` Safetensors loaders (`SafetensorsFile`, `ShardedSafetensors`).
  - **High-Level Ops**: 36 tensor ops (`src/ops.zig`) plus 8 fused LLM primitives (`src/ext/llm.zig`: `rmsNormResidual`, `fusedGateUp`, `ropePagedKvAppend`, `pagedGqaAttention`, `moeRouteTopK`, `greedyArgmax`, `gdnStep`, `quantLinear`).
  - **MLX-Compatible ABI**:
    - `quicksilver.mlx` (`src/mlx_compat/mlx.zig`) provides MLX-style Zig calls with zero `libmlxc` linkage.
    - `zig build lib -Dexport-mlx-abi=true` exports **34** `qs_*` symbols (`include/quicksilver.h` and `include/quicksilver_ext.h`) plus **257** `mlx_*` C ABI symbols in `libquicksilver`.
  - **Language Bindings**: Swift (`bindings/swift/`) and Python (`bindings/python/`).

## SlabPool Warmbuffer

Quicksilver's `SlabPool` includes a generic, budgeted **Warmbuffer** pre-allocator that pre-allocates size-class slabs, touches every 16 KiB unified-memory VM page (`WARM_PAGE_STRIDE`), and commits Metal `MTLResidencySet` entries in a single batch. This eliminates first-request `newBufferWithLength`, residency ioctl, and macOS VM zero-fill page-fault stalls for any model or caller without per-plugin `mlx_zeros` workarounds.

- **Environment Variable**:
  - `QUICKSILVER_WARM_POOL_MB`: Startup warmbuffer budget in MiB for `quicksilver.mlx` (default: `64` MiB across a balanced `64 KiB .. 64 MiB` ladder; `0` disables automatic startup prewarm).
- **Zig API**:
  - `qs.SlabPool.warmBufferPool(budget_bytes)` / `qs.SlabPool.warmSpecs(specs, budget_bytes)` using `qs.SlabPool.WarmSpec` (`{ .bytes, .count }`).
  - `qs.mlx.prewarmPool(budget_bytes)` / `qs.mlx.prewarmPoolSpecs(specs, budget_bytes)`.
- **C ABI** (`include/quicksilver_ext.h`):
  - `size_t qs_mlx_prewarm_pool(size_t budget_bytes);` — lazily initializes the runtime if needed and returns total bytes warmed (`0` on error or when `budget_bytes == 0`).
- **Tuning Guidance**:
  - Keep the default `64` MiB for low idle memory footprint and fast cold-start decode.
  - Set `QUICKSILVER_WARM_POOL_MB=128`–`512` (or call `qs_mlx_prewarm_pool` / `prewarmPoolSpecs`) for long-context prefill servers to pre-warm `32 MiB` / `64 MiB` slabs.
  - Set `QUICKSILVER_WARM_POOL_MB=0` for short-lived CLI tools or memory-constrained tests where startup allocation should be skipped.

## Modular GPU Backend Extensions (`packages/backends/`)

Quickpack 0.6.0 accepts `qpk add backend:metal` and `qpk add backend:cuda`. Dependency and entrypoint builds are denied by default: `qpk install` stages sources without running them. Review the inputs, run `qpk approve <name>` with the same endpoint, device, and recipes, then run `qpk install --allow-builds` to execute approved builds and install a shared library into `.quickpack/backends/`. Each direct and transitive package needs its own permit, and changing the command, source, patch, or `PATH` requires fresh approval. The RDNA and HIP stubs below remain source build targets.

- **`quickmetal`** (`libquickmetal.dylib`, live): Apple Metal 3.2 and Metal 4.x Neural Accelerator (NAX) Metal Performance Primitives (MPP), `MTLSharedEvent`, and tiled BF16/quantized GEMMs.
- **`quickcuda`** uses the Linux CUDA driver and NVRTC. Native fast-lossless preflight accepts FP32 and BF16 RMSNorm and BF16 SwiGLU and GeGLU. A full CUDA decoder still requires additional operations.
- **`quickrdna4`** (`libquickrdna4.{so,dylib}`, VTable stub): Direct AMD RDNA 4 (`gfx1200`/`gfx1201`) `/dev/kfd` HSA-AQL and HSACO contract stub.
- **`quickhip`** (`libquickhip.{so,dylib}`, VTable stub): AMD ROCm/HIP and hipRTC contract stub.

## Companion Packages (`packages/`)

- **`quickpack` (`qpk` CLI)**: YAML package manager (`quickpack.yaml`, `quickpack.lock`) supporting monorepo `subdir:` paths, SemVer git tags (`<pkg>@X.Y.Z`), and per-endpoint `entrypoints:`. Includes the Package Adapter Layer (for repos like `ddalcu/mlx-serve` or `ROCm/plasm`), root `licenses:` checks with `THIRD_PARTY_NOTICES.md` generation (`qpk notices --write`), external device `recipes/*.yaml`, dependency patching, `qpk scan`, and `qpk skill install`.
- **`quickdevice` (`quickdevice` CLI and `libquickdevice`)**: Probes native GPU and host hardware, writes `quickdevice.yaml`, matches device recipes deterministically, and exposes a pinned C11 ABI (`packages/quickdevice/include/quickdevice.h`).
- **`quickengine`**: Standalone `mlx_serve_engine_v1` / `qs_engine_v1` C-ABI engine (`Threading.own_thread`, zero `libmlx` dependency) with pluggable `QsModelVtable` and deterministic sampling.
- **`quickdraft`**: Speculative and tree drafting (`SpecTree`, up to 512 nodes via `[8]u64` ancestor bitsets, RoPE/attention masks, greedy and speculative verify).
- **`quickbatch`**: Continuous `BatchScheduler` (chunked prefill and decode) and pinned Least Recently Used (LRU) `RadixPrefixCache`.
- **`quickquant` (`qquant` CLI)**: 27-format quantization toolkit (FP8, MXFP, NVFP4, HINT8/4L/4M, MLX Q8–Q2, GGUF K-quants, AWQ/GPTQ, NF4, BitNet). Supports GGUF v3 and Safetensors I/O, calibration, Kullback-Leibler Divergence (KLD) / Perplexity (PPL) evaluation, and bit-budget allocation.
- **`quickstream`**: Multi-shard zero-copy weight streaming (`ShardIndex`, `WindowStreamer`, `HotSlabCache`), async Direct Memory Access (DMA) `TransferRing`, lock-free `SpscTokenRing`, UTF-8 buffering, and OpenAI Server-Sent Events (SSE) formatting.

## Quickstart (`qpk` and `quickdevice`)

```sh
quickdevice init                           # Probe this machine -> quickdevice.yaml
qpk init my-llm-app
qpk add backend:metal                      # Stage quickmetal in .quickpack/backends/ (no build)
qpk add github:davidtai/turbonax@9392872688c4f6f79f021165c8f8227e6983b8bc
qpk install --recipe recipes/m5-ultra-512.yaml   # Stage all inputs; builds stay denied
qpk approve quickmetal --endpoint metal --recipe recipes/m5-ultra-512.yaml
qpk approve turbonax --endpoint metal --recipe recipes/m5-ultra-512.yaml
qpk install --recipe recipes/m5-ultra-512.yaml --allow-builds
qpk run info
```

## Build and Test

Run builds and GPU tests on the target GPU host:

```sh
zig build test                                   # Headless CPU tests across all packages
zig build backends -Doptimize=ReleaseFast        # Build quickmetal, quickcuda, quickrdna4, quickhip
zig build lib -Doptimize=ReleaseFast \
    -Dexport-mlx-abi=true                        # Build libquicksilver (34 qs_* + 257 mlx_* C symbols)
zig build qpk -Doptimize=ReleaseFast             # Build Quickpack (qpk) CLI
zig build qquant -Doptimize=ReleaseFast          # Build Quickquant (qquant) CLI
zig build quickdevice -Doptimize=ReleaseFast     # Build Quickdevice CLI
zig build quickdevice-lib -Doptimize=ReleaseFast # Build libquickdevice + zig-out/include/quickdevice.h
zig build gpu-test -Doptimize=ReleaseFast        # Live Apple Silicon Metal + NAX GPU suite
```

### Native LLM operations

A model can compose operations inside a single command buffer. This BF16 feed-forward block accepts dense or packed affine Q4 group-64 projections. The weight descriptor specifies the physical layout.

```zig
fn feedForward(step: *qs.llm.Step, x: qs.Tensor, norm: qs.Tensor,
    up: qs.llm.Weight, down: qs.llm.Weight) !qs.Tensor {
    const h = try step.rmsNorm(x, norm, 1e-5);
    const pair = try step.linear(h, up);
    const hidden = try step.gated(pair, .silu);
    return step.add(x, try step.linear(hidden, down));
}
```

Use `qs.llm.firstUnsupported` for operation and dtype preflight and `qs.llm.outputWidth` for projection metadata. Start a step with `var step = try qs.llm.Step.begin(&ctx, &scratch);` and immediately register `defer step.deinit();`. Borrow an exclusive arena from the same context. Keep inputs and weights alive until completion. Call `try step.submit();` once, then `_ = try step.wait();` before host access. Results are scratch views valid until step teardown. Copy retained outputs to persistent storage before that point. Deinitializing an unsubmitted step discards it. Discard the step on any error.

Pass positive, row-contiguous tensors. A step records on one command buffer. It does not synchronize external producers. For attention, keep separate persistent BF16 key and value buffers shaped `[batch, kv_heads, capacity, head_dim]`. Pass the value returned by `appendKV` to `attention` in the same step. Publish the new length only after a successful wait. Recurrent updates write in place, so discard that state if execution fails.

### Loading weights

`quickquant.WeightPlan.fromGguf(file, name)` reads the GGML type and innermost dimension. `fromSafetensors` accepts floating point F32, F16 and BF16 tensors. Raw integer arrays need an explicit layout. Pass the exact serialized QuickQuant row stream and logical width to `WeightPlan.init` when the layout is known. Keep the source bytes alive while decoding.

For each row, supply a scratch slice of at least `plan.width` floats. Call `try plan.bf16(row, bits, scratch)` or `try plan.int8(row, codes, group_size, scales, scratch)`. Both destinations contain one element per column. INT8 uses one positive scale per group, including a partial final group. Decode a value as `code * scale`. Conversion runs on the CPU during loading. Native Metal linear dispatch accepts dense BF16 or packed affine Q4 group 64 weights directly.

Run `zig build quickquant-test -Dqs-filter="native decoder"` for conversion checks.

Run `zig build qs-test -Dqs-filter="native llm"` for contract tests and `zig build gpu-test -Dqs-filter="native llm"` on a supported Metal host for live comparisons. See [issue #111](https://github.com/quicksilver-ai/quicksilver/issues/111) for the full design and outstanding operations.
