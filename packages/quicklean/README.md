# QuickLean

QuickLean runs a versioned [generator and verifier pipeline](plugins/README.md). The [default manifest](pipeline.json) uses the [Zig and Metal libraries](ast/vendor/README.md) with Quicksilver-specific contracts. Run `qpk run test-plugins` to check the interface.
Run `qpk run coverage` to generate the [source linkage report](coverage/README.md).


Run `MLX_SRC=/path/to/mlx bash packages/quicklean/check.sh` from the Quicksilver root on a queued Mac. QuickLean looks for the repository sources under `../../src`. For a separate Quickpack installation, set `QUICKSILVER_ROOT` to the absolute path of the checkout being verified.

## Quickpack

From the Quicksilver root, install the local package and run the installed copy against the checkout.

```sh
zig build qpk
./zig-out/bin/qpk install quicklean
MLX_SRC=/absolute/path/to/pinned/mlx ./zig-out/bin/qpk run quicklean
./zig-out/bin/qpk verify
```

Repeat the install after changing package files. For development, `zig build quicklean` uses the source directory directly. From the directory containing [this manifest](quickpack.yaml), use

```sh
qpk list
qpk run build
qpk run extract
MLX_SRC=/absolute/path/to/pinned/mlx qpk run test
```

Use `qpk run regenerate` only when updating reviewed definitions. The optional `qpk run zean` requires the [separate compiler setup](zean/README.md).

## Direct commands

- `bash extract.sh --check` compares fresh compiler output with both checked-in Lean modules. Use Zig 0.17.1, Xcode Metal and jq. Zig parses the host with std.zig.Ast. Apple’s Metal frontend supplies Clang JSON for the kernels. Python handles source integrity and upstream pins only.
- `bash extract.sh --test` also checks two positive controls and the theorem named by each mutation in [the manifest](ast/mutations.txt).
- `bash extract.sh --write` refreshes the definitions. Review changes in source spans, loop structure, indices and casts before accepting new hashes.
- `bash check.sh --lean-only` skips extraction and negative cases. It cannot detect drift in Zig or Metal.
- The optional [Zean pilot](zean/) has its own Lean toolchain.

## What a passing proof means

[Issue #135](https://github.com/quicksilver-ai/quicksilver/issues/135) tracks frontend ownership and paired extraction. QuickLean runs the generators and verifier, records source links and checks receipts. Quicksilver selects functions, binds named arguments and specifies the semantics of casts. The [frontend snapshots](ast/vendor/README.md) implement the language-specific AST operations.

| Evidence | Example | What Lean checks |
| --- | --- | --- |
| Two extracted sources | Weighted BF16 RMSNorm, Threefry rotation table | The selected Zig and Metal expressions have the specified relationship. |
| One extracted source | RoPE, softmax, replay alias guards | The generated expression agrees with an independent Lean contract. |
| Lean model | Expert row and KV append bounds | The stated assumptions imply the bound. Applicability to the implementation requires separate checks. |

The RMSNorm test calls [the Zig reference](../../src/rms_reference.zig). The generator extracts its return expression and the weighted scalar and vector assignments in [the Metal kernel](../../src/metal/qs_ops.metal). The [rms_order theorem](QuicksilverProofs/MathOrder.lean) compares these terms for arbitrary weight, input and inverse RMS. It also checks the scalar formula independently. Numeric operators and the BF16 conversion are abstract. The proof covers expression order through the intermediate cast. It does not establish reduction accuracy, compiler behavior or final storage rounding.

Run `zig build gpu-test -Dqs-filter="RMSNorm paired"` on an Apple Silicon GPU to exercise the rounding distinction. The test uses input 3, weight 1.5 and epsilon 16. Rounding before scaling gives BF16 bits `0x3f67`. Omitting the intermediate rounding gives `0x3f66`. See [the mutation list](ast/mutations.txt) for source changes that must fail Lean verification.

## Pinned Stock MLX Targets (`QuicksilverProofs/MlxVersion.lean`)

Source pins identify the upstream files used to review the models. A matching digest alone does not prove correspondence to a kernel.

1. **Primary target (`MLX_VERSION 0.33.0`):**
   - `semver`: `0.33.0` (`MLX_VERSION 0.33.0`)
   - `gitCommit`: `266a9bd0145351e3c5f95b8341a576ca1d61f1b9`
   - `gitDescribe`: `v0.32.4-160-g266a9bd01`
2. **Upstream reference mirror (`MLX_VERSION 0.33.0`, byte-identical across all 28 modeled Metal/C++ files):**
   - `semver`: `0.33.0` (`MLX_VERSION 0.33.0`)
   - `gitCommit`: `6f36d7e7e099bc7927a0ac62f77e32d2bfa9359b`
   - `gitDescribe`: `v0.32.5-28-g6f36d7e7e`

All **28** modeled Stock MLX C++ and Metal kernel files (including `dot.h`, `bf16_math.h`, `steel/gemm/gemm_nax.h`, and `steel/attn/nax.h`) are pinned by exact SHA-256 digest in `QuicksilverProofs/MlxVersion.lean`. Verify pins anytime via:

```bash
python3 verify_mlx_pin.py --mlx-root /path/to/mlx
```

## Integrated verification

See the [Lean epic](../../docs/LEAN-EPIC.md) and [gate evidence](../../docs/LEAN-VERIFICATION.md). The root imports generated guard contracts, replay proofs and abstract protocol proofs. From the repository root, use `MLX_SRC=/path/to/mlx bash packages/quicklean/check.sh` in the remote queue for generation drift, compilation, axiom auditing, mutation checks and file pins. The lower-level commands below cover only compilation and pins.

## Build & Verify

```bash
cd packages/quicklean
lake build
python3 verify_mlx_pin.py --mlx-root /path/to/mlx
```

## Verification Receipt (Wave 11 Milestone)

This suite explicitly separates **what is machine-proved in Lean 4** from **what is assumed by the formal model and verified directly on Apple Silicon hardware**:

### 1. Machine-Proved in Lean 4 (`0 sorry`, `0` custom FP axioms, `28/28` Stock MLX `0.33.0` SHA-256 pins)
- **Layout & Contiguity (`Layout.lean`)**: Unconditional equivalence of `isRowContiguous`, `isColContiguous`, and `mlx_contiguous(allow_col_major)` across ALL shapes (including 0D, 1D, singleton dims, zero-sized dims, and buffer slack `> 16384` bytes). *All 3 former Wave 10 discrepancies fixed & proved.*
- **BF16 Matmul Dispatch (`MatmulDispatch.lean`)**: Unconditional route & tile equivalence across ALL Apple Silicon M5 NAX SKUs (`ultra`, `maxOrPro`, `base`), ALL `(M, N, K) ≥ 1`, 2D / unit-batch 3D+ / batched paths, `dot_product`, `gemv_wide`, `gemv`/`gemv_t`, `thin_nax`, `splitk_nax`, and `fused_nax`. *All 6 former Wave 10 discrepancies fixed & proved.*
- **Q2/Q4-G64 QMM Dispatch (`QmmDispatch.lean`)**: Equivalence of `getQmvBatchLimitFor`, `useQmmIntNaxFor`, `qmmIntNaxKPartitionsFor`, `qmmNaxKPartitionsFor`, `dispatch_qmv` (`qmv_quad`, `qmv_general`, `qmv_fast`, `qmv_wide`), and `dispatch_qmm_t` across ALL 9 active NAX/QMV branches including unaligned `x_offset % 8 ≠ 0` (`copy_x`). *3 of 4 former Wave 10 discrepancies fixed & proved; 1 remaining non-64-aligned `N` SIMD split-K diff kept honest.*
- **SDPA Dispatch (`SdpaDispatch.lean`)**: Unconditional equivalence across ALL 4 Apple Silicon SKUs (`ultra`, `max`, `pro`, `base`) and ALL `(SQ, SK, D)` including `Pro target_tgs = 320`, causal `SQ > SK` fallback, `D = 192` unfused, 2-pass `blocks`, and split/full NAX selection. *All 3 former Wave 10 discrepancies fixed & proved.*
- **Homologous Kernel AST Equivalence (`HomologousKernels.lean`)**: Independent line-by-line `mlx*` vs `qs*` non-associative `ExprTree` models (zero `f = f := rfl` tautologies) across all 16+ Scalar/SIMD and NAX kernel families, including Wave 11 `dot_product`, `GEMVKernel` (all `K`, exact `load_safe` tail), `qs_rms_norm_mlx_f32`, `qs_log1p` (F32 & BF16), and `qs_logaddexp` (F32 & BF16). *4 former active-path discrepancies fixed & proved; remaining honest edge/non-MLX diffs retained as explicit counterexamples.*
- **Concurrent Graph Barrier & Replay Soundness (`BarrierSoundness.lean`)**: Wave-scheduling RAW/WAR/WAW soundness (`wave(i) < wave(j)`), `compactGraphArena` liveness safety, Direct Output Binding conflict preservation, `SlabPool`-tracked QMM scratch soundness (global singleton `QmmScratchPool` deleted), and `hasUnmodeledReplayAlias` rejection of unmodeled dynamic-input / `ext_write_bufs` / writable-`retained_boxes` aliases. *All 3 former Wave 10 concurrency bugs fixed & proved sound.*

### 2. Assumed in Lean 4 & Verified on M5 Ultra Silicon (Live 0-ULP Oracle)
- **Hardware Instruction Semantics (`HwPrimitives.lean`)**: IEEE-754 binary32 / BF16 rounding, `simd_sum`, `simd_max`, `simd_shuffle_down`, `fast::exp`, `precise::rsqrt`, and Apple M5 NAX `matmul2d` cooperative tensor instructions are modeled as uninterpreted opaque functions (`evalExpr`) with zero algebraic axioms.
- **Faithfulness of Transcription & Metal Compiler Codegen**: The correspondence between C++/Zig/MSL source text and Lean models, Metal shader compilation flags (`MTLMathModeSafe` / `.precise`), and host-device ABI struct layouts (`comptime` `@sizeOf`/`@offsetOf` checks) are outside Lean's TCB.
- **Silicon Proof-of-Execution**: Verified directly on 80-core Apple M5 Ultra hardware by:
  1. `mlx_0ulp_oracle_test.zig` (strict 0-ULP per-op Metal kernel parity oracle against Stock MLX `0.33.0`), and
  2. End-to-end Qwen4 512-token Greedy generation across **4/4 prompts (`WEB`, `P01`, `P14`, `P21`) passing 100% BIT-FOR-BIT `EXACT = True`** vs Stock MLX `0.33.0` (`PG=1, OV=1`), 100% bit-for-bit repeat determinism (`R1 == R2`), and `-22.4 GB` peak memory reduction (`54.7 GB` vs Stock `77.1 GB`).

## Module Overview

| Module | Scope | Key Proved Theorems (Wave 11) | Remaining Honest Counterexamples |
| :--- | :--- | :--- | :--- |
| `MlxVersion.lean` | Exact MLX commit & 28-file SHA-256 pins | `pin_266a9bd01_file_count`, `pin_digests_64_hex_chars`, `pin_paths_unique` | `0` |
| `HwPrimitives.lean` | Non-associative IEEE-754/BF16 `ExprTree` AST + opaque HW ops | `evalExpr_congr` | — |
| `Layout.lean` | `isRowContiguous`, `isColContiguous`, `mlx_contiguous(allow_col_major)` | `isRowContiguous_equiv_all`, `isColContiguous_equiv_all`, `contiguous_alias_equiv_all`, `layout_edge_cases_agree` | `0` *(3 fixed in Wave 11)* |
| `MatmulDispatch.lean` | BF16 `matmul` (`dot_product`, `gemv`, `gemv_wide`, `thin_nax`, `splitk_nax`, `fused_nax`, batched) | `gemv_wide_klanes_equiv`, `splitk_nax_tile_equiv_all_skus`, `splitKPartitionSize_equiv`, `fused_nax_tile_equiv_all_skus`, `gemv_wide_predicate_equiv`, `matmul_dispatch_equiv_all_skus`, `matmul_wave11_all_six_former_counterexamples_fixed` | `0` *(6 fixed in Wave 11)* |
| `QmmDispatch.lean` | Q2/Q4-G64 `quantized_matmul` (`get_qmv_batch_limit`, `dispatch_qmv`, `dispatch_qmm_t`, `split_k`, `copy_x`) | `getQmvBatchLimit_equiv_gen15plus`, `useQmmIntNax_equiv`, `qmm_k_partitions_equiv`, `dispatch_qmv_equiv_gen15plus`, `dispatch_qmm_t_equiv_wave11_nax`, `qmm_wave11_former_counterexamples_1_3_4_fixed` | `1` (`N % 64 ≠ 0` SIMD split-K -> `qmm_nax_tgp`; *3 fixed in Wave 11*) |
| `SdpaDispatch.lean` | BF16 SDPA (`use_split`, `use_fallback`, `sdpa_vector_2pass` `blocks`, NAX split/full) | `splitNax_implies_sq_le_sk`, `shouldUseSplitNax_equiv`, `sdpa_2pass_blocks_equiv_all_skus`, `splitNaxBlocks_equiv_all_skus`, `sdpa_dispatch_equiv_bf16_nax_all_skus`, `sdpa_wave11_former_counterexamples_fixed` | `0` *(3 fixed in Wave 11)* |
| `HomologousKernels.lean` | Independent `mlx*` vs `qs*` non-associative `ExprTree` models across all 16+ Scalar/SIMD & NAX kernel families | `dot_product_bf16_single_block_equiv_pinned`, `gemv_wide_expr_equiv_pinned`, `gemv_mlx_kernel_all_K_equiv_pinned`, `gemv_t_expr_equiv_pinned`, `affine_qmv_fast_q4_equiv_pinned`, `affine_qmv_fast_q2_equiv_pinned`, `affine_qmv_wide_q4_equiv_pinned`, `affine_qmv_wide_q2_equiv_pinned`, `rms_norm_bf16_looped_equiv_pinned`, `rms_norm_bf16_single_row_aligned_equiv_pinned`, `rms_norm_mlx_f32_looped_equiv_pinned`, `rms_norm_mlx_f32_single_row_aligned_equiv_pinned`, `rope_mlx_bf16_equiv_pinned`, `softmax_precise_single_row_equiv_pinned`, `softmax_precise_looped_equiv_pinned`, `softmax_nonprecise_bf16_equiv_pinned`, `reduce_row_bf16_equiv_pinned`, `reduce_small_bf16_equiv_pinned`, `log1p_f32_equiv_pinned`, `log1p_bf16_equiv_pinned`, `logaddexp_f32_equiv_pinned`, `logaddexp_bf16_equiv_pinned`, `splitk_accum_equiv_pinned`, `sdpa_vector_2pass_1_equiv_pinned`, `sdpa_vector_2pass_2_equiv_pinned`, `thin_nax_equiv_pinned`, `nax_gemm_loop_equiv_pinned`, `splitk_nax_and_fused_nax_equiv_pinned`, `affine_qmm_t_nax_q4_q2_equiv_pinned`, `affine_qmm_t_int_nax_equiv_pinned`, `attention_nax_all_equiv_pinned` | `5` edge/non-MLX diffs (`qs_rope_f32` cos/sin, `qs_rms_norm_f32` non-MLX fast path, `qs_rms_norm_mlx_bf16` single-row `H < 4*lsize` tail, legacy `qs_bf16_mlx_gemv_nt_m1_bf16` tail, `sdpa_vector_2pass_2` non-32-aligned `blocks`; *4 active-path Wave 10 diffs fixed in Wave 11*) |
| `BarrierSoundness.lean` | `scheduleConcurrentGraphWithPatchBufs`, `compactGraphArena`, Direct Output Binding, `ConcurrentBarrierTracker`, `SlabPool` QMM scratch, `hasUnmodeledReplayAlias` | `schedule_raw_war_waw_sound`, `sorted_wave_barrier_sound`, `compact_live_intervals_never_expired`, `directOutputBinding_preserves_conflicts`, `stepEagerOp_sound_all`, `finishGraphReplay_sound_when_all_ops_tracked`, `qmm_slabpool_eager_graph_sound`, `qmm_slabpool_graph_eager_sound`, `unmodeled_in_ext_alias_rejected_sound` | `0` *(all 3 critical Wave 10 concurrency bugs fixed in Wave 11)* |
