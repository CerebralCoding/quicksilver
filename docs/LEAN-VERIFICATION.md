# Lean verification for Metal and Quickpack

## Checked evidence

The [root](../packages/quicklean/quicksilver/QuicksilverProofs.lean) imports twelve modules directly, plus the generated alias and math-order definitions. [CI](../.github/workflows/ci.yml) configures a pinned MLX checkout and [check.sh](../packages/quicklean/check.sh) builds the library, scans source text and conditionally verifies the original 28 upstream digests and ten math-order digests. [PinnedTo](../packages/quicklean/quicksilver/QuicksilverProofs/MlxVersion.lean#L102) reduces to the proposition. Hashes establish source identity. Linking that source to the Lean semantics remains a separate obligation.

[Replay alias detection](../src/mlx_compat/mlx.zig#L2382) handles input pairs, external writers and retained buffers. The [existing theorem](../packages/quicklean/quicksilver/QuicksilverProofs/BarrierSoundness.lean#L680) requires external writer membership. [ReplayValidity](../packages/quicklean/quicksilver/QuicksilverProofs/ReplayValidity.lean) adds the retained-buffer and pair cases. The model uses numeric identities while Zig skips null handles. Array lengths, optional identities and traversal remain separate proof obligations.

## Running the gate

Under the remote build queue, build Quickpack with `zig build qpk`, install the engines with `./zig-out/bin/qpk install quicklean`, then run `MLX_SRC=/path/to/pinned/mlx bash packages/quicklean/check.sh` from the repository. The [CI job](../.github/workflows/ci.yml) supplies that checkout. After intentional predicate edits, inspect the source and run `bash packages/quicklean/extract.sh --write` before reviewing the generated diff. A changed traversal requires explicit extractor review.

| Component | What passed on qualification-host-1 with Lean 4.32.2 |
|---|---|
| [Generator](../packages/quicklean/quicksilver/extract.sh) | Source span hash and restricted translation of three Boolean guards. A changed source with stale output was rejected |
| [Guard contract](../packages/quicklean/quicksilver/QuicksilverProofs/GuardContract.lean) | Independent exhaustive truth tables for generated predicates |
| [Mutation test](../packages/quicklean/quicksilver/extract.sh) | Passing control and three rejected guard mutations and eleven rejected arithmetic mutations at the expected theorem |
| [Audit](../packages/quicklean/quicksilver/Audit.lean) | 786 theorem declarations including compiler-generated declarations in the QuicksilverProofs namespace. Only propext, Classical.choice and Quot.sound allowed. Injected custom axiom rejected |
| [Protocols](../packages/quicklean/quicksilver/QuicksilverProofs/Protocols.lean) | Abstract state transitions, package invariants and exhaustive two-nibble round trip |
| Source pins | The 28 original and 10 math-order digests matched MLX commit 266a9bd0145351e3c5f95b8341a576ca1d61f1b9 |

The initial two-nibble bv_decide proof introduced a native axiom on this toolchain. The audit rejected it. The integrated theorem uses `decide +kernel` over the finite input space.

## Next obligations

| Track | Source observation | Proof goal | Independent evidence needed |
|---|---|---|---|
| Metal M1 | [beginRound](../src/ext/scheduler.zig#L65) reads the last committed value on both acquisitions | Unique signals on legal traces, single commit, abort leaves no dangling wait, retirement requires terminal status | Compare transitions with recorded Zig traces, exercise actual Metal failures |
| Metal M2–M4 | Replay and packed formats depend on layout | Prove patch bounds, alias preservation, both nibble round trips, rollback of rejected state | Differential layouts, shader outputs and per-lane hashes |
| Quickpack Q1 | [Lock parsing](../packages/quickpack/src/main.zig#L433) can reset an invalid lock | Frozen installs preserve bytes and require complete dependency closure | Corrupt and missing lock fixtures |
| Quickpack Q2–Q3 | [Runtime](../packages/quickpack/src/runtime.zig#L63) deletes before clone and [subdirectory install](../packages/quickpack/src/fetcher.zig#L408) deletes before copy | Every recovered generation is complete, reachable objects survive collection, unknown capabilities cannot satisfy requirements | Kill at each journal transition and reopen on target filesystems |
| Quickpack Q3 | [Build commands](../packages/quickpack/src/fetcher.zig#L1220) can execute through a shell | Every execution consumes a matching approval bound to immutable inputs | Change one patch and observe denial for transitive builds |

## Extending the pipeline

Keep generated definitions separate from independent reference properties. For additional guards, define a restricted grammar and reject unsupported constructs. Track widths, overflow, optional values and evaluation order. Require expected theorem names in Audit.lean, add a mutation and compare with shared Zig fixtures. For OS effects, replay transition traces from fault tests.

Use [Lean tactics](https://lean-lang.org/doc/reference/latest/Tactic-Proofs/Tactic-Reference/) for proof search and check [transitive dependencies](https://lean-lang.org/doc/reference/latest/Axioms/) before accepting generated proof terms. Track the remaining obligations in the [Lean epic](LEAN-EPIC.md).

## Math order

With the pinned MLX checkout, the default QuickLean pipeline regenerates
[an additional paired proof](../packages/quicklean/quicksilver/ast/stock-rms.lean.in)
for weighted BF16 RMSNorm. MetaLean extracts the two output assignments and
inverse calculation in each MLX forward template. Lean compares them with the
Quicksilver expressions under matching lane inputs, totals, widths and epsilon.
The audit requires `stock_rms_order` in paired runs. Reversing the operands
or changing the divisor in scratch MLX code must fail that proof. Neither
dispatch equivalence nor reduction order follows from this comparison.

[The translator](../packages/quicklean/quicksilver/extract.sh) reads selected expressions in the [compatibility kernels](../src/metal/qs_elem_ops.metal) and [core kernels](../src/metal/qs_ops.metal) and the LayerNorm launch calculation in [Zig](../src/mlx_compat/mlx.zig). [Lean](../packages/quicklean/quicksilver/QuicksilverProofs/MathOrder.lean) checks the generated expressions against independent formulas. The generated functions take a fixed record of operators so a sign change cannot silently rename an inferred argument. Addition, multiplication, subtraction, division, casts and reciprocal square root can be arbitrary functions. Reassociation and moving a cast across a multiply therefore require new evidence. The gate mutates RMSNorm, RoPE, softmax, attention, GEMV, affine QMM, LayerNorm and gated delta individually. Each mutation must fail at its corresponding theorem.

| Native paths | Lean evidence | Device checks on qualification-host-1 |
|---|---|---|
| RMSNorm and RoPE | RMS inverse, weight after BF16 rounding, paired sine and cosine products | F32 and BF16, static and dynamic positions |
| SDPA | Online rescaling of the running sum and value accumulator in the single-pass kernel | F32 and BF16, one query attending to five keys |
| GEMV and affine QMM | Operand order, dequantization before accumulation and shuffle distances in selected kernels | Transposed weights, packed weights, scales, bias, dequantization and indexed experts |
| Threefry | Host and GPU rotation schedule, counter pairing including an odd tail | Seeded and explicit keys, split, raw bits, uniform, normal, integer and categorical samples |
| LayerNorm | Thread count, lane indexing, padded versus skipped variance terms, mean, variance division before epsilon, reciprocal square root, cast before scale and bias | Affine and absent weights, invalid shapes. Byte comparison against installed stock MLX for two rows each at widths 1, 7, 8, 31, 256, 257, 6656, 6657 and 8193 in F32, F16 and BF16 |
| Gated delta | Decay, ordered dot, correction, updated state and projection over a supplied component list | Masked sequence, output and final state |
| FP8 encode and decode | Nearest-even integer rounding and nonsaturating normal magnitude round trip | All 256 byte patterns and edge values |
| Segmented and block-masked MM | Ordered accumulation over a given interval and operand weighting before multiplication | Split and empty intervals, partial block, weighted output, invalid operands |
| QQMM and gathered QQMM | Packed nibble and byte positions, dense decode order, serial dot over supplied operands | NVFP4, MXFP4, MXFP8, packed NVFP4, paired global scales, explicit and default gather indices |
| Softmax and softmax axes | Subtract before exponentiation, multiply before the output cast. Axis permutation and reshape remain outside this extractor | Global and axis cases, duplicate axis rejection |
| Categorical shape and sample count, default stream, synchronization and NAX query | Runtime checks | Seeded dominant logits, shape rejection, stream equality, synchronization and capability query |

The translator abstracts subscripts. A digest flags other edits in the selected kernels and dispatch code. Review loops, buffer bindings and indices manually before running `bash packages/quicklean/extract.sh --write`. The additional digests cover normalization, fast operations, FP quantization, gated delta, random generation and unary functions. The proofs leave SIMD reduction internals, compiler fusion, memory safety and hardware rounding to device checks. The matrix paths use serial K accumulation and QQMM expands operands into floating-point scratch buffers. Their exact reduction trees, performance and peak memory on production models remain unqualified.

Run these targeted checks on a queued Metal machine with the ABI library built. The comparison launches two processes so each runtime owns its own handles.

```sh
MLX_SRC=/path/to/pinned/mlx bash packages/quicklean/check.sh
QS_METAL_TESTS=1 QS_STOCK_MLX=/stock/prefix bash scripts/check-mlx-abi.sh /path/to/mlx-c
```

## Differential testing

The [test map](METAL-TESTS.tsv) includes all 256 shared exports and the in-place slice extension. The [case generator](../scripts/abi/parity.py) derives calls from compatible signatures. Handwritten cases supply shapes, keys, quantized inputs and streams for the rest. After reviewing new cases, regenerate the map with `python3 scripts/abi/parity.py --write`. CI checks the inventory, compiles the probes and runs the C smoke and Lean gates. Device comparisons require Metal and the separate stock prefix with `include/mlx/c` and `lib/libmlxc.dylib`.

On qualification-host-1 the harness recorded 251 of 256 shared MLX-C exports (98.05%) executed on both providers. The denominator excludes the Quicksilver-only slice extension and unimplemented upstream APIs. The runtime gate intersects both traces, compares the set with the inventory, and requires at least 244 shared calls and at least 95% coverage. CI without a GPU checks the inventory and thresholds only.

All 142 result rows matched. These cover 141 tensor comparisons with exact dtype, shape and contiguous bytes, including the custom Metal kernel, plus one device metadata result. Scalar accessors, lifetime callbacks and container operations also run shared assertions. The closure case compiles a dependent identity, frees its original handle and compares the returned tensor after releasing the containers. Memory checks cover peak reset with live arrays, the previous cache limit and cache eviction. The five exports outside the shared trace are mlx_detail_compile_clear_cache, mlx_metal_is_nax_available, mlx_set_error_handler, mlx_set_memory_limit and mlx_set_wired_limit. A separate LayerNorm check compared 27 width and dtype combinations. The comparison library libmlxc.dylib had SHA-256 `ef25308ad69325e4febd6620b7b9a5a1ae300402a5773ba405f447fa9bd1bda5`. Each probe compiles against its provider's headers. The older stock SDPA entry has no window argument, so only the no-window case is compared.

### What changed

- F32 now uses precise unary functions, stock sigmoid order in MLX mode, and the same row softmax and short-query attention reduction structure used in the corresponding BF16 paths. Global F32 softmax uses max, subtraction, exponential, sum and division for multiple rows in MLX mode.
- The error-function kernels use the [attributed MLX approximations](../THIRD-PARTY-MLX.txt). Include these notices with redistributed binaries.
- The unqualified top-k API flattens its input. The axis-specific entry preserves the remaining dimensions.
- Seeded results changed from Philox to Threefry2x32-20. MLX uses the high word first, keeps the first split as the next default key and returns the second. Uniform samples feed the inverse-error-function normal transform and Gumbel categorical path.
- The gated-delta fallback disables contraction. In the two-step F32 fixture, contraction changed 9 output bytes and 105 state bytes.

### Limits

The map records calls, including setup and cleanup. It does not prove each function implements every upstream behavior. For example, the current memory and wired-limit setters acknowledge requests without enforcing them. Compile retains a closure and depends preserves the inputs. These tests check the available behavior. Scalar, broadcast and transposed fixtures do not cover every layout. The proof for Threefry addresses scheduling, leaving the full bitwise transform to testing. Single-distribution inverse-CDF categorical sampling, long-sequence fused gated delta, all SDPA dispatch variants and arbitrary QQMM shapes remain outside the parity claim. A successful model text comparison covers only the specified prompt, seed, plugin and flags.

## QuickLean package verification

On qualification-host-1, the root `qpk run quicklean` gate accepted the checked-in definitions, rejected all eleven source mutations at their expected theorems, rejected a skipped replay pair during extraction, audited 786 Lean declarations and verified 38 MLX file digests. A separate package directory exercised `qpk run build` and `qpk run extract` with `QUICKSILVER_ROOT` pointing back to the checkout.

The optional [Zean pilot](../packages/quicklean/quicksilver/zean/README.md) passed via `qpk run zean` with Zig 0.17.1 and Lean 4.35.0. The certificate covers the translation of captured AIR for the exported copy of `supportsFullNax`. Correctness of the supported dimensions and the behavior of native attention dispatch remain separate obligations.
