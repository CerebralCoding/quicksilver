# Lean verification epic

[Engineering tracks](EPIC.md) · [Verification design](LEAN-VERIFICATION.md) · [Proof library](../packages/quicklean/README.md)

**Goal** Detect changes in safety-critical code that invalidate the properties relied on by Metal and Quickpack. Track claims about generated predicates, abstract models and observed execution separately.

| Milestone | Evidence required | Status |
|---|---|---|
| L1 · Proof integrity | Pinned toolchain, expected theorems present, transitive dependency audit, source pins verified | Passed locally orchestrated remote gate. Missing MLX_SRC still skips the optional source check outside CI |
| L2 · Replay correspondence | Regenerate three alias guards from Zig, compare with independent truth tables, reject a mutation per branch | Passed for Boolean guards. Pointer identity, nullable inputs and traversal still need differential traces |
| L3 · Metal protocols | Check retirement, commit legality, signal advancement and both packed nibbles | Abstract proofs passed. Connect event histories to actual scheduler tickets, model overflow and failed GPU completion before claiming runtime safety |
| L4 · Package protocols | Check approval identity, activation, frozen dependency membership and retention of leased objects | Abstract proofs passed. Add real lock parsing, graph reachability and journal recovery traces before claiming crash safety |
| L5 · MLX ABI | Compare pinned declarations and compiled exports, qualify supported signatures and ownership paths | C consumer and inventory passed. The two cleanup adapters now preserve both calling conventions. Full behavioral verification remains open. See [Metal ABI gate](METAL-EPIC.md#mlx-c-compatibility-gate) |
| L6 · Expansion | Generate descriptors for ABI types, kernel dispatch and package recipes | Open. Require independent reference contracts, a passing control, a failing mutation and an implementation trace per new extractor |
| L7 · [Math order](LEAN-VERIFICATION.md#math-order) | Translate selected Metal arithmetic and Zig dispatch, prove order against independent formulas and reject altered expressions | Passed for the listed expressions. Recurrent output and state, quantized products and LayerNorm passed selected device comparisons. Extend to production shapes and dispatch variants |
| L8 · [QuickLean](../packages/quicklean/README.md) | Maintain one Quickpack package for compiler extraction, mutation checks, Lean contracts, audits and pins | Zig AST and Apple Metal Clang JSON feed the main gate. The isolated Zean pilot passed AIR correspondence for the exported supportsFullNax helper. Native refinement remains open. |

## Promotion rules

A generated file change needs review alongside its source. Keep the theorem statement independent. Reject edits that widen the trusted axiom list to make a proof pass. For changes to the generator, compare before and after output and deliberately vary control flow outside the supported grammar. For storage and GPU protocols, record the assumptions that remain outside Lean and the fault tests covering them.

The next vertical slice is a scheduler trace with two acquisitions before the first commit. Capture ticket, slot, generation, event value and terminal status. Feed it to a Lean replay checker. Check the corrected trace, then repeat a signal and require rejection at the offending event.
