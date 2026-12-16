# Direct source linkage

From the QuickLean package directory, run `qpk run coverage` on a queued
Mac with Zig 0.17.1, Xcode Metal 4, jq, Ruby and the Lean toolchain. Set
`MLX_SRC` to an absolute pinned MLX checkout to check upstream file identity.
The default output is a new `quicklean-coverage` directory at the repository
root. Use `qpk run coverage -- other-directory` for a second run. When
installed separately, set `QUICKSILVER_ROOT` to the checkout under test.

The receipt contains plugin statuses and output hashes. The summary records
source hashes and counts. In sites.tsv the byte ranges are half open.
Site IDs hash the path, node kind and exact bytes plus an occurrence ordinal
for duplicates. Unrelated line insertions normally preserve an ID. Moving
files or changing the order of identical expressions can change IDs.

## Measurement

1. Run the default pipeline and require successful generation, drift
   checks, mutation tests, Lean build and theorem audit.
2. Independently walk the Zig compiler AST of every Zig file under src and
   Clang JSON for each Metal file immediately under src/metal. Compile
   NAX files as Metal 4.0 and other units as 3.2. Rebase the split-K and
   fused fragments after prepending their shared source.
3. Classify explicit operations using [the category rules](report.rb).
   Calls use name heuristics for dispatch, buffer and synchronization.
   Ignore syntax scaffolding, declarations, literals, implicit wrappers
   and references. Retain unknown operations in the denominator. Count
   one site for identical file and byte ranges across template expansions.
4. Require every source link emitted by the generator to match an inventory
   span and a generated constant directly referenced in the type of an
   audited theorem. Count each such span once. Reject missing files,
   unmatched links, duplicate claims and changes to source hashes during
   the run.

The first Mac run on the source tree from Quicksilver commit 69016da
found 63,210 candidate spans across 40 files. 63,156 had known categories
and 54 remained unknown. The 36 linked roots comprised 20 arithmetic,
6 casts, 4 calls, 3 predicates, 2 initializers and 1 branch (0.057% overall).
Run `bash coverage/test.sh` for the accounting fixtures.

A reference in a theorem statement indicates traceability. It does not
prove that every property of the expression holds. Child operations do
not inherit credit. Model-only proofs, embedded shader strings, dynamically
generated source, headers, package code outside src, alternative compiler
configurations and the separate Zean pilot have no independent credit.
Classification completeness is relative to this inventory. A denominator
for all semantic obligations remains unknown.

The summary field `cross_language_references` lists audited theorems whose
types reference extracted definitions from multiple languages. Inspect the
theorem for the exact relationship. A table comparison, an expression-order
proof and numerical parity on hardware answer different questions.
