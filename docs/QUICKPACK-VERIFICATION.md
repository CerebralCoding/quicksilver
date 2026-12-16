# Quickpack Q1 and Q3 verification

[Quickpack epic](QUICKPACK-EPIC.md) · [Lean model](../packages/quicklean/quicksilver/QuicksilverProofs/Quickpack.lean) · [Mutation gate](../packages/quicklean/qpk-mutations.py)

## Run on the verification host

From the repository root with Python 3 and the pinned Lean toolchain available through Lake, run the targeted checks first.

```sh
cd packages/quicklean
lake env lean QuicksilverProofs/Quickpack.lean
python3 qpk-mutations.py "$(command -v lake)"
```

At the integration gate run `bash check.sh --lean-only` from the same directory. This imports the module, requires twenty-three named theorems in Audit.lean, checks transitive axioms and runs the mutations. The default extraction pipeline also uses verify.sh. Expect a clean baseline and twenty-four targeted rejections. A missing mutation site, unexpected success, or first error outside the intended theorem fails the gate.

## What the proofs cover

| Contract | Property | Runtime validation still required |
|---|---|---|
| Q1 canonical_twice | Sorting name ranks twice gives the same order as sorting once. | Lock encoding and mapping names to ranks need byte-level comparisons. |
| Q1 frozen_preserves, frozen_invalid, offline_plan | Frozen plans preserve disk state and reject invalid locks. Disconnected plans cannot fetch. | Check network access and filesystem effects separately. |
| Q2 unknown_rejected, first_wins, winner_sound | Unknown required observations disqualify a candidate. The earlier of equal scores wins the comparison. Every selected profile satisfies each required predicate. | Test how probes populate predicates and how the implementation computes specificity scores. |
| Q1 range_sound, release_exists, highest_compatible | A nonempty compatible subset yields the highest matching release from a descending list using half-open bounds. | The parser, prerelease rules, tag ordering and Git selection use executable fixtures. |
| Q1 sharing_exact | A shared slot requires equal pins and equal versions. | Exercise versioned diamonds, distinct sources and flat paths. |
| Q1 untouched_pin, shared_pin | A named update preserves pins outside its selected closure and pins still reachable from another root. | The model takes both reachability sets as inputs. The Git fixture in scripts/test-qpk-selection.sh publishes new tags for a shared slot and an unrelated major and checks the installed files after each update. |
| Q2 override_last, override_miss, exact_source | Later matching choices replace earlier ones, misses preserve the choice, and an exact tag matches both the source and tag. | Validate actual kernel files and lock commits with two local Git repositories. |
| Q3 rejected_keeps_roots | Any failed check preserves the old roots. | Verify failed fetch, failed patch, missing tag and denied build leave live bytes unchanged. |
| Q1 offline_exact | Acceptance requires exact schema, target and graph equality and every pinned input in cache. | Compare canonical lock bytes, reject malformed locks, isolate networking and remove a transitive object. |
| Q3 patch_revokes | Changing the ordered patch list invalidates an old script approval. | Change a patch or adapter after approval and verify no script executes. |
| Q3 interrupted | Incomplete or non-durable publication preserves all roots. | Interrupt each staging step and inject disk exhaustion. |
| Q3 switched | A switch installs the candidate, advances the epoch, retains the previous root and requires every supplied check to pass. | Inject corrupt content, escaping archive paths and denied licenses for direct and transitive inputs. Roll back offline. |
| Q3 stale_after_rollback | A competing writer using the prior epoch cannot publish after activation or rollback. | Race two writers with a reader and replay an old transaction after rollback. |
| Q3 protected_survive | A stable sweep retains exactly existing active, backup, pinned and leased IDs. | Hold leases across concurrent cleanup and verify retained content remains readable. |

These are executable protocol models. The resolver must supply a canonical closed graph and complete checks for every dependency. Identifiers abstract digests and generation IDs. Cache membership assumes verified content. Atomic root replacement, durable storage, non-wrapping epochs and a consistent GC snapshot are assumptions. The model does not establish correspondence to Zig, script execution timing, filesystem persistence or reader isolation. Mutation checks weaken the Lean definitions in temporary copies only.
