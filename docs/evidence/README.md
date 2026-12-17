# Quickpack Q4 Adapter Evidence

`docs/evidence/qpk-adapters.json` records the expected deterministic outputs for the Quickpack Q4 package-adapter fixtures checked in CI by `scripts/test-adapters.sh` (invoked from `scripts/test-qpk-projects.sh` in both `Quicksilver CI` and `Release Quickpack`).

## What CI validates

On every run of `bash scripts/test-adapters.sh`, CI exercises two clean workspaces with repeated `--no-build` installs for both:

1. `synthetic_metal`: local path fixture with `recipes/adapters/mlx-serve-primitives.yaml` (`raw_asset`), unselected `Makefile` suppression, and a `replace:` patch (`replacement.txt` -> `tune.txt`).
2. `mirrored_checkout_metal`: deterministic local Git mirror exported via the `--checkout metal` (`git archive`) path with `files: [src/mlx, src/kernels]` and `recipes/adapters/mlx-serve-primitives.yaml`.

For each fixture, CI checks that the installed inventory entry count and SHA-256, synthesized manifest (`preview.yaml` / `.quickpack-adapted.yaml`) SHA-256, `THIRD_PARTY_NOTICES.md` SHA-256, and `quickpack.lock` adapter/license/path/digest/patch fields match `docs/evidence/qpk-adapters.json`. Any drift fails CI.

## Regenerating the evidence record

After intentionally changing adapter synthesis, lock serialization, notice generation, or the fixture inputs, build `qpk` and regenerate `docs/evidence/qpk-adapters.json`:

```sh
zig build qpk -Doptimize=ReleaseFast
bash scripts/test-adapters.sh --write-evidence
```

Review the diff in `docs/evidence/qpk-adapters.json` before committing.

## Separate manual Metal GPU run

Hardware execution of the pinned upstream Metal primitive remains a separate manual host verification run and is not executed by CI:

```sh
RUN_METAL_GPU=1 QPK_KEEP_EVIDENCE=1 bash scripts/test-adapters.sh --checkout metal "$MLX_SERVE_DIR"
```
