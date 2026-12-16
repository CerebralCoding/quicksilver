# Quickdevice profile selection

Run from `packages/quickdevice` with an installed Quickdevice CLI.

```sh
quickdevice show --file src/fixtures/apple10.yaml --json
quickdevice check --file src/fixtures/apple10.yaml --json \
  --recipe recipes/apple-metal.yaml --recipe recipes/apple-nax.yaml \
  --recipe ../../recipes/rdna4-gfx1201.yaml --recipe ../../recipes/m5-ultra-512.yaml
quickdevice probe --no-overlay --no-metal --json
```

A file supplied to `show` or `check` is a standalone planning input. It never inherits host capabilities. Before execution, check the chosen recipe again against the intended host. Quickdevice evaluates eligibility and never executes the recipe.

## Profile v1

Unversioned legacy declarations default to v1. Other explicit versions fail. JSON includes a provenance map. Scalar fields identify the winning source, feature, endpoint and tag arrays carry sources by index, and override sources use the same keys as the values. YAML is a portable declaration. Loading it again marks its values as declared.

Host observations can be enriched by Metal, catalog entries and derived values. User, project, environment and explicit overlays apply in that order. Later values replace earlier scalars and individual override keys. Duplicate scalar or override keys within one document fail. Lists replace existing lists unless prefixed with `add_`. Missing optional user and project files are skipped. An explicitly requested file must exist.

Unknown memory and core counts use zero. Unknown unified memory is omitted in YAML and null in JSON. Missing observations fail required predicates. Catalog defaults never supply configurable GPU capacities or NAX eligibility. The Apple NAX recipe requires Apple10, Metal 4 and both NAX features. The general Metal recipe remains eligible as a fallback.

## Decisions

Repeated `--recipe` arguments preserve caller order. JSON returns one object for a single recipe and an ordered array for several. The highest specificity score wins, with the first candidate winning equal scores. Each rejection reports its first failing predicate. Exit codes are 0 for a match, 2 for no match and 1 for invalid inputs. This ranking is separate from qpk's ordered application of recipe overrides.

Use `runtime_abi` and `driver_version` for exact string equality. The runtime ABI must be supplied by a declaration. A `min_driver_version` accepts one to four decimal components and an optional matching family prefix such as `ROCm 6.9`. Missing trailing components count as zero. The macOS Metal version string is inferred from OS support. It does not identify a vendor driver build.

The Quickdevice workflow is a manual three-host native probe matrix (`workflow_dispatch`). It pins the same literal Zig 0.17.1 distribution SHA-256 hashes as the qpk release workflow; if the `QPK_ZIG_*_SHA256` repository variables are configured, they must match those hashes. Pull-request CI in `.github/workflows/ci.yml` runs the headless tests: the unit tests, `zig build quickdevice-test` and `test-selection.py`.
