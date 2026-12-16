#!/usr/bin/env bash
# Run against an already built qpk. No compiler, remote, or hardware required.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
qpk=$repo/zig-out/bin/qpk
if [[ $# -gt 0 ]]; then
  qpk=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
fi
[[ -x $qpk ]] || { echo "Missing executable $qpk" >&2; exit 1; }
qd=$repo/packages/quickdevice
fixtures=$qd/src/fixtures
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
mkdir home
run_qpk() {
  env -i HOME="$work/home" PATH="$PATH" "$qpk" "$@"
}
inspect() {
  local expected=$1
  shift
  run_qpk recipe inspect "$@" >inspect.log 2>&1 || { cat inspect.log >&2; exit 1; }
  grep -Fq "Matches current host: $expected" inspect.log || { cat inspect.log >&2; exit 1; }
}
reject() {
  if run_qpk "$@" >reject.log 2>&1; then
    echo "Unexpected success for $*" >&2
    exit 1
  fi
}
inspect YES "$qd/recipes/apple-nax.yaml" --device "$fixtures/apple10.yaml"
inspect NO "$qd/recipes/apple-nax.yaml" --device "$fixtures/apple9.yaml"
inspect YES "$qd/recipes/apple-metal.yaml" --device "$fixtures/apple9.yaml"
inspect NO "$qd/recipes/apple-metal.yaml" --device "$fixtures/apple10.yaml" --endpoint cpu
inspect YES "$repo/recipes/rdna4-gfx1201.yaml" --device "$fixtures/gfx1201.yaml" --endpoint rdna4
reject recipe inspect "$qd/recipes/apple-nax.yaml" --device "$fixtures/apple10.yaml" --endpoint cuda

cat > target.yaml <<'YAML'
recipe:
  name: rocm
target:
  runtime_abi: qs-1
  min_driver_version: "ROCm 6.9"
  unified_memory: false
YAML
inspect YES target.yaml --device "$fixtures/gfx1201.yaml"
sed 's/qs-1/qs-2/' target.yaml > abi.yaml
sed 's/6.9/6.11/' target.yaml > driver.yaml
inspect NO abi.yaml --device "$fixtures/gfx1201.yaml"
inspect NO driver.yaml --device "$fixtures/gfx1201.yaml"
for predicate in 'arch: "*"' 'os: "*"' 'vendor: "*"' 'device_id: "*"' 'max_vram_gb: 16' 'unified_memory: false' 'endpoint: cpu'; do
  printf 'target:\n  %s\n' "$predicate" > unknown.yaml
  inspect NO unknown.yaml --device "$fixtures/unknown.yaml"
done
printf 'schema_version: 2\n' > bad.yaml
reject recipe inspect target.yaml --device bad.yaml
printf 'schema_version: 1\nvram_gb: 8\nmemory_gib: 16\n' > bad.yaml
reject recipe inspect target.yaml --device bad.yaml
printf 'overrides:\n  TILE: 8\n  TILE: 16\n' > bad.yaml
reject recipe inspect target.yaml --device bad.yaml
printf 'target:\n  runtime_abii: qs-1\n' > typo.yaml
reject recipe inspect typo.yaml --device "$fixtures/gfx1201.yaml"

cat > quickpack.yaml <<'YAML'
package:
  name: profile-consumer
  version: 1.0.0
scripts:
  report: 'echo "$QPK_ENDPOINT/$TILE/$BASE" > result'
YAML
cat > profile.yaml <<'YAML'
device:
  schema_version: 1
  endpoints: [cpu, metal]
  overrides:
    QUICKSILVER_ENDPOINT: metal
    TILE: 8
    BASE: stable
YAML
for n in 16 32; do
  printf 'recipe:\n  name: tune-%s\ntarget:\n  endpoint: metal\nenv:\n  TILE: %s\n' "$n" "$n" > "$n.yaml"
  echo "$n" > "$n.txt"
  cat > "patch-$n.yaml" <<YAML
recipe:
  name: patch-$n
overrides:
  libs:
    example:
      patches:
        - path: $n.txt
          replace: src/value.txt
YAML
done
report() {
  local expected=$1
  shift
  rm -f result
  run_qpk run --device profile.yaml "$@" report
  grep -Fxq "$expected" result
}
report metal/32/stable --recipe 16.yaml --recipe 32.yaml
report metal/16/stable --recipe 32.yaml --recipe 16.yaml
report cpu/8/stable --endpoint cpu --recipe 32.yaml
report metal/8/stable
rm -f result
reject run --device profile.yaml --recipe patch-16.yaml --recipe patch-32.yaml report
grep -Fq ConflictingPatchReplacement reject.log
test ! -e result
echo 'qpk device profile checks passed'
