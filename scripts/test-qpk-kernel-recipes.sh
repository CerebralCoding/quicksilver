#!/usr/bin/env bash
set -euo pipefail
qpk="$PWD/zig-out/bin/qpk"
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
cd "$root"
export GIT_ALLOW_PROTOCOL=file GIT_CONFIG_COUNT=1
export GIT_CONFIG_KEY_0="url.file://$root/.insteadOf"
export GIT_CONFIG_VALUE_0=https://github.com/fixture/
for repo in sky sea; do
  git init -q "$repo.git"
  for ver in 1.0.0 1.4.0 2.0.0; do
    echo "$repo $ver" > "$repo.git/kernel.txt"
    printf 'package:\n  name: attention\n  version: %s\n  license: MIT\n' "$ver" > "$repo.git/quickpack.yaml"
    git -C "$repo.git" add .
    git -C "$repo.git" -c user.name=fixture -c user.email=fixture@example.invalid commit -qm "$ver"
    git -C "$repo.git" tag "v$ver"
  done
done
cat > quickpack.yaml <<'YAML'
package:
  name: consumer
kernels:
  attention:
    source: github
    repo: fixture/sky
    version: "^2.0.0"
YAML
cp quickpack.yaml original
recipe() {
  cat > "$1" <<YAML
recipe:
  name: $2
target:
  endpoint: metal
overrides:
  kernels:
    attention:
      source: github
      repo: fixture/$2
      $3
YAML
}
recipe one.yaml sky 'tag: v1.0.0'
recipe two.yaml sea 'tag: v2.0.0'
recipe range.yaml sea 'version: "^1.0.0"'
recipe missing.yaml sky 'tag: v8.0.0'
recipe ambiguous.yaml sky 'tag: v1.0.0'
echo '      version: "^2.0.0"' >> ambiguous.yaml
check() {
  cat .quickpack/kernels/attention/kernel.txt
  grep -Fxq "$1 $2" .quickpack/kernels/attention/kernel.txt
  grep -q "recipe: $1" quickpack.lock
  grep -q "$(git -C "$1.git" rev-parse "v$2")" quickpack.lock
  grep -Fq "fixture/$1.git@" quickpack.lock
  cmp original quickpack.yaml
  "$qpk" verify
}
"$qpk" recipe apply one.yaml --endpoint metal
check sky 1.0.0
"$qpk" recipe inspect one.yaml --endpoint metal >plan 2>&1
grep -Fq 'fixture/sky' plan
"$qpk" install --recipe one.yaml --recipe two.yaml --endpoint metal
check sea 2.0.0
"$qpk" install --recipe two.yaml --recipe one.yaml --endpoint metal
check sky 1.0.0
"$qpk" recipe apply range.yaml --endpoint metal
check sea 1.4.0
cp quickpack.lock lock
for recipe in ambiguous missing; do
  if "$qpk" recipe apply "$recipe.yaml" --endpoint metal >bad 2>&1; then exit 1; fi
  cmp lock quickpack.lock
  check sea 1.4.0
done
"$qpk" install --offline --recipe range.yaml --endpoint metal
if "$qpk" install --frozen --recipe one.yaml --endpoint metal; then exit 1; fi
cmp lock quickpack.lock
# Introduce a new kernel, selecting only the files needed by this endpoint.
echo 'MIT License' > sky.git/LICENSE
echo 'Permission is hereby granted, free of charge, without restriction.' >> sky.git/LICENSE
echo 'irrelevant' > sky.git/unselected
git -C sky.git add .
git -C sky.git -c user.name=fixture -c user.email=fixture@example.invalid commit -qm selected
git -C sky.git tag source-only
cat > extra.yaml <<'YAML'
recipe:
  name: extra
target:
  endpoint: metal
overrides:
  kernels:
    optional:
      source: github
      repo: fixture/sky
      tag: source-only
      files: [kernel.txt]
YAML
"$qpk" recipe apply extra.yaml --endpoint metal
test -f .quickpack/kernels/optional/kernel.txt
test -f .quickpack/kernels/optional/LICENSE
test ! -e .quickpack/kernels/optional/unselected
cmp original quickpack.yaml
"$qpk" install --recipe extra.yaml --endpoint cpu
test ! -e .quickpack/kernels/optional
