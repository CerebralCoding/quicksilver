#!/bin/sh
# Run with an absolute path to the built qpk.
set -eu
qpk=${1:?absolute qpk executable}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
mkdir upstream
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > upstream/LICENSE
echo original > upstream/data
echo first > replacement
cat > quickpack.yaml <<'YAML'
package:
  name: transaction
  version: 0.1.0
kernels:
  fixture:
    source: path
    path: upstream
    build: "echo allowed > marker"
    patches:
      - replace: data
        path: replacement
YAML
pkg=.quickpack/kernels/fixture
"$qpk" install
test ! -e "$pkg/marker"
test "$(cat "$pkg/data")" = first
cp quickpack.lock first.lock
"$qpk" install
cmp first.lock quickpack.lock
test "$(cat upstream/data)" = original
echo second > replacement
"$qpk" install --allow-builds
test "$(cat "$pkg/marker")" = allowed
test "$(cat "$pkg/data")" = second
mv upstream unavailable
if "$qpk" install; then exit 1; fi
test "$(cat "$pkg/data")" = second
rm replacement
"$qpk" rollback
cmp first.lock quickpack.lock
test "$(cat "$pkg/data")" = first
test ! -e "$pkg/marker"
