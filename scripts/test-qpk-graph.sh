#!/usr/bin/env bash
set -euo pipefail
qpk=$PWD/zig-out/bin/qpk
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
pkg() {
  mkdir -p "$1"
  printf 'package:\n  name: %s\n  version: %s.0.0\n  license: MIT\n' "$2" "$3" > "$1/quickpack.yaml"
}
edge() {
  printf '  %s:\n    source: path\n    path: %s\n    version: "^%s.0.0"\n' "$1" "$2" "$3"
}
pkg . app 1
echo libs: >> quickpack.yaml
for major in 1 2; do
  pkg v$major shared "$major"
  for parent in a b; do
    name=$parent$major
    pkg "$name" "$name" 1
    echo libs: >> "$name/quickpack.yaml"
    edge shared v$major "$major" >> "$name/quickpack.yaml"
    edge "$name" "$name" 1 >> quickpack.yaml
  done
done
edge chain0 chain0 1 >> quickpack.yaml
for ((i=0; i<=70; i++)); do
  pkg chain$i chain$i 1
  echo libs: >> chain$i/quickpack.yaml
  next=$(((i+1)%71))
  edge chain$next chain$next 1 >> chain$i/quickpack.yaml
done
"$qpk" install
"$qpk" tree > graph
"$qpk" why shared > why
test "$(wc -l < why)" -eq 8
test "$(find .quickpack/libs -name 'shared*' -type d | wc -l)" -eq 2
if "$qpk" path shared; then exit 1; fi
for major in 1 2; do
  slot=$("$qpk" path shared --from a$major)
  test "$slot" = "$("$qpk" path shared --from b$major)"
  cmp "$slot/quickpack.yaml" v$major/quickpack.yaml
done
"$qpk" why chain70 > chain
test "$(wc -l < chain)" -eq 72
grep -q 'chain70 -> chain0' graph
# Every offline miss needs a finite project-rooted path, including cycles
# beyond the old 64-level reporting limit. Trap network tools on both paths.
mkdir trap-bin
for program in git curl wget; do
  printf '#!/bin/sh\ntouch "$PWD/network-attempt"\nexit 97\n' > "trap-bin/$program"
  chmod +x "trap-bin/$program"
done
PATH="$PWD/trap-bin:$PATH" "$qpk" install --offline
mv .quickpack/libs/chain70 hidden
if PATH="$PWD/trap-bin:$PATH" "$qpk" install --offline >miss 2>&1; then exit 1; fi
test ! -f network-attempt
grep -Eq 'sha256=[0-9a-f]{64} for app -> chain0 -> chain1 .* -> chain69 -> chain70$' miss
mv hidden .quickpack/libs/chain70
cp quickpack.lock before
"$qpk" install
cmp before quickpack.lock
"$qpk" verify
echo 'Flat versions, deduplication, deep chain, cycle and lock replay passed'
# A named install cannot steal another branch's shared slot.
"$qpk" install a2
cmp before quickpack.lock
"$qpk" install --offline
"$qpk" update b1
for major in 1 2; do
  slot=$("$qpk" path shared --from a$major)
  test "$slot" = "$("$qpk" path shared --from b$major)"
  cmp "$slot/quickpack.yaml" v$major/quickpack.yaml
done
# A shared child survives its first parent. Removing the last parent drops
# its slot and removing the only root of a cycle drops the entire cycle.
one=$("$qpk" path shared --from a1)
two=$("$qpk" path shared --from a2)
"$qpk" remove a1
test ! -d .quickpack/libs/a1
test "$one" = "$("$qpk" path shared --from b1)"
"$qpk" remove b1
test ! -d "$one"
test "$two" = "$("$qpk" path shared --from a2)"
"$qpk" remove chain0
test ! -d .quickpack/libs/chain70
"$qpk" install --offline
"$qpk" verify
"$qpk" install a2
test "$two" = "$("$qpk" path shared --from a2)"
test "$two" = "$("$qpk" path shared --from b2)"
test "$(find .quickpack/libs -name 'shared*' -type d | wc -l)" -eq 1
