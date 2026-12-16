#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
qpk="$root/zig-out/bin/qpk"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export QUICKPACK_HOME="$tmp/home" GIT_TERMINAL_PROMPT=0
if [[ $# -gt 0 ]]; then
  mirror=$(cd "$1" && pwd)
  export GIT_CONFIG_COUNT=1 GIT_ALLOW_PROTOCOL=file
  export GIT_CONFIG_KEY_0="url.file://$mirror.insteadOf"
  export GIT_CONFIG_VALUE_0=https://github.com/quicksilver-ai/quicksilver.git
fi
# The root project must resolve QuickMetal independently of untagged siblings.
mkdir "$tmp/root"
cd "$tmp/root"
cp "$root/quickpack.yaml" .
"$qpk" install quickmetal --endpoint metal
"$qpk" approve quickmetal --endpoint metal
"$qpk" verify
test ! -d .quickpack/backends/quickhip
mkdir "$tmp/consumer"
cd "$tmp/consumer"
"$qpk" init consumer
"$qpk" add backend:metal
"$qpk" resolve quickmetal --endpoint metal >plan 2>&1
cat plan
grep -Fq libquickmetal.dylib plan
"$qpk" approve quickmetal --endpoint metal
"$qpk" install --endpoint metal --allow-builds
"$qpk" install --endpoint metal --allow-builds --offline
"$qpk" verify
cmp .quickpack/backends/quickmetal/zig-out/lib/libquickmetal.dylib .quickpack/backends/libquickmetal.dylib
cc -Wall -Werror -std=c11 -I"$root/include" "$root/scripts/qpk-quickmetal.c" -o "$tmp/probe"
"$tmp/probe" "$PWD/.quickpack/backends/libquickmetal.dylib"
"$qpk" remove quickmetal
test ! -e .quickpack/backends/libquickmetal.dylib
"$qpk" rollback
"$qpk" verify
"$tmp/probe" "$PWD/.quickpack/backends/libquickmetal.dylib"
