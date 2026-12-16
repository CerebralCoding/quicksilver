#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
headers=${1:?MLX-C checkout}
stock=${2:?directory containing libmlxc.dylib}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
run() {
    clang -std=c11 -I"$headers" scripts/math-order.c -L"$1" -l"$2" -Wl,-rpath,"$1" -o "$tmp/$2"
    "$tmp/$2" > "$tmp/$2.bin"
}
run "$PWD/zig-out/lib" quicksilver
run "$stock" mlxc
cmp "$tmp/quicksilver.bin" "$tmp/mlxc.bin"
echo "LayerNorm matched across 9 widths and 3 types"
