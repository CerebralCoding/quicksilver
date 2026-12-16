#!/usr/bin/env bash
# Run from the root after installing QuickLean. Exercise resolution in an
# isolated copy so the negative tests never edit a developer's installation.
set -euo pipefail
export QPK_BIN="${QPK_BIN:-$PWD/zig-out/bin/qpk}"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp quickpack.lock "$tmp/"
for engine in ziglean metalean; do
    path=$("$QPK_BIN" path "$engine" --from quicklean)
    mkdir -p "$tmp/$(dirname "$path")"
    cp -R "$path" "$tmp/$path"
    zig test "$path/tests.zig"
    ruby "$path/test-category.rb"
    if [[ $engine == metalean ]]; then bash "$path/test-filters.sh"; fi
done
resolve() (
    export QUICKPACK_ROOT="$tmp/.quickpack"
    source packages/quicklean/quicksilver/dependencies.sh
    [[ "$ZIGLEAN" == "$tmp/"* && "$METALEAN" == "$tmp/"* ]]
)
tmp=$(cd "$tmp" && pwd -P)
resolve
for engine in ziglean metalean; do
    path=$("$QPK_BIN" path "$engine" --from quicklean)
    mv "$tmp/$path" "$tmp/missing"
    if resolve 2>"$tmp/error"; then echo "Unexpected fallback for $engine" >&2; exit 1; fi
    grep -q 'Missing QuickLean dependencies' "$tmp/error"
    mv "$tmp/missing" "$tmp/$path"
done
