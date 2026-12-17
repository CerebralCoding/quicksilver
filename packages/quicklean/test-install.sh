#!/usr/bin/env bash
# Run from the root after installing QuickLean. Exercise resolution in an
# isolated copy so the negative tests never edit a developer's installation.
set -euo pipefail
manifest=$(cd -P "$(dirname "$0")" && pwd)/quickpack.yaml
QPK_BIN="${QPK_BIN:-$PWD/zig-out/bin/qpk}"
[[ $QPK_BIN == /* ]] || QPK_BIN="$PWD/$QPK_BIN"
export QPK_BIN
engines=()
while IFS= read -r engine; do engines+=("$engine"); done < <(awk '
    /^libs:[[:space:]]*$/ { libs = 1; next }
    libs && /^[^[:space:]#]/ { libs = 0 }
    libs && /^  [A-Za-z0-9_.-]+:/ { name = $0; sub(/^  /, "", name); sub(/:.*/, "", name); print name }
' "$manifest")
(( ${#engines[@]} > 0 )) || { echo "No engine dependencies declared in $manifest" >&2; exit 2; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp quickpack.lock "$tmp/"
for engine in "${engines[@]}"; do
    path=$("$QPK_BIN" path "$engine" --from quicklean)
    mkdir -p "$tmp/$(dirname "$path")"
    cp -R "$path" "$tmp/$path"
    (cd "$tmp/$path" && "$QPK_BIN" run test)
done
resolve() (
    export QUICKPACK_ROOT="$tmp/.quickpack"
    source packages/quicklean/quicksilver/dependencies.sh
    for engine in "${engines[@]}"; do
        var=$(printf '%s' "$engine" | tr 'a-z.-' 'A-Z__')
        val=$(printenv "$var" 2>/dev/null) || return 1
        [[ $val == "$tmp/"* ]] || return 1
    done
)
tmp=$(cd "$tmp" && pwd -P)
resolve
for engine in "${engines[@]}"; do
    path=$("$QPK_BIN" path "$engine" --from quicklean)
    mv "$tmp/$path" "$tmp/missing"
    if resolve 2>"$tmp/error"; then echo "Unexpected fallback for $engine" >&2; exit 1; fi
    grep -q 'Missing QuickLean dependencies' "$tmp/error"
    mv "$tmp/missing" "$tmp/$path"
done
