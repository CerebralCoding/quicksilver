#!/usr/bin/env bash
# Run from the source checkout. The fused and split-K files are appended
# to the common GEMM prelude at runtime. Count the prelude only once.
set -euo pipefail
dir=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for file in src/metal/*.metal; do
    unit=$file
    base=0
    case $file in
        *nax*) std=4.0 ;;
        *) std=3.2 ;;
    esac
    case $file in
        *_splitk.metal|*_fused.metal)
            unit="$tmp/joined.metal"
            { cat src/metal/qs_mlx_nax_gemm.metal; echo; } > "$unit"
            base=$(wc -c < "$unit")
            cat "$file" >> "$unit" ;;
    esac
    xcrun -sdk macosx metal -std=metal$std -fsyntax-only -Xclang -ast-dump=json "$unit" |
        jq -r --arg file "$file" --argjson base "$base" -f "$dir/../ast/vendor/metalean/inventory.jq" > "$tmp/rows"
    [[ -s "$tmp/rows" ]] || { echo "No AST for $file" >&2; exit 1; }
    cat "$tmp/rows"
done
