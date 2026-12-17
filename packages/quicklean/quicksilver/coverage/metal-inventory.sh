#!/usr/bin/env bash
# Run from the Quicksilver source checkout. The fused and split-K files are
# appended to the common GEMM prelude at runtime. Count the prelude only once.
set -euo pipefail
package=$(cd -P "$(dirname "$0")/.." && pwd)
source "$package/dependencies.sh"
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
    bash "$METALEAN/dump.sh" --inventory --std "$std" \
        --file "$file" --base "$base" "$unit" > "$tmp/rows"
    [[ -s "$tmp/rows" ]] || { echo "No AST for $file" >&2; exit 1; }
    cat "$tmp/rows"
done
