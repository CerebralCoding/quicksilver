#!/usr/bin/env bash
set -euo pipefail
work=$1
lake=$2
stock="$MLX_SRC/mlx/backend/metal/kernels/rms_norm.metal"
pair() {
    bash "$METALEAN/dump.sh" -I "$MLX_SRC" --prefix rms_ --select targets/stock-rms.json --templates-only "$1" > "$work/stock.json"
    "$work/metalean-extract" targets/stock-rms.json "$work" "$1" "$work/stock.json"
    cat "$work/GeneratedMathOrder.lean" "$work/StockRms.lean" ast/stock-rms.lean.in > "$work/Pair.lean"
}
pair "$stock"
"$lake" env lean "$work/Pair.lean"
cp "$work/Pair.lean" "$work/VerifiedPair.lean"
echo 'MLX RMSNorm ordered expressions passed (single row and looped, full and tail)'
# Change real upstream source before parsing. Bypass digest checks only for
# these scratch fixtures. Each must lower successfully and fail in Lean.
while IFS='|' read -r before after; do
    bash "$METALEAN/mutate.sh" "$stock" "$before" "$after" "$work/drift.metal"
    pair "$work/drift.metal"
    if "$lake" env lean "$work/Pair.lean" > "$work/pair.log" 2>&1; then
        echo "Unexpectedly accepted MLX drift $before -> $after" >&2
        exit 1
    fi
    line=$(grep -n '^  exact ⟨rfl' "$work/Pair.lean" | tail -1 | cut -d: -f1)
    grep -q "Pair.lean:$line:.*error:" "$work/pair.log" || { cat "$work/pair.log"; exit 1; }
    echo "Rejected MLX arithmetic drift $before -> $after"
done < targets/stock-rms-mutations.txt
