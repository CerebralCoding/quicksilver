#!/usr/bin/env bash
set -euo pipefail
work=$1
lake=$2
stock="$MLX_SRC/mlx/backend/metal/kernels/rms_norm.metal"
pair() {
    bash "$METALEAN/quicksilver-dump.sh" stock "$1" > "$work/stock.json"
    "$work/metal" --stock-rms "$1" "$work/stock.json" "$work"
    cat "$work/GeneratedMathOrder.lean" "$work/StockRms.lean" ast/stock-rms.lean.in > "$work/Pair.lean"
}
pair "$stock"
"$lake" env lean "$work/Pair.lean"
cp "$work/Pair.lean" "$work/VerifiedPair.lean"
echo 'MLX RMSNorm ordered expressions passed (single row and looped, full and tail)'
# Change real upstream source before parsing. Bypass digest checks only for
# these scratch fixtures. Each must lower successfully and fail in Lean.
while IFS= read -r edit; do
    sed "$edit" "$stock" > "$work/drift.metal"
    pair "$work/drift.metal"
    if "$lake" env lean "$work/Pair.lean" > "$work/pair.log" 2>&1; then
        echo "Unexpectedly accepted MLX drift $edit" >&2
        exit 1
    fi
    line=$(grep -n '^  exact ⟨rfl' "$work/Pair.lean" | tail -1 | cut -d: -f1)
    grep -q "Pair.lean:$line:.*error:" "$work/pair.log" || { cat "$work/pair.log"; exit 1; }
    echo "Rejected MLX arithmetic drift $edit"
done < "$METALEAN/stock-mutations.txt"
