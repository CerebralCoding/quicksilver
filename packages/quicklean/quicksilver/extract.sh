#!/usr/bin/env bash
# Regenerate compiler-backed definitions or verify them and exercise negative cases.
set -euo pipefail
cd -P "$(dirname "$0")"
mode=${1:---check}
case "$mode" in --check|--write|--test) ;; *) echo 'Usage: extract.sh [--write|--check|--test]' >&2; exit 2;; esac
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
zig build-exe ast/main.zig -O Debug -femit-bin="$work/extract"
src="${QL_SOURCE:-${QUICKSILVER_ROOT:-../../..}}/src"
host="$src/mlx_compat/mlx.zig"
reference="$src/rms_reference.zig"
elem="$src/metal/qs_elem_ops.metal"
ops="$src/metal/qs_ops.metal"
dump() {
    bash ast/vendor/metalean/dump.sh --std 3.2 --prefix qs_ --filter ast/metal.jq "$1" >"$2"
}
generate() {
    "$work/extract" "$1" "$work" "$2" "$3" "$4" "$5" "${6:-$reference}"
}
dump "$elem" "$work/elem"
dump "$ops" "$work/ops"
generate "$host" "$elem" "$work/elem" "$ops" "$work/ops"
for file in GeneratedAlias.lean GeneratedMathOrder.lean; do
    if [[ "$mode" == --write ]]; then
        cp "$work/$file" "QuicksilverProofs/$file"
    else
        diff -u "QuicksilverProofs/$file" "$work/$file"
    fi
done
echo "Zig and Metal AST extraction passed"
[[ "$mode" == --test ]] || exit 0

lake=${LAKE_BIN:-$(command -v lake || echo "$HOME/.elan/bin/lake")}
math="$work/GeneratedMathOrder.lean"
if [[ -n ${MLX_SRC:-} ]]; then
    bash ast/stock-rms.sh "$work" "$lake"
    math="$work/VerifiedPair.lean"
else
    echo "Skipping upstream RMSNorm comparison (set MLX_SRC)" >&2
fi
if [[ -n ${QL_OUTPUT:-} ]]; then
    cp "$work/GeneratedAlias.lean" "$work/links.tsv" "$QL_OUTPUT/"
    cp "$math" "$QL_OUTPUT/GeneratedMathOrder.lean"
fi
# Combine definitions with their independent contracts in a fresh Lean unit.
combine() {
    cat "$work/Generated$1.lean" > "$work/Fixture.lean"
    sed '1{/^import QuicksilverProofs.Generated/d;}' "QuicksilverProofs/$2.lean" >> "$work/Fixture.lean"
}
for pair in 'Alias GuardContract' 'MathOrder MathOrder'; do
    combine $pair
    "$lake" env lean "$work/Fixture.lean"
done
# Only the mutation fixture changes source text. Run the same compiler and
# extractor as the positive control. Parser failures never count as proofs.
while IFS='|' read -r unit before after theorem; do
    case $unit in
        host) file=$host ;;
        reference) file=$reference ;;
        elem) file=$elem ;;
        ops) file=$ops ;;
        *) exit 2 ;;
    esac
    changed="$work/fixture.${file##*.}"
    BEFORE="$before" AFTER="$after" perl -pe 's/\Q$ENV{BEFORE}\E/$ENV{AFTER}/g' "$file" > "$changed"
    if cmp -s "$changed" "$file"; then echo "Missing mutation site for $theorem" >&2; exit 1; fi
    if [[ $unit == host ]]; then
        generate "$changed" "$elem" "$work/elem" "$ops" "$work/ops"
        combine Alias GuardContract
    elif [[ $unit == reference ]]; then
        generate "$host" "$elem" "$work/elem" "$ops" "$work/ops" "$changed"
        combine MathOrder MathOrder
    else
        dump "$changed" "$work/modified"
        if [[ $unit == elem ]]; then
            generate "$host" "$changed" "$work/modified" "$ops" "$work/ops"
        else
            generate "$host" "$elem" "$work/elem" "$changed" "$work/modified"
        fi
        combine MathOrder MathOrder
    fi
    rc=0
    "$lake" env lean "$work/Fixture.lean" >"$work/log" 2>&1 || rc=$?
    if [[ $rc != 1 ]] || ! awk -v expected="$theorem" '
        NR==FNR { if ($1=="theorem") name=$2; theorem[FNR]=name; next }
        /Fixture.lean:[0-9]+:[0-9]+: error:/ {
            split($0,f,":"); got=theorem[f[2]]
            if (got==expected) found=1
            else if (expected!="layer_order" || got!="cast_position_matters") bad=1
        }
        END {exit !(found && !bad)}
    ' "$work/Fixture.lean" "$work/log"; then
        cat "$work/log" >&2
        echo "Unexpected mutation result for $theorem" >&2
        exit 1
    fi
    echo "Rejected AST mutation for $theorem"
done < ast/mutations.txt

# A valid edit outside the modeled guards must fail before Lean generation.
sed 's/for (i + 1\.\.n_in)/for (i + 2..n_in)/' "$host" > "$work/skip.zig"
if generate "$work/skip.zig" "$elem" "$work/elem" "$ops" "$work/ops" 2>"$work/error"; then
    echo 'Unexpectedly accepted a skipped replay pair' >&2
    exit 1
fi
grep -q '^unreviewed replay traversal:' "$work/error"
echo 'Rejected unreviewed replay traversal'

# Unknown indices must be rejected before lowering, even if stripping the
# subscript would leave the same multiplication tree.
sed 's/wv\[i\] \* bfloat16_t(float(cached_x\[i\])/wv[0] * bfloat16_t(float(cached_x[i])/' "$ops" > "$work/lane.metal"
dump "$work/lane.metal" "$work/lane.json"
if generate "$host" "$elem" "$work/elem" "$work/lane.metal" "$work/lane.json" 2>"$work/error"; then
    echo 'Unexpectedly accepted a different RMSNorm weight lane' >&2
    exit 1
fi
grep -q 'qs_rms_norm_mlx_bf16: UnknownLeaf' "$work/error"
echo 'Rejected unmodeled RMSNorm lane'
