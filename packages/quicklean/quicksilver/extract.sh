#!/usr/bin/env bash
# Regenerate compiler-backed definitions or verify them and exercise negative cases.
set -euo pipefail
cd -P "$(dirname "$0")"
mode=${1:---check}
case "$mode" in --check|--write|--test) ;; *) echo 'Usage: extract.sh [--write|--check|--test]' >&2; exit 2;; esac
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
source ./dependencies.sh
zig build-exe "$ZIGLEAN/extract.zig" -O Debug -femit-bin="$work/ziglean-extract"
zig build-exe "$METALEAN/extract.zig" -O Debug -femit-bin="$work/metalean-extract"
src="${QL_SOURCE:-${QUICKSILVER_ROOT:-../../..}}/src"
host="$src/mlx_compat/mlx.zig"
reference="$src/rms_reference.zig"
elem="$src/metal/qs_elem_ops.metal"
ops="$src/metal/qs_ops.metal"
dump() {
    bash "$METALEAN/dump.sh" --std 3.2 --prefix qs_ --select targets/metal.json "$1" >"$2"
}
generate() {
    "$work/ziglean-extract" targets/zig.json "$work" host="$1" reference="${6:-$reference}" || return 1
    "$work/metalean-extract" targets/metal.json "$work" "$2" "$3" "$4" "$5" || return 1
    cat "$work/Host.tsv" "$work/Metal.tsv" > "$work/links.tsv" || return 1
    local digest
    digest=$(cat "$work/Host.spans" "$work/Metal.spans" | shasum -a 256) || return 1
    {
        cat ast/prelude.lean.in "$work/Host.lean" "$work/Metal.lean" || return 1
        printf -- '-- Audited source spans SHA-256 %s\nend QuicksilverProofs.MathOrder\n' "${digest%% *}"
    } > "$work/GeneratedMathOrder.lean"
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
while IFS='|' read -r unit contract before after theorem allowed_extra; do
    case $unit in
        host) file=$host mutator="$ZIGLEAN/mutate.sh" ;;
        reference) file=$reference mutator="$ZIGLEAN/mutate.sh" ;;
        elem) file=$elem mutator="$METALEAN/mutate.sh" ;;
        ops) file=$ops mutator="$METALEAN/mutate.sh" ;;
        *) exit 2 ;;
    esac
    changed="$work/fixture.${file##*.}"
    bash "$mutator" "$file" "$before" "$after" "$changed"
    case $unit in
        host)
            generate "$changed" "$elem" "$work/elem" "$ops" "$work/ops" ;;
        reference)
            generate "$host" "$elem" "$work/elem" "$ops" "$work/ops" "$changed" ;;
        elem)
            dump "$changed" "$work/modified"
            generate "$host" "$changed" "$work/modified" "$ops" "$work/ops" ;;
        ops)
            dump "$changed" "$work/modified"
            generate "$host" "$elem" "$work/elem" "$changed" "$work/modified" ;;
    esac
    combine $contract
    rc=0
    "$lake" env lean "$work/Fixture.lean" >"$work/log" 2>&1 || rc=$?
    if [[ $rc != 1 ]] || ! awk -v expected="$theorem" -v extra="$allowed_extra" '
        NR==FNR { if ($1=="theorem") name=$2; theorem[FNR]=name; next }
        /Fixture.lean:[0-9]+:[0-9]+: error:/ {
            split($0,f,":"); got=theorem[f[2]]
            if (got==expected) found=1
            else if (extra=="" || got!=extra) bad=1
        }
        END {exit !(found && !bad)}
    ' "$work/Fixture.lean" "$work/log"; then
        cat "$work/log" >&2
        echo "Unexpected mutation result for $theorem" >&2
        exit 1
    fi
    echo "Rejected AST mutation for $theorem"
done < targets/mutations.txt

bash targets/negative-tests.sh "$work" "$host" "$reference" "$elem" "$ops"
