#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../dependencies.sh"
report=$(cd "$(dirname "$0")" && pwd)/report.rb
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
mkdir -p src/mlx_compat proofs
echo 'a and b' >src/mlx_compat/mlx.zig
printf 'mlx.zig\t0\t7\tpair\n' >proofs/links.tsv
echo 'QUICKLEAN_LINK QuicksilverProofs.Guards.pair QuicksilverProofs.Guards.pair_correct' > proofs/audit.log
printf 'src/mlx_compat/mlx.zig\t0\t7\tbool_and\nsrc/mlx_compat/mlx.zig\t0\t7\tbool_and\nsrc/mlx_compat/mlx.zig\t0\t1\tfuture_op\n' >nodes.tsv
ruby "$report" . > result
jq -e '.sites == 2 and .classified == 1 and .linked == 1 and .linked_percent == 50' result
reject() {
    if ruby "$report" . > /dev/null 2>reason; then exit 1; fi
    grep -q "$1" reason
}
touch src/missing.zig
reject 'inventory incomplete'
rm src/missing.zig
cp proofs/links.tsv copy
cat copy >> proofs/links.tsv
reject 'duplicate proof span'
mv copy proofs/links.tsv
: > proofs/audit.log
reject 'missing theorem'
# A theorem with sites from two source languages must name both files.
mkdir -p src/metal
echo 'x * y' >src/metal/demo.metal
printf 'src/metal/demo.metal\t0\t5\tBinaryOperator\t*\n' >>nodes.tsv
printf 'demo.metal\t0\t5\tscale\n' >>proofs/links.tsv
printf 'QUICKLEAN_LINK QuicksilverProofs.Guards.pair paired\nQUICKLEAN_LINK QuicksilverProofs.MathOrder.scale paired\n' >proofs/audit.log
ruby "$report" . > result
jq -e '.linked == 2 and (.cross_language_references.paired | keys) == ["src/metal/demo.metal", "src/mlx_compat/mlx.zig"]' result
