#!/usr/bin/env bash
# A new report always requires fresh positive controls, mutations and audit.
set -euo pipefail
package=$(cd -P "$(dirname "$0")/.." && pwd)
source "$package/dependencies.sh"
cd "${QUICKSILVER_ROOT:-$package/../../..}"
output=${1:-quicklean-coverage}
if [[ -e "$output" ]]; then echo "Choose a new report directory: $output" >&2; exit 2; fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
snapshot() {
    find src -type f \( -name '*.zig' -o -name '*.metal' \) -exec shasum -a 256 {} + | LC_ALL=C sort
}
snapshot >"$tmp/before"
ruby "$package/../plugins/run.rb" "$package/../pipeline.json" "$PWD" "$tmp/proofs" > "$tmp/receipt.json"
bash "$ZIGLEAN/quicksilver-inventory.sh" > "$tmp/nodes.tsv"
bash "$METALEAN/quicksilver-inventory.sh" >> "$tmp/nodes.tsv"
ruby "$package/coverage/report.rb" "$tmp" > "$tmp/summary.json"
snapshot > "$tmp/after"
cmp "$tmp/before" "$tmp/after"
mkdir "$output"
cp -R "$tmp/proofs" "$output/proofs"
cp "$tmp/summary.json" "$tmp/sites.tsv" "$tmp/receipt.json" "$output/"
cat "$output/summary.json"
