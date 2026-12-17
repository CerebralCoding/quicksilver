#!/usr/bin/env bash
# A new report always requires fresh positive controls, mutations and audit.
set -euo pipefail
package=$(cd -P "$(dirname "$0")/.." && pwd)
cd "${QUICKSILVER_ROOT:-$package/../../..}"
repo=$(pwd -P)
frontends=()
while IFS= read -r dir; do frontends+=("$dir"); done < <(ruby "$package/coverage/report.rb" --engine-dirs)
(( ${#frontends[@]} > 0 )) || { echo "No frontend engines declared in QuickLean quickpack.yaml" >&2; exit 2; }
export QL_FRONTENDS=$(printf '%s\n' "${frontends[@]}")
output=${1:-quicklean-coverage}
if [[ -e "$output" ]]; then echo "Choose a new report directory: $output" >&2; exit 2; fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sources() { ruby "$package/coverage/report.rb" --sources; }
snapshot() {
    local files=()
    local owner file
    while IFS=$'\t' read -r owner file; do files+=("$file"); done < <(sources)
    (( ${#files[@]} > 0 )) || { echo "No frontend sources found" >&2; exit 2; }
    printf '%s\0' "${files[@]}" | xargs -0 shasum -a 256 | LC_ALL=C sort
}
script_command() {
    awk -v key="$1" '
        /^scripts:[[:space:]]*$/ { scripts = 1; next }
        scripts && /^[^[:space:]#]/ { scripts = 0 }
        scripts && $0 ~ "^  " key ":" {
            line = $0
            sub("^  " key ":[[:space:]]*", "", line)
            print line
            exit
        }
    ' "$2/quickpack.yaml"
}
inventory() {
    local dir=$1
    local cmd own_file
    local own_files=()
    while IFS=$'\t' read -r owner own_file; do
        if [[ $owner == "$dir" ]]; then own_files+=("$repo/$own_file"); fi
    done < <(sources)
    (( ${#own_files[@]} > 0 )) || { echo "No sources found for frontend $dir" >&2; exit 2; }
    cmd=$(script_command inventory "$dir")
    if [[ -n $cmd ]]; then
        local quoted=""
        local arg
        for arg in "${own_files[@]}"; do quoted+=" $(printf '%q' "$arg")"; done
        (cd "$dir" && eval "$cmd$quoted")
    elif [[ -f $dir/quicksilver-inventory.sh ]]; then
        bash "$dir/quicksilver-inventory.sh"
    elif [[ -f $dir/inventory.sh ]]; then
        (cd "$dir" && bash inventory.sh "${own_files[@]}")
    else
        echo "Frontend $dir declares no inventory script and has no inventory.sh or quicksilver-inventory.sh hook" >&2
        exit 2
    fi
}
snapshot >"$tmp/before"
ruby "$package/../plugins/run.rb" "$package/../pipeline.json" "$PWD" "$tmp/proofs" > "$tmp/receipt.json"
: > "$tmp/nodes.tsv"
for dir in "${frontends[@]}"; do
    inventory "$dir" >> "$tmp/nodes.tsv"
done
ruby "$package/coverage/report.rb" "$tmp" > "$tmp/summary.json"
snapshot > "$tmp/after"
cmp "$tmp/before" "$tmp/after"
mkdir "$output"
cp -R "$tmp/proofs" "$output/proofs"
cp "$tmp/summary.json" "$tmp/sites.tsv" "$tmp/receipt.json" "$output/"
cat "$output/summary.json"
