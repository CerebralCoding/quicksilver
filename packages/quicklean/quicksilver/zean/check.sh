#!/usr/bin/env bash
set -euo pipefail
cd -P "$(dirname "$0")/.."
source ./dependencies.sh
root="${QUICKSILVER_ROOT:-../../..}"
: "${ZEAN_SRC:?Set ZEAN_SRC to the absolute Zean checkout path}"
: "${ZEAN_TOOLCHAIN:?Set ZEAN_TOOLCHAIN to the absolute instrumented compiler report path}"
pin=786dc6bf87afe55f49877adf85d7b6c834c107a0
[[ $(git -C "$ZEAN_SRC" rev-parse HEAD) == "$pin" ]] || { echo "Expected Zean $pin" >&2; exit 1; }
git -C "$ZEAN_SRC" diff --quiet HEAD --
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
zig build-exe "$ZIGLEAN/extract.zig" -O Debug -femit-bin="$work/extract"
"$work/extract" --export-fn "$root/src/mlx_nax_sdpa.zig" supportsFullNax "$work/pilot.zig"
cd "$ZEAN_SRC"
if [[ -n "${ZEAN_LIBRARY_PATH:-}" ]]; then export DYLD_LIBRARY_PATH="$ZEAN_LIBRARY_PATH"; fi
trap 'find "$work" -name "*.stderr" -size +0 -exec tail -n 10 {} \; >&2' ERR
zig build capture -- --toolchain "$ZEAN_TOOLCHAIN" --source "$work/pilot.zig" \
    --root pilot.supportsFullNax --output "$work/air"
zig build run -- translate --capture "$work/air/report.json" --root pilot.supportsFullNax \
    --lake "$(command -v lake)" --profile scalar --namespace QuickLean.Pilot --certify "$work/certificate" --output "$work/model"
echo 'Zean checked the exported supportsFullNax AIR translation'
