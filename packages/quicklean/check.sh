#!/usr/bin/env bash
set -euo pipefail
cd -P "$(dirname "$0")"
if [[ ${1:-} == --lean-only ]]; then
    shift
    echo "Checking committed Lean artifacts only"
    exec bash verify.sh "$@"
fi
export MLX_SRC="${1:-${MLX_SRC:-}}"
exec ruby plugins/run.rb pipeline.json "${QUICKSILVER_ROOT:-../..}"
