#!/usr/bin/env bash
set -euo pipefail
cd -P "$(dirname "$0")/.."
source ./dependencies.sh
exec bash "$ZIGLEAN/quicksilver-zean.sh" "${QUICKSILVER_ROOT:-../../..}"
