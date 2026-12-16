#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
zig build-exe -lc --dep quickpack_skill -Mroot=packages/quickpack/src/fault_cli.zig \
    -Mquickpack_skill=packages/quickpack/skills/quickpack/SKILL.md -femit-bin="$tmp/qpk-test"
bash scripts/test-qpk-recovery.sh "$tmp/qpk-test"
bash scripts/test-qpk-runtime.sh "$tmp/qpk-test"
