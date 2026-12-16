#!/usr/bin/env bash
# Standalone verification gate for Quicksilver's Lean 4 formal proofs.
# Runs alongside `zig build test` (invoked via `zig build quicklean`, `zig build check`, or CI).
set -euo pipefail

DIR="$(cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

# Keep the installed package byte-identical for qpk verify. Lake writes
# artifacts beside its inputs, so give it a private package directory.
if [[ -n ${QUICKSILVER_ROOT:-} ]]; then
  work=$(mktemp -d)
  trap 'rm -rf "$work"' EXIT
  tar --exclude=.lake --exclude=__pycache__ -cf - . | tar -xf - -C "$work"
  cd "$work"
  DIR="$PWD"
fi

LAKE_BIN="$(command -v lake 2>/dev/null || true)"
if [ -z "$LAKE_BIN" ] && [ -x "$HOME/.elan/bin/lake" ]; then
  LAKE_BIN="$HOME/.elan/bin/lake"
fi
if [ -z "$LAKE_BIN" ]; then
  echo "ERROR: Lean 4 'lake' not found on PATH or ~/.elan/bin/lake." >&2
  echo "Install elan (https://github.com/leanprover/elan) — toolchain $(cat lean-toolchain) is auto-selected." >&2
  exit 1
fi

echo "==> [quicklean] Building Lean 4 verification suite ($("$LAKE_BIN" --version | head -n 1))"
if [[ ${1:-} == --lean-only ]]; then
  echo "Checking committed Lean artifacts only (compiler extraction explicitly disabled)"
  shift
else
  LAKE_BIN="$LAKE_BIN" bash extract.sh --test
fi
"$LAKE_BIN" build
"$LAKE_BIN" env lean Audit.lean

echo "==> [quicklean] Auditing for zero sorry / admit / custom axiom"
python3 - << 'PY'
import pathlib, re, sys

root = pathlib.Path(".")
files = sorted(root.glob("QuicksilverProofs/**/*.lean")) + [root / "QuicksilverProofs.lean"]
bad = []

def strip_comments(src: str) -> str:
    # Remove nested /- ... -/ block comments and -- line comments
    out = []
    i, n, depth = 0, len(src), 0
    while i < n:
        if depth == 0 and src[i:i+2] == "--":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if src[i:i+2] == "/-":
            depth += 1
            i += 2
            continue
        if depth > 0 and src[i:i+2] == "-/":
            depth -= 1
            i += 2
            continue
        if depth == 0:
            out.append(src[i])
        elif src[i] == "\n":
            out.append("\n")
        i += 1
    return "".join(out)

pat = re.compile(r"\b(sorry|admit|axiom)\b")
for p in files:
    code = strip_comments(p.read_text(encoding="utf-8"))
    for lineno, line in enumerate(code.splitlines(), 1):
        m = pat.search(line)
        if m:
            bad.append(f"{p}:{lineno}: forbidden '{m.group(1)}' in `{line.strip()}`")

if bad:
    print("ERROR: forbidden proof escape hatches detected:", file=sys.stderr)
    for b in bad:
        print("  " + b, file=sys.stderr)
    sys.exit(1)
print(f"AUDIT PASSED: 0 sorry, 0 admit, 0 custom axiom across {len(files)} Lean modules.")
PY

MLX_ROOT="${1:-${MLX_SRC:-}}"
if [ -n "$MLX_ROOT" ]; then
  echo "==> [quicklean] Verifying 28 Stock MLX 0.33.0 SHA-256 pins against $MLX_ROOT"
  python3 verify_mlx_pin.py --mlx-root "$MLX_ROOT"
  (cd "$MLX_ROOT" && shasum -a 256 -c "$DIR/ast/stock.sha256")
else
  echo "==> [quicklean] Skipping MLX SHA-256 pin check (set MLX_SRC=/path/to/mlx to enable)"
fi

echo "==> [quicklean] ALL LEAN 4 CHECKS PASSED"
