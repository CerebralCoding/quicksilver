#!/usr/bin/env python3
"""Verify that all Stock MLX source files modeled in `QuicksilverProofs/MlxVersion.lean`
still match their recorded SHA-256 digests and git commit pin.

Usage:
    python3 verify_mlx_pin.py --mlx-root /path/to/mlx
    # or set MLX_SRC=/path/to/mlx
"""

import argparse
import hashlib
import os
import pathlib
import re
import subprocess
import sys

DEFAULT_MLX_ROOT = pathlib.Path(os.environ.get("MLX_SRC", "../../../mlx"))
MLX_VERSION_LEAN = pathlib.Path(__file__).resolve().parent / "QuicksilverProofs" / "MlxVersion.lean"

PINNED_COMMITS = {
    "266a9bd0145351e3c5f95b8341a576ca1d61f1b9": "MLX v0.32.4-160-g266a9bd01 (MLX_VERSION 0.33.0)",
    "6f36d7e7e099bc7927a0ac62f77e32d2bfa9359b": "MLX v0.32.5-28-g6f36d7e7e (MLX_VERSION 0.33.0)",
}


def parse_pins(lean_path: pathlib.Path) -> list[tuple[str, str]]:
    text = lean_path.read_text(encoding="utf-8")
    pattern = re.compile(
        r'relPath\s*:=\s*"([^"]+)"\s+sha256\s*:=\s*"([0-9a-f]{64})"',
        re.MULTILINE,
    )
    entries = pattern.findall(text)
    if not entries:
        raise RuntimeError(f"Failed to parse any MlxFileDigest entries from {lean_path}")
    return entries


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Stock MLX SHA-256 source pins for Quicksilver Lean 4 proofs.")
    parser.add_argument("--mlx-root", type=pathlib.Path, default=DEFAULT_MLX_ROOT)
    args = parser.parse_args()

    mlx_root: pathlib.Path = args.mlx_root
    if not mlx_root.is_dir():
        print(f"ERROR: MLX root not found: {mlx_root}", file=sys.stderr)
        return 2

    # Check git HEAD if inside a git repo
    try:
        head = subprocess.check_output(
            ["git", "-C", str(mlx_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if head in PINNED_COMMITS:
            print(f"COMMIT OK: {head} ({PINNED_COMMITS[head]})")
        else:
            print(f"WARNING: git HEAD {head} is not one of the pinned commits: {list(PINNED_COMMITS.keys())}")
    except Exception:
        print("INFO: git HEAD unavailable (not a git checkout); checking SHA-256 digests only.")

    pins = parse_pins(MLX_VERSION_LEAN)
    mismatches = 0
    for rel_path, expected_sha in pins:
        full_path = mlx_root / rel_path
        if not full_path.is_file():
            print(f"MISSING:  {rel_path}")
            mismatches += 1
            continue
        actual_sha = sha256_file(full_path)
        if actual_sha != expected_sha:
            print(f"MISMATCH: {rel_path}")
            print(f"  expected: {expected_sha}")
            print(f"  actual:   {actual_sha}")
            mismatches += 1

    if mismatches == 0:
        print(f"PIN CHECK PASSED: all {len(pins)} modeled Stock MLX files match their recorded SHA-256 digests.")
        return 0
    print(f"PIN CHECK FAILED: {mismatches} of {len(pins)} files diverged — re-verify Lean proofs!", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
