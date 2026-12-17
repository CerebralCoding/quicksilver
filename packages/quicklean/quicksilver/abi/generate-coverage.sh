#!/usr/bin/env bash
# Generate or drift-check docs/MLX-COVERAGE.tsv strictly from compiler ASTs
# (clanglean + ziglean) and pinned inputs (mlx-c + plugins/qwen4_hint8).
set -euo pipefail
abi_dir=$(cd -P "$(dirname "$0")" && pwd)
ql_dir=$(cd -P "$abi_dir/.." && pwd)
mode=${1:---check}
case "$mode" in --check|--write) ;; *) echo 'Usage: generate-coverage.sh [--check|--write]' >&2; exit 2;; esac

: "${MLX_C_SRC:?Set MLX_C_SRC to the pinned mlx-c checkout path}"
: "${QWEN4_PLUGIN_SRC:?Set QWEN4_PLUGIN_SRC to the pinned davidtai/plugins checkout path}"

if [[ -z ${ZIGLEAN:-} || -z ${CLANGLEAN:-} ]]; then
    source "$ql_dir/dependencies.sh"
fi
repo=$(cd -P "${QUICKSILVER_ROOT:-$ql_dir/../../..}" && pwd)

# Verify exact git commits and tree SHA-256 digests of pinned inputs.
mlx_pin=$(jq -r '.mlx_c.commit' "$abi_dir/pins.json")
qwen_pin=$(jq -r '.qwen4_hint8.commit' "$abi_dir/pins.json")
[[ $(git -C "$MLX_C_SRC" rev-parse HEAD) == "$mlx_pin" ]] || { echo "Expected mlx-c commit $mlx_pin" >&2; exit 1; }
[[ $(git -C "$QWEN4_PLUGIN_SRC" rev-parse HEAD) == "$qwen_pin" ]] || { echo "Expected plugins commit $qwen_pin" >&2; exit 1; }
python3 "$abi_dir/merge-coverage.py" --verify-pins "$abi_dir/pins.json" "$MLX_C_SRC" "$QWEN4_PLUGIN_SRC"

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# Lean 4 toolchains bundle a minimal clang on PATH without system C headers.
# On macOS, prefer the system Apple Clang for AST dumping while keeping other tools intact.
clang_path=$PATH
if [[ $(uname -s) == Darwin && -x /usr/bin/clang && -x /usr/bin/clang++ ]]; then
    mkdir -p "$work/ccbin"
    ln -s /usr/bin/clang "$work/ccbin/clang"
    ln -s /usr/bin/clang++ "$work/ccbin/clang++"
    clang_path="$work/ccbin:$PATH"
fi

zig build-exe "$ZIGLEAN/inspect.zig" -O Debug -femit-bin="$work/ziglean-inspect"
zig build-exe "$CLANGLEAN/extract.zig" -O Debug -femit-bin="$work/clanglean-extract"

# 1. Extract all mlx_* C declarations from pinned mlx-c headers via clanglean.
printf '#include <mlx/c/mlx.h>\n' > "$work/umbrella.c"
PATH="$clang_path" bash "$CLANGLEAN/dump.sh" --lang c -I "$MLX_C_SRC" --abi-decls --prefix mlx_ "$work/umbrella.c" > "$work/mlx-c-abi.jsonl"
"$work/clanglean-extract" --abi "$work/mlx-c-abi.jsonl" "$work/mlx-c-abi.tsv"

# 2. Extract Zig C-ABI functions and export allowlist via ziglean.
(cd "$repo" && "$work/ziglean-inspect" --abi-fns --prefix mlx_ src/mlx_compat/mlx.zig) > "$work/zig-abi.jsonl"
(cd "$repo" && "$work/ziglean-inspect" --string-list src/mlx_compat/exports.zig names) > "$work/exports.txt"

# 3. Scan pinned qwen4_hint8 consumer via ziglean (excluding bridge/wrapper shims & tests).
qwen_sub=$(jq -r '.qwen4_hint8.subdir' "$abi_dir/pins.json")
qwen_files=()
while IFS= read -r rel; do
    qwen_files+=("$QWEN4_PLUGIN_SRC/$qwen_sub/$rel")
done < <(python3 - "$abi_dir/pins.json" "$QWEN4_PLUGIN_SRC/$qwen_sub" <<'PY'
import json, pathlib, sys
pins = json.loads(pathlib.Path(sys.argv[1]).read_text())
excl = set(pins["qwen4_hint8"]["exclude_files"])
root = pathlib.Path(sys.argv[2])
for p in sorted(root.glob("**/*.zig")):
    rel = p.relative_to(root).as_posix()
    if rel not in excl:
        print(rel)
PY
)
"$work/ziglean-inspect" --calls --prefix mlx_ "${qwen_files[@]}" > "$work/qwen-calls.jsonl"

# 4. Attribute Zig test calls via ziglean.
(cd "$repo" && "$work/ziglean-inspect" --calls --prefix mlx_ src/tests.zig src/gpu_tests.zig) > "$work/zig-test-calls.jsonl"

# 5. Attribute C test calls via clanglean (preprocessed AST expands macros automatically).
python3 "$abi_dir/merge-coverage.py" --gen-parity-inc "$work/mlx-c-abi.tsv" "$work/exports.txt" "$work/generated.inc"
: > "$work/trace.inc"
: > "$work/c-test-calls.jsonl"
for cfile in scripts/mlx-abi-smoke.c scripts/metal-inference.c scripts/math-order.c scripts/abi/parity.c scripts/abi/cuda-rms.c; do
    PATH="$clang_path" bash "$CLANGLEAN/dump.sh" --lang c -I "$MLX_C_SRC" -I "$work" --calls --call-prefix mlx_ --file "$cfile" "$repo/$cfile" >> "$work/c-test-calls.jsonl"
done

# 6. Merge all compiler-AST outputs into docs/MLX-COVERAGE.tsv.
python3 "$abi_dir/merge-coverage.py" --merge \
    "$repo" \
    "$abi_dir/pins.json" \
    "$abi_dir/scope.tsv" \
    "$work/mlx-c-abi.tsv" \
    "$work/zig-abi.jsonl" \
    "$work/exports.txt" \
    "$work/qwen-calls.jsonl" \
    "$work/zig-test-calls.jsonl" \
    "$work/c-test-calls.jsonl" \
    "${QL_AUDIT_LOG:-}" \
    "$work/MLX-COVERAGE.tsv"

target="$repo/docs/MLX-COVERAGE.tsv"
if [[ $mode == --write ]]; then
    cp "$work/MLX-COVERAGE.tsv" "$target"
    echo "Wrote $target ($(wc -l < "$target") lines)"
else
    diff -u "$target" "$work/MLX-COVERAGE.tsv"
    echo "MLX-COVERAGE.tsv matches compiler ASTs (0 drift)"
fi
