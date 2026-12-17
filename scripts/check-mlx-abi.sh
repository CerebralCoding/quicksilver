#!/usr/bin/env bash
# macOS smoke test and inventory. Counts alone cannot certify compatibility.
set -euo pipefail
cd "$(dirname "$0")/.."
headers=${1:?provide a clean mlx-c checkout}
pin=3a6834635226a4c3d72135ade8a5cbc8fd2cfd76
[[ $(git -C "$headers" rev-parse HEAD) == "$pin" ]]
[[ -z $(git -C "$headers" status --porcelain -- mlx/c) ]]
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
clang -std=c11 -Wall -Werror -I"$headers" scripts/mlx-abi-smoke.c \
  -Lzig-out/lib -lquicksilver -Wl,-rpath,"$PWD/zig-out/lib" -o "$tmp/smoke"
"$tmp/smoke"
echo 'C consumer passed'
clang -std=c11 -I"$headers" -Xclang -ast-dump=json -fsyntax-only scripts/mlx-abi-smoke.c > "$tmp/ast"
nm -gU zig-out/lib/libquicksilver.dylib > "$tmp/nm"
python3 - "$tmp" <<'PY'
import json, pathlib, re, sys
root = pathlib.Path(sys.argv[1])
api = {node['name'] for node in json.loads((root/'ast').read_text())['inner']
       if node['kind'] == 'FunctionDecl' and node.get('name','').startswith('mlx_')}
exports = {line.split()[-1][1:] for line in (root/'nm').read_text().splitlines()
           if line.split() and line.split()[-1].startswith('_mlx_')}
print('Headers', len(api), 'exports', len(exports), 'shared', len(api & exports),
      'missing', len(api - exports), 'extensions', sorted(exports - api))
expected = set(re.findall(r'"(mlx_\w+)"',pathlib.Path('src/mlx_compat/exports.zig').read_text()))
manifest = {row.split('\t')[0] for row in pathlib.Path('scripts/abi/mlx-c.tsv').read_text().splitlines()}
if api != manifest or not expected <= api or len(expected) < 256:
    sys.exit('Unexpected MLX manifest or coverage regression')
expected.add('mlx_slice_update_inplace')
expected.add('mlx_empty')
if exports != expected:
    sys.exit(f'ABI drift: missing {expected-exports}, unexpected {exports-expected}')
cov_native = {
    row.split('\t')[0]
    for row in pathlib.Path('docs/MLX-COVERAGE.tsv').read_text().splitlines()[1:]
    if row.split('\t')[3] == 'native'
}
if exports != cov_native:
    sys.exit(f'MLX-COVERAGE.tsv export drift: missing {exports-cov_native}, unexpected {cov_native-exports}')
PY
python3 scripts/abi/generate.py
python3 scripts/abi/parity.py --check
if [[ ${QS_METAL_TESTS:-0} == 1 ]]; then
  clang -std=c11 -Wall -Werror -I"$headers" scripts/metal-inference.c \
    -Lzig-out/lib -lquicksilver -Wl,-rpath,"$PWD/zig-out/lib" -o "$tmp/inference"
  "$tmp/inference"
  if [[ -n ${QS_STOCK_MLX:-} ]]; then
    python3 scripts/abi/parity.py "$headers" "$QS_STOCK_MLX"
    bash scripts/check-math-order.sh "$headers" "$QS_STOCK_MLX/lib"
  fi
fi
