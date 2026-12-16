"""Check direct MLX-C calls in model sources against the native allowlist."""
from pathlib import Path
import argparse
import re
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('sources', nargs='+', type=Path)
args = parser.parse_args()
root = Path(__file__).resolve().parents[2]
native = set(re.findall(r'"(mlx_\w+)"', (root/'src/mlx_compat/exports.zig').read_text()))
native.add('mlx_slice_update_inplace')
calls = {}
for src in args.sources:
    if not src.exists():
        parser.error(f'missing source {src}')
    for file in sorted(src.rglob('*')) if src.is_dir() else [src]:
        if file.suffix not in ('.zig','.c','.cc','.cpp','.m','.mm'):
            continue
        for line, raw in enumerate(file.read_text().splitlines(),1):
            code = raw.split('//',1)[0]
            if file.suffix == '.zig':
                pattern = r'\b(?:mlx|qs_mlx)\.(mlx_\w+)\s*\('
            else:
                pattern = r'\b(mlx_\w+)\s*\('
            for name in re.findall(pattern,code):
                calls.setdefault(name,f'{file}:{line}')
if not calls:
    sys.exit('No direct MLX calls detected')
missing = calls.keys()-native
for name in sorted(missing):
    print(f'{calls[name]}: missing native {name}',file=sys.stderr)
print(f'{len(calls)-len(missing)}/{len(calls)} direct names exported')
sys.exit(bool(missing))
