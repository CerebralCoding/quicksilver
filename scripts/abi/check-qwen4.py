"""Validate matching run1 P01 receipts without starting either model."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('stock',type=Path)
parser.add_argument('native',type=Path)
args = parser.parse_args()


def require(ok, message):
    if not ok:
        sys.exit(message)


def receipt(path, native):
    require((path/'valid.txt').read_text().strip()=='yes',f'{path}: invalid run')
    workload = (path/'workload.json').read_bytes()
    request = json.loads(workload)
    require(request['seed']==1234 and request['temperature']==0 and request['max_tokens']==1024,
            f'{path}: unexpected P01 sampling')
    log = (path/'serve.log').read_text(errors='replace')
    require(f'[run1] env MLX_SERVE_QWEN4_ZERO_MLX={int(native)}\n' in log,
            f'{path}: wrong provider flag')
    require(('ZERO-MLX Native Metal mode ACTIVE' in log)==native,f'{path}: unexpected runtime mode')
    model = re.search(r'^\[args\] model: (.+)$',log,re.M)
    require(model and 'Qwen4-35B-A3B-HINT4L' in model[1],f'{path}: unexpected model')
    digest = hashlib.sha256((path/'home/.mlx-serve/plugins/qwen4_hint8.dylib').read_bytes()).hexdigest()
    require('loaded qwen4_hint8 (model, sha256 '+digest[:12]+')' in log,f'{path}: plugin mismatch')
    row, = json.loads((path/'client.json').read_text())
    require((row['prompt_tokens'],row['completion_tokens'])==(17725,1024),f'{path}: token count mismatch')
    require(re.fullmatch('[0-9a-f]{64}',row['text_sha256']),f'{path}: malformed text hash')
    return {'plugin':digest, 'request':hashlib.sha256(workload).hexdigest(),
            'model':model[1], 'text':row['text_sha256']}


a,b = receipt(args.stock,False),receipt(args.native,True)
for field in a:
    require(a[field]==b[field],f'{field} mismatch: {a[field]} vs {b[field]}')
print(json.dumps(a,indent=2))
