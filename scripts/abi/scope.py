"""Generate the Metal API scope inventory from a plugin tree and a TurboNAX Git clone."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('plugin', type=Path)
parser.add_argument('turbonax', type=Path)
args = parser.parse_args()
plugin = args.plugin
pin = re.search(r'turbonax/archive/([a-f0-9]{40})', (plugin/'build.zig.zon').read_text())[1]
headers = {row.split('\t')[0] for row in (HERE/'mlx-c.tsv').read_text().splitlines()}
native = set(re.findall(r'"(mlx_\w+)"', (REPO/'src/mlx_compat/exports.zig').read_text()))
wrapper = (plugin/'src/sdk_mlx_wrap.zig').read_text()
delegates = set(re.findall(r'\bqs\.mlx\.(mlx_\w+)\(', wrapper))
rejects = set()
for name, body in re.findall(r'    pub fn (mlx_\w+)\((.*?)\n    \}', wrapper, re.S):
    if 'if (zeroMlxEnabled()) return -1;' in body:
        rejects.add(name)


def index(files):
    found = defaultdict(set)
    for path, text in files:
        if 'test' in Path(path).stem or path.startswith('src/tests/'):
            continue
        for line in text.splitlines():
            code = line.split('//', 1)[0]
            for symbol in re.findall(r'\b(?:mlx|qs_mlx)\.(mlx_\w+)\s*\(', code):
                found[symbol].add(path)
    return found


def git(*cmd):
    return subprocess.check_output(['git', '-C', str(args.turbonax), *cmd], text=True)


skip = {'sdk_mlx_wrap.zig', 'quicksilver_bridge.zig', 'quicksilver_bridge_noop.zig', 'metal_launch.zig'}
qwen = index((str(p.relative_to(plugin)), p.read_text())
             for p in [plugin/'plugin.zig', plugin/'config.zig', *sorted((plugin/'src').glob('*.zig'))]
             if p.name not in skip)
paths = git('ls-tree', '-r', '--name-only', pin, 'src').splitlines()
turbo = index((p, git('show', f'{pin}:{p}')) for p in paths if p.endswith('.zig'))


def action(name):
    op = name[4:]
    if name in qwen:
        return 'protect-qwen' if name in native and name in delegates else 'review-qwen'
    if op.startswith(('cuda_', 'fast_cuda_')):
        return 'outside-metal'
    if op.startswith(('fft_', 'linalg_', 'closure_custom_', 'closure_value_and_grad_', 'detail_vmap_')) or op in {
        'checkpoint', 'custom_function', 'custom_vjp', 'jvp', 'vjp', 'value_and_grad',
        'stop_gradient', 'fast_cross_entropy', 'bartlett', 'blackman', 'hamming', 'hanning',
    }:
        return 'mlx-non-llm'
    if op in {
        'fast_gated_delta_update', 'fast_layer_norm', 'softmax', 'softmax_axes',
        'gather_qqmm', 'qqmm', 'segmented_mm', 'block_masked_mm', 'from_fp8',
        'to_fp8', 'random_categorical_num_samples', 'random_categorical_shape',
        'metal_is_nax_available', 'get_default_stream', 'synchronize_default',
    }:
        return 'inference-extension' if name in native else 'next-model'
    if name in native:
        return 'retain-native'
    return 'defer'


if len(headers) != 676 or not native <= headers or not qwen or not turbo:
    raise SystemExit('Unexpected inventory inputs')
print('symbol\taction\tnative_export\tsdk_direct\tsdk_rejects_zero_mode\tqwen_files\tturbonax_files')
for name in sorted(headers):
    print(name, action(name), int(name in native), int(name in delegates), int(name in rejects),
          ','.join(sorted(qwen.get(name, ()))) or '-', ','.join(sorted(turbo.get(name, ()))) or '-', sep='\t')
print(pin, Counter(map(action, headers)), file=sys.stderr)
print('outside upstream:', sorted(qwen.keys()-headers), file=sys.stderr)
