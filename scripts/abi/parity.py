"""Generate direct calls for compatible native signatures, compare separate Metal processes."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parent
root = here.parents[1]
native = set(re.findall(r'"(mlx_\w+)"',(root/'src/mlx_compat/exports.zig').read_text()))
headers = dict(line.split('\t') for line in (here/'mlx-c.tsv').read_text().splitlines())
calls = []
for name in sorted(native):
    args = headers[name].removeprefix('int (mlx_array *, const mlx_array, ').removesuffix('const mlx_stream)')
    if not headers[name].startswith('int (mlx_array *, const mlx_array, '):
        continue
    if name in {'mlx_matmul','mlx_take'}:
        continue
    inputs = {'':'x','const mlx_array, ':'x,b','int, bool, ':'x,1,true','bool, ':'x,true','int, ':'x,1'}.get(args)
    if name in {'mlx_left_shift','mlx_right_shift','mlx_bitwise_xor','mlx_bitwise_and'}:
        inputs='i,j'
    if inputs and name not in {'mlx_expand_dims','mlx_repeat_axis','mlx_topk','mlx_argpartition_axis'}:
        calls.append(f'RUN("{name}",{name}(&y,{inputs},s));')

def require_coverage(covered, total):
    # Keep both the validated baseline and the ratio as the ABI grows.
    if covered < 244 or covered * 100 < total * 95:
        sys.exit(f'Need at least 244 shared exports and >=95% coverage, got {covered}/{total}')


def inventory():
    shared = (here/'values.h').read_text()
    sources = {'stock comparison': shared+(here/'parity.c').read_text()+'\n'+'\n'.join(calls),
               'ABI smoke': shared+(here.parent/'mlx-abi-smoke.c').read_text(),
               'Metal checks': (here.parent/'metal-inference.c').read_text()}
    rows = ['symbol\ttest_sources']
    missing = []
    for name in sorted(native | {'mlx_slice_update_inplace', 'mlx_empty'}):
        tests = [label for label,text in sources.items() if re.search(r'\b'+name+r'\s*\(',text)]
        for suffix in re.findall(r'^    SCALAR\(\w+,(\w+),',sources['ABI smoke'],re.M):
            if name in ('mlx_array_item_'+suffix,'mlx_array_data_'+suffix):
                tests.extend(['stock comparison','ABI smoke'])
        if not tests:
            missing.append(name)
        rows.append(name+'\t'+', '.join(dict.fromkeys(tests)))
    if missing:
        sys.exit('Missing test calls: '+', '.join(missing))
    covered = sum('stock comparison' in row for row in rows if row.split('\t')[0] in native)
    require_coverage(covered, len(native))
    return '\n'.join(rows)+'\n'


path = root/'docs/METAL-TESTS.tsv'
if sys.argv[1:] == ['--write']:
    path.write_text(inventory())
    sys.exit(0)
if path.read_text() != inventory():
    sys.exit('Stale test map. Review new cases and run scripts/abi/parity.py --write')
if sys.argv[1:] == ['--check']:
    # Exercise boundary conditions even in jobs without a GPU.
    require_coverage(244, 256)
    require_coverage(247, 260)
    for count, total in [(243, 256), (243, 250), (246, 260)]:
        try:
            require_coverage(count, total)
        except SystemExit:
            continue
        sys.exit(f'Coverage gate accepted regression {count}/{total}')
    print('All native exports have test call sites. Coverage guard passed.')
    sys.exit(0)


def run(tmp,inc,lib,provider):
    binary=tmp/provider
    old='window_size' not in (inc/'mlx/c/fast.h').read_text()
    subprocess.run(['clang','-std=c11',*(['-DOLD_SDPA'] if old else []),'-I'+str(inc),'-I'+str(tmp),
                    str(here/'parity.c'),'-L'+str(lib),'-l'+provider,'-Wl,-rpath,'+str(lib),'-o',str(binary)],check=True)
    p=subprocess.run([binary],env=dict(os.environ,QUICKSILVER_MATH_ORDER='mlx'),capture_output=True,text=True)
    if p.returncode:
        sys.exit(provider+' failed: '+p.stderr[-700:])
    rows={}
    for line in p.stdout.splitlines():
        name,meta,*data=line.split()
        rows[name]=(meta,data)
    reached = {line[6:] for line in p.stderr.splitlines() if line.startswith('TRACE ')}
    return rows, reached & native

with tempfile.TemporaryDirectory() as path:
    tmp=Path(path)
    # Wrap the real calls after including the provider headers. Record even
    # macro-expanded scalar accessors, but never count unexecuted branches.
    (tmp/'trace.inc').write_text('\n'.join(
        f'#define {name}(...) (fprintf(stderr,"TRACE {name}\\n"), {name}(__VA_ARGS__))'
        for name in sorted(native))+'\n')
    (tmp/'generated.inc').write_text('\n'.join(calls))
    if sys.argv[1]=='--compile':
        subprocess.run(['clang','-std=c11','-Wall','-Werror','-fsyntax-only','-I'+sys.argv[2],
                        '-I'+str(tmp),str(here/'parity.c')],check=True)
        sys.exit(0)
    stock=Path(sys.argv[2]).resolve()
    ref,stock_calls=run(tmp,stock/'include',stock/'lib','mlxc')
    actual,native_calls=run(tmp,Path(sys.argv[1]).resolve(),root/'zig-out/lib','quicksilver')
    both = stock_calls & native_calls
    print(f'Executed on both providers: {len(both)}/{len(native)} ({len(both)/len(native):.2%})')
    print('Unreached:', ', '.join(sorted(native - both)))
    require_coverage(len(both), len(native))
    mapped = {line.split('\t')[0] for line in (root/'docs/METAL-TESTS.tsv').read_text().splitlines()
              if 'stock comparison' in line} & native
    if mapped != both:
        sys.exit(f'Execution and coverage map disagree: {sorted(mapped ^ both)}')
    if ref.keys()!=actual.keys() or len(ref)!=len(calls)+82:
        sys.exit(f'Incomplete comparison {len(ref)} for {len(calls)} generated cases')
    failed=[]
    for name,(meta,data) in ref.items():
        shape,values=actual[name]
        if meta!=shape or len(values)!=len(data) or not data:
            failed.append(name)
            print(name,'metadata mismatch',meta,shape)
        elif data!=values:
            failed.append(name)
            delta=[i for i,(a,b) in enumerate(zip(data,values)) if a!=b]
            print(name,len(delta),'of',len(data),'bytes differ, first offset',delta[0])
    print(len(ref)-len(failed),'of',len(ref),'identical cases')
    sys.exit(bool(failed))
