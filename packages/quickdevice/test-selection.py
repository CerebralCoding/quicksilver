import json, subprocess
cli = './zig-out/bin/quickdevice'
recipes = ['recipes/apple-metal.yaml', 'recipes/apple-nax.yaml',
           '../../recipes/rdna4-gfx1201.yaml', '../../recipes/m5-ultra-512.yaml']
for fixture, expected in [('apple10', 1), ('apple9', 0), ('gfx1201', 2), ('unknown', None)]:
    args = ['--file', f'src/fixtures/{fixture}.yaml', '--json']
    profile = json.loads(subprocess.check_output([cli, 'show', *args]))
    assert profile['provenance']['device_id'] == 'declared'
    for order in (recipes, recipes[::-1]):
        result = subprocess.run([cli, 'check', *args, *[v for r in order for v in ('--recipe', r)]],
                                stdout=subprocess.PIPE)
        assert result.returncode == (2 if expected is None else 0), result
        decisions = json.loads(result.stdout)
        assert [d['recipe'] for d in decisions] == order
        assert [d['recipe'] for d in decisions if d['selected']] == ([] if expected is None else [recipes[expected]])
        assert all(d['matched'] or d['mismatch_reason'] for d in decisions)
