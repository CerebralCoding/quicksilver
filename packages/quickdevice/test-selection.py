import json, os, subprocess, tempfile
cli = os.path.abspath('./zig-out/bin/quickdevice')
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

with tempfile.TemporaryDirectory() as work:
    def path(name):
        return os.path.join(work, name)

    with open(path('floor.yaml'), 'w') as f:
        f.write('target:\n  min_vram_gb: 32\n')
    result = subprocess.run([cli, 'check', '--file', 'src/fixtures/gfx1201.yaml', '--json',
                             '--recipe', path('floor.yaml')], stdout=subprocess.PIPE)
    assert result.returncode == 2, result
    decision = json.loads(result.stdout)
    assert decision['matched'] is False
    assert decision['mismatch_reason'] == 'vram_gb below min_vram_gb', decision
    assert decision['mismatch_detail'] == 'min_vram_gb', decision

    init_args = ['init', '--out', 'profile.yaml', '--no-metal']
    init = subprocess.run([cli, *init_args], cwd=work, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert init.returncode == 0, init
    written = open(path('profile.yaml'), 'rb').read()
    profile = json.loads(subprocess.check_output([cli, 'show', '--file', 'profile.yaml', '--json'], cwd=work))
    assert profile['schema_version'] == 1 and profile['device_id'], profile

    again = subprocess.run([cli, *init_args], cwd=work, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert again.returncode != 0, again
    assert open(path('profile.yaml'), 'rb').read() == written

    with open(path('profile.yaml'), 'wb') as f:
        f.write(b'stale: content\n')
    forced = subprocess.run([cli, *init_args, '--force'], cwd=work, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert forced.returncode == 0, forced
    assert open(path('profile.yaml'), 'rb').read() == written

    nested = ['init', '--out', 'nested/dir/device.yaml', '--no-metal']
    nested_run = subprocess.run([cli, *nested], cwd=work, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert nested_run.returncode == 0, nested_run
    assert open(path('nested/dir/device.yaml'), 'rb').read() == written
