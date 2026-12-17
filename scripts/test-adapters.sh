#!/usr/bin/env bash
# Q4. Default mode exercises synthetic + deterministic local Git mirror fixtures,
# checks docs/evidence/qpk-adapters.json for drift, and never executes package builds.
# Regenerate evidence: bash scripts/test-adapters.sh --write-evidence
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
export LC_ALL=C
external=false
write_evidence=false
evidence_path="$root/docs/evidence/qpk-adapters.json"
mlx_sha=f988e354617dee7682d27f78a4eb4d4155428f89
case ${1:-} in
  --checkout)
    if [[ $# == 3 ]]; then
      case $2 in
        metal) set -- "$@" "$mlx_sha" ;;
      esac
    fi
    if [[ $# != 4 || ! $2 =~ ^(metal)$ || ! $4 =~ ^[0-9a-f]{40}$ ]]; then
      echo "usage: $0 --checkout metal LOCAL_REPO [FULL_COMMIT]" >&2
      exit 2
    fi
    external=true
    checkout=$(cd "$3" && pwd)
    commit=$4
    export GIT_NO_LAZY_FETCH=1 GIT_ALLOW_PROTOCOL=
    [[ $(git -C "$checkout" rev-parse --verify "$commit^{commit}") = "$commit" ]]
    set -- "$2" ;;
  --write-evidence)
    if [[ $# -gt 2 ]]; then
      echo "usage: $0 --write-evidence [EVIDENCE_JSON_PATH]" >&2
      exit 2
    fi
    write_evidence=true
    if [[ $# == 2 ]]; then
      evidence_path=$2
    fi
    set -- metal ;;
  --pin)
    if [[ $# == 1 ]]; then set -- --pin "$mlx_sha"; fi
    if [[ $# != 2 || ! $2 =~ ^[0-9a-f]{40}$ ]]; then
      echo "usage: $0 --pin [MLX_SERVE_COMMIT] (40 lowercase hex each)" >&2
      exit 2
    fi
    cat <<YAML
package:
  name: external-adapters
  version: 0.1.0
  license: MIT
libs:
  mlx_serve_primitives:
    source: github
    repo: ddalcu/mlx-serve
    files: [src/mlx, src/kernels]
    rev: "$2"
    endpoints: [metal]
    adapter: recipes/adapters/mlx-serve-primitives.yaml
YAML
    exit 0 ;;
  ''|metal) ;;
  *) echo "Unsupported adapter endpoint '$1'. Choose metal." >&2; exit 2 ;;
esac
if [[ -z ${QPK:-} && -x $root/zig-out/bin/qpk ]]; then QPK=$root/zig-out/bin/qpk; fi
qpk=$(command -v "${QPK:-qpk}") || { echo "Set QPK to the qpk binary" >&2; exit 2; }
[[ $qpk = /* ]] || qpk="$PWD/$qpk"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/qpk-adapters.XXXXXXXX")
tmp=$(cd "$tmp" && pwd)
if [[ -z ${QPK_KEEP_EVIDENCE:-} ]]; then
  trap 'rm -rf "$tmp"' EXIT
else
  echo "Evidence directory $tmp"
fi

bash "$root/scripts/test-adapters.sh" --pin | cmp - "$root/recipes/adapters/pinned-example.yaml"

snapshot() {
  "$qpk" verify
  "$qpk" notices --write
  grep -q "$name" THIRD_PARTY_NOTICES.md
  if ! "$external"; then
    grep -q "$(shasum -a 256 replacement.txt | cut -d ' ' -f1)" quickpack.lock
    cmp replacement.txt "$installed/tune.txt"
  fi
  cmp preview.yaml "$installed/.quickpack-adapted.yaml"
  # Compare symlinks as entries. Some upstream trees contain directory cycles.
  git diff --no-index --exit-code --no-ext-diff --no-textconv --quiet original upstream
  python3 - "$installed" > inventory.txt <<'PYTHON'
import hashlib, json, os, sys
for root, dirs, files in os.walk(sys.argv[1], followlinks=False):
    dirs.sort()
    for name in sorted(files + [d for d in dirs if os.path.islink(os.path.join(root, d))]):
        path = os.path.join(root, name)
        if os.path.islink(path):
            digest = 'link:' + os.readlink(path)
        else:
            h = hashlib.sha256()
            with open(path, 'rb') as stream:
                for block in iter(lambda: stream.read(1048576), b''):
                    h.update(block)
            digest = h.hexdigest()
        print(json.dumps([path, digest]))
PYTHON
  mkdir "$1"
  cp quickpack.yaml preview.yaml quickpack.lock THIRD_PARTY_NOTICES.md inventory.txt "$1/"
}

exercise() (
  endpoint=$1
  mkdir "$tmp/$endpoint $2"
  cd "$tmp/$endpoint $2"
  mkdir -p recipes upstream
  cp -R "$root/recipes/adapters" recipes/
  name=mlx_serve_primitives
  selection="src/mlx, src/kernels"
  section=libs
  overlay=recipes/adapters/mlx-serve-primitives.yaml
  if "$external"; then
    git -C "$checkout" archive --format=tar "$commit" | tar -xf - -C upstream
    echo "$commit" > revision.txt
    if [[ $endpoint = metal && ! -d upstream/src ]]; then
      echo "Metal primitives adapter requires src/" >&2; exit 1
    fi
  else
    mkdir -p upstream/src/mlx upstream/src/kernels upstream/include
    printf 'MIT License\nCopyright (c) 2026 Fixture Authors\nPermission is hereby granted, free of charge, without restriction.\n' > upstream/LICENSE
    echo original > upstream/tune.txt
    echo patched > replacement.txt
    echo 'pub const fixture = true;' > upstream/src/mlx/primitive.zig
    "$qpk" adapt upstream --name "$name" > raw.yaml
    grep -q 'adapter=raw_asset' raw.yaml
    echo '# unrelated developer target' > upstream/Makefile
  fi
  cp -R upstream original
  cat > quickpack.yaml <<YAML
package:
  name: adapter-fixture
  version: 0.1.0
  license: MIT
$section:
  $name:
    source: path
    path: upstream
    files: [$selection]
    endpoints: [$endpoint]
    adapter: $overlay
YAML
  if ! "$external"; then
    cat >> quickpack.yaml <<'YAML'
    patches:
      - replace: tune.txt
        path: replacement.txt
YAML
  fi
  "$qpk" adapt upstream --name "$name" --overlay "$overlay" > preview.yaml
  grep -q 'include=src' preview.yaml
  if grep -Eq 'entrypoints:|build:' preview.yaml; then
    echo "Unexpected plugin or build inferred for $endpoint sources" >&2
    exit 1
  fi
  installed=".quickpack/$section/$name"
  "$qpk" install --endpoint "$endpoint" --no-build
  test ! -e "$installed/Makefile"
  cmp upstream/LICENSE "$installed/LICENSE"
  snapshot first
  "$qpk" install --endpoint "$endpoint" --no-build
  snapshot repeat
  diff -r first repeat
  if "$external"; then exit 0; fi
  echo changed > replacement.txt
  if "$qpk" verify; then echo "Changed patch passed verification" >&2; exit 1; fi
  echo patched > replacement.txt
  "$qpk" verify
)

for endpoint in ${1:-metal}; do
  exercise "$endpoint" one
  exercise "$endpoint" two
  diff -r "$tmp/$endpoint one/first" "$tmp/$endpoint two/first"
done

if ! "$external"; then
  # Exercise the --checkout archive path against a deterministic local Git mirror
  # and validate (or regenerate) docs/evidence/qpk-adapters.json.
  mirror="$tmp/mirror"
  mkdir -p "$mirror/src/mlx" "$mirror/src/kernels/mlp" "$mirror/docs"
  printf 'MIT License\nCopyright (c) 2026 Mirror Fixture Authors\nPermission is hereby granted, free of charge, without restriction.\n' > "$mirror/LICENSE"
  printf 'pub const mirror_primitive = true;\n' > "$mirror/src/mlx/primitive.zig"
  printf '// Deterministic Metal fixture kernel\nkernel void noop() {}\n' > "$mirror/src/kernels/mlp/swiglu.metal"
  printf '# Unselected upstream note\n' > "$mirror/docs/README.md"
  printf '# unrelated developer target\n' > "$mirror/Makefile"
  chmod 0644 "$mirror/LICENSE" "$mirror/Makefile" "$mirror/docs/README.md" "$mirror/src/mlx/primitive.zig" "$mirror/src/kernels/mlp/swiglu.metal"
  (
    export GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null
    export GIT_AUTHOR_NAME="Quickpack Fixture" GIT_AUTHOR_EMAIL="fixture@example.invalid" GIT_AUTHOR_DATE="2026-01-01T00:00:00Z"
    export GIT_COMMITTER_NAME="Quickpack Fixture" GIT_COMMITTER_EMAIL="fixture@example.invalid" GIT_COMMITTER_DATE="2026-01-01T00:00:00Z"
    git -C "$mirror" init -q -b main
    git -C "$mirror" add LICENSE Makefile docs/README.md src/mlx/primitive.zig src/kernels/mlp/swiglu.metal
    git -C "$mirror" -c commit.gpgsign=false -c core.autocrlf=false commit -q -m "fixture: deterministic metal primitives mirror"
  )
  mirror_commit=$(GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null git -C "$mirror" rev-parse HEAD)
  (
    export GIT_NO_LAZY_FETCH=1 GIT_ALLOW_PROTOCOL=
    external=true
    checkout=$mirror
    commit=$mirror_commit
    exercise metal mirror-one
    exercise metal mirror-two
  )
  diff -r "$tmp/metal mirror-one/first" "$tmp/metal mirror-two/first"
  test ! -e "$tmp/metal mirror-one/.quickpack/libs/mlx_serve_primitives/docs"

  python3 - "$tmp/metal one/first" "$tmp/metal mirror-one/first" "$tmp/metal mirror-one/revision.txt" "$mlx_sha" "$evidence_path" "$write_evidence" <<'PYTHON'
import copy, difflib, hashlib, json, sys
from pathlib import Path

syn_dir, mir_dir, rev_path, mlx_sha, evidence_file, write_mode = sys.argv[1:7]

def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def unquote_yaml(raw):
    raw = raw.strip()
    if raw.startswith('"'):
        return json.loads(raw)
    if raw.startswith("'") and raw.endswith("'") and len(raw) >= 2:
        return raw[1:-1].replace("''", "'")
    return raw

def parse_lock_package(lock_text, pkg_name):
    in_packages = False
    in_pkg = False
    in_patches = False
    pkg = {}
    patches = []
    for line in lock_text.splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        if not line.startswith(' '):
            in_packages = line.strip() == 'packages:'
            in_pkg = False
            in_patches = False
            continue
        if not in_packages:
            continue
        if line.startswith('  ') and not line.startswith('    '):
            stripped = line.strip()
            key = unquote_yaml(stripped[:-1] if stripped.endswith(':') else stripped)
            in_pkg = key == pkg_name
            in_patches = False
            continue
        if not in_pkg:
            continue
        if line.startswith('    ') and not line.startswith('      '):
            in_patches = False
            k, _, v = line.strip().partition(':')
            if k == 'patches':
                in_patches = True
            else:
                pkg[k] = unquote_yaml(v)
        elif in_patches and line.startswith('      - '):
            k, _, v = line[8:].partition(':')
            patches.append({k.strip(): unquote_yaml(v)})
        elif in_patches and line.startswith('        '):
            k, _, v = line.strip().partition(':')
            patches[-1][k.strip()] = unquote_yaml(v)
    if not pkg:
        raise SystemExit(f'package {pkg_name!r} not found in quickpack.lock')
    return {
        'adapter': pkg.get('adapter'),
        'install_path': pkg.get('install_path'),
        'license': pkg.get('license'),
        'patches': patches,
        'prepared_sha256': pkg.get('prepared_sha256'),
        'sha256': pkg.get('sha256'),
        'source_sha256': pkg.get('source_sha256'),
    }

def collect_fixture(snap_dir, mirror_commit=None):
    inv_path = snap_dir / 'inventory.txt'
    inv_lines = [l for l in inv_path.read_text(encoding='utf-8').splitlines() if l.strip()]
    entry = {
        'adapter_overlay': 'recipes/adapters/mlx-serve-primitives.yaml',
        'endpoint': 'metal',
        'inventory_entries': len(inv_lines),
        'inventory_sha256': sha256_file(inv_path),
        'lock': parse_lock_package((snap_dir / 'quickpack.lock').read_text(encoding='utf-8'), 'mlx_serve_primitives'),
        'notices_sha256': sha256_file(snap_dir / 'THIRD_PARTY_NOTICES.md'),
        'package': 'mlx_serve_primitives',
        'preview_sha256': sha256_file(snap_dir / 'preview.yaml'),
    }
    if mirror_commit is not None:
        entry['mirror_commit'] = mirror_commit
    return entry

mirror_rev = Path(rev_path).read_text(encoding='utf-8').strip()
actual = {
    'schema_version': 1,
    'regeneration_command': 'bash scripts/test-adapters.sh --write-evidence',
    'manual_gpu_command': 'RUN_METAL_GPU=1 QPK_KEEP_EVIDENCE=1 bash scripts/test-adapters.sh --checkout metal "$MLX_SERVE_DIR"',
    'pinned_upstream': {
        'adapter': 'recipes/adapters/mlx-serve-primitives.yaml',
        'commit': mlx_sha,
        'repository': 'ddalcu/mlx-serve',
        'selection': ['src/mlx', 'src/kernels'],
    },
    'fixtures': {
        'mirrored_checkout_metal': collect_fixture(Path(mir_dir), mirror_commit=mirror_rev),
        'synthetic_metal': collect_fixture(Path(syn_dir)),
    },
}

rendered = json.dumps(actual, indent=2, sort_keys=True) + '\n'
evidence_path = Path(evidence_file)
if write_mode == 'true':
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_text(rendered, encoding='utf-8')
    print(f'Wrote Q4 adapter evidence to {evidence_path}')
    sys.exit(0)

if not evidence_path.is_file():
    raise SystemExit(
        f'Missing Q4 adapter evidence file: {evidence_path}\n'
        'Regenerate with: bash scripts/test-adapters.sh --write-evidence'
    )

def assert_matches(expected_obj, actual_obj, label):
    if expected_obj == actual_obj:
        return
    exp_text = json.dumps(expected_obj, indent=2, sort_keys=True).splitlines(keepends=True)
    act_text = json.dumps(actual_obj, indent=2, sort_keys=True).splitlines(keepends=True)
    diff = ''.join(difflib.unified_diff(exp_text, act_text, fromfile=label, tofile='actual'))
    raise SystemExit(
        f'Q4 adapter evidence drift detected against {label}:\n{diff}\n'
        'If this change is intentional, regenerate with: bash scripts/test-adapters.sh --write-evidence'
    )

expected = json.loads(evidence_path.read_text(encoding='utf-8'))
assert_matches(expected, actual, str(evidence_path))

# Negative self-check: confirm drift in inventory, notices, or lock patches fails validation.
for mut_name, mutator in [
    ('inventory_sha256', lambda d: d['fixtures']['mirrored_checkout_metal'].__setitem__('inventory_sha256', '0' * 64)),
    ('notices_sha256', lambda d: d['fixtures']['synthetic_metal'].__setitem__('notices_sha256', '0' * 64)),
    ('patch_sha256', lambda d: d['fixtures']['synthetic_metal']['lock']['patches'][0].__setitem__('sha256', '0' * 64)),
]:
    drifted = copy.deepcopy(expected)
    mutator(drifted)
    try:
        assert_matches(drifted, actual, f'drifted-{mut_name}')
    except SystemExit:
        pass
    else:
        raise SystemExit(f'Drift check unexpectedly accepted mutated {mut_name}')
PYTHON

  # Adapter CLI checks with the shipped device profiles. A raw_asset adapter
  # resolves no entrypoint or symbol on either profile, and a device recipe
  # placed in an adapter slot is rejected before installation.
  profile_fixture() (
    endpoint=$1
    profile=$2
    dir="$tmp/profile-$endpoint"
    mkdir -p "$dir/upstream/src/mlx" "$dir/recipes"
    cd "$dir"
    cp -R "$root/recipes/adapters" recipes/
    printf 'MIT License\nCopyright (c) 2026 Fixture Authors\nPermission is hereby granted, free of charge, without restriction.\n' > upstream/LICENSE
    echo 'pub const fixture = true;' > upstream/src/mlx/primitive.zig
    echo '# unrelated developer target' > upstream/Makefile
    overlay=recipes/adapters/mlx-serve-primitives.yaml
    cat > quickpack.yaml <<YAML
package:
  name: profile-fixture
  version: 0.1.0
  license: MIT
libs:
  mlx_serve_primitives:
    source: path
    path: upstream
    files: [src/mlx]
    endpoints: [$endpoint]
    adapter: $overlay
YAML
    "$qpk" adapt upstream --name mlx_serve_primitives --overlay "$overlay" > adapter.yaml
    grep -q 'adapter=raw_asset' adapter.yaml
    if grep -Eq '^entrypoints:|^    library:|^    symbol:|^    build:' adapter.yaml; then
      echo "raw_asset adapter emitted an entrypoint, symbol, or build on $endpoint" >&2
      exit 1
    fi
    "$qpk" install --endpoint "$endpoint" --device "$profile" --no-build
    grep -q 'adapter: raw_asset' quickpack.lock
    adapted=.quickpack/libs/mlx_serve_primitives/.quickpack-adapted.yaml
    grep -q 'adapter=raw_asset' "$adapted"
    if grep -Eq 'entrypoints:|library:|symbol:|build:' "$adapted"; then
      echo "raw_asset installed manifest emitted an entrypoint or build on $endpoint" >&2
      exit 1
    fi
    if "$qpk" resolve mlx_serve_primitives --endpoint "$endpoint" --device "$profile" >resolve.log 2>&1; then
      echo "raw_asset resolved an entrypoint on $endpoint" >&2
      exit 1
    fi
    grep -Fq "no matching entrypoint for dependency 'mlx_serve_primitives' on endpoint '$endpoint'" resolve.log
    "$qpk" verify
  )
  profile_fixture metal "$root/packages/quickdevice/src/fixtures/apple10.yaml"
  profile_fixture rdna4 "$root/packages/quickdevice/src/fixtures/gfx1201.yaml"

  # Device recipes cannot be used as adapter overlays or adapter files.
  reject_device_recipe() (
    label=$1
    recipe_file=$2
    dir="$tmp/reject-$label"
    mkdir -p "$dir/upstream/src" "$dir/recipes"
    cd "$dir"
    printf 'MIT License\nCopyright (c) 2026 Fixture Authors\nPermission is hereby granted, free of charge, without restriction.\n' > upstream/LICENSE
    echo 'int fixture(void) { return 0; }' > upstream/src/primitive.c
    cp "$recipe_file" recipes/device.yaml
    if "$qpk" adapt upstream --name fixture --overlay recipes/device.yaml > adapt.log 2>&1; then
      echo "qpk adapt accepted device recipe $label in adapter slot" >&2
      exit 1
    fi
    grep -Fq InvalidAdapter adapt.log
    cat > quickpack.yaml <<YAML
package:
  name: reject-fixture
  version: 0.1.0
  license: MIT
libs:
  fixture:
    source: path
    path: upstream
    adapter: recipes/device.yaml
YAML
    if "$qpk" install --endpoint metal --device "$root/packages/quickdevice/src/fixtures/apple10.yaml" --no-build > install.log 2>&1; then
      echo "qpk install accepted device recipe $label in adapter slot" >&2
      exit 1
    fi
    grep -Fq InvalidAdapter install.log
    test ! -e quickpack.lock
    test ! -e .quickpack/libs/fixture
  )
  reject_device_recipe apple-nax "$root/packages/quickdevice/recipes/apple-nax.yaml"
  reject_device_recipe rdna4-gfx1201 "$root/recipes/rdna4-gfx1201.yaml"
fi

# Endpoint-filtered dependencies: one manifest serves several endpoints.
mkdir "$tmp/endpoint-mismatch"
cd "$tmp/endpoint-mismatch"
mkdir -p upstream metal_only
for dir in upstream metal_only; do
  printf 'MIT License\nCopyright (c) 2026 Fixture Authors\nPermission is hereby granted, free of charge, without restriction.\n' > "$dir/LICENSE"
  echo fixture > "$dir/data"
done
cat > quickpack.yaml <<'YAML'
package:
  name: endpoint-fixture
  version: 0.1.0
  license: MIT
libs:
  rdna_only:
    source: path
    path: upstream
    endpoints: [rdna4, hip]
  metal_only:
    source: path
    path: metal_only
    endpoints: [metal]
YAML
# 1. Plain install skips a dependency whose endpoints exclude the active
# endpoint with an actionable message and still exits 0.
"$qpk" install --endpoint metal >plain.log 2>&1
grep -Fq 'rdna_only' plain.log
grep -Fq 'allowed endpoints: rdna4, hip' plain.log
grep -Fq "active endpoint 'metal'" plain.log
test ! -e .quickpack/libs/rdna_only
test -f .quickpack/libs/metal_only/data
# 2. An explicit request for that dependency fails with the hint.
if "$qpk" install --endpoint metal rdna_only >explicit.log 2>&1; then
  echo "Explicit unsupported endpoint install succeeded" >&2
  exit 1
fi
grep -Fq 'rdna_only' explicit.log
grep -Fq 'allowed endpoints: rdna4, hip' explicit.log
grep -Fq "active endpoint 'metal'" explicit.log
grep -Fq -- '--endpoint' explicit.log
# 3. When every dependency excludes the active endpoint, the install fails.
mkdir "$tmp/endpoint-none"
cd "$tmp/endpoint-none"
mkdir upstream
cp "../endpoint-mismatch/upstream/LICENSE" "../endpoint-mismatch/upstream/data" upstream/
cat > quickpack.yaml <<'YAML'
package:
  name: all-rdna
  version: 0.1.0
  license: MIT
libs:
  rdna_only:
    source: path
    path: upstream
    endpoints: [rdna4, hip]
YAML
if "$qpk" install --endpoint metal >none.log 2>&1; then
  echo "Install with no supported dependency succeeded" >&2
  exit 1
fi
grep -Fq 'no dependency in this project supports active endpoint' none.log
grep -Fq 'rdna_only' none.log
grep -Fq 'allowed endpoints: rdna4, hip' none.log
grep -Fq -- '--endpoint' none.log
test ! -e .quickpack/libs/rdna_only
"$qpk" install --endpoint rdna4 --no-build
test -f .quickpack/libs/rdna_only/data


# Only execute the reviewed, installed primitive when explicitly requested.
if [[ ${RUN_METAL_GPU:-0} == 1 ]]; then
  if ! "$external" || [[ $1 != metal || $commit != "$mlx_sha" ]]; then
    echo "Metal execution requires --checkout metal at the reviewed pin" >&2
    exit 2
  fi
  cd "$tmp/metal two"
  "$qpk" verify
  body=.quickpack/libs/mlx_serve_primitives/src/kernels/mlp/swiglu.metal
  echo "f8e34292bc187540af7d2262d981e581de1bfea52bddfcb4323115c3eec20d72  $body" | shasum -a 256 -c -
  xcrun clang -fobjc-arc -Wall -Werror -framework Foundation -framework Metal \
    "$root/scripts/qpk-metal-probe.m" -o "$tmp/probe"
  "$tmp/probe" "$body" >metal-result.txt
  cat metal-result.txt
  "$qpk" verify
fi
