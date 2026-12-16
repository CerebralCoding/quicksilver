#!/usr/bin/env bash
# Q4. Default mode uses only synthetic local sources. Never executes package builds.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
export LC_ALL=C
external=false
plasm_sha=0a5e0404a11459947e997007fc6a9b57749ad80d
mlx_sha=f988e354617dee7682d27f78a4eb4d4155428f89
case ${1:-} in
  --checkout)
    if [[ $# == 3 ]]; then
      case $2 in
        metal) set -- "$@" "$mlx_sha" ;;
        rdna4) set -- "$@" "$plasm_sha" ;;
      esac
    fi
    if [[ $# != 4 || ! $2 =~ ^(metal|rdna4)$ || ! $4 =~ ^[0-9a-f]{40}$ ]]; then
      echo "usage: $0 --checkout metal|rdna4 LOCAL_REPO [FULL_COMMIT]" >&2
      exit 2
    fi
    external=true
    checkout=$(cd "$3" && pwd)
    commit=$4
    export GIT_NO_LAZY_FETCH=1 GIT_ALLOW_PROTOCOL=
    [[ $(git -C "$checkout" rev-parse --verify "$commit^{commit}") = "$commit" ]]
    set -- "$2" ;;
  --pin)
    if [[ $# == 1 ]]; then set -- --pin "$plasm_sha" "$mlx_sha"; fi
    if [[ $# != 3 || ! $2 =~ ^[0-9a-f]{40}$ || ! $3 =~ ^[0-9a-f]{40}$ ]]; then
      echo "usage: $0 --pin [PLASM_COMMIT MLX_SERVE_COMMIT] (40 lowercase hex each)" >&2
      exit 2
    fi
    cat <<YAML
package:
  name: external-adapters
  version: 0.1.0
  license: MIT
kernels:
  plasm:
    source: github
    repo: ROCm/plasm
    files: [arch/gfx1201]
    rev: "$2"
    endpoints: [rdna4]
    adapter: recipes/adapters/plasm-rdna4.yaml
libs:
  mlx_serve_primitives:
    source: github
    repo: ddalcu/mlx-serve
    files: [src/mlx, src/kernels]
    rev: "$3"
    endpoints: [metal]
    adapter: recipes/adapters/mlx-serve-primitives.yaml
YAML
    exit 0 ;;
  ''|metal|rdna4) ;;
  *) echo "Unsupported adapter endpoint '$1'. Choose metal or rdna4." >&2; exit 2 ;;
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
  if [[ $endpoint = rdna4 ]]; then
    name=plasm
    selection=arch/gfx1201
    section=kernels
    overlay=recipes/adapters/plasm-rdna4.yaml
  else
    name=mlx_serve_primitives
    selection="src/mlx, src/kernels"
    section=libs
    overlay=recipes/adapters/mlx-serve-primitives.yaml
  fi
  if "$external"; then
    git -C "$checkout" archive --format=tar "$commit" | tar -xf - -C upstream
    echo "$commit" > revision.txt
    if [[ $endpoint = rdna4 && ! -d upstream/arch/gfx1201 ]]; then
      echo "RDNA4 adapter requires arch/gfx1201/" >&2; exit 1
    elif [[ $endpoint = metal && ! -d upstream/src ]]; then
      echo "Metal primitives adapter requires src/" >&2; exit 1
    fi
  else
    mkdir -p upstream/src/mlx upstream/src/kernels upstream/include
    printf 'MIT License\nCopyright (c) 2026 Fixture Authors\nPermission is hereby granted, free of charge, without restriction.\n' > upstream/LICENSE
    echo original > upstream/tune.txt
    echo patched > replacement.txt
    if [[ $endpoint = rdna4 ]]; then
      mkdir -p upstream/arch/gfx1201
      echo '# synthetic kernel' > upstream/arch/gfx1201/fixture.s
      echo '# unrelated developer target' > upstream/Makefile
    else
      echo 'pub const fixture = true;' > upstream/src/mlx/primitive.zig
      "$qpk" adapt upstream --name "$name" > raw.yaml
      grep -q 'adapter=raw_asset' raw.yaml
      echo '# unrelated developer target' > upstream/Makefile
    fi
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
  if [[ $endpoint = metal ]]; then
    grep -q 'include=src' preview.yaml
  else
    grep -q 'include=arch/gfx1201' preview.yaml
  fi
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

for endpoint in ${1:-metal rdna4}; do
  exercise "$endpoint" one
  exercise "$endpoint" two
  diff -r "$tmp/$endpoint one/first" "$tmp/$endpoint two/first"
done

# Exercise the shipped device override against the pinned local Git object store.
if "$external" && [[ $1 == rdna4 && $commit == "$plasm_sha" ]]; then
  mkdir "$tmp/override"
  cd "$tmp/override"
  "$qpk" init consumer
  cp quickpack.yaml original
  cp "$root/recipes/rdna4-gfx1201.yaml" profile.yaml
  device="$root/packages/quickdevice/src/fixtures/gfx1201.yaml"
  export GIT_CONFIG_COUNT=1 GIT_ALLOW_PROTOCOL=file
  export GIT_CONFIG_KEY_0="url.file://$checkout.insteadOf"
  export GIT_CONFIG_VALUE_0=https://github.com/ROCm/plasm.git
  "$qpk" recipe apply profile.yaml --device "$device" --endpoint rdna4
  cmp quickpack.yaml original
  grep -Fq "$plasm_sha" quickpack.lock
  test -d .quickpack/kernels/plasm/arch/gfx1201
  test ! -e .quickpack/kernels/plasm/Makefile
  test ! -e .quickpack/kernels/plasm/arch/gfx950
  "$qpk" verify
  GIT_ALLOW_PROTOCOL= "$qpk" install --offline --recipe profile.yaml --device "$device" --endpoint rdna4
fi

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
