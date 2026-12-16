#!/bin/sh
# Pass the absolute path to qpk. All fixtures are local.
set -eu
qpk=${1:?absolute qpk executable}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
unset QPK_RECIPES
reject() {
    if "$@" >log 2>&1; then
        echo "unexpected success $*" >&2
        exit 1
    fi
}
for dir in a b; do
    mkdir "$work/$dir"
    cd "$work/$dir"
    mkdir upstream
    printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > upstream/LICENSE
    echo fixture > upstream/data
    cat > quickpack.yaml <<'YAML'
package:
  name: demo
libs:
  fixture:
    source: path
    path: upstream
YAML
    reject "$qpk" install --offline
    test ! -e quickpack.lock
    printf 'version: 1\npackages: {}\n' > quickpack.lock
    reject "$qpk" install --frozen
    "$qpk" install
    cp quickpack.lock original
    "$qpk" tree > tree
    grep -Fq '[local snapshot]' tree
    if [ "$(id -u)" != 0 ]; then
        chmod 000 quickpack.lock
        for mode in install update; do
            reject "$qpk" "$mode"
            grep -q 'cannot read quickpack.lock' log
        done
        reject "$qpk" install --frozen
        grep -q 'cannot read quickpack.lock' log
        chmod 600 quickpack.lock
        cmp original quickpack.lock
    fi
    mv quickpack.lock saved
    mkdir quickpack.lock
    reject "$qpk" install
    test -d quickpack.lock
    rmdir quickpack.lock
    mv saved quickpack.lock
    cmp original quickpack.lock
    "$qpk" install --offline --frozen
    reject "$qpk" install --frozen --allow-builds
    reject "$qpk" update --offline
    reject "$qpk" update --frozen
    reject "$qpk" install --frozen fixture
    reject "$qpk" install --offline path:upstream
    reject "$qpk" install --frozen --no-build --allow-builds
    cp quickpack.yaml project
    sed 's/name: demo/name: changed/' project > quickpack.yaml
    reject "$qpk" install --frozen
    mv project quickpack.yaml
    cmp original quickpack.lock
    mv .quickpack/libs/fixture missing
    reject "$qpk" install --offline --frozen
    test ! -e .quickpack/libs/fixture
    reject "$qpk" install --offline
    grep 'sha256=.*demo -> fixture' log
    cmp original quickpack.lock
    # A different staged tree must never replace the live generation.
    echo live > .quickpack/sentinel
    echo drift > upstream/data
    reject "$qpk" install --frozen
    test ! -e .quickpack/libs/fixture
    test "$(cat .quickpack/sentinel)" = live
    cmp original quickpack.lock
    echo fixture > upstream/data
    mv .quickpack old-store
    mv .qpk-history old-history
    # Fresh CI workspace with only the project, sources and portable lock.
    ln quickpack.lock lock-inode
    "$qpk" install --frozen
    test quickpack.lock -ef lock-inode
    cmp upstream/data .quickpack/libs/fixture/data
    cmp original quickpack.lock
    "$qpk" install --offline
    echo tampered > .quickpack/libs/fixture/data
    reject "$qpk" install --frozen
    test "$(cat .quickpack/libs/fixture/data)" = tampered
    cmp original quickpack.lock
    echo 'version: 99' > quickpack.lock
    reject "$qpk" install
    grep '^version: 99$' quickpack.lock
done
cmp "$work/a/original" "$work/b/original"

# Reordering deps, scripts, entrypoints, endpoints: and files: must produce
# byte-identical locks, including the resolution fingerprint.
mkdir "$work/order"
for variant in first second; do
    dir=$work/order/$variant
    mkdir -p "$dir/upstream/files"
    printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$dir/upstream/LICENSE"
    echo demo > "$dir/upstream/data"
    echo beta > "$dir/upstream/files/beta.txt"
    echo alpha > "$dir/upstream/files/alpha.txt"
    cd "$dir"
    if [ "$variant" = first ]; then
        cat > quickpack.yaml <<'YAML'
package:
  name: canonical
  version: 0.1.0
scripts:
  zeta: "echo z"
  alpha: "echo a"
entrypoints:
  zeta:
    library: libdemo.dylib
    symbol: init_zeta
  alpha:
    library: libdemo.dylib
    symbol: init_alpha
libs:
  zeta:
    source: path
    path: upstream
    endpoints:
      - metal
      - cpu
  alpha:
    source: path
    path: upstream
    files:
      - files/beta.txt
      - files/alpha.txt
kernels:
  selected:
    source: path
    path: upstream
    endpoints: [metal, cpu]
    entrypoints:
      metal:
        library: libsel.dylib
        symbol: init_metal
      default:
        library: libsel.dylib
        symbol: init_default
YAML
    else
        cat > quickpack.yaml <<'YAML'
package:
  name: canonical
  version: 0.1.0
kernels:
  selected:
    source: path
    path: upstream
    endpoints: [cpu, metal]
    entrypoints:
      default:
        library: libsel.dylib
        symbol: init_default
      metal:
        library: libsel.dylib
        symbol: init_metal
libs:
  alpha:
    source: path
    path: upstream
    files: [files/alpha.txt, files/beta.txt]
  zeta:
    source: path
    path: upstream
    endpoints: [cpu, metal]
scripts:
  alpha: "echo a"
  zeta: "echo z"
entrypoints:
  alpha:
    library: libdemo.dylib
    symbol: init_alpha
  zeta:
    library: libdemo.dylib
    symbol: init_zeta
YAML
    fi
    "$qpk" install
done
cmp "$work/order/first/quickpack.lock" "$work/order/second/quickpack.lock"

# Relocating a relative-path workspace preserves lock bytes and inode under
# frozen offline replay from the copied store.
mkdir -p "$work/relocated/nested"
cp -R "$work/order/first" "$work/relocated/nested/project"
cd "$work/relocated/nested/project"
ln quickpack.lock lock-inode
"$qpk" install --frozen --offline
test quickpack.lock -ef lock-inode
cmp "$work/order/first/quickpack.lock" quickpack.lock
"$qpk" verify

# Removing a locked patch file reports its digest and chain instead of IoFailed.
mkdir "$work/patched"
cd "$work/patched"
mkdir upstream
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > upstream/LICENSE
echo original > upstream/data
echo replacement > replacement
cat > quickpack.yaml <<'YAML'
package:
  name: patchapp
libs:
  patched:
    source: path
    path: upstream
    patches:
      - replace: data
        path: replacement
YAML
"$qpk" install
cp quickpack.lock original
patch_sha=$(grep -A1 '^      - path: replacement$' original | sed -n 's/^        sha256: //p' | tr -d '"')
test -n "$patch_sha"
rm replacement
reject "$qpk" install --offline --frozen
grep -Eq "sha256=$patch_sha for patchapp -> patched$" log
if grep -q IoFailed log; then
    echo "missing patch reported generic IoFailed" >&2
    exit 1
fi
cmp original quickpack.lock
test "$(cat .quickpack/libs/patched/data)" = replacement
