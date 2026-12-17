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

# A lock written before unordered manifest lists were canonicalized must
# replay unchanged: same declaration order in the manifest, legacy resolution
# and derived digests in the lock, frozen install keeps bytes and inode.
mkdir -p "$work/legacy/upstream/files"
cd "$work/legacy"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > upstream/LICENSE
echo beta > upstream/files/beta.txt
echo alpha > upstream/files/alpha.txt
cat > quickpack.yaml <<'YAML'
package:
  name: legacyorder
  version: 0.1.0
libs:
  fixture:
    source: path
    path: upstream
    endpoints:
      - metal
      - cpu
    files:
      - files/beta.txt
      - files/alpha.txt
YAML
"$qpk" install --endpoint cpu --device legacybox
cp quickpack.lock canonical.lock
python3 - <<'PY'
import hashlib, pathlib, re, struct

lock_path = pathlib.Path("quickpack.lock")
text = lock_path.read_bytes().decode("ascii")
endpoints = ["metal", "cpu"]
files = ["files/beta.txt", "files/alpha.txt"]

def manifest_bytes(name, version, sort_lists):
    eps = sorted(endpoints) if sort_lists else endpoints
    fls = sorted(files) if sort_lists else files
    out = "schema: 1\npackage:\n  name: %s\n  version: %s\n" % (name, version)
    out += "\nlibs:\n"
    out += "  fixture:\n    source: path\n    path: upstream\n"
    out += "    endpoints:\n"
    for ep in eps:
        out += "      - %s\n" % ep
    out += "    files:\n"
    for f in fls:
        out += "      - %s\n" % f
    return out.encode()

def identity_bytes(sort_lists):
    fls = sorted(files) if sort_lists else files
    out = "schema: 1\npackage:\n  name: fixture\n  version: fixture\n"
    out += "\nlibs:\n"
    out += "  fixture:\n    source: path\n    path: upstream\n"
    out += "    files:\n"
    for f in fls:
        out += "      - %s\n" % f
    return out.encode()

def fingerprint(project, packages):
    h = hashlib.sha256()
    recipes = hashlib.sha256(b"").digest()
    for field in (b"qpk-resolution-v2", project, b"cpu", b"legacybox", b"no-build", recipes, packages):
        h.update(struct.pack("<Q", len(field)))
        h.update(field)
    return h.hexdigest()

def lock_graph(lock_text):
    replaced, n = re.subn(r'^version: 2\nresolution: "[0-9a-f]{64}"\n', "version: 1\n", lock_text, count=1, flags=re.M)
    assert n == 1
    return replaced.encode()

def line_digest(key):
    vals = re.findall(r"^    %s: ([0-9a-f]{64})$" % key, text, re.M)
    assert len(vals) == 1, (key, vals)
    return vals[0]

resolutions = re.findall(r'^resolution: "([0-9a-f]{64})"$', text, re.M)
assert len(resolutions) == 1
canonical_res = resolutions[0]
canonical_identity = line_digest("identity_sha256")
canonical_request = line_digest("request_sha256")

empty_graph = b"# Auto-generated by quickpack (qpk). Do not edit manually.\nversion: 1\npackages: {}\n"
assert fingerprint(manifest_bytes("legacyorder", "0.1.0", True), lock_graph(text)) == canonical_res
assert hashlib.sha256(identity_bytes(True)).hexdigest() == canonical_identity
assert fingerprint(manifest_bytes("fixture", "fixture", True), empty_graph) == canonical_request

legacy_identity = hashlib.sha256(identity_bytes(False)).hexdigest()
legacy_request = fingerprint(manifest_bytes("fixture", "fixture", False), empty_graph)
assert legacy_identity != canonical_identity
assert legacy_request != canonical_request

def replace_digest(lock_text, key, old, new):
    pattern = re.compile(r"^(    %s: )%s$" % (key, old), re.M)
    replaced, n = pattern.subn(lambda m: m.group(1) + new, lock_text, count=1)
    assert n == 1, key
    return replaced

body = replace_digest(text, "identity_sha256", canonical_identity, legacy_identity)
body = replace_digest(body, "request_sha256", canonical_request, legacy_request)
legacy_res = fingerprint(manifest_bytes("legacyorder", "0.1.0", False), lock_graph(body))
assert legacy_res != canonical_res
legacy_lock, n = re.subn(r'^resolution: "[0-9a-f]{64}"$', lambda m: 'resolution: "%s"' % legacy_res, body, count=1, flags=re.M)
assert n == 1
lock_path.write_bytes(legacy_lock.encode("ascii"))
PY
if cmp -s canonical.lock quickpack.lock; then
    echo "legacy fixture did not change the lock" >&2
    exit 1
fi
cp quickpack.lock legacy.lock
ln quickpack.lock lock-inode
"$qpk" install --frozen --endpoint cpu --device legacybox
test quickpack.lock -ef lock-inode
cmp legacy.lock quickpack.lock
"$qpk" install --frozen --offline --endpoint cpu --device legacybox
test quickpack.lock -ef lock-inode
cmp legacy.lock quickpack.lock
# Cold frozen replay from sources rebuilds the same legacy lock bytes.
mv .quickpack old-store
mv .qpk-history old-history
"$qpk" install --frozen --endpoint cpu --device legacybox
test quickpack.lock -ef lock-inode
cmp legacy.lock quickpack.lock
"$qpk" verify
