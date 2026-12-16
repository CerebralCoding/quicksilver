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
