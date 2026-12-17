#!/usr/bin/env bash
# Use real Git, a disposable home and a fixture compiler. No network or external builds.
set -euo pipefail
qpk=$1
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
export QUICKPACK_HOME="$PWD/runtime home"
mkdir tools
cat > tools/zig <<'SH'
#!/bin/sh
set -eu
mkdir -p zig-out/bin zig-out/lib
cp generation zig-out/bin/qpk
cp generation zig-out/lib/libquicksilver.fixture
SH
chmod +x tools/zig
export PATH="$PWD/tools:$PATH"
git init -q upstream
commit() {
  echo "$1" > upstream/generation
  git -C upstream add generation
  git -C upstream -c user.name=test -c user.email=test@example.invalid commit -qm "$1"
}
commit prior
url=https://github.com/fixture/quicksilver.git
export GIT_CONFIG_COUNT=1 GIT_ALLOW_PROTOCOL=file
export GIT_CONFIG_KEY_0="url.file://$PWD/upstream.insteadOf" GIT_CONFIG_VALUE_0="$url"
update=(runtime update latest --repo "$url" --allow-builds)
installed=$QUICKPACK_HOME/toolchains/quicksilver/latest
check() {
  for base in "$installed" "$QUICKPACK_HOME/current" .quickpack/runtime; do
    test "$(cat "$base/bin/qpk")" = "$1"
    test "$(cat "$base/lib/libquicksilver.fixture")" = "$1"
  done
}
fault() {
  point=$1
  shift
  rc=0
  QPK_TEST_FAILPOINT="$point" "$qpk" "$@" >log 2>&1 || rc=$?
  case "$point" in
    crash:*) test "$rc" = 86 || { cat log; exit 1; } ;;
    enospc:*) test "$rc" != 0 && grep -q NoSpaceLeft log || { cat log; exit 1; } ;;
  esac
  echo "PASS $point"
}
"$qpk" init consumer
if "$qpk" runtime install latest --repo "$url" >log 2>&1; then exit 1; fi
test ! -e "$installed"
"$qpk" "${update[@]}"
check prior
commit replacement
for point in crash:runtime-locked crash:runtime-fetched crash:runtime-built enospc:runtime-marker crash:runtime-prepared; do
  fault "$point" "${update[@]}"
  check prior
done
fault crash:runtime-activated "${update[@]}"
check replacement
export GIT_ALLOW_PROTOCOL=
mv upstream unavailable
fault crash:runtime-rollback-ready runtime rollback latest
check replacement
fault crash:runtime-rolled-back runtime rollback latest
check prior
"$qpk" runtime use latest
check prior
if "$qpk" runtime rollback latest >log 2>&1; then exit 1; fi
check prior

# Keep a reader open across two writers and verify each archived generation.
mv unavailable upstream
export GIT_ALLOW_PROTOCOL=file
exec 7< "$installed/bin/qpk"
"$qpk" "${update[@]}" >writer1.log 2>&1 &
one=$!
"$qpk" "${update[@]}" >writer2.log 2>&1 &
two=$!
a=0 b=0
wait "$one" || a=$?
wait "$two" || b=$?
if (( a && b )); then cat writer1.log writer2.log; exit 1; fi
# A concurrent writer gets InstallBusy. Retry once after the winner exits.
if (( a || b )); then
  if (( a )); then grep -q InstallBusy writer1.log; else grep -q InstallBusy writer2.log; fi
  "$qpk" "${update[@]}"
fi
read -r held <&7
exec 7<&-
test "$held" = prior
check replacement
export GIT_ALLOW_PROTOCOL=
"$qpk" runtime rollback latest
check replacement
"$qpk" runtime rollback latest
check prior
echo 'PASS runtime writers and held reader'

# Verify journaled runtime exchange recovery: corrupt swap-back and healthy commit.
export GIT_ALLOW_PROTOCOL=file
rt_hist=$QUICKPACK_HOME/toolchains/quicksilver/.history/latest
fault crash:runtime-exchanged "${update[@]}"
test -f "$rt_hist/pending" && test -f "$rt_hist/journal"
echo corrupted > "$installed/bin/qpk"
fault crash:runtime-locked "${update[@]}"
check prior
test ! -e "$rt_hist/pending" && test ! -e "$rt_hist/journal"
echo 'PASS runtime corrupt exchanged restore'

fault crash:runtime-exchanged "${update[@]}"
test -f "$rt_hist/pending" && test -f "$rt_hist/journal"
fault crash:runtime-locked "${update[@]}"
check replacement
test ! -e "$rt_hist/pending" && test ! -e "$rt_hist/journal"
test -f "$rt_hist/epoch"
echo 'PASS runtime healthy exchanged recovery'
