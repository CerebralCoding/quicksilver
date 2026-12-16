#!/usr/bin/env bash
# Exercise the GitHub fetch path without outbound traffic.
set -euo pipefail
qpk=$PWD/zig-out/bin/qpk
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
mkdir -p upstream/src/core upstream/tests
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > upstream/LICENSE
echo Attribution > upstream/NOTICE
echo 'pub const ok = true;' > upstream/src/core/file.zig
echo unrelated > upstream/tests/fixture
ln -s tests upstream/link
git init -q upstream
git -C upstream add .
git -C upstream -c user.email=test@example.invalid -c user.name=fixture commit -qm fixture
export GIT_CONFIG_COUNT=1 GIT_ALLOW_PROTOCOL=file
export GIT_CONFIG_KEY_0="url.file://$tmp/upstream.insteadOf"
export GIT_CONFIG_VALUE_0=https://github.com/fixture/selected.git
cat > manifest <<YAML
package:
  name: consumer
libs:
  selected:
    source: github
    repo: fixture/selected
    rev: "$(git -C upstream rev-parse HEAD)"
YAML
install_paths() {
  cp manifest quickpack.yaml
  echo "    files: [$1]" >> quickpack.yaml
  "$qpk" install
}
install_paths src/core
pkg=.quickpack/libs/selected
cmp upstream/src/core/file.zig "$pkg/src/core/file.zig"
cmp upstream/LICENSE "$pkg/LICENSE"
cmp upstream/NOTICE "$pkg/NOTICE"
test ! -e "$pkg/tests"
test ! -e "$pkg/.git"
cp quickpack.lock original
for bad in ../src src/missing link 'src, src/core'; do
  if install_paths "$bad" >failure 2>&1; then echo "accepted $bad" >&2; exit 1; fi
  cmp quickpack.lock original
  cmp upstream/src/core/file.zig "$pkg/src/core/file.zig"
done
install_paths src/core
cmp quickpack.lock original
"$qpk" verify

# A moved tag must only advance on update or an explicit selector change.
git -C upstream tag release
sed 's/rev:.*/rev: release/' manifest > tagged
mv tagged manifest
install_paths src/core
cp quickpack.lock tagged.lock
echo changed >> upstream/src/core/file.zig
git -C upstream -c user.email=test@example.invalid -c user.name=fixture commit -qam changed
git -C upstream tag -f release
install_paths src/core
cmp tagged.lock quickpack.lock
"$qpk" update selected
cmp upstream/src/core/file.zig "$pkg/src/core/file.zig"
git -C upstream tag older HEAD^
sed 's/rev: release/rev: older/' manifest > quickpack.yaml
echo '    files: [src/core]' >> quickpack.yaml
"$qpk" install
git -C upstream show HEAD^:src/core/file.zig | cmp - "$pkg/src/core/file.zig"
