#!/usr/bin/env bash
set -euo pipefail
qpk=$PWD/zig-out/bin/qpk
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
cd "$root"
mkdir -p upstream/src
printf 'original\n' > upstream/src/value.txt
cat > upstream/quickpack.yaml <<'YAML'
package:
  name: demo
  version: 1.0.0
  kind: lib
  license: MIT
YAML
cat > quickpack.yaml <<'YAML'
package:
  name: consumer
  version: 0.1.0
libs:
  demo:
    source: path
    path: upstream
YAML
reject() {
  if "$@" >unexpected.log 2>&1; then echo "Unexpected success: $*" >&2; exit 1; fi
}
file=.quickpack/libs/demo/src/value.txt
overlay=patches/demo/src/value.txt
"$qpk" install demo
reject "$qpk" patch edit demo ../quickpack.yaml
reject "$qpk" patch edit demo .git/config
ln -s upstream patches
reject "$qpk" patch edit demo src/value.txt
unlink patches
"$qpk" patch edit demo src/value.txt
cmp "$overlay" upstream/src/value.txt
echo changed > "$overlay"
"$qpk" patch edit demo src/value.txt
"$qpk" patch list demo 2>&1 | grep -F "$overlay"
"$qpk" install demo
grep -qx changed "$file"
"$qpk" verify
echo refreshed > "$overlay"
reject "$qpk" verify
"$qpk" install demo
grep -qx refreshed "$file"
"$qpk" patch remove demo "$overlay"
test -f "$overlay"
"$qpk" install demo
cmp upstream/src/value.txt "$file"
cat > fix.patch <<'PATCH'
--- a/src/value.txt
+++ b/src/value.txt
@@ -1,1 +1,1 @@
-original
+patched
PATCH
"$qpk" patch add demo fix.patch
"$qpk" install demo
grep -qx patched "$file"
"$qpk" verify
grep -qx original upstream/src/value.txt
echo drift > upstream/src/value.txt
reject "$qpk" install demo
echo "Dependency patch checks passed"
