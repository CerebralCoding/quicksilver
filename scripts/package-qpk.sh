#!/usr/bin/env bash
# Build one staged archive. Cross builds still need target-host smoke checks.
set -euo pipefail
cd "$(dirname "$0")/.."
zig=${ZIG:-zig}
target=${1:?expected darwin-arm64, linux-arm64 or linux-x86_64}
case "$target" in
  darwin-arm64) [[ "$(uname -s)-$(uname -m)" == Darwin-arm64 ]] || exit 2
    triple=native ;;
  linux-arm64) triple=aarch64-linux-gnu ;;
  linux-x86_64) triple=x86_64-linux-gnu ;;
  *) echo "Unsupported target $target" >&2; exit 2 ;;
esac
version=$(awk '/^  version: / {print $2; exit}' packages/quickpack/quickpack.yaml)
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]
grep -Fqx "const VERSION = \"$version\";" packages/quickpack/src/main.zig
out="$PWD/zig-out/packages"
mkdir -p "$out"
stage=$(mktemp -d "$out/build.XXXXXX")
trap 'rm -rf "$stage"' EXIT
args=(qpk quickdevice -Doptimize=ReleaseFast --prefix "$stage")
if [[ "$triple" != native ]]; then args+=("-Dtarget=$triple"); fi
"$zig" build "${args[@]}"
archive="qpk-$version-$target.tar.gz"
COPYFILE_DISABLE=1 tar -czf "$stage/$archive" -C "$stage/bin" qpk quickdevice
mkdir "$stage/extracted"
tar -xzf "$stage/$archive" -C "$stage/extracted"
for cli in qpk quickdevice; do
  cmp "$stage/bin/$cli" "$stage/extracted/$cli"
  file "$stage/extracted/$cli"
done
if [[ "$(uname -s)-$(uname -m)" == Darwin-arm64 && "$target" == darwin-arm64 ]] ||
   [[ "$(uname -s)-$(uname -m)" == Linux-x86_64 && "$target" == linux-x86_64 ]] ||
   [[ "$(uname -s)-$(uname -m)" == Linux-aarch64 && "$target" == linux-arm64 ]]; then
  "$stage/extracted/qpk" --version
  "$stage/extracted/quickdevice" --version
  "$stage/extracted/quickdevice" probe --no-overlay --no-metal --json | python3 -m json.tool >/dev/null
fi
mv "$stage/$archive" "$out/$archive"
(cd "$out" && shasum -a 256 "$archive" > "$archive.sha256")
