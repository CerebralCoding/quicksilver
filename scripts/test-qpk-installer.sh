#!/usr/bin/env bash
# Native staging rehearsal. Run after package-qpk.sh in a clean checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
version=${1:?version}
target=${2:?target}
case "$(uname -s)-$(uname -m)/$target" in
  Darwin-arm64/darwin-arm64|Linux-aarch64/linux-arm64|Linux-x86_64/linux-x86_64) ;;
  *) echo "Native host required for $target" >&2; exit 1 ;;
esac
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export QPK_INSTALL_DIR="$work/bin with spaces" QPK_RELEASE_KEY="$work/public.pem"
release="$work/staged release"
mkdir -p "$release" "$QPK_INSTALL_DIR"
name="qpk-$version-$target.tar.gz"
cp "zig-out/packages/$name" "$release/"
git archive --format=tar.gz HEAD build.zig build.zig.zon packages/quickpack packages/quickdevice scripts/install-qpk.sh > "$release/qpk-$version-source.tar.gz"
device=$(awk '/^  version: / {print $2; exit}' packages/quickdevice/quickpack.yaml)
printf '{"repository":"quicksilver-ai/quicksilver","tag":"qpk-v%s","zig":"0.17.1","quickdevice":"%s"}\n' "$version" "$device" > "$release/provenance.json"
openssl genrsa -out "$work/private.pem" 2048
openssl rsa -in "$work/private.pem" -pubout -out "$work/raw-public.pem"
openssl pkey -pubin -in "$work/raw-public.pem" -outform PEM -out "$QPK_RELEASE_KEY"
cp scripts/install-qpk.sh "$release/install-qpk.sh"
cp "$QPK_RELEASE_KEY" "$release/release.pem"
export QPK_RELEASE_KEY_SHA256
QPK_RELEASE_KEY_SHA256=$(openssl pkey -pubin -in "$QPK_RELEASE_KEY" -outform DER | shasum -a 256 | awk '{print $1}')
sign_release() (
  cd "$release"
  shasum -a 256 *.tar.gz provenance.json install-qpk.sh release.pem > SHA256SUMS
  openssl dgst -sha256 -sign "$work/private.pem" -out SHA256SUMS.sig SHA256SUMS
  openssl dgst -sha256 -verify release.pem -signature SHA256SUMS.sig SHA256SUMS >/dev/null
  shasum -a 256 -c SHA256SUMS >/dev/null
)
install_staged() {
  scripts/install-qpk.sh --release-dir "$release" --version "$version" "$@"
}
expect_failure() {
  if install_staged "$@"; then echo "unexpected success: $case_name" >&2; exit 1; fi
  for tool in qpk quickdevice; do cmp "$work/$tool" "$QPK_INSTALL_DIR/$tool"; done
}
sign_release
install_staged
for tool in qpk quickdevice; do
  printf 'previous %s\n' "$tool" > "$work/$tool"
  cp "$work/$tool" "$QPK_INSTALL_DIR/$tool"
done
# Force the second activation to fail after replacing the companion.
rm "$QPK_INSTALL_DIR/qpk"
mkdir "$QPK_INSTALL_DIR/qpk"
if install_staged; then echo 'expected activation failure' >&2; exit 1; fi
cmp "$work/quickdevice" "$QPK_INSTALL_DIR/quickdevice"
rmdir "$QPK_INSTALL_DIR/qpk"
cp "$work/qpk" "$QPK_INSTALL_DIR/qpk"
case_name=untrusted-publisher
openssl genrsa -out "$work/other.pem" 2048
openssl dgst -sha256 -sign "$work/other.pem" -out "$release/SHA256SUMS.sig" "$release/SHA256SUMS"
expect_failure
case_name=signature
printf bad > "$release/SHA256SUMS.sig"
expect_failure
sign_release
case_name=unpinned-throwaway-key
if (unset QPK_RELEASE_KEY_SHA256; install_staged); then
  echo "unexpected success: $case_name" >&2; exit 1
fi
for tool in qpk quickdevice; do cmp "$work/$tool" "$QPK_INSTALL_DIR/$tool"; done
case_name=mismatched-key-fingerprint
QPK_RELEASE_KEY_SHA256=0000000000000000000000000000000000000000000000000000000000000000 expect_failure
case_name=malformed-key-fingerprint
QPK_RELEASE_KEY_SHA256=not-a-sha256 expect_failure
case_name=override-without-release-dir
if scripts/install-qpk.sh --version "$version"; then
  echo "unexpected success: $case_name" >&2; exit 1
fi
for tool in qpk quickdevice; do cmp "$work/$tool" "$QPK_INSTALL_DIR/$tool"; done
case_name=signed-release-pem-mismatch
openssl rsa -in "$work/other.pem" -pubout -out "$release/release.pem"
(
  cd "$release"
  shasum -a 256 *.tar.gz provenance.json install-qpk.sh release.pem > SHA256SUMS
  openssl dgst -sha256 -sign "$work/private.pem" -out SHA256SUMS.sig SHA256SUMS
)
expect_failure
cp "$QPK_RELEASE_KEY" "$release/release.pem"
sign_release
case_name=tampered-source
source_archive="$release/qpk-$version-source.tar.gz"
mv "$source_archive" "$work/original.tar.gz"
head -c 40 "$work/original.tar.gz" > "$source_archive"
expect_failure --from-source
mv "$work/original.tar.gz" "$source_archive"
case_name=partial
head -c 40 "zig-out/packages/$name" > "$release/$name"
expect_failure
case_name=wrong-architecture
# A signed package with an incompatible executable must fail native validation.
mkdir "$work/wrong"
tar -xzf "zig-out/packages/$name" -C "$work/wrong" quickdevice
printf '\177ELF\002\001\001\000\000\000\000\000\000\000\000\000\002\000\363\000' > "$work/wrong/qpk"
chmod +x "$work/wrong/qpk"
COPYFILE_DISABLE=1 tar -czf "$release/$name" -C "$work/wrong" qpk quickdevice
sign_release
expect_failure
case_name=script-masquerading-as-cli
printf '#!/bin/sh\necho "qpk %s"\n' "$version" > "$work/wrong/qpk"
COPYFILE_DISABLE=1 tar -czf "$release/$name" -C "$work/wrong" qpk quickdevice
sign_release
expect_failure
case_name=unsafe-archive
rm "$work/wrong/qpk"
ln -s /bin/sh "$work/wrong/qpk"
COPYFILE_DISABLE=1 tar -czf "$release/$name" -C "$work/wrong" qpk quickdevice
sign_release
expect_failure
case_name=wrong-toolchain
ZIG=/usr/bin/false expect_failure --from-source
install_staged --from-source
