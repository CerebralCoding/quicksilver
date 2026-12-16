#!/usr/bin/env bash
set -euo pipefail
recipe="$PWD/recipes/rtx-3090.yaml"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
unset QPK_SETTING_CUDA_RMS_THREADS QPK_RECIPES
cat >quickpack.yaml <<'YAML'
package:
  name: cuda-check
scripts:
  show: printenv
YAML
check() {
  printf 'schema_version: 1\nvendor: nvidia\nchip: "%s"\ngpu_family: %s\nendpoints: [cuda]\n' "$1" "$2" >device.yaml
  QPK_DEVICE_FILE="$PWD/device.yaml" "$QPK" run --endpoint cuda --recipe "$recipe" show >env.log
  got=$(sed -n 's/^QPK_SETTING_CUDA_RMS_THREADS=//p' env.log)
  test "$got" = "$3" || { echo "unexpected recipe for $1 $2 ($got)" >&2; exit 1; }
}
check 'NVIDIA GeForce RTX 3090' sm86 128:32,512:64,2048:128,max:256
check 'NVIDIA GeForce RTX 3090 Ti' sm86 ''
check 'NVIDIA GeForce RTX 3080' sm86 ''
check 'NVIDIA GeForce RTX 3090' sm89 ''
check unknown unknown ''
