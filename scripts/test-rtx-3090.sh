#!/usr/bin/env bash
# Run at repo root with the GPU driver, NVRTC, Zig and qpk on the host.
set -euo pipefail
qpk=$(command -v "${QPK:-qpk}")
root=$PWD
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
card=$("${NVIDIA_SMI:-nvidia-smi}" -i 0 --query-gpu=name,compute_cap --format=csv,noheader)
test "$card" = 'NVIDIA GeForce RTX 3090, 8.6'
unset QPK_RECIPES QPK_SETTING_CUDA_RMS_THREADS
export QS_TRACE_CUDA=1
zig test src/cuda_ops_test.zig -lc --test-no-exec -femit-bin="$tmp/native"
zig test src/cuda_mlx_test.zig -lc --test-no-exec --test-filter "MLX-C RMSNorm" -femit-bin="$tmp/abi"
modes=(native abi)
if [[ -n "${MLX_C_HEADERS:-}" ]]; then
  zig build lib -Dexport-mlx-abi=true
  cc -std=c11 -Wall -Werror -isystem "$MLX_C_HEADERS" scripts/abi/cuda-rms.c \
    -Lzig-out/lib -Wl,-rpath,"$PWD/zig-out/lib" -lquicksilver -lm -o "$tmp/client"
  modes+=(client)
fi
cd "$tmp"
cat > quickdevice.yaml <<'YAML'
schema_version: 1
vendor: nvidia
chip: NVIDIA GeForce RTX 3090
gpu_family: sm86
endpoints: [cuda]
YAML
cat > quickpack.yaml <<'YAML'
package:
  name: cuda-check
scripts:
  native: ./native
  abi: ./abi
  client: ./client
YAML
for mode in "${modes[@]}"; do
  "./$mode" 2>&1 |tee "$mode.generic"
  "$qpk" run --endpoint cuda --recipe "$root/recipes/rtx-3090.yaml" "$mode" 2>&1 |tee "$mode.tuned"
  grep -q 'threads=256$' "$mode.generic"
  grep -q 'threads=32$' "$mode.tuned"
done
for entry in qs_rms_norm_f32 qs_rms_norm_bf16; do
  grep -q "$entry width=129 threads=256$" native.generic
  for pair in "31 threads=32" "129 threads=64" "513 threads=128" "2049 threads=256"; do
    grep -q "$entry width=$pair$" native.tuned
  done
done
