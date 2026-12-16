# QuickCUDA RMSNorm

From this directory on a 64-bit Windows or Linux host with Python 3.9+, a
CUDA Toolkit with NVRTC and a compatible NVIDIA driver, run

```sh
python smoke.py --require-3090
```

Select the card as CUDA ordinal zero. On Windows the runner looks under
`CUDA_PATH/bin`. Use `--nvrtc <absolute-library-path>` to override discovery.
No Python packages or Zig build are needed for this source-tree check.

The default input is the shared `src/cuda/rmsnorm.cu`. To exercise the Zig plugin export,
pass `--plugin <absolute-library-path>` pointing to a rebuilt QuickCUDA library.
`qs_quickcuda_rmsnorm_f32_source()` returns a borrowed NUL-terminated source
string valid until unload. The Linux backend uses the same kernel through ops.rmsNorm.

NVRTC compiles for compute_86. The driver launches `qs_rms_norm_f32` with one
256-thread block per row, contiguous float32 input and output matrices, a
shared float32 weight vector, and a by-value block of four 32-bit fields (rows, width,
float32 epsilon, weighted flag). The BF16 entrypoint uses the same slots with BF16
storage and FP32 arithmetic. Without weights, slot 1 aliases the input and the
weighted flag is zero. The Python FP32 check compares all five rows for each of five widths
against a CPU reference with tolerance `2e-6 + 2e-5 * abs(expected)`.
Any CUDA error, nonfinite result or failed comparison exits nonzero.

Hosted CI runs `--compile-only`, which checks PTX generation and the entry
symbol without loading a driver. GPU validation requires the numerical run above.

## Linux and WSL integration

From the repository root, expose the CUDA driver and NVRTC on the library search path. Use Zig 0.17.1 and Quickpack 0.6.0. Set MLX_C_HEADERS to the root of the mlx-c checkout at 3a6834635226a4c3d72135ade8a5cbc8fd2cfd76 to include a separately linked C client.

```sh
zig build quickcuda
zig test src/cuda_driver_test.zig -lc --test-filter "CUDA driver:"
QPK="$(command -v qpk)" bash scripts/test-cuda-recipe.sh
NVIDIA_SMI=/usr/lib/wsl/lib/nvidia-smi bash scripts/test-rtx-3090.sh
```

Both ops.rmsNorm and mlx_fast_rms_norm use the same CUDA source. The optional RTX 3090 recipe maps row widths to whole warps. The thresholds are experimental. The generic launch uses 256 threads. Set QS_TRACE_CUDA=1 to inspect actual launches.

This milestone supports contiguous FP32 RMSNorm in the default math order. MLX reduction order, cross-stream waits, pinned buffers, graph replay and a full Bonsai decode are outside this milestone. CUDA support in this package is an execution backend. No CUDA client API is required by the engine.
