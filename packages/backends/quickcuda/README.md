# QuickCUDA RMSNorm

From this directory on a 64-bit Windows or Linux host with Python 3.9+, a
CUDA Toolkit with NVRTC and a compatible NVIDIA driver, run

```sh
python smoke.py --require-3090
```

Select the card as CUDA ordinal zero. On Windows the runner looks under
`CUDA_PATH/bin`. Use `--nvrtc <absolute-library-path>` to override discovery.
No Python packages or Zig build are needed for this source-tree check.

The default input is `src/rmsnorm.cu`. To exercise the Zig plugin export,
pass `--plugin <absolute-library-path>` pointing to a rebuilt QuickCUDA library.
`qs_quickcuda_rmsnorm_f32_source()` returns a borrowed NUL-terminated source
string valid until unload. The generic CUDA backend vtable remains a stub.

NVRTC compiles for compute_86. The driver launches `qs_rmsnorm_f32` with one
256-thread block per row, contiguous float32 input and output matrices, a
shared float32 weight vector, a positive 32-bit width up to 2^31 and positive
float32 epsilon. The check compares all five rows for each of five widths
against a CPU reference with tolerance `2e-6 + 2e-5 * abs(expected)`.
Any CUDA error, nonfinite result or failed comparison exits nonzero.

Hosted CI runs `--compile-only`, which checks PTX generation and the entry
symbol without loading a driver. GPU validation requires the numerical run above.
