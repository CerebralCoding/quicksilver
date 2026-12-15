# Quicksilver

Standalone Zig + Public Apple Metal (`<Metal/Metal.h>`) GPU compute runtime for Apple Silicon LLM inference.

## Design Goals
- **Zero Graph Overhead**: Direct `MTLComputeCommandEncoder` dispatch and replayable `ReplayGraph` command lists (`< 0.1 ms` CPU per 40-layer decode round).
- **Zero Per-Step Allocation**: Static `Arena` bump-pointer scratch buffers backed by `MTLResourceStorageModeShared` memory.
- **Metal 4.0 / NAX Ready**: Compiles `<metal_tensor>` and `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>` kernels natively on macOS 26+ (M5 / M5 Ultra).
- **100% Verbatim Custom Kernel Compatibility**: `CustomKernel` generates MLX-compatible MSL signatures (`bfloat16_t`, `float16_t`, `Limits<T>`, `<in>_shape`/`<in>_strides`/`<in>_ndim`, auto-detected Metal attributes) so existing TurboNAX and plugin `.metal` kernels execute unmodified.
- **Zero-Copy Interop**: 16 KB page-aligned `newBufferWithBytesNoCopy:` cache + `<= 4096 B` `setBytes` fast path + `MTLSharedEvent` GPU-side synchronization for stock unpatched `mlx-serve`.

## Build & Test (on Apple Silicon Target Host)
```sh
zig build test       # Headless CPU unit tests (no GPU required)
zig build gpu-test   # Live Apple Silicon Metal + NAX GPU 0-ULP parity suite
```
