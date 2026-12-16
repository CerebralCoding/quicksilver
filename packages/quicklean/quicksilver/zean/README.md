# Zean pilot for attention dispatch

Use [Zean at the tested revision](https://github.com/okcontract/zean/tree/786dc6bf87afe55f49877adf85d7b6c834c107a0) and follow its [compiler build instructions](https://github.com/okcontract/zean/blob/786dc6bf87afe55f49877adf85d7b6c834c107a0/docs/toolchain.md). Keep the checkout, instrumented compiler and reports outside Quicksilver. Use Zig 0.17.1 and Lean 4.35.0 in this step. The main suite remains on Lean 4.32.2.

Quickpack installs the capture driver with ZigLean. From the repository root on a queued build machine, run

```sh
zig build qpk
./zig-out/bin/qpk install quicklean
ZEAN_SRC=/absolute/path/to/zean \
ZEAN_TOOLCHAIN=/absolute/path/to/zean-toolchain/report.json \
bash packages/quicklean/zean/check.sh
```

QuickLean locates [supportsFullNax](../../../src/mlx_nax_sdpa.zig) in the Zig AST, changes its visibility from pub to export and writes a temporary module. Zean captures that standalone function’s analyzed intermediate representation (AIR). The scalar profile asks Lean to check the correspondence between captured AIR and the emitted model. This leaves the capture process, the calling context, the choice of supported dimensions and GPU behavior outside the certificate. The main gate never substitutes this experimental toolchain for the pinned Lean build.

For an isolated macOS installation with unrelocated LLVM, LLD and zstd libraries, set `ZEAN_LIBRARY_PATH` to the colon-separated list of their absolute library directories. QuickLean applies it in the Zean subprocess.
