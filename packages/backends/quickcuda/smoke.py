"""Compile the QuickCUDA kernel with NVRTC and check it on device ordinal 0."""
import argparse
import ctypes as c
import math
import os
from contextlib import ExitStack
from pathlib import Path

P, S, U, I, F, Z = c.c_void_p, c.c_char_p, c.c_uint, c.c_int, c.c_float, c.c_size_t
D = c.c_uint64  # CUdeviceptr on 64-bit hosts
load = c.WinDLL if os.name == "nt" else c.CDLL


def call(lib, name, *args):
    fn = getattr(lib, name)
    fn.argtypes = [type(arg) for arg in args]
    fn.restype = I
    rc = fn(*args)
    if rc:
        raise RuntimeError(f"{name} returned {rc}")


def ref(value):
    return c.cast(c.pointer(value), P)


def compile_ptx(lib, source):
    program = P()
    call(lib, "nvrtcCreateProgram", ref(program), S(source), S(b"rmsnorm.cu"), I(0), P(), P())
    try:
        options = (S * 1)(b"--gpu-architecture=compute_86")
        size = Z()
        try:
            call(lib, "nvrtcCompileProgram", program, I(1), c.cast(options, P))
        except RuntimeError as exc:
            call(lib, "nvrtcGetProgramLogSize", program, ref(size))
            log = c.create_string_buffer(size.value)
            call(lib, "nvrtcGetProgramLog", program, c.cast(log, P))
            raise RuntimeError(log.value.decode(errors="replace")) from exc
        call(lib, "nvrtcGetPTXSize", program, ref(size))
        ptx = c.create_string_buffer(size.value)
        call(lib, "nvrtcGetPTX", program, c.cast(ptx, P))
        if b".entry qs_rms_norm_f32(" not in ptx.value:
            raise RuntimeError("NVRTC output lacks the expected kernel entry")
        return ptx
    finally:
        call(lib, "nvrtcDestroyProgram", ref(program))


def check(driver, kernel, width):
    rows = 5
    eps = F(1e-5)
    x = (F * (rows * width))()
    weight = (F * width)(*(0.5 + (i % 13) / 13 for i in range(width)))
    for j, scale in enumerate((0, 1e-5, 1, -3, 100)):
        for i in range(width):
            x[j * width + i] = scale * ((i * 17 + j) % 37 - 18) / 19
    out = (F * len(x))(*([math.nan] * len(x)))
    with ExitStack() as cleanup:
        params = []
        for host in (x, weight, out):
            ptr = D()
            size = Z(c.sizeof(host))
            call(driver, "cuMemAlloc_v2", ref(ptr), size)
            cleanup.callback(call, driver, "cuMemFree_v2", ptr)
            call(driver, "cuMemcpyHtoD_v2", ptr, c.cast(host, P), size)
            params.append(ptr)
        class Params(c.Structure):
            _fields_ = [("rows", U), ("width", U), ("epsilon", F), ("weighted", U)]
        params.append(Params(rows, width, eps.value, 1))
        argv = (P * len(params))(*(c.addressof(v) for v in params))
        call(driver, "cuLaunchKernel", kernel, U(rows), U(1), U(1), U(256), U(1), U(1),
             U(0), P(), c.cast(argv, P), P())
        call(driver, "cuCtxSynchronize")
        call(driver, "cuMemcpyDtoH_v2", c.cast(out, P), params[2], Z(c.sizeof(out)))
    worst = 0.0
    for j in range(rows):
        row = x[j * width:(j + 1) * width]
        inv = 1 / math.sqrt(math.fsum(v * v for v in row) / width + eps.value)
        for i, v in enumerate(row):
            expected = v * inv * weight[i]
            got = out[j * width + i]
            if not math.isfinite(got) or abs(got - expected) > 2e-6 + 2e-5 * abs(expected):
                raise RuntimeError(f"width={width} row={j} col={i}: {got} vs {expected}")
            worst = max(worst, abs(got - expected))
    print(f"PASS rows={rows} width={width} max_abs_error={worst:.8g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plugin", type=Path, help="read embedded source from the Zig plugin")
    parser.add_argument("--nvrtc", help="absolute path to the NVRTC library")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--require-3090", action="store_true")
    args = parser.parse_args()
    if args.compile_only and args.require_3090:
        parser.error("--require-3090 requires GPU execution")
    if args.plugin:
        plugin = c.CDLL(str(args.plugin.resolve()))
        source_fn = plugin.qs_quickcuda_rmsnorm_f32_source
        source_fn.restype = S
        source = source_fn()
    else:
        source = Path(__file__).resolve().parents[3].joinpath("src/cuda/rmsnorm.cu").read_bytes()
    nvrtc = args.nvrtc
    if not nvrtc and os.name == "nt":
        folder = Path(os.environ["CUDA_PATH"]) / "bin"
        nvrtc = str(next(folder.rglob("nvrtc64_*.dll")))
    ptx = compile_ptx(load(nvrtc or "libnvrtc.so"), source)
    print("Compiled compute_86 PTX")
    if args.compile_only:
        return
    driver = load("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
    dev, major, minor, ctx, module, kernel = I(), I(), I(), P(), P(), P()
    name = c.create_string_buffer(256)
    call(driver, "cuInit", U(0))
    call(driver, "cuDeviceGet", ref(dev), I(0))
    call(driver, "cuDeviceGetName", c.cast(name, P), I(len(name)), dev)
    call(driver, "cuDeviceComputeCapability", ref(major), ref(minor), dev)
    cc = (major.value, minor.value)
    print(f"{name.value.decode()} compute capability {cc}")
    if cc < (8, 6) or (args.require_3090 and (cc != (8, 6) or not name.value.endswith(b"RTX 3090"))):
        raise RuntimeError("Unexpected device on ordinal 0")
    with ExitStack() as cleanup:
        call(driver, "cuDevicePrimaryCtxRetain", ref(ctx), dev)
        cleanup.callback(call, driver, "cuDevicePrimaryCtxRelease_v2", dev)
        call(driver, "cuCtxPushCurrent_v2", ctx)
        cleanup.callback(call, driver, "cuCtxPopCurrent_v2", ref(ctx))
        call(driver, "cuModuleLoadData", ref(module), c.cast(ptx, P))
        cleanup.callback(call, driver, "cuModuleUnload", module)
        call(driver, "cuModuleGetFunction", ref(kernel), module, S(b"qs_rms_norm_f32"))
        for width in (1, 31, 256, 257, 4096):
            check(driver, kernel, width)


if __name__ == "__main__":
    main()
