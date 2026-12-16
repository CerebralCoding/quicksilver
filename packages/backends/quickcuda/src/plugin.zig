//! `quicksilver-cuda` — Standalone NVIDIA CUDA Driver API / NVRTC / CUgraph Backend Extension.
//! Built as `libquicksilver_backend_cuda.{so,dylib}` and installed via `qpk backend add cuda`.

const qs = @import("quicksilver");
const reg = qs.BackendRegistry;

const c_vtable: reg.QsBackendVTable = reg.exportZigVTable(&qs.backend.cuda.vtable, "quickcuda", "0.1.0");

pub export fn qs_backend_plugin_init(
    out_vt: *?*const reg.QsBackendVTable,
    out_abi_version: *u32,
) callconv(.c) c_int {
    out_vt.* = &c_vtable;
    out_abi_version.* = reg.QS_BACKEND_ABI_VERSION;
    return 0;
}

/// Borrowed NUL-terminated NVRTC source, valid until plugin unload.
/// Launch qs_rms_norm_f32 with one 32 to 256 thread warp-aligned block per row.
pub export fn qs_quickcuda_rmsnorm_f32_source() callconv(.c) [*:0]const u8 {
    return qs.ops.CUDA_RMS_NORM.ptr;
}
