//! `quicksilver-rdna` — Standalone Direct AMD RDNA /dev/kfd HSA-AQL + HSACO Backend Extension.
//! Built as `libquicksilver_backend_rdna.{so,dylib}` and installed via `qpk backend add rdna`.

const qs = @import("quicksilver");
const reg = qs.BackendRegistry;

const c_vtable: reg.QsBackendVTable = reg.exportZigVTable(&qs.backend.rdna_hsa.vtable, "quicksilver-rdna", "0.1.0");

pub export fn qs_backend_plugin_init(
    out_vt: *?*const reg.QsBackendVTable,
    out_abi_version: *u32,
) callconv(.c) c_int {
    out_vt.* = &c_vtable;
    out_abi_version.* = reg.QS_BACKEND_ABI_VERSION;
    return 0;
}
