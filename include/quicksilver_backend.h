// Quicksilver Dynamic Backend Extension C ABI (`QS_BACKEND_ABI_VERSION = 1`).
//
// Every GPU engine backend (`quickmetal`, `quickcuda`, `quickrdna4`,
// `quickhip`) compiles as an independent shared library (`.dylib` / `.so`) installed
// by `quickpack` (`qpk`) into `.quickpack/backends/` and discovered via `QUICKSILVER_BACKEND_PATH`.
//
// A backend extension exports a single C symbol:
//   int qs_backend_plugin_init(const QsBackendVTable** out_vt, uint32_t* out_abi_version);
// Returning 0 registers the backend's VTable into Quicksilver's BackendRegistry.

#ifndef QUICKSILVER_BACKEND_H
#define QUICKSILVER_BACKEND_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QS_BACKEND_ABI_VERSION 1u

#ifndef QS_BACKEND_KIND_DEFINED
#define QS_BACKEND_KIND_DEFINED
typedef enum QsBackendKind {
    QS_BACKEND_METAL = 0,
    QS_BACKEND_CUDA = 1,
    QS_BACKEND_HIP = 2,
    QS_BACKEND_RDNA4_HSA = 3,
} QsBackendKind;
#endif

typedef enum QsMatrixAccel {
    QS_ACCEL_NONE = 0,
    QS_ACCEL_APPLE_SIMDGROUP = 1,
    QS_ACCEL_APPLE_NAX = 2,
    QS_ACCEL_NVIDIA_WMMA = 3,
    QS_ACCEL_AMD_RDNA4_WMMA = 4,
    QS_ACCEL_AMD_MFMA = 5,
} QsMatrixAccel;

typedef enum QsMemoryDomain {
    QS_MEM_UNIFIED_SHARED = 0,
    QS_MEM_DEVICE_LOCAL = 1,
    QS_MEM_HOST_PINNED = 2,
} QsMemoryDomain;

typedef enum QsKernelLang {
    QS_LANG_MSL = 0,
    QS_LANG_CUDA_C = 1,
    QS_LANG_PTX = 2,
    QS_LANG_HIP_C = 3,
    QS_LANG_HSACO = 4,
} QsKernelLang;

typedef struct QsBackendDeviceInfo {
    uint8_t backend;
    char name[128];
    uint64_t max_buffer_bytes;
    uint64_t recommended_working_set_bytes;
    uint32_t shared_mem_per_block_bytes;
    uint32_t max_threads_per_block;
    uint32_t warp_size;
    uint32_t api_version;
    uint8_t has_unified_memory;
    uint8_t matrix_accel;
} QsBackendDeviceInfo;

typedef struct QsBackendRawBuffer {
    void* raw;
    uint8_t* host_ptr;
    size_t len;
    uint8_t domain;
} QsBackendRawBuffer;

typedef struct QsBackendCompiledKernel {
    void* raw;
    uint32_t max_threads_per_block;
    uint32_t warp_size;
} QsBackendCompiledKernel;

typedef struct QsBackendTiming {
    double start_s;
    double end_s;
} QsBackendTiming;

typedef struct QsBackendVTable {
    uint32_t struct_size;
    uint8_t kind;          // QsBackendKind
    const char* name;      // e.g. "quickmetal", "quickcuda", "quickrdna4", "quickhip"
    const char* version;   // e.g. "0.1.0"

    // Device & Stream lifecycle (returns 0 on success, non-zero on error)
    int (*device_init_default)(QsBackendDeviceInfo* out_info, void** out_dev);
    void (*device_release)(void* dev);
    int (*stream_create)(void* dev, void** out_stream);
    void (*stream_release)(void* stream);

    // Buffers & transfers
    int (*buffer_alloc)(void* dev, size_t len, uint8_t domain, QsBackendRawBuffer* out_buf);
    int (*buffer_wrap_host_nocopy)(void* dev, void* aligned_ptr, size_t aligned_len, void** out_buf);
    void* (*buffer_retain)(void* buf);
    void (*buffer_release)(void* buf);
    int (*copy_h2d)(void* stream, void* dst_buf, size_t dst_off, const uint8_t* src, size_t len);
    int (*copy_d2h)(void* stream, uint8_t* dst, size_t len, void* src_buf, size_t src_off);

    // Kernels
    int (*kernel_compile)(
        void* dev,
        uint8_t lang,
        const char* source,
        size_t source_len,
        const char* fn_name_z,
        int32_t math_mode,
        QsBackendCompiledKernel* out_kernel);
    void (*kernel_release)(void* kernel);

    // Events
    int (*event_create)(void* dev, void** out_ev);
    void (*event_release)(void* ev);
    uint64_t (*event_value)(void* ev);
    void (*event_signal_cpu)(void* ev, uint64_t value);

    // Command stream & compute encoder
    int (*cmd_begin)(void* stream, int unretained, void** out_cmd);
    int (*cmd_wait_event)(void* cmd, void* ev, uint64_t value);
    int (*cmd_signal_event)(void* cmd, void* ev, uint64_t value);
    int (*cmd_begin_compute)(void* cmd, void** out_enc);
    void (*enc_set_kernel)(void* enc, void* kernel);
    void (*enc_set_buffer)(void* enc, void* buf, size_t offset, uint32_t slot);
    void (*enc_set_bytes)(void* enc, const void* ptr, size_t len, uint32_t slot);
    void (*enc_set_shared_mem)(void* enc, size_t len, uint32_t slot);
    void (*enc_barrier)(void* enc);
    void (*enc_launch_blocks)(void* enc, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz);
    void (*enc_launch_threads)(void* enc, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz);
    void (*enc_end)(void* enc);
    int (*cmd_commit_async)(void* cmd);
    int (*cmd_wait)(void* cmd, QsBackendTiming* out_timing);
    int (*cmd_commit_and_wait)(void* cmd, QsBackendTiming* out_timing);
    void (*cmd_release)(void* cmd);

    // Optional native graph hooks (NULL if unused)
    int (*graph_instantiate)(void* dev, const void* replay_graph, void** out_graph);
    int (*graph_launch)(void* stream, void* native_graph, const void* patch_tensors);
    void (*graph_release)(void* native_graph);

    const char* (*last_error)(void);
} QsBackendVTable;

typedef int (*QsBackendPluginInitFn)(const QsBackendVTable** out_vt, uint32_t* out_abi_version);

// Core runtime C ABI for loading & querying backend extensions.
int qs_backend_load(const char* path_z);
int qs_backend_discover(void);
int qs_backend_is_loaded(uint8_t backend_kind);
const char* qs_backend_name(uint8_t backend_kind);

#ifdef __cplusplus
}
#endif

#endif // QUICKSILVER_BACKEND_H
