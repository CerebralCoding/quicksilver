/*
 * quickdevice.h — Pinned C11 ABI for `libquickdevice.{dylib,so,a}`.
 *
 * Binary-compatible C header for consuming `quickdevice` from C, C++, Swift, Rust,
 * Python (ctypes/cffi), Go (cgo), `quickpack`, or Zig hosts.
 *
 * Rules:
 *   - Structs with a leading `uint32_t size` field grow only at the end.
 *   - `QsDeviceHandle*` is owned by the caller and MUST be released via `qs_device_free()`.
 *   - Strings returned by `qs_device_to_yaml()` and `qs_device_to_json()` are NUL-terminated
 *     UTF-8 heap allocations and MUST be released via `qs_device_free_string()`.
 *   - `QsDeviceMatchResult.mismatch_reason` points to static NUL-terminated text (do not free).
 */

#ifndef QUICKSILVER_QUICKDEVICE_H
#define QUICKSILVER_QUICKDEVICE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QS_DEVICE_ABI_VERSION 1u

/* Probe flags for `qs_device_probe(flags)` */
#define QS_DEVICE_PROBE_DEFAULT    0u
#define QS_DEVICE_PROBE_NO_METAL   (1u << 0)
#define QS_DEVICE_PROBE_NO_OVERLAY (1u << 1)

typedef struct QsDeviceHandle QsDeviceHandle;

typedef enum QsDeviceStatus {
    QS_DEVICE_OK              =  0,
    QS_DEVICE_ERR_INVALID_ARG = -1,
    QS_DEVICE_ERR_PARSE       = -2,
    QS_DEVICE_ERR_IO          = -3,
    QS_DEVICE_ERR_NOMEM       = -4,
    QS_DEVICE_ERR_PROBE       = -5,
} QsDeviceStatus;

typedef enum QsDeviceVendor {
    QS_VENDOR_UNKNOWN = 0,
    QS_VENDOR_APPLE   = 1,
    QS_VENDOR_AMD     = 2,
    QS_VENDOR_NVIDIA  = 3,
    QS_VENDOR_INTEL   = 4,
} QsDeviceVendor;

typedef enum QsDeviceArch {
    QS_ARCH_UNKNOWN = 0,
    QS_ARCH_ARM64   = 1,
    QS_ARCH_X86_64  = 2,
} QsDeviceArch;

typedef enum QsDeviceOs {
    QS_OS_UNKNOWN = 0,
    QS_OS_MACOS   = 1,
    QS_OS_LINUX   = 2,
    QS_OS_WINDOWS = 3,
} QsDeviceOs;

typedef struct QsDeviceSummary {
    uint32_t size;                  /* sizeof(QsDeviceSummary) */
    uint32_t schema_version;
    uint8_t  vendor;                /* QsDeviceVendor */
    uint8_t  arch;                  /* QsDeviceArch */
    uint8_t  os;                    /* QsDeviceOs */
    uint8_t  unified_memory;        /* 0 or 1 */
    uint32_t gpu_cores;
    uint32_t cpu_cores;
    uint32_t vram_gb;
    uint32_t memory_bandwidth_gbs;
    uint32_t shared_mem_kb;
    uint32_t max_threads_per_group;
    uint32_t reserved;
} QsDeviceSummary;

typedef struct QsDeviceMatchResult {
    uint32_t    size;               /* sizeof(QsDeviceMatchResult) */
    uint32_t    specificity_score;
    uint8_t     matched;            /* 1 if matched, 0 otherwise */
    uint8_t     reserved[7];
    const char* mismatch_reason;    /* static NUL-terminated reason or NULL */
    size_t      mismatch_reason_len;
} QsDeviceMatchResult;

/* ── Exported C11 Functions ────────────────────────────────────────────────── */

uint32_t qs_device_abi_version(void);

/* Probe the current host hardware (and optionally overlay declared quickdevice.yaml). */
QsDeviceHandle* qs_device_probe(uint32_t flags);

/* Parse a `quickdevice.yaml` document in memory. Returns NULL on parse error or OOM. */
QsDeviceHandle* qs_device_load_yaml(const char* yaml_ptr, size_t yaml_len);

/* Load a `quickdevice.yaml` file from disk. Returns NULL on I/O or parse error. */
QsDeviceHandle* qs_device_load_file(const char* path_z);

/* Free a `QsDeviceHandle` returned by `qs_device_probe` or `qs_device_load_*`. */
void qs_device_free(QsDeviceHandle* handle);

/* Serialize the profile to a heap-allocated NUL-terminated YAML string. Free with `qs_device_free_string`. */
char* qs_device_to_yaml(const QsDeviceHandle* handle, size_t* out_len);

/* Serialize the profile to a heap-allocated NUL-terminated JSON string. Free with `qs_device_free_string`. */
char* qs_device_to_json(const QsDeviceHandle* handle, size_t* out_len);

/* Release a string allocated by `qs_device_to_yaml` or `qs_device_to_json`. */
void qs_device_free_string(char* str);

/* Capability predicates: return 1 if present, 0 if absent, -1 on invalid argument. */
int qs_device_has_feature(const QsDeviceHandle* handle, const char* feature_ptr, size_t feature_len);
int qs_device_has_endpoint(const QsDeviceHandle* handle, const char* endpoint_ptr, size_t endpoint_len);
int qs_device_has_tag(const QsDeviceHandle* handle, const char* tag_ptr, size_t tag_len);

/* Populate a POD summary struct for fast FFI inspection without parsing YAML/JSON. */
int qs_device_get_summary(const QsDeviceHandle* handle, QsDeviceSummary* out_summary);

/* Match a profile against a recipe YAML (or target-spec YAML).
 * Returns QS_DEVICE_OK (0) on successful evaluation (check out_result->matched),
 * or a negative QsDeviceStatus code on invalid args / parse error.
 */
int qs_device_match_yaml(
    const QsDeviceHandle* handle,
    const char* recipe_yaml_ptr,
    size_t recipe_yaml_len,
    QsDeviceMatchResult* out_result
);

/* ── Compile-Time 64-Bit ABI Layout Guards ─────────────────────────────────── */

#if (defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L) || (defined(__cplusplus) && __cplusplus >= 201103L)
#if defined(__LP64__) || defined(_WIN64) || (UINTPTR_MAX == UINT64_MAX)
#ifdef __cplusplus
#define QD_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define QD_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif
QD_STATIC_ASSERT(sizeof(QsDeviceSummary) == 40, "QsDeviceSummary size mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceSummary, schema_version) == 4, "QsDeviceSummary.schema_version offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceSummary, vendor) == 8, "QsDeviceSummary.vendor offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceSummary, gpu_cores) == 12, "QsDeviceSummary.gpu_cores offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceSummary, vram_gb) == 20, "QsDeviceSummary.vram_gb offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceSummary, max_threads_per_group) == 32, "QsDeviceSummary.max_threads_per_group offset mismatch");

QD_STATIC_ASSERT(sizeof(QsDeviceMatchResult) == 32, "QsDeviceMatchResult size mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceMatchResult, specificity_score) == 4, "QsDeviceMatchResult.specificity_score offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceMatchResult, matched) == 8, "QsDeviceMatchResult.matched offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceMatchResult, mismatch_reason) == 16, "QsDeviceMatchResult.mismatch_reason offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceMatchResult, mismatch_reason_len) == 24, "QsDeviceMatchResult.mismatch_reason_len offset mismatch");
#undef QD_STATIC_ASSERT
#endif
#endif

#ifdef __cplusplus
}
#endif

#endif /* QUICKSILVER_QUICKDEVICE_H */
