/*
 * qd_metal.h — Internal Objective-C Metal GPU probe shim for `quickdevice`.
 *
 * Only compiled & linked on macOS. Strictly lazy: `MTLCreateSystemDefaultDevice()`
 * is called ONLY when `qd_metal_probe()` is explicitly invoked (never at library load
 * or during headless unit tests).
 */

#ifndef QUICKDEVICE_INTERNAL_METAL_H
#define QUICKDEVICE_INTERNAL_METAL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define QD_HIDDEN __attribute__((visibility("hidden")))
#else
#define QD_HIDDEN
#endif

typedef struct QdMetalInfo {
    char name[128];
    uint64_t max_buffer_length;
    uint64_t recommended_working_set_size;
    uint32_t max_threadgroup_memory_length;
    uint32_t max_threads_per_threadgroup;
    uint32_t language_version; /* major << 16 | minor */
    uint32_t apple_family;     /* 7..10, or 0 if non-Apple/unknown */
    uint8_t has_unified_memory;
    uint8_t supports_nax;
    uint8_t supports_metal4;
    uint8_t supports_bfloat;
} QdMetalInfo;

/* Returns 0 on success, -1 if no Metal device is available or invalid arg. */
QD_HIDDEN int qd_metal_probe(QdMetalInfo* out_info);

#ifdef __cplusplus
}
#endif

#endif /* QUICKDEVICE_INTERNAL_METAL_H */
