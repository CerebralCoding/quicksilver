// Quicksilver public-Metal C ABI (hidden visibility when statically linked into plugins).
// All Objective-C ARC memory management and @autoreleasepool draining lives in qs_metal.m.
#ifndef QUICKSILVER_QS_METAL_H
#define QUICKSILVER_QS_METAL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct QsDeviceInfo {
    char name[128];
    uint64_t max_buffer_length;
    uint64_t max_recommended_working_set_size;
    uint32_t max_threadgroup_memory_length;
    uint32_t max_threads_per_threadgroup;
    uint32_t language_version; // major << 16 | minor
    uint8_t has_unified_memory;
    uint8_t supports_nax;      // macOS 26+ (Metal 4.0) + Apple GPU family 9/10+
} QsDeviceInfo;

// Math mode matching Metal compile options.
enum {
    QS_MATH_FAST = 0,
    QS_MATH_PRECISE = 1,
    QS_MATH_RELAXED = 2,
};

// Thread-local last error string (never NULL).
const char* qs_metal_last_error(void);

// Device & Queue lifecycle (lazy MTLCreateSystemDefaultDevice — never runs at dylib load).
void* qs_device_default(void);
void qs_device_release(void* dev);
int qs_device_info(void* dev, QsDeviceInfo* out_info);

void* qs_queue_create(void* dev);
void qs_queue_release(void* queue);

// Buffers (MTLResourceStorageModeShared).
void* qs_buffer_alloc(void* dev, size_t length);
void* qs_buffer_wrap_nocopy(void* dev, void* page_aligned_ptr, size_t page_aligned_len);
void* qs_buffer_retain(void* buf);
void qs_buffer_release(void* buf);
void* qs_buffer_contents(void* buf);
size_t qs_buffer_length(void* buf);

// MSL compilation -> MTLComputePipelineState.
void* qs_pipeline_compile(
    void* dev,
    const char* source,
    size_t source_len,
    const char* fn_name,
    int math_mode,
    uint32_t* out_max_tg_threads,
    uint32_t* out_simd_width);
void qs_pipeline_release(void* pso);

// SharedEvent (native or bridging an external id<MTLSharedEvent> pointer such as mlx-serve HostGpu.event_metal).
void* qs_shared_event_create(void* dev);
void qs_shared_event_release(void* ev);
uint64_t qs_shared_event_value(void* ev);
void qs_shared_event_signal_cpu(void* ev, uint64_t value);

// CommandBuffer & ComputeCommandEncoder.
void* qs_cmdbuf_begin(void* queue, int unretained);
int qs_cmdbuf_wait_shared_event(void* cb, void* shared_event, uint64_t value);
int qs_cmdbuf_signal_shared_event(void* cb, void* shared_event, uint64_t value);

void* qs_cmdbuf_begin_compute(void* cb);
void qs_encoder_set_pso(void* enc, void* pso);
void qs_encoder_set_buffer(void* enc, void* buf, size_t offset, uint32_t index);
void qs_encoder_set_bytes(void* enc, const void* bytes, size_t length, uint32_t index);
void qs_encoder_set_tgmem(void* enc, size_t length, uint32_t index);
void qs_encoder_barrier_buffers(void* enc);
void qs_encoder_dispatch_threadgroups(
    void* enc,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz);
void qs_encoder_dispatch_threads(
    void* enc,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz);
void qs_encoder_end(void* enc);

// Async commit (keeps cb retained for later qs_cmdbuf_wait) or fire-and-forget release.
int qs_cmdbuf_commit(void* cb);
int qs_cmdbuf_wait(void* cb, double* out_gpu_start_s, double* out_gpu_end_s);
int qs_cmdbuf_commit_and_wait(void* cb, double* out_gpu_start_s, double* out_gpu_end_s);
void qs_cmdbuf_release(void* cb);

#ifdef __cplusplus
}
#endif

#endif // QUICKSILVER_QS_METAL_H
