// Quicksilver Objective-C ARC implementation over public Apple <Metal/Metal.h>.
// - Hidden symbol visibility (safe inside plugin dylibs).
// - Every entry point drains its own @autoreleasepool (safe on worker threads).
// - Strictly lazy MTLCreateSystemDefaultDevice() (never runs at load / headless CI).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <unistd.h>
#include <stdlib.h>
#include <pthread.h>

#include "qs_metal.h"

#include <stdio.h>
#include <string.h>

static _Thread_local char g_qs_err[1024];

static void set_err(const char* msg) {
    if (msg == NULL) {
        g_qs_err[0] = '\0';
        return;
    }
    snprintf(g_qs_err, sizeof(g_qs_err), "%s", msg);
}

static void set_err_ns(const char* prefix, NSError* err) {
    if (err != nil && err.localizedDescription != nil) {
        snprintf(g_qs_err, sizeof(g_qs_err), "%s: %s", prefix, err.localizedDescription.UTF8String);
    } else {
        snprintf(g_qs_err, sizeof(g_qs_err), "%s", prefix);
    }
}

static MTLLanguageVersion detect_metal_version(void) {
    if (@available(macOS 27, *)) {
        return (MTLLanguageVersion)((4u << 16) | 1u);
    }
    if (@available(macOS 26, *)) {
        return (MTLLanguageVersion)(4u << 16);
    }
    if (@available(macOS 15, *)) {
        return MTLLanguageVersion3_2;
    }
    return MTLLanguageVersion3_1;
}

QS_HIDDEN const char* qs_metal_last_error(void) {
    return g_qs_err;
}

QS_HIDDEN void* qs_device_default(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            set_err("MTLCreateSystemDefaultDevice returned nil");
            return NULL;
        }
        return (void*)CFBridgingRetain(dev);
    }
}

QS_HIDDEN void qs_device_release(void* dev) {
    if (dev == NULL) return;
    @autoreleasepool {
        id<MTLDevice> d = (id<MTLDevice>)CFBridgingRelease(dev);
        (void)d;
    }
}

QS_HIDDEN int qs_device_info(void* dev, QsDeviceInfo* out_info) {
    if (dev == NULL || out_info == NULL) {
        set_err("qs_device_info: null argument");
        return -1;
    }
    memset(out_info, 0, sizeof(*out_info));
    @autoreleasepool {
        id<MTLDevice> d = (__bridge id<MTLDevice>)dev;
        const char* nm = d.name ? d.name.UTF8String : "Apple GPU";
        snprintf(out_info->name, sizeof(out_info->name), "%s", nm);
        out_info->max_buffer_length = (uint64_t)d.maxBufferLength;
        out_info->max_recommended_working_set_size = (uint64_t)d.recommendedMaxWorkingSetSize;
        out_info->max_threadgroup_memory_length = (uint32_t)d.maxThreadgroupMemoryLength;
        out_info->max_threads_per_threadgroup = (uint32_t)d.maxThreadsPerThreadgroup.width;
        out_info->language_version = (uint32_t)detect_metal_version();
        out_info->has_unified_memory = d.hasUnifiedMemory ? 1 : 0;
        // Metal 4.0 (macOS 26+) + Apple GPU family 9/10+ supports MPP / NAX tensor ops.
        uint8_t nax = 0;
        if (out_info->language_version >= (4u << 16)) {
            if ([d supportsFamily:MTLGPUFamilyApple9]) {
                nax = 1;
            }
        }
        out_info->supports_nax = nax;
        return 0;
    }
}

typedef struct QsQueueState {
    void* queue; // retained id<MTLCommandQueue>
    void* rset;  // retained id<MTLResidencySet> (macOS 15+, NULL otherwise)
    pthread_mutex_t mu;
    int dirty;
} QsQueueState;

QS_HIDDEN void* qs_queue_create(void* dev) {
    if (dev == NULL) {
        set_err("qs_queue_create: null device");
        return NULL;
    }
    @autoreleasepool {
        id<MTLDevice> d = (__bridge id<MTLDevice>)dev;
        id<MTLCommandQueue> q = [d newCommandQueue];
        if (q == nil) {
            set_err("newCommandQueue returned nil");
            return NULL;
        }
        QsQueueState* st = (QsQueueState*)calloc(1, sizeof(QsQueueState));
        if (st == NULL) {
            set_err("qs_queue_create: OOM");
            return NULL;
        }
        pthread_mutex_init(&st->mu, NULL);
        st->queue = (void*)CFBridgingRetain(q);
        st->rset = NULL;
        st->dirty = 0;
        if (@available(macOS 15, *)) {
            MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
            rdesc.initialCapacity = 2048;
            NSError* rerr = nil;
            id<MTLResidencySet> rs = [d newResidencySetWithDescriptor:rdesc error:&rerr];
            if (rs != nil) {
                [rs requestResidency];
                [q addResidencySet:rs];
                st->rset = (void*)CFBridgingRetain(rs);
            }
        }
        return (void*)st;
    }
}

QS_HIDDEN void qs_queue_make_resident(void* queue, void* buf) {
    if (queue == NULL || buf == NULL) return;
    QsQueueState* st = (QsQueueState*)queue;
    if (st->rset == NULL) return;
    if (@available(macOS 15, *)) {
        pthread_mutex_lock(&st->mu);
        @autoreleasepool {
            id<MTLResidencySet> rs = (__bridge id<MTLResidencySet>)st->rset;
            id<MTLAllocation> alloc = (__bridge id<MTLAllocation>)buf;
            [rs addAllocation:alloc];
            st->dirty = 1;
        }
        pthread_mutex_unlock(&st->mu);
    }
}

QS_HIDDEN void qs_queue_evict_resident(void* queue, void* buf) {
    if (queue == NULL || buf == NULL) return;
    QsQueueState* st = (QsQueueState*)queue;
    if (st->rset == NULL) return;
    if (@available(macOS 15, *)) {
        pthread_mutex_lock(&st->mu);
        @autoreleasepool {
            id<MTLResidencySet> rs = (__bridge id<MTLResidencySet>)st->rset;
            id<MTLAllocation> alloc = (__bridge id<MTLAllocation>)buf;
            [rs removeAllocation:alloc];
            st->dirty = 1;
        }
        pthread_mutex_unlock(&st->mu);
    }
}

QS_HIDDEN void qs_queue_commit_residency(void* queue) {
    if (queue == NULL) return;
    QsQueueState* st = (QsQueueState*)queue;
    if (st->rset == NULL) return;
    if (@available(macOS 15, *)) {
        pthread_mutex_lock(&st->mu);
        if (st->dirty) {
            @autoreleasepool {
                id<MTLResidencySet> rs = (__bridge id<MTLResidencySet>)st->rset;
                [rs commit];
                st->dirty = 0;
            }
        }
        pthread_mutex_unlock(&st->mu);
    }
}

QS_HIDDEN void qs_queue_release(void* queue) {
    if (queue == NULL) return;
    QsQueueState* st = (QsQueueState*)queue;
    @autoreleasepool {
        id<MTLCommandQueue> q = (id<MTLCommandQueue>)CFBridgingRelease(st->queue);
        if (st->rset != NULL) {
            if (@available(macOS 15, *)) {
                id<MTLResidencySet> rs = (id<MTLResidencySet>)CFBridgingRelease(st->rset);
                [q removeResidencySet:rs];
                [rs endResidency];
            }
        }
        (void)q;
    }
    pthread_mutex_destroy(&st->mu);
    free(st);
}

QS_HIDDEN void* qs_buffer_alloc(void* dev, size_t length) {
    if (dev == NULL) {
        set_err("qs_buffer_alloc: null device");
        return NULL;
    }
    if (length == 0) length = 16;
    @autoreleasepool {
        id<MTLDevice> d = (__bridge id<MTLDevice>)dev;
        id<MTLBuffer> b = [d newBufferWithLength:(NSUInteger)length options:MTLResourceStorageModeShared];
        if (b == nil) {
            set_err("newBufferWithLength returned nil");
            return NULL;
        }
        return (void*)CFBridgingRetain(b);
    }
}

QS_HIDDEN void* qs_buffer_wrap_nocopy(void* dev, void* page_aligned_ptr, size_t page_aligned_len) {
    if (dev == NULL || page_aligned_ptr == NULL || page_aligned_len == 0) {
        set_err("qs_buffer_wrap_nocopy: invalid argument");
        return NULL;
    }
    @autoreleasepool {
        id<MTLDevice> d = (__bridge id<MTLDevice>)dev;
        id<MTLBuffer> b = [d newBufferWithBytesNoCopy:page_aligned_ptr
                                               length:(NSUInteger)page_aligned_len
                                              options:MTLResourceStorageModeShared
                                          deallocator:nil];
        if (b == nil) {
            set_err("newBufferWithBytesNoCopy returned nil");
            return NULL;
        }
        return (void*)CFBridgingRetain(b);
    }
}

QS_HIDDEN void* qs_buffer_retain(void* buf) {
    if (buf == NULL) return NULL;
    @autoreleasepool {
        id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
        return (void*)CFBridgingRetain(b);
    }
}

QS_HIDDEN void qs_buffer_release(void* buf) {
    if (buf == NULL) return;
    @autoreleasepool {
        id<MTLBuffer> b = (id<MTLBuffer>)CFBridgingRelease(buf);
        (void)b;
    }
}

QS_HIDDEN void* qs_buffer_contents(void* buf) {
    if (buf == NULL) return NULL;
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
    return [b contents];
}

QS_HIDDEN size_t qs_buffer_length(void* buf) {
    if (buf == NULL) return 0;
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
    return (size_t)[b length];
}

static NSString* resolve_pso_cache_dir(void) {
    const char* disable = getenv("QUICKSILVER_PSO_CACHE");
    if (disable != NULL && strcmp(disable, "0") == 0) return nil;
    const char* custom = getenv("QUICKSILVER_PSO_CACHE_DIR");
    if (custom != NULL && custom[0] != '\0') {
        return [NSString stringWithUTF8String:custom];
    }
    const char* home = getenv("HOME");
    if (home == NULL || home[0] == '\0') return nil;
    return [NSString stringWithFormat:@"%s/.cache/quicksilver/pso", home];
}

static NSString* compute_pso_cache_key(
    id<MTLDevice> d,
    MTLLanguageVersion lang_ver,
    int math_mode,
    const char* fn_name,
    const char* source,
    size_t source_len) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    const char* dev_nm = d.name ? d.name.UTF8String : "AppleGPU";
    CC_SHA256_Update(&ctx, dev_nm, (CC_LONG)strlen(dev_nm));
    uint32_t lv = (uint32_t)lang_ver;
    int32_t mm = (int32_t)math_mode;
    CC_SHA256_Update(&ctx, &lv, sizeof(lv));
    CC_SHA256_Update(&ctx, &mm, sizeof(mm));
    CC_SHA256_Update(&ctx, fn_name, (CC_LONG)strlen(fn_name));
    CC_SHA256_Update(&ctx, "\0", 1);
    const uint8_t* p = (const uint8_t*)source;
    size_t rem = source_len;
    while (rem > 0) {
        CC_LONG chunk = (rem > 0x40000000u) ? 0x40000000u : (CC_LONG)rem;
        CC_SHA256_Update(&ctx, p, chunk);
        p += chunk;
        rem -= (size_t)chunk;
    }
    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    char hex[CC_SHA256_DIGEST_LENGTH * 2 + 1];
    static const char kHex[] = "0123456789abcdef";
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
        hex[i * 2] = kHex[(digest[i] >> 4) & 0xF];
        hex[i * 2 + 1] = kHex[digest[i] & 0xF];
    }
    hex[CC_SHA256_DIGEST_LENGTH * 2] = '\0';
    return [NSString stringWithUTF8String:hex];
}

QS_HIDDEN void* qs_pipeline_compile(
    void* dev,
    const char* source,
    size_t source_len,
    const char* fn_name,
    int math_mode,
    uint32_t* out_max_tg_threads,
    uint32_t* out_simd_width) {
    if (dev == NULL || source == NULL || source_len == 0 || fn_name == NULL) {
        set_err("qs_pipeline_compile: invalid argument");
        return NULL;
    }
    @autoreleasepool {
        id<MTLDevice> d = (__bridge id<MTLDevice>)dev;
        NSString* src = [[NSString alloc] initWithBytes:source length:source_len encoding:NSUTF8StringEncoding];
        if (src == nil) {
            set_err("qs_pipeline_compile: invalid UTF-8 MSL source");
            return NULL;
        }
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        MTLLanguageVersion lang_ver = detect_metal_version();
        opts.languageVersion = lang_ver;
        if (@available(macOS 15, *)) {
            if (math_mode == QS_MATH_PRECISE) {
                opts.mathMode = MTLMathModeSafe;
            } else if (math_mode == QS_MATH_RELAXED) {
                opts.mathMode = MTLMathModeRelaxed;
            } else {
                opts.mathMode = MTLMathModeFast;
            }
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = (math_mode == QS_MATH_FAST) ? YES : NO;
#pragma clang diagnostic pop
        }

        NSError* err = nil;
        id<MTLLibrary> lib = [d newLibraryWithSource:src options:opts error:&err];
        if (lib == nil) {
            set_err_ns("MSL compile failed", err);
            return NULL;
        }

        NSString* ns_fn = [NSString stringWithUTF8String:fn_name];
        if (ns_fn == nil) {
            set_err("qs_pipeline_compile: invalid UTF-8 function name");
            return NULL;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:ns_fn];
        if (fn == nil) {
            snprintf(g_qs_err, sizeof(g_qs_err), "MSL function '%s' not found in compiled library", fn_name);
            return NULL;
        }

        id<MTLComputePipelineState> pso = nil;
        NSString* cache_dir = resolve_pso_cache_dir();
        NSString* archive_path = nil;
        if (cache_dir != nil) {
            NSString* key = compute_pso_cache_key(d, lang_ver, math_mode, fn_name, source, source_len);
            archive_path = [cache_dir stringByAppendingPathComponent:[NSString stringWithFormat:@"%@.mtlbarchive", key]];
            if ([[NSFileManager defaultManager] fileExistsAtPath:archive_path]) {
                MTLBinaryArchiveDescriptor* bdesc = [[MTLBinaryArchiveDescriptor alloc] init];
                bdesc.url = [NSURL fileURLWithPath:archive_path];
                NSError* berr = nil;
                id<MTLBinaryArchive> bin = [d newBinaryArchiveWithDescriptor:bdesc error:&berr];
                if (bin != nil) {
                    MTLComputePipelineDescriptor* pdesc = [[MTLComputePipelineDescriptor alloc] init];
                    pdesc.computeFunction = fn;
                    pdesc.binaryArchives = @[bin];
                    NSError* hitErr = nil;
                    pso = [d newComputePipelineStateWithDescriptor:pdesc
                                                           options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                        reflection:nil
                                                             error:&hitErr];
                }
            }
        }

        if (pso == nil) {
            err = nil;
            MTLComputePipelineDescriptor* pdesc = [[MTLComputePipelineDescriptor alloc] init];
            pdesc.computeFunction = fn;
            pso = [d newComputePipelineStateWithDescriptor:pdesc
                                                   options:MTLPipelineOptionNone
                                                reflection:nil
                                                     error:&err];
            if (pso == nil) {
                set_err_ns("newComputePipelineStateWithDescriptor failed", err);
                return NULL;
            }
            // Best-effort atomic disk archive write (never fails pipeline creation in read-only sandboxes).
            if (cache_dir != nil && archive_path != nil) {
                NSFileManager* fm = [NSFileManager defaultManager];
                NSError* mkErr = nil;
                if ([fm createDirectoryAtPath:cache_dir withIntermediateDirectories:YES attributes:nil error:&mkErr]) {
                    MTLBinaryArchiveDescriptor* wdesc = [[MTLBinaryArchiveDescriptor alloc] init];
                    NSError* werr = nil;
                    id<MTLBinaryArchive> wbin = [d newBinaryArchiveWithDescriptor:wdesc error:&werr];
                    if (wbin != nil && [wbin addComputePipelineFunctionsWithDescriptor:pdesc error:&werr]) {
                        NSString* tmp_path = [NSString stringWithFormat:@"%@.tmp.%d.%p", archive_path, (int)getpid(), (void*)pso];
                        NSURL* tmp_url = [NSURL fileURLWithPath:tmp_path];
                        if ([wbin serializeToURL:tmp_url error:&werr]) {
                            if (rename(tmp_path.UTF8String, archive_path.UTF8String) != 0) {
                                unlink(tmp_path.UTF8String);
                            }
                        } else {
                            unlink(tmp_path.UTF8String);
                        }
                    }
                }
            }
        }
        if (out_max_tg_threads != NULL) {
            *out_max_tg_threads = (uint32_t)pso.maxTotalThreadsPerThreadgroup;
        }
        if (out_simd_width != NULL) {
            *out_simd_width = (uint32_t)pso.threadExecutionWidth;
        }
        return (void*)CFBridgingRetain(pso);
    }
}

QS_HIDDEN void qs_pipeline_release(void* pso) {
    if (pso == NULL) return;
    @autoreleasepool {
        id<MTLComputePipelineState> p = (id<MTLComputePipelineState>)CFBridgingRelease(pso);
        (void)p;
    }
}

QS_HIDDEN void* qs_shared_event_create(void* dev) {
    if (dev == NULL) {
        set_err("qs_shared_event_create: null device");
        return NULL;
    }
    @autoreleasepool {
        id<MTLDevice> d = (__bridge id<MTLDevice>)dev;
        id<MTLSharedEvent> ev = [d newSharedEvent];
        if (ev == nil) {
            set_err("newSharedEvent returned nil");
            return NULL;
        }
        return (void*)CFBridgingRetain(ev);
    }
}

QS_HIDDEN void qs_shared_event_release(void* ev) {
    if (ev == NULL) return;
    @autoreleasepool {
        id<MTLSharedEvent> e = (id<MTLSharedEvent>)CFBridgingRelease(ev);
        (void)e;
    }
}

QS_HIDDEN uint64_t qs_shared_event_value(void* ev) {
    if (ev == NULL) return 0;
    id<MTLSharedEvent> e = (__bridge id<MTLSharedEvent>)ev;
    return e.signaledValue;
}

QS_HIDDEN void qs_shared_event_signal_cpu(void* ev, uint64_t value) {
    if (ev == NULL) return;
    id<MTLSharedEvent> e = (__bridge id<MTLSharedEvent>)ev;
    e.signaledValue = value;
}

QS_HIDDEN void* qs_cmdbuf_begin(void* queue, int unretained) {
    if (queue == NULL) {
        set_err("qs_cmdbuf_begin: null queue");
        return NULL;
    }
    QsQueueState* st = (QsQueueState*)queue;
    @autoreleasepool {
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)st->queue;
        id<MTLCommandBuffer> cb = unretained ? [q commandBufferWithUnretainedReferences] : [q commandBuffer];
        if (cb == nil) {
            set_err("commandBuffer allocation failed");
            return NULL;
        }
        return (void*)CFBridgingRetain(cb);
    }
}

QS_HIDDEN int qs_cmdbuf_wait_shared_event(void* cb, void* shared_event, uint64_t value) {
    if (cb == NULL || shared_event == NULL) {
        set_err("qs_cmdbuf_wait_shared_event: null argument");
        return -1;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> b = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)shared_event;
        [b encodeWaitForEvent:ev value:value];
        return 0;
    }
}

QS_HIDDEN int qs_cmdbuf_signal_shared_event(void* cb, void* shared_event, uint64_t value) {
    if (cb == NULL || shared_event == NULL) {
        set_err("qs_cmdbuf_signal_shared_event: null argument");
        return -1;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> b = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)shared_event;
        [b encodeSignalEvent:ev value:value];
        return 0;
    }
}

QS_HIDDEN void* qs_cmdbuf_begin_compute(void* cb) {
    if (cb == NULL) {
        set_err("qs_cmdbuf_begin_compute: null cb");
        return NULL;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> b = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLComputeCommandEncoder> enc = [b computeCommandEncoder];
        if (enc == nil) {
            set_err("computeCommandEncoder returned nil");
            return NULL;
        }
        return (void*)CFBridgingRetain(enc);
    }
}

QS_HIDDEN void* qs_cmdbuf_begin_compute_concurrent(void* cb) {
    if (cb == NULL) {
        set_err("qs_cmdbuf_begin_compute_concurrent: null cb");
        return NULL;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> b = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLComputeCommandEncoder> enc = [b computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (enc == nil) {
            set_err("computeCommandEncoderWithDispatchType:Concurrent returned nil");
            return NULL;
        }
        return (void*)CFBridgingRetain(enc);
    }
}

QS_HIDDEN void qs_encoder_set_pso(void* enc, void* pso) {
    id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    id<MTLComputePipelineState> p = (__bridge id<MTLComputePipelineState>)pso;
    [e setComputePipelineState:p];
}

QS_HIDDEN void qs_encoder_set_buffer(void* enc, void* buf, size_t offset, uint32_t index) {
    id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
    [e setBuffer:b offset:(NSUInteger)offset atIndex:(NSUInteger)index];
}

QS_HIDDEN void qs_encoder_set_bytes(void* enc, const void* bytes, size_t length, uint32_t index) {
    id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    [e setBytes:bytes length:(NSUInteger)length atIndex:(NSUInteger)index];
}

QS_HIDDEN void qs_encoder_set_tgmem(void* enc, size_t length, uint32_t index) {
    id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    [e setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index];
}

QS_HIDDEN void qs_encoder_barrier_buffers(void* enc) {
    id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

QS_HIDDEN void qs_encoder_dispatch_threadgroups(
    void* enc,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz) {
    id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    [e dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
}

QS_HIDDEN void qs_encoder_dispatch_threads(
    void* enc,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz) {
    id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    uint32_t cx = tx < gx ? tx : gx;
    uint32_t cy = ty < gy ? ty : gy;
    uint32_t cz = tz < gz ? tz : gz;
    [e dispatchThreads:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(cx, cy, cz)];
}

QS_HIDDEN void qs_encoder_end(void* enc) {
    if (enc == NULL) return;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> e = (id<MTLComputeCommandEncoder>)CFBridgingRelease(enc);
        [e endEncoding];
    }
}

QS_HIDDEN int qs_cmdbuf_commit(void* cb) {
    if (cb == NULL) {
        set_err("qs_cmdbuf_commit: null cb");
        return -1;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> b = (__bridge id<MTLCommandBuffer>)cb;
        [b commit];
        return 0;
    }
}

QS_HIDDEN int qs_cmdbuf_wait(void* cb, double* out_gpu_start_s, double* out_gpu_end_s) {
    if (out_gpu_start_s != NULL) *out_gpu_start_s = 0.0;
    if (out_gpu_end_s != NULL) *out_gpu_end_s = 0.0;
    if (cb == NULL) {
        set_err("qs_cmdbuf_wait: null cb");
        return -1;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> b = (id<MTLCommandBuffer>)CFBridgingRelease(cb);
        [b waitUntilCompleted];
        if (out_gpu_start_s != NULL) *out_gpu_start_s = b.GPUStartTime;
        if (out_gpu_end_s != NULL) *out_gpu_end_s = b.GPUEndTime;
        if (b.status != MTLCommandBufferStatusCompleted) {
            set_err_ns("Metal command buffer failed", b.error);
            return -1;
        }
        return 0;
    }
}

QS_HIDDEN int qs_cmdbuf_commit_and_wait(void* cb, double* out_gpu_start_s, double* out_gpu_end_s) {
    if (qs_cmdbuf_commit(cb) != 0) {
        qs_cmdbuf_release(cb);
        return -1;
    }
    return qs_cmdbuf_wait(cb, out_gpu_start_s, out_gpu_end_s);
}

QS_HIDDEN void qs_cmdbuf_release(void* cb) {
    if (cb == NULL) return;
    @autoreleasepool {
        id<MTLCommandBuffer> b = (id<MTLCommandBuffer>)CFBridgingRelease(cb);
        (void)b;
    }
}
