// Quicksilver Objective-C ARC implementation over public Apple <Metal/Metal.h>.
// - Hidden symbol visibility (safe inside plugin dylibs).
// - Every entry point drains its own @autoreleasepool (safe on worker threads).
// - Strictly lazy MTLCreateSystemDefaultDevice() (never runs at load / headless CI).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <CommonCrypto/CommonDigest.h>
#include <dispatch/dispatch.h>
#include <unistd.h>
#include <stdlib.h>
#include <pthread.h>
#include <time.h>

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

QS_HIDDEN int qs_device_arch_name(void* dev, char* out_buf, size_t cap) {
    if (dev == NULL || out_buf == NULL || cap == 0) {
        set_err("qs_device_arch_name: invalid argument");
        return -1;
    }
    @autoreleasepool {
        id<MTLDevice> d = (__bridge id<MTLDevice>)dev;
        const char* nm = (d.name != nil && d.name.UTF8String != NULL) ? d.name.UTF8String : "";
        const char* arch = "applegpu_unknown";
        // Match turbonax.machine() keys:
        // - M5 / M5 Max / M5 Ultra or Apple10 -> "applegpu_g17d"
        // - M4 -> "applegpu_g16g", M3 -> "applegpu_g15g", M2 -> "applegpu_g14g", M1 -> "applegpu_g13g"
        // Note: MTLGPUFamilyApple10 == 1010 (cast avoids compile failures on older macOS SDKs).
        if (strstr(nm, "M5") != NULL || [d supportsFamily:(MTLGPUFamily)1010]) {
            arch = "applegpu_g17d";
        } else if (strstr(nm, "M4") != NULL) {
            arch = "applegpu_g16g";
        } else if (strstr(nm, "M3") != NULL) {
            arch = "applegpu_g15g";
        } else if (strstr(nm, "M2") != NULL) {
            arch = "applegpu_g14g";
        } else if (strstr(nm, "M1") != NULL) {
            arch = "applegpu_g13g";
        } else if ([d supportsFamily:MTLGPUFamilyApple9]) {
            arch = "applegpu_g16g";
        } else if ([d supportsFamily:MTLGPUFamilyApple8]) {
            arch = "applegpu_g14g";
        } else if ([d supportsFamily:MTLGPUFamilyApple7]) {
            arch = "applegpu_g13g";
        }
        int n = snprintf(out_buf, cap, "%s", arch);
        if (n < 0) {
            out_buf[0] = '\0';
            set_err("qs_device_arch_name: snprintf failed");
            return -1;
        }
        size_t written = (size_t)n < cap ? (size_t)n : (cap - 1);
        return (int)written;
    }
}

typedef struct QsQueueState {
    void* queue;         // retained id<MTLCommandQueue>
    void* rset;          // retained id<MTLResidencySet> (macOS 15+, NULL otherwise)
    void* refresh_queue; // retained dispatch_queue_t (serial residency refresh queue)
    void* refresh_timer; // retained dispatch_source_t (1000 ms periodic requestResidency)
    pthread_mutex_t mu;
    int dirty;
    int stop_refresh;
    int owns_rset;       // 1 = primary queue (calls endResidency on release), 0 = secondary sharing primary's rset
} QsQueueState;

static long resolve_residency_refresh_ms(void) {
    const char* s = getenv("QUICKSILVER_RESIDENCY_REFRESH_MS");
    if (s == NULL || s[0] == '\0') {
        s = getenv("MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS");
    }
    if (s == NULL || s[0] == '\0') return 1000;
    char* end = NULL;
    long v = strtol(s, &end, 10);
    if (end == s) return 1000;
    if (v <= 0) return 0;
    return v > 86400000L ? 86400000L : v;
}

QS_HIDDEN void* qs_queue_create(void* dev) {
    if (dev == NULL) {
        set_err("qs_queue_create: null device");
        return NULL;
    }
    @autoreleasepool {
        id<MTLDevice> d = (__bridge id<MTLDevice>)dev;
        id<MTLCommandQueue> q = [d newCommandQueueWithMaxCommandBufferCount:2048];
        if (q == nil) q = [d newCommandQueue];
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
        st->refresh_queue = NULL;
        st->refresh_timer = NULL;
        st->dirty = 0;
        st->stop_refresh = 0;
        st->owns_rset = 1;
        // Default ON (opt-out via QUICKSILVER_RESIDENCY_SET=0). On macOS 15+/26, IOGPU
        // expires an MTLResidencySet's standing request after ~2 s of GPU idle, causing
        // a 330-650 ms kernel re-wire stall on the next 18K prefill. Mirror MLX's 1000 ms
        // periodic `[rs requestResidency]` renewal so wired weights stay resident across
        // idle gaps (configurable via QUICKSILVER_RESIDENCY_REFRESH_MS; 0 disables).
        const char* rset_env = getenv("QUICKSILVER_RESIDENCY_SET");
        int rset_enabled = (rset_env != NULL && strcmp(rset_env, "0") == 0) ? 0 : 1;
        if (rset_enabled) {
            if (@available(macOS 15, *)) {
                MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
                rdesc.initialCapacity = 4096;
                NSError* rerr = nil;
                id<MTLResidencySet> rs = [d newResidencySetWithDescriptor:rdesc error:&rerr];
                if (rs != nil) {
                    [rs requestResidency];
                    [q addResidencySet:rs];
                    st->rset = (void*)CFBridgingRetain(rs);
                    long refresh_ms = resolve_residency_refresh_ms();
                    if (refresh_ms > 0) {
                        dispatch_queue_t rq = dispatch_queue_create("ai.quicksilver.residency_refresh", DISPATCH_QUEUE_SERIAL);
                        dispatch_source_t timer = (rq != nil) ? dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, rq) : nil;
                        if (timer != nil) {
                            uint64_t interval_ns = (uint64_t)refresh_ms * NSEC_PER_MSEC;
                            uint64_t leeway_ns = 50ULL * NSEC_PER_MSEC;
                            dispatch_source_set_timer(timer, dispatch_time(DISPATCH_TIME_NOW, (int64_t)interval_ns), interval_ns, leeway_ns);
                            dispatch_source_set_event_handler(timer, ^{
                                pthread_mutex_lock(&st->mu);
                                if (!st->stop_refresh && st->rset != NULL) {
                                    if (@available(macOS 15, *)) {
                                        @autoreleasepool {
                                            id<MTLResidencySet> r = (__bridge id<MTLResidencySet>)st->rset;
                                            if (st->dirty) {
                                                [r commit];
                                                st->dirty = 0;
                                            }
                                            [r requestResidency];
                                        }
                                    }
                                }
                                pthread_mutex_unlock(&st->mu);
                            });
                            st->refresh_queue = (void*)CFBridgingRetain(rq);
                            st->refresh_timer = (void*)CFBridgingRetain(timer);
                            dispatch_resume(timer);
                        }
                    }
                }
            }
        }
        return (void*)st;
    }
}

QS_HIDDEN void* qs_queue_create_sharing_residency(void* dev, void* primary_queue) {
    if (dev == NULL) {
        set_err("qs_queue_create_sharing_residency: null device");
        return NULL;
    }
    @autoreleasepool {
        id<MTLDevice> d = (__bridge id<MTLDevice>)dev;
        id<MTLCommandQueue> q = [d newCommandQueueWithMaxCommandBufferCount:2048];
        if (q == nil) q = [d newCommandQueue];
        if (q == nil) {
            set_err("newCommandQueue returned nil");
            return NULL;
        }
        QsQueueState* st = (QsQueueState*)calloc(1, sizeof(QsQueueState));
        if (st == NULL) {
            set_err("qs_queue_create_sharing_residency: OOM");
            return NULL;
        }
        pthread_mutex_init(&st->mu, NULL);
        st->queue = (void*)CFBridgingRetain(q);
        st->rset = NULL;
        st->refresh_queue = NULL;
        st->refresh_timer = NULL;
        st->dirty = 0;
        st->stop_refresh = 0;
        st->owns_rset = 0;
        if (primary_queue != NULL) {
            if (@available(macOS 15, *)) {
                QsQueueState* pst = (QsQueueState*)primary_queue;
                pthread_mutex_lock(&pst->mu);
                if (pst->rset != NULL) {
                    id<MTLResidencySet> rs = (__bridge id<MTLResidencySet>)pst->rset;
                    [q addResidencySet:rs];
                    st->rset = (void*)CFBridgingRetain(rs);
                }
                pthread_mutex_unlock(&pst->mu);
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
                [rs requestResidency];
                st->dirty = 0;
            }
        }
        pthread_mutex_unlock(&st->mu);
    }
}

QS_HIDDEN void qs_queue_release(void* queue) {
    if (queue == NULL) return;
    QsQueueState* st = (QsQueueState*)queue;
    pthread_mutex_lock(&st->mu);
    st->stop_refresh = 1;
    pthread_mutex_unlock(&st->mu);
    @autoreleasepool {
        if (st->refresh_timer != NULL) {
            dispatch_source_t timer = (dispatch_source_t)CFBridgingRelease(st->refresh_timer);
            st->refresh_timer = NULL;
            dispatch_source_cancel(timer);
            if (st->refresh_queue != NULL) {
                dispatch_queue_t rq = (dispatch_queue_t)CFBridgingRelease(st->refresh_queue);
                st->refresh_queue = NULL;
                // Drain any in-flight refresh handler before tearing down rset / mutex.
                dispatch_sync(rq, ^{});
                (void)rq;
            }
            (void)timer;
        } else if (st->refresh_queue != NULL) {
            dispatch_queue_t rq = (dispatch_queue_t)CFBridgingRelease(st->refresh_queue);
            st->refresh_queue = NULL;
            (void)rq;
        }
        id<MTLCommandQueue> q = (id<MTLCommandQueue>)CFBridgingRelease(st->queue);
        if (st->rset != NULL) {
            if (@available(macOS 15, *)) {
                id<MTLResidencySet> rs = (id<MTLResidencySet>)CFBridgingRelease(st->rset);
                [q removeResidencySet:rs];
                if (st->owns_rset) {
                    [rs endResidency];
                }
            }
        }
        (void)q;
    }
    pthread_mutex_destroy(&st->mu);
    free(st);
}

static MTLResourceOptions resolve_buffer_options(void) {
    static dispatch_once_t once;
    static MTLResourceOptions g_opts = MTLResourceStorageModeShared;
    dispatch_once(&once, ^{
        const char* env = getenv("QUICKSILVER_UNTRACKED");
        if (env != NULL && (strcmp(env, "1") == 0 || strcmp(env, "true") == 0 || strcmp(env, "on") == 0)) {
            g_opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        }
    });
    return g_opts;
}

QS_HIDDEN void* qs_buffer_alloc(void* dev, size_t length) {
    if (dev == NULL) {
        set_err("qs_buffer_alloc: null device");
        return NULL;
    }
    if (length == 0) length = 16;
    @autoreleasepool {
        id<MTLDevice> d = (__bridge id<MTLDevice>)dev;
        id<MTLBuffer> b = [d newBufferWithLength:(NSUInteger)length options:resolve_buffer_options()];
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
                                              options:resolve_buffer_options()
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

QS_HIDDEN void qs_buffer_purge(void* buf) {
    if (buf == NULL) return;
    @autoreleasepool {
        id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
        [b setPurgeableState:MTLPurgeableStateEmpty];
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
    // Disk MTLBinaryArchive PSO caching is opt-in (QUICKSILVER_PSO_CACHE=1):
    // AOT precompiled .metallib archives are embedded for static shaders, macOS
    // already caches compiled PSOs, and runtime MSL front-end (`newLibraryWithSource`)
    // dominates cold custom-kernel launch (verified neutral on Apple10/M5 Ultra).
    const char* enable = getenv("QUICKSILVER_PSO_CACHE");
    if (enable == NULL || strcmp(enable, "1") != 0) return nil;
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
    uint8_t is_precompiled,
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
    CC_SHA256_Update(&ctx, &is_precompiled, sizeof(is_precompiled));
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

typedef struct QsPrecompiledLibEntry {
    uint8_t sha[CC_SHA256_DIGEST_LENGTH];
    uint32_t lang_ver; // 0 = language-version agnostic (Metal 3.2), else exact MTLLanguageVersion required
    int32_t math_mode;
    const void* bytes;
    size_t len;
} QsPrecompiledLibEntry;

#define QS_PRECOMPILED_LIB_CAP 128
static pthread_mutex_t g_precompiled_mu = PTHREAD_MUTEX_INITIALIZER;
static QsPrecompiledLibEntry g_precompiled_libs[QS_PRECOMPILED_LIB_CAP];
static int g_precompiled_lib_count = 0;

QS_HIDDEN int qs_library_register_precompiled(
    const uint8_t source_sha256[32],
    uint32_t lang_ver,
    int math_mode,
    const void* metallib_bytes,
    size_t metallib_len) {
    if (source_sha256 == NULL || metallib_bytes == NULL || metallib_len == 0) {
        set_err("qs_library_register_precompiled: invalid argument");
        return -1;
    }
    pthread_mutex_lock(&g_precompiled_mu);
    for (int i = 0; i < g_precompiled_lib_count; ++i) {
        if (g_precompiled_libs[i].lang_ver == lang_ver &&
            g_precompiled_libs[i].math_mode == (int32_t)math_mode &&
            memcmp(g_precompiled_libs[i].sha, source_sha256, CC_SHA256_DIGEST_LENGTH) == 0) {
            g_precompiled_libs[i].bytes = metallib_bytes;
            g_precompiled_libs[i].len = metallib_len;
            pthread_mutex_unlock(&g_precompiled_mu);
            return 0;
        }
    }
    if (g_precompiled_lib_count >= QS_PRECOMPILED_LIB_CAP) {
        pthread_mutex_unlock(&g_precompiled_mu);
        set_err("qs_library_register_precompiled: registry full");
        return -1;
    }
    QsPrecompiledLibEntry* e = &g_precompiled_libs[g_precompiled_lib_count++];
    memcpy(e->sha, source_sha256, CC_SHA256_DIGEST_LENGTH);
    e->lang_ver = lang_ver;
    e->math_mode = (int32_t)math_mode;
    e->bytes = metallib_bytes;
    e->len = metallib_len;
    pthread_mutex_unlock(&g_precompiled_mu);
    return 0;
}

QS_HIDDEN int qs_library_precompiled_count(void) {
    pthread_mutex_lock(&g_precompiled_mu);
    int n = g_precompiled_lib_count;
    pthread_mutex_unlock(&g_precompiled_mu);
    return n;
}

typedef struct QsLibCacheEntry {
    uint8_t sha[CC_SHA256_DIGEST_LENGTH];
    uint32_t lang_ver;
    int32_t math_mode;
    uint8_t is_precompiled;
    void* dev;
    void* lib; // retained id<MTLLibrary>
} QsLibCacheEntry;

#define QS_LIB_CACHE_CAP 2048
static pthread_mutex_t g_lib_cache_mu = PTHREAD_MUTEX_INITIALIZER;
static QsLibCacheEntry g_lib_cache[QS_LIB_CACHE_CAP];
static int g_lib_cache_count = 0;

static id<MTLLibrary> compile_library_from_source(
    id<MTLDevice> d,
    MTLLanguageVersion lang_ver,
    int math_mode,
    const char* source,
    size_t source_len,
    NSError** out_err) {
    NSString* src = [[NSString alloc] initWithBytes:source length:source_len encoding:NSUTF8StringEncoding];
    if (src == nil) {
        set_err("qs_pipeline_compile: invalid UTF-8 MSL source");
        return nil;
    }
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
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
    return [d newLibraryWithSource:src options:opts error:out_err];
}

static void lib_cache_put(
    void* dev,
    uint32_t lang_ver,
    int32_t math_mode,
    const uint8_t src_sha[CC_SHA256_DIGEST_LENGTH],
    id<MTLLibrary> lib,
    uint8_t is_precompiled,
    int replace_existing) {
    pthread_mutex_lock(&g_lib_cache_mu);
    for (int i = 0; i < g_lib_cache_count; ++i) {
        if (g_lib_cache[i].dev == dev &&
            g_lib_cache[i].lang_ver == lang_ver &&
            g_lib_cache[i].math_mode == math_mode &&
            memcmp(g_lib_cache[i].sha, src_sha, CC_SHA256_DIGEST_LENGTH) == 0) {
            if (replace_existing) {
                id<MTLLibrary> old_lib = (id<MTLLibrary>)CFBridgingRelease(g_lib_cache[i].lib);
                (void)old_lib;
                g_lib_cache[i].lib = (void*)CFBridgingRetain(lib);
                g_lib_cache[i].is_precompiled = is_precompiled;
            }
            pthread_mutex_unlock(&g_lib_cache_mu);
            return;
        }
    }
    if (g_lib_cache_count < QS_LIB_CACHE_CAP) {
        QsLibCacheEntry* e = &g_lib_cache[g_lib_cache_count++];
        memcpy(e->sha, src_sha, CC_SHA256_DIGEST_LENGTH);
        e->lang_ver = lang_ver;
        e->math_mode = math_mode;
        e->is_precompiled = is_precompiled;
        e->dev = dev;
        e->lib = (void*)CFBridgingRetain(lib);
    }
    pthread_mutex_unlock(&g_lib_cache_mu);
}

static void compute_source_sha256(const char* source, size_t source_len, uint8_t out_digest[CC_SHA256_DIGEST_LENGTH]) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    const uint8_t* p = (const uint8_t*)source;
    size_t rem = source_len;
    while (rem > 0) {
        CC_LONG chunk = (rem > 0x40000000u) ? 0x40000000u : (CC_LONG)rem;
        CC_SHA256_Update(&ctx, p, chunk);
        p += chunk;
        rem -= (size_t)chunk;
    }
    CC_SHA256_Final(out_digest, &ctx);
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
    static dispatch_once_t compile_log_once;
    static int g_compile_log_on = 0;
    dispatch_once(&compile_log_once, ^{
        const char* cl = getenv("QUICKSILVER_COMPILE_LOG");
        g_compile_log_on = (cl != NULL && cl[0] == '1') ? 1 : 0;
    });
    uint64_t t_compile_ns0 = g_compile_log_on ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0;
    @autoreleasepool {
        id<MTLDevice> d = (__bridge id<MTLDevice>)dev;
        MTLLanguageVersion lang_ver = detect_metal_version();

        uint8_t src_sha[CC_SHA256_DIGEST_LENGTH];
        compute_source_sha256(source, source_len, src_sha);

        id<MTLLibrary> lib = nil;
        int loaded_from_precompiled = 0;
        pthread_mutex_lock(&g_lib_cache_mu);
        for (int i = 0; i < g_lib_cache_count; ++i) {
            if (g_lib_cache[i].dev == dev &&
                g_lib_cache[i].lang_ver == (uint32_t)lang_ver &&
                g_lib_cache[i].math_mode == (int32_t)math_mode &&
                memcmp(g_lib_cache[i].sha, src_sha, CC_SHA256_DIGEST_LENGTH) == 0) {
                lib = (__bridge id<MTLLibrary>)g_lib_cache[i].lib;
                loaded_from_precompiled = g_lib_cache[i].is_precompiled ? 1 : 0;
                break;
            }
        }
        pthread_mutex_unlock(&g_lib_cache_mu);

        NSError* err = nil;
        if (lib == nil) {
            // Fast path: load AOT precompiled .metallib registered for (src_sha, math_mode)
            // BEFORE invoking runtime MSL Clang compilation (zero JIT on static shaders).
            const char* pre_env = getenv("QUICKSILVER_PRECOMPILED");
            int allow_precompiled = !(pre_env != NULL && strcmp(pre_env, "0") == 0);
            if (allow_precompiled) {
                const void* pre_bytes = NULL;
                size_t pre_len = 0;
                pthread_mutex_lock(&g_precompiled_mu);
                for (int i = 0; i < g_precompiled_lib_count; ++i) {
                    if ((g_precompiled_libs[i].lang_ver == 0u ||
                         g_precompiled_libs[i].lang_ver == (uint32_t)lang_ver) &&
                        g_precompiled_libs[i].math_mode == (int32_t)math_mode &&
                        memcmp(g_precompiled_libs[i].sha, src_sha, CC_SHA256_DIGEST_LENGTH) == 0) {
                        pre_bytes = g_precompiled_libs[i].bytes;
                        pre_len = g_precompiled_libs[i].len;
                        break;
                    }
                }
                pthread_mutex_unlock(&g_precompiled_mu);
                if (pre_bytes != NULL && pre_len > 0) {
                    dispatch_data_t ddata = dispatch_data_create(
                        pre_bytes, pre_len, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
                    if (ddata != nil) {
                        NSError* pre_err = nil;
                        lib = [d newLibraryWithData:ddata error:&pre_err];
                        if (lib != nil) {
                            loaded_from_precompiled = 1;
                        }
                    }
                }
            }

            if (lib == nil) {
                set_err(NULL);
                lib = compile_library_from_source(d, lang_ver, math_mode, source, source_len, &err);
                if (lib == nil) {
                    if (g_qs_err[0] == '\0' || err != nil) {
                        set_err_ns("MSL compile failed", err);
                    }
                    return NULL;
                }
            }
            lib_cache_put(dev, (uint32_t)lang_ver, (int32_t)math_mode, src_sha, lib, (uint8_t)loaded_from_precompiled, 0);
        }

        NSString* ns_fn = [NSString stringWithUTF8String:fn_name];
        if (ns_fn == nil) {
            set_err("qs_pipeline_compile: invalid UTF-8 function name");
            return NULL;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:ns_fn];
        if (fn == nil && loaded_from_precompiled) {
            // Graceful degradation if a precompiled .metallib lacks a function gated on a newer
            // Metal version: recompile from source and replace the cache entry.
            err = nil;
            set_err(NULL);
            id<MTLLibrary> src_lib = compile_library_from_source(d, lang_ver, math_mode, source, source_len, &err);
            if (src_lib != nil) {
                lib = src_lib;
                loaded_from_precompiled = 0;
                lib_cache_put(dev, (uint32_t)lang_ver, (int32_t)math_mode, src_sha, lib, 0, 1);
                fn = [lib newFunctionWithName:ns_fn];
            } else {
                if (g_qs_err[0] == '\0' || err != nil) {
                    set_err_ns("MSL compile failed", err);
                }
                return NULL;
            }
        }
        if (fn == nil) {
            snprintf(g_qs_err, sizeof(g_qs_err), "MSL function '%s' not found in compiled library", fn_name);
            return NULL;
        }

        id<MTLComputePipelineState> pso = nil;
        NSString* cache_dir = resolve_pso_cache_dir();
        NSString* archive_path = nil;
        if (cache_dir != nil) {
            NSString* key = compute_pso_cache_key(
                d, lang_ver, math_mode, (uint8_t)(loaded_from_precompiled ? 1 : 0), fn_name, source, source_len);
            archive_path = [cache_dir stringByAppendingPathComponent:[NSString stringWithFormat:@"%@.mtlbarchive", key]];
            if ([[NSFileManager defaultManager] fileExistsAtPath:archive_path]) {
                MTLBinaryArchiveDescriptor* bdesc = [[MTLBinaryArchiveDescriptor alloc] init];
                bdesc.url = [NSURL fileURLWithPath:archive_path];
                NSError* berr = nil;
                id<MTLBinaryArchive> bin = [d newBinaryArchiveWithDescriptor:bdesc error:&berr];
                if (bin != nil) {
                    MTLComputePipelineDescriptor* pdesc = [[MTLComputePipelineDescriptor alloc] init];
                    pdesc.label = ns_fn;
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
            pdesc.label = ns_fn;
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
        if (g_compile_log_on) {
            double ms = (double)(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t_compile_ns0) / 1e6;
            if (ms >= 1.0) {
                fprintf(stderr, "[qs-compile] fn=%s pre=%d len=%zu ms=%.2f\n", fn_name, loaded_from_precompiled, source_len, ms);
            }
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

static dispatch_queue_t g_event_notify_queue = nil;
static MTLSharedEventListener* g_event_notify_listener = nil;

static MTLSharedEventListener* get_event_notify_listener(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        g_event_notify_queue = dispatch_queue_create("ai.quicksilver.event_notify", DISPATCH_QUEUE_SERIAL);
        if (g_event_notify_queue != nil) {
            g_event_notify_listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:g_event_notify_queue];
        }
    });
    return g_event_notify_listener;
}

QS_HIDDEN int qs_shared_event_notify(void* ev, uint64_t value, QsEventNotifyFn fn, void* ctx) {
    if (ev == NULL || fn == NULL) {
        set_err("qs_shared_event_notify: null argument");
        return -1;
    }
    @autoreleasepool {
        MTLSharedEventListener* listener = get_event_notify_listener();
        if (listener == nil) {
            set_err("qs_shared_event_notify: listener init failed");
            return -1;
        }
        id<MTLSharedEvent> e = (__bridge id<MTLSharedEvent>)ev;
        [e notifyListener:listener
                  atValue:value
                    block:^(id<MTLSharedEvent> _Nonnull sharedEvent, uint64_t signaledValue) {
                        (void)sharedEvent;
                        (void)signaledValue;
                        @autoreleasepool {
                            fn(ctx);
                        }
                    }];
        return 0;
    }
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

QS_HIDDEN int qs_cmdbuf_blit_copy(
    void* cb,
    void* src_buf,
    size_t src_off,
    void* dst_buf,
    size_t dst_off,
    size_t len) {
    if (cb == NULL || src_buf == NULL || dst_buf == NULL) {
        set_err("qs_cmdbuf_blit_copy: null argument");
        return -1;
    }
    if (len == 0) return 0;
    @autoreleasepool {
        id<MTLCommandBuffer> b = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> src = (__bridge id<MTLBuffer>)src_buf;
        id<MTLBuffer> dst = (__bridge id<MTLBuffer>)dst_buf;
        size_t src_len = (size_t)[src length];
        size_t dst_len = (size_t)[dst length];
        if (src_off > src_len || len > src_len - src_off ||
            dst_off > dst_len || len > dst_len - dst_off) {
            set_err("qs_cmdbuf_blit_copy: out-of-bounds offset or length");
            return -1;
        }
        id<MTLBlitCommandEncoder> blit = [b blitCommandEncoder];
        if (blit == nil) {
            set_err("qs_cmdbuf_blit_copy: blitCommandEncoder returned nil");
            return -1;
        }
        [blit copyFromBuffer:src
                sourceOffset:(NSUInteger)src_off
                    toBuffer:dst
           destinationOffset:(NSUInteger)dst_off
                        size:(NSUInteger)len];
        [blit endEncoding];
        return 0;
    }
}

QS_HIDDEN int qs_cmdbuf_blit_fill(
    void* cb,
    void* dst_buf,
    size_t dst_off,
    size_t len,
    uint8_t value) {
    if (cb == NULL || dst_buf == NULL) {
        set_err("qs_cmdbuf_blit_fill: null argument");
        return -1;
    }
    if (len == 0) return 0;
    @autoreleasepool {
        id<MTLCommandBuffer> b = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> dst = (__bridge id<MTLBuffer>)dst_buf;
        size_t dst_len = (size_t)[dst length];
        if (dst_off > dst_len || len > dst_len - dst_off) {
            set_err("qs_cmdbuf_blit_fill: out-of-bounds offset or length");
            return -1;
        }
        id<MTLBlitCommandEncoder> blit = [b blitCommandEncoder];
        if (blit == nil) {
            set_err("qs_cmdbuf_blit_fill: blitCommandEncoder returned nil");
            return -1;
        }
        [blit fillBuffer:dst range:NSMakeRange((NSUInteger)dst_off, (NSUInteger)len) value:value];
        [blit endEncoding];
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

QS_HIDDEN void qs_encoder_set_buffers(void* enc, void* const* bufs, const size_t* offsets, uint32_t start_index, uint32_t count) {
    _Static_assert(sizeof(NSUInteger) == sizeof(size_t), "NSUInteger and size_t must match");
    if (count == 0u || start_index >= 31u || count > 31u - start_index) return;
    id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    id<MTLBuffer> __unsafe_unretained tmp[31];
    for (uint32_t i = 0u; i < count; ++i) {
        tmp[i] = (__bridge id<MTLBuffer>)bufs[i];
    }
    [e setBuffers:tmp
          offsets:(const NSUInteger*)offsets
        withRange:NSMakeRange((NSUInteger)start_index, (NSUInteger)count)];
}

QS_HIDDEN int qs_encoder_replay_batch(
    void* enc,
    const QsMetalReplayCmd* cmds,
    uint32_t n_cmds,
    const QsMetalReplayBind* binds,
    uint32_t n_binds,
    const uint8_t* bytes_pool,
    size_t bytes_pool_len,
    const QsMetalPatchTensor* patches,
    uint32_t n_patches,
    uint8_t barrier_mode) {
    _Static_assert(sizeof(NSUInteger) == sizeof(size_t), "NSUInteger and size_t must match");
    _Static_assert(sizeof(QsMetalReplayCmd) == 56, "QsMetalReplayCmd size must match Zig hal.ReplayCmd");
    _Static_assert(offsetof(QsMetalReplayCmd, pso) == 0, "ReplayCmd.pso offset");
    _Static_assert(offsetof(QsMetalReplayCmd, binding_start) == 8, "ReplayCmd.binding_start offset");
    _Static_assert(offsetof(QsMetalReplayCmd, binding_count) == 12, "ReplayCmd.binding_count offset");
    _Static_assert(offsetof(QsMetalReplayCmd, barrier_before) == 13, "ReplayCmd.barrier_before offset");
    _Static_assert(offsetof(QsMetalReplayCmd, use_threadgroups) == 14, "ReplayCmd.use_threadgroups offset");
    _Static_assert(offsetof(QsMetalReplayCmd, grid) == 16, "ReplayCmd.grid offset");
    _Static_assert(offsetof(QsMetalReplayCmd, tg) == 28, "ReplayCmd.tg offset");
    _Static_assert(offsetof(QsMetalReplayCmd, tgmem_len) == 40, "ReplayCmd.tgmem_len offset");
    _Static_assert(offsetof(QsMetalReplayCmd, tgmem_idx) == 48, "ReplayCmd.tgmem_idx offset");
    _Static_assert(sizeof(QsMetalReplayBind) == 24, "QsMetalReplayBind size must match Zig hal.ReplayBind");
    _Static_assert(offsetof(QsMetalReplayBind, mtl_buf) == 0, "ReplayBind.mtl_buf offset");
    _Static_assert(offsetof(QsMetalReplayBind, offset_or_len) == 8, "ReplayBind.offset_or_len offset");
    _Static_assert(offsetof(QsMetalReplayBind, bytes_pool_off) == 16, "ReplayBind.bytes_pool_off offset");
    _Static_assert(offsetof(QsMetalReplayBind, patch_id) == 20, "ReplayBind.patch_id offset");
    _Static_assert(offsetof(QsMetalReplayBind, slot) == 22, "ReplayBind.slot offset");
    _Static_assert(offsetof(QsMetalReplayBind, kind) == 23, "ReplayBind.kind offset");
    _Static_assert(sizeof(QsMetalPatchTensor) == 16, "QsMetalPatchTensor size must match Zig hal.ReplayPatchTensor");
    _Static_assert(offsetof(QsMetalPatchTensor, mtl_buf) == 0, "PatchTensor.mtl_buf offset");
    _Static_assert(offsetof(QsMetalPatchTensor, byte_offset) == 8, "PatchTensor.byte_offset offset");
    if (barrier_mode > 2u) return -3;
    if (n_cmds == 0u) return 0;
    if (enc == NULL || cmds == NULL) return -1;
    if (n_binds > 0u && binds == NULL) return -1;
    if (n_patches > 0u && patches == NULL) return -1;

    __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    __unsafe_unretained Class cls = object_getClass(e);
    if (cls == Nil) return -1;
    const void* cls_key = (__bridge const void*)cls;

    typedef void (*QsBarrierImp)(__unsafe_unretained id, SEL, MTLBarrierScope);
    typedef void (*QsSetPsoImp)(__unsafe_unretained id, SEL, __unsafe_unretained id);
    typedef void (*QsSetTgMemImp)(__unsafe_unretained id, SEL, NSUInteger, NSUInteger);
    typedef void (*QsSetBufImp)(__unsafe_unretained id, SEL, __unsafe_unretained id, NSUInteger, NSUInteger);
    typedef void (*QsSetBufsImp)(__unsafe_unretained id, SEL, const __unsafe_unretained id*, const NSUInteger*, NSRange);
    typedef void (*QsSetBytesImp)(__unsafe_unretained id, SEL, const void*, NSUInteger, NSUInteger);
    typedef void (*QsDispatchImp)(__unsafe_unretained id, SEL, MTLSize, MTLSize);

    const SEL sel_barrier = @selector(memoryBarrierWithScope:);
    const SEL sel_set_pso = @selector(setComputePipelineState:);
    const SEL sel_set_tgmem = @selector(setThreadgroupMemoryLength:atIndex:);
    const SEL sel_set_buf = @selector(setBuffer:offset:atIndex:);
    const SEL sel_set_bufs = @selector(setBuffers:offsets:withRange:);
    const SEL sel_set_bytes = @selector(setBytes:length:atIndex:);
    const SEL sel_disp_tg = @selector(dispatchThreadgroups:threadsPerThreadgroup:);
    const SEL sel_disp_th = @selector(dispatchThreads:threadsPerThreadgroup:);

    // Thread-local 1-entry IMP cache keyed on concrete encoder Class pointer (raw void*
    // for strict -fobjc-arc struct compatibility; zero locks/atomics; avoids 16 Obj-C
    // runtime method lookups per NativeGraph replay segment).
    typedef struct {
        const void* cls_key;
        QsBarrierImp fn_barrier;
        QsSetPsoImp fn_set_pso;
        QsSetTgMemImp fn_set_tgmem;
        QsSetBufImp fn_set_buf;
        QsSetBufsImp fn_set_bufs;
        QsSetBytesImp fn_set_bytes;
        QsDispatchImp fn_disp_tg;
        QsDispatchImp fn_disp_th;
    } QsReplayImpCache;
    static _Thread_local QsReplayImpCache tl_imp = {0};

    if (tl_imp.cls_key != cls_key) {
        Method m_barrier = class_getInstanceMethod(cls, sel_barrier);
        Method m_set_pso = class_getInstanceMethod(cls, sel_set_pso);
        Method m_set_tgmem = class_getInstanceMethod(cls, sel_set_tgmem);
        Method m_set_buf = class_getInstanceMethod(cls, sel_set_buf);
        Method m_set_bufs = class_getInstanceMethod(cls, sel_set_bufs);
        Method m_set_bytes = class_getInstanceMethod(cls, sel_set_bytes);
        Method m_disp_tg = class_getInstanceMethod(cls, sel_disp_tg);
        Method m_disp_th = class_getInstanceMethod(cls, sel_disp_th);

        if (m_barrier == NULL || m_set_pso == NULL || m_set_tgmem == NULL ||
            m_set_buf == NULL || m_set_bufs == NULL || m_set_bytes == NULL ||
            m_disp_tg == NULL || m_disp_th == NULL) {
            return -1;
        }

        const QsBarrierImp lb = (QsBarrierImp)method_getImplementation(m_barrier);
        const QsSetPsoImp lp = (QsSetPsoImp)method_getImplementation(m_set_pso);
        const QsSetTgMemImp lt = (QsSetTgMemImp)method_getImplementation(m_set_tgmem);
        const QsSetBufImp lbuf = (QsSetBufImp)method_getImplementation(m_set_buf);
        const QsSetBufsImp lbufs = (QsSetBufsImp)method_getImplementation(m_set_bufs);
        const QsSetBytesImp lbytes = (QsSetBytesImp)method_getImplementation(m_set_bytes);
        const QsDispatchImp ldtg = (QsDispatchImp)method_getImplementation(m_disp_tg);
        const QsDispatchImp ldth = (QsDispatchImp)method_getImplementation(m_disp_th);

        if (lb == NULL || lp == NULL || lt == NULL || lbuf == NULL ||
            lbufs == NULL || lbytes == NULL || ldtg == NULL || ldth == NULL) {
            return -1;
        }

        tl_imp.cls_key = cls_key;
        tl_imp.fn_barrier = lb;
        tl_imp.fn_set_pso = lp;
        tl_imp.fn_set_tgmem = lt;
        tl_imp.fn_set_buf = lbuf;
        tl_imp.fn_set_bufs = lbufs;
        tl_imp.fn_set_bytes = lbytes;
        tl_imp.fn_disp_tg = ldtg;
        tl_imp.fn_disp_th = ldth;
    }

    const QsBarrierImp fn_barrier = tl_imp.fn_barrier;
    const QsSetPsoImp fn_set_pso = tl_imp.fn_set_pso;
    const QsSetTgMemImp fn_set_tgmem = tl_imp.fn_set_tgmem;
    const QsSetBufImp fn_set_buf = tl_imp.fn_set_buf;
    const QsSetBufsImp fn_set_bufs = tl_imp.fn_set_bufs;
    const QsSetBytesImp fn_set_bytes = tl_imp.fn_set_bytes;
    const QsDispatchImp fn_disp_tg = tl_imp.fn_disp_tg;
    const QsDispatchImp fn_disp_th = tl_imp.fn_disp_th;

    void* last_pso = NULL;
    __unsafe_unretained id run_bufs[31];
    NSUInteger run_offs[31];

    for (uint32_t ci = 0u; ci < n_cmds; ++ci) {
        const QsMetalReplayCmd* cmd = &cmds[ci];
        if (cmd->pso == NULL) return -1;
        if (cmd->grid[0] == 0u || cmd->grid[1] == 0u || cmd->grid[2] == 0u ||
            cmd->tg[0] == 0u || cmd->tg[1] == 0u || cmd->tg[2] == 0u) {
            return -3;
        }

        int do_barrier = 0;
        if (barrier_mode == 0u) {
            do_barrier = (cmd->barrier_before != 0u);
        } else if (barrier_mode == 2u) {
            do_barrier = (ci > 0u);
        }
        if (do_barrier) {
            fn_barrier(e, sel_barrier, MTLBarrierScopeBuffers);
        }

        if (last_pso != cmd->pso) {
            __unsafe_unretained id p = (__bridge id)cmd->pso;
            fn_set_pso(e, sel_set_pso, p);
            last_pso = cmd->pso;
        }

        if (cmd->tgmem_len > 0u) {
            fn_set_tgmem(e, sel_set_tgmem, (NSUInteger)cmd->tgmem_len, (NSUInteger)cmd->tgmem_idx);
        }

        const uint64_t b_start = (uint64_t)cmd->binding_start;
        const uint64_t b_end = b_start + (uint64_t)cmd->binding_count;
        if (b_end > (uint64_t)n_binds) return -3;

        uint32_t run_start = 0u;
        uint32_t run_len = 0u;

        for (uint64_t bi = b_start; bi < b_end; ++bi) {
            const QsMetalReplayBind* b = &binds[bi];
            if (b->slot >= 31u) return -2;

            void* resolved_buf = NULL;
            size_t resolved_off = 0u;

            if (b->kind == 0u) {
                if (b->mtl_buf == NULL) return -3;
                resolved_buf = b->mtl_buf;
                resolved_off = b->offset_or_len;
            } else if (b->kind == 1u) {
                if (run_len == 1u) {
                    fn_set_buf(e, sel_set_buf, run_bufs[0], run_offs[0], (NSUInteger)run_start);
                    run_len = 0u;
                } else if (run_len > 1u) {
                    fn_set_bufs(e, sel_set_bufs, run_bufs, run_offs, NSMakeRange((NSUInteger)run_start, (NSUInteger)run_len));
                    run_len = 0u;
                }
                const size_t len = b->offset_or_len;
                const size_t off = (size_t)b->bytes_pool_off;
                if (bytes_pool == NULL || len == 0u || len > 4096u || off > bytes_pool_len || len > bytes_pool_len - off) {
                    return -3;
                }
                fn_set_bytes(e, sel_set_bytes, bytes_pool + off, (NSUInteger)len, (NSUInteger)b->slot);
                continue;
            } else if (b->kind == 2u) {
                if ((uint32_t)b->patch_id >= n_patches) return -3;
                const QsMetalPatchTensor* pt = &patches[b->patch_id];
                if (pt->mtl_buf == NULL) return -3;
                if (b->offset_or_len > SIZE_MAX - pt->byte_offset) return -3;
                resolved_buf = pt->mtl_buf;
                resolved_off = pt->byte_offset + b->offset_or_len;
            } else {
                return -3;
            }

            if (run_len > 0u && (uint32_t)b->slot == run_start + run_len && run_len < 31u) {
                run_bufs[run_len] = (__bridge id)resolved_buf;
                run_offs[run_len] = (NSUInteger)resolved_off;
                run_len += 1u;
            } else {
                if (run_len == 1u) {
                    fn_set_buf(e, sel_set_buf, run_bufs[0], run_offs[0], (NSUInteger)run_start);
                } else if (run_len > 1u) {
                    fn_set_bufs(e, sel_set_bufs, run_bufs, run_offs, NSMakeRange((NSUInteger)run_start, (NSUInteger)run_len));
                }
                run_start = (uint32_t)b->slot;
                run_bufs[0] = (__bridge id)resolved_buf;
                run_offs[0] = (NSUInteger)resolved_off;
                run_len = 1u;
            }
        }

        if (run_len == 1u) {
            fn_set_buf(e, sel_set_buf, run_bufs[0], run_offs[0], (NSUInteger)run_start);
        } else if (run_len > 1u) {
            fn_set_bufs(e, sel_set_bufs, run_bufs, run_offs, NSMakeRange((NSUInteger)run_start, (NSUInteger)run_len));
        }

        const MTLSize grid_sz = MTLSizeMake((NSUInteger)cmd->grid[0], (NSUInteger)cmd->grid[1], (NSUInteger)cmd->grid[2]);
        const MTLSize tg_sz = MTLSizeMake((NSUInteger)cmd->tg[0], (NSUInteger)cmd->tg[1], (NSUInteger)cmd->tg[2]);
        if (cmd->use_threadgroups != 0u) {
            fn_disp_tg(e, sel_disp_tg, grid_sz, tg_sz);
        } else {
            fn_disp_th(e, sel_disp_th, grid_sz, tg_sz);
        }
    }
    return 0;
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

QS_HIDDEN void* qs_fence_create(void* dev) {
    if (dev == NULL) return NULL;
    @autoreleasepool {
        id<MTLDevice> d = (__bridge id<MTLDevice>)dev;
        id<MTLFence> f = [d newFence];
        if (f == nil) return NULL;
        return (void*)CFBridgingRetain(f);
    }
}

QS_HIDDEN void qs_fence_release(void* fence) {
    if (fence == NULL) return;
    @autoreleasepool {
        id<MTLFence> f = (id<MTLFence>)CFBridgingRelease(fence);
        (void)f;
    }
}

QS_HIDDEN void qs_encoder_wait_fence(void* enc, void* fence) {
    if (enc == NULL || fence == NULL) return;
    id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    id<MTLFence> f = (__bridge id<MTLFence>)fence;
    [e waitForFence:f];
}

QS_HIDDEN void qs_encoder_update_fence(void* enc, void* fence) {
    if (enc == NULL || fence == NULL) return;
    id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    id<MTLFence> f = (__bridge id<MTLFence>)fence;
    [e updateFence:f];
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
    if (cx > 0 && cy > 0 && cz > 0 &&
        (gx % cx) == 0 && (gy % cy) == 0 && (gz % cz) == 0) {
        [e dispatchThreadgroups:MTLSizeMake(gx / cx, gy / cy, gz / cz)
          threadsPerThreadgroup:MTLSizeMake(cx, cy, cz)];
        return;
    }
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
    static dispatch_once_t spin_once;
    static int g_spin_on = 1;
    dispatch_once(&spin_once, ^{
        const char* sv = getenv("QUICKSILVER_SPIN_WAIT");
        g_spin_on = (sv != NULL && strcmp(sv, "0") == 0) ? 0 : 1;
    });
    @autoreleasepool {
        id<MTLCommandBuffer> b = (id<MTLCommandBuffer>)CFBridgingRelease(cb);
        if (g_spin_on) {
            // Keep the calling P-core awake during synchronous GPU waits so macOS does not
            // downclock the M5 Ultra memory fabric mid-prefill (~320 ms penalty on 18K prompts)
            // and avoid ~80-150 us kernel thread-wakeup latency per decode round. Capped at 2 s
            // before falling through to blocking waitUntilCompleted.
            uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            MTLCommandBufferStatus st = b.status;
            while (st >= MTLCommandBufferStatusEnqueued && st < MTLCommandBufferStatusCompleted) {
                for (int i = 0; i < 64; ++i) {
#if defined(__aarch64__) || defined(__arm64__)
                    __asm__ __volatile__("yield");
#else
                    __asm__ __volatile__("pause");
#endif
                }
                if ((clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0) >= 2000000000ULL) {
                    break;
                }
                st = b.status;
            }
        }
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
