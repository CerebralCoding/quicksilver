// Objective-C ARC Metal GPU probe helper for `quickdevice`.
// - Hidden symbol visibility (safe inside shared/static libraries).
// - Drains its own @autoreleasepool on every call.
// - Never executes at load time; only called when `qd_metal_probe()` is invoked.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "qd_metal.h"

#include <stdio.h>
#include <string.h>

static uint32_t qd_detect_language_version(void) {
    if (@available(macOS 27, *)) {
        return (4u << 16) | 1u;
    }
    if (@available(macOS 26, *)) {
        return (4u << 16);
    }
    if (@available(macOS 15, *)) {
        return (3u << 16) | 2u;
    }
    if (@available(macOS 14, *)) {
        return (3u << 16) | 1u;
    }
    return (3u << 16);
}

static uint32_t qd_detect_apple_family(id<MTLDevice> dev, const char* name) {
    // MTLGPUFamilyApple10 == 1010, Apple9 == 1009, Apple8 == 1008, Apple7 == 1007.
    // Using numeric casts ensures compilation across macOS 14/15/26 SDKs.
    if ([dev supportsFamily:(MTLGPUFamily)1010] || (name != NULL && strstr(name, "M5") != NULL)) {
        return 10u;
    }
    if ([dev supportsFamily:(MTLGPUFamily)1009] ||
        (name != NULL && (strstr(name, "M4") != NULL || strstr(name, "M3") != NULL))) {
        return 9u;
    }
    if ([dev supportsFamily:(MTLGPUFamily)1008] || (name != NULL && strstr(name, "M2") != NULL)) {
        return 8u;
    }
    if ([dev supportsFamily:(MTLGPUFamily)1007] || (name != NULL && strstr(name, "M1") != NULL)) {
        return 7u;
    }
    return 0u;
}

QD_HIDDEN int qd_metal_probe(QdMetalInfo* out_info) {
    if (out_info == NULL) {
        return -1;
    }
    memset(out_info, 0, sizeof(*out_info));
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            return -1;
        }
        const char* nm = (dev.name != nil && dev.name.UTF8String != NULL)
                             ? dev.name.UTF8String
                             : "Apple GPU";
        snprintf(out_info->name, sizeof(out_info->name), "%s", nm);
        out_info->max_buffer_length = (uint64_t)dev.maxBufferLength;
        out_info->recommended_working_set_size = (uint64_t)dev.recommendedMaxWorkingSetSize;
        out_info->max_threadgroup_memory_length = (uint32_t)dev.maxThreadgroupMemoryLength;
        out_info->max_threads_per_threadgroup = (uint32_t)dev.maxThreadsPerThreadgroup.width;
        out_info->language_version = qd_detect_language_version();
        out_info->apple_family = qd_detect_apple_family(dev, nm);
        out_info->has_unified_memory = dev.hasUnifiedMemory ? 1u : 0u;
        out_info->supports_metal4 = (out_info->language_version >= (4u << 16)) ? 1u : 0u;
        out_info->supports_nax = (out_info->supports_metal4 != 0u && [dev supportsFamily:(MTLGPUFamily)1010]) ? 1u : 0u;
        out_info->supports_bfloat = (out_info->apple_family >= 9u) ? 1u : 0u;
        return 0;
    }
}
