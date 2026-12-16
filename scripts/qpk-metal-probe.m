// Run the installed MLX-Serve body with a minimal Metal calling convention.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint16_t bits(_Float16 value) {
    uint16_t raw;
    memcpy(&raw, &value, sizeof raw);
    return raw;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 2) return 2;
        id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
        if (!gpu) { fprintf(stderr, "Metal device unavailable\n"); return 1; }
        NSError *error = nil;
        NSString *body = [NSString stringWithContentsOfFile:@(argv[1])
                                                  encoding:NSUTF8StringEncoding error:&error];
        if (!body) { NSLog(@"%@", error); return 1; }
        NSString *source = [NSString stringWithFormat:
            @"#include <metal_stdlib>\nusing namespace metal;\nusing T = half;\n"
             "kernel void probe(device const T *gate [[buffer(0)]],"
             "device const T *up [[buffer(1)]], device const T *sigtab [[buffer(2)]],"
             "device T *y [[buffer(3)]], constant uint &N_size [[buffer(4)]],"
             "uint3 thread_position_in_grid [[thread_position_in_grid]]) {\n%@\n}", body];
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        id<MTLLibrary> lib = [gpu newLibraryWithSource:source options:options error:&error];
        if (!lib) { NSLog(@"%@", error); return 1; }
        id<MTLFunction> fn = [lib newFunctionWithName:@"probe"];
        id<MTLComputePipelineState> pipeline = [gpu newComputePipelineStateWithFunction:fn error:&error];
        if (!pipeline) { NSLog(@"%@", error); return 1; }

        // Leave 13 guard elements beyond the logical end of the grid.
        const uint32_t n = 2035;
        const size_t capacity = 2048;
        id<MTLBuffer> buffers[4];
        for (int i = 0; i < 4; ++i) {
            size_t count = i == 2 ? 65536 : capacity;
            buffers[i] = [gpu newBufferWithLength:count*sizeof(_Float16)
                                          options:MTLResourceStorageModeShared];
            if (!buffers[i]) return 1;
        }
        _Float16 *gate = buffers[0].contents, *up = buffers[1].contents;
        _Float16 *table = buffers[2].contents, *out = buffers[3].contents;
        for (int i = 0; i < capacity; ++i) {
            gate[i] = ((i*29)%257 - 128)/32.0f;
            up[i] = ((i*17)%211 - 105)/16.0f;
            table[bits(gate[i])] = 1.0/(1.0+exp(-(double)gate[i]));
            out[i] = -999;
        }
        id<MTLCommandQueue> queue = [gpu newCommandQueue];
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pipeline];
        for (int i = 0; i < 4; ++i) [enc setBuffer:buffers[i] offset:0 atIndex:i];
        [enc setBytes:&n length:sizeof n atIndex:4];
        [enc dispatchThreads:MTLSizeMake(capacity,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@", cmd.error); return 1; }
        unsigned sensitive = 0;
        for (unsigned i = 0; i < capacity; ++i) {
            _Float16 expected = -999;
            if (i < n) {
                float sig = table[bits(gate[i])];
                _Float16 activation = (float)gate[i]*sig;
                expected = (float)activation*up[i];
                _Float16 other = (float)up[i]*sig;
                sensitive += bits(expected) != bits((float)gate[i]*other);
            }
            if (bits(expected) != bits(out[i])) {
                fprintf(stderr, "Mismatch at %u expected %04x got %04x\n", i, bits(expected), bits(out[i]));
                return 1;
            }
        }
        if (!sensitive) return 1;
        printf("PASS %s SwiGLU %u exact half results, %u order-sensitive, %zu guards\n",
               gpu.name.UTF8String, n, sensitive, capacity-n);
    }
    return 0;
}
