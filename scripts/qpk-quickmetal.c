// Run a complete dispatch through the installed QuickMetal plugin ABI.
#include "quicksilver_backend.h"
#include <assert.h>
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    assert(argc == 2);
    void *handle = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!handle) { fprintf(stderr, "%s\n", dlerror()); return 1; }
    QsBackendPluginInitFn init = (QsBackendPluginInitFn)dlsym(handle, "qs_backend_plugin_init");
    const QsBackendVTable *v;
    uint32_t abi;
    assert(init && !init(&v, &abi));
    assert(abi == QS_BACKEND_ABI_VERSION && v->struct_size == sizeof(*v));
    assert(v->kind == QS_BACKEND_METAL && !strcmp(v->name, "quickmetal"));
    QsBackendDeviceInfo info;
    void *dev, *stream, *cmd, *encoder;
    assert(!v->device_init_default(&info, &dev));
    assert(!v->stream_create(dev, &stream));
    const char source[] =
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void transform(device float *x [[buffer(0)]],"
        "constant uint &n [[buffer(1)]], uint i [[thread_position_in_grid]]) {"
        "if(i<n) x[i]=x[i]*2.0f-3.0f; }";
    QsBackendCompiledKernel kernel;
    assert(!v->kernel_compile(dev, QS_LANG_MSL, source, strlen(source), "transform", 0, &kernel));
    QsBackendRawBuffer b;
    float input[1024], output[1024];
    const uint32_t n = 1017;
    for (int i=0; i<1024; i++) input[i] = (i-512)*0.25f;
    assert(!v->buffer_alloc(dev, sizeof input, QS_MEM_UNIFIED_SHARED, &b));
    assert(!v->copy_h2d(stream, b.raw, 0, (const uint8_t *)input, sizeof input));
    assert(!v->cmd_begin(stream, 0, &cmd));
    assert(!v->cmd_begin_compute(cmd, &encoder));
    v->enc_set_kernel(encoder, kernel.raw);
    v->enc_set_buffer(encoder, b.raw, 0, 0);
    v->enc_set_bytes(encoder, &n, sizeof n, 1);
    v->enc_launch_blocks(encoder, 8, 1, 1, 128, 1, 1);
    v->enc_end(encoder);
    QsBackendTiming timing;
    assert(!v->cmd_commit_and_wait(cmd, &timing));
    assert(!v->copy_d2h(stream, (uint8_t *)output, sizeof output, b.raw, 0));
    for (unsigned i=0; i<1024; i++)
        assert(output[i] == (i<n ? input[i]*2-3 : input[i]));
    printf("PASS %s on %s, %u results and %u guards\n", v->name, info.name, n, 1024-n);
    // Metal consumes the command in cmd_commit_and_wait.
    v->kernel_release(kernel.raw);
    v->buffer_release(b.raw);
    v->stream_release(stream);
    v->device_release(dev);
    return dlclose(handle);
}
