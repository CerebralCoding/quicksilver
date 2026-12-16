// Quicksilver Public C ABI — `ext.` Extensions, Multi-Backend Selection & Dynamic Plugin Registry (`libquicksilver`).
// Drop-in `mlx_*` C ABI symbols are exported alongside `qs_ext_*` when built with `-Dexport-mlx-abi=true`.
#ifndef QUICKSILVER_EXT_H
#define QUICKSILVER_EXT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef QS_BACKEND_KIND_DEFINED
#define QS_BACKEND_KIND_DEFINED
typedef enum QsBackendKind {
    QS_BACKEND_METAL = 0,
    QS_BACKEND_CUDA = 1,
    QS_BACKEND_HIP = 2,
    QS_BACKEND_RDNA4_HSA = 3,
} QsBackendKind;
#endif

// Matches `quicksilver.DType` (`QsTensorView.dtype`, distinct from `mlx_dtype` where bfloat16 = 12).
typedef enum QsDType {
    QS_DTYPE_BOOL = 0,
    QS_DTYPE_UINT8 = 1,
    QS_DTYPE_UINT16 = 2,
    QS_DTYPE_UINT32 = 3,
    QS_DTYPE_UINT64 = 4,
    QS_DTYPE_INT8 = 5,
    QS_DTYPE_INT16 = 6,
    QS_DTYPE_INT32 = 7,
    QS_DTYPE_INT64 = 8,
    QS_DTYPE_FLOAT16 = 9,
    QS_DTYPE_FLOAT32 = 10,
    QS_DTYPE_BFLOAT16 = 11,
} QsDType;

typedef enum QsMathOrder {
    QS_MATH_ORDER_FAST_LOSSLESS = 0,
    QS_MATH_ORDER_MLX = 1,
} QsMathOrder;

#define QS_PLUGIN_ABI_VERSION 1u

#define QS_BACKEND_MASK_METAL (1u << 0)
#define QS_BACKEND_MASK_CUDA  (1u << 1)
#define QS_BACKEND_MASK_HIP   (1u << 2)
#define QS_BACKEND_MASK_RDNA4 (1u << 3)
#define QS_BACKEND_MASK_ALL   (QS_BACKEND_MASK_METAL | QS_BACKEND_MASK_CUDA | QS_BACKEND_MASK_HIP | QS_BACKEND_MASK_RDNA4)

#define QS_OP_FLAG_DETERMINISTIC  (1u << 0)
#define QS_OP_FLAG_INPLACE        (1u << 1)
#define QS_OP_FLAG_REPLAYABLE     (1u << 2)
#define QS_OP_FLAG_ALLOW_OVERRIDE (1u << 3)

// Select active backend before first op (`QS_BACKEND_METAL`, `QS_BACKEND_CUDA`, `QS_BACKEND_HIP`, `QS_BACKEND_RDNA4_HSA`).
int qs_ext_init_backend(int backend_kind);
void qs_ext_shutdown(void);
const char* qs_ext_last_error(void);

// Runtime math-order selection (`QS_MATH_ORDER_FAST_LOSSLESS = 0`, `QS_MATH_ORDER_MLX = 1`, or `-1` to restore `QUICKSILVER_MATH_ORDER` env default).
// Returns 0 on success, -1 on invalid value.
int qs_ext_set_math_order(int math_order);
int qs_ext_get_math_order(void);

// Generic SlabPool Warmbuffer: pre-allocates, page-faults, and registers Metal residency for a
// balanced slab ladder (`64 KiB .. 64 MiB`) up to `budget_bytes`. Initializes the runtime lazily
// if needed; returns total bytes warmed (or 0 on error / budget == 0).
size_t qs_mlx_prewarm_pool(size_t budget_bytes);
// Commit any pending Metal residency updates (weights, aligned slabs, warm pool) immediately.
void qs_mlx_commit_residency(void);
// Tune primary GPU stream eager CB dispatch threshold (0 restores startup/env default). Returns previous value.
uint32_t qs_mlx_set_stream_cb_dispatches(uint32_t max_dispatches);

// Static bump-pointer scratch Arena (256-byte aligned, zero per-step malloc).
void* qs_ext_arena_create(size_t capacity_bytes);
void qs_ext_arena_destroy(void* arena);
void qs_ext_arena_reset(void* arena);
size_t qs_ext_arena_used(void* arena);
size_t qs_ext_arena_high_water(void* arena);

// Zero-allocation ReplayGraph (records all dispatches inside an active session and replays in <0.1 ms).
void* qs_ext_graph_create(void);
void qs_ext_graph_destroy(void* graph);
size_t qs_ext_graph_cmd_count(void* graph);

// ── Dynamic Plugin & Custom Op Registry (`quicksilver.ext.PluginRegistry`) ───

typedef struct QsTensorView {
    void* mtl_buf;
    size_t byte_offset;
    uint8_t* host_ptr;
    const void* inline_ptr;
    int32_t shape[8];
    int64_t strides[8];
    uint8_t ndim;
    uint8_t dtype;
    uint8_t _pad[6];
} QsTensorView;

typedef struct QsPluginInfo {
    uint32_t abi_version;
    uint32_t supported_backends_mask;
    const char* name;
    const char* version;
    const char* vendor;
} QsPluginInfo;

struct QsOpContext;
struct QsHostApi;

typedef int (*QsOpInvokeFn)(struct QsOpContext* ctx, void* userdata);
typedef void (*QsOpDeinitFn)(void* userdata);

typedef struct QsOpDesc {
    uint32_t abi_version;
    uint32_t backends_mask;
    uint32_t min_inputs;
    uint32_t max_inputs;
    uint32_t num_outputs;
    uint32_t flags;
    const char* name;
    void* userdata;
    QsOpInvokeFn invoke;
    QsOpDeinitFn deinit;
} QsOpDesc;

typedef struct QsHostApi {
    uint32_t abi_version;
    void* registry;
    int (*register_op)(void* registry, const QsOpDesc* desc);
    int (*unregister_op)(void* registry, const char* name);
    bool (*has_op)(void* registry, const char* name);
    int (*invoke_op)(void* registry, const char* name, struct QsOpContext* ctx);
} QsHostApi;

typedef struct QsOpContext {
    uint32_t abi_version;
    int32_t backend_kind;
    void* device_raw;
    void* encoder_raw;
    void* arena_raw;
    void* replay_graph_raw;
    const QsTensorView* inputs;
    size_t num_inputs;
    QsTensorView* outputs;
    size_t num_outputs;
    const void* params_ptr;
    size_t params_len;
    const QsHostApi* host;
} QsOpContext;

// Entry symbols implemented by external `.dylib` / `.so` plugins loaded via `qs_ext_load_plugin`.
// Note: `host` is call-scoped; copy `*host` by value if the plugin needs to retain it after init.
typedef int (*QsPluginInitFn)(const QsHostApi* host, QsPluginInfo* out_info);
typedef void (*QsPluginShutdownFn)(void);

// Register / query / invoke custom ops in the global Quicksilver registry.
// Note: name pointers written by `qs_ext_list_ops` remain valid until the op is unregistered or unloaded.
int qs_ext_register_op(const QsOpDesc* desc);
int qs_ext_unregister_op(const char* name);
bool qs_ext_has_op(const char* name);
int qs_ext_invoke_op(const char* name, QsOpContext* ctx);
size_t qs_ext_list_ops(const char** out_names, size_t max_names);
size_t qs_ext_op_count(void);

// Dynamic plugin discovery & lifecycle (`.dylib` on macOS, `.so` on Linux).
int qs_ext_load_plugin(const char* path);
// Load a plugin using an explicit init symbol (and optional NULL-able shutdown symbol).
int qs_ext_load_plugin_entrypoint(const char* path, const char* init_symbol, const char* shutdown_symbol);
// Load a plugin trying `qs_plugin_init_<backend>` (`metal`, `cuda`, `hip`, `rdna4`), falling back to `qs_plugin_init`.
int qs_ext_load_plugin_for_backend(const char* path, int backend_kind);
// Load a plugin resolving hierarchical endpoint symbols (e.g. `rdna4-gfx1201` -> `qs_plugin_init_rdna4_gfx1201` -> `qs_plugin_init_rdna4` -> `qs_plugin_init`).
int qs_ext_load_plugin_for_endpoint(const char* path, const char* endpoint);
size_t qs_ext_load_plugins_dir(const char* dir_path);
size_t qs_ext_load_plugins_env(void);
size_t qs_ext_plugin_count(void);
void qs_ext_unload_plugins(void);

#ifdef __cplusplus
}
#endif

#endif // QUICKSILVER_EXT_H
