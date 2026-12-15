// Quicksilver Public C ABI — `ext.` Extensions + Multi-Backend Selection (`libquicksilver`).
// Drop-in `mlx_*` C ABI symbols are exported alongside `qs_ext_*` when built with `-Dexport-mlx-abi=true`.
#ifndef QUICKSILVER_EXT_H
#define QUICKSILVER_EXT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum QsBackendKind {
    QS_BACKEND_METAL = 0,
    QS_BACKEND_CUDA = 1,
    QS_BACKEND_HIP = 2,
    QS_BACKEND_RDNA_HSA = 3,
} QsBackendKind;

// Select active backend before first op (`QS_BACKEND_METAL`, `QS_BACKEND_CUDA`, `QS_BACKEND_HIP`, `QS_BACKEND_RDNA_HSA`).
int qs_ext_init_backend(int backend_kind);
void qs_ext_shutdown(void);
const char* qs_ext_last_error(void);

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

#ifdef __cplusplus
}
#endif

#endif // QUICKSILVER_EXT_H
