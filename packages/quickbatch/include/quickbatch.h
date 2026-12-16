// Quickbatch Public C ABI — Continuous Batching Scheduler, KV/SSM Slot Pool & Radix Prefix Cache.
// Pinned `extern "C"` ABI with fixed-width layouts for C, C++, Rust, Swift, Python, and Go FFI.
#ifndef QUICKBATCH_H
#define QUICKBATCH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ── Version, Constants & Status Codes ────────────────────────────────────────

#define QB_ABI_VERSION          1u
#define QB_MAX_BATCH_SIZE       64u
#define QB_MAX_DECODE_SHARE_BPS 9000u

#define QB_OK                  0
#define QB_ERR_INVALID_ARG    (-1)
#define QB_ERR_OUT_OF_MEMORY  (-2)
#define QB_ERR_NOT_FOUND      (-3)
#define QB_ERR_INVALID_STATE  (-4)
#define QB_ERR_CAPACITY_FULL  (-5)
#define QB_ERR_REFUSED_MEMORY (-6)
#define QB_ERR_STALE_HANDLE   (-7)
#define QB_ERR_DUPLICATE_ID   (-8)

// Priority tiers (`QbSubmitRequest.priority`, `QbStepItem.priority`).
typedef enum QbPriority {
    QB_PRIORITY_BACKGROUND = 0,
    QB_PRIORITY_NORMAL     = 1,
    QB_PRIORITY_HIGH       = 2,
} QbPriority;

// Slot lifecycle phases (`QbSlotInfo.phase`).
typedef enum QbSlotPhase {
    QB_SLOT_FREE       = 0,
    QB_SLOT_PREFILLING = 1,
    QB_SLOT_DECODING   = 2,
    QB_SLOT_FINISHING  = 3,
} QbSlotPhase;

// Step plan kinds (`QbStepPlan.kind`).
typedef enum QbStepKind {
    QB_STEP_IDLE          = 0,
    QB_STEP_PREFILL_CHUNK = 1,
    QB_STEP_DECODE_BATCH  = 2,
} QbStepKind;

// Admission verdicts returned by `qb_scheduler_check_admission` (>= 0; < 0 is error).
typedef enum QbAdmissionVerdict {
    QB_ADMIT           = 0,
    QB_EVICT_AND_ADMIT = 1,
    QB_HOLD_FOR_MEMORY = 2,
    QB_REFUSE          = 3,
} QbAdmissionVerdict;

// Submit flags (`QbSubmitRequest.flags`).
#define QB_SUBMIT_FLAG_EXCLUSIVE         (1u << 0)
#define QB_SUBMIT_FLAG_SKIP_PREFIX_CACHE (1u << 1)
#define QB_SUBMIT_FLAG_SPECULATIVE       (1u << 2)

// Step item flags (`QbStepItem.flags`).
#define QB_STEP_FLAG_PREFIX_RESTORED     (1u << 0)
#define QB_STEP_FLAG_LAST_PREFILL_CHUNK  (1u << 1)
#define QB_STEP_FLAG_SPECULATIVE         (1u << 2)

// ── Opaque Handles ───────────────────────────────────────────────────────────

typedef struct QbRadixCache QbRadixCache;
typedef struct QbSlotPool   QbSlotPool;
typedef struct QbScheduler  QbScheduler;

// ── Pinned ABI Structs (zero implicit padding) ───────────────────────────────

typedef struct QbVersion {
    uint32_t abi_version; // offset 0
    uint32_t major;       // offset 4
    uint32_t minor;       // offset 8
    uint32_t patch;       // offset 12
} QbVersion;              // size 16

typedef struct QbBill {
    uint64_t needed;      // offset 0
    uint64_t available;   // offset 8
    uint64_t evictable;   // offset 16 (total resident cache bytes)
    uint64_t reclaimable; // offset 24 (provably freeable bytes; credit ONLY this)
    uint64_t chunk;       // offset 32
} QbBill;                 // size 40

typedef struct QbPrefixMatch {
    uint32_t matched_tokens;      // offset 0
    uint32_t matched_pages;       // offset 4
    uint32_t leaf_node;           // offset 8
    uint32_t edge_matched_pages;  // offset 12
    uint8_t  exact_node_boundary; // offset 16
    uint8_t  _pad0[7];            // offset 17
    uint64_t ssm_checkpoint_id;   // offset 24
} QbPrefixMatch;                  // size 32

typedef struct QbInsertResult {
    uint32_t leaf_node;      // offset 0
    uint32_t inserted_pages; // offset 4
    uint32_t reused_pages;   // offset 8
    uint32_t matched_tokens; // offset 12
    uint64_t inserted_bytes; // offset 16
} QbInsertResult;            // size 24

typedef struct QbTrimResult {
    uint64_t freed_bytes;   // offset 0
    uint32_t freed_pages;   // offset 8
    uint32_t evicted_nodes; // offset 12
} QbTrimResult;             // size 16

typedef struct QbRadixStats {
    uint64_t evictable_bytes;   // offset 0
    uint64_t reclaimable_bytes; // offset 8
    uint64_t pinned_bytes;      // offset 16
    uint64_t max_bytes;         // offset 24
    uint32_t cached_pages;      // offset 32
    uint32_t alive_nodes;       // offset 36
    uint32_t page_size;         // offset 40
    uint32_t _pad0;             // offset 44
} QbRadixStats;                 // size 48

typedef struct QbRollbackResult {
    uint32_t new_kv_len;          // offset 0
    uint32_t rewound_tokens;      // offset 4
    uint32_t freed_pages;         // offset 8
    uint32_t checkpoint_pos;      // offset 12
    uint64_t restored_ssm_handle; // offset 16
} QbRollbackResult;               // size 24

typedef struct QbSlotInfo {
    uint64_t request_id;       // offset 0
    uint64_t ssm_state_handle; // offset 8
    uint16_t slot_id;          // offset 16
    uint8_t  phase;            // offset 18
    uint8_t  priority;         // offset 19
    uint32_t generation;       // offset 20
    uint32_t prompt_len;       // offset 24
    uint32_t prefilled_tokens; // offset 28
    uint32_t generated_tokens; // offset 32
    uint32_t max_new_tokens;   // offset 36
    uint32_t kv_len;           // offset 40
    uint32_t kv_page_count;    // offset 44
} QbSlotInfo;                  // size 48

typedef struct QbSlotPoolStats {
    uint32_t max_slots;        // offset 0
    uint32_t active_slots;     // offset 4
    uint32_t prefilling_slots; // offset 8
    uint32_t decoding_slots;   // offset 12
    uint32_t total_pages;      // offset 16
    uint32_t free_pages;       // offset 20
    uint32_t page_size;        // offset 24
    uint32_t _pad0;            // offset 28
} QbSlotPoolStats;             // size 32

typedef struct QbSchedulerConfig {
    uint16_t max_batch_size;                  // offset 0
    uint16_t max_draft_tokens;                // offset 2
    uint16_t batch_spec_max_slots;            // offset 4
    uint16_t decode_share_bps;                // offset 6
    uint32_t total_kv_pages;                  // offset 8
    uint32_t page_size;                       // offset 12
    uint32_t max_prefill_chunk_tokens;        // offset 16
    uint32_t interleave_prefill_chunk_tokens; // offset 20
    uint32_t interleave_decode_rounds;        // offset 24
    uint32_t max_interleave_decode_rounds;    // offset 28
    uint32_t boundary_max_tail;               // offset 32
    uint32_t priority_max_tail;               // offset 36
    uint64_t bytes_per_page;                  // offset 40
    uint64_t memory_budget_bytes;             // offset 48
    uint64_t radix_max_bytes;                 // offset 56
} QbSchedulerConfig;                          // size 64

typedef struct QbSubmitRequest {
    uint64_t       request_id;            // offset 0
    const int32_t* prompt_tokens;         // offset 8
    uint32_t       prompt_len;            // offset 16
    uint32_t       max_new_tokens;        // offset 20
    uint8_t        priority;              // offset 24
    uint8_t        flags;                 // offset 25
    uint8_t        _pad0[6];              // offset 26
    uint64_t       transient_extra_bytes; // offset 32
} QbSubmitRequest;                        // size 40 (64-bit)

typedef struct QbStepItem {
    uint64_t request_id;            // offset 0
    uint16_t slot_id;               // offset 8
    uint8_t  priority;              // offset 10
    uint8_t  flags;                 // offset 11
    uint32_t token_offset;          // offset 12
    uint32_t token_count;           // offset 16
    uint16_t draft_width;           // offset 20
    uint16_t _pad0;                 // offset 22
    uint32_t cache_restore_offset;  // offset 24
    uint32_t kv_len;                // offset 28
    uint64_t ssm_checkpoint_handle; // offset 32
} QbStepItem;                       // size 40

typedef struct QbStepPlan {
    uint8_t    kind;                       // offset 0 (QbStepKind)
    uint8_t    item_count;                 // offset 1 (0..64)
    uint8_t    _pad0[2];                   // offset 2
    uint32_t   step_id;                    // offset 4
    uint32_t   total_tokens;               // offset 8
    uint32_t   evicted_pages;              // offset 12
    uint64_t   evicted_bytes;              // offset 16
    QbStepItem items[QB_MAX_BATCH_SIZE];   // offset 24 (64 * 40 = 2560)
} QbStepPlan;                              // size 2584

typedef struct QbSchedulerStats {
    uint32_t pending_count;           // offset 0
    uint32_t active_slots;            // offset 4
    uint32_t prefilling_slots;        // offset 8
    uint32_t decoding_slots;          // offset 12
    uint32_t free_pages;              // offset 16
    uint32_t cached_pages;            // offset 20
    uint64_t total_steps;             // offset 24
    uint64_t live_reserved_bytes;     // offset 32
    uint64_t evictable_cache_bytes;   // offset 40
    uint64_t reclaimable_cache_bytes; // offset 48
    uint64_t available_memory_bytes;  // offset 56
} QbSchedulerStats;                   // size 64

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(QbVersion) == 16, "QbVersion ABI size");
_Static_assert(sizeof(QbBill) == 40, "QbBill ABI size");
_Static_assert(sizeof(QbPrefixMatch) == 32, "QbPrefixMatch ABI size");
_Static_assert(sizeof(QbInsertResult) == 24, "QbInsertResult ABI size");
_Static_assert(sizeof(QbTrimResult) == 16, "QbTrimResult ABI size");
_Static_assert(sizeof(QbRadixStats) == 48, "QbRadixStats ABI size");
_Static_assert(sizeof(QbRollbackResult) == 24, "QbRollbackResult ABI size");
_Static_assert(sizeof(QbSlotInfo) == 48, "QbSlotInfo ABI size");
_Static_assert(sizeof(QbSlotPoolStats) == 32, "QbSlotPoolStats ABI size");
_Static_assert(sizeof(QbSchedulerConfig) == 64, "QbSchedulerConfig ABI size");
_Static_assert(sizeof(QbStepItem) == 40, "QbStepItem ABI size");
_Static_assert(sizeof(QbStepPlan) == 2584, "QbStepPlan ABI size");
_Static_assert(sizeof(QbSchedulerStats) == 64, "QbSchedulerStats ABI size");
#endif

// ── Version API ──────────────────────────────────────────────────────────────

uint32_t    qb_version(QbVersion* out_ver);
const char* qb_version_string(void);

// ── Radix Prefix Cache API (`qb_radix_*`) ────────────────────────────────────

QbRadixCache* qb_radix_create(uint32_t page_size, uint64_t bytes_per_page, uint64_t max_bytes);
void          qb_radix_destroy(QbRadixCache* handle);

int32_t qb_radix_insert(
    QbRadixCache* handle,
    const int32_t* tokens,
    uint32_t num_tokens,
    const uint32_t* page_ids,
    uint32_t num_pages,
    uint64_t ssm_checkpoint_id,
    QbInsertResult* out_result
);

int32_t qb_radix_match(
    QbRadixCache* handle,
    const int32_t* tokens,
    uint32_t num_tokens,
    uint32_t* out_pages,
    uint32_t max_pages,
    QbPrefixMatch* out_match
);

int32_t  qb_radix_pin_match(QbRadixCache* handle, const QbPrefixMatch* match_ptr, uint32_t* out_leaf_node);
int32_t  qb_radix_pin_chain(QbRadixCache* handle, uint32_t leaf_node);
int32_t  qb_radix_unpin_chain(QbRadixCache* handle, uint32_t leaf_node);
int32_t  qb_radix_trim(
    QbRadixCache* handle,
    uint64_t want_bytes,
    uint32_t* out_freed_pages,
    uint32_t max_freed_pages,
    QbTrimResult* out_trim
);
uint64_t qb_radix_reclaimable_for(const QbRadixCache* handle, const int32_t* tokens, uint32_t num_tokens);
int32_t  qb_radix_stats(const QbRadixCache* handle, QbRadixStats* out_stats);

// ── Slot Pool API (`qb_slot_*`) ──────────────────────────────────────────────

QbSlotPool* qb_slot_pool_create(
    uint16_t max_slots,
    uint32_t total_pages,
    uint32_t page_size,
    uint64_t bytes_per_page
);
void qb_slot_pool_destroy(QbSlotPool* handle);

int32_t qb_slot_acquire(
    QbSlotPool* handle,
    uint64_t request_id,
    const int32_t* prompt_tokens,
    uint32_t prompt_len,
    uint32_t max_new_tokens,
    uint8_t priority,
    uint8_t flags,
    uint16_t* out_slot_id
);

int32_t  qb_slot_transition(QbSlotPool* handle, uint16_t slot_id, uint8_t new_phase);
int32_t  qb_slot_advance_prefill(QbSlotPool* handle, uint16_t slot_id, uint32_t tokens_processed, uint64_t ssm_handle);
int32_t  qb_slot_append_tokens(QbSlotPool* handle, uint16_t slot_id, const int32_t* tokens, uint32_t num_tokens, uint64_t ssm_handle);
int32_t  qb_slot_rollback(QbSlotPool* handle, uint16_t slot_id, uint32_t target_kv_len, QbRollbackResult* out_rollback);
int32_t  qb_slot_rewind_speculative(QbSlotPool* handle, uint16_t slot_id, uint32_t rejected_tokens, QbRollbackResult* out_rollback);
int32_t  qb_slot_release(QbSlotPool* handle, uint16_t slot_id);
int32_t  qb_slot_info(const QbSlotPool* handle, uint16_t slot_id, QbSlotInfo* out_info);
uint32_t qb_slot_active_ids(const QbSlotPool* handle, uint16_t* out_ids, uint32_t max_ids);
uint32_t qb_slot_decoding_ids(const QbSlotPool* handle, uint16_t* out_ids, uint32_t max_ids);
int32_t  qb_slot_pool_stats(const QbSlotPool* handle, QbSlotPoolStats* out_stats);

// ── Scheduler API (`qb_scheduler_*`) ─────────────────────────────────────────

void         qb_scheduler_config_default(QbSchedulerConfig* out_cfg);
QbScheduler* qb_scheduler_create(const QbSchedulerConfig* cfg);
void         qb_scheduler_destroy(QbScheduler* handle);

int32_t qb_scheduler_check_admission(
    const QbScheduler* handle,
    const int32_t* prompt_tokens,
    uint32_t prompt_len,
    uint32_t max_new_tokens,
    uint8_t flags,
    uint64_t transient_extra_bytes,
    QbBill* out_bill
);

int32_t qb_scheduler_submit(QbScheduler* handle, const QbSubmitRequest* req);
int32_t qb_scheduler_plan_step(QbScheduler* handle, QbStepPlan* out_plan);

int32_t qb_scheduler_commit_prefill(
    QbScheduler* handle,
    uint64_t request_id,
    uint32_t tokens_processed,
    uint64_t ssm_handle
);

int32_t qb_scheduler_commit_decode(
    QbScheduler* handle,
    uint64_t request_id,
    const int32_t* accepted_tokens,
    uint32_t num_accepted,
    bool hit_eos,
    uint64_t ssm_handle,
    bool* out_finished
);

int32_t qb_scheduler_rollback(
    QbScheduler* handle,
    uint64_t request_id,
    uint32_t rejected_tokens,
    QbRollbackResult* out_rollback
);

void    qb_scheduler_record_step_ns(QbScheduler* handle, uint8_t step_kind, uint64_t elapsed_ns);
bool    qb_scheduler_cancel(QbScheduler* handle, uint64_t request_id);
int32_t qb_scheduler_evict_cache(QbScheduler* handle, uint64_t want_bytes, QbTrimResult* out_trim);
int32_t qb_scheduler_stats(const QbScheduler* handle, QbSchedulerStats* out_stats);

#ifdef __cplusplus
}
#endif

#endif // QUICKBATCH_H
