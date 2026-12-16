// Quickdraft Public C ABI — Speculative Decoding, Tree Drafting, EV Width Planning & B=64 Pool (`libquickdraft`).
// 100% deterministic, zero-UB, pinned struct layouts usable from C, C++, Zig, Rust, Python (ctypes/cffi), and Swift.
#ifndef QUICKDRAFT_H
#define QUICKDRAFT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QD_ABI_VERSION        1u
#define QD_MAX_TREE_NODES     512u
#define QD_MAX_TRACKED_DEPTH  16u
#define QD_MAX_POOL_SLOTS     64u

// Status codes returned by `qd_*` functions.
#define QD_OK                 0
#define QD_ERR_INVALID_ARG   (-1)
#define QD_ERR_FULL          (-2)
#define QD_ERR_INVALID_SHAPE (-3)
#define QD_ERR_EMPTY         (-4)
#define QD_ERR_ALLOC         (-5)
#define QD_ERR_NOT_FOUND     (-6)
#define QD_ERR_INVALID_TREE  (-7)

typedef enum QdDrafterKind {
    QD_DRAFTER_DFLASH2 = 0,
    QD_DRAFTER_MTP     = 1,
    QD_DRAFTER_NGRAM   = 2,
} QdDrafterKind;

// Opaque handles.
typedef struct QdTree QdTree;
typedef struct QdPlanner QdPlanner;
typedef struct QdNgram QdNgram;
typedef struct QdBatchPool QdBatchPool;

// ── Pinned ABI Struct Layouts (Zero Implicit Padding) ────────────────────────

// Size: 3088 bytes, Align: 4.
typedef struct QdVerifyResult {
    uint32_t accepted_nodes_len;
    uint32_t emitted_len;
    int32_t  bonus_token;
    uint16_t terminal_node;
    uint8_t  kv_compact_needed;
    uint8_t  stopped_on_eos;
    uint16_t accepted_nodes[QD_MAX_TREE_NODES];
    int32_t  emitted_tokens[QD_MAX_TREE_NODES];
} QdVerifyResult;

// Size: 28 bytes, Align: 4.
typedef struct QdPlannerConfig {
    float    ema_alpha;
    float    fallback_base_ms;
    float    fallback_step_ms;
    float    hysteresis;
    uint32_t max_batch_tokens_knee;
    float    max_step_jump_ratio;
    uint8_t  max_pooled_width;
    uint8_t  max_solo_width;
    uint8_t  _pad[2];
} QdPlannerConfig;

// Size: 24 bytes, Align: 4.
typedef struct QdWidthDecision {
    uint8_t  chosen_w;
    uint8_t  best_w;
    uint8_t  knee_clamped;
    uint8_t  used_cold_fallback;
    uint8_t  switched;
    uint8_t  _pad[3];
    float    best_score;
    float    current_score;
    float    expected_tokens;
    float    predicted_ms;
} QdWidthDecision;

// Size: 6184 bytes, Align: 4.
typedef struct QdSplashBudgetResult {
    uint16_t node_count;
    uint16_t max_depth_used;
    float    expected_tokens;
    uint16_t nodes_per_depth[QD_MAX_TRACKED_DEPTH];
    int32_t  parents[QD_MAX_TREE_NODES];
    uint16_t depths[QD_MAX_TREE_NODES];
    uint16_t rank_in_parent[QD_MAX_TREE_NODES];
    float    reach_prob[QD_MAX_TREE_NODES];
} QdSplashBudgetResult;

// Size: 20 bytes, Align: 4.
typedef struct QdSlotConfig {
    uint32_t slot_id;
    uint32_t initial_kv_pos;
    uint32_t max_new_tokens;
    int32_t  anchor_token;
    uint8_t  drafter_kind;
    uint8_t  _pad[3];
} QdSlotConfig;

// Size: 12 bytes, Align: 4.
typedef struct QdPackedBatchInfo {
    uint32_t slot_count;
    uint32_t total_tokens;
    uint16_t uniform_width;
    uint16_t _pad;
} QdPackedBatchInfo;

// Size: 1052 bytes, Align: 4.
typedef struct QdSlotKvOp {
    uint32_t slot_id;
    uint32_t kv_anchor_pos;
    uint32_t kv_new_pos;
    uint32_t kv_rewind_from;
    uint32_t kv_rewind_to;
    uint16_t accepted_drafts;
    uint16_t emitted_len;
    uint16_t compact_len;
    uint8_t  kv_compact_needed;
    uint8_t  finished;
    uint16_t compact_src_rows[QD_MAX_TREE_NODES];
} QdSlotKvOp;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(QdVerifyResult)       == 3088, "QdVerifyResult ABI size mismatch");
_Static_assert(sizeof(QdPlannerConfig)      == 28,   "QdPlannerConfig ABI size mismatch");
_Static_assert(sizeof(QdWidthDecision)      == 24,   "QdWidthDecision ABI size mismatch");
_Static_assert(sizeof(QdSplashBudgetResult) == 6184, "QdSplashBudgetResult ABI size mismatch");
_Static_assert(sizeof(QdSlotConfig)         == 20,   "QdSlotConfig ABI size mismatch");
_Static_assert(sizeof(QdPackedBatchInfo)    == 12,   "QdPackedBatchInfo ABI size mismatch");
_Static_assert(sizeof(QdSlotKvOp)           == 1052, "QdSlotKvOp ABI size mismatch");
#elif defined(__cplusplus) && __cplusplus >= 201103L
static_assert(sizeof(QdVerifyResult)       == 3088, "QdVerifyResult ABI size mismatch");
static_assert(sizeof(QdPlannerConfig)      == 28,   "QdPlannerConfig ABI size mismatch");
static_assert(sizeof(QdWidthDecision)      == 24,   "QdWidthDecision ABI size mismatch");
static_assert(sizeof(QdSplashBudgetResult) == 6184, "QdSplashBudgetResult ABI size mismatch");
static_assert(sizeof(QdSlotConfig)         == 20,   "QdSlotConfig ABI size mismatch");
static_assert(sizeof(QdPackedBatchInfo)    == 12,   "QdPackedBatchInfo ABI size mismatch");
static_assert(sizeof(QdSlotKvOp)           == 1052, "QdSlotKvOp ABI size mismatch");
#endif

// ── Version ──────────────────────────────────────────────────────────────────

uint32_t    qd_version(void);
uint32_t    qd_abi_version(void);
const char* qd_version_string(void);

// ── Speculative Tree (`qd_tree_*`) ───────────────────────────────────────────

QdTree*  qd_tree_create(void);
void     qd_tree_destroy(QdTree* tree);
int32_t  qd_tree_reset(QdTree* tree, int32_t root_token);
int32_t  qd_tree_add_child(QdTree* tree, uint16_t parent_idx, int32_t token_id, float draft_prob, uint16_t* out_node_idx);
int32_t  qd_tree_from_linear(QdTree* tree, int32_t root_token, const int32_t* draft_tokens, size_t draft_len);
int32_t  qd_tree_from_parents(QdTree* tree, const int32_t* tokens, const int32_t* parents, const float* probs, size_t count);
uint16_t qd_tree_len(const QdTree* tree);
uint16_t qd_tree_max_depth(const QdTree* tree);
int32_t  qd_tree_fill_tokens_positions(const QdTree* tree, int32_t base_pos, int32_t* out_tokens, int32_t* out_positions, size_t cap);
int32_t  qd_tree_build_mask_u8(const QdTree* tree, uint8_t* out_mask, size_t cap);
int32_t  qd_tree_build_mask_bitset(const QdTree* tree, uint64_t* out_words, size_t words_per_row, size_t cap_words);
int32_t  qd_tree_extract_path(const QdTree* tree, uint16_t leaf_idx, uint16_t* out_nodes, size_t cap, size_t* out_len);

// ── Deterministic Verification (`qd_verify_*`) ───────────────────────────────

float   qd_verify_philox_uniform(uint64_t request_id, uint64_t round_id, uint32_t sub_index);
int32_t qd_verify_residual_sample(
    const float* target_probs,
    const float* draft_probs,
    size_t       vocab_size,
    uint64_t     request_id,
    uint64_t     round_id,
    uint32_t     draw_idx,
    int32_t*     out_token
);
int32_t qd_verify_greedy(
    const QdTree*   tree,
    const int32_t*  target_argmax,
    size_t          target_len,
    const int32_t*  eos_tokens,
    size_t          eos_len,
    size_t          max_emit,
    QdVerifyResult* out_res
);
int32_t qd_verify_stochastic_precomputed(
    const QdTree*   tree,
    const float*    target_child_probs,
    const int32_t*  fallback_tokens,
    uint64_t        request_id,
    uint64_t        round_id,
    const int32_t*  eos_tokens,
    size_t          eos_len,
    size_t          max_emit,
    QdVerifyResult* out_res
);
int32_t qd_verify_stochastic_vocab(
    const QdTree*   tree,
    size_t          vocab_size,
    const float*    target_probs,
    const float*    draft_probs,
    uint64_t        request_id,
    uint64_t        round_id,
    const int32_t*  eos_tokens,
    size_t          eos_len,
    size_t          max_emit,
    QdVerifyResult* out_res
);

// ── Adaptive Width & Splash-Tree EV Planner (`qd_planner_*`) ─────────────────

QdPlanner* qd_planner_create(const QdPlannerConfig* cfg);
void       qd_planner_destroy(QdPlanner* planner);
void       qd_planner_reset(QdPlanner* planner);
int32_t    qd_planner_record_round(
    QdPlanner* planner,
    uint16_t   active_lanes,
    uint8_t    width,
    float      round_ms,
    uint32_t   accepted_tokens_sum,
    bool       compiled_or_repacked
);
int32_t    qd_planner_record_draft_outcome(
    QdPlanner*   planner,
    uint32_t     slot_idx,
    const float* raw_probs,
    size_t       prob_len,
    size_t       accepted_drafts,
    bool         is_sampled
);
int32_t    qd_planner_choose_width(
    QdPlanner*       planner,
    uint16_t         active_lanes,
    uint8_t          current_w,
    uint8_t          min_w,
    uint8_t          max_w,
    bool             is_sampled,
    QdWidthDecision* out_dec
);
int32_t    qd_planner_allocate_splash_tree(
    const QdPlanner*      planner,
    uint16_t              node_budget,
    uint16_t              max_depth,
    uint16_t              max_branch,
    float                 rank_decay,
    float                 min_marginal_ev,
    const float*          depth_probs,
    size_t                depth_probs_len,
    bool                  is_sampled,
    QdSplashBudgetResult* out_budget
);

// ── N-gram / Suffix Prompt-Lookup Drafter (`qd_ngram_*`) ─────────────────────

QdNgram* qd_ngram_create(uint8_t min_order, uint8_t max_order, uint8_t table_pow2);
void     qd_ngram_destroy(QdNgram* ng);
void     qd_ngram_reset(QdNgram* ng);
int32_t  qd_ngram_ingest(QdNgram* ng, const int32_t* tokens, size_t len);
int32_t  qd_ngram_lookup(
    const QdNgram* ng,
    const int32_t* tail,
    size_t         tail_len,
    size_t         max_draft,
    int32_t*       out_draft,
    uint8_t*       out_matched_order
);

// ── Batched Pooled Drafter Coordinator (`qd_batch_pool_*`, B = 1..64) ────────

QdBatchPool* qd_batch_pool_create(uint16_t max_slots);
void         qd_batch_pool_destroy(QdBatchPool* pool);
int32_t      qd_batch_pool_register_slot(QdBatchPool* pool, const QdSlotConfig* cfg);
int32_t      qd_batch_pool_remove_slot(QdBatchPool* pool, uint32_t slot_id);
uint16_t     qd_batch_pool_active_count(const QdBatchPool* pool);
int32_t      qd_batch_pool_pack_trees(
    QdBatchPool*        pool,
    const uint32_t*     slot_ids,
    const QdTree* const* trees,
    size_t              num_slots,
    bool                pad_uniform,
    int32_t*            out_tokens,
    int32_t*            out_positions,
    int32_t*            out_parents,
    uint32_t*           out_slot_offsets,
    uint16_t*           out_slot_widths,
    size_t              out_cap,
    QdPackedBatchInfo*  out_info
);
int32_t      qd_batch_pool_commit_slot(
    QdBatchPool*          pool,
    uint32_t              slot_id,
    const QdVerifyResult* verify_res,
    QdSlotKvOp*           out_kv_op
);

#ifdef __cplusplus
}
#endif

#endif // QUICKDRAFT_H
