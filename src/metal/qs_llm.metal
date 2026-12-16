// Quicksilver High-Level LLM Compute Primitives (`quicksilver.ext.llm`).
// 100% deterministic (zero float atomics, fixed loop order, lowest-index tie breaking, no -INFINITY).
// Designed for Llama, Qwen, DeepSeek, Gemma, GLM, Mixtral, and Hybrid GDN/SSM architectures.
#include <metal_stdlib>
#include <metal_math>

using namespace metal;

typedef bfloat bfloat16_t;
typedef half float16_t;

// ---------------------------------------------------------------------------
// 1. Fused Add-Residual + RMSNorm (`qs_llm_rmsnorm_residual_bf16`)
//    Computes: x_out = x + residual; normed = rms_norm(x_out, weight, eps)
//    In-place safe when x_out == x. 1 TG (256 threads) per row m.
// ---------------------------------------------------------------------------
struct QsRmsResParams {
    uint M;
    uint H;
    float eps;
    uint has_weight;
};

kernel void qs_llm_rmsnorm_residual_bf16(
    const device bfloat16_t* x        [[buffer(0)]],
    const device bfloat16_t* residual [[buffer(1)]],
    const device bfloat16_t* w        [[buffer(2)]],
    device bfloat16_t* x_out          [[buffer(3)]],
    device bfloat16_t* normed         [[buffer(4)]],
    constant QsRmsResParams& p        [[buffer(5)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]],
    uint sgi                          [[simdgroup_index_in_threadgroup]]) {
    if (tgid >= p.M) return;
    const size_t row_off = size_t(tgid) * size_t(p.H);
    const device bfloat16_t* xr = x + row_off;
    const device bfloat16_t* rr = residual + row_off;
    device bfloat16_t* xo = x_out + row_off;
    device bfloat16_t* no = normed + row_off;

    threadgroup float sg_sums[8];
    float sum_sq = 0.0f;
    for (uint h = tid; h < p.H; h += 256u) {
        const float sum_v = float(xr[h]) + float(rr[h]);
        const bfloat16_t sum_bf = bfloat16_t(sum_v);
        xo[h] = sum_bf;
        const float fv = float(sum_bf);
        sum_sq = metal::fma(fv, fv, sum_sq);
    }
    const float sg = simd_sum(sum_sq);
    if (lane == 0u) sg_sums[sgi] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float total = 0.0f;
        for (uint s = 0; s < 8u; ++s) total += sg_sums[s];
        sg_sums[0] = metal::rsqrt(total / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_sums[0];

    if (p.has_weight != 0u) {
        for (uint h = tid; h < p.H; h += 256u) {
            no[h] = bfloat16_t(float(xo[h]) * inv_rms * float(w[h]));
        }
    } else {
        for (uint h = tid; h < p.H; h += 256u) {
            no[h] = bfloat16_t(float(xo[h]) * inv_rms);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Fused Gate+Up SwiGLU / GeGLU (`qs_llm_fused_swiglu_bf16`, `qs_llm_fused_geglu_bf16`)
//    Input: gate_up [M, 2 * I] (split layout [gate | up]); Output: out [M, I].
// ---------------------------------------------------------------------------
struct QsGateUpParams {
    uint M;
    uint I;
    uint mode; // 0 = SwiGLU, 1 = GeGLU (tanh approx)
    uint _pad;
};

inline float qs_safe_sigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + metal::exp(-x));
    const float ex = metal::exp(x);
    return ex / (1.0f + ex);
}

kernel void qs_llm_fused_gate_up_bf16(
    const device bfloat16_t* gate_up [[buffer(0)]],
    device bfloat16_t* out           [[buffer(1)]],
    constant QsGateUpParams& p       [[buffer(2)]],
    uint2 gid                        [[thread_position_in_grid]]) {
    const uint col = gid.x;
    const uint m = gid.y;
    if (m >= p.M || col >= p.I) return;
    const size_t in_row = size_t(m) * (size_t(p.I) * 2ul);
    const float g = float(gate_up[in_row + col]);
    const float u = float(gate_up[in_row + p.I + col]);
    float act = 0.0f;
    if (p.mode == 0u) {
        const float silu = (g < -80.0f) ? 0.0f : (g * qs_safe_sigmoid(g));
        act = silu * u;
    } else {
        const float gc = metal::clamp(g, -20.0f, 20.0f);
        const float c = metal::clamp(0.7978845608f * (gc + 0.044715f * gc * gc * gc), -15.0f, 15.0f);
        act = 0.5f * g * (1.0f + metal::tanh(c)) * u;
    }
    out[size_t(m) * size_t(p.I) + col] = bfloat16_t(act);
}

// ---------------------------------------------------------------------------
// 3. Fused QK-RMSNorm + RoPE + In-Place Paged KV Append (`qs_llm_rope_paged_kv_bf16`)
//    Inputs:
//      qkv          [M, (HQ + 2 * HKV) * D] bf16
//      q_norm_w     [D] bf16 (optional)
//      k_norm_w     [D] bf16 (optional)
//      positions    [M] int32
//      slot_mapping [M] int32 (flat physical KV slot: page_id * page_size + page_off; <0 skips write)
//    Outputs:
//      q_out        [M, HQ, D] bf16
//      k_cache      [total_slots, HKV, D] bf16 (written in-place)
//      v_cache      [total_slots, HKV, D] bf16 (written in-place)
//    Grid: (HQ + HKV, M, 1) threadgroups of (32, 1, 1) (1 simdgroup per head per token).
// ---------------------------------------------------------------------------
struct QsRopeKvParams {
    uint M;
    uint HQ;
    uint HKV;
    uint D;
    uint rope_dims;      // <= D, even (often == D or partial RoPE)
    uint traditional;    // 0 = Neox half-split (d, d + rope_dims/2), 1 = adjacent pairs (2i, 2i+1)
    uint has_qk_norm;
    uint total_slots;
    float eps;
    float log_theta;     // log(rope_theta)
    float pos_scale;     // 1.0 or YaRN/linear scaling factor
    uint _pad;
};

kernel void qs_llm_rope_paged_kv_bf16(
    const device bfloat16_t* qkv      [[buffer(0)]],
    const device bfloat16_t* q_norm_w [[buffer(1)]],
    const device bfloat16_t* k_norm_w [[buffer(2)]],
    const device int* positions       [[buffer(3)]],
    const device int* slot_mapping    [[buffer(4)]],
    device bfloat16_t* q_out          [[buffer(5)]],
    device bfloat16_t* k_cache        [[buffer(6)]],
    device bfloat16_t* v_cache        [[buffer(7)]],
    constant QsRopeKvParams& p        [[buffer(8)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint lane                         [[thread_index_in_simdgroup]]) {
    const uint head_idx = tgid.x;
    const uint m = tgid.y;
    const uint total_qk_heads = p.HQ + p.HKV;
    if (m >= p.M || head_idx >= total_qk_heads) return;

    const uint D = p.D;
    const uint row_stride = (p.HQ + 2u * p.HKV) * D;
    const device bfloat16_t* row = qkv + size_t(m) * size_t(row_stride);
    const float pos = float(positions[m]) * p.pos_scale;
    const uint half_rot = p.rope_dims >> 1;

    const bool is_q = head_idx < p.HQ;
    const uint hkv = is_q ? 0u : (head_idx - p.HQ);
    const int slot = slot_mapping[m];

    // If K head and slot is negative or out-of-range, skip writing KV cache.
    if (!is_q && (slot < 0 || uint(slot) >= p.total_slots)) return;

    const device bfloat16_t* src = is_q
        ? (row + size_t(head_idx) * D)
        : (row + size_t(p.HQ + hkv) * D);

    // Load up to 256 dims into threadgroup memory for clean norm + paired RoPE.
    threadgroup float buf[256];
    float sum_sq = 0.0f;
    for (uint d = lane; d < D; d += 32u) {
        const float v = float(src[d]);
        buf[d] = v;
        sum_sq = metal::fma(v, v, sum_sq);
    }
    if (p.has_qk_norm != 0u) {
        const float total_sq = simd_sum(sum_sq);
        const float inv_rms = metal::rsqrt(total_sq / float(D) + p.eps);
        const device bfloat16_t* nw = is_q ? q_norm_w : k_norm_w;
        for (uint d = lane; d < D; d += 32u) {
            buf[d] = buf[d] * inv_rms * float(nw[d]);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat16_t* dst = is_q
        ? (q_out + (size_t(m) * p.HQ + head_idx) * D)
        : (k_cache + (size_t(slot) * p.HKV + hkv) * D);

    // Apply RoPE to rotary pairs.
    for (uint i = lane; i < half_rot; i += 32u) {
        const float freq = metal::exp(-p.log_theta * (float(2u * i) / float(p.rope_dims)));
        const float angle = pos * freq;
        const float c = metal::cos(angle);
        const float s = metal::sin(angle);
        const uint d0 = (p.traditional != 0u) ? (2u * i) : i;
        const uint d1 = (p.traditional != 0u) ? (2u * i + 1u) : (i + half_rot);
        const float x0 = buf[d0];
        const float x1 = buf[d1];
        dst[d0] = bfloat16_t(x0 * c - x1 * s);
        dst[d1] = bfloat16_t(x0 * s + x1 * c);
    }
    // Copy pass-through non-rotary dimensions (for partial RoPE like DeepSeek / Qwen).
    for (uint d = p.rope_dims + lane; d < D; d += 32u) {
        dst[d] = bfloat16_t(buf[d]);
    }

    // For KV heads, also copy V straight into v_cache[slot, hkv, :].
    if (!is_q) {
        const device bfloat16_t* v_src = row + size_t(p.HQ + p.HKV + hkv) * D;
        device bfloat16_t* v_dst = v_cache + (size_t(slot) * p.HKV + hkv) * D;
        for (uint d = lane; d < D; d += 32u) {
            v_dst[d] = v_src[d];
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Deterministic Paged GQA FlashAttention (`qs_llm_paged_gqa_attn_bf16`)
//    Q            [B, SQ, HQ, D] bf16
//    k_cache      [num_pages, page_size, HKV, D] bf16
//    v_cache      [num_pages, page_size, HKV, D] bf16
//    block_tables [B, max_pages] int32
//    seq_lens     [B] int32 (total valid KV length including current SQ tokens)
//    O            [B, SQ, HQ, D] bf16
//    1 simdgroup (32 threads) per (sq, hq, b). Supports causal, sliding window, and softcap.
// ---------------------------------------------------------------------------
struct QsPagedAttnParams {
    uint B;
    uint SQ;
    uint HQ;
    uint HKV;
    uint D;
    uint page_size;
    uint max_pages;
    uint is_causal;
    uint window_size; // 0 = unlimited
    float scale;
    float softcap;    // 0.0 = disabled (Gemma uses > 0)
    uint num_pages;
};

kernel void qs_llm_paged_gqa_attn_bf16(
    const device bfloat16_t* Q       [[buffer(0)]],
    const device bfloat16_t* k_cache [[buffer(1)]],
    const device bfloat16_t* v_cache [[buffer(2)]],
    const device int* block_tables   [[buffer(3)]],
    const device int* seq_lens       [[buffer(4)]],
    device bfloat16_t* O             [[buffer(5)]],
    constant QsPagedAttnParams& p    [[buffer(6)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]) {
    const uint sq = tgid.x;
    const uint hq = tgid.y;
    const uint b = tgid.z;
    if (sq >= p.SQ || hq >= p.HQ || b >= p.B) return;

    const uint D = p.D;
    device bfloat16_t* o_ptr = O + (((size_t(b) * p.SQ + sq) * p.HQ + hq) * D);
    const uint n_elem = (D + 31u) >> 5;
    const int sl_raw = seq_lens[b];
    if (sl_raw <= 0) {
        for (uint i = 0; i < n_elem; ++i) {
            const uint d = i * 32u + lane;
            if (d < D) o_ptr[d] = bfloat16_t(0.0f);
        }
        return;
    }
    const uint seq_len = uint(sl_raw);
    const uint gqa = p.HQ / p.HKV;
    const uint hkv = hq / gqa;

    // For multi-token verify (SQ > 1), query sq sits at logical pos (seq_len - SQ + sq).
    const uint q_pos = (seq_len >= p.SQ) ? (seq_len - p.SQ + sq) : sq;
    const uint max_k = (p.is_causal != 0u) ? min(seq_len, q_pos + 1u) : seq_len;
    const uint min_k = (p.window_size > 0u && max_k > p.window_size) ? (max_k - p.window_size) : 0u;

    const device bfloat16_t* q_ptr = Q + (((size_t(b) * p.SQ + sq) * p.HQ + hq) * D);
    const device int* bt = block_tables + size_t(b) * size_t(p.max_pages);

    float q_reg[8];
    float acc[8];
    for (uint i = 0; i < n_elem; ++i) {
        const uint d = i * 32u + lane;
        q_reg[i] = (d < D) ? float(q_ptr[d]) : 0.0f;
        acc[i] = 0.0f;
    }

    float m_max = 0.0f;
    float l_sum = 0.0f;
    bool first = true;

    for (uint k = min_k; k < max_k; ++k) {
        const uint page_idx = k / p.page_size;
        if (page_idx >= p.max_pages) break;
        const uint page_off = k - page_idx * p.page_size;
        const int phys_page = bt[page_idx];
        if (phys_page < 0 || uint(phys_page) >= p.num_pages) continue;
        const size_t kv_slot = size_t(phys_page) * size_t(p.page_size) + size_t(page_off);
        const size_t kv_off = (kv_slot * size_t(p.HKV) + size_t(hkv)) * size_t(D);
        const device bfloat16_t* kp = k_cache + kv_off;
        const device bfloat16_t* vp = v_cache + kv_off;

        float dot = 0.0f;
        for (uint i = 0; i < n_elem; ++i) {
            const uint d = i * 32u + lane;
            const float kv = (d < D) ? float(kp[d]) : 0.0f;
            dot = metal::fma(q_reg[i], kv, dot);
        }
        dot = simd_sum(dot) * p.scale;
        if (p.softcap > 0.0f) {
            dot = p.softcap * metal::tanh(metal::clamp(dot / p.softcap, -15.0f, 15.0f));
        }

        const float m_new = first ? dot : metal::max(m_max, dot);
        const float alpha = first ? 0.0f : metal::exp(m_max - m_new);
        const float w_k = metal::exp(dot - m_new);
        l_sum = l_sum * alpha + w_k;
        for (uint i = 0; i < n_elem; ++i) {
            const uint d = i * 32u + lane;
            const float vv = (d < D) ? float(vp[d]) : 0.0f;
            acc[i] = metal::fma(w_k, vv, acc[i] * alpha);
        }
        m_max = m_new;
        first = false;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint i = 0; i < n_elem; ++i) {
        const uint d = i * 32u + lane;
        if (d < D) o_ptr[d] = bfloat16_t(acc[i] * inv_l);
    }
}

// ---------------------------------------------------------------------------
// 5. Deterministic Fused MoE Router Top-K (`qs_llm_moe_route_topk_bf16`)
//    logits [M, E] bf16, optional bias [E] f32 -> expert_ids [M, K] i32, expert_weights [M, K] f32.
//    Supports Softmax (Qwen/Mixtral) or Sigmoid+Bias (DeepSeek V3/R1), optional renorm.
//    Strict lowest-index tie breaking for 0-ULP determinism.
//    1 TG (32 threads = 1 simdgroup) per token m, E <= 512, K <= 16.
// ---------------------------------------------------------------------------
struct QsMoeRouteParams {
    uint M;
    uint E;
    uint K;
    uint use_sigmoid; // 0 = softmax, 1 = sigmoid
    uint has_bias;
    uint renorm;
    float route_scale;
    uint _pad;
};

kernel void qs_llm_moe_route_topk_bf16(
    const device bfloat16_t* logits [[buffer(0)]],
    const device float* bias        [[buffer(1)]],
    device int* out_ids             [[buffer(2)]],
    device float* out_weights       [[buffer(3)]],
    constant QsMoeRouteParams& p    [[buffer(4)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]]) {
    if (tgid >= p.M) return;
    const uint E = p.E;
    const device bfloat16_t* row = logits + size_t(tgid) * size_t(E);

    threadgroup float probs[512];
    threadgroup int sel_ids[16];

    float mine[16];
    const uint epl = (E + 31u) >> 5;

    if (p.use_sigmoid != 0u) {
        for (uint i = 0; i < epl; ++i) {
            const uint e = lane + (i << 5);
            if (e < E) {
                const float pr = qs_safe_sigmoid(float(row[e]));
                probs[e] = pr;
                mine[i] = (p.has_bias != 0u) ? (pr + bias[e]) : pr;
            } else {
                mine[i] = -3.402823466e+38f;
            }
        }
    } else {
        // Numerically stable deterministic softmax.
        float local_max = (lane < E) ? float(row[lane]) : float(row[0]);
        for (uint e = lane; e < E; e += 32u) {
            local_max = metal::max(local_max, float(row[e]));
        }
        const float max_v = simd_max(local_max);
        float local_sum = 0.0f;
        for (uint e = lane; e < E; e += 32u) {
            const float ex = metal::exp(float(row[e]) - max_v);
            probs[e] = ex;
            local_sum += ex;
        }
        const float inv_sum = 1.0f / simd_sum(local_sum);
        for (uint i = 0; i < epl; ++i) {
            const uint e = lane + (i << 5);
            if (e < E) {
                const float pr = probs[e] * inv_sum;
                probs[e] = pr;
                mine[i] = (p.has_bias != 0u) ? (pr + bias[e]) : pr;
            } else {
                mine[i] = -3.402823466e+38f;
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel simdgroup register Top-K (32 lanes in parallel, strict lowest-index tie break).
    ushort used_mask = 0u;
    for (uint k = 0; k < p.K; ++k) {
        float best = -3.402823466e+38f;
        uint bslot = 0xffffffffu;
        bool have = false;
        for (uint i = 0; i < epl; ++i) {
            const uint e = lane + (i << 5);
            if (e < E && ((used_mask & (1u << i)) == 0u)) {
                if (!have || mine[i] > best) {
                    have = true;
                    best = mine[i];
                    bslot = i;
                }
            }
        }
        const float gmax = simd_max(have ? best : -3.402823466e+38f);
        const uint cand = (have && best == gmax) ? (lane + (bslot << 5)) : 0xffffffffu;
        const uint gidx = metal::min(simd_min(cand), E - 1u);
        if ((gidx & 31u) == lane) {
            used_mask |= ushort(1u << (gidx >> 5));
        }
        if (lane == 0u) {
            sel_ids[k] = int(gidx);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float w = 0.0f;
    int my_id = 0;
    if (lane < p.K) {
        my_id = sel_ids[lane];
        w = probs[uint(my_id)];
    }
    float w_sum = 0.0f;
    for (uint k = 0; k < p.K; ++k) {
        w_sum += simd_shuffle(w, ushort(k));
    }
    if (lane < p.K) {
        const float scale = (p.renorm != 0u && w_sum > 0.0f) ? (p.route_scale / w_sum) : p.route_scale;
        out_ids[size_t(tgid) * size_t(p.K) + lane] = my_id;
        out_weights[size_t(tgid) * size_t(p.K) + lane] = w * scale;
    }
}

// 0-ULP MLX-matched BF16-output Softmax Top-K Router (parallel simdgroup register Top-K).
kernel void qs_llm_moe_route_topk_bf16_out_bf16(
    const device bfloat16_t* logits [[buffer(0)]],
    const device float* bias        [[buffer(1)]],
    device int* out_ids             [[buffer(2)]],
    device bfloat16_t* out_weights  [[buffer(3)]],
    constant QsMoeRouteParams& p    [[buffer(4)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]]) {
    if (tgid >= p.M) return;
    const uint E = p.E;
    const device bfloat16_t* row = logits + size_t(tgid) * size_t(E);

    threadgroup float rk[512];
    threadgroup int sel_ids[16];

    float mine[16];
    const uint epl = (E + 31u) >> 5;
    for (uint i = 0; i < epl; ++i) {
        const uint e = lane + (i << 5);
        if (e < E) {
            const float v = float(row[e]);
            rk[e] = v;
            mine[i] = (p.has_bias != 0u) ? (v + bias[e]) : v;
        } else {
            mine[i] = -3.402823466e+38f;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Exact 4-wide virtual-thread softmax reduction tree matching MLX `softmax_single_row`.
    const uint vt_tot = (E + 3u) >> 2;
    const uint simds = (vt_tot + 31u) >> 5;
    float lane_max = -3.402823466e+38f;
    for (uint g = 0; g < simds; ++g) {
        const uint vt = (g << 5) + lane;
        float m = -3.402823466e+38f;
        for (uint j = 0; j < 4u; ++j) {
            const uint e = (vt << 2) + j;
            if (e < E) m = metal::max(m, rk[e]);
        }
        const float mg = simd_max(m);
        if (lane == g) lane_max = mg;
    }
    const float smax = simd_max(lane_max);

    float lane_sum = 0.0f;
    for (uint g = 0; g < simds; ++g) {
        const uint vt = (g << 5) + lane;
        float acc = 0.0f;
        for (uint j = 0; j < 4u; ++j) {
            const uint e = (vt << 2) + j;
            acc += (e < E) ? metal::fast::exp(rk[e] - smax) : 0.0f;
        }
        const float pg = simd_sum(acc);
        if (lane == g) lane_sum = pg;
    }
    const float snorm = 1.0f / simd_sum(lane_sum);

    // Parallel simdgroup register Top-K selection (32 lanes, strict lowest-index tie break).
    ushort used_mask = 0u;
    for (uint k = 0; k < p.K; ++k) {
        float best = -3.402823466e+38f;
        uint bslot = 0xffffffffu;
        bool have = false;
        for (uint i = 0; i < epl; ++i) {
            const uint e = lane + (i << 5);
            if (e < E && ((used_mask & (1u << i)) == 0u)) {
                if (!have || mine[i] > best) {
                    have = true;
                    best = mine[i];
                    bslot = i;
                }
            }
        }
        const float gmax = simd_max(have ? best : -3.402823466e+38f);
        const uint cand = (have && best == gmax) ? (lane + (bslot << 5)) : 0xffffffffu;
        const uint gidx = metal::min(simd_min(cand), E - 1u);
        if ((gidx & 31u) == lane) {
            used_mask |= ushort(1u << (gidx >> 5));
        }
        if (lane == 0u) {
            sel_ids[k] = int(gidx);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float w = 0.0f;
    int my_id = 0;
    if (lane < p.K) {
        my_id = sel_ids[lane];
        w = float(bfloat16_t(metal::fast::exp(rk[uint(my_id)] - smax) * snorm));
    }
    float tot = 0.0f;
    for (uint k = 0; k < p.K; ++k) {
        tot = float(bfloat16_t(simd_shuffle(w, ushort(k)) + tot));
    }
    if (lane < p.K) {
        const float out_w = (p.renorm != 0u && tot > 0.0f) ? (w / float(bfloat16_t(tot))) * p.route_scale : (w * p.route_scale);
        out_ids[size_t(tgid) * size_t(p.K) + lane] = my_id;
        out_weights[size_t(tgid) * size_t(p.K) + lane] = bfloat16_t(out_w);
    }
}

// ---------------------------------------------------------------------------
// 6. Deterministic Parallel Greedy Argmax (`qs_llm_greedy_argmax_bf16`, `_f32`)
//    logits [B, V] -> out_ids [B] i32, out_vals [B] f32.
//    1 TG (256 threads) per row b; strict lowest-index tie breaking.
// ---------------------------------------------------------------------------
struct QsArgmaxParams {
    uint B;
    uint V;
};

kernel void qs_llm_greedy_argmax_bf16(
    const device bfloat16_t* logits [[buffer(0)]],
    device int* out_ids             [[buffer(1)]],
    device float* out_vals          [[buffer(2)]],
    constant QsArgmaxParams& p      [[buffer(3)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]) {
    if (tgid >= p.B || p.V == 0u) return;
    const device bfloat16_t* row = logits + size_t(tgid) * size_t(p.V);

    threadgroup float tg_val[256];
    threadgroup uint tg_idx[256];

    bool have = false;
    float best_v = 0.0f;
    uint best_i = 0u;
    for (uint v = tid; v < p.V; v += 256u) {
        const float fv = float(row[v]);
        if (!have || fv > best_v || (fv == best_v && v < best_i)) {
            have = true;
            best_v = fv;
            best_i = v;
        }
    }
    tg_val[tid] = best_v;
    tg_idx[tid] = have ? best_i : 0xffffffffu;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            const uint i_other = tg_idx[tid + stride];
            if (i_other != 0xffffffffu) {
                const uint i_me = tg_idx[tid];
                const float v_other = tg_val[tid + stride];
                const float v_me = tg_val[tid];
                if (i_me == 0xffffffffu || v_other > v_me || (v_other == v_me && i_other < i_me)) {
                    tg_val[tid] = v_other;
                    tg_idx[tid] = i_other;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        out_ids[tgid] = int(tg_idx[0]);
        out_vals[tgid] = tg_val[0];
    }
}

kernel void qs_llm_greedy_argmax_f32(
    const device float* logits [[buffer(0)]],
    device int* out_ids        [[buffer(1)]],
    device float* out_vals     [[buffer(2)]],
    constant QsArgmaxParams& p [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]) {
    if (tgid >= p.B || p.V == 0u) return;
    const device float* row = logits + size_t(tgid) * size_t(p.V);

    threadgroup float tg_val[256];
    threadgroup uint tg_idx[256];

    bool have = false;
    float best_v = 0.0f;
    uint best_i = 0u;
    for (uint v = tid; v < p.V; v += 256u) {
        const float fv = row[v];
        if (!have || fv > best_v || (fv == best_v && v < best_i)) {
            have = true;
            best_v = fv;
            best_i = v;
        }
    }
    tg_val[tid] = best_v;
    tg_idx[tid] = have ? best_i : 0xffffffffu;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            const uint i_other = tg_idx[tid + stride];
            if (i_other != 0xffffffffu) {
                const uint i_me = tg_idx[tid];
                const float v_other = tg_val[tid + stride];
                const float v_me = tg_val[tid];
                if (i_me == 0xffffffffu || v_other > v_me || (v_other == v_me && i_other < i_me)) {
                    tg_val[tid] = v_other;
                    tg_idx[tid] = i_other;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        out_ids[tgid] = int(tg_idx[0]);
        out_vals[tgid] = tg_val[0];
    }
}

// ---------------------------------------------------------------------------
// 7. GDN / DeltaNet Recurrent State Step (`qs_llm_gdn_step_bf16`)
//    Updates S [B, H, DK, DV] f32 in-place:
//      S = decay * S
//      pred = S^T @ k
//      S += k @ (beta * (v - pred))^T
//      out = S^T @ q
//    1 TG (32 threads) per (dv_col, h, b) for DK <= 256.
// ---------------------------------------------------------------------------
struct QsGdnStepParams {
    uint B;
    uint H;
    uint DK;
    uint DV;
};

kernel void qs_llm_gdn_step_bf16(
    const device bfloat16_t* Q     [[buffer(0)]], // [B, H, DK]
    const device bfloat16_t* K     [[buffer(1)]], // [B, H, DK]
    const device bfloat16_t* V     [[buffer(2)]], // [B, H, DV]
    const device float* decay      [[buffer(3)]], // [B, H]
    const device float* beta       [[buffer(4)]], // [B, H]
    device float* state            [[buffer(5)]], // [B, H, DV, DK] (row-major by dv for coalesced DK!)
    device bfloat16_t* out         [[buffer(6)]], // [B, H, DV]
    constant QsGdnStepParams& p    [[buffer(7)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]]) {
    const uint dv = tgid.x;
    const uint h = tgid.y;
    const uint b = tgid.z;
    if (dv >= p.DV || h >= p.H || b >= p.B) return;

    const size_t bh = size_t(b) * size_t(p.H) + size_t(h);
    const device bfloat16_t* q_ptr = Q + bh * size_t(p.DK);
    const device bfloat16_t* k_ptr = K + bh * size_t(p.DK);
    const float v_val = float(V[bh * size_t(p.DV) + dv]);
    const float g_val = decay[bh];
    const float b_val = beta[bh];
    device float* s_row = state + (bh * size_t(p.DV) + dv) * size_t(p.DK);

    float pred = 0.0f;
    for (uint dk = lane; dk < p.DK; dk += 32u) {
        const float s_dec = s_row[dk] * g_val;
        s_row[dk] = s_dec;
        pred = metal::fma(s_dec, float(k_ptr[dk]), pred);
    }
    pred = simd_sum(pred);
    const float delta = b_val * (v_val - pred);

    float out_v = 0.0f;
    for (uint dk = lane; dk < p.DK; dk += 32u) {
        const float s_new = metal::fma(float(k_ptr[dk]), delta, s_row[dk]);
        s_row[dk] = s_new;
        out_v = metal::fma(s_new, float(q_ptr[dk]), out_v);
    }
    out_v = simd_sum(out_v);
    if (lane == 0u) {
        out[bh * size_t(p.DV) + dv] = bfloat16_t(out_v);
    }
}

// One thread per output value. Accumulate experts in route order without atomics.
kernel void qs_llm_combine_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device float* weights [[buffer(1)]],
    device bfloat16_t* out [[buffer(2)]],
    constant uint* dims [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= dims[2] || gid.y >= dims[0]) return;
    float sum = 0;
    for (uint i = 0; i < dims[1]; ++i) {
        const size_t route = size_t(gid.y) * dims[1] + i;
        sum = metal::fma(float(x[route * dims[2] + gid.x]), weights[route], sum);
    }
    out[size_t(gid.y) * dims[2] + gid.x] = bfloat16_t(sum);
}
