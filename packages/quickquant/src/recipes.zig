//! Production mixed-precision quantization recipes, O(N*M) non-recursive glob matcher,
//! tensor format resolution, and deterministic JSON plan serialization (`quick-quant`).

const std = @import("std");
const formats = @import("formats.zig");

const Allocator = std.mem.Allocator;

pub const TensorRule = struct {
    pattern: []const u8,
    format: formats.QuantFormat,
    use_gptq: bool = false,
    use_awq: bool = false,
};

pub const QuantRecipe = struct {
    name: []const u8,
    description: []const u8,
    default_format: formats.QuantFormat,
    keep_1d_format: formats.QuantFormat = .bf16,
    min_quant_cols: usize = 256,
    rules: []const TensorRule,
};

pub const TensorDecision = struct {
    format: formats.QuantFormat,
    use_gptq: bool = false,
    use_awq: bool = false,
};

pub const PlanEntry = struct {
    name: []const u8,
    ndim: u8,
    num_params: u64,
    src_bytes: u64,
    dst_bytes: u64,
    format: formats.QuantFormat,
    use_gptq: bool = false,
    use_awq: bool = false,
};

/// Non-recursive glob matcher supporting `*` (0+ bytes) and `?` (any 1 byte).
/// Guaranteed O(N*M) worst-case time and O(1) stack/heap space (never stack-overflows).
pub fn matchGlob(pattern: []const u8, text: []const u8) bool {
    var pi: usize = 0;
    var ti: usize = 0;
    var star_pi: ?usize = null;
    var star_ti: usize = 0;

    while (ti < text.len) {
        if (pi < pattern.len and (pattern[pi] == '?' or pattern[pi] == text[ti])) {
            pi += 1;
            ti += 1;
        } else if (pi < pattern.len and pattern[pi] == '*') {
            star_pi = pi;
            pi += 1;
            star_ti = ti;
        } else if (star_pi) |sp| {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }

    while (pi < pattern.len and pattern[pi] == '*') : (pi += 1) {}
    return pi == pattern.len;
}

const hint4l_rp_rules = [_]TensorRule{
    .{ .pattern = "*norm*", .format = .bf16 },
    .{ .pattern = "*conv1d*", .format = .bf16 },
    .{ .pattern = "*A_log*", .format = .bf16 },
    .{ .pattern = "*dt_bias*", .format = .bf16 },
    .{ .pattern = "*embed*", .format = .bf16 },
    .{ .pattern = "*lm_head*", .format = .bf16 },
    .{ .pattern = "*wte*", .format = .bf16 },
    .{ .pattern = "*shared_expert_gate*", .format = .bf16 },
    .{ .pattern = "*router*", .format = .bf16 },
    .{ .pattern = "*mlp.gate.weight", .format = .bf16 },
    .{ .pattern = "*mlp.gate", .format = .bf16 },
    .{ .pattern = "*block_sparse_moe.gate*", .format = .bf16 },
    .{ .pattern = "*shared_expert*", .format = .hint8_h256 },
    .{ .pattern = "*experts*", .format = .hint4l_g16_h256, .use_gptq = true },
    .{ .pattern = "*switch_mlp*", .format = .hint4l_g16_h256, .use_gptq = true },
    .{ .pattern = "*block_sparse_moe*", .format = .hint4l_g16_h256, .use_gptq = true },
    .{ .pattern = "*self_attn*", .format = .hint8_h256 },
    .{ .pattern = "*linear_attn*", .format = .hint8_h256 },
    .{ .pattern = "*gdn*", .format = .hint8_h256 },
    .{ .pattern = "*q_proj*", .format = .hint8_h256 },
    .{ .pattern = "*k_proj*", .format = .hint8_h256 },
    .{ .pattern = "*v_proj*", .format = .hint8_h256 },
    .{ .pattern = "*o_proj*", .format = .hint8_h256 },
    .{ .pattern = "*in_proj*", .format = .hint8_h256 },
    .{ .pattern = "*out_proj*", .format = .hint8_h256 },
};

const hint8_uniform_rules = [_]TensorRule{
    .{ .pattern = "*norm*", .format = .bf16 },
    .{ .pattern = "*conv1d*", .format = .bf16 },
    .{ .pattern = "*A_log*", .format = .bf16 },
    .{ .pattern = "*dt_bias*", .format = .bf16 },
    .{ .pattern = "*embed*", .format = .bf16 },
    .{ .pattern = "*lm_head*", .format = .bf16 },
    .{ .pattern = "*wte*", .format = .bf16 },
    .{ .pattern = "*shared_expert_gate*", .format = .bf16 },
    .{ .pattern = "*router*", .format = .bf16 },
    .{ .pattern = "*mlp.gate.weight", .format = .bf16 },
    .{ .pattern = "*mlp.gate", .format = .bf16 },
    .{ .pattern = "*block_sparse_moe.gate*", .format = .bf16 },
};

const mlx_q4_mixed_rules = [_]TensorRule{
    .{ .pattern = "*norm*", .format = .bf16 },
    .{ .pattern = "*conv1d*", .format = .bf16 },
    .{ .pattern = "*shared_expert_gate*", .format = .bf16 },
    .{ .pattern = "*router*", .format = .bf16 },
    .{ .pattern = "*mlp.gate.weight", .format = .bf16 },
    .{ .pattern = "*mlp.gate", .format = .bf16 },
    .{ .pattern = "*block_sparse_moe.gate*", .format = .bf16 },
    .{ .pattern = "*embed*", .format = .mlx_q8_g64 },
    .{ .pattern = "*lm_head*", .format = .mlx_q8_g64 },
    .{ .pattern = "*wte*", .format = .mlx_q8_g64 },
    .{ .pattern = "*self_attn*", .format = .mlx_q8_g64 },
    .{ .pattern = "*linear_attn*", .format = .mlx_q8_g64 },
    .{ .pattern = "*gdn*", .format = .mlx_q8_g64 },
    .{ .pattern = "*q_proj*", .format = .mlx_q8_g64 },
    .{ .pattern = "*k_proj*", .format = .mlx_q8_g64 },
    .{ .pattern = "*v_proj*", .format = .mlx_q8_g64 },
    .{ .pattern = "*o_proj*", .format = .mlx_q8_g64 },
    .{ .pattern = "*qkv_proj*", .format = .mlx_q8_g64 },
    .{ .pattern = "*experts*", .format = .mlx_q4_g64 },
    .{ .pattern = "*mlp*", .format = .mlx_q4_g64 },
};

const gguf_q4_k_m_rules = [_]TensorRule{
    .{ .pattern = "*norm*", .format = .bf16 },
    .{ .pattern = "*conv1d*", .format = .bf16 },
    .{ .pattern = "*shared_expert_gate*", .format = .bf16 },
    .{ .pattern = "*router*", .format = .bf16 },
    .{ .pattern = "*mlp.gate.weight", .format = .bf16 },
    .{ .pattern = "*mlp.gate", .format = .bf16 },
    .{ .pattern = "*block_sparse_moe.gate*", .format = .bf16 },
    .{ .pattern = "*embed*", .format = .gguf_q6_k },
    .{ .pattern = "*token_embd*", .format = .gguf_q6_k },
    .{ .pattern = "*lm_head*", .format = .gguf_q6_k },
    .{ .pattern = "*output.weight", .format = .gguf_q6_k },
    .{ .pattern = "*v_proj*", .format = .gguf_q6_k },
    .{ .pattern = "*attn_v*", .format = .gguf_q6_k },
    .{ .pattern = "*down_proj*", .format = .gguf_q6_k },
    .{ .pattern = "*ffn_down*", .format = .gguf_q6_k },
};

const fp8_block128_rules = [_]TensorRule{
    .{ .pattern = "*norm*", .format = .bf16 },
    .{ .pattern = "*conv1d*", .format = .bf16 },
    .{ .pattern = "*embed*", .format = .bf16 },
    .{ .pattern = "*lm_head*", .format = .bf16 },
    .{ .pattern = "*wte*", .format = .bf16 },
    .{ .pattern = "*shared_expert_gate*", .format = .bf16 },
    .{ .pattern = "*router*", .format = .bf16 },
    .{ .pattern = "*mlp.gate.weight", .format = .bf16 },
    .{ .pattern = "*mlp.gate", .format = .bf16 },
    .{ .pattern = "*block_sparse_moe.gate*", .format = .bf16 },
    .{ .pattern = "*e_score_correction_bias*", .format = .bf16 },
};

const nvfp4_blackwell_rules = [_]TensorRule{
    .{ .pattern = "*norm*", .format = .bf16 },
    .{ .pattern = "*conv1d*", .format = .bf16 },
    .{ .pattern = "*embed*", .format = .bf16 },
    .{ .pattern = "*lm_head*", .format = .bf16 },
    .{ .pattern = "*wte*", .format = .bf16 },
    .{ .pattern = "*shared_expert_gate*", .format = .bf16 },
    .{ .pattern = "*router*", .format = .bf16 },
    .{ .pattern = "*mlp.gate.weight", .format = .bf16 },
    .{ .pattern = "*mlp.gate", .format = .bf16 },
    .{ .pattern = "*block_sparse_moe.gate*", .format = .bf16 },
    .{ .pattern = "*self_attn*", .format = .fp8_e4m3 },
    .{ .pattern = "*linear_attn*", .format = .fp8_e4m3 },
    .{ .pattern = "*gdn*", .format = .fp8_e4m3 },
    .{ .pattern = "*q_proj*", .format = .fp8_e4m3 },
    .{ .pattern = "*k_proj*", .format = .fp8_e4m3 },
    .{ .pattern = "*v_proj*", .format = .fp8_e4m3 },
    .{ .pattern = "*o_proj*", .format = .fp8_e4m3 },
    .{ .pattern = "*qkv_proj*", .format = .fp8_e4m3 },
    .{ .pattern = "*experts*", .format = .nvfp4 },
    .{ .pattern = "*mlp*", .format = .nvfp4 },
};

const mxfp4_ocp_rules = [_]TensorRule{
    .{ .pattern = "*norm*", .format = .bf16 },
    .{ .pattern = "*conv1d*", .format = .bf16 },
    .{ .pattern = "*embed*", .format = .bf16 },
    .{ .pattern = "*lm_head*", .format = .bf16 },
    .{ .pattern = "*wte*", .format = .bf16 },
    .{ .pattern = "*shared_expert_gate*", .format = .bf16 },
    .{ .pattern = "*router*", .format = .bf16 },
    .{ .pattern = "*mlp.gate.weight", .format = .bf16 },
    .{ .pattern = "*mlp.gate", .format = .bf16 },
    .{ .pattern = "*block_sparse_moe.gate*", .format = .bf16 },
    .{ .pattern = "*self_attn*", .format = .mxfp8_e4m3 },
    .{ .pattern = "*linear_attn*", .format = .mxfp8_e4m3 },
    .{ .pattern = "*gdn*", .format = .mxfp8_e4m3 },
    .{ .pattern = "*q_proj*", .format = .mxfp8_e4m3 },
    .{ .pattern = "*k_proj*", .format = .mxfp8_e4m3 },
    .{ .pattern = "*v_proj*", .format = .mxfp8_e4m3 },
    .{ .pattern = "*o_proj*", .format = .mxfp8_e4m3 },
    .{ .pattern = "*qkv_proj*", .format = .mxfp8_e4m3 },
    .{ .pattern = "*experts*", .format = .mxfp4 },
    .{ .pattern = "*mlp*", .format = .mxfp4 },
};

const awq_int4_rules = [_]TensorRule{
    .{ .pattern = "*norm*", .format = .bf16 },
    .{ .pattern = "*conv1d*", .format = .bf16 },
    .{ .pattern = "*embed*", .format = .bf16 },
    .{ .pattern = "*lm_head*", .format = .bf16 },
    .{ .pattern = "*wte*", .format = .bf16 },
    .{ .pattern = "*shared_expert_gate*", .format = .bf16 },
    .{ .pattern = "*router*", .format = .bf16 },
    .{ .pattern = "*mlp.gate.weight", .format = .bf16 },
    .{ .pattern = "*mlp.gate", .format = .bf16 },
    .{ .pattern = "*block_sparse_moe.gate*", .format = .bf16 },
    .{ .pattern = "*", .format = .awq_int4_g128, .use_awq = true },
};

const bitnet_158_rules = [_]TensorRule{
    .{ .pattern = "*norm*", .format = .bf16 },
    .{ .pattern = "*conv1d*", .format = .bf16 },
    .{ .pattern = "*embed*", .format = .bf16 },
    .{ .pattern = "*lm_head*", .format = .bf16 },
    .{ .pattern = "*wte*", .format = .bf16 },
    .{ .pattern = "*shared_expert_gate*", .format = .bf16 },
    .{ .pattern = "*router*", .format = .bf16 },
    .{ .pattern = "*mlp.gate.weight", .format = .bf16 },
    .{ .pattern = "*mlp.gate", .format = .bf16 },
    .{ .pattern = "*block_sparse_moe.gate*", .format = .bf16 },
};

pub const ALL_RECIPES = [_]QuantRecipe{
    .{
        .name = "hint4l-rp",
        .description = "Qwen4 flagship: BF16 norms/router/embed/lm_head/shared_expert_gate, HINT8 attention/GDN/dense trunk, HINT4L-G16 GPTQ MoE experts",
        .default_format = .hint8_h256,
        .keep_1d_format = .bf16,
        .min_quant_cols = 256,
        .rules = &hint4l_rp_rules,
    },
    .{
        .name = "hint8-uniform",
        .description = "BF16 norms/router/embed/lm_head, HINT8 H256 across all linear layers",
        .default_format = .hint8_h256,
        .keep_1d_format = .bf16,
        .min_quant_cols = 256,
        .rules = &hint8_uniform_rules,
    },
    .{
        .name = "mlx-q4-mixed",
        .description = "BF16 norms/router, MLX Q8-G64 attention/embed/lm_head, MLX Q4-G64 FFN/MoE",
        .default_format = .mlx_q4_g64,
        .keep_1d_format = .bf16,
        .min_quant_cols = 256,
        .rules = &mlx_q4_mixed_rules,
    },
    .{
        .name = "gguf-q4-k-m",
        .description = "llama.cpp Q4_K_M: BF16 norms/router, Q6_K v_proj/down_proj/lm_head/embed, Q4_K everything else",
        .default_format = .gguf_q4_k,
        .keep_1d_format = .bf16,
        .min_quant_cols = 256,
        .rules = &gguf_q4_k_m_rules,
    },
    .{
        .name = "fp8-block128",
        .description = "DeepSeek V3 / Hopper FP8 E4M3FN block-128 linear layers + BF16 norms/router/embed/lm_head",
        .default_format = .fp8_e4m3,
        .keep_1d_format = .bf16,
        .min_quant_cols = 256,
        .rules = &fp8_block128_rules,
    },
    .{
        .name = "nvfp4-blackwell",
        .description = "NVIDIA Blackwell NVFP4 FFN/MoE + FP8 E4M3 attention + BF16 norms/router/embed/lm_head",
        .default_format = .nvfp4,
        .keep_1d_format = .bf16,
        .min_quant_cols = 256,
        .rules = &nvfp4_blackwell_rules,
    },
    .{
        .name = "mxfp4-ocp",
        .description = "OCP MXFP4 FFN/MoE + MXFP8 E4M3 attention + BF16 norms/router/embed/lm_head",
        .default_format = .mxfp4,
        .keep_1d_format = .bf16,
        .min_quant_cols = 256,
        .rules = &mxfp4_ocp_rules,
    },
    .{
        .name = "awq-int4",
        .description = "AWQ INT4 group-128 with activation-aware scaling + BF16 norms/router/embed/lm_head",
        .default_format = .awq_int4_g128,
        .keep_1d_format = .bf16,
        .min_quant_cols = 256,
        .rules = &awq_int4_rules,
    },
    .{
        .name = "bitnet-158",
        .description = "BitNet b1.58 ternary I2_S linear layers + BF16 norms/router/embed/lm_head",
        .default_format = .bitnet_i2_s,
        .keep_1d_format = .bf16,
        .min_quant_cols = 256,
        .rules = &bitnet_158_rules,
    },
};

/// Looks up one of the built-in production quantization recipes by canonical name.
pub fn builtinRecipe(name: []const u8) ?QuantRecipe {
    for (ALL_RECIPES) |r| {
        if (std.mem.eql(u8, r.name, name)) return r;
    }
    return null;
}

fn isUnquantizedFloat(fmt: formats.QuantFormat) bool {
    return fmt == .bf16 or fmt == .fp16;
}

/// Resolves the target quantization format and calibration algorithm flags (`use_gptq`, `use_awq`)
/// for a single tensor under `recipe`.
pub fn resolveTensorFormat(
    recipe: QuantRecipe,
    tensor_name: []const u8,
    ndim: u8,
    last_dim: usize,
) TensorDecision {
    if (ndim < 2) {
        return .{ .format = recipe.keep_1d_format };
    }

    var decision: TensorDecision = .{ .format = recipe.default_format };
    for (recipe.rules) |rule| {
        if (matchGlob(rule.pattern, tensor_name)) {
            decision = .{
                .format = rule.format,
                .use_gptq = rule.use_gptq,
                .use_awq = rule.use_awq,
            };
            break;
        }
    }

    if (!isUnquantizedFloat(decision.format) and
        (last_dim < recipe.min_quant_cols or (last_dim % decision.format.blockSize()) != 0))
    {
        return .{ .format = recipe.keep_1d_format };
    }
    return decision;
}

/// Estimates packed serialized byte size for a tensor of `num_params` elements in `fmt`.
pub fn estimateTensorBytes(fmt: formats.QuantFormat, num_params: u64) u64 {
    const bs: u64 = @intCast(fmt.blockSize());
    const bb: u64 = @intCast(fmt.blockBytes());
    const blocks = (num_params +| (bs - 1)) / bs;
    return blocks *| bb;
}

fn writeJsonString(w: *std.Io.Writer, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |ch| {
        switch (ch) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            0x08 => try w.writeAll("\\b"),
            0x0c => try w.writeAll("\\f"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            else => {
                if (ch < 0x20) {
                    try w.print("\\u{x:0>4}", .{ch});
                } else {
                    try w.writeByte(ch);
                }
            },
        }
    }
    try w.writeByte('"');
}

/// Serializes a quantization plan to clean, deterministic JSON suitable for `qquant plan`.
pub fn serializePlanJson(
    allocator: Allocator,
    recipe_name: []const u8,
    entries: []const PlanEntry,
) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;

    var total_params: u64 = 0;
    var total_src_bytes: u64 = 0;
    var total_dst_bytes: u64 = 0;
    for (entries) |entry| {
        total_params +|= entry.num_params;
        total_src_bytes +|= entry.src_bytes;
        total_dst_bytes +|= entry.dst_bytes;
    }

    const effective_bpw: f64 = if (total_params == 0)
        0.0
    else
        (@as(f64, @floatFromInt(total_dst_bytes)) * 8.0) / @as(f64, @floatFromInt(total_params));

    try w.writeAll("{\n  \"recipe\": ");
    try writeJsonString(w, recipe_name);
    try w.print(",\n  \"num_tensors\": {d},\n", .{entries.len});
    try w.print("  \"total_params\": {d},\n", .{total_params});
    try w.print("  \"total_src_bytes\": {d},\n", .{total_src_bytes});
    try w.print("  \"total_dst_bytes\": {d},\n", .{total_dst_bytes});
    try w.print("  \"effective_bpw\": {d:.3},\n", .{effective_bpw});
    try w.writeAll("  \"tensors\": [");

    for (entries, 0..) |entry, idx| {
        if (idx > 0) try w.writeByte(',');
        try w.writeAll("\n    {\"name\": ");
        try writeJsonString(w, entry.name);
        try w.print(", \"ndim\": {d}, \"num_params\": {d}, \"src_bytes\": {d}, \"dst_bytes\": {d}, \"format\": ", .{
            entry.ndim,
            entry.num_params,
            entry.src_bytes,
            entry.dst_bytes,
        });
        try writeJsonString(w, entry.format.name());
        try w.print(", \"bpw\": {d:.3}, \"use_gptq\": {s}, \"use_awq\": {s}}}", .{
            entry.format.bitsPerWeight(),
            if (entry.use_gptq) "true" else "false",
            if (entry.use_awq) "true" else "false",
        });
    }

    if (entries.len > 0) {
        try w.writeAll("\n  ]\n}\n");
    } else {
        try w.writeAll("]\n}\n");
    }

    return aw.toOwnedSlice();
}
