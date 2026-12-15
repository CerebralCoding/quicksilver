//! Deterministic quantization & dequantization kernels for ALL major LLM weight formats:
//!
//! 1. **Unquantized / Floating-Point & FP8**:
//!    - `fp16` (IEEE-754 binary16), `bf16` (bfloat16)
//!    - `fp8_e4m3` (OCP FP8 E4M3FN, DeepSeek V3/R1 / Hopper block-128)
//!    - `fp8_e5m2` (OCP FP8 E5M2 block-128)
//! 2. **OCP Microscaling & NVIDIA Blackwell**:
//!    - `mxfp8_e4m3` (32x E4M3FN + E8M0 shared exponent)
//!    - `mxfp6_e3m2` (32x E3M2 6-bit + E8M0 shared exponent)
//!    - `mxfp4` (32x E2M1 4-bit + E8M0 shared exponent)
//!    - `nvfp4` (Blackwell NVFP4: 16x E2M1 + per-16 FP8 E4M3 micro-scale + per-256 F32 super-scale)
//! 3. **HINT / TurboNAX Hadamard-Rotated**:
//!    - `hint8_h256` (`I8-H256`: 256-pt WHT + symmetric INT8 + F32 scale)
//!    - `hint4l_g16_h256` (`L4G16-H256`: 256-pt WHT + 16x16 micro-grouped 4-bit + 6-bit micro-scales)
//!    - `hint4m_g32_h256` (`M4G32-H256`: 256-pt WHT + 8x32 micro-grouped 4-bit + 6-bit micro-scales)
//! 4. **MLX Affine Family**:
//!    - `mlx_q8_g64`, `mlx_q6_g64`, `mlx_q4_g64`, `mlx_q4_g32`, `mlx_q3_g64`, `mlx_q2_g64`
//! 5. **llama.cpp / GGUF Legacy & K-Quants**:
//!    - `gguf_q8_0`, `gguf_q6_k`, `gguf_q5_k`, `gguf_q4_k`, `gguf_q4_0`, `gguf_q3_k`, `gguf_q2_k`
//! 6. **AWQ / GPTQ, QLoRA NF4 & BitNet**:
//!    - `awq_int4_g128` (4-bit asymmetric group-128 + F16 scale + 4-bit zero-point)
//!    - `nf4_g64` (bitsandbytes / QLoRA 4-bit NormalFloat Gaussian quantile codebook, group-64)
//!    - `bitnet_i2_s` (BitNet b1.58 ternary `{-1, 0, +1}` + F32 absmean scale)

const std = @import("std");
const qs = @import("quicksilver");
const hadamard = @import("hadamard.zig");

pub const QuantFamily = enum {
    float_fp8,
    ocp_blackwell,
    hint_hadamard,
    mlx_affine,
    gguf_kquant,
    awq_nf4_bitnet,

    pub fn label(self: QuantFamily) []const u8 {
        return switch (self) {
            .float_fp8 => "Float / FP8",
            .ocp_blackwell => "OCP MX / Blackwell",
            .hint_hadamard => "HINT / Hadamard",
            .mlx_affine => "MLX Affine",
            .gguf_kquant => "GGUF / llama.cpp",
            .awq_nf4_bitnet => "AWQ / NF4 / BitNet",
        };
    }
};

pub const QuantFormat = enum {
    // Float & FP8
    fp16,
    bf16,
    fp8_e4m3,
    fp8_e5m2,
    // OCP Microscaling & NVIDIA Blackwell
    mxfp8_e4m3,
    mxfp6_e3m2,
    mxfp4,
    nvfp4,
    // HINT / TurboNAX Hadamard-Rotated
    hint8_h256,
    hint4l_g16_h256,
    hint4m_g32_h256,
    // MLX Affine
    mlx_q8_g64,
    mlx_q6_g64,
    mlx_q4_g64,
    mlx_q4_g32,
    mlx_q3_g64,
    mlx_q2_g64,
    // GGUF / llama.cpp
    gguf_q8_0,
    gguf_q6_k,
    gguf_q5_k,
    gguf_q4_k,
    gguf_q4_0,
    gguf_q3_k,
    gguf_q2_k,
    // AWQ / GPTQ, NF4 & BitNet
    awq_int4_g128,
    nf4_g64,
    bitnet_i2_s,

    pub const ALL = std.enums.values(QuantFormat);

    pub fn fromString(s: []const u8) ?QuantFormat {
        // Float / FP8
        if (std.mem.eql(u8, s, "fp16") or std.mem.eql(u8, s, "f16")) return .fp16;
        if (std.mem.eql(u8, s, "bf16")) return .bf16;
        if (std.mem.eql(u8, s, "fp8") or std.mem.eql(u8, s, "fp8_e4m3") or std.mem.eql(u8, s, "fp8_e4m3fn")) return .fp8_e4m3;
        if (std.mem.eql(u8, s, "fp8_e5m2")) return .fp8_e5m2;
        // OCP MX / Blackwell
        if (std.mem.eql(u8, s, "mxfp8") or std.mem.eql(u8, s, "mxfp8_e4m3")) return .mxfp8_e4m3;
        if (std.mem.eql(u8, s, "mxfp6") or std.mem.eql(u8, s, "mxfp6_e3m2")) return .mxfp6_e3m2;
        if (std.mem.eql(u8, s, "mxfp4")) return .mxfp4;
        if (std.mem.eql(u8, s, "nvfp4") or std.mem.eql(u8, s, "fp4")) return .nvfp4;
        // HINT / Hadamard
        if (std.mem.eql(u8, s, "hint8") or std.mem.eql(u8, s, "hint8_h256") or std.mem.eql(u8, s, "i8_h256")) return .hint8_h256;
        if (std.mem.eql(u8, s, "hint4l") or std.mem.eql(u8, s, "hint4l_g16_h256") or std.mem.eql(u8, s, "l4g16_h256")) return .hint4l_g16_h256;
        if (std.mem.eql(u8, s, "hint4m") or std.mem.eql(u8, s, "hint4m_g32_h256") or std.mem.eql(u8, s, "m4g32_h256")) return .hint4m_g32_h256;
        // MLX Affine
        if (std.mem.eql(u8, s, "mlx_q8_g64") or std.mem.eql(u8, s, "q8_g64") or std.mem.eql(u8, s, "mlx_q8")) return .mlx_q8_g64;
        if (std.mem.eql(u8, s, "mlx_q6_g64") or std.mem.eql(u8, s, "q6_g64") or std.mem.eql(u8, s, "mlx_q6")) return .mlx_q6_g64;
        if (std.mem.eql(u8, s, "mlx_q4_g64") or std.mem.eql(u8, s, "q4_g64") or std.mem.eql(u8, s, "q4") or std.mem.eql(u8, s, "mlx_q4")) return .mlx_q4_g64;
        if (std.mem.eql(u8, s, "mlx_q4_g32") or std.mem.eql(u8, s, "q4_g32")) return .mlx_q4_g32;
        if (std.mem.eql(u8, s, "mlx_q3_g64") or std.mem.eql(u8, s, "q3_g64") or std.mem.eql(u8, s, "mlx_q3")) return .mlx_q3_g64;
        if (std.mem.eql(u8, s, "mlx_q2_g64") or std.mem.eql(u8, s, "q2_g64") or std.mem.eql(u8, s, "mlx_q2")) return .mlx_q2_g64;
        // GGUF / llama.cpp
        if (std.mem.eql(u8, s, "gguf_q8_0") or std.mem.eql(u8, s, "q8_0") or std.mem.eql(u8, s, "Q8_0")) return .gguf_q8_0;
        if (std.mem.eql(u8, s, "gguf_q6_k") or std.mem.eql(u8, s, "q6_k") or std.mem.eql(u8, s, "Q6_K")) return .gguf_q6_k;
        if (std.mem.eql(u8, s, "gguf_q5_k") or std.mem.eql(u8, s, "q5_k") or std.mem.eql(u8, s, "q5_k_m") or std.mem.eql(u8, s, "Q5_K_M")) return .gguf_q5_k;
        if (std.mem.eql(u8, s, "gguf_q4_k") or std.mem.eql(u8, s, "q4_k") or std.mem.eql(u8, s, "q4_k_m") or std.mem.eql(u8, s, "Q4_K_M")) return .gguf_q4_k;
        if (std.mem.eql(u8, s, "gguf_q4_0") or std.mem.eql(u8, s, "q4_0") or std.mem.eql(u8, s, "Q4_0")) return .gguf_q4_0;
        if (std.mem.eql(u8, s, "gguf_q3_k") or std.mem.eql(u8, s, "q3_k") or std.mem.eql(u8, s, "q3_k_m") or std.mem.eql(u8, s, "Q3_K_M")) return .gguf_q3_k;
        if (std.mem.eql(u8, s, "gguf_q2_k") or std.mem.eql(u8, s, "q2_k") or std.mem.eql(u8, s, "Q2_K")) return .gguf_q2_k;
        // AWQ / GPTQ / NF4 / BitNet
        if (std.mem.eql(u8, s, "awq_int4_g128") or std.mem.eql(u8, s, "awq") or std.mem.eql(u8, s, "gptq") or std.mem.eql(u8, s, "int4_g128")) return .awq_int4_g128;
        if (std.mem.eql(u8, s, "nf4_g64") or std.mem.eql(u8, s, "nf4") or std.mem.eql(u8, s, "bnb_nf4")) return .nf4_g64;
        if (std.mem.eql(u8, s, "bitnet_i2_s") or std.mem.eql(u8, s, "bitnet") or std.mem.eql(u8, s, "i2_s") or std.mem.eql(u8, s, "ternary")) return .bitnet_i2_s;
        return null;
    }

    pub fn family(self: QuantFormat) QuantFamily {
        return switch (self) {
            .fp16, .bf16, .fp8_e4m3, .fp8_e5m2 => .float_fp8,
            .mxfp8_e4m3, .mxfp6_e3m2, .mxfp4, .nvfp4 => .ocp_blackwell,
            .hint8_h256, .hint4l_g16_h256, .hint4m_g32_h256 => .hint_hadamard,
            .mlx_q8_g64, .mlx_q6_g64, .mlx_q4_g64, .mlx_q4_g32, .mlx_q3_g64, .mlx_q2_g64 => .mlx_affine,
            .gguf_q8_0, .gguf_q6_k, .gguf_q5_k, .gguf_q4_k, .gguf_q4_0, .gguf_q3_k, .gguf_q2_k => .gguf_kquant,
            .awq_int4_g128, .nf4_g64, .bitnet_i2_s => .awq_nf4_bitnet,
        };
    }

    /// Elements per quantization block / super-block.
    pub fn blockSize(self: QuantFormat) usize {
        return switch (self) {
            .fp16, .bf16 => 1,
            .fp8_e4m3, .fp8_e5m2 => 128,
            .mxfp8_e4m3, .mxfp6_e3m2, .mxfp4 => 32,
            .nvfp4 => 256,
            .hint8_h256, .hint4l_g16_h256, .hint4m_g32_h256 => 256,
            .mlx_q8_g64, .mlx_q6_g64, .mlx_q4_g64, .mlx_q3_g64, .mlx_q2_g64 => 64,
            .mlx_q4_g32 => 32,
            .gguf_q8_0, .gguf_q4_0 => 32,
            .gguf_q6_k, .gguf_q5_k, .gguf_q4_k, .gguf_q3_k, .gguf_q2_k => 256,
            .awq_int4_g128 => 128,
            .nf4_g64 => 64,
            .bitnet_i2_s => 256,
        };
    }

    /// Packed serialized byte size per quantization block.
    pub fn blockBytes(self: QuantFormat) usize {
        return switch (self) {
            .fp16, .bf16 => 2,
            .fp8_e4m3, .fp8_e5m2 => 132, // 128 bytes + 4B F32 scale
            .mxfp8_e4m3 => 33, // 32 bytes + 1B E8M0
            .mxfp6_e3m2 => 25, // 24 bytes (32*6/8) + 1B E8M0
            .mxfp4 => 17, // 16 bytes + 1B E8M0
            .nvfp4 => 148, // 128 bytes (256*4/8) + 16B FP8 E4M3 micro-scales + 4B F32 super-scale
            .hint8_h256 => 260, // 256B i8 + 4B F32 scale
            .hint4l_g16_h256 => 144, // 128B nibbles + 12B packed 6-bit micro-scales + 4B F32 super-scale
            .hint4m_g32_h256 => 138, // 128B nibbles + 6B packed 6-bit micro-scales + 4B F32 super-scale
            .mlx_q8_g64 => 68, // 64B + 2B bf16 scale + 2B bf16 bias
            .mlx_q6_g64 => 52, // 48B + 2B + 2B
            .mlx_q4_g64 => 36, // 32B + 2B + 2B
            .mlx_q4_g32 => 20, // 16B + 2B + 2B
            .mlx_q3_g64 => 28, // 24B + 2B + 2B
            .mlx_q2_g64 => 20, // 16B + 2B + 2B
            .gguf_q8_0 => 34, // 2B f16 d + 32B i8
            .gguf_q6_k => 210, // 128B ql + 64B qh + 16B scales + 2B f16 d
            .gguf_q5_k => 176, // 2B d + 2B dmin + 12B scales + 32B qh + 128B qs
            .gguf_q4_k => 144, // 2B d + 2B dmin + 12B scales + 128B qs
            .gguf_q4_0 => 18, // 2B f16 d + 16B qs
            .gguf_q3_k => 110, // 32B hmask + 64B qs + 12B scales + 2B f16 d
            .gguf_q2_k => 84, // 16B scales + 64B qs + 2B d + 2B dmin
            .awq_int4_g128 => 67, // 64B packed nibbles + 2B f16 scale + 1B zp
            .nf4_g64 => 34, // 32B packed nibbles + 2B f16 absmax
            .bitnet_i2_s => 68, // 64B packed 2-bit ternary + 4B F32 gamma
        };
    }

    pub fn bitsPerWeight(self: QuantFormat) f64 {
        return (@as(f64, @floatFromInt(self.blockBytes())) * 8.0) / @as(f64, @floatFromInt(self.blockSize()));
    }

    pub fn name(self: QuantFormat) []const u8 {
        return @tagName(self);
    }
};

pub const ErrorMetrics = struct {
    rmse: f64,
    max_abs: f64,
    snr_db: f64,
    cosine_sim: f64,
};

pub fn computeErrorMetrics(ref: []const f32, approx: []const f32) ErrorMetrics {
    const n = @min(ref.len, approx.len);
    if (n == 0) return .{ .rmse = 0, .max_abs = 0, .snr_db = 999.0, .cosine_sim = 1.0 };

    var mse_sum: f64 = 0.0;
    var sig_sum: f64 = 0.0;
    var app_sum: f64 = 0.0;
    var dot_sum: f64 = 0.0;
    var max_err: f64 = 0.0;
    for (0..n) |i| {
        const r: f64 = ref[i];
        const a: f64 = approx[i];
        const d = r - a;
        const ad = @abs(d);
        if (ad > max_err) max_err = ad;
        mse_sum += d * d;
        sig_sum += r * r;
        app_sum += a * a;
        dot_sum += r * a;
    }
    const rmse = @sqrt(mse_sum / @as(f64, @floatFromInt(n)));
    const snr_db = if (mse_sum <= 1e-30) 999.0 else 10.0 * @log10(sig_sum / mse_sum);
    const denom = @sqrt(sig_sum * app_sum);
    const cos = if (denom <= 1e-30) 1.0 else dot_sum / denom;
    return .{
        .rmse = rmse,
        .max_abs = max_err,
        .snr_db = snr_db,
        .cosine_sim = cos,
    };
}

// ═══════════════════════════════════════════════════════════════════════════
// Shared Scalar FP8 / FP6 / FP4 / E8M0 / F16 Codecs (Bit-Exact OCP Standards)
// ═══════════════════════════════════════════════════════════════════════════

/// Decode OCP FP8 E4M3FN (`1 sign, 4 exp bias=7, 3 mant, no Inf, 0x7F/0xFF=NaN`).
pub fn decodeFp8E4M3(bits: u8) f32 {
    const sign: f32 = if ((bits & 0x80) != 0) -1.0 else 1.0;
    const exp: u8 = (bits >> 3) & 0xF;
    const mant: u8 = bits & 0x7;
    if (exp == 0xF and mant == 0x7) return std.math.nan(f32);
    if (exp == 0) {
        // Subnormal: 2^-6 * (mant / 8) = mant * 2^-9
        return sign * (@as(f32, @floatFromInt(mant)) * std.math.ldexp(@as(f32, 1.0), -9));
    }
    const val = (1.0 + @as(f32, @floatFromInt(mant)) / 8.0) * std.math.ldexp(@as(f32, 1.0), @as(i32, exp) - 7);
    return sign * val;
}

/// Encode f32 to OCP FP8 E4M3FN (saturating at ±448.0, round-to-nearest-even).
pub fn encodeFp8E4M3(val: f32) u8 {
    if (std.math.isNan(val)) return 0x7F;
    const sign: u8 = if (std.math.signbit(val)) 0x80 else 0x00;
    const a = @min(@abs(val), 448.0);
    if (a == 0.0) return sign;

    // Subnormal threshold: 2^-6 = 0.015625
    const min_normal: f32 = 0.015625;
    if (a < min_normal) {
        const scaled = a * 512.0; // a / 2^-9
        const q: u32 = @intFromFloat(@round(scaled));
        if (q >= 8) return sign | (1 << 3); // promoted to smallest normal
        return sign | @as(u8, @intCast(q));
    }

    const fb: u32 = @bitCast(a);
    const f_exp: i32 = @as(i32, @intCast((fb >> 23) & 0xFF)) - 127;
    const f_mant: u32 = fb & 0x7FFFFF;
    var e4: i32 = f_exp + 7;
    // Round 23-bit mantissa down to 3 bits (round-to-nearest-even).
    var m3: u32 = f_mant >> 20;
    const rem: u32 = f_mant & 0xFFFFF;
    if (rem > 0x80000 or (rem == 0x80000 and (m3 & 1) != 0)) {
        m3 += 1;
        if (m3 == 8) {
            m3 = 0;
            e4 += 1;
        }
    }
    if (e4 > 15 or (e4 == 15 and m3 >= 7)) {
        // Max finite E4M3FN = exp 15, mant 6 (448.0).
        return sign | (15 << 3) | 6;
    }
    if (e4 < 1) return sign;
    return sign | (@as(u8, @intCast(e4)) << 3) | @as(u8, @intCast(m3));
}

/// Decode OCP FP8 E5M2 (`1 sign, 5 exp bias=15, 2 mant`).
pub fn decodeFp8E5M2(bits: u8) f32 {
    const sign: f32 = if ((bits & 0x80) != 0) -1.0 else 1.0;
    const exp: u8 = (bits >> 2) & 0x1F;
    const mant: u8 = bits & 0x3;
    if (exp == 0x1F) {
        return if (mant == 0) sign * std.math.inf(f32) else std.math.nan(f32);
    }
    if (exp == 0) {
        return sign * (@as(f32, @floatFromInt(mant)) * std.math.ldexp(@as(f32, 1.0), -16));
    }
    const val = (1.0 + @as(f32, @floatFromInt(mant)) / 4.0) * std.math.ldexp(@as(f32, 1.0), @as(i32, exp) - 15);
    return sign * val;
}

/// Encode f32 to OCP FP8 E5M2 (saturating at ±57344.0).
pub fn encodeFp8E5M2(val: f32) u8 {
    if (std.math.isNan(val)) return 0x7F;
    const sign: u8 = if (std.math.signbit(val)) 0x80 else 0x00;
    const a = @min(@abs(val), 57344.0);
    if (a == 0.0) return sign;
    const min_normal = std.math.ldexp(@as(f32, 1.0), -14);
    if (a < min_normal) {
        const q: u32 = @intFromFloat(@round(a * 65536.0));
        if (q >= 4) return sign | (1 << 2);
        return sign | @as(u8, @intCast(q));
    }
    const fb: u32 = @bitCast(a);
    const f_exp: i32 = @as(i32, @intCast((fb >> 23) & 0xFF)) - 127;
    const f_mant: u32 = fb & 0x7FFFFF;
    var e5: i32 = f_exp + 15;
    var m2: u32 = f_mant >> 21;
    const rem: u32 = f_mant & 0x1FFFFF;
    if (rem > 0x100000 or (rem == 0x100000 and (m2 & 1) != 0)) {
        m2 += 1;
        if (m2 == 4) {
            m2 = 0;
            e5 += 1;
        }
    }
    if (e5 >= 31) return sign | (30 << 2) | 3; // 57344.0
    if (e5 < 1) return sign;
    return sign | (@as(u8, @intCast(e5)) << 2) | @as(u8, @intCast(m2));
}

/// Decode OCP FP6 E3M2 (`1 sign, 3 exp bias=3, 2 mant`, max=28.0).
pub fn decodeFp6E3M2(code: u6) f32 {
    const sign: f32 = if ((code & 0x20) != 0) -1.0 else 1.0;
    const exp: u8 = @intCast((code >> 2) & 0x7);
    const mant: u8 = @intCast(code & 0x3);
    if (exp == 0) {
        return sign * (@as(f32, @floatFromInt(mant)) * 0.0625); // 2^-2 * mant/4 = mant/16
    }
    const val = (1.0 + @as(f32, @floatFromInt(mant)) / 4.0) * std.math.ldexp(@as(f32, 1.0), @as(i32, exp) - 3);
    return sign * val;
}

/// Safe finite-only inverse scale: returns `0.0` if `scale <= 0`, non-finite, or `1/scale` overflows.
inline fn safeInvScale(scale: f32) f32 {
    if (!(scale > 0.0) or !std.math.isFinite(scale)) return 0.0;
    const inv = 1.0 / scale;
    return if (std.math.isFinite(inv)) inv else 0.0;
}

/// Safe finite-only quantization helper: sanitizes NaN/Inf to `0.0` before rounding and clamping.
inline fn safeRoundClamp(val: f32, lo: f32, hi: f32) f32 {
    if (!std.math.isFinite(val)) return std.math.clamp(@as(f32, 0.0), lo, hi);
    return std.math.clamp(@round(val), lo, hi);
}

inline fn safeDivRoundClamp(num: f32, denom: f32, lo: f32, hi: f32) f32 {
    if (!std.math.isFinite(num) or !(denom > 0.0) or !std.math.isFinite(denom)) {
        return std.math.clamp(@as(f32, 0.0), lo, hi);
    }
    const q = num / denom;
    if (!std.math.isFinite(q)) {
        return if (q > 0.0) hi else if (q < 0.0) lo else std.math.clamp(@as(f32, 0.0), lo, hi);
    }
    return std.math.clamp(@round(q), lo, hi);
}

inline fn finiteAmax(src: []const f32) f32 {
    var am: f32 = 0.0;
    for (src) |v| {
        if (!std.math.isFinite(v)) continue;
        am = @max(am, @abs(v));
    }
    return am;
}

inline fn finiteMinMax(src: []const f32) struct { lo: f32, hi: f32 } {
    var lo: f32 = 0.0;
    var hi: f32 = 0.0;
    var any = false;
    for (src) |v| {
        if (!std.math.isFinite(v)) continue;
        if (!any) {
            lo = v;
            hi = v;
            any = true;
        } else {
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
    }
    return .{ .lo = lo, .hi = hi };
}

/// Encode f32 to OCP FP6 E3M2 (nearest representable value in [-28, 28]).
pub fn encodeFp6E3M2(val: f32) u6 {
    if (std.math.isNan(val)) return 0;
    const sign: u6 = if (val < 0.0) 0x20 else 0;
    const a = @min(@abs(val), 28.0);
    var best_code: u6 = 0;
    var best_err: f32 = std.math.inf(f32);
    for (0..32) |c_usize| {
        const c: u6 = @intCast(c_usize);
        const v = decodeFp6E3M2(c);
        const e = @abs(a - v);
        if (e < best_err) {
            best_err = e;
            best_code = c;
        }
    }
    return sign | best_code;
}

const E2M1_LUT = [16]f32{
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

pub fn encodeE2M1(val: f32) u4 {
    if (std.math.isNan(val)) return 0;
    const sign: u4 = if (val < 0.0) 8 else 0;
    const a = @abs(val);
    const mag: u4 = if (a < 0.25)
        0
    else if (a < 0.75)
        1
    else if (a < 1.25)
        2
    else if (a < 1.75)
        3
    else if (a < 2.5)
        4
    else if (a < 3.5)
        5
    else if (a < 5.0)
        6
    else
        7;
    return sign | mag;
}

fn chooseE8M0(amax: f32, max_code_val: f32) u8 {
    if (amax <= 0.0 or !std.math.isFinite(amax)) return 127;
    const ideal = @ceil(@log2(amax / max_code_val));
    const clamped: i32 = @intFromFloat(std.math.clamp(ideal, -127.0, 127.0));
    return @intCast(clamped + 127);
}

inline fn decodeE8M0(e8m0: u8) f32 {
    if (e8m0 == 255) return std.math.nan(f32);
    return std.math.ldexp(@as(f32, 1.0), @as(i32, e8m0) - 127);
}

fn f16ToBits(v: f32) u16 {
    if (std.math.isNan(v)) return 0;
    const h: f16 = @floatCast(std.math.clamp(v, -65504.0, 65504.0));
    return @bitCast(h);
}

fn bitsToF16(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

fn writeU16LE(dst: []u8, v: u16) void {
    std.mem.writeInt(u16, dst[0..2], v, .little);
}

fn readU16LE(src: []const u8) u16 {
    return std.mem.readInt(u16, src[0..2], .little);
}

fn writeF32LE(dst: []u8, v: f32) void {
    std.mem.writeInt(u32, dst[0..4], @bitCast(v), .little);
}

fn readF32LE(src: []const u8) f32 {
    return @bitCast(std.mem.readInt(u32, src[0..4], .little));
}

// ═══════════════════════════════════════════════════════════════════════════
// 1. Float & OCP FP8 Block-128 (`fp8_e4m3`, `fp8_e5m2`)
// ═══════════════════════════════════════════════════════════════════════════

pub const Fp8Block128 = struct {
    q: [128]u8,
    scale: f32,
};

pub fn quantizeFp8E4M3Block(src: *const [128]f32) Fp8Block128 {
    const amax = finiteAmax(src);
    const raw_scale: f32 = if (amax > 0.0) amax / 448.0 else 0.0;
    const inv = safeInvScale(raw_scale);
    const scale: f32 = if (inv > 0.0) raw_scale else 0.0;
    var q: [128]u8 = undefined;
    for (0..128) |i| {
        const v = if (std.math.isFinite(src[i])) src[i] * inv else 0.0;
        q[i] = encodeFp8E4M3(v);
    }
    return .{ .q = q, .scale = scale };
}

pub fn dequantizeFp8E4M3Block(blk: Fp8Block128, dst: *[128]f32) void {
    for (0..128) |i| dst[i] = decodeFp8E4M3(blk.q[i]) * blk.scale;
}

pub fn quantizeFp8E5M2Block(src: *const [128]f32) Fp8Block128 {
    const amax = finiteAmax(src);
    const raw_scale: f32 = if (amax > 0.0) amax / 57344.0 else 0.0;
    const inv = safeInvScale(raw_scale);
    const scale: f32 = if (inv > 0.0) raw_scale else 0.0;
    var q: [128]u8 = undefined;
    for (0..128) |i| {
        const v = if (std.math.isFinite(src[i])) src[i] * inv else 0.0;
        q[i] = encodeFp8E5M2(v);
    }
    return .{ .q = q, .scale = scale };
}

pub fn dequantizeFp8E5M2Block(blk: Fp8Block128, dst: *[128]f32) void {
    for (0..128) |i| dst[i] = decodeFp8E5M2(blk.q[i]) * blk.scale;
}

// ═══════════════════════════════════════════════════════════════════════════
// 2. OCP Microscaling & NVIDIA Blackwell (`mxfp8`, `mxfp6`, `mxfp4`, `nvfp4`)
// ═══════════════════════════════════════════════════════════════════════════

pub const Mxfp8Block = struct {
    q: [32]u8,
    e8m0: u8,
};

pub fn quantizeMxfp8(src: *const [32]f32) Mxfp8Block {
    const amax = finiteAmax(src);
    const e8m0 = chooseE8M0(amax, 448.0);
    const inv_scale = std.math.ldexp(@as(f32, 1.0), -(@as(i32, e8m0) - 127));
    var q: [32]u8 = undefined;
    for (0..32) |i| {
        const v = if (std.math.isFinite(src[i])) src[i] * inv_scale else 0.0;
        q[i] = encodeFp8E4M3(v);
    }
    return .{ .q = q, .e8m0 = e8m0 };
}

pub fn dequantizeMxfp8(blk: Mxfp8Block, dst: *[32]f32) void {
    const scale = decodeE8M0(blk.e8m0);
    for (0..32) |i| dst[i] = decodeFp8E4M3(blk.q[i]) * scale;
}

pub const Mxfp6Block = struct {
    /// 32 x 6-bit E3M2 codes packed into 24 bytes (4 codes per 3 bytes).
    packed_bytes: [24]u8,
    e8m0: u8,
};

pub fn quantizeMxfp6(src: *const [32]f32) Mxfp6Block {
    const amax = finiteAmax(src);
    const e8m0 = chooseE8M0(amax, 28.0);
    const inv_scale = std.math.ldexp(@as(f32, 1.0), -(@as(i32, e8m0) - 127));
    var out: Mxfp6Block = .{ .packed_bytes = @splat(0), .e8m0 = e8m0 };
    for (0..8) |g| {
        const c0: u32 = encodeFp6E3M2(if (std.math.isFinite(src[g * 4 + 0])) src[g * 4 + 0] * inv_scale else 0.0);
        const c1: u32 = encodeFp6E3M2(if (std.math.isFinite(src[g * 4 + 1])) src[g * 4 + 1] * inv_scale else 0.0);
        const c2: u32 = encodeFp6E3M2(if (std.math.isFinite(src[g * 4 + 2])) src[g * 4 + 2] * inv_scale else 0.0);
        const c3: u32 = encodeFp6E3M2(if (std.math.isFinite(src[g * 4 + 3])) src[g * 4 + 3] * inv_scale else 0.0);
        const w: u32 = c0 | (c1 << 6) | (c2 << 12) | (c3 << 18);
        out.packed_bytes[g * 3 + 0] = @intCast(w & 0xFF);
        out.packed_bytes[g * 3 + 1] = @intCast((w >> 8) & 0xFF);
        out.packed_bytes[g * 3 + 2] = @intCast((w >> 16) & 0xFF);
    }
    return out;
}

pub fn dequantizeMxfp6(blk: Mxfp6Block, dst: *[32]f32) void {
    const scale = decodeE8M0(blk.e8m0);
    for (0..8) |g| {
        const w: u32 = @as(u32, blk.packed_bytes[g * 3 + 0]) |
            (@as(u32, blk.packed_bytes[g * 3 + 1]) << 8) |
            (@as(u32, blk.packed_bytes[g * 3 + 2]) << 16);
        dst[g * 4 + 0] = decodeFp6E3M2(@intCast(w & 0x3F)) * scale;
        dst[g * 4 + 1] = decodeFp6E3M2(@intCast((w >> 6) & 0x3F)) * scale;
        dst[g * 4 + 2] = decodeFp6E3M2(@intCast((w >> 12) & 0x3F)) * scale;
        dst[g * 4 + 3] = decodeFp6E3M2(@intCast((w >> 18) & 0x3F)) * scale;
    }
}

pub const Mxfp4Block = struct {
    packed_bytes: [16]u8,
    e8m0: u8,
};

pub fn quantizeMxfp4(src: *const [32]f32) Mxfp4Block {
    const amax = finiteAmax(src);
    const exp_biased = chooseE8M0(amax, 6.0);
    const inv_scale = std.math.ldexp(@as(f32, 1.0), -(@as(i32, exp_biased) - 127));
    var out: Mxfp4Block = .{ .packed_bytes = @splat(0), .e8m0 = exp_biased };
    for (0..16) |i| {
        const c0: u8 = encodeE2M1(if (std.math.isFinite(src[i * 2])) src[i * 2] * inv_scale else 0.0);
        const c1: u8 = encodeE2M1(if (std.math.isFinite(src[i * 2 + 1])) src[i * 2 + 1] * inv_scale else 0.0);
        out.packed_bytes[i] = c0 | (c1 << 4);
    }
    return out;
}

pub fn dequantizeMxfp4(blk: Mxfp4Block, dst: *[32]f32) void {
    const scale = decodeE8M0(blk.e8m0);
    for (0..16) |i| {
        const b = blk.packed_bytes[i];
        dst[i * 2] = E2M1_LUT[b & 0xF] * scale;
        dst[i * 2 + 1] = E2M1_LUT[(b >> 4) & 0xF] * scale;
    }
}

/// NVIDIA Blackwell NVFP4 super-block (256 weights = 16 micro-blocks of 16x E2M1 + FP8 E4M3 micro-scales + F32 global scale).
pub const Nvfp4Block = struct {
    packed_bytes: [128]u8,
    mscales_e4m3: [16]u8,
    super_scale: f32,
};

pub fn quantizeNvfp4(src: *const [256]f32) Nvfp4Block {
    var g_amax: [16]f32 = @splat(0.0);
    var max_g: f32 = 0.0;
    for (0..16) |g| {
        const am = finiteAmax(src[g * 16 .. (g + 1) * 16]);
        g_amax[g] = am;
        max_g = @max(max_g, am);
    }
    // Scale super_scale so max micro-scale fits comfortably in FP8 E4M3FN (max 448.0).
    const raw_super: f32 = if (max_g > 0.0) max_g / (6.0 * 448.0) else 0.0;
    const inv_super = safeInvScale(raw_super);
    const super_scale: f32 = if (inv_super > 0.0) raw_super else 0.0;

    var out: Nvfp4Block = .{
        .packed_bytes = @splat(0),
        .mscales_e4m3 = @splat(0),
        .super_scale = super_scale,
    };
    if (super_scale == 0.0) return out;
    for (0..16) |g| {
        const ideal_ms = (g_amax[g] / 6.0) * inv_super;
        const ms_bits = encodeFp8E4M3(if (std.math.isFinite(ideal_ms)) ideal_ms else 0.0);
        out.mscales_e4m3[g] = ms_bits;
        const eff_s = decodeFp8E4M3(ms_bits) * super_scale;
        const inv_s = safeInvScale(eff_s);
        for (0..8) |p| {
            const v0 = src[g * 16 + p * 2];
            const v1 = src[g * 16 + p * 2 + 1];
            const c0: u8 = encodeE2M1(if (std.math.isFinite(v0)) v0 * inv_s else 0.0);
            const c1: u8 = encodeE2M1(if (std.math.isFinite(v1)) v1 * inv_s else 0.0);
            out.packed_bytes[g * 8 + p] = c0 | (c1 << 4);
        }
    }
    return out;
}

pub fn dequantizeNvfp4(blk: Nvfp4Block, dst: *[256]f32) void {
    for (0..16) |g| {
        const eff_s = decodeFp8E4M3(blk.mscales_e4m3[g]) * blk.super_scale;
        for (0..8) |p| {
            const b = blk.packed_bytes[g * 8 + p];
            dst[g * 16 + p * 2] = E2M1_LUT[b & 0xF] * eff_s;
            dst[g * 16 + p * 2 + 1] = E2M1_LUT[(b >> 4) & 0xF] * eff_s;
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// 3. HINT / TurboNAX Hadamard Family (`hint8_h256`, `hint4l_g16_h256`, `hint4m_g32_h256`)
// ═══════════════════════════════════════════════════════════════════════════

pub const Hint8Block = struct {
    q: [256]i8,
    scale: f32,
};

pub fn quantizeHint8H256(src: *const [256]f32) Hint8Block {
    var rot: [256]f32 = undefined;
    for (0..256) |i| rot[i] = if (std.math.isFinite(src[i])) src[i] else 0.0;
    hadamard.fwht256(&rot);
    const amax = finiteAmax(&rot);
    const scale: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
    var q: [256]i8 = @splat(0);
    if (scale > 0.0) {
        for (0..256) |i| {
            q[i] = @intFromFloat(safeDivRoundClamp(rot[i], scale, -127.0, 127.0));
        }
    }
    return .{ .q = q, .scale = scale };
}

pub fn dequantizeHint8H256(blk: Hint8Block, dst: *[256]f32) void {
    for (0..256) |i| dst[i] = @as(f32, @floatFromInt(blk.q[i])) * blk.scale;
    hadamard.fwht256(dst);
}

pub const Hint4lBlock = struct {
    q_bytes: [128]u8,
    mscales: [16]u8,
    super_scale: f32,
};

pub fn quantizeHint4lG16H256(src: *const [256]f32) Hint4lBlock {
    var rot: [256]f32 = undefined;
    for (0..256) |i| rot[i] = if (std.math.isFinite(src[i])) src[i] else 0.0;
    hadamard.fwht256(&rot);
    var g_amax: [16]f32 = @splat(0.0);
    var max_g: f32 = 0.0;
    for (0..16) |g| {
        const am = finiteAmax(rot[g * 16 .. (g + 1) * 16]);
        g_amax[g] = am;
        max_g = @max(max_g, am);
    }
    const super_scale: f32 = if (max_g > 0.0) max_g / 7.0 else 0.0;
    var out: Hint4lBlock = .{ .q_bytes = @splat(0x88), .mscales = @splat(0), .super_scale = super_scale };
    if (!(super_scale > 0.0)) return out;
    for (0..16) |g| {
        const ms: u8 = @intFromFloat(safeDivRoundClamp((g_amax[g] / 7.0) * 63.0, super_scale, 0.0, 63.0));
        out.mscales[g] = ms;
        const eff_s = super_scale * (@as(f32, @floatFromInt(ms)) / 63.0);
        for (0..8) |pair| {
            const q0: i32 = @intFromFloat(safeDivRoundClamp(rot[g * 16 + pair * 2], eff_s, -7.0, 7.0));
            const q1: i32 = @intFromFloat(safeDivRoundClamp(rot[g * 16 + pair * 2 + 1], eff_s, -7.0, 7.0));
            const n0: u8 = @intCast(q0 + 8);
            const n1: u8 = @intCast(q1 + 8);
            out.q_bytes[g * 8 + pair] = (n0 & 0xF) | ((n1 & 0xF) << 4);
        }
    }
    return out;
}

pub fn dequantizeHint4lG16H256(blk: Hint4lBlock, dst: *[256]f32) void {
    for (0..16) |g| {
        const eff_s = blk.super_scale * (@as(f32, @floatFromInt(blk.mscales[g])) / 63.0);
        for (0..8) |pair| {
            const b = blk.q_bytes[g * 8 + pair];
            const q0: i32 = @as(i32, b & 0xF) - 8;
            const q1: i32 = @as(i32, (b >> 4) & 0xF) - 8;
            dst[g * 16 + pair * 2] = @as(f32, @floatFromInt(q0)) * eff_s;
            dst[g * 16 + pair * 2 + 1] = @as(f32, @floatFromInt(q1)) * eff_s;
        }
    }
    hadamard.fwht256(dst);
}

pub const Hint4mBlock = struct {
    q_bytes: [128]u8,
    mscales: [8]u8,
    super_scale: f32,
};

pub fn quantizeHint4mG32H256(src: *const [256]f32) Hint4mBlock {
    var rot: [256]f32 = undefined;
    for (0..256) |i| rot[i] = if (std.math.isFinite(src[i])) src[i] else 0.0;
    hadamard.fwht256(&rot);
    var g_amax: [8]f32 = @splat(0.0);
    var max_g: f32 = 0.0;
    for (0..8) |g| {
        const am = finiteAmax(rot[g * 32 .. (g + 1) * 32]);
        g_amax[g] = am;
        max_g = @max(max_g, am);
    }
    const super_scale: f32 = if (max_g > 0.0) max_g / 7.0 else 0.0;
    var out: Hint4mBlock = .{ .q_bytes = @splat(0x88), .mscales = @splat(0), .super_scale = super_scale };
    if (!(super_scale > 0.0)) return out;
    for (0..8) |g| {
        const ms: u8 = @intFromFloat(safeDivRoundClamp((g_amax[g] / 7.0) * 63.0, super_scale, 0.0, 63.0));
        out.mscales[g] = ms;
        const eff_s = super_scale * (@as(f32, @floatFromInt(ms)) / 63.0);
        for (0..16) |pair| {
            const q0: i32 = @intFromFloat(safeDivRoundClamp(rot[g * 32 + pair * 2], eff_s, -7.0, 7.0));
            const q1: i32 = @intFromFloat(safeDivRoundClamp(rot[g * 32 + pair * 2 + 1], eff_s, -7.0, 7.0));
            const n0: u8 = @intCast(q0 + 8);
            const n1: u8 = @intCast(q1 + 8);
            out.q_bytes[g * 16 + pair] = (n0 & 0xF) | ((n1 & 0xF) << 4);
        }
    }
    return out;
}

pub fn dequantizeHint4mG32H256(blk: Hint4mBlock, dst: *[256]f32) void {
    for (0..8) |g| {
        const eff_s = blk.super_scale * (@as(f32, @floatFromInt(blk.mscales[g])) / 63.0);
        for (0..16) |pair| {
            const b = blk.q_bytes[g * 16 + pair];
            const q0: i32 = @as(i32, b & 0xF) - 8;
            const q1: i32 = @as(i32, (b >> 4) & 0xF) - 8;
            dst[g * 32 + pair * 2] = @as(f32, @floatFromInt(q0)) * eff_s;
            dst[g * 32 + pair * 2 + 1] = @as(f32, @floatFromInt(q1)) * eff_s;
        }
    }
    hadamard.fwht256(dst);
}

// ═══════════════════════════════════════════════════════════════════════════
// 4. MLX Affine Family (`mlx_q8_g64`, `q6_g64`, `q4_g64`, `q4_g32`, `q3_g64`, `q2_g64`)
// ═══════════════════════════════════════════════════════════════════════════

pub const AffineQ4Block = struct {
    packed_u32: [8]u32,
    scale_bf16: u16,
    bias_bf16: u16,
};

fn computeAffineScaleBias(src: []const f32, max_q: f32) struct { s_bf16: u16, b_bf16: u16, eff_s: f32, eff_b: f32 } {
    const mm = finiteMinMax(src);
    const span_f64: f64 = @as(f64, mm.hi) - @as(f64, mm.lo);
    const raw_scale: f32 = if (span_f64 > 0.0) @floatCast(span_f64 / @as(f64, max_q)) else 0.0;
    const s_bf16 = qs.f32ToBf16(if (std.math.isFinite(raw_scale)) raw_scale else 0.0);
    const b_bf16 = qs.f32ToBf16(mm.lo);
    const eff_s = qs.bf16ToF32(s_bf16);
    const eff_b = qs.bf16ToF32(b_bf16);
    return .{ .s_bf16 = s_bf16, .b_bf16 = b_bf16, .eff_s = eff_s, .eff_b = eff_b };
}

pub fn quantizeAffineQ4G64(src: *const [64]f32) AffineQ4Block {
    const sb = computeAffineScaleBias(src, 15.0);
    var words: [8]u32 = @splat(0);
    for (0..8) |w| {
        var acc: u32 = 0;
        for (0..8) |k| {
            const v = src[w * 8 + k];
            const diff: f32 = if (std.math.isFinite(v)) @floatCast(@as(f64, v) - @as(f64, sb.eff_b)) else 0.0;
            const q: u32 = @intFromFloat(safeDivRoundClamp(diff, sb.eff_s, 0.0, 15.0));
            acc |= (q << @intCast(k * 4));
        }
        words[w] = acc;
    }
    return .{ .packed_u32 = words, .scale_bf16 = sb.s_bf16, .bias_bf16 = sb.b_bf16 };
}

pub fn dequantizeAffineQ4G64(blk: AffineQ4Block, dst: *[64]f32) void {
    const s = qs.bf16ToF32(blk.scale_bf16);
    const b = qs.bf16ToF32(blk.bias_bf16);
    for (0..8) |w| {
        const word = blk.packed_u32[w];
        for (0..8) |k| {
            const q: u32 = (word >> @intCast(k * 4)) & 0xF;
            dst[w * 8 + k] = @as(f32, @floatFromInt(q)) * s + b;
        }
    }
}

pub fn quantizeAffineBits(comptime bits: u8, comptime G: usize, src: *const [G]f32, out_bytes: []u8) void {
    const max_q_u: u32 = (@as(u32, 1) << @intCast(bits)) - 1;
    const max_q_f: f32 = @floatFromInt(max_q_u);
    const sb = computeAffineScaleBias(src, max_q_f);
    const payload_bytes = (G * @as(usize, bits)) / 8;
    @memset(out_bytes[0..payload_bytes], 0);
    var bit_pos: usize = 0;
    for (0..G) |i| {
        const v = src[i];
        const diff: f32 = if (std.math.isFinite(v)) @floatCast(@as(f64, v) - @as(f64, sb.eff_b)) else 0.0;
        const q: u32 = @intFromFloat(safeDivRoundClamp(diff, sb.eff_s, 0.0, max_q_f));
        for (0..bits) |bi| {
            if (((q >> @intCast(bi)) & 1) != 0) {
                out_bytes[bit_pos >> 3] |= (@as(u8, 1) << @intCast(bit_pos & 7));
            }
            bit_pos += 1;
        }
    }
    writeU16LE(out_bytes[payload_bytes .. payload_bytes + 2], sb.s_bf16);
    writeU16LE(out_bytes[payload_bytes + 2 .. payload_bytes + 4], sb.b_bf16);
}

pub fn dequantizeAffineBits(comptime bits: u8, comptime G: usize, in_bytes: []const u8, dst: *[G]f32) void {
    const payload_bytes = (G * @as(usize, bits)) / 8;
    const s = qs.bf16ToF32(readU16LE(in_bytes[payload_bytes .. payload_bytes + 2]));
    const b = qs.bf16ToF32(readU16LE(in_bytes[payload_bytes + 2 .. payload_bytes + 4]));
    var bit_pos: usize = 0;
    for (0..G) |i| {
        var q: u32 = 0;
        for (0..bits) |bi| {
            const bit_v: u32 = (in_bytes[bit_pos >> 3] >> @intCast(bit_pos & 7)) & 1;
            q |= (bit_v << @intCast(bi));
            bit_pos += 1;
        }
        dst[i] = @as(f32, @floatFromInt(q)) * s + b;
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// 5. GGUF / llama.cpp Family (`Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `Q4_0`, `Q3_K`, `Q2_K`)
// ═══════════════════════════════════════════════════════════════════════════

pub const GgufQ8_0Block = struct {
    d_f16: u16,
    qs: [32]i8,
};

pub fn quantizeGgufQ8_0(src: *const [32]f32) GgufQ8_0Block {
    const amax = finiteAmax(src);
    const d_bits = f16ToBits(amax / 127.0);
    const d = bitsToF16(d_bits);
    var q: [32]i8 = @splat(0);
    for (0..32) |i| q[i] = @intFromFloat(safeDivRoundClamp(src[i], d, -127.0, 127.0));
    return .{ .d_f16 = d_bits, .qs = q };
}

pub fn dequantizeGgufQ8_0(q: *const [32]i8, scale_f16: f16, dst: *[32]f32) void {
    const s: f32 = @floatCast(scale_f16);
    for (0..32) |i| dst[i] = @as(f32, @floatFromInt(q[i])) * s;
}

pub const GgufQ4_0Block = struct {
    d_f16: u16,
    qs: [16]u8,
};

pub fn quantizeGgufQ4_0(src: *const [32]f32) GgufQ4_0Block {
    const amax = finiteAmax(src);
    const d_bits = f16ToBits(amax / 7.0);
    const d = bitsToF16(d_bits);
    var qs_b: [16]u8 = @splat(0);
    // Standard llama.cpp Q4_0 split layout: low nibble = src[i], high nibble = src[i + 16].
    for (0..16) |i| {
        const q0: i32 = @intFromFloat(safeDivRoundClamp(src[i], d, -8.0, 7.0));
        const q1: i32 = @intFromFloat(safeDivRoundClamp(src[i + 16], d, -8.0, 7.0));
        qs_b[i] = @as(u8, @intCast(q0 + 8)) | (@as(u8, @intCast(q1 + 8)) << 4);
    }
    return .{ .d_f16 = d_bits, .qs = qs_b };
}

pub fn dequantizeGgufQ4_0(blk: GgufQ4_0Block, dst: *[32]f32) void {
    const d = bitsToF16(blk.d_f16);
    for (0..16) |i| {
        const b = blk.qs[i];
        dst[i] = @as(f32, @floatFromInt(@as(i32, b & 0xF) - 8)) * d;
        dst[i + 16] = @as(f32, @floatFromInt(@as(i32, (b >> 4) & 0xF) - 8)) * d;
    }
}

/// Helper: pack 8x 6-bit scales + 8x 6-bit mins into llama.cpp's exact 12-byte K-quant `scales[12]` layout.
fn packKQuantScales8(sc: [8]u8, mn: [8]u8) [12]u8 {
    var out: [12]u8 = @splat(0);
    for (0..4) |j| {
        out[j] = sc[j] & 63;
        out[j + 4] = mn[j] & 63;
    }
    for (4..8) |j| {
        out[j + 4] = (sc[j] & 0xF) | ((mn[j] & 0xF) << 4);
        out[j - 4] |= ((sc[j] >> 4) & 0x3) << 6;
        out[j] |= ((mn[j] >> 4) & 0x3) << 6;
    }
    return out;
}

fn unpackKQuantScaleMin8(scales: *const [12]u8, j: usize) struct { sc: u8, mn: u8 } {
    if (j < 4) {
        return .{ .sc = scales[j] & 63, .mn = scales[j + 4] & 63 };
    }
    return .{
        .sc = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4),
        .mn = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
    };
}

/// GGUF `Q4_K` super-block (256 weights = 8 sub-blocks of 32, 144 bytes, 4.5 bpw).
pub const GgufQ4KBlock = struct {
    d_f16: u16,
    dmin_f16: u16,
    scales: [12]u8,
    qs: [128]u8,
};

pub fn quantizeGgufQ4K(src: *const [256]f32) GgufQ4KBlock {
    var sub_sc: [8]f32 = @splat(0.0);
    var sub_mn: [8]f32 = @splat(0.0);
    var max_sc: f32 = 0.0;
    var max_mn: f32 = 0.0;
    for (0..8) |j| {
        const mm = finiteMinMax(src[j * 32 .. (j + 1) * 32]);
        const neg_min = @max(-mm.lo, 0.0);
        const span = mm.hi + neg_min;
        sub_sc[j] = if (span > 0.0) span / 15.0 else 0.0;
        sub_mn[j] = neg_min;
        max_sc = @max(max_sc, sub_sc[j]);
        max_mn = @max(max_mn, sub_mn[j]);
    }
    const d_bits = f16ToBits(max_sc / 63.0);
    const dm_bits = f16ToBits(max_mn / 63.0);
    const d = bitsToF16(d_bits);
    const dmin = bitsToF16(dm_bits);

    var q_sc: [8]u8 = @splat(0);
    var q_mn: [8]u8 = @splat(0);
    for (0..8) |j| {
        q_sc[j] = @intFromFloat(safeDivRoundClamp(sub_sc[j], d, 0.0, 63.0));
        q_mn[j] = @intFromFloat(safeDivRoundClamp(sub_mn[j], dmin, 0.0, 63.0));
    }

    var qs_b: [128]u8 = @splat(0);
    // Pairs of 32-element sub-blocks share 32 bytes (low nibbles = even sub-block, high = odd).
    for (0..4) |pair| {
        const j0 = pair * 2;
        const j1 = j0 + 1;
        const s0 = d * @as(f32, @floatFromInt(q_sc[j0]));
        const m0 = dmin * @as(f32, @floatFromInt(q_mn[j0]));
        const s1 = d * @as(f32, @floatFromInt(q_sc[j1]));
        const m1 = dmin * @as(f32, @floatFromInt(q_mn[j1]));
        for (0..32) |l| {
            const x0 = if (std.math.isFinite(src[j0 * 32 + l])) src[j0 * 32 + l] else 0.0;
            const x1 = if (std.math.isFinite(src[j1 * 32 + l])) src[j1 * 32 + l] else 0.0;
            const v0: u8 = @intFromFloat(safeDivRoundClamp(x0 + m0, s0, 0.0, 15.0));
            const v1: u8 = @intFromFloat(safeDivRoundClamp(x1 + m1, s1, 0.0, 15.0));
            qs_b[pair * 32 + l] = (v0 & 0xF) | ((v1 & 0xF) << 4);
        }
    }
    return .{
        .d_f16 = d_bits,
        .dmin_f16 = dm_bits,
        .scales = packKQuantScales8(q_sc, q_mn),
        .qs = qs_b,
    };
}

pub fn dequantizeGgufQ4K(blk: GgufQ4KBlock, dst: *[256]f32) void {
    const d = bitsToF16(blk.d_f16);
    const dmin = bitsToF16(blk.dmin_f16);
    for (0..4) |pair| {
        const sm0 = unpackKQuantScaleMin8(&blk.scales, pair * 2);
        const sm1 = unpackKQuantScaleMin8(&blk.scales, pair * 2 + 1);
        const s0 = d * @as(f32, @floatFromInt(sm0.sc));
        const m0 = dmin * @as(f32, @floatFromInt(sm0.mn));
        const s1 = d * @as(f32, @floatFromInt(sm1.sc));
        const m1 = dmin * @as(f32, @floatFromInt(sm1.mn));
        for (0..32) |l| {
            const b = blk.qs[pair * 32 + l];
            dst[(pair * 2) * 32 + l] = s0 * @as(f32, @floatFromInt(b & 0xF)) - m0;
            dst[(pair * 2 + 1) * 32 + l] = s1 * @as(f32, @floatFromInt((b >> 4) & 0xF)) - m1;
        }
    }
}

/// GGUF `Q5_K` super-block (256 weights = 8 sub-blocks of 32, 5-bit unsigned, 176 bytes, 5.5 bpw).
pub const GgufQ5KBlock = struct {
    d_f16: u16,
    dmin_f16: u16,
    scales: [12]u8,
    qh: [32]u8,
    qs: [128]u8,
};

pub fn quantizeGgufQ5K(src: *const [256]f32) GgufQ5KBlock {
    var sub_sc: [8]f32 = @splat(0.0);
    var sub_mn: [8]f32 = @splat(0.0);
    var max_sc: f32 = 0.0;
    var max_mn: f32 = 0.0;
    for (0..8) |j| {
        const mm = finiteMinMax(src[j * 32 .. (j + 1) * 32]);
        const neg_min = @max(-mm.lo, 0.0);
        sub_sc[j] = if (mm.hi + neg_min > 0.0) (mm.hi + neg_min) / 31.0 else 0.0;
        sub_mn[j] = neg_min;
        max_sc = @max(max_sc, sub_sc[j]);
        max_mn = @max(max_mn, sub_mn[j]);
    }
    const d_bits = f16ToBits(max_sc / 63.0);
    const dm_bits = f16ToBits(max_mn / 63.0);
    const d = bitsToF16(d_bits);
    const dmin = bitsToF16(dm_bits);

    var q_sc: [8]u8 = @splat(0);
    var q_mn: [8]u8 = @splat(0);
    for (0..8) |j| {
        q_sc[j] = @intFromFloat(safeDivRoundClamp(sub_sc[j], d, 0.0, 63.0));
        q_mn[j] = @intFromFloat(safeDivRoundClamp(sub_mn[j], dmin, 0.0, 63.0));
    }

    var qs_b: [128]u8 = @splat(0);
    var qh_b: [32]u8 = @splat(0);
    for (0..4) |pair| {
        const j0 = pair * 2;
        const j1 = j0 + 1;
        const s0 = d * @as(f32, @floatFromInt(q_sc[j0]));
        const m0 = dmin * @as(f32, @floatFromInt(q_mn[j0]));
        const s1 = d * @as(f32, @floatFromInt(q_sc[j1]));
        const m1 = dmin * @as(f32, @floatFromInt(q_mn[j1]));
        for (0..32) |l| {
            const x0 = if (std.math.isFinite(src[j0 * 32 + l])) src[j0 * 32 + l] else 0.0;
            const x1 = if (std.math.isFinite(src[j1 * 32 + l])) src[j1 * 32 + l] else 0.0;
            const v0: u8 = @intFromFloat(safeDivRoundClamp(x0 + m0, s0, 0.0, 31.0));
            const v1: u8 = @intFromFloat(safeDivRoundClamp(x1 + m1, s1, 0.0, 31.0));
            qs_b[pair * 32 + l] = (v0 & 0xF) | ((v1 & 0xF) << 4);
            if ((v0 & 16) != 0) qh_b[l] |= (@as(u8, 1) << @intCast(j0));
            if ((v1 & 16) != 0) qh_b[l] |= (@as(u8, 1) << @intCast(j1));
        }
    }
    return .{
        .d_f16 = d_bits,
        .dmin_f16 = dm_bits,
        .scales = packKQuantScales8(q_sc, q_mn),
        .qh = qh_b,
        .qs = qs_b,
    };
}

pub fn dequantizeGgufQ5K(blk: GgufQ5KBlock, dst: *[256]f32) void {
    const d = bitsToF16(blk.d_f16);
    const dmin = bitsToF16(blk.dmin_f16);
    for (0..4) |pair| {
        const j0 = pair * 2;
        const j1 = j0 + 1;
        const sm0 = unpackKQuantScaleMin8(&blk.scales, j0);
        const sm1 = unpackKQuantScaleMin8(&blk.scales, j1);
        const s0 = d * @as(f32, @floatFromInt(sm0.sc));
        const m0 = dmin * @as(f32, @floatFromInt(sm0.mn));
        const s1 = d * @as(f32, @floatFromInt(sm1.sc));
        const m1 = dmin * @as(f32, @floatFromInt(sm1.mn));
        for (0..32) |l| {
            const b = blk.qs[pair * 32 + l];
            const h0: u8 = if ((blk.qh[l] & (@as(u8, 1) << @intCast(j0))) != 0) 16 else 0;
            const h1: u8 = if ((blk.qh[l] & (@as(u8, 1) << @intCast(j1))) != 0) 16 else 0;
            dst[j0 * 32 + l] = s0 * @as(f32, @floatFromInt((b & 0xF) | h0)) - m0;
            dst[j1 * 32 + l] = s1 * @as(f32, @floatFromInt(((b >> 4) & 0xF) | h1)) - m1;
        }
    }
}

/// GGUF `Q6_K` super-block (exact llama.cpp `block_q6_K` layout: two 128-element halves, 210 bytes, 6.5625 bpw).
pub const GgufQ6KBlock = struct {
    ql: [128]u8,
    qh: [64]u8,
    scales: [16]i8,
    d_f16: u16,
};

pub fn quantizeGgufQ6K(src: *const [256]f32) GgufQ6KBlock {
    var sub_sc: [16]f32 = @splat(0.0);
    var max_sc: f32 = 0.0;
    for (0..16) |g| {
        const am = finiteAmax(src[g * 16 .. (g + 1) * 16]);
        sub_sc[g] = am / 31.0;
        max_sc = @max(max_sc, sub_sc[g]);
    }
    const d_bits = f16ToBits(max_sc / 127.0);
    const d = bitsToF16(d_bits);

    var out: GgufQ6KBlock = .{ .ql = @splat(0), .qh = @splat(0), .scales = @splat(0), .d_f16 = d_bits };
    var uq: [256]u8 = @splat(32);
    for (0..16) |g| {
        const sc_i: i8 = @intFromFloat(safeDivRoundClamp(sub_sc[g], d, -127.0, 127.0));
        out.scales[g] = sc_i;
        const eff_s = d * @as(f32, @floatFromInt(sc_i));
        for (0..16) |k| {
            const idx = g * 16 + k;
            const q_i: i32 = @intFromFloat(safeDivRoundClamp(src[idx], eff_s, -32.0, 31.0));
            uq[idx] = @intCast(q_i + 32); // [0..63]
        }
    }
    // Exact llama.cpp `block_q6_K` two-half 32-strided bit-packing:
    for (0..2) |h| {
        const n = h * 128;
        const ql_off = h * 64;
        const qh_off = h * 32;
        for (0..32) |l| {
            const q1 = uq[n + l + 0];
            const q2 = uq[n + l + 32];
            const q3 = uq[n + l + 64];
            const q4 = uq[n + l + 96];
            out.ql[ql_off + l] = (q1 & 0xF) | ((q3 & 0xF) << 4);
            out.ql[ql_off + l + 32] = (q2 & 0xF) | ((q4 & 0xF) << 4);
            out.qh[qh_off + l] = ((q1 >> 4) & 3) |
                (((q2 >> 4) & 3) << 2) |
                (((q3 >> 4) & 3) << 4) |
                (((q4 >> 4) & 3) << 6);
        }
    }
    return out;
}

pub fn dequantizeGgufQ6K(blk: GgufQ6KBlock, dst: *[256]f32) void {
    const d = bitsToF16(blk.d_f16);
    for (0..2) |h| {
        const n = h * 128;
        const ql_off = h * 64;
        const qh_off = h * 32;
        const sc_off = h * 8;
        for (0..32) |l| {
            const is = l / 16;
            const ql0 = blk.ql[ql_off + l];
            const ql1 = blk.ql[ql_off + l + 32];
            const qhv = blk.qh[qh_off + l];
            const q1: i32 = @as(i32, (ql0 & 0xF) | (((qhv >> 0) & 3) << 4)) - 32;
            const q2: i32 = @as(i32, (ql1 & 0xF) | (((qhv >> 2) & 3) << 4)) - 32;
            const q3: i32 = @as(i32, ((ql0 >> 4) & 0xF) | (((qhv >> 4) & 3) << 4)) - 32;
            const q4: i32 = @as(i32, ((ql1 >> 4) & 0xF) | (((qhv >> 6) & 3) << 4)) - 32;
            dst[n + l + 0] = d * @as(f32, @floatFromInt(blk.scales[sc_off + is + 0])) * @as(f32, @floatFromInt(q1));
            dst[n + l + 32] = d * @as(f32, @floatFromInt(blk.scales[sc_off + is + 2])) * @as(f32, @floatFromInt(q2));
            dst[n + l + 64] = d * @as(f32, @floatFromInt(blk.scales[sc_off + is + 4])) * @as(f32, @floatFromInt(q3));
            dst[n + l + 96] = d * @as(f32, @floatFromInt(blk.scales[sc_off + is + 6])) * @as(f32, @floatFromInt(q4));
        }
    }
}

/// GGUF `Q3_K` super-block (exact llama.cpp `block_q3_K` layout: 110 bytes, 3.4375 bpw).
pub const GgufQ3KBlock = struct {
    hmask: [32]u8,
    qs: [64]u8,
    scales: [12]u8, // exact llama.cpp split-nibble + high-2-bit 16x6-bit signed scales
    d_f16: u16,
};

pub fn quantizeGgufQ3K(src: *const [256]f32) GgufQ3KBlock {
    var sub_sc: [16]f32 = @splat(0.0);
    var max_sc: f32 = 0.0;
    for (0..16) |g| {
        const mm = finiteMinMax(src[g * 16 .. (g + 1) * 16]);
        // Exact signed 3-bit [-4, +3] coverage without positive-peak clipping bias.
        const need_neg: f32 = if (mm.lo < 0.0) (-mm.lo) / 4.0 else 0.0;
        const need_pos: f32 = if (mm.hi > 0.0) mm.hi / 3.0 else 0.0;
        sub_sc[g] = @max(need_neg, need_pos);
        max_sc = @max(max_sc, sub_sc[g]);
    }
    const d_bits = f16ToBits(max_sc / 31.0);
    const d = bitsToF16(d_bits);

    var out: GgufQ3KBlock = .{ .hmask = @splat(0), .qs = @splat(0), .scales = @splat(0), .d_f16 = d_bits };
    var sc_u6: [16]u8 = @splat(32);
    var qi_all: [256]i32 = @splat(0);
    for (0..16) |g| {
        const si: i32 = @intFromFloat(safeDivRoundClamp(sub_sc[g], d, -32.0, 31.0));
        sc_u6[g] = @intCast(si + 32);
        const eff_s = d * @as(f32, @floatFromInt(si));
        for (0..16) |k| {
            const idx = g * 16 + k;
            qi_all[idx] = @intFromFloat(safeDivRoundClamp(src[idx], eff_s, -4.0, 3.0));
        }
    }
    // Exact llama.cpp `block_q3_K` scales[12] packing:
    for (0..8) |i| {
        out.scales[i] = (sc_u6[i] & 0xF) | ((sc_u6[i + 8] & 0xF) << 4);
    }
    for (0..4) |i| {
        out.scales[8 + i] = ((sc_u6[i] >> 4) & 3) |
            (((sc_u6[i + 4] >> 4) & 3) << 2) |
            (((sc_u6[i + 8] >> 4) & 3) << 4) |
            (((sc_u6[i + 12] >> 4) & 3) << 6);
    }
    // Exact llama.cpp `block_q3_K` two-half 32-strided payload packing:
    // `hmask` bit = 1 iff q >= 0 (`q in 0..3`); `hmask` bit = 0 iff q < 0 (`q in -4..-1`, low 2 bits = q + 4).
    for (0..2) |h| {
        const n = h * 128;
        const qs_off = h * 32;
        const m_base = h * 4;
        for (0..4) |j| {
            const shift: u3 = @intCast(j * 2);
            const m_bit: u8 = @as(u8, 1) << @intCast(m_base + j);
            for (0..32) |l| {
                const q = qi_all[n + j * 32 + l];
                const uq: u8 = @intCast(q + 4); // [0..7]
                out.qs[qs_off + l] |= (uq & 3) << shift;
                if (q >= 0) out.hmask[l] |= m_bit;
            }
        }
    }
    return out;
}

pub fn dequantizeGgufQ3K(blk: GgufQ3KBlock, dst: *[256]f32) void {
    const d = bitsToF16(blk.d_f16);
    var sc_i: [16]i32 = @splat(0);
    for (0..4) |i| {
        sc_i[i + 0] = @as(i32, (blk.scales[i] & 0xF) | (((blk.scales[8 + i] >> 0) & 3) << 4)) - 32;
        sc_i[i + 4] = @as(i32, (blk.scales[i + 4] & 0xF) | (((blk.scales[8 + i] >> 2) & 3) << 4)) - 32;
        sc_i[i + 8] = @as(i32, ((blk.scales[i] >> 4) & 0xF) | (((blk.scales[8 + i] >> 4) & 3) << 4)) - 32;
        sc_i[i + 12] = @as(i32, ((blk.scales[i + 4] >> 4) & 0xF) | (((blk.scales[8 + i] >> 6) & 3) << 4)) - 32;
    }
    for (0..2) |h| {
        const n = h * 128;
        const qs_off = h * 32;
        const m_base = h * 4;
        for (0..4) |j| {
            const shift: u3 = @intCast(j * 2);
            const m_bit: u8 = @as(u8, 1) << @intCast(m_base + j);
            for (0..32) |l| {
                const idx = n + j * 32 + l;
                const lo: i32 = @intCast((blk.qs[qs_off + l] >> shift) & 3);
                const q: i32 = if ((blk.hmask[l] & m_bit) != 0) lo else (lo - 4);
                dst[idx] = d * @as(f32, @floatFromInt(sc_i[idx / 16])) * @as(f32, @floatFromInt(q));
            }
        }
    }
}

/// GGUF `Q2_K` super-block (exact llama.cpp `block_q2_K` layout: two 128-element halves, 84 bytes, 2.625 bpw).
pub const GgufQ2KBlock = struct {
    scales: [16]u8, // low 4 bits = scale, high 4 bits = min
    qs: [64]u8,
    d_f16: u16,
    dmin_f16: u16,
};

pub fn quantizeGgufQ2K(src: *const [256]f32) GgufQ2KBlock {
    var sub_sc: [16]f32 = @splat(0.0);
    var sub_mn: [16]f32 = @splat(0.0);
    var max_sc: f32 = 0.0;
    var max_mn: f32 = 0.0;
    for (0..16) |g| {
        const mm = finiteMinMax(src[g * 16 .. (g + 1) * 16]);
        const neg_min = @max(-mm.lo, 0.0);
        sub_sc[g] = if (mm.hi + neg_min > 0.0) (mm.hi + neg_min) / 3.0 else 0.0;
        sub_mn[g] = neg_min;
        max_sc = @max(max_sc, sub_sc[g]);
        max_mn = @max(max_mn, sub_mn[g]);
    }
    const d_bits = f16ToBits(max_sc / 15.0);
    const dm_bits = f16ToBits(max_mn / 15.0);
    const d = bitsToF16(d_bits);
    const dmin = bitsToF16(dm_bits);

    var out: GgufQ2KBlock = .{ .scales = @splat(0), .qs = @splat(0), .d_f16 = d_bits, .dmin_f16 = dm_bits };
    var q_all: [256]u8 = @splat(0);
    for (0..16) |g| {
        const qsc: u8 = @intFromFloat(safeDivRoundClamp(sub_sc[g], d, 0.0, 15.0));
        const qmn: u8 = @intFromFloat(safeDivRoundClamp(sub_mn[g], dmin, 0.0, 15.0));
        out.scales[g] = (qsc & 0xF) | ((qmn & 0xF) << 4);
        const eff_s = d * @as(f32, @floatFromInt(qsc));
        const eff_m = dmin * @as(f32, @floatFromInt(qmn));
        for (0..16) |k| {
            const idx = g * 16 + k;
            const v = if (std.math.isFinite(src[idx])) src[idx] else 0.0;
            q_all[idx] = @intFromFloat(safeDivRoundClamp(v + eff_m, eff_s, 0.0, 3.0));
        }
    }
    // Exact llama.cpp `block_q2_K` two-half 32-strided payload packing:
    for (0..2) |h| {
        const n = h * 128;
        const qs_off = h * 32;
        for (0..4) |j| {
            const shift: u3 = @intCast(j * 2);
            for (0..32) |l| {
                out.qs[qs_off + l] |= (q_all[n + j * 32 + l] & 3) << shift;
            }
        }
    }
    return out;
}

pub fn dequantizeGgufQ2K(blk: GgufQ2KBlock, dst: *[256]f32) void {
    const d = bitsToF16(blk.d_f16);
    const dmin = bitsToF16(blk.dmin_f16);
    for (0..2) |h| {
        const n = h * 128;
        const qs_off = h * 32;
        for (0..4) |j| {
            const shift: u3 = @intCast(j * 2);
            for (0..32) |l| {
                const idx = n + j * 32 + l;
                const g = idx / 16;
                const eff_s = d * @as(f32, @floatFromInt(blk.scales[g] & 0xF));
                const eff_m = dmin * @as(f32, @floatFromInt((blk.scales[g] >> 4) & 0xF));
                const q: u8 = (blk.qs[qs_off + l] >> shift) & 3;
                dst[idx] = eff_s * @as(f32, @floatFromInt(q)) - eff_m;
            }
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// 6. AWQ / GPTQ (`awq_int4_g128`), QLoRA NF4 (`nf4_g64`), BitNet (`bitnet_i2_s`)
// ═══════════════════════════════════════════════════════════════════════════

pub const AwqInt4G128Block = struct {
    packed_bytes: [64]u8,
    scale_f16: u16,
    zero_point: u8, // [0..15]
};

pub fn quantizeAwqInt4G128(src: *const [128]f32) AwqInt4G128Block {
    const mm = finiteMinMax(src);
    // Anchor range to include 0.0 so `(q - zp) * s` accurately represents constant & single-sign blocks.
    const adj_lo = @min(mm.lo, 0.0);
    const adj_hi = @max(mm.hi, 0.0);
    const span = adj_hi - adj_lo;
    const s_bits = f16ToBits(if (span > 0.0) span / 15.0 else 0.0);
    const eff_s = bitsToF16(s_bits);
    const zp: u8 = @intFromFloat(safeDivRoundClamp(-adj_lo, eff_s, 0.0, 15.0));
    const zp_f: f32 = @floatFromInt(zp);

    var out: AwqInt4G128Block = .{ .packed_bytes = @splat(0), .scale_f16 = s_bits, .zero_point = zp };
    for (0..64) |i| {
        const v0 = if (std.math.isFinite(src[i * 2])) src[i * 2] else 0.0;
        const v1 = if (std.math.isFinite(src[i * 2 + 1])) src[i * 2 + 1] else 0.0;
        const r0 = if (eff_s > 0.0) v0 / eff_s + zp_f else zp_f;
        const r1 = if (eff_s > 0.0) v1 / eff_s + zp_f else zp_f;
        const q0: u8 = @intFromFloat(safeRoundClamp(r0, 0.0, 15.0));
        const q1: u8 = @intFromFloat(safeRoundClamp(r1, 0.0, 15.0));
        out.packed_bytes[i] = (q0 & 0xF) | ((q1 & 0xF) << 4);
    }
    return out;
}

pub fn dequantizeAwqInt4G128(blk: AwqInt4G128Block, dst: *[128]f32) void {
    const s = bitsToF16(blk.scale_f16);
    const zp: i32 = blk.zero_point & 0xF;
    for (0..64) |i| {
        const b = blk.packed_bytes[i];
        dst[i * 2] = @as(f32, @floatFromInt(@as(i32, b & 0xF) - zp)) * s;
        dst[i * 2 + 1] = @as(f32, @floatFromInt(@as(i32, (b >> 4) & 0xF) - zp)) * s;
    }
}

/// Exact bitsandbytes / QLoRA 16-level NormalFloat4 (NF4) codebook.
pub const NF4_LUT = [16]f32{
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
};

fn encodeNf4(norm_v: f32) u4 {
    if (!std.math.isFinite(norm_v)) return 7; // index of 0.0
    var best_i: u4 = 0;
    var best_err: f32 = std.math.inf(f32);
    for (NF4_LUT, 0..) |lvl, i| {
        const e = @abs(norm_v - lvl);
        if (e < best_err) {
            best_err = e;
            best_i = @intCast(i);
        }
    }
    return best_i;
}

pub const Nf4Block = struct {
    packed_bytes: [32]u8,
    absmax_f16: u16,
};

pub fn quantizeNf4G64(src: *const [64]f32) Nf4Block {
    const amax = finiteAmax(src);
    const am_bits = f16ToBits(amax);
    const eff_am = bitsToF16(am_bits);
    const inv = safeInvScale(eff_am);
    var out: Nf4Block = .{ .packed_bytes = @splat(0), .absmax_f16 = am_bits };
    for (0..32) |i| {
        const v0 = if (std.math.isFinite(src[i * 2])) src[i * 2] * inv else 0.0;
        const v1 = if (std.math.isFinite(src[i * 2 + 1])) src[i * 2 + 1] * inv else 0.0;
        const q0: u8 = encodeNf4(v0);
        const q1: u8 = encodeNf4(v1);
        out.packed_bytes[i] = q0 | (q1 << 4);
    }
    return out;
}

pub fn dequantizeNf4G64(blk: Nf4Block, dst: *[64]f32) void {
    const am = bitsToF16(blk.absmax_f16);
    for (0..32) |i| {
        const b = blk.packed_bytes[i];
        dst[i * 2] = NF4_LUT[b & 0xF] * am;
        dst[i * 2 + 1] = NF4_LUT[(b >> 4) & 0xF] * am;
    }
}

/// BitNet b1.58 ternary (`{-1, 0, +1}` encoded as `{0, 1, 2}` in 2-bit slots + F32 absmean `gamma`).
pub const BitNetI2SBlock = struct {
    packed_bytes: [64]u8,
    gamma: f32,
};

pub fn quantizeBitNetI2S(src: *const [256]f32) BitNetI2SBlock {
    var sum_abs: f64 = 0.0;
    for (src) |v| {
        if (std.math.isFinite(v)) sum_abs += @abs(v);
    }
    const gamma: f32 = @floatCast(sum_abs / 256.0);
    var out: BitNetI2SBlock = .{ .packed_bytes = @splat(0), .gamma = gamma };
    for (0..256) |i| {
        const t: i32 = @intFromFloat(safeDivRoundClamp(src[i], gamma, -1.0, 1.0));
        const code: u8 = @intCast(t + 1); // -1->0, 0->1, +1->2
        out.packed_bytes[i >> 2] |= (code & 0x3) << @intCast((i & 3) * 2);
    }
    return out;
}

pub fn dequantizeBitNetI2S(blk: BitNetI2SBlock, dst: *[256]f32) void {
    for (0..256) |i| {
        const code: u8 = (blk.packed_bytes[i >> 2] >> @intCast((i & 3) * 2)) & 0x3;
        const t: i32 = if (code <= 2) @as(i32, code) - 1 else 0;
        dst[i] = @as(f32, @floatFromInt(t)) * blk.gamma;
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// 7. Universal Byte-Level Row Quantizer, Dequantizer & Any-to-Any Repacker
// ═══════════════════════════════════════════════════════════════════════════

fn pack6BitArray(vals: []const u8, out_bytes: []u8) void {
    std.debug.assert(vals.len % 4 == 0 and out_bytes.len >= (vals.len / 4) * 3);
    var i: usize = 0;
    var o: usize = 0;
    while (i + 4 <= vals.len) : ({
        i += 4;
        o += 3;
    }) {
        const w: u32 = (@as(u32, vals[i] & 0x3F)) |
            (@as(u32, vals[i + 1] & 0x3F) << 6) |
            (@as(u32, vals[i + 2] & 0x3F) << 12) |
            (@as(u32, vals[i + 3] & 0x3F) << 18);
        out_bytes[o + 0] = @intCast(w & 0xFF);
        out_bytes[o + 1] = @intCast((w >> 8) & 0xFF);
        out_bytes[o + 2] = @intCast((w >> 16) & 0xFF);
    }
}

fn unpack6BitArray(in_bytes: []const u8, vals: []u8) void {
    std.debug.assert(vals.len % 4 == 0 and in_bytes.len >= (vals.len / 4) * 3);
    var i: usize = 0;
    var o: usize = 0;
    while (i + 4 <= vals.len) : ({
        i += 4;
        o += 3;
    }) {
        const w: u32 = @as(u32, in_bytes[o + 0]) |
            (@as(u32, in_bytes[o + 1]) << 8) |
            (@as(u32, in_bytes[o + 2]) << 16);
        vals[i + 0] = @intCast(w & 0x3F);
        vals[i + 1] = @intCast((w >> 6) & 0x3F);
        vals[i + 2] = @intCast((w >> 12) & 0x3F);
        vals[i + 3] = @intCast((w >> 18) & 0x3F);
    }
}

/// Required output byte length for quantizing `num_elems` floats into `fmt`.
/// Returns `error.InvalidShape` if `num_elems` is not a multiple of `fmt.blockSize()`.
pub fn serializedBytes(fmt: QuantFormat, num_elems: usize) !usize {
    const bs = fmt.blockSize();
    if (num_elems % bs != 0) return error.InvalidShape;
    return std.math.mul(usize, num_elems / bs, fmt.blockBytes()) catch return error.InvalidShape;
}

/// Quantize a contiguous slice of `f32` weights into `fmt`'s packed binary block stream.
pub fn quantizeRow(fmt: QuantFormat, src: []const f32, dst_bytes: []u8) !usize {
    const need = try serializedBytes(fmt, src.len);
    if (dst_bytes.len < need) return error.BufferTooSmall;
    const bs = fmt.blockSize();
    const bb = fmt.blockBytes();
    const n_blocks = src.len / bs;

    for (0..n_blocks) |bi| {
        const s = src[bi * bs .. (bi + 1) * bs];
        const o = dst_bytes[bi * bb .. (bi + 1) * bb];
        switch (fmt) {
            .fp16 => writeU16LE(o, f16ToBits(s[0])),
            .bf16 => writeU16LE(o, qs.f32ToBf16(s[0])),
            .fp8_e4m3 => {
                const blk = quantizeFp8E4M3Block(s[0..128]);
                @memcpy(o[0..128], &blk.q);
                writeF32LE(o[128..132], blk.scale);
            },
            .fp8_e5m2 => {
                const blk = quantizeFp8E5M2Block(s[0..128]);
                @memcpy(o[0..128], &blk.q);
                writeF32LE(o[128..132], blk.scale);
            },
            .mxfp8_e4m3 => {
                const blk = quantizeMxfp8(s[0..32]);
                @memcpy(o[0..32], &blk.q);
                o[32] = blk.e8m0;
            },
            .mxfp6_e3m2 => {
                const blk = quantizeMxfp6(s[0..32]);
                @memcpy(o[0..24], &blk.packed_bytes);
                o[24] = blk.e8m0;
            },
            .mxfp4 => {
                const blk = quantizeMxfp4(s[0..32]);
                @memcpy(o[0..16], &blk.packed_bytes);
                o[16] = blk.e8m0;
            },
            .nvfp4 => {
                const blk = quantizeNvfp4(s[0..256]);
                @memcpy(o[0..128], &blk.packed_bytes);
                @memcpy(o[128..144], &blk.mscales_e4m3);
                writeF32LE(o[144..148], blk.super_scale);
            },
            .hint8_h256 => {
                const blk = quantizeHint8H256(s[0..256]);
                @memcpy(o[0..256], std.mem.sliceAsBytes(&blk.q));
                writeF32LE(o[256..260], blk.scale);
            },
            .hint4l_g16_h256 => {
                const blk = quantizeHint4lG16H256(s[0..256]);
                @memcpy(o[0..128], &blk.q_bytes);
                pack6BitArray(&blk.mscales, o[128..140]);
                writeF32LE(o[140..144], blk.super_scale);
            },
            .hint4m_g32_h256 => {
                const blk = quantizeHint4mG32H256(s[0..256]);
                @memcpy(o[0..128], &blk.q_bytes);
                pack6BitArray(&blk.mscales, o[128..134]);
                writeF32LE(o[134..138], blk.super_scale);
            },
            .mlx_q8_g64 => quantizeAffineBits(8, 64, s[0..64], o),
            .mlx_q6_g64 => quantizeAffineBits(6, 64, s[0..64], o),
            .mlx_q4_g64 => {
                const blk = quantizeAffineQ4G64(s[0..64]);
                for (0..8) |w| std.mem.writeInt(u32, o[w * 4 .. (w + 1) * 4][0..4], blk.packed_u32[w], .little);
                writeU16LE(o[32..34], blk.scale_bf16);
                writeU16LE(o[34..36], blk.bias_bf16);
            },
            .mlx_q4_g32 => quantizeAffineBits(4, 32, s[0..32], o),
            .mlx_q3_g64 => quantizeAffineBits(3, 64, s[0..64], o),
            .mlx_q2_g64 => quantizeAffineBits(2, 64, s[0..64], o),
            .gguf_q8_0 => {
                const blk = quantizeGgufQ8_0(s[0..32]);
                writeU16LE(o[0..2], blk.d_f16);
                @memcpy(o[2..34], std.mem.sliceAsBytes(&blk.qs));
            },
            .gguf_q6_k => {
                const blk = quantizeGgufQ6K(s[0..256]);
                @memcpy(o[0..128], &blk.ql);
                @memcpy(o[128..192], &blk.qh);
                @memcpy(o[192..208], std.mem.sliceAsBytes(&blk.scales));
                writeU16LE(o[208..210], blk.d_f16);
            },
            .gguf_q5_k => {
                const blk = quantizeGgufQ5K(s[0..256]);
                writeU16LE(o[0..2], blk.d_f16);
                writeU16LE(o[2..4], blk.dmin_f16);
                @memcpy(o[4..16], &blk.scales);
                @memcpy(o[16..48], &blk.qh);
                @memcpy(o[48..176], &blk.qs);
            },
            .gguf_q4_k => {
                const blk = quantizeGgufQ4K(s[0..256]);
                writeU16LE(o[0..2], blk.d_f16);
                writeU16LE(o[2..4], blk.dmin_f16);
                @memcpy(o[4..16], &blk.scales);
                @memcpy(o[16..144], &blk.qs);
            },
            .gguf_q4_0 => {
                const blk = quantizeGgufQ4_0(s[0..32]);
                writeU16LE(o[0..2], blk.d_f16);
                @memcpy(o[2..18], &blk.qs);
            },
            .gguf_q3_k => {
                const blk = quantizeGgufQ3K(s[0..256]);
                @memcpy(o[0..32], &blk.hmask);
                @memcpy(o[32..96], &blk.qs);
                @memcpy(o[96..108], &blk.scales);
                writeU16LE(o[108..110], blk.d_f16);
            },
            .gguf_q2_k => {
                const blk = quantizeGgufQ2K(s[0..256]);
                @memcpy(o[0..16], &blk.scales);
                @memcpy(o[16..80], &blk.qs);
                writeU16LE(o[80..82], blk.d_f16);
                writeU16LE(o[82..84], blk.dmin_f16);
            },
            .awq_int4_g128 => {
                const blk = quantizeAwqInt4G128(s[0..128]);
                @memcpy(o[0..64], &blk.packed_bytes);
                writeU16LE(o[64..66], blk.scale_f16);
                o[66] = blk.zero_point;
            },
            .nf4_g64 => {
                const blk = quantizeNf4G64(s[0..64]);
                @memcpy(o[0..32], &blk.packed_bytes);
                writeU16LE(o[32..34], blk.absmax_f16);
            },
            .bitnet_i2_s => {
                const blk = quantizeBitNetI2S(s[0..256]);
                @memcpy(o[0..64], &blk.packed_bytes);
                writeF32LE(o[64..68], blk.gamma);
            },
        }
    }
    return need;
}

/// Dequantize a packed binary block stream of `fmt` back into contiguous `f32`.
pub fn dequantizeRow(fmt: QuantFormat, src_bytes: []const u8, dst: []f32) !void {
    const need = try serializedBytes(fmt, dst.len);
    if (src_bytes.len < need) return error.BufferTooSmall;
    const bs = fmt.blockSize();
    const bb = fmt.blockBytes();
    const n_blocks = dst.len / bs;

    for (0..n_blocks) |bi| {
        const i = src_bytes[bi * bb .. (bi + 1) * bb];
        const d = dst[bi * bs .. (bi + 1) * bs];
        switch (fmt) {
            .fp16 => d[0] = bitsToF16(readU16LE(i)),
            .bf16 => d[0] = qs.bf16ToF32(readU16LE(i)),
            .fp8_e4m3 => {
                var blk: Fp8Block128 = .{ .q = undefined, .scale = readF32LE(i[128..132]) };
                @memcpy(&blk.q, i[0..128]);
                dequantizeFp8E4M3Block(blk, d[0..128]);
            },
            .fp8_e5m2 => {
                var blk: Fp8Block128 = .{ .q = undefined, .scale = readF32LE(i[128..132]) };
                @memcpy(&blk.q, i[0..128]);
                dequantizeFp8E5M2Block(blk, d[0..128]);
            },
            .mxfp8_e4m3 => {
                var blk: Mxfp8Block = .{ .q = undefined, .e8m0 = i[32] };
                @memcpy(&blk.q, i[0..32]);
                dequantizeMxfp8(blk, d[0..32]);
            },
            .mxfp6_e3m2 => {
                var blk: Mxfp6Block = .{ .packed_bytes = undefined, .e8m0 = i[24] };
                @memcpy(&blk.packed_bytes, i[0..24]);
                dequantizeMxfp6(blk, d[0..32]);
            },
            .mxfp4 => {
                var blk: Mxfp4Block = .{ .packed_bytes = undefined, .e8m0 = i[16] };
                @memcpy(&blk.packed_bytes, i[0..16]);
                dequantizeMxfp4(blk, d[0..32]);
            },
            .nvfp4 => {
                var blk: Nvfp4Block = .{ .packed_bytes = undefined, .mscales_e4m3 = undefined, .super_scale = readF32LE(i[144..148]) };
                @memcpy(&blk.packed_bytes, i[0..128]);
                @memcpy(&blk.mscales_e4m3, i[128..144]);
                dequantizeNvfp4(blk, d[0..256]);
            },
            .hint8_h256 => {
                var blk: Hint8Block = .{ .q = undefined, .scale = readF32LE(i[256..260]) };
                @memcpy(std.mem.sliceAsBytes(&blk.q), i[0..256]);
                dequantizeHint8H256(blk, d[0..256]);
            },
            .hint4l_g16_h256 => {
                var blk: Hint4lBlock = .{ .q_bytes = undefined, .mscales = @splat(0), .super_scale = readF32LE(i[140..144]) };
                @memcpy(&blk.q_bytes, i[0..128]);
                unpack6BitArray(i[128..140], &blk.mscales);
                dequantizeHint4lG16H256(blk, d[0..256]);
            },
            .hint4m_g32_h256 => {
                var blk: Hint4mBlock = .{ .q_bytes = undefined, .mscales = @splat(0), .super_scale = readF32LE(i[134..138]) };
                @memcpy(&blk.q_bytes, i[0..128]);
                unpack6BitArray(i[128..134], &blk.mscales);
                dequantizeHint4mG32H256(blk, d[0..256]);
            },
            .mlx_q8_g64 => dequantizeAffineBits(8, 64, i, d[0..64]),
            .mlx_q6_g64 => dequantizeAffineBits(6, 64, i, d[0..64]),
            .mlx_q4_g64 => {
                var blk: AffineQ4Block = .{
                    .packed_u32 = undefined,
                    .scale_bf16 = readU16LE(i[32..34]),
                    .bias_bf16 = readU16LE(i[34..36]),
                };
                for (0..8) |w| blk.packed_u32[w] = std.mem.readInt(u32, i[w * 4 .. (w + 1) * 4][0..4], .little);
                dequantizeAffineQ4G64(blk, d[0..64]);
            },
            .mlx_q4_g32 => dequantizeAffineBits(4, 32, i, d[0..32]),
            .mlx_q3_g64 => dequantizeAffineBits(3, 64, i, d[0..64]),
            .mlx_q2_g64 => dequantizeAffineBits(2, 64, i, d[0..64]),
            .gguf_q8_0 => {
                const scale_h: f16 = @bitCast(readU16LE(i[0..2]));
                var q_i8: [32]i8 = undefined;
                @memcpy(std.mem.sliceAsBytes(&q_i8), i[2..34]);
                dequantizeGgufQ8_0(&q_i8, scale_h, d[0..32]);
            },
            .gguf_q6_k => {
                var blk: GgufQ6KBlock = .{ .ql = undefined, .qh = undefined, .scales = undefined, .d_f16 = readU16LE(i[208..210]) };
                @memcpy(&blk.ql, i[0..128]);
                @memcpy(&blk.qh, i[128..192]);
                @memcpy(std.mem.sliceAsBytes(&blk.scales), i[192..208]);
                dequantizeGgufQ6K(blk, d[0..256]);
            },
            .gguf_q5_k => {
                var blk: GgufQ5KBlock = .{ .d_f16 = readU16LE(i[0..2]), .dmin_f16 = readU16LE(i[2..4]), .scales = undefined, .qh = undefined, .qs = undefined };
                @memcpy(&blk.scales, i[4..16]);
                @memcpy(&blk.qh, i[16..48]);
                @memcpy(&blk.qs, i[48..176]);
                dequantizeGgufQ5K(blk, d[0..256]);
            },
            .gguf_q4_k => {
                var blk: GgufQ4KBlock = .{ .d_f16 = readU16LE(i[0..2]), .dmin_f16 = readU16LE(i[2..4]), .scales = undefined, .qs = undefined };
                @memcpy(&blk.scales, i[4..16]);
                @memcpy(&blk.qs, i[16..144]);
                dequantizeGgufQ4K(blk, d[0..256]);
            },
            .gguf_q4_0 => {
                var blk: GgufQ4_0Block = .{ .d_f16 = readU16LE(i[0..2]), .qs = undefined };
                @memcpy(&blk.qs, i[2..18]);
                dequantizeGgufQ4_0(blk, d[0..32]);
            },
            .gguf_q3_k => {
                var blk: GgufQ3KBlock = .{ .hmask = undefined, .qs = undefined, .scales = undefined, .d_f16 = readU16LE(i[108..110]) };
                @memcpy(&blk.hmask, i[0..32]);
                @memcpy(&blk.qs, i[32..96]);
                @memcpy(&blk.scales, i[96..108]);
                dequantizeGgufQ3K(blk, d[0..256]);
            },
            .gguf_q2_k => {
                var blk: GgufQ2KBlock = .{ .scales = undefined, .qs = undefined, .d_f16 = readU16LE(i[80..82]), .dmin_f16 = readU16LE(i[82..84]) };
                @memcpy(&blk.scales, i[0..16]);
                @memcpy(&blk.qs, i[16..80]);
                dequantizeGgufQ2K(blk, d[0..256]);
            },
            .awq_int4_g128 => {
                var blk: AwqInt4G128Block = .{ .packed_bytes = undefined, .scale_f16 = readU16LE(i[64..66]), .zero_point = i[66] };
                @memcpy(&blk.packed_bytes, i[0..64]);
                dequantizeAwqInt4G128(blk, d[0..128]);
            },
            .nf4_g64 => {
                var blk: Nf4Block = .{ .packed_bytes = undefined, .absmax_f16 = readU16LE(i[32..34]) };
                @memcpy(&blk.packed_bytes, i[0..32]);
                dequantizeNf4G64(blk, d[0..64]);
            },
            .bitnet_i2_s => {
                var blk: BitNetI2SBlock = .{ .packed_bytes = undefined, .gamma = readF32LE(i[64..68]) };
                @memcpy(&blk.packed_bytes, i[0..64]);
                dequantizeBitNetI2S(blk, d[0..256]);
            },
        }
    }
}

/// Universal any-to-any cross-format repacker (`gguf_q4_k -> hint4l`, `fp8 -> mxfp4`, `awq -> mlx_q4_g64`, etc.).
/// Returns `{ bytes_written, metrics }` comparing `dst_fmt` reconstruction against `src_fmt` dequantization.
pub const RepackResult = struct {
    bytes_written: usize,
    metrics: ErrorMetrics,
};

pub fn repackRow(
    allocator: std.mem.Allocator,
    src_fmt: QuantFormat,
    src_bytes: []const u8,
    dst_fmt: QuantFormat,
    dst_bytes: []u8,
    num_elems: usize,
) !RepackResult {
    const tmp_src = try allocator.alloc(f32, num_elems);
    defer allocator.free(tmp_src);
    try dequantizeRow(src_fmt, src_bytes, tmp_src);
    const written = try quantizeRow(dst_fmt, tmp_src, dst_bytes);
    const tmp_dst = try allocator.alloc(f32, num_elems);
    defer allocator.free(tmp_dst);
    try dequantizeRow(dst_fmt, dst_bytes[0..written], tmp_dst);
    return .{
        .bytes_written = written,
        .metrics = computeErrorMetrics(tmp_src, tmp_dst),
    };
}
