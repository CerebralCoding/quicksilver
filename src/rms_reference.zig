//! Executable test reference for the weighted MLX BF16 RMSNorm epilogue.
//! The inverse RMS is an input. Reduction and rsqrt are checked separately.
const types = @import("quicksilver").types;

pub fn weighted(w: f32, x: f32, inv: f32) f32 {
    return w * types.bf16ToF32(types.f32ToBf16(x * inv));
}
