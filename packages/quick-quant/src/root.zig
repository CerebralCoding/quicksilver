//! `quick-quant` — Standalone Quantization, Repacking & Format Conversion Library for Quicksilver.
//!
//! Supports ALL 27 major LLM weight quantization formats with deterministic quantize/dequantize
//! and universal any-to-any cross-format repacking (`repackRow`):
//! - **Float & FP8**: `fp16`, `bf16`, `fp8_e4m3` (OCP E4M3FN / DeepSeek V3), `fp8_e5m2`
//! - **OCP Microscaling & Blackwell**: `mxfp8_e4m3`, `mxfp6_e3m2`, `mxfp4`, `nvfp4`
//! - **HINT / TurboNAX Hadamard**: `hint8_h256`, `hint4l_g16_h256`, `hint4m_g32_h256`
//! - **MLX Affine**: `mlx_q8_g64`, `mlx_q6_g64`, `mlx_q4_g64`, `mlx_q4_g32`, `mlx_q3_g64`, `mlx_q2_g64`
//! - **llama.cpp / GGUF**: `gguf_q8_0`, `gguf_q6_k`, `gguf_q5_k`, `gguf_q4_k`, `gguf_q4_0`, `gguf_q3_k`, `gguf_q2_k`
//! - **AWQ / GPTQ, QLoRA NF4 & BitNet**: `awq_int4_g128`, `nf4_g64`, `bitnet_i2_s`
//! - **Error Metrics & Per-Layer Bit-Budget Allocation**: `computeErrorMetrics`, `allocateBitBudget`

pub const hadamard = @import("hadamard.zig");
pub const formats = @import("formats.zig");
pub const bit_alloc = @import("bit_alloc.zig");
pub const converter = @import("converter.zig");

pub const QuantFamily = formats.QuantFamily;
pub const QuantFormat = formats.QuantFormat;
pub const ErrorMetrics = formats.ErrorMetrics;
pub const RepackResult = formats.RepackResult;

pub const Fp8Block128 = formats.Fp8Block128;
pub const Mxfp8Block = formats.Mxfp8Block;
pub const Mxfp6Block = formats.Mxfp6Block;
pub const Mxfp4Block = formats.Mxfp4Block;
pub const Nvfp4Block = formats.Nvfp4Block;
pub const Hint8Block = formats.Hint8Block;
pub const Hint4lBlock = formats.Hint4lBlock;
pub const Hint4mBlock = formats.Hint4mBlock;
pub const AffineQ4Block = formats.AffineQ4Block;
pub const GgufQ8_0Block = formats.GgufQ8_0Block;
pub const GgufQ4_0Block = formats.GgufQ4_0Block;
pub const GgufQ4KBlock = formats.GgufQ4KBlock;
pub const GgufQ5KBlock = formats.GgufQ5KBlock;
pub const GgufQ6KBlock = formats.GgufQ6KBlock;
pub const GgufQ3KBlock = formats.GgufQ3KBlock;
pub const GgufQ2KBlock = formats.GgufQ2KBlock;
pub const AwqInt4G128Block = formats.AwqInt4G128Block;
pub const Nf4Block = formats.Nf4Block;
pub const BitNetI2SBlock = formats.BitNetI2SBlock;

pub const fwht = hadamard.fwht;
pub const fwht256 = hadamard.fwht256;

pub const encodeFp8E4M3 = formats.encodeFp8E4M3;
pub const decodeFp8E4M3 = formats.decodeFp8E4M3;
pub const encodeFp8E5M2 = formats.encodeFp8E5M2;
pub const decodeFp8E5M2 = formats.decodeFp8E5M2;
pub const encodeFp6E3M2 = formats.encodeFp6E3M2;
pub const decodeFp6E3M2 = formats.decodeFp6E3M2;
pub const encodeE2M1 = formats.encodeE2M1;

pub const quantizeAffineQ4G64 = formats.quantizeAffineQ4G64;
pub const dequantizeAffineQ4G64 = formats.dequantizeAffineQ4G64;
pub const quantizeHint8H256 = formats.quantizeHint8H256;
pub const dequantizeHint8H256 = formats.dequantizeHint8H256;
pub const quantizeHint4lG16H256 = formats.quantizeHint4lG16H256;
pub const dequantizeHint4lG16H256 = formats.dequantizeHint4lG16H256;
pub const quantizeHint4mG32H256 = formats.quantizeHint4mG32H256;
pub const dequantizeHint4mG32H256 = formats.dequantizeHint4mG32H256;
pub const quantizeMxfp8 = formats.quantizeMxfp8;
pub const dequantizeMxfp8 = formats.dequantizeMxfp8;
pub const quantizeMxfp6 = formats.quantizeMxfp6;
pub const dequantizeMxfp6 = formats.dequantizeMxfp6;
pub const quantizeMxfp4 = formats.quantizeMxfp4;
pub const dequantizeMxfp4 = formats.dequantizeMxfp4;
pub const quantizeNvfp4 = formats.quantizeNvfp4;
pub const dequantizeNvfp4 = formats.dequantizeNvfp4;
pub const quantizeGgufQ8_0 = formats.quantizeGgufQ8_0;
pub const dequantizeGgufQ8_0 = formats.dequantizeGgufQ8_0;
pub const quantizeGgufQ4_0 = formats.quantizeGgufQ4_0;
pub const dequantizeGgufQ4_0 = formats.dequantizeGgufQ4_0;
pub const quantizeGgufQ4K = formats.quantizeGgufQ4K;
pub const dequantizeGgufQ4K = formats.dequantizeGgufQ4K;
pub const quantizeGgufQ5K = formats.quantizeGgufQ5K;
pub const dequantizeGgufQ5K = formats.dequantizeGgufQ5K;
pub const quantizeGgufQ6K = formats.quantizeGgufQ6K;
pub const dequantizeGgufQ6K = formats.dequantizeGgufQ6K;
pub const quantizeGgufQ3K = formats.quantizeGgufQ3K;
pub const dequantizeGgufQ3K = formats.dequantizeGgufQ3K;
pub const quantizeGgufQ2K = formats.quantizeGgufQ2K;
pub const dequantizeGgufQ2K = formats.dequantizeGgufQ2K;
pub const quantizeAwqInt4G128 = formats.quantizeAwqInt4G128;
pub const dequantizeAwqInt4G128 = formats.dequantizeAwqInt4G128;
pub const quantizeNf4G64 = formats.quantizeNf4G64;
pub const dequantizeNf4G64 = formats.dequantizeNf4G64;
pub const quantizeBitNetI2S = formats.quantizeBitNetI2S;
pub const dequantizeBitNetI2S = formats.dequantizeBitNetI2S;

pub const serializedBytes = formats.serializedBytes;
pub const quantizeRow = formats.quantizeRow;
pub const dequantizeRow = formats.dequantizeRow;
pub const repackRow = formats.repackRow;
pub const computeErrorMetrics = formats.computeErrorMetrics;

pub const LayerSensitivity = bit_alloc.LayerSensitivity;
pub const BitChoice = bit_alloc.BitChoice;
pub const allocateBitBudget = bit_alloc.allocateBitBudget;
