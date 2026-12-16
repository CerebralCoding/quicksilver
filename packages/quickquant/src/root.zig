//! `quickquant` — Complete Standalone LLM Quantization, Calibration, Binary I/O & Evaluation Suite
//! for the Quicksilver Ecosystem (`quicksilver-ai/quicksilver`).
//!
//! Modules:
//! - `formats`: All 27 major LLM weight quantization formats + universal any-to-any `repackRow`
//! - `hadamard`: Exact orthonormal Fast Walsh-Hadamard Transform (`fwht`, `fwht256`)
//! - `gguf`: Zero-copy `mmap` GGUF v2/v3 reader + aligned GGUF v3 binary writer
//! - `safetensors_writer`: Deterministic Safetensors v1 streaming writer
//! - `calibrate`: Running activation statistics & damped Hessian `H = X^T X` Cholesky inverse
//! - `gptq`: Block-wise Optimal Brain Quantization (GPTQ) with `act_order` & HINT WHT support
//! - `awq`: Activation-Aware Weight Quantization (AWQ) scale grid search & SmoothQuant migration
//! - `metrics`: Exact `KLD(P || Q)`, symmetric `JSD`, top-1/top-5 agreement, and `Perplexity`
//! - `recipes`: 9 built-in production mixed-precision recipes + glob matcher + JSON plan export
//! - `bit_alloc`: Sensitivity-driven per-layer marginal-utility bit-budget allocator
//! - `converter`: End-to-end Safetensors/GGUF model inspector, planner & converter

pub const hadamard = @import("hadamard.zig");
pub const formats = @import("formats.zig");
pub const gguf = @import("gguf.zig");
pub const safetensors_writer = @import("safetensors_writer.zig");
pub const calibrate = @import("calibrate.zig");
pub const gptq = @import("gptq.zig");
pub const awq = @import("awq.zig");
pub const metrics = @import("metrics.zig");
pub const recipes = @import("recipes.zig");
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

pub const GgufFile = gguf.GgufFile;
pub const GgufWriter = gguf.GgufWriter;
pub const GgmlType = gguf.GgmlType;
pub const SafetensorsWriter = safetensors_writer.SafetensorsWriter;

pub const ActivationStats = calibrate.ActivationStats;
pub const HessianAccumulator = calibrate.HessianAccumulator;
pub const choleskyInverse = calibrate.choleskyInverse;
pub const GptqConfig = gptq.GptqConfig;
pub const GptqResult = gptq.GptqResult;
pub const quantizeMatrixGptq = gptq.quantizeMatrixGptq;
pub const AwqConfig = awq.AwqConfig;
pub const AwqScaleResult = awq.AwqScaleResult;
pub const searchAwqScales = awq.searchAwqScales;
pub const computeSmoothQuantScales = awq.computeSmoothQuantScales;

pub const LogitEvalSummary = metrics.LogitEvalSummary;
pub const PplResult = metrics.PplResult;
pub const evalLogitKld = metrics.evalLogitKld;
pub const evalLogitKldBf16 = metrics.evalLogitKldBf16;
pub const evalPerplexity = metrics.evalPerplexity;

pub const QuantRecipe = recipes.QuantRecipe;
pub const PlanEntry = recipes.PlanEntry;
pub const builtinRecipe = recipes.builtinRecipe;
pub const resolveTensorFormat = recipes.resolveTensorFormat;
pub const serializePlanJson = recipes.serializePlanJson;

pub const LayerSensitivity = bit_alloc.LayerSensitivity;
pub const BitChoice = bit_alloc.BitChoice;
pub const allocateBitBudget = bit_alloc.allocateBitBudget;
pub const WeightPlan = @import("decode.zig").WeightPlan;
