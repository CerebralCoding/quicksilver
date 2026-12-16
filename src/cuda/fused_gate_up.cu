// Slots 0 and 1 hold contiguous BF16 buffers. Slot 2 is QsGateUpParams by value.
struct GateUpParams { unsigned rows, width, mode, pad; };
static_assert(sizeof(GateUpParams) == 16, "QsGateUpParams layout");

extern "C" __global__ void qs_llm_fused_gate_up_bf16(
    const unsigned short *gate_up, unsigned short *out, GateUpParams p) {
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned row = blockIdx.y;
    if (col >= p.width || row >= p.rows) return;

    const unsigned long long base = (unsigned long long)row * p.width;
    const unsigned long long index = 2 * base + col;
    const float g = __uint_as_float((unsigned)gate_up[index] << 16);
    const float u = __uint_as_float((unsigned)gate_up[index + p.width] << 16);
    float activation;
    if (p.mode == 0) {
        const float e = expf(-fabsf(g));
        const float sigmoid = (g < 0 ? e : 1.0f) / (1.0f + e);
        activation = g < -80.0f ? 0.0f : g * sigmoid;
    } else {
        // Match the bounded tanh approximation in qs_llm.metal.
        const float x = fminf(20.0f, fmaxf(-20.0f, g));
        const float c = 0.7978845608f * (x + 0.044715f * x * x * x);
        activation = 0.5f * g * (1.0f + tanhf(fminf(15.0f, fmaxf(-15.0f, c))));
    }
    const unsigned bits = __float_as_uint(activation * u);
    out[base + col] = (bits & 0x7fffffffU) > 0x7f800000U
        ? (bits >> 16) | 0x40U
        : (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16;
}
