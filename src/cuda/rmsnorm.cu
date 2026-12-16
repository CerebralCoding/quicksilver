// Mirrors QsRmsNormParams. One block per row, 1..8 complete warps.
struct Params { unsigned rows, width; float epsilon; unsigned weighted; };
static_assert(sizeof(Params) == 16, "QsRmsNormParams layout");

// NVRTC does not require CUDA Toolkit headers. Convert only at the boundaries.
__device__ float decode(float v) { return v; }
__device__ float decode(unsigned short bits) {
    return __uint_as_float((unsigned)bits << 16);
}
__device__ void store(float &dst, float v) { dst = v; }
__device__ void store(unsigned short &dst, float v) {
    unsigned bits = __float_as_uint(v);
    // Round to nearest even and keep NaNs quiet.
    dst = (bits & 0x7fffffffU) > 0x7f800000U
        ? (bits >> 16) | 0x40U
        : (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16;
}

template<class T>
__device__ void rms_norm(const T *x, const T *w, T *y, Params p) {
    if (blockIdx.x >= p.rows) return;
    const unsigned long long row = (unsigned long long)blockIdx.x * p.width;
    const unsigned tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    __shared__ float partial[8];
    float sum = 0;
    for (unsigned long long i = tid; i < p.width; i += blockDim.x) {
        float v = decode(x[row + i]);
        sum = fmaf(v, v, sum);
    }
    for (int d = 16; d; d /= 2) sum += __shfl_down_sync(0xffffffffu, sum, d);
    if (!lane) partial[warp] = sum;
    __syncthreads();
    if (!warp) {
        sum = lane < blockDim.x / 32 ? partial[lane] : 0;
        for (int d = 16; d; d /= 2) sum += __shfl_down_sync(0xffffffffu, sum, d);
        if (!lane) partial[0] = rsqrtf(sum / p.width + p.epsilon);
    }
    __syncthreads();
    for (unsigned long long i = tid; i < p.width; i += blockDim.x)
        store(y[row + i], decode(x[row + i]) * partial[0] * (p.weighted ? decode(w[i]) : 1.0f));
}

// Slots 0..2 are device pointers. Slot 1 aliases x when weighted == 0.
// Slot 3 is the by-value parameter block for both entrypoints.
extern "C" __global__ void qs_rms_norm_f32(const float *x, const float *w,
                                           float *y, Params p) {
    rms_norm(x, w, y, p);
}
extern "C" __global__ void qs_rms_norm_bf16(const unsigned short *x, const unsigned short *w,
                                            unsigned short *y, Params p) {
    rms_norm(x, w, y, p);
}
