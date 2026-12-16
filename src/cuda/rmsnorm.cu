// Mirrors QsRmsNormParams. One block per row, 1..8 complete warps.
struct Params { unsigned rows, width; float epsilon; unsigned weighted; };
extern "C" __global__ void qs_rms_norm_f32(const float *x, const float *w,
                                            float *y, Params p) {
    if (blockIdx.x >= p.rows) return;
    const unsigned long long row = (unsigned long long)blockIdx.x * p.width;
    const unsigned tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    __shared__ float partial[8];
    float sum = 0;
    for (unsigned long long i = tid; i < p.width; i += blockDim.x) {
        float v = x[row + i];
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
        y[row + i] = x[row + i] * partial[0] * (p.weighted ? w[i] : 1.0f);
}
