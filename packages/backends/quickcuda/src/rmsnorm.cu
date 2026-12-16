// One 256-thread block per contiguous row. Each warp contributes one partial.
extern "C" __global__ void qs_rmsnorm_f32(const float *x, const float *weight,
                                           float *out, unsigned width, float eps) {
    __shared__ float partial[8];
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31;
    const unsigned warp = tid >> 5;
    const unsigned long long row = (unsigned long long)blockIdx.x * width;
    float sum = 0.0f;
    for (unsigned i = tid; i < width; i += 256) {
        const float v = x[row + i];
        sum = fmaf(v, v, sum);
    }
    for (int step = 16; step; step >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, step);
    if (!lane) partial[warp] = sum;
    __syncthreads();
    if (!warp) {
        sum = lane < 8 ? partial[lane] : 0.0f;
        for (int step = 16; step; step >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, step);
        if (!lane) partial[0] = rsqrtf(sum / width + eps);
    }
    __syncthreads();
    for (unsigned i = tid; i < width; i += 256)
        out[row + i] = x[row + i] * partial[0] * weight[i];
}
