// Relink an MLX-C consumer without importing any Quicksilver declarations.
#include <mlx/c/mlx.h>
#include <math.h>
#include <stdio.h>
int main(void) {
    const int shape[] = {2, 2};
    const float x[] = {3, 4, 0, 0}, w[] = {2, .5f};
    const float expected[] = {6, 2, 0, 0};
    mlx_array input = mlx_array_new_data(x, shape, 2, MLX_FLOAT32);
    mlx_array weights = mlx_array_new_data(w, shape + 1, 1, MLX_FLOAT32);
    mlx_array output = mlx_array_new();
    mlx_stream stream = mlx_stream_new();
    int result = 1;
    if (mlx_fast_rms_norm(&output, input, weights, 1e-5f, stream) ||
        mlx_array_eval(output)) goto done;
    const float *data = mlx_array_data_float32(output);
    if (!data) goto done;
    for (int i = 0; i < 4; ++i)
        if (!isfinite(data[i]) || fabsf(data[i] - expected[i] / sqrtf(12.50001f)) > 2e-5f)
            goto done;
    puts("MLX-C consumer passed");
    result = 0;
done:
    mlx_array_free(output);
    mlx_array_free(weights);
    mlx_array_free(input);
    mlx_stream_free(stream);
    return result;
}
