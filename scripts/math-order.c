// Run in separate processes against each backend and compare stdout byte for byte.
#include <mlx/c/mlx.h>
#include <assert.h>
#include <stdio.h>
#define OK(call) assert((call)==0)
int main(void) {
    mlx_stream s=mlx_default_gpu_stream_new();
    int widths[]={1,7,8,31,256,257,6656,6657,8193};
    mlx_dtype types[]={MLX_FLOAT32,MLX_FLOAT16,MLX_BFLOAT16};
    float x[2*8193],w[8193],b[8193];
    for(int i=0;i<2*8193;i++) x[i]=((i*23)%67-33)*.03125f+(i%17==0?8.f:0.f);
    for(int i=0;i<8193;i++){w[i]=(i%5+1)*.375f;b[i]=((i%9)-4)*.015625f;}
    for(int t=0;t<3;t++) for(int j=0;j<9;j++){
        int n=widths[j];
        mlx_array src[]={mlx_array_new_data(x,(int[]){2,n},2,MLX_FLOAT32),
            mlx_array_new_data(w,&n,1,MLX_FLOAT32),mlx_array_new_data(b,&n,1,MLX_FLOAT32)};
        mlx_array a[3], y=mlx_array_new(), f=mlx_array_new();
        for(int i=0;i<3;i++){
            a[i]=mlx_array_new();
            OK(mlx_astype(&a[i],src[i],types[t],s));
        }
        OK(mlx_fast_layer_norm(&y,a[0],a[1],a[2],1e-5f,s));
        assert(mlx_array_dtype(y)==types[t] && mlx_array_size(y)==2*n);
        OK(mlx_astype(&f,y,MLX_FLOAT32,s));
        OK(mlx_array_eval(f));
        assert(fwrite(mlx_array_data_float32(f),sizeof(float),2*n,stdout)==(size_t)2*n);
        for(int i=0;i<3;i++){OK(mlx_array_free(a[i]));OK(mlx_array_free(src[i]));}
        OK(mlx_array_free(y));OK(mlx_array_free(f));
    }
    OK(mlx_stream_free(s));
}
