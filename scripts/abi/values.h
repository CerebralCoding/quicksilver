#pragma once
#include <mlx/c/mlx.h>
#include <assert.h>

#include <string.h>
#include <stdint.h>

#define SCALAR(type,suffix,dt) do { \
    type input=(type)7,output=(type)0; \
    mlx_array value=mlx_array_new_data(&input,(int[]){1},1,dt); \
    assert(mlx_array_itemsize(value)==sizeof(input) && mlx_dtype_size(dt)==sizeof(input)); \
    assert(mlx_array_strides(value)[0]==1); \
    assert(mlx_array_item_##suffix(&output,value)==0); \
    assert(memcmp(&input,&output,sizeof(input))==0); \
    assert(memcmp(&input,mlx_array_data_##suffix(value),sizeof(input))==0); \
    assert(mlx_array_free(value)==0); \
} while(0)

static void scalar_and_container_checks(void) {
    SCALAR(bool,bool,MLX_BOOL);
    SCALAR(float,float32,MLX_FLOAT32);
    SCALAR(bfloat16_t,bfloat16,MLX_BFLOAT16);
    SCALAR(float16_t,float16,MLX_FLOAT16);
    SCALAR(int8_t,int8,MLX_INT8);
    SCALAR(int16_t,int16,MLX_INT16);
    SCALAR(int32_t,int32,MLX_INT32);
    SCALAR(int64_t,int64,MLX_INT64);
    SCALAR(uint8_t,uint8,MLX_UINT8);
    SCALAR(uint16_t,uint16,MLX_UINT16);
    SCALAR(uint32_t,uint32,MLX_UINT32);
    SCALAR(uint64_t,uint64,MLX_UINT64);

    mlx_array a=mlx_array_new_bool(false),b=mlx_array_new_float32(2),c=mlx_array_new();
    assert(mlx_array_set_int(&a,7)==0 && mlx_array_data_int32(a)[0]==7);
    assert(mlx_array_set_bool(&a,true)==0 && mlx_array_data_bool(a)[0]);
    assert(mlx_array_set_float(&a,3)==0 && mlx_array_data_float32(a)[0]==3);
    assert(mlx_array_set_float32(&a,4)==0 && mlx_array_data_float32(a)[0]==4);
    assert(mlx_array_set_data(&a,(float[]){5},(int[]){1},1,MLX_FLOAT32)==0);
    mlx_map_string_to_array m=mlx_map_string_to_array_new();
    assert(mlx_map_string_to_array_insert(m,"a",a)==0);
    assert(mlx_map_string_to_array_get(&c,m,"a")==0);
    assert(mlx_map_string_to_array_free(m)==0 && mlx_array_data_float32(c)[0]==5);
    mlx_vector_array v=mlx_vector_array_new_data(&a,1);
    assert(mlx_vector_array_append_value(v,b)==0 && mlx_vector_array_size(v)==2);
    assert(mlx_vector_array_free(v)==0);
    v=mlx_vector_array_new_value(c);
    assert(mlx_vector_array_size(v)==1 && mlx_vector_array_free(v)==0);
    assert(mlx_array_free(a)==0 && mlx_array_free(b)==0 && mlx_array_free(c)==0);
    mlx_string str=mlx_string_new_data("test"), dst=mlx_string_new();
    assert(mlx_string_set(&dst,str)==0 && mlx_string_free(str)==0);
    assert(!strcmp(mlx_string_data(dst),"test"));
    assert(mlx_version(&dst)==0 && mlx_string_data(dst)[0]);
    assert(mlx_string_free(dst)==0);
    mlx_vector_string names=mlx_vector_string_new_data((const char*[]){"a","b"},2);
    assert(names.ctx != NULL && mlx_vector_string_free(names)==0);
    mlx_map_string_to_string props=mlx_map_string_to_string_new();
    assert(mlx_map_string_to_string_free(props)==0);
}

static void released(void *payload) {
    ++*(int *)payload;
}

static void value_checks(void) {
    scalar_and_container_checks();
    mlx_vector_string empty=mlx_vector_string_new();
    assert(empty.ctx && mlx_vector_string_free(empty)==0);
    int destroyed=0;
    mlx_array raw=mlx_array_new_data_managed(&destroyed,(int[]){1},1,MLX_INT32,released);
    assert(raw.ctx && destroyed==0 && mlx_array_free(raw)==0 && destroyed==1);
    int calls = 0;
    float data[] = {2.5f, 8.f};
    int shape[] = {2};
    mlx_array a = mlx_array_new_data_managed_payload(
        data, shape, 1, MLX_FLOAT32, &calls, released);
    assert(a.ctx && mlx_array_size(a) == 2 && mlx_array_ndim(a) == 1 && mlx_array_shape(a)[0] == 2);
    assert(mlx_array_nbytes(a) == sizeof data);
    mlx_array b = mlx_array_new();
    assert(mlx_array_set(&b, a) == 0);
    assert(mlx_array_free(a) == 0 && calls == 0);
    assert(mlx_array_data_float32(b)[1] == 8.f);
    assert(mlx_array_free(b) == 0 && calls == 1);

}
