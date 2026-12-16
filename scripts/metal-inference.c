// Remote Metal integration cases using the pinned upstream MLX-C headers.
#include <mlx/c/mlx.h>
#include <assert.h>
#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

#define OK(expr) assert((expr) == 0)
#define ARRAY(data, type, ...) mlx_array_new_data(data, (int[]){__VA_ARGS__}, sizeof((int[]){__VA_ARGS__})/sizeof(int), type)
#define F(data, ...) ARRAY(data, MLX_FLOAT32, __VA_ARGS__)
static mlx_stream stream;
static const mlx_array none = {0};
static void check(mlx_array a, const float *values, size_t n) {
    OK(mlx_array_eval(a));
    assert(mlx_array_size(a)==n && mlx_array_dtype(a)==MLX_FLOAT32);
    const float *p=mlx_array_data_float32(a);
    assert(p);
    for(size_t i=0;i<n;i++) {
        if (!(fabsf(p[i]-values[i])<=0.00001f)) fprintf(stderr,"value %zu: %g expected %g\n",i,p[i],values[i]);
        assert(fabsf(p[i]-values[i])<=0.00001f);
    }
}
static void release(mlx_array a) { OK(mlx_array_free(a)); }

static void normalization(void) {
    float data[]={1,3,1,3}, w[]={2,4}, b[]={3,5};
    mlx_array x=F(data,2,2), weight=F(w,2), bias=F(b,2), y=mlx_array_new();
    OK(mlx_fast_layer_norm(&y,x,weight,bias,0,stream));
    check(y,(float[]){1,9,1,9},4);
    OK(mlx_fast_layer_norm(&y,x,none,none,0,stream));
    check(y,(float[]){-1,1,-1,1},4);
    OK(mlx_softmax(&y,x,true,stream));
    check(y,(float[]){.05960146,.44039854,.05960146,.44039854},4);
    OK(mlx_softmax_axes(&y,x,(int[]){0},1,false,stream));
    check(y,(float[]){.5,.5,.5,.5},4);
    assert(mlx_softmax_axes(&y,x,(int[]){-1,1},2,false,stream)!=0);
    assert(mlx_fast_layer_norm(&y,x,x,bias,0,stream)!=0);
    release(y);release(x);release(weight);release(bias);
    puts("layer norm and softmax passed");
}
static void sampling(void) {
    float data[]={1000,-1000,-1000,1000};
    mlx_array x=F(data,2,2), key=mlx_array_new(), y=mlx_array_new();
    OK(mlx_random_key(&key,123));
    OK(mlx_random_categorical_num_samples(&y,x,-1,3,key,stream));
    OK(mlx_array_eval(y));
    assert(mlx_array_size(y)==6 && mlx_array_dim(y,1)==3);
    for(int i=0;i<6;i++) assert(mlx_array_data_uint32(y)[i]==i/3);
    OK(mlx_random_categorical_shape(&y,x,1,(int[]){3,2},2,key,stream));
    OK(mlx_array_eval(y));
    assert(mlx_array_size(y)==6 && mlx_array_dim(y,1)==2);
    for(int i=0;i<6;i++) assert(mlx_array_data_uint32(y)[i]==i%2);
    assert(mlx_random_categorical_shape(&y,x,1,(int[]){3},1,key,stream)!=0);
    release(x);release(key);release(y);
    puts("categorical passed");
}
static void fp8(void) {
    uint8_t codes[256];
    for(int i=0;i<256;i++) codes[i]=i;
    mlx_array packed=ARRAY(codes,MLX_UINT8,256), decoded=mlx_array_new(), again=mlx_array_new();
    OK(mlx_from_fp8(&decoded,packed,MLX_FLOAT32,stream));
    OK(mlx_to_fp8(&again,decoded,stream));
    OK(mlx_array_eval(again));
    const float *x=mlx_array_data_float32(decoded);
    const uint8_t *y=mlx_array_data_uint8(again);
    for(int i=0;i<256;i++) {
        int mag=i&127, exp=mag>>3;
        if(mag==127) { assert(isnan(x[i]) && (y[i]&127)==127);continue; }
        float v=ldexpf((mag&7)+(exp?8:0),exp?exp-10:-9);
        assert(x[i]==(i&128?-v:v) && y[i]==i);
    }
    float edges[]={INFINITY,-INFINITY,1.0625f,1.1875f,0x1p-10f,0x1.8p-9f};
    mlx_array e=F(edges,6);
    OK(mlx_to_fp8(&again,e,stream));
    OK(mlx_array_eval(again));
    assert(!memcmp(mlx_array_data_uint8(again),(uint8_t[]){126,254,56,58,0,2},6));
    assert(mlx_to_fp8(&again,packed,stream)!=0);
    release(e);release(packed);release(decoded);release(again);
    puts("FP8 passed");
}
static void gated(void) {
    float one[]={1,1,1}, vdata[]={2,9,4}, decay[]={1,.5,.5}, gain[]={1,1,.5};
    bool enabled[]={true,false,true};
    mlx_array q=F(one,1,3,1,1),v=F(vdata,1,3,1,1),g=F(decay,1,3,1),b=F(gain,1,3,1);
    mlx_array mask=ARRAY(enabled,MLX_BOOL,1,3),y=mlx_array_new(),state=mlx_array_new();
    mlx_vector_array result=mlx_vector_array_new();
    OK(mlx_fast_gated_delta_update(&result,q,q,v,g,b,none,mask,stream));
    OK(mlx_vector_array_get(&y,result,0));
    OK(mlx_vector_array_get(&state,result,1));
    OK(mlx_vector_array_free(result));
    check(y,(float[]){2,0,2.5},3);
    check(state,(float[]){2.5},1);
    release(q);release(v);release(g);release(b);release(mask);release(y);release(state);
    puts("gated delta passed");
}
static void matrices(void) {
    float data[66], masks[]={1,0}, scale[]={2};
    for(int i=0;i<66;i++) data[i]=1;
    int32_t bounds[]={0,2,2,33,7,7};
    mlx_array x=F(data,1,33),w=F(data,33,1),y=mlx_array_new();
    mlx_array ranges=ARRAY(bounds,MLX_INT32,3,2), left=F(masks,1,2), out=F(scale,1,1);
    OK(mlx_segmented_mm(&y,x,w,ranges,stream));
    check(y,(float[]){2,31,0},3);
    assert(mlx_segmented_mm(&y,x,w,left,stream)!=0);
    OK(mlx_block_masked_mm(&y,x,w,32,out,left,none,stream));
    check(y,(float[]){64},1);
    assert(mlx_block_masked_mm(&y,x,w,16,out,left,none,stream)!=0);
    release(x);release(w);release(left);release(out);release(ranges);
    puts("masked and segmented passed");

    for(int i=0;i<64;i++) data[i]=i<32?6:-6;
    mlx_optional_int def={0};
    x=F(data,1,32);w=F(data,2,32);
    const char *modes[]={"nvfp4","mxfp4","mxfp8"};
    for(int i=0;i<3;i++) {
        OK(mlx_qqmm(&y,x,w,none,def,def,modes[i],none,none,stream));
        check(y,(float[]){1152,-1152},2);
    }
    assert(mlx_qqmm(&y,x,w,none,def,def,"affine",none,none,stream)!=0);
    uint32_t codes[]={0x22222222,0x22222222,0xaaaaaaaa,0xaaaaaaaa};
    uint8_t scales[]={56,64};
    mlx_array packed=ARRAY(codes,MLX_UINT32,1,4), sc=ARRAY(scales,MLX_UINT8,1,2);
    OK(mlx_qqmm(&y,x,packed,sc,def,def,"nvfp4",none,none,stream));
    check(y,(float[]){-96},1);
    float g[]={2688};
    mlx_array gain=F(g,1);
    OK(mlx_qqmm(&y,x,packed,sc,def,def,"nvfp4",gain,gain,stream));
    check(y,(float[]){-96},1);
    assert(mlx_qqmm(&y,x,packed,sc,def,def,"nvfp4",gain,none,stream)!=0);
    release(gain);release(packed);release(sc);release(w);
    w=F(data,2,1,32);
    uint32_t order[]={1,0};
    mlx_array ids=ARRAY(order,MLX_UINT32,2);
    OK(mlx_gather_qqmm(&y,x,w,none,none,ids,def,def,"mxfp4",none,none,false,stream));
    check(y,(float[]){-1152,1152},2);
    OK(mlx_gather_qqmm(&y,x,w,none,none,none,def,def,"mxfp4",none,none,false,stream));
    check(y,(float[]){1152,-1152},2);
    release(ids);release(x);release(w);release(y);
    puts("qqmm and gathered qqmm passed");
}
static int identity(mlx_vector_array *out, const mlx_vector_array input, void *payload) {
    ++*(int*)payload;
    return mlx_depends(out,input,input);
}
extern int mlx_slice_update_inplace(mlx_array,mlx_array,const int*,size_t,const int*,size_t,const int*,size_t,mlx_stream);
extern int mlx_empty(mlx_array*,const int*,size_t,mlx_dtype,mlx_stream);
static void runtime(mlx_device dev) {
    int count,index;
    bool available;
    mlx_device_type type;
    mlx_device copy=mlx_device_new();
    OK(mlx_device_count(&count,MLX_GPU));assert(count>0);
    OK(mlx_device_get_index(&index,dev));assert(index==0);
    OK(mlx_device_get_type(&type,dev));assert(type==MLX_GPU);
    OK(mlx_device_is_available(&available,dev));assert(available);
    OK(mlx_metal_is_available(&available));assert(available);
    OK(mlx_device_set(&copy,dev));assert(mlx_device_equal(dev,copy));
    OK(mlx_get_default_device(&copy));OK(mlx_set_default_device(copy));
    mlx_device_info info=mlx_device_info_new();
    OK(mlx_device_info_get(&info,dev));
    const char *name=NULL;
    size_t size=0;
    OK(mlx_device_info_get_string(&name,info,"device_name"));assert(name && *name);
    OK(mlx_device_info_get_size(&size,info,"max_buffer_length"));assert(size>0);
    OK(mlx_device_info_free(info));
    mlx_stream cpu=mlx_default_cpu_stream_new(),a=mlx_stream_new_device(dev),b=mlx_stream_new();
    OK(mlx_stream_set(&b,a));assert(mlx_stream_equal(a,b));
    OK(mlx_stream_get_device(&copy,b));assert(mlx_device_equal(copy,dev));
    OK(mlx_device_free(copy));OK(mlx_stream_free(cpu));OK(mlx_stream_free(a));OK(mlx_stream_free(b));
    OK(mlx_get_active_memory(&size));OK(mlx_get_peak_memory(&size));OK(mlx_get_cache_memory(&size));
    OK(mlx_reset_peak_memory());OK(mlx_clear_cache());
    OK(mlx_set_cache_limit(&size,1048576));OK(mlx_set_cache_limit(&size,size));
    OK(mlx_set_memory_limit(&size,1048576));OK(mlx_set_wired_limit(&size,0));
    int calls=0;
    mlx_closure f=mlx_closure_new_func_payload(identity,&calls,NULL),compiled={0};
    OK(mlx_compile(&compiled,f,false));OK(mlx_closure_free(f));
    mlx_array x=F(((float[]){1,2}),2);
    mlx_vector_array inputs=mlx_vector_array_new_value(x),outputs=mlx_vector_array_new();
    OK(mlx_closure_apply(&outputs,compiled,inputs));assert(calls==1 && mlx_vector_array_size(outputs)==1);
    OK(mlx_async_eval(outputs));OK(mlx_eval(outputs));OK(mlx_closure_free(compiled));
    OK(mlx_detail_compile_clear_cache((mlx_compile_cache){0}));
    mlx_vector_string in=mlx_vector_string_new_data((const char*[]){"src"},1);
    mlx_vector_string out=mlx_vector_string_new_data((const char*[]){"dst"},1);
    mlx_fast_metal_kernel kernel=mlx_fast_metal_kernel_new("qs_check",in,out,
        "uint i=thread_position_in_grid.x; dst[i]=T(src[i]+K);","",true,false);
    mlx_fast_metal_kernel_config cfg=mlx_fast_metal_kernel_config_new();
    OK(mlx_fast_metal_kernel_config_add_output_arg(cfg,(int[]){2},1,MLX_FLOAT32));
    OK(mlx_fast_metal_kernel_config_add_template_arg_bool(cfg,"flag",true));
    OK(mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg,"T",MLX_FLOAT32));
    OK(mlx_fast_metal_kernel_config_add_template_arg_int(cfg,"K",3));
    OK(mlx_fast_metal_kernel_config_set_grid(cfg,2,1,1));
    OK(mlx_fast_metal_kernel_config_set_thread_group(cfg,2,1,1));
    OK(mlx_fast_metal_kernel_config_set_init_value(cfg,0));
    OK(mlx_fast_metal_kernel_config_set_verbose(cfg,false));
    OK(mlx_fast_metal_kernel_apply(&outputs,kernel,inputs,cfg,stream));
    mlx_array result=mlx_array_new();
    OK(mlx_vector_array_get(&result,outputs,0));
    check(result,(float[]){4,5},2);
    mlx_fast_metal_kernel_config_free(cfg);mlx_fast_metal_kernel_free(kernel);
    OK(mlx_vector_string_free(in));OK(mlx_vector_string_free(out));
    OK(mlx_vector_array_free(inputs));OK(mlx_vector_array_free(outputs));
    OK(mlx_slice_update_inplace(x,result,(int[]){0},1,(int[]){2},1,(int[]){1},1,stream));
    OK(mlx_synchronize(stream));
    check(x,(float[]){4,5},2);
    mlx_array empty_dst=mlx_array_new();
    OK(mlx_empty(&empty_dst,(int[]){2},1,MLX_FLOAT32,stream));
    OK(mlx_slice_update_inplace(empty_dst,result,(int[]){0},1,(int[]){2},1,(int[]){1},1,stream));
    OK(mlx_synchronize(stream));
    check(empty_dst,(float[]){4,5},2);
    release(empty_dst);
    release(x);release(result);
    mlx_set_error_handler(NULL,NULL,NULL);
    puts("runtime and custom Metal passed");
}
int main(void) {
    setbuf(stdout,NULL);
    mlx_device dev=mlx_device_new_type(MLX_GPU,0);
    OK(mlx_get_default_stream(&stream,dev));
    mlx_stream gpu=mlx_default_gpu_stream_new();
    assert(mlx_stream_equal(stream,gpu));
    bool nax=false;
    OK(mlx_metal_is_nax_available(&nax));
    printf("Metal stream, NAX=%d\n",nax);
    normalization();sampling();fp8();gated();matrices();runtime(dev);
    OK(mlx_synchronize_default());
    OK(mlx_stream_free(stream));OK(mlx_stream_free(gpu));OK(mlx_device_free(dev));
    return 0;
}
