// Generated cases are compiled once per provider against its own headers.
#include <mlx/c/mlx.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "trace.inc"
#define OK(call) do { if ((call)!=0) {fprintf(stderr,"%s failed\n",#call); exit(2);} } while(0)
static mlx_stream s;
static mlx_array none;
static mlx_array make(int *dims,int rank,mlx_dtype dt,int seed) {
    int n=1;
    for(int i=0;i<rank;i++) n*=dims[i];
    float *data=malloc(n*sizeof(float));
    for(int i=0;i<n;i++) data[i]=((i*seed+7)%61+1)/32.f;
    mlx_array x=mlx_array_new_data(data,dims,rank,MLX_FLOAT32),y=mlx_array_new();
    free(data);
    OK(mlx_astype(&y,x,dt,s));
    OK(mlx_array_free(x));
    return y;
}
#define INPUT(dt,seed,...) make((int[]){__VA_ARGS__},sizeof((int[]){__VA_ARGS__})/sizeof(int),dt,seed)
static void emit(const char *name,mlx_array y){
    mlx_array dense=mlx_array_new();
    OK(mlx_contiguous(&dense,y,false,s));
    OK(mlx_array_eval(dense));
    printf("%s %d",name,mlx_array_dtype(y));
    for(int i=0;i<mlx_array_ndim(y);i++) printf(",%d",mlx_array_dim(y,i));
    const unsigned char *raw=NULL;
#define DATA(dt,suffix) case MLX_##dt: raw=(const unsigned char*)mlx_array_data_##suffix(dense); break
    switch(mlx_array_dtype(dense)){
        DATA(FLOAT32,float32); DATA(FLOAT16,float16); DATA(BFLOAT16,bfloat16);
        DATA(INT32,int32); DATA(UINT32,uint32); DATA(UINT16,uint16); DATA(UINT8,uint8);
        DATA(BOOL,bool);
        default: exit(3);
    }
    if(!raw) exit(4);
    for(size_t i=0;i<mlx_array_nbytes(dense);i++) printf(" %02x",raw[i]);
    puts("");
    OK(mlx_array_free(dense));

}
#define RUN(id,expr) do {fprintf(stderr,"%s\n",id); OK(expr); emit(id,y);} while(0)
#include "values.h"

// Compare runtime invariants on both providers. GPU names, handles and
// allocation counters are process-specific. Compare the kernel output exactly.
static void runtime_checks(void) {
    value_checks();
    mlx_device dev=mlx_device_new_type(MLX_GPU,0);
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
    mlx_stream current=mlx_stream_new();
    OK(mlx_get_default_stream(&current,dev));
    assert(mlx_stream_equal(current,s));
    OK(mlx_stream_free(current));
    OK(mlx_device_free(dev));
    float data[]={1,2};
    mlx_array x=mlx_array_new_data(data,(int[]){2},1,MLX_FLOAT32);
    mlx_vector_array inputs=mlx_vector_array_new_value(x),outputs=mlx_vector_array_new();
    OK(mlx_async_eval(inputs));
    OK(mlx_eval(inputs));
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
    OK(mlx_fast_metal_kernel_apply(&outputs,kernel,inputs,cfg,s));
    mlx_array result=mlx_array_new();
    OK(mlx_vector_array_get(&result,outputs,0));
    emit("custom.add",result);
    OK(mlx_array_free(result));
    mlx_fast_metal_kernel_config_free(cfg);mlx_fast_metal_kernel_free(kernel);
    OK(mlx_vector_string_free(in));OK(mlx_vector_string_free(out));
    OK(mlx_vector_array_free(inputs));OK(mlx_vector_array_free(outputs));
    OK(mlx_synchronize(s));
    OK(mlx_synchronize_default());
    OK(mlx_array_free(x));
    printf("runtime.device %d,%d %02x\n",index,type,(unsigned)available);
}

static int dependent_identity(mlx_vector_array *out, const mlx_vector_array input, void *payload) {
    ++*(unsigned *)payload;
    return mlx_depends(out,input,input);
}

static void closure_checks(mlx_array x) {
    static unsigned calls;
    mlx_closure identity=mlx_closure_new_func_payload(dependent_identity,&calls,NULL);
    mlx_closure compiled={0};
    OK(mlx_compile(&compiled,identity,false));
    OK(mlx_closure_free(identity));
    mlx_vector_array inputs=mlx_vector_array_new_value(x), outputs=mlx_vector_array_new();
    OK(mlx_closure_apply(&outputs,compiled,inputs));
    assert(calls && mlx_vector_array_size(outputs)==1);
    mlx_array result=mlx_array_new();
    OK(mlx_vector_array_get(&result,outputs,0));
    OK(mlx_vector_array_free(inputs));
    OK(mlx_vector_array_free(outputs));
    OK(mlx_closure_free(compiled));
    emit("closure.depends",result);
    assert(mlx_array_nbytes(result)==mlx_array_nbytes(x));
    assert(!memcmp(mlx_array_data_float32(result),mlx_array_data_float32(x),mlx_array_nbytes(x)));
    OK(mlx_array_free(result));
}

static void memory_checks(void) {
    size_t active,peak,cached,previous,restored;
    OK(mlx_get_active_memory(&active));
    OK(mlx_get_peak_memory(&peak));
    assert(active>0 && peak>=active);
    OK(mlx_reset_peak_memory());
    OK(mlx_get_peak_memory(&peak));
    assert(peak==0);
    OK(mlx_set_cache_limit(&previous,1048576));
    OK(mlx_set_cache_limit(&restored,previous));
    assert(restored==1048576);
    OK(mlx_clear_cache());
    OK(mlx_get_cache_memory(&cached));
    assert(cached==0);
}

int main(void) {
    setbuf(stdout,NULL);
    s=mlx_default_gpu_stream_new();
    runtime_checks();
    mlx_array y=mlx_array_new(), x=INPUT(MLX_FLOAT32,23,2,17), b=INPUT(MLX_FLOAT32,13,2,17);
    mlx_array i=INPUT(MLX_INT32,11,2,17), j=INPUT(MLX_INT32,7,2,17);
    closure_checks(x);
    memory_checks();
    #include "generated.inc"
    int axes[]={1}, shape[]={17,2}, lo[]={0,0}, hi[]={2,17}, step[]={1,1};
    int64_t strides[]={17,1};
    mlx_array low=mlx_array_new_float(.25f),high=mlx_array_new_float(1.f);
    mlx_array mask=mlx_array_new(),trans=mlx_array_new(),codes=mlx_array_new();
    OK(mlx_greater(&mask,x,b,s));
    OK(mlx_transpose(&trans,x,s));
    OK(mlx_to_fp8(&codes,x,s));
    RUN("mlx_from_fp8",mlx_from_fp8(&y,codes,MLX_FLOAT32,s));
    RUN("mlx_clip",mlx_clip(&y,x,low,high,s));
    RUN("mlx_array_equal",mlx_array_equal(&y,x,b,false,s));
    RUN("mlx_any_axes",mlx_any_axes(&y,mask,axes,1,true,s));
    RUN("mlx_mean_axes",mlx_mean_axes(&y,x,axes,1,true,s));
    RUN("mlx_where",mlx_where(&y,mask,x,b,s));
    RUN("mlx_take",mlx_take(&y,x,i,s));
    RUN("mlx_take_axis",mlx_take_axis(&y,x,i,1,s));
    RUN("mlx_take_along_axis",mlx_take_along_axis(&y,x,i,1,s));
    RUN("mlx_swapaxes",mlx_swapaxes(&y,x,0,1,s));
    RUN("mlx_transpose_axes",mlx_transpose_axes(&y,x,(int[]){1,0},2,s));
    RUN("mlx_expand_dims",mlx_expand_dims(&y,x,0,s));
    RUN("mlx_reshape",mlx_reshape(&y,x,shape,2,s));
    RUN("mlx_broadcast_to",mlx_broadcast_to(&y,low,shape,2,s));
    RUN("mlx_as_strided",mlx_as_strided(&y,x,hi,2,strides,2,0,s));
    RUN("mlx_slice",mlx_slice(&y,x,lo,2,hi,2,step,2,s));
    RUN("mlx_slice_update",mlx_slice_update(&y,x,b,lo,2,hi,2,step,2,s));
    RUN("mlx_repeat_axis",mlx_repeat_axis(&y,x,2,0,s));
    RUN("mlx_tile",mlx_tile(&y,x,(int[]){2,1},2,s));
    RUN("mlx_arange",mlx_arange(&y,0,17,1,MLX_FLOAT32,s));
    RUN("mlx_full",mlx_full(&y,shape,2,low,MLX_FLOAT32,s));
    RUN("mlx_ones",mlx_ones(&y,shape,2,MLX_FLOAT32,s));
    RUN("mlx_zeros",mlx_zeros(&y,shape,2,MLX_FLOAT32,s));
    RUN("mlx_cummax_axis",mlx_cummax_axis(&y,x,1,false,true,s));
    RUN("mlx_cumsum_axis",mlx_cumsum_axis(&y,x,1,false,true,(mlx_optional_dtype){0},s));
    RUN("mlx_softmax_axes",mlx_softmax_axes(&y,x,axes,1,true,s));
    RUN("transpose.add",mlx_add(&y,trans,low,s));
    RUN("transpose.contiguous",mlx_contiguous(&y,trans,false,s));
    RUN("half",mlx_astype(&y,x,MLX_FLOAT16,s));
    RUN("bfloat",mlx_astype(&y,x,MLX_BFLOAT16,s));
    RUN("mlx_fast_layer_norm",mlx_fast_layer_norm(&y,x,none,none,1e-5f,s));
    RUN("mlx_topk",mlx_topk(&y,x,1,s));
    RUN("mlx_topk_axis",mlx_topk_axis(&y,x,1,1,s));
    mlx_array offset=mlx_array_new_int(13);
    mlx_vector_array split=mlx_vector_array_new();
    OK(mlx_split(&split,x,2,0,s));
    RUN("split.concat",mlx_concatenate_axis(&y,split,0,s));
    RUN("split.stack",mlx_stack_axis(&y,split,0,s));
    RUN("mlx_view",mlx_view(&y,x,MLX_FLOAT32,s));
    RUN("mlx_pad",mlx_pad(&y,x,axes,1,(int[]){1},1,(int[]){2},1,low,"constant",s));
    RUN("mlx_argpartition_axis",mlx_argpartition_axis(&y,x,0,1,s));
    int32_t indices[]={0,1,1,0};
    mlx_array idx=mlx_array_new_data(indices,(int[]){2,2},2,MLX_INT32);
    mlx_array updates=INPUT(MLX_FLOAT32,13,2,2);
    RUN("mlx_put_along_axis",mlx_put_along_axis(&y,x,idx,updates,1,s));
    RUN("mlx_scatter_add_axis",mlx_scatter_add_axis(&y,x,idx,updates,1,s));
    mlx_array start=mlx_array_new_data(indices,(int[]){1},1,MLX_INT32);
    RUN("mlx_slice_update_dynamic",mlx_slice_update_dynamic(&y,x,updates,start,axes,1,s));
    mlx_array key=mlx_array_new(),key1=mlx_array_new(),key2=mlx_array_new();
    OK(mlx_random_seed(123));
    RUN("default.bits",mlx_random_bits(&y,shape,2,2,none,s));
    OK(mlx_random_key(&key,123));
    OK(mlx_random_split(&key1,&key2,key,s));
    emit("split.left",key1);emit("split.right",key2);
    RUN("mlx_random_bits",mlx_random_bits(&y,shape,2,1,key,s));
    RUN("mlx_random_uniform",mlx_random_uniform(&y,low,high,shape,2,MLX_FLOAT32,key,s));
    RUN("mlx_random_normal",mlx_random_normal(&y,shape,2,MLX_FLOAT32,0,1,key,s));
    RUN("mlx_random_randint",mlx_random_randint(&y,mlx_array_new_int(0),offset,shape,2,MLX_INT32,key,s));
    RUN("mlx_random_categorical",mlx_random_categorical(&y,x,-1,key,s));
    RUN("mlx_random_categorical_shape",mlx_random_categorical_shape(&y,x,-1,(int[]){2},1,key,s));
    RUN("mlx_random_categorical_num_samples",mlx_random_categorical_num_samples(&y,x,-1,3,key,s));
    mlx_array ids=mlx_array_new_data(indices,(int[]){2},1,MLX_INT32);
    mlx_array ga=INPUT(MLX_BFLOAT16,13,2,1,64),gb=INPUT(MLX_BFLOAT16,7,2,64,32);
    RUN("mlx_gather_mm",mlx_gather_mm(&y,ga,gb,ids,ids,false,s));
    mlx_array convx=INPUT(MLX_BFLOAT16,7,1,7,4),convw=INPUT(MLX_BFLOAT16,7,4,3,1);
    RUN("mlx_conv1d",mlx_conv1d(&y,convx,convw,1,0,1,4,s));
    mlx_array qx=INPUT(MLX_FLOAT32,7,1,64),qw=INPUT(MLX_FLOAT32,11,32,64);
    mlx_array gt=INPUT(MLX_FLOAT32,13,1,2,1,64),gv=INPUT(MLX_FLOAT32,3,1,2,1,32);
    mlx_array gate=INPUT(MLX_FLOAT32,13,1,2,1),beta=INPUT(MLX_FLOAT32,7,1,2,1);
    mlx_vector_array gd=mlx_vector_array_new();
    OK(mlx_fast_gated_delta_update(&gd,gt,gt,gv,gate,beta,none,none,s));
    RUN("gated.output",mlx_vector_array_get(&y,gd,0));
    RUN("gated.state",mlx_vector_array_get(&y,gd,1));
    mlx_array tw=mlx_array_new(),mb=mlx_array_new();
    OK(mlx_transpose(&tw,qw,s));
    OK(mlx_ones(&mb,(int[]){1,1},2,MLX_BOOL,s));
    mlx_array segments=mlx_array_new_data((int[]){0,32,32,64},(int[]){2,2},2,MLX_INT32);
    RUN("mlx_segmented_mm",mlx_segmented_mm(&y,qx,tw,segments,s));
    RUN("mlx_block_masked_mm",mlx_block_masked_mm(&y,qx,tw,32,mb,none,none,s));
    mlx_optional_int def={0};
    RUN("mlx_qqmm",mlx_qqmm(&y,qx,qw,none,def,def,"mxfp4",none,none,s));
    mlx_array gw=INPUT(MLX_BFLOAT16,13,2,32,64);
    RUN("mlx_gather_qqmm",mlx_gather_qqmm(&y,ga,gw,none,ids,ids,def,def,"mxfp4",none,none,false,s));
    for(int t=0;t<2;t++){
        mlx_dtype dt=t?MLX_BFLOAT16:MLX_FLOAT32;
        mlx_array q=INPUT(dt,19,1,1,1,64), k=INPUT(dt,11,1,1,5,64),v=INPUT(dt,31,1,1,5,64);
        mlx_array weight=INPUT(dt,13,64), a=INPUT(dt,17,1,64), w=INPUT(dt,9,32,64),wt=mlx_array_new();
        OK(mlx_transpose(&wt,w,s));
        RUN(t?"gemv.bf16":"gemv.f32",mlx_matmul(&y,a,wt,s));
        RUN(t?"addmm.bf16":"addmm.f32",mlx_addmm(&y,a,a,INPUT(dt,5,64,64),1,1,s));
        RUN(t?"rms.bf16":"rms.f32",mlx_fast_rms_norm(&y,k,weight,1e-5f,s));
        mlx_optional_float base={10000,true};
        RUN(t?"rope.bf16":"rope.f32",mlx_fast_rope(&y,k,64,false,base,1,13,none,s));
        RUN(t?"dynamic.bf16":"dynamic.f32",mlx_fast_rope_dynamic(&y,k,64,false,base,1,offset,none,s));
        RUN(t?"softmax.bf16":"softmax.f32",mlx_softmax_axis(&y,k,-1,true,s));
#ifdef OLD_SDPA
        RUN(t?"attention.bf16":"attention.f32",mlx_fast_scaled_dot_product_attention(&y,q,k,v,.125f,"",none,none,false,s));
#else
        RUN(t?"attention.bf16":"attention.f32",mlx_fast_scaled_dot_product_attention(&y,q,k,v,.125f,-1,"",none,none,false,s));
#endif
        if(t){
            mlx_optional_int gs={64,true},bits={4,true};
            mlx_vector_array parts=mlx_vector_array_new();
            OK(mlx_quantize(&parts,w,gs,bits,"affine",none,s));
            mlx_array packed=mlx_array_new(),sc=mlx_array_new(),bias=mlx_array_new();
            OK(mlx_vector_array_get(&packed,parts,0));
            OK(mlx_vector_array_get(&sc,parts,1));
            OK(mlx_vector_array_get(&bias,parts,2));
            emit("quantize.packed",packed);emit("quantize.scales",sc);emit("quantize.bias",bias);
            RUN("qmm.bf16",mlx_quantized_matmul(&y,a,packed,sc,bias,true,gs,bits,"affine",s));
            mlx_array pw=mlx_array_new(),sw=mlx_array_new(),bw=mlx_array_new();
            OK(mlx_reshape(&pw,packed,(int[]){2,16,8},3,s));
            OK(mlx_reshape(&sw,sc,(int[]){2,16,1},3,s));
            OK(mlx_reshape(&bw,bias,(int[]){2,16,1},3,s));
            RUN("mlx_gather_qmm",mlx_gather_qmm(&y,ga,pw,sw,bw,ids,ids,true,gs,bits,"affine",none,false,s));
            mlx_optional_dtype dtype={MLX_BFLOAT16,true};
            RUN("dequant.bf16",mlx_dequantize(&y,packed,sc,bias,gs,bits,"affine",none,dtype,s));
        }
    }
    OK(mlx_stream_free(s));
    return 0;
}
