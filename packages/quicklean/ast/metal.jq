include "normalize";
# Clang emits a stream of top-level JSON objects. Drop unrelated declarations
# and template specializations. Walk the primary declaration exactly once.
select(.name as $n | [
 "qs_pack_e4","qs_unpack_e4","qs_encode_fp8","qs_decode_fp8","qs_gated_delta",
 "qs_ln_sum","qs_ln_row","qs_interval_mm","qs_mask_mm","qs_qq_groups","qs_qq_dot",
 "qs_levels","qs_round4","qs_rotations","qs_word","qs_unit","qs_threefry_gen","qs_random_categorical",
 "qs_rms_norm_mlx_bf16","qs_rope_exec_mlx_bf16","qs_softmax_mlx_precise",
 "qs_sdpa_masked_mlx","qs_bf16_mlx_gemv_nt_m1_bf16","qs_qmm_affine_gen_bf16"
] | index($n))
| if .kind=="FunctionTemplateDecl" then
    [.inner[]|select(.kind=="FunctionDecl" and ([.inner[]?.kind]|index("TemplateArgument")|not))] |
    if length==1 then .[0] else error("ambiguous primary template") end
else . end
| node
