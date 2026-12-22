#![allow(clippy::too_many_arguments)]

use std::ffi::c_void;

use qwen4_hip::{
    DeviceBuffer, ELEMENTWISE_HSACO, FULL_ATTN_HSACO, GEMV_BATCH2_HSACO, GEMV_BF16_HSACO,
    GEMV_QUANT_HSACO, HC_MISC_HSACO, HipFunction, HipModule, HipRuntime, HipStream,
    LINEAR_ATTN_HSACO, MOE_GEMV_BF16_HSACO, MROPE_HSACO, PREFILL_Q4_HSACO, PREFILL_WMMA_HSACO,
    Result, SPEC_ATTN2_HSACO, VISION_HSACO, WMMA_GEMM_BF16_HSACO,
};

/// Loaded `gfx1151` custom kernel library for Qwen4-35B-A3B inference.
pub struct Qwen4Kernels {
    _mod_elem: HipModule,
    _mod_hc_misc: HipModule,
    _mod_gemv: HipModule,
    _mod_gemv_quant: HipModule,
    _mod_moe_gemv: HipModule,
    _mod_wmma_gemm: HipModule,
    _mod_mrope: HipModule,
    _mod_linear_attn: HipModule,
    _mod_full_attn: HipModule,
    _mod_gemv_batch2: HipModule,
    _mod_spec_attn2: HipModule,
    _mod_vision: HipModule,
    _mod_prefill_q4: HipModule,
    _mod_prefill_wmma: HipModule,

    fn_rmsnorm: HipFunction,
    fn_swiglu_packed: HipFunction,
    fn_moe_router: HipFunction,
    fn_embed_lookup: HipFunction,
    fn_repeat_streams: HipFunction,
    fn_kv_append: HipFunction,
    fn_kv_append_posptr: HipFunction,
    fn_vec_axpy: HipFunction,
    fn_hc_mix_inject: HipFunction,
    fn_rmsnorm_grouped: HipFunction,
    fn_rmsnorm_gated_sigmoid: HipFunction,
    fn_silu_div_inplace: HipFunction,
    fn_hc_gated_mean: HipFunction,
    fn_hc_broadcast_inject: HipFunction,
    fn_split_q_gate: HipFunction,
    fn_mul_sigmoid_inplace: HipFunction,
    fn_add_sigmoid_scalar_gated: HipFunction,
    fn_deltanet_decay_beta: HipFunction,
    fn_swiglu_split: HipFunction,
    fn_ple_gated_value: HipFunction,
    fn_dilated_conv1d_step: HipFunction,
    fn_argmax: HipFunction,
    fn_gemv_bf16: HipFunction,
    fn_gemv_q8g32: HipFunction,
    fn_gemv_q4g64: HipFunction,
    fn_gemv_q4g64_silu_scale: HipFunction,
    fn_hc_up_gated_mean_q4: HipFunction,
    fn_shared_gate_up_swiglu_q4: HipFunction,
    fn_shared_down_add_gated_q4: HipFunction,
    fn_hc_down_inject_q4: HipFunction,
    fn_lin_in_proj_qkvzab_q4: HipFunction,
    fn_gated_deltanet_rmsnorm_step: HipFunction,
    fn_moe_gate_up_swiglu: HipFunction,
    fn_moe_down_accum: HipFunction,
    fn_moe_gate_up_swiglu_q4: HipFunction,
    fn_moe_down_accum_q4: HipFunction,
    fn_wmma_gemm_bf16: HipFunction,
    fn_mrope_interleaved: HipFunction,
    fn_causal_conv1d_step: HipFunction,
    fn_gated_deltanet_step: HipFunction,
    fn_gqa_decode_attn: HipFunction,
    fn_gqa_decode_attn_posptr: HipFunction,
    // Batch-2 speculative decode kernels
    fn_gemv2_q4g64: HipFunction,
    fn_gemv2_q8g32: HipFunction,
    fn_gemv2_bf16: HipFunction,
    fn_gemv2_q4g64_silu_scale: HipFunction,
    fn_hc_up_gated_mean2_q4: HipFunction,
    fn_shared_gate_up_swiglu2_q4: HipFunction,
    fn_shared_down_add_gated2_q4: HipFunction,
    fn_hc_down_inject2_q4: HipFunction,
    fn_lin_in_proj_qkvzab2_q4: HipFunction,
    fn_moe_gate_up_swiglu2_q4: HipFunction,
    fn_moe_down_accum2_q4: HipFunction,
    fn_causal_conv1d_step2_spec: HipFunction,
    fn_gated_deltanet_step2_spec: HipFunction,
    fn_gated_deltanet_rmsnorm_step2_spec: HipFunction,
    fn_kv_append2_posptr: HipFunction,
    fn_gqa_decode_attn2_posptr: HipFunction,
    fn_argmax2: HipFunction,
    fn_repeat_streams2: HipFunction,
    fn_hc_broadcast_inject2: HipFunction,
    fn_deltanet_decay_beta2: HipFunction,
    fn_dilated_conv1d_step2_spec: HipFunction,
    fn_mtp_fc_hidden_add_embed_q4: HipFunction,
    fn_rmsnorm_grouped2: HipFunction,
    fn_ple_gated_value2: HipFunction,
    fn_hc_gated_mean2: HipFunction,
    // Batch-3 Multi-Step MTP K=2 kernels
    fn_causal_conv1d_step3_spec: HipFunction,
    fn_gated_deltanet_rmsnorm_step3_spec: HipFunction,
    fn_dilated_conv1d_step3_spec: HipFunction,
    fn_kv_append3_posptr: HipFunction,
    fn_gqa_decode_attn3_posptr: HipFunction,
    fn_argmax3: HipFunction,
    // Phase 2 Vision Tower kernels
    fn_vision_linear_bf16: HipFunction,
    fn_vision_add_bias_bf16: HipFunction,
    fn_layernorm_bf16wb: HipFunction,
    fn_vision_add_pos_embed: HipFunction,
    fn_vision_rope_2d_qkv: HipFunction,
    fn_vision_full_attn: HipFunction,
    fn_gelu_inplace: HipFunction,
    // Batch-8 Prefill kernels
    fn_gemm_q4g64_batch: HipFunction,
    fn_gemm_bf16_batch: HipFunction,
    fn_gemm_q8g32_batch: HipFunction,
    fn_hc_down_inject_batch_q4: HipFunction,
    fn_hc_up_gated_mean_batch_q4: HipFunction,
    fn_lin_in_proj_qkvzab_batch_q4: HipFunction,
    fn_shared_gate_up_swiglu_batch_q4: HipFunction,
    fn_shared_down_add_gated_batch_q4: HipFunction,
    fn_moe_gate_up_swiglu_batch_q4: HipFunction,
    fn_moe_down_accum_batch_q4: HipFunction,
    fn_causal_conv1d_batch: HipFunction,
    fn_causal_conv1d_parallel: HipFunction,
    fn_causal_conv1d_update_state: HipFunction,
    fn_kv_append_batch: HipFunction,
    fn_gqa_causal_attn_batch: HipFunction,
    fn_repeat_streams_batch: HipFunction,
    fn_hc_broadcast_inject_batch: HipFunction,
    fn_rmsnorm_grouped_batch: HipFunction,
    fn_deltanet_decay_beta_batch: HipFunction,
    fn_ple_gated_value_batch: HipFunction,
    fn_dilated_conv1d_batch: HipFunction,
    // Dedicated zero-spill Batch-3 kernels (MTP K=2 verify)
    fn_gemv3_q4g64: HipFunction,
    fn_gemv3_bf16: HipFunction,
    fn_hc_down_inject3_q4: HipFunction,
    fn_hc_up_gated_mean3_q4: HipFunction,
    fn_lin_in_proj_qkvzab3_q4: HipFunction,
    fn_shared_gate_up_swiglu3_q4: HipFunction,
    fn_shared_down_add_gated3_q4: HipFunction,
    // Batch-64 Hardware WMMA + Grouped MoE Prefill kernels
    fn_wmma_gemm_q4g64: HipFunction,
    fn_wmma_gemm_bf16_f32in: HipFunction,
    fn_moe_build_expert_groups: HipFunction,
    fn_moe_grouped_gate_up_swiglu_q4: HipFunction,
    fn_moe_grouped_down_accum_q4: HipFunction,
    fn_gated_deltanet_rmsnorm_batch128: HipFunction,
    fn_gated_deltanet_chunk32_wmma: HipFunction,
    fn_gqa_flash_attn_prefill_wmma: HipFunction,
    fn_hc_gated_mean_batch: HipFunction,
    fn_swiglu_mul_batch: HipFunction,
    fn_add_gated_residual_batch: HipFunction,
    fn_zero_f32: HipFunction,
    fn_f32_to_bf16_vec4: HipFunction,
    fn_dequant_q4g64_to_bf16: HipFunction,
    fn_quantize_f32_to_i8_per_row: HipFunction,
    fn_wmma_i8_gemm_q4g64: HipFunction,
    fn_moe_grouped_gate_up_swiglu_i8_q4: HipFunction,
    fn_moe_grouped_down_accum_i8_q4: HipFunction,
    fn_hc_norm_quant_inject_batch: HipFunction,
    fn_wmma_i8_hc_up_gated_mean_q4: HipFunction,
}

impl Qwen4Kernels {
    pub fn load(rt: &HipRuntime) -> Result<Self> {
        let mod_elem = rt.load_module(ELEMENTWISE_HSACO)?;
        let mod_hc_misc = rt.load_module(HC_MISC_HSACO)?;
        let mod_gemv = rt.load_module(GEMV_BF16_HSACO)?;
        let mod_gemv_quant = rt.load_module(GEMV_QUANT_HSACO)?;
        let mod_moe_gemv = rt.load_module(MOE_GEMV_BF16_HSACO)?;
        let mod_wmma_gemm = rt.load_module(WMMA_GEMM_BF16_HSACO)?;
        let mod_mrope = rt.load_module(MROPE_HSACO)?;
        let mod_linear_attn = rt.load_module(LINEAR_ATTN_HSACO)?;
        let mod_full_attn = rt.load_module(FULL_ATTN_HSACO)?;
        let mod_gemv_batch2 = rt.load_module(GEMV_BATCH2_HSACO)?;
        let mod_spec_attn2 = rt.load_module(SPEC_ATTN2_HSACO)?;
        let mod_vision = rt.load_module(VISION_HSACO)?;
        let mod_prefill_q4 = rt.load_module(PREFILL_Q4_HSACO)?;
        let mod_prefill_wmma = rt.load_module(PREFILL_WMMA_HSACO)?;

        let fn_rmsnorm = mod_elem.get_function("rmsnorm_f32_bf16w")?;
        let fn_swiglu_packed = mod_elem.get_function("swiglu_packed_f32")?;
        let fn_moe_router = mod_elem.get_function("moe_router_softmax_topk_f32")?;
        let fn_embed_lookup = mod_hc_misc.get_function("embed_lookup_bf16_to_f32")?;
        let fn_repeat_streams = mod_hc_misc.get_function("repeat_streams_f32")?;
        let fn_kv_append = mod_hc_misc.get_function("kv_cache_append_f32")?;
        let fn_kv_append_posptr = mod_hc_misc.get_function("kv_cache_append_posptr_f32")?;
        let fn_vec_axpy = mod_hc_misc.get_function("vec_axpy_f32")?;
        let fn_hc_mix_inject = mod_hc_misc.get_function("hc_mix_inject_f32")?;
        let fn_rmsnorm_grouped = mod_hc_misc.get_function("rmsnorm_grouped_f32_bf16w")?;
        let fn_rmsnorm_gated_sigmoid =
            mod_hc_misc.get_function("rmsnorm_gated_sigmoid_f32_bf16w")?;
        let fn_silu_div_inplace = mod_hc_misc.get_function("silu_div_inplace_f32")?;
        let fn_hc_gated_mean = mod_hc_misc.get_function("hc_gated_mean_f32")?;
        let fn_hc_broadcast_inject = mod_hc_misc.get_function("hc_broadcast_inject_f32")?;
        let fn_split_q_gate = mod_hc_misc.get_function("split_q_gate_f32")?;
        let fn_mul_sigmoid_inplace = mod_hc_misc.get_function("mul_sigmoid_inplace_f32")?;
        let fn_add_sigmoid_scalar_gated =
            mod_hc_misc.get_function("add_sigmoid_scalar_gated_f32")?;
        let fn_deltanet_decay_beta = mod_hc_misc.get_function("deltanet_decay_beta_f32")?;
        let fn_swiglu_split = mod_hc_misc.get_function("swiglu_split_f32")?;
        let fn_ple_gated_value = mod_hc_misc.get_function("ple_gated_value_f32")?;
        let fn_dilated_conv1d_step = mod_hc_misc.get_function("dilated_conv1d_step_f32_bf16w")?;
        let fn_argmax = mod_hc_misc.get_function("argmax_f32")?;
        let fn_gemv_bf16 = mod_gemv.get_function("gemv_bf16_f32")?;
        let fn_gemv_q8g32 = mod_gemv_quant.get_function("gemv_q8g32_f32")?;
        let fn_gemv_q4g64 = mod_gemv_quant.get_function("gemv_q4g64_f32")?;
        let fn_gemv_q4g64_silu_scale =
            mod_gemv_quant.get_function("gemv_q4g64_silu_scale_f32")?;
        let fn_hc_up_gated_mean_q4 =
            mod_gemv_quant.get_function("hc_up_gated_mean_q4g64_f32")?;
        let fn_shared_gate_up_swiglu_q4 =
            mod_gemv_quant.get_function("shared_gate_up_swiglu_q4g64_f32")?;
        let fn_shared_down_add_gated_q4 =
            mod_gemv_quant.get_function("shared_down_add_gated_q4g64_f32")?;
        let fn_hc_down_inject_q4 =
            mod_gemv_quant.get_function("hc_down_inject_q4g64_f32")?;
        let fn_lin_in_proj_qkvzab_q4 =
            mod_gemv_quant.get_function("lin_in_proj_qkvzab_q4g64_f32")?;
        let fn_gated_deltanet_rmsnorm_step =
            mod_linear_attn.get_function("gated_deltanet_rmsnorm_step_f32")?;
        let fn_moe_gate_up_swiglu = mod_moe_gemv.get_function("moe_topk_gate_up_swiglu_bf16")?;
        let fn_moe_down_accum = mod_moe_gemv.get_function("moe_topk_down_accum_bf16")?;
        let fn_moe_gate_up_swiglu_q4 =
            mod_gemv_quant.get_function("moe_topk_gate_up_swiglu_q4g64")?;
        let fn_moe_down_accum_q4 = mod_gemv_quant.get_function("moe_topk_down_accum_q4g64")?;
        let fn_wmma_gemm_bf16 = mod_wmma_gemm.get_function("wmma_gemm_bf16_nt_f32")?;
        let fn_mrope_interleaved = mod_mrope.get_function("mrope_interleaved_f32")?;
        let fn_causal_conv1d_step = mod_linear_attn.get_function("causal_conv1d_step_f32_bf16w")?;
        let fn_gated_deltanet_step = mod_linear_attn.get_function("gated_deltanet_step_f32")?;
        let fn_gqa_decode_attn = mod_full_attn.get_function("gqa_decode_attn_f32")?;
        let fn_gqa_decode_attn_posptr =
            mod_full_attn.get_function("gqa_decode_attn_posptr_f32")?;

        let fn_gemv2_q4g64 = mod_gemv_batch2.get_function("gemv2_q4g64_f32")?;
        let fn_gemv2_q8g32 = mod_gemv_batch2.get_function("gemv2_q8g32_f32")?;
        let fn_gemv2_bf16 = mod_gemv_batch2.get_function("gemv2_bf16_f32")?;
        let fn_gemv2_q4g64_silu_scale =
            mod_gemv_batch2.get_function("gemv2_q4g64_silu_scale_f32")?;
        let fn_hc_up_gated_mean2_q4 =
            mod_gemv_batch2.get_function("hc_up_gated_mean2_q4g64_f32")?;
        let fn_shared_gate_up_swiglu2_q4 =
            mod_gemv_batch2.get_function("shared_gate_up_swiglu2_q4g64_f32")?;
        let fn_shared_down_add_gated2_q4 =
            mod_gemv_batch2.get_function("shared_down_add_gated2_q4g64_f32")?;
        let fn_hc_down_inject2_q4 =
            mod_gemv_batch2.get_function("hc_down_inject2_q4g64_f32")?;
        let fn_lin_in_proj_qkvzab2_q4 =
            mod_gemv_batch2.get_function("lin_in_proj_qkvzab2_q4g64_f32")?;
        let fn_moe_gate_up_swiglu2_q4 =
            mod_gemv_batch2.get_function("moe_topk_gate_up_swiglu2_q4g64")?;
        let fn_moe_down_accum2_q4 =
            mod_gemv_batch2.get_function("moe_topk_down_accum2_q4g64")?;

        let fn_causal_conv1d_step2_spec =
            mod_spec_attn2.get_function("causal_conv1d_step2_spec_f32_bf16w")?;
        let fn_gated_deltanet_step2_spec =
            mod_spec_attn2.get_function("gated_deltanet_step2_spec_f32")?;
        let fn_gated_deltanet_rmsnorm_step2_spec =
            mod_spec_attn2.get_function("gated_deltanet_rmsnorm_step2_spec_f32")?;
        let fn_kv_append2_posptr =
            mod_spec_attn2.get_function("kv_cache_append2_posptr_f32")?;
        let fn_gqa_decode_attn2_posptr =
            mod_spec_attn2.get_function("gqa_decode_attn2_posptr_f32")?;
        let fn_argmax2 = mod_spec_attn2.get_function("argmax2_f32")?;
        let fn_repeat_streams2 = mod_spec_attn2.get_function("repeat_streams2_f32")?;
        let fn_hc_broadcast_inject2 = mod_spec_attn2.get_function("hc_broadcast_inject2_f32")?;
        let fn_deltanet_decay_beta2 = mod_spec_attn2.get_function("deltanet_decay_beta2_f32")?;
        let fn_dilated_conv1d_step2_spec =
            mod_spec_attn2.get_function("dilated_conv1d_step2_spec_f32_bf16w")?;
        let fn_mtp_fc_hidden_add_embed_q4 =
            mod_spec_attn2.get_function("mtp_fc_hidden_add_embed_q4g64_f32")?;
        let fn_rmsnorm_grouped2 = mod_spec_attn2.get_function("rmsnorm_grouped2_f32_bf16w")?;
        let fn_ple_gated_value2 = mod_spec_attn2.get_function("ple_gated_value2_f32")?;
        let fn_hc_gated_mean2 = mod_spec_attn2.get_function("hc_gated_mean2_f32")?;
        let fn_causal_conv1d_step3_spec =
            mod_spec_attn2.get_function("causal_conv1d_step3_spec_f32_bf16w")?;
        let fn_gated_deltanet_rmsnorm_step3_spec =
            mod_spec_attn2.get_function("gated_deltanet_rmsnorm_step3_spec_f32")?;
        let fn_dilated_conv1d_step3_spec =
            mod_spec_attn2.get_function("dilated_conv1d_step3_spec_f32_bf16w")?;
        let fn_kv_append3_posptr = mod_spec_attn2.get_function("kv_cache_append3_posptr_f32")?;
        let fn_gqa_decode_attn3_posptr =
            mod_spec_attn2.get_function("gqa_decode_attn3_posptr_f32")?;
        let fn_argmax3 = mod_spec_attn2.get_function("argmax3_f32")?;

        let fn_vision_linear_bf16 = mod_vision.get_function("vision_linear_bf16_f32")?;
        let fn_vision_add_bias_bf16 = mod_vision.get_function("vision_add_bias_bf16_f32")?;
        let fn_layernorm_bf16wb = mod_vision.get_function("layernorm_f32_bf16wb")?;
        let fn_vision_add_pos_embed = mod_vision.get_function("vision_add_pos_embed_f32")?;
        let fn_vision_rope_2d_qkv = mod_vision.get_function("vision_rope_2d_qkv_f32")?;
        let fn_vision_full_attn = mod_vision.get_function("vision_full_attn_f32")?;
        let fn_gelu_inplace = mod_vision.get_function("gelu_inplace_f32")?;

        let fn_gemm_q4g64_batch = mod_prefill_q4.get_function("gemm_q4g64_batch_f32")?;
        let fn_gemm_bf16_batch = mod_prefill_q4.get_function("gemm_bf16_batch_f32")?;
        let fn_gemm_q8g32_batch = mod_prefill_q4.get_function("gemm_q8g32_batch_f32")?;
        let fn_hc_down_inject_batch_q4 =
            mod_prefill_q4.get_function("hc_down_inject_batch_q4g64_f32")?;
        let fn_hc_up_gated_mean_batch_q4 =
            mod_prefill_q4.get_function("hc_up_gated_mean_batch_q4g64_f32")?;
        let fn_lin_in_proj_qkvzab_batch_q4 =
            mod_prefill_q4.get_function("lin_in_proj_qkvzab_batch_q4g64_f32")?;
        let fn_shared_gate_up_swiglu_batch_q4 =
            mod_prefill_q4.get_function("shared_gate_up_swiglu_batch_q4g64_f32")?;
        let fn_shared_down_add_gated_batch_q4 =
            mod_prefill_q4.get_function("shared_down_add_gated_batch_q4g64_f32")?;
        let fn_gemv3_q4g64 = mod_prefill_q4.get_function("gemv3_q4g64_f32")?;
        let fn_gemv3_bf16 = mod_prefill_q4.get_function("gemv3_bf16_f32")?;
        let fn_hc_down_inject3_q4 =
            mod_prefill_q4.get_function("hc_down_inject3_q4g64_f32")?;
        let fn_hc_up_gated_mean3_q4 =
            mod_prefill_q4.get_function("hc_up_gated_mean3_q4g64_f32")?;
        let fn_lin_in_proj_qkvzab3_q4 =
            mod_prefill_q4.get_function("lin_in_proj_qkvzab3_q4g64_f32")?;
        let fn_shared_gate_up_swiglu3_q4 =
            mod_prefill_q4.get_function("shared_gate_up_swiglu3_q4g64_f32")?;
        let fn_shared_down_add_gated3_q4 =
            mod_prefill_q4.get_function("shared_down_add_gated3_q4g64_f32")?;
        let fn_wmma_gemm_q4g64 = mod_prefill_wmma.get_function("wmma_gemm_q4g64_f32")?;
        let fn_wmma_gemm_bf16_f32in =
            mod_prefill_wmma.get_function("wmma_gemm_bf16_f32in_f32out")?;
        let fn_moe_build_expert_groups =
            mod_prefill_wmma.get_function("moe_build_expert_groups_f32")?;
        let fn_moe_grouped_gate_up_swiglu_q4 =
            mod_prefill_wmma.get_function("moe_grouped_gate_up_swiglu_q4g64")?;
        let fn_moe_grouped_down_accum_q4 =
            mod_prefill_wmma.get_function("moe_grouped_down_accum_q4g64")?;
        let fn_gated_deltanet_rmsnorm_batch128 =
            mod_prefill_wmma.get_function("gated_deltanet_rmsnorm_batch128_f32")?;
        let fn_gated_deltanet_chunk32_wmma =
            mod_prefill_wmma.get_function("gated_deltanet_chunk32_wmma_f32")?;
        let fn_gqa_flash_attn_prefill_wmma =
            mod_prefill_wmma.get_function("gqa_flash_attn_prefill_wmma_f32")?;
        let fn_hc_gated_mean_batch = mod_prefill_wmma.get_function("hc_gated_mean_batch_f32")?;
        let fn_swiglu_mul_batch = mod_prefill_wmma.get_function("swiglu_mul_batch_f32")?;
        let fn_add_gated_residual_batch =
            mod_prefill_wmma.get_function("add_gated_residual_batch_f32")?;
        let fn_zero_f32 = mod_prefill_wmma.get_function("zero_f32")?;
        let fn_f32_to_bf16_vec4 = mod_prefill_wmma.get_function("f32_to_bf16_vec4")?;
        let fn_dequant_q4g64_to_bf16 = mod_prefill_wmma.get_function("dequant_q4g64_to_bf16")?;
        let fn_quantize_f32_to_i8_per_row =
            mod_prefill_wmma.get_function("quantize_f32_to_i8_per_row")?;
        let fn_wmma_i8_gemm_q4g64 = mod_prefill_wmma.get_function("wmma_i8_gemm_q4g64_f32")?;
        let fn_moe_grouped_gate_up_swiglu_i8_q4 =
            mod_prefill_wmma.get_function("moe_grouped_gate_up_swiglu_i8_q4g64")?;
        let fn_moe_grouped_down_accum_i8_q4 =
            mod_prefill_wmma.get_function("moe_grouped_down_accum_i8_q4g64")?;
        let fn_hc_norm_quant_inject_batch =
            mod_prefill_wmma.get_function("hc_norm_quant_inject_batch_f32")?;
        let fn_wmma_i8_hc_up_gated_mean_q4 =
            mod_prefill_wmma.get_function("wmma_i8_hc_up_gated_mean_q4g64")?;
        let fn_moe_gate_up_swiglu_batch_q4 =
            mod_prefill_q4.get_function("moe_topk_gate_up_swiglu_batch_q4g64")?;
        let fn_moe_down_accum_batch_q4 =
            mod_prefill_q4.get_function("moe_topk_down_accum_batch_q4g64")?;
        let fn_causal_conv1d_batch =
            mod_prefill_q4.get_function("causal_conv1d_batch_f32_bf16w")?;
        let fn_causal_conv1d_parallel =
            mod_prefill_q4.get_function("causal_conv1d_parallel_f32_bf16w")?;
        let fn_causal_conv1d_update_state =
            mod_prefill_q4.get_function("causal_conv1d_update_state_f32")?;
        let fn_kv_append_batch = mod_prefill_q4.get_function("kv_cache_append_batch_f32")?;
        let fn_gqa_causal_attn_batch =
            mod_prefill_q4.get_function("gqa_causal_attn_batch_f32")?;
        let fn_repeat_streams_batch = mod_prefill_q4.get_function("repeat_streams_batch_f32")?;
        let fn_hc_broadcast_inject_batch =
            mod_prefill_q4.get_function("hc_broadcast_inject_batch_f32")?;
        let fn_rmsnorm_grouped_batch =
            mod_prefill_q4.get_function("rmsnorm_grouped_batch_f32_bf16w")?;
        let fn_deltanet_decay_beta_batch =
            mod_prefill_q4.get_function("deltanet_decay_beta_batch_f32")?;
        let fn_ple_gated_value_batch = mod_prefill_q4.get_function("ple_gated_value_batch_f32")?;
        let fn_dilated_conv1d_batch =
            mod_prefill_q4.get_function("dilated_conv1d_batch_f32_bf16w")?;

        Ok(Self {
            _mod_elem: mod_elem,
            _mod_hc_misc: mod_hc_misc,
            _mod_gemv: mod_gemv,
            _mod_gemv_quant: mod_gemv_quant,
            _mod_moe_gemv: mod_moe_gemv,
            _mod_wmma_gemm: mod_wmma_gemm,
            _mod_mrope: mod_mrope,
            _mod_linear_attn: mod_linear_attn,
            _mod_full_attn: mod_full_attn,
            _mod_gemv_batch2: mod_gemv_batch2,
            _mod_spec_attn2: mod_spec_attn2,
            _mod_vision: mod_vision,
            _mod_prefill_q4: mod_prefill_q4,
            _mod_prefill_wmma: mod_prefill_wmma,
            fn_rmsnorm,
            fn_swiglu_packed,
            fn_moe_router,
            fn_embed_lookup,
            fn_repeat_streams,
            fn_kv_append,
            fn_kv_append_posptr,
            fn_vec_axpy,
            fn_hc_mix_inject,
            fn_rmsnorm_grouped,
            fn_rmsnorm_gated_sigmoid,
            fn_silu_div_inplace,
            fn_hc_gated_mean,
            fn_hc_broadcast_inject,
            fn_split_q_gate,
            fn_mul_sigmoid_inplace,
            fn_add_sigmoid_scalar_gated,
            fn_deltanet_decay_beta,
            fn_swiglu_split,
            fn_ple_gated_value,
            fn_dilated_conv1d_step,
            fn_argmax,
            fn_gemv_bf16,
            fn_gemv_q8g32,
            fn_gemv_q4g64,
            fn_gemv_q4g64_silu_scale,
            fn_hc_up_gated_mean_q4,
            fn_shared_gate_up_swiglu_q4,
            fn_shared_down_add_gated_q4,
            fn_hc_down_inject_q4,
            fn_lin_in_proj_qkvzab_q4,
            fn_gated_deltanet_rmsnorm_step,
            fn_moe_gate_up_swiglu,
            fn_moe_down_accum,
            fn_moe_gate_up_swiglu_q4,
            fn_moe_down_accum_q4,
            fn_wmma_gemm_bf16,
            fn_mrope_interleaved,
            fn_causal_conv1d_step,
            fn_gated_deltanet_step,
            fn_gqa_decode_attn,
            fn_gqa_decode_attn_posptr,
            fn_gemv2_q4g64,
            fn_gemv2_q8g32,
            fn_gemv2_bf16,
            fn_gemv2_q4g64_silu_scale,
            fn_hc_up_gated_mean2_q4,
            fn_shared_gate_up_swiglu2_q4,
            fn_shared_down_add_gated2_q4,
            fn_hc_down_inject2_q4,
            fn_lin_in_proj_qkvzab2_q4,
            fn_moe_gate_up_swiglu2_q4,
            fn_moe_down_accum2_q4,
            fn_causal_conv1d_step2_spec,
            fn_gated_deltanet_step2_spec,
            fn_gated_deltanet_rmsnorm_step2_spec,
            fn_kv_append2_posptr,
            fn_gqa_decode_attn2_posptr,
            fn_argmax2,
            fn_repeat_streams2,
            fn_hc_broadcast_inject2,
            fn_deltanet_decay_beta2,
            fn_dilated_conv1d_step2_spec,
            fn_mtp_fc_hidden_add_embed_q4,
            fn_rmsnorm_grouped2,
            fn_ple_gated_value2,
            fn_hc_gated_mean2,
            fn_causal_conv1d_step3_spec,
            fn_gated_deltanet_rmsnorm_step3_spec,
            fn_dilated_conv1d_step3_spec,
            fn_kv_append3_posptr,
            fn_gqa_decode_attn3_posptr,
            fn_argmax3,
            fn_vision_linear_bf16,
            fn_vision_add_bias_bf16,
            fn_layernorm_bf16wb,
            fn_vision_add_pos_embed,
            fn_vision_rope_2d_qkv,
            fn_vision_full_attn,
            fn_gelu_inplace,
            fn_gemm_q4g64_batch,
            fn_gemm_bf16_batch,
            fn_gemm_q8g32_batch,
            fn_hc_down_inject_batch_q4,
            fn_hc_up_gated_mean_batch_q4,
            fn_lin_in_proj_qkvzab_batch_q4,
            fn_shared_gate_up_swiglu_batch_q4,
            fn_shared_down_add_gated_batch_q4,
            fn_moe_gate_up_swiglu_batch_q4,
            fn_moe_down_accum_batch_q4,
            fn_causal_conv1d_batch,
            fn_causal_conv1d_parallel,
            fn_causal_conv1d_update_state,
            fn_kv_append_batch,
            fn_gqa_causal_attn_batch,
            fn_repeat_streams_batch,
            fn_hc_broadcast_inject_batch,
            fn_rmsnorm_grouped_batch,
            fn_deltanet_decay_beta_batch,
            fn_ple_gated_value_batch,
            fn_dilated_conv1d_batch,
            fn_gemv3_q4g64,
            fn_gemv3_bf16,
            fn_hc_down_inject3_q4,
            fn_hc_up_gated_mean3_q4,
            fn_lin_in_proj_qkvzab3_q4,
            fn_shared_gate_up_swiglu3_q4,
            fn_shared_down_add_gated3_q4,
            fn_wmma_gemm_q4g64,
            fn_wmma_gemm_bf16_f32in,
            fn_moe_build_expert_groups,
            fn_moe_grouped_gate_up_swiglu_q4,
            fn_moe_grouped_down_accum_q4,
            fn_gated_deltanet_rmsnorm_batch128,
            fn_gated_deltanet_chunk32_wmma,
            fn_gqa_flash_attn_prefill_wmma,
            fn_hc_gated_mean_batch,
            fn_swiglu_mul_batch,
            fn_add_gated_residual_batch,
            fn_zero_f32,
            fn_f32_to_bf16_vec4,
            fn_dequant_q4g64_to_bf16,
            fn_quantize_f32_to_i8_per_row,
            fn_wmma_i8_gemm_q4g64,
            fn_moe_grouped_gate_up_swiglu_i8_q4,
            fn_moe_grouped_down_accum_i8_q4,
            fn_hc_norm_quant_inject_batch,
            fn_wmma_i8_hc_up_gated_mean_q4,
        })
    }

    pub fn rmsnorm_f32_bf16w(
        &self,
        stream: &HipStream,
        x: &DeviceBuffer,
        weight_bf16: &DeviceBuffer,
        out: &DeviceBuffer,
        num_rows: u32,
        dim: u32,
        eps: f32,
        weight_offset: f32,
    ) -> Result<()> {
        assert!(dim > 0, "rmsnorm requires dim > 0");
        if num_rows == 0 {
            return Ok(());
        }
        let mut x_ptr = x.as_ptr();
        let mut w_ptr = weight_bf16.as_ptr();
        let mut out_ptr = out.as_ptr();
        let mut d = dim;
        let mut e = eps;
        let mut off = weight_offset;
        let mut params = [
            &mut x_ptr as *mut _ as *mut c_void,
            &mut w_ptr as *mut _ as *mut c_void,
            &mut out_ptr as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
            &mut off as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_rmsnorm
                .launch([num_rows, 1, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn swiglu_packed_f32(
        &self,
        stream: &HipStream,
        gate_up: &DeviceBuffer,
        out: &DeviceBuffer,
        num_rows: u32,
        inter_dim: u32,
    ) -> Result<()> {
        if num_rows == 0 || inter_dim == 0 {
            return Ok(());
        }
        let mut gu_ptr = gate_up.as_ptr();
        let mut out_ptr = out.as_ptr();
        let mut rows = num_rows;
        let mut dim = inter_dim;
        let mut params = [
            &mut gu_ptr as *mut _ as *mut c_void,
            &mut out_ptr as *mut _ as *mut c_void,
            &mut rows as *mut _ as *mut c_void,
            &mut dim as *mut _ as *mut c_void,
        ];
        let total = (num_rows as u64) * (inter_dim as u64);
        let threads = 256u32;
        let blocks = total.div_ceil(threads as u64) as u32;
        unsafe {
            self.fn_swiglu_packed
                .launch([blocks, 1, 1], [threads, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn moe_router_softmax_topk_f32(
        &self,
        stream: &HipStream,
        logits: &DeviceBuffer,
        topk_indices: &DeviceBuffer,
        topk_weights: &DeviceBuffer,
        num_tokens: u32,
        num_experts: u32,
        top_k: u32,
        renormalize: bool,
    ) -> Result<()> {
        assert!(
            num_experts > 0 && num_experts <= 256,
            "kernel supports 1..=256 experts, got {num_experts}"
        );
        assert!(
            top_k > 0 && top_k <= num_experts,
            "top_k ({top_k}) must be in 1..={num_experts}"
        );
        if num_tokens == 0 {
            return Ok(());
        }
        let mut l_ptr = logits.as_ptr();
        let mut i_ptr = topk_indices.as_ptr();
        let mut w_ptr = topk_weights.as_ptr();
        let mut ne = num_experts;
        let mut tk = top_k;
        let mut renorm: u32 = if renormalize { 1 } else { 0 };
        let mut params = [
            &mut l_ptr as *mut _ as *mut c_void,
            &mut i_ptr as *mut _ as *mut c_void,
            &mut w_ptr as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut renorm as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_moe_router
                .launch([num_tokens, 1, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn gemv_bf16_f32(
        &self,
        stream: &HipStream,
        w_bf16: &DeviceBuffer,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        m: u32,
        k: u32,
    ) -> Result<()> {
        assert!(k.is_multiple_of(8), "gemv_bf16_f32 requires k % 8 == 0, got {k}");
        if m == 0 || k == 0 {
            return Ok(());
        }
        let mut w_ptr = w_bf16.as_ptr();
        let mut x_ptr = x.as_ptr();
        let mut y_ptr = y.as_ptr();
        let mut mm = m;
        let mut kk = k;
        let mut params = [
            &mut w_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
        ];
        let waves_per_block = 4u32;
        let grid_x = m.div_ceil(waves_per_block);
        unsafe {
            self.fn_gemv_bf16.launch(
                [grid_x, 1, 1],
                [waves_per_block * 32, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn gemv_q8g32_f32(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        m: u32,
        k: u32,
    ) -> Result<()> {
        assert!(k.is_multiple_of(32), "gemv_q8g32_f32 requires k % 32 == 0, got {k}");
        if m == 0 || k == 0 {
            return Ok(());
        }
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut xp = x.as_ptr();
        let mut yp = y.as_ptr();
        let mut mm = m;
        let mut kk = k;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
        ];
        let waves_per_block = 8u32;
        let grid_x = m.div_ceil(waves_per_block);
        unsafe {
            self.fn_gemv_q8g32.launch(
                [grid_x, 1, 1],
                [waves_per_block * 32, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn gemv_q4g64_f32(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        m: u32,
        k: u32,
    ) -> Result<()> {
        assert!(k.is_multiple_of(64), "gemv_q4g64_f32 requires k % 64 == 0, got {k}");
        if m == 0 || k == 0 {
            return Ok(());
        }
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut xp = x.as_ptr();
        let mut yp = y.as_ptr();
        let mut mm = m;
        let mut kk = k;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
        ];
        let waves_per_block = 8u32;
        let grid_x = m.div_ceil(waves_per_block);
        unsafe {
            self.fn_gemv_q4g64.launch(
                [grid_x, 1, 1],
                [waves_per_block * 32, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_topk_gate_up_swiglu_q4g64(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        x: &DeviceBuffer,
        topk_idx: &DeviceBuffer,
        out_h: &DeviceBuffer,
        top_k: u32,
        inter_dim: u32,
        hidden: u32,
    ) -> Result<()> {
        assert!(hidden.is_multiple_of(64));
        if top_k == 0 || inter_dim == 0 || hidden == 0 {
            return Ok(());
        }
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut xp = x.as_ptr();
        let mut ip = topk_idx.as_ptr();
        let mut op = out_h.as_ptr();
        let mut tk = top_k;
        let mut id = inter_dim;
        let mut hd = hidden;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        let waves_per_block = 4u32;
        let grid_x = inter_dim.div_ceil(waves_per_block);
        unsafe {
            self.fn_moe_gate_up_swiglu_q4.launch(
                [grid_x, top_k, 1],
                [waves_per_block * 32, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_topk_down_accum_q4g64(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        h: &DeviceBuffer,
        topk_idx: &DeviceBuffer,
        topk_w: &DeviceBuffer,
        out_y: &DeviceBuffer,
        top_k: u32,
        hidden: u32,
        inter_dim: u32,
    ) -> Result<()> {
        assert!(inter_dim.is_multiple_of(64));
        if top_k == 0 || hidden == 0 || inter_dim == 0 {
            return Ok(());
        }
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut hp = h.as_ptr();
        let mut ip = topk_idx.as_ptr();
        let mut twp = topk_w.as_ptr();
        let mut op = out_y.as_ptr();
        let mut tk = top_k;
        let mut hd = hidden;
        let mut id = inter_dim;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut twp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
        ];
        let rows_per_block = 16u32; // 16 half-waves (256 threads) -> 100% lane occupancy for inter_dim=512
        let grid_x = hidden.div_ceil(rows_per_block);
        unsafe {
            self.fn_moe_down_accum_q4.launch(
                [grid_x, 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mrope_interleaved_f32(
        &self,
        stream: &HipStream,
        x: &DeviceBuffer,
        pos_t: &DeviceBuffer,
        pos_h: &DeviceBuffer,
        pos_w: &DeviceBuffer,
        num_tokens: u32,
        num_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        sec_h: u32,
        sec_w: u32,
        rope_theta: f32,
    ) -> Result<()> {
        assert!(
            rotary_dim.is_multiple_of(2) && rotary_dim > 0 && rotary_dim <= head_dim,
            "invalid rotary_dim={rotary_dim} for head_dim={head_dim}"
        );
        if num_tokens == 0 || num_heads == 0 {
            return Ok(());
        }
        let mut x_ptr = x.as_ptr();
        let mut pt_ptr = pos_t.as_ptr();
        let mut ph_ptr = pos_h.as_ptr();
        let mut pw_ptr = pos_w.as_ptr();
        let mut nt = num_tokens;
        let mut nh = num_heads;
        let mut hd = head_dim;
        let mut rd = rotary_dim;
        let mut sh = sec_h;
        let mut sw = sec_w;
        let mut theta = rope_theta;
        let mut params = [
            &mut x_ptr as *mut _ as *mut c_void,
            &mut pt_ptr as *mut _ as *mut c_void,
            &mut ph_ptr as *mut _ as *mut c_void,
            &mut pw_ptr as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut rd as *mut _ as *mut c_void,
            &mut sh as *mut _ as *mut c_void,
            &mut sw as *mut _ as *mut c_void,
            &mut theta as *mut _ as *mut c_void,
        ];
        let half_rot = rotary_dim / 2;
        unsafe {
            self.fn_mrope_interleaved.launch(
                [num_tokens, num_heads, 1],
                [half_rot, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn causal_conv1d_step_f32_bf16w(
        &self,
        stream: &HipStream,
        x_new: &DeviceBuffer,
        conv_state: &DeviceBuffer,
        weight_bf16: &DeviceBuffer,
        out: &DeviceBuffer,
        channels: u32,
        kernel_dim: u32,
        apply_silu: bool,
    ) -> Result<()> {
        assert!(kernel_dim > 0, "causal_conv1d requires kernel_dim > 0");
        if channels == 0 {
            return Ok(());
        }
        let mut x_ptr = x_new.as_ptr();
        let mut st_ptr = conv_state.as_ptr();
        let mut w_ptr = weight_bf16.as_ptr();
        let mut o_ptr = out.as_ptr();
        let mut ch = channels;
        let mut kd = kernel_dim;
        let mut silu: u32 = if apply_silu { 1 } else { 0 };
        let mut params = [
            &mut x_ptr as *mut _ as *mut c_void,
            &mut st_ptr as *mut _ as *mut c_void,
            &mut w_ptr as *mut _ as *mut c_void,
            &mut o_ptr as *mut _ as *mut c_void,
            &mut ch as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut silu as *mut _ as *mut c_void,
        ];
        let blocks = channels.div_ceil(256);
        unsafe {
            self.fn_causal_conv1d_step
                .launch([blocks, 1, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gated_deltanet_step_f32(
        &self,
        stream: &HipStream,
        q_all: &DeviceBuffer,
        k_all: &DeviceBuffer,
        v_all: &DeviceBuffer,
        decay_all: &DeviceBuffer,
        beta_all: &DeviceBuffer,
        state_s: &DeviceBuffer,
        out_all: &DeviceBuffer,
        num_k_heads: u32,
        num_v_heads: u32,
        k_dim: u32,
        v_dim: u32,
        l2_norm_qk: bool,
        eps: f32,
    ) -> Result<()> {
        assert!(
            num_k_heads > 0 && num_v_heads.is_multiple_of(num_k_heads),
            "num_v_heads ({num_v_heads}) must be a multiple of num_k_heads ({num_k_heads})"
        );
        assert!(
            k_dim > 0 && k_dim <= 128 && v_dim > 0 && v_dim <= 128,
            "gated_deltanet_step_f32 supports k_dim, v_dim in 1..=128"
        );
        if num_v_heads == 0 {
            return Ok(());
        }
        let mut qp = q_all.as_ptr();
        let mut kp = k_all.as_ptr();
        let mut vp = v_all.as_ptr();
        let mut dp = decay_all.as_ptr();
        let mut bp = beta_all.as_ptr();
        let mut sp = state_s.as_ptr();
        let mut op = out_all.as_ptr();
        let mut nkh = num_k_heads;
        let mut nvh = num_v_heads;
        let mut kd = k_dim;
        let mut vd = v_dim;
        let mut norm: u32 = if l2_norm_qk { 1 } else { 0 };
        let mut e = eps;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nkh as *mut _ as *mut c_void,
            &mut nvh as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut vd as *mut _ as *mut c_void,
            &mut norm as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_gated_deltanet_step.launch(
                [num_v_heads, v_dim.div_ceil(32), 1],
                [32, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    /// Variant taking a single contiguous `mixed_qkv` buffer `[key_dim + key_dim + value_dim]` FP32.
    pub fn gated_deltanet_step_packed_qkv_f32(
        &self,
        stream: &HipStream,
        mixed_qkv: &DeviceBuffer,
        decay_all: &DeviceBuffer,
        beta_all: &DeviceBuffer,
        state_s: &DeviceBuffer,
        out_all: &DeviceBuffer,
        num_k_heads: u32,
        num_v_heads: u32,
        k_dim: u32,
        v_dim: u32,
        l2_norm_qk: bool,
        eps: f32,
    ) -> Result<()> {
        assert!(num_k_heads > 0 && num_v_heads.is_multiple_of(num_k_heads));
        assert!(k_dim > 0 && k_dim <= 128 && v_dim > 0 && v_dim <= 128);
        if num_v_heads == 0 {
            return Ok(());
        }
        let key_bytes = (num_k_heads as usize) * (k_dim as usize) * std::mem::size_of::<f32>();
        let base = mixed_qkv.as_ptr() as *mut u8;
        let mut qp = base as *mut c_void;
        let mut kp = unsafe { base.add(key_bytes) } as *mut c_void;
        let mut vp = unsafe { base.add(key_bytes * 2) } as *mut c_void;
        let mut dp = decay_all.as_ptr();
        let mut bp = beta_all.as_ptr();
        let mut sp = state_s.as_ptr();
        let mut op = out_all.as_ptr();
        let mut nkh = num_k_heads;
        let mut nvh = num_v_heads;
        let mut kd = k_dim;
        let mut vd = v_dim;
        let mut norm: u32 = if l2_norm_qk { 1 } else { 0 };
        let mut e = eps;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nkh as *mut _ as *mut c_void,
            &mut nvh as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut vd as *mut _ as *mut c_void,
            &mut norm as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_gated_deltanet_step.launch(
                [num_v_heads, v_dim.div_ceil(32), 1],
                [32, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_decode_attn_f32(
        &self,
        stream: &HipStream,
        q: &DeviceBuffer,
        k_cache: &DeviceBuffer,
        v_cache: &DeviceBuffer,
        out: &DeviceBuffer,
        seq_len: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        attn_scale: f32,
    ) -> Result<()> {
        assert!(
            num_kv_heads > 0 && num_q_heads.is_multiple_of(num_kv_heads),
            "num_q_heads ({num_q_heads}) must be a multiple of num_kv_heads ({num_kv_heads})"
        );
        assert!(head_dim > 0 && head_dim <= 256, "gqa_decode_attn_f32 supports head_dim in 1..=256");
        if num_q_heads == 0 {
            return Ok(());
        }
        let mut qp = q.as_ptr();
        let mut kp = k_cache.as_ptr();
        let mut vp = v_cache.as_ptr();
        let mut op = out.as_ptr();
        let mut sl = seq_len;
        let mut nqh = num_q_heads;
        let mut nkvh = num_kv_heads;
        let mut hd = head_dim;
        let mut sc = attn_scale;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void,
            &mut nqh as *mut _ as *mut c_void,
            &mut nkvh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        let blk = if head_dim == 256 { 32 } else { head_dim };
        unsafe {
            self.fn_gqa_decode_attn
                .launch([num_q_heads, 1, 1], [blk, 1, 1], 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_topk_gate_up_swiglu_bf16(
        &self,
        stream: &HipStream,
        w_gate_up: &DeviceBuffer,
        x: &DeviceBuffer,
        topk_idx: &DeviceBuffer,
        out_h: &DeviceBuffer,
        top_k: u32,
        inter_dim: u32,
        hidden: u32,
    ) -> Result<()> {
        assert!(hidden.is_multiple_of(8));
        if top_k == 0 || inter_dim == 0 || hidden == 0 {
            return Ok(());
        }
        let mut wp = w_gate_up.as_ptr();
        let mut xp = x.as_ptr();
        let mut ip = topk_idx.as_ptr();
        let mut op = out_h.as_ptr();
        let mut tk = top_k;
        let mut id = inter_dim;
        let mut hd = hidden;
        let mut params = [
            &mut wp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        let waves_per_block = 4u32;
        let grid_x = inter_dim.div_ceil(waves_per_block);
        unsafe {
            self.fn_moe_gate_up_swiglu.launch(
                [grid_x, top_k, 1],
                [waves_per_block * 32, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_topk_down_accum_bf16(
        &self,
        stream: &HipStream,
        w_down: &DeviceBuffer,
        h: &DeviceBuffer,
        topk_idx: &DeviceBuffer,
        topk_w: &DeviceBuffer,
        out_y: &DeviceBuffer,
        top_k: u32,
        hidden: u32,
        inter_dim: u32,
    ) -> Result<()> {
        assert!(inter_dim.is_multiple_of(8));
        if top_k == 0 || hidden == 0 || inter_dim == 0 {
            return Ok(());
        }
        let mut wp = w_down.as_ptr();
        let mut hp = h.as_ptr();
        let mut ip = topk_idx.as_ptr();
        let mut twp = topk_w.as_ptr();
        let mut op = out_y.as_ptr();
        let mut tk = top_k;
        let mut hd = hidden;
        let mut id = inter_dim;
        let mut params = [
            &mut wp as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut twp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
        ];
        let waves_per_block = 4u32;
        let grid_x = hidden.div_ceil(waves_per_block);
        unsafe {
            self.fn_moe_down_accum.launch(
                [grid_x, 1, 1],
                [waves_per_block * 32, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    /// Prefill hardware WMMA 16x16x16 BF16->FP32 GEMM: `C[M, N] = A[M, K] * B[N, K]^T`
    #[allow(clippy::too_many_arguments)]
    pub fn wmma_gemm_bf16_nt_f32(
        &self,
        stream: &HipStream,
        a_bf16: &DeviceBuffer,
        b_bf16: &DeviceBuffer,
        c_f32: &DeviceBuffer,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<()> {
        assert!(k.is_multiple_of(32), "wmma_gemm_bf16_nt_f32 requires k % 32 == 0, got {k}");
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let mut ap = a_bf16.as_ptr();
        let mut bp = b_bf16.as_ptr();
        let mut cp = c_f32.as_ptr();
        let mut mm = m;
        let mut nn = n;
        let mut kk = k;
        let mut params = [
            &mut ap as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut nn as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_wmma_gemm_bf16.launch(
                [n.div_ceil(64), m.div_ceil(128), 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn embed_lookup_bf16_to_f32(
        &self,
        stream: &HipStream,
        embed_table: &DeviceBuffer,
        token_ids: &DeviceBuffer,
        out: &DeviceBuffer,
        num_tokens: u32,
        hidden: u32,
    ) -> Result<()> {
        let mut ep = embed_table.as_ptr();
        let mut tp = token_ids.as_ptr();
        let mut op = out.as_ptr();
        let mut nt = num_tokens;
        let mut hd = hidden;
        let mut params = [
            &mut ep as *mut _ as *mut c_void,
            &mut tp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_embed_lookup
                .launch([num_tokens, 1, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn kv_cache_append_f32(
        &self,
        stream: &HipStream,
        k_new: &DeviceBuffer,
        v_new: &DeviceBuffer,
        k_cache: &DeviceBuffer,
        v_cache: &DeviceBuffer,
        pos: u32,
        kv_dim: u32,
    ) -> Result<()> {
        let mut kn = k_new.as_ptr();
        let mut vn = v_new.as_ptr();
        let mut kc = k_cache.as_ptr();
        let mut vc = v_cache.as_ptr();
        let mut p = pos;
        let mut kd = kv_dim;
        let mut params = [
            &mut kn as *mut _ as *mut c_void,
            &mut vn as *mut _ as *mut c_void,
            &mut kc as *mut _ as *mut c_void,
            &mut vc as *mut _ as *mut c_void,
            &mut p as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_kv_append
                .launch([kv_dim.div_ceil(256), 1, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn vec_axpy_f32(
        &self,
        stream: &HipStream,
        dst: &DeviceBuffer,
        src: &DeviceBuffer,
        alpha: f32,
        n: u32,
    ) -> Result<()> {
        let mut dp = dst.as_ptr();
        let mut sp = src.as_ptr();
        let mut a = alpha;
        let mut len = n;
        let mut params = [
            &mut dp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut a as *mut _ as *mut c_void,
            &mut len as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_vec_axpy
                .launch([n.div_ceil(256), 1, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_inject_f32(
        &self,
        stream: &HipStream,
        streams: &DeviceBuffer,
        mix_mat: &DeviceBuffer,
        inject_w: Option<&DeviceBuffer>,
        block_out: Option<&DeviceBuffer>,
        out_streams: &DeviceBuffer,
        hc_count: u32,
        hidden: u32,
    ) -> Result<()> {
        assert!(hc_count > 0 && hc_count <= 8, "hc_mix_inject_f32 supports hc_count in 1..=8");
        if hidden == 0 {
            return Ok(());
        }
        let mut sp = streams.as_ptr();
        let mut mp = mix_mat.as_ptr();
        let mut ip = inject_w.map(|b| b.as_ptr()).unwrap_or(std::ptr::null_mut());
        let mut bp = block_out.map(|b| b.as_ptr()).unwrap_or(std::ptr::null_mut());
        let mut op = out_streams.as_ptr();
        let mut hc = hc_count;
        let mut hd = hidden;
        let mut params = [
            &mut sp as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_hc_mix_inject
                .launch([hidden.div_ceil(256), 1, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn repeat_streams_f32(
        &self,
        stream: &HipStream,
        src: &DeviceBuffer,
        dst: &DeviceBuffer,
        hc_count: u32,
        hidden: u32,
    ) -> Result<()> {
        if hidden == 0 || hc_count == 0 {
            return Ok(());
        }
        let mut sp = src.as_ptr();
        let mut dp = dst.as_ptr();
        let mut hc = hc_count;
        let mut hd = hidden;
        let mut params = [
            &mut sp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_repeat_streams
                .launch([hidden.div_ceil(256), 1, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn rmsnorm_grouped_f32_bf16w(
        &self,
        stream: &HipStream,
        x: &DeviceBuffer,
        weight_bf16: &DeviceBuffer,
        out: &DeviceBuffer,
        num_groups: u32,
        group_size: u32,
        weight_per_group: bool,
        eps: f32,
        weight_offset: f32,
    ) -> Result<()> {
        if num_groups == 0 || group_size == 0 {
            return Ok(());
        }
        let mut xp = x.as_ptr();
        let mut wp = weight_bf16.as_ptr();
        let mut op = out.as_ptr();
        let mut gs = group_size;
        let mut wpg: u32 = if weight_per_group { 1 } else { 0 };
        let mut e = eps;
        let mut off = weight_offset;
        let mut params = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void,
            &mut wpg as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
            &mut off as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_rmsnorm_grouped
                .launch([num_groups, 1, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn rmsnorm_gated_sigmoid_f32_bf16w(
        &self,
        stream: &HipStream,
        x: &DeviceBuffer,
        gate_z: &DeviceBuffer,
        weight_bf16: &DeviceBuffer,
        out: &DeviceBuffer,
        num_heads: u32,
        head_dim: u32,
        eps: f32,
    ) -> Result<()> {
        if num_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        let mut xp = x.as_ptr();
        let mut gp = gate_z.as_ptr();
        let mut wp = weight_bf16.as_ptr();
        let mut op = out.as_ptr();
        let mut hd = head_dim;
        let mut e = eps;
        let mut params = [
            &mut xp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_rmsnorm_gated_sigmoid
                .launch([num_heads, 1, 1], [128, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn silu_div_inplace_f32(
        &self,
        stream: &HipStream,
        x: &DeviceBuffer,
        inv_scale: f32,
        n: u32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut xp = x.as_ptr();
        let mut sc = inv_scale;
        let mut len = n;
        let mut params = [
            &mut xp as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut len as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_silu_div_inplace
                .launch([n.div_ceil(256), 1, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn hc_gated_mean_f32(
        &self,
        stream: &HipStream,
        h_norm: &DeviceBuffer,
        up_logits: &DeviceBuffer,
        mixed_out: &DeviceBuffer,
        hc_count: u32,
        hidden: u32,
    ) -> Result<()> {
        if hidden == 0 || hc_count == 0 {
            return Ok(());
        }
        let mut hp = h_norm.as_ptr();
        let mut up = up_logits.as_ptr();
        let mut op = mixed_out.as_ptr();
        let mut hc = hc_count;
        let mut hd = hidden;
        let mut params = [
            &mut hp as *mut _ as *mut c_void,
            &mut up as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_hc_gated_mean
                .launch([hidden.div_ceil(256), 1, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn hc_broadcast_inject_f32(
        &self,
        stream: &HipStream,
        hyper_streams: &DeviceBuffer,
        block_out: &DeviceBuffer,
        inj_logits: &DeviceBuffer,
        hc_count: u32,
        hidden: u32,
    ) -> Result<()> {
        if hidden == 0 || hc_count == 0 {
            return Ok(());
        }
        let mut hp = hyper_streams.as_ptr();
        let mut bp = block_out.as_ptr();
        let mut ip = inj_logits.as_ptr();
        let mut hc = hc_count;
        let mut hd = hidden;
        let mut params = [
            &mut hp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_hc_broadcast_inject
                .launch([hidden.div_ceil(64), 1, 1], [64, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn split_q_gate_f32(
        &self,
        stream: &HipStream,
        q_and_gate: &DeviceBuffer,
        q_out: &DeviceBuffer,
        gate_out: &DeviceBuffer,
        num_heads: u32,
        head_dim: u32,
    ) -> Result<()> {
        let total = num_heads * head_dim;
        if total == 0 {
            return Ok(());
        }
        let mut qgp = q_and_gate.as_ptr();
        let mut qp = q_out.as_ptr();
        let mut gp = gate_out.as_ptr();
        let mut nh = num_heads;
        let mut hd = head_dim;
        let mut params = [
            &mut qgp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_split_q_gate
                .launch([total.div_ceil(256), 1, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn mul_sigmoid_inplace_f32(
        &self,
        stream: &HipStream,
        x: &DeviceBuffer,
        gate: &DeviceBuffer,
        n: u32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut xp = x.as_ptr();
        let mut gp = gate.as_ptr();
        let mut len = n;
        let mut params = [
            &mut xp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut len as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_mul_sigmoid_inplace
                .launch([n.div_ceil(256), 1, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn add_sigmoid_scalar_gated_f32(
        &self,
        stream: &HipStream,
        dst: &DeviceBuffer,
        src: &DeviceBuffer,
        gate_scalar: &DeviceBuffer,
        n: u32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut dp = dst.as_ptr();
        let mut sp = src.as_ptr();
        let mut gp = gate_scalar.as_ptr();
        let mut len = n;
        let mut params = [
            &mut dp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut len as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_add_sigmoid_scalar_gated
                .launch([n.div_ceil(256), 1, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn deltanet_decay_beta_f32(
        &self,
        stream: &HipStream,
        a_in: &DeviceBuffer,
        b_in: &DeviceBuffer,
        a_log_bf16: &DeviceBuffer,
        dt_bias_bf16: &DeviceBuffer,
        decay_out: &DeviceBuffer,
        beta_out: &DeviceBuffer,
        num_v_heads: u32,
    ) -> Result<()> {
        if num_v_heads == 0 {
            return Ok(());
        }
        let mut ap = a_in.as_ptr();
        let mut bp = b_in.as_ptr();
        let mut alp = a_log_bf16.as_ptr();
        let mut dtp = dt_bias_bf16.as_ptr();
        let mut dp = decay_out.as_ptr();
        let mut btp = beta_out.as_ptr();
        let mut nvh = num_v_heads;
        let mut params = [
            &mut ap as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut alp as *mut _ as *mut c_void,
            &mut dtp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut btp as *mut _ as *mut c_void,
            &mut nvh as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_deltanet_decay_beta
                .launch([num_v_heads.div_ceil(64), 1, 1], [64, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn swiglu_split_f32(
        &self,
        stream: &HipStream,
        gate: &DeviceBuffer,
        up: &DeviceBuffer,
        out: &DeviceBuffer,
        n: u32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut gp = gate.as_ptr();
        let mut up_p = up.as_ptr();
        let mut op = out.as_ptr();
        let mut len = n;
        let mut params = [
            &mut gp as *mut _ as *mut c_void,
            &mut up_p as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut len as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_swiglu_split
                .launch([n.div_ceil(256), 1, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn ple_gated_value_f32(
        &self,
        stream: &HipStream,
        key_normed: &DeviceBuffer,
        query_normed: &DeviceBuffer,
        value: &DeviceBuffer,
        out: &DeviceBuffer,
        hc_count: u32,
        hidden: u32,
    ) -> Result<()> {
        if hc_count == 0 || hidden == 0 {
            return Ok(());
        }
        let mut kp = key_normed.as_ptr();
        let mut qp = query_normed.as_ptr();
        let mut vp = value.as_ptr();
        let mut op = out.as_ptr();
        let mut hd = hidden;
        let mut params = [
            &mut kp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_ple_gated_value
                .launch([hc_count, 1, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn dilated_conv1d_step_f32_bf16w(
        &self,
        stream: &HipStream,
        x_new: &DeviceBuffer,
        conv_state: &DeviceBuffer,
        weight_bf16: &DeviceBuffer,
        out: &DeviceBuffer,
        channels: u32,
        kernel_dim: u32,
        dilation: u32,
    ) -> Result<()> {
        if channels == 0 || kernel_dim == 0 || dilation == 0 {
            return Ok(());
        }
        let mut xp = x_new.as_ptr();
        let mut sp = conv_state.as_ptr();
        let mut wp = weight_bf16.as_ptr();
        let mut op = out.as_ptr();
        let mut ch = channels;
        let mut kd = kernel_dim;
        let mut dil = dilation;
        let mut params = [
            &mut xp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ch as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut dil as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_dilated_conv1d_step
                .launch([channels.div_ceil(256), 1, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn argmax_f32(
        &self,
        stream: &HipStream,
        logits: &DeviceBuffer,
        out_idx: &DeviceBuffer,
        n: u32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut lp = logits.as_ptr();
        let mut op = out_idx.as_ptr();
        let mut len = n;
        let mut params = [
            &mut lp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut len as *mut _ as *mut c_void,
        ];
        unsafe { self.fn_argmax.launch([1, 1, 1], [256, 1, 1], 0, stream, &mut params) }
    }

    pub fn gemv_q4g64_silu_scale_f32(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        m: u32,
        k: u32,
        inv_scale: f32,
    ) -> Result<()> {
        assert!(k.is_multiple_of(64));
        if m == 0 || k == 0 {
            return Ok(());
        }
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut xp = x.as_ptr();
        let mut yp = y.as_ptr();
        let mut mm = m;
        let mut kk = k;
        let mut sc = inv_scale;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        // Use 4 waves/block (64 blocks for M=256) to keep all 20 WGPs saturated
        let waves_per_block = 4u32;
        unsafe {
            self.fn_gemv_q4g64_silu_scale.launch(
                [m.div_ceil(waves_per_block), 1, 1],
                [waves_per_block * 32, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn hc_up_gated_mean_q4g64_f32(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        lowrank_x: &DeviceBuffer,
        h_norm: &DeviceBuffer,
        mixed_out: &DeviceBuffer,
        hc_count: u32,
        hidden: u32,
        lowrank: u32,
    ) -> Result<()> {
        assert!(lowrank.is_multiple_of(64));
        if hidden == 0 || hc_count == 0 {
            return Ok(());
        }
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut xp = lowrank_x.as_ptr();
        let mut hp = h_norm.as_ptr();
        let mut op = mixed_out.as_ptr();
        let mut hc = hc_count;
        let mut hd = hidden;
        let mut lr = lowrank;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut lr as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_hc_up_gated_mean_q4.launch(
                [hidden.div_ceil(32), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn shared_gate_up_swiglu_q4g64_f32(
        &self,
        stream: &HipStream,
        wg_qs: &DeviceBuffer,
        wg_scales: &DeviceBuffer,
        wu_qs: &DeviceBuffer,
        wu_scales: &DeviceBuffer,
        x: &DeviceBuffer,
        out: &DeviceBuffer,
        inter_dim: u32,
        hidden: u32,
    ) -> Result<()> {
        assert!(hidden.is_multiple_of(64));
        if inter_dim == 0 || hidden == 0 {
            return Ok(());
        }
        let mut gqp = wg_qs.as_ptr();
        let mut gsp = wg_scales.as_ptr();
        let mut uqp = wu_qs.as_ptr();
        let mut usp = wu_scales.as_ptr();
        let mut xp = x.as_ptr();
        let mut op = out.as_ptr();
        let mut id = inter_dim;
        let mut hd = hidden;
        let mut params = [
            &mut gqp as *mut _ as *mut c_void,
            &mut gsp as *mut _ as *mut c_void,
            &mut uqp as *mut _ as *mut c_void,
            &mut usp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_shared_gate_up_swiglu_q4.launch(
                [inter_dim.div_ceil(8), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn shared_down_add_gated_q4g64_f32(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        h: &DeviceBuffer,
        gate_scalar: &DeviceBuffer,
        dst: &DeviceBuffer,
        hidden: u32,
        inter_dim: u32,
    ) -> Result<()> {
        assert!(inter_dim.is_multiple_of(64));
        if hidden == 0 || inter_dim == 0 {
            return Ok(());
        }
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut hp = h.as_ptr();
        let mut gp = gate_scalar.as_ptr();
        let mut dp = dst.as_ptr();
        let mut hd = hidden;
        let mut id = inter_dim;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_shared_down_add_gated_q4.launch(
                [hidden.div_ceil(16), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn kv_cache_append_posptr_f32(
        &self,
        stream: &HipStream,
        k_new: &DeviceBuffer,
        v_new: &DeviceBuffer,
        k_cache: &DeviceBuffer,
        v_cache: &DeviceBuffer,
        pos_dev: &DeviceBuffer,
        kv_dim: u32,
    ) -> Result<()> {
        if kv_dim == 0 {
            return Ok(());
        }
        let mut kn = k_new.as_ptr();
        let mut vn = v_new.as_ptr();
        let mut kc = k_cache.as_ptr();
        let mut vc = v_cache.as_ptr();
        let mut pp = pos_dev.as_ptr();
        let mut kd = kv_dim;
        let mut params = [
            &mut kn as *mut _ as *mut c_void,
            &mut vn as *mut _ as *mut c_void,
            &mut kc as *mut _ as *mut c_void,
            &mut vc as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_kv_append_posptr
                .launch([kv_dim.div_ceil(256), 1, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn gqa_decode_attn_posptr_f32(
        &self,
        stream: &HipStream,
        q: &DeviceBuffer,
        k_cache: &DeviceBuffer,
        v_cache: &DeviceBuffer,
        out: &DeviceBuffer,
        pos_dev: &DeviceBuffer,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        attn_scale: f32,
    ) -> Result<()> {
        assert!(num_kv_heads > 0 && num_q_heads.is_multiple_of(num_kv_heads));
        assert!(head_dim > 0 && head_dim <= 256);
        if num_q_heads == 0 {
            return Ok(());
        }
        let mut qp = q.as_ptr();
        let mut kp = k_cache.as_ptr();
        let mut vp = v_cache.as_ptr();
        let mut op = out.as_ptr();
        let mut pp = pos_dev.as_ptr();
        let mut nqh = num_q_heads;
        let mut nkvh = num_kv_heads;
        let mut hd = head_dim;
        let mut sc = attn_scale;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut nqh as *mut _ as *mut c_void,
            &mut nkvh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        let blk = if head_dim == 256 { 32 } else { head_dim };
        unsafe {
            self.fn_gqa_decode_attn_posptr
                .launch([num_q_heads, 1, 1], [blk, 1, 1], 0, stream, &mut params)
        }
    }

    // ==================== Batch-2 Speculative Decode Kernels ====================

    pub fn gemv2_q4g64_f32(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        m: u32,
        k: u32,
    ) -> Result<()> {
        assert!(k.is_multiple_of(64));
        if m == 0 || k == 0 {
            return Ok(());
        }
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut xp = x.as_ptr();
        let mut yp = y.as_ptr();
        let mut mm = m;
        let mut kk = k;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
        ];
        let waves_per_block = 8u32;
        unsafe {
            self.fn_gemv2_q4g64.launch(
                [m.div_ceil(waves_per_block), 1, 1],
                [waves_per_block * 32, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn gemv2_q8g32_f32(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        m: u32,
        k: u32,
    ) -> Result<()> {
        assert!(k.is_multiple_of(32));
        if m == 0 || k == 0 {
            return Ok(());
        }
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut xp = x.as_ptr();
        let mut yp = y.as_ptr();
        let mut mm = m;
        let mut kk = k;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
        ];
        let waves_per_block = 8u32;
        unsafe {
            self.fn_gemv2_q8g32.launch(
                [m.div_ceil(waves_per_block), 1, 1],
                [waves_per_block * 32, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn gemv2_bf16_f32(
        &self,
        stream: &HipStream,
        w_bf16: &DeviceBuffer,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        m: u32,
        k: u32,
    ) -> Result<()> {
        assert!(k.is_multiple_of(8));
        if m == 0 || k == 0 {
            return Ok(());
        }
        let mut wp = w_bf16.as_ptr();
        let mut xp = x.as_ptr();
        let mut yp = y.as_ptr();
        let mut mm = m;
        let mut kk = k;
        let mut params = [
            &mut wp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
        ];
        let waves_per_block = 4u32;
        unsafe {
            self.fn_gemv2_bf16.launch(
                [m.div_ceil(waves_per_block), 1, 1],
                [waves_per_block * 32, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn gemv2_q4g64_silu_scale_f32(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        m: u32,
        k: u32,
        inv_scale: f32,
    ) -> Result<()> {
        assert!(k.is_multiple_of(64));
        if m == 0 || k == 0 {
            return Ok(());
        }
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut xp = x.as_ptr();
        let mut yp = y.as_ptr();
        let mut mm = m;
        let mut kk = k;
        let mut sc = inv_scale;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        let waves_per_block = 4u32;
        unsafe {
            self.fn_gemv2_q4g64_silu_scale.launch(
                [m.div_ceil(waves_per_block), 1, 1],
                [waves_per_block * 32, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn hc_up_gated_mean2_q4g64_f32(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        lowrank_x: &DeviceBuffer,
        h_norm: &DeviceBuffer,
        mixed_out: &DeviceBuffer,
        hc_count: u32,
        hidden: u32,
        lowrank: u32,
    ) -> Result<()> {
        assert!(lowrank.is_multiple_of(64));
        if hidden == 0 || hc_count == 0 {
            return Ok(());
        }
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut xp = lowrank_x.as_ptr();
        let mut hp = h_norm.as_ptr();
        let mut op = mixed_out.as_ptr();
        let mut hc = hc_count;
        let mut hd = hidden;
        let mut lr = lowrank;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut lr as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_hc_up_gated_mean2_q4.launch(
                [hidden.div_ceil(32), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn shared_gate_up_swiglu2_q4g64_f32(
        &self,
        stream: &HipStream,
        wg_qs: &DeviceBuffer,
        wg_scales: &DeviceBuffer,
        wu_qs: &DeviceBuffer,
        wu_scales: &DeviceBuffer,
        x: &DeviceBuffer,
        out: &DeviceBuffer,
        inter_dim: u32,
        hidden: u32,
    ) -> Result<()> {
        assert!(hidden.is_multiple_of(64));
        if inter_dim == 0 || hidden == 0 {
            return Ok(());
        }
        let mut gqp = wg_qs.as_ptr();
        let mut gsp = wg_scales.as_ptr();
        let mut uqp = wu_qs.as_ptr();
        let mut usp = wu_scales.as_ptr();
        let mut xp = x.as_ptr();
        let mut op = out.as_ptr();
        let mut id = inter_dim;
        let mut hd = hidden;
        let mut params = [
            &mut gqp as *mut _ as *mut c_void,
            &mut gsp as *mut _ as *mut c_void,
            &mut uqp as *mut _ as *mut c_void,
            &mut usp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_shared_gate_up_swiglu2_q4.launch(
                [inter_dim.div_ceil(8), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn shared_down_add_gated2_q4g64_f32(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        h: &DeviceBuffer,
        gate_scalar: &DeviceBuffer,
        dst: &DeviceBuffer,
        hidden: u32,
        inter_dim: u32,
    ) -> Result<()> {
        assert!(inter_dim.is_multiple_of(64));
        if hidden == 0 || inter_dim == 0 {
            return Ok(());
        }
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut hp = h.as_ptr();
        let mut gp = gate_scalar.as_ptr();
        let mut dp = dst.as_ptr();
        let mut hd = hidden;
        let mut id = inter_dim;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_shared_down_add_gated2_q4.launch(
                [hidden.div_ceil(16), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn moe_topk_gate_up_swiglu2_q4g64(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        x: &DeviceBuffer,
        topk_idx: &DeviceBuffer,
        out_h: &DeviceBuffer,
        top_k: u32,
        inter_dim: u32,
        hidden: u32,
    ) -> Result<()> {
        assert!(hidden.is_multiple_of(64));
        if top_k == 0 || inter_dim == 0 || hidden == 0 {
            return Ok(());
        }
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut xp = x.as_ptr();
        let mut ip = topk_idx.as_ptr();
        let mut op = out_h.as_ptr();
        let mut tk = top_k;
        let mut id = inter_dim;
        let mut hd = hidden;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        let waves_per_block = 4u32;
        unsafe {
            self.fn_moe_gate_up_swiglu2_q4.launch(
                [inter_dim.div_ceil(waves_per_block), top_k, 2],
                [waves_per_block * 32, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn moe_topk_down_accum2_q4g64(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        h: &DeviceBuffer,
        topk_idx: &DeviceBuffer,
        topk_w: &DeviceBuffer,
        out_y: &DeviceBuffer,
        top_k: u32,
        hidden: u32,
        inter_dim: u32,
    ) -> Result<()> {
        assert!(inter_dim.is_multiple_of(64));
        if top_k == 0 || hidden == 0 || inter_dim == 0 {
            return Ok(());
        }
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut hp = h.as_ptr();
        let mut ip = topk_idx.as_ptr();
        let mut twp = topk_w.as_ptr();
        let mut op = out_y.as_ptr();
        let mut tk = top_k;
        let mut hd = hidden;
        let mut id = inter_dim;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut twp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_moe_down_accum2_q4.launch(
                [hidden.div_ceil(16), 2, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn causal_conv1d_step2_spec_f32_bf16w(
        &self,
        stream: &HipStream,
        x_new: &DeviceBuffer,
        conv_state: &DeviceBuffer,
        conv_backup: &DeviceBuffer,
        weight_bf16: &DeviceBuffer,
        out: &DeviceBuffer,
        channels: u32,
        kernel_dim: u32,
    ) -> Result<()> {
        if channels == 0 || kernel_dim == 0 {
            return Ok(());
        }
        let mut xp = x_new.as_ptr();
        let mut sp = conv_state.as_ptr();
        let mut bp = conv_backup.as_ptr();
        let mut wp = weight_bf16.as_ptr();
        let mut op = out.as_ptr();
        let mut ch = channels;
        let mut kd = kernel_dim;
        let mut params = [
            &mut xp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ch as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_causal_conv1d_step2_spec.launch(
                [channels.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn gated_deltanet_step2_spec_f32(
        &self,
        stream: &HipStream,
        mixed_qkv: &DeviceBuffer,
        decay_all: &DeviceBuffer,
        beta_all: &DeviceBuffer,
        state_s: &DeviceBuffer,
        state_backup: &DeviceBuffer,
        out_all: &DeviceBuffer,
        num_k_heads: u32,
        num_v_heads: u32,
        k_dim: u32,
        v_dim: u32,
        eps: f32,
    ) -> Result<()> {
        assert!(num_k_heads > 0 && num_v_heads.is_multiple_of(num_k_heads));
        assert!(k_dim > 0 && k_dim <= 128 && v_dim > 0 && v_dim <= 128);
        let mut mp = mixed_qkv.as_ptr();
        let mut dp = decay_all.as_ptr();
        let mut bp = beta_all.as_ptr();
        let mut sp = state_s.as_ptr();
        let mut sbp = state_backup.as_ptr();
        let mut op = out_all.as_ptr();
        let mut nkh = num_k_heads;
        let mut nvh = num_v_heads;
        let mut kd = k_dim;
        let mut vd = v_dim;
        let mut e = eps;
        let mut params = [
            &mut mp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut sbp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nkh as *mut _ as *mut c_void,
            &mut nvh as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut vd as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_gated_deltanet_step2_spec.launch(
                [num_v_heads, v_dim.div_ceil(32), 1],
                [32, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn kv_cache_append2_posptr_f32(
        &self,
        stream: &HipStream,
        k_new: &DeviceBuffer,
        v_new: &DeviceBuffer,
        k_cache: &DeviceBuffer,
        v_cache: &DeviceBuffer,
        pos_dev: &DeviceBuffer,
        kv_dim: u32,
    ) -> Result<()> {
        if kv_dim == 0 {
            return Ok(());
        }
        let mut kn = k_new.as_ptr();
        let mut vn = v_new.as_ptr();
        let mut kc = k_cache.as_ptr();
        let mut vc = v_cache.as_ptr();
        let mut pp = pos_dev.as_ptr();
        let mut kd = kv_dim;
        let mut params = [
            &mut kn as *mut _ as *mut c_void,
            &mut vn as *mut _ as *mut c_void,
            &mut kc as *mut _ as *mut c_void,
            &mut vc as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_kv_append2_posptr
                .launch([kv_dim.div_ceil(256), 1, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn gqa_decode_attn2_posptr_f32(
        &self,
        stream: &HipStream,
        q: &DeviceBuffer,
        k_cache: &DeviceBuffer,
        v_cache: &DeviceBuffer,
        out: &DeviceBuffer,
        pos_dev: &DeviceBuffer,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        attn_scale: f32,
    ) -> Result<()> {
        assert!(num_kv_heads > 0 && num_q_heads.is_multiple_of(num_kv_heads));
        assert!(head_dim > 0 && head_dim <= 256);
        let mut qp = q.as_ptr();
        let mut kp = k_cache.as_ptr();
        let mut vp = v_cache.as_ptr();
        let mut op = out.as_ptr();
        let mut pp = pos_dev.as_ptr();
        let mut nqh = num_q_heads;
        let mut nkvh = num_kv_heads;
        let mut hd = head_dim;
        let mut sc = attn_scale;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut nqh as *mut _ as *mut c_void,
            &mut nkvh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        let blk = if head_dim == 256 { 32 } else { head_dim };
        unsafe {
            self.fn_gqa_decode_attn2_posptr
                .launch([num_q_heads, 2, 1], [blk, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn argmax2_f32(
        &self,
        stream: &HipStream,
        logits: &DeviceBuffer,
        out_idx: &DeviceBuffer,
        n: u32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut lp = logits.as_ptr();
        let mut op = out_idx.as_ptr();
        let mut len = n;
        let mut params = [
            &mut lp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut len as *mut _ as *mut c_void,
        ];
        unsafe { self.fn_argmax2.launch([2, 1, 1], [256, 1, 1], 0, stream, &mut params) }
    }

    pub fn repeat_streams2_f32(
        &self,
        stream: &HipStream,
        src: &DeviceBuffer,
        dst: &DeviceBuffer,
        hc_count: u32,
        hidden: u32,
    ) -> Result<()> {
        if hidden == 0 || hc_count == 0 {
            return Ok(());
        }
        let mut sp = src.as_ptr();
        let mut dp = dst.as_ptr();
        let mut hc = hc_count;
        let mut hd = hidden;
        let mut params = [
            &mut sp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_repeat_streams2.launch(
                [hidden.div_ceil(256), 2, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn hc_broadcast_inject2_f32(
        &self,
        stream: &HipStream,
        hyper_streams: &DeviceBuffer,
        block_out: &DeviceBuffer,
        inj_logits: &DeviceBuffer,
        hc_count: u32,
        hidden: u32,
    ) -> Result<()> {
        if hidden == 0 || hc_count == 0 {
            return Ok(());
        }
        let mut hp = hyper_streams.as_ptr();
        let mut bp = block_out.as_ptr();
        let mut ip = inj_logits.as_ptr();
        let mut hc = hc_count;
        let mut hd = hidden;
        let mut params = [
            &mut hp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_hc_broadcast_inject2.launch(
                [hidden.div_ceil(64), 2, 1],
                [64, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn deltanet_decay_beta2_f32(
        &self,
        stream: &HipStream,
        a_in: &DeviceBuffer,
        b_in: &DeviceBuffer,
        a_log_bf16: &DeviceBuffer,
        dt_bias_bf16: &DeviceBuffer,
        decay_out: &DeviceBuffer,
        beta_out: &DeviceBuffer,
        num_v_heads: u32,
    ) -> Result<()> {
        if num_v_heads == 0 {
            return Ok(());
        }
        let mut ap = a_in.as_ptr();
        let mut bp = b_in.as_ptr();
        let mut alp = a_log_bf16.as_ptr();
        let mut dtp = dt_bias_bf16.as_ptr();
        let mut dp = decay_out.as_ptr();
        let mut btp = beta_out.as_ptr();
        let mut nvh = num_v_heads;
        let mut params = [
            &mut ap as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut alp as *mut _ as *mut c_void,
            &mut dtp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut btp as *mut _ as *mut c_void,
            &mut nvh as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_deltanet_decay_beta2.launch(
                [num_v_heads.div_ceil(64), 2, 1],
                [64, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn dilated_conv1d_step2_spec_f32_bf16w(
        &self,
        stream: &HipStream,
        x_new: &DeviceBuffer,
        conv_state: &DeviceBuffer,
        conv_backup: &DeviceBuffer,
        weight_bf16: &DeviceBuffer,
        out: &DeviceBuffer,
        channels: u32,
        kernel_dim: u32,
        dilation: u32,
    ) -> Result<()> {
        if channels == 0 || kernel_dim == 0 || dilation == 0 {
            return Ok(());
        }
        let mut xp = x_new.as_ptr();
        let mut sp = conv_state.as_ptr();
        let mut bp = conv_backup.as_ptr();
        let mut wp = weight_bf16.as_ptr();
        let mut op = out.as_ptr();
        let mut ch = channels;
        let mut kd = kernel_dim;
        let mut dil = dilation;
        let mut params = [
            &mut xp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ch as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut dil as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_dilated_conv1d_step2_spec.launch(
                [channels.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn mtp_fc_hidden_add_embed_q4g64_f32(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        h_norm: &DeviceBuffer,
        e_proj: &DeviceBuffer,
        out_streams: &DeviceBuffer,
        hc_count: u32,
        hidden: u32,
    ) -> Result<()> {
        assert!(hidden.is_multiple_of(64));
        if hidden == 0 || hc_count == 0 {
            return Ok(());
        }
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut hp = h_norm.as_ptr();
        let mut ep = e_proj.as_ptr();
        let mut op = out_streams.as_ptr();
        let mut hc = hc_count;
        let mut hd = hidden;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_mtp_fc_hidden_add_embed_q4.launch(
                [hidden.div_ceil(8), hc_count, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn rmsnorm_grouped2_f32_bf16w(
        &self,
        stream: &HipStream,
        x: &DeviceBuffer,
        weight_bf16: &DeviceBuffer,
        out: &DeviceBuffer,
        num_groups: u32,
        group_size: u32,
        eps: f32,
        weight_offset: f32,
    ) -> Result<()> {
        if num_groups == 0 || group_size == 0 {
            return Ok(());
        }
        let mut xp = x.as_ptr();
        let mut wp = weight_bf16.as_ptr();
        let mut op = out.as_ptr();
        let mut ng = num_groups;
        let mut gs = group_size;
        let mut e = eps;
        let mut off = weight_offset;
        let mut params = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ng as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
            &mut off as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_rmsnorm_grouped2
                .launch([num_groups, 2, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn ple_gated_value2_f32(
        &self,
        stream: &HipStream,
        key_normed: &DeviceBuffer,
        query_normed: &DeviceBuffer,
        value: &DeviceBuffer,
        out: &DeviceBuffer,
        hc_count: u32,
        hidden: u32,
    ) -> Result<()> {
        if hc_count == 0 || hidden == 0 {
            return Ok(());
        }
        let mut kp = key_normed.as_ptr();
        let mut qp = query_normed.as_ptr();
        let mut vp = value.as_ptr();
        let mut op = out.as_ptr();
        let mut hc = hc_count;
        let mut hd = hidden;
        let mut params = [
            &mut kp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_ple_gated_value2
                .launch([hc_count, 2, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn hc_gated_mean2_f32(
        &self,
        stream: &HipStream,
        h_norm: &DeviceBuffer,
        up_logits: &DeviceBuffer,
        mixed_out: &DeviceBuffer,
        hc_count: u32,
        hidden: u32,
    ) -> Result<()> {
        if hidden == 0 || hc_count == 0 {
            return Ok(());
        }
        let mut hp = h_norm.as_ptr();
        let mut up = up_logits.as_ptr();
        let mut op = mixed_out.as_ptr();
        let mut hc = hc_count;
        let mut hd = hidden;
        let mut params = [
            &mut hp as *mut _ as *mut c_void,
            &mut up as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_hc_gated_mean2.launch(
                [hidden.div_ceil(256), 2, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    // ==================== Phase 2 Vision Tower Kernels ====================

    pub fn vision_linear_bf16_f32(
        &self,
        stream: &HipStream,
        x: &DeviceBuffer,
        w_bf16: &DeviceBuffer,
        b_bf16: Option<&DeviceBuffer>,
        y: &DeviceBuffer,
        seq_len: u32,
        m: u32,
        k: u32,
    ) -> Result<()> {
        if seq_len == 0 || m == 0 || k == 0 {
            return Ok(());
        }
        if seq_len >= 16 && k.is_multiple_of(8) {
            let mut wp = w_bf16.as_ptr();
            let mut xp = x.as_ptr();
            let mut yp = y.as_ptr();
            let mut sl = seq_len;
            let mut mm = m;
            let mut kk = k;
            let mut gparams = [
                &mut wp as *mut _ as *mut c_void,
                &mut xp as *mut _ as *mut c_void,
                &mut yp as *mut _ as *mut c_void,
                &mut sl as *mut _ as *mut c_void,
                &mut mm as *mut _ as *mut c_void,
                &mut kk as *mut _ as *mut c_void,
            ];
            unsafe {
                self.fn_wmma_gemm_bf16_f32in.launch(
                    [m.div_ceil(64), seq_len.div_ceil(64), 1],
                    [256, 1, 1],
                    0,
                    stream,
                    &mut gparams,
                )?;
            }
            if let Some(bias) = b_bf16 {
                let mut bp = bias.as_ptr();
                let mut bparams = [
                    &mut yp as *mut _ as *mut c_void,
                    &mut bp as *mut _ as *mut c_void,
                    &mut sl as *mut _ as *mut c_void,
                    &mut mm as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.fn_vision_add_bias_bf16.launch(
                        [m.div_ceil(256), seq_len, 1],
                        [256, 1, 1],
                        0,
                        stream,
                        &mut bparams,
                    )?;
                }
            }
            return Ok(());
        }
        let mut xp = x.as_ptr();
        let mut wp = w_bf16.as_ptr();
        let mut bp = b_bf16.map(|b| b.as_ptr()).unwrap_or(std::ptr::null_mut());
        let mut yp = y.as_ptr();
        let mut sl = seq_len;
        let mut mm = m;
        let mut kk = k;
        let mut params = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_vision_linear_bf16.launch(
                [m.div_ceil(8), seq_len.div_ceil(4), 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn layernorm_f32_bf16wb(
        &self,
        stream: &HipStream,
        x: &DeviceBuffer,
        w_bf16: &DeviceBuffer,
        b_bf16: &DeviceBuffer,
        out: &DeviceBuffer,
        num_rows: u32,
        dim: u32,
        eps: f32,
    ) -> Result<()> {
        if num_rows == 0 || dim == 0 {
            return Ok(());
        }
        let mut xp = x.as_ptr();
        let mut wp = w_bf16.as_ptr();
        let mut bp = b_bf16.as_ptr();
        let mut op = out.as_ptr();
        let mut nr = num_rows;
        let mut d = dim;
        let mut e = eps;
        let mut params = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_layernorm_bf16wb
                .launch([num_rows, 1, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn vision_add_pos_embed_f32(
        &self,
        stream: &HipStream,
        x: &DeviceBuffer,
        pos_embed_bf16: &DeviceBuffer,
        interp_indices: &DeviceBuffer,
        interp_weights: &DeviceBuffer,
        seq_len: u32,
        hidden: u32,
    ) -> Result<()> {
        if seq_len == 0 || hidden == 0 {
            return Ok(());
        }
        let mut xp = x.as_ptr();
        let mut pp = pos_embed_bf16.as_ptr();
        let mut ip = interp_indices.as_ptr();
        let mut wp = interp_weights.as_ptr();
        let mut sl = seq_len;
        let mut hd = hidden;
        let mut params = [
            &mut xp as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_vision_add_pos_embed
                .launch([seq_len, 1, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn vision_rope_2d_qkv_f32(
        &self,
        stream: &HipStream,
        qkv: &DeviceBuffer,
        cos_table: &DeviceBuffer,
        sin_table: &DeviceBuffer,
        seq_len: u32,
        num_heads: u32,
        head_dim: u32,
    ) -> Result<()> {
        assert!(head_dim.is_multiple_of(2) && head_dim > 0);
        if seq_len == 0 || num_heads == 0 {
            return Ok(());
        }
        let mut qp = qkv.as_ptr();
        let mut cp = cos_table.as_ptr();
        let mut sp = sin_table.as_ptr();
        let mut sl = seq_len;
        let mut nh = num_heads;
        let mut hd = head_dim;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_vision_rope_2d_qkv.launch(
                [seq_len, num_heads, 1],
                [head_dim / 2, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn vision_full_attn_f32(
        &self,
        stream: &HipStream,
        qkv: &DeviceBuffer,
        out: &DeviceBuffer,
        seq_len: u32,
        num_heads: u32,
        head_dim: u32,
        attn_scale: f32,
    ) -> Result<()> {
        assert!(head_dim > 0 && head_dim <= 128);
        if seq_len == 0 || num_heads == 0 {
            return Ok(());
        }
        let mut qp = qkv.as_ptr();
        let mut op = out.as_ptr();
        let mut sl = seq_len;
        let mut nh = num_heads;
        let mut hd = head_dim;
        let mut sc = attn_scale;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_vision_full_attn.launch(
                [seq_len, num_heads, 1],
                [128, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn gelu_inplace_f32(
        &self,
        stream: &HipStream,
        x: &DeviceBuffer,
        n: u32,
        tanh_approx: bool,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut xp = x.as_ptr();
        let mut len = n;
        let mut ta: u32 = if tanh_approx { 1 } else { 0 };
        let mut params = [
            &mut xp as *mut _ as *mut c_void,
            &mut len as *mut _ as *mut c_void,
            &mut ta as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_gelu_inplace
                .launch([n.div_ceil(256), 1, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    // ==================== Fused Decode Speedup Kernels ====================

    pub fn hc_down_inject_q4g64_f32(
        &self,
        stream: &HipStream,
        wd_qs: &DeviceBuffer,
        wd_scales: &DeviceBuffer,
        wi_qs: &DeviceBuffer,
        wi_scales: &DeviceBuffer,
        x: &DeviceBuffer,
        y_down: &DeviceBuffer,
        y_inj: &DeviceBuffer,
        m_down: u32,
        m_inj: u32,
        k: u32,
        inv_scale: f32,
    ) -> Result<()> {
        let mut wdq = wd_qs.as_ptr();
        let mut wds = wd_scales.as_ptr();
        let mut wiq = wi_qs.as_ptr();
        let mut wis = wi_scales.as_ptr();
        let mut xp = x.as_ptr();
        let mut ydp = y_down.as_ptr();
        let mut yip = y_inj.as_ptr();
        let mut md = m_down;
        let mut mi = m_inj;
        let mut kk = k;
        let mut sc = inv_scale;
        let mut params = [
            &mut wdq as *mut _ as *mut c_void,
            &mut wds as *mut _ as *mut c_void,
            &mut wiq as *mut _ as *mut c_void,
            &mut wis as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut ydp as *mut _ as *mut c_void,
            &mut yip as *mut _ as *mut c_void,
            &mut md as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_hc_down_inject_q4.launch(
                [(m_down + m_inj).div_ceil(4), 1, 1],
                [128, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn hc_down_inject2_q4g64_f32(
        &self,
        stream: &HipStream,
        wd_qs: &DeviceBuffer,
        wd_scales: &DeviceBuffer,
        wi_qs: &DeviceBuffer,
        wi_scales: &DeviceBuffer,
        x: &DeviceBuffer,
        y_down: &DeviceBuffer,
        y_inj: &DeviceBuffer,
        m_down: u32,
        m_inj: u32,
        k: u32,
        inv_scale: f32,
    ) -> Result<()> {
        let mut wdq = wd_qs.as_ptr();
        let mut wds = wd_scales.as_ptr();
        let mut wiq = wi_qs.as_ptr();
        let mut wis = wi_scales.as_ptr();
        let mut xp = x.as_ptr();
        let mut ydp = y_down.as_ptr();
        let mut yip = y_inj.as_ptr();
        let mut md = m_down;
        let mut mi = m_inj;
        let mut kk = k;
        let mut sc = inv_scale;
        let mut params = [
            &mut wdq as *mut _ as *mut c_void,
            &mut wds as *mut _ as *mut c_void,
            &mut wiq as *mut _ as *mut c_void,
            &mut wis as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut ydp as *mut _ as *mut c_void,
            &mut yip as *mut _ as *mut c_void,
            &mut md as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_hc_down_inject2_q4.launch(
                [(m_down + m_inj).div_ceil(4), 1, 1],
                [128, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn lin_in_proj_qkvzab_q4g64_f32(
        &self,
        stream: &HipStream,
        w_qkv_qs: &DeviceBuffer,
        w_qkv_s: &DeviceBuffer,
        w_z_qs: &DeviceBuffer,
        w_z_s: &DeviceBuffer,
        w_a_qs: &DeviceBuffer,
        w_a_s: &DeviceBuffer,
        w_b_qs: &DeviceBuffer,
        w_b_s: &DeviceBuffer,
        x: &DeviceBuffer,
        y_qkv: &DeviceBuffer,
        y_z: &DeviceBuffer,
        y_a: &DeviceBuffer,
        y_b: &DeviceBuffer,
        m_qkv: u32,
        m_z: u32,
        m_a: u32,
        m_b: u32,
        k: u32,
    ) -> Result<()> {
        let mut qq = w_qkv_qs.as_ptr();
        let mut qs = w_qkv_s.as_ptr();
        let mut zq = w_z_qs.as_ptr();
        let mut zs = w_z_s.as_ptr();
        let mut aq = w_a_qs.as_ptr();
        let mut as_ = w_a_s.as_ptr();
        let mut bq = w_b_qs.as_ptr();
        let mut bs = w_b_s.as_ptr();
        let mut xp = x.as_ptr();
        let mut yq = y_qkv.as_ptr();
        let mut yz = y_z.as_ptr();
        let mut ya = y_a.as_ptr();
        let mut yb = y_b.as_ptr();
        let mut mq = m_qkv;
        let mut mz = m_z;
        let mut ma = m_a;
        let mut mb = m_b;
        let mut kk = k;
        let mut params = [
            &mut qq as *mut _ as *mut c_void,
            &mut qs as *mut _ as *mut c_void,
            &mut zq as *mut _ as *mut c_void,
            &mut zs as *mut _ as *mut c_void,
            &mut aq as *mut _ as *mut c_void,
            &mut as_ as *mut _ as *mut c_void,
            &mut bq as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yq as *mut _ as *mut c_void,
            &mut yz as *mut _ as *mut c_void,
            &mut ya as *mut _ as *mut c_void,
            &mut yb as *mut _ as *mut c_void,
            &mut mq as *mut _ as *mut c_void,
            &mut mz as *mut _ as *mut c_void,
            &mut ma as *mut _ as *mut c_void,
            &mut mb as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_lin_in_proj_qkvzab_q4.launch(
                [(m_qkv + m_z + m_a + m_b).div_ceil(8), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn lin_in_proj_qkvzab2_q4g64_f32(
        &self,
        stream: &HipStream,
        w_qkv_qs: &DeviceBuffer,
        w_qkv_s: &DeviceBuffer,
        w_z_qs: &DeviceBuffer,
        w_z_s: &DeviceBuffer,
        w_a_qs: &DeviceBuffer,
        w_a_s: &DeviceBuffer,
        w_b_qs: &DeviceBuffer,
        w_b_s: &DeviceBuffer,
        x: &DeviceBuffer,
        y_qkv: &DeviceBuffer,
        y_z: &DeviceBuffer,
        y_a: &DeviceBuffer,
        y_b: &DeviceBuffer,
        m_qkv: u32,
        m_z: u32,
        m_a: u32,
        m_b: u32,
        k: u32,
    ) -> Result<()> {
        let mut qq = w_qkv_qs.as_ptr();
        let mut qs = w_qkv_s.as_ptr();
        let mut zq = w_z_qs.as_ptr();
        let mut zs = w_z_s.as_ptr();
        let mut aq = w_a_qs.as_ptr();
        let mut as_ = w_a_s.as_ptr();
        let mut bq = w_b_qs.as_ptr();
        let mut bs = w_b_s.as_ptr();
        let mut xp = x.as_ptr();
        let mut yq = y_qkv.as_ptr();
        let mut yz = y_z.as_ptr();
        let mut ya = y_a.as_ptr();
        let mut yb = y_b.as_ptr();
        let mut mq = m_qkv;
        let mut mz = m_z;
        let mut ma = m_a;
        let mut mb = m_b;
        let mut kk = k;
        let mut params = [
            &mut qq as *mut _ as *mut c_void,
            &mut qs as *mut _ as *mut c_void,
            &mut zq as *mut _ as *mut c_void,
            &mut zs as *mut _ as *mut c_void,
            &mut aq as *mut _ as *mut c_void,
            &mut as_ as *mut _ as *mut c_void,
            &mut bq as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yq as *mut _ as *mut c_void,
            &mut yz as *mut _ as *mut c_void,
            &mut ya as *mut _ as *mut c_void,
            &mut yb as *mut _ as *mut c_void,
            &mut mq as *mut _ as *mut c_void,
            &mut mz as *mut _ as *mut c_void,
            &mut ma as *mut _ as *mut c_void,
            &mut mb as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_lin_in_proj_qkvzab2_q4.launch(
                [(m_qkv + m_z + m_a + m_b).div_ceil(8), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn gated_deltanet_rmsnorm_step_f32(
        &self,
        stream: &HipStream,
        mixed_qkv: &DeviceBuffer,
        decay_all: &DeviceBuffer,
        beta_all: &DeviceBuffer,
        gate_z: &DeviceBuffer,
        norm_w: &DeviceBuffer,
        state_s: &DeviceBuffer,
        out_normed: &DeviceBuffer,
        num_k_heads: u32,
        num_v_heads: u32,
        eps: f32,
    ) -> Result<()> {
        let mut mp = mixed_qkv.as_ptr();
        let mut dp = decay_all.as_ptr();
        let mut bp = beta_all.as_ptr();
        let mut zp = gate_z.as_ptr();
        let mut wp = norm_w.as_ptr();
        let mut sp = state_s.as_ptr();
        let mut op = out_normed.as_ptr();
        let mut nkh = num_k_heads;
        let mut nvh = num_v_heads;
        let mut e = eps;
        let mut params = [
            &mut mp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut zp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nkh as *mut _ as *mut c_void,
            &mut nvh as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_gated_deltanet_rmsnorm_step.launch(
                [num_v_heads, 1, 1],
                [128, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn gated_deltanet_rmsnorm_step2_spec_f32(
        &self,
        stream: &HipStream,
        mixed_qkv: &DeviceBuffer,
        decay_all: &DeviceBuffer,
        beta_all: &DeviceBuffer,
        gate_z: &DeviceBuffer,
        norm_w: &DeviceBuffer,
        state_s: &DeviceBuffer,
        state_backup: &DeviceBuffer,
        out_normed: &DeviceBuffer,
        num_k_heads: u32,
        num_v_heads: u32,
        eps: f32,
    ) -> Result<()> {
        let mut mp = mixed_qkv.as_ptr();
        let mut dp = decay_all.as_ptr();
        let mut bp = beta_all.as_ptr();
        let mut zp = gate_z.as_ptr();
        let mut wp = norm_w.as_ptr();
        let mut sp = state_s.as_ptr();
        let mut sbp = state_backup.as_ptr();
        let mut op = out_normed.as_ptr();
        let mut nkh = num_k_heads;
        let mut nvh = num_v_heads;
        let mut e = eps;
        let mut params = [
            &mut mp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut zp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut sbp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nkh as *mut _ as *mut c_void,
            &mut nvh as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_gated_deltanet_rmsnorm_step2_spec.launch(
                [num_v_heads, 1, 1],
                [128, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    // ==================== Batch-8 Weight-Sharing Prefill Kernels ====================

    pub fn gemm_q4g64_batch_f32(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        batch: u32,
        m: u32,
        k: u32,
    ) -> Result<()> {
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut xp = x.as_ptr();
        let mut yp = y.as_ptr();
        let mut mm = m;
        let mut kk = k;
        if batch == 3 {
            let mut params = [
                &mut qp as *mut _ as *mut c_void,
                &mut sp as *mut _ as *mut c_void,
                &mut xp as *mut _ as *mut c_void,
                &mut yp as *mut _ as *mut c_void,
                &mut mm as *mut _ as *mut c_void,
                &mut kk as *mut _ as *mut c_void,
            ];
            return unsafe {
                self.fn_gemv3_q4g64.launch([m.div_ceil(8), 1, 1], [256, 1, 1], 0, stream, &mut params)
            };
        }
        let mut bb = batch;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
        ];
        if batch > 8 && k.is_multiple_of(64) {
            return unsafe {
                self.fn_wmma_gemm_q4g64.launch(
                    [m.div_ceil(64), batch.div_ceil(64), 1],
                    [256, 1, 1],
                    0,
                    stream,
                    &mut params,
                )
            };
        }
        unsafe {
            self.fn_gemm_q4g64_batch.launch([m.div_ceil(8), 1, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn gemm_bf16_batch_f32(
        &self,
        stream: &HipStream,
        w_bf16: &DeviceBuffer,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        batch: u32,
        m: u32,
        k: u32,
    ) -> Result<()> {
        let mut wp = w_bf16.as_ptr();
        let mut xp = x.as_ptr();
        let mut yp = y.as_ptr();
        let mut mm = m;
        let mut kk = k;
        if batch == 3 {
            let mut params = [
                &mut wp as *mut _ as *mut c_void,
                &mut xp as *mut _ as *mut c_void,
                &mut yp as *mut _ as *mut c_void,
                &mut mm as *mut _ as *mut c_void,
                &mut kk as *mut _ as *mut c_void,
            ];
            return unsafe {
                self.fn_gemv3_bf16.launch([m.div_ceil(4), 1, 1], [128, 1, 1], 0, stream, &mut params)
            };
        }
        let mut bb = batch;
        let mut params = [
            &mut wp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
        ];
        if batch > 8 && k.is_multiple_of(8) {
            return unsafe {
                self.fn_wmma_gemm_bf16_f32in.launch(
                    [m.div_ceil(64), batch.div_ceil(64), 1],
                    [256, 1, 1],
                    0,
                    stream,
                    &mut params,
                )
            };
        }
        unsafe {
            self.fn_gemm_bf16_batch.launch([m.div_ceil(4), 1, 1], [128, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn gemm_q8g32_batch_f32(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        batch: u32,
        m: u32,
        k: u32,
    ) -> Result<()> {
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut xp = x.as_ptr();
        let mut yp = y.as_ptr();
        let mut bb = batch;
        let mut mm = m;
        let mut kk = k;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_gemm_q8g32_batch.launch([m.div_ceil(8), 1, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn hc_down_inject_batch_q4g64_f32(
        &self,
        stream: &HipStream,
        wd_qs: &DeviceBuffer,
        wd_scales: &DeviceBuffer,
        wi_bf16: &DeviceBuffer,
        x: &DeviceBuffer,
        y_down: &DeviceBuffer,
        y_inj: &DeviceBuffer,
        batch: u32,
        m_down: u32,
        m_inj: u32,
        k: u32,
        inv_scale: f32,
    ) -> Result<()> {
        let mut wdq = wd_qs.as_ptr();
        let mut wds = wd_scales.as_ptr();
        let mut wib = wi_bf16.as_ptr();
        let mut xp = x.as_ptr();
        let mut ydp = y_down.as_ptr();
        let mut yip = y_inj.as_ptr();
        let mut md = m_down;
        let mut mi = m_inj;
        let mut kk = k;
        let mut sc = inv_scale;
        if batch == 3 {
            let mut params = [
                &mut wdq as *mut _ as *mut c_void,
                &mut wds as *mut _ as *mut c_void,
                &mut wib as *mut _ as *mut c_void,
                &mut xp as *mut _ as *mut c_void,
                &mut ydp as *mut _ as *mut c_void,
                &mut yip as *mut _ as *mut c_void,
                &mut md as *mut _ as *mut c_void,
                &mut mi as *mut _ as *mut c_void,
                &mut kk as *mut _ as *mut c_void,
                &mut sc as *mut _ as *mut c_void,
            ];
            return unsafe {
                self.fn_hc_down_inject3_q4.launch(
                    [(m_down + m_inj).div_ceil(4), 1, 1],
                    [128, 1, 1],
                    0,
                    stream,
                    &mut params,
                )
            };
        }
        let mut bb = batch;
        let mut params = [
            &mut wdq as *mut _ as *mut c_void,
            &mut wds as *mut _ as *mut c_void,
            &mut wib as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut ydp as *mut _ as *mut c_void,
            &mut yip as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut md as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_hc_down_inject_batch_q4.launch(
                [(m_down + m_inj).div_ceil(4), 1, 1],
                [128, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn hc_up_gated_mean_batch_q4g64_f32(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        lowrank_x: &DeviceBuffer,
        h_norm: &DeviceBuffer,
        mixed_out: &DeviceBuffer,
        batch: u32,
        hc_count: u32,
        hidden: u32,
        lowrank: u32,
    ) -> Result<()> {
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut xp = lowrank_x.as_ptr();
        let mut hp = h_norm.as_ptr();
        let mut op = mixed_out.as_ptr();
        let mut hc = hc_count;
        let mut hd = hidden;
        let mut lr = lowrank;
        if batch == 3 {
            let mut params = [
                &mut qp as *mut _ as *mut c_void,
                &mut sp as *mut _ as *mut c_void,
                &mut xp as *mut _ as *mut c_void,
                &mut hp as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut hc as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut lr as *mut _ as *mut c_void,
            ];
            return unsafe {
                self.fn_hc_up_gated_mean3_q4.launch(
                    [hidden.div_ceil(32), 1, 1],
                    [256, 1, 1],
                    0,
                    stream,
                    &mut params,
                )
            };
        }
        let mut bb = batch;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut lr as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_hc_up_gated_mean_batch_q4.launch(
                [hidden.div_ceil(32), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn lin_in_proj_qkvzab_batch_q4g64_f32(
        &self,
        stream: &HipStream,
        w_qkv_qs: &DeviceBuffer,
        w_qkv_s: &DeviceBuffer,
        w_z_qs: &DeviceBuffer,
        w_z_s: &DeviceBuffer,
        w_a_qs: &DeviceBuffer,
        w_a_s: &DeviceBuffer,
        w_b_qs: &DeviceBuffer,
        w_b_s: &DeviceBuffer,
        x: &DeviceBuffer,
        y_qkv: &DeviceBuffer,
        y_z: &DeviceBuffer,
        y_a: &DeviceBuffer,
        y_b: &DeviceBuffer,
        batch: u32,
        m_qkv: u32,
        m_z: u32,
        m_a: u32,
        m_b: u32,
        k: u32,
    ) -> Result<()> {
        let mut qq = w_qkv_qs.as_ptr();
        let mut qs = w_qkv_s.as_ptr();
        let mut zq = w_z_qs.as_ptr();
        let mut zs = w_z_s.as_ptr();
        let mut aq = w_a_qs.as_ptr();
        let mut as_ = w_a_s.as_ptr();
        let mut bq = w_b_qs.as_ptr();
        let mut bs = w_b_s.as_ptr();
        let mut xp = x.as_ptr();
        let mut yq = y_qkv.as_ptr();
        let mut yz = y_z.as_ptr();
        let mut ya = y_a.as_ptr();
        let mut yb = y_b.as_ptr();
        let mut mq = m_qkv;
        let mut mz = m_z;
        let mut ma = m_a;
        let mut mb = m_b;
        let mut kk = k;
        if batch == 3 {
            let mut params = [
                &mut qq as *mut _ as *mut c_void,
                &mut qs as *mut _ as *mut c_void,
                &mut zq as *mut _ as *mut c_void,
                &mut zs as *mut _ as *mut c_void,
                &mut aq as *mut _ as *mut c_void,
                &mut as_ as *mut _ as *mut c_void,
                &mut bq as *mut _ as *mut c_void,
                &mut bs as *mut _ as *mut c_void,
                &mut xp as *mut _ as *mut c_void,
                &mut yq as *mut _ as *mut c_void,
                &mut yz as *mut _ as *mut c_void,
                &mut ya as *mut _ as *mut c_void,
                &mut yb as *mut _ as *mut c_void,
                &mut mq as *mut _ as *mut c_void,
                &mut mz as *mut _ as *mut c_void,
                &mut ma as *mut _ as *mut c_void,
                &mut mb as *mut _ as *mut c_void,
                &mut kk as *mut _ as *mut c_void,
            ];
            return unsafe {
                self.fn_lin_in_proj_qkvzab3_q4.launch(
                    [(m_qkv + m_z + m_a + m_b).div_ceil(8), 1, 1],
                    [256, 1, 1],
                    0,
                    stream,
                    &mut params,
                )
            };
        }
        let mut bb = batch;
        let mut params = [
            &mut qq as *mut _ as *mut c_void,
            &mut qs as *mut _ as *mut c_void,
            &mut zq as *mut _ as *mut c_void,
            &mut zs as *mut _ as *mut c_void,
            &mut aq as *mut _ as *mut c_void,
            &mut as_ as *mut _ as *mut c_void,
            &mut bq as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yq as *mut _ as *mut c_void,
            &mut yz as *mut _ as *mut c_void,
            &mut ya as *mut _ as *mut c_void,
            &mut yb as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut mq as *mut _ as *mut c_void,
            &mut mz as *mut _ as *mut c_void,
            &mut ma as *mut _ as *mut c_void,
            &mut mb as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_lin_in_proj_qkvzab_batch_q4.launch(
                [(m_qkv + m_z + m_a + m_b).div_ceil(8), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn shared_gate_up_swiglu_batch_q4g64_f32(
        &self,
        stream: &HipStream,
        wg_qs: &DeviceBuffer,
        wg_scales: &DeviceBuffer,
        wu_qs: &DeviceBuffer,
        wu_scales: &DeviceBuffer,
        x: &DeviceBuffer,
        out: &DeviceBuffer,
        batch: u32,
        inter_dim: u32,
        hidden: u32,
    ) -> Result<()> {
        let mut gqp = wg_qs.as_ptr();
        let mut gsp = wg_scales.as_ptr();
        let mut uqp = wu_qs.as_ptr();
        let mut usp = wu_scales.as_ptr();
        let mut xp = x.as_ptr();
        let mut op = out.as_ptr();
        let mut id = inter_dim;
        let mut hd = hidden;
        if batch == 3 {
            let mut params = [
                &mut gqp as *mut _ as *mut c_void,
                &mut gsp as *mut _ as *mut c_void,
                &mut uqp as *mut _ as *mut c_void,
                &mut usp as *mut _ as *mut c_void,
                &mut xp as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut id as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
            ];
            return unsafe {
                self.fn_shared_gate_up_swiglu3_q4.launch(
                    [inter_dim.div_ceil(8), 1, 1],
                    [256, 1, 1],
                    0,
                    stream,
                    &mut params,
                )
            };
        }
        let mut bb = batch;
        let mut params = [
            &mut gqp as *mut _ as *mut c_void,
            &mut gsp as *mut _ as *mut c_void,
            &mut uqp as *mut _ as *mut c_void,
            &mut usp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_shared_gate_up_swiglu_batch_q4.launch(
                [inter_dim.div_ceil(8), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn shared_down_add_gated_batch_q4g64_f32(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        h: &DeviceBuffer,
        gate_scalar: &DeviceBuffer,
        dst: &DeviceBuffer,
        batch: u32,
        hidden: u32,
        inter_dim: u32,
    ) -> Result<()> {
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut hp = h.as_ptr();
        let mut gp = gate_scalar.as_ptr();
        let mut dp = dst.as_ptr();
        let mut hd = hidden;
        let mut id = inter_dim;
        if batch == 3 {
            let mut params = [
                &mut qp as *mut _ as *mut c_void,
                &mut sp as *mut _ as *mut c_void,
                &mut hp as *mut _ as *mut c_void,
                &mut gp as *mut _ as *mut c_void,
                &mut dp as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut id as *mut _ as *mut c_void,
            ];
            return unsafe {
                self.fn_shared_down_add_gated3_q4.launch(
                    [hidden.div_ceil(16), 1, 1],
                    [256, 1, 1],
                    0,
                    stream,
                    &mut params,
                )
            };
        }
        let mut bb = batch;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_shared_down_add_gated_batch_q4.launch(
                [hidden.div_ceil(16), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn moe_topk_gate_up_swiglu_batch_q4g64(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        x: &DeviceBuffer,
        topk_idx: &DeviceBuffer,
        out_h: &DeviceBuffer,
        batch: u32,
        top_k: u32,
        inter_dim: u32,
        hidden: u32,
    ) -> Result<()> {
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut xp = x.as_ptr();
        let mut ip = topk_idx.as_ptr();
        let mut op = out_h.as_ptr();
        let mut bb = batch;
        let mut tk = top_k;
        let mut id = inter_dim;
        let mut hd = hidden;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_moe_gate_up_swiglu_batch_q4.launch(
                [inter_dim.div_ceil(4), top_k, batch],
                [128, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn moe_topk_down_accum_batch_q4g64(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        h: &DeviceBuffer,
        topk_idx: &DeviceBuffer,
        topk_w: &DeviceBuffer,
        out_y: &DeviceBuffer,
        batch: u32,
        top_k: u32,
        hidden: u32,
        inter_dim: u32,
    ) -> Result<()> {
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut hp = h.as_ptr();
        let mut ip = topk_idx.as_ptr();
        let mut twp = topk_w.as_ptr();
        let mut op = out_y.as_ptr();
        let mut bb = batch;
        let mut tk = top_k;
        let mut hd = hidden;
        let mut id = inter_dim;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut twp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_moe_down_accum_batch_q4.launch(
                [hidden.div_ceil(16), batch, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn causal_conv1d_batch_f32_bf16w(
        &self,
        stream: &HipStream,
        x_new: &DeviceBuffer,
        conv_state: &DeviceBuffer,
        weight_bf16: &DeviceBuffer,
        out: &DeviceBuffer,
        batch: u32,
        channels: u32,
    ) -> Result<()> {
        let mut xp = x_new.as_ptr();
        let mut sp = conv_state.as_ptr();
        let mut wp = weight_bf16.as_ptr();
        let mut op = out.as_ptr();
        let mut bb = batch;
        let mut ch = channels;
        let mut params = [
            &mut xp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut ch as *mut _ as *mut c_void,
        ];
        if batch >= 64 {
            unsafe {
                self.fn_causal_conv1d_parallel.launch(
                    [channels.div_ceil(256), batch.div_ceil(16), 1],
                    [256, 1, 1],
                    0,
                    stream,
                    &mut params,
                )?;
            }
            let mut upd_params = [
                &mut xp as *mut _ as *mut c_void,
                &mut sp as *mut _ as *mut c_void,
                &mut bb as *mut _ as *mut c_void,
                &mut ch as *mut _ as *mut c_void,
            ];
            return unsafe {
                self.fn_causal_conv1d_update_state.launch(
                    [channels.div_ceil(256), 1, 1],
                    [256, 1, 1],
                    0,
                    stream,
                    &mut upd_params,
                )
            };
        }
        unsafe {
            self.fn_causal_conv1d_batch.launch(
                [channels.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn gated_deltanet_rmsnorm_batch_f32(
        &self,
        stream: &HipStream,
        mixed_qkv: &DeviceBuffer,
        decay_all: &DeviceBuffer,
        beta_all: &DeviceBuffer,
        gate_z: &DeviceBuffer,
        norm_w: &DeviceBuffer,
        state_s: &DeviceBuffer,
        out_normed: &DeviceBuffer,
        batch: u32,
        num_k_heads: u32,
        num_v_heads: u32,
        eps: f32,
    ) -> Result<()> {
        let mut mp = mixed_qkv.as_ptr();
        let mut dp = decay_all.as_ptr();
        let mut bp = beta_all.as_ptr();
        let mut zp = gate_z.as_ptr();
        let mut wp = norm_w.as_ptr();
        let mut sp = state_s.as_ptr();
        let mut op = out_normed.as_ptr();
        let mut bb = batch;
        let mut nkh = num_k_heads;
        let mut nvh = num_v_heads;
        let mut e = eps;
        let mut params = [
            &mut mp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut zp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut nkh as *mut _ as *mut c_void,
            &mut nvh as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        if batch >= 16 {
            return unsafe {
                self.fn_gated_deltanet_chunk32_wmma.launch(
                    [num_v_heads, 1, 1],
                    [256, 1, 1],
                    0,
                    stream,
                    &mut params,
                )
            };
        }
        unsafe {
            self.fn_gated_deltanet_rmsnorm_batch128.launch(
                [num_v_heads, 1, 1],
                [128, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn zero_f32(&self, stream: &HipStream, dst: &DeviceBuffer, n: u32) -> Result<()> {
        let mut dp = dst.as_ptr();
        let mut nn = n;
        let mut params = [&mut dp as *mut _ as *mut c_void, &mut nn as *mut _ as *mut c_void];
        unsafe { self.fn_zero_f32.launch([n.div_ceil(256), 1, 1], [256, 1, 1], 0, stream, &mut params) }
    }

    pub fn f32_to_bf16_vec4(
        &self,
        stream: &HipStream,
        src: &DeviceBuffer,
        dst: &DeviceBuffer,
        n: u32,
    ) -> Result<()> {
        let mut sp = src.as_ptr();
        let mut dp = dst.as_ptr();
        let mut nn = n;
        let mut params = [
            &mut sp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut nn as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_f32_to_bf16_vec4.launch(
                [n.div_ceil(4).div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn dequant_q4g64_to_bf16(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        dst_bf16: &DeviceBuffer,
        m: u32,
        k: u32,
    ) -> Result<()> {
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut dp = dst_bf16.as_ptr();
        let mut mm = m;
        let mut kk = k;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
        ];
        let total8 = ((m as u64) * (k as u64)) >> 3;
        unsafe {
            self.fn_dequant_q4g64_to_bf16.launch(
                [total8.div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn quantize_f32_to_i8_per_row(
        &self,
        stream: &HipStream,
        src: &DeviceBuffer,
        dst_i8: &DeviceBuffer,
        scales: &DeviceBuffer,
        rows: u32,
        k: u32,
    ) -> Result<()> {
        let mut sp = src.as_ptr();
        let mut dp = dst_i8.as_ptr();
        let mut scp = scales.as_ptr();
        let mut rr = rows;
        let mut kk = k;
        let mut params = [
            &mut sp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut scp as *mut _ as *mut c_void,
            &mut rr as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_quantize_f32_to_i8_per_row.launch(
                [rows, 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_norm_quant_inject_batch_f32(
        &self,
        stream: &HipStream,
        hc_streams: &DeviceBuffer,
        prev_block_out: Option<&DeviceBuffer>,
        prev_inj_logits: Option<&DeviceBuffer>,
        norm_w: &DeviceBuffer,
        inj_w: Option<&DeviceBuffer>,
        hc_normed_bf16: &DeviceBuffer,
        x_i8: &DeviceBuffer,
        x_scales: &DeviceBuffer,
        inj_out: &DeviceBuffer,
        batch: u32,
        eps: f32,
    ) -> Result<()> {
        let mut sp = hc_streams.as_ptr();
        let mut pbop = prev_block_out.map_or(std::ptr::null_mut(), |b| b.as_ptr());
        let mut pip = prev_inj_logits.map_or(std::ptr::null_mut(), |b| b.as_ptr());
        let mut nwp = norm_w.as_ptr();
        let mut iwp = inj_w.map_or(std::ptr::null_mut(), |b| b.as_ptr());
        let mut hnp = hc_normed_bf16.as_ptr();
        let mut xip = x_i8.as_ptr();
        let mut xsp = x_scales.as_ptr();
        let mut iop = inj_out.as_ptr();
        let mut bb = batch;
        let mut ep = eps;
        let mut params = [
            &mut sp as *mut _ as *mut c_void,
            &mut pbop as *mut _ as *mut c_void,
            &mut pip as *mut _ as *mut c_void,
            &mut nwp as *mut _ as *mut c_void,
            &mut iwp as *mut _ as *mut c_void,
            &mut hnp as *mut _ as *mut c_void,
            &mut xip as *mut _ as *mut c_void,
            &mut xsp as *mut _ as *mut c_void,
            &mut iop as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_hc_norm_quant_inject_batch.launch(
                [batch, 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn wmma_i8_hc_up_gated_mean_q4g64(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        x_i8: &DeviceBuffer,
        x_scales: &DeviceBuffer,
        h_norm: &DeviceBuffer,
        mixed_out: &DeviceBuffer,
        batch: u32,
        hc_count: u32,
        hidden: u32,
    ) -> Result<()> {
        let mut qp = w_qs.as_ptr();
        let mut wsp = w_scales.as_ptr();
        let mut xp = x_i8.as_ptr();
        let mut xsp = x_scales.as_ptr();
        let mut hnp = h_norm.as_ptr();
        let mut mop = mixed_out.as_ptr();
        let mut bb = batch;
        let mut hc = hc_count;
        let mut hd = hidden;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut wsp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut xsp as *mut _ as *mut c_void,
            &mut hnp as *mut _ as *mut c_void,
            &mut mop as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_wmma_i8_hc_up_gated_mean_q4.launch(
                [hidden.div_ceil(64), batch.div_ceil(64), 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn wmma_i8_gemm_q4g64_f32(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        x_i8: &DeviceBuffer,
        x_scales: &DeviceBuffer,
        y: &DeviceBuffer,
        batch: u32,
        m: u32,
        k: u32,
    ) -> Result<()> {
        let mut qp = w_qs.as_ptr();
        let mut wsp = w_scales.as_ptr();
        let mut xp = x_i8.as_ptr();
        let mut xsp = x_scales.as_ptr();
        let mut yp = y.as_ptr();
        let mut bb = batch;
        let mut mm = m;
        let mut kk = k;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut wsp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut xsp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_wmma_i8_gemm_q4g64.launch(
                [m.div_ceil(64), batch.div_ceil(128), 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn moe_grouped_gate_up_swiglu_i8_q4g64(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        x_i8: &DeviceBuffer,
        x_scales: &DeviceBuffer,
        exp_counts: &DeviceBuffer,
        exp_tokens: &DeviceBuffer,
        exp_slots: &DeviceBuffer,
        out_h: &DeviceBuffer,
        num_experts: u32,
        top_k: u32,
        inter_dim: u32,
        hidden: u32,
        max_b: u32,
    ) -> Result<()> {
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut xp = x_i8.as_ptr();
        let mut xsp = x_scales.as_ptr();
        let mut cp = exp_counts.as_ptr();
        let mut tp = exp_tokens.as_ptr();
        let mut slp = exp_slots.as_ptr();
        let mut op = out_h.as_ptr();
        let mut tk = top_k;
        let mut id = inter_dim;
        let mut hd = hidden;
        let mut mb = max_b;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut xsp as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut tp as *mut _ as *mut c_void,
            &mut slp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut mb as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_moe_grouped_gate_up_swiglu_i8_q4.launch(
                [inter_dim.div_ceil(64), num_experts, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn moe_grouped_down_accum_i8_q4g64(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        h_i8: &DeviceBuffer,
        h_scales: &DeviceBuffer,
        exp_counts: &DeviceBuffer,
        exp_tokens: &DeviceBuffer,
        exp_slots: &DeviceBuffer,
        exp_weights: &DeviceBuffer,
        out_y: &DeviceBuffer,
        num_experts: u32,
        top_k: u32,
        hidden: u32,
        inter_dim: u32,
        max_b: u32,
    ) -> Result<()> {
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut hp = h_i8.as_ptr();
        let mut hsp = h_scales.as_ptr();
        let mut cp = exp_counts.as_ptr();
        let mut tp = exp_tokens.as_ptr();
        let mut slp = exp_slots.as_ptr();
        let mut wp = exp_weights.as_ptr();
        let mut op = out_y.as_ptr();
        let mut tk = top_k;
        let mut hd = hidden;
        let mut id = inter_dim;
        let mut mb = max_b;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut hsp as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut tp as *mut _ as *mut c_void,
            &mut slp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
            &mut mb as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_moe_grouped_down_accum_i8_q4.launch(
                [hidden.div_ceil(64), num_experts, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn moe_build_expert_groups_f32(
        &self,
        stream: &HipStream,
        topk_idx: &DeviceBuffer,
        topk_w: &DeviceBuffer,
        exp_counts: &DeviceBuffer,
        exp_tokens: &DeviceBuffer,
        exp_slots: &DeviceBuffer,
        exp_weights: &DeviceBuffer,
        batch: u32,
        top_k: u32,
        num_experts: u32,
        max_b: u32,
    ) -> Result<()> {
        let mut ip = topk_idx.as_ptr();
        let mut wp = topk_w.as_ptr();
        let mut cp = exp_counts.as_ptr();
        let mut tp = exp_tokens.as_ptr();
        let mut sp = exp_slots.as_ptr();
        let mut ewp = exp_weights.as_ptr();
        let mut bb = batch;
        let mut tk = top_k;
        let mut ne = num_experts;
        let mut mb = max_b;
        let mut params = [
            &mut ip as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut tp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut ewp as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut mb as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_moe_build_expert_groups
                .launch([1, 1, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn moe_grouped_gate_up_swiglu_q4g64(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        x: &DeviceBuffer,
        exp_counts: &DeviceBuffer,
        exp_tokens: &DeviceBuffer,
        exp_slots: &DeviceBuffer,
        out_h: &DeviceBuffer,
        num_experts: u32,
        top_k: u32,
        inter_dim: u32,
        hidden: u32,
        max_b: u32,
    ) -> Result<()> {
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut xp = x.as_ptr();
        let mut cp = exp_counts.as_ptr();
        let mut tp = exp_tokens.as_ptr();
        let mut slp = exp_slots.as_ptr();
        let mut op = out_h.as_ptr();
        let mut tk = top_k;
        let mut id = inter_dim;
        let mut hd = hidden;
        let mut mb = max_b;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut tp as *mut _ as *mut c_void,
            &mut slp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut mb as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_moe_grouped_gate_up_swiglu_q4.launch(
                [inter_dim.div_ceil(64), num_experts, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn moe_grouped_down_accum_q4g64(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        h: &DeviceBuffer,
        exp_counts: &DeviceBuffer,
        exp_tokens: &DeviceBuffer,
        exp_slots: &DeviceBuffer,
        exp_weights: &DeviceBuffer,
        out_y: &DeviceBuffer,
        num_experts: u32,
        top_k: u32,
        hidden: u32,
        inter_dim: u32,
        max_b: u32,
    ) -> Result<()> {
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut hp = h.as_ptr();
        let mut cp = exp_counts.as_ptr();
        let mut tp = exp_tokens.as_ptr();
        let mut slp = exp_slots.as_ptr();
        let mut wp = exp_weights.as_ptr();
        let mut op = out_y.as_ptr();
        let mut tk = top_k;
        let mut hd = hidden;
        let mut id = inter_dim;
        let mut mb = max_b;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut tp as *mut _ as *mut c_void,
            &mut slp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
            &mut mb as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_moe_grouped_down_accum_q4.launch(
                [hidden.div_ceil(64), num_experts, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn hc_gated_mean_batch_f32(
        &self,
        stream: &HipStream,
        h_norm: &DeviceBuffer,
        up_logits: &DeviceBuffer,
        mixed_out: &DeviceBuffer,
        batch: u32,
        hc_count: u32,
        hidden: u32,
    ) -> Result<()> {
        let mut hp = h_norm.as_ptr();
        let mut up = up_logits.as_ptr();
        let mut op = mixed_out.as_ptr();
        let mut bb = batch;
        let mut hc = hc_count;
        let mut hd = hidden;
        let mut params = [
            &mut hp as *mut _ as *mut c_void,
            &mut up as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_hc_gated_mean_batch.launch(
                [hidden.div_ceil(256), batch, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn swiglu_mul_batch_f32(
        &self,
        stream: &HipStream,
        gate: &DeviceBuffer,
        up: &DeviceBuffer,
        n: u32,
    ) -> Result<()> {
        let mut gp = gate.as_ptr();
        let mut up_p = up.as_ptr();
        let mut nn = n;
        let mut params = [
            &mut gp as *mut _ as *mut c_void,
            &mut up_p as *mut _ as *mut c_void,
            &mut nn as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_swiglu_mul_batch
                .launch([n.div_ceil(256), 1, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn add_gated_residual_batch_f32(
        &self,
        stream: &HipStream,
        dst: &DeviceBuffer,
        src: &DeviceBuffer,
        gate_scalar: &DeviceBuffer,
        batch: u32,
        hidden: u32,
    ) -> Result<()> {
        let mut dp = dst.as_ptr();
        let mut sp = src.as_ptr();
        let mut gp = gate_scalar.as_ptr();
        let mut bb = batch;
        let mut hd = hidden;
        let mut params = [
            &mut dp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_add_gated_residual_batch.launch(
                [hidden.div_ceil(256), batch, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn kv_cache_append_batch_f32(
        &self,
        stream: &HipStream,
        k_new: &DeviceBuffer,
        v_new: &DeviceBuffer,
        k_cache: &DeviceBuffer,
        v_cache: &DeviceBuffer,
        base_pos: u32,
        batch: u32,
        kv_dim: u32,
    ) -> Result<()> {
        let mut kn = k_new.as_ptr();
        let mut vn = v_new.as_ptr();
        let mut kc = k_cache.as_ptr();
        let mut vc = v_cache.as_ptr();
        let mut bp = base_pos;
        let mut bb = batch;
        let mut kd = kv_dim;
        let mut params = [
            &mut kn as *mut _ as *mut c_void,
            &mut vn as *mut _ as *mut c_void,
            &mut kc as *mut _ as *mut c_void,
            &mut vc as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_kv_append_batch.launch(
                [kv_dim.div_ceil(256), batch, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn gqa_causal_attn_batch_f32(
        &self,
        stream: &HipStream,
        q: &DeviceBuffer,
        k_cache: &DeviceBuffer,
        v_cache: &DeviceBuffer,
        out: &DeviceBuffer,
        base_pos: u32,
        batch: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        attn_scale: f32,
    ) -> Result<()> {
        let mut qp = q.as_ptr();
        let mut kp = k_cache.as_ptr();
        let mut vp = v_cache.as_ptr();
        let mut op = out.as_ptr();
        let mut bp = base_pos;
        let mut bb = batch;
        let mut nqh = num_q_heads;
        let mut nkvh = num_kv_heads;
        let mut sc = attn_scale;
        if batch >= 16 && head_dim == 256 {
            let mut params = [
                &mut qp as *mut _ as *mut c_void,
                &mut kp as *mut _ as *mut c_void,
                &mut vp as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut bp as *mut _ as *mut c_void,
                &mut bb as *mut _ as *mut c_void,
                &mut nqh as *mut _ as *mut c_void,
                &mut nkvh as *mut _ as *mut c_void,
                &mut sc as *mut _ as *mut c_void,
            ];
            return unsafe {
                self.fn_gqa_flash_attn_prefill_wmma.launch(
                    [num_q_heads, batch.div_ceil(16), 1],
                    [256, 1, 1],
                    0,
                    stream,
                    &mut params,
                )
            };
        }
        let mut hd = head_dim;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut nqh as *mut _ as *mut c_void,
            &mut nkvh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_gqa_causal_attn_batch.launch(
                [num_q_heads, batch, 1],
                [head_dim, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn repeat_streams_batch_f32(
        &self,
        stream: &HipStream,
        src: &DeviceBuffer,
        dst: &DeviceBuffer,
        batch: u32,
        hc_count: u32,
        hidden: u32,
    ) -> Result<()> {
        let mut sp = src.as_ptr();
        let mut dp = dst.as_ptr();
        let mut bb = batch;
        let mut hc = hc_count;
        let mut hd = hidden;
        let mut params = [
            &mut sp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_repeat_streams_batch.launch(
                [hidden.div_ceil(256), batch, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn hc_broadcast_inject_batch_f32(
        &self,
        stream: &HipStream,
        hyper_streams: &DeviceBuffer,
        block_out: &DeviceBuffer,
        inj_logits: &DeviceBuffer,
        batch: u32,
        hc_count: u32,
        hidden: u32,
    ) -> Result<()> {
        let mut hp = hyper_streams.as_ptr();
        let mut bp = block_out.as_ptr();
        let mut ip = inj_logits.as_ptr();
        let mut bb = batch;
        let mut hc = hc_count;
        let mut hd = hidden;
        let mut params = [
            &mut hp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_hc_broadcast_inject_batch.launch(
                [hidden.div_ceil(1024), batch, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn rmsnorm_grouped_batch_f32_bf16w(
        &self,
        stream: &HipStream,
        x: &DeviceBuffer,
        weight_bf16: &DeviceBuffer,
        out: &DeviceBuffer,
        batch: u32,
        num_groups: u32,
        group_size: u32,
        eps: f32,
        weight_offset: f32,
    ) -> Result<()> {
        let mut xp = x.as_ptr();
        let mut wp = weight_bf16.as_ptr();
        let mut op = out.as_ptr();
        let mut bb = batch;
        let mut ng = num_groups;
        let mut gs = group_size;
        let mut e = eps;
        let mut off = weight_offset;
        let mut params = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut ng as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
            &mut off as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_rmsnorm_grouped_batch.launch(
                [num_groups, batch, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn deltanet_decay_beta_batch_f32(
        &self,
        stream: &HipStream,
        a_in: &DeviceBuffer,
        b_in: &DeviceBuffer,
        a_log_bf16: &DeviceBuffer,
        dt_bias_bf16: &DeviceBuffer,
        decay_out: &DeviceBuffer,
        beta_out: &DeviceBuffer,
        batch: u32,
        num_v_heads: u32,
    ) -> Result<()> {
        let mut ap = a_in.as_ptr();
        let mut bp = b_in.as_ptr();
        let mut alp = a_log_bf16.as_ptr();
        let mut dtp = dt_bias_bf16.as_ptr();
        let mut dp = decay_out.as_ptr();
        let mut btp = beta_out.as_ptr();
        let mut bb = batch;
        let mut nvh = num_v_heads;
        let mut params = [
            &mut ap as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut alp as *mut _ as *mut c_void,
            &mut dtp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut btp as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut nvh as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_deltanet_decay_beta_batch.launch(
                [num_v_heads.div_ceil(64), batch, 1],
                [64, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn ple_gated_value_batch_f32(
        &self,
        stream: &HipStream,
        key_normed: &DeviceBuffer,
        query_normed: &DeviceBuffer,
        value: &DeviceBuffer,
        out: &DeviceBuffer,
        batch: u32,
        hc_count: u32,
        hidden: u32,
    ) -> Result<()> {
        let mut kp = key_normed.as_ptr();
        let mut qp = query_normed.as_ptr();
        let mut vp = value.as_ptr();
        let mut op = out.as_ptr();
        let mut bb = batch;
        let mut hc = hc_count;
        let mut hd = hidden;
        let mut params = [
            &mut kp as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_ple_gated_value_batch.launch(
                [hc_count, batch, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn dilated_conv1d_batch_f32_bf16w(
        &self,
        stream: &HipStream,
        x_new: &DeviceBuffer,
        conv_state: &DeviceBuffer,
        weight_bf16: &DeviceBuffer,
        out: &DeviceBuffer,
        batch: u32,
        channels: u32,
        kernel_dim: u32,
        dilation: u32,
    ) -> Result<()> {
        let mut xp = x_new.as_ptr();
        let mut sp = conv_state.as_ptr();
        let mut wp = weight_bf16.as_ptr();
        let mut op = out.as_ptr();
        let mut bb = batch;
        let mut ch = channels;
        let mut kd = kernel_dim;
        let mut dil = dilation;
        let mut params = [
            &mut xp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut ch as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut dil as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_dilated_conv1d_batch.launch(
                [channels.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    // ==================== Batch-3 Multi-Step MTP K=2 Kernels ====================

    pub fn causal_conv1d_step3_spec_f32_bf16w(
        &self,
        stream: &HipStream,
        x_new: &DeviceBuffer,
        conv_state: &DeviceBuffer,
        conv_backup0: &DeviceBuffer,
        conv_backup1: &DeviceBuffer,
        weight_bf16: &DeviceBuffer,
        out: &DeviceBuffer,
        channels: u32,
    ) -> Result<()> {
        let mut xp = x_new.as_ptr();
        let mut sp = conv_state.as_ptr();
        let mut b0p = conv_backup0.as_ptr();
        let mut b1p = conv_backup1.as_ptr();
        let mut wp = weight_bf16.as_ptr();
        let mut op = out.as_ptr();
        let mut ch = channels;
        let mut params = [
            &mut xp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut b0p as *mut _ as *mut c_void,
            &mut b1p as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ch as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_causal_conv1d_step3_spec.launch(
                [channels.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn gated_deltanet_rmsnorm_step3_spec_f32(
        &self,
        stream: &HipStream,
        mixed_qkv: &DeviceBuffer,
        decay_all: &DeviceBuffer,
        beta_all: &DeviceBuffer,
        gate_z: &DeviceBuffer,
        norm_w: &DeviceBuffer,
        state_s: &DeviceBuffer,
        state_backup0: &DeviceBuffer,
        state_backup1: &DeviceBuffer,
        out_normed: &DeviceBuffer,
        num_k_heads: u32,
        num_v_heads: u32,
        eps: f32,
    ) -> Result<()> {
        let mut mp = mixed_qkv.as_ptr();
        let mut dp = decay_all.as_ptr();
        let mut bp = beta_all.as_ptr();
        let mut zp = gate_z.as_ptr();
        let mut wp = norm_w.as_ptr();
        let mut sp = state_s.as_ptr();
        let mut b0p = state_backup0.as_ptr();
        let mut b1p = state_backup1.as_ptr();
        let mut op = out_normed.as_ptr();
        let mut nkh = num_k_heads;
        let mut nvh = num_v_heads;
        let mut e = eps;
        let mut params = [
            &mut mp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut zp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut b0p as *mut _ as *mut c_void,
            &mut b1p as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nkh as *mut _ as *mut c_void,
            &mut nvh as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_gated_deltanet_rmsnorm_step3_spec.launch(
                [num_v_heads, 1, 1],
                [128, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn dilated_conv1d_step3_spec_f32_bf16w(
        &self,
        stream: &HipStream,
        x_new: &DeviceBuffer,
        conv_state: &DeviceBuffer,
        conv_backup0: &DeviceBuffer,
        conv_backup1: &DeviceBuffer,
        weight_bf16: &DeviceBuffer,
        out: &DeviceBuffer,
        channels: u32,
        kernel_dim: u32,
        dilation: u32,
    ) -> Result<()> {
        let mut xp = x_new.as_ptr();
        let mut sp = conv_state.as_ptr();
        let mut b0p = conv_backup0.as_ptr();
        let mut b1p = conv_backup1.as_ptr();
        let mut wp = weight_bf16.as_ptr();
        let mut op = out.as_ptr();
        let mut ch = channels;
        let mut kd = kernel_dim;
        let mut dil = dilation;
        let mut params = [
            &mut xp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut b0p as *mut _ as *mut c_void,
            &mut b1p as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ch as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut dil as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_dilated_conv1d_step3_spec.launch(
                [channels.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn kv_cache_append3_posptr_f32(
        &self,
        stream: &HipStream,
        k_new: &DeviceBuffer,
        v_new: &DeviceBuffer,
        k_cache: &DeviceBuffer,
        v_cache: &DeviceBuffer,
        pos_dev: &DeviceBuffer,
        kv_dim: u32,
    ) -> Result<()> {
        let mut kn = k_new.as_ptr();
        let mut vn = v_new.as_ptr();
        let mut kc = k_cache.as_ptr();
        let mut vc = v_cache.as_ptr();
        let mut pp = pos_dev.as_ptr();
        let mut kd = kv_dim;
        let mut params = [
            &mut kn as *mut _ as *mut c_void,
            &mut vn as *mut _ as *mut c_void,
            &mut kc as *mut _ as *mut c_void,
            &mut vc as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_kv_append3_posptr
                .launch([kv_dim.div_ceil(256), 1, 1], [256, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn gqa_decode_attn3_posptr_f32(
        &self,
        stream: &HipStream,
        q: &DeviceBuffer,
        k_cache: &DeviceBuffer,
        v_cache: &DeviceBuffer,
        out: &DeviceBuffer,
        pos_dev: &DeviceBuffer,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        attn_scale: f32,
    ) -> Result<()> {
        let mut qp = q.as_ptr();
        let mut kp = k_cache.as_ptr();
        let mut vp = v_cache.as_ptr();
        let mut op = out.as_ptr();
        let mut pp = pos_dev.as_ptr();
        let mut nqh = num_q_heads;
        let mut nkvh = num_kv_heads;
        let mut hd = head_dim;
        let mut sc = attn_scale;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut nqh as *mut _ as *mut c_void,
            &mut nkvh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        let blk = if head_dim == 256 { 32 } else { head_dim };
        unsafe {
            self.fn_gqa_decode_attn3_posptr
                .launch([num_q_heads, 3, 1], [blk, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn argmax3_f32(
        &self,
        stream: &HipStream,
        logits: &DeviceBuffer,
        out_idx: &DeviceBuffer,
        n: u32,
    ) -> Result<()> {
        let mut lp = logits.as_ptr();
        let mut op = out_idx.as_ptr();
        let mut len = n;
        let mut params = [
            &mut lp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut len as *mut _ as *mut c_void,
        ];
        unsafe { self.fn_argmax3.launch([3, 1, 1], [256, 1, 1], 0, stream, &mut params) }
    }
}

#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    // Round to nearest even
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det_val(i: usize) -> f32 {
        let x = ((i as u64).wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407)
            >> 33) as f32;
        (x / (u32::MAX as f32 * 0.5)) - 1.0
    }

    #[test]
    fn verify_all_m2_part1_kernels_on_gpu() {
        let rt = HipRuntime::init(0).expect("HIP runtime init failed");
        let ops = Qwen4Kernels::load(&rt).expect("kernel load failed");
        let stream = rt.create_stream().unwrap();

        // 1. RMSNorm (rows=2, dim=2048, Qwen4 hidden_size)
        {
            let rows = 2usize;
            let dim = 2048usize;
            let eps = 1e-6f32;
            let offset = 1.0f32;
            let x_host: Vec<f32> = (0..rows * dim).map(|i| det_val(i) * 2.0).collect();
            let w_bf16: Vec<u16> = (0..dim).map(|i| f32_to_bf16(det_val(i + 999) * 0.25)).collect();

            let x_dev = rt.alloc_device(rows * dim * 4).unwrap();
            let w_dev = rt.alloc_device(dim * 2).unwrap();
            let o_dev = rt.alloc_device(rows * dim * 4).unwrap();
            x_dev.copy_from_slice(&x_host).unwrap();
            w_dev.copy_from_slice(&w_bf16).unwrap();

            ops.rmsnorm_f32_bf16w(&stream, &x_dev, &w_dev, &o_dev, rows as u32, dim as u32, eps, offset)
                .unwrap();
            stream.synchronize().unwrap();

            let mut o_gpu = vec![0.0f32; rows * dim];
            o_dev.copy_to_slice(&mut o_gpu).unwrap();

            let mut max_err = 0.0f32;
            for r in 0..rows {
                let row = &x_host[r * dim..(r + 1) * dim];
                let mean_sq = row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / dim as f64;
                let inv_rms = 1.0 / (mean_sq + eps as f64).sqrt();
                for c in 0..dim {
                    let expected = (row[c] as f64 * inv_rms * (offset as f64 + bf16_to_f32(w_bf16[c]) as f64)) as f32;
                    max_err = max_err.max((o_gpu[r * dim + c] - expected).abs());
                }
            }
            assert!(max_err < 1e-5, "RMSNorm max_err={max_err}");
        }

        // 2. SwiGLU packed (rows=8, inter_dim=512, Qwen4 MoE intermediate size)
        {
            let rows = 8usize;
            let inter = 512usize;
            let gu_host: Vec<f32> = (0..rows * 2 * inter).map(|i| det_val(i + 17) * 3.0).collect();
            let gu_dev = rt.alloc_device(gu_host.len() * 4).unwrap();
            let o_dev = rt.alloc_device(rows * inter * 4).unwrap();
            gu_dev.copy_from_slice(&gu_host).unwrap();

            ops.swiglu_packed_f32(&stream, &gu_dev, &o_dev, rows as u32, inter as u32)
                .unwrap();
            stream.synchronize().unwrap();

            let mut o_gpu = vec![0.0f32; rows * inter];
            o_dev.copy_to_slice(&mut o_gpu).unwrap();

            let mut max_err = 0.0f32;
            for r in 0..rows {
                for c in 0..inter {
                    let g = gu_host[r * 2 * inter + c];
                    let u = gu_host[r * 2 * inter + inter + c];
                    let expected = (g / (1.0 + (-g).exp())) * u;
                    max_err = max_err.max((o_gpu[r * inter + c] - expected).abs());
                }
            }
            assert!(max_err < 1e-5, "SwiGLU max_err={max_err}");
        }

        // 3. MoE Router Softmax + Top-8 (256 experts, 4 tokens)
        {
            let tokens = 4usize;
            let experts = 256usize;
            let top_k = 8usize;
            let logits_host: Vec<f32> = (0..tokens * experts).map(|i| det_val(i + 555) * 4.0).collect();

            let l_dev = rt.alloc_device(logits_host.len() * 4).unwrap();
            let i_dev = rt.alloc_device(tokens * top_k * 4).unwrap();
            let w_dev = rt.alloc_device(tokens * top_k * 4).unwrap();
            l_dev.copy_from_slice(&logits_host).unwrap();

            ops.moe_router_softmax_topk_f32(
                &stream,
                &l_dev,
                &i_dev,
                &w_dev,
                tokens as u32,
                experts as u32,
                top_k as u32,
                true,
            )
            .unwrap();
            stream.synchronize().unwrap();

            let mut idx_gpu = vec![0i32; tokens * top_k];
            let mut w_gpu = vec![0.0f32; tokens * top_k];
            i_dev.copy_to_slice(&mut idx_gpu).unwrap();
            w_dev.copy_to_slice(&mut w_gpu).unwrap();

            for t in 0..tokens {
                let row = &logits_host[t * experts..(t + 1) * experts];
                let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f64> = row.iter().map(|&v| ((v - max_v) as f64).exp()).collect();
                let sum: f64 = exps.iter().sum();
                let mut probs: Vec<(usize, f64)> =
                    exps.iter().enumerate().map(|(e, &v)| (e, v / sum)).collect();
                probs.sort_by(|a, b| b.1.total_cmp(&a.1));
                let top = &probs[..top_k];
                let top_sum: f64 = top.iter().map(|x| x.1).sum();

                for k in 0..top_k {
                    assert_eq!(idx_gpu[t * top_k + k] as usize, top[k].0);
                    let expected_w = (top[k].1 / top_sum) as f32;
                    let err = (w_gpu[t * top_k + k] - expected_w).abs();
                    assert!(err < 1e-5, "Router weight err={err}");
                }
            }
        }

        // 4. BF16 GEMV (M=1024, K=2048 — Qwen4 gate_up_proj per expert)
        {
            let m = 1024usize;
            let k = 2048usize;
            let w_bf16: Vec<u16> = (0..m * k).map(|i| f32_to_bf16(det_val(i) * 0.5)).collect();
            let x_host: Vec<f32> = (0..k).map(|i| det_val(i + 7777)).collect();

            let w_dev = rt.alloc_device(w_bf16.len() * 2).unwrap();
            let x_dev = rt.alloc_device(x_host.len() * 4).unwrap();
            let y_dev = rt.alloc_device(m * 4).unwrap();
            w_dev.copy_from_slice(&w_bf16).unwrap();
            x_dev.copy_from_slice(&x_host).unwrap();

            ops.gemv_bf16_f32(&stream, &w_dev, &x_dev, &y_dev, m as u32, k as u32)
                .unwrap();
            stream.synchronize().unwrap();

            let mut y_gpu = vec![0.0f32; m];
            y_dev.copy_to_slice(&mut y_gpu).unwrap();

            let mut max_err = 0.0f32;
            for r in 0..m {
                let mut acc = 0.0f64;
                for c in 0..k {
                    acc += (bf16_to_f32(w_bf16[r * k + c]) as f64) * (x_host[c] as f64);
                }
                max_err = max_err.max((y_gpu[r] - acc as f32).abs());
            }
            assert!(max_err < 1e-3, "BF16 GEMV max_err={max_err}");
        }

        // 5. 3D Interleaved M-RoPE (head_dim=256, rotary_dim=64, mrope_section=[11, 11, 10])
        {
            let tokens = 2usize;
            let heads = 16usize;
            let head_dim = 256usize;
            let rotary_dim = 64usize;
            let half_rot = rotary_dim / 2;
            let theta = 10_000_000.0f32;

            let x_host: Vec<f32> = (0..tokens * heads * head_dim).map(|i| det_val(i + 42)).collect();
            // Token 0: text (t=h=w=17), Token 1: vision 3D (t=3, h=12, w=25)
            let pt = vec![17i32, 3];
            let ph = vec![17i32, 12];
            let pw = vec![17i32, 25];

            let x_dev = rt.alloc_device(x_host.len() * 4).unwrap();
            let pt_dev = rt.alloc_device(tokens * 4).unwrap();
            let ph_dev = rt.alloc_device(tokens * 4).unwrap();
            let pw_dev = rt.alloc_device(tokens * 4).unwrap();
            x_dev.copy_from_slice(&x_host).unwrap();
            pt_dev.copy_from_slice(&pt).unwrap();
            ph_dev.copy_from_slice(&ph).unwrap();
            pw_dev.copy_from_slice(&pw).unwrap();

            ops.mrope_interleaved_f32(
                &stream,
                &x_dev,
                &pt_dev,
                &ph_dev,
                &pw_dev,
                tokens as u32,
                heads as u32,
                head_dim as u32,
                rotary_dim as u32,
                11,
                10,
                theta,
            )
            .unwrap();
            stream.synchronize().unwrap();

            let mut x_gpu = vec![0.0f32; x_host.len()];
            x_dev.copy_to_slice(&mut x_gpu).unwrap();

            let mut max_err = 0.0f32;
            for t in 0..tokens {
                for h in 0..heads {
                    let base = (t * heads + h) * head_dim;
                    for j in 0..half_rot {
                        let pos = if j % 3 == 1 && j < 33 {
                            ph[t]
                        } else if j % 3 == 2 && j < 30 {
                            pw[t]
                        } else {
                            pt[t]
                        };
                        let inv_freq = (theta as f64).powf(-2.0 * (j as f64) / (rotary_dim as f64));
                        let angle = (pos as f64) * inv_freq;
                        let (s, c) = angle.sin_cos();
                        let x0 = x_host[base + j] as f64;
                        let x1 = x_host[base + j + half_rot] as f64;
                        let exp0 = (x0 * c - x1 * s) as f32;
                        let exp1 = (x1 * c + x0 * s) as f32;
                        max_err = max_err.max((x_gpu[base + j] - exp0).abs());
                        max_err = max_err.max((x_gpu[base + j + half_rot] - exp1).abs());
                    }
                    // Unrotated tail dims [rotary_dim..head_dim] must remain untouched
                    for d in rotary_dim..head_dim {
                        assert_eq!(x_gpu[base + d], x_host[base + d]);
                    }
                }
            }
            assert!(max_err < 1e-5, "M-RoPE max_err={max_err}");
        }
    }

    #[test]
    fn verify_all_m2_part2_kernels_on_gpu() {
        let rt = HipRuntime::init(0).expect("HIP runtime init failed");
        let ops = Qwen4Kernels::load(&rt).expect("kernel load failed");
        let stream = rt.create_stream().unwrap();

        // 6. Causal Conv1d Decode Step (channels=512, kernel_dim=4, SiLU)
        {
            let ch = 512usize;
            let kd = 4usize;
            let st_len = kd - 1;
            let x_new: Vec<f32> = (0..ch).map(|i| det_val(i + 11)).collect();
            let state_init: Vec<f32> = (0..ch * st_len).map(|i| det_val(i + 22)).collect();
            let w_bf16: Vec<u16> = (0..ch * kd).map(|i| f32_to_bf16(det_val(i + 33) * 0.5)).collect();

            let x_dev = rt.alloc_device(ch * 4).unwrap();
            let st_dev = rt.alloc_device(ch * st_len * 4).unwrap();
            let w_dev = rt.alloc_device(ch * kd * 2).unwrap();
            let o_dev = rt.alloc_device(ch * 4).unwrap();
            x_dev.copy_from_slice(&x_new).unwrap();
            st_dev.copy_from_slice(&state_init).unwrap();
            w_dev.copy_from_slice(&w_bf16).unwrap();

            ops.causal_conv1d_step_f32_bf16w(&stream, &x_dev, &st_dev, &w_dev, &o_dev, ch as u32, kd as u32, true)
                .unwrap();
            stream.synchronize().unwrap();

            let mut o_gpu = vec![0.0f32; ch];
            let mut st_gpu = vec![0.0f32; ch * st_len];
            o_dev.copy_to_slice(&mut o_gpu).unwrap();
            st_dev.copy_to_slice(&mut st_gpu).unwrap();

            let mut max_err = 0.0f32;
            for c in 0..ch {
                let mut acc = 0.0f64;
                for k in 0..st_len {
                    acc += state_init[c * st_len + k] as f64 * bf16_to_f32(w_bf16[c * kd + k]) as f64;
                }
                acc += x_new[c] as f64 * bf16_to_f32(w_bf16[c * kd + st_len]) as f64;
                let exp_o = (acc / (1.0 + (-acc).exp())) as f32;
                max_err = max_err.max((o_gpu[c] - exp_o).abs());
                assert_eq!(st_gpu[c * st_len], state_init[c * st_len + 1]);
                assert_eq!(st_gpu[c * st_len + 1], state_init[c * st_len + 2]);
                assert_eq!(st_gpu[c * st_len + 2], x_new[c]);
            }
            assert!(max_err < 1e-5, "CausalConv1d max_err={max_err}");
        }

        // 7. Gated DeltaNet FP32 Recurrent Step (Qwen4 exact dims: 16 K-heads, 32 V-heads, 128x128)
        {
            let nkh = 16usize;
            let nvh = 32usize;
            let kd = 128usize;
            let vd = 128usize;
            let eps = 1e-6f32;

            let q_host: Vec<f32> = (0..nkh * kd).map(|i| det_val(i + 101)).collect();
            let k_host: Vec<f32> = (0..nkh * kd).map(|i| det_val(i + 202)).collect();
            let v_host: Vec<f32> = (0..nvh * vd).map(|i| det_val(i + 303)).collect();
            let decay_host: Vec<f32> = (0..nvh).map(|i| 0.85 + 0.1 * det_val(i + 404).abs()).collect();
            let beta_host: Vec<f32> = (0..nvh).map(|i| 0.2 + 0.6 * det_val(i + 505).abs()).collect();
            let s_init: Vec<f32> = (0..nvh * kd * vd).map(|i| det_val(i + 606) * 0.1).collect();

            let q_dev = rt.alloc_device(q_host.len() * 4).unwrap();
            let k_dev = rt.alloc_device(k_host.len() * 4).unwrap();
            let v_dev = rt.alloc_device(v_host.len() * 4).unwrap();
            let d_dev = rt.alloc_device(decay_host.len() * 4).unwrap();
            let b_dev = rt.alloc_device(beta_host.len() * 4).unwrap();
            let s_dev = rt.alloc_device(s_init.len() * 4).unwrap();
            let o_dev = rt.alloc_device(v_host.len() * 4).unwrap();

            q_dev.copy_from_slice(&q_host).unwrap();
            k_dev.copy_from_slice(&k_host).unwrap();
            v_dev.copy_from_slice(&v_host).unwrap();
            d_dev.copy_from_slice(&decay_host).unwrap();
            b_dev.copy_from_slice(&beta_host).unwrap();
            s_dev.copy_from_slice(&s_init).unwrap();

            ops.gated_deltanet_step_f32(
                &stream,
                &q_dev,
                &k_dev,
                &v_dev,
                &d_dev,
                &b_dev,
                &s_dev,
                &o_dev,
                nkh as u32,
                nvh as u32,
                kd as u32,
                vd as u32,
                true,
                eps,
            )
            .unwrap();
            stream.synchronize().unwrap();

            let mut o_gpu = vec![0.0f32; nvh * vd];
            o_dev.copy_to_slice(&mut o_gpu).unwrap();

            let mut max_err = 0.0f32;
            let q_scale = 1.0 / (kd as f64).sqrt();
            for vh in 0..nvh {
                let kh = vh / (nvh / nkh);
                let q_sl = &q_host[kh * kd..(kh + 1) * kd];
                let k_sl = &k_host[kh * kd..(kh + 1) * kd];
                let qn = (q_sl.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() + eps as f64).sqrt();
                let kn = (k_sl.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() + eps as f64).sqrt();
                let q_u: Vec<f64> = q_sl.iter().map(|&x| (x as f64 / qn) * q_scale).collect();
                let k_u: Vec<f64> = k_sl.iter().map(|&x| x as f64 / kn).collect();
                let dec = decay_host[vh] as f64;
                let bet = beta_host[vh] as f64;

                for j in 0..vd {
                    let mut v_pred = 0.0f64;
                    for i in 0..kd {
                        v_pred += (s_init[(vh * kd + i) * vd + j] as f64 * dec) * k_u[i];
                    }
                    let delta = bet * (v_host[vh * vd + j] as f64 - v_pred);
                    let mut out_j = 0.0f64;
                    for i in 0..kd {
                        let s_new = s_init[(vh * kd + i) * vd + j] as f64 * dec + k_u[i] * delta;
                        out_j += s_new * q_u[i];
                    }
                    max_err = max_err.max((o_gpu[vh * vd + j] - out_j as f32).abs());
                }
            }
            assert!(max_err < 1e-4, "GatedDeltaNet max_err={max_err}");
        }

        // 8. GQA Decode Attention (Qwen4 exact dims: 16 Q-heads, 2 KV-heads, head_dim=256, seq_len=64)
        {
            let nqh = 16usize;
            let nkvh = 2usize;
            let hd = 256usize;
            let seq_len = 64usize;
            let scale = 1.0f32 / (hd as f32).sqrt();

            let q_host: Vec<f32> = (0..nqh * hd).map(|i| det_val(i + 707)).collect();
            let k_host: Vec<f32> = (0..seq_len * nkvh * hd).map(|i| det_val(i + 808)).collect();
            let v_host: Vec<f32> = (0..seq_len * nkvh * hd).map(|i| det_val(i + 909)).collect();
            let k_bf16: Vec<u16> = k_host.iter().map(|&v| f32_to_bf16(v)).collect();
            let v_bf16: Vec<u16> = v_host.iter().map(|&v| f32_to_bf16(v)).collect();

            let q_dev = rt.alloc_device(q_host.len() * 4).unwrap();
            let k_dev = rt.alloc_device(k_bf16.len() * 2).unwrap();
            let v_dev = rt.alloc_device(v_bf16.len() * 2).unwrap();
            let o_dev = rt.alloc_device(q_host.len() * 4).unwrap();
            q_dev.copy_from_slice(&q_host).unwrap();
            k_dev.copy_from_slice(&k_bf16).unwrap();
            v_dev.copy_from_slice(&v_bf16).unwrap();

            ops.gqa_decode_attn_f32(
                &stream,
                &q_dev,
                &k_dev,
                &v_dev,
                &o_dev,
                seq_len as u32,
                nqh as u32,
                nkvh as u32,
                hd as u32,
                scale,
            )
            .unwrap();
            stream.synchronize().unwrap();

            let mut o_gpu = vec![0.0f32; nqh * hd];
            o_dev.copy_to_slice(&mut o_gpu).unwrap();

            let mut max_err = 0.0f32;
            for qh in 0..nqh {
                let kvh = qh / (nqh / nkvh);
                let mut scores = vec![0.0f64; seq_len];
                let mut max_s = f64::NEG_INFINITY;
                for t in 0..seq_len {
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        dot += q_host[qh * hd + d] as f64
                            * k_host[(t * nkvh + kvh) * hd + d] as f64;
                    }
                    scores[t] = dot * scale as f64;
                    max_s = max_s.max(scores[t]);
                }
                let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                let sum: f64 = exps.iter().sum();
                for d in 0..hd {
                    let mut acc = 0.0f64;
                    for t in 0..seq_len {
                        acc += (exps[t] / sum) * v_host[(t * nkvh + kvh) * hd + d] as f64;
                    }
                    max_err = max_err.max((o_gpu[qh * hd + d] - acc as f32).abs());
                }
            }
            assert!(max_err < 1e-2, "GQA Decode Attn max_err={max_err}");
        }

        // 9. Fused Top-8 MoE (Gate+Up+SwiGLU -> Down+WeightedAccum)
        {
            let num_experts = 16usize; // subset for fast unit test
            let top_k = 8usize;
            let hidden = 256usize;
            let inter = 128usize;

            let w_gu: Vec<u16> = (0..num_experts * 2 * inter * hidden)
                .map(|i| f32_to_bf16(det_val(i + 123) * 0.25))
                .collect();
            let w_dn: Vec<u16> = (0..num_experts * hidden * inter)
                .map(|i| f32_to_bf16(det_val(i + 456) * 0.25))
                .collect();
            let x_host: Vec<f32> = (0..hidden).map(|i| det_val(i + 789)).collect();
            let topk_idx: Vec<i32> = vec![14, 3, 9, 0, 11, 5, 2, 15];
            let topk_w: Vec<f32> = vec![0.25, 0.20, 0.15, 0.12, 0.10, 0.08, 0.06, 0.04];

            let w_gu_dev = rt.alloc_device(w_gu.len() * 2).unwrap();
            let w_dn_dev = rt.alloc_device(w_dn.len() * 2).unwrap();
            let x_dev = rt.alloc_device(hidden * 4).unwrap();
            let idx_dev = rt.alloc_device(top_k * 4).unwrap();
            let tw_dev = rt.alloc_device(top_k * 4).unwrap();
            let h_dev = rt.alloc_device(top_k * inter * 4).unwrap();
            let y_dev = rt.alloc_device(hidden * 4).unwrap();

            w_gu_dev.copy_from_slice(&w_gu).unwrap();
            w_dn_dev.copy_from_slice(&w_dn).unwrap();
            x_dev.copy_from_slice(&x_host).unwrap();
            idx_dev.copy_from_slice(&topk_idx).unwrap();
            tw_dev.copy_from_slice(&topk_w).unwrap();

            ops.moe_topk_gate_up_swiglu_bf16(
                &stream,
                &w_gu_dev,
                &x_dev,
                &idx_dev,
                &h_dev,
                top_k as u32,
                inter as u32,
                hidden as u32,
            )
            .unwrap();
            ops.moe_topk_down_accum_bf16(
                &stream,
                &w_dn_dev,
                &h_dev,
                &idx_dev,
                &tw_dev,
                &y_dev,
                top_k as u32,
                hidden as u32,
                inter as u32,
            )
            .unwrap();
            stream.synchronize().unwrap();

            let mut y_gpu = vec![0.0f32; hidden];
            y_dev.copy_to_slice(&mut y_gpu).unwrap();

            let mut y_cpu = vec![0.0f64; hidden];
            for slot in 0..top_k {
                let e = topk_idx[slot] as usize;
                let rw = topk_w[slot] as f64;
                let mut h_cpu = vec![0.0f64; inter];
                for (col, h_slot) in h_cpu.iter_mut().enumerate() {
                    let mut g = 0.0f64;
                    let mut u = 0.0f64;
                    let base_g = (e * 2 * inter + col) * hidden;
                    let base_u = (e * 2 * inter + col + inter) * hidden;
                    for k in 0..hidden {
                        let xv = x_host[k] as f64;
                        g += bf16_to_f32(w_gu[base_g + k]) as f64 * xv;
                        u += bf16_to_f32(w_gu[base_u + k]) as f64 * xv;
                    }
                    *h_slot = (g / (1.0 + (-g).exp())) * u;
                }
                for (row, y_slot) in y_cpu.iter_mut().enumerate() {
                    let mut acc = 0.0f64;
                    let base_d = (e * hidden + row) * inter;
                    for (col, &hv) in h_cpu.iter().enumerate() {
                        acc += bf16_to_f32(w_dn[base_d + col]) as f64 * hv;
                    }
                    *y_slot += rw * acc;
                }
            }

            let mut max_err = 0.0f32;
            for row in 0..hidden {
                max_err = max_err.max((y_gpu[row] - y_cpu[row] as f32).abs());
            }
            assert!(max_err < 1e-3, "Fused MoE Top-8 max_err={max_err}");
        }
    }

    #[test]
    fn verify_q8g32_q4g64_and_fused_moe_q4_on_gpu() {
        use qwen4_weights::{
            dequantize_q4g64, dequantize_q8g32, quantize_f32_to_q4g64, quantize_f32_to_q8g32,
        };

        let rt = HipRuntime::init(0).unwrap();
        let ops = Qwen4Kernels::load(&rt).unwrap();
        let stream = rt.create_stream().unwrap();

        // 10. Q8_G32 GEMV (M=1024, K=2048)
        {
            let m = 1024usize;
            let k = 2048usize;
            let w_f32: Vec<f32> = (0..m * k).map(|i| det_val(i + 31) * 0.5).collect();
            let x_host: Vec<f32> = (0..k).map(|i| det_val(i + 97)).collect();
            let q8 = quantize_f32_to_q8g32(&w_f32, m, k);
            let w_deq = dequantize_q8g32(&q8);

            let qs_dev = rt.alloc_device(q8.qs.len()).unwrap();
            let sc_dev = rt.alloc_device(q8.scales.len() * 4).unwrap();
            let x_dev = rt.alloc_device(k * 4).unwrap();
            let y_dev = rt.alloc_device(m * 4).unwrap();
            qs_dev.copy_from_slice(&q8.qs).unwrap();
            sc_dev.copy_from_slice(&q8.scales).unwrap();
            x_dev.copy_from_slice(&x_host).unwrap();

            ops.gemv_q8g32_f32(&stream, &qs_dev, &sc_dev, &x_dev, &y_dev, m as u32, k as u32)
                .unwrap();
            stream.synchronize().unwrap();

            let mut y_gpu = vec![0.0f32; m];
            y_dev.copy_to_slice(&mut y_gpu).unwrap();

            let mut max_err = 0.0f32;
            for r in 0..m {
                let mut acc = 0.0f64;
                for c in 0..k {
                    acc += w_deq[r * k + c] as f64 * x_host[c] as f64;
                }
                max_err = max_err.max((y_gpu[r] - acc as f32).abs());
            }
            assert!(max_err < 1e-4, "Q8_G32 GEMV max_err={max_err}");
        }

        // 11. Q4_G64 GEMV (M=1024, K=2048)
        {
            let m = 1024usize;
            let k = 2048usize;
            let w_f32: Vec<f32> = (0..m * k).map(|i| det_val(i + 61) * 0.5).collect();
            let x_host: Vec<f32> = (0..k).map(|i| det_val(i + 131)).collect();
            let q4 = quantize_f32_to_q4g64(&w_f32, m, k);
            let w_deq = dequantize_q4g64(&q4);

            let qs_dev = rt.alloc_device(q4.qs.len()).unwrap();
            let sc_dev = rt.alloc_device(q4.scales.len() * 4).unwrap();
            let x_dev = rt.alloc_device(k * 4).unwrap();
            let y_dev = rt.alloc_device(m * 4).unwrap();
            qs_dev.copy_from_slice(&q4.qs).unwrap();
            sc_dev.copy_from_slice(&q4.scales).unwrap();
            x_dev.copy_from_slice(&x_host).unwrap();

            ops.gemv_q4g64_f32(&stream, &qs_dev, &sc_dev, &x_dev, &y_dev, m as u32, k as u32)
                .unwrap();
            stream.synchronize().unwrap();

            let mut y_gpu = vec![0.0f32; m];
            y_dev.copy_to_slice(&mut y_gpu).unwrap();

            let mut max_err = 0.0f32;
            for r in 0..m {
                let mut acc = 0.0f64;
                for c in 0..k {
                    acc += w_deq[r * k + c] as f64 * x_host[c] as f64;
                }
                max_err = max_err.max((y_gpu[r] - acc as f32).abs());
            }
            assert!(max_err < 1e-4, "Q4_G64 GEMV max_err={max_err}");
        }

        // 12. Fused Top-8 MoE Q4_G64 (exact Qwen4 dims: hidden=2048, inter=512, top_k=8) + live throughput print
        {
            let num_experts = 16usize;
            let top_k = 8usize;
            let hidden = 2048usize;
            let inter = 512usize;

            let w_gu_f32: Vec<f32> = (0..num_experts * 2 * inter * hidden)
                .map(|i| det_val(i + 7) * 0.25)
                .collect();
            let w_dn_f32: Vec<f32> = (0..num_experts * hidden * inter)
                .map(|i| det_val(i + 13) * 0.25)
                .collect();
            let q4_gu = quantize_f32_to_q4g64(&w_gu_f32, num_experts * 2 * inter, hidden);
            let q4_dn = quantize_f32_to_q4g64(&w_dn_f32, num_experts * hidden, inter);
            let deq_gu = dequantize_q4g64(&q4_gu);
            let deq_dn = dequantize_q4g64(&q4_dn);

            let x_host: Vec<f32> = (0..hidden).map(|i| det_val(i + 29)).collect();
            let topk_idx: Vec<i32> = vec![15, 2, 11, 0, 8, 5, 13, 4];
            let topk_w: Vec<f32> = vec![0.24, 0.19, 0.16, 0.12, 0.10, 0.08, 0.06, 0.05];

            let gu_q_dev = rt.alloc_device(q4_gu.qs.len()).unwrap();
            let gu_s_dev = rt.alloc_device(q4_gu.scales.len() * 4).unwrap();
            let dn_q_dev = rt.alloc_device(q4_dn.qs.len()).unwrap();
            let dn_s_dev = rt.alloc_device(q4_dn.scales.len() * 4).unwrap();
            let x_dev = rt.alloc_device(hidden * 4).unwrap();
            let idx_dev = rt.alloc_device(top_k * 4).unwrap();
            let tw_dev = rt.alloc_device(top_k * 4).unwrap();
            let h_dev = rt.alloc_device(top_k * inter * 4).unwrap();
            let y_dev = rt.alloc_device(hidden * 4).unwrap();

            gu_q_dev.copy_from_slice(&q4_gu.qs).unwrap();
            gu_s_dev.copy_from_slice(&q4_gu.scales).unwrap();
            dn_q_dev.copy_from_slice(&q4_dn.qs).unwrap();
            dn_s_dev.copy_from_slice(&q4_dn.scales).unwrap();
            x_dev.copy_from_slice(&x_host).unwrap();
            idx_dev.copy_from_slice(&topk_idx).unwrap();
            tw_dev.copy_from_slice(&topk_w).unwrap();

            ops.moe_topk_gate_up_swiglu_q4g64(
                &stream,
                &gu_q_dev,
                &gu_s_dev,
                &x_dev,
                &idx_dev,
                &h_dev,
                top_k as u32,
                inter as u32,
                hidden as u32,
            )
            .unwrap();
            ops.moe_topk_down_accum_q4g64(
                &stream,
                &dn_q_dev,
                &dn_s_dev,
                &h_dev,
                &idx_dev,
                &tw_dev,
                &y_dev,
                top_k as u32,
                hidden as u32,
                inter as u32,
            )
            .unwrap();
            stream.synchronize().unwrap();

            let mut y_gpu = vec![0.0f32; hidden];
            y_dev.copy_to_slice(&mut y_gpu).unwrap();

            let mut y_cpu = vec![0.0f64; hidden];
            for slot in 0..top_k {
                let e = topk_idx[slot] as usize;
                let rw = topk_w[slot] as f64;
                let mut h_cpu = vec![0.0f64; inter];
                for (col, h_slot) in h_cpu.iter_mut().enumerate() {
                    let mut g = 0.0f64;
                    let mut u = 0.0f64;
                    let bg = (e * 2 * inter + col) * hidden;
                    let bu = (e * 2 * inter + col + inter) * hidden;
                    for k in 0..hidden {
                        let xv = x_host[k] as f64;
                        g += deq_gu[bg + k] as f64 * xv;
                        u += deq_gu[bu + k] as f64 * xv;
                    }
                    *h_slot = (g / (1.0 + (-g).exp())) * u;
                }
                for (row, y_slot) in y_cpu.iter_mut().enumerate() {
                    let mut acc = 0.0f64;
                    let bd = (e * hidden + row) * inter;
                    for (col, &hv) in h_cpu.iter().enumerate() {
                        acc += deq_dn[bd + col] as f64 * hv;
                    }
                    *y_slot += rw * acc;
                }
            }

            let mut max_abs_err = 0.0f32;
            let mut max_rel_err = 0.0f32;
            let mut max_mag = 0.0f32;
            for row in 0..hidden {
                let c = y_cpu[row] as f32;
                let g = y_gpu[row];
                let abs_e = (g - c).abs();
                let rel_e = abs_e / c.abs().max(1.0);
                max_abs_err = max_abs_err.max(abs_e);
                max_rel_err = max_rel_err.max(rel_e);
                max_mag = max_mag.max(c.abs());
            }
            println!(
                "[8060S MoE Q4_G64 Accuracy] max_mag={:.2} max_abs_err={:.6} max_rel_err={:.2e}",
                max_mag, max_abs_err, max_rel_err
            );
            assert!(
                max_rel_err < 1e-4,
                "Fused MoE Top-8 Q4_G64 max_rel_err={max_rel_err} (abs={max_abs_err}, mag={max_mag})"
            );

            // Quick GPU event timing over 100 iterations of a single Qwen4 MoE layer (8 experts active)
            let ev0 = rt.create_event().unwrap();
            let ev1 = rt.create_event().unwrap();
            let iters = 100;
            stream.record(&ev0).unwrap();
            for _ in 0..iters {
                ops.moe_topk_gate_up_swiglu_q4g64(
                    &stream,
                    &gu_q_dev,
                    &gu_s_dev,
                    &x_dev,
                    &idx_dev,
                    &h_dev,
                    top_k as u32,
                    inter as u32,
                    hidden as u32,
                )
                .unwrap();
                ops.moe_topk_down_accum_q4g64(
                    &stream,
                    &dn_q_dev,
                    &dn_s_dev,
                    &h_dev,
                    &idx_dev,
                    &tw_dev,
                    &y_dev,
                    top_k as u32,
                    hidden as u32,
                    inter as u32,
                )
                .unwrap();
            }
            stream.record(&ev1).unwrap();
            ev1.synchronize().unwrap();
            let avg_us = (ev0.elapsed_ms(&ev1).unwrap() as f64 * 1000.0) / iters as f64;
            // Bytes read per layer for 8 active experts: 8 * 3 * (2048 * 512) * 4.5 / 8 = 14.155 MB
            let bytes_per_layer = (top_k * 3 * hidden * inter) as f64 * (4.5 / 8.0);
            let eff_gbs = (bytes_per_layer / (avg_us * 1e-6)) / 1e9;
            println!(
                "[8060S MoE Q4_G64 Bench] 1 layer (top-8, 2048x512): {:.1} us | {:.1} GB/s | 40 layers = {:.2} ms",
                avg_us,
                eff_gbs,
                avg_us * 40.0 / 1000.0
            );
        }
    }

    #[test]
    fn verify_wmma_bf16_gemm_and_bench_tflops_on_gpu() {
        let rt = HipRuntime::init(0).unwrap();
        let ops = Qwen4Kernels::load(&rt).unwrap();
        let stream = rt.create_stream().unwrap();

        // Accuracy test: M=64, N=96, K=128
        {
            let (m, n, k) = (64usize, 96usize, 128usize);
            let a_bf16: Vec<u16> = (0..m * k).map(|i| f32_to_bf16(det_val(i + 3) * 0.5)).collect();
            let b_bf16: Vec<u16> = (0..n * k).map(|i| f32_to_bf16(det_val(i + 9) * 0.5)).collect();

            let a_dev = rt.alloc_device(a_bf16.len() * 2).unwrap();
            let b_dev = rt.alloc_device(b_bf16.len() * 2).unwrap();
            let c_dev = rt.alloc_device(m * n * 4).unwrap();
            a_dev.copy_from_slice(&a_bf16).unwrap();
            b_dev.copy_from_slice(&b_bf16).unwrap();

            ops.wmma_gemm_bf16_nt_f32(&stream, &a_dev, &b_dev, &c_dev, m as u32, n as u32, k as u32)
                .unwrap();
            stream.synchronize().unwrap();

            let mut c_gpu = vec![0.0f32; m * n];
            c_dev.copy_to_slice(&mut c_gpu).unwrap();

            let mut max_err = 0.0f32;
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0f64;
                    for kk in 0..k {
                        acc += bf16_to_f32(a_bf16[r * k + kk]) as f64
                            * bf16_to_f32(b_bf16[c * k + kk]) as f64;
                    }
                    max_err = max_err.max((c_gpu[r * n + c] - acc as f32).abs());
                }
            }
            assert!(max_err < 1e-3, "WMMA BF16 GEMM max_err={max_err}");
        }

        // Prefill TFLOPS benchmark: M=1024 tokens, N=2048, K=2048
        {
            let (m, n, k) = (1024usize, 2048usize, 2048usize);
            let a_dev = rt.alloc_device(m * k * 2).unwrap();
            let b_dev = rt.alloc_device(n * k * 2).unwrap();
            let c_dev = rt.alloc_device(m * n * 4).unwrap();
            a_dev.zero().unwrap();
            b_dev.zero().unwrap();

            // Warmup
            ops.wmma_gemm_bf16_nt_f32(&stream, &a_dev, &b_dev, &c_dev, m as u32, n as u32, k as u32)
                .unwrap();
            stream.synchronize().unwrap();

            let ev0 = rt.create_event().unwrap();
            let ev1 = rt.create_event().unwrap();
            let iters = 20;
            stream.record(&ev0).unwrap();
            for _ in 0..iters {
                ops.wmma_gemm_bf16_nt_f32(
                    &stream,
                    &a_dev,
                    &b_dev,
                    &c_dev,
                    m as u32,
                    n as u32,
                    k as u32,
                )
                .unwrap();
            }
            stream.record(&ev1).unwrap();
            ev1.synchronize().unwrap();

            let avg_ms = ev0.elapsed_ms(&ev1).unwrap() as f64 / iters as f64;
            let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
            let tflops = (flops / (avg_ms * 1e-3)) / 1e12;
            println!(
                "[8060S WMMA BF16 GEMM Bench] 1024x2048x2048: {:.3} ms | {:.2} TFLOPS",
                avg_ms, tflops
            );
        }
    }
}
