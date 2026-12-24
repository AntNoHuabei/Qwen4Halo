//! GPU 算子封装（`Qwen4Kernels`），按功能拆分为 6 个清晰子模块：
//! - `mod.rs`         — `.hsaco` 代码对象加载、`Qwen4Kernels` 句柄表与 BF16 标量转换
//! - `elementwise.rs` — RMSNorm、Hyper-Connections、SwiGLU、PLE、Router Top-K 与 Argmax
//! - `gemv.rs`        — Decode 专用 Batch-1 / Batch-2 GEMV、MoE Top-8 GEMV 与融合投影
//! - `prefill.rs`     — Batch-2048 原生 W4A8 INT8 WMMA、Grouped MoE 与四合一跨层 HC 融合
//! - `attention.rs`   — Gated DeltaNet、Conv1D、3D M-RoPE、BF16 KV GQA Decode 与 FlashAttention-2
//! - `vision.rs`      — 27 层 ViT 硬件 WMMA 视觉算子

#![allow(clippy::too_many_arguments)]

mod attention;
mod elementwise;
mod gemv;
mod prefill;
mod vision;
#[cfg(test)]
mod tests;

use qwen4_hip::{
    ELEMENTWISE_HSACO, FULL_ATTN_HSACO, GEMV_BATCH2_HSACO, GEMV_BF16_HSACO, GEMV_QUANT_HSACO,
    HC_MISC_HSACO, HipFunction, HipModule, HipRuntime, LINEAR_ATTN_HSACO, MOE_GEMV_BF16_HSACO,
    MROPE_HSACO, PREFILL_Q4_HSACO, PREFILL_WMMA_HSACO, Result, SPEC_ATTN2_HSACO, VISION_HSACO,
    WMMA_GEMM_BF16_HSACO,
};

/// GPU Top-K 预筛每行输出的候选对数量（32 Blocks × 16 = 512）。
pub const TOPK_CANDIDATES_PER_ROW: usize = 512;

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
    fn_topk_candidates: HipFunction,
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
    fn_moe_gate_up_swiglu_q8: HipFunction,
    fn_moe_down_accum_q8: HipFunction,
    fn_wmma_gemm_bf16: HipFunction,
    fn_mrope_interleaved: HipFunction,
    fn_causal_conv1d_step: HipFunction,
    fn_gated_deltanet_step: HipFunction,
    fn_gqa_decode_attn: HipFunction,
    fn_gqa_decode_attn_posptr: HipFunction,
    fn_kv_append_quant: HipFunction,
    fn_gqa_flash_decode_splitkv_b1: HipFunction,
    fn_gqa_flash_decode_splitkv_b2: HipFunction,
    fn_gqa_flash_decode_splitkv_b3: HipFunction,
    fn_gqa_flash_decode_splitkv_q8_b1: HipFunction,
    fn_gqa_flash_decode_splitkv_q8_b2: HipFunction,
    fn_gqa_flash_decode_splitkv_q8_b3: HipFunction,
    fn_gqa_flash_decode_splitkv_q4wht_b1: HipFunction,
    fn_gqa_flash_decode_splitkv_q4wht_b2: HipFunction,
    fn_gqa_flash_decode_splitkv_q4wht_b3: HipFunction,
    fn_gqa_flash_decode_reduce: HipFunction,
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
    fn_moe_gate_up_swiglu2_q8: HipFunction,
    fn_moe_down_accum2_q8: HipFunction,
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
    fn_moe_gate_up_swiglu_batch_q8: HipFunction,
    fn_moe_down_accum_batch_q8: HipFunction,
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
    fn_gqa_flash_attn_prefill_gqa8_wmma: HipFunction,
    fn_gqa_flash_attn_prefill_gqa8_quant_wmma: HipFunction,
    fn_gqa_flash_attn_prefill_gqa8_quant_splitkv_wmma: HipFunction,
    fn_hc_gated_mean_batch: HipFunction,
    fn_swiglu_mul_batch: HipFunction,
    fn_add_gated_residual_batch: HipFunction,
    fn_zero_f32: HipFunction,
    fn_f32_to_bf16_vec4: HipFunction,
    fn_dequant_q4g64_to_bf16: HipFunction,
    fn_quantize_f32_to_i8_per_row: HipFunction,
    fn_wmma_i8_gemm_q4g64: HipFunction,
    fn_wmma_i8_gemm_q8g32: HipFunction,
    fn_moe_grouped_gate_up_swiglu_i8_q4: HipFunction,
    fn_moe_grouped_down_accum_i8_q4: HipFunction,
    fn_moe_grouped_gate_up_swiglu_i8_q8: HipFunction,
    fn_moe_grouped_down_accum_i8_q8: HipFunction,
    fn_hc_norm_quant_inject_batch: HipFunction,
    fn_wmma_i8_hc_up_gated_mean_q4: HipFunction,
    fn_wmma_i8_hc_up_gated_mean_q8: HipFunction,
    fn_hc_down_inject_q8: HipFunction,
    fn_hc_up_gated_mean_q8: HipFunction,
    fn_lin_in_proj_qkvzab_q8: HipFunction,
    fn_full_qkv_proj_q8: HipFunction,
    fn_shared_gate_up_swiglu_q8: HipFunction,
    fn_shared_down_add_gated_q8: HipFunction,
    fn_hc_down_inject2_q8: HipFunction,
    fn_hc_up_gated_mean2_q8: HipFunction,
    fn_lin_in_proj_qkvzab2_q8: HipFunction,
    fn_full_qkv_proj2_q8: HipFunction,
    fn_shared_gate_up_swiglu2_q8: HipFunction,
    fn_shared_down_add_gated2_q8: HipFunction,
    fn_hc_down_inject_batch_q8: HipFunction,
    fn_hc_up_gated_mean_batch_q8: HipFunction,
    fn_lin_in_proj_qkvzab_batch_q8: HipFunction,
    fn_full_qkv_proj_batch_q8: HipFunction,
    fn_shared_gate_up_swiglu_batch_q8: HipFunction,
    fn_shared_down_add_gated_batch_q8: HipFunction,
    fn_moe_dedup_small_batch: HipFunction,
    fn_moe_dedup_gate_up_swiglu_q8: HipFunction,
    fn_moe_dedup_down_accum_q8: HipFunction,
    fn_gemv3_q8g32: HipFunction,
    fn_gemv3_q8g32_splitk4: HipFunction,
    fn_hc_down_inject3_q8: HipFunction,
    fn_hc_up_gated_mean3_q8: HipFunction,
    fn_lin_in_proj_qkvzab3_q8: HipFunction,
    fn_full_qkv_proj3_q8: HipFunction,
    fn_shared_gate_up_swiglu3_q8: HipFunction,
    fn_shared_down_add_gated3_q8: HipFunction,
    // VerifyN (B <= 6) Pre-Step Snapshot + Replay + MoE-Dedup B6 kernels
    fn_gated_deltanet_rmsnorm_stepn_spec: HipFunction,
    fn_gated_deltanet_state_replay: HipFunction,
    fn_causal_conv1d_stepn_spec: HipFunction,
    fn_causal_conv1d_state_replay: HipFunction,
    fn_dilated_conv1d_stepn_spec: HipFunction,
    fn_dilated_conv1d_state_replay: HipFunction,
    fn_moe_dedup_b6_small_batch: HipFunction,
    fn_moe_dedup_b6_gate_up_swiglu_q8: HipFunction,
    fn_moe_dedup_b6_down_accum_q8: HipFunction,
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
        let fn_topk_candidates = mod_hc_misc.get_function("topk_candidates_f32")?;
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
        let fn_moe_gate_up_swiglu_q8 =
            mod_gemv_quant.get_function("moe_topk_gate_up_swiglu_q8g32")?;
        let fn_moe_down_accum_q8 = mod_gemv_quant.get_function("moe_topk_down_accum_q8g32")?;
        let fn_wmma_gemm_bf16 = mod_wmma_gemm.get_function("wmma_gemm_bf16_nt_f32")?;
        let fn_mrope_interleaved = mod_mrope.get_function("mrope_interleaved_f32")?;
        let fn_causal_conv1d_step = mod_linear_attn.get_function("causal_conv1d_step_f32_bf16w")?;
        let fn_gated_deltanet_step = mod_linear_attn.get_function("gated_deltanet_step_f32")?;
        let fn_gqa_decode_attn = mod_full_attn.get_function("gqa_decode_attn_f32")?;
        let fn_gqa_decode_attn_posptr =
            mod_full_attn.get_function("gqa_decode_attn_posptr_f32")?;
        let fn_kv_append_quant = mod_full_attn.get_function("kv_cache_append_quant_f32")?;
        let fn_gqa_flash_decode_splitkv_b1 =
            mod_full_attn.get_function("gqa_flash_decode_splitkv_b1_f32")?;
        let fn_gqa_flash_decode_splitkv_b2 =
            mod_full_attn.get_function("gqa_flash_decode_splitkv_b2_f32")?;
        let fn_gqa_flash_decode_splitkv_b3 =
            mod_full_attn.get_function("gqa_flash_decode_splitkv_b3_f32")?;
        let fn_gqa_flash_decode_splitkv_q8_b1 =
            mod_full_attn.get_function("gqa_flash_decode_splitkv_q8_b1_f32")?;
        let fn_gqa_flash_decode_splitkv_q8_b2 =
            mod_full_attn.get_function("gqa_flash_decode_splitkv_q8_b2_f32")?;
        let fn_gqa_flash_decode_splitkv_q8_b3 =
            mod_full_attn.get_function("gqa_flash_decode_splitkv_q8_b3_f32")?;
        let fn_gqa_flash_decode_splitkv_q4wht_b1 =
            mod_full_attn.get_function("gqa_flash_decode_splitkv_q4wht_b1_f32")?;
        let fn_gqa_flash_decode_splitkv_q4wht_b2 =
            mod_full_attn.get_function("gqa_flash_decode_splitkv_q4wht_b2_f32")?;
        let fn_gqa_flash_decode_splitkv_q4wht_b3 =
            mod_full_attn.get_function("gqa_flash_decode_splitkv_q4wht_b3_f32")?;
        let fn_gqa_flash_decode_reduce =
            mod_full_attn.get_function("gqa_flash_decode_reduce_f32")?;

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
        let fn_gqa_flash_attn_prefill_gqa8_wmma =
            mod_prefill_wmma.get_function("gqa_flash_attn_prefill_gqa8_wmma_f32")?;
        let fn_gqa_flash_attn_prefill_gqa8_quant_wmma =
            mod_prefill_wmma.get_function("gqa_flash_attn_prefill_gqa8_quant_wmma_f32")?;
        let fn_gqa_flash_attn_prefill_gqa8_quant_splitkv_wmma = mod_prefill_wmma
            .get_function("gqa_flash_attn_prefill_gqa8_quant_splitkv_wmma_f32")?;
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
        let fn_moe_gate_up_swiglu2_q8 =
            mod_gemv_batch2.get_function("moe_topk_gate_up_swiglu2_q8g32")?;
        let fn_moe_down_accum2_q8 =
            mod_gemv_batch2.get_function("moe_topk_down_accum2_q8g32")?;
        let fn_moe_gate_up_swiglu_batch_q8 =
            mod_prefill_q4.get_function("moe_topk_gate_up_swiglu_batch_q8g32")?;
        let fn_moe_down_accum_batch_q8 =
            mod_prefill_q4.get_function("moe_topk_down_accum_batch_q8g32")?;
        let fn_wmma_i8_gemm_q8g32 =
            mod_prefill_wmma.get_function("wmma_i8_gemm_q8g32_f32")?;
        let fn_moe_grouped_gate_up_swiglu_i8_q8 =
            mod_prefill_wmma.get_function("moe_grouped_gate_up_swiglu_i8_q8g32")?;
        let fn_moe_grouped_down_accum_i8_q8 =
            mod_prefill_wmma.get_function("moe_grouped_down_accum_i8_q8g32")?;
        let fn_wmma_i8_hc_up_gated_mean_q8 =
            mod_prefill_wmma.get_function("wmma_i8_hc_up_gated_mean_q8g32")?;
        let fn_hc_down_inject_q8 = mod_gemv_quant.get_function("hc_down_inject_q8g32_f32")?;
        let fn_hc_up_gated_mean_q8 = mod_gemv_quant.get_function("hc_up_gated_mean_q8g32_f32")?;
        let fn_lin_in_proj_qkvzab_q8 =
            mod_gemv_quant.get_function("lin_in_proj_qkvzab_q8g32_f32")?;
        let fn_full_qkv_proj_q8 = mod_gemv_quant.get_function("full_qkv_proj_q8g32_f32")?;
        let fn_shared_gate_up_swiglu_q8 =
            mod_gemv_quant.get_function("shared_gate_up_swiglu_q8g32_f32")?;
        let fn_shared_down_add_gated_q8 =
            mod_gemv_quant.get_function("shared_down_add_gated_q8g32_f32")?;
        let fn_hc_down_inject2_q8 = mod_gemv_batch2.get_function("hc_down_inject2_q8g32_f32")?;
        let fn_hc_up_gated_mean2_q8 =
            mod_gemv_batch2.get_function("hc_up_gated_mean2_q8g32_f32")?;
        let fn_lin_in_proj_qkvzab2_q8 =
            mod_gemv_batch2.get_function("lin_in_proj_qkvzab2_q8g32_f32")?;
        let fn_full_qkv_proj2_q8 = mod_gemv_batch2.get_function("full_qkv_proj2_q8g32_f32")?;
        let fn_shared_gate_up_swiglu2_q8 =
            mod_gemv_batch2.get_function("shared_gate_up_swiglu2_q8g32_f32")?;
        let fn_shared_down_add_gated2_q8 =
            mod_gemv_batch2.get_function("shared_down_add_gated2_q8g32_f32")?;
        let fn_hc_down_inject_batch_q8 =
            mod_prefill_q4.get_function("hc_down_inject_batch_q8g32_f32")?;
        let fn_hc_up_gated_mean_batch_q8 =
            mod_prefill_q4.get_function("hc_up_gated_mean_batch_q8g32_f32")?;
        let fn_lin_in_proj_qkvzab_batch_q8 =
            mod_prefill_q4.get_function("lin_in_proj_qkvzab_batch_q8g32_f32")?;
        let fn_full_qkv_proj_batch_q8 =
            mod_prefill_q4.get_function("full_qkv_proj_batch_q8g32_f32")?;
        let fn_shared_gate_up_swiglu_batch_q8 =
            mod_prefill_q4.get_function("shared_gate_up_swiglu_batch_q8g32_f32")?;
        let fn_shared_down_add_gated_batch_q8 =
            mod_prefill_q4.get_function("shared_down_add_gated_batch_q8g32_f32")?;
        let fn_moe_dedup_small_batch = mod_prefill_q4.get_function("moe_dedup_small_batch")?;
        let fn_moe_dedup_gate_up_swiglu_q8 =
            mod_prefill_q4.get_function("moe_dedup_gate_up_swiglu_q8g32")?;
        let fn_moe_dedup_down_accum_q8 =
            mod_prefill_q4.get_function("moe_dedup_down_accum_q8g32")?;
        let fn_gemv3_q8g32 = mod_prefill_q4.get_function("gemv3_q8g32_f32")?;
        let fn_gemv3_q8g32_splitk4 = mod_prefill_q4.get_function("gemv3_q8g32_splitk4_f32")?;
        let fn_hc_down_inject3_q8 = mod_prefill_q4.get_function("hc_down_inject3_q8g32_f32")?;
        let fn_hc_up_gated_mean3_q8 = mod_prefill_q4.get_function("hc_up_gated_mean3_q8g32_f32")?;
        let fn_lin_in_proj_qkvzab3_q8 =
            mod_prefill_q4.get_function("lin_in_proj_qkvzab3_q8g32_f32")?;
        let fn_full_qkv_proj3_q8 = mod_prefill_q4.get_function("full_qkv_proj3_q8g32_f32")?;
        let fn_shared_gate_up_swiglu3_q8 =
            mod_prefill_q4.get_function("shared_gate_up_swiglu3_q8g32_f32")?;
        let fn_shared_down_add_gated3_q8 =
            mod_prefill_q4.get_function("shared_down_add_gated3_q8g32_f32")?;
        let fn_gated_deltanet_rmsnorm_stepn_spec =
            mod_spec_attn2.get_function("gated_deltanet_rmsnorm_stepn_spec_f32")?;
        let fn_gated_deltanet_state_replay =
            mod_spec_attn2.get_function("gated_deltanet_state_replay_f32")?;
        let fn_causal_conv1d_stepn_spec =
            mod_spec_attn2.get_function("causal_conv1d_stepn_spec_f32_bf16w")?;
        let fn_causal_conv1d_state_replay =
            mod_spec_attn2.get_function("causal_conv1d_state_replay_f32")?;
        let fn_dilated_conv1d_stepn_spec =
            mod_spec_attn2.get_function("dilated_conv1d_stepn_spec_f32_bf16w")?;
        let fn_dilated_conv1d_state_replay =
            mod_spec_attn2.get_function("dilated_conv1d_state_replay_f32")?;
        let fn_moe_dedup_b6_small_batch =
            mod_prefill_q4.get_function("moe_dedup_b6_small_batch")?;
        let fn_moe_dedup_b6_gate_up_swiglu_q8 =
            mod_prefill_q4.get_function("moe_dedup_b6_gate_up_swiglu_q8g32")?;
        let fn_moe_dedup_b6_down_accum_q8 =
            mod_prefill_q4.get_function("moe_dedup_b6_down_accum_q8g32")?;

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
            fn_topk_candidates,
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
            fn_moe_gate_up_swiglu_q8,
            fn_moe_down_accum_q8,
            fn_wmma_gemm_bf16,
            fn_mrope_interleaved,
            fn_causal_conv1d_step,
            fn_gated_deltanet_step,
            fn_gqa_decode_attn,
            fn_gqa_decode_attn_posptr,
            fn_kv_append_quant,
            fn_gqa_flash_decode_splitkv_b1,
            fn_gqa_flash_decode_splitkv_b2,
            fn_gqa_flash_decode_splitkv_b3,
            fn_gqa_flash_decode_splitkv_q8_b1,
            fn_gqa_flash_decode_splitkv_q8_b2,
            fn_gqa_flash_decode_splitkv_q8_b3,
            fn_gqa_flash_decode_splitkv_q4wht_b1,
            fn_gqa_flash_decode_splitkv_q4wht_b2,
            fn_gqa_flash_decode_splitkv_q4wht_b3,
            fn_gqa_flash_decode_reduce,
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
            fn_moe_gate_up_swiglu2_q8,
            fn_moe_down_accum2_q8,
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
            fn_moe_gate_up_swiglu_batch_q8,
            fn_moe_down_accum_batch_q8,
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
            fn_gqa_flash_attn_prefill_gqa8_wmma,
            fn_gqa_flash_attn_prefill_gqa8_quant_wmma,
            fn_gqa_flash_attn_prefill_gqa8_quant_splitkv_wmma,
            fn_hc_gated_mean_batch,
            fn_swiglu_mul_batch,
            fn_add_gated_residual_batch,
            fn_zero_f32,
            fn_f32_to_bf16_vec4,
            fn_dequant_q4g64_to_bf16,
            fn_quantize_f32_to_i8_per_row,
            fn_wmma_i8_gemm_q4g64,
            fn_wmma_i8_gemm_q8g32,
            fn_moe_grouped_gate_up_swiglu_i8_q4,
            fn_moe_grouped_down_accum_i8_q4,
            fn_moe_grouped_gate_up_swiglu_i8_q8,
            fn_moe_grouped_down_accum_i8_q8,
            fn_hc_norm_quant_inject_batch,
            fn_wmma_i8_hc_up_gated_mean_q4,
            fn_wmma_i8_hc_up_gated_mean_q8,
            fn_hc_down_inject_q8,
            fn_hc_up_gated_mean_q8,
            fn_lin_in_proj_qkvzab_q8,
            fn_full_qkv_proj_q8,
            fn_shared_gate_up_swiglu_q8,
            fn_shared_down_add_gated_q8,
            fn_hc_down_inject2_q8,
            fn_hc_up_gated_mean2_q8,
            fn_lin_in_proj_qkvzab2_q8,
            fn_full_qkv_proj2_q8,
            fn_shared_gate_up_swiglu2_q8,
            fn_shared_down_add_gated2_q8,
            fn_hc_down_inject_batch_q8,
            fn_hc_up_gated_mean_batch_q8,
            fn_lin_in_proj_qkvzab_batch_q8,
            fn_full_qkv_proj_batch_q8,
            fn_shared_gate_up_swiglu_batch_q8,
            fn_shared_down_add_gated_batch_q8,
            fn_moe_dedup_small_batch,
            fn_moe_dedup_gate_up_swiglu_q8,
            fn_moe_dedup_down_accum_q8,
            fn_gemv3_q8g32,
            fn_gemv3_q8g32_splitk4,
            fn_hc_down_inject3_q8,
            fn_hc_up_gated_mean3_q8,
            fn_lin_in_proj_qkvzab3_q8,
            fn_full_qkv_proj3_q8,
            fn_shared_gate_up_swiglu3_q8,
            fn_shared_down_add_gated3_q8,
            fn_gated_deltanet_rmsnorm_stepn_spec,
            fn_gated_deltanet_state_replay,
            fn_causal_conv1d_stepn_spec,
            fn_causal_conv1d_state_replay,
            fn_dilated_conv1d_stepn_spec,
            fn_dilated_conv1d_state_replay,
            fn_moe_dedup_b6_small_batch,
            fn_moe_dedup_b6_gate_up_swiglu_q8,
            fn_moe_dedup_b6_down_accum_q8,
        })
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

