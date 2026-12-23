//! Batch-1 单 token 解码引擎、全图 HIP Graph 捕获（40 层 + LM Head + Argmax 一次下发）
//! 以及逐组件 GPU 耗时剖析（`DecodeProfile`）。

use anyhow::Result;
use qwen4_hip::DeviceBuffer;

use super::Qwen4Model;
use super::weights::{GpuAttnWeights, GpuHyperConnection, GpuLinear, GpuMoeExperts, GpuMoeWeights};

impl Qwen4Model {
    pub(super) fn run_hc_pre(&self, hc: &GpuHyperConnection) -> Result<()> {
        self.run_hc_pre_on(hc, &self.hc_streams)
    }

    pub(super) fn run_hc_pre_on(&self, hc: &GpuHyperConnection, streams: &DeviceBuffer) -> Result<()> {
        let tc = &self.config.text_config;
        let eps = tc.rms_norm_eps as f32;
        self.ops.rmsnorm_grouped_f32_bf16w(
            &self.stream,
            streams,
            &hc.hc_norm,
            &self.hc_normed,
            tc.hc_count as u32,
            tc.hidden_size as u32,
            true,
            eps,
            1.0,
        )?;
        let mut ran_inject = false;
        match (&hc.down, &hc.block_inject) {
            (
                GpuLinear::Q4G64 {
                    qs: dq,
                    scales: ds,
                    m: md,
                    k,
                },
                Some(GpuLinear::Bf16 { w: wi, m: mi, .. }),
            ) => {
                self.ops.hc_down_inject_q4g64_f32(
                    &self.stream,
                    dq,
                    ds,
                    wi,
                    ds,
                    &self.hc_normed,
                    &self.hc_lowrank,
                    &self.hc_inj_logits,
                    *md,
                    *mi,
                    *k,
                    1.0 / (tc.hc_count as f32),
                )?;
                ran_inject = true;
            }
            (
                GpuLinear::Q8G32 {
                    qs: dq,
                    scales: ds,
                    m: md,
                    k,
                },
                Some(GpuLinear::Bf16 { w: wi, m: mi, .. }),
            ) => {
                self.ops.hc_down_inject_q8g32_f32(
                    &self.stream,
                    dq,
                    ds,
                    wi,
                    &self.hc_normed,
                    &self.hc_lowrank,
                    &self.hc_inj_logits,
                    *md,
                    *mi,
                    *k,
                    1.0 / (tc.hc_count as f32),
                )?;
                ran_inject = true;
            }
            (GpuLinear::Q4G64 { qs, scales, m, k }, _) => {
                self.ops.gemv_q4g64_silu_scale_f32(
                    &self.stream,
                    qs,
                    scales,
                    &self.hc_normed,
                    &self.hc_lowrank,
                    *m,
                    *k,
                    1.0 / (tc.hc_count as f32),
                )?;
            }
            _ => {
                hc.down
                    .matvec(&self.ops, &self.stream, &self.hc_normed, &self.hc_lowrank)?;
                self.ops.silu_div_inplace_f32(
                    &self.stream,
                    &self.hc_lowrank,
                    1.0 / (tc.hc_count as f32),
                    tc.hc_lowrank as u32,
                )?;
            }
        }
        match &hc.up {
            GpuLinear::Q4G64 { qs, scales, .. } => {
                self.ops.hc_up_gated_mean_q4g64_f32(
                    &self.stream,
                    qs,
                    scales,
                    &self.hc_lowrank,
                    &self.hc_normed,
                    &self.block_in,
                    tc.hc_count as u32,
                    tc.hidden_size as u32,
                    tc.hc_lowrank as u32,
                )?;
            }
            GpuLinear::Q8G32 { qs, scales, .. } => {
                self.ops.hc_up_gated_mean_q8g32_f32(
                    &self.stream,
                    qs,
                    scales,
                    &self.hc_lowrank,
                    &self.hc_normed,
                    &self.block_in,
                    tc.hc_count as u32,
                    tc.hidden_size as u32,
                    tc.hc_lowrank as u32,
                )?;
            }
            _ => {
                hc.up
                    .matvec(&self.ops, &self.stream, &self.hc_lowrank, &self.hc_up_logits)?;
                self.ops.hc_gated_mean_f32(
                    &self.stream,
                    &self.hc_normed,
                    &self.hc_up_logits,
                    &self.block_in,
                    tc.hc_count as u32,
                    tc.hidden_size as u32,
                )?;
            }
        }
        if !ran_inject
            && let Some(ref inj) = hc.block_inject
        {
            inj.matvec(&self.ops, &self.stream, &self.hc_normed, &self.hc_inj_logits)?;
        }
        Ok(())
    }

    pub(super) fn run_shared_expert(&self, mlp: &GpuMoeWeights) -> Result<()> {
        let tc = &self.config.text_config;
        let hidden = tc.hidden_size as u32;
        let inter = tc.shared_expert_intermediate_size as u32;

        if let (
            GpuLinear::Q4G64 {
                qs: gq, scales: gs, ..
            },
            GpuLinear::Q4G64 {
                qs: uq, scales: us, ..
            },
            GpuLinear::Q4G64 {
                qs: dq, scales: ds, ..
            },
        ) = (&mlp.shared_gate, &mlp.shared_up, &mlp.shared_down)
        {
            self.ops.shared_gate_up_swiglu_q4g64_f32(
                &self.stream,
                gq,
                gs,
                uq,
                us,
                &self.block_in,
                &self.shared_act_buf,
                inter,
                hidden,
            )?;
            mlp.shared_expert_gate.matvec(
                &self.ops,
                &self.stream,
                &self.block_in,
                &self.shared_scalar,
            )?;
            self.ops.shared_down_add_gated_q4g64_f32(
                &self.stream,
                dq,
                ds,
                &self.shared_act_buf,
                &self.shared_scalar,
                &self.block_out,
                hidden,
                inter,
            )?;
        } else if let (
            GpuLinear::Q8G32 {
                qs: gq, scales: gs, ..
            },
            GpuLinear::Q8G32 {
                qs: uq, scales: us, ..
            },
            GpuLinear::Q8G32 {
                qs: dq, scales: ds, ..
            },
        ) = (&mlp.shared_gate, &mlp.shared_up, &mlp.shared_down)
        {
            self.ops.shared_gate_up_swiglu_q8g32_f32(
                &self.stream,
                gq,
                gs,
                uq,
                us,
                &self.block_in,
                &self.shared_act_buf,
                inter,
                hidden,
            )?;
            mlp.shared_expert_gate.matvec(
                &self.ops,
                &self.stream,
                &self.block_in,
                &self.shared_scalar,
            )?;
            self.ops.shared_down_add_gated_q8g32_f32(
                &self.stream,
                dq,
                ds,
                &self.shared_act_buf,
                &self.shared_scalar,
                &self.block_out,
                hidden,
                inter,
            )?;
        } else {
            mlp.shared_gate
                .matvec(&self.ops, &self.stream, &self.block_in, &self.shared_gate_buf)?;
            mlp.shared_up
                .matvec(&self.ops, &self.stream, &self.block_in, &self.shared_up_buf)?;
            self.ops.swiglu_split_f32(
                &self.stream,
                &self.shared_gate_buf,
                &self.shared_up_buf,
                &self.shared_act_buf,
                inter,
            )?;
            mlp.shared_down
                .matvec(&self.ops, &self.stream, &self.shared_act_buf, &self.shared_out_buf)?;
            mlp.shared_expert_gate.matvec(
                &self.ops,
                &self.stream,
                &self.block_in,
                &self.shared_scalar,
            )?;
            self.ops.add_sigmoid_scalar_gated_f32(
                &self.stream,
                &self.block_out,
                &self.shared_out_buf,
                &self.shared_scalar,
                hidden,
            )?;
        }
        Ok(())
    }

    /// Enqueues the entire 40-layer forward pass onto `self.stream` using only fixed device pointers
    /// (safe for HIP Graph capture and replay!).
    fn enqueue_forward_kernels(
        &self,
        has_ple_layer: Option<usize>,
        compute_logits: bool,
        run_argmax: bool,
        lookup_embed: bool,
    ) -> Result<()> {
        let tc = &self.config.text_config;
        let hidden = tc.hidden_size as u32;
        let hc_count = tc.hc_count as u32;
        let eps = tc.rms_norm_eps as f32;

        // 1. Token embedding lookup (or use pre-uploaded visual embedding in `block_in`) -> repeat across 4 HC streams
        if lookup_embed {
            self.ops.embed_lookup_bf16_to_f32(
                &self.stream,
                &self.embed_tokens,
                &self.token_id_dev,
                &self.block_in,
                1,
                hidden,
            )?;
        }
        self.ops.repeat_streams_f32(
            &self.stream,
            &self.block_in,
            &self.hc_streams,
            hc_count,
            hidden,
        )?;

        // 2. 40 Decoder layers
        let num_layers = self.layers.len();
        for layer_idx in 0..num_layers {
            if has_ple_layer == Some(layer_idx) {
                let ple = self.layers[layer_idx].ple.as_ref().unwrap();
                ple.key_proj
                    .matvec(&self.ops, &self.stream, &self.ple_embed, &self.ple_key)?;
                ple.value_proj
                    .matvec(&self.ops, &self.stream, &self.ple_embed, &self.ple_val)?;
                self.ops.rmsnorm_grouped_f32_bf16w(
                    &self.stream,
                    &self.ple_key,
                    &ple.norm_key,
                    &self.ple_key_norm,
                    hc_count,
                    hidden,
                    true,
                    eps,
                    1.0,
                )?;
                self.ops.rmsnorm_grouped_f32_bf16w(
                    &self.stream,
                    &self.hc_streams,
                    &ple.norm_query,
                    &self.ple_query_norm,
                    hc_count,
                    hidden,
                    true,
                    eps,
                    1.0,
                )?;
                self.ops.ple_gated_value_f32(
                    &self.stream,
                    &self.ple_key_norm,
                    &self.ple_query_norm,
                    &self.ple_val,
                    &self.ple_gated,
                    hc_count,
                    hidden,
                )?;
                self.ops.rmsnorm_grouped_f32_bf16w(
                    &self.stream,
                    &self.ple_gated,
                    &ple.norm_conv,
                    &self.ple_gated_norm,
                    hc_count,
                    hidden,
                    true,
                    eps,
                    1.0,
                )?;
                self.ops.dilated_conv1d_step_f32_bf16w(
                    &self.stream,
                    &self.ple_gated_norm,
                    &ple.conv_state,
                    &ple.conv1d,
                    &self.ple_conv_out,
                    hc_count * hidden,
                    tc.ple_conv_kernel_size as u32,
                    tc.ngram_size as u32,
                )?;
                self.ops.vec_axpy_f32(
                    &self.stream,
                    &self.hc_streams,
                    &self.ple_gated,
                    1.0,
                    hc_count * hidden,
                )?;
                self.ops.vec_axpy_f32(
                    &self.stream,
                    &self.hc_streams,
                    &self.ple_conv_out,
                    1.0,
                    hc_count * hidden,
                )?;
            }

            self.run_hc_pre(&self.layers[layer_idx].attn_hc)?;

            match &self.layers[layer_idx].attn {
                GpuAttnWeights::Linear { pool_idx, w } => {
                    let conv_ch = (tc.linear_num_key_heads * tc.linear_key_head_dim * 2
                        + tc.linear_num_value_heads * tc.linear_value_head_dim)
                        as u32;
                    if let (
                        GpuLinear::Q4G64 { qs: qq, scales: qs, m: mq, k },
                        GpuLinear::Q4G64 { qs: zq, scales: zs, m: mz, .. },
                        GpuLinear::Q4G64 { qs: aq, scales: as_, m: ma, .. },
                        GpuLinear::Q4G64 { qs: bq, scales: bs, m: mb, .. },
                    ) = (&w.in_proj_qkv, &w.in_proj_z, &w.in_proj_a, &w.in_proj_b)
                    {
                        self.ops.lin_in_proj_qkvzab_q4g64_f32(
                            &self.stream,
                            qq, qs, zq, zs, aq, as_, bq, bs,
                            &self.block_in,
                            &self.lin_qkv, &self.lin_z, &self.lin_a, &self.lin_b,
                            *mq, *mz, *ma, *mb, *k,
                        )?;
                    } else if let (
                        GpuLinear::Q8G32 { qs: qq, scales: qs, m: mq, k },
                        GpuLinear::Q8G32 { qs: zq, scales: zs, m: mz, .. },
                        GpuLinear::Q8G32 { qs: aq, scales: as_, m: ma, .. },
                        GpuLinear::Q8G32 { qs: bq, scales: bs, m: mb, .. },
                    ) = (&w.in_proj_qkv, &w.in_proj_z, &w.in_proj_a, &w.in_proj_b)
                    {
                        self.ops.lin_in_proj_qkvzab_q8g32_f32(
                            &self.stream,
                            qq, qs, zq, zs, aq, as_, bq, bs,
                            &self.block_in,
                            &self.lin_qkv, &self.lin_z, &self.lin_a, &self.lin_b,
                            *mq, *mz, *ma, *mb, *k,
                        )?;
                    } else {
                        w.in_proj_qkv
                            .matvec(&self.ops, &self.stream, &self.block_in, &self.lin_qkv)?;
                        w.in_proj_z
                            .matvec(&self.ops, &self.stream, &self.block_in, &self.lin_z)?;
                        w.in_proj_a
                            .matvec(&self.ops, &self.stream, &self.block_in, &self.lin_a)?;
                        w.in_proj_b
                            .matvec(&self.ops, &self.stream, &self.block_in, &self.lin_b)?;
                    }

                    self.ops.causal_conv1d_step_f32_bf16w(
                        &self.stream,
                        &self.lin_qkv,
                        &self.linear_states.conv_states[*pool_idx],
                        &w.conv1d,
                        &self.lin_conv_out,
                        conv_ch,
                        tc.linear_conv_kernel_dim as u32,
                        true,
                    )?;
                    self.ops.deltanet_decay_beta_f32(
                        &self.stream,
                        &self.lin_a,
                        &self.lin_b,
                        &w.a_log,
                        &w.dt_bias,
                        &self.lin_decay,
                        &self.lin_beta,
                        tc.linear_num_value_heads as u32,
                    )?;
                    if tc.linear_key_head_dim == 128 && tc.linear_value_head_dim == 128 {
                        self.ops.gated_deltanet_rmsnorm_step_f32(
                            &self.stream,
                            &self.lin_conv_out,
                            &self.lin_decay,
                            &self.lin_beta,
                            &self.lin_z,
                            &w.norm,
                            &self.linear_states.ssm_states[*pool_idx],
                            &self.lin_norm_out,
                            tc.linear_num_key_heads as u32,
                            tc.linear_num_value_heads as u32,
                            eps,
                        )?;
                    } else {
                        self.ops.gated_deltanet_step_packed_qkv_f32(
                            &self.stream,
                            &self.lin_conv_out,
                            &self.lin_decay,
                            &self.lin_beta,
                            &self.linear_states.ssm_states[*pool_idx],
                            &self.lin_attn_out,
                            tc.linear_num_key_heads as u32,
                            tc.linear_num_value_heads as u32,
                            tc.linear_key_head_dim as u32,
                            tc.linear_value_head_dim as u32,
                            true,
                            eps,
                        )?;
                        self.ops.rmsnorm_gated_sigmoid_f32_bf16w(
                            &self.stream,
                            &self.lin_attn_out,
                            &self.lin_z,
                            &w.norm,
                            &self.lin_norm_out,
                            tc.linear_num_value_heads as u32,
                            tc.linear_value_head_dim as u32,
                            eps,
                        )?;
                    }
                    w.out_proj
                        .matvec(&self.ops, &self.stream, &self.lin_norm_out, &self.block_out)?;
                }
                GpuAttnWeights::Full { pool_idx, w } => {
                    let nqh = tc.num_attention_heads as u32;
                    let nkvh = tc.num_key_value_heads as u32;
                    let hd = tc.head_dim as u32;
                    let rot_dim = ((tc.head_dim as f64) * tc.partial_rotary_factor).round() as u32;
                    let theta = tc.rope_parameters.rope_theta as f32;

                    if let (
                        GpuLinear::Q8G32 { qs: qq, scales: qs, m: mq, k },
                        GpuLinear::Q8G32 { qs: kq, scales: ks, m: mk, .. },
                        GpuLinear::Q8G32 { qs: vq, scales: vs, m: mv, .. },
                    ) = (&w.q_proj, &w.k_proj, &w.v_proj)
                    {
                        self.ops.full_qkv_proj_q8g32_f32(
                            &self.stream,
                            qq, qs, kq, ks, vq, vs,
                            &self.block_in,
                            &self.full_q_and_gate, &self.full_k, &self.full_v,
                            *mq, *mk, *mv, *k,
                        )?;
                        self.ops.split_q_gate_f32(
                            &self.stream,
                            &self.full_q_and_gate,
                            &self.full_q,
                            &self.full_gate,
                            nqh,
                            hd,
                        )?;
                    } else {
                        w.q_proj
                            .matvec(&self.ops, &self.stream, &self.block_in, &self.full_q_and_gate)?;
                        self.ops.split_q_gate_f32(
                            &self.stream,
                            &self.full_q_and_gate,
                            &self.full_q,
                            &self.full_gate,
                            nqh,
                            hd,
                        )?;
                        w.k_proj
                            .matvec(&self.ops, &self.stream, &self.block_in, &self.full_k)?;
                        w.v_proj
                            .matvec(&self.ops, &self.stream, &self.block_in, &self.full_v)?;
                    }

                    self.ops.rmsnorm_grouped_f32_bf16w(
                        &self.stream,
                        &self.full_q,
                        &w.q_norm,
                        &self.full_q,
                        nqh,
                        hd,
                        false,
                        eps,
                        1.0,
                    )?;
                    self.ops.rmsnorm_grouped_f32_bf16w(
                        &self.stream,
                        &self.full_k,
                        &w.k_norm,
                        &self.full_k,
                        nkvh,
                        hd,
                        false,
                        eps,
                        1.0,
                    )?;

                    self.ops.mrope_interleaved_f32(
                        &self.stream,
                        &self.full_q,
                        &self.rope_pos_t_dev,
                        &self.rope_pos_h_dev,
                        &self.rope_pos_w_dev,
                        1,
                        nqh,
                        hd,
                        rot_dim,
                        tc.rope_parameters.mrope_section[1] as u32,
                        tc.rope_parameters.mrope_section[2] as u32,
                        theta,
                    )?;
                    self.ops.mrope_interleaved_f32(
                        &self.stream,
                        &self.full_k,
                        &self.rope_pos_t_dev,
                        &self.rope_pos_h_dev,
                        &self.rope_pos_w_dev,
                        1,
                        nkvh,
                        hd,
                        rot_dim,
                        tc.rope_parameters.mrope_section[1] as u32,
                        tc.rope_parameters.mrope_section[2] as u32,
                        theta,
                    )?;

                    // HIP-Graph friendly posptr KV append & GQA attention (BF16 / Q8 / Q4WHT)
                    self.append_kv_layer(
                        *pool_idx,
                        &self.full_k,
                        &self.full_v,
                        Some(&self.pos_dev),
                        0,
                        1,
                    )?;
                    self.flash_decode_layer(
                        *pool_idx,
                        &self.full_q,
                        &self.full_attn_out,
                        Some(&self.pos_dev),
                        0,
                        1,
                    )?;
                    self.ops.mul_sigmoid_inplace_f32(
                        &self.stream,
                        &self.full_attn_out,
                        &self.full_gate,
                        nqh * hd,
                    )?;
                    w.o_proj
                        .matvec(&self.ops, &self.stream, &self.full_attn_out, &self.block_out)?;
                }
            }

            self.ops.hc_broadcast_inject_f32(
                &self.stream,
                &self.hc_streams,
                &self.block_out,
                &self.hc_inj_logits,
                hc_count,
                hidden,
            )?;

            self.run_hc_pre(&self.layers[layer_idx].mlp_hc)?;

            let mlp = &self.layers[layer_idx].mlp;
            mlp.router
                .matvec(&self.ops, &self.stream, &self.block_in, &self.router_logits)?;
            self.ops.moe_router_softmax_topk_f32(
                &self.stream,
                &self.router_logits,
                &self.topk_indices,
                &self.topk_weights,
                1,
                tc.num_experts as u32,
                tc.num_experts_per_tok as u32,
                true,
            )?;
            match &mlp.experts {
                GpuMoeExperts::Bf16 { gate_up, down } => {
                    self.ops.moe_topk_gate_up_swiglu_bf16(
                        &self.stream,
                        gate_up,
                        &self.block_in,
                        &self.topk_indices,
                        &self.moe_inter,
                        tc.num_experts_per_tok as u32,
                        tc.moe_intermediate_size as u32,
                        hidden,
                    )?;
                    self.ops.moe_topk_down_accum_bf16(
                        &self.stream,
                        down,
                        &self.moe_inter,
                        &self.topk_indices,
                        &self.topk_weights,
                        &self.block_out,
                        tc.num_experts_per_tok as u32,
                        hidden,
                        tc.moe_intermediate_size as u32,
                    )?;
                }
                GpuMoeExperts::Q8G32 {
                    gu_qs,
                    gu_scales,
                    dn_qs,
                    dn_scales,
                } => {
                    self.ops.moe_topk_gate_up_swiglu_q8g32(
                        &self.stream,
                        gu_qs,
                        gu_scales,
                        &self.block_in,
                        &self.topk_indices,
                        &self.moe_inter,
                        tc.num_experts_per_tok as u32,
                        tc.moe_intermediate_size as u32,
                        hidden,
                    )?;
                    self.ops.moe_topk_down_accum_q8g32(
                        &self.stream,
                        dn_qs,
                        dn_scales,
                        &self.moe_inter,
                        &self.topk_indices,
                        &self.topk_weights,
                        &self.block_out,
                        tc.num_experts_per_tok as u32,
                        hidden,
                        tc.moe_intermediate_size as u32,
                    )?;
                }
                GpuMoeExperts::Q4G64 {
                    gu_qs,
                    gu_scales,
                    dn_qs,
                    dn_scales,
                } => {
                    self.ops.moe_topk_gate_up_swiglu_q4g64(
                        &self.stream,
                        gu_qs,
                        gu_scales,
                        &self.block_in,
                        &self.topk_indices,
                        &self.moe_inter,
                        tc.num_experts_per_tok as u32,
                        tc.moe_intermediate_size as u32,
                        hidden,
                    )?;
                    self.ops.moe_topk_down_accum_q4g64(
                        &self.stream,
                        dn_qs,
                        dn_scales,
                        &self.moe_inter,
                        &self.topk_indices,
                        &self.topk_weights,
                        &self.block_out,
                        tc.num_experts_per_tok as u32,
                        hidden,
                        tc.moe_intermediate_size as u32,
                    )?;
                }
            }

            self.run_shared_expert(mlp)?;

            self.ops.hc_broadcast_inject_f32(
                &self.stream,
                &self.hc_streams,
                &self.block_out,
                &self.hc_inj_logits,
                hc_count,
                hidden,
            )?;
        }

        if compute_logits {
            self.run_hc_pre(&self.final_hc_mixer)?;
            self.lm_head
                .matvec(&self.ops, &self.stream, &self.block_in, &self.logits_dev)?;
            if run_argmax {
                self.ops.argmax_f32(
                    &self.stream,
                    &self.logits_dev,
                    &self.argmax_out_dev,
                    tc.vocab_size as u32,
                )?;
            }
        }
        Ok(())
    }

    fn upload_step_inputs(&mut self, token_id: u32) -> Result<Option<usize>> {
        let heads_per_ngram = self.config.text_config.heads_per_ngram;
        let mut has_ple_layer: Option<usize> = None;
        for (li, layer) in self.layers.iter_mut().enumerate() {
            if let Some(ref mut ple) = layer.ple {
                let ple_vec = ple.lookup_embedding_f32(token_id, heads_per_ngram);
                self.ple_embed.copy_from_slice_on(&self.stream, &ple_vec)?;
                has_ple_layer = Some(li);
                break;
            }
        }
        self.token_id_dev.copy_from_slice_on(&self.stream, &[token_id])?;
        let kv_pos = self.seq_pos as i32;
        let rope_pos = kv_pos + self.rope_pos_delta;
        self.pos_dev.copy_from_slice_on(&self.stream, &[kv_pos])?;
        self.rope_pos_t_dev.copy_from_slice_on(&self.stream, &[rope_pos])?;
        self.rope_pos_h_dev.copy_from_slice_on(&self.stream, &[rope_pos])?;
        self.rope_pos_w_dev.copy_from_slice_on(&self.stream, &[rope_pos])?;
        Ok(has_ple_layer)
    }

    /// Execute a single autoregressive forward step, returning CPU logits `[vocab_size]` if requested.
    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<Option<Vec<f32>>> {
        let has_ple_layer = self.upload_step_inputs(token_id)?;
        self.enqueue_forward_kernels(has_ple_layer, compute_logits, false, true)?;
        self.seq_pos += 1;
        self.kv_cache.seq_len = self.seq_pos;
        if !compute_logits {
            return Ok(None);
        }
        self.stream.synchronize()?;
        let mut logits = vec![0.0f32; self.config.text_config.vocab_size];
        self.logits_dev.copy_to_slice_on(&self.stream, &mut logits)?;
        Ok(Some(logits))
    }

    /// 单步前向并在 GPU 上预筛 Top-512 候选对（仅拷回 4 KB，供 `temperature > 0` 快速采样）。
    pub fn forward_token_topk(&mut self, token_id: u32) -> Result<Vec<(u32, f32)>> {
        let has_ple_layer = self.upload_step_inputs(token_id)?;
        self.enqueue_forward_kernels(has_ple_layer, true, false, true)?;
        self.ops.topk_candidates_f32(
            &self.stream,
            &self.logits_dev,
            &self.topk_idx_dev,
            &self.topk_val_dev,
            1,
            self.config.text_config.vocab_size as u32,
        )?;
        self.seq_pos += 1;
        self.kv_cache.seq_len = self.seq_pos;
        self.stream.synchronize()?;
        Ok(self.read_topk_rows(1)?.pop().unwrap())
    }

    /// Phase 2 Multimodal forward step: injects a precomputed visual embedding `[hidden_size]`
    /// with true 3D M-RoPE coordinates `(pos_t, pos_h, pos_w)` while advancing sequential KV cache.
    pub fn forward_embedding_3d(
        &mut self,
        embed_f32: &[f32],
        ple_token_id: u32,
        pos_t: i32,
        pos_h: i32,
        pos_w: i32,
        compute_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let heads_per_ngram = self.config.text_config.heads_per_ngram;
        let mut has_ple_layer: Option<usize> = None;
        for (li, layer) in self.layers.iter_mut().enumerate() {
            if let Some(ref mut ple) = layer.ple {
                let ple_vec = ple.lookup_embedding_f32(ple_token_id, heads_per_ngram);
                self.ple_embed.copy_from_slice_on(&self.stream, &ple_vec)?;
                has_ple_layer = Some(li);
                break;
            }
        }
        self.block_in.copy_from_slice_on(&self.stream, embed_f32)?;
        self.pos_dev.copy_from_slice_on(&self.stream, &[self.seq_pos as i32])?;
        self.rope_pos_t_dev.copy_from_slice_on(&self.stream, &[pos_t])?;
        self.rope_pos_h_dev.copy_from_slice_on(&self.stream, &[pos_h])?;
        self.rope_pos_w_dev.copy_from_slice_on(&self.stream, &[pos_w])?;

        self.enqueue_forward_kernels(has_ple_layer, compute_logits, false, false)?;
        self.seq_pos += 1;
        self.kv_cache.seq_len = self.seq_pos;
        if !compute_logits {
            return Ok(None);
        }
        self.stream.synchronize()?;
        let mut logits = vec![0.0f32; self.config.text_config.vocab_size];
        self.logits_dev.copy_to_slice_on(&self.stream, &mut logits)?;
        Ok(Some(logits))
    }

    /// Full-model HIP Graph greedy decode step: captures all 40 layers + LM Head + Argmax once,
    /// then replays the entire step in a single `hipGraphLaunch` and copies back only 4 bytes!
    pub fn forward_token_greedy(&mut self, token_id: u32) -> Result<u32> {
        let has_ple_layer = self.upload_step_inputs(token_id)?;

        if self.decode_graph.is_none() {
            self.stream.synchronize()?;
            self.stream.begin_capture()?;
            self.enqueue_forward_kernels(has_ple_layer, true, true, true)?;
            self.decode_graph = Some(self.stream.end_capture()?);
        }

        self.decode_graph.as_ref().unwrap().launch(&self.stream)?;
        self.stream.synchronize()?;
        self.seq_pos += 1;
        self.kv_cache.seq_len = self.seq_pos;

        let mut next = [0u32; 1];
        self.argmax_out_dev.copy_to_slice_on(&self.stream, &mut next)?;
        Ok(next[0])
    }

    /// Profile a single decode step with HIP Events to pinpoint exact per-component latency (ms).
    pub fn profile_decode_token(&mut self, token_id: u32) -> Result<DecodeProfile> {
        let tc = &self.config.text_config;
        let hidden = tc.hidden_size as u32;
        let hc_count = tc.hc_count as u32;
        let eps = tc.rms_norm_eps as f32;
        let pos = self.seq_pos as i32;

        let ev0 = self.rt.create_event()?;
        let ev1 = self.rt.create_event()?;
        let mut p = DecodeProfile::default();

        macro_rules! measure {
            ($field:ident, $body:block) => {{
                self.stream.record(&ev0)?;
                $body
                self.stream.record(&ev1)?;
                ev1.synchronize()?;
                p.$field += ev0.elapsed_ms(&ev1)? as f64;
            }};
        }

        measure!(embed_and_ple_ms, {
            self.token_id_dev.copy_from_slice(&[token_id])?;
            self.pos_dev.copy_from_slice(&[pos])?;
            self.ops.embed_lookup_bf16_to_f32(
                &self.stream,
                &self.embed_tokens,
                &self.token_id_dev,
                &self.block_in,
                1,
                hidden,
            )?;
            self.ops.repeat_streams_f32(
                &self.stream,
                &self.block_in,
                &self.hc_streams,
                hc_count,
                hidden,
            )?;
        });

        let num_layers = self.layers.len();
        for layer_idx in 0..num_layers {
            let ple_host = self.layers[layer_idx]
                .ple
                .as_mut()
                .map(|ple| ple.lookup_embedding_f32(token_id, tc.heads_per_ngram));
            if let Some(ple_vec) = ple_host {
                measure!(embed_and_ple_ms, {
                    let ple = self.layers[layer_idx].ple.as_ref().unwrap();
                    self.ple_embed.copy_from_slice(&ple_vec)?;
                    ple.key_proj
                        .matvec(&self.ops, &self.stream, &self.ple_embed, &self.ple_key)?;
                    ple.value_proj
                        .matvec(&self.ops, &self.stream, &self.ple_embed, &self.ple_val)?;
                    self.ops.rmsnorm_grouped_f32_bf16w(
                        &self.stream,
                        &self.ple_key,
                        &ple.norm_key,
                        &self.ple_key_norm,
                        hc_count,
                        hidden,
                        true,
                        eps,
                        1.0,
                    )?;
                    self.ops.rmsnorm_grouped_f32_bf16w(
                        &self.stream,
                        &self.hc_streams,
                        &ple.norm_query,
                        &self.ple_query_norm,
                        hc_count,
                        hidden,
                        true,
                        eps,
                        1.0,
                    )?;
                    self.ops.ple_gated_value_f32(
                        &self.stream,
                        &self.ple_key_norm,
                        &self.ple_query_norm,
                        &self.ple_val,
                        &self.ple_gated,
                        hc_count,
                        hidden,
                    )?;
                    self.ops.rmsnorm_grouped_f32_bf16w(
                        &self.stream,
                        &self.ple_gated,
                        &ple.norm_conv,
                        &self.ple_gated_norm,
                        hc_count,
                        hidden,
                        true,
                        eps,
                        1.0,
                    )?;
                    self.ops.dilated_conv1d_step_f32_bf16w(
                        &self.stream,
                        &self.ple_gated_norm,
                        &ple.conv_state,
                        &ple.conv1d,
                        &self.ple_conv_out,
                        hc_count * hidden,
                        tc.ple_conv_kernel_size as u32,
                        tc.ngram_size as u32,
                    )?;
                    self.ops.vec_axpy_f32(
                        &self.stream,
                        &self.hc_streams,
                        &self.ple_gated,
                        1.0,
                        hc_count * hidden,
                    )?;
                    self.ops.vec_axpy_f32(
                        &self.stream,
                        &self.hc_streams,
                        &self.ple_conv_out,
                        1.0,
                        hc_count * hidden,
                    )?;
                });
            }

            measure!(hyper_connections_ms, {
                self.run_hc_pre(&self.layers[layer_idx].attn_hc)?;
            });

            match &self.layers[layer_idx].attn {
                GpuAttnWeights::Linear { pool_idx, w } => {
                    measure!(linear_attn_ms, {
                        let conv_ch = (tc.linear_num_key_heads * tc.linear_key_head_dim * 2
                            + tc.linear_num_value_heads * tc.linear_value_head_dim)
                            as u32;
                        if let (
                            GpuLinear::Q4G64 { qs: qq, scales: qs, m: mq, k },
                            GpuLinear::Q4G64 { qs: zq, scales: zs, m: mz, .. },
                            GpuLinear::Q4G64 { qs: aq, scales: as_, m: ma, .. },
                            GpuLinear::Q4G64 { qs: bq, scales: bs, m: mb, .. },
                        ) = (&w.in_proj_qkv, &w.in_proj_z, &w.in_proj_a, &w.in_proj_b)
                        {
                            self.ops.lin_in_proj_qkvzab_q4g64_f32(
                                &self.stream,
                                qq, qs, zq, zs, aq, as_, bq, bs,
                                &self.block_in,
                                &self.lin_qkv, &self.lin_z, &self.lin_a, &self.lin_b,
                                *mq, *mz, *ma, *mb, *k,
                            )?;
                        } else if let (
                            GpuLinear::Q8G32 { qs: qq, scales: qs, m: mq, k },
                            GpuLinear::Q8G32 { qs: zq, scales: zs, m: mz, .. },
                            GpuLinear::Q8G32 { qs: aq, scales: as_, m: ma, .. },
                            GpuLinear::Q8G32 { qs: bq, scales: bs, m: mb, .. },
                        ) = (&w.in_proj_qkv, &w.in_proj_z, &w.in_proj_a, &w.in_proj_b)
                        {
                            self.ops.lin_in_proj_qkvzab_q8g32_f32(
                                &self.stream,
                                qq, qs, zq, zs, aq, as_, bq, bs,
                                &self.block_in,
                                &self.lin_qkv, &self.lin_z, &self.lin_a, &self.lin_b,
                                *mq, *mz, *ma, *mb, *k,
                            )?;
                        } else {
                            w.in_proj_qkv
                                .matvec(&self.ops, &self.stream, &self.block_in, &self.lin_qkv)?;
                            w.in_proj_z
                                .matvec(&self.ops, &self.stream, &self.block_in, &self.lin_z)?;
                            w.in_proj_a
                                .matvec(&self.ops, &self.stream, &self.block_in, &self.lin_a)?;
                            w.in_proj_b
                                .matvec(&self.ops, &self.stream, &self.block_in, &self.lin_b)?;
                        }
                        self.ops.causal_conv1d_step_f32_bf16w(
                            &self.stream,
                            &self.lin_qkv,
                            &self.linear_states.conv_states[*pool_idx],
                            &w.conv1d,
                            &self.lin_conv_out,
                            conv_ch,
                            tc.linear_conv_kernel_dim as u32,
                            true,
                        )?;
                        self.ops.deltanet_decay_beta_f32(
                            &self.stream,
                            &self.lin_a,
                            &self.lin_b,
                            &w.a_log,
                            &w.dt_bias,
                            &self.lin_decay,
                            &self.lin_beta,
                            tc.linear_num_value_heads as u32,
                        )?;
                        self.ops.gated_deltanet_rmsnorm_step_f32(
                            &self.stream,
                            &self.lin_conv_out,
                            &self.lin_decay,
                            &self.lin_beta,
                            &self.lin_z,
                            &w.norm,
                            &self.linear_states.ssm_states[*pool_idx],
                            &self.lin_norm_out,
                            tc.linear_num_key_heads as u32,
                            tc.linear_num_value_heads as u32,
                            eps,
                        )?;
                        w.out_proj.matvec(
                            &self.ops,
                            &self.stream,
                            &self.lin_norm_out,
                            &self.block_out,
                        )?;
                    });
                }
                GpuAttnWeights::Full { pool_idx, w } => {
                    measure!(full_attn_ms, {
                        let nqh = tc.num_attention_heads as u32;
                        let nkvh = tc.num_key_value_heads as u32;
                        let hd = tc.head_dim as u32;
                        let rot_dim =
                            ((tc.head_dim as f64) * tc.partial_rotary_factor).round() as u32;
                        let theta = tc.rope_parameters.rope_theta as f32;
                        if let (
                            GpuLinear::Q8G32 { qs: qq, scales: qs, m: mq, k },
                            GpuLinear::Q8G32 { qs: kq, scales: ks, m: mk, .. },
                            GpuLinear::Q8G32 { qs: vq, scales: vs, m: mv, .. },
                        ) = (&w.q_proj, &w.k_proj, &w.v_proj)
                        {
                            self.ops.full_qkv_proj_q8g32_f32(
                                &self.stream,
                                qq, qs, kq, ks, vq, vs,
                                &self.block_in,
                                &self.full_q_and_gate, &self.full_k, &self.full_v,
                                *mq, *mk, *mv, *k,
                            )?;
                            self.ops.split_q_gate_f32(
                                &self.stream,
                                &self.full_q_and_gate,
                                &self.full_q,
                                &self.full_gate,
                                nqh,
                                hd,
                            )?;
                        } else {
                            w.q_proj.matvec(
                                &self.ops,
                                &self.stream,
                                &self.block_in,
                                &self.full_q_and_gate,
                            )?;
                            self.ops.split_q_gate_f32(
                                &self.stream,
                                &self.full_q_and_gate,
                                &self.full_q,
                                &self.full_gate,
                                nqh,
                                hd,
                            )?;
                            w.k_proj
                                .matvec(&self.ops, &self.stream, &self.block_in, &self.full_k)?;
                            w.v_proj
                                .matvec(&self.ops, &self.stream, &self.block_in, &self.full_v)?;
                        }
                        self.ops.rmsnorm_grouped_f32_bf16w(
                            &self.stream,
                            &self.full_q,
                            &w.q_norm,
                            &self.full_q,
                            nqh,
                            hd,
                            false,
                            eps,
                            1.0,
                        )?;
                        self.ops.rmsnorm_grouped_f32_bf16w(
                            &self.stream,
                            &self.full_k,
                            &w.k_norm,
                            &self.full_k,
                            nkvh,
                            hd,
                            false,
                            eps,
                            1.0,
                        )?;
                        self.ops.mrope_interleaved_f32(
                            &self.stream,
                            &self.full_q,
                            &self.pos_dev,
                            &self.pos_dev,
                            &self.pos_dev,
                            1,
                            nqh,
                            hd,
                            rot_dim,
                            tc.rope_parameters.mrope_section[1] as u32,
                            tc.rope_parameters.mrope_section[2] as u32,
                            theta,
                        )?;
                        self.ops.mrope_interleaved_f32(
                            &self.stream,
                            &self.full_k,
                            &self.pos_dev,
                            &self.pos_dev,
                            &self.pos_dev,
                            1,
                            nkvh,
                            hd,
                            rot_dim,
                            tc.rope_parameters.mrope_section[1] as u32,
                            tc.rope_parameters.mrope_section[2] as u32,
                            theta,
                        )?;
                        self.append_kv_layer(
                            *pool_idx,
                            &self.full_k,
                            &self.full_v,
                            None,
                            self.seq_pos as u32,
                            1,
                        )?;
                        self.flash_decode_layer(
                            *pool_idx,
                            &self.full_q,
                            &self.full_attn_out,
                            None,
                            (self.seq_pos + 1) as u32,
                            1,
                        )?;
                        self.ops.mul_sigmoid_inplace_f32(
                            &self.stream,
                            &self.full_attn_out,
                            &self.full_gate,
                            nqh * hd,
                        )?;
                        w.o_proj.matvec(
                            &self.ops,
                            &self.stream,
                            &self.full_attn_out,
                            &self.block_out,
                        )?;
                    });
                }
            }

            measure!(hyper_connections_ms, {
                self.ops.hc_broadcast_inject_f32(
                    &self.stream,
                    &self.hc_streams,
                    &self.block_out,
                    &self.hc_inj_logits,
                    hc_count,
                    hidden,
                )?;
                self.run_hc_pre(&self.layers[layer_idx].mlp_hc)?;
            });

            measure!(moe_routed_ms, {
                let mlp = &self.layers[layer_idx].mlp;
                mlp.router
                    .matvec(&self.ops, &self.stream, &self.block_in, &self.router_logits)?;
                self.ops.moe_router_softmax_topk_f32(
                    &self.stream,
                    &self.router_logits,
                    &self.topk_indices,
                    &self.topk_weights,
                    1,
                    tc.num_experts as u32,
                    tc.num_experts_per_tok as u32,
                    true,
                )?;
                match &mlp.experts {
                    GpuMoeExperts::Bf16 { gate_up, down } => {
                        self.ops.moe_topk_gate_up_swiglu_bf16(
                            &self.stream,
                            gate_up,
                            &self.block_in,
                            &self.topk_indices,
                            &self.moe_inter,
                            tc.num_experts_per_tok as u32,
                            tc.moe_intermediate_size as u32,
                            hidden,
                        )?;
                        self.ops.moe_topk_down_accum_bf16(
                            &self.stream,
                            down,
                            &self.moe_inter,
                            &self.topk_indices,
                            &self.topk_weights,
                            &self.block_out,
                            tc.num_experts_per_tok as u32,
                            hidden,
                            tc.moe_intermediate_size as u32,
                        )?;
                    }
                    GpuMoeExperts::Q8G32 {
                        gu_qs,
                        gu_scales,
                        dn_qs,
                        dn_scales,
                    } => {
                        self.ops.moe_topk_gate_up_swiglu_q8g32(
                            &self.stream,
                            gu_qs,
                            gu_scales,
                            &self.block_in,
                            &self.topk_indices,
                            &self.moe_inter,
                            tc.num_experts_per_tok as u32,
                            tc.moe_intermediate_size as u32,
                            hidden,
                        )?;
                        self.ops.moe_topk_down_accum_q8g32(
                            &self.stream,
                            dn_qs,
                            dn_scales,
                            &self.moe_inter,
                            &self.topk_indices,
                            &self.topk_weights,
                            &self.block_out,
                            tc.num_experts_per_tok as u32,
                            hidden,
                            tc.moe_intermediate_size as u32,
                        )?;
                    }
                    GpuMoeExperts::Q4G64 {
                        gu_qs,
                        gu_scales,
                        dn_qs,
                        dn_scales,
                    } => {
                        self.ops.moe_topk_gate_up_swiglu_q4g64(
                            &self.stream,
                            gu_qs,
                            gu_scales,
                            &self.block_in,
                            &self.topk_indices,
                            &self.moe_inter,
                            tc.num_experts_per_tok as u32,
                            tc.moe_intermediate_size as u32,
                            hidden,
                        )?;
                        self.ops.moe_topk_down_accum_q4g64(
                            &self.stream,
                            dn_qs,
                            dn_scales,
                            &self.moe_inter,
                            &self.topk_indices,
                            &self.topk_weights,
                            &self.block_out,
                            tc.num_experts_per_tok as u32,
                            hidden,
                            tc.moe_intermediate_size as u32,
                        )?;
                    }
                }
            });

            measure!(shared_expert_ms, {
                self.run_shared_expert(&self.layers[layer_idx].mlp)?;
            });

            measure!(hyper_connections_ms, {
                self.ops.hc_broadcast_inject_f32(
                    &self.stream,
                    &self.hc_streams,
                    &self.block_out,
                    &self.hc_inj_logits,
                    hc_count,
                    hidden,
                )?;
            });
        }

        self.seq_pos += 1;
        self.kv_cache.seq_len = self.seq_pos;

        measure!(hyper_connections_ms, {
            self.run_hc_pre(&self.final_hc_mixer)?;
        });
        measure!(lm_head_ms, {
            self.lm_head
                .matvec(&self.ops, &self.stream, &self.block_in, &self.logits_dev)?;
        });

        Ok(p)
    }
}

#[derive(Debug, Default, Clone)]
pub struct DecodeProfile {
    pub embed_and_ple_ms: f64,
    pub hyper_connections_ms: f64,
    pub linear_attn_ms: f64,
    pub full_attn_ms: f64,
    pub moe_routed_ms: f64,
    pub shared_expert_ms: f64,
    pub lm_head_ms: f64,
}

impl DecodeProfile {
    pub fn total_ms(&self) -> f64 {
        self.embed_and_ple_ms
            + self.hyper_connections_ms
            + self.linear_attn_ms
            + self.full_attn_ms
            + self.moe_routed_ms
            + self.shared_expert_ms
            + self.lm_head_ms
    }

    pub fn print(&self) {
        let tot = self.total_ms();
        println!("\n=== Decode Step GPU Profile ({:.2} ms total = {:.2} tok/s) ===", tot, 1000.0 / tot);
        for (name, ms) in [
            ("Linear Attention (30x)", self.linear_attn_ms),
            ("Hyper-Connections (81x)", self.hyper_connections_ms),
            ("MoE Routed Top-8 (40x)", self.moe_routed_ms),
            ("LM Head (248320x2048)", self.lm_head_ms),
            ("Full Attention (10x)", self.full_attn_ms),
            ("Shared Expert (40x)", self.shared_expert_ms),
            ("Embed + PLE (1x)", self.embed_and_ple_ms),
        ] {
            println!("  {:<26} {:6.2} ms  ({:5.1}%)", name, ms, ms / tot * 100.0);
        }
    }
}
