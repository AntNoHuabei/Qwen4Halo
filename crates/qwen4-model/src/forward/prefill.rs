//! Batch-2048 原生 `gfx1151` W4A8 INT8 WMMA Prefill 引擎：
//! - `64x64x64` 2x2 INT8 WMMA Grouped MoE + SWAR 并行解包 + `1x` 激活量化复用
//! - 四合一跨层融合 Hyper-Connections + Chunk-32 全 WMMA Gated DeltaNet + WMMA FlashAttention-2
//! - 支持纯文本批量 Prefill、3D M-RoPE 视觉嵌入批量 Prefill 与 MTP 批量 KV 预填

use anyhow::{Result, bail};
use qwen4_hip::DeviceBuffer;

use super::Qwen4Model;
use super::weights::{
    GpuAttnWeights, GpuHyperConnection, GpuLinear, GpuMoeExperts, PREFILL_MAX_B,
};

/// 按当前 KV 历史长度动态控制 Prefill 分块大小，确保每个 WDDM GPU 提交窗口远低于 Windows 2 秒 TDR 看门狗阈值，
/// 彻底杜绝 40K~1M 长上下文增量 Prefill 触发 `HIP code 719`。
#[inline]
fn adaptive_prefill_chunk_b(base_pos: usize) -> usize {
    if base_pos < 16_384 {
        PREFILL_MAX_B
    } else if base_pos < 65_536 {
        1024
    } else if base_pos < 262_144 {
        512
    } else {
        256
    }
}

impl Qwen4Model {
    // ==================== Batch-8 Weight-Sharing Prefill Engine ====================

    fn matvec_prefill_prequant_i8(
        &self,
        lin: &GpuLinear,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        batch: u32,
    ) -> Result<()> {
        if batch >= 64 {
            let ps = &self.prefill_scratch;
            match lin {
                GpuLinear::Q4G64 { qs, scales, m, k } if k.is_multiple_of(64) => {
                    self.ops.wmma_i8_gemm_q4g64_f32(
                        &self.stream,
                        qs,
                        scales,
                        &ps.x_i8_scratch,
                        &ps.x_i8_scales,
                        y,
                        batch,
                        *m,
                        *k,
                    )?;
                    return Ok(());
                }
                GpuLinear::Q8G32 { qs, scales, m, k } if k.is_multiple_of(32) => {
                    self.ops.wmma_i8_gemm_q8g32_f32(
                        &self.stream,
                        qs,
                        scales,
                        &ps.x_i8_scratch,
                        &ps.x_i8_scales,
                        y,
                        batch,
                        *m,
                        *k,
                    )?;
                    return Ok(());
                }
                _ => {}
            }
        }
        self.matvec_prefill(lin, x, y, batch)
    }

    fn matvec_prefill(
        &self,
        lin: &GpuLinear,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        batch: u32,
    ) -> Result<()> {
        if batch > 8
            && let GpuLinear::Q8G32 { qs, scales, m, k } = lin
            && k.is_multiple_of(32)
        {
            let ps = &self.prefill_scratch;
            self.ops.quantize_f32_to_i8_per_row(
                &self.stream,
                x,
                &ps.x_i8_scratch,
                &ps.x_i8_scales,
                batch,
                *k,
            )?;
            self.ops.wmma_i8_gemm_q8g32_f32(
                &self.stream,
                qs,
                scales,
                &ps.x_i8_scratch,
                &ps.x_i8_scales,
                y,
                batch,
                *m,
                *k,
            )?;
            return Ok(());
        }
        if batch >= 64 {
            let ps = &self.prefill_scratch;
            match lin {
                GpuLinear::Q4G64 { qs, scales, m, k } if k.is_multiple_of(64) => {
                    self.ops.quantize_f32_to_i8_per_row(
                        &self.stream,
                        x,
                        &ps.x_i8_scratch,
                        &ps.x_i8_scales,
                        batch,
                        *k,
                    )?;
                    self.ops.wmma_i8_gemm_q4g64_f32(
                        &self.stream,
                        qs,
                        scales,
                        &ps.x_i8_scratch,
                        &ps.x_i8_scales,
                        y,
                        batch,
                        *m,
                        *k,
                    )?;
                    return Ok(());
                }
                GpuLinear::Bf16 { w, m, k } if k.is_multiple_of(32) => {
                    self.ops
                        .f32_to_bf16_vec4(&self.stream, x, &ps.x_bf16_scratch, batch * *k)?;
                    self.ops.wmma_gemm_bf16_nt_f32(
                        &self.stream,
                        &ps.x_bf16_scratch,
                        w,
                        y,
                        batch,
                        *m,
                        *k,
                    )?;
                    return Ok(());
                }
                _ => {}
            }
        }
        lin.matvec_batch(&self.ops, &self.stream, x, y, batch)
    }

    pub(super) fn run_hc_pre_batch(&self, hc: &GpuHyperConnection, batch: u32) -> Result<()> {
        self.run_hc_pre_batch_with_prev(hc, batch, false)
    }

    fn run_hc_pre_batch_with_prev(
        &self,
        hc: &GpuHyperConnection,
        batch: u32,
        fuse_prev_broadcast: bool,
    ) -> Result<()> {
        let tc = &self.config.text_config;
        let eps = tc.rms_norm_eps as f32;
        let ps = &self.prefill_scratch;
        if batch >= 64
            && tc.hc_count == 4
            && tc.hidden_size == 2048
            && tc.hc_lowrank == 256
            && matches!(&hc.up, GpuLinear::Q4G64 { .. } | GpuLinear::Q8G32 { .. })
        {
            let inj_bf16 = match &hc.block_inject {
                Some(GpuLinear::Bf16 { w, .. }) => Some(w),
                _ => None,
            };
            let (prev_bo, prev_inj) = if fuse_prev_broadcast {
                (Some(&ps.block_out), Some(&ps.hc_inj_logits))
            } else {
                (None, None)
            };
            self.ops.hc_norm_quant_inject_batch_f32(
                &self.stream,
                &ps.hc_streams,
                prev_bo,
                prev_inj,
                &hc.hc_norm,
                inj_bf16,
                &ps.hc_normed,
                &ps.x_i8_scratch,
                &ps.x_i8_scales,
                &ps.hc_inj_logits,
                batch,
                eps,
            )?;
            if inj_bf16.is_none()
                && let Some(ref inj) = hc.block_inject
            {
                self.matvec_prefill(inj, &ps.hc_normed, &ps.hc_inj_logits, batch)?;
            }
            self.matvec_prefill_prequant_i8(&hc.down, &ps.hc_normed, &ps.hc_lowrank, batch)?;
            self.ops.silu_div_inplace_f32(
                &self.stream,
                &ps.hc_lowrank,
                1.0 / (tc.hc_count as f32),
                batch * tc.hc_lowrank as u32,
            )?;
            self.ops.quantize_f32_to_i8_per_row(
                &self.stream,
                &ps.hc_lowrank,
                &ps.x_i8_scratch,
                &ps.x_i8_scales,
                batch,
                tc.hc_lowrank as u32,
            )?;
            match &hc.up {
                GpuLinear::Q4G64 { qs: up_qs, scales: up_sc, .. } => {
                    self.ops.wmma_i8_hc_up_gated_mean_q4g64(
                        &self.stream,
                        up_qs,
                        up_sc,
                        &ps.x_i8_scratch,
                        &ps.x_i8_scales,
                        &ps.hc_normed,
                        &ps.block_in,
                        batch,
                        tc.hc_count as u32,
                        tc.hidden_size as u32,
                    )?;
                }
                GpuLinear::Q8G32 { qs: up_qs, scales: up_sc, .. } => {
                    self.ops.wmma_i8_hc_up_gated_mean_q8g32(
                        &self.stream,
                        up_qs,
                        up_sc,
                        &ps.x_i8_scratch,
                        &ps.x_i8_scales,
                        &ps.hc_normed,
                        &ps.block_in,
                        batch,
                        tc.hc_count as u32,
                        tc.hidden_size as u32,
                    )?;
                }
                _ => unreachable!(),
            }
            return Ok(());
        }
        if fuse_prev_broadcast {
            self.ops.hc_broadcast_inject_batch_f32(
                &self.stream,
                &ps.hc_streams,
                &ps.block_out,
                &ps.hc_inj_logits,
                batch,
                tc.hc_count as u32,
                tc.hidden_size as u32,
            )?;
        }
        self.ops.rmsnorm_grouped_batch_f32_bf16w(
            &self.stream,
            &ps.hc_streams,
            &hc.hc_norm,
            &ps.hc_normed,
            batch,
            tc.hc_count as u32,
            tc.hidden_size as u32,
            eps,
            1.0,
        )?;
        if batch > 8 {
            self.matvec_prefill(&hc.down, &ps.hc_normed, &ps.hc_lowrank, batch)?;
            self.ops.silu_div_inplace_f32(
                &self.stream,
                &ps.hc_lowrank,
                1.0 / (tc.hc_count as f32),
                batch * tc.hc_lowrank as u32,
            )?;
            if let Some(ref inj) = hc.block_inject {
                self.matvec_prefill(inj, &ps.hc_normed, &ps.hc_inj_logits, batch)?;
            }
            self.matvec_prefill(&hc.up, &ps.hc_lowrank, &ps.hc_up_logits, batch)?;
            self.ops.hc_gated_mean_batch_f32(
                &self.stream,
                &ps.hc_normed,
                &ps.hc_up_logits,
                &ps.block_in,
                batch,
                tc.hc_count as u32,
                tc.hidden_size as u32,
            )?;
            return Ok(());
        }
        match (&hc.down, &hc.block_inject) {
            (
                GpuLinear::Q4G64 { qs: dq, scales: ds, m: md, k },
                Some(GpuLinear::Bf16 { w: ib, m: mi, .. }),
            ) => {
                self.ops.hc_down_inject_batch_q4g64_f32(
                    &self.stream,
                    dq, ds, ib,
                    &ps.hc_normed, &ps.hc_lowrank, &ps.hc_inj_logits,
                    batch, *md, *mi, *k,
                    1.0 / (tc.hc_count as f32),
                )?;
            }
            (
                GpuLinear::Q8G32 { qs: dq, scales: ds, m: md, k },
                Some(GpuLinear::Bf16 { w: ib, m: mi, .. }),
            ) => {
                self.ops.hc_down_inject_batch_q8g32_f32(
                    &self.stream,
                    dq, ds, ib,
                    &ps.hc_normed, &ps.hc_lowrank, &ps.hc_inj_logits,
                    batch, *md, *mi, *k,
                    1.0 / (tc.hc_count as f32),
                )?;
            }
            _ => {
                hc.down.matvec_batch(
                    &self.ops, &self.stream, &ps.hc_normed, &ps.hc_lowrank, batch,
                )?;
                self.ops.silu_div_inplace_f32(
                    &self.stream,
                    &ps.hc_lowrank,
                    1.0 / (tc.hc_count as f32),
                    batch * tc.hc_lowrank as u32,
                )?;
                if let Some(ref inj) = hc.block_inject {
                    inj.matvec_batch(
                        &self.ops, &self.stream, &ps.hc_normed, &ps.hc_inj_logits, batch,
                    )?;
                }
            }
        }
        match &hc.up {
            GpuLinear::Q4G64 { qs, scales, .. } => {
                self.ops.hc_up_gated_mean_batch_q4g64_f32(
                    &self.stream,
                    qs, scales,
                    &ps.hc_lowrank, &ps.hc_normed, &ps.block_in,
                    batch, tc.hc_count as u32, tc.hidden_size as u32, tc.hc_lowrank as u32,
                )?;
            }
            GpuLinear::Q8G32 { qs, scales, .. } => {
                self.ops.hc_up_gated_mean_batch_q8g32_f32(
                    &self.stream,
                    qs, scales,
                    &ps.hc_lowrank, &ps.hc_normed, &ps.block_in,
                    batch, tc.hc_count as u32, tc.hidden_size as u32, tc.hc_lowrank as u32,
                )?;
            }
            _ => {
                self.matvec_prefill(&hc.up, &ps.hc_lowrank, &ps.hc_up_logits, batch)?;
                self.ops.hc_gated_mean_batch_f32(
                    &self.stream,
                    &ps.hc_normed,
                    &ps.hc_up_logits,
                    &ps.block_in,
                    batch,
                    tc.hc_count as u32,
                    tc.hidden_size as u32,
                )?;
            }
        }
        Ok(())
    }

    fn run_prefill_chunk_40_layers(
        &self,
        batch: u32,
        base_kv_pos: u32,
        has_ple_layer: Option<usize>,
        lookup_embed: bool,
    ) -> Result<()> {
        let tc = &self.config.text_config;
        let hidden = tc.hidden_size as u32;
        let hc_count = tc.hc_count as u32;
        let eps = tc.rms_norm_eps as f32;
        let ps = &self.prefill_scratch;

        if lookup_embed {
            self.ops.embed_lookup_bf16_to_f32(
                &self.stream,
                &self.embed_tokens,
                &ps.token_ids,
                &ps.block_in,
                batch,
                hidden,
            )?;
        }
        self.ops.repeat_streams_batch_f32(
            &self.stream,
            &ps.block_in,
            &ps.hc_streams,
            batch,
            hc_count,
            hidden,
        )?;

        let prof = std::env::var_os("QWEN4_PROFILE_PREFILL").is_some() && batch >= 64;
        let mut t_hc = 0.0f64;
        let mut t_lin_proj = 0.0f64;
        let mut t_lin_ssm = 0.0f64;
        let mut t_full_proj = 0.0f64;
        let mut t_full_attn = 0.0f64;
        let mut t_router = 0.0f64;
        let mut t_moe = 0.0f64;
        let mut t_shared = 0.0f64;
        let mut t_ple = 0.0f64;
        let sync_t = |stream: &qwen4_hip::HipStream| -> Result<std::time::Instant> {
            stream.synchronize()?;
            Ok(std::time::Instant::now())
        };

        let can_fuse_hc_broadcast = batch >= 64
            && tc.hc_count == 4
            && tc.hidden_size == 2048
            && tc.hc_lowrank == 256;
        let mut pending_hc_broadcast = false;

        for layer_idx in 0..self.layers.len() {
            let t0 = if prof { Some(sync_t(&self.stream)?) } else { None };
            if has_ple_layer == Some(layer_idx) {
                if pending_hc_broadcast {
                    self.ops.hc_broadcast_inject_batch_f32(
                        &self.stream, &ps.hc_streams, &ps.block_out, &ps.hc_inj_logits, batch, hc_count, hidden,
                    )?;
                    pending_hc_broadcast = false;
                }
                let ple = self.layers[layer_idx].ple.as_ref().unwrap();
                ple.key_proj
                    .matvec_batch(&self.ops, &self.stream, &ps.ple_embed, &ps.ple_key, batch)?;
                ple.value_proj
                    .matvec_batch(&self.ops, &self.stream, &ps.ple_embed, &ps.ple_val, batch)?;
                self.ops.rmsnorm_grouped_batch_f32_bf16w(
                    &self.stream,
                    &ps.ple_key, &ple.norm_key, &ps.ple_key_norm,
                    batch, hc_count, hidden, eps, 1.0,
                )?;
                self.ops.rmsnorm_grouped_batch_f32_bf16w(
                    &self.stream,
                    &ps.hc_streams, &ple.norm_query, &ps.ple_query_norm,
                    batch, hc_count, hidden, eps, 1.0,
                )?;
                self.ops.ple_gated_value_batch_f32(
                    &self.stream,
                    &ps.ple_key_norm, &ps.ple_query_norm, &ps.ple_val, &ps.ple_gated,
                    batch, hc_count, hidden,
                )?;
                self.ops.rmsnorm_grouped_batch_f32_bf16w(
                    &self.stream,
                    &ps.ple_gated, &ple.norm_conv, &ps.ple_gated_norm,
                    batch, hc_count, hidden, eps, 1.0,
                )?;
                self.ops.dilated_conv1d_batch_f32_bf16w(
                    &self.stream,
                    &ps.ple_gated_norm, &ple.conv_state, &ple.conv1d, &ps.ple_conv_out,
                    batch, hc_count * hidden,
                    tc.ple_conv_kernel_size as u32,
                    tc.ngram_size as u32,
                )?;
                self.ops.vec_axpy_f32(
                    &self.stream, &ps.hc_streams, &ps.ple_gated, 1.0, batch * hc_count * hidden,
                )?;
                self.ops.vec_axpy_f32(
                    &self.stream, &ps.hc_streams, &ps.ple_conv_out, 1.0, batch * hc_count * hidden,
                )?;
            }
            if let Some(t) = t0 {
                t_ple += sync_t(&self.stream)?.duration_since(t).as_secs_f64() * 1000.0;
            }

            let t0 = if prof { Some(sync_t(&self.stream)?) } else { None };
            self.run_hc_pre_batch_with_prev(
                &self.layers[layer_idx].attn_hc,
                batch,
                pending_hc_broadcast,
            )?;
            pending_hc_broadcast = false;
            if let Some(t) = t0 {
                t_hc += sync_t(&self.stream)?.duration_since(t).as_secs_f64() * 1000.0;
            }

            let t0 = if prof { Some(sync_t(&self.stream)?) } else { None };
            match &self.layers[layer_idx].attn {
                GpuAttnWeights::Linear { pool_idx, w } => {
                    let conv_ch = (tc.linear_num_key_heads * tc.linear_key_head_dim * 2
                        + tc.linear_num_value_heads * tc.linear_value_head_dim)
                        as u32;
                    if batch <= 8 {
                        if let (
                            GpuLinear::Q4G64 { qs: qq, scales: qs, m: mq, k },
                            GpuLinear::Q4G64 { qs: zq, scales: zs, m: mz, .. },
                            GpuLinear::Q4G64 { qs: aq, scales: as_, m: ma, .. },
                            GpuLinear::Q4G64 { qs: bq, scales: bs, m: mb, .. },
                        ) = (&w.in_proj_qkv, &w.in_proj_z, &w.in_proj_a, &w.in_proj_b)
                        {
                            self.ops.lin_in_proj_qkvzab_batch_q4g64_f32(
                                &self.stream,
                                qq, qs, zq, zs, aq, as_, bq, bs,
                                &ps.block_in,
                                &ps.lin_qkv, &ps.lin_z, &ps.lin_a, &ps.lin_b,
                                batch, *mq, *mz, *ma, *mb, *k,
                            )?;
                        } else if let (
                            GpuLinear::Q8G32 { qs: qq, scales: qs, m: mq, k },
                            GpuLinear::Q8G32 { qs: zq, scales: zs, m: mz, .. },
                            GpuLinear::Q8G32 { qs: aq, scales: as_, m: ma, .. },
                            GpuLinear::Q8G32 { qs: bq, scales: bs, m: mb, .. },
                        ) = (&w.in_proj_qkv, &w.in_proj_z, &w.in_proj_a, &w.in_proj_b)
                        {
                            self.ops.lin_in_proj_qkvzab_batch_q8g32_f32(
                                &self.stream,
                                qq, qs, zq, zs, aq, as_, bq, bs,
                                &ps.block_in,
                                &ps.lin_qkv, &ps.lin_z, &ps.lin_a, &ps.lin_b,
                                batch, *mq, *mz, *ma, *mb, *k,
                            )?;
                        } else {
                            w.in_proj_qkv.matvec_batch(&self.ops, &self.stream, &ps.block_in, &ps.lin_qkv, batch)?;
                            w.in_proj_z.matvec_batch(&self.ops, &self.stream, &ps.block_in, &ps.lin_z, batch)?;
                            w.in_proj_a.matvec_batch(&self.ops, &self.stream, &ps.block_in, &ps.lin_a, batch)?;
                            w.in_proj_b.matvec_batch(&self.ops, &self.stream, &ps.block_in, &ps.lin_b, batch)?;
                        }
                    } else {
                        if batch >= 64 {
                            self.ops.quantize_f32_to_i8_per_row(
                                &self.stream, &ps.block_in, &ps.x_i8_scratch, &ps.x_i8_scales, batch, hidden,
                            )?;
                        }
                        self.matvec_prefill_prequant_i8(&w.in_proj_qkv, &ps.block_in, &ps.lin_qkv, batch)?;
                        self.matvec_prefill_prequant_i8(&w.in_proj_z, &ps.block_in, &ps.lin_z, batch)?;
                        self.matvec_prefill_prequant_i8(&w.in_proj_a, &ps.block_in, &ps.lin_a, batch)?;
                        self.matvec_prefill_prequant_i8(&w.in_proj_b, &ps.block_in, &ps.lin_b, batch)?;
                    }

                    if let Some(t) = t0 {
                        t_lin_proj += sync_t(&self.stream)?.duration_since(t).as_secs_f64() * 1000.0;
                    }
                    let t1 = if prof { Some(sync_t(&self.stream)?) } else { None };
                    self.ops.causal_conv1d_batch_f32_bf16w(
                        &self.stream,
                        &ps.lin_qkv,
                        &self.linear_states.conv_states[*pool_idx],
                        &w.conv1d,
                        &ps.lin_conv_out,
                        batch,
                        conv_ch,
                    )?;
                    self.ops.deltanet_decay_beta_batch_f32(
                        &self.stream,
                        &ps.lin_a, &ps.lin_b, &w.a_log, &w.dt_bias,
                        &ps.lin_decay, &ps.lin_beta,
                        batch, tc.linear_num_value_heads as u32,
                    )?;
                    self.ops.gated_deltanet_rmsnorm_batch_f32(
                        &self.stream,
                        &ps.lin_conv_out, &ps.lin_decay, &ps.lin_beta,
                        &ps.lin_z, &w.norm,
                        &self.linear_states.ssm_states[*pool_idx],
                        &ps.lin_norm_out,
                        batch,
                        tc.linear_num_key_heads as u32,
                        tc.linear_num_value_heads as u32,
                        eps,
                    )?;
                    if let Some(t) = t1 {
                        t_lin_ssm += sync_t(&self.stream)?.duration_since(t).as_secs_f64() * 1000.0;
                    }
                    let t2 = if prof { Some(sync_t(&self.stream)?) } else { None };
                    self.matvec_prefill(&w.out_proj, &ps.lin_norm_out, &ps.block_out, batch)?;
                    if let Some(t) = t2 {
                        t_lin_proj += sync_t(&self.stream)?.duration_since(t).as_secs_f64() * 1000.0;
                    }
                }
                GpuAttnWeights::Full { pool_idx, w } => {
                    let nqh = tc.num_attention_heads as u32;
                    let nkvh = tc.num_key_value_heads as u32;
                    let hd = tc.head_dim as u32;
                    let rot_dim = ((tc.head_dim as f64) * tc.partial_rotary_factor).round() as u32;
                    let theta = tc.rope_parameters.rope_theta as f32;

                    if batch <= 8
                        && let (
                            GpuLinear::Q8G32 { qs: qq, scales: qs, m: mq, k },
                            GpuLinear::Q8G32 { qs: kq, scales: ks, m: mk, .. },
                            GpuLinear::Q8G32 { qs: vq, scales: vs, m: mv, .. },
                        ) = (&w.q_proj, &w.k_proj, &w.v_proj)
                    {
                        self.ops.full_qkv_proj_batch_q8g32_f32(
                            &self.stream,
                            qq, qs, kq, ks, vq, vs,
                            &ps.block_in,
                            &ps.full_q_and_gate, &ps.full_k, &ps.full_v,
                            batch, *mq, *mk, *mv, *k,
                        )?;
                        self.ops.split_q_gate_f32(
                            &self.stream, &ps.full_q_and_gate, &ps.full_q, &ps.full_gate, batch * nqh, hd,
                        )?;
                    } else {
                        if batch >= 64 {
                            self.ops.quantize_f32_to_i8_per_row(
                                &self.stream, &ps.block_in, &ps.x_i8_scratch, &ps.x_i8_scales, batch, hidden,
                            )?;
                        }
                        self.matvec_prefill_prequant_i8(&w.q_proj, &ps.block_in, &ps.full_q_and_gate, batch)?;
                        self.ops.split_q_gate_f32(
                            &self.stream, &ps.full_q_and_gate, &ps.full_q, &ps.full_gate, batch * nqh, hd,
                        )?;
                        self.matvec_prefill_prequant_i8(&w.k_proj, &ps.block_in, &ps.full_k, batch)?;
                        self.matvec_prefill_prequant_i8(&w.v_proj, &ps.block_in, &ps.full_v, batch)?;
                    }
                    if let Some(t) = t0 {
                        t_full_proj += sync_t(&self.stream)?.duration_since(t).as_secs_f64() * 1000.0;
                    }
                    let t1 = if prof { Some(sync_t(&self.stream)?) } else { None };

                    self.ops.rmsnorm_grouped_f32_bf16w(
                        &self.stream, &ps.full_q, &w.q_norm, &ps.full_q, batch * nqh, hd, false, eps, 1.0,
                    )?;
                    self.ops.rmsnorm_grouped_f32_bf16w(
                        &self.stream, &ps.full_k, &w.k_norm, &ps.full_k, batch * nkvh, hd, false, eps, 1.0,
                    )?;
                    self.ops.mrope_interleaved_f32(
                        &self.stream, &ps.full_q, &ps.pos_t, &ps.pos_h, &ps.pos_w,
                        batch, nqh, hd, rot_dim,
                        tc.rope_parameters.mrope_section[1] as u32,
                        tc.rope_parameters.mrope_section[2] as u32,
                        theta,
                    )?;
                    self.ops.mrope_interleaved_f32(
                        &self.stream, &ps.full_k, &ps.pos_t, &ps.pos_h, &ps.pos_w,
                        batch, nkvh, hd, rot_dim,
                        tc.rope_parameters.mrope_section[1] as u32,
                        tc.rope_parameters.mrope_section[2] as u32,
                        theta,
                    )?;
                    self.append_kv_layer(
                        *pool_idx,
                        &ps.full_k,
                        &ps.full_v,
                        None,
                        base_kv_pos,
                        batch,
                    )?;
                    self.prefill_attn_layer(
                        *pool_idx,
                        &ps.full_q,
                        &ps.full_attn_out,
                        base_kv_pos,
                        batch,
                    )?;
                    self.ops.mul_sigmoid_inplace_f32(
                        &self.stream, &ps.full_attn_out, &ps.full_gate, batch * nqh * hd,
                    )?;
                    // 大分块（B>=256，40 层合包可达 1.5s）或 16K+ 长上下文下，每完成 1 层 Full Attention
                    // 主动切分 WDDM 命令包，将单次 GPU 提交严格压在 ~150ms 内，彻底杜绝桌面共享核显触发 2s TDR
                    if !prof && (batch >= 256 || base_kv_pos >= 16_384) {
                        self.stream.synchronize()?;
                    }
                    if let Some(t) = t1 {
                        t_full_attn += sync_t(&self.stream)?.duration_since(t).as_secs_f64() * 1000.0;
                    }
                    let t2 = if prof { Some(sync_t(&self.stream)?) } else { None };
                    self.matvec_prefill(&w.o_proj, &ps.full_attn_out, &ps.block_out, batch)?;
                    if let Some(t) = t2 {
                        t_full_proj += sync_t(&self.stream)?.duration_since(t).as_secs_f64() * 1000.0;
                    }
                }
            }

            let t0 = if prof { Some(sync_t(&self.stream)?) } else { None };
            if can_fuse_hc_broadcast {
                self.run_hc_pre_batch_with_prev(&self.layers[layer_idx].mlp_hc, batch, true)?;
            } else {
                self.ops.hc_broadcast_inject_batch_f32(
                    &self.stream, &ps.hc_streams, &ps.block_out, &ps.hc_inj_logits, batch, hc_count, hidden,
                )?;
                self.run_hc_pre_batch(&self.layers[layer_idx].mlp_hc, batch)?;
            }
            if let Some(t) = t0 {
                t_hc += sync_t(&self.stream)?.duration_since(t).as_secs_f64() * 1000.0;
            }

            let t0 = if prof { Some(sync_t(&self.stream)?) } else { None };
            let mlp = &self.layers[layer_idx].mlp;
            self.matvec_prefill(&mlp.router, &ps.block_in, &ps.router_logits, batch)?;
            self.ops.moe_router_softmax_topk_f32(
                &self.stream,
                &ps.router_logits, &ps.topk_indices, &ps.topk_weights,
                batch, tc.num_experts as u32, tc.num_experts_per_tok as u32, true,
            )?;
            if let Some(t) = t0 {
                t_router += sync_t(&self.stream)?.duration_since(t).as_secs_f64() * 1000.0;
            }
            let t0 = if prof { Some(sync_t(&self.stream)?) } else { None };
            match &mlp.experts {
                GpuMoeExperts::Q4G64 { gu_qs, gu_scales, dn_qs, dn_scales } => {
                    if batch > 8 {
                        self.ops.moe_build_expert_groups_f32(
                            &self.stream,
                            &ps.topk_indices,
                            &ps.topk_weights,
                            &ps.moe_exp_counts,
                            &ps.moe_exp_tokens,
                            &ps.moe_exp_slots,
                            &ps.moe_exp_weights,
                            batch,
                            tc.num_experts_per_tok as u32,
                            tc.num_experts as u32,
                            PREFILL_MAX_B as u32,
                        )?;
                        self.ops.quantize_f32_to_i8_per_row(
                            &self.stream,
                            &ps.block_in,
                            &ps.x_i8_scratch,
                            &ps.x_i8_scales,
                            batch,
                            hidden,
                        )?;
                        self.ops.moe_grouped_gate_up_swiglu_i8_q4g64(
                            &self.stream,
                            gu_qs,
                            gu_scales,
                            &ps.x_i8_scratch,
                            &ps.x_i8_scales,
                            &ps.moe_exp_counts,
                            &ps.moe_exp_tokens,
                            &ps.moe_exp_slots,
                            &ps.moe_inter,
                            tc.num_experts as u32,
                            tc.num_experts_per_tok as u32,
                            tc.moe_intermediate_size as u32,
                            hidden,
                            PREFILL_MAX_B as u32,
                        )?;
                        self.ops.quantize_f32_to_i8_per_row(
                            &self.stream,
                            &ps.moe_inter,
                            &ps.moe_inter_i8,
                            &ps.moe_inter_scales,
                            batch * tc.num_experts_per_tok as u32,
                            tc.moe_intermediate_size as u32,
                        )?;
                        self.ops.zero_f32(&self.stream, &ps.block_out, batch * hidden)?;
                        self.ops.moe_grouped_down_accum_i8_q4g64(
                            &self.stream,
                            dn_qs,
                            dn_scales,
                            &ps.moe_inter_i8,
                            &ps.moe_inter_scales,
                            &ps.moe_exp_counts,
                            &ps.moe_exp_tokens,
                            &ps.moe_exp_slots,
                            &ps.moe_exp_weights,
                            &ps.block_out,
                            tc.num_experts as u32,
                            tc.num_experts_per_tok as u32,
                            hidden,
                            tc.moe_intermediate_size as u32,
                            PREFILL_MAX_B as u32,
                        )?;
                    } else {
                        self.ops.moe_topk_gate_up_swiglu_batch_q4g64(
                            &self.stream, gu_qs, gu_scales, &ps.block_in, &ps.topk_indices, &ps.moe_inter,
                            batch, tc.num_experts_per_tok as u32, tc.moe_intermediate_size as u32, hidden,
                        )?;
                        self.ops.moe_topk_down_accum_batch_q4g64(
                            &self.stream, dn_qs, dn_scales, &ps.moe_inter, &ps.topk_indices, &ps.topk_weights,
                            &ps.block_out, batch, tc.num_experts_per_tok as u32, hidden, tc.moe_intermediate_size as u32,
                        )?;
                    }
                }
                GpuMoeExperts::Q8G32 { gu_qs, gu_scales, dn_qs, dn_scales } => {
                    if batch > 8 {
                        self.ops.moe_build_expert_groups_f32(
                            &self.stream,
                            &ps.topk_indices,
                            &ps.topk_weights,
                            &ps.moe_exp_counts,
                            &ps.moe_exp_tokens,
                            &ps.moe_exp_slots,
                            &ps.moe_exp_weights,
                            batch,
                            tc.num_experts_per_tok as u32,
                            tc.num_experts as u32,
                            PREFILL_MAX_B as u32,
                        )?;
                        self.ops.quantize_f32_to_i8_per_row(
                            &self.stream,
                            &ps.block_in,
                            &ps.x_i8_scratch,
                            &ps.x_i8_scales,
                            batch,
                            hidden,
                        )?;
                        self.ops.moe_grouped_gate_up_swiglu_i8_q8g32(
                            &self.stream,
                            gu_qs,
                            gu_scales,
                            &ps.x_i8_scratch,
                            &ps.x_i8_scales,
                            &ps.moe_exp_counts,
                            &ps.moe_exp_tokens,
                            &ps.moe_exp_slots,
                            &ps.moe_inter,
                            tc.num_experts as u32,
                            tc.num_experts_per_tok as u32,
                            tc.moe_intermediate_size as u32,
                            hidden,
                            PREFILL_MAX_B as u32,
                        )?;
                        self.ops.quantize_f32_to_i8_per_row(
                            &self.stream,
                            &ps.moe_inter,
                            &ps.moe_inter_i8,
                            &ps.moe_inter_scales,
                            batch * tc.num_experts_per_tok as u32,
                            tc.moe_intermediate_size as u32,
                        )?;
                        self.ops.zero_f32(&self.stream, &ps.block_out, batch * hidden)?;
                        self.ops.moe_grouped_down_accum_i8_q8g32(
                            &self.stream,
                            dn_qs,
                            dn_scales,
                            &ps.moe_inter_i8,
                            &ps.moe_inter_scales,
                            &ps.moe_exp_counts,
                            &ps.moe_exp_tokens,
                            &ps.moe_exp_slots,
                            &ps.moe_exp_weights,
                            &ps.block_out,
                            tc.num_experts as u32,
                            tc.num_experts_per_tok as u32,
                            hidden,
                            tc.moe_intermediate_size as u32,
                            PREFILL_MAX_B as u32,
                        )?;
                    } else {
                        self.ops.moe_topk_gate_up_swiglu_batch_q8g32(
                            &self.stream, gu_qs, gu_scales, &ps.block_in, &ps.topk_indices, &ps.moe_inter,
                            batch, tc.num_experts_per_tok as u32, tc.moe_intermediate_size as u32, hidden,
                        )?;
                        self.ops.moe_topk_down_accum_batch_q8g32(
                            &self.stream, dn_qs, dn_scales, &ps.moe_inter, &ps.topk_indices, &ps.topk_weights,
                            &ps.block_out, batch, tc.num_experts_per_tok as u32, hidden, tc.moe_intermediate_size as u32,
                        )?;
                    }
                }
                GpuMoeExperts::Bf16 { .. } => {
                    bail!("Batch Prefill requires Q8_G32 or Q4_G64 MoE experts")
                }
            }
            if let Some(t) = t0 {
                t_moe += sync_t(&self.stream)?.duration_since(t).as_secs_f64() * 1000.0;
            }
            let t0 = if prof { Some(sync_t(&self.stream)?) } else { None };

            if batch > 8 {
                self.matvec_prefill_prequant_i8(&mlp.shared_gate, &ps.block_in, &ps.shared_act_buf, batch)?;
                self.matvec_prefill_prequant_i8(&mlp.shared_up, &ps.block_in, &ps.shared_up_buf, batch)?;
                self.ops.swiglu_mul_batch_f32(
                    &self.stream,
                    &ps.shared_act_buf,
                    &ps.shared_up_buf,
                    batch * tc.shared_expert_intermediate_size as u32,
                )?;
                self.matvec_prefill(&mlp.shared_expert_gate, &ps.block_in, &ps.shared_scalar, batch)?;
                self.matvec_prefill(&mlp.shared_down, &ps.shared_act_buf, &ps.shared_down_buf, batch)?;
                self.ops.add_gated_residual_batch_f32(
                    &self.stream, &ps.block_out, &ps.shared_down_buf, &ps.shared_scalar, batch, hidden,
                )?;
            } else if let (
                GpuLinear::Q4G64 { qs: gq, scales: gs, .. },
                GpuLinear::Q4G64 { qs: uq, scales: us, .. },
                GpuLinear::Q4G64 { qs: dq, scales: ds, .. },
            ) = (&mlp.shared_gate, &mlp.shared_up, &mlp.shared_down)
            {
                self.ops.shared_gate_up_swiglu_batch_q4g64_f32(
                    &self.stream, gq, gs, uq, us, &ps.block_in, &ps.shared_act_buf,
                    batch, tc.shared_expert_intermediate_size as u32, hidden,
                )?;
                mlp.shared_expert_gate.matvec_batch(
                    &self.ops, &self.stream, &ps.block_in, &ps.shared_scalar, batch,
                )?;
                self.ops.shared_down_add_gated_batch_q4g64_f32(
                    &self.stream, dq, ds, &ps.shared_act_buf, &ps.shared_scalar, &ps.block_out,
                    batch, hidden, tc.shared_expert_intermediate_size as u32,
                )?;
            } else if let (
                GpuLinear::Q8G32 { qs: gq, scales: gs, .. },
                GpuLinear::Q8G32 { qs: uq, scales: us, .. },
                GpuLinear::Q8G32 { qs: dq, scales: ds, .. },
            ) = (&mlp.shared_gate, &mlp.shared_up, &mlp.shared_down)
            {
                self.ops.shared_gate_up_swiglu_batch_q8g32_f32(
                    &self.stream, gq, gs, uq, us, &ps.block_in, &ps.shared_act_buf,
                    batch, tc.shared_expert_intermediate_size as u32, hidden,
                )?;
                mlp.shared_expert_gate.matvec_batch(
                    &self.ops, &self.stream, &ps.block_in, &ps.shared_scalar, batch,
                )?;
                self.ops.shared_down_add_gated_batch_q8g32_f32(
                    &self.stream, dq, ds, &ps.shared_act_buf, &ps.shared_scalar, &ps.block_out,
                    batch, hidden, tc.shared_expert_intermediate_size as u32,
                )?;
            } else {
                self.matvec_prefill(&mlp.shared_gate, &ps.block_in, &ps.shared_act_buf, batch)?;
                self.matvec_prefill(&mlp.shared_up, &ps.block_in, &ps.shared_up_buf, batch)?;
                self.ops.swiglu_mul_batch_f32(
                    &self.stream,
                    &ps.shared_act_buf,
                    &ps.shared_up_buf,
                    batch * tc.shared_expert_intermediate_size as u32,
                )?;
                self.matvec_prefill(&mlp.shared_expert_gate, &ps.block_in, &ps.shared_scalar, batch)?;
                self.matvec_prefill(&mlp.shared_down, &ps.shared_act_buf, &ps.shared_down_buf, batch)?;
                self.ops.add_gated_residual_batch_f32(
                    &self.stream, &ps.block_out, &ps.shared_down_buf, &ps.shared_scalar, batch, hidden,
                )?;
            }
            if let Some(t) = t0 {
                t_shared += sync_t(&self.stream)?.duration_since(t).as_secs_f64() * 1000.0;
            }
            let t0 = if prof { Some(sync_t(&self.stream)?) } else { None };

            if can_fuse_hc_broadcast && layer_idx + 1 < self.layers.len() {
                pending_hc_broadcast = true;
            } else {
                self.ops.hc_broadcast_inject_batch_f32(
                    &self.stream, &ps.hc_streams, &ps.block_out, &ps.hc_inj_logits, batch, hc_count, hidden,
                )?;
            }
            if let Some(t) = t0 {
                t_hc += sync_t(&self.stream)?.duration_since(t).as_secs_f64() * 1000.0;
            }
        }
        if prof {
            let sum = t_ple + t_hc + t_lin_proj + t_lin_ssm + t_full_proj + t_full_attn + t_router + t_moe + t_shared;
            eprintln!(
                "[PREFILL PROFILE B={batch}] Total={sum:.1}ms ({:.1} tok/s) | MoE={t_moe:.1}ms HC={t_hc:.1}ms LinProj={t_lin_proj:.1}ms LinSSM={t_lin_ssm:.1}ms FullProj={t_full_proj:.1}ms FullAttn={t_full_attn:.1}ms Shared={t_shared:.1}ms Router={t_router:.1}ms PLE={t_ple:.1}ms",
                (batch as f64) * 1000.0 / sum.max(1e-6)
            );
        }
        Ok(())
    }

    /// Batch-2048 INT8 WMMA MTP KV-cache fill for a prefill chunk (`ps.hc_streams` already holds
    /// `[B, hc_count, hidden]` from Layer 39). Replaces B sequential `mtp_fill_kv_only` calls
    /// (~1,110 ms -> ~10 ms for 3,561 tokens!).
    fn mtp_fill_kv_batch(&mut self, next_chunk: &[u32], base_pos: usize) -> Result<()> {
        if self.mtp.is_none() || next_chunk.is_empty() {
            return Ok(());
        }
        let b = next_chunk.len();
        let batch = b as u32;
        let tc = &self.config.text_config;
        let hidden = tc.hidden_size as u32;
        let hc_count = tc.hc_count as u32;
        let eps = tc.rms_norm_eps as f32;
        let nkvh = tc.num_key_value_heads as u32;
        let hd = tc.head_dim as u32;
        let rot_dim = ((tc.head_dim as f64) * tc.partial_rotary_factor).round() as u32;
        let theta = tc.mtp.as_ref().map(|m| m.rope_theta as f32).unwrap_or(10_000_000.0);

        self.prefill_scratch.token_ids.copy_from_slice_on(&self.stream, next_chunk)?;
        let mtp_pos: Vec<i32> = (0..b).map(|i| (base_pos + i) as i32).collect();
        self.prefill_scratch.pos_t.copy_from_slice_on(&self.stream, &mtp_pos)?;

        let mtp = self.mtp.as_ref().unwrap();
        let ps = &self.prefill_scratch;

        // 1. e_proj = fc_embedding(pre_fc_norm_embed(embed(next_chunk))) -> ps.block_out [B, hidden]
        self.ops.embed_lookup_bf16_to_f32(
            &self.stream,
            &self.embed_tokens,
            &ps.token_ids,
            &ps.block_in,
            batch,
            hidden,
        )?;
        self.ops.rmsnorm_grouped_f32_bf16w(
            &self.stream,
            &ps.block_in,
            &mtp.pre_fc_norm_embed,
            &ps.block_in,
            batch,
            hidden,
            false,
            eps,
            1.0,
        )?;
        self.matvec_prefill(&mtp.fc_embedding, &ps.block_in, &ps.block_out, batch)?;

        // 2. h_norm = pre_fc_norm_hidden(ps.hc_streams) [B, 4, hidden], then fc_hidden + broadcast e_proj
        self.ops.rmsnorm_grouped_batch_f32_bf16w(
            &self.stream,
            &ps.hc_streams,
            &mtp.pre_fc_norm_hidden,
            &ps.hc_normed,
            batch,
            hc_count,
            hidden,
            eps,
            1.0,
        )?;
        self.matvec_prefill(&mtp.fc_hidden, &ps.hc_normed, &ps.hc_streams, batch * hc_count)?;
        self.ops.repeat_streams_batch_f32(
            &self.stream,
            &ps.block_out,
            &ps.lin_qkv,
            batch,
            hc_count,
            hidden,
        )?;
        self.ops.vec_axpy_f32(
            &self.stream,
            &ps.hc_streams,
            &ps.lin_qkv,
            1.0,
            batch * hc_count * hidden,
        )?;

        // 3. MTP Layer 0 Attn HC + K/V proj + K-norm + M-RoPE + KV append
        self.run_hc_pre_batch(&mtp.attn_hc, batch)?;
        let w = &mtp.attn;
        if batch >= 64 {
            self.ops.quantize_f32_to_i8_per_row(
                &self.stream, &ps.block_in, &ps.x_i8_scratch, &ps.x_i8_scales, batch, hidden,
            )?;
        }
        self.matvec_prefill_prequant_i8(&w.k_proj, &ps.block_in, &ps.full_k, batch)?;
        self.matvec_prefill_prequant_i8(&w.v_proj, &ps.block_in, &ps.full_v, batch)?;
        self.ops.rmsnorm_grouped_f32_bf16w(
            &self.stream, &ps.full_k, &w.k_norm, &ps.full_k, batch * nkvh, hd, false, eps, 1.0,
        )?;
        self.ops.mrope_interleaved_f32(
            &self.stream,
            &ps.full_k,
            &ps.pos_t,
            &ps.pos_t,
            &ps.pos_t,
            batch,
            nkvh,
            hd,
            rot_dim,
            tc.rope_parameters.mrope_section[1] as u32,
            tc.rope_parameters.mrope_section[2] as u32,
            theta,
        )?;
        self.append_kv_mtp(mtp, &ps.full_k, &ps.full_v, None, base_pos as u32, batch)?;
        self.mtp.as_mut().unwrap().seq_pos = base_pos + b;
        Ok(())
    }

    /// Fast Batch-8 weight-sharing Prefill for a slice of text tokens (does not compute LM head;
    /// caller runs `forward_token_greedy` on the final prompt token).
    /// If `mtp_next_tokens` is provided (`len == tokens.len()`), populates MTP KV cache for every token.
    pub fn forward_prefill_tokens(
        &mut self,
        tokens: &[u32],
        mtp_next_tokens: Option<&[u32]>,
    ) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let heads_per_ngram = self.config.text_config.heads_per_ngram;

        let mut offset = 0usize;
        while offset < tokens.len() {
            let base_pos = self.seq_pos;
            let chunk_cap = adaptive_prefill_chunk_b(base_pos);
            let chunk = &tokens[offset..(offset + chunk_cap).min(tokens.len())];
            let b = chunk.len();

            let mut has_ple_layer: Option<usize> = None;
            for (li, layer) in self.layers.iter_mut().enumerate() {
                if let Some(ref mut ple) = layer.ple {
                    let mut ple_flat = Vec::with_capacity(b * self.config.text_config.ple_embed_dim);
                    for &tok in chunk {
                        ple_flat.extend_from_slice(&ple.lookup_embedding_f32(tok, heads_per_ngram));
                    }
                    self.prefill_scratch.ple_embed.copy_from_slice_on(&self.stream, &ple_flat)?;
                    has_ple_layer = Some(li);
                    break;
                }
            }

            self.prefill_scratch.token_ids.copy_from_slice_on(&self.stream, chunk)?;
            let rpos: Vec<i32> = (0..b)
                .map(|i| (base_pos + i) as i32 + self.rope_pos_delta)
                .collect();
            self.prefill_scratch.pos_t.copy_from_slice_on(&self.stream, &rpos)?;
            self.prefill_scratch.pos_h.copy_from_slice_on(&self.stream, &rpos)?;
            self.prefill_scratch.pos_w.copy_from_slice_on(&self.stream, &rpos)?;

            self.run_prefill_chunk_40_layers(b as u32, base_pos as u32, has_ple_layer, true)?;
            self.seq_pos += b;
            self.kv_cache.seq_len = self.seq_pos;

            if let Some(next_all) = mtp_next_tokens
                && self.mtp.is_some()
            {
                let next_chunk = &next_all[offset..offset + b];
                self.mtp_fill_kv_batch(next_chunk, base_pos)?;
            }
            offset += b;
            // 长上下文或多分块时每块同步一次，强制 WDDM 及时回收命令队列，杜绝 2s TDR 超时
            if offset < tokens.len() || base_pos >= 8_192 {
                self.stream.synchronize()?;
            }
        }
        Ok(())
    }

    /// Fast Batch-8 weight-sharing Prefill for precomputed 3D M-RoPE visual embeddings (`[N, hidden]`).
    pub fn forward_prefill_embeddings_3d(
        &mut self,
        embeds_flat: &[f32],
        ple_token_id: u32,
        pos_t: &[i32],
        pos_h: &[i32],
        pos_w: &[i32],
        mtp_next_tokens: Option<&[u32]>,
    ) -> Result<()> {
        let n = pos_t.len();
        if n == 0 {
            return Ok(());
        }
        let hidden = self.config.text_config.hidden_size;
        let heads_per_ngram = self.config.text_config.heads_per_ngram;

        let mut offset = 0usize;
        while offset < n {
            let base_pos = self.seq_pos;
            let chunk_cap = adaptive_prefill_chunk_b(base_pos);
            let end = (offset + chunk_cap).min(n);
            let b = end - offset;

            let mut has_ple_layer: Option<usize> = None;
            for (li, layer) in self.layers.iter_mut().enumerate() {
                if let Some(ref mut ple) = layer.ple {
                    let mut ple_flat = Vec::with_capacity(b * self.config.text_config.ple_embed_dim);
                    for _ in 0..b {
                        ple_flat.extend_from_slice(&ple.lookup_embedding_f32(ple_token_id, heads_per_ngram));
                    }
                    self.prefill_scratch.ple_embed.copy_from_slice_on(&self.stream, &ple_flat)?;
                    has_ple_layer = Some(li);
                    break;
                }
            }

            self.prefill_scratch
                .block_in
                .copy_from_slice_on(&self.stream, &embeds_flat[offset * hidden..end * hidden])?;
            self.prefill_scratch.pos_t.copy_from_slice_on(&self.stream, &pos_t[offset..end])?;
            self.prefill_scratch.pos_h.copy_from_slice_on(&self.stream, &pos_h[offset..end])?;
            self.prefill_scratch.pos_w.copy_from_slice_on(&self.stream, &pos_w[offset..end])?;

            self.run_prefill_chunk_40_layers(b as u32, base_pos as u32, has_ple_layer, false)?;
            self.seq_pos += b;
            self.kv_cache.seq_len = self.seq_pos;

            if let Some(next_all) = mtp_next_tokens
                && self.mtp.is_some()
            {
                let next_chunk = &next_all[offset..end];
                self.mtp_fill_kv_batch(next_chunk, base_pos)?;
            }
            offset = end;
            if offset < n || base_pos >= 8_192 {
                self.stream.synchronize()?;
            }
        }
        Ok(())
    }

}
