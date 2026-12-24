//! 1-Layer MTP 推测解码引擎：
//! - 单步 / 级联两步 MTP 草稿生成（HIP Graph `< 1.8 ms`）
//! - Batch-2 Verify (`K=1`) 与 Batch-3 Verify (`K=2`) 全 40 层权重共享验证 HIP Graph
//! - 30 层 Linear Attention + Layer 1 PLE 双层无损状态快照回滚

use anyhow::{Context, Result, bail};

use super::Qwen4Model;
use super::weights::{GpuAttnWeights, GpuHyperConnection, GpuLinear, GpuMoeExperts, GpuMoeWeights};

impl Qwen4Model {
    fn enqueue_mtp_kernels(&self, kv_only: bool, use_chain_input: bool) -> Result<()> {
        let mtp = self.mtp.as_ref().context("MTP weights not loaded")?;
        let in_streams = if use_chain_input {
            &mtp.mtp_chain_in
        } else {
            &self.hc_streams
        };
        let tc = &self.config.text_config;
        let hidden = tc.hidden_size as u32;
        let hc_count = tc.hc_count as u32;
        let eps = tc.rms_norm_eps as f32;
        let nqh = tc.num_attention_heads as u32;
        let nkvh = tc.num_key_value_heads as u32;
        let hd = tc.head_dim as u32;
        let rot_dim = ((tc.head_dim as f64) * tc.partial_rotary_factor).round() as u32;
        let theta = tc.mtp.as_ref().map(|m| m.rope_theta as f32).unwrap_or(10_000_000.0);

        // 1. e_proj = fc_embedding(pre_fc_norm_embed(embed(next_token_id)))
        self.ops.embed_lookup_bf16_to_f32(
            &self.stream,
            &self.embed_tokens,
            &self.token_id_dev,
            &self.block_in,
            1,
            hidden,
        )?;
        self.ops.rmsnorm_grouped_f32_bf16w(
            &self.stream,
            &self.block_in,
            &mtp.pre_fc_norm_embed,
            &mtp.embed_norm_buf,
            1,
            hidden,
            false,
            eps,
            1.0,
        )?;
        mtp.fc_embedding
            .matvec(&self.ops, &self.stream, &mtp.embed_norm_buf, &mtp.embed_proj_buf)?;

        // 2. h_norm = pre_fc_norm_hidden(in_streams) [4, 2048], then GPU-fused per-stream fc_hidden + e_proj
        self.ops.rmsnorm_grouped_f32_bf16w(
            &self.stream,
            in_streams,
            &mtp.pre_fc_norm_hidden,
            &mtp.hidden_norm_buf,
            hc_count,
            hidden,
            true,
            eps,
            1.0,
        )?;
        match &mtp.fc_hidden {
            GpuLinear::Q4G64 { qs, scales, .. } => {
                self.ops.mtp_fc_hidden_add_embed_q4g64_f32(
                    &self.stream,
                    qs,
                    scales,
                    &mtp.hidden_norm_buf,
                    &mtp.embed_proj_buf,
                    &mtp.mtp_streams,
                    hc_count,
                    hidden,
                )?;
            }
            _ => bail!("GPU-fused MTP requires Q4_G64 fc_hidden (pack with --profile q4-ultra)"),
        }

        // 3. MTP Layer 0 Attention (if kv_only, stop right after kv_cache_append!)
        self.run_hc_pre_on(&mtp.attn_hc, &mtp.mtp_streams)?;
        let w = &mtp.attn;
        w.k_proj
            .matvec(&self.ops, &self.stream, &self.block_in, &self.full_k)?;
        w.v_proj
            .matvec(&self.ops, &self.stream, &self.block_in, &self.full_v)?;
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
        self.append_kv_mtp(mtp, &self.full_k, &self.full_v, Some(&self.pos_dev), 0, 1)?;

        if kv_only {
            return Ok(());
        }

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
        self.flash_decode_mtp(mtp, &self.full_q, &self.full_attn_out, &self.pos_dev)?;
        self.ops.mul_sigmoid_inplace_f32(
            &self.stream,
            &self.full_attn_out,
            &self.full_gate,
            nqh * hd,
        )?;
        w.o_proj
            .matvec(&self.ops, &self.stream, &self.full_attn_out, &self.block_out)?;
        self.ops.hc_broadcast_inject_f32(
            &self.stream,
            &mtp.mtp_streams,
            &self.block_out,
            &self.hc_inj_logits,
            hc_count,
            hidden,
        )?;

        self.run_hc_pre_on(&mtp.mlp_hc, &mtp.mtp_streams)?;
        let mlp = &mtp.mlp;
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
            &mtp.mtp_streams,
            &self.block_out,
            &self.hc_inj_logits,
            hc_count,
            hidden,
        )?;

        self.run_hc_pre_on(&mtp.final_hc_mixer, &mtp.mtp_streams)?;
        let mtp_head = mtp.draft_lm_head.as_ref().unwrap_or(&self.lm_head);
        mtp_head.matvec(&self.ops, &self.stream, &self.block_in, &self.logits_dev)?;
        self.ops.argmax_f32(
            &self.stream,
            &self.logits_dev,
            &self.argmax_out_dev,
            tc.vocab_size as u32,
        )?;
        self.ops.topk_candidates_f32(
            &self.stream,
            &self.logits_dev,
            &self.topk_idx_dev,
            &self.topk_val_dev,
            1,
            tc.vocab_size as u32,
        )?;
        Ok(())
    }

    /// Run the 1-layer MTP Draft Head (captured as a HIP Graph!) using `self.hc_streams`
    /// and `next_token_id` to draft the following token in <1.8 ms (1 single WDDM sync!).
    pub fn mtp_draft_token(&mut self, next_token_id: u32, mtp_pos: usize) -> Result<Option<u32>> {
        if self.mtp.is_none() {
            return Ok(None);
        }
        let tok_arr = [next_token_id];
        let pos_arr = [mtp_pos as i32];
        if self.mtp.as_ref().unwrap().mtp_graph.is_none() {
            self.token_id_dev.copy_from_slice_on(&self.stream, &tok_arr)?;
            self.pos_dev.copy_from_slice_on(&self.stream, &pos_arr)?;
            self.stream.begin_capture()?;
            self.enqueue_mtp_kernels(false, false)?;
            let g = self.stream.end_capture()?;
            self.mtp.as_mut().unwrap().mtp_graph = Some(g);
        } else {
            unsafe {
                self.token_id_dev.copy_from_slice_async_on(&self.stream, &tok_arr)?;
                self.pos_dev.copy_from_slice_async_on(&self.stream, &pos_arr)?;
            }
        }

        self.mtp
            .as_ref()
            .unwrap()
            .mtp_graph
            .as_ref()
            .unwrap()
            .launch(&self.stream)?;
        let mut draft = [0u32; 1];
        unsafe {
            self.argmax_out_dev.copy_to_slice_async_on(&self.stream, &mut draft)?;
        }
        self.stream.synchronize()?;
        self.mtp.as_mut().unwrap().seq_pos = mtp_pos + 1;
        Ok(Some(draft[0]))
    }

    /// 复用同一个 `mtp_graph` 返回完整 FP32 草稿 logits，供 `temperature > 0` 无损拒绝采样使用。
    pub fn mtp_draft_logits(&mut self, next_token_id: u32, mtp_pos: usize) -> Result<Option<Vec<f32>>> {
        if self.mtp.is_none() {
            return Ok(None);
        }
        let tok_arr = [next_token_id];
        let pos_arr = [mtp_pos as i32];
        if self.mtp.as_ref().unwrap().mtp_graph.is_none() {
            self.token_id_dev.copy_from_slice_on(&self.stream, &tok_arr)?;
            self.pos_dev.copy_from_slice_on(&self.stream, &pos_arr)?;
            self.stream.begin_capture()?;
            self.enqueue_mtp_kernels(false, false)?;
            let g = self.stream.end_capture()?;
            self.mtp.as_mut().unwrap().mtp_graph = Some(g);
        } else {
            unsafe {
                self.token_id_dev.copy_from_slice_async_on(&self.stream, &tok_arr)?;
                self.pos_dev.copy_from_slice_async_on(&self.stream, &pos_arr)?;
            }
        }

        self.mtp
            .as_ref()
            .unwrap()
            .mtp_graph
            .as_ref()
            .unwrap()
            .launch(&self.stream)?;
        let mut logits = vec![0.0f32; self.config.text_config.vocab_size];
        unsafe {
            self.logits_dev.copy_to_slice_async_on(&self.stream, &mut logits)?;
        }
        self.stream.synchronize()?;
        self.mtp.as_mut().unwrap().seq_pos = mtp_pos + 1;
        Ok(Some(logits))
    }

    /// 复用同一个 `mtp_graph` 仅拷回 512 对 GPU Top-K 候选（4 KB），全程仅 1 次 `stream.synchronize()`！
    pub fn mtp_draft_topk(
        &mut self,
        next_token_id: u32,
        mtp_pos: usize,
    ) -> Result<Option<Vec<(u32, f32)>>> {
        if self.mtp.is_none() {
            return Ok(None);
        }
        let tok_arr = [next_token_id];
        let pos_arr = [mtp_pos as i32];
        if self.mtp.as_ref().unwrap().mtp_graph.is_none() {
            self.token_id_dev.copy_from_slice_on(&self.stream, &tok_arr)?;
            self.pos_dev.copy_from_slice_on(&self.stream, &pos_arr)?;
            self.stream.begin_capture()?;
            self.enqueue_mtp_kernels(false, false)?;
            let g = self.stream.end_capture()?;
            self.mtp.as_mut().unwrap().mtp_graph = Some(g);
        } else {
            unsafe {
                self.token_id_dev.copy_from_slice_async_on(&self.stream, &tok_arr)?;
                self.pos_dev.copy_from_slice_async_on(&self.stream, &pos_arr)?;
            }
        }

        self.mtp
            .as_ref()
            .unwrap()
            .mtp_graph
            .as_ref()
            .unwrap()
            .launch(&self.stream)?;
        self.mtp.as_mut().unwrap().seq_pos = mtp_pos + 1;
        // `read_topk_rows` queues async D2H for both idx & val then calls `self.stream.synchronize()` ONCE,
        // keeping `tok_arr` and `pos_arr` alive until the stream finishes!
        let row = self.read_topk_rows(1)?.pop().unwrap();
        Ok(Some(row))
    }

    /// 级联第 2 步 MTP 草稿（`K=2`），复用了 `mtp_chain_graph` 并仅 1 次 `stream.synchronize()`。
    pub fn mtp_draft_topk_chained(
        &mut self,
        prev_draft: u32,
        mtp_pos: usize,
    ) -> Result<Option<Vec<(u32, f32)>>> {
        if self.mtp.is_none() {
            return Ok(None);
        }
        let tok_arr = [prev_draft];
        let pos_arr = [mtp_pos as i32];
        {
            let mtp = self.mtp.as_ref().unwrap();
            mtp.mtp_chain_in.copy_from_device_on(&self.stream, &mtp.mtp_streams)?;
        }
        if self.mtp.as_ref().unwrap().mtp_chain_graph.is_none() {
            self.token_id_dev.copy_from_slice_on(&self.stream, &tok_arr)?;
            self.pos_dev.copy_from_slice_on(&self.stream, &pos_arr)?;
            self.stream.begin_capture()?;
            self.enqueue_mtp_kernels(false, true)?;
            let g = self.stream.end_capture()?;
            self.mtp.as_mut().unwrap().mtp_chain_graph = Some(g);
        } else {
            unsafe {
                self.token_id_dev.copy_from_slice_async_on(&self.stream, &tok_arr)?;
                self.pos_dev.copy_from_slice_async_on(&self.stream, &pos_arr)?;
            }
        }

        self.mtp
            .as_ref()
            .unwrap()
            .mtp_chain_graph
            .as_ref()
            .unwrap()
            .launch(&self.stream)?;
        self.mtp.as_mut().unwrap().seq_pos = mtp_pos + 1;
        let row = self.read_topk_rows(1)?.pop().unwrap();
        Ok(Some(row))
    }

    /// Chained 2nd-step MTP draft: feeds the previous MTP step's 4-stream output (`mtp.mtp_streams`)
    /// + `prev_draft` back into the MTP layer to draft a 2nd speculative token `d2` (1 sync!).
    pub fn mtp_draft_token_chained(&mut self, prev_draft: u32, mtp_pos: usize) -> Result<Option<u32>> {
        if self.mtp.is_none() {
            return Ok(None);
        }
        let tok_arr = [prev_draft];
        let pos_arr = [mtp_pos as i32];
        {
            let mtp = self.mtp.as_ref().unwrap();
            mtp.mtp_chain_in.copy_from_device_on(&self.stream, &mtp.mtp_streams)?;
        }
        if self.mtp.as_ref().unwrap().mtp_chain_graph.is_none() {
            self.token_id_dev.copy_from_slice_on(&self.stream, &tok_arr)?;
            self.pos_dev.copy_from_slice_on(&self.stream, &pos_arr)?;
            self.stream.begin_capture()?;
            self.enqueue_mtp_kernels(false, true)?;
            let g = self.stream.end_capture()?;
            self.mtp.as_mut().unwrap().mtp_chain_graph = Some(g);
        } else {
            unsafe {
                self.token_id_dev.copy_from_slice_async_on(&self.stream, &tok_arr)?;
                self.pos_dev.copy_from_slice_async_on(&self.stream, &pos_arr)?;
            }
        }

        self.mtp
            .as_ref()
            .unwrap()
            .mtp_chain_graph
            .as_ref()
            .unwrap()
            .launch(&self.stream)?;
        let mut draft = [0u32; 1];
        unsafe {
            self.argmax_out_dev.copy_to_slice_async_on(&self.stream, &mut draft)?;
        }
        self.stream.synchronize()?;
        self.mtp.as_mut().unwrap().seq_pos = mtp_pos + 1;
        Ok(Some(draft[0]))
    }

    /// Lightweight (~0.03 ms) MTP KV-cache fill for a skipped position during Prefill or after
    /// a 2-token speculative accept. Only computes K/V projections and appends to MTP KV cache.
    pub fn mtp_fill_kv_only(&mut self, next_token_id: u32, mtp_pos: usize) -> Result<()> {
        if self.mtp.is_none() {
            return Ok(());
        }
        let tok_arr = [next_token_id];
        let pos_arr = [mtp_pos as i32];
        if self.mtp.as_ref().unwrap().mtp_kv_only_graph.is_none() {
            self.token_id_dev.copy_from_slice_on(&self.stream, &tok_arr)?;
            self.pos_dev.copy_from_slice_on(&self.stream, &pos_arr)?;
            self.stream.begin_capture()?;
            self.enqueue_mtp_kernels(true, false)?;
            let g = self.stream.end_capture()?;
            self.mtp.as_mut().unwrap().mtp_kv_only_graph = Some(g);
        } else {
            unsafe {
                self.token_id_dev.copy_from_slice_async_on(&self.stream, &tok_arr)?;
                self.pos_dev.copy_from_slice_async_on(&self.stream, &pos_arr)?;
            }
        }

        self.mtp
            .as_ref()
            .unwrap()
            .mtp_kv_only_graph
            .as_ref()
            .unwrap()
            .launch(&self.stream)?;
        self.stream.synchronize()?;
        self.mtp.as_mut().unwrap().seq_pos = mtp_pos + 1;
        Ok(())
    }

    /// Zero-sync async MTP KV-cache fill reading `token_id` and `pos` directly from device buffers
    /// (already uploaded by `forward_verify2/3`), pipelined 100% asynchronously on `self.stream`!
    fn mtp_fill_kv_only_async_d2d(
        &mut self,
        tok_idx_in_verify: usize,
        pos_idx_in_verify: usize,
        use_verify3_bufs: bool,
        mtp_pos: usize,
    ) -> Result<()> {
        if self.mtp.is_none() {
            return Ok(());
        }
        let (tok_src, pos_src) = if use_verify3_bufs {
            (&self.prefill_scratch.token_ids, &self.pos3_dev)
        } else {
            (&self.token_ids2_dev, &self.pos2_dev)
        };
        self.token_id_dev.copy_from_device_region_on(
            &self.stream,
            0,
            tok_src,
            tok_idx_in_verify * 4,
            4,
        )?;
        self.pos_dev.copy_from_device_region_on(
            &self.stream,
            0,
            pos_src,
            pos_idx_in_verify * 4,
            4,
        )?;

        if self.mtp.as_ref().unwrap().mtp_kv_only_graph.is_none() {
            self.stream.synchronize()?;
            self.stream.begin_capture()?;
            self.enqueue_mtp_kernels(true, false)?;
            let g = self.stream.end_capture()?;
            self.mtp.as_mut().unwrap().mtp_kv_only_graph = Some(g);
        }

        self.mtp
            .as_ref()
            .unwrap()
            .mtp_kv_only_graph
            .as_ref()
            .unwrap()
            .launch(&self.stream)?;
        self.mtp.as_mut().unwrap().seq_pos = mtp_pos + 1;
        Ok(())
    }

    // ==================== Batch-2 Speculative Verify (Full 40-Layer HIP Graph) ====================

    fn run_hc_pre2(&self, hc: &GpuHyperConnection) -> Result<()> {
        let tc = &self.config.text_config;
        let eps = tc.rms_norm_eps as f32;
        self.ops.rmsnorm_grouped2_f32_bf16w(
            &self.stream,
            &self.hc_streams2,
            &hc.hc_norm,
            &self.hc_normed2,
            tc.hc_count as u32,
            tc.hidden_size as u32,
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
                self.ops.hc_down_inject2_q4g64_f32(
                    &self.stream,
                    dq,
                    ds,
                    wi,
                    ds,
                    &self.hc_normed2,
                    &self.hc_lowrank2,
                    &self.hc_inj_logits2,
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
                self.ops.hc_down_inject2_q8g32_f32(
                    &self.stream,
                    dq,
                    ds,
                    wi,
                    &self.hc_normed2,
                    &self.hc_lowrank2,
                    &self.hc_inj_logits2,
                    *md,
                    *mi,
                    *k,
                    1.0 / (tc.hc_count as f32),
                )?;
                ran_inject = true;
            }
            (GpuLinear::Q4G64 { qs, scales, m, k }, _) => {
                self.ops.gemv2_q4g64_silu_scale_f32(
                    &self.stream,
                    qs,
                    scales,
                    &self.hc_normed2,
                    &self.hc_lowrank2,
                    *m,
                    *k,
                    1.0 / (tc.hc_count as f32),
                )?;
            }
            _ => {
                hc.down
                    .matvec2(&self.ops, &self.stream, &self.hc_normed2, &self.hc_lowrank2)?;
                self.ops.silu_div_inplace_f32(
                    &self.stream,
                    &self.hc_lowrank2,
                    1.0 / (tc.hc_count as f32),
                    (2 * tc.hc_lowrank) as u32,
                )?;
            }
        }
        match &hc.up {
            GpuLinear::Q4G64 { qs, scales, .. } => {
                self.ops.hc_up_gated_mean2_q4g64_f32(
                    &self.stream,
                    qs,
                    scales,
                    &self.hc_lowrank2,
                    &self.hc_normed2,
                    &self.block_in2,
                    tc.hc_count as u32,
                    tc.hidden_size as u32,
                    tc.hc_lowrank as u32,
                )?;
            }
            GpuLinear::Q8G32 { qs, scales, .. } => {
                self.ops.hc_up_gated_mean2_q8g32_f32(
                    &self.stream,
                    qs,
                    scales,
                    &self.hc_lowrank2,
                    &self.hc_normed2,
                    &self.block_in2,
                    tc.hc_count as u32,
                    tc.hidden_size as u32,
                    tc.hc_lowrank as u32,
                )?;
            }
            _ => {
                hc.up.matvec2(
                    &self.ops,
                    &self.stream,
                    &self.hc_lowrank2,
                    &self.hc_up_logits2,
                )?;
                self.ops.hc_gated_mean2_f32(
                    &self.stream,
                    &self.hc_normed2,
                    &self.hc_up_logits2,
                    &self.block_in2,
                    tc.hc_count as u32,
                    tc.hidden_size as u32,
                )?;
            }
        }
        if !ran_inject
            && let Some(ref inj) = hc.block_inject
        {
            inj.matvec2(
                &self.ops,
                &self.stream,
                &self.hc_normed2,
                &self.hc_inj_logits2,
            )?;
        }
        Ok(())
    }

    fn run_shared_expert2(&self, mlp: &GpuMoeWeights) -> Result<()> {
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
            self.ops.shared_gate_up_swiglu2_q4g64_f32(
                &self.stream,
                gq,
                gs,
                uq,
                us,
                &self.block_in2,
                &self.shared_act_buf2,
                inter,
                hidden,
            )?;
            mlp.shared_expert_gate.matvec2(
                &self.ops,
                &self.stream,
                &self.block_in2,
                &self.shared_scalar2,
            )?;
            self.ops.shared_down_add_gated2_q4g64_f32(
                &self.stream,
                dq,
                ds,
                &self.shared_act_buf2,
                &self.shared_scalar2,
                &self.block_out2,
                hidden,
                inter,
            )?;
            Ok(())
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
            self.ops.shared_gate_up_swiglu2_q8g32_f32(
                &self.stream,
                gq,
                gs,
                uq,
                us,
                &self.block_in2,
                &self.shared_act_buf2,
                inter,
                hidden,
            )?;
            mlp.shared_expert_gate.matvec2(
                &self.ops,
                &self.stream,
                &self.block_in2,
                &self.shared_scalar2,
            )?;
            self.ops.shared_down_add_gated2_q8g32_f32(
                &self.stream,
                dq,
                ds,
                &self.shared_act_buf2,
                &self.shared_scalar2,
                &self.block_out2,
                hidden,
                inter,
            )?;
            Ok(())
        } else {
            mlp.shared_gate
                .matvec2(&self.ops, &self.stream, &self.block_in2, &self.shared_act_buf2)?;
            mlp.shared_up.matvec2(
                &self.ops,
                &self.stream,
                &self.block_in2,
                &self.prefill_scratch.shared_up_buf,
            )?;
            self.ops.swiglu_mul_batch_f32(
                &self.stream,
                &self.shared_act_buf2,
                &self.prefill_scratch.shared_up_buf,
                2 * inter,
            )?;
            mlp.shared_expert_gate.matvec2(
                &self.ops,
                &self.stream,
                &self.block_in2,
                &self.shared_scalar2,
            )?;
            mlp.shared_down.matvec2(
                &self.ops,
                &self.stream,
                &self.shared_act_buf2,
                &self.prefill_scratch.shared_down_buf,
            )?;
            self.ops.add_gated_residual_batch_f32(
                &self.stream,
                &self.block_out2,
                &self.prefill_scratch.shared_down_buf,
                &self.shared_scalar2,
                2,
                hidden,
            )?;
            Ok(())
        }
    }

    fn enqueue_verify2_kernels(&self, has_ple_layer: Option<usize>) -> Result<()> {
        let tc = &self.config.text_config;
        let hidden = tc.hidden_size as u32;
        let hc_count = tc.hc_count as u32;
        let eps = tc.rms_norm_eps as f32;

        // 1. Batch-2 embedding lookup -> repeat across 4 HC streams
        self.ops.embed_lookup_bf16_to_f32(
            &self.stream,
            &self.embed_tokens,
            &self.token_ids2_dev,
            &self.block_in2,
            2,
            hidden,
        )?;
        self.ops.repeat_streams2_f32(
            &self.stream,
            &self.block_in2,
            &self.hc_streams2,
            hc_count,
            hidden,
        )?;

        // 2. 40 Decoder layers (weight-sharing Batch-2 + state snapshot after token 0!)
        for layer_idx in 0..self.layers.len() {
            if has_ple_layer == Some(layer_idx) {
                let ple = self.layers[layer_idx].ple.as_ref().unwrap();
                ple.key_proj
                    .matvec2(&self.ops, &self.stream, &self.ple_embed2, &self.ple_key2)?;
                ple.value_proj
                    .matvec2(&self.ops, &self.stream, &self.ple_embed2, &self.ple_val2)?;
                self.ops.rmsnorm_grouped2_f32_bf16w(
                    &self.stream,
                    &self.ple_key2,
                    &ple.norm_key,
                    &self.ple_key_norm2,
                    hc_count,
                    hidden,
                    eps,
                    1.0,
                )?;
                self.ops.rmsnorm_grouped2_f32_bf16w(
                    &self.stream,
                    &self.hc_streams2,
                    &ple.norm_query,
                    &self.ple_query_norm2,
                    hc_count,
                    hidden,
                    eps,
                    1.0,
                )?;
                self.ops.ple_gated_value2_f32(
                    &self.stream,
                    &self.ple_key_norm2,
                    &self.ple_query_norm2,
                    &self.ple_val2,
                    &self.ple_gated2,
                    hc_count,
                    hidden,
                )?;
                self.ops.rmsnorm_grouped2_f32_bf16w(
                    &self.stream,
                    &self.ple_gated2,
                    &ple.norm_conv,
                    &self.ple_gated_norm2,
                    hc_count,
                    hidden,
                    eps,
                    1.0,
                )?;
                self.ops.dilated_conv1d_step2_spec_f32_bf16w(
                    &self.stream,
                    &self.ple_gated_norm2,
                    &ple.conv_state,
                    &ple.conv_backup,
                    &ple.conv1d,
                    &self.ple_conv_out2,
                    hc_count * hidden,
                    tc.ple_conv_kernel_size as u32,
                    tc.ngram_size as u32,
                )?;
                self.ops.vec_axpy_f32(
                    &self.stream,
                    &self.hc_streams2,
                    &self.ple_gated2,
                    1.0,
                    2 * hc_count * hidden,
                )?;
                self.ops.vec_axpy_f32(
                    &self.stream,
                    &self.hc_streams2,
                    &self.ple_conv_out2,
                    1.0,
                    2 * hc_count * hidden,
                )?;
            }

            self.run_hc_pre2(&self.layers[layer_idx].attn_hc)?;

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
                        self.ops.lin_in_proj_qkvzab2_q4g64_f32(
                            &self.stream,
                            qq, qs, zq, zs, aq, as_, bq, bs,
                            &self.block_in2,
                            &self.lin_qkv2, &self.lin_z2, &self.lin_a2, &self.lin_b2,
                            *mq, *mz, *ma, *mb, *k,
                        )?;
                    } else if let (
                        GpuLinear::Q8G32 { qs: qq, scales: qs, m: mq, k },
                        GpuLinear::Q8G32 { qs: zq, scales: zs, m: mz, .. },
                        GpuLinear::Q8G32 { qs: aq, scales: as_, m: ma, .. },
                        GpuLinear::Q8G32 { qs: bq, scales: bs, m: mb, .. },
                    ) = (&w.in_proj_qkv, &w.in_proj_z, &w.in_proj_a, &w.in_proj_b)
                    {
                        self.ops.lin_in_proj_qkvzab2_q8g32_f32(
                            &self.stream,
                            qq, qs, zq, zs, aq, as_, bq, bs,
                            &self.block_in2,
                            &self.lin_qkv2, &self.lin_z2, &self.lin_a2, &self.lin_b2,
                            *mq, *mz, *ma, *mb, *k,
                        )?;
                    } else {
                        w.in_proj_qkv
                            .matvec2(&self.ops, &self.stream, &self.block_in2, &self.lin_qkv2)?;
                        w.in_proj_z
                            .matvec2(&self.ops, &self.stream, &self.block_in2, &self.lin_z2)?;
                        w.in_proj_a
                            .matvec2(&self.ops, &self.stream, &self.block_in2, &self.lin_a2)?;
                        w.in_proj_b
                            .matvec2(&self.ops, &self.stream, &self.block_in2, &self.lin_b2)?;
                    }

                    self.ops.causal_conv1d_step2_spec_f32_bf16w(
                        &self.stream,
                        &self.lin_qkv2,
                        &self.linear_states.conv_states[*pool_idx],
                        &self.linear_states.conv_backups[*pool_idx],
                        &w.conv1d,
                        &self.lin_conv_out2,
                        conv_ch,
                        tc.linear_conv_kernel_dim as u32,
                    )?;
                    self.ops.deltanet_decay_beta2_f32(
                        &self.stream,
                        &self.lin_a2,
                        &self.lin_b2,
                        &w.a_log,
                        &w.dt_bias,
                        &self.lin_decay2,
                        &self.lin_beta2,
                        tc.linear_num_value_heads as u32,
                    )?;
                    if tc.linear_key_head_dim == 128 && tc.linear_value_head_dim == 128 {
                        self.ops.gated_deltanet_rmsnorm_step2_spec_f32(
                            &self.stream,
                            &self.lin_conv_out2,
                            &self.lin_decay2,
                            &self.lin_beta2,
                            &self.lin_z2,
                            &w.norm,
                            &self.linear_states.ssm_states[*pool_idx],
                            &self.linear_states.ssm_backups[*pool_idx],
                            &self.lin_norm_out2,
                            tc.linear_num_key_heads as u32,
                            tc.linear_num_value_heads as u32,
                            eps,
                        )?;
                    } else {
                        self.ops.gated_deltanet_step2_spec_f32(
                            &self.stream,
                            &self.lin_conv_out2,
                            &self.lin_decay2,
                            &self.lin_beta2,
                            &self.linear_states.ssm_states[*pool_idx],
                            &self.linear_states.ssm_backups[*pool_idx],
                            &self.lin_attn_out2,
                            tc.linear_num_key_heads as u32,
                            tc.linear_num_value_heads as u32,
                            tc.linear_key_head_dim as u32,
                            tc.linear_value_head_dim as u32,
                            eps,
                        )?;
                        self.ops.rmsnorm_gated_sigmoid_f32_bf16w(
                            &self.stream,
                            &self.lin_attn_out2,
                            &self.lin_z2,
                            &w.norm,
                            &self.lin_norm_out2,
                            2 * tc.linear_num_value_heads as u32,
                            tc.linear_value_head_dim as u32,
                            eps,
                        )?;
                    }
                    w.out_proj.matvec2(
                        &self.ops,
                        &self.stream,
                        &self.lin_norm_out2,
                        &self.block_out2,
                    )?;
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
                        self.ops.full_qkv_proj2_q8g32_f32(
                            &self.stream,
                            qq, qs, kq, ks, vq, vs,
                            &self.block_in2,
                            &self.full_q_and_gate2, &self.full_k2, &self.full_v2,
                            *mq, *mk, *mv, *k,
                        )?;
                        self.ops.split_q_gate_f32(
                            &self.stream,
                            &self.full_q_and_gate2,
                            &self.full_q2,
                            &self.full_gate2,
                            2 * nqh,
                            hd,
                        )?;
                    } else {
                        w.q_proj.matvec2(
                            &self.ops,
                            &self.stream,
                            &self.block_in2,
                            &self.full_q_and_gate2,
                        )?;
                        self.ops.split_q_gate_f32(
                            &self.stream,
                            &self.full_q_and_gate2,
                            &self.full_q2,
                            &self.full_gate2,
                            2 * nqh,
                            hd,
                        )?;
                        w.k_proj
                            .matvec2(&self.ops, &self.stream, &self.block_in2, &self.full_k2)?;
                        w.v_proj
                            .matvec2(&self.ops, &self.stream, &self.block_in2, &self.full_v2)?;
                    }

                    self.ops.rmsnorm_grouped_f32_bf16w(
                        &self.stream,
                        &self.full_q2,
                        &w.q_norm,
                        &self.full_q2,
                        2 * nqh,
                        hd,
                        false,
                        eps,
                        1.0,
                    )?;
                    self.ops.rmsnorm_grouped_f32_bf16w(
                        &self.stream,
                        &self.full_k2,
                        &w.k_norm,
                        &self.full_k2,
                        2 * nkvh,
                        hd,
                        false,
                        eps,
                        1.0,
                    )?;

                    self.ops.mrope_interleaved_f32(
                        &self.stream,
                        &self.full_q2,
                        &self.rope_pos2_dev,
                        &self.rope_pos2_dev,
                        &self.rope_pos2_dev,
                        2,
                        nqh,
                        hd,
                        rot_dim,
                        tc.rope_parameters.mrope_section[1] as u32,
                        tc.rope_parameters.mrope_section[2] as u32,
                        theta,
                    )?;
                    self.ops.mrope_interleaved_f32(
                        &self.stream,
                        &self.full_k2,
                        &self.rope_pos2_dev,
                        &self.rope_pos2_dev,
                        &self.rope_pos2_dev,
                        2,
                        nkvh,
                        hd,
                        rot_dim,
                        tc.rope_parameters.mrope_section[1] as u32,
                        tc.rope_parameters.mrope_section[2] as u32,
                        theta,
                    )?;

                    self.append_kv_layer(
                        *pool_idx,
                        &self.full_k2,
                        &self.full_v2,
                        Some(&self.pos2_dev),
                        0,
                        2,
                    )?;
                    self.flash_decode_layer(
                        *pool_idx,
                        &self.full_q2,
                        &self.full_attn_out2,
                        Some(&self.pos2_dev),
                        0,
                        2,
                    )?;
                    self.ops.mul_sigmoid_inplace_f32(
                        &self.stream,
                        &self.full_attn_out2,
                        &self.full_gate2,
                        2 * nqh * hd,
                    )?;
                    w.o_proj.matvec2(
                        &self.ops,
                        &self.stream,
                        &self.full_attn_out2,
                        &self.block_out2,
                    )?;
                }
            }

            self.ops.hc_broadcast_inject2_f32(
                &self.stream,
                &self.hc_streams2,
                &self.block_out2,
                &self.hc_inj_logits2,
                hc_count,
                hidden,
            )?;

            self.run_hc_pre2(&self.layers[layer_idx].mlp_hc)?;

            let mlp = &self.layers[layer_idx].mlp;
            mlp.router
                .matvec2(&self.ops, &self.stream, &self.block_in2, &self.router_logits2)?;
            self.ops.moe_router_softmax_topk_f32(
                &self.stream,
                &self.router_logits2,
                &self.topk_indices2,
                &self.topk_weights2,
                2,
                tc.num_experts as u32,
                tc.num_experts_per_tok as u32,
                true,
            )?;
            match &mlp.experts {
                GpuMoeExperts::Q4G64 {
                    gu_qs,
                    gu_scales,
                    dn_qs,
                    dn_scales,
                } => {
                    self.ops.moe_topk_gate_up_swiglu2_q4g64(
                        &self.stream,
                        gu_qs,
                        gu_scales,
                        &self.block_in2,
                        &self.topk_indices2,
                        &self.moe_inter2,
                        tc.num_experts_per_tok as u32,
                        tc.moe_intermediate_size as u32,
                        hidden,
                    )?;
                    self.ops.moe_topk_down_accum2_q4g64(
                        &self.stream,
                        dn_qs,
                        dn_scales,
                        &self.moe_inter2,
                        &self.topk_indices2,
                        &self.topk_weights2,
                        &self.block_out2,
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
                    let ps = &self.prefill_scratch;
                    self.ops.moe_dedup_small_batch(
                        &self.stream,
                        &self.topk_indices2,
                        &self.topk_weights2,
                        &ps.moe_exp_tokens,
                        &ps.dedup_mask,
                        &ps.moe_exp_slots,
                        &ps.moe_exp_weights,
                        &ps.moe_exp_counts,
                        2,
                        tc.num_experts_per_tok as u32,
                    )?;
                    self.ops.moe_dedup_gate_up_swiglu_q8g32(
                        &self.stream,
                        gu_qs,
                        gu_scales,
                        &self.block_in2,
                        &ps.moe_exp_tokens,
                        &ps.dedup_mask,
                        &ps.moe_exp_slots,
                        &ps.moe_exp_counts,
                        &self.moe_inter2,
                        2,
                        tc.num_experts_per_tok as u32,
                        tc.moe_intermediate_size as u32,
                        hidden,
                    )?;
                    self.ops.moe_dedup_down_accum_q8g32(
                        &self.stream,
                        dn_qs,
                        dn_scales,
                        &self.moe_inter2,
                        &ps.moe_exp_tokens,
                        &ps.dedup_mask,
                        &ps.moe_exp_slots,
                        &ps.moe_exp_weights,
                        &ps.moe_exp_counts,
                        &self.block_out2,
                        2,
                        tc.num_experts_per_tok as u32,
                        hidden,
                        tc.moe_intermediate_size as u32,
                    )?;
                }
                GpuMoeExperts::Bf16 { .. } => {
                    bail!("Batch-2 speculative verify requires Q8_G32 or Q4_G64 MoE experts")
                }
            }

            self.run_shared_expert2(mlp)?;

            self.ops.hc_broadcast_inject2_f32(
                &self.stream,
                &self.hc_streams2,
                &self.block_out2,
                &self.hc_inj_logits2,
                hc_count,
                hidden,
            )?;
        }

        self.run_hc_pre2(&self.final_hc_mixer)?;
        self.lm_head
            .matvec2(&self.ops, &self.stream, &self.block_in2, &self.logits2_dev)?;
        self.ops.argmax2_f32(
            &self.stream,
            &self.logits2_dev,
            &self.argmax2_out_dev,
            tc.vocab_size as u32,
        )?;
        self.ops.topk_candidates_f32(
            &self.stream,
            &self.logits2_dev,
            &self.topk_idx_dev,
            &self.topk_val_dev,
            2,
            tc.vocab_size as u32,
        )?;
        Ok(())
    }

    /// Execute Batch-2 weight-sharing speculative verification for `(tok0, draft)` in a single
    /// captured HIP Graph launch. Returns `(v0, v1)` where:
    /// - `v0` is the exact greedy prediction after `tok0`
    /// - `v1` is the exact greedy prediction after `(tok0, draft)` (valid if `v0 == draft`)
    ///
    /// Caller MUST follow up with `commit_verify2_step(v0 == draft, draft)`.
    pub fn forward_verify2_greedy(&mut self, tok0: u32, draft: u32) -> Result<(u32, u32)> {
        let heads_per_ngram = self.config.text_config.heads_per_ngram;
        let mut has_ple_layer: Option<usize> = None;
        let mut ple_vec2_hold: Vec<f32> = Vec::new();
        for (li, layer) in self.layers.iter_mut().enumerate() {
            if let Some(ref mut ple) = layer.ple {
                ple_vec2_hold = ple.lookup_embedding2_f32(tok0, draft, heads_per_ngram);
                unsafe {
                    self.ple_embed2.copy_from_slice_async_on(&self.stream, &ple_vec2_hold)?;
                }
                has_ple_layer = Some(li);
                break;
            }
        }
        let toks = [tok0, draft];
        let p = self.seq_pos as i32;
        let rp = p + self.rope_pos_delta;
        let pos_arr = [p, p + 1];
        let rpos_arr = [rp, rp + 1];
        unsafe {
            self.token_ids2_dev.copy_from_slice_async_on(&self.stream, &toks)?;
            self.pos2_dev.copy_from_slice_async_on(&self.stream, &pos_arr)?;
            self.rope_pos2_dev.copy_from_slice_async_on(&self.stream, &rpos_arr)?;
        }

        if self.verify2_graph.is_none() {
            self.stream.synchronize()?;
            self.stream.begin_capture()?;
            self.enqueue_verify2_kernels(has_ple_layer)?;
            self.verify2_graph = Some(self.stream.end_capture()?);
        }

        self.verify2_graph.as_ref().unwrap().launch(&self.stream)?;
        let mut out = [0u32; 2];
        unsafe {
            self.argmax2_out_dev.copy_to_slice_async_on(&self.stream, &mut out)?;
        }
        self.stream.synchronize()?;
        drop(ple_vec2_hold);
        Ok((out[0], out[1]))
    }

    /// 复用同一个 Batch-2 `verify2_graph` 返回 `(logits0, logits1)`，供 `temperature > 0` 无损拒绝采样使用。
    pub fn forward_verify2_logits(&mut self, tok0: u32, draft: u32) -> Result<(Vec<f32>, Vec<f32>)> {
        let heads_per_ngram = self.config.text_config.heads_per_ngram;
        let mut has_ple_layer: Option<usize> = None;
        let mut ple_vec2_hold: Vec<f32> = Vec::new();
        for (li, layer) in self.layers.iter_mut().enumerate() {
            if let Some(ref mut ple) = layer.ple {
                ple_vec2_hold = ple.lookup_embedding2_f32(tok0, draft, heads_per_ngram);
                unsafe {
                    self.ple_embed2.copy_from_slice_async_on(&self.stream, &ple_vec2_hold)?;
                }
                has_ple_layer = Some(li);
                break;
            }
        }
        let toks = [tok0, draft];
        let p = self.seq_pos as i32;
        let rp = p + self.rope_pos_delta;
        let pos_arr = [p, p + 1];
        let rpos_arr = [rp, rp + 1];
        unsafe {
            self.token_ids2_dev.copy_from_slice_async_on(&self.stream, &toks)?;
            self.pos2_dev.copy_from_slice_async_on(&self.stream, &pos_arr)?;
            self.rope_pos2_dev.copy_from_slice_async_on(&self.stream, &rpos_arr)?;
        }

        if self.verify2_graph.is_none() {
            self.stream.synchronize()?;
            self.stream.begin_capture()?;
            self.enqueue_verify2_kernels(has_ple_layer)?;
            self.verify2_graph = Some(self.stream.end_capture()?);
        }

        self.verify2_graph.as_ref().unwrap().launch(&self.stream)?;
        let vocab = self.config.text_config.vocab_size;
        let mut both = vec![0.0f32; 2 * vocab];
        unsafe {
            self.logits2_dev.copy_to_slice_async_on(&self.stream, &mut both)?;
        }
        self.stream.synchronize()?;
        drop(ple_vec2_hold);
        let logits1 = both.split_off(vocab);
        Ok((both, logits1))
    }

    /// 复用同一个 Batch-2 `verify2_graph`，仅拷回 2×512 对 GPU Top-K 候选（8 KB），全程仅 1 次 `stream.synchronize()`！
    #[allow(clippy::type_complexity)]
    pub fn forward_verify2_topk(
        &mut self,
        tok0: u32,
        draft: u32,
    ) -> Result<(Vec<(u32, f32)>, Vec<(u32, f32)>)> {
        let heads_per_ngram = self.config.text_config.heads_per_ngram;
        let mut has_ple_layer: Option<usize> = None;
        let mut ple_vec2_hold: Vec<f32> = Vec::new();
        for (li, layer) in self.layers.iter_mut().enumerate() {
            if let Some(ref mut ple) = layer.ple {
                ple_vec2_hold = ple.lookup_embedding2_f32(tok0, draft, heads_per_ngram);
                unsafe {
                    self.ple_embed2.copy_from_slice_async_on(&self.stream, &ple_vec2_hold)?;
                }
                has_ple_layer = Some(li);
                break;
            }
        }
        let toks = [tok0, draft];
        let p = self.seq_pos as i32;
        let rp = p + self.rope_pos_delta;
        let pos_arr = [p, p + 1];
        let rpos_arr = [rp, rp + 1];
        unsafe {
            self.token_ids2_dev.copy_from_slice_async_on(&self.stream, &toks)?;
            self.pos2_dev.copy_from_slice_async_on(&self.stream, &pos_arr)?;
            self.rope_pos2_dev.copy_from_slice_async_on(&self.stream, &rpos_arr)?;
        }

        if self.verify2_graph.is_none() {
            self.stream.synchronize()?;
            self.stream.begin_capture()?;
            self.enqueue_verify2_kernels(has_ple_layer)?;
            self.verify2_graph = Some(self.stream.end_capture()?);
        }

        self.verify2_graph.as_ref().unwrap().launch(&self.stream)?;
        let mut rows = self.read_topk_rows(2)?;
        drop(ple_vec2_hold);
        let r1 = rows.pop().unwrap();
        let r0 = rows.pop().unwrap();
        Ok((r0, r1))
    }

    /// Commit or rollback states after `forward_verify2_greedy(tok0, draft)` (ZERO WDDM syncs!).
    /// Also prepares `self.hc_streams` for the next `mtp_draft_token` call!
    pub fn commit_verify2_step(&mut self, accepted: bool, _draft_tok: u32) -> Result<()> {
        let tc = &self.config.text_config;
        let hc_bytes = tc.hc_count * tc.hidden_size * 4;
        if accepted {
            // Fill skipped MTP KV slot at `self.seq_pos` asynchronously via D2D (~0.03 ms, 0 syncs!)
            if self.mtp.is_some() {
                self.hc_streams.copy_from_device_region_on(
                    &self.stream,
                    0,
                    &self.hc_streams2,
                    0,
                    hc_bytes,
                )?;
                let pos = self.seq_pos;
                self.mtp_fill_kv_only_async_d2d(1, 0, false, pos)?;
            }
            // Copy tok1's hidden state into `self.hc_streams` for next MTP draft
            self.hc_streams.copy_from_device_region_on(
                &self.stream,
                0,
                &self.hc_streams2,
                hc_bytes,
                hc_bytes,
            )?;
            self.seq_pos += 2;
            self.kv_cache.seq_len = self.seq_pos;
        } else {
            // Losslessly restore recurrent states (30x LinearAttn + Layer-1 PLE) on self.stream
            self.linear_states.restore_from_backup_on(&self.stream)?;
            for layer in &mut self.layers {
                if let Some(ref mut ple) = layer.ple {
                    ple.restore_from_backup_on(&self.stream)?;
                }
            }
            // Copy tok0's hidden state into `self.hc_streams` for next MTP draft
            self.hc_streams.copy_from_device_region_on(
                &self.stream,
                0,
                &self.hc_streams2,
                0,
                hc_bytes,
            )?;
            self.seq_pos += 1;
            self.kv_cache.seq_len = self.seq_pos;
        }
        Ok(())
    }


    // ==================== Batch-3 Multi-Step MTP K=2 Verify HIP Graph ====================

    fn enqueue_verify3_kernels(&self, has_ple_layer: Option<usize>) -> Result<()> {
        let tc = &self.config.text_config;
        let hidden = tc.hidden_size as u32;
        let hc_count = tc.hc_count as u32;
        let eps = tc.rms_norm_eps as f32;
        let ps = &self.prefill_scratch;
        let batch = 3u32;

        self.ops.embed_lookup_bf16_to_f32(
            &self.stream, &self.embed_tokens, &ps.token_ids, &ps.block_in, batch, hidden,
        )?;
        self.ops.repeat_streams_batch_f32(
            &self.stream, &ps.block_in, &ps.hc_streams, batch, hc_count, hidden,
        )?;

        for layer_idx in 0..self.layers.len() {
            if has_ple_layer == Some(layer_idx) {
                let ple = self.layers[layer_idx].ple.as_ref().unwrap();
                ple.key_proj
                    .matvec_batch(&self.ops, &self.stream, &ps.ple_embed, &ps.ple_key, batch)?;
                ple.value_proj
                    .matvec_batch(&self.ops, &self.stream, &ps.ple_embed, &ps.ple_val, batch)?;
                self.ops.rmsnorm_grouped_batch_f32_bf16w(
                    &self.stream, &ps.ple_key, &ple.norm_key, &ps.ple_key_norm,
                    batch, hc_count, hidden, eps, 1.0,
                )?;
                self.ops.rmsnorm_grouped_batch_f32_bf16w(
                    &self.stream, &ps.hc_streams, &ple.norm_query, &ps.ple_query_norm,
                    batch, hc_count, hidden, eps, 1.0,
                )?;
                self.ops.ple_gated_value_batch_f32(
                    &self.stream, &ps.ple_key_norm, &ps.ple_query_norm, &ps.ple_val, &ps.ple_gated,
                    batch, hc_count, hidden,
                )?;
                self.ops.rmsnorm_grouped_batch_f32_bf16w(
                    &self.stream, &ps.ple_gated, &ple.norm_conv, &ps.ple_gated_norm,
                    batch, hc_count, hidden, eps, 1.0,
                )?;
                self.ops.dilated_conv1d_step3_spec_f32_bf16w(
                    &self.stream,
                    &ps.ple_gated_norm, &ple.conv_state, &ple.conv_backup, &ple.conv_backup1,
                    &ple.conv1d, &ps.ple_conv_out,
                    hc_count * hidden, tc.ple_conv_kernel_size as u32, tc.ngram_size as u32,
                )?;
                self.ops.vec_axpy_f32(
                    &self.stream, &ps.hc_streams, &ps.ple_gated, 1.0, batch * hc_count * hidden,
                )?;
                self.ops.vec_axpy_f32(
                    &self.stream, &ps.hc_streams, &ps.ple_conv_out, 1.0, batch * hc_count * hidden,
                )?;
            }

            self.run_hc_pre_batch(&self.layers[layer_idx].attn_hc, batch)?;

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

                    self.ops.causal_conv1d_step3_spec_f32_bf16w(
                        &self.stream,
                        &ps.lin_qkv,
                        &self.linear_states.conv_states[*pool_idx],
                        &self.linear_states.conv_backups[*pool_idx],
                        &self.linear_states.conv_backups1[*pool_idx],
                        &w.conv1d,
                        &ps.lin_conv_out,
                        conv_ch,
                    )?;
                    self.ops.deltanet_decay_beta_batch_f32(
                        &self.stream,
                        &ps.lin_a, &ps.lin_b, &w.a_log, &w.dt_bias,
                        &ps.lin_decay, &ps.lin_beta,
                        batch, tc.linear_num_value_heads as u32,
                    )?;
                    self.ops.gated_deltanet_rmsnorm_step3_spec_f32(
                        &self.stream,
                        &ps.lin_conv_out, &ps.lin_decay, &ps.lin_beta,
                        &ps.lin_z, &w.norm,
                        &self.linear_states.ssm_states[*pool_idx],
                        &self.linear_states.ssm_backups[*pool_idx],
                        &self.linear_states.ssm_backups1[*pool_idx],
                        &ps.lin_norm_out,
                        tc.linear_num_key_heads as u32,
                        tc.linear_num_value_heads as u32,
                        eps,
                    )?;
                    w.out_proj.matvec_batch(&self.ops, &self.stream, &ps.lin_norm_out, &ps.block_out, batch)?;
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
                        w.q_proj.matvec_batch(&self.ops, &self.stream, &ps.block_in, &ps.full_q_and_gate, batch)?;
                        self.ops.split_q_gate_f32(
                            &self.stream, &ps.full_q_and_gate, &ps.full_q, &ps.full_gate, batch * nqh, hd,
                        )?;
                        w.k_proj.matvec_batch(&self.ops, &self.stream, &ps.block_in, &ps.full_k, batch)?;
                        w.v_proj.matvec_batch(&self.ops, &self.stream, &ps.block_in, &ps.full_v, batch)?;
                    }

                    self.ops.rmsnorm_grouped_f32_bf16w(
                        &self.stream, &ps.full_q, &w.q_norm, &ps.full_q, batch * nqh, hd, false, eps, 1.0,
                    )?;
                    self.ops.rmsnorm_grouped_f32_bf16w(
                        &self.stream, &ps.full_k, &w.k_norm, &ps.full_k, batch * nkvh, hd, false, eps, 1.0,
                    )?;
                    self.ops.mrope_interleaved_f32(
                        &self.stream, &ps.full_q, &ps.pos_t, &ps.pos_t, &ps.pos_t,
                        batch, nqh, hd, rot_dim,
                        tc.rope_parameters.mrope_section[1] as u32,
                        tc.rope_parameters.mrope_section[2] as u32,
                        theta,
                    )?;
                    self.ops.mrope_interleaved_f32(
                        &self.stream, &ps.full_k, &ps.pos_t, &ps.pos_t, &ps.pos_t,
                        batch, nkvh, hd, rot_dim,
                        tc.rope_parameters.mrope_section[1] as u32,
                        tc.rope_parameters.mrope_section[2] as u32,
                        theta,
                    )?;
                    self.append_kv_layer(
                        *pool_idx,
                        &ps.full_k,
                        &ps.full_v,
                        Some(&self.pos3_dev),
                        0,
                        3,
                    )?;
                    self.flash_decode_layer(
                        *pool_idx,
                        &ps.full_q,
                        &ps.full_attn_out,
                        Some(&self.pos3_dev),
                        0,
                        3,
                    )?;
                    self.ops.mul_sigmoid_inplace_f32(
                        &self.stream, &ps.full_attn_out, &ps.full_gate, batch * nqh * hd,
                    )?;
                    w.o_proj.matvec_batch(
                        &self.ops, &self.stream, &ps.full_attn_out, &ps.block_out, batch,
                    )?;
                }
            }

            self.ops.hc_broadcast_inject_batch_f32(
                &self.stream, &ps.hc_streams, &ps.block_out, &ps.hc_inj_logits, batch, hc_count, hidden,
            )?;

            self.run_hc_pre_batch(&self.layers[layer_idx].mlp_hc, batch)?;

            let mlp = &self.layers[layer_idx].mlp;
            mlp.router
                .matvec_batch(&self.ops, &self.stream, &ps.block_in, &ps.router_logits, batch)?;
            self.ops.moe_router_softmax_topk_f32(
                &self.stream,
                &ps.router_logits, &ps.topk_indices, &ps.topk_weights,
                batch, tc.num_experts as u32, tc.num_experts_per_tok as u32, true,
            )?;
            match &mlp.experts {
                GpuMoeExperts::Q4G64 { gu_qs, gu_scales, dn_qs, dn_scales } => {
                    self.ops.moe_topk_gate_up_swiglu_batch_q4g64(
                        &self.stream, gu_qs, gu_scales, &ps.block_in, &ps.topk_indices, &ps.moe_inter,
                        batch, tc.num_experts_per_tok as u32, tc.moe_intermediate_size as u32, hidden,
                    )?;
                    self.ops.moe_topk_down_accum_batch_q4g64(
                        &self.stream, dn_qs, dn_scales, &ps.moe_inter, &ps.topk_indices, &ps.topk_weights,
                        &ps.block_out, batch, tc.num_experts_per_tok as u32, hidden, tc.moe_intermediate_size as u32,
                    )?;
                }
                GpuMoeExperts::Q8G32 { gu_qs, gu_scales, dn_qs, dn_scales } => {
                    self.ops.moe_dedup_small_batch(
                        &self.stream,
                        &ps.topk_indices,
                        &ps.topk_weights,
                        &ps.moe_exp_tokens,
                        &ps.dedup_mask,
                        &ps.moe_exp_slots,
                        &ps.moe_exp_weights,
                        &ps.moe_exp_counts,
                        batch,
                        tc.num_experts_per_tok as u32,
                    )?;
                    self.ops.moe_dedup_gate_up_swiglu_q8g32(
                        &self.stream,
                        gu_qs, gu_scales,
                        &ps.block_in,
                        &ps.moe_exp_tokens,
                        &ps.dedup_mask,
                        &ps.moe_exp_slots,
                        &ps.moe_exp_counts,
                        &ps.moe_inter,
                        batch, tc.num_experts_per_tok as u32, tc.moe_intermediate_size as u32, hidden,
                    )?;
                    self.ops.moe_dedup_down_accum_q8g32(
                        &self.stream,
                        dn_qs, dn_scales,
                        &ps.moe_inter,
                        &ps.moe_exp_tokens,
                        &ps.dedup_mask,
                        &ps.moe_exp_slots,
                        &ps.moe_exp_weights,
                        &ps.moe_exp_counts,
                        &ps.block_out,
                        batch, tc.num_experts_per_tok as u32, hidden, tc.moe_intermediate_size as u32,
                    )?;
                }
                GpuMoeExperts::Bf16 { .. } => bail!("Batch-3 verify requires Q8_G32 or Q4_G64 MoE experts"),
            }

            if let (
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
                mlp.shared_gate.matvec_batch(
                    &self.ops, &self.stream, &ps.block_in, &ps.shared_act_buf, batch,
                )?;
                mlp.shared_up.matvec_batch(
                    &self.ops, &self.stream, &ps.block_in, &ps.shared_up_buf, batch,
                )?;
                self.ops.swiglu_mul_batch_f32(
                    &self.stream,
                    &ps.shared_act_buf,
                    &ps.shared_up_buf,
                    batch * tc.shared_expert_intermediate_size as u32,
                )?;
                mlp.shared_expert_gate.matvec_batch(
                    &self.ops, &self.stream, &ps.block_in, &ps.shared_scalar, batch,
                )?;
                mlp.shared_down.matvec_batch(
                    &self.ops, &self.stream, &ps.shared_act_buf, &ps.shared_down_buf, batch,
                )?;
                self.ops.add_gated_residual_batch_f32(
                    &self.stream, &ps.block_out, &ps.shared_down_buf, &ps.shared_scalar, batch, hidden,
                )?;
            }

            self.ops.hc_broadcast_inject_batch_f32(
                &self.stream, &ps.hc_streams, &ps.block_out, &ps.hc_inj_logits, batch, hc_count, hidden,
            )?;
        }

        self.run_hc_pre_batch(&self.final_hc_mixer, batch)?;
        self.lm_head
            .matvec_batch(&self.ops, &self.stream, &ps.block_in, &self.logits3_dev, batch)?;
        self.ops.argmax3_f32(
            &self.stream, &self.logits3_dev, &self.argmax3_out_dev, tc.vocab_size as u32,
        )?;
        self.ops.topk_candidates_f32(
            &self.stream,
            &self.logits3_dev,
            &self.topk_idx_dev,
            &self.topk_val_dev,
            3,
            tc.vocab_size as u32,
        )?;
        Ok(())
    }

    /// Queue the lightweight 0.03 ms `mtp_kv_only_graph` for `(mtp_tok_arr[0], mtp_pos_arr[0])`
    /// without synchronizing `self.stream` (caller keeps arrays alive until the subsequent sync!).
    unsafe fn enqueue_mtp_prev_kv_fill_async(
        &mut self,
        mtp_tok_arr: &[u32; 1],
        mtp_pos_arr: &[i32; 1],
    ) -> Result<()> {
        let Some(needs_capture) = self.mtp.as_ref().map(|m| m.mtp_kv_only_graph.is_none()) else {
            return Ok(());
        };
        if needs_capture {
            self.token_id_dev.copy_from_slice_on(&self.stream, mtp_tok_arr)?;
            self.pos_dev.copy_from_slice_on(&self.stream, mtp_pos_arr)?;
            self.stream.begin_capture()?;
            self.enqueue_mtp_kernels(true, false)?;
            let g = self.stream.end_capture()?;
            if let Some(m) = self.mtp.as_mut() {
                m.mtp_kv_only_graph = Some(g);
            }
        } else {
            unsafe {
                self.token_id_dev.copy_from_slice_async_on(&self.stream, mtp_tok_arr)?;
                self.pos_dev.copy_from_slice_async_on(&self.stream, mtp_pos_arr)?;
            }
        }
        if let Some(m) = self.mtp.as_mut() {
            if let Some(g) = m.mtp_kv_only_graph.as_ref() {
                g.launch(&self.stream)?;
            }
            m.seq_pos = self.seq_pos;
        }
        Ok(())
    }

    /// Execute Batch-3 weight-sharing speculative verification for `(tok0, d1, d2)` in a single
    /// captured HIP Graph launch with ONLY 1 WDDM `stream.synchronize()`! Returns `(v0, v1, v2)`.
    /// When `fill_mtp_prev_kv` is true (e.g. Prompt-Lookup skipped `mtp_draft_token`), queues the
    /// lightweight 0.03 ms `mtp_kv_only_graph` for `(tok0, seq_pos - 1)` on the same stream with 0 extra syncs!
    pub fn forward_verify3_greedy(&mut self, tok0: u32, d1: u32, d2: u32) -> Result<(u32, u32, u32)> {
        self.forward_verify3_greedy_impl(tok0, d1, d2, false)
    }

    pub fn forward_verify3_greedy_skip_mtp(
        &mut self,
        tok0: u32,
        d1: u32,
        d2: u32,
    ) -> Result<(u32, u32, u32)> {
        self.forward_verify3_greedy_impl(tok0, d1, d2, true)
    }

    fn forward_verify3_greedy_impl(
        &mut self,
        tok0: u32,
        d1: u32,
        d2: u32,
        fill_mtp_prev_kv: bool,
    ) -> Result<(u32, u32, u32)> {
        let heads_per_ngram = self.config.text_config.heads_per_ngram;
        let mut has_ple_layer: Option<usize> = None;
        let mut ple_vec3_hold: Vec<f32> = Vec::new();
        for (li, layer) in self.layers.iter_mut().enumerate() {
            if let Some(ref mut ple) = layer.ple {
                ple_vec3_hold = ple.lookup_embedding3_f32(tok0, d1, d2, heads_per_ngram);
                unsafe {
                    self.prefill_scratch.ple_embed.copy_from_slice_async_on(&self.stream, &ple_vec3_hold)?;
                }
                has_ple_layer = Some(li);
                break;
            }
        }
        let toks = [tok0, d1, d2];
        let p = self.seq_pos as i32;
        let rp = p + self.rope_pos_delta;
        let pos_arr = [p, p + 1, p + 2];
        let rpos_arr = [rp, rp + 1, rp + 2];
        let mtp_tok_arr = [tok0];
        let mtp_pos_arr = [p - 1];
        unsafe {
            self.prefill_scratch.token_ids.copy_from_slice_async_on(&self.stream, &toks)?;
            self.pos3_dev.copy_from_slice_async_on(&self.stream, &pos_arr)?;
            self.prefill_scratch.pos_t.copy_from_slice_async_on(&self.stream, &rpos_arr)?;
        }

        if fill_mtp_prev_kv && self.seq_pos > 0 {
            unsafe {
                self.enqueue_mtp_prev_kv_fill_async(&mtp_tok_arr, &mtp_pos_arr)?;
            }
        }

        if self.verify3_graph.is_none() {
            self.stream.synchronize()?;
            self.stream.begin_capture()?;
            self.enqueue_verify3_kernels(has_ple_layer)?;
            self.verify3_graph = Some(self.stream.end_capture()?);
        }

        self.verify3_graph.as_ref().unwrap().launch(&self.stream)?;
        let mut out = [0u32; 3];
        unsafe {
            self.argmax3_out_dev.copy_to_slice_async_on(&self.stream, &mut out)?;
        }
        self.stream.synchronize()?;
        drop(ple_vec3_hold);
        Ok((out[0], out[1], out[2]))
    }

    /// 复用同一个 Batch-3 `verify3_graph`，返回 3 组 GPU Top-512 候选（12 KB），全程仅 1 次 `stream.synchronize()`！
    #[allow(clippy::type_complexity)]
    pub fn forward_verify3_topk(
        &mut self,
        tok0: u32,
        d1: u32,
        d2: u32,
    ) -> Result<(Vec<(u32, f32)>, Vec<(u32, f32)>, Vec<(u32, f32)>)> {
        self.forward_verify3_topk_impl(tok0, d1, d2, false)
    }

    #[allow(clippy::type_complexity)]
    pub fn forward_verify3_topk_skip_mtp(
        &mut self,
        tok0: u32,
        d1: u32,
        d2: u32,
    ) -> Result<(Vec<(u32, f32)>, Vec<(u32, f32)>, Vec<(u32, f32)>)> {
        self.forward_verify3_topk_impl(tok0, d1, d2, true)
    }

    #[allow(clippy::type_complexity)]
    fn forward_verify3_topk_impl(
        &mut self,
        tok0: u32,
        d1: u32,
        d2: u32,
        fill_mtp_prev_kv: bool,
    ) -> Result<(Vec<(u32, f32)>, Vec<(u32, f32)>, Vec<(u32, f32)>)> {
        let heads_per_ngram = self.config.text_config.heads_per_ngram;
        let mut has_ple_layer: Option<usize> = None;
        let mut ple_vec3_hold: Vec<f32> = Vec::new();
        for (li, layer) in self.layers.iter_mut().enumerate() {
            if let Some(ref mut ple) = layer.ple {
                ple_vec3_hold = ple.lookup_embedding3_f32(tok0, d1, d2, heads_per_ngram);
                unsafe {
                    self.prefill_scratch.ple_embed.copy_from_slice_async_on(&self.stream, &ple_vec3_hold)?;
                }
                has_ple_layer = Some(li);
                break;
            }
        }
        let toks = [tok0, d1, d2];
        let p = self.seq_pos as i32;
        let rp = p + self.rope_pos_delta;
        let pos_arr = [p, p + 1, p + 2];
        let rpos_arr = [rp, rp + 1, rp + 2];
        let mtp_tok_arr = [tok0];
        let mtp_pos_arr = [p - 1];
        unsafe {
            self.prefill_scratch.token_ids.copy_from_slice_async_on(&self.stream, &toks)?;
            self.pos3_dev.copy_from_slice_async_on(&self.stream, &pos_arr)?;
            self.prefill_scratch.pos_t.copy_from_slice_async_on(&self.stream, &rpos_arr)?;
        }

        if fill_mtp_prev_kv && self.seq_pos > 0 {
            unsafe {
                self.enqueue_mtp_prev_kv_fill_async(&mtp_tok_arr, &mtp_pos_arr)?;
            }
        }

        if self.verify3_graph.is_none() {
            self.stream.synchronize()?;
            self.stream.begin_capture()?;
            self.enqueue_verify3_kernels(has_ple_layer)?;
            self.verify3_graph = Some(self.stream.end_capture()?);
        }

        self.verify3_graph.as_ref().unwrap().launch(&self.stream)?;
        let mut rows = self.read_topk_rows(3)?;
        drop(ple_vec3_hold);
        let r2 = rows.pop().unwrap();
        let r1 = rows.pop().unwrap();
        let r0 = rows.pop().unwrap();
        Ok((r0, r1, r2))
    }

    /// Commit or 2-level rollback after `forward_verify3_*` (ZERO WDDM syncs — 100% async D2D!).
    /// `accepted_drafts`:
    /// - `2`: both `d1` and `d2` accepted (3 tokens emitted!)
    /// - `1`: `d1` accepted, `d2` rejected (2 tokens emitted, rollback to `backup1`)
    /// - `0`: `d1` rejected (1 token emitted, rollback to `backup0`)
    pub fn commit_verify3_step(&mut self, accepted_drafts: usize, _d1: u32, _d2: u32) -> Result<()> {
        let tc = &self.config.text_config;
        let hc_bytes = tc.hc_count * tc.hidden_size * 4;
        match accepted_drafts {
            2 => {
                if self.mtp.is_some() {
                    let pos = self.seq_pos;
                    self.hc_streams.copy_from_device_region_on(
                        &self.stream, 0, &self.prefill_scratch.hc_streams, 0, hc_bytes,
                    )?;
                    self.mtp_fill_kv_only_async_d2d(1, 0, true, pos)?;
                    self.hc_streams.copy_from_device_region_on(
                        &self.stream, 0, &self.prefill_scratch.hc_streams, hc_bytes, hc_bytes,
                    )?;
                    self.mtp_fill_kv_only_async_d2d(2, 1, true, pos + 1)?;
                }
                self.hc_streams.copy_from_device_region_on(
                    &self.stream, 0, &self.prefill_scratch.hc_streams, hc_bytes * 2, hc_bytes,
                )?;
                self.seq_pos += 3;
                self.kv_cache.seq_len = self.seq_pos;
            }
            1 => {
                self.linear_states.restore_from_backup1_on(&self.stream)?;
                for layer in &mut self.layers {
                    if let Some(ref mut ple) = layer.ple {
                        ple.restore_from_backup1_on(&self.stream)?;
                    }
                }
                if self.mtp.is_some() {
                    let pos = self.seq_pos;
                    self.hc_streams.copy_from_device_region_on(
                        &self.stream, 0, &self.prefill_scratch.hc_streams, 0, hc_bytes,
                    )?;
                    self.mtp_fill_kv_only_async_d2d(1, 0, true, pos)?;
                }
                self.hc_streams.copy_from_device_region_on(
                    &self.stream, 0, &self.prefill_scratch.hc_streams, hc_bytes, hc_bytes,
                )?;
                self.seq_pos += 2;
                self.kv_cache.seq_len = self.seq_pos;
            }
            _ => {
                self.linear_states.restore_from_backup_on(&self.stream)?;
                for layer in &mut self.layers {
                    if let Some(ref mut ple) = layer.ple {
                        ple.restore_from_backup_on(&self.stream)?;
                    }
                }
                self.hc_streams.copy_from_device_region_on(
                    &self.stream, 0, &self.prefill_scratch.hc_streams, 0, hc_bytes,
                )?;
                self.seq_pos += 1;
                self.kv_cache.seq_len = self.seq_pos;
            }
        }
        Ok(())
    }

    // ==================== Batch-6 (K=5) Prompt-Lookup / Multi-Step Verify HIP Graph ====================

    fn enqueue_verify6_kernels(&self, has_ple_layer: Option<usize>) -> Result<()> {
        let tc = &self.config.text_config;
        let hidden = tc.hidden_size as u32;
        let hc_count = tc.hc_count as u32;
        let eps = tc.rms_norm_eps as f32;
        let ps = &self.prefill_scratch;
        let batch = 6u32;

        self.ops.embed_lookup_bf16_to_f32(
            &self.stream, &self.embed_tokens, &ps.token_ids, &ps.block_in, batch, hidden,
        )?;
        self.ops.repeat_streams_batch_f32(
            &self.stream, &ps.block_in, &ps.hc_streams, batch, hc_count, hidden,
        )?;

        for layer_idx in 0..self.layers.len() {
            if has_ple_layer == Some(layer_idx) {
                let ple = self.layers[layer_idx].ple.as_ref().unwrap();
                ple.key_proj
                    .matvec_batch(&self.ops, &self.stream, &ps.ple_embed, &ps.ple_key, batch)?;
                ple.value_proj
                    .matvec_batch(&self.ops, &self.stream, &ps.ple_embed, &ps.ple_val, batch)?;
                self.ops.rmsnorm_grouped_batch_f32_bf16w(
                    &self.stream, &ps.ple_key, &ple.norm_key, &ps.ple_key_norm,
                    batch, hc_count, hidden, eps, 1.0,
                )?;
                self.ops.rmsnorm_grouped_batch_f32_bf16w(
                    &self.stream, &ps.hc_streams, &ple.norm_query, &ps.ple_query_norm,
                    batch, hc_count, hidden, eps, 1.0,
                )?;
                self.ops.ple_gated_value_batch_f32(
                    &self.stream, &ps.ple_key_norm, &ps.ple_query_norm, &ps.ple_val, &ps.ple_gated,
                    batch, hc_count, hidden,
                )?;
                self.ops.rmsnorm_grouped_batch_f32_bf16w(
                    &self.stream, &ps.ple_gated, &ple.norm_conv, &ps.ple_gated_norm,
                    batch, hc_count, hidden, eps, 1.0,
                )?;
                // Save ple_gated_norm [6, 8192] for exact partial-accept conv replay (~196 KB)
                self.verify6_ple_norm_save.copy_from_device_region_on(
                    &self.stream,
                    0,
                    &ps.ple_gated_norm,
                    0,
                    (batch * hc_count * hidden) as usize * 4,
                )?;
                self.ops.dilated_conv1d_stepn_spec_f32_bf16w(
                    &self.stream,
                    &ps.ple_gated_norm, &ple.conv_state, &ple.conv_backup,
                    &ple.conv1d, &ps.ple_conv_out,
                    batch, hc_count * hidden, tc.ple_conv_kernel_size as u32, tc.ngram_size as u32,
                )?;
                self.ops.vec_axpy_f32(
                    &self.stream, &ps.hc_streams, &ps.ple_gated, 1.0, batch * hc_count * hidden,
                )?;
                self.ops.vec_axpy_f32(
                    &self.stream, &ps.hc_streams, &ps.ple_conv_out, 1.0, batch * hc_count * hidden,
                )?;
            }

            self.run_hc_pre_batch(&self.layers[layer_idx].attn_hc, batch)?;

            match &self.layers[layer_idx].attn {
                GpuAttnWeights::Linear { pool_idx, w } => {
                    let conv_ch = (tc.linear_num_key_heads * tc.linear_key_head_dim * 2
                        + tc.linear_num_value_heads * tc.linear_value_head_dim)
                        as u32;
                    let nvh = tc.linear_num_value_heads as u32;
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

                    // Save lin_qkv for exact partial-accept causal_conv1d replay
                    self.verify6_qkv_save[*pool_idx].copy_from_device_region_on(
                        &self.stream, 0, &ps.lin_qkv, 0, (batch * conv_ch) as usize * 4,
                    )?;
                    self.ops.causal_conv1d_stepn_spec_f32_bf16w(
                        &self.stream,
                        &ps.lin_qkv,
                        &self.linear_states.conv_states[*pool_idx],
                        &self.linear_states.conv_backups[*pool_idx],
                        &w.conv1d,
                        &ps.lin_conv_out,
                        batch,
                        conv_ch,
                    )?;
                    self.ops.deltanet_decay_beta_batch_f32(
                        &self.stream,
                        &ps.lin_a, &ps.lin_b, &w.a_log, &w.dt_bias,
                        &ps.lin_decay, &ps.lin_beta,
                        batch, nvh,
                    )?;
                    // Save conv_out + decay + beta for exact partial-accept DeltaNet replay
                    self.verify6_conv_out_save[*pool_idx].copy_from_device_region_on(
                        &self.stream, 0, &ps.lin_conv_out, 0, (batch * conv_ch) as usize * 4,
                    )?;
                    self.verify6_decay_save[*pool_idx].copy_from_device_region_on(
                        &self.stream, 0, &ps.lin_decay, 0, (batch * nvh) as usize * 4,
                    )?;
                    self.verify6_beta_save[*pool_idx].copy_from_device_region_on(
                        &self.stream, 0, &ps.lin_beta, 0, (batch * nvh) as usize * 4,
                    )?;
                    self.ops.gated_deltanet_rmsnorm_stepn_spec_f32(
                        &self.stream,
                        &ps.lin_conv_out, &ps.lin_decay, &ps.lin_beta,
                        &ps.lin_z, &w.norm,
                        &self.linear_states.ssm_states[*pool_idx],
                        &self.linear_states.ssm_backups[*pool_idx],
                        &ps.lin_norm_out,
                        batch,
                        tc.linear_num_key_heads as u32,
                        nvh,
                        eps,
                    )?;
                    w.out_proj.matvec_batch(&self.ops, &self.stream, &ps.lin_norm_out, &ps.block_out, batch)?;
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
                        w.q_proj.matvec_batch(&self.ops, &self.stream, &ps.block_in, &ps.full_q_and_gate, batch)?;
                        self.ops.split_q_gate_f32(
                            &self.stream, &ps.full_q_and_gate, &ps.full_q, &ps.full_gate, batch * nqh, hd,
                        )?;
                        w.k_proj.matvec_batch(&self.ops, &self.stream, &ps.block_in, &ps.full_k, batch)?;
                        w.v_proj.matvec_batch(&self.ops, &self.stream, &ps.block_in, &ps.full_v, batch)?;
                    }

                    self.ops.rmsnorm_grouped_f32_bf16w(
                        &self.stream, &ps.full_q, &w.q_norm, &ps.full_q, batch * nqh, hd, false, eps, 1.0,
                    )?;
                    self.ops.rmsnorm_grouped_f32_bf16w(
                        &self.stream, &ps.full_k, &w.k_norm, &ps.full_k, batch * nkvh, hd, false, eps, 1.0,
                    )?;
                    self.ops.mrope_interleaved_f32(
                        &self.stream, &ps.full_q, &ps.pos_t, &ps.pos_t, &ps.pos_t,
                        batch, nqh, hd, rot_dim,
                        tc.rope_parameters.mrope_section[1] as u32,
                        tc.rope_parameters.mrope_section[2] as u32,
                        theta,
                    )?;
                    self.ops.mrope_interleaved_f32(
                        &self.stream, &ps.full_k, &ps.pos_t, &ps.pos_t, &ps.pos_t,
                        batch, nkvh, hd, rot_dim,
                        tc.rope_parameters.mrope_section[1] as u32,
                        tc.rope_parameters.mrope_section[2] as u32,
                        theta,
                    )?;
                    self.append_kv_layer(*pool_idx, &ps.full_k, &ps.full_v, Some(&self.pos3_dev), 0, batch)?;
                    self.flash_decode_layer(*pool_idx, &ps.full_q, &ps.full_attn_out, Some(&self.pos3_dev), 0, batch)?;
                    self.ops.mul_sigmoid_inplace_f32(
                        &self.stream, &ps.full_attn_out, &ps.full_gate, batch * nqh * hd,
                    )?;
                    w.o_proj.matvec_batch(&self.ops, &self.stream, &ps.full_attn_out, &ps.block_out, batch)?;
                }
            }

            self.ops.hc_broadcast_inject_batch_f32(
                &self.stream, &ps.hc_streams, &ps.block_out, &ps.hc_inj_logits, batch, hc_count, hidden,
            )?;

            self.run_hc_pre_batch(&self.layers[layer_idx].mlp_hc, batch)?;

            let mlp = &self.layers[layer_idx].mlp;
            mlp.router.matvec_batch(&self.ops, &self.stream, &ps.block_in, &ps.router_logits, batch)?;
            self.ops.moe_router_softmax_topk_f32(
                &self.stream,
                &ps.router_logits, &ps.topk_indices, &ps.topk_weights,
                batch, tc.num_experts as u32, tc.num_experts_per_tok as u32, true,
            )?;
            match &mlp.experts {
                GpuMoeExperts::Q4G64 { gu_qs, gu_scales, dn_qs, dn_scales } => {
                    self.ops.moe_topk_gate_up_swiglu_batch_q4g64(
                        &self.stream, gu_qs, gu_scales, &ps.block_in, &ps.topk_indices, &ps.moe_inter,
                        batch, tc.num_experts_per_tok as u32, tc.moe_intermediate_size as u32, hidden,
                    )?;
                    self.ops.moe_topk_down_accum_batch_q4g64(
                        &self.stream, dn_qs, dn_scales, &ps.moe_inter, &ps.topk_indices, &ps.topk_weights,
                        &ps.block_out, batch, tc.num_experts_per_tok as u32, hidden, tc.moe_intermediate_size as u32,
                    )?;
                }
                GpuMoeExperts::Q8G32 { gu_qs, gu_scales, dn_qs, dn_scales } => {
                    self.ops.moe_dedup_b6_small_batch(
                        &self.stream,
                        &ps.topk_indices,
                        &ps.topk_weights,
                        &ps.moe_exp_tokens,
                        &ps.dedup_mask,
                        &ps.moe_exp_slots,
                        &ps.moe_exp_weights,
                        &ps.moe_exp_counts,
                        batch,
                        tc.num_experts_per_tok as u32,
                    )?;
                    self.ops.moe_dedup_b6_gate_up_swiglu_q8g32(
                        &self.stream,
                        gu_qs, gu_scales,
                        &ps.block_in,
                        &ps.moe_exp_tokens,
                        &ps.dedup_mask,
                        &ps.moe_exp_slots,
                        &ps.moe_exp_counts,
                        &ps.moe_inter,
                        batch, tc.num_experts_per_tok as u32, tc.moe_intermediate_size as u32, hidden,
                    )?;
                    self.ops.moe_dedup_b6_down_accum_q8g32(
                        &self.stream,
                        dn_qs, dn_scales,
                        &ps.moe_inter,
                        &ps.moe_exp_tokens,
                        &ps.dedup_mask,
                        &ps.moe_exp_slots,
                        &ps.moe_exp_weights,
                        &ps.moe_exp_counts,
                        &ps.block_out,
                        batch, tc.num_experts_per_tok as u32, hidden, tc.moe_intermediate_size as u32,
                    )?;
                }
                GpuMoeExperts::Bf16 { .. } => bail!("Batch-6 verify requires Q8_G32 or Q4_G64 MoE experts"),
            }

            if let (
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
                mlp.shared_gate.matvec_batch(&self.ops, &self.stream, &ps.block_in, &ps.shared_act_buf, batch)?;
                mlp.shared_up.matvec_batch(&self.ops, &self.stream, &ps.block_in, &ps.shared_up_buf, batch)?;
                self.ops.swiglu_mul_batch_f32(
                    &self.stream, &ps.shared_act_buf, &ps.shared_up_buf,
                    batch * tc.shared_expert_intermediate_size as u32,
                )?;
                mlp.shared_expert_gate.matvec_batch(&self.ops, &self.stream, &ps.block_in, &ps.shared_scalar, batch)?;
                mlp.shared_down.matvec_batch(&self.ops, &self.stream, &ps.shared_act_buf, &ps.shared_down_buf, batch)?;
                self.ops.add_gated_residual_batch_f32(
                    &self.stream, &ps.block_out, &ps.shared_down_buf, &ps.shared_scalar, batch, hidden,
                )?;
            }

            self.ops.hc_broadcast_inject_batch_f32(
                &self.stream, &ps.hc_streams, &ps.block_out, &ps.hc_inj_logits, batch, hc_count, hidden,
            )?;
        }

        self.run_hc_pre_batch(&self.final_hc_mixer, batch)?;
        self.lm_head
            .matvec_batch(&self.ops, &self.stream, &ps.block_in, &self.logits3_dev, batch)?;
        self.ops.argmax_batch_f32(
            &self.stream, &self.logits3_dev, &self.argmax3_out_dev, batch, tc.vocab_size as u32,
        )?;
        self.ops.topk_candidates_f32(
            &self.stream,
            &self.logits3_dev,
            &self.topk_idx_dev,
            &self.topk_val_dev,
            batch,
            tc.vocab_size as u32,
        )?;
        Ok(())
    }

    /// Execute Batch-6 (`K=5`) parallel speculative verify in ONE captured HIP Graph launch
    /// with 1 single WDDM `stream.synchronize()`! Returns `[v0, v1, v2, v3, v4, v5]`.
    pub fn forward_verify6_greedy(
        &mut self,
        toks: &[u32; 6],
        fill_mtp_prev_kv: bool,
    ) -> Result<[u32; 6]> {
        let heads_per_ngram = self.config.text_config.heads_per_ngram;
        let mut has_ple_layer: Option<usize> = None;
        let mut ple_vec6_hold: Vec<f32> = Vec::new();
        for (li, layer) in self.layers.iter_mut().enumerate() {
            if let Some(ref mut ple) = layer.ple {
                ple_vec6_hold = ple.lookup_embedding6_f32(toks, heads_per_ngram);
                unsafe {
                    self.prefill_scratch.ple_embed.copy_from_slice_async_on(&self.stream, &ple_vec6_hold)?;
                }
                has_ple_layer = Some(li);
                break;
            }
        }
        let p = self.seq_pos as i32;
        let rp = p + self.rope_pos_delta;
        let pos_arr = [p, p + 1, p + 2, p + 3, p + 4, p + 5];
        let rpos_arr = [rp, rp + 1, rp + 2, rp + 3, rp + 4, rp + 5];
        let mtp_tok_arr = [toks[0]];
        let mtp_pos_arr = [p - 1];
        unsafe {
            self.prefill_scratch.token_ids.copy_from_slice_async_on(&self.stream, toks)?;
            self.pos3_dev.copy_from_slice_async_on(&self.stream, &pos_arr)?;
            self.prefill_scratch.pos_t.copy_from_slice_async_on(&self.stream, &rpos_arr)?;
        }

        if fill_mtp_prev_kv && self.seq_pos > 0 {
            unsafe {
                self.enqueue_mtp_prev_kv_fill_async(&mtp_tok_arr, &mtp_pos_arr)?;
            }
        }

        if self.verify6_graph.is_none() {
            self.stream.synchronize()?;
            self.stream.begin_capture()?;
            self.enqueue_verify6_kernels(has_ple_layer)?;
            self.verify6_graph = Some(self.stream.end_capture()?);
        }

        self.verify6_graph.as_ref().unwrap().launch(&self.stream)?;
        let mut out = [0u32; 6];
        unsafe {
            self.argmax3_out_dev.copy_to_slice_async_on(&self.stream, &mut out)?;
        }
        self.stream.synchronize()?;
        drop(ple_vec6_hold);
        Ok(out)
    }

    /// Batch-6 (`K=5`) parallel speculative verify returning 6 rows of GPU Top-512 candidates (24 KB),
    /// with 1 single WDDM `stream.synchronize()`!
    pub fn forward_verify6_topk(
        &mut self,
        toks: &[u32; 6],
        fill_mtp_prev_kv: bool,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let heads_per_ngram = self.config.text_config.heads_per_ngram;
        let mut has_ple_layer: Option<usize> = None;
        let mut ple_vec6_hold: Vec<f32> = Vec::new();
        for (li, layer) in self.layers.iter_mut().enumerate() {
            if let Some(ref mut ple) = layer.ple {
                ple_vec6_hold = ple.lookup_embedding6_f32(toks, heads_per_ngram);
                unsafe {
                    self.prefill_scratch.ple_embed.copy_from_slice_async_on(&self.stream, &ple_vec6_hold)?;
                }
                has_ple_layer = Some(li);
                break;
            }
        }
        let p = self.seq_pos as i32;
        let rp = p + self.rope_pos_delta;
        let pos_arr = [p, p + 1, p + 2, p + 3, p + 4, p + 5];
        let rpos_arr = [rp, rp + 1, rp + 2, rp + 3, rp + 4, rp + 5];
        let mtp_tok_arr = [toks[0]];
        let mtp_pos_arr = [p - 1];
        unsafe {
            self.prefill_scratch.token_ids.copy_from_slice_async_on(&self.stream, toks)?;
            self.pos3_dev.copy_from_slice_async_on(&self.stream, &pos_arr)?;
            self.prefill_scratch.pos_t.copy_from_slice_async_on(&self.stream, &rpos_arr)?;
        }

        if fill_mtp_prev_kv && self.seq_pos > 0 {
            unsafe {
                self.enqueue_mtp_prev_kv_fill_async(&mtp_tok_arr, &mtp_pos_arr)?;
            }
        }

        if self.verify6_graph.is_none() {
            self.stream.synchronize()?;
            self.stream.begin_capture()?;
            self.enqueue_verify6_kernels(has_ple_layer)?;
            self.verify6_graph = Some(self.stream.end_capture()?);
        }

        self.verify6_graph.as_ref().unwrap().launch(&self.stream)?;
        let rows = self.read_topk_rows(6)?;
        drop(ple_vec6_hold);
        Ok(rows)
    }

    /// Commit or exact bit-identical partial-accept replay after `forward_verify6_*` (ZERO WDDM syncs!).
    /// `accepted_drafts` in `0..=5` -> commits `accepted_drafts + 1` tokens (`tok0` + `accepted_drafts` drafts).
    pub fn commit_verify6_step(&mut self, accepted_drafts: usize) -> Result<()> {
        assert!(accepted_drafts <= 5, "accepted_drafts must be <= 5, got {accepted_drafts}");
        let tc = &self.config.text_config;
        let hc_bytes = tc.hc_count * tc.hidden_size * 4;
        let n_steps = (accepted_drafts + 1) as u32;

        if accepted_drafts < 5 {
            // Exact partial-accept recurrent state replay from pre-step backup0 (~1.1 ms, 0 syncs!)
            for layer in &mut self.layers {
                if let Some(ref mut ple) = layer.ple {
                    self.ops.dilated_conv1d_state_replay_f32(
                        &self.stream,
                        &self.verify6_ple_norm_save,
                        &ple.conv_backup,
                        &ple.conv_state,
                        n_steps,
                        (tc.hc_count * tc.hidden_size) as u32,
                        tc.ple_conv_kernel_size as u32,
                        tc.ngram_size as u32,
                    )?;
                    ple.token_history = ple.backup_token_histories[accepted_drafts];
                }
            }
            let conv_ch = (tc.linear_num_key_heads * tc.linear_key_head_dim * 2
                + tc.linear_num_value_heads * tc.linear_value_head_dim)
                as u32;
            let nkh = tc.linear_num_key_heads as u32;
            let nvh = tc.linear_num_value_heads as u32;
            let eps = tc.rms_norm_eps as f32;
            for pool_idx in 0..self.linear_states.ssm_states.len() {
                self.ops.causal_conv1d_state_replay_f32(
                    &self.stream,
                    &self.verify6_qkv_save[pool_idx],
                    &self.linear_states.conv_backups[pool_idx],
                    &self.linear_states.conv_states[pool_idx],
                    n_steps,
                    conv_ch,
                )?;
                self.ops.gated_deltanet_state_replay_f32(
                    &self.stream,
                    &self.verify6_conv_out_save[pool_idx],
                    &self.verify6_decay_save[pool_idx],
                    &self.verify6_beta_save[pool_idx],
                    &self.linear_states.ssm_backups[pool_idx],
                    &self.linear_states.ssm_states[pool_idx],
                    n_steps,
                    nkh,
                    nvh,
                    eps,
                )?;
            }
        }

        if self.mtp.is_some() {
            let base_pos = self.seq_pos;
            for k in 0..accepted_drafts {
                self.hc_streams.copy_from_device_region_on(
                    &self.stream,
                    0,
                    &self.prefill_scratch.hc_streams,
                    k * hc_bytes,
                    hc_bytes,
                )?;
                self.mtp_fill_kv_only_async_d2d(k + 1, k, true, base_pos + k)?;
            }
        }

        self.hc_streams.copy_from_device_region_on(
            &self.stream,
            0,
            &self.prefill_scratch.hc_streams,
            accepted_drafts * hc_bytes,
            hc_bytes,
        )?;
        self.seq_pos += accepted_drafts + 1;
        self.kv_cache.seq_len = self.seq_pos;
        Ok(())
    }
}
