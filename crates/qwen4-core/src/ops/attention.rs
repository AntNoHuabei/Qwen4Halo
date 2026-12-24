//! 混合注意力算子：30 层 Gated DeltaNet / Conv1D、3D M-RoPE、BF16 KV GQA 与 FlashAttention-2。

use std::ffi::c_void;

use qwen4_hip::{DeviceBuffer, HipStream, Result};

use super::Qwen4Kernels;

impl Qwen4Kernels {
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

    /// 两阶段共享 KV 的 Split-KV GQA FlashDecoding（BF16 KV，`batch_tokens` ∈ `1..=3`）：
    /// - 阶段 1：`[num_kv_heads, num_splits, 1]` × `256` 线程，单 Block 读 1 份 KV 共享给全部 `batch_tokens` 与整组 Q-head（Batch-2 省 2×、Batch-3 省 3× 带宽！）
    /// - 阶段 2：`[num_q_heads, batch_tokens, 1]` × `256` 线程，数值稳定 LSE 合并输出。
    pub fn gqa_flash_decode_f32(
        &self,
        stream: &HipStream,
        q: &DeviceBuffer,
        k_cache: &DeviceBuffer,
        v_cache: &DeviceBuffer,
        out: &DeviceBuffer,
        partial_o: &DeviceBuffer,
        partial_m: &DeviceBuffer,
        partial_l: &DeviceBuffer,
        pos_dev: Option<&DeviceBuffer>,
        fixed_seq_len: u32,
        batch_tokens: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        num_splits: u32,
        attn_scale: f32,
    ) -> Result<()> {
        assert!(num_kv_heads > 0 && num_q_heads.is_multiple_of(num_kv_heads));
        assert!(num_q_heads / num_kv_heads <= 8);
        assert!(num_splits > 0 && num_splits <= 128);
        assert!(
            matches!(batch_tokens, 1 | 2 | 3 | 6),
            "batch_tokens must be 1, 2, 3, or 6"
        );
        if num_q_heads == 0 {
            return Ok(());
        }
        let chunks = if batch_tokens == 6 { 2usize } else { 1usize };
        let chunk_b = if batch_tokens == 6 { 3usize } else { batch_tokens as usize };
        let q_stride_bytes = chunk_b * (num_q_heads as usize) * 256 * 4;
        let po_stride_bytes = chunk_b * (num_q_heads as usize) * (num_splits as usize) * 256 * 4;
        let pml_stride_bytes = chunk_b * (num_q_heads as usize) * (num_splits as usize) * 4;

        let mut kp = k_cache.as_ptr();
        let mut vp = v_cache.as_ptr();
        let mut nqh = num_q_heads;
        let mut nkvh = num_kv_heads;
        let mut ns = num_splits;
        let mut sc = attn_scale;
        let fn_stage1 = match chunk_b {
            1 => &self.fn_gqa_flash_decode_splitkv_b1,
            2 => &self.fn_gqa_flash_decode_splitkv_b2,
            _ => &self.fn_gqa_flash_decode_splitkv_b3,
        };
        for c in 0..chunks {
            let mut qp = unsafe { (q.as_ptr() as *const u8).add(c * q_stride_bytes) as *mut c_void };
            let mut pop = unsafe { (partial_o.as_ptr() as *mut u8).add(c * po_stride_bytes) as *mut c_void };
            let mut pmp = unsafe { (partial_m.as_ptr() as *mut u8).add(c * pml_stride_bytes) as *mut c_void };
            let mut plp = unsafe { (partial_l.as_ptr() as *mut u8).add(c * pml_stride_bytes) as *mut c_void };
            let mut pp: *mut c_void = pos_dev.map_or(std::ptr::null_mut(), |b| unsafe {
                (b.as_ptr() as *const u8).add(c * chunk_b * 4) as *mut c_void
            });
            let mut fsl = fixed_seq_len + (c * chunk_b) as u32;
            let mut params1 = [
                &mut qp as *mut _ as *mut c_void,
                &mut kp as *mut _ as *mut c_void,
                &mut vp as *mut _ as *mut c_void,
                &mut pop as *mut _ as *mut c_void,
                &mut pmp as *mut _ as *mut c_void,
                &mut plp as *mut _ as *mut c_void,
                &mut pp as *mut _ as *mut c_void,
                &mut fsl as *mut _ as *mut c_void,
                &mut nqh as *mut _ as *mut c_void,
                &mut nkvh as *mut _ as *mut c_void,
                &mut ns as *mut _ as *mut c_void,
                &mut sc as *mut _ as *mut c_void,
            ];
            unsafe {
                fn_stage1.launch(
                    [num_kv_heads, num_splits, 1],
                    [256, 1, 1],
                    0,
                    stream,
                    &mut params1,
                )?;
            }
        }

        let mut pop = partial_o.as_ptr();
        let mut pmp = partial_m.as_ptr();
        let mut plp = partial_l.as_ptr();
        let mut op = out.as_ptr();
        let mut apply_wht: u32 = 0;
        let mut params2 = [
            &mut pop as *mut _ as *mut c_void,
            &mut pmp as *mut _ as *mut c_void,
            &mut plp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nqh as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
            &mut apply_wht as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_gqa_flash_decode_reduce.launch(
                [num_q_heads, batch_tokens, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params2,
            )
        }
    }

    /// 统一量化 KV 追加（`head_dim == 256`，支持单步 / Batch-2/3 HIP Graph / Batch-2048 Prefill）。
    pub fn kv_cache_append_quant_f32(
        &self,
        stream: &HipStream,
        k_new: &DeviceBuffer,
        v_new: &DeviceBuffer,
        k_data: &DeviceBuffer,
        k_scales: &DeviceBuffer,
        v_data: &DeviceBuffer,
        v_scales: &DeviceBuffer,
        pos_dev: Option<&DeviceBuffer>,
        fixed_base_pos: u32,
        batch: u32,
        num_kv_heads: u32,
        quant_mode: crate::KvQuantMode,
    ) -> Result<()> {
        if batch == 0 || num_kv_heads == 0 {
            return Ok(());
        }
        let qm = quant_mode.quant_code();
        assert!(qm == 1 || qm == 2, "kv_cache_append_quant_f32 requires Q8 or Q4Wht");
        let mut kn = k_new.as_ptr();
        let mut vn = v_new.as_ptr();
        let mut kd = k_data.as_ptr();
        let mut ks = k_scales.as_ptr();
        let mut vd = v_data.as_ptr();
        let mut vs = v_scales.as_ptr();
        let mut pp: *mut c_void = pos_dev.map_or(std::ptr::null_mut(), |b| b.as_ptr());
        let mut bp = fixed_base_pos;
        let mut nkvh = num_kv_heads;
        let mut mode = qm;
        let mut params = [
            &mut kn as *mut _ as *mut c_void,
            &mut vn as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut ks as *mut _ as *mut c_void,
            &mut vd as *mut _ as *mut c_void,
            &mut vs as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut nkvh as *mut _ as *mut c_void,
            &mut mode as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_kv_append_quant.launch(
                [num_kv_heads, batch, 1],
                [32, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    /// 量化 KV（`Q8_G32` 或 `FWHT+Q4_G32`）两阶段共享 KV Split-KV FlashDecoding（`B=1/2/3`）。
    pub fn gqa_flash_decode_quant_f32(
        &self,
        stream: &HipStream,
        q: &DeviceBuffer,
        k_data: &DeviceBuffer,
        k_scales: &DeviceBuffer,
        v_data: &DeviceBuffer,
        v_scales: &DeviceBuffer,
        out: &DeviceBuffer,
        partial_o: &DeviceBuffer,
        partial_m: &DeviceBuffer,
        partial_l: &DeviceBuffer,
        pos_dev: Option<&DeviceBuffer>,
        fixed_seq_len: u32,
        batch_tokens: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        num_splits: u32,
        quant_mode: crate::KvQuantMode,
        attn_scale: f32,
    ) -> Result<()> {
        assert!(num_kv_heads > 0 && num_q_heads.is_multiple_of(num_kv_heads));
        assert!(num_q_heads / num_kv_heads <= 8);
        assert!(num_splits > 0 && num_splits <= 128);
        assert!(
            matches!(batch_tokens, 1 | 2 | 3 | 6),
            "batch_tokens must be 1, 2, 3, or 6"
        );
        if num_q_heads == 0 {
            return Ok(());
        }
        let chunks = if batch_tokens == 6 { 2usize } else { 1usize };
        let chunk_b = if batch_tokens == 6 { 3usize } else { batch_tokens as usize };
        let q_stride_bytes = chunk_b * (num_q_heads as usize) * 256 * 4;
        let po_stride_bytes = chunk_b * (num_q_heads as usize) * (num_splits as usize) * 256 * 4;
        let pml_stride_bytes = chunk_b * (num_q_heads as usize) * (num_splits as usize) * 4;

        let mut kd = k_data.as_ptr();
        let mut ks = k_scales.as_ptr();
        let mut vd = v_data.as_ptr();
        let mut vs = v_scales.as_ptr();
        let mut nqh = num_q_heads;
        let mut nkvh = num_kv_heads;
        let mut ns = num_splits;
        let mut sc = attn_scale;
        let fn_stage1 = match (quant_mode, chunk_b) {
            (crate::KvQuantMode::Q8, 1) => &self.fn_gqa_flash_decode_splitkv_q8_b1,
            (crate::KvQuantMode::Q8, 2) => &self.fn_gqa_flash_decode_splitkv_q8_b2,
            (crate::KvQuantMode::Q8, _) => &self.fn_gqa_flash_decode_splitkv_q8_b3,
            (crate::KvQuantMode::Q4Wht, 1) => &self.fn_gqa_flash_decode_splitkv_q4wht_b1,
            (crate::KvQuantMode::Q4Wht, 2) => &self.fn_gqa_flash_decode_splitkv_q4wht_b2,
            (crate::KvQuantMode::Q4Wht, _) => &self.fn_gqa_flash_decode_splitkv_q4wht_b3,
            (crate::KvQuantMode::Bf16, _) => unreachable!("use gqa_flash_decode_f32 for Bf16"),
        };
        for c in 0..chunks {
            let mut qp = unsafe { (q.as_ptr() as *const u8).add(c * q_stride_bytes) as *mut c_void };
            let mut pop = unsafe { (partial_o.as_ptr() as *mut u8).add(c * po_stride_bytes) as *mut c_void };
            let mut pmp = unsafe { (partial_m.as_ptr() as *mut u8).add(c * pml_stride_bytes) as *mut c_void };
            let mut plp = unsafe { (partial_l.as_ptr() as *mut u8).add(c * pml_stride_bytes) as *mut c_void };
            let mut pp: *mut c_void = pos_dev.map_or(std::ptr::null_mut(), |b| unsafe {
                (b.as_ptr() as *const u8).add(c * chunk_b * 4) as *mut c_void
            });
            let mut fsl = fixed_seq_len + (c * chunk_b) as u32;
            let mut params1 = [
                &mut qp as *mut _ as *mut c_void,
                &mut kd as *mut _ as *mut c_void,
                &mut ks as *mut _ as *mut c_void,
                &mut vd as *mut _ as *mut c_void,
                &mut vs as *mut _ as *mut c_void,
                &mut pop as *mut _ as *mut c_void,
                &mut pmp as *mut _ as *mut c_void,
                &mut plp as *mut _ as *mut c_void,
                &mut pp as *mut _ as *mut c_void,
                &mut fsl as *mut _ as *mut c_void,
                &mut nqh as *mut _ as *mut c_void,
                &mut nkvh as *mut _ as *mut c_void,
                &mut ns as *mut _ as *mut c_void,
                &mut sc as *mut _ as *mut c_void,
            ];
            unsafe {
                fn_stage1.launch(
                    [num_kv_heads, num_splits, 1],
                    [256, 1, 1],
                    0,
                    stream,
                    &mut params1,
                )?;
            }
        }

        let mut pop = partial_o.as_ptr();
        let mut pmp = partial_m.as_ptr();
        let mut plp = partial_l.as_ptr();
        let mut op = out.as_ptr();
        let mut apply_wht: u32 = if quant_mode == crate::KvQuantMode::Q4Wht { 1 } else { 0 };
        let mut params2 = [
            &mut pop as *mut _ as *mut c_void,
            &mut pmp as *mut _ as *mut c_void,
            &mut plp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nqh as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
            &mut apply_wht as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_gqa_flash_decode_reduce.launch(
                [num_q_heads, batch_tokens, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params2,
            )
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
                [512, 1, 1],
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
                [512, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    // ==================== Batch-8 Weight-Sharing Prefill Kernels ====================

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
        if batch >= 1 && head_dim == 256 && num_kv_heads > 0 && num_q_heads == num_kv_heads * 8 {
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
                self.fn_gqa_flash_attn_prefill_gqa8_wmma.launch(
                    [num_kv_heads, batch.div_ceil(8), 1],
                    [256, 1, 1],
                    0,
                    stream,
                    &mut params,
                )
            };
        }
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

    /// 量化 KV（`Q8_G32` / `FWHT+Q4_G32`）GQA-8 共享 KV 硬件 WMMA Prefill FlashAttention-2。
    pub fn gqa_causal_attn_batch_quant_f32(
        &self,
        stream: &HipStream,
        q: &DeviceBuffer,
        k_data: &DeviceBuffer,
        k_scales: &DeviceBuffer,
        v_data: &DeviceBuffer,
        v_scales: &DeviceBuffer,
        out: &DeviceBuffer,
        base_pos: u32,
        batch: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        quant_mode: crate::KvQuantMode,
        attn_scale: f32,
    ) -> Result<()> {
        assert!(num_kv_heads > 0 && num_q_heads == num_kv_heads * 8);
        let qm = quant_mode.quant_code();
        assert!(qm == 1 || qm == 2);
        if batch == 0 {
            return Ok(());
        }
        let mut qp = q.as_ptr();
        let mut kd = k_data.as_ptr();
        let mut ks = k_scales.as_ptr();
        let mut vd = v_data.as_ptr();
        let mut vs = v_scales.as_ptr();
        let mut op = out.as_ptr();
        let mut bp = base_pos;
        let mut bb = batch;
        let mut nqh = num_q_heads;
        let mut nkvh = num_kv_heads;
        let mut mode = qm;
        let mut sc = attn_scale;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut ks as *mut _ as *mut c_void,
            &mut vd as *mut _ as *mut c_void,
            &mut vs as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut nqh as *mut _ as *mut c_void,
            &mut nkvh as *mut _ as *mut c_void,
            &mut mode as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_gqa_flash_attn_prefill_gqa8_quant_wmma.launch(
                [num_kv_heads, batch.div_ceil(8), 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    /// 长上下文小增量 Prefill 的 Split-KV 并行量化 WMMA FlashAttention-2（Stage 1 + Stage 2 LSE Reduce）。
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_causal_attn_batch_quant_splitkv_f32(
        &self,
        stream: &HipStream,
        q: &DeviceBuffer,
        k_data: &DeviceBuffer,
        k_scales: &DeviceBuffer,
        v_data: &DeviceBuffer,
        v_scales: &DeviceBuffer,
        partial_o: &DeviceBuffer,
        partial_m: &DeviceBuffer,
        partial_l: &DeviceBuffer,
        out: &DeviceBuffer,
        base_pos: u32,
        batch: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        num_splits: u32,
        quant_mode: crate::KvQuantMode,
        attn_scale: f32,
    ) -> Result<()> {
        assert!(num_kv_heads > 0 && num_q_heads == num_kv_heads * 8);
        assert!((2..=128).contains(&num_splits));
        let qm = quant_mode.quant_code();
        assert!(qm == 1 || qm == 2);
        if batch == 0 {
            return Ok(());
        }
        let mut qp = q.as_ptr();
        let mut kd = k_data.as_ptr();
        let mut ks = k_scales.as_ptr();
        let mut vd = v_data.as_ptr();
        let mut vs = v_scales.as_ptr();
        let mut pop = partial_o.as_ptr();
        let mut pmp = partial_m.as_ptr();
        let mut plp = partial_l.as_ptr();
        let mut bp = base_pos;
        let mut bb = batch;
        let mut nqh = num_q_heads;
        let mut nkvh = num_kv_heads;
        let mut ns = num_splits;
        let mut mode = qm;
        let mut sc = attn_scale;
        let mut params1 = [
            &mut qp as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut ks as *mut _ as *mut c_void,
            &mut vd as *mut _ as *mut c_void,
            &mut vs as *mut _ as *mut c_void,
            &mut pop as *mut _ as *mut c_void,
            &mut pmp as *mut _ as *mut c_void,
            &mut plp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut nqh as *mut _ as *mut c_void,
            &mut nkvh as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
            &mut mode as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_gqa_flash_attn_prefill_gqa8_quant_splitkv_wmma.launch(
                [num_kv_heads, batch.div_ceil(8), num_splits],
                [256, 1, 1],
                0,
                stream,
                &mut params1,
            )?;
        }

        let mut op = out.as_ptr();
        let mut apply_wht: u32 = if qm == 2 { 1 } else { 0 };
        let mut params2 = [
            &mut pop as *mut _ as *mut c_void,
            &mut pmp as *mut _ as *mut c_void,
            &mut plp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nqh as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
            &mut apply_wht as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_gqa_flash_decode_reduce.launch(
                [num_q_heads, batch, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params2,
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
                [512, 1, 1],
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

    pub fn kv_cache_append6_posptr_f32(
        &self,
        stream: &HipStream,
        k_new: &DeviceBuffer,
        v_new: &DeviceBuffer,
        k_cache: &DeviceBuffer,
        v_cache: &DeviceBuffer,
        pos_dev: &DeviceBuffer,
        kv_dim: u32,
    ) -> Result<()> {
        let mut kcp = k_cache.as_ptr();
        let mut vcp = v_cache.as_ptr();
        let mut kd = kv_dim;
        let stride_bytes = 3 * (kv_dim as usize) * 4;
        for c in 0..2usize {
            let mut kp = unsafe { (k_new.as_ptr() as *const u8).add(c * stride_bytes) as *mut c_void };
            let mut vp = unsafe { (v_new.as_ptr() as *const u8).add(c * stride_bytes) as *mut c_void };
            let mut pp = unsafe { (pos_dev.as_ptr() as *const u8).add(c * 3 * 4) as *mut c_void };
            let mut params = [
                &mut kp as *mut _ as *mut c_void,
                &mut vp as *mut _ as *mut c_void,
                &mut kcp as *mut _ as *mut c_void,
                &mut vcp as *mut _ as *mut c_void,
                &mut pp as *mut _ as *mut c_void,
                &mut kd as *mut _ as *mut c_void,
            ];
            unsafe {
                self.fn_kv_append3_posptr
                    .launch([kv_dim.div_ceil(256), 1, 1], [256, 1, 1], 0, stream, &mut params)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gated_deltanet_rmsnorm_stepn_spec_f32(
        &self,
        stream: &HipStream,
        mixed_qkv: &DeviceBuffer,
        decay_all: &DeviceBuffer,
        beta_all: &DeviceBuffer,
        gate_z: &DeviceBuffer,
        norm_w: &DeviceBuffer,
        state_s: &DeviceBuffer,
        state_backup0: &DeviceBuffer,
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
        let mut b0p = state_backup0.as_ptr();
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
            &mut b0p as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut nkh as *mut _ as *mut c_void,
            &mut nvh as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_gated_deltanet_rmsnorm_stepn_spec.launch(
                [num_v_heads, 1, 1],
                [512, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gated_deltanet_state_replay_f32(
        &self,
        stream: &HipStream,
        mixed_qkv: &DeviceBuffer,
        decay_all: &DeviceBuffer,
        beta_all: &DeviceBuffer,
        state_backup0: &DeviceBuffer,
        state_s: &DeviceBuffer,
        n_steps: u32,
        num_k_heads: u32,
        num_v_heads: u32,
        eps: f32,
    ) -> Result<()> {
        let mut mp = mixed_qkv.as_ptr();
        let mut dp = decay_all.as_ptr();
        let mut bp = beta_all.as_ptr();
        let mut b0p = state_backup0.as_ptr();
        let mut sp = state_s.as_ptr();
        let mut ns = n_steps;
        let mut nkh = num_k_heads;
        let mut nvh = num_v_heads;
        let mut e = eps;
        let mut params = [
            &mut mp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut b0p as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
            &mut nkh as *mut _ as *mut c_void,
            &mut nvh as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_gated_deltanet_state_replay.launch(
                [num_v_heads, 1, 1],
                [512, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn causal_conv1d_stepn_spec_f32_bf16w(
        &self,
        stream: &HipStream,
        x_new: &DeviceBuffer,
        conv_state: &DeviceBuffer,
        conv_backup0: &DeviceBuffer,
        weight_bf16: &DeviceBuffer,
        out: &DeviceBuffer,
        batch: u32,
        channels: u32,
    ) -> Result<()> {
        let mut xp = x_new.as_ptr();
        let mut sp = conv_state.as_ptr();
        let mut b0p = conv_backup0.as_ptr();
        let mut wp = weight_bf16.as_ptr();
        let mut op = out.as_ptr();
        let mut bb = batch;
        let mut ch = channels;
        let mut params = [
            &mut xp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut b0p as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut ch as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_causal_conv1d_stepn_spec.launch(
                [channels.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn causal_conv1d_state_replay_f32(
        &self,
        stream: &HipStream,
        x_new: &DeviceBuffer,
        conv_backup0: &DeviceBuffer,
        conv_state: &DeviceBuffer,
        n_steps: u32,
        channels: u32,
    ) -> Result<()> {
        let mut xp = x_new.as_ptr();
        let mut b0p = conv_backup0.as_ptr();
        let mut sp = conv_state.as_ptr();
        let mut ns = n_steps;
        let mut ch = channels;
        let mut params = [
            &mut xp as *mut _ as *mut c_void,
            &mut b0p as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
            &mut ch as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_causal_conv1d_state_replay.launch(
                [channels.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dilated_conv1d_stepn_spec_f32_bf16w(
        &self,
        stream: &HipStream,
        x_new: &DeviceBuffer,
        conv_state: &DeviceBuffer,
        conv_backup0: &DeviceBuffer,
        weight_bf16: &DeviceBuffer,
        out: &DeviceBuffer,
        batch: u32,
        channels: u32,
        kernel_dim: u32,
        dilation: u32,
    ) -> Result<()> {
        let mut xp = x_new.as_ptr();
        let mut sp = conv_state.as_ptr();
        let mut b0p = conv_backup0.as_ptr();
        let mut wp = weight_bf16.as_ptr();
        let mut op = out.as_ptr();
        let mut bb = batch;
        let mut ch = channels;
        let mut kd = kernel_dim;
        let mut dil = dilation;
        let mut params = [
            &mut xp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut b0p as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut ch as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut dil as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_dilated_conv1d_stepn_spec.launch(
                [channels.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dilated_conv1d_state_replay_f32(
        &self,
        stream: &HipStream,
        x_new: &DeviceBuffer,
        conv_backup0: &DeviceBuffer,
        conv_state: &DeviceBuffer,
        n_steps: u32,
        channels: u32,
        kernel_dim: u32,
        dilation: u32,
    ) -> Result<()> {
        let mut xp = x_new.as_ptr();
        let mut b0p = conv_backup0.as_ptr();
        let mut sp = conv_state.as_ptr();
        let mut ns = n_steps;
        let mut ch = channels;
        let mut kd = kernel_dim;
        let mut dil = dilation;
        let mut params = [
            &mut xp as *mut _ as *mut c_void,
            &mut b0p as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
            &mut ch as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut dil as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_dilated_conv1d_state_replay.launch(
                [channels.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

}
