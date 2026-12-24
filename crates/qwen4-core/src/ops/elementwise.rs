//! 基础逐元素、RMSNorm、Hyper-Connections、PLE、Router Top-K 与 Argmax GPU 算子。

use std::ffi::c_void;

use qwen4_hip::{DeviceBuffer, HipStream, Result};

use super::Qwen4Kernels;

impl Qwen4Kernels {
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

    pub fn argmax_batch_f32(
        &self,
        stream: &HipStream,
        logits: &DeviceBuffer,
        out_idx: &DeviceBuffer,
        rows: u32,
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
        unsafe { self.fn_argmax3.launch([rows, 1, 1], [256, 1, 1], 0, stream, &mut params) }
    }

    /// 1-pass GPU Top-K 候选预筛：将 `logits[batch_rows, n]` 压缩为每行 512 对 `(idx, val)`（4 KB），
    /// 彻底省去 `temperature > 0` 采样时 1~3 MB 显存拷回与 248K CPU 排序开销。
    pub fn topk_candidates_f32(
        &self,
        stream: &HipStream,
        logits: &DeviceBuffer,
        out_indices: &DeviceBuffer,
        out_values: &DeviceBuffer,
        batch_rows: u32,
        n: u32,
    ) -> Result<()> {
        if batch_rows == 0 || n == 0 {
            return Ok(());
        }
        let mut lp = logits.as_ptr();
        let mut ip = out_indices.as_ptr();
        let mut vp = out_values.as_ptr();
        let mut nn = n;
        let mut params = [
            &mut lp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut nn as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_topk_candidates.launch(
                [32, batch_rows, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }
}
