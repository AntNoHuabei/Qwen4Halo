//! 27 层 Qwen4 Vision Tower 算子（BF16 WMMA 线性层、LayerNorm、2D Axial RoPE 与 Full Attention）。

use std::ffi::c_void;

use qwen4_hip::{DeviceBuffer, HipStream, Result};

use super::Qwen4Kernels;

impl Qwen4Kernels {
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

}
