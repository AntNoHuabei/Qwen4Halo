//! Decode 阶段（Batch-1 / Batch-2）专用带宽极限 Fused Dequant GEMV 与 MoE Top-8 算子。

use std::ffi::c_void;

use qwen4_hip::{DeviceBuffer, HipStream, Result};

use super::Qwen4Kernels;

impl Qwen4Kernels {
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

    pub fn moe_topk_gate_up_swiglu_q8g32(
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
        assert!(hidden.is_multiple_of(32));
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
        unsafe {
            self.fn_moe_gate_up_swiglu_q8.launch(
                [inter_dim.div_ceil(4), top_k, 1],
                [128, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn moe_topk_down_accum_q8g32(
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
        assert!(inter_dim.is_multiple_of(32));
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
            self.fn_moe_down_accum_q8.launch(
                [hidden.div_ceil(8), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn moe_topk_gate_up_swiglu2_q8g32(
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
        assert!(hidden.is_multiple_of(32));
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
        unsafe {
            self.fn_moe_gate_up_swiglu2_q8.launch(
                [inter_dim.div_ceil(4), top_k, 2],
                [128, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn moe_topk_down_accum2_q8g32(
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
        assert!(inter_dim.is_multiple_of(32));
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
            self.fn_moe_down_accum2_q8.launch(
                [hidden.div_ceil(8), 2, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn hc_down_inject_q8g32_f32(
        &self,
        stream: &HipStream,
        wd_qs: &DeviceBuffer,
        wd_scales: &DeviceBuffer,
        wi_bf16: &DeviceBuffer,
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
        let mut wib = wi_bf16.as_ptr();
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
            &mut wib as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut ydp as *mut _ as *mut c_void,
            &mut yip as *mut _ as *mut c_void,
            &mut md as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_hc_down_inject_q8.launch(
                [(m_down + m_inj).div_ceil(4), 1, 1],
                [128, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn hc_up_gated_mean_q8g32_f32(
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
            self.fn_hc_up_gated_mean_q8.launch(
                [hidden.div_ceil(16), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn lin_in_proj_qkvzab_q8g32_f32(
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
        let total = m_qkv + m_z + m_a + m_b;
        unsafe {
            self.fn_lin_in_proj_qkvzab_q8.launch(
                [total.div_ceil(8), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn full_qkv_proj_q8g32_f32(
        &self,
        stream: &HipStream,
        w_q_qs: &DeviceBuffer,
        w_q_s: &DeviceBuffer,
        w_k_qs: &DeviceBuffer,
        w_k_s: &DeviceBuffer,
        w_v_qs: &DeviceBuffer,
        w_v_s: &DeviceBuffer,
        x: &DeviceBuffer,
        y_q: &DeviceBuffer,
        y_k: &DeviceBuffer,
        y_v: &DeviceBuffer,
        m_q: u32,
        m_k: u32,
        m_v: u32,
        k: u32,
    ) -> Result<()> {
        let mut qq = w_q_qs.as_ptr();
        let mut qs = w_q_s.as_ptr();
        let mut kq = w_k_qs.as_ptr();
        let mut ks = w_k_s.as_ptr();
        let mut vq = w_v_qs.as_ptr();
        let mut vs = w_v_s.as_ptr();
        let mut xp = x.as_ptr();
        let mut yq = y_q.as_ptr();
        let mut yk = y_k.as_ptr();
        let mut yv = y_v.as_ptr();
        let mut mq = m_q;
        let mut mk = m_k;
        let mut mv = m_v;
        let mut kk = k;
        let mut params = [
            &mut qq as *mut _ as *mut c_void,
            &mut qs as *mut _ as *mut c_void,
            &mut kq as *mut _ as *mut c_void,
            &mut ks as *mut _ as *mut c_void,
            &mut vq as *mut _ as *mut c_void,
            &mut vs as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yq as *mut _ as *mut c_void,
            &mut yk as *mut _ as *mut c_void,
            &mut yv as *mut _ as *mut c_void,
            &mut mq as *mut _ as *mut c_void,
            &mut mk as *mut _ as *mut c_void,
            &mut mv as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
        ];
        let total = m_q + m_k + m_v;
        unsafe {
            self.fn_full_qkv_proj_q8.launch(
                [total.div_ceil(8), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn shared_gate_up_swiglu_q8g32_f32(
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
        let mut gq = wg_qs.as_ptr();
        let mut gs = wg_scales.as_ptr();
        let mut uq = wu_qs.as_ptr();
        let mut us = wu_scales.as_ptr();
        let mut xp = x.as_ptr();
        let mut op = out.as_ptr();
        let mut id = inter_dim;
        let mut hd = hidden;
        let mut params = [
            &mut gq as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void,
            &mut uq as *mut _ as *mut c_void,
            &mut us as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_shared_gate_up_swiglu_q8.launch(
                [inter_dim.div_ceil(8), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn shared_down_add_gated_q8g32_f32(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        act: &DeviceBuffer,
        gate_scalar: &DeviceBuffer,
        y_accum: &DeviceBuffer,
        hidden: u32,
        inter_dim: u32,
    ) -> Result<()> {
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut ap = act.as_ptr();
        let mut gp = gate_scalar.as_ptr();
        let mut yp = y_accum.as_ptr();
        let mut hd = hidden;
        let mut id = inter_dim;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut ap as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_shared_down_add_gated_q8.launch(
                [hidden.div_ceil(8), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn hc_down_inject2_q8g32_f32(
        &self,
        stream: &HipStream,
        wd_qs: &DeviceBuffer,
        wd_scales: &DeviceBuffer,
        wi_bf16: &DeviceBuffer,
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
        let mut wib = wi_bf16.as_ptr();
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
            &mut wib as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut ydp as *mut _ as *mut c_void,
            &mut yip as *mut _ as *mut c_void,
            &mut md as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_hc_down_inject2_q8.launch(
                [(m_down + m_inj).div_ceil(4), 1, 1],
                [128, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn hc_up_gated_mean2_q8g32_f32(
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
            self.fn_hc_up_gated_mean2_q8.launch(
                [hidden.div_ceil(16), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn lin_in_proj_qkvzab2_q8g32_f32(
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
        let total = m_qkv + m_z + m_a + m_b;
        unsafe {
            self.fn_lin_in_proj_qkvzab2_q8.launch(
                [total.div_ceil(8), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn full_qkv_proj2_q8g32_f32(
        &self,
        stream: &HipStream,
        w_q_qs: &DeviceBuffer,
        w_q_s: &DeviceBuffer,
        w_k_qs: &DeviceBuffer,
        w_k_s: &DeviceBuffer,
        w_v_qs: &DeviceBuffer,
        w_v_s: &DeviceBuffer,
        x: &DeviceBuffer,
        y_q: &DeviceBuffer,
        y_k: &DeviceBuffer,
        y_v: &DeviceBuffer,
        m_q: u32,
        m_k: u32,
        m_v: u32,
        k: u32,
    ) -> Result<()> {
        let mut qq = w_q_qs.as_ptr();
        let mut qs = w_q_s.as_ptr();
        let mut kq = w_k_qs.as_ptr();
        let mut ks = w_k_s.as_ptr();
        let mut vq = w_v_qs.as_ptr();
        let mut vs = w_v_s.as_ptr();
        let mut xp = x.as_ptr();
        let mut yq = y_q.as_ptr();
        let mut yk = y_k.as_ptr();
        let mut yv = y_v.as_ptr();
        let mut mq = m_q;
        let mut mk = m_k;
        let mut mv = m_v;
        let mut kk = k;
        let mut params = [
            &mut qq as *mut _ as *mut c_void,
            &mut qs as *mut _ as *mut c_void,
            &mut kq as *mut _ as *mut c_void,
            &mut ks as *mut _ as *mut c_void,
            &mut vq as *mut _ as *mut c_void,
            &mut vs as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yq as *mut _ as *mut c_void,
            &mut yk as *mut _ as *mut c_void,
            &mut yv as *mut _ as *mut c_void,
            &mut mq as *mut _ as *mut c_void,
            &mut mk as *mut _ as *mut c_void,
            &mut mv as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
        ];
        let total = m_q + m_k + m_v;
        unsafe {
            self.fn_full_qkv_proj2_q8.launch(
                [total.div_ceil(8), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn shared_gate_up_swiglu2_q8g32_f32(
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
        let mut gq = wg_qs.as_ptr();
        let mut gs = wg_scales.as_ptr();
        let mut uq = wu_qs.as_ptr();
        let mut us = wu_scales.as_ptr();
        let mut xp = x.as_ptr();
        let mut op = out.as_ptr();
        let mut id = inter_dim;
        let mut hd = hidden;
        let mut params = [
            &mut gq as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void,
            &mut uq as *mut _ as *mut c_void,
            &mut us as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_shared_gate_up_swiglu2_q8.launch(
                [inter_dim.div_ceil(8), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn shared_down_add_gated2_q8g32_f32(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        act: &DeviceBuffer,
        gate_scalar: &DeviceBuffer,
        y_accum: &DeviceBuffer,
        hidden: u32,
        inter_dim: u32,
    ) -> Result<()> {
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut ap = act.as_ptr();
        let mut gp = gate_scalar.as_ptr();
        let mut yp = y_accum.as_ptr();
        let mut hd = hidden;
        let mut id = inter_dim;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut ap as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_shared_down_add_gated2_q8.launch(
                [hidden.div_ceil(8), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }
}
