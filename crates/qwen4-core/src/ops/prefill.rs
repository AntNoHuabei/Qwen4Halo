//! Prefill 阶段专用 Batch-2048 W4A8 INT8 WMMA、Grouped MoE 与跨层融合算子。

use std::ffi::c_void;

use qwen4_hip::{DeviceBuffer, HipStream, Result};

use super::Qwen4Kernels;

impl Qwen4Kernels {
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
        if batch == 3 {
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
            return unsafe {
                if k >= 4096 && m <= 1024 {
                    self.fn_gemv3_q8g32_splitk4.launch([m.div_ceil(2), 1, 1], [256, 1, 1], 0, stream, &mut params)
                } else {
                    self.fn_gemv3_q8g32.launch([m.div_ceil(8), 1, 1], [256, 1, 1], 0, stream, &mut params)
                }
            };
        }
        // `gemm_q8g32_batch_f32` allocates `float acc[PREFILL_MAX_B=8]` on device stack;
        // chunk larger batches into <= 8-token tiles to prevent stack buffer overflow.
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut mm = m;
        let mut kk = k;
        let x_base = x.as_ptr() as *const u8;
        let y_base = y.as_ptr() as *mut u8;
        let x_row_bytes = (k as usize) * std::mem::size_of::<f32>();
        let y_row_bytes = (m as usize) * std::mem::size_of::<f32>();
        let mut off = 0u32;
        while off < batch {
            let chunk = (batch - off).min(8);
            let mut xp = unsafe { x_base.add((off as usize) * x_row_bytes) as *mut c_void };
            let mut yp = unsafe { y_base.add((off as usize) * y_row_bytes) as *mut c_void };
            let mut bb = chunk;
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
                self.fn_gemm_q8g32_batch.launch(
                    [m.div_ceil(8), 1, 1],
                    [256, 1, 1],
                    0,
                    stream,
                    &mut params,
                )?;
            }
            off += chunk;
        }
        Ok(())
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

    pub fn moe_topk_gate_up_swiglu_batch_q8g32(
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
        assert!(hidden.is_multiple_of(32));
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
            self.fn_moe_gate_up_swiglu_batch_q8.launch(
                [inter_dim.div_ceil(4), top_k, batch],
                [128, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn moe_topk_down_accum_batch_q8g32(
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
        assert!(inter_dim.is_multiple_of(32));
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
            self.fn_moe_down_accum_batch_q8.launch(
                [hidden.div_ceil(8), batch, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn wmma_i8_gemm_q8g32_f32(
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
        assert!(k.is_multiple_of(32), "wmma_i8_gemm_q8g32_f32 requires k % 32 == 0, got {k}");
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
            self.fn_wmma_i8_gemm_q8g32.launch(
                [m.div_ceil(64), batch.div_ceil(128), 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn moe_grouped_gate_up_swiglu_i8_q8g32(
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
            self.fn_moe_grouped_gate_up_swiglu_i8_q8.launch(
                [inter_dim.div_ceil(64), num_experts, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn moe_grouped_down_accum_i8_q8g32(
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
            self.fn_moe_grouped_down_accum_i8_q8.launch(
                [hidden.div_ceil(64), num_experts, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn wmma_i8_hc_up_gated_mean_q8g32(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        x_i8: &DeviceBuffer,
        x_scales: &DeviceBuffer,
        h_norm_bf16: &DeviceBuffer,
        mixed_out: &DeviceBuffer,
        batch: u32,
        hc_count: u32,
        hidden: u32,
    ) -> Result<()> {
        let mut qp = w_qs.as_ptr();
        let mut wsp = w_scales.as_ptr();
        let mut xp = x_i8.as_ptr();
        let mut xsp = x_scales.as_ptr();
        let mut hnp = h_norm_bf16.as_ptr();
        let mut op = mixed_out.as_ptr();
        let mut bb = batch;
        let mut hc = hc_count;
        let mut hd = hidden;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut wsp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut xsp as *mut _ as *mut c_void,
            &mut hnp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_wmma_i8_hc_up_gated_mean_q8.launch(
                [hidden.div_ceil(64), batch.div_ceil(64), 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn hc_down_inject_batch_q8g32_f32(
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
        let mut bb = batch;
        let mut md = m_down;
        let mut mi = m_inj;
        let mut kk = k;
        let mut sc = inv_scale;
        if batch == 3 {
            let mut params3 = [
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
                self.fn_hc_down_inject3_q8.launch(
                    [m_down + m_inj, 1, 1],
                    [128, 1, 1],
                    0,
                    stream,
                    &mut params3,
                )
            };
        }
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
            self.fn_hc_down_inject_batch_q8.launch(
                [(m_down + m_inj).div_ceil(4), 1, 1],
                [128, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn hc_up_gated_mean_batch_q8g32_f32(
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
        let mut bb = batch;
        let mut hc = hc_count;
        let mut hd = hidden;
        let mut lr = lowrank;
        if batch == 3 {
            let mut params3 = [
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
                self.fn_hc_up_gated_mean3_q8.launch(
                    [hidden.div_ceil(16), 1, 1],
                    [256, 1, 1],
                    0,
                    stream,
                    &mut params3,
                )
            };
        }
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
            self.fn_hc_up_gated_mean_batch_q8.launch(
                [hidden.div_ceil(16), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn lin_in_proj_qkvzab_batch_q8g32_f32(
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
        let mut bb = batch;
        let mut mq = m_qkv;
        let mut mz = m_z;
        let mut ma = m_a;
        let mut mb = m_b;
        let mut kk = k;
        let total = m_qkv + m_z + m_a + m_b;
        if batch == 3 {
            let mut params3 = [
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
                self.fn_lin_in_proj_qkvzab3_q8.launch(
                    [total.div_ceil(8), 1, 1],
                    [256, 1, 1],
                    0,
                    stream,
                    &mut params3,
                )
            };
        }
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
            self.fn_lin_in_proj_qkvzab_batch_q8.launch(
                [total.div_ceil(8), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn full_qkv_proj_batch_q8g32_f32(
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
        batch: u32,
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
        let mut bb = batch;
        let mut mq = m_q;
        let mut mk = m_k;
        let mut mv = m_v;
        let mut kk = k;
        let total = m_q + m_k + m_v;
        if batch == 3 {
            let mut params3 = [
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
            return unsafe {
                self.fn_full_qkv_proj3_q8.launch(
                    [total.div_ceil(8), 1, 1],
                    [256, 1, 1],
                    0,
                    stream,
                    &mut params3,
                )
            };
        }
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
            &mut bb as *mut _ as *mut c_void,
            &mut mq as *mut _ as *mut c_void,
            &mut mk as *mut _ as *mut c_void,
            &mut mv as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_full_qkv_proj_batch_q8.launch(
                [total.div_ceil(8), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn shared_gate_up_swiglu_batch_q8g32_f32(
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
        let mut gq = wg_qs.as_ptr();
        let mut gs = wg_scales.as_ptr();
        let mut uq = wu_qs.as_ptr();
        let mut us = wu_scales.as_ptr();
        let mut xp = x.as_ptr();
        let mut op = out.as_ptr();
        let mut bb = batch;
        let mut id = inter_dim;
        let mut hd = hidden;
        if batch == 3 {
            let mut params3 = [
                &mut gq as *mut _ as *mut c_void,
                &mut gs as *mut _ as *mut c_void,
                &mut uq as *mut _ as *mut c_void,
                &mut us as *mut _ as *mut c_void,
                &mut xp as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut id as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
            ];
            return unsafe {
                self.fn_shared_gate_up_swiglu3_q8.launch(
                    [inter_dim.div_ceil(4), 1, 1],
                    [256, 1, 1],
                    0,
                    stream,
                    &mut params3,
                )
            };
        }
        let mut params = [
            &mut gq as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void,
            &mut uq as *mut _ as *mut c_void,
            &mut us as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_shared_gate_up_swiglu_batch_q8.launch(
                [inter_dim.div_ceil(8), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn shared_down_add_gated_batch_q8g32_f32(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        act: &DeviceBuffer,
        gate_scalar: &DeviceBuffer,
        y_accum: &DeviceBuffer,
        batch: u32,
        hidden: u32,
        inter_dim: u32,
    ) -> Result<()> {
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut ap = act.as_ptr();
        let mut gp = gate_scalar.as_ptr();
        let mut yp = y_accum.as_ptr();
        let mut bb = batch;
        let mut hd = hidden;
        let mut id = inter_dim;
        if batch == 3 {
            let mut params3 = [
                &mut qp as *mut _ as *mut c_void,
                &mut sp as *mut _ as *mut c_void,
                &mut ap as *mut _ as *mut c_void,
                &mut gp as *mut _ as *mut c_void,
                &mut yp as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut id as *mut _ as *mut c_void,
            ];
            return unsafe {
                self.fn_shared_down_add_gated3_q8.launch(
                    [hidden.div_ceil(8), 1, 1],
                    [256, 1, 1],
                    0,
                    stream,
                    &mut params3,
                )
            };
        }
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut ap as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_shared_down_add_gated_batch_q8.launch(
                [hidden.div_ceil(8), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn moe_dedup_small_batch(
        &self,
        stream: &HipStream,
        topk_idx: &DeviceBuffer,
        topk_w: &DeviceBuffer,
        dedup_exp: &DeviceBuffer,
        dedup_mask: &DeviceBuffer,
        dedup_slots: &DeviceBuffer,
        dedup_w: &DeviceBuffer,
        dedup_count: &DeviceBuffer,
        batch: u32,
        top_k: u32,
    ) -> Result<()> {
        assert!(batch <= 3 && batch * top_k <= 32, "moe_dedup_small_batch supports B<=3, B*top_k<=32");
        let mut ip = topk_idx.as_ptr();
        let mut wp = topk_w.as_ptr();
        let mut ep = dedup_exp.as_ptr();
        let mut mp = dedup_mask.as_ptr();
        let mut slp = dedup_slots.as_ptr();
        let mut dwp = dedup_w.as_ptr();
        let mut cp = dedup_count.as_ptr();
        let mut bb = batch;
        let mut tk = top_k;
        let mut params = [
            &mut ip as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut slp as *mut _ as *mut c_void,
            &mut dwp as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_moe_dedup_small_batch.launch([1, 1, 1], [32, 1, 1], 0, stream, &mut params)
        }
    }

    pub fn moe_dedup_gate_up_swiglu_q8g32(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        x: &DeviceBuffer,
        dedup_exp: &DeviceBuffer,
        dedup_mask: &DeviceBuffer,
        dedup_slots: &DeviceBuffer,
        dedup_count: &DeviceBuffer,
        out_h: &DeviceBuffer,
        batch: u32,
        top_k: u32,
        inter_dim: u32,
        hidden: u32,
    ) -> Result<()> {
        assert!(batch <= 3 && batch * top_k <= 32, "moe_dedup_gate_up_swiglu_q8g32 supports B<=3, B*top_k<=32");
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut xp = x.as_ptr();
        let mut ep = dedup_exp.as_ptr();
        let mut mp = dedup_mask.as_ptr();
        let mut slp = dedup_slots.as_ptr();
        let mut cp = dedup_count.as_ptr();
        let mut op = out_h.as_ptr();
        let mut tk = top_k;
        let mut id = inter_dim;
        let mut hd = hidden;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut slp as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_moe_dedup_gate_up_swiglu_q8.launch(
                [inter_dim.div_ceil(8), batch * top_k, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn moe_dedup_down_accum_q8g32(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        h: &DeviceBuffer,
        dedup_exp: &DeviceBuffer,
        dedup_mask: &DeviceBuffer,
        dedup_slots: &DeviceBuffer,
        dedup_w: &DeviceBuffer,
        dedup_count: &DeviceBuffer,
        out_y: &DeviceBuffer,
        batch: u32,
        top_k: u32,
        hidden: u32,
        inter_dim: u32,
    ) -> Result<()> {
        assert!(batch <= 3 && batch * top_k <= 32, "moe_dedup_down_accum_q8g32 supports B<=3, B*top_k<=32");
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut hp = h.as_ptr();
        let mut ep = dedup_exp.as_ptr();
        let mut mp = dedup_mask.as_ptr();
        let mut slp = dedup_slots.as_ptr();
        let mut dwp = dedup_w.as_ptr();
        let mut cp = dedup_count.as_ptr();
        let mut op = out_y.as_ptr();
        let mut bb = batch;
        let mut tk = top_k;
        let mut hd = hidden;
        let mut id = inter_dim;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut slp as *mut _ as *mut c_void,
            &mut dwp as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_moe_dedup_down_accum_q8.launch(
                [hidden.div_ceil(8), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_dedup_b6_small_batch(
        &self,
        stream: &HipStream,
        topk_idx: &DeviceBuffer,
        topk_w: &DeviceBuffer,
        dedup_exp: &DeviceBuffer,
        dedup_mask: &DeviceBuffer,
        dedup_slots: &DeviceBuffer,
        dedup_w: &DeviceBuffer,
        dedup_count: &DeviceBuffer,
        batch: u32,
        top_k: u32,
    ) -> Result<()> {
        assert!(batch <= 6 && batch * top_k <= 48, "moe_dedup_b6_small_batch supports B<=6, B*top_k<=48");
        let mut ip = topk_idx.as_ptr();
        let mut wp = topk_w.as_ptr();
        let mut ep = dedup_exp.as_ptr();
        let mut mp = dedup_mask.as_ptr();
        let mut slp = dedup_slots.as_ptr();
        let mut dwp = dedup_w.as_ptr();
        let mut cp = dedup_count.as_ptr();
        let mut bb = batch;
        let mut tk = top_k;
        let mut params = [
            &mut ip as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut slp as *mut _ as *mut c_void,
            &mut dwp as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_moe_dedup_b6_small_batch.launch([1, 1, 1], [32, 1, 1], 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_dedup_b6_gate_up_swiglu_q8g32(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        x: &DeviceBuffer,
        dedup_exp: &DeviceBuffer,
        dedup_mask: &DeviceBuffer,
        dedup_slots: &DeviceBuffer,
        dedup_count: &DeviceBuffer,
        out_h: &DeviceBuffer,
        batch: u32,
        top_k: u32,
        inter_dim: u32,
        hidden: u32,
    ) -> Result<()> {
        assert!(batch <= 6 && batch * top_k <= 48, "moe_dedup_b6_gate_up_swiglu_q8g32 supports B<=6");
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut xp = x.as_ptr();
        let mut ep = dedup_exp.as_ptr();
        let mut mp = dedup_mask.as_ptr();
        let mut slp = dedup_slots.as_ptr();
        let mut cp = dedup_count.as_ptr();
        let mut op = out_h.as_ptr();
        let mut tk = top_k;
        let mut id = inter_dim;
        let mut hd = hidden;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut slp as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_moe_dedup_b6_gate_up_swiglu_q8.launch(
                [inter_dim.div_ceil(8), batch * top_k, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_dedup_b6_down_accum_q8g32(
        &self,
        stream: &HipStream,
        w_qs: &DeviceBuffer,
        w_scales: &DeviceBuffer,
        h: &DeviceBuffer,
        dedup_exp: &DeviceBuffer,
        dedup_mask: &DeviceBuffer,
        dedup_slots: &DeviceBuffer,
        dedup_w: &DeviceBuffer,
        dedup_count: &DeviceBuffer,
        out_y: &DeviceBuffer,
        batch: u32,
        top_k: u32,
        hidden: u32,
        inter_dim: u32,
    ) -> Result<()> {
        assert!(batch <= 6 && batch * top_k <= 48, "moe_dedup_b6_down_accum_q8g32 supports B<=6");
        let mut qp = w_qs.as_ptr();
        let mut sp = w_scales.as_ptr();
        let mut hp = h.as_ptr();
        let mut ep = dedup_exp.as_ptr();
        let mut mp = dedup_mask.as_ptr();
        let mut slp = dedup_slots.as_ptr();
        let mut dwp = dedup_w.as_ptr();
        let mut cp = dedup_count.as_ptr();
        let mut op = out_y.as_ptr();
        let mut bb = batch;
        let mut tk = top_k;
        let mut hd = hidden;
        let mut id = inter_dim;
        let mut params = [
            &mut qp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut slp as *mut _ as *mut c_void,
            &mut dwp as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fn_moe_dedup_b6_down_accum_q8.launch(
                [hidden.div_ceil(8), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
    }
}
