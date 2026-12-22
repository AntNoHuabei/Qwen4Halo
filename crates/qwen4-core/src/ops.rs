use std::ffi::c_void;

use qwen4_hip::{
    DeviceBuffer, ELEMENTWISE_HSACO, GEMV_BF16_HSACO, HipFunction, HipModule, HipRuntime,
    HipStream, MROPE_HSACO, Result,
};

/// Loaded `gfx1151` custom kernel library for Qwen4-35B-A3B inference.
pub struct Qwen4Kernels {
    _mod_elem: HipModule,
    _mod_gemv: HipModule,
    _mod_mrope: HipModule,

    fn_rmsnorm: HipFunction,
    fn_swiglu_packed: HipFunction,
    fn_moe_router: HipFunction,
    fn_gemv_bf16: HipFunction,
    fn_mrope_interleaved: HipFunction,
}

impl Qwen4Kernels {
    pub fn load(rt: &HipRuntime) -> Result<Self> {
        let mod_elem = rt.load_module(ELEMENTWISE_HSACO)?;
        let mod_gemv = rt.load_module(GEMV_BF16_HSACO)?;
        let mod_mrope = rt.load_module(MROPE_HSACO)?;

        let fn_rmsnorm = mod_elem.get_function("rmsnorm_f32_bf16w")?;
        let fn_swiglu_packed = mod_elem.get_function("swiglu_packed_f32")?;
        let fn_moe_router = mod_elem.get_function("moe_router_softmax_topk_f32")?;
        let fn_gemv_bf16 = mod_gemv.get_function("gemv_bf16_f32")?;
        let fn_mrope_interleaved = mod_mrope.get_function("mrope_interleaved_f32")?;

        Ok(Self {
            _mod_elem: mod_elem,
            _mod_gemv: mod_gemv,
            _mod_mrope: mod_mrope,
            fn_rmsnorm,
            fn_swiglu_packed,
            fn_moe_router,
            fn_gemv_bf16,
            fn_mrope_interleaved,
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
        assert!(num_experts <= 256, "kernel supports up to 256 experts");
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
        assert!(k % 8 == 0, "gemv_bf16_f32 requires k % 8 == 0, got {k}");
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
}
