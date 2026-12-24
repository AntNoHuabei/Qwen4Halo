//! GPU 算子数值精度与 TFLOPs 回归测试。

use super::*;
use qwen4_hip::HipRuntime;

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

    #[test]
    fn verify_all_m2_part2_kernels_on_gpu() {
        let rt = HipRuntime::init(0).expect("HIP runtime init failed");
        let ops = Qwen4Kernels::load(&rt).expect("kernel load failed");
        let stream = rt.create_stream().unwrap();

        // 6. Causal Conv1d Decode Step (channels=512, kernel_dim=4, SiLU)
        {
            let ch = 512usize;
            let kd = 4usize;
            let st_len = kd - 1;
            let x_new: Vec<f32> = (0..ch).map(|i| det_val(i + 11)).collect();
            let state_init: Vec<f32> = (0..ch * st_len).map(|i| det_val(i + 22)).collect();
            let w_bf16: Vec<u16> = (0..ch * kd).map(|i| f32_to_bf16(det_val(i + 33) * 0.5)).collect();

            let x_dev = rt.alloc_device(ch * 4).unwrap();
            let st_dev = rt.alloc_device(ch * st_len * 4).unwrap();
            let w_dev = rt.alloc_device(ch * kd * 2).unwrap();
            let o_dev = rt.alloc_device(ch * 4).unwrap();
            x_dev.copy_from_slice(&x_new).unwrap();
            st_dev.copy_from_slice(&state_init).unwrap();
            w_dev.copy_from_slice(&w_bf16).unwrap();

            ops.causal_conv1d_step_f32_bf16w(&stream, &x_dev, &st_dev, &w_dev, &o_dev, ch as u32, kd as u32, true)
                .unwrap();
            stream.synchronize().unwrap();

            let mut o_gpu = vec![0.0f32; ch];
            let mut st_gpu = vec![0.0f32; ch * st_len];
            o_dev.copy_to_slice(&mut o_gpu).unwrap();
            st_dev.copy_to_slice(&mut st_gpu).unwrap();

            let mut max_err = 0.0f32;
            for c in 0..ch {
                let mut acc = 0.0f64;
                for k in 0..st_len {
                    acc += state_init[c * st_len + k] as f64 * bf16_to_f32(w_bf16[c * kd + k]) as f64;
                }
                acc += x_new[c] as f64 * bf16_to_f32(w_bf16[c * kd + st_len]) as f64;
                let exp_o = (acc / (1.0 + (-acc).exp())) as f32;
                max_err = max_err.max((o_gpu[c] - exp_o).abs());
                assert_eq!(st_gpu[c * st_len], state_init[c * st_len + 1]);
                assert_eq!(st_gpu[c * st_len + 1], state_init[c * st_len + 2]);
                assert_eq!(st_gpu[c * st_len + 2], x_new[c]);
            }
            assert!(max_err < 1e-5, "CausalConv1d max_err={max_err}");
        }

        // 7. Gated DeltaNet FP32 Recurrent Step (Qwen4 exact dims: 16 K-heads, 32 V-heads, 128x128)
        {
            let nkh = 16usize;
            let nvh = 32usize;
            let kd = 128usize;
            let vd = 128usize;
            let eps = 1e-6f32;

            let q_host: Vec<f32> = (0..nkh * kd).map(|i| det_val(i + 101)).collect();
            let k_host: Vec<f32> = (0..nkh * kd).map(|i| det_val(i + 202)).collect();
            let v_host: Vec<f32> = (0..nvh * vd).map(|i| det_val(i + 303)).collect();
            let decay_host: Vec<f32> = (0..nvh).map(|i| 0.85 + 0.1 * det_val(i + 404).abs()).collect();
            let beta_host: Vec<f32> = (0..nvh).map(|i| 0.2 + 0.6 * det_val(i + 505).abs()).collect();
            let s_init: Vec<f32> = (0..nvh * kd * vd).map(|i| det_val(i + 606) * 0.1).collect();

            let q_dev = rt.alloc_device(q_host.len() * 4).unwrap();
            let k_dev = rt.alloc_device(k_host.len() * 4).unwrap();
            let v_dev = rt.alloc_device(v_host.len() * 4).unwrap();
            let d_dev = rt.alloc_device(decay_host.len() * 4).unwrap();
            let b_dev = rt.alloc_device(beta_host.len() * 4).unwrap();
            let s_dev = rt.alloc_device(s_init.len() * 4).unwrap();
            let o_dev = rt.alloc_device(v_host.len() * 4).unwrap();

            q_dev.copy_from_slice(&q_host).unwrap();
            k_dev.copy_from_slice(&k_host).unwrap();
            v_dev.copy_from_slice(&v_host).unwrap();
            d_dev.copy_from_slice(&decay_host).unwrap();
            b_dev.copy_from_slice(&beta_host).unwrap();
            s_dev.copy_from_slice(&s_init).unwrap();

            ops.gated_deltanet_step_f32(
                &stream,
                &q_dev,
                &k_dev,
                &v_dev,
                &d_dev,
                &b_dev,
                &s_dev,
                &o_dev,
                nkh as u32,
                nvh as u32,
                kd as u32,
                vd as u32,
                true,
                eps,
            )
            .unwrap();
            stream.synchronize().unwrap();

            let mut o_gpu = vec![0.0f32; nvh * vd];
            o_dev.copy_to_slice(&mut o_gpu).unwrap();

            let mut max_err = 0.0f32;
            let q_scale = 1.0 / (kd as f64).sqrt();
            for vh in 0..nvh {
                let kh = vh / (nvh / nkh);
                let q_sl = &q_host[kh * kd..(kh + 1) * kd];
                let k_sl = &k_host[kh * kd..(kh + 1) * kd];
                let qn = (q_sl.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() + eps as f64).sqrt();
                let kn = (k_sl.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() + eps as f64).sqrt();
                let q_u: Vec<f64> = q_sl.iter().map(|&x| (x as f64 / qn) * q_scale).collect();
                let k_u: Vec<f64> = k_sl.iter().map(|&x| x as f64 / kn).collect();
                let dec = decay_host[vh] as f64;
                let bet = beta_host[vh] as f64;

                for j in 0..vd {
                    let mut v_pred = 0.0f64;
                    for i in 0..kd {
                        v_pred += (s_init[(vh * kd + i) * vd + j] as f64 * dec) * k_u[i];
                    }
                    let delta = bet * (v_host[vh * vd + j] as f64 - v_pred);
                    let mut out_j = 0.0f64;
                    for i in 0..kd {
                        let s_new = s_init[(vh * kd + i) * vd + j] as f64 * dec + k_u[i] * delta;
                        out_j += s_new * q_u[i];
                    }
                    max_err = max_err.max((o_gpu[vh * vd + j] - out_j as f32).abs());
                }
            }
            assert!(max_err < 1e-4, "GatedDeltaNet max_err={max_err}");
        }

        // 8. GQA Decode Attention (Qwen4 exact dims: 16 Q-heads, 2 KV-heads, head_dim=256, seq_len=64)
        {
            let nqh = 16usize;
            let nkvh = 2usize;
            let hd = 256usize;
            let seq_len = 64usize;
            let scale = 1.0f32 / (hd as f32).sqrt();

            let q_host: Vec<f32> = (0..nqh * hd).map(|i| det_val(i + 707)).collect();
            let k_host: Vec<f32> = (0..seq_len * nkvh * hd).map(|i| det_val(i + 808)).collect();
            let v_host: Vec<f32> = (0..seq_len * nkvh * hd).map(|i| det_val(i + 909)).collect();
            let k_bf16: Vec<u16> = k_host.iter().map(|&v| f32_to_bf16(v)).collect();
            let v_bf16: Vec<u16> = v_host.iter().map(|&v| f32_to_bf16(v)).collect();

            let q_dev = rt.alloc_device(q_host.len() * 4).unwrap();
            let k_dev = rt.alloc_device(k_bf16.len() * 2).unwrap();
            let v_dev = rt.alloc_device(v_bf16.len() * 2).unwrap();
            let o_dev = rt.alloc_device(q_host.len() * 4).unwrap();
            q_dev.copy_from_slice(&q_host).unwrap();
            k_dev.copy_from_slice(&k_bf16).unwrap();
            v_dev.copy_from_slice(&v_bf16).unwrap();

            ops.gqa_decode_attn_f32(
                &stream,
                &q_dev,
                &k_dev,
                &v_dev,
                &o_dev,
                seq_len as u32,
                nqh as u32,
                nkvh as u32,
                hd as u32,
                scale,
            )
            .unwrap();
            stream.synchronize().unwrap();

            let mut o_gpu = vec![0.0f32; nqh * hd];
            o_dev.copy_to_slice(&mut o_gpu).unwrap();

            let mut max_err = 0.0f32;
            for qh in 0..nqh {
                let kvh = qh / (nqh / nkvh);
                let mut scores = vec![0.0f64; seq_len];
                let mut max_s = f64::NEG_INFINITY;
                for t in 0..seq_len {
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        dot += q_host[qh * hd + d] as f64
                            * k_host[(t * nkvh + kvh) * hd + d] as f64;
                    }
                    scores[t] = dot * scale as f64;
                    max_s = max_s.max(scores[t]);
                }
                let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                let sum: f64 = exps.iter().sum();
                for d in 0..hd {
                    let mut acc = 0.0f64;
                    for t in 0..seq_len {
                        acc += (exps[t] / sum) * v_host[(t * nkvh + kvh) * hd + d] as f64;
                    }
                    max_err = max_err.max((o_gpu[qh * hd + d] - acc as f32).abs());
                }
            }
            assert!(max_err < 1e-2, "GQA Decode Attn max_err={max_err}");

            // 8b. Split-KV FlashDecoding (B=1, B=2, B=3 & long seq_len=531) vs reference
            {
                let seq_long = 531usize;
                let batch = 3usize;
                let splits = 64u32;
                let ql: Vec<f32> = (0..batch * nqh * hd).map(|i| det_val(i + 131)).collect();
                let kl: Vec<f32> = (0..(seq_long + batch) * nkvh * hd)
                    .map(|i| det_val(i + 242))
                    .collect();
                let vl: Vec<f32> = (0..(seq_long + batch) * nkvh * hd)
                    .map(|i| det_val(i + 353))
                    .collect();
                let kl_bf16: Vec<u16> = kl.iter().map(|&v| f32_to_bf16(v)).collect();
                let vl_bf16: Vec<u16> = vl.iter().map(|&v| f32_to_bf16(v)).collect();

                let qd = rt.alloc_device(ql.len() * 4).unwrap();
                let kd = rt.alloc_device(kl_bf16.len() * 2).unwrap();
                let vd = rt.alloc_device(vl_bf16.len() * 2).unwrap();
                let od = rt.alloc_device(ql.len() * 4).unwrap();
                let po = rt
                    .alloc_device(batch * nqh * (splits as usize) * hd * 4)
                    .unwrap();
                let pm = rt.alloc_device(batch * nqh * (splits as usize) * 4).unwrap();
                let pl = rt.alloc_device(batch * nqh * (splits as usize) * 4).unwrap();
                let pos_d = rt.alloc_device(4).unwrap();
                qd.copy_from_slice(&ql).unwrap();
                kd.copy_from_slice(&kl_bf16).unwrap();
                vd.copy_from_slice(&vl_bf16).unwrap();
                pos_d.copy_from_slice(&[(seq_long - 1) as i32]).unwrap();

                ops.gqa_flash_decode_f32(
                    &stream,
                    &qd,
                    &kd,
                    &vd,
                    &od,
                    &po,
                    &pm,
                    &pl,
                    Some(&pos_d),
                    0,
                    batch as u32,
                    nqh as u32,
                    nkvh as u32,
                    splits,
                    scale,
                )
                .unwrap();
                stream.synchronize().unwrap();

                let mut o_flash = vec![0.0f32; batch * nqh * hd];
                od.copy_to_slice(&mut o_flash).unwrap();

                let mut max_err_fd = 0.0f32;
                for tok in 0..batch {
                    let cur_len = seq_long + tok;
                    for qh in 0..nqh {
                        let kvh = qh / (nqh / nkvh);
                        let mut scores = vec![0.0f64; cur_len];
                        let mut max_s = f64::NEG_INFINITY;
                        for t in 0..cur_len {
                            let mut dot = 0.0f64;
                            for d in 0..hd {
                                dot += ql[(tok * nqh + qh) * hd + d] as f64
                                    * bf16_to_f32(kl_bf16[(t * nkvh + kvh) * hd + d]) as f64;
                            }
                            scores[t] = dot * scale as f64;
                            max_s = max_s.max(scores[t]);
                        }
                        let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                        let sum: f64 = exps.iter().sum();
                        for d in 0..hd {
                            let mut acc = 0.0f64;
                            for t in 0..cur_len {
                                acc += (exps[t] / sum)
                                    * bf16_to_f32(vl_bf16[(t * nkvh + kvh) * hd + d]) as f64;
                            }
                            let got = o_flash[(tok * nqh + qh) * hd + d];
                            max_err_fd = max_err_fd.max((got - acc as f32).abs());
                        }
                    }
                }
                assert!(
                    max_err_fd < 1e-2,
                    "Split-KV WMMA FlashDecoding max_err={max_err_fd} (expected < 1e-2)"
                );
            }

            // 8c. GQA-8 Shared-KV Prefill WMMA FlashAttention-2 vs CPU reference
            {
                let base_pos = 45usize;
                let batch = 19usize;
                let total_kv = base_pos + batch;
                let qp: Vec<f32> = (0..batch * nqh * hd).map(|i| det_val(i + 511)).collect();
                let kp: Vec<f32> = (0..total_kv * nkvh * hd)
                    .map(|i| det_val(i + 612))
                    .collect();
                let vp: Vec<f32> = (0..total_kv * nkvh * hd)
                    .map(|i| det_val(i + 713))
                    .collect();
                let kp_bf16: Vec<u16> = kp.iter().map(|&v| f32_to_bf16(v)).collect();
                let vp_bf16: Vec<u16> = vp.iter().map(|&v| f32_to_bf16(v)).collect();

                let qd = rt.alloc_device(qp.len() * 4).unwrap();
                let kd = rt.alloc_device(kp_bf16.len() * 2).unwrap();
                let vd = rt.alloc_device(vp_bf16.len() * 2).unwrap();
                let od = rt.alloc_device(qp.len() * 4).unwrap();
                qd.copy_from_slice(&qp).unwrap();
                kd.copy_from_slice(&kp_bf16).unwrap();
                vd.copy_from_slice(&vp_bf16).unwrap();

                ops.gqa_causal_attn_batch_f32(
                    &stream,
                    &qd,
                    &kd,
                    &vd,
                    &od,
                    base_pos as u32,
                    batch as u32,
                    nqh as u32,
                    nkvh as u32,
                    hd as u32,
                    scale,
                )
                .unwrap();
                stream.synchronize().unwrap();

                let mut o_prefill = vec![0.0f32; batch * nqh * hd];
                od.copy_to_slice(&mut o_prefill).unwrap();

                let mut max_err_pf = 0.0f32;
                for tok in 0..batch {
                    let cur_len = base_pos + tok + 1;
                    for qh in 0..nqh {
                        let kvh = qh / (nqh / nkvh);
                        let mut scores = vec![0.0f64; cur_len];
                        let mut max_s = f64::NEG_INFINITY;
                        for t in 0..cur_len {
                            let mut dot = 0.0f64;
                            for d in 0..hd {
                                dot += qp[(tok * nqh + qh) * hd + d] as f64
                                    * bf16_to_f32(kp_bf16[(t * nkvh + kvh) * hd + d]) as f64;
                            }
                            scores[t] = dot * scale as f64;
                            max_s = max_s.max(scores[t]);
                        }
                        let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                        let sum: f64 = exps.iter().sum();
                        for d in 0..hd {
                            let mut acc = 0.0f64;
                            for t in 0..cur_len {
                                acc += (exps[t] / sum)
                                    * bf16_to_f32(vp_bf16[(t * nkvh + kvh) * hd + d]) as f64;
                            }
                            let got = o_prefill[(tok * nqh + qh) * hd + d];
                            max_err_pf = max_err_pf.max((got - acc as f32).abs());
                        }
                    }
                }
                assert!(
                    max_err_pf < 2e-2,
                    "GQA-8 Prefill WMMA FlashAttention max_err={max_err_pf} (expected < 2e-2)"
                );

                // 8d. Quantized KV Cache (Q8_G32 & FWHT+Q4_G32): append + Shared-KV B=3 Decode + GQA-8 WMMA Prefill!
                for &qmode in &[crate::KvQuantMode::Q8, crate::KvQuantMode::Q4Wht] {
                    let data_bytes = total_kv * nkvh * qmode.data_bytes_per_head(hd);
                    let scale_bytes = total_kv * nkvh * qmode.scale_bytes_per_head(hd);
                    let k_in = rt.alloc_device(kp.len() * 4).unwrap();
                    let v_in = rt.alloc_device(vp.len() * 4).unwrap();
                    k_in.copy_from_slice(&kp).unwrap();
                    v_in.copy_from_slice(&vp).unwrap();

                    let k_data = rt.alloc_device(data_bytes).unwrap();
                    let k_scales = rt.alloc_device(scale_bytes).unwrap();
                    let v_data = rt.alloc_device(data_bytes).unwrap();
                    let v_scales = rt.alloc_device(scale_bytes).unwrap();

                    ops.kv_cache_append_quant_f32(
                        &stream,
                        &k_in,
                        &v_in,
                        &k_data,
                        &k_scales,
                        &v_data,
                        &v_scales,
                        None,
                        0,
                        total_kv as u32,
                        nkvh as u32,
                        qmode,
                    )
                    .unwrap();

                    // Test Quantized GQA-8 Prefill WMMA
                    ops.gqa_causal_attn_batch_quant_f32(
                        &stream,
                        &qd,
                        &k_data,
                        &k_scales,
                        &v_data,
                        &v_scales,
                        &od,
                        base_pos as u32,
                        batch as u32,
                        nqh as u32,
                        nkvh as u32,
                        qmode,
                        scale,
                    )
                    .unwrap();
                    stream.synchronize().unwrap();
                    let mut o_qpf = vec![0.0f32; batch * nqh * hd];
                    od.copy_to_slice(&mut o_qpf).unwrap();

                    let mut max_err_qpf = 0.0f32;
                    for i in 0..o_qpf.len() {
                        max_err_qpf = max_err_qpf.max((o_qpf[i] - o_prefill[i]).abs());
                    }
                    let tol_pf = if qmode == crate::KvQuantMode::Q8 { 2e-2 } else { 9e-2 };
                    println!(
                        "[KV {:?} Prefill GQA8 WMMA] max_err vs BF16 = {:.5} (tol={:.3})",
                        qmode, max_err_qpf, tol_pf
                    );
                    assert!(
                        max_err_qpf < tol_pf,
                        "KV {:?} Prefill max_err={max_err_qpf} >= {tol_pf}",
                        qmode
                    );

                    // Test Quantized Shared-KV Batch-3 Split-KV Decode (last 3 tokens of batch)
                    let dec_b = 3usize;
                    let dec_base_seq = base_pos + 1; // matches tok=0,1,2 in qp
                    let q_b3: Vec<f32> = qp[0..dec_b * nqh * hd].to_vec();
                    let q_b3_dev = rt.alloc_device(q_b3.len() * 4).unwrap();
                    let o_b3_dev = rt.alloc_device(q_b3.len() * 4).unwrap();
                    let num_splits = 16usize;
                    let po = rt.alloc_device(dec_b * nqh * num_splits * hd * 4).unwrap();
                    let pm = rt.alloc_device(dec_b * nqh * num_splits * 4).unwrap();
                    let pl = rt.alloc_device(dec_b * nqh * num_splits * 4).unwrap();
                    q_b3_dev.copy_from_slice(&q_b3).unwrap();

                    ops.gqa_flash_decode_quant_f32(
                        &stream,
                        &q_b3_dev,
                        &k_data,
                        &k_scales,
                        &v_data,
                        &v_scales,
                        &o_b3_dev,
                        &po,
                        &pm,
                        &pl,
                        None,
                        dec_base_seq as u32,
                        dec_b as u32,
                        nqh as u32,
                        nkvh as u32,
                        num_splits as u32,
                        qmode,
                        scale,
                    )
                    .unwrap();
                    stream.synchronize().unwrap();
                    let mut o_qdec = vec![0.0f32; dec_b * nqh * hd];
                    o_b3_dev.copy_to_slice(&mut o_qdec).unwrap();

                    let mut max_err_qdec = 0.0f32;
                    for i in 0..o_qdec.len() {
                        max_err_qdec = max_err_qdec.max((o_qdec[i] - o_prefill[i]).abs());
                    }
                    println!(
                        "[KV {:?} Shared-KV B=3 FlashDecode] max_err vs BF16 = {:.5} (tol={:.3})",
                        qmode, max_err_qdec, tol_pf
                    );
                    assert!(
                        max_err_qdec < tol_pf,
                        "KV {:?} B=3 FlashDecode max_err={max_err_qdec} >= {tol_pf}",
                        qmode
                    );
                }
            }

            // 8e. GPU Top-K Candidate Filter (2 rows x 248,320 vocab) exact Top-40 match vs CPU sort
            {
                let vocab = 248_320usize;
                let rows = 2usize;
                let mut logits = vec![0.0f32; rows * vocab];
                for (i, v) in logits.iter_mut().enumerate() {
                    *v = det_val(i + 777) * 5.0;
                }
                // Inject known distinct top peaks across vocab
                for r in 0..rows {
                    for k in 0..48usize {
                        let idx = (k * 5003 + r * 997) % vocab;
                        logits[r * vocab + idx] = 20.0 + (k as f32) * 0.25;
                    }
                }
                let l_dev = rt.alloc_device(logits.len() * 4).unwrap();
                let idx_dev = rt
                    .alloc_device(rows * crate::TOPK_CANDIDATES_PER_ROW * 4)
                    .unwrap();
                let val_dev = rt
                    .alloc_device(rows * crate::TOPK_CANDIDATES_PER_ROW * 4)
                    .unwrap();
                l_dev.copy_from_slice(&logits).unwrap();

                ops.topk_candidates_f32(&stream, &l_dev, &idx_dev, &val_dev, rows as u32, vocab as u32)
                    .unwrap();
                stream.synchronize().unwrap();

                let mut got_idx = vec![0u32; rows * crate::TOPK_CANDIDATES_PER_ROW];
                let mut got_val = vec![0.0f32; rows * crate::TOPK_CANDIDATES_PER_ROW];
                idx_dev.copy_to_slice(&mut got_idx).unwrap();
                val_dev.copy_to_slice(&mut got_val).unwrap();

                let sampler = crate::Sampler::new(crate::SamplerConfig::default());
                for r in 0..rows {
                    let mut row_full = logits[r * vocab..(r + 1) * vocab].to_vec();
                    let dist_full = sampler.distribution(&mut row_full, &[]);
                    let cands: Vec<(u32, f32)> = (0..crate::TOPK_CANDIDATES_PER_ROW)
                        .map(|j| {
                            (
                                got_idx[r * crate::TOPK_CANDIDATES_PER_ROW + j],
                                got_val[r * crate::TOPK_CANDIDATES_PER_ROW + j],
                            )
                        })
                        .collect();
                    let dist_fast = sampler.distribution_from_candidates(&cands, &[]);
                    assert_eq!(dist_full.len(), dist_fast.len(), "row {r} top-p len mismatch");
                    for ((id1, p1), (id2, p2)) in dist_full.iter().zip(dist_fast.iter()) {
                        assert_eq!(id1, id2, "row {r} token id mismatch");
                        assert!((p1 - p2).abs() < 1e-6, "row {r} prob mismatch {p1} vs {p2}");
                    }
                }
            }
        }

        // 9. Fused Top-8 MoE (Gate+Up+SwiGLU -> Down+WeightedAccum)
        {
            let num_experts = 16usize; // subset for fast unit test
            let top_k = 8usize;
            let hidden = 256usize;
            let inter = 128usize;

            let w_gu: Vec<u16> = (0..num_experts * 2 * inter * hidden)
                .map(|i| f32_to_bf16(det_val(i + 123) * 0.25))
                .collect();
            let w_dn: Vec<u16> = (0..num_experts * hidden * inter)
                .map(|i| f32_to_bf16(det_val(i + 456) * 0.25))
                .collect();
            let x_host: Vec<f32> = (0..hidden).map(|i| det_val(i + 789)).collect();
            let topk_idx: Vec<i32> = vec![14, 3, 9, 0, 11, 5, 2, 15];
            let topk_w: Vec<f32> = vec![0.25, 0.20, 0.15, 0.12, 0.10, 0.08, 0.06, 0.04];

            let w_gu_dev = rt.alloc_device(w_gu.len() * 2).unwrap();
            let w_dn_dev = rt.alloc_device(w_dn.len() * 2).unwrap();
            let x_dev = rt.alloc_device(hidden * 4).unwrap();
            let idx_dev = rt.alloc_device(top_k * 4).unwrap();
            let tw_dev = rt.alloc_device(top_k * 4).unwrap();
            let h_dev = rt.alloc_device(top_k * inter * 4).unwrap();
            let y_dev = rt.alloc_device(hidden * 4).unwrap();

            w_gu_dev.copy_from_slice(&w_gu).unwrap();
            w_dn_dev.copy_from_slice(&w_dn).unwrap();
            x_dev.copy_from_slice(&x_host).unwrap();
            idx_dev.copy_from_slice(&topk_idx).unwrap();
            tw_dev.copy_from_slice(&topk_w).unwrap();

            ops.moe_topk_gate_up_swiglu_bf16(
                &stream,
                &w_gu_dev,
                &x_dev,
                &idx_dev,
                &h_dev,
                top_k as u32,
                inter as u32,
                hidden as u32,
            )
            .unwrap();
            ops.moe_topk_down_accum_bf16(
                &stream,
                &w_dn_dev,
                &h_dev,
                &idx_dev,
                &tw_dev,
                &y_dev,
                top_k as u32,
                hidden as u32,
                inter as u32,
            )
            .unwrap();
            stream.synchronize().unwrap();

            let mut y_gpu = vec![0.0f32; hidden];
            y_dev.copy_to_slice(&mut y_gpu).unwrap();

            let mut y_cpu = vec![0.0f64; hidden];
            for slot in 0..top_k {
                let e = topk_idx[slot] as usize;
                let rw = topk_w[slot] as f64;
                let mut h_cpu = vec![0.0f64; inter];
                for (col, h_slot) in h_cpu.iter_mut().enumerate() {
                    let mut g = 0.0f64;
                    let mut u = 0.0f64;
                    let base_g = (e * 2 * inter + col) * hidden;
                    let base_u = (e * 2 * inter + col + inter) * hidden;
                    for k in 0..hidden {
                        let xv = x_host[k] as f64;
                        g += bf16_to_f32(w_gu[base_g + k]) as f64 * xv;
                        u += bf16_to_f32(w_gu[base_u + k]) as f64 * xv;
                    }
                    *h_slot = (g / (1.0 + (-g).exp())) * u;
                }
                for (row, y_slot) in y_cpu.iter_mut().enumerate() {
                    let mut acc = 0.0f64;
                    let base_d = (e * hidden + row) * inter;
                    for (col, &hv) in h_cpu.iter().enumerate() {
                        acc += bf16_to_f32(w_dn[base_d + col]) as f64 * hv;
                    }
                    *y_slot += rw * acc;
                }
            }

            let mut max_err = 0.0f32;
            for row in 0..hidden {
                max_err = max_err.max((y_gpu[row] - y_cpu[row] as f32).abs());
            }
            assert!(max_err < 1e-3, "Fused MoE Top-8 max_err={max_err}");
        }
    }

    #[test]
    fn verify_q8g32_q4g64_and_fused_moe_q4_on_gpu() {
        use qwen4_weights::{
            dequantize_q4g64, dequantize_q8g32, quantize_f32_to_q4g64, quantize_f32_to_q8g32,
        };

        let rt = HipRuntime::init(0).unwrap();
        let ops = Qwen4Kernels::load(&rt).unwrap();
        let stream = rt.create_stream().unwrap();

        // 10. Q8_G32 GEMV (M=1024, K=2048)
        {
            let m = 1024usize;
            let k = 2048usize;
            let w_f32: Vec<f32> = (0..m * k).map(|i| det_val(i + 31) * 0.5).collect();
            let x_host: Vec<f32> = (0..k).map(|i| det_val(i + 97)).collect();
            let q8 = quantize_f32_to_q8g32(&w_f32, m, k);
            let w_deq = dequantize_q8g32(&q8);

            let qs_dev = rt.alloc_device(q8.qs.len()).unwrap();
            let sc_dev = rt.alloc_device(q8.scales.len() * 4).unwrap();
            let x_dev = rt.alloc_device(k * 4).unwrap();
            let y_dev = rt.alloc_device(m * 4).unwrap();
            qs_dev.copy_from_slice(&q8.qs).unwrap();
            sc_dev.copy_from_slice(&q8.scales).unwrap();
            x_dev.copy_from_slice(&x_host).unwrap();

            ops.gemv_q8g32_f32(&stream, &qs_dev, &sc_dev, &x_dev, &y_dev, m as u32, k as u32)
                .unwrap();
            stream.synchronize().unwrap();

            let mut y_gpu = vec![0.0f32; m];
            y_dev.copy_to_slice(&mut y_gpu).unwrap();

            let mut max_err = 0.0f32;
            for r in 0..m {
                let mut acc = 0.0f64;
                for c in 0..k {
                    acc += w_deq[r * k + c] as f64 * x_host[c] as f64;
                }
                max_err = max_err.max((y_gpu[r] - acc as f32).abs());
            }
            assert!(max_err < 1e-4, "Q8_G32 GEMV max_err={max_err}");
        }

        // 11. Q4_G64 GEMV (M=1024, K=2048)
        {
            let m = 1024usize;
            let k = 2048usize;
            let w_f32: Vec<f32> = (0..m * k).map(|i| det_val(i + 61) * 0.5).collect();
            let x_host: Vec<f32> = (0..k).map(|i| det_val(i + 131)).collect();
            let q4 = quantize_f32_to_q4g64(&w_f32, m, k);
            let w_deq = dequantize_q4g64(&q4);

            let qs_dev = rt.alloc_device(q4.qs.len()).unwrap();
            let sc_dev = rt.alloc_device(q4.scales.len() * 4).unwrap();
            let x_dev = rt.alloc_device(k * 4).unwrap();
            let y_dev = rt.alloc_device(m * 4).unwrap();
            qs_dev.copy_from_slice(&q4.qs).unwrap();
            sc_dev.copy_from_slice(&q4.scales).unwrap();
            x_dev.copy_from_slice(&x_host).unwrap();

            ops.gemv_q4g64_f32(&stream, &qs_dev, &sc_dev, &x_dev, &y_dev, m as u32, k as u32)
                .unwrap();
            stream.synchronize().unwrap();

            let mut y_gpu = vec![0.0f32; m];
            y_dev.copy_to_slice(&mut y_gpu).unwrap();

            let mut max_err = 0.0f32;
            for r in 0..m {
                let mut acc = 0.0f64;
                for c in 0..k {
                    acc += w_deq[r * k + c] as f64 * x_host[c] as f64;
                }
                max_err = max_err.max((y_gpu[r] - acc as f32).abs());
            }
            assert!(max_err < 1e-4, "Q4_G64 GEMV max_err={max_err}");
        }

        // 12. Fused Top-8 MoE Q4_G64 (exact Qwen4 dims: hidden=2048, inter=512, top_k=8) + live throughput print
        {
            let num_experts = 16usize;
            let top_k = 8usize;
            let hidden = 2048usize;
            let inter = 512usize;

            let w_gu_f32: Vec<f32> = (0..num_experts * 2 * inter * hidden)
                .map(|i| det_val(i + 7) * 0.25)
                .collect();
            let w_dn_f32: Vec<f32> = (0..num_experts * hidden * inter)
                .map(|i| det_val(i + 13) * 0.25)
                .collect();
            let q4_gu = quantize_f32_to_q4g64(&w_gu_f32, num_experts * 2 * inter, hidden);
            let q4_dn = quantize_f32_to_q4g64(&w_dn_f32, num_experts * hidden, inter);
            let deq_gu = dequantize_q4g64(&q4_gu);
            let deq_dn = dequantize_q4g64(&q4_dn);

            let x_host: Vec<f32> = (0..hidden).map(|i| det_val(i + 29)).collect();
            let topk_idx: Vec<i32> = vec![15, 2, 11, 0, 8, 5, 13, 4];
            let topk_w: Vec<f32> = vec![0.24, 0.19, 0.16, 0.12, 0.10, 0.08, 0.06, 0.05];

            let gu_q_dev = rt.alloc_device(q4_gu.qs.len()).unwrap();
            let gu_s_dev = rt.alloc_device(q4_gu.scales.len() * 4).unwrap();
            let dn_q_dev = rt.alloc_device(q4_dn.qs.len()).unwrap();
            let dn_s_dev = rt.alloc_device(q4_dn.scales.len() * 4).unwrap();
            let x_dev = rt.alloc_device(hidden * 4).unwrap();
            let idx_dev = rt.alloc_device(top_k * 4).unwrap();
            let tw_dev = rt.alloc_device(top_k * 4).unwrap();
            let h_dev = rt.alloc_device(top_k * inter * 4).unwrap();
            let y_dev = rt.alloc_device(hidden * 4).unwrap();

            gu_q_dev.copy_from_slice(&q4_gu.qs).unwrap();
            gu_s_dev.copy_from_slice(&q4_gu.scales).unwrap();
            dn_q_dev.copy_from_slice(&q4_dn.qs).unwrap();
            dn_s_dev.copy_from_slice(&q4_dn.scales).unwrap();
            x_dev.copy_from_slice(&x_host).unwrap();
            idx_dev.copy_from_slice(&topk_idx).unwrap();
            tw_dev.copy_from_slice(&topk_w).unwrap();

            ops.moe_topk_gate_up_swiglu_q4g64(
                &stream,
                &gu_q_dev,
                &gu_s_dev,
                &x_dev,
                &idx_dev,
                &h_dev,
                top_k as u32,
                inter as u32,
                hidden as u32,
            )
            .unwrap();
            ops.moe_topk_down_accum_q4g64(
                &stream,
                &dn_q_dev,
                &dn_s_dev,
                &h_dev,
                &idx_dev,
                &tw_dev,
                &y_dev,
                top_k as u32,
                hidden as u32,
                inter as u32,
            )
            .unwrap();
            stream.synchronize().unwrap();

            let mut y_gpu = vec![0.0f32; hidden];
            y_dev.copy_to_slice(&mut y_gpu).unwrap();

            let mut y_cpu = vec![0.0f64; hidden];
            for slot in 0..top_k {
                let e = topk_idx[slot] as usize;
                let rw = topk_w[slot] as f64;
                let mut h_cpu = vec![0.0f64; inter];
                for (col, h_slot) in h_cpu.iter_mut().enumerate() {
                    let mut g = 0.0f64;
                    let mut u = 0.0f64;
                    let bg = (e * 2 * inter + col) * hidden;
                    let bu = (e * 2 * inter + col + inter) * hidden;
                    for k in 0..hidden {
                        let xv = x_host[k] as f64;
                        g += deq_gu[bg + k] as f64 * xv;
                        u += deq_gu[bu + k] as f64 * xv;
                    }
                    *h_slot = (g / (1.0 + (-g).exp())) * u;
                }
                for (row, y_slot) in y_cpu.iter_mut().enumerate() {
                    let mut acc = 0.0f64;
                    let bd = (e * hidden + row) * inter;
                    for (col, &hv) in h_cpu.iter().enumerate() {
                        acc += deq_dn[bd + col] as f64 * hv;
                    }
                    *y_slot += rw * acc;
                }
            }

            let mut max_abs_err = 0.0f32;
            let mut max_rel_err = 0.0f32;
            let mut max_mag = 0.0f32;
            for row in 0..hidden {
                let c = y_cpu[row] as f32;
                let g = y_gpu[row];
                let abs_e = (g - c).abs();
                let rel_e = abs_e / c.abs().max(1.0);
                max_abs_err = max_abs_err.max(abs_e);
                max_rel_err = max_rel_err.max(rel_e);
                max_mag = max_mag.max(c.abs());
            }
            println!(
                "[8060S MoE Q4_G64 Accuracy] max_mag={:.2} max_abs_err={:.6} max_rel_err={:.2e}",
                max_mag, max_abs_err, max_rel_err
            );
            assert!(
                max_rel_err < 1e-4,
                "Fused MoE Top-8 Q4_G64 max_rel_err={max_rel_err} (abs={max_abs_err}, mag={max_mag})"
            );

            // Quick GPU event timing over 100 iterations of a single Qwen4 MoE layer (8 experts active)
            let ev0 = rt.create_event().unwrap();
            let ev1 = rt.create_event().unwrap();
            let iters = 100;
            stream.record(&ev0).unwrap();
            for _ in 0..iters {
                ops.moe_topk_gate_up_swiglu_q4g64(
                    &stream,
                    &gu_q_dev,
                    &gu_s_dev,
                    &x_dev,
                    &idx_dev,
                    &h_dev,
                    top_k as u32,
                    inter as u32,
                    hidden as u32,
                )
                .unwrap();
                ops.moe_topk_down_accum_q4g64(
                    &stream,
                    &dn_q_dev,
                    &dn_s_dev,
                    &h_dev,
                    &idx_dev,
                    &tw_dev,
                    &y_dev,
                    top_k as u32,
                    hidden as u32,
                    inter as u32,
                )
                .unwrap();
            }
            stream.record(&ev1).unwrap();
            ev1.synchronize().unwrap();
            let avg_us = (ev0.elapsed_ms(&ev1).unwrap() as f64 * 1000.0) / iters as f64;
            // Bytes read per layer for 8 active experts: 8 * 3 * (2048 * 512) * 4.5 / 8 = 14.155 MB
            let bytes_per_layer = (top_k * 3 * hidden * inter) as f64 * (4.5 / 8.0);
            let eff_gbs = (bytes_per_layer / (avg_us * 1e-6)) / 1e9;
            println!(
                "[8060S MoE Q4_G64 Bench] 1 layer (top-8, 2048x512): {:.1} us | {:.1} GB/s | 40 layers = {:.2} ms",
                avg_us,
                eff_gbs,
                avg_us * 40.0 / 1000.0
            );
        }
    }

    #[test]
    fn verify_wmma_bf16_gemm_and_bench_tflops_on_gpu() {
        let rt = HipRuntime::init(0).unwrap();
        let ops = Qwen4Kernels::load(&rt).unwrap();
        let stream = rt.create_stream().unwrap();

        // Accuracy test: M=64, N=96, K=128
        {
            let (m, n, k) = (64usize, 96usize, 128usize);
            let a_bf16: Vec<u16> = (0..m * k).map(|i| f32_to_bf16(det_val(i + 3) * 0.5)).collect();
            let b_bf16: Vec<u16> = (0..n * k).map(|i| f32_to_bf16(det_val(i + 9) * 0.5)).collect();

            let a_dev = rt.alloc_device(a_bf16.len() * 2).unwrap();
            let b_dev = rt.alloc_device(b_bf16.len() * 2).unwrap();
            let c_dev = rt.alloc_device(m * n * 4).unwrap();
            a_dev.copy_from_slice(&a_bf16).unwrap();
            b_dev.copy_from_slice(&b_bf16).unwrap();

            ops.wmma_gemm_bf16_nt_f32(&stream, &a_dev, &b_dev, &c_dev, m as u32, n as u32, k as u32)
                .unwrap();
            stream.synchronize().unwrap();

            let mut c_gpu = vec![0.0f32; m * n];
            c_dev.copy_to_slice(&mut c_gpu).unwrap();

            let mut max_err = 0.0f32;
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0f64;
                    for kk in 0..k {
                        acc += bf16_to_f32(a_bf16[r * k + kk]) as f64
                            * bf16_to_f32(b_bf16[c * k + kk]) as f64;
                    }
                    max_err = max_err.max((c_gpu[r * n + c] - acc as f32).abs());
                }
            }
            assert!(max_err < 1e-3, "WMMA BF16 GEMM max_err={max_err}");
        }

        // Prefill TFLOPS benchmark: M=1024 tokens, N=2048, K=2048
        {
            let (m, n, k) = (1024usize, 2048usize, 2048usize);
            let a_dev = rt.alloc_device(m * k * 2).unwrap();
            let b_dev = rt.alloc_device(n * k * 2).unwrap();
            let c_dev = rt.alloc_device(m * n * 4).unwrap();
            a_dev.zero().unwrap();
            b_dev.zero().unwrap();

            // Warmup
            ops.wmma_gemm_bf16_nt_f32(&stream, &a_dev, &b_dev, &c_dev, m as u32, n as u32, k as u32)
                .unwrap();
            stream.synchronize().unwrap();

            let ev0 = rt.create_event().unwrap();
            let ev1 = rt.create_event().unwrap();
            let iters = 20;
            stream.record(&ev0).unwrap();
            for _ in 0..iters {
                ops.wmma_gemm_bf16_nt_f32(
                    &stream,
                    &a_dev,
                    &b_dev,
                    &c_dev,
                    m as u32,
                    n as u32,
                    k as u32,
                )
                .unwrap();
            }
            stream.record(&ev1).unwrap();
            ev1.synchronize().unwrap();

            let avg_ms = ev0.elapsed_ms(&ev1).unwrap() as f64 / iters as f64;
            let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
            let tflops = (flops / (avg_ms * 1e-3)) / 1e12;
            println!(
                "[8060S WMMA BF16 GEMM Bench] 1024x2048x2048: {:.3} ms | {:.2} TFLOPS",
                avg_ms, tflops
            );
        }
    }

    #[test]
    fn bench_flash_decode_long_ctx_bandwidth() {
        let rt = HipRuntime::init(0).unwrap();
        let ops = Qwen4Kernels::load(&rt).unwrap();
        let stream = rt.create_stream().unwrap();
        let ev0 = rt.create_event().unwrap();
        let ev1 = rt.create_event().unwrap();

        let (nqh, nkvh, hd, splits) = (16usize, 2usize, 256usize, 80usize);
        let max_seq = 100_004usize;
        let q_dev = rt.alloc_device(3 * nqh * hd * 4).unwrap();
        let o_dev = rt.alloc_device(3 * nqh * hd * 4).unwrap();
        let po = rt.alloc_device(3 * nqh * splits * hd * 4).unwrap();
        let pm = rt.alloc_device(3 * nqh * splits * 4).unwrap();
        let pl = rt.alloc_device(3 * nqh * splits * 4).unwrap();
        q_dev.zero().unwrap();

        for &mode in &[
            crate::KvQuantMode::Bf16,
            crate::KvQuantMode::Q8,
            crate::KvQuantMode::Q4Wht,
        ] {
            let db = max_seq * nkvh * mode.data_bytes_per_head(hd);
            let sb = max_seq * nkvh * mode.scale_bytes_per_head(hd);
            let kd = rt.alloc_device(db).unwrap();
            let vd = rt.alloc_device(db).unwrap();
            kd.zero().unwrap();
            vd.zero().unwrap();
            let ks = if sb > 0 {
                let b = rt.alloc_device(sb).unwrap();
                b.zero().unwrap();
                Some(b)
            } else {
                None
            };
            let vs = if sb > 0 {
                let b = rt.alloc_device(sb).unwrap();
                b.zero().unwrap();
                Some(b)
            } else {
                None
            };

            for &seq_len in &[44_000usize, 100_000usize] {
                for &b in &[1u32, 2u32, 3u32] {
                    for _ in 0..2 {
                        if mode == crate::KvQuantMode::Bf16 {
                            ops.gqa_flash_decode_f32(
                                &stream, &q_dev, &kd, &vd, &o_dev, &po, &pm, &pl,
                                None, seq_len as u32, b, nqh as u32, nkvh as u32, splits as u32, 0.0625,
                            ).unwrap();
                        } else {
                            ops.gqa_flash_decode_quant_f32(
                                &stream, &q_dev, &kd, ks.as_ref().unwrap(), &vd, vs.as_ref().unwrap(),
                                &o_dev, &po, &pm, &pl, None, seq_len as u32, b, nqh as u32, nkvh as u32,
                                splits as u32, mode, 0.0625,
                            ).unwrap();
                        }
                    }
                    stream.synchronize().unwrap();
                    let iters = 10;
                    stream.record(&ev0).unwrap();
                    for _ in 0..iters {
                        if mode == crate::KvQuantMode::Bf16 {
                            ops.gqa_flash_decode_f32(
                                &stream, &q_dev, &kd, &vd, &o_dev, &po, &pm, &pl,
                                None, seq_len as u32, b, nqh as u32, nkvh as u32, splits as u32, 0.0625,
                            ).unwrap();
                        } else {
                            ops.gqa_flash_decode_quant_f32(
                                &stream, &q_dev, &kd, ks.as_ref().unwrap(), &vd, vs.as_ref().unwrap(),
                                &o_dev, &po, &pm, &pl, None, seq_len as u32, b, nqh as u32, nkvh as u32,
                                splits as u32, mode, 0.0625,
                            ).unwrap();
                        }
                    }
                    stream.record(&ev1).unwrap();
                    ev1.synchronize().unwrap();
                    let ms = ev0.elapsed_ms(&ev1).unwrap() as f64 / iters as f64;
                    let layer_bytes = seq_len * nkvh * 2 * (mode.data_bytes_per_head(hd) + mode.scale_bytes_per_head(hd));
                    let gbs = (layer_bytes as f64 / (ms * 1e-3)) / 1e9;
                    println!(
                        "[FlashDecode {:5?} seq={:6} B={}] 1-layer={:.3}ms | 10-layer={:.2}ms | eff={:.1} GB/s",
                        mode, seq_len, b, ms, ms * 10.0, gbs
                    );
                }
            }
        }
    }

    #[test]
    fn gpu_war_race_free_router_and_hc_norm_determinism() {
        let rt = HipRuntime::init(0).expect("HIP init");
        let stream = rt.create_stream().expect("HIP stream");
        let ops = Qwen4Kernels::load(&rt).expect("load kernels");

        // 1. Stress moe_router_softmax_topk_f32 at B=2048 (verifies all 3 WAR barriers & no duplicate top-8 experts)
        {
            let batch = 2048usize;
            let num_experts = 256usize;
            let top_k = 8usize;
            let logits: Vec<f32> = (0..batch * num_experts)
                .map(|i| det_val(i + 17) * 6.0)
                .collect();
            let d_logits = rt.alloc_device(logits.len() * 4).unwrap();
            let d_idx = rt.alloc_device(batch * top_k * 4).unwrap();
            let d_w = rt.alloc_device(batch * top_k * 4).unwrap();
            d_logits.copy_from_slice(&logits).unwrap();

            let mut ref_idx = vec![0i32; batch * top_k];
            let mut ref_w = vec![0.0f32; batch * top_k];
            for run in 0..8 {
                ops.moe_router_softmax_topk_f32(
                    &stream,
                    &d_logits,
                    &d_idx,
                    &d_w,
                    batch as u32,
                    num_experts as u32,
                    top_k as u32,
                    true,
                )
                .unwrap();
                stream.synchronize().unwrap();
                let mut cur_idx = vec![0i32; batch * top_k];
                let mut cur_w = vec![0.0f32; batch * top_k];
                d_idx.copy_to_slice(&mut cur_idx).unwrap();
                d_w.copy_to_slice(&mut cur_w).unwrap();
                if run == 0 {
                    for t in 0..batch {
                        let row = &logits[t * num_experts..(t + 1) * num_experts];
                        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let mut probs: Vec<(usize, f32)> = row
                            .iter()
                            .enumerate()
                            .map(|(i, &v)| (i, (v - max_v).exp()))
                            .collect();
                        let sum: f32 = probs.iter().map(|&(_, p)| p).sum();
                        for p in &mut probs {
                            p.1 /= sum;
                        }
                        probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                        let top_sum: f32 = probs[..top_k].iter().map(|&(_, p)| p).sum();
                        for k in 0..top_k {
                            let got_i = cur_idx[t * top_k + k];
                            let got_w = cur_w[t * top_k + k];
                            assert_eq!(got_i, probs[k].0 as i32, "router top-{k} idx mismatch at tok {t}");
                            let exp_w = probs[k].1 / top_sum;
                            assert!(
                                (got_w - exp_w).abs() < 1e-5,
                                "router top-{k} weight mismatch at tok {t}: got {got_w} vs {exp_w}"
                            );
                        }
                    }
                    ref_idx = cur_idx;
                    ref_w = cur_w;
                } else {
                    assert_eq!(cur_idx, ref_idx, "router non-deterministic idx on run {run}");
                    assert_eq!(cur_w, ref_w, "router non-deterministic weights on run {run}");
                }
            }
        }

        // 2. Stress hc_norm_quant_inject_batch_f32 at B=1024 (verifies s_red[0] WAR barriers across 4 streams + absmax)
        {
            let batch = 1024usize;
            let hc_hidden = 4 * 2048usize;
            let streams: Vec<f32> = (0..batch * hc_hidden)
                .map(|i| det_val(i + 41) * 3.0)
                .collect();
            let norm_w: Vec<u16> = (0..hc_hidden)
                .map(|i| f32_to_bf16(det_val(i + 73) * 0.25))
                .collect();
            let inj_w: Vec<u16> = (0..4 * hc_hidden)
                .map(|i| f32_to_bf16(det_val(i + 97) * 0.1))
                .collect();

            let d_streams = rt.alloc_device(streams.len() * 4).unwrap();
            let d_nw = rt.alloc_device(norm_w.len() * 2).unwrap();
            let d_iw = rt.alloc_device(inj_w.len() * 2).unwrap();
            let d_norm_bf16 = rt.alloc_device(batch * hc_hidden * 2).unwrap();
            let d_xi8 = rt.alloc_device(batch * hc_hidden).unwrap();
            let d_xsc = rt.alloc_device(batch * 4).unwrap();
            let d_inj = rt.alloc_device(batch * 4 * 4).unwrap();
            d_streams.copy_from_slice(&streams).unwrap();
            d_nw.copy_from_slice(&norm_w).unwrap();
            d_iw.copy_from_slice(&inj_w).unwrap();

            let mut ref_sc = vec![0.0f32; batch];
            let mut ref_inj = vec![0.0f32; batch * 4];
            for run in 0..8 {
                ops.hc_norm_quant_inject_batch_f32(
                    &stream,
                    &d_streams,
                    None,
                    None,
                    &d_nw,
                    Some(&d_iw),
                    &d_norm_bf16,
                    &d_xi8,
                    &d_xsc,
                    &d_inj,
                    batch as u32,
                    1e-6,
                )
                .unwrap();
                stream.synchronize().unwrap();
                let mut cur_sc = vec![0.0f32; batch];
                let mut cur_inj = vec![0.0f32; batch * 4];
                d_xsc.copy_to_slice(&mut cur_sc).unwrap();
                d_inj.copy_to_slice(&mut cur_inj).unwrap();
                if run == 0 {
                    for t in 0..16 {
                        let mut normed = vec![0.0f32; hc_hidden];
                        let mut amax = 0.0f32;
                        for s in 0..4 {
                            let base = t * hc_hidden + s * 2048;
                            let sq: f64 = streams[base..base + 2048]
                                .iter()
                                .map(|&v| (v as f64) * (v as f64))
                                .sum();
                            let inv_rms = 1.0 / (sq / 2048.0 + 1e-6).sqrt();
                            for d in 0..2048 {
                                let w = 1.0 + f32::from_bits((norm_w[s * 2048 + d] as u32) << 16);
                                let v = (streams[base + d] as f64 * inv_rms) as f32 * w;
                                normed[s * 2048 + d] = v;
                                amax = amax.max(v.abs());
                            }
                        }
                        let exp_sc = amax.max(1e-8) / 127.0;
                        assert!(
                            (cur_sc[t] - exp_sc).abs() < 1e-4,
                            "hc_norm scale mismatch at tok {t}: got {} vs {exp_sc}",
                            cur_sc[t]
                        );
                        for m in 0..4 {
                            let dot: f64 = (0..hc_hidden)
                                .map(|i| {
                                    let w = f32::from_bits((inj_w[m * hc_hidden + i] as u32) << 16);
                                    (normed[i] as f64) * (w as f64)
                                })
                                .sum();
                            assert!(
                                (cur_inj[t * 4 + m] - dot as f32).abs() < 1e-2,
                                "hc_norm inj mismatch at tok {t} m {m}: got {} vs {dot}",
                                cur_inj[t * 4 + m]
                            );
                        }
                    }
                    ref_sc = cur_sc;
                    ref_inj = cur_inj;
                } else {
                    assert_eq!(cur_sc, ref_sc, "hc_norm non-deterministic scales on run {run}");
                    assert_eq!(cur_inj, ref_inj, "hc_norm non-deterministic inj on run {run}");
                }
            }
        }
    }

    #[test]
    fn verify_q8g32_moe_and_wmma_i8_kernels_on_gpu() {
        use qwen4_weights::{dequantize_q8g32, quantize_f32_to_q8g32};

        let rt = HipRuntime::init(0).unwrap();
        let ops = Qwen4Kernels::load(&rt).unwrap();
        let stream = rt.create_stream().unwrap();

        let to_u8 = |qs: &[i8]| -> Vec<u8> { qs.iter().map(|&v| v as u8).collect() };

        // 1. Vectorized uint4 gemv2_q8g32_f32 (B=2) and gemm_q8g32_batch_f32 (B=3)
        {
            let (m, k) = (256usize, 2048usize);
            let w_f32: Vec<f32> = (0..m * k).map(|i| det_val(i + 17) * 0.4).collect();
            let q8 = quantize_f32_to_q8g32(&w_f32, m, k);
            let w_deq = dequantize_q8g32(&q8);
            let x3: Vec<f32> = (0..3 * k).map(|i| det_val(i + 73) * 0.8).collect();

            let qs_dev = rt.alloc_device(q8.qs.len()).unwrap();
            let sc_dev = rt.alloc_device(q8.scales.len() * 4).unwrap();
            let x_dev = rt.alloc_device(3 * k * 4).unwrap();
            let y2_dev = rt.alloc_device(2 * m * 4).unwrap();
            let y3_dev = rt.alloc_device(3 * m * 4).unwrap();
            qs_dev.copy_from_slice(&to_u8(&q8.qs)).unwrap();
            sc_dev.copy_from_slice(&q8.scales).unwrap();
            x_dev.copy_from_slice(&x3).unwrap();

            ops.gemv2_q8g32_f32(&stream, &qs_dev, &sc_dev, &x_dev, &y2_dev, m as u32, k as u32)
                .unwrap();
            ops.gemm_q8g32_batch_f32(
                &stream, &qs_dev, &sc_dev, &x_dev, &y3_dev, 3, m as u32, k as u32,
            )
            .unwrap();
            stream.synchronize().unwrap();

            let mut y2 = vec![0.0f32; 2 * m];
            let mut y3 = vec![0.0f32; 3 * m];
            y2_dev.copy_to_slice(&mut y2).unwrap();
            y3_dev.copy_to_slice(&mut y3).unwrap();

            let mut err2 = 0.0f32;
            let mut err3 = 0.0f32;
            for b in 0..3 {
                for r in 0..m {
                    let mut acc = 0.0f64;
                    for c in 0..k {
                        acc += w_deq[r * k + c] as f64 * x3[b * k + c] as f64;
                    }
                    let exp = acc as f32;
                    err3 = err3.max((y3[b * m + r] - exp).abs());
                    if b < 2 {
                        err2 = err2.max((y2[b * m + r] - exp).abs());
                    }
                }
            }
            assert!(err2 < 1e-4, "gemv2_q8g32_f32 max_err={err2}");
            assert!(err3 < 1e-4, "gemm_q8g32_batch_f32 max_err={err3}");
        }

        // 2. W8A8 INT8 WMMA GEMM (B=129 non-aligned, M=192, K=2048)
        {
            let (batch, m, k) = (129usize, 192usize, 2048usize);
            let w_f32: Vec<f32> = (0..m * k).map(|i| det_val(i + 23) * 0.3).collect();
            let q8 = quantize_f32_to_q8g32(&w_f32, m, k);
            let w_deq = dequantize_q8g32(&q8);
            let x_f32: Vec<f32> = (0..batch * k).map(|i| det_val(i + 59) * 0.9).collect();

            let qs_dev = rt.alloc_device(q8.qs.len()).unwrap();
            let sc_dev = rt.alloc_device(q8.scales.len() * 4).unwrap();
            let x_dev = rt.alloc_device(batch * k * 4).unwrap();
            let xi8_dev = rt.alloc_device(batch * k).unwrap();
            let xsc_dev = rt.alloc_device(batch * 4).unwrap();
            let y_dev = rt.alloc_device(batch * m * 4).unwrap();
            qs_dev.copy_from_slice(&to_u8(&q8.qs)).unwrap();
            sc_dev.copy_from_slice(&q8.scales).unwrap();
            x_dev.copy_from_slice(&x_f32).unwrap();

            ops.quantize_f32_to_i8_per_row(
                &stream, &x_dev, &xi8_dev, &xsc_dev, batch as u32, k as u32,
            )
            .unwrap();
            ops.wmma_i8_gemm_q8g32_f32(
                &stream,
                &qs_dev,
                &sc_dev,
                &xi8_dev,
                &xsc_dev,
                &y_dev,
                batch as u32,
                m as u32,
                k as u32,
            )
            .unwrap();
            stream.synchronize().unwrap();

            let mut y_gpu = vec![0.0f32; batch * m];
            y_dev.copy_to_slice(&mut y_gpu).unwrap();

            let mut dot = 0.0f64;
            let mut ng = 0.0f64;
            let mut nc = 0.0f64;
            for b in [0usize, 15, 63, 64, 127, 128] {
                for r in 0..m {
                    let mut acc = 0.0f64;
                    for c in 0..k {
                        acc += w_deq[r * k + c] as f64 * x_f32[b * k + c] as f64;
                    }
                    let g = y_gpu[b * m + r] as f64;
                    dot += g * acc;
                    ng += g * g;
                    nc += acc * acc;
                }
            }
            let cos = dot / (ng.sqrt() * nc.sqrt());
            println!("[8060S W8A8 WMMA Q8_G32 GEMM] B=129 M=192 K=2048 cos={cos:.6}");
            assert!(cos > 0.9998, "wmma_i8_gemm_q8g32_f32 cos={cos}");
        }

        // 3. Q8_G32 MoE Top-8: B=1, B=2, B=3, and W8A8 Grouped WMMA (B=70 crossing 64-token tile!)
        {
            let num_experts = 12usize;
            let top_k = 8usize;
            let hidden = 2048usize;
            let inter = 512usize;
            let max_b = 128usize;

            let w_gu_f32: Vec<f32> = (0..num_experts * 2 * inter * hidden)
                .map(|i| det_val(i + 11) * 0.25)
                .collect();
            let w_dn_f32: Vec<f32> = (0..num_experts * hidden * inter)
                .map(|i| det_val(i + 19) * 0.25)
                .collect();
            let q8_gu = quantize_f32_to_q8g32(&w_gu_f32, num_experts * 2 * inter, hidden);
            let q8_dn = quantize_f32_to_q8g32(&w_dn_f32, num_experts * hidden, inter);
            let deq_gu = dequantize_q8g32(&q8_gu);
            let deq_dn = dequantize_q8g32(&q8_dn);

            let gu_q_dev = rt.alloc_device(q8_gu.qs.len()).unwrap();
            let gu_s_dev = rt.alloc_device(q8_gu.scales.len() * 4).unwrap();
            let dn_q_dev = rt.alloc_device(q8_dn.qs.len()).unwrap();
            let dn_s_dev = rt.alloc_device(q8_dn.scales.len() * 4).unwrap();
            gu_q_dev.copy_from_slice(&to_u8(&q8_gu.qs)).unwrap();
            gu_s_dev.copy_from_slice(&q8_gu.scales).unwrap();
            dn_q_dev.copy_from_slice(&to_u8(&q8_dn.qs)).unwrap();
            dn_s_dev.copy_from_slice(&q8_dn.scales).unwrap();

            let batch_big = 70usize;
            let x_all: Vec<f32> = (0..batch_big * hidden).map(|i| det_val(i + 41) * 0.7).collect();
            let mut topk_idx = vec![0i32; batch_big * top_k];
            let mut topk_w = vec![0.0f32; batch_big * top_k];
            for b in 0..batch_big {
                // Ensure expert 0 gets all 70 tokens (> 64 tile boundary!)
                for s in 0..top_k {
                    topk_idx[b * top_k + s] = if s == 0 {
                        0
                    } else {
                        ((b + s) % (num_experts - 1) + 1) as i32
                    };
                    topk_w[b * top_k + s] = 1.0 / (top_k as f32);
                }
            }

            let cpu_moe_tok = |b: usize| -> Vec<f32> {
                let mut y_cpu = vec![0.0f64; hidden];
                for slot in 0..top_k {
                    let e = topk_idx[b * top_k + slot] as usize;
                    let rw = topk_w[b * top_k + slot] as f64;
                    let mut h_cpu = vec![0.0f64; inter];
                    for (col, h_slot) in h_cpu.iter_mut().enumerate() {
                        let mut g = 0.0f64;
                        let mut u = 0.0f64;
                        let bg = (e * 2 * inter + col) * hidden;
                        let bu = (e * 2 * inter + col + inter) * hidden;
                        for kk in 0..hidden {
                            let xv = x_all[b * hidden + kk] as f64;
                            g += deq_gu[bg + kk] as f64 * xv;
                            u += deq_gu[bu + kk] as f64 * xv;
                        }
                        *h_slot = (g / (1.0 + (-g).exp())) * u;
                    }
                    for (row, y_slot) in y_cpu.iter_mut().enumerate() {
                        let mut acc = 0.0f64;
                        let bd = (e * hidden + row) * inter;
                        for (col, &hv) in h_cpu.iter().enumerate() {
                            acc += deq_dn[bd + col] as f64 * hv;
                        }
                        *y_slot += rw * acc;
                    }
                }
                y_cpu.into_iter().map(|v| v as f32).collect()
            };

            let x_dev = rt.alloc_device(batch_big * hidden * 4).unwrap();
            let idx_dev = rt.alloc_device(batch_big * top_k * 4).unwrap();
            let tw_dev = rt.alloc_device(batch_big * top_k * 4).unwrap();
            let h_dev = rt.alloc_device(batch_big * top_k * inter * 4).unwrap();
            let y_dev = rt.alloc_device(batch_big * hidden * 4).unwrap();
            x_dev.copy_from_slice(&x_all).unwrap();
            idx_dev.copy_from_slice(&topk_idx).unwrap();
            tw_dev.copy_from_slice(&topk_w).unwrap();

            // B=1 decode MoE Q8_G32
            ops.moe_topk_gate_up_swiglu_q8g32(
                &stream, &gu_q_dev, &gu_s_dev, &x_dev, &idx_dev, &h_dev,
                top_k as u32, inter as u32, hidden as u32,
            )
            .unwrap();
            ops.moe_topk_down_accum_q8g32(
                &stream, &dn_q_dev, &dn_s_dev, &h_dev, &idx_dev, &tw_dev, &y_dev,
                top_k as u32, hidden as u32, inter as u32,
            )
            .unwrap();
            stream.synchronize().unwrap();
            let mut y1 = vec![0.0f32; hidden];
            y_dev.copy_to_slice(&mut y1).unwrap();
            let ref0 = cpu_moe_tok(0);
            let rel1 = y1.iter().zip(&ref0).map(|(a, b)| (a - b).abs() / b.abs().max(1.0)).fold(0.0f32, f32::max);
            assert!(rel1 < 1e-4, "B=1 MoE Q8_G32 rel_err={rel1}");

            // B=2 verify2 MoE Q8_G32
            ops.moe_topk_gate_up_swiglu2_q8g32(
                &stream, &gu_q_dev, &gu_s_dev, &x_dev, &idx_dev, &h_dev,
                top_k as u32, inter as u32, hidden as u32,
            )
            .unwrap();
            ops.moe_topk_down_accum2_q8g32(
                &stream, &dn_q_dev, &dn_s_dev, &h_dev, &idx_dev, &tw_dev, &y_dev,
                top_k as u32, hidden as u32, inter as u32,
            )
            .unwrap();
            stream.synchronize().unwrap();
            let mut y2 = vec![0.0f32; 2 * hidden];
            y_dev.copy_to_slice(&mut y2).unwrap();
            let ref1 = cpu_moe_tok(1);
            let rel2 = y2[hidden..2 * hidden].iter().zip(&ref1).map(|(a, b)| (a - b).abs() / b.abs().max(1.0)).fold(0.0f32, f32::max);
            assert!(rel2 < 1e-4, "B=2 MoE Q8_G32 rel_err={rel2}");

            // B=3 verify3/small-batch MoE Q8_G32
            ops.moe_topk_gate_up_swiglu_batch_q8g32(
                &stream, &gu_q_dev, &gu_s_dev, &x_dev, &idx_dev, &h_dev,
                3, top_k as u32, inter as u32, hidden as u32,
            )
            .unwrap();
            ops.moe_topk_down_accum_batch_q8g32(
                &stream, &dn_q_dev, &dn_s_dev, &h_dev, &idx_dev, &tw_dev, &y_dev,
                3, top_k as u32, hidden as u32, inter as u32,
            )
            .unwrap();
            stream.synchronize().unwrap();
            let mut y3 = vec![0.0f32; 3 * hidden];
            y_dev.copy_to_slice(&mut y3).unwrap();
            let ref2 = cpu_moe_tok(2);
            let rel3 = y3[2 * hidden..3 * hidden].iter().zip(&ref2).map(|(a, b)| (a - b).abs() / b.abs().max(1.0)).fold(0.0f32, f32::max);
            assert!(rel3 < 1e-4, "B=3 MoE Q8_G32 rel_err={rel3}");

            // B=70 W8A8 Grouped WMMA MoE Q8_G32 (crosses 64-token tile boundary!)
            let ec_dev = rt.alloc_device(num_experts * 4).unwrap();
            let et_dev = rt.alloc_device(num_experts * max_b * 4).unwrap();
            let es_dev = rt.alloc_device(num_experts * max_b * 4).unwrap();
            let ew_dev = rt.alloc_device(num_experts * max_b * 4).unwrap();
            let xi8_dev = rt.alloc_device(batch_big * hidden).unwrap();
            let xsc_dev = rt.alloc_device(batch_big * 4).unwrap();
            let hi8_dev = rt.alloc_device(batch_big * top_k * inter).unwrap();
            let hsc_dev = rt.alloc_device(batch_big * top_k * 4).unwrap();

            ops.moe_build_expert_groups_f32(
                &stream, &idx_dev, &tw_dev, &ec_dev, &et_dev, &es_dev, &ew_dev,
                batch_big as u32, top_k as u32, num_experts as u32, max_b as u32,
            )
            .unwrap();
            ops.quantize_f32_to_i8_per_row(
                &stream, &x_dev, &xi8_dev, &xsc_dev, batch_big as u32, hidden as u32,
            )
            .unwrap();
            ops.moe_grouped_gate_up_swiglu_i8_q8g32(
                &stream, &gu_q_dev, &gu_s_dev, &xi8_dev, &xsc_dev, &ec_dev, &et_dev, &es_dev, &h_dev,
                num_experts as u32, top_k as u32, inter as u32, hidden as u32, max_b as u32,
            )
            .unwrap();
            ops.quantize_f32_to_i8_per_row(
                &stream, &h_dev, &hi8_dev, &hsc_dev, (batch_big * top_k) as u32, inter as u32,
            )
            .unwrap();
            ops.zero_f32(&stream, &y_dev, (batch_big * hidden) as u32).unwrap();
            ops.moe_grouped_down_accum_i8_q8g32(
                &stream, &dn_q_dev, &dn_s_dev, &hi8_dev, &hsc_dev, &ec_dev, &et_dev, &es_dev, &ew_dev, &y_dev,
                num_experts as u32, top_k as u32, hidden as u32, inter as u32, max_b as u32,
            )
            .unwrap();
            stream.synchronize().unwrap();

            let mut y70 = vec![0.0f32; batch_big * hidden];
            y_dev.copy_to_slice(&mut y70).unwrap();
            let ref69 = cpu_moe_tok(69);
            for (tok_idx, ref_v) in [(0usize, &ref0), (69usize, &ref69)] {
                let mut dot = 0.0f64;
                let mut ng = 0.0f64;
                let mut nc = 0.0f64;
                for d in 0..hidden {
                    let g = y70[tok_idx * hidden + d] as f64;
                    let c = ref_v[d] as f64;
                    dot += g * c;
                    ng += g * g;
                    nc += c * c;
                }
                let cos = dot / (ng.sqrt() * nc.sqrt());
                println!("[8060S W8A8 Grouped MoE Q8_G32] tok={tok_idx} cos={cos:.6}");
                assert!(cos > 0.9995, "W8A8 Grouped MoE Q8_G32 tok={tok_idx} cos={cos}");
            }

            // Quick B=1 Q8_G32 MoE latency bench
            let ev0 = rt.create_event().unwrap();
            let ev1 = rt.create_event().unwrap();
            let iters = 100;
            stream.record(&ev0).unwrap();
            for _ in 0..iters {
                ops.moe_topk_gate_up_swiglu_q8g32(
                    &stream, &gu_q_dev, &gu_s_dev, &x_dev, &idx_dev, &h_dev,
                    top_k as u32, inter as u32, hidden as u32,
                )
                .unwrap();
                ops.moe_topk_down_accum_q8g32(
                    &stream, &dn_q_dev, &dn_s_dev, &h_dev, &idx_dev, &tw_dev, &y_dev,
                    top_k as u32, hidden as u32, inter as u32,
                )
                .unwrap();
            }
            stream.record(&ev1).unwrap();
            ev1.synchronize().unwrap();
            let avg_us = (ev0.elapsed_ms(&ev1).unwrap() as f64 * 1000.0) / iters as f64;
            let bytes = (top_k * 3 * hidden * inter) as f64 * (9.0 / 8.0);
            let eff_gbs = (bytes / (avg_us * 1e-6)) / 1e9;
            println!(
                "[8060S MoE Q8_G32 Bench] 1 layer (top-8, 2048x512): {avg_us:.1} us | {eff_gbs:.1} GB/s | 40 layers = {:.2} ms",
                avg_us * 40.0 / 1000.0
            );

            // 4. Cross-Token Deduplicated MoE Q8_G32 (B=2 and B=3) exact parity vs B=3 non-dedup
            {
                let d_exp = rt.alloc_device(24 * 4).unwrap();
                let d_mask = rt.alloc_device(24 * 4).unwrap();
                let d_slots = rt.alloc_device(24 * 4 * 4).unwrap();
                let d_w = rt.alloc_device(24 * 4 * 4).unwrap();
                let d_cnt = rt.alloc_device(4).unwrap();

                ops.moe_dedup_small_batch(
                    &stream, &idx_dev, &tw_dev, &d_exp, &d_mask, &d_slots, &d_w, &d_cnt, 3, top_k as u32,
                ).unwrap();
                ops.moe_dedup_gate_up_swiglu_q8g32(
                    &stream, &gu_q_dev, &gu_s_dev, &x_dev, &d_exp, &d_mask, &d_slots, &d_cnt, &h_dev,
                    3, top_k as u32, inter as u32, hidden as u32,
                ).unwrap();
                ops.moe_dedup_down_accum_q8g32(
                    &stream, &dn_q_dev, &dn_s_dev, &h_dev, &d_exp, &d_mask, &d_slots, &d_w, &d_cnt, &y_dev,
                    3, top_k as u32, hidden as u32, inter as u32,
                ).unwrap();
                stream.synchronize().unwrap();

                let mut y_dedup = vec![0.0f32; 3 * hidden];
                y_dev.copy_to_slice(&mut y_dedup).unwrap();
                for (tok_i, ref_v) in [(0usize, &ref0), (1usize, &ref1), (2usize, &ref2)] {
                    let rel = y_dedup[tok_i * hidden..(tok_i + 1) * hidden]
                        .iter()
                        .zip(ref_v.iter())
                        .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
                        .fold(0.0f32, f32::max);
                    assert!(rel < 1e-4, "Dedup MoE Q8_G32 B=3 tok={tok_i} rel_err={rel}");
                }
            }

            // 5. Fused Q8_G32 HC Up Gated Mean (B=1, B=2, B=3, and W8A8 WMMA B=65!)
            {
                let (hc, hd, lr, batch_hc) = (4usize, 2048usize, 256usize, 65usize);
                let w_up_f32: Vec<f32> = (0..hc * hd * lr).map(|i| det_val(i + 101) * 0.2).collect();
                let q8_up = quantize_f32_to_q8g32(&w_up_f32, hc * hd, lr);
                let deq_up = dequantize_q8g32(&q8_up);
                let lr_x: Vec<f32> = (0..batch_hc * lr).map(|i| det_val(i + 211) * 0.8).collect();
                let h_norm: Vec<f32> = (0..batch_hc * hc * hd).map(|i| det_val(i + 307) * 0.6).collect();
                let h_norm_bf16: Vec<u16> = h_norm.iter().map(|&v| f32_to_bf16(v)).collect();

                let wq_dev = rt.alloc_device(q8_up.qs.len()).unwrap();
                let ws_dev = rt.alloc_device(q8_up.scales.len() * 4).unwrap();
                let lrx_dev = rt.alloc_device(batch_hc * lr * 4).unwrap();
                let hn_dev = rt.alloc_device(batch_hc * hc * hd * 4).unwrap();
                let hn16_dev = rt.alloc_device(batch_hc * hc * hd * 2).unwrap();
                let out_dev = rt.alloc_device(batch_hc * hd * 4).unwrap();
                wq_dev.copy_from_slice(&to_u8(&q8_up.qs)).unwrap();
                ws_dev.copy_from_slice(&q8_up.scales).unwrap();
                lrx_dev.copy_from_slice(&lr_x).unwrap();
                hn_dev.copy_from_slice(&h_norm).unwrap();
                hn16_dev.copy_from_slice(&h_norm_bf16).unwrap();

                let cpu_hc_up = |b: usize, use_bf16_hn: bool| -> Vec<f32> {
                    let mut out = vec![0.0f32; hd];
                    for d in 0..hd {
                        let mut acc = 0.0f64;
                        for s in 0..hc {
                            let row = s * hd + d;
                            let mut dot = 0.0f64;
                            for kk in 0..lr {
                                dot += deq_up[row * lr + kk] as f64 * lr_x[b * lr + kk] as f64;
                            }
                            let gate = 1.0 / (1.0 + (-dot).exp());
                            let hn_v = if use_bf16_hn {
                                bf16_to_f32(h_norm_bf16[(b * hc + s) * hd + d]) as f64
                            } else {
                                h_norm[(b * hc + s) * hd + d] as f64
                            };
                            acc += gate * hn_v;
                        }
                        out[d] = (acc / hc as f64) as f32;
                    }
                    out
                };

                ops.hc_up_gated_mean_q8g32_f32(
                    &stream, &wq_dev, &ws_dev, &lrx_dev, &hn_dev, &out_dev, hc as u32, hd as u32, lr as u32,
                ).unwrap();
                stream.synchronize().unwrap();
                let mut o1 = vec![0.0f32; hd];
                out_dev.copy_to_slice(&mut o1).unwrap();
                let r0 = cpu_hc_up(0, false);
                let e1 = o1.iter().zip(&r0).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(e1 < 1e-4, "hc_up_gated_mean_q8g32 B=1 max_err={e1}");

                ops.hc_up_gated_mean2_q8g32_f32(
                    &stream, &wq_dev, &ws_dev, &lrx_dev, &hn_dev, &out_dev, hc as u32, hd as u32, lr as u32,
                ).unwrap();
                stream.synchronize().unwrap();
                let mut o2 = vec![0.0f32; 2 * hd];
                out_dev.copy_to_slice(&mut o2).unwrap();
                let r1 = cpu_hc_up(1, false);
                let e2 = o2[hd..2 * hd].iter().zip(&r1).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(e2 < 1e-4, "hc_up_gated_mean2_q8g32 B=2 max_err={e2}");

                ops.hc_up_gated_mean_batch_q8g32_f32(
                    &stream, &wq_dev, &ws_dev, &lrx_dev, &hn_dev, &out_dev, 3, hc as u32, hd as u32, lr as u32,
                ).unwrap();
                stream.synchronize().unwrap();
                let mut o3 = vec![0.0f32; 3 * hd];
                out_dev.copy_to_slice(&mut o3).unwrap();
                let r2 = cpu_hc_up(2, false);
                let e3 = o3[2 * hd..3 * hd].iter().zip(&r2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(e3 < 1e-4, "hc_up_gated_mean_batch_q8g32 B=3 max_err={e3}");

                // W8A8 WMMA HC Up Gated Mean (B=65)
                let xi8_hc = rt.alloc_device(batch_hc * lr).unwrap();
                let xsc_hc = rt.alloc_device(batch_hc * 4).unwrap();
                ops.quantize_f32_to_i8_per_row(&stream, &lrx_dev, &xi8_hc, &xsc_hc, batch_hc as u32, lr as u32).unwrap();
                ops.wmma_i8_hc_up_gated_mean_q8g32(
                    &stream, &wq_dev, &ws_dev, &xi8_hc, &xsc_hc, &hn16_dev, &out_dev,
                    batch_hc as u32, hc as u32, hd as u32,
                ).unwrap();
                stream.synchronize().unwrap();
                let mut o65 = vec![0.0f32; batch_hc * hd];
                out_dev.copy_to_slice(&mut o65).unwrap();
                let r64 = cpu_hc_up(64, true);
                let mut dot = 0.0f64; let mut ng = 0.0f64; let mut nc = 0.0f64;
                for d in 0..hd {
                    let g = o65[64 * hd + d] as f64;
                    let c = r64[d] as f64;
                    dot += g * c; ng += g * g; nc += c * c;
                }
                let cos_hc = dot / (ng.sqrt() * nc.sqrt());
                println!("[8060S W8A8 WMMA HC Up Q8_G32] B=65 tok=64 cos={cos_hc:.6}");
                assert!(cos_hc > 0.9995, "wmma_i8_hc_up_gated_mean_q8g32 cos={cos_hc}");
            }
        }
    }

    #[test]
    fn gpu_splitkv_quant_prefill_parity_and_bench() {
        let rt = HipRuntime::init(0).expect("HIP runtime init failed");
        let ops = Qwen4Kernels::load(&rt).expect("kernel load failed");
        let stream = rt.create_stream().unwrap();
        let (nqh, nkvh, hd) = (16usize, 2usize, 256usize);
        let scale = 1.0f32 / (hd as f32).sqrt();

            // 1. Exact parity vs non-split-KV reference for BOTH Q8 and Q4Wht (unaligned B=37, base_pos=4096)
            for mode in [crate::KvQuantMode::Q8, crate::KvQuantMode::Q4Wht] {
                let base_pos = 4096usize;
                let batch = 37usize;
                let total_kv = base_pos + batch;
                let num_splits = 16u32;

                let q_host: Vec<f32> = (0..batch * nqh * hd).map(|i| det_val(i + 17) * 0.5).collect();
                let k_f32: Vec<f32> = (0..total_kv * nkvh * hd).map(|i| det_val(i + 31) * 0.5).collect();
                let v_f32: Vec<f32> = (0..total_kv * nkvh * hd).map(|i| det_val(i + 53) * 0.5).collect();

                let q_dev = rt.alloc_device(q_host.len() * 4).unwrap();
                let k_in_dev = rt.alloc_device(k_f32.len() * 4).unwrap();
                let v_in_dev = rt.alloc_device(v_f32.len() * 4).unwrap();
                q_dev.copy_from_slice(&q_host).unwrap();
                k_in_dev.copy_from_slice(&k_f32).unwrap();
                v_in_dev.copy_from_slice(&v_f32).unwrap();

                let data_bytes = total_kv * nkvh * mode.data_bytes_per_head(hd);
                let scale_bytes = total_kv * nkvh * mode.scale_bytes_per_head(hd);
                let k_data = rt.alloc_device(data_bytes).unwrap();
                let v_data = rt.alloc_device(data_bytes).unwrap();
                let k_scales = rt.alloc_device(scale_bytes).unwrap();
                let v_scales = rt.alloc_device(scale_bytes).unwrap();
                ops.kv_cache_append_quant_f32(
                    &stream, &k_in_dev, &v_in_dev, &k_data, &k_scales, &v_data, &v_scales,
                    None, 0, total_kv as u32, nkvh as u32, mode,
                ).unwrap();

                let out_ref_dev = rt.alloc_device(batch * nqh * hd * 4).unwrap();
                let out_skv_dev = rt.alloc_device(batch * nqh * hd * 4).unwrap();
                let po_dev = rt.alloc_device(batch * num_splits as usize * nqh * hd * 4).unwrap();
                let pm_dev = rt.alloc_device(batch * num_splits as usize * nqh * 4).unwrap();
                let pl_dev = rt.alloc_device(batch * num_splits as usize * nqh * 4).unwrap();

                ops.gqa_causal_attn_batch_quant_f32(
                    &stream, &q_dev, &k_data, &k_scales, &v_data, &v_scales, &out_ref_dev,
                    base_pos as u32, batch as u32, nqh as u32, nkvh as u32, mode, scale,
                ).unwrap();
                ops.gqa_causal_attn_batch_quant_splitkv_f32(
                    &stream, &q_dev, &k_data, &k_scales, &v_data, &v_scales,
                    &po_dev, &pm_dev, &pl_dev, &out_skv_dev,
                    base_pos as u32, batch as u32, nqh as u32, nkvh as u32, num_splits, mode, scale,
                ).unwrap();
                stream.synchronize().unwrap();

                let mut out_ref = vec![0.0f32; batch * nqh * hd];
                let mut out_skv = vec![0.0f32; batch * nqh * hd];
                out_ref_dev.copy_to_slice(&mut out_ref).unwrap();
                out_skv_dev.copy_to_slice(&mut out_skv).unwrap();
                let max_err = out_ref
                    .iter()
                    .zip(out_skv.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                println!("[Split-KV Prefill Parity {:?}] base={base_pos} B={batch} splits={num_splits} max_err={max_err:.2e}", mode);
                assert!(max_err < 1e-4, "Split-KV prefill {:?} max_err={max_err}", mode);
            }

            // 2. Microbenchmark at 80K context (base_pos=81920, B=32, Q8 KV)
            let base_pos = 81920usize;
            let batch = 32usize;
            let total_kv = base_pos + batch;
            let num_splits = 20u32;
            let mode = crate::KvQuantMode::Q8;
            let q_dev = rt.alloc_device(batch * nqh * hd * 4).unwrap();
            let k_data = rt.alloc_device(total_kv * nkvh * hd).unwrap();
            let v_data = rt.alloc_device(total_kv * nkvh * hd).unwrap();
            let k_scales = rt.alloc_device(total_kv * nkvh * 8 * 2).unwrap();
            let v_scales = rt.alloc_device(total_kv * nkvh * 8 * 2).unwrap();
            let out_dev = rt.alloc_device(batch * nqh * hd * 4).unwrap();
            let po_dev = rt.alloc_device(batch * num_splits as usize * nqh * hd * 4).unwrap();
            let pm_dev = rt.alloc_device(batch * num_splits as usize * nqh * 4).unwrap();
            let pl_dev = rt.alloc_device(batch * num_splits as usize * nqh * 4).unwrap();
            q_dev.zero().unwrap();
            k_data.zero().unwrap();
            v_data.zero().unwrap();
            k_scales.zero().unwrap();
            v_scales.zero().unwrap();

            // Warmup
            ops.gqa_causal_attn_batch_quant_f32(
                &stream, &q_dev, &k_data, &k_scales, &v_data, &v_scales, &out_dev,
                base_pos as u32, batch as u32, nqh as u32, nkvh as u32, mode, scale,
            ).unwrap();
            ops.gqa_causal_attn_batch_quant_splitkv_f32(
                &stream, &q_dev, &k_data, &k_scales, &v_data, &v_scales,
                &po_dev, &pm_dev, &pl_dev, &out_dev,
                base_pos as u32, batch as u32, nqh as u32, nkvh as u32, num_splits, mode, scale,
            ).unwrap();
            stream.synchronize().unwrap();

            let iters = 10;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                ops.gqa_causal_attn_batch_quant_f32(
                    &stream, &q_dev, &k_data, &k_scales, &v_data, &v_scales, &out_dev,
                    base_pos as u32, batch as u32, nqh as u32, nkvh as u32, mode, scale,
                ).unwrap();
            }
            stream.synchronize().unwrap();
            let ms_base = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                ops.gqa_causal_attn_batch_quant_splitkv_f32(
                    &stream, &q_dev, &k_data, &k_scales, &v_data, &v_scales,
                    &po_dev, &pm_dev, &pl_dev, &out_dev,
                    base_pos as u32, batch as u32, nqh as u32, nkvh as u32, num_splits, mode, scale,
                ).unwrap();
            }
            stream.synchronize().unwrap();
            let ms_skv = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            println!(
                "[8060S Split-KV Prefill Bench @ 80K, B=32, Q8] 1 layer: {ms_base:.2} ms -> {ms_skv:.2} ms ({:.2}x) | 10 FullAttn layers: {:.1} ms -> {:.1} ms",
                ms_base / ms_skv,
                ms_base * 10.0,
                ms_skv * 10.0
            );
    }

    #[test]
    fn bench_verify3_cold_dram_breakdown() {
        let rt = HipRuntime::init(0).expect("HIP runtime init failed");
        let ops = Qwen4Kernels::load(&rt).expect("kernel load failed");
        let stream = rt.create_stream().unwrap();
        let ev0 = rt.create_event().unwrap();
        let ev1 = rt.create_event().unwrap();

        macro_rules! time_ms {
            ($iters:expr, $body:block) => {{
                stream.synchronize().unwrap();
                stream.begin_capture().unwrap();
                $body
                let graph = stream.end_capture().unwrap();
                graph.launch(&stream).unwrap();
                stream.synchronize().unwrap();
                stream.record(&ev0).unwrap();
                for _ in 0..$iters {
                    graph.launch(&stream).unwrap();
                }
                stream.record(&ev1).unwrap();
                ev1.synchronize().unwrap();
                ev0.elapsed_ms(&ev1).unwrap() as f64 / ($iters as f64)
            }};
        }

        // 1. LM Head [248320, 2048] Q8_G32 (572 MB) vs Q4_G64 (286 MB) - naturally 100% cold DRAM!
        {
            let (m, k) = (248_320u32, 2048u32);
            let q8_qs = rt.alloc_device(m as usize * k as usize).unwrap();
            let q8_sc = rt.alloc_device(m as usize * (k as usize / 32) * 4).unwrap();
            let q4_qs = rt.alloc_device(m as usize * (k as usize / 2)).unwrap();
            let q4_sc = rt.alloc_device(m as usize * (k as usize / 64) * 4).unwrap();
            let x3 = rt.alloc_device(3 * k as usize * 4).unwrap();
            let y3 = rt.alloc_device(3 * m as usize * 4).unwrap();
            q8_qs.zero().unwrap(); q8_sc.zero().unwrap();
            q4_qs.zero().unwrap(); q4_sc.zero().unwrap();
            x3.zero().unwrap();

            let ms_q8_b1 = time_ms!(10, {
                ops.gemv_q8g32_f32(&stream, &q8_qs, &q8_sc, &x3, &y3, m, k).unwrap();
            });
            let ms_q8_b3 = time_ms!(10, {
                ops.gemm_q8g32_batch_f32(&stream, &q8_qs, &q8_sc, &x3, &y3, 3, m, k).unwrap();
            });
            let ms_q4_b1 = time_ms!(10, {
                ops.gemv_q4g64_f32(&stream, &q4_qs, &q4_sc, &x3, &y3, m, k).unwrap();
            });
            let ms_q4_b3 = time_ms!(10, {
                ops.gemm_q4g64_batch_f32(&stream, &q4_qs, &q4_sc, &x3, &y3, 3, m, k).unwrap();
            });
            println!("[1. LM Head 248Kx2048] Q8 B1={ms_q8_b1:.2}ms ({:.1} GB/s) | Q8 B3={ms_q8_b3:.2}ms ({:.1} GB/s) | Q4 B1={ms_q4_b1:.2}ms ({:.1} GB/s) | Q4 B3={ms_q4_b3:.2}ms ({:.1} GB/s)",
                572.1 / ms_q8_b1, 572.1 / ms_q8_b3, 286.1 / ms_q4_b1, 286.1 / ms_q4_b3);
        }

        // 2. DeltaNet step3_spec (30 layers x 32 heads x 128x128 f32 = 62.9 MB x 3 buffers = 189 MB cold!)
        {
            let layers = 30usize;
            let vh = 32u32;
            let kh = 16u32;
            let state_bytes = vh as usize * 128 * 128 * 4;
            let s_arr: Vec<_> = (0..layers).map(|_| rt.alloc_device(state_bytes).unwrap()).collect();
            let b0_arr: Vec<_> = (0..layers).map(|_| rt.alloc_device(state_bytes).unwrap()).collect();
            let b1_arr: Vec<_> = (0..layers).map(|_| rt.alloc_device(state_bytes).unwrap()).collect();
            for i in 0..layers { s_arr[i].zero().unwrap(); b0_arr[i].zero().unwrap(); b1_arr[i].zero().unwrap(); }
            let qkv = rt.alloc_device(3 * (16 * 128 * 2 + 32 * 128) * 4).unwrap();
            let dec = rt.alloc_device(3 * 32 * 4).unwrap();
            let bet = rt.alloc_device(3 * 32 * 4).unwrap();
            let gz = rt.alloc_device(3 * 32 * 128 * 4).unwrap();
            let nw = rt.alloc_device(128 * 2).unwrap();
            let out = rt.alloc_device(3 * 32 * 128 * 4).unwrap();
            qkv.zero().unwrap(); dec.zero().unwrap(); bet.zero().unwrap(); gz.zero().unwrap(); nw.zero().unwrap();

            let ms_s1 = time_ms!(10, {
                for s in &s_arr {
                    ops.gated_deltanet_rmsnorm_step_f32(&stream, &qkv, &dec, &bet, &gz, &nw, s, &out, kh, vh, 1e-6).unwrap();
                }
            });
            let ms_s3 = time_ms!(10, {
                for i in 0..layers {
                    ops.gated_deltanet_rmsnorm_step3_spec_f32(&stream, &qkv, &dec, &bet, &gz, &nw, &s_arr[i], &b0_arr[i], &b1_arr[i], &out, kh, vh, 1e-6).unwrap();
                }
            });
            println!("[2. 30x DeltaNet SSM] B1(reg-cached)={ms_s1:.2}ms | B3(4-pass spec)={ms_s3:.2}ms");
        }

        // 3. MoE Dedup Q8_G32 (40 cold layers equivalent, 15 unique experts per layer = 2.01 GB!)
        {
            let (ne, top_k, inter, hidden) = (32u32, 8u32, 512u32, 2048u32);
            let sets = 8usize;
            let gu_q: Vec<_> = (0..sets).map(|_| rt.alloc_device(ne as usize * 2 * inter as usize * hidden as usize).unwrap()).collect();
            let gu_s: Vec<_> = (0..sets).map(|_| rt.alloc_device(ne as usize * 2 * inter as usize * (hidden as usize / 32) * 4).unwrap()).collect();
            let dn_q: Vec<_> = (0..sets).map(|_| rt.alloc_device(ne as usize * hidden as usize * inter as usize).unwrap()).collect();
            let dn_s: Vec<_> = (0..sets).map(|_| rt.alloc_device(ne as usize * hidden as usize * (inter as usize / 32) * 4).unwrap()).collect();
            for i in 0..sets { gu_q[i].zero().unwrap(); gu_s[i].zero().unwrap(); dn_q[i].zero().unwrap(); dn_s[i].zero().unwrap(); }

            let x3 = rt.alloc_device(3 * hidden as usize * 4).unwrap();
            let h3 = rt.alloc_device(3 * top_k as usize * inter as usize * 4).unwrap();
            let y3 = rt.alloc_device(3 * hidden as usize * 4).unwrap();
            let idx = rt.alloc_device(3 * top_k as usize * 4).unwrap();
            let tw = rt.alloc_device(3 * top_k as usize * 4).unwrap();
            let idx_host: [i32; 24] = [0,1,2,3,4,5,6,7,  0,1,2,3,8,9,10,11,  0,1,4,5,8,12,13,14];
            let tw_host = [0.125f32; 24];
            idx.copy_from_slice(&idx_host).unwrap();
            tw.copy_from_slice(&tw_host).unwrap();
            x3.zero().unwrap(); h3.zero().unwrap();

            let d_exp = rt.alloc_device(24 * 4).unwrap();
            let d_mask = rt.alloc_device(24 * 4).unwrap();
            let d_slots = rt.alloc_device(24 * 4 * 4).unwrap();
            let d_w = rt.alloc_device(24 * 4 * 4).unwrap();
            let d_cnt = rt.alloc_device(4).unwrap();

            let ms_gu = time_ms!(5, {
                for l in 0..40usize {
                    let s = l % sets;
                    ops.moe_dedup_small_batch(&stream, &idx, &tw, &d_exp, &d_mask, &d_slots, &d_w, &d_cnt, 3, top_k).unwrap();
                    ops.moe_dedup_gate_up_swiglu_q8g32(&stream, &gu_q[s], &gu_s[s], &x3, &d_exp, &d_mask, &d_slots, &d_cnt, &h3, 3, top_k, inter, hidden).unwrap();
                }
            });
            let ms_dn = time_ms!(5, {
                for l in 0..40usize {
                    let s = l % sets;
                    ops.moe_dedup_down_accum_q8g32(&stream, &dn_q[s], &dn_s[s], &h3, &d_exp, &d_mask, &d_slots, &d_w, &d_cnt, &y3, 3, top_k, hidden, inter).unwrap();
                }
            });
            let gu_mb = 40.0 * 15.0 * (2.0 * 512.0 * 2048.0 * 1.125) / 1e6;
            let dn_mb = 40.0 * 15.0 * (2048.0 * 512.0 * 1.125) / 1e6;
            println!("[3. 40x MoE Dedup Q8 (15 uniq)] GateUp={ms_gu:.2}ms ({:.1} GB/s) | Down={ms_dn:.2}ms ({:.1} GB/s) | Total={:.2}ms",
                gu_mb / ms_gu, dn_mb / ms_dn, ms_gu + ms_dn);
        }

        // 4. 30x lin_in_proj_qkvzab3_q8g32 (cold!)
        {
            let sets = 8usize;
            let lin_q_q: Vec<_> = (0..sets).map(|_| rt.alloc_device(8192 * 2048).unwrap()).collect();
            let lin_q_s: Vec<_> = (0..sets).map(|_| rt.alloc_device(8192 * 64 * 4).unwrap()).collect();
            let lin_z_q: Vec<_> = (0..sets).map(|_| rt.alloc_device(4096 * 2048).unwrap()).collect();
            let lin_z_s: Vec<_> = (0..sets).map(|_| rt.alloc_device(4096 * 64 * 4).unwrap()).collect();
            let lin_a_q = rt.alloc_device(32 * 2048).unwrap();
            let lin_a_s = rt.alloc_device(32 * 64 * 4).unwrap();
            let lin_b_q = rt.alloc_device(32 * 2048).unwrap();
            let lin_b_s = rt.alloc_device(32 * 64 * 4).unwrap();
            for i in 0..sets { lin_q_q[i].zero().unwrap(); lin_q_s[i].zero().unwrap(); lin_z_q[i].zero().unwrap(); lin_z_s[i].zero().unwrap(); }
            lin_a_q.zero().unwrap(); lin_a_s.zero().unwrap(); lin_b_q.zero().unwrap(); lin_b_s.zero().unwrap();

            let x3 = rt.alloc_device(3 * 4096 * 4).unwrap();
            let yq = rt.alloc_device(3 * 8192 * 4).unwrap();
            let yz = rt.alloc_device(3 * 4096 * 4).unwrap();
            let ya = rt.alloc_device(3 * 32 * 4).unwrap();
            let yb = rt.alloc_device(3 * 32 * 4).unwrap();
            x3.zero().unwrap();

            let ms_lin_in = time_ms!(5, {
                for l in 0..30usize {
                    let s = l % sets;
                    ops.lin_in_proj_qkvzab_batch_q8g32_f32(&stream, &lin_q_q[s], &lin_q_s[s], &lin_z_q[s], &lin_z_s[s], &lin_a_q, &lin_a_s, &lin_b_q, &lin_b_s, &x3, &yq, &yz, &ya, &yb, 3, 8192, 4096, 32, 32, 2048).unwrap();
                }
            });
            let lin_in_mb = 30.0 * (8192.0 + 4096.0 + 64.0) * 2048.0 * 1.125 / 1e6;
            println!("[4. 30x LinInProj Q8 B3] {ms_lin_in:.2}ms ({:.1} GB/s)", lin_in_mb / ms_lin_in);
        }

        // 5. 81x HC (down_inject3 + up_gated_mean3) + 40x Shared3 + 40x OutProj3 + 10x FullQKV3 + topk_candidates
        {
            let sets = 8usize;
            let hc_dq: Vec<_> = (0..sets).map(|_| rt.alloc_device(256 * 8192).unwrap()).collect();
            let hc_ds: Vec<_> = (0..sets).map(|_| rt.alloc_device(256 * 256 * 4).unwrap()).collect();
            let hc_ib: Vec<_> = (0..sets).map(|_| rt.alloc_device(4 * 8192 * 2).unwrap()).collect();
            let hc_uq: Vec<_> = (0..sets).map(|_| rt.alloc_device(8192 * 256).unwrap()).collect();
            let hc_us: Vec<_> = (0..sets).map(|_| rt.alloc_device(8192 * 8 * 4).unwrap()).collect();
            let out_q: Vec<_> = (0..sets).map(|_| rt.alloc_device(2048 * 4096).unwrap()).collect();
            let out_s: Vec<_> = (0..sets).map(|_| rt.alloc_device(2048 * 128 * 4).unwrap()).collect();
            for i in 0..sets {
                hc_dq[i].zero().unwrap(); hc_ds[i].zero().unwrap(); hc_ib[i].zero().unwrap();
                hc_uq[i].zero().unwrap(); hc_us[i].zero().unwrap();
                out_q[i].zero().unwrap(); out_s[i].zero().unwrap();
            }
            let x_hc = rt.alloc_device(3 * 8192 * 4).unwrap();
            let lr = rt.alloc_device(3 * 256 * 4).unwrap();
            let inj = rt.alloc_device(3 * 4 * 4).unwrap();
            let mixed = rt.alloc_device(3 * 2048 * 4).unwrap();
            let x_out = rt.alloc_device(3 * 4096 * 4).unwrap();
            let y_out = rt.alloc_device(3 * 2048 * 4).unwrap();
            x_hc.zero().unwrap(); lr.zero().unwrap(); x_out.zero().unwrap();

            let ms_hc_dn = time_ms!(5, {
                for l in 0..81usize {
                    let s = l % sets;
                    ops.hc_down_inject_batch_q8g32_f32(&stream, &hc_dq[s], &hc_ds[s], &hc_ib[s], &x_hc, &lr, &inj, 3, 256, 4, 8192, 0.25).unwrap();
                }
            });
            let ms_hc_up = time_ms!(5, {
                for l in 0..81usize {
                    let s = l % sets;
                    ops.hc_up_gated_mean_batch_q8g32_f32(&stream, &hc_uq[s], &hc_us[s], &lr, &x_hc, &mixed, 3, 4, 2048, 256).unwrap();
                }
            });
            let ms_out = time_ms!(5, {
                for l in 0..40usize {
                    let s = l % sets;
                    ops.gemm_q8g32_batch_f32(&stream, &out_q[s], &out_s[s], &x_out, &y_out, 3, 2048, 4096).unwrap();
                }
            });
            let ms_out_b1 = time_ms!(5, {
                for l in 0..40usize {
                    let s = l % sets;
                    ops.gemv_q8g32_f32(&stream, &out_q[s], &out_s[s], &x_out, &y_out, 2048, 4096).unwrap();
                }
            });
            let ms_out_b2 = time_ms!(5, {
                for l in 0..40usize {
                    let s = l % sets;
                    ops.gemv2_q8g32_f32(&stream, &out_q[s], &out_s[s], &x_out, &y_out, 2048, 4096).unwrap();
                }
            });
            // Also measure 40x BF16 router [256, 2048] + 40x Shared3 + 80x rmsnorm_grouped_batch + 80x hc_broadcast
            let rtr_w: Vec<_> = (0..sets).map(|_| rt.alloc_device(256 * 2048 * 2).unwrap()).collect();
            let sh_gq: Vec<_> = (0..sets).map(|_| rt.alloc_device(512 * 2048).unwrap()).collect();
            let sh_gs: Vec<_> = (0..sets).map(|_| rt.alloc_device(512 * 64 * 4).unwrap()).collect();
            let sh_uq: Vec<_> = (0..sets).map(|_| rt.alloc_device(512 * 2048).unwrap()).collect();
            let sh_us: Vec<_> = (0..sets).map(|_| rt.alloc_device(512 * 64 * 4).unwrap()).collect();
            let sh_dq: Vec<_> = (0..sets).map(|_| rt.alloc_device(2048 * 512).unwrap()).collect();
            let sh_ds: Vec<_> = (0..sets).map(|_| rt.alloc_device(2048 * 16 * 4).unwrap()).collect();
            for i in 0..sets {
                rtr_w[i].zero().unwrap();
                sh_gq[i].zero().unwrap(); sh_gs[i].zero().unwrap();
                sh_uq[i].zero().unwrap(); sh_us[i].zero().unwrap();
                sh_dq[i].zero().unwrap(); sh_ds[i].zero().unwrap();
            }
            let rtr_y = rt.alloc_device(3 * 256 * 4).unwrap();
            let sh_act = rt.alloc_device(3 * 512 * 4).unwrap();
            let sh_sc = rt.alloc_device(3 * 4).unwrap();
            let norm_w = rt.alloc_device(2048 * 2).unwrap();
            sh_sc.zero().unwrap(); norm_w.zero().unwrap();

            let ms_rtr = time_ms!(5, {
                for l in 0..40usize {
                    ops.gemm_bf16_batch_f32(&stream, &rtr_w[l % sets], &mixed, &rtr_y, 3, 256, 2048).unwrap();
                }
            });
            let ms_sh = time_ms!(5, {
                for l in 0..40usize {
                    let s = l % sets;
                    ops.shared_gate_up_swiglu_batch_q8g32_f32(&stream, &sh_gq[s], &sh_gs[s], &sh_uq[s], &sh_us[s], &mixed, &sh_act, 3, 512, 2048).unwrap();
                    ops.shared_down_add_gated_batch_q8g32_f32(&stream, &sh_dq[s], &sh_ds[s], &sh_act, &sh_sc, &y_out, 3, 2048, 512).unwrap();
                }
            });
            let ms_misc = time_ms!(5, {
                for _ in 0..80usize {
                    ops.rmsnorm_grouped_batch_f32_bf16w(&stream, &x_hc, &norm_w, &x_hc, 3, 4, 2048, 1e-6, 1.0).unwrap();
                    ops.hc_broadcast_inject_batch_f32(&stream, &x_hc, &mixed, &inj, 3, 4, 2048).unwrap();
                }
            });
            let logits3 = rt.alloc_device(3 * 248_320 * 4).unwrap();
            let tk_i = rt.alloc_device(3 * 512 * 4).unwrap();
            let tk_v = rt.alloc_device(3 * 512 * 4).unwrap();
            logits3.zero().unwrap();
            let ms_topk3 = time_ms!(20, {
                ops.topk_candidates_f32(&stream, &logits3, &tk_i, &tk_v, 3, 248_320).unwrap();
            });
            println!("[5. HC/Out/Rtr/Sh/Misc] 81xHC_Dn={ms_hc_dn:.2}ms | 81xHC_Up={ms_hc_up:.2}ms | 40xOutProj B1={ms_out_b1:.2}ms({:.0}GB/s) B2={ms_out_b2:.2}ms({:.0}GB/s) B3={ms_out:.2}ms({:.0}GB/s) | 40xRtr={ms_rtr:.2}ms | 40xShared={ms_sh:.2}ms | 80xRMS+BC={ms_misc:.2}ms | TopK3={ms_topk3:.2}ms",
                (40.0 * 2048.0 * 4096.0 * 1.125 / 1e6) / ms_out_b1,
                (40.0 * 2048.0 * 4096.0 * 1.125 / 1e6) / ms_out_b2,
                (40.0 * 2048.0 * 4096.0 * 1.125 / 1e6) / ms_out);
        }
    }

    #[test]
    fn verify_verify6_and_stage1_kernels_on_gpu() {
        use qwen4_weights::{dequantize_q8g32, quantize_f32_to_q8g32};

        let rt = HipRuntime::init(0).unwrap();
        let ops = Qwen4Kernels::load(&rt).unwrap();
        let stream = rt.create_stream().unwrap();
        let to_u8 = |qs: &[i8]| -> Vec<u8> { qs.iter().map(|&v| v as u8).collect() };

        // 1. Verify6 DeltaNet stepn_spec (B=6) + state_replay (n_steps=1, 3, 5) vs 6 sequential B=1 calls!
        {
            let (nkh, nvh, b, eps) = (4u32, 8u32, 6usize, 1e-6f32);
            let qkv_stride = (nkh as usize * 128 * 2) + (nvh as usize * 128);
            let val_dim = nvh as usize * 128;
            let state_elems = nvh as usize * 128 * 128;

            let qkv: Vec<f32> = (0..b * qkv_stride).map(|i| det_val(i + 13) * 0.7).collect();
            let dec: Vec<f32> = (0..b * nvh as usize).map(|i| 0.85 + 0.1 * det_val(i + 5).abs()).collect();
            let bet: Vec<f32> = (0..b * nvh as usize).map(|i| 0.2 + 0.3 * det_val(i + 9).abs()).collect();
            let gz: Vec<f32> = (0..b * val_dim).map(|i| det_val(i + 29) * 1.5).collect();
            let nw: Vec<u16> = (0..128).map(|i| f32_to_bf16(0.8 + 0.3 * det_val(i + 3))).collect();
            let s_init: Vec<f32> = (0..state_elems).map(|i| det_val(i + 71) * 0.2).collect();

            let d_qkv = rt.alloc_device(qkv.len() * 4).unwrap();
            let d_dec = rt.alloc_device(dec.len() * 4).unwrap();
            let d_bet = rt.alloc_device(bet.len() * 4).unwrap();
            let d_gz = rt.alloc_device(gz.len() * 4).unwrap();
            let d_nw = rt.alloc_device(nw.len() * 2).unwrap();
            let d_s_ref = rt.alloc_device(state_elems * 4).unwrap();
            let d_s_b6 = rt.alloc_device(state_elems * 4).unwrap();
            let d_b0 = rt.alloc_device(state_elems * 4).unwrap();
            let d_out_ref = rt.alloc_device(val_dim * 4).unwrap();
            let d_out_b6 = rt.alloc_device(b * val_dim * 4).unwrap();

            d_qkv.copy_from_slice(&qkv).unwrap();
            d_dec.copy_from_slice(&dec).unwrap();
            d_bet.copy_from_slice(&bet).unwrap();
            d_gz.copy_from_slice(&gz).unwrap();
            d_nw.copy_from_slice(&nw).unwrap();
            d_s_ref.copy_from_slice(&s_init).unwrap();
            d_s_b6.copy_from_slice(&s_init).unwrap();

            // Sequential reference saving state after steps 1, 3, 5, 6
            let d_qkv1 = rt.alloc_device(qkv_stride * 4).unwrap();
            let d_dec1 = rt.alloc_device(nvh as usize * 4).unwrap();
            let d_bet1 = rt.alloc_device(nvh as usize * 4).unwrap();
            let d_gz1 = rt.alloc_device(val_dim * 4).unwrap();
            let mut ref_outs = vec![0.0f32; b * val_dim];
            let mut ref_states: Vec<Vec<f32>> = Vec::new();
            for t in 0..b {
                d_qkv1.copy_from_slice(&qkv[t * qkv_stride..(t + 1) * qkv_stride]).unwrap();
                d_dec1.copy_from_slice(&dec[t * nvh as usize..(t + 1) * nvh as usize]).unwrap();
                d_bet1.copy_from_slice(&bet[t * nvh as usize..(t + 1) * nvh as usize]).unwrap();
                d_gz1.copy_from_slice(&gz[t * val_dim..(t + 1) * val_dim]).unwrap();
                ops.gated_deltanet_rmsnorm_step_f32(
                    &stream, &d_qkv1, &d_dec1, &d_bet1, &d_gz1, &d_nw, &d_s_ref, &d_out_ref, nkh, nvh, eps,
                ).unwrap();
                stream.synchronize().unwrap();
                d_out_ref.copy_to_slice(&mut ref_outs[t * val_dim..(t + 1) * val_dim]).unwrap();
                let mut st = vec![0.0f32; state_elems];
                d_s_ref.copy_to_slice(&mut st).unwrap();
                ref_states.push(st);
            }

            // Run Batch-6 stepn_spec
            ops.gated_deltanet_rmsnorm_stepn_spec_f32(
                &stream, &d_qkv, &d_dec, &d_bet, &d_gz, &d_nw, &d_s_b6, &d_b0, &d_out_b6,
                b as u32, nkh, nvh, eps,
            ).unwrap();
            stream.synchronize().unwrap();

            let mut got_outs = vec![0.0f32; b * val_dim];
            let mut got_s6 = vec![0.0f32; state_elems];
            d_out_b6.copy_to_slice(&mut got_outs).unwrap();
            d_s_b6.copy_to_slice(&mut got_s6).unwrap();

            let out_err = ref_outs.iter().zip(&got_outs).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let s6_err = ref_states[5].iter().zip(&got_s6).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(out_err < 1e-4, "DeltaNet stepn_spec B=6 out_err={out_err}");
            assert!(s6_err < 1e-5, "DeltaNet stepn_spec B=6 state_err={s6_err}");

            // Verify partial-accept state replay for n_steps = 1, 3, 5!
            for n_steps in [1usize, 3, 5] {
                ops.gated_deltanet_state_replay_f32(
                    &stream, &d_qkv, &d_dec, &d_bet, &d_b0, &d_s_b6,
                    n_steps as u32, nkh, nvh, eps,
                ).unwrap();
                stream.synchronize().unwrap();
                let mut got_sn = vec![0.0f32; state_elems];
                d_s_b6.copy_to_slice(&mut got_sn).unwrap();
                let err = ref_states[n_steps - 1].iter().zip(&got_sn).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(err < 1e-5, "DeltaNet state_replay n_steps={n_steps} err={err}");
            }
        }

        // 2. Verify6 MoE Dedup B=6 Q8_G32 GateUp+Down vs CPU reference!
        {
            let (ne, top_k, hidden, inter, batch) = (16usize, 8usize, 2048usize, 512usize, 6usize);
            let w_gu_f32: Vec<f32> = (0..ne * 2 * inter * hidden).map(|i| det_val(i + 17) * 0.2).collect();
            let w_dn_f32: Vec<f32> = (0..ne * hidden * inter).map(|i| det_val(i + 31) * 0.2).collect();
            let q8_gu = quantize_f32_to_q8g32(&w_gu_f32, ne * 2 * inter, hidden);
            let q8_dn = quantize_f32_to_q8g32(&w_dn_f32, ne * hidden, inter);
            let deq_gu = dequantize_q8g32(&q8_gu);
            let deq_dn = dequantize_q8g32(&q8_dn);

            let gu_q = rt.alloc_device(q8_gu.qs.len()).unwrap();
            let gu_s = rt.alloc_device(q8_gu.scales.len() * 4).unwrap();
            let dn_q = rt.alloc_device(q8_dn.qs.len()).unwrap();
            let dn_s = rt.alloc_device(q8_dn.scales.len() * 4).unwrap();
            gu_q.copy_from_slice(&to_u8(&q8_gu.qs)).unwrap();
            gu_s.copy_from_slice(&q8_gu.scales).unwrap();
            dn_q.copy_from_slice(&to_u8(&q8_dn.qs)).unwrap();
            dn_s.copy_from_slice(&q8_dn.scales).unwrap();

            let x: Vec<f32> = (0..batch * hidden).map(|i| det_val(i + 47) * 0.6).collect();
            let mut idx = vec![0i32; batch * top_k];
            let mut tw = vec![0.0f32; batch * top_k];
            for b in 0..batch {
                for s in 0..top_k {
                    idx[b * top_k + s] = ((b * 3 + s) % ne) as i32;
                    tw[b * top_k + s] = 1.0 / (top_k as f32);
                }
            }

            let d_x = rt.alloc_device(x.len() * 4).unwrap();
            let d_idx = rt.alloc_device(idx.len() * 4).unwrap();
            let d_tw = rt.alloc_device(tw.len() * 4).unwrap();
            let d_h = rt.alloc_device(batch * top_k * inter * 4).unwrap();
            let d_y = rt.alloc_device(batch * hidden * 4).unwrap();
            let d_exp = rt.alloc_device(48 * 4).unwrap();
            let d_mask = rt.alloc_device(48 * 4).unwrap();
            let d_slots = rt.alloc_device(48 * 8 * 4).unwrap();
            let d_w = rt.alloc_device(48 * 8 * 4).unwrap();
            let d_cnt = rt.alloc_device(4).unwrap();
            d_x.copy_from_slice(&x).unwrap();
            d_idx.copy_from_slice(&idx).unwrap();
            d_tw.copy_from_slice(&tw).unwrap();

            ops.moe_dedup_b6_small_batch(&stream, &d_idx, &d_tw, &d_exp, &d_mask, &d_slots, &d_w, &d_cnt, batch as u32, top_k as u32).unwrap();
            ops.moe_dedup_b6_gate_up_swiglu_q8g32(&stream, &gu_q, &gu_s, &d_x, &d_exp, &d_mask, &d_slots, &d_cnt, &d_h, batch as u32, top_k as u32, inter as u32, hidden as u32).unwrap();
            ops.moe_dedup_b6_down_accum_q8g32(&stream, &dn_q, &dn_s, &d_h, &d_exp, &d_mask, &d_slots, &d_w, &d_cnt, &d_y, batch as u32, top_k as u32, hidden as u32, inter as u32).unwrap();
            stream.synchronize().unwrap();

            let mut y_gpu = vec![0.0f32; batch * hidden];
            d_y.copy_to_slice(&mut y_gpu).unwrap();

            // Check token 0 and token 5 on rows 0..32 against CPU reference
            let mut max_err = 0.0f32;
            let mut max_mag = 0.0f32;
            for b in [0usize, 5] {
                let mut h_ref = vec![0.0f32; top_k * inter];
                for s in 0..top_k {
                    let e = idx[b * top_k + s] as usize;
                    for col in 0..inter {
                        let g_off = (e * 2 * inter + col) * hidden;
                        let u_off = (e * 2 * inter + inter + col) * hidden;
                        let mut g = 0.0f64;
                        let mut u = 0.0f64;
                        for k in 0..hidden {
                            let xv = x[b * hidden + k] as f64;
                            g += deq_gu[g_off + k] as f64 * xv;
                            u += deq_gu[u_off + k] as f64 * xv;
                        }
                        let gf = g as f32;
                        h_ref[s * inter + col] = (gf / (1.0 + (-gf).exp())) * (u as f32);
                    }
                }
                for row in 0..32 {
                    let mut acc = 0.0f64;
                    for s in 0..top_k {
                        let e = idx[b * top_k + s] as usize;
                        let d_off = (e * hidden + row) * inter;
                        let mut dot = 0.0f64;
                        for c in 0..inter {
                            dot += deq_dn[d_off + c] as f64 * h_ref[s * inter + c] as f64;
                        }
                        acc += tw[b * top_k + s] as f64 * dot;
                    }
                    let exp = acc as f32;
                    max_mag = max_mag.max(exp.abs());
                    max_err = max_err.max((y_gpu[b * hidden + row] - exp).abs());
                }
            }
            let rel_err = max_err / max_mag.max(1.0);
            assert!(rel_err < 1e-5, "moe_dedup_b6 Q8_G32 max_err={max_err} max_mag={max_mag} rel_err={rel_err}");
        }

        // 3. Stage 1 Split-K HC Down+Inject3 & Shared Gate+Up+SwiGLU3 parity vs CPU reference!
        {
            let (m_down, m_inj, k) = (256usize, 4usize, 8192usize);
            let wd_f32: Vec<f32> = (0..m_down * k).map(|i| det_val(i + 5) * 0.25).collect();
            let q8_wd = quantize_f32_to_q8g32(&wd_f32, m_down, k);
            let deq_wd = dequantize_q8g32(&q8_wd);
            let wi_bf16: Vec<u16> = (0..m_inj * k).map(|i| f32_to_bf16(det_val(i + 19) * 0.2)).collect();
            let x3: Vec<f32> = (0..3 * k).map(|i| det_val(i + 61) * 0.5).collect();

            let d_wdq = rt.alloc_device(q8_wd.qs.len()).unwrap();
            let d_wds = rt.alloc_device(q8_wd.scales.len() * 4).unwrap();
            let d_wi = rt.alloc_device(wi_bf16.len() * 2).unwrap();
            let d_x3 = rt.alloc_device(x3.len() * 4).unwrap();
            let d_yd = rt.alloc_device(3 * m_down * 4).unwrap();
            let d_yi = rt.alloc_device(3 * m_inj * 4).unwrap();
            d_wdq.copy_from_slice(&to_u8(&q8_wd.qs)).unwrap();
            d_wds.copy_from_slice(&q8_wd.scales).unwrap();
            d_wi.copy_from_slice(&wi_bf16).unwrap();
            d_x3.copy_from_slice(&x3).unwrap();

            ops.hc_down_inject_batch_q8g32_f32(
                &stream, &d_wdq, &d_wds, &d_wi, &d_x3, &d_yd, &d_yi,
                3, m_down as u32, m_inj as u32, k as u32, 0.25,
            ).unwrap();
            stream.synchronize().unwrap();

            let mut yd = vec![0.0f32; 3 * m_down];
            let mut yi = vec![0.0f32; 3 * m_inj];
            d_yd.copy_to_slice(&mut yd).unwrap();
            d_yi.copy_to_slice(&mut yi).unwrap();

            let mut err_d = 0.0f32;
            let mut err_i = 0.0f32;
            for b in 0..3 {
                for r in 0..16 {
                    let dot: f64 = (0..k).map(|c| deq_wd[r * k + c] as f64 * x3[b * k + c] as f64).sum();
                    let s = (dot as f32) * 0.25;
                    let exp = s / (1.0 + (-s).exp());
                    err_d = err_d.max((yd[b * m_down + r] - exp).abs());
                }
                for r in 0..m_inj {
                    let dot: f64 = (0..k).map(|c| bf16_to_f32(wi_bf16[r * k + c]) as f64 * x3[b * k + c] as f64).sum();
                    err_i = err_i.max((yi[b * m_inj + r] - dot as f32).abs());
                }
            }
            assert!(err_d < 1e-3, "hc_down_inject3_q8g32 err_d={err_d}");
            assert!(err_i < 1e-2, "hc_down_inject3_q8g32 err_i={err_i}");
        }
        println!("[Verify6 + Stage1 Parity] DeltaNet B=6 + Replay(1,3,5) + MoE-Dedup-B6 + HC-SplitK4 ALL PASSED!");
    }
