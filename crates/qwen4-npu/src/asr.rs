//! Real-time SenseVoice-Small INT8 ONNX ASR engine running on AMD Ryzen AI
//! (`VitisAIExecutionProvider` on Strix Halo XDNA2 NPU, with automatic fallback to ORT CPU EP
//! so the Radeon 8060S GPU remains 100% free for Qwen4-35B-A3B inference).

use std::collections::HashMap;
use std::f32::consts::PI;
use std::ffi::{CString, c_void};
use std::path::Path;
use std::ptr;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail};

use crate::NpuRuntime;
use crate::ort_ffi::{GraphOptimizationLevel, ONNXTensorElementDataType};

/// Structured output from SenseVoice-Small ASR transcription.
#[derive(Debug, Clone)]
pub struct AsrTranscription {
    pub text: String,
    pub language: String,
    pub emotion: String,
    pub event: String,
    pub audio_duration_s: f64,
    pub peak: f32,
    pub rms: f32,
    pub inference_ms: f64,
    pub provider: String,
}

/// Real-time SenseVoice-Small INT8 ASR session.
pub struct NpuAsrEngine {
    rt: Arc<NpuRuntime>,
    sess: *mut c_void,
    pub provider: String,
    tokens: Vec<String>,
    neg_mean: Vec<f32>,
    inv_stddev: Vec<f32>,
    lfr_m: usize,
    lfr_n: usize,
    lang_map: HashMap<String, i32>,
    with_itn: i32,
    without_itn: i32,
    out_name: CString,
    mel_filters: Vec<Vec<(usize, f32)>>,
    hamming_window: Vec<f32>,
}

unsafe impl Send for NpuAsrEngine {}
unsafe impl Sync for NpuAsrEngine {}

impl NpuAsrEngine {
    /// Load SenseVoice-Small INT8 ONNX (`model.int8.onnx` or `model.onnx`) and `tokens.txt`
    /// from `asr_dir`.
    ///
    /// When `use_vitisai` is `false` (default for dynamic-shape `model.int8.onnx`), runs on
    /// Ryzen AI ORT's AVX-512 INT8 CPU EP (Zen 5) with <0.5s cold start and 0% Radeon 8060S GPU
    /// contention. When `use_vitisai` is `true` (for static-shape QDQ ONNX models), runs on
    /// `VitisAIExecutionProvider` (Strix Halo XDNA2 NPU) with automatic CPU fallback.
    pub fn load(rt: Arc<NpuRuntime>, asr_dir: &Path) -> Result<Self> {
        Self::load_with_ep(rt, asr_dir, false)
    }

    pub fn load_with_ep(rt: Arc<NpuRuntime>, asr_dir: &Path, use_vitisai: bool) -> Result<Self> {
        let model_path = if asr_dir.join("model.int8.onnx").exists() {
            asr_dir.join("model.int8.onnx")
        } else if asr_dir.join("model.onnx").exists() {
            asr_dir.join("model.onnx")
        } else {
            bail!(
                "SenseVoice ONNX model not found in {} (expected model.int8.onnx or model.onnx)",
                asr_dir.display()
            );
        };
        let tokens_path = asr_dir.join("tokens.txt");
        let tokens = load_tokens(&tokens_path)?;

        let (sess, provider) = if use_vitisai {
            match create_asr_session(&rt, &model_path, true) {
                Ok(s) => (s, "VitisAI (XDNA2 NPU)".to_string()),
                Err(_) => {
                    let s = create_asr_session(&rt, &model_path, false)?;
                    (s, "RyzenAI-ORT Zen5 AVX-512 INT8 (GPU-free)".to_string())
                }
            }
        } else {
            let s = create_asr_session(&rt, &model_path, false)?;
            (s, "RyzenAI-ORT Zen5 AVX-512 INT8 (GPU-free)".to_string())
        };

        let out_name_str = rt
            .api
            .session_get_output_name(sess, 0)
            .unwrap_or_else(|_| "logits".to_string());

        let lfr_m = rt
            .api
            .session_get_custom_metadata(sess, "lfr_window_size")
            .ok()
            .flatten()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(7);
        let lfr_n = rt
            .api
            .session_get_custom_metadata(sess, "lfr_window_shift")
            .ok()
            .flatten()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(6);

        let neg_mean = rt
            .api
            .session_get_custom_metadata(sess, "neg_mean")
            .ok()
            .flatten()
            .map(|s| parse_csv_f32(&s))
            .unwrap_or_default();
        let inv_stddev = rt
            .api
            .session_get_custom_metadata(sess, "inv_stddev")
            .ok()
            .flatten()
            .map(|s| parse_csv_f32(&s))
            .unwrap_or_default();

        let mut lang_map = HashMap::new();
        for (k, meta_key, default_id) in [
            ("auto", "lang_auto", 0i32),
            ("zh", "lang_zh", 3),
            ("en", "lang_en", 4),
            ("yue", "lang_yue", 7),
            ("ja", "lang_ja", 11),
            ("ko", "lang_ko", 12),
            ("nospeech", "lang_nospeech", 13),
        ] {
            let id = rt
                .api
                .session_get_custom_metadata(sess, meta_key)
                .ok()
                .flatten()
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(default_id);
            lang_map.insert(k.to_string(), id);
        }

        let with_itn = rt
            .api
            .session_get_custom_metadata(sess, "with_itn")
            .ok()
            .flatten()
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(14);
        let without_itn = rt
            .api
            .session_get_custom_metadata(sess, "without_itn")
            .ok()
            .flatten()
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(15);

        let mel_filters = build_mel_filterbank(80, 512, 16000.0, 20.0, 8000.0);
        let hamming_window = build_hamming_window(400);

        Ok(Self {
            rt,
            sess,
            provider,
            tokens,
            neg_mean,
            inv_stddev,
            lfr_m,
            lfr_n,
            lang_map,
            with_itn,
            without_itn,
            out_name: CString::new(out_name_str)?,
            mel_filters,
            hamming_window,
        })
    }

    /// Transcribe raw WAV (or PCM16 mono 16kHz) bytes into text.
    pub fn transcribe_wav(
        &self,
        wav_bytes: &[u8],
        language: Option<&str>,
        use_itn: bool,
    ) -> Result<AsrTranscription> {
        let samples = parse_wav_mono_16k(wav_bytes)?;
        self.transcribe_samples_16k(&samples, language, use_itn)
    }

    /// Transcribe 16 kHz mono f32 audio samples in `[-1.0, 1.0]`.
    pub fn transcribe_samples_16k(
        &self,
        samples: &[f32],
        language: Option<&str>,
        use_itn: bool,
    ) -> Result<AsrTranscription> {
        let audio_duration_s = samples.len() as f64 / 16000.0;
        let peak = samples.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let rms = if samples.is_empty() {
            0.0
        } else {
            (samples.iter().map(|&x| x * x).sum::<f32>() / samples.len() as f32).sqrt()
        };
        let trimmed = trim_silence(samples, 16000);
        if trimmed.len() < 400 || peak < 0.003 {
            return Ok(AsrTranscription {
                text: String::new(),
                language: language.unwrap_or("auto").to_string(),
                emotion: "NEUTRAL".to_string(),
                event: "NOSPEECH".to_string(),
                audio_duration_s,
                peak,
                rms,
                inference_ms: 0.0,
                provider: self.provider.clone(),
            });
        }

        // Gently boost quiet laptop/headset microphones so log-mel energy aligns with SenseVoice CMVN
        let normalized: Vec<f32>;
        let active_samples: &[f32] = if peak < 0.35 {
            let gain = (0.6 / peak).min(12.0);
            normalized = trimmed
                .iter()
                .map(|&x| (x * gain).clamp(-1.0, 1.0))
                .collect();
            &normalized
        } else {
            trimmed
        };

        let t0 = Instant::now();
        let fbank = compute_kaldi_fbank_80(active_samples, &self.hamming_window, &self.mel_filters);
        let (mut lfr, t_lfr) = apply_lfr_cmvn(
            &fbank,
            self.lfr_m,
            self.lfr_n,
            &self.neg_mean,
            &self.inv_stddev,
        );
        if t_lfr == 0 {
            return Ok(AsrTranscription {
                text: String::new(),
                language: language.unwrap_or("auto").to_string(),
                emotion: "NEUTRAL".to_string(),
                event: "NOSPEECH".to_string(),
                audio_duration_s,
                peak,
                rms,
                inference_ms: t0.elapsed().as_secs_f64() * 1e3,
                provider: self.provider.clone(),
            });
        }

        let feat_dim = 80 * self.lfr_m;
        let mut x_len = [t_lfr as i32];
        let lang_key = language.unwrap_or("auto").to_ascii_lowercase();
        let mut lang_id = [*self.lang_map.get(&lang_key).unwrap_or(&0)];
        let mut text_norm = [if use_itn { self.with_itn } else { self.without_itn }];

        let x_shape = [1i64, t_lfr as i64, feat_dim as i64];
        let len_shape = [1i64];

        let t_x = self.rt.api.create_tensor_with_data(
            self.rt.mem_info,
            lfr.as_mut_ptr() as *mut c_void,
            lfr.len() * 4,
            &x_shape,
            ONNXTensorElementDataType::Float,
        )?;
        let t_len = self.rt.api.create_tensor_with_data(
            self.rt.mem_info,
            x_len.as_mut_ptr() as *mut c_void,
            4,
            &len_shape,
            ONNXTensorElementDataType::Int32,
        )?;
        let t_lang = self.rt.api.create_tensor_with_data(
            self.rt.mem_info,
            lang_id.as_mut_ptr() as *mut c_void,
            4,
            &len_shape,
            ONNXTensorElementDataType::Int32,
        )?;
        let t_norm = self.rt.api.create_tensor_with_data(
            self.rt.mem_info,
            text_norm.as_mut_ptr() as *mut c_void,
            4,
            &len_shape,
            ONNXTensorElementDataType::Int32,
        )?;

        let c_x = CString::new("x")?;
        let c_len = CString::new("x_length")?;
        let c_lang = CString::new("language")?;
        let c_norm = CString::new("text_norm")?;
        let in_names = [c_x.as_ptr(), c_len.as_ptr(), c_lang.as_ptr(), c_norm.as_ptr()];
        let inputs = [
            t_x as *const c_void,
            t_len as *const c_void,
            t_lang as *const c_void,
            t_norm as *const c_void,
        ];
        let out_names = [self.out_name.as_ptr()];
        let mut outputs = [ptr::null_mut()];

        let run_res = self
            .rt
            .api
            .run(self.sess, &in_names, &inputs, &out_names, &mut outputs);

        self.rt.api.release_value(t_x);
        self.rt.api.release_value(t_len);
        self.rt.api.release_value(t_lang);
        self.rt.api.release_value(t_norm);
        run_res?;

        let out_val = outputs[0];
        let decode_res = (|| -> Result<(String, String, String, String)> {
            let dims = self.rt.api.get_tensor_shape(out_val)?;
            if dims.len() != 3 {
                bail!("unexpected SenseVoice logits shape: {dims:?}");
            }
            let t_out = dims[1] as usize;
            let vocab = dims[2] as usize;
            let data_ptr = self.rt.api.get_tensor_mutable_data(out_val)? as *const f32;
            let logits = unsafe { std::slice::from_raw_parts(data_ptr, t_out * vocab) };
            Ok(ctc_greedy_decode(logits, t_out, vocab, &self.tokens))
        })();
        self.rt.api.release_value(out_val);

        let (text, detected_lang, emotion, event) = decode_res?;
        let text = if detected_lang.eq_ignore_ascii_case("nospeech")
            || event.eq_ignore_ascii_case("NOSPEECH")
        {
            String::new()
        } else {
            text
        };
        Ok(AsrTranscription {
            text,
            language: detected_lang,
            emotion,
            event,
            audio_duration_s,
            peak,
            rms,
            inference_ms: t0.elapsed().as_secs_f64() * 1e3,
            provider: self.provider.clone(),
        })
    }
}

impl Drop for NpuAsrEngine {
    fn drop(&mut self) {
        self.rt.api.release_session(self.sess);
    }
}

fn create_asr_session(
    rt: &Arc<NpuRuntime>,
    model_path: &Path,
    use_vitisai: bool,
) -> Result<*mut c_void> {
    let opts = rt.api.create_session_options()?;
    let res = (|| -> Result<*mut c_void> {
        rt.api
            .set_graph_opt_level(opts, GraphOptimizationLevel::EnableAll)?;
        if use_vitisai {
            let cache_dir = std::env::temp_dir().join("qwen4halo_vaip_asr");
            let _ = std::fs::create_dir_all(&cache_dir);
            let cache_str = cache_dir.to_string_lossy().into_owned();
            rt.api.append_ep(
                opts,
                "VitisAI",
                &[("cacheDir", &cache_str), ("cacheKey", "sensevoice_small_i8")],
            )?;
        }
        rt.api.create_session_from_file(rt.env, model_path, opts)
    })();
    rt.api.release_session_options(opts);
    res
}

fn load_tokens(path: &Path) -> Result<Vec<String>> {
    let content = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read {}", path.display()))?;
    let mut pairs: Vec<(usize, String)> = Vec::new();
    let mut max_id = 0usize;
    for line in content.lines() {
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.is_empty() {
            continue;
        }
        if let Some((tok, id_str)) = trimmed.rsplit_once(' ')
            && let Ok(id) = id_str.trim().parse::<usize>()
        {
            max_id = max_id.max(id);
            pairs.push((id, tok.to_string()));
        }
    }
    let mut vocab = vec![String::new(); max_id + 1];
    for (id, tok) in pairs {
        vocab[id] = tok;
    }
    Ok(vocab)
}

fn parse_csv_f32(s: &str) -> Vec<f32> {
    s.split(',')
        .filter_map(|p| p.trim().parse::<f32>().ok())
        .collect()
}

/// Parse RIFF/WAVE (PCM16 or Float32, mono/stereo, any sample rate) into 16 kHz mono f32 `[-1, 1]`.
pub fn parse_wav_mono_16k(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        let mut pos = 12usize;
        let mut audio_format = 1u16;
        let mut channels = 1u16;
        let mut sample_rate = 16000u32;
        let mut bits_per_sample = 16u16;
        let mut data_slice: Option<&[u8]> = None;

        while pos + 8 <= bytes.len() {
            let chunk_id = &bytes[pos..pos + 4];
            let chunk_size =
                u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
            let body_start = pos + 8;
            let body_end = (body_start + chunk_size).min(bytes.len());
            if chunk_id == b"fmt " && body_end >= body_start + 16 {
                audio_format = u16::from_le_bytes([bytes[body_start], bytes[body_start + 1]]);
                channels = u16::from_le_bytes([bytes[body_start + 2], bytes[body_start + 3]]);
                sample_rate = u32::from_le_bytes(
                    bytes[body_start + 4..body_start + 8].try_into().unwrap(),
                );
                bits_per_sample =
                    u16::from_le_bytes([bytes[body_start + 14], bytes[body_start + 15]]);
            } else if chunk_id == b"data" {
                data_slice = Some(&bytes[body_start..body_end]);
                break;
            }
            pos = body_start + chunk_size + (chunk_size & 1);
        }

        let data = data_slice.context("WAV file missing `data` chunk")?;
        let ch = channels.max(1) as usize;
        let mut mono: Vec<f32> = Vec::new();
        match (audio_format, bits_per_sample) {
            (1, 16) => {
                let frame_bytes = ch * 2;
                let n_frames = data.len() / frame_bytes;
                mono.reserve(n_frames);
                for f in 0..n_frames {
                    let mut sum = 0.0f32;
                    for c in 0..ch {
                        let off = f * frame_bytes + c * 2;
                        let s = i16::from_le_bytes([data[off], data[off + 1]]);
                        sum += s as f32 / 32768.0;
                    }
                    mono.push(sum / ch as f32);
                }
            }
            (3, 32) => {
                let frame_bytes = ch * 4;
                let n_frames = data.len() / frame_bytes;
                mono.reserve(n_frames);
                for f in 0..n_frames {
                    let mut sum = 0.0f32;
                    for c in 0..ch {
                        let off = f * frame_bytes + c * 4;
                        let s = f32::from_le_bytes(data[off..off + 4].try_into().unwrap());
                        sum += s;
                    }
                    mono.push(sum / ch as f32);
                }
            }
            _ => bail!(
                "unsupported WAV format={audio_format}, bits={bits_per_sample} (expected PCM16 or Float32)"
            ),
        }
        Ok(resample_linear(&mono, sample_rate, 16000))
    } else if bytes.len() >= 2 && bytes.len().is_multiple_of(2) {
        // Fallback: raw 16 kHz mono PCM16
        Ok(bytes
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
            .collect())
    } else {
        bail!("invalid audio payload (expected RIFF/WAVE PCM16/Float32)");
    }
}

fn resample_linear(samples: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if src_rate == dst_rate || samples.is_empty() {
        return samples.to_vec();
    }
    let ratio = src_rate as f64 / dst_rate as f64;
    let out_len = ((samples.len() as f64) / ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = i as f64 * ratio;
        let idx = (src_pos.floor() as usize).min(samples.len() - 1);
        let next = (idx + 1).min(samples.len() - 1);
        let frac = (src_pos - idx as f64) as f32;
        out.push(samples[idx] * (1.0 - frac) + samples[next] * frac);
    }
    out
}

/// Lightweight energy-based VAD trim (requires >=2 consecutive active 20 ms frames so
/// single mouse clicks don't bypass silence detection; keeps 150 ms padding around speech).
fn trim_silence(samples: &[f32], sample_rate: usize) -> &[f32] {
    let win = sample_rate / 50; // 20 ms
    if samples.len() <= win * 4 {
        return samples;
    }
    let thresh = 0.004f32;
    let pad = (sample_rate * 15) / 100; // 150 ms
    let mut first_active = None;
    let mut last_active = 0usize;
    let mut streak = 0usize;
    let mut off = 0usize;
    while off + win <= samples.len() {
        let rms = (samples[off..off + win].iter().map(|&x| x * x).sum::<f32>() / win as f32).sqrt();
        if rms > thresh {
            streak += 1;
            if streak >= 2 {
                if first_active.is_none() {
                    first_active = Some(off.saturating_sub(win));
                }
                last_active = off + win;
            }
        } else {
            streak = 0;
        }
        off += win;
    }
    match first_active {
        Some(start) => {
            let s = start.saturating_sub(pad);
            let e = (last_active + pad).min(samples.len());
            &samples[s..e]
        }
        None => &[],
    }
}

fn build_hamming_window(len: usize) -> Vec<f32> {
    (0..len)
        .map(|n| 0.54 - 0.46 * (2.0 * PI * n as f32 / (len - 1) as f32).cos())
        .collect()
}

fn hz_to_mel(hz: f32) -> f32 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

fn build_mel_filterbank(
    num_bins: usize,
    n_fft: usize,
    sample_rate: f32,
    low_freq: f32,
    high_freq: f32,
) -> Vec<Vec<(usize, f32)>> {
    let mel_low = hz_to_mel(low_freq);
    let mel_high = hz_to_mel(high_freq);
    let mel_delta = (mel_high - mel_low) / (num_bins + 1) as f32;
    let fft_bin_width = sample_rate / n_fft as f32;
    let num_fft_bins = n_fft / 2;

    let mut filters = Vec::with_capacity(num_bins);
    for b in 0..num_bins {
        let left_mel = mel_low + b as f32 * mel_delta;
        let center_mel = mel_low + (b + 1) as f32 * mel_delta;
        let right_mel = mel_low + (b + 2) as f32 * mel_delta;
        let mut weights = Vec::new();
        for k in 0..num_fft_bins {
            let mel = hz_to_mel(fft_bin_width * k as f32);
            let w = if mel > left_mel && mel < right_mel {
                if mel <= center_mel {
                    (mel - left_mel) / (center_mel - left_mel)
                } else {
                    (right_mel - mel) / (right_mel - center_mel)
                }
            } else {
                0.0
            };
            if w > 0.0 {
                weights.push((k, w));
            }
        }
        filters.push(weights);
    }
    filters
}

/// In-place radix-2 Cooley-Tukey FFT (`n` must be a power of 2).
fn fft_radix2(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let ang = -2.0 * PI / len as f32;
        let (wlen_im, wlen_re) = ang.sin_cos();
        let mut i = 0usize;
        while i < n {
            let mut wr = 1.0f32;
            let mut wi = 0.0f32;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * wr - im[i + k + half] * wi;
                let v_im = re[i + k + half] * wi + im[i + k + half] * wr;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let next_wr = wr * wlen_re - wi * wlen_im;
                wi = wr * wlen_im + wi * wlen_re;
                wr = next_wr;
            }
            i += len;
        }
        len <<= 1;
    }
}

/// Compute Kaldi-compatible 80-dim log-mel filterbanks (16 kHz, 25 ms frame, 10 ms shift, Hamming).
fn compute_kaldi_fbank_80(
    samples: &[f32],
    hamming: &[f32],
    mel_filters: &[Vec<(usize, f32)>],
) -> Vec<[f32; 80]> {
    const FRAME_LEN: usize = 400;
    const FRAME_SHIFT: usize = 160;
    const N_FFT: usize = 512;
    const PREEMPH: f32 = 0.97;

    if samples.len() < FRAME_LEN {
        return Vec::new();
    }
    let num_frames = (samples.len() - FRAME_LEN) / FRAME_SHIFT + 1;
    let mut feats = Vec::with_capacity(num_frames);
    let mut re = [0.0f32; N_FFT];
    let mut im = [0.0f32; N_FFT];
    let mut power = [0.0f32; N_FFT / 2];

    for f in 0..num_frames {
        let start = f * FRAME_SHIFT;
        let slice = &samples[start..start + FRAME_LEN];

        // Scale to 16-bit PCM amplitude (Kaldi convention) + DC offset removal
        let mut mean = 0.0f32;
        for &s in slice {
            mean += s * 32768.0;
        }
        mean /= FRAME_LEN as f32;

        re.fill(0.0);
        im.fill(0.0);
        let mut prev = slice[0] * 32768.0 - mean;
        re[0] = (prev - PREEMPH * prev) * hamming[0];
        for i in 1..FRAME_LEN {
            let cur = slice[i] * 32768.0 - mean;
            re[i] = (cur - PREEMPH * prev) * hamming[i];
            prev = cur;
        }

        fft_radix2(&mut re, &mut im);
        for k in 0..(N_FFT / 2) {
            power[k] = re[k] * re[k] + im[k] * im[k];
        }

        let mut mel = [0.0f32; 80];
        for (b, weights) in mel_filters.iter().enumerate() {
            let mut e = 0.0f32;
            for &(k, w) in weights {
                e += power[k] * w;
            }
            mel[b] = e.max(1.192_092_9e-7).ln();
        }
        feats.push(mel);
    }
    feats
}

/// Apply SenseVoice Low-Frame-Rate stacking (`lfr_m=7, lfr_n=6`) and CMVN normalization.
fn apply_lfr_cmvn(
    fbank: &[[f32; 80]],
    lfr_m: usize,
    lfr_n: usize,
    neg_mean: &[f32],
    inv_stddev: &[f32],
) -> (Vec<f32>, usize) {
    let t = fbank.len();
    if t == 0 {
        return (Vec::new(), 0);
    }
    let left_pad = (lfr_m - 1) / 2;
    let t_lfr = t.div_ceil(lfr_n);
    let dim = 80 * lfr_m;
    let mut out = vec![0.0f32; t_lfr * dim];

    for i in 0..t_lfr {
        let base_in = i * lfr_n;
        let dst = &mut out[i * dim..(i + 1) * dim];
        for m in 0..lfr_m {
            let raw_idx = base_in + m;
            let src_idx = if raw_idx < left_pad {
                0
            } else {
                (raw_idx - left_pad).min(t - 1)
            };
            dst[m * 80..(m + 1) * 80].copy_from_slice(&fbank[src_idx]);
        }
        if neg_mean.len() == dim && inv_stddev.len() == dim {
            for j in 0..dim {
                dst[j] = (dst[j] + neg_mean[j]) * inv_stddev[j];
            }
        }
    }
    (out, t_lfr)
}

fn ctc_greedy_decode(
    logits: &[f32],
    t_out: usize,
    vocab_size: usize,
    tokens: &[String],
) -> (String, String, String, String) {
    let mut ids = Vec::new();
    let mut prev = 0usize;
    for t in 0..t_out {
        let row = &logits[t * vocab_size..(t + 1) * vocab_size];
        let mut best_id = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_id = i;
            }
        }
        if best_id != 0 && best_id != prev {
            ids.push(best_id);
        }
        prev = best_id;
    }

    let mut language = "auto".to_string();
    let mut emotion = "NEUTRAL".to_string();
    let mut event = "Speech".to_string();
    let mut text = String::new();

    for (pos, &id) in ids.iter().enumerate() {
        let tok = tokens.get(id).map(|s| s.as_str()).unwrap_or("");
        if tok.starts_with("<|") && tok.ends_with("|>") {
            let tag = &tok[2..tok.len() - 2];
            if pos == 0 {
                language = tag.to_string();
            } else if pos == 1 {
                emotion = tag.to_string();
            } else if pos == 2 {
                event = tag.to_string();
            }
            continue;
        }
        text.push_str(tok);
    }

    let clean = text.replace('\u{2581}', " ").trim().to_string();
    (clean, language, emotion, event)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wav_parser_and_fbank_lfr_shapes() {
        // Generate 0.5s of 440 Hz sine wave as PCM16 WAV at 16 kHz
        let n_samples = 8000usize;
        let data_bytes = (n_samples * 2) as u32;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&16000u32.to_le_bytes());
        wav.extend_from_slice(&32000u32.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..n_samples {
            let s = ((2.0 * PI * 440.0 * i as f32 / 16000.0).sin() * 16000.0) as i16;
            wav.extend_from_slice(&s.to_le_bytes());
        }

        let samples = parse_wav_mono_16k(&wav).unwrap();
        assert_eq!(samples.len(), n_samples);
        let filters = build_mel_filterbank(80, 512, 16000.0, 20.0, 8000.0);
        let hamming = build_hamming_window(400);
        let fbank = compute_kaldi_fbank_80(&samples, &hamming, &filters);
        assert_eq!(fbank.len(), (n_samples - 400) / 160 + 1);
        let (lfr, t_lfr) = apply_lfr_cmvn(&fbank, 7, 6, &[], &[]);
        assert_eq!(lfr.len(), t_lfr * 560);
    }
}
