//! GPU 权重容器与推理工作区（Scratchpad）定义：
//! - `GpuLinear` / `GpuMoeExperts`：支持 BF16、Q8_G32、Q4_G64 权重的统一抽象
//! - `GpuHyperConnection` / `GpuPleLayer` / `GpuMtpHead` / `GpuDecoderLayer`：Qwen4 专有结构权重
//! - `PrefillBatchScratch`：Batch-2048 W4A8 INT8 WMMA Prefill 可复用显存工作区（~2 GB）

use std::path::Path;

use anyhow::{Context, Result, bail};
use qwen4_core::{KvQuantMode, Qwen4Kernels};
use qwen4_hip::{DeviceBuffer, HipGraphExec, HipRuntime, HipStream};
use qwen4_weights::{Q4HaloFile, QuantFormat, Qwen4Config, SafetensorsIndex};

/// GPU-resident linear projection weight supporting BF16, Q8_G32, and Q4_G64.
pub enum GpuLinear {
    Bf16 {
        w: DeviceBuffer,
        m: u32,
        k: u32,
    },
    Q8G32 {
        qs: DeviceBuffer,
        scales: DeviceBuffer,
        m: u32,
        k: u32,
    },
    Q4G64 {
        qs: DeviceBuffer,
        scales: DeviceBuffer,
        m: u32,
        k: u32,
    },
}

impl GpuLinear {
    pub fn load_from_q4halo(rt: &HipRuntime, file: &Q4HaloFile, name: &str) -> Result<Self> {
        let entry = file
            .entry(name)
            .with_context(|| format!("missing tensor `{name}` in .q4halo"))?;
        if entry.shape.len() != 2 {
            bail!("expected 2D linear weight `{name}`, got shape {:?}", entry.shape);
        }
        let m = entry.shape[0] as u32;
        let k = entry.shape[1] as u32;
        let raw = file.tensor_data(name)?;

        match entry.quant {
            QuantFormat::BF16 => {
                let w = rt.alloc_device(raw.len())?;
                w.copy_from_host_bytes(raw)?;
                Ok(Self::Bf16 { w, m, k })
            }
            QuantFormat::Q8G32 => {
                let scales_slice = file
                    .tensor_scales(name)?
                    .with_context(|| format!("missing scales for Q8G32 `{name}`"))?;
                let qs = rt.alloc_device(raw.len())?;
                qs.copy_from_host_bytes(raw)?;
                let scales = rt.alloc_device(std::mem::size_of_val(scales_slice))?;
                scales.copy_from_slice(scales_slice)?;
                Ok(Self::Q8G32 { qs, scales, m, k })
            }
            QuantFormat::Q4G64 => {
                let scales_slice = file
                    .tensor_scales(name)?
                    .with_context(|| format!("missing scales for Q4G64 `{name}`"))?;
                let qs = rt.alloc_device(raw.len())?;
                qs.copy_from_host_bytes(raw)?;
                let scales = rt.alloc_device(std::mem::size_of_val(scales_slice))?;
                scales.copy_from_slice(scales_slice)?;
                Ok(Self::Q4G64 { qs, scales, m, k })
            }
            other => bail!("unsupported linear quant format {other:?} for `{name}`"),
        }
    }

    pub fn matvec(
        &self,
        ops: &Qwen4Kernels,
        stream: &HipStream,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
    ) -> Result<()> {
        match self {
            Self::Bf16 { w, m, k } => ops.gemv_bf16_f32(stream, w, x, y, *m, *k)?,
            Self::Q8G32 { qs, scales, m, k } => {
                ops.gemv_q8g32_f32(stream, qs, scales, x, y, *m, *k)?
            }
            Self::Q4G64 { qs, scales, m, k } => {
                ops.gemv_q4g64_f32(stream, qs, scales, x, y, *m, *k)?
            }
        }
        Ok(())
    }

    /// Batch-2 weight-sharing matrix-vector product: `x: [2, K] -> y: [2, M]`.
    pub fn matvec2(
        &self,
        ops: &Qwen4Kernels,
        stream: &HipStream,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
    ) -> Result<()> {
        match self {
            Self::Bf16 { w, m, k } => ops.gemv2_bf16_f32(stream, w, x, y, *m, *k)?,
            Self::Q8G32 { qs, scales, m, k } => {
                ops.gemv2_q8g32_f32(stream, qs, scales, x, y, *m, *k)?
            }
            Self::Q4G64 { qs, scales, m, k } => {
                ops.gemv2_q4g64_f32(stream, qs, scales, x, y, *m, *k)?
            }
        }
        Ok(())
    }

    /// Batch-B (1..=8) weight-sharing GEMM for fast Prefill: `x: [B, K] -> y: [B, M]`.
    pub fn matvec_batch(
        &self,
        ops: &Qwen4Kernels,
        stream: &HipStream,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        batch: u32,
    ) -> Result<()> {
        match self {
            Self::Bf16 { w, m, k } => ops.gemm_bf16_batch_f32(stream, w, x, y, batch, *m, *k)?,
            Self::Q8G32 { qs, scales, m, k } => {
                ops.gemm_q8g32_batch_f32(stream, qs, scales, x, y, batch, *m, *k)?
            }
            Self::Q4G64 { qs, scales, m, k } => {
                ops.gemm_q4g64_batch_f32(stream, qs, scales, x, y, batch, *m, *k)?
            }
        }
        Ok(())
    }
}

/// GPU-resident 3D MoE experts tensor (`gate_up_proj` + `down_proj`).
pub enum GpuMoeExperts {
    Bf16 {
        gate_up: DeviceBuffer,
        down: DeviceBuffer,
    },
    Q8G32 {
        gu_qs: DeviceBuffer,
        gu_scales: DeviceBuffer,
        dn_qs: DeviceBuffer,
        dn_scales: DeviceBuffer,
    },
    Q4G64 {
        gu_qs: DeviceBuffer,
        gu_scales: DeviceBuffer,
        dn_qs: DeviceBuffer,
        dn_scales: DeviceBuffer,
    },
}

impl GpuMoeExperts {
    pub fn load_from_q4halo(
        rt: &HipRuntime,
        file: &Q4HaloFile,
        gu_name: &str,
        dn_name: &str,
    ) -> Result<Self> {
        let gu_e = file
            .entry(gu_name)
            .with_context(|| format!("missing `{gu_name}`"))?;
        let dn_e = file
            .entry(dn_name)
            .with_context(|| format!("missing `{dn_name}`"))?;
        if gu_e.quant != dn_e.quant {
            bail!(
                "mismatched MoE expert quant formats: {:?} vs {:?}",
                gu_e.quant,
                dn_e.quant
            );
        }
        match gu_e.quant {
            QuantFormat::BF16 => {
                let gu_raw = file.tensor_data(gu_name)?;
                let dn_raw = file.tensor_data(dn_name)?;
                let gate_up = rt.alloc_device(gu_raw.len())?;
                gate_up.copy_from_host_bytes(gu_raw)?;
                let down = rt.alloc_device(dn_raw.len())?;
                down.copy_from_host_bytes(dn_raw)?;
                Ok(Self::Bf16 { gate_up, down })
            }
            QuantFormat::Q8G32 => {
                let gu_raw = file.tensor_data(gu_name)?;
                let gu_sc = file.tensor_scales(gu_name)?.context("missing gu scales")?;
                let dn_raw = file.tensor_data(dn_name)?;
                let dn_sc = file.tensor_scales(dn_name)?.context("missing dn scales")?;

                let gu_qs = rt.alloc_device(gu_raw.len())?;
                gu_qs.copy_from_host_bytes(gu_raw)?;
                let gu_scales = rt.alloc_device(std::mem::size_of_val(gu_sc))?;
                gu_scales.copy_from_slice(gu_sc)?;

                let dn_qs = rt.alloc_device(dn_raw.len())?;
                dn_qs.copy_from_host_bytes(dn_raw)?;
                let dn_scales = rt.alloc_device(std::mem::size_of_val(dn_sc))?;
                dn_scales.copy_from_slice(dn_sc)?;

                Ok(Self::Q8G32 {
                    gu_qs,
                    gu_scales,
                    dn_qs,
                    dn_scales,
                })
            }
            QuantFormat::Q4G64 => {
                let gu_raw = file.tensor_data(gu_name)?;
                let gu_sc = file.tensor_scales(gu_name)?.context("missing gu scales")?;
                let dn_raw = file.tensor_data(dn_name)?;
                let dn_sc = file.tensor_scales(dn_name)?.context("missing dn scales")?;

                let gu_qs = rt.alloc_device(gu_raw.len())?;
                gu_qs.copy_from_host_bytes(gu_raw)?;
                let gu_scales = rt.alloc_device(std::mem::size_of_val(gu_sc))?;
                gu_scales.copy_from_slice(gu_sc)?;

                let dn_qs = rt.alloc_device(dn_raw.len())?;
                dn_qs.copy_from_host_bytes(dn_raw)?;
                let dn_scales = rt.alloc_device(std::mem::size_of_val(dn_sc))?;
                dn_scales.copy_from_slice(dn_sc)?;

                Ok(Self::Q4G64 {
                    gu_qs,
                    gu_scales,
                    dn_qs,
                    dn_scales,
                })
            }
            other => bail!("unsupported MoE expert quant {other:?} (expected BF16, Q8G32, or Q4G64)"),
        }
    }
}

pub(super) fn load_raw_gpu(rt: &HipRuntime, file: &Q4HaloFile, name: &str) -> Result<DeviceBuffer> {
    let raw = file.tensor_data(name)?;
    let buf = rt.alloc_device(raw.len())?;
    buf.copy_from_host_bytes(raw)?;
    Ok(buf)
}

fn load_i64_vec(file: &Q4HaloFile, name: &str) -> Result<Vec<i64>> {
    let raw = file.tensor_data(name)?;
    Ok(raw
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

pub struct GpuHyperConnection {
    pub hc_norm: DeviceBuffer,
    pub down: GpuLinear,
    pub up: GpuLinear,
    pub block_inject: Option<GpuLinear>,
}

impl GpuHyperConnection {
    pub(super) fn load(rt: &HipRuntime, file: &Q4HaloFile, prefix: &str, with_inject: bool) -> Result<Self> {
        let hc_norm = load_raw_gpu(rt, file, &format!("{prefix}.hc_norm.weight"))?;
        let down =
            GpuLinear::load_from_q4halo(rt, file, &format!("{prefix}.input_mix_weight_down.weight"))?;
        let up =
            GpuLinear::load_from_q4halo(rt, file, &format!("{prefix}.input_mix_weight_up.weight"))?;
        let block_inject = if with_inject {
            Some(GpuLinear::load_from_q4halo(
                rt,
                file,
                &format!("{prefix}.block_inject_weight.weight"),
            )?)
        } else {
            None
        };
        Ok(Self {
            hc_norm,
            down,
            up,
            block_inject,
        })
    }
}

pub struct GpuLinearAttnWeights {
    pub in_proj_qkv: GpuLinear,
    pub in_proj_z: GpuLinear,
    pub in_proj_a: GpuLinear,
    pub in_proj_b: GpuLinear,
    pub conv1d: DeviceBuffer,
    pub a_log: DeviceBuffer,
    pub dt_bias: DeviceBuffer,
    pub norm: DeviceBuffer,
    pub out_proj: GpuLinear,
}

pub struct GpuFullAttnWeights {
    pub q_proj: GpuLinear,
    pub k_proj: GpuLinear,
    pub v_proj: GpuLinear,
    pub o_proj: GpuLinear,
    pub q_norm: DeviceBuffer,
    pub k_norm: DeviceBuffer,
}

pub enum GpuAttnWeights {
    Linear {
        pool_idx: usize,
        w: GpuLinearAttnWeights,
    },
    Full {
        pool_idx: usize,
        w: GpuFullAttnWeights,
    },
}

pub struct GpuMoeWeights {
    pub router: GpuLinear,
    pub experts: GpuMoeExperts,
    pub shared_gate: GpuLinear,
    pub shared_up: GpuLinear,
    pub shared_down: GpuLinear,
    pub shared_expert_gate: GpuLinear,
}

pub struct GpuPleLayer {
    pub layer_idx: usize,
    pub key_proj: GpuLinear,
    pub value_proj: GpuLinear,
    pub norm_key: DeviceBuffer,
    pub norm_query: DeviceBuffer,
    pub norm_conv: DeviceBuffer,
    pub conv1d: DeviceBuffer,
    pub conv_state: DeviceBuffer,
    pub conv_backup: DeviceBuffer,
    pub conv_backup1: DeviceBuffer,
    pub multipliers: Vec<i64>,
    pub head_vocab_sizes: Vec<i64>,
    pub head_offsets: Vec<i64>,
    pub ngram_shards: Option<SafetensorsIndex>,
    /// Pre-resolved `(mmap_ptr_addr, byte_len)` for each `shard_{i}` tensor (pinned for lifetime of `ngram_shards`).
    ngram_shard_ptrs: Vec<Option<(usize, usize)>>,
    pub shard_rows: usize,
    pub head_dim: usize,
    pub eos_id: u32,
    /// Last `ngram_size - 1` (= 2) token IDs for streaming decode
    pub token_history: [u32; 2],
    /// Snapshot of `token_history` after token 0 in Batch-2/3 speculative verify
    pub backup_token_history: [u32; 2],
    /// Snapshot of `token_history` after token 1 in Batch-3 speculative verify
    pub backup1_token_history: [u32; 2],
    /// Snapshots of `token_history` after each token `0..6` in Batch-6 speculative verify
    pub backup_token_histories: [[u32; 2]; 6],
}

impl GpuPleLayer {
    pub(super) fn load(
        rt: &HipRuntime,
        file: &Q4HaloFile,
        model_dir: Option<&Path>,
        layer_idx: usize,
        cfg: &Qwen4Config,
    ) -> Result<Self> {
        let p = format!("model.language_model.layers.{layer_idx}.ple");
        let tc = &cfg.text_config;
        let hc_hidden = tc.hc_count * tc.hidden_size;
        let state_len = (tc.ple_conv_kernel_size - 1) * tc.ngram_size;

        let conv_state = rt.alloc_device(hc_hidden * state_len * 4)?;
        conv_state.zero()?;
        let conv_backup = rt.alloc_device(hc_hidden * state_len * 4)?;
        conv_backup.zero()?;
        let conv_backup1 = rt.alloc_device(hc_hidden * state_len * 4)?;
        conv_backup1.zero()?;

        let multipliers = load_i64_vec(file, &format!("{p}.ple_embedding.layer_multipliers"))?;
        let head_vocab_sizes =
            load_i64_vec(file, &format!("{p}.ple_embedding.ngram_heads_vocab_sizes"))?;
        let head_offsets =
            load_i64_vec(file, &format!("{p}.ple_embedding.ngram_heads_offsets"))?;

        let ngram_shards = if let Some(dir) = model_dir {
            let mut idx = SafetensorsIndex::load(dir)?;
            // Only mmap shards that hold ngram_embedding tables
            idx.open_available_shards()?;
            Some(idx)
        } else {
            None
        };

        let shard_rows = 1_250_028usize;
        let max_gid = head_vocab_sizes
            .iter()
            .zip(head_offsets.iter())
            .map(|(&v, &o)| (v + o).max(0) as usize)
            .max()
            .unwrap_or(0);
        let num_shards = max_gid.div_ceil(shard_rows);
        let mut ngram_shard_ptrs = vec![None; num_shards];
        if let Some(ref shards) = ngram_shards {
            for (sid, slot) in ngram_shard_ptrs.iter_mut().enumerate() {
                let tname = format!(
                    "model.language_model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.shard_{sid}.weight"
                );
                if let Ok(bytes) = shards.tensor_bytes(&tname) {
                    *slot = Some((bytes.as_ptr() as usize, bytes.len()));
                }
            }
        }

        let eos_id = tc.eos_token_id.unwrap_or(248_044);

        Ok(Self {
            layer_idx,
            key_proj: GpuLinear::load_from_q4halo(rt, file, &format!("{p}.key_proj.weight"))?,
            value_proj: GpuLinear::load_from_q4halo(rt, file, &format!("{p}.value_proj.weight"))?,
            norm_key: load_raw_gpu(rt, file, &format!("{p}.norm_key.weight"))?,
            norm_query: load_raw_gpu(rt, file, &format!("{p}.norm_query.weight"))?,
            norm_conv: load_raw_gpu(rt, file, &format!("{p}.norm_conv.weight"))?,
            conv1d: load_raw_gpu(rt, file, &format!("{p}.conv1d.weight"))?,
            conv_state,
            conv_backup,
            conv_backup1,
            multipliers,
            head_vocab_sizes,
            head_offsets,
            ngram_shards,
            ngram_shard_ptrs,
            shard_rows,
            head_dim: tc.ple_embed_dim / ((tc.ngram_size - 1) * tc.heads_per_ngram),
            eos_id,
            token_history: [eos_id, eos_id],
            backup_token_history: [eos_id, eos_id],
            backup1_token_history: [eos_id, eos_id],
            backup_token_histories: [[eos_id, eos_id]; 6],
        })
    }

    pub fn reset_on(&mut self, stream: &HipStream) -> Result<()> {
        self.conv_state.zero_on(stream)?;
        self.conv_backup.zero_on(stream)?;
        self.conv_backup1.zero_on(stream)?;
        self.token_history = [self.eos_id, self.eos_id];
        self.backup_token_history = [self.eos_id, self.eos_id];
        self.backup1_token_history = [self.eos_id, self.eos_id];
        self.backup_token_histories = [[self.eos_id, self.eos_id]; 6];
        Ok(())
    }

    pub fn reset(&mut self) -> Result<()> {
        self.conv_state.zero()?;
        self.conv_backup.zero()?;
        self.conv_backup1.zero()?;
        self.token_history = [self.eos_id, self.eos_id];
        self.backup_token_history = [self.eos_id, self.eos_id];
        self.backup1_token_history = [self.eos_id, self.eos_id];
        self.backup_token_histories = [[self.eos_id, self.eos_id]; 6];
        Ok(())
    }

    /// Lookup PLE embeddings for two consecutive tokens (`tok0`, `tok1`), saving `backup_token_history`
    /// right after `tok0` so we can losslessly rollback if `tok1` is rejected.
    pub fn lookup_embedding2_f32(
        &mut self,
        tok0: u32,
        tok1: u32,
        heads_per_ngram: usize,
    ) -> Vec<f32> {
        let mut v0 = self.lookup_embedding_f32(tok0, heads_per_ngram);
        self.backup_token_history = self.token_history;
        let v1 = self.lookup_embedding_f32(tok1, heads_per_ngram);
        v0.extend_from_slice(&v1);
        v0
    }

    /// Lookup PLE embeddings for three consecutive tokens (`tok0`, `tok1`, `tok2`), saving
    /// `backup_token_history` (after tok0) and `backup1_token_history` (after tok1).
    pub fn lookup_embedding3_f32(
        &mut self,
        tok0: u32,
        tok1: u32,
        tok2: u32,
        heads_per_ngram: usize,
    ) -> Vec<f32> {
        let mut out = self.lookup_embedding_f32(tok0, heads_per_ngram);
        self.backup_token_history = self.token_history;
        out.extend_from_slice(&self.lookup_embedding_f32(tok1, heads_per_ngram));
        self.backup1_token_history = self.token_history;
        out.extend_from_slice(&self.lookup_embedding_f32(tok2, heads_per_ngram));
        out
    }

    /// Lookup PLE embeddings for six consecutive tokens (`toks[0..6]`), recording exact
    /// `backup_token_histories[i]` right after `toks[i]` for lossless partial-accept rollback!
    pub fn lookup_embedding6_f32(
        &mut self,
        toks: &[u32; 6],
        heads_per_ngram: usize,
    ) -> Vec<f32> {
        let mut out = Vec::with_capacity(6 * self.head_vocab_sizes.len() * self.head_dim);
        for (i, &tok) in toks.iter().enumerate() {
            out.extend_from_slice(&self.lookup_embedding_f32(tok, heads_per_ngram));
            self.backup_token_histories[i] = self.token_history;
        }
        out
    }

    pub fn restore_from_backup_on(&mut self, stream: &HipStream) -> Result<()> {
        self.conv_state.copy_from_device_on(stream, &self.conv_backup)?;
        self.token_history = self.backup_token_history;
        Ok(())
    }

    pub fn restore_from_backup1_on(&mut self, stream: &HipStream) -> Result<()> {
        self.conv_state.copy_from_device_on(stream, &self.conv_backup1)?;
        self.token_history = self.backup1_token_history;
        Ok(())
    }

    pub fn restore_from_backup(&mut self) -> Result<()> {
        self.conv_state.copy_from_device(&self.conv_backup)?;
        self.token_history = self.backup_token_history;
        Ok(())
    }

    pub fn restore_from_backup1(&mut self) -> Result<()> {
        self.conv_state.copy_from_device(&self.conv_backup1)?;
        self.token_history = self.backup1_token_history;
        Ok(())
    }

    /// CPU zero-copy mmap lookup of 16 x 128 = 2048 BF16 values (~4 KB/token, <10 us).
    pub fn lookup_embedding_f32(&mut self, token_id: u32, heads_per_ngram: usize) -> Vec<f32> {
        let total_dim = self.head_vocab_sizes.len() * self.head_dim;
        let mut out = vec![0.0f32; total_dim];

        // Shifted tokens with EOS boundary truncation (matches `_shift_right_ignore_eos`)
        let t0 = token_id as i64;
        let t1 = if token_id == self.eos_id {
            self.eos_id as i64
        } else {
            self.token_history[1] as i64
        };
        let t2 = if token_id == self.eos_id || self.token_history[1] == self.eos_id {
            self.eos_id as i64
        } else {
            self.token_history[0] as i64
        };

        // Roll history
        self.token_history[0] = self.token_history[1];
        self.token_history[1] = token_id;

        if self.ngram_shards.is_none() {
            return out;
        }

        let m0 = self.multipliers[0];
        let m1 = self.multipliers[1];
        let m2 = self.multipliers[2];

        let mix2 = t0.wrapping_mul(m0) ^ t1.wrapping_mul(m1);
        let mix3 = mix2 ^ t2.wrapping_mul(m2);
        let row_bytes = self.head_dim * 2;

        for (h, (&vsize, &offset)) in self
            .head_vocab_sizes
            .iter()
            .zip(self.head_offsets.iter())
            .enumerate()
        {
            let mixed = if h < heads_per_ngram { mix2 } else { mix3 };
            // Python/PyTorch `torch.remainder` matches Euclidean rem_euclid
            let gid = (mixed.rem_euclid(vsize) + offset) as usize;
            let shard_id = gid / self.shard_rows;
            let local_row = gid % self.shard_rows;
            if let Some((base_addr, byte_len)) = self.ngram_shard_ptrs.get(shard_id).copied().flatten() {
                let start = local_row * row_bytes;
                if start + row_bytes <= byte_len {
                    // SAFETY: `base_addr..base_addr+byte_len` points into an immutable `Mmap` owned by
                    // `self.ngram_shards`, which outlives `&self` and is never mutated after `load()`.
                    let row = unsafe { std::slice::from_raw_parts((base_addr + start) as *const u8, row_bytes) };
                    let dst = &mut out[h * self.head_dim..(h + 1) * self.head_dim];
                    for (i, chunk) in row.chunks_exact(2).enumerate() {
                        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                        dst[i] = f32::from_bits((bits as u32) << 16);
                    }
                }
            }
        }
        out
    }

    /// Batch CPU lookup for Prefill chunks: computes token-history triples sequentially,
    /// then performs BF16->F32 mmap lookups in parallel across up to 8 threads for high NVMe QD.
    pub fn lookup_embedding_batch_f32(
        &mut self,
        tokens: &[u32],
        heads_per_ngram: usize,
    ) -> Vec<f32> {
        let total_dim = self.head_vocab_sizes.len() * self.head_dim;
        let mut out = vec![0.0f32; tokens.len() * total_dim];
        if tokens.is_empty() || self.ngram_shards.is_none() {
            for &tok in tokens {
                self.token_history[0] = self.token_history[1];
                self.token_history[1] = tok;
            }
            return out;
        }

        // 1. Roll history sequentially to produce exact (mix2, mix3) per token
        let m0 = self.multipliers[0];
        let m1 = self.multipliers[1];
        let m2 = self.multipliers[2];
        let mut mixes = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            let t0 = tok as i64;
            let t1 = if tok == self.eos_id {
                self.eos_id as i64
            } else {
                self.token_history[1] as i64
            };
            let t2 = if tok == self.eos_id || self.token_history[1] == self.eos_id {
                self.eos_id as i64
            } else {
                self.token_history[0] as i64
            };
            self.token_history[0] = self.token_history[1];
            self.token_history[1] = tok;
            let mix2 = t0.wrapping_mul(m0) ^ t1.wrapping_mul(m1);
            let mix3 = mix2 ^ t2.wrapping_mul(m2);
            mixes.push((mix2, mix3));
        }

        let head_vocab_sizes = &self.head_vocab_sizes;
        let head_offsets = &self.head_offsets;
        let shard_ptrs = &self.ngram_shard_ptrs;
        let shard_rows = self.shard_rows;
        let head_dim = self.head_dim;
        let row_bytes = head_dim * 2;

        let fill_chunk = |mix_slice: &[(i64, i64)], out_slice: &mut [f32]| {
            for (&(mix2, mix3), tok_dst) in mix_slice.iter().zip(out_slice.chunks_exact_mut(total_dim)) {
                for (h, (&vsize, &offset)) in head_vocab_sizes
                    .iter()
                    .zip(head_offsets.iter())
                    .enumerate()
                {
                    let mixed = if h < heads_per_ngram { mix2 } else { mix3 };
                    let gid = (mixed.rem_euclid(vsize) + offset) as usize;
                    let shard_id = gid / shard_rows;
                    let local_row = gid % shard_rows;
                    if let Some((base_addr, byte_len)) = shard_ptrs.get(shard_id).copied().flatten() {
                        let start = local_row * row_bytes;
                        if start + row_bytes <= byte_len {
                            // SAFETY: `base_addr..base_addr+byte_len` points into an immutable `Mmap` owned by
                            // `self.ngram_shards`, which outlives `&self` and is never mutated after `load()`.
                            let row = unsafe {
                                std::slice::from_raw_parts((base_addr + start) as *const u8, row_bytes)
                            };
                            let dst = &mut tok_dst[h * head_dim..(h + 1) * head_dim];
                            for (i, chunk) in row.chunks_exact(2).enumerate() {
                                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                                dst[i] = f32::from_bits((bits as u32) << 16);
                            }
                        }
                    }
                }
            }
        };

        if tokens.len() < 128 {
            fill_chunk(&mixes, &mut out);
        } else {
            let num_threads = std::thread::available_parallelism()
                .map(|n| n.get().min(8))
                .unwrap_or(4);
            let chunk_toks = tokens.len().div_ceil(num_threads);
            std::thread::scope(|s| {
                for (mix_c, out_c) in mixes
                    .chunks(chunk_toks)
                    .zip(out.chunks_mut(chunk_toks * total_dim))
                {
                    s.spawn(move || fill_chunk(mix_c, out_c));
                }
            });
        }
        out
    }

    /// Sequentially pre-fault all mmap'd PLE N-gram shard pages into the OS page cache
    /// using 4 worker threads to saturate sequential NVMe bandwidth without committing private RAM.
    /// Returns `(total_bytes, shard_count, elapsed_seconds)`.
    pub fn warmup_ngram_cache(&self) -> (usize, usize, f64) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let t0 = std::time::Instant::now();
        if self.ngram_shards.is_none() {
            return (0, 0, 0.0);
        }
        let active: Vec<(usize, usize)> = self
            .ngram_shard_ptrs
            .iter()
            .filter_map(|&opt| opt)
            .collect();
        if active.is_empty() {
            return (0, 0, 0.0);
        }
        let total_bytes: usize = active.iter().map(|&(_, len)| len).sum();
        let shard_count = active.len();
        let next_idx = AtomicUsize::new(0);
        let workers = std::thread::available_parallelism()
            .map(|n| n.get().min(4))
            .unwrap_or(4)
            .min(shard_count);

        std::thread::scope(|s| {
            for _ in 0..workers {
                let active_ref = &active;
                let idx_ref = &next_idx;
                s.spawn(move || {
                    let mut acc: u64 = 0;
                    loop {
                        let i = idx_ref.fetch_add(1, Ordering::Relaxed);
                        if i >= active_ref.len() {
                            break;
                        }
                        let (base_addr, byte_len) = active_ref[i];
                        // SAFETY: immutable mmap owned by `self.ngram_shards` for the lifetime of `&self`.
                        let bytes = unsafe {
                            std::slice::from_raw_parts(base_addr as *const u8, byte_len)
                        };
                        let mut off = 0usize;
                        while off < bytes.len() {
                            acc = acc.wrapping_add(bytes[off] as u64);
                            off += 4096;
                        }
                    }
                    std::hint::black_box(acc);
                });
            }
        });
        (total_bytes, shard_count, t0.elapsed().as_secs_f64())
    }
}

pub struct GpuMtpHead {
    pub pre_fc_norm_embed: DeviceBuffer,  // [2048] BF16
    pub pre_fc_norm_hidden: DeviceBuffer, // [8192] BF16
    pub fc_embedding: GpuLinear,          // [2048, 2048]
    pub fc_hidden: GpuLinear,             // [2048, 2048]
    pub attn_hc: GpuHyperConnection,
    pub attn: GpuFullAttnWeights,
    pub mlp_hc: GpuHyperConnection,
    pub mlp: GpuMoeWeights,
    pub final_hc_mixer: GpuHyperConnection,
    pub draft_lm_head: Option<GpuLinear>,
    pub k_cache: DeviceBuffer,
    pub v_cache: DeviceBuffer,
    pub k_scales: Option<DeviceBuffer>,
    pub v_scales: Option<DeviceBuffer>,
    pub quant_mode: KvQuantMode,
    pub embed_norm_buf: DeviceBuffer,     // [2048]
    pub embed_proj_buf: DeviceBuffer,     // [2048]
    pub hidden_norm_buf: DeviceBuffer,    // [8192]
    pub mtp_streams: DeviceBuffer,        // [8192]
    pub mtp_chain_in: DeviceBuffer,       // [8192] input for chained K=2 MTP draft
    pub mtp_graph: Option<HipGraphExec>,
    pub mtp_chain_graph: Option<HipGraphExec>,
    pub mtp_kv_only_graph: Option<HipGraphExec>,
    pub seq_pos: usize,
}

impl GpuMtpHead {
    pub(super) fn try_load(
        rt: &HipRuntime,
        file: &Q4HaloFile,
        cfg: &Qwen4Config,
        max_seq_len: usize,
        quant_mode: KvQuantMode,
    ) -> Result<Option<Self>> {
        if file.entry("mtp.fc_embedding.weight").is_none() {
            return Ok(None);
        }
        // GPU-fused MTP requires Q4_G64 fc_hidden and BF16/Q4_G64 experts; gracefully disable MTP
        // for profiles (like legacy q4-moe-fast) where MTP tensors were packed as Q8_G32.
        let mtp_fc_ok = file
            .entry("mtp.fc_hidden.weight")
            .is_some_and(|e| e.quant == QuantFormat::Q4G64);
        let mtp_exp_ok = file
            .entry("mtp.layers.0.mlp.experts.gate_up_proj")
            .is_some_and(|e| matches!(e.quant, QuantFormat::BF16 | QuantFormat::Q8G32 | QuantFormat::Q4G64));
        if !mtp_fc_ok || !mtp_exp_ok {
            return Ok(None);
        }
        let tc = &cfg.text_config;
        let kv_bytes = max_seq_len * tc.num_key_value_heads * quant_mode.data_bytes_per_head(tc.head_dim);
        let scale_bytes = max_seq_len * tc.num_key_value_heads * quant_mode.scale_bytes_per_head(tc.head_dim);
        let hc_hidden = tc.hc_count * tc.hidden_size;

        let lp = "mtp.layers.0";
        let ap = format!("{lp}.self_attn");
        let mp = format!("{lp}.mlp");

        Ok(Some(Self {
            pre_fc_norm_embed: load_raw_gpu(rt, file, "mtp.pre_fc_norm_embedding.weight")?,
            pre_fc_norm_hidden: load_raw_gpu(rt, file, "mtp.pre_fc_norm_hidden.weight")?,
            fc_embedding: GpuLinear::load_from_q4halo(rt, file, "mtp.fc_embedding.weight")?,
            fc_hidden: GpuLinear::load_from_q4halo(rt, file, "mtp.fc_hidden.weight")?,
            attn_hc: GpuHyperConnection::load(rt, file, &format!("{lp}.attn_hyper_connection"), true)?,
            attn: GpuFullAttnWeights {
                q_proj: GpuLinear::load_from_q4halo(rt, file, &format!("{ap}.q_proj.weight"))?,
                k_proj: GpuLinear::load_from_q4halo(rt, file, &format!("{ap}.k_proj.weight"))?,
                v_proj: GpuLinear::load_from_q4halo(rt, file, &format!("{ap}.v_proj.weight"))?,
                o_proj: GpuLinear::load_from_q4halo(rt, file, &format!("{ap}.o_proj.weight"))?,
                q_norm: load_raw_gpu(rt, file, &format!("{ap}.q_norm.weight"))?,
                k_norm: load_raw_gpu(rt, file, &format!("{ap}.k_norm.weight"))?,
            },
            mlp_hc: GpuHyperConnection::load(rt, file, &format!("{lp}.mlp_hyper_connection"), true)?,
            mlp: GpuMoeWeights {
                router: GpuLinear::load_from_q4halo(rt, file, &format!("{mp}.gate.weight"))?,
                experts: GpuMoeExperts::load_from_q4halo(
                    rt,
                    file,
                    &format!("{mp}.experts.gate_up_proj"),
                    &format!("{mp}.experts.down_proj"),
                )?,
                shared_gate: GpuLinear::load_from_q4halo(
                    rt,
                    file,
                    &format!("{mp}.shared_expert.gate_proj.weight"),
                )?,
                shared_up: GpuLinear::load_from_q4halo(
                    rt,
                    file,
                    &format!("{mp}.shared_expert.up_proj.weight"),
                )?,
                shared_down: GpuLinear::load_from_q4halo(
                    rt,
                    file,
                    &format!("{mp}.shared_expert.down_proj.weight"),
                )?,
                shared_expert_gate: GpuLinear::load_from_q4halo(
                    rt,
                    file,
                    &format!("{mp}.shared_expert_gate.weight"),
                )?,
            },
            final_hc_mixer: GpuHyperConnection::load(rt, file, "mtp.hyper_connection_mixer", false)?,
            draft_lm_head: if file.entry("mtp.lm_head.weight").is_some() {
                Some(GpuLinear::load_from_q4halo(rt, file, "mtp.lm_head.weight")?)
            } else {
                None
            },
            k_cache: rt.alloc_device(kv_bytes)?,
            v_cache: rt.alloc_device(kv_bytes)?,
            k_scales: if scale_bytes > 0 { Some(rt.alloc_device(scale_bytes)?) } else { None },
            v_scales: if scale_bytes > 0 { Some(rt.alloc_device(scale_bytes)?) } else { None },
            quant_mode,
            embed_norm_buf: rt.alloc_device(tc.hidden_size * 4)?,
            embed_proj_buf: rt.alloc_device(tc.hidden_size * 4)?,
            hidden_norm_buf: rt.alloc_device(hc_hidden * 4)?,
            mtp_streams: rt.alloc_device(hc_hidden * 4)?,
            mtp_chain_in: rt.alloc_device(hc_hidden * 4)?,
            mtp_graph: None,
            mtp_chain_graph: None,
            mtp_kv_only_graph: None,
            seq_pos: 0,
        }))
    }
}

pub struct GpuDecoderLayer {
    pub attn_hc: GpuHyperConnection,
    pub attn: GpuAttnWeights,
    pub mlp_hc: GpuHyperConnection,
    pub mlp: GpuMoeWeights,
    pub ple: Option<GpuPleLayer>,
}

pub(super) const PREFILL_MAX_B: usize = 2048;

/// Reusable Batch-2048 scratchpad for Native W4A8 INT8 WMMA Prefill (~2.0 GB VRAM).
pub(super) struct PrefillBatchScratch {
    pub(super) token_ids: DeviceBuffer,
    pub(super) pos_t: DeviceBuffer,
    pub(super) pos_h: DeviceBuffer,
    pub(super) pos_w: DeviceBuffer,
    pub(super) hc_streams: DeviceBuffer,
    pub(super) hc_normed: DeviceBuffer,
    pub(super) hc_lowrank: DeviceBuffer,
    pub(super) hc_inj_logits: DeviceBuffer,
    pub(super) hc_up_logits: DeviceBuffer,
    pub(super) block_in: DeviceBuffer,
    pub(super) block_out: DeviceBuffer,
    pub(super) lin_qkv: DeviceBuffer,
    pub(super) lin_conv_out: DeviceBuffer,
    pub(super) lin_z: DeviceBuffer,
    pub(super) lin_a: DeviceBuffer,
    pub(super) lin_b: DeviceBuffer,
    pub(super) lin_decay: DeviceBuffer,
    pub(super) lin_beta: DeviceBuffer,
    pub(super) lin_norm_out: DeviceBuffer,
    pub(super) full_q_and_gate: DeviceBuffer,
    pub(super) full_q: DeviceBuffer,
    pub(super) full_gate: DeviceBuffer,
    pub(super) full_k: DeviceBuffer,
    pub(super) full_v: DeviceBuffer,
    pub(super) full_attn_out: DeviceBuffer,
    pub(super) router_logits: DeviceBuffer,
    pub(super) topk_indices: DeviceBuffer,
    pub(super) topk_weights: DeviceBuffer,
    pub(super) moe_inter: DeviceBuffer,
    pub(super) moe_exp_counts: DeviceBuffer,
    pub(super) moe_exp_tokens: DeviceBuffer,
    pub(super) moe_exp_slots: DeviceBuffer,
    pub(super) moe_exp_weights: DeviceBuffer,
    pub(super) dedup_mask: DeviceBuffer,
    pub(super) shared_act_buf: DeviceBuffer,
    pub(super) shared_up_buf: DeviceBuffer,
    pub(super) shared_down_buf: DeviceBuffer,
    pub(super) shared_scalar: DeviceBuffer,
    pub(super) ple_embed: DeviceBuffer,
    pub(super) ple_key: DeviceBuffer,
    pub(super) ple_key_norm: DeviceBuffer,
    pub(super) ple_query_norm: DeviceBuffer,
    pub(super) ple_val: DeviceBuffer,
    pub(super) ple_gated: DeviceBuffer,
    pub(super) ple_gated_norm: DeviceBuffer,
    pub(super) ple_conv_out: DeviceBuffer,
    pub(super) x_bf16_scratch: DeviceBuffer,
    pub(super) x_i8_scratch: DeviceBuffer,
    pub(super) x_i8_scales: DeviceBuffer,
    pub(super) moe_inter_i8: DeviceBuffer,
    pub(super) moe_inter_scales: DeviceBuffer,
    pub(super) splitkv_prefill_o: DeviceBuffer,
    pub(super) splitkv_prefill_m: DeviceBuffer,
    pub(super) splitkv_prefill_l: DeviceBuffer,
}

/// Split-KV 增量 Prefill 共享暂存容量：`batch * num_splits <= 1024`（仅占 ~16.1 MB VRAM）。
pub(super) const SPLITKV_PREFILL_MAX_TOKEN_SPLITS: u32 = 1024;

impl PrefillBatchScratch {
    pub(super) fn allocate(rt: &HipRuntime, cfg: &Qwen4Config) -> Result<Self> {
        let tc = &cfg.text_config;
        let b = PREFILL_MAX_B;
        let hc_hidden = tc.hc_count * tc.hidden_size;
        let q_dim = tc.num_attention_heads * tc.head_dim;
        let kv_dim = tc.num_key_value_heads * tc.head_dim;
        let val_dim = tc.linear_num_value_heads * tc.linear_value_head_dim;
        let conv_channels =
            tc.linear_num_key_heads * tc.linear_key_head_dim * 2 + val_dim;
        Ok(Self {
            token_ids: rt.alloc_device(b * 4)?,
            pos_t: rt.alloc_device(b * 4)?,
            pos_h: rt.alloc_device(b * 4)?,
            pos_w: rt.alloc_device(b * 4)?,
            hc_streams: rt.alloc_device(b * hc_hidden * 4)?,
            hc_normed: rt.alloc_device(b * hc_hidden * 4)?,
            hc_lowrank: rt.alloc_device(b * tc.hc_lowrank * 4)?,
            hc_inj_logits: rt.alloc_device(b * tc.hc_count * 4)?,
            hc_up_logits: rt.alloc_device(b * hc_hidden * 4)?,
            block_in: rt.alloc_device(b * tc.hidden_size * 4)?,
            block_out: rt.alloc_device(b * tc.hidden_size * 4)?,
            lin_qkv: rt.alloc_device(b * conv_channels * 4)?,
            lin_conv_out: rt.alloc_device(b * conv_channels * 4)?,
            lin_z: rt.alloc_device(b * val_dim * 4)?,
            lin_a: rt.alloc_device(b * tc.linear_num_value_heads * 4)?,
            lin_b: rt.alloc_device(b * tc.linear_num_value_heads * 4)?,
            lin_decay: rt.alloc_device(b * tc.linear_num_value_heads * 4)?,
            lin_beta: rt.alloc_device(b * tc.linear_num_value_heads * 4)?,
            lin_norm_out: rt.alloc_device(b * val_dim * 4)?,
            full_q_and_gate: rt.alloc_device(b * q_dim * 2 * 4)?,
            full_q: rt.alloc_device(b * q_dim * 4)?,
            full_gate: rt.alloc_device(b * q_dim * 4)?,
            full_k: rt.alloc_device(b * kv_dim * 4)?,
            full_v: rt.alloc_device(b * kv_dim * 4)?,
            full_attn_out: rt.alloc_device(b * q_dim * 4)?,
            router_logits: rt.alloc_device(b * tc.num_experts * 4)?,
            topk_indices: rt.alloc_device(b * tc.num_experts_per_tok * 4)?,
            topk_weights: rt.alloc_device(b * tc.num_experts_per_tok * 4)?,
            moe_inter: rt.alloc_device(b * tc.num_experts_per_tok * tc.moe_intermediate_size * 4)?,
            moe_exp_counts: rt.alloc_device(tc.num_experts * 4)?,
            moe_exp_tokens: rt.alloc_device(tc.num_experts * b * 4)?,
            moe_exp_slots: rt.alloc_device(tc.num_experts * b * 4)?,
            moe_exp_weights: rt.alloc_device(tc.num_experts * b * 4)?,
            dedup_mask: rt.alloc_device(256)?,
            shared_act_buf: rt.alloc_device(b * tc.shared_expert_intermediate_size * 4)?,
            shared_up_buf: rt.alloc_device(b * tc.shared_expert_intermediate_size * 4)?,
            shared_down_buf: rt.alloc_device(b * tc.hidden_size * 4)?,
            shared_scalar: rt.alloc_device(b * 4)?,
            ple_embed: rt.alloc_device(b * tc.ple_embed_dim * 4)?,
            ple_key: rt.alloc_device(b * hc_hidden * 4)?,
            ple_key_norm: rt.alloc_device(b * hc_hidden * 4)?,
            ple_query_norm: rt.alloc_device(b * hc_hidden * 4)?,
            ple_val: rt.alloc_device(b * tc.hidden_size * 4)?,
            ple_gated: rt.alloc_device(b * hc_hidden * 4)?,
            ple_gated_norm: rt.alloc_device(b * hc_hidden * 4)?,
            ple_conv_out: rt.alloc_device(b * hc_hidden * 4)?,
            x_bf16_scratch: rt.alloc_device(b * hc_hidden * 2)?,
            x_i8_scratch: rt.alloc_device(b * hc_hidden)?,
            x_i8_scales: rt.alloc_device(b * tc.hc_count * 4)?,
            moe_inter_i8: rt.alloc_device(b * tc.num_experts_per_tok * tc.moe_intermediate_size)?,
            moe_inter_scales: rt.alloc_device(b * tc.num_experts_per_tok * 4)?,
            splitkv_prefill_o: rt
                .alloc_device(SPLITKV_PREFILL_MAX_TOKEN_SPLITS as usize * q_dim * 4)?,
            splitkv_prefill_m: rt.alloc_device(
                SPLITKV_PREFILL_MAX_TOKEN_SPLITS as usize * tc.num_attention_heads * 4,
            )?,
            splitkv_prefill_l: rt.alloc_device(
                SPLITKV_PREFILL_MAX_TOKEN_SPLITS as usize * tc.num_attention_heads * 4,
            )?,
        })
    }
}
