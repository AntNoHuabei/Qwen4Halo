use std::path::Path;

use anyhow::{Context, Result, bail};
use qwen4_core::{FullAttentionKvCache, LinearAttentionStatePool, Qwen4Kernels};
use qwen4_hip::{DeviceBuffer, HipGraphExec, HipRuntime, HipStream};
use qwen4_weights::{LayerType, Q4HaloFile, QuantFormat, Qwen4Config, SafetensorsIndex};

use crate::vision::Qwen4VisionEncoder;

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
            other => bail!("unsupported MoE expert quant {other:?} (expected BF16 or Q4G64)"),
        }
    }
}

fn load_raw_gpu(rt: &HipRuntime, file: &Q4HaloFile, name: &str) -> Result<DeviceBuffer> {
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
    fn load(rt: &HipRuntime, file: &Q4HaloFile, prefix: &str, with_inject: bool) -> Result<Self> {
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
    pub shard_rows: usize,
    pub head_dim: usize,
    pub eos_id: u32,
    /// Last `ngram_size - 1` (= 2) token IDs for streaming decode
    pub token_history: [u32; 2],
    /// Snapshot of `token_history` after token 0 in Batch-2/3 speculative verify
    pub backup_token_history: [u32; 2],
    /// Snapshot of `token_history` after token 1 in Batch-3 speculative verify
    pub backup1_token_history: [u32; 2],
}

impl GpuPleLayer {
    fn load(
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
            shard_rows: 1_250_028,
            head_dim: tc.ple_embed_dim / ((tc.ngram_size - 1) * tc.heads_per_ngram),
            eos_id,
            token_history: [eos_id, eos_id],
            backup_token_history: [eos_id, eos_id],
            backup1_token_history: [eos_id, eos_id],
        })
    }

    pub fn reset(&mut self) -> Result<()> {
        self.conv_state.zero()?;
        self.conv_backup.zero()?;
        self.conv_backup1.zero()?;
        self.token_history = [self.eos_id, self.eos_id];
        self.backup_token_history = [self.eos_id, self.eos_id];
        self.backup1_token_history = [self.eos_id, self.eos_id];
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

        let Some(ref shards) = self.ngram_shards else {
            return out;
        };

        let m0 = self.multipliers[0];
        let m1 = self.multipliers[1];
        let m2 = self.multipliers[2];

        let mix2 = t0.wrapping_mul(m0) ^ t1.wrapping_mul(m1);
        let mix3 = mix2 ^ t2.wrapping_mul(m2);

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
            let tname = format!(
                "model.language_model.layers.{}.ple.ple_embedding.ngram_embedding.shard_{}.weight",
                self.layer_idx, shard_id
            );
            if let Ok(bytes) = shards.tensor_bytes(&tname) {
                let row_bytes = self.head_dim * 2;
                let start = local_row * row_bytes;
                if start + row_bytes <= bytes.len() {
                    let row = &bytes[start..start + row_bytes];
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
    pub k_cache: DeviceBuffer,
    pub v_cache: DeviceBuffer,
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
    fn try_load(
        rt: &HipRuntime,
        file: &Q4HaloFile,
        cfg: &Qwen4Config,
        max_seq_len: usize,
    ) -> Result<Option<Self>> {
        if file.entry("mtp.fc_embedding.weight").is_none() {
            return Ok(None);
        }
        let tc = &cfg.text_config;
        let kv_bytes = max_seq_len * tc.num_key_value_heads * tc.head_dim * 2;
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
            k_cache: rt.alloc_device(kv_bytes)?,
            v_cache: rt.alloc_device(kv_bytes)?,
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

const PREFILL_MAX_B: usize = 2048;

/// Reusable Batch-2048 scratchpad for Native W4A8 INT8 WMMA Prefill (~2.0 GB VRAM).
struct PrefillBatchScratch {
    token_ids: DeviceBuffer,
    pos_t: DeviceBuffer,
    pos_h: DeviceBuffer,
    pos_w: DeviceBuffer,
    hc_streams: DeviceBuffer,
    hc_normed: DeviceBuffer,
    hc_lowrank: DeviceBuffer,
    hc_inj_logits: DeviceBuffer,
    hc_up_logits: DeviceBuffer,
    block_in: DeviceBuffer,
    block_out: DeviceBuffer,
    lin_qkv: DeviceBuffer,
    lin_conv_out: DeviceBuffer,
    lin_z: DeviceBuffer,
    lin_a: DeviceBuffer,
    lin_b: DeviceBuffer,
    lin_decay: DeviceBuffer,
    lin_beta: DeviceBuffer,
    lin_norm_out: DeviceBuffer,
    full_q_and_gate: DeviceBuffer,
    full_q: DeviceBuffer,
    full_gate: DeviceBuffer,
    full_k: DeviceBuffer,
    full_v: DeviceBuffer,
    full_attn_out: DeviceBuffer,
    router_logits: DeviceBuffer,
    topk_indices: DeviceBuffer,
    topk_weights: DeviceBuffer,
    moe_inter: DeviceBuffer,
    moe_exp_counts: DeviceBuffer,
    moe_exp_tokens: DeviceBuffer,
    moe_exp_slots: DeviceBuffer,
    moe_exp_weights: DeviceBuffer,
    shared_act_buf: DeviceBuffer,
    shared_up_buf: DeviceBuffer,
    shared_down_buf: DeviceBuffer,
    shared_scalar: DeviceBuffer,
    ple_embed: DeviceBuffer,
    ple_key: DeviceBuffer,
    ple_key_norm: DeviceBuffer,
    ple_query_norm: DeviceBuffer,
    ple_val: DeviceBuffer,
    ple_gated: DeviceBuffer,
    ple_gated_norm: DeviceBuffer,
    ple_conv_out: DeviceBuffer,
    x_bf16_scratch: DeviceBuffer,
    x_i8_scratch: DeviceBuffer,
    x_i8_scales: DeviceBuffer,
    moe_inter_i8: DeviceBuffer,
    moe_inter_scales: DeviceBuffer,
}

impl PrefillBatchScratch {
    fn allocate(rt: &HipRuntime, cfg: &Qwen4Config) -> Result<Self> {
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
        })
    }
}

/// Complete GPU-resident Qwen4-35B-A3B inference engine.
pub struct Qwen4Model {
    pub config: Qwen4Config,
    pub rt: HipRuntime,
    pub stream: HipStream,
    pub ops: Qwen4Kernels,

    pub embed_tokens: DeviceBuffer,
    pub layers: Vec<GpuDecoderLayer>,
    pub final_hc_mixer: GpuHyperConnection,
    pub lm_head: GpuLinear,
    pub mtp: Option<GpuMtpHead>,
    pub vision: Option<Qwen4VisionEncoder>,

    pub kv_cache: FullAttentionKvCache,
    pub linear_states: LinearAttentionStatePool,

    // Reusable decode scratchpad buffers (zero per-token allocations)
    token_id_dev: DeviceBuffer,
    pos_dev: DeviceBuffer,
    rope_pos_t_dev: DeviceBuffer,
    rope_pos_h_dev: DeviceBuffer,
    rope_pos_w_dev: DeviceBuffer,
    rope_pos2_dev: DeviceBuffer,
    hc_streams: DeviceBuffer,      // [4, 2048]
    hc_normed: DeviceBuffer,       // [4, 2048]
    hc_lowrank: DeviceBuffer,      // [256]
    hc_up_logits: DeviceBuffer,    // [4, 2048]
    hc_inj_logits: DeviceBuffer,   // [4]
    block_in: DeviceBuffer,        // [2048]
    block_out: DeviceBuffer,       // [2048]
    // Linear attention scratch
    lin_qkv: DeviceBuffer,         // [8192]
    lin_conv_out: DeviceBuffer,    // [8192]
    lin_z: DeviceBuffer,           // [4096]
    lin_a: DeviceBuffer,           // [32]
    lin_b: DeviceBuffer,           // [32]
    lin_decay: DeviceBuffer,       // [32]
    lin_beta: DeviceBuffer,        // [32]
    lin_attn_out: DeviceBuffer,    // [4096]
    lin_norm_out: DeviceBuffer,    // [4096]
    // Full attention scratch
    full_q_and_gate: DeviceBuffer, // [8192]
    full_q: DeviceBuffer,          // [4096]
    full_gate: DeviceBuffer,       // [4096]
    full_k: DeviceBuffer,          // [512]
    full_v: DeviceBuffer,          // [512]
    full_attn_out: DeviceBuffer,   // [4096]
    // MoE scratch
    router_logits: DeviceBuffer,   // [256]
    topk_indices: DeviceBuffer,    // [8] i32
    topk_weights: DeviceBuffer,    // [8] f32
    moe_inter: DeviceBuffer,       // [8, 512]
    shared_gate_buf: DeviceBuffer, // [512]
    shared_up_buf: DeviceBuffer,   // [512]
    shared_act_buf: DeviceBuffer,  // [512]
    shared_out_buf: DeviceBuffer,  // [2048]
    shared_scalar: DeviceBuffer,   // [1]
    // PLE scratch
    ple_embed: DeviceBuffer,       // [2048]
    ple_key: DeviceBuffer,         // [8192]
    ple_key_norm: DeviceBuffer,    // [8192]
    ple_query_norm: DeviceBuffer,  // [8192]
    ple_val: DeviceBuffer,         // [2048]
    ple_gated: DeviceBuffer,       // [8192]
    ple_gated_norm: DeviceBuffer,  // [8192]
    ple_conv_out: DeviceBuffer,    // [8192]
    // Output logits & GPU argmax slot
    logits_dev: DeviceBuffer,      // [248320]
    argmax_out_dev: DeviceBuffer,  // [1] u32
    /// Captured full-model decode HIP Graph (40 layers + LM Head + Argmax in 1 launch!)
    decode_graph: Option<HipGraphExec>,

    // Batch-2 Speculative Verify scratchpad buffers (~4 MB total)
    token_ids2_dev: DeviceBuffer,      // [2] u32
    pos2_dev: DeviceBuffer,            // [2] i32
    hc_streams2: DeviceBuffer,         // [2, 4, 2048]
    hc_normed2: DeviceBuffer,          // [2, 4, 2048]
    hc_lowrank2: DeviceBuffer,         // [2, 256]
    hc_up_logits2: DeviceBuffer,       // [2, 4, 2048]
    hc_inj_logits2: DeviceBuffer,      // [2, 4]
    block_in2: DeviceBuffer,           // [2, 2048]
    block_out2: DeviceBuffer,          // [2, 2048]
    lin_qkv2: DeviceBuffer,            // [2, 8192]
    lin_conv_out2: DeviceBuffer,       // [2, 8192]
    lin_z2: DeviceBuffer,              // [2, 4096]
    lin_a2: DeviceBuffer,              // [2, 32]
    lin_b2: DeviceBuffer,              // [2, 32]
    lin_decay2: DeviceBuffer,          // [2, 32]
    lin_beta2: DeviceBuffer,           // [2, 32]
    lin_attn_out2: DeviceBuffer,       // [2, 4096]
    lin_norm_out2: DeviceBuffer,       // [2, 4096]
    full_q_and_gate2: DeviceBuffer,    // [2, 8192]
    full_q2: DeviceBuffer,             // [2, 4096]
    full_gate2: DeviceBuffer,          // [2, 4096]
    full_k2: DeviceBuffer,             // [2, 512]
    full_v2: DeviceBuffer,             // [2, 512]
    full_attn_out2: DeviceBuffer,      // [2, 4096]
    router_logits2: DeviceBuffer,      // [2, 256]
    topk_indices2: DeviceBuffer,       // [2, 8] i32
    topk_weights2: DeviceBuffer,       // [2, 8] f32
    moe_inter2: DeviceBuffer,          // [2, 8, 512]
    shared_act_buf2: DeviceBuffer,     // [2, 512]
    shared_scalar2: DeviceBuffer,      // [2]
    ple_embed2: DeviceBuffer,          // [2, 2048]
    ple_key2: DeviceBuffer,            // [2, 8192]
    ple_key_norm2: DeviceBuffer,       // [2, 8192]
    ple_query_norm2: DeviceBuffer,     // [2, 8192]
    ple_val2: DeviceBuffer,            // [2, 2048]
    ple_gated2: DeviceBuffer,          // [2, 8192]
    ple_gated_norm2: DeviceBuffer,     // [2, 8192]
    ple_conv_out2: DeviceBuffer,       // [2, 8192]
    logits2_dev: DeviceBuffer,         // [2, 248320]
    argmax2_out_dev: DeviceBuffer,     // [2] u32
    /// Captured full-model Batch-2 Verify HIP Graph (40 layers + LM Head + Argmax2 in 1 launch!)
    verify2_graph: Option<HipGraphExec>,
    /// Captured full-model Batch-3 Verify HIP Graph for Multi-Step MTP K=2 (reuses `prefill_scratch`)
    verify3_graph: Option<HipGraphExec>,
    logits3_dev: DeviceBuffer,
    argmax3_out_dev: DeviceBuffer,
    pos3_dev: DeviceBuffer,
    prefill_scratch: PrefillBatchScratch,
    pub seq_pos: usize,
    /// M-RoPE position offset (`next_3d_pos - seq_pos`) accumulated after multimodal vision tokens.
    pub rope_pos_delta: i32,
}

impl Qwen4Model {
    pub fn load_q4halo(
        q4halo_path: impl AsRef<Path>,
        model_dir: impl AsRef<Path>,
        max_seq_len: usize,
    ) -> Result<Self> {
        let model_dir = model_dir.as_ref();
        let config = Qwen4Config::from_model_dir(model_dir)?;
        let tc = &config.text_config;

        let rt = HipRuntime::init(0)?;
        let stream = rt.create_stream()?;
        let ops = Qwen4Kernels::load(&rt)?;
        let file = Q4HaloFile::open(q4halo_path.as_ref())?;
        file.prefetch_parallel();

        let embed_tokens = load_raw_gpu(&rt, &file, "model.language_model.embed_tokens.weight")?;
        let final_hc_mixer =
            GpuHyperConnection::load(&rt, &file, "model.language_model.hyper_connection_mixer", false)?;
        let lm_head = GpuLinear::load_from_q4halo(&rt, &file, "lm_head.weight")?;
        let mtp = GpuMtpHead::try_load(&rt, &file, &config, max_seq_len)?;

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        let mut linear_idx = 0usize;
        let mut full_idx = 0usize;

        for layer_idx in 0..tc.num_hidden_layers {
            let lp = format!("model.language_model.layers.{layer_idx}");
            let attn_hc =
                GpuHyperConnection::load(&rt, &file, &format!("{lp}.attn_hyper_connection"), true)?;
            let mlp_hc =
                GpuHyperConnection::load(&rt, &file, &format!("{lp}.mlp_hyper_connection"), true)?;

            let attn = match tc.layer_types[layer_idx] {
                LayerType::LinearAttention => {
                    let p = format!("{lp}.linear_attn");
                    let w = GpuLinearAttnWeights {
                        in_proj_qkv: GpuLinear::load_from_q4halo(
                            &rt,
                            &file,
                            &format!("{p}.in_proj_qkv.weight"),
                        )?,
                        in_proj_z: GpuLinear::load_from_q4halo(
                            &rt,
                            &file,
                            &format!("{p}.in_proj_z.weight"),
                        )?,
                        in_proj_a: GpuLinear::load_from_q4halo(
                            &rt,
                            &file,
                            &format!("{p}.in_proj_a.weight"),
                        )?,
                        in_proj_b: GpuLinear::load_from_q4halo(
                            &rt,
                            &file,
                            &format!("{p}.in_proj_b.weight"),
                        )?,
                        conv1d: load_raw_gpu(&rt, &file, &format!("{p}.conv1d.weight"))?,
                        a_log: load_raw_gpu(&rt, &file, &format!("{p}.A_log"))?,
                        dt_bias: load_raw_gpu(&rt, &file, &format!("{p}.dt_bias"))?,
                        norm: load_raw_gpu(&rt, &file, &format!("{p}.norm.weight"))?,
                        out_proj: GpuLinear::load_from_q4halo(
                            &rt,
                            &file,
                            &format!("{p}.out_proj.weight"),
                        )?,
                    };
                    let idx = linear_idx;
                    linear_idx += 1;
                    GpuAttnWeights::Linear { pool_idx: idx, w }
                }
                LayerType::FullAttention => {
                    let p = format!("{lp}.self_attn");
                    let w = GpuFullAttnWeights {
                        q_proj: GpuLinear::load_from_q4halo(
                            &rt,
                            &file,
                            &format!("{p}.q_proj.weight"),
                        )?,
                        k_proj: GpuLinear::load_from_q4halo(
                            &rt,
                            &file,
                            &format!("{p}.k_proj.weight"),
                        )?,
                        v_proj: GpuLinear::load_from_q4halo(
                            &rt,
                            &file,
                            &format!("{p}.v_proj.weight"),
                        )?,
                        o_proj: GpuLinear::load_from_q4halo(
                            &rt,
                            &file,
                            &format!("{p}.o_proj.weight"),
                        )?,
                        q_norm: load_raw_gpu(&rt, &file, &format!("{p}.q_norm.weight"))?,
                        k_norm: load_raw_gpu(&rt, &file, &format!("{p}.k_norm.weight"))?,
                    };
                    let idx = full_idx;
                    full_idx += 1;
                    GpuAttnWeights::Full { pool_idx: idx, w }
                }
            };

            let mp = format!("{lp}.mlp");
            let mlp = GpuMoeWeights {
                router: GpuLinear::load_from_q4halo(&rt, &file, &format!("{mp}.gate.weight"))?,
                experts: GpuMoeExperts::load_from_q4halo(
                    &rt,
                    &file,
                    &format!("{mp}.experts.gate_up_proj"),
                    &format!("{mp}.experts.down_proj"),
                )?,
                shared_gate: GpuLinear::load_from_q4halo(
                    &rt,
                    &file,
                    &format!("{mp}.shared_expert.gate_proj.weight"),
                )?,
                shared_up: GpuLinear::load_from_q4halo(
                    &rt,
                    &file,
                    &format!("{mp}.shared_expert.up_proj.weight"),
                )?,
                shared_down: GpuLinear::load_from_q4halo(
                    &rt,
                    &file,
                    &format!("{mp}.shared_expert.down_proj.weight"),
                )?,
                shared_expert_gate: GpuLinear::load_from_q4halo(
                    &rt,
                    &file,
                    &format!("{mp}.shared_expert_gate.weight"),
                )?,
            };

            let ple = if tc.ple_layer_ids.contains(&(layer_idx + 1)) {
                Some(GpuPleLayer::load(&rt, &file, Some(model_dir), layer_idx, &config)?)
            } else {
                None
            };

            layers.push(GpuDecoderLayer {
                attn_hc,
                attn,
                mlp_hc,
                mlp,
                ple,
            });
        }

        let kv_cache = FullAttentionKvCache::allocate(
            &rt,
            full_idx,
            max_seq_len,
            tc.num_key_value_heads,
            tc.head_dim,
        )?;
        let conv_channels = tc.linear_num_key_heads * tc.linear_key_head_dim * 2
            + tc.linear_num_value_heads * tc.linear_value_head_dim;
        let linear_states = LinearAttentionStatePool::allocate(
            &rt,
            linear_idx,
            tc.linear_num_value_heads,
            tc.linear_key_head_dim,
            tc.linear_value_head_dim,
            conv_channels,
            tc.linear_conv_kernel_dim,
        )?;

        let hc_hidden = tc.hc_count * tc.hidden_size;
        let q_dim = tc.num_attention_heads * tc.head_dim;
        let kv_dim = tc.num_key_value_heads * tc.head_dim;
        let val_dim = tc.linear_num_value_heads * tc.linear_value_head_dim;
        let hc_lowrank = tc.hc_lowrank;
        let hc_count = tc.hc_count;
        let hidden_size = tc.hidden_size;
        let lin_v_heads = tc.linear_num_value_heads;
        let num_experts = tc.num_experts;
        let top_k = tc.num_experts_per_tok;
        let moe_inter = tc.moe_intermediate_size;
        let shared_inter = tc.shared_expert_intermediate_size;
        let ple_embed_dim = tc.ple_embed_dim;
        let vocab_size = tc.vocab_size;
        let prefill_scratch = PrefillBatchScratch::allocate(&rt, &config)?;

        Ok(Self {
            config,
            rt: rt.clone(),
            stream,
            ops,
            embed_tokens,
            layers,
            final_hc_mixer,
            lm_head,
            mtp,
            vision: None,
            kv_cache,
            linear_states,
            token_id_dev: rt.alloc_device(4)?,
            pos_dev: rt.alloc_device(4)?,
            rope_pos_t_dev: rt.alloc_device(4)?,
            rope_pos_h_dev: rt.alloc_device(4)?,
            rope_pos_w_dev: rt.alloc_device(4)?,
            rope_pos2_dev: rt.alloc_device(2 * 4)?,
            hc_streams: rt.alloc_device(hc_hidden * 4)?,
            hc_normed: rt.alloc_device(hc_hidden * 4)?,
            hc_lowrank: rt.alloc_device(hc_lowrank * 4)?,
            hc_up_logits: rt.alloc_device(hc_hidden * 4)?,
            hc_inj_logits: rt.alloc_device(hc_count * 4)?,
            block_in: rt.alloc_device(hidden_size * 4)?,
            block_out: rt.alloc_device(hidden_size * 4)?,
            lin_qkv: rt.alloc_device(conv_channels * 4)?,
            lin_conv_out: rt.alloc_device(conv_channels * 4)?,
            lin_z: rt.alloc_device(val_dim * 4)?,
            lin_a: rt.alloc_device(lin_v_heads * 4)?,
            lin_b: rt.alloc_device(lin_v_heads * 4)?,
            lin_decay: rt.alloc_device(lin_v_heads * 4)?,
            lin_beta: rt.alloc_device(lin_v_heads * 4)?,
            lin_attn_out: rt.alloc_device(val_dim * 4)?,
            lin_norm_out: rt.alloc_device(val_dim * 4)?,
            full_q_and_gate: rt.alloc_device(q_dim * 2 * 4)?,
            full_q: rt.alloc_device(q_dim * 4)?,
            full_gate: rt.alloc_device(q_dim * 4)?,
            full_k: rt.alloc_device(kv_dim * 4)?,
            full_v: rt.alloc_device(kv_dim * 4)?,
            full_attn_out: rt.alloc_device(q_dim * 4)?,
            router_logits: rt.alloc_device(num_experts * 4)?,
            topk_indices: rt.alloc_device(top_k * 4)?,
            topk_weights: rt.alloc_device(top_k * 4)?,
            moe_inter: rt.alloc_device(top_k * moe_inter * 4)?,
            shared_gate_buf: rt.alloc_device(shared_inter * 4)?,
            shared_up_buf: rt.alloc_device(shared_inter * 4)?,
            shared_act_buf: rt.alloc_device(shared_inter * 4)?,
            shared_out_buf: rt.alloc_device(hidden_size * 4)?,
            shared_scalar: rt.alloc_device(4)?,
            ple_embed: rt.alloc_device(ple_embed_dim * 4)?,
            ple_key: rt.alloc_device(hc_hidden * 4)?,
            ple_key_norm: rt.alloc_device(hc_hidden * 4)?,
            ple_query_norm: rt.alloc_device(hc_hidden * 4)?,
            ple_val: rt.alloc_device(hidden_size * 4)?,
            ple_gated: rt.alloc_device(hc_hidden * 4)?,
            ple_gated_norm: rt.alloc_device(hc_hidden * 4)?,
            ple_conv_out: rt.alloc_device(hc_hidden * 4)?,
            logits_dev: rt.alloc_device(vocab_size * 4)?,
            argmax_out_dev: rt.alloc_device(4)?,
            decode_graph: None,
            token_ids2_dev: rt.alloc_device(2 * 4)?,
            pos2_dev: rt.alloc_device(2 * 4)?,
            hc_streams2: rt.alloc_device(2 * hc_hidden * 4)?,
            hc_normed2: rt.alloc_device(2 * hc_hidden * 4)?,
            hc_lowrank2: rt.alloc_device(2 * hc_lowrank * 4)?,
            hc_up_logits2: rt.alloc_device(2 * hc_hidden * 4)?,
            hc_inj_logits2: rt.alloc_device(2 * hc_count * 4)?,
            block_in2: rt.alloc_device(2 * hidden_size * 4)?,
            block_out2: rt.alloc_device(2 * hidden_size * 4)?,
            lin_qkv2: rt.alloc_device(2 * conv_channels * 4)?,
            lin_conv_out2: rt.alloc_device(2 * conv_channels * 4)?,
            lin_z2: rt.alloc_device(2 * val_dim * 4)?,
            lin_a2: rt.alloc_device(2 * lin_v_heads * 4)?,
            lin_b2: rt.alloc_device(2 * lin_v_heads * 4)?,
            lin_decay2: rt.alloc_device(2 * lin_v_heads * 4)?,
            lin_beta2: rt.alloc_device(2 * lin_v_heads * 4)?,
            lin_attn_out2: rt.alloc_device(2 * val_dim * 4)?,
            lin_norm_out2: rt.alloc_device(2 * val_dim * 4)?,
            full_q_and_gate2: rt.alloc_device(2 * q_dim * 2 * 4)?,
            full_q2: rt.alloc_device(2 * q_dim * 4)?,
            full_gate2: rt.alloc_device(2 * q_dim * 4)?,
            full_k2: rt.alloc_device(2 * kv_dim * 4)?,
            full_v2: rt.alloc_device(2 * kv_dim * 4)?,
            full_attn_out2: rt.alloc_device(2 * q_dim * 4)?,
            router_logits2: rt.alloc_device(2 * num_experts * 4)?,
            topk_indices2: rt.alloc_device(2 * top_k * 4)?,
            topk_weights2: rt.alloc_device(2 * top_k * 4)?,
            moe_inter2: rt.alloc_device(2 * top_k * moe_inter * 4)?,
            shared_act_buf2: rt.alloc_device(2 * shared_inter * 4)?,
            shared_scalar2: rt.alloc_device(2 * 4)?,
            ple_embed2: rt.alloc_device(2 * ple_embed_dim * 4)?,
            ple_key2: rt.alloc_device(2 * hc_hidden * 4)?,
            ple_key_norm2: rt.alloc_device(2 * hc_hidden * 4)?,
            ple_query_norm2: rt.alloc_device(2 * hc_hidden * 4)?,
            ple_val2: rt.alloc_device(2 * hidden_size * 4)?,
            ple_gated2: rt.alloc_device(2 * hc_hidden * 4)?,
            ple_gated_norm2: rt.alloc_device(2 * hc_hidden * 4)?,
            ple_conv_out2: rt.alloc_device(2 * hc_hidden * 4)?,
            logits2_dev: rt.alloc_device(2 * vocab_size * 4)?,
            argmax2_out_dev: rt.alloc_device(2 * 4)?,
            verify2_graph: None,
            verify3_graph: None,
            logits3_dev: rt.alloc_device(3 * vocab_size * 4)?,
            argmax3_out_dev: rt.alloc_device(3 * 4)?,
            pos3_dev: rt.alloc_device(3 * 4)?,
            prefill_scratch,
            seq_pos: 0,
            rope_pos_delta: 0,
        })
    }

    /// Lazily load the 27-layer Phase 2 Vision Tower (~0.83 GB BF16) from `model_dir`.
    pub fn ensure_vision_loaded(&mut self, model_dir: &Path) -> Result<()> {
        if self.vision.is_none() {
            self.vision = Some(Qwen4VisionEncoder::load_from_model_dir(
                &self.rt,
                model_dir,
                &self.config,
            )?);
        }
        Ok(())
    }

    pub fn reset(&mut self) -> Result<()> {
        self.kv_cache.reset();
        self.linear_states.reset()?;
        for layer in &mut self.layers {
            if let Some(ref mut ple) = layer.ple {
                ple.reset()?;
            }
        }
        if let Some(ref mut mtp) = self.mtp {
            mtp.seq_pos = 0;
        }
        self.seq_pos = 0;
        self.rope_pos_delta = 0;
        Ok(())
    }

    /// Capture the full mutable hybrid state (10-layer BF16 KV prefix + 30-layer Gated DeltaNet
    /// SSM/Conv1D + Layer 1 PLE + MTP KV prefix + HC streams) into host RAM (~1-3 ms on Strix Halo UMA).
    pub fn capture_checkpoint(&self) -> Result<ModelStateCheckpoint> {
        self.stream.synchronize()?;

        let kv_row_bytes = self.kv_cache.num_kv_heads * self.kv_cache.head_dim * 2;
        let active_kv_bytes = self.seq_pos * kv_row_bytes;

        let mut kv_k = Vec::with_capacity(self.kv_cache.k_caches.len());
        let mut kv_v = Vec::with_capacity(self.kv_cache.v_caches.len());
        for (kc, vc) in self.kv_cache.k_caches.iter().zip(self.kv_cache.v_caches.iter()) {
            let mut kb = vec![0u8; active_kv_bytes];
            let mut vb = vec![0u8; active_kv_bytes];
            if active_kv_bytes > 0 {
                kc.copy_to_host_bytes(&mut kb)?;
                vc.copy_to_host_bytes(&mut vb)?;
            }
            kv_k.push(kb);
            kv_v.push(vb);
        }

        let mut ssm_states = Vec::with_capacity(self.linear_states.ssm_states.len());
        let mut conv_states = Vec::with_capacity(self.linear_states.conv_states.len());
        for (ssm, conv) in self
            .linear_states
            .ssm_states
            .iter()
            .zip(self.linear_states.conv_states.iter())
        {
            let mut sb = vec![0u8; ssm.len()];
            let mut cb = vec![0u8; conv.len()];
            ssm.copy_to_host_bytes(&mut sb)?;
            conv.copy_to_host_bytes(&mut cb)?;
            ssm_states.push(sb);
            conv_states.push(cb);
        }

        let mut ple_states = Vec::new();
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if let Some(ref ple) = layer.ple {
                let mut cb = vec![0u8; ple.conv_state.len()];
                ple.conv_state.copy_to_host_bytes(&mut cb)?;
                ple_states.push((layer_idx, cb, ple.token_history));
            }
        }

        let mut hc_streams = vec![0u8; self.hc_streams.len()];
        self.hc_streams.copy_to_host_bytes(&mut hc_streams)?;

        let mtp_state = if let Some(ref mtp) = self.mtp {
            let mtp_rows = mtp.seq_pos.max(self.seq_pos).min(self.kv_cache.max_seq_len);
            let mtp_bytes = mtp_rows * kv_row_bytes;
            let mut mk = vec![0u8; mtp_bytes];
            let mut mv = vec![0u8; mtp_bytes];
            if mtp_bytes > 0 {
                mtp.k_cache.copy_to_host_bytes(&mut mk)?;
                mtp.v_cache.copy_to_host_bytes(&mut mv)?;
            }
            Some((mtp.seq_pos, mk, mv))
        } else {
            None
        };

        Ok(ModelStateCheckpoint {
            seq_pos: self.seq_pos,
            rope_pos_delta: self.rope_pos_delta,
            kv_k,
            kv_v,
            ssm_states,
            conv_states,
            ple_states,
            hc_streams,
            mtp_state,
        })
    }

    /// Restore the full mutable hybrid state from a host-RAM checkpoint (~1-3 ms on Strix Halo UMA).
    pub fn restore_checkpoint(&mut self, ckpt: &ModelStateCheckpoint) -> Result<()> {
        if ckpt.seq_pos > self.kv_cache.max_seq_len {
            bail!(
                "checkpoint seq_pos ({}) exceeds max_seq_len ({})",
                ckpt.seq_pos,
                self.kv_cache.max_seq_len
            );
        }
        if ckpt.kv_k.len() != self.kv_cache.k_caches.len()
            || ckpt.ssm_states.len() != self.linear_states.ssm_states.len()
        {
            bail!("checkpoint layer layout mismatch with active model");
        }

        self.stream.synchronize()?;

        for ((kc, vc), (kb, vb)) in self
            .kv_cache
            .k_caches
            .iter()
            .zip(self.kv_cache.v_caches.iter())
            .zip(ckpt.kv_k.iter().zip(ckpt.kv_v.iter()))
        {
            if !kb.is_empty() {
                kc.copy_from_host_bytes(kb)?;
                vc.copy_from_host_bytes(vb)?;
            }
        }

        for ((ssm, conv), (sb, cb)) in self
            .linear_states
            .ssm_states
            .iter()
            .zip(self.linear_states.conv_states.iter())
            .zip(ckpt.ssm_states.iter().zip(ckpt.conv_states.iter()))
        {
            ssm.copy_from_host_bytes(sb)?;
            conv.copy_from_host_bytes(cb)?;
        }

        for (layer_idx, cb, hist) in &ckpt.ple_states {
            if let Some(layer) = self.layers.get_mut(*layer_idx)
                && let Some(ref mut ple) = layer.ple
            {
                ple.conv_state.copy_from_host_bytes(cb)?;
                ple.token_history = *hist;
            }
        }

        self.hc_streams.copy_from_host_bytes(&ckpt.hc_streams)?;

        if let (Some(mtp), Some((m_pos, mk, mv))) = (self.mtp.as_mut(), ckpt.mtp_state.as_ref()) {
            if !mk.is_empty() {
                mtp.k_cache.copy_from_host_bytes(mk)?;
                mtp.v_cache.copy_from_host_bytes(mv)?;
            }
            mtp.seq_pos = *m_pos;
        }

        self.seq_pos = ckpt.seq_pos;
        self.kv_cache.seq_len = ckpt.seq_pos;
        self.rope_pos_delta = ckpt.rope_pos_delta;
        Ok(())
    }

    fn run_hc_pre(&self, hc: &GpuHyperConnection) -> Result<()> {
        self.run_hc_pre_on(hc, &self.hc_streams)
    }

    fn run_hc_pre_on(&self, hc: &GpuHyperConnection, streams: &DeviceBuffer) -> Result<()> {
        let tc = &self.config.text_config;
        let eps = tc.rms_norm_eps as f32;
        self.ops.rmsnorm_grouped_f32_bf16w(
            &self.stream,
            streams,
            &hc.hc_norm,
            &self.hc_normed,
            tc.hc_count as u32,
            tc.hidden_size as u32,
            true,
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
                self.ops.hc_down_inject_q4g64_f32(
                    &self.stream,
                    dq,
                    ds,
                    wi,
                    ds,
                    &self.hc_normed,
                    &self.hc_lowrank,
                    &self.hc_inj_logits,
                    *md,
                    *mi,
                    *k,
                    1.0 / (tc.hc_count as f32),
                )?;
                ran_inject = true;
            }
            (GpuLinear::Q4G64 { qs, scales, m, k }, _) => {
                self.ops.gemv_q4g64_silu_scale_f32(
                    &self.stream,
                    qs,
                    scales,
                    &self.hc_normed,
                    &self.hc_lowrank,
                    *m,
                    *k,
                    1.0 / (tc.hc_count as f32),
                )?;
            }
            _ => {
                hc.down
                    .matvec(&self.ops, &self.stream, &self.hc_normed, &self.hc_lowrank)?;
                self.ops.silu_div_inplace_f32(
                    &self.stream,
                    &self.hc_lowrank,
                    1.0 / (tc.hc_count as f32),
                    tc.hc_lowrank as u32,
                )?;
            }
        }
        match &hc.up {
            GpuLinear::Q4G64 { qs, scales, .. } => {
                self.ops.hc_up_gated_mean_q4g64_f32(
                    &self.stream,
                    qs,
                    scales,
                    &self.hc_lowrank,
                    &self.hc_normed,
                    &self.block_in,
                    tc.hc_count as u32,
                    tc.hidden_size as u32,
                    tc.hc_lowrank as u32,
                )?;
            }
            _ => {
                hc.up
                    .matvec(&self.ops, &self.stream, &self.hc_lowrank, &self.hc_up_logits)?;
                self.ops.hc_gated_mean_f32(
                    &self.stream,
                    &self.hc_normed,
                    &self.hc_up_logits,
                    &self.block_in,
                    tc.hc_count as u32,
                    tc.hidden_size as u32,
                )?;
            }
        }
        if !ran_inject
            && let Some(ref inj) = hc.block_inject
        {
            inj.matvec(&self.ops, &self.stream, &self.hc_normed, &self.hc_inj_logits)?;
        }
        Ok(())
    }

    fn run_shared_expert(&self, mlp: &GpuMoeWeights) -> Result<()> {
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
            self.ops.shared_gate_up_swiglu_q4g64_f32(
                &self.stream,
                gq,
                gs,
                uq,
                us,
                &self.block_in,
                &self.shared_act_buf,
                inter,
                hidden,
            )?;
            mlp.shared_expert_gate.matvec(
                &self.ops,
                &self.stream,
                &self.block_in,
                &self.shared_scalar,
            )?;
            self.ops.shared_down_add_gated_q4g64_f32(
                &self.stream,
                dq,
                ds,
                &self.shared_act_buf,
                &self.shared_scalar,
                &self.block_out,
                hidden,
                inter,
            )?;
        } else {
            mlp.shared_gate
                .matvec(&self.ops, &self.stream, &self.block_in, &self.shared_gate_buf)?;
            mlp.shared_up
                .matvec(&self.ops, &self.stream, &self.block_in, &self.shared_up_buf)?;
            self.ops.swiglu_split_f32(
                &self.stream,
                &self.shared_gate_buf,
                &self.shared_up_buf,
                &self.shared_act_buf,
                inter,
            )?;
            mlp.shared_down
                .matvec(&self.ops, &self.stream, &self.shared_act_buf, &self.shared_out_buf)?;
            mlp.shared_expert_gate.matvec(
                &self.ops,
                &self.stream,
                &self.block_in,
                &self.shared_scalar,
            )?;
            self.ops.add_sigmoid_scalar_gated_f32(
                &self.stream,
                &self.block_out,
                &self.shared_out_buf,
                &self.shared_scalar,
                hidden,
            )?;
        }
        Ok(())
    }

    /// Enqueues the entire 40-layer forward pass onto `self.stream` using only fixed device pointers
    /// (safe for HIP Graph capture and replay!).
    fn enqueue_forward_kernels(
        &self,
        has_ple_layer: Option<usize>,
        compute_logits: bool,
        run_argmax: bool,
        lookup_embed: bool,
    ) -> Result<()> {
        let tc = &self.config.text_config;
        let hidden = tc.hidden_size as u32;
        let hc_count = tc.hc_count as u32;
        let eps = tc.rms_norm_eps as f32;

        // 1. Token embedding lookup (or use pre-uploaded visual embedding in `block_in`) -> repeat across 4 HC streams
        if lookup_embed {
            self.ops.embed_lookup_bf16_to_f32(
                &self.stream,
                &self.embed_tokens,
                &self.token_id_dev,
                &self.block_in,
                1,
                hidden,
            )?;
        }
        self.ops.repeat_streams_f32(
            &self.stream,
            &self.block_in,
            &self.hc_streams,
            hc_count,
            hidden,
        )?;

        // 2. 40 Decoder layers
        let num_layers = self.layers.len();
        for layer_idx in 0..num_layers {
            if has_ple_layer == Some(layer_idx) {
                let ple = self.layers[layer_idx].ple.as_ref().unwrap();
                ple.key_proj
                    .matvec(&self.ops, &self.stream, &self.ple_embed, &self.ple_key)?;
                ple.value_proj
                    .matvec(&self.ops, &self.stream, &self.ple_embed, &self.ple_val)?;
                self.ops.rmsnorm_grouped_f32_bf16w(
                    &self.stream,
                    &self.ple_key,
                    &ple.norm_key,
                    &self.ple_key_norm,
                    hc_count,
                    hidden,
                    true,
                    eps,
                    1.0,
                )?;
                self.ops.rmsnorm_grouped_f32_bf16w(
                    &self.stream,
                    &self.hc_streams,
                    &ple.norm_query,
                    &self.ple_query_norm,
                    hc_count,
                    hidden,
                    true,
                    eps,
                    1.0,
                )?;
                self.ops.ple_gated_value_f32(
                    &self.stream,
                    &self.ple_key_norm,
                    &self.ple_query_norm,
                    &self.ple_val,
                    &self.ple_gated,
                    hc_count,
                    hidden,
                )?;
                self.ops.rmsnorm_grouped_f32_bf16w(
                    &self.stream,
                    &self.ple_gated,
                    &ple.norm_conv,
                    &self.ple_gated_norm,
                    hc_count,
                    hidden,
                    true,
                    eps,
                    1.0,
                )?;
                self.ops.dilated_conv1d_step_f32_bf16w(
                    &self.stream,
                    &self.ple_gated_norm,
                    &ple.conv_state,
                    &ple.conv1d,
                    &self.ple_conv_out,
                    hc_count * hidden,
                    tc.ple_conv_kernel_size as u32,
                    tc.ngram_size as u32,
                )?;
                self.ops.vec_axpy_f32(
                    &self.stream,
                    &self.hc_streams,
                    &self.ple_gated,
                    1.0,
                    hc_count * hidden,
                )?;
                self.ops.vec_axpy_f32(
                    &self.stream,
                    &self.hc_streams,
                    &self.ple_conv_out,
                    1.0,
                    hc_count * hidden,
                )?;
            }

            self.run_hc_pre(&self.layers[layer_idx].attn_hc)?;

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
                        self.ops.lin_in_proj_qkvzab_q4g64_f32(
                            &self.stream,
                            qq, qs, zq, zs, aq, as_, bq, bs,
                            &self.block_in,
                            &self.lin_qkv, &self.lin_z, &self.lin_a, &self.lin_b,
                            *mq, *mz, *ma, *mb, *k,
                        )?;
                    } else {
                        w.in_proj_qkv
                            .matvec(&self.ops, &self.stream, &self.block_in, &self.lin_qkv)?;
                        w.in_proj_z
                            .matvec(&self.ops, &self.stream, &self.block_in, &self.lin_z)?;
                        w.in_proj_a
                            .matvec(&self.ops, &self.stream, &self.block_in, &self.lin_a)?;
                        w.in_proj_b
                            .matvec(&self.ops, &self.stream, &self.block_in, &self.lin_b)?;
                    }

                    self.ops.causal_conv1d_step_f32_bf16w(
                        &self.stream,
                        &self.lin_qkv,
                        &self.linear_states.conv_states[*pool_idx],
                        &w.conv1d,
                        &self.lin_conv_out,
                        conv_ch,
                        tc.linear_conv_kernel_dim as u32,
                        true,
                    )?;
                    self.ops.deltanet_decay_beta_f32(
                        &self.stream,
                        &self.lin_a,
                        &self.lin_b,
                        &w.a_log,
                        &w.dt_bias,
                        &self.lin_decay,
                        &self.lin_beta,
                        tc.linear_num_value_heads as u32,
                    )?;
                    if tc.linear_key_head_dim == 128 && tc.linear_value_head_dim == 128 {
                        self.ops.gated_deltanet_rmsnorm_step_f32(
                            &self.stream,
                            &self.lin_conv_out,
                            &self.lin_decay,
                            &self.lin_beta,
                            &self.lin_z,
                            &w.norm,
                            &self.linear_states.ssm_states[*pool_idx],
                            &self.lin_norm_out,
                            tc.linear_num_key_heads as u32,
                            tc.linear_num_value_heads as u32,
                            eps,
                        )?;
                    } else {
                        self.ops.gated_deltanet_step_packed_qkv_f32(
                            &self.stream,
                            &self.lin_conv_out,
                            &self.lin_decay,
                            &self.lin_beta,
                            &self.linear_states.ssm_states[*pool_idx],
                            &self.lin_attn_out,
                            tc.linear_num_key_heads as u32,
                            tc.linear_num_value_heads as u32,
                            tc.linear_key_head_dim as u32,
                            tc.linear_value_head_dim as u32,
                            true,
                            eps,
                        )?;
                        self.ops.rmsnorm_gated_sigmoid_f32_bf16w(
                            &self.stream,
                            &self.lin_attn_out,
                            &self.lin_z,
                            &w.norm,
                            &self.lin_norm_out,
                            tc.linear_num_value_heads as u32,
                            tc.linear_value_head_dim as u32,
                            eps,
                        )?;
                    }
                    w.out_proj
                        .matvec(&self.ops, &self.stream, &self.lin_norm_out, &self.block_out)?;
                }
                GpuAttnWeights::Full { pool_idx, w } => {
                    let nqh = tc.num_attention_heads as u32;
                    let nkvh = tc.num_key_value_heads as u32;
                    let hd = tc.head_dim as u32;
                    let rot_dim = ((tc.head_dim as f64) * tc.partial_rotary_factor).round() as u32;
                    let theta = tc.rope_parameters.rope_theta as f32;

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
                    w.k_proj
                        .matvec(&self.ops, &self.stream, &self.block_in, &self.full_k)?;
                    w.v_proj
                        .matvec(&self.ops, &self.stream, &self.block_in, &self.full_v)?;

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
                        &self.full_q,
                        &self.rope_pos_t_dev,
                        &self.rope_pos_h_dev,
                        &self.rope_pos_w_dev,
                        1,
                        nqh,
                        hd,
                        rot_dim,
                        tc.rope_parameters.mrope_section[1] as u32,
                        tc.rope_parameters.mrope_section[2] as u32,
                        theta,
                    )?;
                    self.ops.mrope_interleaved_f32(
                        &self.stream,
                        &self.full_k,
                        &self.rope_pos_t_dev,
                        &self.rope_pos_h_dev,
                        &self.rope_pos_w_dev,
                        1,
                        nkvh,
                        hd,
                        rot_dim,
                        tc.rope_parameters.mrope_section[1] as u32,
                        tc.rope_parameters.mrope_section[2] as u32,
                        theta,
                    )?;

                    // HIP-Graph friendly posptr KV append & GQA attention
                    self.ops.kv_cache_append_posptr_f32(
                        &self.stream,
                        &self.full_k,
                        &self.full_v,
                        &self.kv_cache.k_caches[*pool_idx],
                        &self.kv_cache.v_caches[*pool_idx],
                        &self.pos_dev,
                        nkvh * hd,
                    )?;
                    self.ops.gqa_decode_attn_posptr_f32(
                        &self.stream,
                        &self.full_q,
                        &self.kv_cache.k_caches[*pool_idx],
                        &self.kv_cache.v_caches[*pool_idx],
                        &self.full_attn_out,
                        &self.pos_dev,
                        nqh,
                        nkvh,
                        hd,
                        1.0 / (hd as f32).sqrt(),
                    )?;
                    self.ops.mul_sigmoid_inplace_f32(
                        &self.stream,
                        &self.full_attn_out,
                        &self.full_gate,
                        nqh * hd,
                    )?;
                    w.o_proj
                        .matvec(&self.ops, &self.stream, &self.full_attn_out, &self.block_out)?;
                }
            }

            self.ops.hc_broadcast_inject_f32(
                &self.stream,
                &self.hc_streams,
                &self.block_out,
                &self.hc_inj_logits,
                hc_count,
                hidden,
            )?;

            self.run_hc_pre(&self.layers[layer_idx].mlp_hc)?;

            let mlp = &self.layers[layer_idx].mlp;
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
                &self.hc_streams,
                &self.block_out,
                &self.hc_inj_logits,
                hc_count,
                hidden,
            )?;
        }

        if compute_logits {
            self.run_hc_pre(&self.final_hc_mixer)?;
            self.lm_head
                .matvec(&self.ops, &self.stream, &self.block_in, &self.logits_dev)?;
            if run_argmax {
                self.ops.argmax_f32(
                    &self.stream,
                    &self.logits_dev,
                    &self.argmax_out_dev,
                    tc.vocab_size as u32,
                )?;
            }
        }
        Ok(())
    }

    fn upload_step_inputs(&mut self, token_id: u32) -> Result<Option<usize>> {
        let heads_per_ngram = self.config.text_config.heads_per_ngram;
        let mut has_ple_layer: Option<usize> = None;
        for (li, layer) in self.layers.iter_mut().enumerate() {
            if let Some(ref mut ple) = layer.ple {
                let ple_vec = ple.lookup_embedding_f32(token_id, heads_per_ngram);
                self.ple_embed.copy_from_slice(&ple_vec)?;
                has_ple_layer = Some(li);
                break;
            }
        }
        self.token_id_dev.copy_from_slice(&[token_id])?;
        let kv_pos = self.seq_pos as i32;
        let rope_pos = kv_pos + self.rope_pos_delta;
        self.pos_dev.copy_from_slice(&[kv_pos])?;
        self.rope_pos_t_dev.copy_from_slice(&[rope_pos])?;
        self.rope_pos_h_dev.copy_from_slice(&[rope_pos])?;
        self.rope_pos_w_dev.copy_from_slice(&[rope_pos])?;
        Ok(has_ple_layer)
    }

    /// Execute a single autoregressive forward step, returning CPU logits `[vocab_size]` if requested.
    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<Option<Vec<f32>>> {
        let has_ple_layer = self.upload_step_inputs(token_id)?;
        self.enqueue_forward_kernels(has_ple_layer, compute_logits, false, true)?;
        self.seq_pos += 1;
        self.kv_cache.seq_len = self.seq_pos;
        if !compute_logits {
            return Ok(None);
        }
        self.stream.synchronize()?;
        let mut logits = vec![0.0f32; self.config.text_config.vocab_size];
        self.logits_dev.copy_to_slice(&mut logits)?;
        Ok(Some(logits))
    }

    /// Phase 2 Multimodal forward step: injects a precomputed visual embedding `[hidden_size]`
    /// with true 3D M-RoPE coordinates `(pos_t, pos_h, pos_w)` while advancing sequential KV cache.
    pub fn forward_embedding_3d(
        &mut self,
        embed_f32: &[f32],
        ple_token_id: u32,
        pos_t: i32,
        pos_h: i32,
        pos_w: i32,
        compute_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let heads_per_ngram = self.config.text_config.heads_per_ngram;
        let mut has_ple_layer: Option<usize> = None;
        for (li, layer) in self.layers.iter_mut().enumerate() {
            if let Some(ref mut ple) = layer.ple {
                let ple_vec = ple.lookup_embedding_f32(ple_token_id, heads_per_ngram);
                self.ple_embed.copy_from_slice(&ple_vec)?;
                has_ple_layer = Some(li);
                break;
            }
        }
        self.block_in.copy_from_slice(embed_f32)?;
        self.pos_dev.copy_from_slice(&[self.seq_pos as i32])?;
        self.rope_pos_t_dev.copy_from_slice(&[pos_t])?;
        self.rope_pos_h_dev.copy_from_slice(&[pos_h])?;
        self.rope_pos_w_dev.copy_from_slice(&[pos_w])?;

        self.enqueue_forward_kernels(has_ple_layer, compute_logits, false, false)?;
        self.seq_pos += 1;
        self.kv_cache.seq_len = self.seq_pos;
        if !compute_logits {
            return Ok(None);
        }
        self.stream.synchronize()?;
        let mut logits = vec![0.0f32; self.config.text_config.vocab_size];
        self.logits_dev.copy_to_slice(&mut logits)?;
        Ok(Some(logits))
    }

    /// Full-model HIP Graph greedy decode step: captures all 40 layers + LM Head + Argmax once,
    /// then replays the entire step in a single `hipGraphLaunch` and copies back only 4 bytes!
    pub fn forward_token_greedy(&mut self, token_id: u32) -> Result<u32> {
        let has_ple_layer = self.upload_step_inputs(token_id)?;

        if self.decode_graph.is_none() {
            self.stream.synchronize()?;
            self.stream.begin_capture()?;
            self.enqueue_forward_kernels(has_ple_layer, true, true, true)?;
            self.decode_graph = Some(self.stream.end_capture()?);
        }

        self.decode_graph.as_ref().unwrap().launch(&self.stream)?;
        self.stream.synchronize()?;
        self.seq_pos += 1;
        self.kv_cache.seq_len = self.seq_pos;

        let mut next = [0u32; 1];
        self.argmax_out_dev.copy_to_slice(&mut next)?;
        Ok(next[0])
    }

    /// Enqueue the 1-layer MTP Draft Head onto `self.stream` using fixed device pointers
    /// (safe for HIP Graph capture!). Reads `in_streams`, `self.token_id_dev`, `self.pos_dev`.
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
        self.ops.kv_cache_append_posptr_f32(
            &self.stream,
            &self.full_k,
            &self.full_v,
            &mtp.k_cache,
            &mtp.v_cache,
            &self.pos_dev,
            nkvh * hd,
        )?;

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
        self.ops.gqa_decode_attn_posptr_f32(
            &self.stream,
            &self.full_q,
            &mtp.k_cache,
            &mtp.v_cache,
            &self.full_attn_out,
            &self.pos_dev,
            nqh,
            nkvh,
            hd,
            1.0 / (hd as f32).sqrt(),
        )?;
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
        self.lm_head
            .matvec(&self.ops, &self.stream, &self.block_in, &self.logits_dev)?;
        self.ops.argmax_f32(
            &self.stream,
            &self.logits_dev,
            &self.argmax_out_dev,
            tc.vocab_size as u32,
        )?;
        Ok(())
    }

    /// Run the 1-layer MTP Draft Head (captured as a HIP Graph!) using `self.hc_streams`
    /// and `next_token_id` to draft the following token in <1.8 ms.
    pub fn mtp_draft_token(&mut self, next_token_id: u32, mtp_pos: usize) -> Result<Option<u32>> {
        if self.mtp.is_none() {
            return Ok(None);
        }
        self.token_id_dev.copy_from_slice(&[next_token_id])?;
        self.pos_dev.copy_from_slice(&[mtp_pos as i32])?;

        if self.mtp.as_ref().unwrap().mtp_graph.is_none() {
            self.stream.synchronize()?;
            self.stream.begin_capture()?;
            self.enqueue_mtp_kernels(false, false)?;
            let g = self.stream.end_capture()?;
            self.mtp.as_mut().unwrap().mtp_graph = Some(g);
        }

        self.mtp
            .as_ref()
            .unwrap()
            .mtp_graph
            .as_ref()
            .unwrap()
            .launch(&self.stream)?;
        self.stream.synchronize()?;
        self.mtp.as_mut().unwrap().seq_pos = mtp_pos + 1;

        let mut draft = [0u32; 1];
        self.argmax_out_dev.copy_to_slice(&mut draft)?;
        Ok(Some(draft[0]))
    }

    /// Chained 2nd-step MTP draft: feeds the previous MTP step's 4-stream output (`mtp.mtp_streams`)
    /// + `prev_draft` back into the MTP layer to draft a 2nd speculative token `d2`!
    pub fn mtp_draft_token_chained(&mut self, prev_draft: u32, mtp_pos: usize) -> Result<Option<u32>> {
        if self.mtp.is_none() {
            return Ok(None);
        }
        {
            let mtp = self.mtp.as_ref().unwrap();
            mtp.mtp_chain_in.copy_from_device(&mtp.mtp_streams)?;
        }
        self.token_id_dev.copy_from_slice(&[prev_draft])?;
        self.pos_dev.copy_from_slice(&[mtp_pos as i32])?;

        if self.mtp.as_ref().unwrap().mtp_chain_graph.is_none() {
            self.stream.synchronize()?;
            self.stream.begin_capture()?;
            self.enqueue_mtp_kernels(false, true)?;
            let g = self.stream.end_capture()?;
            self.mtp.as_mut().unwrap().mtp_chain_graph = Some(g);
        }

        self.mtp
            .as_ref()
            .unwrap()
            .mtp_chain_graph
            .as_ref()
            .unwrap()
            .launch(&self.stream)?;
        self.stream.synchronize()?;
        self.mtp.as_mut().unwrap().seq_pos = mtp_pos + 1;

        let mut draft = [0u32; 1];
        self.argmax_out_dev.copy_to_slice(&mut draft)?;
        Ok(Some(draft[0]))
    }

    /// Lightweight (~0.03 ms) MTP KV-cache fill for a skipped position during Prefill or after
    /// a 2-token speculative accept. Only computes K/V projections and appends to MTP KV cache.
    pub fn mtp_fill_kv_only(&mut self, next_token_id: u32, mtp_pos: usize) -> Result<()> {
        if self.mtp.is_none() {
            return Ok(());
        }
        self.token_id_dev.copy_from_slice(&[next_token_id])?;
        self.pos_dev.copy_from_slice(&[mtp_pos as i32])?;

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
        } else {
            bail!("Batch-2 speculative verify requires Q4_G64 shared_expert weights")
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

                    self.ops.kv_cache_append2_posptr_f32(
                        &self.stream,
                        &self.full_k2,
                        &self.full_v2,
                        &self.kv_cache.k_caches[*pool_idx],
                        &self.kv_cache.v_caches[*pool_idx],
                        &self.pos2_dev,
                        nkvh * hd,
                    )?;
                    self.ops.gqa_decode_attn2_posptr_f32(
                        &self.stream,
                        &self.full_q2,
                        &self.kv_cache.k_caches[*pool_idx],
                        &self.kv_cache.v_caches[*pool_idx],
                        &self.full_attn_out2,
                        &self.pos2_dev,
                        nqh,
                        nkvh,
                        hd,
                        1.0 / (hd as f32).sqrt(),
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
                GpuMoeExperts::Bf16 { .. } => {
                    bail!("Batch-2 speculative verify requires Q4_G64 MoE experts")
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
        for (li, layer) in self.layers.iter_mut().enumerate() {
            if let Some(ref mut ple) = layer.ple {
                let ple_vec2 = ple.lookup_embedding2_f32(tok0, draft, heads_per_ngram);
                self.ple_embed2.copy_from_slice(&ple_vec2)?;
                has_ple_layer = Some(li);
                break;
            }
        }
        self.token_ids2_dev.copy_from_slice(&[tok0, draft])?;
        let p = self.seq_pos as i32;
        let rp = p + self.rope_pos_delta;
        self.pos2_dev.copy_from_slice(&[p, p + 1])?;
        self.rope_pos2_dev.copy_from_slice(&[rp, rp + 1])?;

        if self.verify2_graph.is_none() {
            self.stream.synchronize()?;
            self.stream.begin_capture()?;
            self.enqueue_verify2_kernels(has_ple_layer)?;
            self.verify2_graph = Some(self.stream.end_capture()?);
        }

        self.verify2_graph.as_ref().unwrap().launch(&self.stream)?;
        self.stream.synchronize()?;

        let mut out = [0u32; 2];
        self.argmax2_out_dev.copy_to_slice(&mut out)?;
        Ok((out[0], out[1]))
    }

    /// Commit or rollback states after `forward_verify2_greedy(tok0, draft)`.
    /// Also prepares `self.hc_streams` for the next `mtp_draft_token` call!
    pub fn commit_verify2_step(&mut self, accepted: bool, draft_tok: u32) -> Result<()> {
        let tc = &self.config.text_config;
        let hc_bytes = tc.hc_count * tc.hidden_size * 4;
        if accepted {
            // Fill skipped MTP KV slot at `self.seq_pos` using tok0's hidden state & draft_tok (~0.03 ms)
            if self.mtp.is_some() {
                self.hc_streams
                    .copy_from_device_region(0, &self.hc_streams2, 0, hc_bytes)?;
                self.mtp_fill_kv_only(draft_tok, self.seq_pos)?;
            }
            // Copy tok1's hidden state into `self.hc_streams` for next MTP draft
            self.hc_streams
                .copy_from_device_region(0, &self.hc_streams2, hc_bytes, hc_bytes)?;
            self.seq_pos += 2;
            self.kv_cache.seq_len = self.seq_pos;
        } else {
            // Losslessly restore recurrent states (30x LinearAttn + Layer-1 PLE) to after tok0
            self.linear_states.restore_from_backup()?;
            for layer in &mut self.layers {
                if let Some(ref mut ple) = layer.ple {
                    ple.restore_from_backup()?;
                }
            }
            // Copy tok0's hidden state into `self.hc_streams` for next MTP draft
            self.hc_streams
                .copy_from_device_region(0, &self.hc_streams2, 0, hc_bytes)?;
            self.seq_pos += 1;
            self.kv_cache.seq_len = self.seq_pos;
        }
        Ok(())
    }

    // ==================== Batch-8 Weight-Sharing Prefill Engine ====================

    fn matvec_prefill_prequant_i8(
        &self,
        lin: &GpuLinear,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        batch: u32,
    ) -> Result<()> {
        if batch >= 64
            && let GpuLinear::Q4G64 { qs, scales, m, k } = lin
            && k.is_multiple_of(64)
        {
            let ps = &self.prefill_scratch;
            self.ops.wmma_i8_gemm_q4g64_f32(
                &self.stream,
                qs,
                scales,
                &ps.x_i8_scratch,
                &ps.x_i8_scales,
                y,
                batch,
                *m,
                *k,
            )?;
            return Ok(());
        }
        self.matvec_prefill(lin, x, y, batch)
    }

    fn matvec_prefill(
        &self,
        lin: &GpuLinear,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        batch: u32,
    ) -> Result<()> {
        if batch >= 64 {
            let ps = &self.prefill_scratch;
            match lin {
                GpuLinear::Q4G64 { qs, scales, m, k } if k.is_multiple_of(64) => {
                    self.ops.quantize_f32_to_i8_per_row(
                        &self.stream,
                        x,
                        &ps.x_i8_scratch,
                        &ps.x_i8_scales,
                        batch,
                        *k,
                    )?;
                    self.ops.wmma_i8_gemm_q4g64_f32(
                        &self.stream,
                        qs,
                        scales,
                        &ps.x_i8_scratch,
                        &ps.x_i8_scales,
                        y,
                        batch,
                        *m,
                        *k,
                    )?;
                    return Ok(());
                }
                GpuLinear::Bf16 { w, m, k } if k.is_multiple_of(32) => {
                    self.ops
                        .f32_to_bf16_vec4(&self.stream, x, &ps.x_bf16_scratch, batch * *k)?;
                    self.ops.wmma_gemm_bf16_nt_f32(
                        &self.stream,
                        &ps.x_bf16_scratch,
                        w,
                        y,
                        batch,
                        *m,
                        *k,
                    )?;
                    return Ok(());
                }
                _ => {}
            }
        }
        lin.matvec_batch(&self.ops, &self.stream, x, y, batch)
    }

    fn run_hc_pre_batch(&self, hc: &GpuHyperConnection, batch: u32) -> Result<()> {
        self.run_hc_pre_batch_with_prev(hc, batch, false)
    }

    fn run_hc_pre_batch_with_prev(
        &self,
        hc: &GpuHyperConnection,
        batch: u32,
        fuse_prev_broadcast: bool,
    ) -> Result<()> {
        let tc = &self.config.text_config;
        let eps = tc.rms_norm_eps as f32;
        let ps = &self.prefill_scratch;
        if batch >= 64
            && tc.hc_count == 4
            && tc.hidden_size == 2048
            && tc.hc_lowrank == 256
            && let GpuLinear::Q4G64 { qs: up_qs, scales: up_sc, .. } = &hc.up
        {
            let inj_bf16 = match &hc.block_inject {
                Some(GpuLinear::Bf16 { w, .. }) => Some(w),
                _ => None,
            };
            let (prev_bo, prev_inj) = if fuse_prev_broadcast {
                (Some(&ps.block_out), Some(&ps.hc_inj_logits))
            } else {
                (None, None)
            };
            self.ops.hc_norm_quant_inject_batch_f32(
                &self.stream,
                &ps.hc_streams,
                prev_bo,
                prev_inj,
                &hc.hc_norm,
                inj_bf16,
                &ps.hc_normed,
                &ps.x_i8_scratch,
                &ps.x_i8_scales,
                &ps.hc_inj_logits,
                batch,
                eps,
            )?;
            if inj_bf16.is_none()
                && let Some(ref inj) = hc.block_inject
            {
                self.matvec_prefill(inj, &ps.hc_normed, &ps.hc_inj_logits, batch)?;
            }
            self.matvec_prefill_prequant_i8(&hc.down, &ps.hc_normed, &ps.hc_lowrank, batch)?;
            self.ops.silu_div_inplace_f32(
                &self.stream,
                &ps.hc_lowrank,
                1.0 / (tc.hc_count as f32),
                batch * tc.hc_lowrank as u32,
            )?;
            self.ops.quantize_f32_to_i8_per_row(
                &self.stream,
                &ps.hc_lowrank,
                &ps.x_i8_scratch,
                &ps.x_i8_scales,
                batch,
                tc.hc_lowrank as u32,
            )?;
            self.ops.wmma_i8_hc_up_gated_mean_q4g64(
                &self.stream,
                up_qs,
                up_sc,
                &ps.x_i8_scratch,
                &ps.x_i8_scales,
                &ps.hc_normed,
                &ps.block_in,
                batch,
                tc.hc_count as u32,
                tc.hidden_size as u32,
            )?;
            return Ok(());
        }
        self.ops.rmsnorm_grouped_batch_f32_bf16w(
            &self.stream,
            &ps.hc_streams,
            &hc.hc_norm,
            &ps.hc_normed,
            batch,
            tc.hc_count as u32,
            tc.hidden_size as u32,
            eps,
            1.0,
        )?;
        if batch > 8 {
            self.matvec_prefill(&hc.down, &ps.hc_normed, &ps.hc_lowrank, batch)?;
            self.ops.silu_div_inplace_f32(
                &self.stream,
                &ps.hc_lowrank,
                1.0 / (tc.hc_count as f32),
                batch * tc.hc_lowrank as u32,
            )?;
            if let Some(ref inj) = hc.block_inject {
                self.matvec_prefill(inj, &ps.hc_normed, &ps.hc_inj_logits, batch)?;
            }
            self.matvec_prefill(&hc.up, &ps.hc_lowrank, &ps.hc_up_logits, batch)?;
            self.ops.hc_gated_mean_batch_f32(
                &self.stream,
                &ps.hc_normed,
                &ps.hc_up_logits,
                &ps.block_in,
                batch,
                tc.hc_count as u32,
                tc.hidden_size as u32,
            )?;
            return Ok(());
        }
        match (&hc.down, &hc.block_inject) {
            (
                GpuLinear::Q4G64 { qs: dq, scales: ds, m: md, k },
                Some(GpuLinear::Bf16 { w: ib, m: mi, .. }),
            ) => {
                self.ops.hc_down_inject_batch_q4g64_f32(
                    &self.stream,
                    dq, ds, ib,
                    &ps.hc_normed, &ps.hc_lowrank, &ps.hc_inj_logits,
                    batch, *md, *mi, *k,
                    1.0 / (tc.hc_count as f32),
                )?;
            }
            _ => {
                hc.down.matvec_batch(
                    &self.ops, &self.stream, &ps.hc_normed, &ps.hc_lowrank, batch,
                )?;
                self.ops.silu_div_inplace_f32(
                    &self.stream,
                    &ps.hc_lowrank,
                    1.0 / (tc.hc_count as f32),
                    batch * tc.hc_lowrank as u32,
                )?;
                if let Some(ref inj) = hc.block_inject {
                    inj.matvec_batch(
                        &self.ops, &self.stream, &ps.hc_normed, &ps.hc_inj_logits, batch,
                    )?;
                }
            }
        }
        match &hc.up {
            GpuLinear::Q4G64 { qs, scales, .. } => {
                self.ops.hc_up_gated_mean_batch_q4g64_f32(
                    &self.stream,
                    qs, scales,
                    &ps.hc_lowrank, &ps.hc_normed, &ps.block_in,
                    batch, tc.hc_count as u32, tc.hidden_size as u32, tc.hc_lowrank as u32,
                )?;
            }
            _ => bail!("Batch Prefill requires Q4_G64 Hyper-Connection up weights"),
        }
        Ok(())
    }

    fn run_prefill_chunk_40_layers(
        &self,
        batch: u32,
        base_kv_pos: u32,
        has_ple_layer: Option<usize>,
        lookup_embed: bool,
    ) -> Result<()> {
        let tc = &self.config.text_config;
        let hidden = tc.hidden_size as u32;
        let hc_count = tc.hc_count as u32;
        let eps = tc.rms_norm_eps as f32;
        let ps = &self.prefill_scratch;

        if lookup_embed {
            self.ops.embed_lookup_bf16_to_f32(
                &self.stream,
                &self.embed_tokens,
                &ps.token_ids,
                &ps.block_in,
                batch,
                hidden,
            )?;
        }
        self.ops.repeat_streams_batch_f32(
            &self.stream,
            &ps.block_in,
            &ps.hc_streams,
            batch,
            hc_count,
            hidden,
        )?;

        let prof = std::env::var_os("QWEN4_PROFILE_PREFILL").is_some() && batch >= 64;
        let mut t_hc = 0.0f64;
        let mut t_lin_proj = 0.0f64;
        let mut t_lin_ssm = 0.0f64;
        let mut t_full_proj = 0.0f64;
        let mut t_full_attn = 0.0f64;
        let mut t_router = 0.0f64;
        let mut t_moe = 0.0f64;
        let mut t_shared = 0.0f64;
        let mut t_ple = 0.0f64;
        let sync_t = |stream: &qwen4_hip::HipStream| -> Result<std::time::Instant> {
            stream.synchronize()?;
            Ok(std::time::Instant::now())
        };

        let can_fuse_hc_broadcast = batch >= 64
            && tc.hc_count == 4
            && tc.hidden_size == 2048
            && tc.hc_lowrank == 256;
        let mut pending_hc_broadcast = false;

        for layer_idx in 0..self.layers.len() {
            let t0 = if prof { Some(sync_t(&self.stream)?) } else { None };
            if has_ple_layer == Some(layer_idx) {
                if pending_hc_broadcast {
                    self.ops.hc_broadcast_inject_batch_f32(
                        &self.stream, &ps.hc_streams, &ps.block_out, &ps.hc_inj_logits, batch, hc_count, hidden,
                    )?;
                    pending_hc_broadcast = false;
                }
                let ple = self.layers[layer_idx].ple.as_ref().unwrap();
                ple.key_proj
                    .matvec_batch(&self.ops, &self.stream, &ps.ple_embed, &ps.ple_key, batch)?;
                ple.value_proj
                    .matvec_batch(&self.ops, &self.stream, &ps.ple_embed, &ps.ple_val, batch)?;
                self.ops.rmsnorm_grouped_batch_f32_bf16w(
                    &self.stream,
                    &ps.ple_key, &ple.norm_key, &ps.ple_key_norm,
                    batch, hc_count, hidden, eps, 1.0,
                )?;
                self.ops.rmsnorm_grouped_batch_f32_bf16w(
                    &self.stream,
                    &ps.hc_streams, &ple.norm_query, &ps.ple_query_norm,
                    batch, hc_count, hidden, eps, 1.0,
                )?;
                self.ops.ple_gated_value_batch_f32(
                    &self.stream,
                    &ps.ple_key_norm, &ps.ple_query_norm, &ps.ple_val, &ps.ple_gated,
                    batch, hc_count, hidden,
                )?;
                self.ops.rmsnorm_grouped_batch_f32_bf16w(
                    &self.stream,
                    &ps.ple_gated, &ple.norm_conv, &ps.ple_gated_norm,
                    batch, hc_count, hidden, eps, 1.0,
                )?;
                self.ops.dilated_conv1d_batch_f32_bf16w(
                    &self.stream,
                    &ps.ple_gated_norm, &ple.conv_state, &ple.conv1d, &ps.ple_conv_out,
                    batch, hc_count * hidden,
                    tc.ple_conv_kernel_size as u32,
                    tc.ngram_size as u32,
                )?;
                self.ops.vec_axpy_f32(
                    &self.stream, &ps.hc_streams, &ps.ple_gated, 1.0, batch * hc_count * hidden,
                )?;
                self.ops.vec_axpy_f32(
                    &self.stream, &ps.hc_streams, &ps.ple_conv_out, 1.0, batch * hc_count * hidden,
                )?;
            }
            if let Some(t) = t0 {
                t_ple += sync_t(&self.stream)?.duration_since(t).as_secs_f64() * 1000.0;
            }

            let t0 = if prof { Some(sync_t(&self.stream)?) } else { None };
            self.run_hc_pre_batch_with_prev(
                &self.layers[layer_idx].attn_hc,
                batch,
                pending_hc_broadcast,
            )?;
            pending_hc_broadcast = false;
            if let Some(t) = t0 {
                t_hc += sync_t(&self.stream)?.duration_since(t).as_secs_f64() * 1000.0;
            }

            let t0 = if prof { Some(sync_t(&self.stream)?) } else { None };
            match &self.layers[layer_idx].attn {
                GpuAttnWeights::Linear { pool_idx, w } => {
                    let conv_ch = (tc.linear_num_key_heads * tc.linear_key_head_dim * 2
                        + tc.linear_num_value_heads * tc.linear_value_head_dim)
                        as u32;
                    if batch <= 8 {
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
                        } else {
                            w.in_proj_qkv.matvec_batch(&self.ops, &self.stream, &ps.block_in, &ps.lin_qkv, batch)?;
                            w.in_proj_z.matvec_batch(&self.ops, &self.stream, &ps.block_in, &ps.lin_z, batch)?;
                            w.in_proj_a.matvec_batch(&self.ops, &self.stream, &ps.block_in, &ps.lin_a, batch)?;
                            w.in_proj_b.matvec_batch(&self.ops, &self.stream, &ps.block_in, &ps.lin_b, batch)?;
                        }
                    } else {
                        if batch >= 64 {
                            self.ops.quantize_f32_to_i8_per_row(
                                &self.stream, &ps.block_in, &ps.x_i8_scratch, &ps.x_i8_scales, batch, hidden,
                            )?;
                        }
                        self.matvec_prefill_prequant_i8(&w.in_proj_qkv, &ps.block_in, &ps.lin_qkv, batch)?;
                        self.matvec_prefill_prequant_i8(&w.in_proj_z, &ps.block_in, &ps.lin_z, batch)?;
                        self.matvec_prefill_prequant_i8(&w.in_proj_a, &ps.block_in, &ps.lin_a, batch)?;
                        self.matvec_prefill_prequant_i8(&w.in_proj_b, &ps.block_in, &ps.lin_b, batch)?;
                    }

                    if let Some(t) = t0 {
                        t_lin_proj += sync_t(&self.stream)?.duration_since(t).as_secs_f64() * 1000.0;
                    }
                    let t1 = if prof { Some(sync_t(&self.stream)?) } else { None };
                    self.ops.causal_conv1d_batch_f32_bf16w(
                        &self.stream,
                        &ps.lin_qkv,
                        &self.linear_states.conv_states[*pool_idx],
                        &w.conv1d,
                        &ps.lin_conv_out,
                        batch,
                        conv_ch,
                    )?;
                    self.ops.deltanet_decay_beta_batch_f32(
                        &self.stream,
                        &ps.lin_a, &ps.lin_b, &w.a_log, &w.dt_bias,
                        &ps.lin_decay, &ps.lin_beta,
                        batch, tc.linear_num_value_heads as u32,
                    )?;
                    self.ops.gated_deltanet_rmsnorm_batch_f32(
                        &self.stream,
                        &ps.lin_conv_out, &ps.lin_decay, &ps.lin_beta,
                        &ps.lin_z, &w.norm,
                        &self.linear_states.ssm_states[*pool_idx],
                        &ps.lin_norm_out,
                        batch,
                        tc.linear_num_key_heads as u32,
                        tc.linear_num_value_heads as u32,
                        eps,
                    )?;
                    if let Some(t) = t1 {
                        t_lin_ssm += sync_t(&self.stream)?.duration_since(t).as_secs_f64() * 1000.0;
                    }
                    let t2 = if prof { Some(sync_t(&self.stream)?) } else { None };
                    self.matvec_prefill(&w.out_proj, &ps.lin_norm_out, &ps.block_out, batch)?;
                    if let Some(t) = t2 {
                        t_lin_proj += sync_t(&self.stream)?.duration_since(t).as_secs_f64() * 1000.0;
                    }
                }
                GpuAttnWeights::Full { pool_idx, w } => {
                    let nqh = tc.num_attention_heads as u32;
                    let nkvh = tc.num_key_value_heads as u32;
                    let hd = tc.head_dim as u32;
                    let rot_dim = ((tc.head_dim as f64) * tc.partial_rotary_factor).round() as u32;
                    let theta = tc.rope_parameters.rope_theta as f32;

                    if batch >= 64 {
                        self.ops.quantize_f32_to_i8_per_row(
                            &self.stream, &ps.block_in, &ps.x_i8_scratch, &ps.x_i8_scales, batch, hidden,
                        )?;
                    }
                    self.matvec_prefill_prequant_i8(&w.q_proj, &ps.block_in, &ps.full_q_and_gate, batch)?;
                    self.ops.split_q_gate_f32(
                        &self.stream, &ps.full_q_and_gate, &ps.full_q, &ps.full_gate, batch * nqh, hd,
                    )?;
                    self.matvec_prefill_prequant_i8(&w.k_proj, &ps.block_in, &ps.full_k, batch)?;
                    self.matvec_prefill_prequant_i8(&w.v_proj, &ps.block_in, &ps.full_v, batch)?;
                    if let Some(t) = t0 {
                        t_full_proj += sync_t(&self.stream)?.duration_since(t).as_secs_f64() * 1000.0;
                    }
                    let t1 = if prof { Some(sync_t(&self.stream)?) } else { None };

                    self.ops.rmsnorm_grouped_f32_bf16w(
                        &self.stream, &ps.full_q, &w.q_norm, &ps.full_q, batch * nqh, hd, false, eps, 1.0,
                    )?;
                    self.ops.rmsnorm_grouped_f32_bf16w(
                        &self.stream, &ps.full_k, &w.k_norm, &ps.full_k, batch * nkvh, hd, false, eps, 1.0,
                    )?;
                    self.ops.mrope_interleaved_f32(
                        &self.stream, &ps.full_q, &ps.pos_t, &ps.pos_h, &ps.pos_w,
                        batch, nqh, hd, rot_dim,
                        tc.rope_parameters.mrope_section[1] as u32,
                        tc.rope_parameters.mrope_section[2] as u32,
                        theta,
                    )?;
                    self.ops.mrope_interleaved_f32(
                        &self.stream, &ps.full_k, &ps.pos_t, &ps.pos_h, &ps.pos_w,
                        batch, nkvh, hd, rot_dim,
                        tc.rope_parameters.mrope_section[1] as u32,
                        tc.rope_parameters.mrope_section[2] as u32,
                        theta,
                    )?;
                    self.ops.kv_cache_append_batch_f32(
                        &self.stream, &ps.full_k, &ps.full_v,
                        &self.kv_cache.k_caches[*pool_idx],
                        &self.kv_cache.v_caches[*pool_idx],
                        base_kv_pos, batch, nkvh * hd,
                    )?;
                    self.ops.gqa_causal_attn_batch_f32(
                        &self.stream, &ps.full_q,
                        &self.kv_cache.k_caches[*pool_idx],
                        &self.kv_cache.v_caches[*pool_idx],
                        &ps.full_attn_out,
                        base_kv_pos, batch, nqh, nkvh, hd,
                        1.0 / (hd as f32).sqrt(),
                    )?;
                    self.ops.mul_sigmoid_inplace_f32(
                        &self.stream, &ps.full_attn_out, &ps.full_gate, batch * nqh * hd,
                    )?;
                    if let Some(t) = t1 {
                        t_full_attn += sync_t(&self.stream)?.duration_since(t).as_secs_f64() * 1000.0;
                    }
                    let t2 = if prof { Some(sync_t(&self.stream)?) } else { None };
                    self.matvec_prefill(&w.o_proj, &ps.full_attn_out, &ps.block_out, batch)?;
                    if let Some(t) = t2 {
                        t_full_proj += sync_t(&self.stream)?.duration_since(t).as_secs_f64() * 1000.0;
                    }
                }
            }

            let t0 = if prof { Some(sync_t(&self.stream)?) } else { None };
            if can_fuse_hc_broadcast {
                self.run_hc_pre_batch_with_prev(&self.layers[layer_idx].mlp_hc, batch, true)?;
            } else {
                self.ops.hc_broadcast_inject_batch_f32(
                    &self.stream, &ps.hc_streams, &ps.block_out, &ps.hc_inj_logits, batch, hc_count, hidden,
                )?;
                self.run_hc_pre_batch(&self.layers[layer_idx].mlp_hc, batch)?;
            }
            if let Some(t) = t0 {
                t_hc += sync_t(&self.stream)?.duration_since(t).as_secs_f64() * 1000.0;
            }

            let t0 = if prof { Some(sync_t(&self.stream)?) } else { None };
            let mlp = &self.layers[layer_idx].mlp;
            self.matvec_prefill(&mlp.router, &ps.block_in, &ps.router_logits, batch)?;
            self.ops.moe_router_softmax_topk_f32(
                &self.stream,
                &ps.router_logits, &ps.topk_indices, &ps.topk_weights,
                batch, tc.num_experts as u32, tc.num_experts_per_tok as u32, true,
            )?;
            if let Some(t) = t0 {
                t_router += sync_t(&self.stream)?.duration_since(t).as_secs_f64() * 1000.0;
            }
            let t0 = if prof { Some(sync_t(&self.stream)?) } else { None };
            match &mlp.experts {
                GpuMoeExperts::Q4G64 { gu_qs, gu_scales, dn_qs, dn_scales } => {
                    if batch > 8 {
                        self.ops.moe_build_expert_groups_f32(
                            &self.stream,
                            &ps.topk_indices,
                            &ps.topk_weights,
                            &ps.moe_exp_counts,
                            &ps.moe_exp_tokens,
                            &ps.moe_exp_slots,
                            &ps.moe_exp_weights,
                            batch,
                            tc.num_experts_per_tok as u32,
                            tc.num_experts as u32,
                            PREFILL_MAX_B as u32,
                        )?;
                        self.ops.quantize_f32_to_i8_per_row(
                            &self.stream,
                            &ps.block_in,
                            &ps.x_i8_scratch,
                            &ps.x_i8_scales,
                            batch,
                            hidden,
                        )?;
                        self.ops.moe_grouped_gate_up_swiglu_i8_q4g64(
                            &self.stream,
                            gu_qs,
                            gu_scales,
                            &ps.x_i8_scratch,
                            &ps.x_i8_scales,
                            &ps.moe_exp_counts,
                            &ps.moe_exp_tokens,
                            &ps.moe_exp_slots,
                            &ps.moe_inter,
                            tc.num_experts as u32,
                            tc.num_experts_per_tok as u32,
                            tc.moe_intermediate_size as u32,
                            hidden,
                            PREFILL_MAX_B as u32,
                        )?;
                        self.ops.quantize_f32_to_i8_per_row(
                            &self.stream,
                            &ps.moe_inter,
                            &ps.moe_inter_i8,
                            &ps.moe_inter_scales,
                            batch * tc.num_experts_per_tok as u32,
                            tc.moe_intermediate_size as u32,
                        )?;
                        self.ops.zero_f32(&self.stream, &ps.block_out, batch * hidden)?;
                        self.ops.moe_grouped_down_accum_i8_q4g64(
                            &self.stream,
                            dn_qs,
                            dn_scales,
                            &ps.moe_inter_i8,
                            &ps.moe_inter_scales,
                            &ps.moe_exp_counts,
                            &ps.moe_exp_tokens,
                            &ps.moe_exp_slots,
                            &ps.moe_exp_weights,
                            &ps.block_out,
                            tc.num_experts as u32,
                            tc.num_experts_per_tok as u32,
                            hidden,
                            tc.moe_intermediate_size as u32,
                            PREFILL_MAX_B as u32,
                        )?;
                    } else {
                        self.ops.moe_topk_gate_up_swiglu_batch_q4g64(
                            &self.stream, gu_qs, gu_scales, &ps.block_in, &ps.topk_indices, &ps.moe_inter,
                            batch, tc.num_experts_per_tok as u32, tc.moe_intermediate_size as u32, hidden,
                        )?;
                        self.ops.moe_topk_down_accum_batch_q4g64(
                            &self.stream, dn_qs, dn_scales, &ps.moe_inter, &ps.topk_indices, &ps.topk_weights,
                            &ps.block_out, batch, tc.num_experts_per_tok as u32, hidden, tc.moe_intermediate_size as u32,
                        )?;
                    }
                }
                GpuMoeExperts::Bf16 { .. } => {
                    bail!("Batch Prefill requires Q4_G64 MoE experts")
                }
            }
            if let Some(t) = t0 {
                t_moe += sync_t(&self.stream)?.duration_since(t).as_secs_f64() * 1000.0;
            }
            let t0 = if prof { Some(sync_t(&self.stream)?) } else { None };

            if batch > 8 {
                self.matvec_prefill_prequant_i8(&mlp.shared_gate, &ps.block_in, &ps.shared_act_buf, batch)?;
                self.matvec_prefill_prequant_i8(&mlp.shared_up, &ps.block_in, &ps.shared_up_buf, batch)?;
                self.ops.swiglu_mul_batch_f32(
                    &self.stream,
                    &ps.shared_act_buf,
                    &ps.shared_up_buf,
                    batch * tc.shared_expert_intermediate_size as u32,
                )?;
                self.matvec_prefill(&mlp.shared_expert_gate, &ps.block_in, &ps.shared_scalar, batch)?;
                self.matvec_prefill(&mlp.shared_down, &ps.shared_act_buf, &ps.shared_down_buf, batch)?;
                self.ops.add_gated_residual_batch_f32(
                    &self.stream, &ps.block_out, &ps.shared_down_buf, &ps.shared_scalar, batch, hidden,
                )?;
            } else if let (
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
            } else {
                bail!("Batch Prefill requires Q4_G64 shared_expert weights")
            }
            if let Some(t) = t0 {
                t_shared += sync_t(&self.stream)?.duration_since(t).as_secs_f64() * 1000.0;
            }
            let t0 = if prof { Some(sync_t(&self.stream)?) } else { None };

            if can_fuse_hc_broadcast && layer_idx + 1 < self.layers.len() {
                pending_hc_broadcast = true;
            } else {
                self.ops.hc_broadcast_inject_batch_f32(
                    &self.stream, &ps.hc_streams, &ps.block_out, &ps.hc_inj_logits, batch, hc_count, hidden,
                )?;
            }
            if let Some(t) = t0 {
                t_hc += sync_t(&self.stream)?.duration_since(t).as_secs_f64() * 1000.0;
            }
        }
        if prof {
            let sum = t_ple + t_hc + t_lin_proj + t_lin_ssm + t_full_proj + t_full_attn + t_router + t_moe + t_shared;
            eprintln!(
                "[PREFILL PROFILE B={batch}] Total={sum:.1}ms ({:.1} tok/s) | MoE={t_moe:.1}ms HC={t_hc:.1}ms LinProj={t_lin_proj:.1}ms LinSSM={t_lin_ssm:.1}ms FullProj={t_full_proj:.1}ms FullAttn={t_full_attn:.1}ms Shared={t_shared:.1}ms Router={t_router:.1}ms PLE={t_ple:.1}ms",
                (batch as f64) * 1000.0 / sum.max(1e-6)
            );
        }
        Ok(())
    }

    /// Batch-2048 INT8 WMMA MTP KV-cache fill for a prefill chunk (`ps.hc_streams` already holds
    /// `[B, hc_count, hidden]` from Layer 39). Replaces B sequential `mtp_fill_kv_only` calls
    /// (~1,110 ms -> ~10 ms for 3,561 tokens!).
    fn mtp_fill_kv_batch(&mut self, next_chunk: &[u32], base_pos: usize) -> Result<()> {
        if self.mtp.is_none() || next_chunk.is_empty() {
            return Ok(());
        }
        let b = next_chunk.len();
        let batch = b as u32;
        let tc = &self.config.text_config;
        let hidden = tc.hidden_size as u32;
        let hc_count = tc.hc_count as u32;
        let eps = tc.rms_norm_eps as f32;
        let nkvh = tc.num_key_value_heads as u32;
        let hd = tc.head_dim as u32;
        let rot_dim = ((tc.head_dim as f64) * tc.partial_rotary_factor).round() as u32;
        let theta = tc.mtp.as_ref().map(|m| m.rope_theta as f32).unwrap_or(10_000_000.0);

        self.prefill_scratch.token_ids.copy_from_slice(next_chunk)?;
        let mtp_pos: Vec<i32> = (0..b).map(|i| (base_pos + i) as i32).collect();
        self.prefill_scratch.pos_t.copy_from_slice(&mtp_pos)?;

        let mtp = self.mtp.as_ref().unwrap();
        let ps = &self.prefill_scratch;

        // 1. e_proj = fc_embedding(pre_fc_norm_embed(embed(next_chunk))) -> ps.block_out [B, hidden]
        self.ops.embed_lookup_bf16_to_f32(
            &self.stream,
            &self.embed_tokens,
            &ps.token_ids,
            &ps.block_in,
            batch,
            hidden,
        )?;
        self.ops.rmsnorm_grouped_f32_bf16w(
            &self.stream,
            &ps.block_in,
            &mtp.pre_fc_norm_embed,
            &ps.block_in,
            batch,
            hidden,
            false,
            eps,
            1.0,
        )?;
        self.matvec_prefill(&mtp.fc_embedding, &ps.block_in, &ps.block_out, batch)?;

        // 2. h_norm = pre_fc_norm_hidden(ps.hc_streams) [B, 4, hidden], then fc_hidden + broadcast e_proj
        self.ops.rmsnorm_grouped_batch_f32_bf16w(
            &self.stream,
            &ps.hc_streams,
            &mtp.pre_fc_norm_hidden,
            &ps.hc_normed,
            batch,
            hc_count,
            hidden,
            eps,
            1.0,
        )?;
        self.matvec_prefill(&mtp.fc_hidden, &ps.hc_normed, &ps.hc_streams, batch * hc_count)?;
        self.ops.repeat_streams_batch_f32(
            &self.stream,
            &ps.block_out,
            &ps.lin_qkv,
            batch,
            hc_count,
            hidden,
        )?;
        self.ops.vec_axpy_f32(
            &self.stream,
            &ps.hc_streams,
            &ps.lin_qkv,
            1.0,
            batch * hc_count * hidden,
        )?;

        // 3. MTP Layer 0 Attn HC + K/V proj + K-norm + M-RoPE + KV append
        self.run_hc_pre_batch(&mtp.attn_hc, batch)?;
        let w = &mtp.attn;
        if batch >= 64 {
            self.ops.quantize_f32_to_i8_per_row(
                &self.stream, &ps.block_in, &ps.x_i8_scratch, &ps.x_i8_scales, batch, hidden,
            )?;
        }
        self.matvec_prefill_prequant_i8(&w.k_proj, &ps.block_in, &ps.full_k, batch)?;
        self.matvec_prefill_prequant_i8(&w.v_proj, &ps.block_in, &ps.full_v, batch)?;
        self.ops.rmsnorm_grouped_f32_bf16w(
            &self.stream, &ps.full_k, &w.k_norm, &ps.full_k, batch * nkvh, hd, false, eps, 1.0,
        )?;
        self.ops.mrope_interleaved_f32(
            &self.stream,
            &ps.full_k,
            &ps.pos_t,
            &ps.pos_t,
            &ps.pos_t,
            batch,
            nkvh,
            hd,
            rot_dim,
            tc.rope_parameters.mrope_section[1] as u32,
            tc.rope_parameters.mrope_section[2] as u32,
            theta,
        )?;
        self.ops.kv_cache_append_batch_f32(
            &self.stream,
            &ps.full_k,
            &ps.full_v,
            &mtp.k_cache,
            &mtp.v_cache,
            base_pos as u32,
            batch,
            nkvh * hd,
        )?;
        self.mtp.as_mut().unwrap().seq_pos = base_pos + b;
        Ok(())
    }

    /// Fast Batch-8 weight-sharing Prefill for a slice of text tokens (does not compute LM head;
    /// caller runs `forward_token_greedy` on the final prompt token).
    /// If `mtp_next_tokens` is provided (`len == tokens.len()`), populates MTP KV cache for every token.
    pub fn forward_prefill_tokens(
        &mut self,
        tokens: &[u32],
        mtp_next_tokens: Option<&[u32]>,
    ) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let heads_per_ngram = self.config.text_config.heads_per_ngram;

        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk = &tokens[offset..(offset + PREFILL_MAX_B).min(tokens.len())];
            let b = chunk.len();
            let base_pos = self.seq_pos;

            let mut has_ple_layer: Option<usize> = None;
            for (li, layer) in self.layers.iter_mut().enumerate() {
                if let Some(ref mut ple) = layer.ple {
                    let mut ple_flat = Vec::with_capacity(b * self.config.text_config.ple_embed_dim);
                    for &tok in chunk {
                        ple_flat.extend_from_slice(&ple.lookup_embedding_f32(tok, heads_per_ngram));
                    }
                    self.prefill_scratch.ple_embed.copy_from_slice(&ple_flat)?;
                    has_ple_layer = Some(li);
                    break;
                }
            }

            self.prefill_scratch.token_ids.copy_from_slice(chunk)?;
            let rpos: Vec<i32> = (0..b)
                .map(|i| (base_pos + i) as i32 + self.rope_pos_delta)
                .collect();
            self.prefill_scratch.pos_t.copy_from_slice(&rpos)?;
            self.prefill_scratch.pos_h.copy_from_slice(&rpos)?;
            self.prefill_scratch.pos_w.copy_from_slice(&rpos)?;

            self.run_prefill_chunk_40_layers(b as u32, base_pos as u32, has_ple_layer, true)?;
            self.seq_pos += b;
            self.kv_cache.seq_len = self.seq_pos;

            if let Some(next_all) = mtp_next_tokens
                && self.mtp.is_some()
            {
                let next_chunk = &next_all[offset..offset + b];
                self.mtp_fill_kv_batch(next_chunk, base_pos)?;
            }
            offset += b;
        }
        Ok(())
    }

    /// Fast Batch-8 weight-sharing Prefill for precomputed 3D M-RoPE visual embeddings (`[N, hidden]`).
    pub fn forward_prefill_embeddings_3d(
        &mut self,
        embeds_flat: &[f32],
        ple_token_id: u32,
        pos_t: &[i32],
        pos_h: &[i32],
        pos_w: &[i32],
        mtp_next_tokens: Option<&[u32]>,
    ) -> Result<()> {
        let n = pos_t.len();
        if n == 0 {
            return Ok(());
        }
        let hidden = self.config.text_config.hidden_size;
        let heads_per_ngram = self.config.text_config.heads_per_ngram;

        let mut offset = 0usize;
        while offset < n {
            let end = (offset + PREFILL_MAX_B).min(n);
            let b = end - offset;
            let base_pos = self.seq_pos;

            let mut has_ple_layer: Option<usize> = None;
            for (li, layer) in self.layers.iter_mut().enumerate() {
                if let Some(ref mut ple) = layer.ple {
                    let mut ple_flat = Vec::with_capacity(b * self.config.text_config.ple_embed_dim);
                    for _ in 0..b {
                        ple_flat.extend_from_slice(&ple.lookup_embedding_f32(ple_token_id, heads_per_ngram));
                    }
                    self.prefill_scratch.ple_embed.copy_from_slice(&ple_flat)?;
                    has_ple_layer = Some(li);
                    break;
                }
            }

            self.prefill_scratch
                .block_in
                .copy_from_slice(&embeds_flat[offset * hidden..end * hidden])?;
            self.prefill_scratch.pos_t.copy_from_slice(&pos_t[offset..end])?;
            self.prefill_scratch.pos_h.copy_from_slice(&pos_h[offset..end])?;
            self.prefill_scratch.pos_w.copy_from_slice(&pos_w[offset..end])?;

            self.run_prefill_chunk_40_layers(b as u32, base_pos as u32, has_ple_layer, false)?;
            self.seq_pos += b;
            self.kv_cache.seq_len = self.seq_pos;

            if let Some(next_all) = mtp_next_tokens
                && self.mtp.is_some()
            {
                let next_chunk = &next_all[offset..end];
                self.mtp_fill_kv_batch(next_chunk, base_pos)?;
            }
            offset = end;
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

                    w.q_proj.matvec_batch(&self.ops, &self.stream, &ps.block_in, &ps.full_q_and_gate, batch)?;
                    self.ops.split_q_gate_f32(
                        &self.stream, &ps.full_q_and_gate, &ps.full_q, &ps.full_gate, batch * nqh, hd,
                    )?;
                    w.k_proj.matvec_batch(&self.ops, &self.stream, &ps.block_in, &ps.full_k, batch)?;
                    w.v_proj.matvec_batch(&self.ops, &self.stream, &ps.block_in, &ps.full_v, batch)?;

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
                    self.ops.kv_cache_append3_posptr_f32(
                        &self.stream, &ps.full_k, &ps.full_v,
                        &self.kv_cache.k_caches[*pool_idx],
                        &self.kv_cache.v_caches[*pool_idx],
                        &self.pos3_dev, nkvh * hd,
                    )?;
                    self.ops.gqa_decode_attn3_posptr_f32(
                        &self.stream, &ps.full_q,
                        &self.kv_cache.k_caches[*pool_idx],
                        &self.kv_cache.v_caches[*pool_idx],
                        &ps.full_attn_out,
                        &self.pos3_dev, nqh, nkvh, hd,
                        1.0 / (hd as f32).sqrt(),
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
                GpuMoeExperts::Bf16 { .. } => bail!("Batch-3 verify requires Q4_G64 MoE experts"),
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
            } else {
                bail!("Batch-3 verify requires Q4_G64 shared_expert weights")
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
        Ok(())
    }

    /// Execute Batch-3 weight-sharing speculative verification for `(tok0, d1, d2)` in a single
    /// captured HIP Graph launch! Returns exact greedy predictions `(v0, v1, v2)`.
    pub fn forward_verify3_greedy(&mut self, tok0: u32, d1: u32, d2: u32) -> Result<(u32, u32, u32)> {
        let heads_per_ngram = self.config.text_config.heads_per_ngram;
        let mut has_ple_layer: Option<usize> = None;
        for (li, layer) in self.layers.iter_mut().enumerate() {
            if let Some(ref mut ple) = layer.ple {
                let ple_vec3 = ple.lookup_embedding3_f32(tok0, d1, d2, heads_per_ngram);
                self.prefill_scratch.ple_embed.copy_from_slice(&ple_vec3)?;
                has_ple_layer = Some(li);
                break;
            }
        }
        self.prefill_scratch.token_ids.copy_from_slice(&[tok0, d1, d2])?;
        let p = self.seq_pos as i32;
        let rp = p + self.rope_pos_delta;
        self.pos3_dev.copy_from_slice(&[p, p + 1, p + 2])?;
        self.prefill_scratch.pos_t.copy_from_slice(&[rp, rp + 1, rp + 2])?;

        if self.verify3_graph.is_none() {
            self.stream.synchronize()?;
            self.stream.begin_capture()?;
            self.enqueue_verify3_kernels(has_ple_layer)?;
            self.verify3_graph = Some(self.stream.end_capture()?);
        }

        self.verify3_graph.as_ref().unwrap().launch(&self.stream)?;
        self.stream.synchronize()?;

        let mut out = [0u32; 3];
        self.argmax3_out_dev.copy_to_slice(&mut out)?;
        Ok((out[0], out[1], out[2]))
    }

    /// Commit or 2-level rollback after `forward_verify3_greedy(tok0, d1, d2)`.
    /// `accepted_drafts`:
    /// - `2`: both `d1` and `d2` accepted (3 tokens emitted!)
    /// - `1`: `d1` accepted, `d2` rejected (2 tokens emitted, rollback to `backup1`)
    /// - `0`: `d1` rejected (1 token emitted, rollback to `backup0`)
    pub fn commit_verify3_step(&mut self, accepted_drafts: usize, d1: u32, d2: u32) -> Result<()> {
        let tc = &self.config.text_config;
        let hc_bytes = tc.hc_count * tc.hidden_size * 4;
        match accepted_drafts {
            2 => {
                if self.mtp.is_some() {
                    self.hc_streams.copy_from_device_region(
                        0, &self.prefill_scratch.hc_streams, 0, hc_bytes,
                    )?;
                    self.mtp_fill_kv_only(d1, self.seq_pos)?;
                    self.hc_streams.copy_from_device_region(
                        0, &self.prefill_scratch.hc_streams, hc_bytes, hc_bytes,
                    )?;
                    self.mtp_fill_kv_only(d2, self.seq_pos + 1)?;
                }
                self.hc_streams.copy_from_device_region(
                    0, &self.prefill_scratch.hc_streams, hc_bytes * 2, hc_bytes,
                )?;
                self.seq_pos += 3;
                self.kv_cache.seq_len = self.seq_pos;
            }
            1 => {
                self.linear_states.restore_from_backup1()?;
                for layer in &mut self.layers {
                    if let Some(ref mut ple) = layer.ple {
                        ple.restore_from_backup1()?;
                    }
                }
                if self.mtp.is_some() {
                    self.hc_streams.copy_from_device_region(
                        0, &self.prefill_scratch.hc_streams, 0, hc_bytes,
                    )?;
                    self.mtp_fill_kv_only(d1, self.seq_pos)?;
                }
                self.hc_streams.copy_from_device_region(
                    0, &self.prefill_scratch.hc_streams, hc_bytes, hc_bytes,
                )?;
                self.seq_pos += 2;
                self.kv_cache.seq_len = self.seq_pos;
            }
            _ => {
                self.linear_states.restore_from_backup()?;
                for layer in &mut self.layers {
                    if let Some(ref mut ple) = layer.ple {
                        ple.restore_from_backup()?;
                    }
                }
                self.hc_streams.copy_from_device_region(
                    0, &self.prefill_scratch.hc_streams, 0, hc_bytes,
                )?;
                self.seq_pos += 1;
                self.kv_cache.seq_len = self.seq_pos;
            }
        }
        Ok(())
    }

    /// Profile a single decode step with HIP Events to pinpoint exact per-component latency (ms).
    pub fn profile_decode_token(&mut self, token_id: u32) -> Result<DecodeProfile> {
        let tc = &self.config.text_config;
        let hidden = tc.hidden_size as u32;
        let hc_count = tc.hc_count as u32;
        let eps = tc.rms_norm_eps as f32;
        let pos = self.seq_pos as i32;

        let ev0 = self.rt.create_event()?;
        let ev1 = self.rt.create_event()?;
        let mut p = DecodeProfile::default();

        macro_rules! measure {
            ($field:ident, $body:block) => {{
                self.stream.record(&ev0)?;
                $body
                self.stream.record(&ev1)?;
                ev1.synchronize()?;
                p.$field += ev0.elapsed_ms(&ev1)? as f64;
            }};
        }

        measure!(embed_and_ple_ms, {
            self.token_id_dev.copy_from_slice(&[token_id])?;
            self.pos_dev.copy_from_slice(&[pos])?;
            self.ops.embed_lookup_bf16_to_f32(
                &self.stream,
                &self.embed_tokens,
                &self.token_id_dev,
                &self.block_in,
                1,
                hidden,
            )?;
            self.ops.repeat_streams_f32(
                &self.stream,
                &self.block_in,
                &self.hc_streams,
                hc_count,
                hidden,
            )?;
        });

        let num_layers = self.layers.len();
        for layer_idx in 0..num_layers {
            let ple_host = self.layers[layer_idx]
                .ple
                .as_mut()
                .map(|ple| ple.lookup_embedding_f32(token_id, tc.heads_per_ngram));
            if let Some(ple_vec) = ple_host {
                measure!(embed_and_ple_ms, {
                    let ple = self.layers[layer_idx].ple.as_ref().unwrap();
                    self.ple_embed.copy_from_slice(&ple_vec)?;
                    ple.key_proj
                        .matvec(&self.ops, &self.stream, &self.ple_embed, &self.ple_key)?;
                    ple.value_proj
                        .matvec(&self.ops, &self.stream, &self.ple_embed, &self.ple_val)?;
                    self.ops.rmsnorm_grouped_f32_bf16w(
                        &self.stream,
                        &self.ple_key,
                        &ple.norm_key,
                        &self.ple_key_norm,
                        hc_count,
                        hidden,
                        true,
                        eps,
                        1.0,
                    )?;
                    self.ops.rmsnorm_grouped_f32_bf16w(
                        &self.stream,
                        &self.hc_streams,
                        &ple.norm_query,
                        &self.ple_query_norm,
                        hc_count,
                        hidden,
                        true,
                        eps,
                        1.0,
                    )?;
                    self.ops.ple_gated_value_f32(
                        &self.stream,
                        &self.ple_key_norm,
                        &self.ple_query_norm,
                        &self.ple_val,
                        &self.ple_gated,
                        hc_count,
                        hidden,
                    )?;
                    self.ops.rmsnorm_grouped_f32_bf16w(
                        &self.stream,
                        &self.ple_gated,
                        &ple.norm_conv,
                        &self.ple_gated_norm,
                        hc_count,
                        hidden,
                        true,
                        eps,
                        1.0,
                    )?;
                    self.ops.dilated_conv1d_step_f32_bf16w(
                        &self.stream,
                        &self.ple_gated_norm,
                        &ple.conv_state,
                        &ple.conv1d,
                        &self.ple_conv_out,
                        hc_count * hidden,
                        tc.ple_conv_kernel_size as u32,
                        tc.ngram_size as u32,
                    )?;
                    self.ops.vec_axpy_f32(
                        &self.stream,
                        &self.hc_streams,
                        &self.ple_gated,
                        1.0,
                        hc_count * hidden,
                    )?;
                    self.ops.vec_axpy_f32(
                        &self.stream,
                        &self.hc_streams,
                        &self.ple_conv_out,
                        1.0,
                        hc_count * hidden,
                    )?;
                });
            }

            measure!(hyper_connections_ms, {
                self.run_hc_pre(&self.layers[layer_idx].attn_hc)?;
            });

            match &self.layers[layer_idx].attn {
                GpuAttnWeights::Linear { pool_idx, w } => {
                    measure!(linear_attn_ms, {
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
                            self.ops.lin_in_proj_qkvzab_q4g64_f32(
                                &self.stream,
                                qq, qs, zq, zs, aq, as_, bq, bs,
                                &self.block_in,
                                &self.lin_qkv, &self.lin_z, &self.lin_a, &self.lin_b,
                                *mq, *mz, *ma, *mb, *k,
                            )?;
                        } else {
                            w.in_proj_qkv
                                .matvec(&self.ops, &self.stream, &self.block_in, &self.lin_qkv)?;
                            w.in_proj_z
                                .matvec(&self.ops, &self.stream, &self.block_in, &self.lin_z)?;
                            w.in_proj_a
                                .matvec(&self.ops, &self.stream, &self.block_in, &self.lin_a)?;
                            w.in_proj_b
                                .matvec(&self.ops, &self.stream, &self.block_in, &self.lin_b)?;
                        }
                        self.ops.causal_conv1d_step_f32_bf16w(
                            &self.stream,
                            &self.lin_qkv,
                            &self.linear_states.conv_states[*pool_idx],
                            &w.conv1d,
                            &self.lin_conv_out,
                            conv_ch,
                            tc.linear_conv_kernel_dim as u32,
                            true,
                        )?;
                        self.ops.deltanet_decay_beta_f32(
                            &self.stream,
                            &self.lin_a,
                            &self.lin_b,
                            &w.a_log,
                            &w.dt_bias,
                            &self.lin_decay,
                            &self.lin_beta,
                            tc.linear_num_value_heads as u32,
                        )?;
                        self.ops.gated_deltanet_rmsnorm_step_f32(
                            &self.stream,
                            &self.lin_conv_out,
                            &self.lin_decay,
                            &self.lin_beta,
                            &self.lin_z,
                            &w.norm,
                            &self.linear_states.ssm_states[*pool_idx],
                            &self.lin_norm_out,
                            tc.linear_num_key_heads as u32,
                            tc.linear_num_value_heads as u32,
                            eps,
                        )?;
                        w.out_proj.matvec(
                            &self.ops,
                            &self.stream,
                            &self.lin_norm_out,
                            &self.block_out,
                        )?;
                    });
                }
                GpuAttnWeights::Full { pool_idx, w } => {
                    measure!(full_attn_ms, {
                        let nqh = tc.num_attention_heads as u32;
                        let nkvh = tc.num_key_value_heads as u32;
                        let hd = tc.head_dim as u32;
                        let rot_dim =
                            ((tc.head_dim as f64) * tc.partial_rotary_factor).round() as u32;
                        let theta = tc.rope_parameters.rope_theta as f32;
                        w.q_proj.matvec(
                            &self.ops,
                            &self.stream,
                            &self.block_in,
                            &self.full_q_and_gate,
                        )?;
                        self.ops.split_q_gate_f32(
                            &self.stream,
                            &self.full_q_and_gate,
                            &self.full_q,
                            &self.full_gate,
                            nqh,
                            hd,
                        )?;
                        w.k_proj
                            .matvec(&self.ops, &self.stream, &self.block_in, &self.full_k)?;
                        w.v_proj
                            .matvec(&self.ops, &self.stream, &self.block_in, &self.full_v)?;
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
                        self.ops.kv_cache_append_f32(
                            &self.stream,
                            &self.full_k,
                            &self.full_v,
                            &self.kv_cache.k_caches[*pool_idx],
                            &self.kv_cache.v_caches[*pool_idx],
                            self.seq_pos as u32,
                            nkvh * hd,
                        )?;
                        self.ops.gqa_decode_attn_f32(
                            &self.stream,
                            &self.full_q,
                            &self.kv_cache.k_caches[*pool_idx],
                            &self.kv_cache.v_caches[*pool_idx],
                            &self.full_attn_out,
                            (self.seq_pos + 1) as u32,
                            nqh,
                            nkvh,
                            hd,
                            1.0 / (hd as f32).sqrt(),
                        )?;
                        self.ops.mul_sigmoid_inplace_f32(
                            &self.stream,
                            &self.full_attn_out,
                            &self.full_gate,
                            nqh * hd,
                        )?;
                        w.o_proj.matvec(
                            &self.ops,
                            &self.stream,
                            &self.full_attn_out,
                            &self.block_out,
                        )?;
                    });
                }
            }

            measure!(hyper_connections_ms, {
                self.ops.hc_broadcast_inject_f32(
                    &self.stream,
                    &self.hc_streams,
                    &self.block_out,
                    &self.hc_inj_logits,
                    hc_count,
                    hidden,
                )?;
                self.run_hc_pre(&self.layers[layer_idx].mlp_hc)?;
            });

            measure!(moe_routed_ms, {
                let mlp = &self.layers[layer_idx].mlp;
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
            });

            measure!(shared_expert_ms, {
                self.run_shared_expert(&self.layers[layer_idx].mlp)?;
            });

            measure!(hyper_connections_ms, {
                self.ops.hc_broadcast_inject_f32(
                    &self.stream,
                    &self.hc_streams,
                    &self.block_out,
                    &self.hc_inj_logits,
                    hc_count,
                    hidden,
                )?;
            });
        }

        self.seq_pos += 1;
        self.kv_cache.seq_len = self.seq_pos;

        measure!(hyper_connections_ms, {
            self.run_hc_pre(&self.final_hc_mixer)?;
        });
        measure!(lm_head_ms, {
            self.lm_head
                .matvec(&self.ops, &self.stream, &self.block_in, &self.logits_dev)?;
        });

        Ok(p)
    }
}

/// Complete host-RAM snapshot of the mutable hybrid state of `Qwen4Model`
/// (10-layer BF16 KV prefix + 30-layer Gated DeltaNet SSM/Conv1D + Layer 1 PLE + MTP KV + HC streams).
/// Typically ~63 MB base + ~20 KB/token (~83 MB @ 1K ctx, ~223 MB @ 8K ctx).
pub struct ModelStateCheckpoint {
    pub seq_pos: usize,
    pub rope_pos_delta: i32,
    pub kv_k: Vec<Vec<u8>>,
    pub kv_v: Vec<Vec<u8>>,
    pub ssm_states: Vec<Vec<u8>>,
    pub conv_states: Vec<Vec<u8>>,
    pub ple_states: Vec<(usize, Vec<u8>, [u32; 2])>,
    pub hc_streams: Vec<u8>,
    pub mtp_state: Option<(usize, Vec<u8>, Vec<u8>)>,
}

impl ModelStateCheckpoint {
    pub fn total_bytes(&self) -> usize {
        let kv: usize = self.kv_k.iter().map(|v| v.len()).sum::<usize>()
            + self.kv_v.iter().map(|v| v.len()).sum::<usize>();
        let lin: usize = self.ssm_states.iter().map(|v| v.len()).sum::<usize>()
            + self.conv_states.iter().map(|v| v.len()).sum::<usize>();
        let ple: usize = self.ple_states.iter().map(|(_, v, _)| v.len()).sum();
        let mtp: usize = self
            .mtp_state
            .as_ref()
            .map(|(_, k, v)| k.len() + v.len())
            .unwrap_or(0);
        kv + lin + ple + self.hc_streams.len() + mtp
    }
}

#[derive(Debug, Default, Clone)]
pub struct DecodeProfile {
    pub embed_and_ple_ms: f64,
    pub hyper_connections_ms: f64,
    pub linear_attn_ms: f64,
    pub full_attn_ms: f64,
    pub moe_routed_ms: f64,
    pub shared_expert_ms: f64,
    pub lm_head_ms: f64,
}

impl DecodeProfile {
    pub fn total_ms(&self) -> f64 {
        self.embed_and_ple_ms
            + self.hyper_connections_ms
            + self.linear_attn_ms
            + self.full_attn_ms
            + self.moe_routed_ms
            + self.shared_expert_ms
            + self.lm_head_ms
    }

    pub fn print(&self) {
        let tot = self.total_ms();
        println!("\n=== Decode Step GPU Profile ({:.2} ms total = {:.2} tok/s) ===", tot, 1000.0 / tot);
        for (name, ms) in [
            ("Linear Attention (30x)", self.linear_attn_ms),
            ("Hyper-Connections (81x)", self.hyper_connections_ms),
            ("MoE Routed Top-8 (40x)", self.moe_routed_ms),
            ("LM Head (248320x2048)", self.lm_head_ms),
            ("Full Attention (10x)", self.full_attn_ms),
            ("Shared Expert (40x)", self.shared_expert_ms),
            ("Embed + PLE (1x)", self.embed_and_ple_ms),
        ] {
            println!("  {:<26} {:6.2} ms  ({:5.1}%)", name, ms, ms / tot * 100.0);
        }
    }
}
