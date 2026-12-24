//! Qwen4-35B-A3B 核心 GPU 推理引擎（按执行路径拆分为 6 个清晰子模块）：
//! - `weights.rs`     — GPU 权重结构（Q4_G64 / Q8_G32 / BF16）、PLE、MTP Head 与 Batch-2048 工作区
//! - `mod.rs`         — `Qwen4Model` 结构体定义、`.q4halo` 模型加载与状态重置
//! - `checkpoint.rs`  — 多会话混合状态（30 层 SSM + 10 层 BF16 KV + PLE + MTP）内存快照捕获与恢复
//! - `decode.rs`      — Batch-1 单 token 解码、全图 HIP Graph 捕获与逐组件耗时剖析
//! - `speculative.rs` — 1-Layer MTP 草稿与 Batch-2 / Batch-3 推测验证 HIP Graph 及双层无损回滚
//! - `prefill.rs`     — Batch-2048 原生 W4A8 INT8 WMMA Prefill 与 3D M-RoPE 视觉嵌入 Prefill

mod checkpoint;
mod decode;
mod prefill;
mod speculative;
pub mod weights;

use std::path::Path;

use anyhow::Result;
use qwen4_core::{
    FullAttentionKvCache, KvQuantMode, LinearAttentionStatePool, Qwen4Kernels,
    TOPK_CANDIDATES_PER_ROW,
};
use qwen4_hip::{DeviceBuffer, HipGraphExec, HipRuntime, HipStream};
use qwen4_weights::{LayerType, Q4HaloFile, Qwen4Config};

use crate::vision::Qwen4VisionEncoder;
pub use checkpoint::ModelStateCheckpoint;
pub use decode::DecodeProfile;
pub use weights::*;

pub const FLASH_DECODE_SPLITS: u32 = 80;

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
    pub(super) token_id_dev: DeviceBuffer,
    pub(super) pos_dev: DeviceBuffer,
    pub(super) rope_pos_t_dev: DeviceBuffer,
    pub(super) rope_pos_h_dev: DeviceBuffer,
    pub(super) rope_pos_w_dev: DeviceBuffer,
    pub(super) rope_pos2_dev: DeviceBuffer,
    pub(super) hc_streams: DeviceBuffer,      // [4, 2048]
    pub(super) hc_normed: DeviceBuffer,       // [4, 2048]
    pub(super) hc_lowrank: DeviceBuffer,      // [256]
    pub(super) hc_up_logits: DeviceBuffer,    // [4, 2048]
    pub(super) hc_inj_logits: DeviceBuffer,   // [4]
    pub(super) block_in: DeviceBuffer,        // [2048]
    pub(super) block_out: DeviceBuffer,       // [2048]
    // Linear attention scratch
    pub(super) lin_qkv: DeviceBuffer,         // [8192]
    pub(super) lin_conv_out: DeviceBuffer,    // [8192]
    pub(super) lin_z: DeviceBuffer,           // [4096]
    pub(super) lin_a: DeviceBuffer,           // [32]
    pub(super) lin_b: DeviceBuffer,           // [32]
    pub(super) lin_decay: DeviceBuffer,       // [32]
    pub(super) lin_beta: DeviceBuffer,        // [32]
    pub(super) lin_attn_out: DeviceBuffer,    // [4096]
    pub(super) lin_norm_out: DeviceBuffer,    // [4096]
    // Full attention scratch
    pub(super) full_q_and_gate: DeviceBuffer, // [8192]
    pub(super) full_q: DeviceBuffer,          // [4096]
    pub(super) full_gate: DeviceBuffer,       // [4096]
    pub(super) full_k: DeviceBuffer,          // [512]
    pub(super) full_v: DeviceBuffer,          // [512]
    pub(super) full_attn_out: DeviceBuffer,   // [4096]
    // Split-KV FlashDecoding scratch (~3.02 MB, supports up to Batch-3 x 16 heads x 64 splits)
    pub(super) flash_partial_o: DeviceBuffer, // [3, num_q_heads, FLASH_DECODE_SPLITS, 256]
    pub(super) flash_partial_m: DeviceBuffer, // [3, num_q_heads, FLASH_DECODE_SPLITS]
    pub(super) flash_partial_l: DeviceBuffer, // [3, num_q_heads, FLASH_DECODE_SPLITS]
    // MoE scratch
    pub(super) router_logits: DeviceBuffer,   // [256]
    pub(super) topk_indices: DeviceBuffer,    // [8] i32
    pub(super) topk_weights: DeviceBuffer,    // [8] f32
    pub(super) moe_inter: DeviceBuffer,       // [8, 512]
    pub(super) shared_gate_buf: DeviceBuffer, // [512]
    pub(super) shared_up_buf: DeviceBuffer,   // [512]
    pub(super) shared_act_buf: DeviceBuffer,  // [512]
    pub(super) shared_out_buf: DeviceBuffer,  // [2048]
    pub(super) shared_scalar: DeviceBuffer,   // [1]
    // PLE scratch
    pub(super) ple_embed: DeviceBuffer,       // [2048]
    pub(super) ple_key: DeviceBuffer,         // [8192]
    pub(super) ple_key_norm: DeviceBuffer,    // [8192]
    pub(super) ple_query_norm: DeviceBuffer,  // [8192]
    pub(super) ple_val: DeviceBuffer,         // [2048]
    pub(super) ple_gated: DeviceBuffer,       // [8192]
    pub(super) ple_gated_norm: DeviceBuffer,  // [8192]
    pub(super) ple_conv_out: DeviceBuffer,    // [8192]
    // Output logits & GPU argmax slot
    pub(super) logits_dev: DeviceBuffer,      // [248320]
    pub(super) argmax_out_dev: DeviceBuffer,  // [1] u32
    /// Captured full-model decode HIP Graph (40 layers + LM Head + Argmax in 1 launch!)
    pub(super) decode_graph: Option<HipGraphExec>,

    // Batch-2 Speculative Verify scratchpad buffers (~4 MB total)
    pub(super) token_ids2_dev: DeviceBuffer,      // [2] u32
    pub(super) pos2_dev: DeviceBuffer,            // [2] i32
    pub(super) hc_streams2: DeviceBuffer,         // [2, 4, 2048]
    pub(super) hc_normed2: DeviceBuffer,          // [2, 4, 2048]
    pub(super) hc_lowrank2: DeviceBuffer,         // [2, 256]
    pub(super) hc_up_logits2: DeviceBuffer,       // [2, 4, 2048]
    pub(super) hc_inj_logits2: DeviceBuffer,      // [2, 4]
    pub(super) block_in2: DeviceBuffer,           // [2, 2048]
    pub(super) block_out2: DeviceBuffer,          // [2, 2048]
    pub(super) lin_qkv2: DeviceBuffer,            // [2, 8192]
    pub(super) lin_conv_out2: DeviceBuffer,       // [2, 8192]
    pub(super) lin_z2: DeviceBuffer,              // [2, 4096]
    pub(super) lin_a2: DeviceBuffer,              // [2, 32]
    pub(super) lin_b2: DeviceBuffer,              // [2, 32]
    pub(super) lin_decay2: DeviceBuffer,          // [2, 32]
    pub(super) lin_beta2: DeviceBuffer,           // [2, 32]
    pub(super) lin_attn_out2: DeviceBuffer,       // [2, 4096]
    pub(super) lin_norm_out2: DeviceBuffer,       // [2, 4096]
    pub(super) full_q_and_gate2: DeviceBuffer,    // [2, 8192]
    pub(super) full_q2: DeviceBuffer,             // [2, 4096]
    pub(super) full_gate2: DeviceBuffer,          // [2, 4096]
    pub(super) full_k2: DeviceBuffer,             // [2, 512]
    pub(super) full_v2: DeviceBuffer,             // [2, 512]
    pub(super) full_attn_out2: DeviceBuffer,      // [2, 4096]
    pub(super) router_logits2: DeviceBuffer,      // [2, 256]
    pub(super) topk_indices2: DeviceBuffer,       // [2, 8] i32
    pub(super) topk_weights2: DeviceBuffer,       // [2, 8] f32
    pub(super) moe_inter2: DeviceBuffer,          // [2, 8, 512]
    pub(super) shared_act_buf2: DeviceBuffer,     // [2, 512]
    pub(super) shared_scalar2: DeviceBuffer,      // [2]
    pub(super) ple_embed2: DeviceBuffer,          // [2, 2048]
    pub(super) ple_key2: DeviceBuffer,            // [2, 8192]
    pub(super) ple_key_norm2: DeviceBuffer,       // [2, 8192]
    pub(super) ple_query_norm2: DeviceBuffer,     // [2, 8192]
    pub(super) ple_val2: DeviceBuffer,            // [2, 2048]
    pub(super) ple_gated2: DeviceBuffer,          // [2, 8192]
    pub(super) ple_gated_norm2: DeviceBuffer,     // [2, 8192]
    pub(super) ple_conv_out2: DeviceBuffer,       // [2, 8192]
    pub(super) logits2_dev: DeviceBuffer,         // [2, 248320]
    pub(super) argmax2_out_dev: DeviceBuffer,     // [2] u32
    /// Captured full-model Batch-2 Verify HIP Graph (40 layers + LM Head + Argmax2 in 1 launch!)
    pub(super) verify2_graph: Option<HipGraphExec>,
    /// Captured full-model Batch-3 Verify HIP Graph for Multi-Step MTP K=2 (reuses `prefill_scratch`)
    pub(super) verify3_graph: Option<HipGraphExec>,
    /// Captured full-model Batch-6 Verify HIP Graph for Prompt-Lookup / K=5 (reuses `prefill_scratch`)
    pub(super) verify6_graph: Option<HipGraphExec>,
    pub(super) verify6_qkv_save: Vec<DeviceBuffer>,      // 30 x [6, 8192] f32 (~5.9 MB)
    pub(super) verify6_conv_out_save: Vec<DeviceBuffer>, // 30 x [6, 8192] f32 (~5.9 MB)
    pub(super) verify6_decay_save: Vec<DeviceBuffer>,    // 30 x [6, 32] f32
    pub(super) verify6_beta_save: Vec<DeviceBuffer>,     // 30 x [6, 32] f32
    pub(super) verify6_ple_norm_save: DeviceBuffer,      // [6, 8192] f32 (~196 KB)
    pub(super) logits3_dev: DeviceBuffer,                // [6, vocab] f32 (shared by Verify3 & Verify6!)
    pub(super) argmax3_out_dev: DeviceBuffer,            // [6] u32
    pub(super) pos3_dev: DeviceBuffer,                   // [6] i32
    pub(super) topk_idx_dev: DeviceBuffer,               // [6, 512] u32
    pub(super) topk_val_dev: DeviceBuffer,               // [6, 512] f32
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
        Self::load_q4halo_with_kv_quant(q4halo_path, model_dir, max_seq_len, KvQuantMode::Bf16)
    }

    pub fn load_q4halo_with_kv_quant(
        q4halo_path: impl AsRef<Path>,
        model_dir: impl AsRef<Path>,
        max_seq_len: usize,
        kv_quant: KvQuantMode,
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
        let mtp = GpuMtpHead::try_load(&rt, &file, &config, max_seq_len, kv_quant)?;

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

        let kv_cache = FullAttentionKvCache::allocate_with_quant(
            &rt,
            full_idx,
            max_seq_len,
            tc.num_key_value_heads,
            tc.head_dim,
            kv_quant,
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
        let num_q_heads = tc.num_attention_heads;
        let head_dim = tc.head_dim;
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
            flash_partial_o: rt.alloc_device(
                6 * num_q_heads * (FLASH_DECODE_SPLITS as usize) * head_dim * 4,
            )?,
            flash_partial_m: rt.alloc_device(
                6 * num_q_heads * (FLASH_DECODE_SPLITS as usize) * 4,
            )?,
            flash_partial_l: rt.alloc_device(
                6 * num_q_heads * (FLASH_DECODE_SPLITS as usize) * 4,
            )?,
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
            verify6_graph: None,
            verify6_qkv_save: (0..linear_idx)
                .map(|_| rt.alloc_device(6 * conv_channels * 4))
                .collect::<Result<Vec<_>, _>>()?,
            verify6_conv_out_save: (0..linear_idx)
                .map(|_| rt.alloc_device(6 * conv_channels * 4))
                .collect::<Result<Vec<_>, _>>()?,
            verify6_decay_save: (0..linear_idx)
                .map(|_| rt.alloc_device(6 * lin_v_heads * 4))
                .collect::<Result<Vec<_>, _>>()?,
            verify6_beta_save: (0..linear_idx)
                .map(|_| rt.alloc_device(6 * lin_v_heads * 4))
                .collect::<Result<Vec<_>, _>>()?,
            verify6_ple_norm_save: rt.alloc_device(6 * hc_hidden * 4)?,
            logits3_dev: rt.alloc_device(6 * vocab_size * 4)?,
            argmax3_out_dev: rt.alloc_device(6 * 4)?,
            pos3_dev: rt.alloc_device(6 * 4)?,
            topk_idx_dev: rt.alloc_device(6 * TOPK_CANDIDATES_PER_ROW * 4)?,
            topk_val_dev: rt.alloc_device(6 * TOPK_CANDIDATES_PER_ROW * 4)?,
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
        self.stream.synchronize()?;
        self.kv_cache.reset();
        self.linear_states.reset_on(&self.stream)?;
        self.hc_streams.zero_on(&self.stream)?;
        for layer in &mut self.layers {
            if let Some(ref mut ple) = layer.ple {
                ple.reset_on(&self.stream)?;
            }
        }
        self.stream.synchronize()?;
        if let Some(ref mut mtp) = self.mtp {
            mtp.seq_pos = 0;
        }
        self.seq_pos = 0;
        self.rope_pos_delta = 0;
        Ok(())
    }

    // ==================== 统一 KV 量化派发辅助（支持 BF16 / Q8 / Q4WHT）====================

    pub(super) fn append_kv_layer(
        &self,
        pool_idx: usize,
        k_new: &DeviceBuffer,
        v_new: &DeviceBuffer,
        pos_dev: Option<&DeviceBuffer>,
        fixed_base_pos: u32,
        batch: u32,
    ) -> Result<()> {
        let nkvh = self.config.text_config.num_key_value_heads as u32;
        let hd = self.config.text_config.head_dim as u32;
        match self.kv_cache.quant_mode {
            KvQuantMode::Bf16 => match (pos_dev, batch) {
                (Some(p), 1) => self.ops.kv_cache_append_posptr_f32(
                    &self.stream,
                    k_new,
                    v_new,
                    &self.kv_cache.k_caches[pool_idx],
                    &self.kv_cache.v_caches[pool_idx],
                    p,
                    nkvh * hd,
                )?,
                (Some(p), 2) => self.ops.kv_cache_append2_posptr_f32(
                    &self.stream,
                    k_new,
                    v_new,
                    &self.kv_cache.k_caches[pool_idx],
                    &self.kv_cache.v_caches[pool_idx],
                    p,
                    nkvh * hd,
                )?,
                (Some(p), 3) => self.ops.kv_cache_append3_posptr_f32(
                    &self.stream,
                    k_new,
                    v_new,
                    &self.kv_cache.k_caches[pool_idx],
                    &self.kv_cache.v_caches[pool_idx],
                    p,
                    nkvh * hd,
                )?,
                (Some(p), 6) => self.ops.kv_cache_append6_posptr_f32(
                    &self.stream,
                    k_new,
                    v_new,
                    &self.kv_cache.k_caches[pool_idx],
                    &self.kv_cache.v_caches[pool_idx],
                    p,
                    nkvh * hd,
                )?,
                (None, 1) => self.ops.kv_cache_append_f32(
                    &self.stream,
                    k_new,
                    v_new,
                    &self.kv_cache.k_caches[pool_idx],
                    &self.kv_cache.v_caches[pool_idx],
                    fixed_base_pos,
                    nkvh * hd,
                )?,
                _ => self.ops.kv_cache_append_batch_f32(
                    &self.stream,
                    k_new,
                    v_new,
                    &self.kv_cache.k_caches[pool_idx],
                    &self.kv_cache.v_caches[pool_idx],
                    fixed_base_pos,
                    batch,
                    nkvh * hd,
                )?,
            },
            mode => self.ops.kv_cache_append_quant_f32(
                &self.stream,
                k_new,
                v_new,
                &self.kv_cache.k_caches[pool_idx],
                &self.kv_cache.k_scales[pool_idx],
                &self.kv_cache.v_caches[pool_idx],
                &self.kv_cache.v_scales[pool_idx],
                pos_dev,
                fixed_base_pos,
                batch,
                nkvh,
                mode,
            )?,
        }
        Ok(())
    }

    pub(super) fn flash_decode_layer(
        &self,
        pool_idx: usize,
        q: &DeviceBuffer,
        out: &DeviceBuffer,
        pos_dev: Option<&DeviceBuffer>,
        fixed_seq_len: u32,
        batch_tokens: u32,
    ) -> Result<()> {
        let tc = &self.config.text_config;
        let nqh = tc.num_attention_heads as u32;
        let nkvh = tc.num_key_value_heads as u32;
        let scale = 1.0 / (tc.head_dim as f32).sqrt();
        match self.kv_cache.quant_mode {
            KvQuantMode::Bf16 => self.ops.gqa_flash_decode_f32(
                &self.stream,
                q,
                &self.kv_cache.k_caches[pool_idx],
                &self.kv_cache.v_caches[pool_idx],
                out,
                &self.flash_partial_o,
                &self.flash_partial_m,
                &self.flash_partial_l,
                pos_dev,
                fixed_seq_len,
                batch_tokens,
                nqh,
                nkvh,
                FLASH_DECODE_SPLITS,
                scale,
            )?,
            mode => self.ops.gqa_flash_decode_quant_f32(
                &self.stream,
                q,
                &self.kv_cache.k_caches[pool_idx],
                &self.kv_cache.k_scales[pool_idx],
                &self.kv_cache.v_caches[pool_idx],
                &self.kv_cache.v_scales[pool_idx],
                out,
                &self.flash_partial_o,
                &self.flash_partial_m,
                &self.flash_partial_l,
                pos_dev,
                fixed_seq_len,
                batch_tokens,
                nqh,
                nkvh,
                FLASH_DECODE_SPLITS,
                mode,
                scale,
            )?,
        }
        Ok(())
    }

    pub(super) fn prefill_attn_layer(
        &self,
        pool_idx: usize,
        q: &DeviceBuffer,
        out: &DeviceBuffer,
        base_pos: u32,
        batch: u32,
    ) -> Result<()> {
        let tc = &self.config.text_config;
        let nqh = tc.num_attention_heads as u32;
        let nkvh = tc.num_key_value_heads as u32;
        let hd = tc.head_dim as u32;
        let scale = 1.0 / (hd as f32).sqrt();
        match self.kv_cache.quant_mode {
            KvQuantMode::Bf16 => self.ops.gqa_causal_attn_batch_f32(
                &self.stream,
                q,
                &self.kv_cache.k_caches[pool_idx],
                &self.kv_cache.v_caches[pool_idx],
                out,
                base_pos,
                batch,
                nqh,
                nkvh,
                hd,
                scale,
            )?,
            mode => {
                // 长上下文小增量 Prefill（如 B=1..256 @ base_pos>=2K）单块 Grid 仅 2..64 个 block，
                // 无法打满 8060S 的 40 CUs；自动切 Split-KV 并行打满 128..192 blocks！
                let num_splits = if base_pos >= 2048
                    && (1..=256).contains(&batch)
                    && hd == 256
                    && nqh == nkvh * 8
                {
                    let base_blocks = nkvh * batch.div_ceil(8);
                    let target = 160u32.div_ceil(base_blocks);
                    let max_by_buf = (weights::SPLITKV_PREFILL_MAX_TOKEN_SPLITS / batch).min(64);
                    let max_by_kv = (base_pos + batch) / 512;
                    target.min(max_by_buf).min(max_by_kv)
                } else {
                    1
                };
                if num_splits >= 2 {
                    self.ops.gqa_causal_attn_batch_quant_splitkv_f32(
                        &self.stream,
                        q,
                        &self.kv_cache.k_caches[pool_idx],
                        &self.kv_cache.k_scales[pool_idx],
                        &self.kv_cache.v_caches[pool_idx],
                        &self.kv_cache.v_scales[pool_idx],
                        &self.prefill_scratch.splitkv_prefill_o,
                        &self.prefill_scratch.splitkv_prefill_m,
                        &self.prefill_scratch.splitkv_prefill_l,
                        out,
                        base_pos,
                        batch,
                        nqh,
                        nkvh,
                        num_splits,
                        mode,
                        scale,
                    )?;
                } else {
                    self.ops.gqa_causal_attn_batch_quant_f32(
                        &self.stream,
                        q,
                        &self.kv_cache.k_caches[pool_idx],
                        &self.kv_cache.k_scales[pool_idx],
                        &self.kv_cache.v_caches[pool_idx],
                        &self.kv_cache.v_scales[pool_idx],
                        out,
                        base_pos,
                        batch,
                        nqh,
                        nkvh,
                        mode,
                        scale,
                    )?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn append_kv_mtp(
        &self,
        mtp: &GpuMtpHead,
        k_new: &DeviceBuffer,
        v_new: &DeviceBuffer,
        pos_dev: Option<&DeviceBuffer>,
        fixed_base_pos: u32,
        batch: u32,
    ) -> Result<()> {
        let nkvh = self.config.text_config.num_key_value_heads as u32;
        let hd = self.config.text_config.head_dim as u32;
        match mtp.quant_mode {
            KvQuantMode::Bf16 => match pos_dev {
                Some(p) => self.ops.kv_cache_append_posptr_f32(
                    &self.stream,
                    k_new,
                    v_new,
                    &mtp.k_cache,
                    &mtp.v_cache,
                    p,
                    nkvh * hd,
                )?,
                None => self.ops.kv_cache_append_batch_f32(
                    &self.stream,
                    k_new,
                    v_new,
                    &mtp.k_cache,
                    &mtp.v_cache,
                    fixed_base_pos,
                    batch,
                    nkvh * hd,
                )?,
            },
            mode => self.ops.kv_cache_append_quant_f32(
                &self.stream,
                k_new,
                v_new,
                &mtp.k_cache,
                mtp.k_scales.as_ref().unwrap(),
                &mtp.v_cache,
                mtp.v_scales.as_ref().unwrap(),
                pos_dev,
                fixed_base_pos,
                batch,
                nkvh,
                mode,
            )?,
        }
        Ok(())
    }

    pub(super) fn flash_decode_mtp(
        &self,
        mtp: &GpuMtpHead,
        q: &DeviceBuffer,
        out: &DeviceBuffer,
        pos_dev: &DeviceBuffer,
    ) -> Result<()> {
        let tc = &self.config.text_config;
        let nqh = tc.num_attention_heads as u32;
        let nkvh = tc.num_key_value_heads as u32;
        let scale = 1.0 / (tc.head_dim as f32).sqrt();
        match mtp.quant_mode {
            KvQuantMode::Bf16 => self.ops.gqa_flash_decode_f32(
                &self.stream,
                q,
                &mtp.k_cache,
                &mtp.v_cache,
                out,
                &self.flash_partial_o,
                &self.flash_partial_m,
                &self.flash_partial_l,
                Some(pos_dev),
                0,
                1,
                nqh,
                nkvh,
                FLASH_DECODE_SPLITS,
                scale,
            )?,
            mode => self.ops.gqa_flash_decode_quant_f32(
                &self.stream,
                q,
                &mtp.k_cache,
                mtp.k_scales.as_ref().unwrap(),
                &mtp.v_cache,
                mtp.v_scales.as_ref().unwrap(),
                out,
                &self.flash_partial_o,
                &self.flash_partial_m,
                &self.flash_partial_l,
                Some(pos_dev),
                0,
                1,
                nqh,
                nkvh,
                FLASH_DECODE_SPLITS,
                mode,
                scale,
            )?,
        }
        Ok(())
    }

    pub(super) fn read_topk_rows(&self, rows: usize) -> Result<Vec<Vec<(u32, f32)>>> {
        let k = TOPK_CANDIDATES_PER_ROW;
        let mut idx = vec![0u32; rows * k];
        let mut val = vec![0.0f32; rows * k];
        unsafe {
            self.topk_idx_dev.copy_to_slice_async_on(&self.stream, &mut idx)?;
            self.topk_val_dev.copy_to_slice_async_on(&self.stream, &mut val)?;
        }
        self.stream.synchronize()?;
        Ok((0..rows)
            .map(|r| {
                let off = r * k;
                (0..k).map(|j| (idx[off + j], val[off + j])).collect()
            })
            .collect())
    }

    /// Pre-fault all mmap'd PLE N-gram shards into the OS page cache so cold Prefill & Decode
    /// never stall on NVMe random 4 KB page faults. Returns `Some((total_bytes, shard_count, secs))`.
    pub fn warmup_ple_ngram(&self) -> Option<(usize, usize, f64)> {
        for layer in &self.layers {
            if let Some(ref ple) = layer.ple {
                return Some(ple.warmup_ngram_cache());
            }
        }
        None
    }
}
