use anyhow::Result;
use qwen4_core::{FullAttentionKvCache, LinearAttentionStatePool, Qwen4Kernels};
use qwen4_hip::{DeviceBuffer, HipRuntime, HipStream};
use qwen4_weights::{LayerType, Qwen4Config};

/// Unified multimodal-ready input for the 40-layer Qwen4 language backbone.
///
/// - Phase 1 (text-only): callers pass `TextTokens`, which looks up `embed_tokens` and
///   sets `pos_t == pos_h == pos_w` (degenerating 3D M-RoPE to exact 1D RoPE).
/// - Phase 2 (vision/video): the vision tower encodes image/video patches, splices them
///   at `image_token_id`/`video_token_id` positions, and feeds `Embeddings` with true
///   3D `(pos_t, pos_h, pos_w)` coordinates — zero changes required in the 40-layer backbone.
pub enum ModelInput<'a> {
    TextTokens {
        token_ids: &'a [u32],
        start_pos: i32,
    },
    Embeddings {
        /// Device buffer of shape `[num_tokens, hidden_size]` in FP32.
        hidden_states: &'a DeviceBuffer,
        num_tokens: usize,
        pos_t: &'a [i32],
        pos_h: &'a [i32],
        pos_w: &'a [i32],
    },
}

/// Reusable GPU scratchpad buffers for single-token Decode (zero per-step allocations).
pub struct DecodeScratchpad {
    /// 4-stream Hyper-Connections residual state: `[hc_count, hidden_size]` FP32
    pub hc_streams_a: DeviceBuffer,
    pub hc_streams_b: DeviceBuffer,
    /// Active single-stream input/output to Attention or MoE block: `[hidden_size]` FP32
    pub block_in: DeviceBuffer,
    pub block_out: DeviceBuffer,
    /// Q / K / V projection buffers for Full Attention
    pub q_buf: DeviceBuffer,
    pub k_buf: DeviceBuffer,
    pub v_buf: DeviceBuffer,
    /// MoE router logits `[num_experts]`, top-k indices `[top_k]`, weights `[top_k]`, hidden `[top_k, inter]`
    pub router_logits: DeviceBuffer,
    pub topk_indices: DeviceBuffer,
    pub topk_weights: DeviceBuffer,
    pub moe_inter: DeviceBuffer,
    /// Output logits `[vocab_size]` FP32
    pub logits: DeviceBuffer,
}

impl DecodeScratchpad {
    pub fn allocate(rt: &HipRuntime, cfg: &Qwen4Config) -> Result<Self> {
        let tc = &cfg.text_config;
        let f32_sz = std::mem::size_of::<f32>();
        let i32_sz = std::mem::size_of::<i32>();

        Ok(Self {
            hc_streams_a: rt.alloc_device(tc.hc_count * tc.hidden_size * f32_sz)?,
            hc_streams_b: rt.alloc_device(tc.hc_count * tc.hidden_size * f32_sz)?,
            block_in: rt.alloc_device(tc.hidden_size * f32_sz)?,
            block_out: rt.alloc_device(tc.hidden_size * f32_sz)?,
            q_buf: rt.alloc_device(tc.num_attention_heads * tc.head_dim * f32_sz)?,
            k_buf: rt.alloc_device(tc.num_key_value_heads * tc.head_dim * f32_sz)?,
            v_buf: rt.alloc_device(tc.num_key_value_heads * tc.head_dim * f32_sz)?,
            router_logits: rt.alloc_device(tc.num_experts * f32_sz)?,
            topk_indices: rt.alloc_device(tc.num_experts_per_tok * i32_sz)?,
            topk_weights: rt.alloc_device(tc.num_experts_per_tok * f32_sz)?,
            moe_inter: rt.alloc_device(tc.num_experts_per_tok * tc.moe_intermediate_size * f32_sz)?,
            logits: rt.alloc_device(tc.vocab_size * f32_sz)?,
        })
    }

    pub fn total_bytes(&self) -> usize {
        self.hc_streams_a.len()
            + self.hc_streams_b.len()
            + self.block_in.len()
            + self.block_out.len()
            + self.q_buf.len()
            + self.k_buf.len()
            + self.v_buf.len()
            + self.router_logits.len()
            + self.topk_indices.len()
            + self.topk_weights.len()
            + self.moe_inter.len()
            + self.logits.len()
    }
}

/// Complete GPU runtime state for a Qwen4-35B-A3B inference session.
pub struct Qwen4RuntimeState {
    pub config: Qwen4Config,
    pub runtime: HipRuntime,
    pub stream: HipStream,
    pub kernels: Qwen4Kernels,
    pub kv_cache: FullAttentionKvCache,
    pub linear_states: LinearAttentionStatePool,
    pub scratch: DecodeScratchpad,
    /// Maps global layer index `0..40` -> `(LayerType, local_pool_index)`
    pub layer_schedule: Vec<(LayerType, usize)>,
}

impl Qwen4RuntimeState {
    pub fn new(rt: HipRuntime, config: Qwen4Config, max_seq_len: usize) -> Result<Self> {
        let tc = &config.text_config;
        let stream = rt.create_stream()?;
        let kernels = Qwen4Kernels::load(&rt)?;

        let num_full = config.num_full_layers();
        let num_linear = config.num_linear_layers();

        let kv_cache = FullAttentionKvCache::allocate(
            &rt,
            num_full,
            max_seq_len,
            tc.num_key_value_heads,
            tc.head_dim,
        )?;

        // Linear-Attn conv1d channel width = Q + K + V = (16*128) + (16*128) + (32*128) = 8192
        let conv_channels = tc.linear_num_key_heads * tc.linear_key_head_dim * 2
            + tc.linear_num_value_heads * tc.linear_value_head_dim;

        let linear_states = LinearAttentionStatePool::allocate(
            &rt,
            num_linear,
            tc.linear_num_value_heads,
            tc.linear_key_head_dim,
            tc.linear_value_head_dim,
            conv_channels,
            tc.linear_conv_kernel_dim,
        )?;

        let scratch = DecodeScratchpad::allocate(&rt, &config)?;

        let mut layer_schedule = Vec::with_capacity(tc.num_hidden_layers);
        let mut full_idx = 0usize;
        let mut linear_idx = 0usize;
        for &lt in &tc.layer_types {
            match lt {
                LayerType::LinearAttention => {
                    layer_schedule.push((lt, linear_idx));
                    linear_idx += 1;
                }
                LayerType::FullAttention => {
                    layer_schedule.push((lt, full_idx));
                    full_idx += 1;
                }
            }
        }

        Ok(Self {
            config,
            runtime: rt,
            stream,
            kernels,
            kv_cache,
            linear_states,
            scratch,
            layer_schedule,
        })
    }

    pub fn reset_sequence(&mut self) -> Result<()> {
        self.kv_cache.reset();
        self.linear_states.reset()?;
        Ok(())
    }

    pub fn total_state_bytes(&self) -> usize {
        self.kv_cache.total_bytes() + self.linear_states.total_bytes() + self.scratch.total_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn allocate_full_qwen4_runtime_state_and_verify_hc_kernel() {
        let model_dir = PathBuf::from(r"D:\models\Qwen4-35B-A3B");
        if !model_dir.join("config.json").is_file() {
            return;
        }
        let cfg = Qwen4Config::from_model_dir(&model_dir).unwrap();
        let rt = HipRuntime::init(0).unwrap();
        let state = Qwen4RuntimeState::new(rt, cfg, 4096).unwrap();

        assert_eq!(state.layer_schedule.len(), 40);
        assert_eq!(state.kv_cache.num_full_layers, 10);
        assert_eq!(state.linear_states.num_linear_layers, 30);

        // Verify 4-stream Hyper-Connections mix + block inject kernel on real 8060S
        let hc = 4usize;
        let hidden = state.config.text_config.hidden_size;
        let streams_in: Vec<f32> = (0..hc * hidden).map(|i| ((i % 19) as f32) * 0.1 - 0.9).collect();
        let block_out: Vec<f32> = (0..hidden).map(|i| ((i % 13) as f32) * 0.05).collect();
        let mix_mat: Vec<f32> = vec![
            0.7, 0.1, 0.1, 0.1, //
            0.1, 0.7, 0.1, 0.1, //
            0.1, 0.1, 0.7, 0.1, //
            0.1, 0.1, 0.1, 0.7,
        ];
        let inject_w: Vec<f32> = vec![0.4, 0.3, 0.2, 0.1];

        let mix_dev = state.runtime.alloc_device(mix_mat.len() * 4).unwrap();
        let inj_dev = state.runtime.alloc_device(inject_w.len() * 4).unwrap();
        state.scratch.hc_streams_a.copy_from_slice(&streams_in).unwrap();
        state.scratch.block_out.copy_from_slice(&block_out).unwrap();
        mix_dev.copy_from_slice(&mix_mat).unwrap();
        inj_dev.copy_from_slice(&inject_w).unwrap();

        state
            .kernels
            .hc_mix_inject_f32(
                &state.stream,
                &state.scratch.hc_streams_a,
                &mix_dev,
                Some(&inj_dev),
                Some(&state.scratch.block_out),
                &state.scratch.hc_streams_b,
                hc as u32,
                hidden as u32,
            )
            .unwrap();
        state.stream.synchronize().unwrap();

        let mut streams_out = vec![0.0f32; hc * hidden];
        state.scratch.hc_streams_b.copy_to_slice(&mut streams_out).unwrap();

        let mut max_err = 0.0f32;
        for s in 0..hc {
            for d in 0..hidden {
                let mut exp = inject_w[s] * block_out[d];
                for r in 0..hc {
                    exp += mix_mat[s * hc + r] * streams_in[r * hidden + d];
                }
                max_err = max_err.max((streams_out[s * hidden + d] - exp).abs());
            }
        }
        assert!(max_err < 1e-5, "HC mix+inject max_err={max_err}");
    }
}
