use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("Failed to read config file {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("Failed to parse config.json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Invalid Qwen4 config: {0}")]
    Validation(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerType {
    LinearAttention,
    FullAttention,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RopeParameters {
    pub mrope_interleaved: bool,
    pub mrope_section: [usize; 3],
    pub partial_rotary_factor: f64,
    pub rope_theta: f64,
    pub rope_type: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MtpConfig {
    pub hybrid: bool,
    pub layer_types: Vec<LayerType>,
    pub mtp_use_hidden_state_from_layer: Option<usize>,
    pub num_hidden_layers: usize,
    pub rope_theta: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextConfig {
    pub model_type: String,
    pub dtype: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub layer_types: Vec<LayerType>,
    pub full_attention_interval: usize,

    // Full attention + Indexer sparse attention
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub attention_bias: bool,
    pub partial_rotary_factor: f64,
    pub rope_parameters: RopeParameters,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub indexer_head_dim: usize,
    pub indexer_kv_heads: usize,
    pub indexer_n_heads: usize,

    // Linear attention (Gated DeltaNet / Mamba-style)
    pub linear_conv_kernel_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_value_head_dim: usize,
    pub mamba_ssm_dtype: String,
    pub output_gate_type: String,

    // MoE
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub hidden_act: String,

    // Hyper-Connections (4-stream residual)
    pub hc_count: usize,
    pub hc_lowrank: usize,

    // N-gram / Per-Layer Embedding (PLE)
    pub ngram_size: usize,
    pub ngram_vocab_size_base: usize,
    pub heads_per_ngram: usize,
    pub make_ngram_vocab_size_divisible_by: usize,
    pub split_ngram_parts: usize,
    pub ple_conv_kernel_size: usize,
    pub ple_embed_dim: usize,
    pub ple_layer_ids: Vec<usize>,

    // MTP
    pub mtp: Option<MtpConfig>,
    pub mtp_num_hidden_layers: usize,
    pub mtp_use_dedicated_embeddings: bool,

    // Context & norms
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub tie_word_embeddings: bool,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub pad_token_id: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisionConfig {
    pub model_type: String,
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub out_hidden_size: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub temporal_patch_size: usize,
    pub in_channels: usize,
    pub num_position_embeddings: usize,
    pub hidden_act: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4Config {
    pub architectures: Vec<String>,
    pub model_type: String,
    pub language_model_only: bool,
    pub tie_word_embeddings: bool,
    pub image_token_id: Option<u32>,
    pub video_token_id: Option<u32>,
    pub vision_start_token_id: Option<u32>,
    pub vision_end_token_id: Option<u32>,
    pub text_config: TextConfig,
    pub vision_config: Option<VisionConfig>,
}

impl Qwen4Config {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let path_ref = path.as_ref();
        let raw = fs::read_to_string(path_ref).map_err(|source| ConfigError::Io {
            path: path_ref.display().to_string(),
            source,
        })?;
        let cfg: Self = serde_json::from_str(&raw)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_model_dir(dir: impl AsRef<Path>) -> Result<Self, ConfigError> {
        Self::from_file(dir.as_ref().join("config.json"))
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        let tc = &self.text_config;
        if tc.layer_types.len() != tc.num_hidden_layers {
            return Err(ConfigError::Validation(format!(
                "layer_types len ({}) != num_hidden_layers ({})",
                tc.layer_types.len(),
                tc.num_hidden_layers
            )));
        }
        let mrope_sum: usize = tc.rope_parameters.mrope_section.iter().sum();
        let rotary_dim = ((tc.head_dim as f64) * tc.partial_rotary_factor).round() as usize;
        if mrope_sum * 2 != rotary_dim {
            return Err(ConfigError::Validation(format!(
                "2 * sum(mrope_section) ({}) != rotary_dim ({})",
                mrope_sum * 2,
                rotary_dim
            )));
        }
        Ok(())
    }

    pub fn num_linear_layers(&self) -> usize {
        self.text_config
            .layer_types
            .iter()
            .filter(|&&t| t == LayerType::LinearAttention)
            .count()
    }

    pub fn num_full_layers(&self) -> usize {
        self.text_config
            .layer_types
            .iter()
            .filter(|&&t| t == LayerType::FullAttention)
            .count()
    }
}
