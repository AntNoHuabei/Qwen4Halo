//! Weight loading (`safetensors`), `Qwen4-35B-A3B` config parsing, and `.q4halo` format spec.

pub mod config;
pub mod q4halo;
pub mod safetensors;

pub use config::{LayerType, MtpConfig, Qwen4Config, RopeParameters, TextConfig, VisionConfig};
pub use q4halo::{LayoutKind, Q4HaloManifest, Q4HaloSectionId, Q4HaloTensorEntry, QuantFormat};
pub use safetensors::{DType, SafetensorsError, SafetensorsIndex, SafetensorsShard, TensorMeta, WeightSection};
