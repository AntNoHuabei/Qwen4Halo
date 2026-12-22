//! Weight loading (`safetensors`), `Qwen4-35B-A3B` config parsing, and `.q4halo` format spec.

pub mod config;
pub mod q4halo;
pub mod quant;
pub mod safetensors;

pub use config::{LayerType, MtpConfig, Qwen4Config, RopeParameters, TextConfig, VisionConfig};
pub use q4halo::{
    LayoutKind, PackProfile, Q4HaloError, Q4HaloFile, Q4HaloManifest, Q4HaloSectionId,
    Q4HaloTensorEntry, Q4HaloWriter, QuantFormat, pack_safetensors_to_q4halo,
};
pub use quant::{
    Q4_GROUP_SIZE, Q8_GROUP_SIZE, QuantizedQ4G64, QuantizedQ8G32, dequantize_q4g64,
    dequantize_q8g32, quantize_bf16_to_q4g64, quantize_bf16_to_q8g32, quantize_f32_to_q4g64,
    quantize_f32_to_q8g32,
};
pub use safetensors::{DType, SafetensorsError, SafetensorsIndex, SafetensorsShard, TensorMeta, WeightSection};
