//! Qwen4-35B-A3B specialized forward engine.
//!
//! Architecture reservations for Phase 2 Multimodal:
//! - Unified `ModelInput::Embeddings` entry point (text tokens or spliced vision patch embeddings)
//! - Native 3D M-RoPE (`mrope_section = [11, 11, 10]`, `mrope_interleaved = true`)
//! - Modular vision tower loading

pub mod engine;
pub mod forward;
pub mod vision;

pub use engine::{DecodeScratchpad, ModelInput, Qwen4RuntimeState};
pub use forward::{ModelStateCheckpoint, Qwen4Model};
pub use vision::{EncodedImage, Qwen4VisionEncoder, RgbImage};
