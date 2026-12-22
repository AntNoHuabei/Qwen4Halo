//! Weight loading (`safetensors`) and `.q4halo` hardware-aligned packed format.
//!
//! Planned modules:
//! - `config`: Parse `Qwen4-35B-A3B` `config.json` (text, MoE, linear attn, full attn + indexer, M-RoPE, MTP, vision).
//! - `safetensors`: Zero-copy `mmap` reader for official BF16 checkpoints.
//! - `q4halo`: Sectioned container (`text_core`, `ngram_ple`, `mtp`, `vision`) with Wave32/WMMA pre-swizzled Q8/Group-Q4 weights.

pub fn placeholder() {}
