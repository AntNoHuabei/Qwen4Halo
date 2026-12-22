//! `.q4halo` hardware-aligned sectioned weight container specification.
//!
//! Designed specifically for AMD Strix Halo (`gfx1151`, Wave32, 128-bit `uint4` loads,
//! 16x16x16 WMMA tiles) and 128 GB Unified Memory:
//! - Independent mmap-able sections: `TextCore`, `NgramPle`, `Mtp`, `Vision` (Phase 2).
//! - All tensor payloads are 256-byte aligned for zero-copy `mmap` / UMA GPU direct reads.
//! - Supports exact mixed precision: BF16/F16/F32 sensitive layers + Q8_0 + Group-INT4 (`G=64`).

use serde::{Deserialize, Serialize};

pub const Q4HALO_MAGIC: &[u8; 8] = b"Q4HALO01";
pub const Q4HALO_VERSION: u32 = 1;
pub const Q4HALO_ALIGNMENT: u64 = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Q4HaloSectionId {
    TextCore,
    NgramPle,
    Mtp,
    Vision,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantFormat {
    /// Raw FP32 (e.g. `mamba_ssm_dtype` / sensitive norms)
    F32,
    /// Raw BF16 (exact reference weights)
    BF16,
    /// Raw FP16 (sensitive small layers: Router, HC, Indexer, Norms)
    F16,
    /// Per-row / group-32 symmetric INT8 with FP16 scale (Wave32 aligned)
    Q8G32,
    /// Group-64 symmetric INT4 with FP16 scale, pre-swizzled for Wave32 `uint4` + WMMA
    Q4G64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayoutKind {
    RowMajor,
    /// Pre-swizzled for RDNA 3.5 Wave32 128-bit coalesced GEMV loads
    Wave32Gemv,
    /// Pre-swizzled for RDNA 3.5 16x16x16 WMMA tiles
    Wmma16x16x16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Q4HaloTensorEntry {
    pub name: String,
    pub section: Q4HaloSectionId,
    pub quant: QuantFormat,
    pub layout: LayoutKind,
    pub shape: Vec<usize>,
    /// Byte offset from start of the `.q4halo` file (always multiple of `Q4HALO_ALIGNMENT`).
    pub file_offset: u64,
    pub byte_len: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Q4HaloManifest {
    pub version: u32,
    pub arch_target: String,
    pub profile: String, // e.g. "bf16-ref", "q8-lossless", "q4-moe-fast"
    pub tensors: Vec<Q4HaloTensorEntry>,
}

pub fn align_up(offset: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    (offset + align - 1) & !(align - 1)
}
