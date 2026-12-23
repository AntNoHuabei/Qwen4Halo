//! `.q4halo` hardware-aligned sectioned weight container (writer + zero-copy mmap reader).
//!
//! Binary layout:
//! - `[0..8]`   Magic `b"Q4HALO01"`
//! - `[8..12]`  Version `u32` LE (= 1)
//! - `[12..16]` Reserved `u32` LE (= 0)
//! - `[16..24]` `manifest_offset: u64` LE
//! - `[24..32]` `manifest_len: u64` LE
//! - `[256..manifest_offset]` 256-byte aligned tensor payloads (`qs` + optional `scales`)
//! - `[manifest_offset..manifest_offset+manifest_len]` UTF-8 JSON `Q4HaloManifest`

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::quant::{Q4_GROUP_SIZE, Q8_GROUP_SIZE, quantize_bf16_to_q4g64, quantize_bf16_to_q8g32};
use crate::safetensors::{DType, SafetensorsIndex, WeightSection};

pub const Q4HALO_MAGIC: &[u8; 8] = b"Q4HALO01";
pub const Q4HALO_VERSION: u32 = 1;
pub const Q4HALO_ALIGNMENT: u64 = 256;
const HEADER_SIZE: u64 = 32;

#[derive(Debug, Error)]
pub enum Q4HaloError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Safetensors error: {0}")]
    Safetensors(#[from] crate::safetensors::SafetensorsError),
    #[error("Invalid .q4halo file: {0}")]
    InvalidFormat(String),
    #[error("Tensor `{0}` not found in .q4halo")]
    TensorNotFound(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Q4HaloSectionId {
    TextCore,
    NgramPle,
    Mtp,
    Vision,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantFormat {
    F32,
    BF16,
    F16,
    I64,
    Q8G32,
    Q4G64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayoutKind {
    RowMajor,
    Wave32Gemv,
    Wmma16x16x16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackProfile {
    /// Keep all weights in original BF16/F32 for exact reference validation
    Bf16Ref,
    /// Sensitive small layers BF16/F32, all major matrices (including MoE) in Q8_G32
    Q8Lossless,
    /// Sensitive layers BF16/F32, Attention/Shared/LM in Q8_G32, 256 Routed MoE Experts in Q4_G64
    Q4MoeFast,
    /// Max speed (~1.55 GB/token): all large matrices (MoE, Linear/Full Attn, HC down/up, Shared, LM) in Q4_G64;
    /// sensitive norms, routers, block_inject, conv1d, A_log, dt_bias, embed_tokens remain BF16/F32.
    Q4Ultra,
}

impl PackProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf16Ref => "bf16-ref",
            Self::Q8Lossless => "q8-lossless",
            Self::Q4MoeFast => "q4-moe-fast",
            Self::Q4Ultra => "q4-ultra",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Q4HaloTensorEntry {
    pub name: String,
    pub section: Q4HaloSectionId,
    pub quant: QuantFormat,
    pub layout: LayoutKind,
    pub shape: Vec<usize>,
    /// 256-byte aligned offset of primary tensor payload (`qs` or raw BF16/F32)
    pub file_offset: u64,
    pub byte_len: u64,
    /// Optional 256-byte aligned offset of FP32 group scales (for `Q8G32` / `Q4G64`)
    pub scales_offset: Option<u64>,
    pub scales_len: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Q4HaloManifest {
    pub version: u32,
    pub arch_target: String,
    pub profile: String,
    pub tensors: Vec<Q4HaloTensorEntry>,
}

pub fn align_up(offset: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    (offset + align - 1) & !(align - 1)
}

pub struct Q4HaloWriter {
    writer: BufWriter<File>,
    pos: u64,
    arch_target: String,
    profile: String,
    entries: Vec<Q4HaloTensorEntry>,
}

impl Q4HaloWriter {
    pub fn create(
        path: impl AsRef<Path>,
        arch_target: impl Into<String>,
        profile: impl Into<String>,
    ) -> Result<Self, Q4HaloError> {
        let file = File::create(path)?;
        let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, file);

        // Write placeholder 32-byte header
        writer.write_all(Q4HALO_MAGIC)?;
        writer.write_all(&Q4HALO_VERSION.to_le_bytes())?;
        writer.write_all(&0u32.to_le_bytes())?;
        writer.write_all(&0u64.to_le_bytes())?;
        writer.write_all(&0u64.to_le_bytes())?;

        Ok(Self {
            writer,
            pos: HEADER_SIZE,
            arch_target: arch_target.into(),
            profile: profile.into(),
            entries: Vec::new(),
        })
    }

    fn pad_to_alignment(&mut self) -> Result<u64, Q4HaloError> {
        let aligned = align_up(self.pos, Q4HALO_ALIGNMENT);
        let pad = (aligned - self.pos) as usize;
        if pad > 0 {
            const ZEROS: [u8; 256] = [0u8; 256];
            self.writer.write_all(&ZEROS[..pad])?;
            self.pos = aligned;
        }
        Ok(self.pos)
    }

    pub fn write_raw_tensor(
        &mut self,
        name: String,
        section: Q4HaloSectionId,
        quant: QuantFormat,
        layout: LayoutKind,
        shape: Vec<usize>,
        bytes: &[u8],
    ) -> Result<(), Q4HaloError> {
        let file_offset = self.pad_to_alignment()?;
        self.writer.write_all(bytes)?;
        self.pos += bytes.len() as u64;

        self.entries.push(Q4HaloTensorEntry {
            name,
            section,
            quant,
            layout,
            shape,
            file_offset,
            byte_len: bytes.len() as u64,
            scales_offset: None,
            scales_len: None,
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn write_quant_tensor(
        &mut self,
        name: String,
        section: Q4HaloSectionId,
        quant: QuantFormat,
        layout: LayoutKind,
        shape: Vec<usize>,
        qs_bytes: &[u8],
        scales_f32: &[f32],
    ) -> Result<(), Q4HaloError> {
        let file_offset = self.pad_to_alignment()?;
        self.writer.write_all(qs_bytes)?;
        self.pos += qs_bytes.len() as u64;

        let scales_offset = self.pad_to_alignment()?;
        let scales_bytes = unsafe {
            std::slice::from_raw_parts(
                scales_f32.as_ptr() as *const u8,
                std::mem::size_of_val(scales_f32),
            )
        };
        self.writer.write_all(scales_bytes)?;
        self.pos += scales_bytes.len() as u64;

        self.entries.push(Q4HaloTensorEntry {
            name,
            section,
            quant,
            layout,
            shape,
            file_offset,
            byte_len: qs_bytes.len() as u64,
            scales_offset: Some(scales_offset),
            scales_len: Some(scales_bytes.len() as u64),
        });
        Ok(())
    }

    pub fn finish(mut self) -> Result<Q4HaloManifest, Q4HaloError> {
        let manifest_offset = self.pad_to_alignment()?;
        let manifest = Q4HaloManifest {
            version: Q4HALO_VERSION,
            arch_target: self.arch_target,
            profile: self.profile,
            tensors: self.entries,
        };
        let manifest_bytes = serde_json::to_vec(&manifest)?;
        let manifest_len = manifest_bytes.len() as u64;
        self.writer.write_all(&manifest_bytes)?;
        self.writer.flush()?;

        let mut file = self.writer.into_inner().map_err(|e| e.into_error())?;
        file.seek(SeekFrom::Start(16))?;
        file.write_all(&manifest_offset.to_le_bytes())?;
        file.write_all(&manifest_len.to_le_bytes())?;
        file.flush()?;
        Ok(manifest)
    }
}

/// Zero-copy memory-mapped `.q4halo` weight container reader.
pub struct Q4HaloFile {
    mmap: Mmap,
    pub manifest: Q4HaloManifest,
    by_name: HashMap<String, usize>,
}

impl Q4HaloFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, Q4HaloError> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < HEADER_SIZE as usize {
            return Err(Q4HaloError::InvalidFormat("file smaller than 32-byte header".into()));
        }
        if &mmap[0..8] != Q4HALO_MAGIC {
            return Err(Q4HaloError::InvalidFormat("invalid magic bytes".into()));
        }
        let version = u32::from_le_bytes(mmap[8..12].try_into().unwrap());
        if version != Q4HALO_VERSION {
            return Err(Q4HaloError::InvalidFormat(format!("unsupported version {version}")));
        }
        let manifest_offset = u64::from_le_bytes(mmap[16..24].try_into().unwrap()) as usize;
        let manifest_len = u64::from_le_bytes(mmap[24..32].try_into().unwrap()) as usize;
        let manifest_end = manifest_offset
            .checked_add(manifest_len)
            .ok_or_else(|| Q4HaloError::InvalidFormat("manifest offset overflow".into()))?;
        if manifest_end > mmap.len() {
            return Err(Q4HaloError::InvalidFormat("manifest extends past EOF".into()));
        }

        let manifest: Q4HaloManifest = serde_json::from_slice(&mmap[manifest_offset..manifest_end])?;
        let mut by_name = HashMap::with_capacity(manifest.tensors.len());
        for (idx, t) in manifest.tensors.iter().enumerate() {
            let end = (t.file_offset as usize)
                .checked_add(t.byte_len as usize)
                .ok_or_else(|| {
                    Q4HaloError::InvalidFormat(format!("offset overflow for tensor `{}`", t.name))
                })?;
            if end > mmap.len() {
                return Err(Q4HaloError::InvalidFormat(format!(
                    "tensor `{}` payload exceeds file size",
                    t.name
                )));
            }
            if let (Some(so), Some(sl)) = (t.scales_offset, t.scales_len) {
                let s_end = (so as usize).checked_add(sl as usize).ok_or_else(|| {
                    Q4HaloError::InvalidFormat(format!("scales overflow for tensor `{}`", t.name))
                })?;
                if s_end > mmap.len() || sl % 4 != 0 || so % 4 != 0 {
                    return Err(Q4HaloError::InvalidFormat(format!(
                        "invalid scales slice for tensor `{}`",
                        t.name
                    )));
                }
            }
            by_name.insert(t.name.clone(), idx);
        }

        Ok(Self {
            mmap,
            manifest,
            by_name,
        })
    }

    pub fn entry(&self, name: &str) -> Option<&Q4HaloTensorEntry> {
        self.by_name.get(name).map(|&i| &self.manifest.tensors[i])
    }

    /// Touch all 4 KB pages of the mmapped `.q4halo` file across 8 threads in parallel
    /// to saturate NVMe read bandwidth before GPU upload.
    pub fn prefetch_parallel(&self) {
        let data: &[u8] = &self.mmap;
        if data.len() < 4 * 1024 * 1024 {
            return;
        }
        let n_threads = 8usize;
        let chunk_size = data.len().div_ceil(n_threads);
        std::thread::scope(|s| {
            for chunk in data.chunks(chunk_size) {
                s.spawn(move || {
                    let mut acc = 0u8;
                    for off in (0..chunk.len()).step_by(4096) {
                        acc ^= unsafe { *chunk.get_unchecked(off) };
                    }
                    std::hint::black_box(acc);
                });
            }
        });
    }

    pub fn tensor_data(&self, name: &str) -> Result<&[u8], Q4HaloError> {
        let e = self
            .entry(name)
            .ok_or_else(|| Q4HaloError::TensorNotFound(name.to_string()))?;
        let s = e.file_offset as usize;
        let end = s + e.byte_len as usize;
        Ok(&self.mmap[s..end])
    }

    pub fn tensor_scales(&self, name: &str) -> Result<Option<&[f32]>, Q4HaloError> {
        let e = self
            .entry(name)
            .ok_or_else(|| Q4HaloError::TensorNotFound(name.to_string()))?;
        match (e.scales_offset, e.scales_len) {
            (Some(off), Some(len)) => {
                let bytes = &self.mmap[off as usize..(off + len) as usize];
                let slice = unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr() as *const f32, bytes.len() / 4)
                };
                Ok(Some(slice))
            }
            _ => Ok(None),
        }
    }
}

/// Safely decode little-endian `u16` values from an arbitrary byte slice without alignment UB.
fn bytes_to_u16_le_safe(raw: &[u8]) -> Vec<u16> {
    raw.chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn map_section(ws: WeightSection) -> Q4HaloSectionId {
    match ws {
        WeightSection::Vision => Q4HaloSectionId::Vision,
        WeightSection::NgramPle => Q4HaloSectionId::NgramPle,
        WeightSection::Mtp => Q4HaloSectionId::Mtp,
        _ => Q4HaloSectionId::TextCore,
    }
}

fn choose_quant(name: &str, ws: WeightSection, shape: &[usize], profile: PackProfile) -> QuantFormat {
    if profile == PackProfile::Bf16Ref {
        return QuantFormat::BF16;
    }
    let last_dim = shape.last().copied().unwrap_or(0);
    // Keep ultra-sensitive small weights in BF16/F32 across all quantized profiles
    if shape.len() < 2
        || ws == WeightSection::NgramPle
        || name.ends_with("embed_tokens.weight")
        || name.contains("norm")
        || name.contains("conv1d")
        || name.contains("A_log")
        || name.contains("dt_bias")
        || name.contains("indexer")
        || name.ends_with(".mlp.gate.weight")
        || name.ends_with("shared_expert_gate.weight")
        || name.contains("block_inject_weight")
    {
        return QuantFormat::BF16;
    }
    if profile == PackProfile::Q4Ultra {
        // Quantize all large matrices (MoE, Linear/Full Attn, HC down/up, Shared Expert, LM Head) to Q4_G64
        if last_dim.is_multiple_of(Q4_GROUP_SIZE) {
            return QuantFormat::Q4G64;
        }
        if last_dim.is_multiple_of(Q8_GROUP_SIZE) {
            return QuantFormat::Q8G32;
        }
        return QuantFormat::BF16;
    }
    // MTP draft head is losslessly verified by the full 40-layer target model; keeping its large
    // projections in Q4_G64 enables <1.8 ms GPU-fused MTP HIP Graphs for both q8-lossless and q4-moe-fast
    // with zero output quality loss!
    if ws == WeightSection::Mtp && last_dim.is_multiple_of(Q4_GROUP_SIZE) {
        return QuantFormat::Q4G64;
    }
    if profile == PackProfile::Q4MoeFast
        && ws == WeightSection::MoeRouted
        && last_dim.is_multiple_of(Q4_GROUP_SIZE)
    {
        return QuantFormat::Q4G64;
    }
    if last_dim.is_multiple_of(Q8_GROUP_SIZE) {
        return QuantFormat::Q8G32;
    }
    QuantFormat::BF16
}

/// Offline converter: packs an official `Qwen4-35B-A3B` safetensors directory into `.q4halo`.
pub fn pack_safetensors_to_q4halo(
    model_dir: impl AsRef<Path>,
    out_path: impl AsRef<Path>,
    profile: PackProfile,
    include_vision: bool,
    include_ngram: bool,
) -> Result<Q4HaloManifest, Q4HaloError> {
    let mut index = SafetensorsIndex::load(model_dir)?;
    index.open_available_shards()?;

    let mut writer = Q4HaloWriter::create(out_path, "gfx1151", profile.as_str())?;

    let names: Vec<String> = index.weight_map.keys().cloned().collect();
    for name in names {
        let ws = WeightSection::classify(&name);
        if ws == WeightSection::Vision && !include_vision {
            continue;
        }
        // Only skip the 38 GB ngram_embedding table shards when !include_ngram;
        // always keep the small PLE projection/norm/conv/metadata tensors (~40 MB).
        if !include_ngram && name.contains("ngram_embedding.shard_") {
            continue;
        }
        let meta = index.tensor_meta(&name)?.clone();
        let raw = index.tensor_bytes(&name)?;
        let sec = map_section(ws);

        if meta.dtype == DType::F32 || meta.dtype == DType::I64 {
            writer.write_raw_tensor(
                name,
                sec,
                if meta.dtype == DType::F32 {
                    QuantFormat::F32
                } else {
                    QuantFormat::I64
                },
                LayoutKind::RowMajor,
                meta.shape,
                raw,
            )?;
            continue;
        }

        let target_q = if meta.dtype == DType::BF16 {
            choose_quant(&name, ws, &meta.shape, profile)
        } else {
            QuantFormat::BF16
        };

        match target_q {
            QuantFormat::Q8G32 => {
                let cols = *meta.shape.last().unwrap();
                let rows = meta.num_elements() / cols;
                let bf16 = bytes_to_u16_le_safe(raw);
                let q8 = quantize_bf16_to_q8g32(&bf16, rows, cols);
                let qs_u8 = unsafe {
                    std::slice::from_raw_parts(q8.qs.as_ptr() as *const u8, q8.qs.len())
                };
                let is_lm_head = name == "lm_head.weight";
                writer.write_quant_tensor(
                    name,
                    sec,
                    QuantFormat::Q8G32,
                    LayoutKind::Wave32Gemv,
                    meta.shape.clone(),
                    qs_u8,
                    &q8.scales,
                )?;
                // Also pack a 262 MB Q4_G64 draft copy of lm_head for lossless MTP speculation
                // (verified 100% by the full Q8_G32 lm_head, cutting MTP K=2 draft from 8.3ms -> ~3.6ms!)
                if is_lm_head
                    && matches!(profile, PackProfile::Q8Lossless | PackProfile::Q4MoeFast)
                    && cols.is_multiple_of(Q4_GROUP_SIZE)
                {
                    let q4_lm = quantize_bf16_to_q4g64(&bf16, rows, cols);
                    writer.write_quant_tensor(
                        "mtp.lm_head.weight".to_string(),
                        Q4HaloSectionId::Mtp,
                        QuantFormat::Q4G64,
                        LayoutKind::Wave32Gemv,
                        meta.shape,
                        &q4_lm.qs,
                        &q4_lm.scales,
                    )?;
                }
            }
            QuantFormat::Q4G64 => {
                let cols = *meta.shape.last().unwrap();
                let rows = meta.num_elements() / cols;
                let bf16 = bytes_to_u16_le_safe(raw);
                let q4 = quantize_bf16_to_q4g64(&bf16, rows, cols);
                writer.write_quant_tensor(
                    name,
                    sec,
                    QuantFormat::Q4G64,
                    LayoutKind::Wave32Gemv,
                    meta.shape,
                    &q4.qs,
                    &q4.scales,
                )?;
            }
            _ => {
                writer.write_raw_tensor(
                    name,
                    sec,
                    QuantFormat::BF16,
                    LayoutKind::RowMajor,
                    meta.shape,
                    raw,
                )?;
            }
        }
    }

    writer.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::quantize_f32_to_q4g64;

    #[test]
    fn roundtrip_q4halo_container_write_and_mmap_read() {
        let path = std::env::temp_dir().join("qwen4halo_test_container.q4halo");
        let w: Vec<f32> = (0..16 * 128).map(|i| (i % 29) as f32 * 0.05 - 0.7).collect();
        let q4 = quantize_f32_to_q4g64(&w, 16, 128);

        let mut writer = Q4HaloWriter::create(&path, "gfx1151", "q4-moe-fast").unwrap();
        writer
            .write_quant_tensor(
                "layers.0.mlp.experts.down_proj".into(),
                Q4HaloSectionId::TextCore,
                QuantFormat::Q4G64,
                LayoutKind::Wave32Gemv,
                vec![16, 128],
                &q4.qs,
                &q4.scales,
            )
            .unwrap();
        let manifest = writer.finish().unwrap();
        assert_eq!(manifest.tensors.len(), 1);
        assert_eq!(manifest.tensors[0].file_offset % Q4HALO_ALIGNMENT, 0);
        assert_eq!(manifest.tensors[0].scales_offset.unwrap() % Q4HALO_ALIGNMENT, 0);

        let reader = Q4HaloFile::open(&path).unwrap();
        assert_eq!(reader.manifest.profile, "q4-moe-fast");
        assert_eq!(
            reader.tensor_data("layers.0.mlp.experts.down_proj").unwrap(),
            q4.qs.as_slice()
        );
        assert_eq!(
            reader.tensor_scales("layers.0.mlp.experts.down_proj").unwrap().unwrap(),
            q4.scales.as_slice()
        );

        let _ = std::fs::remove_file(&path);
    }
}
