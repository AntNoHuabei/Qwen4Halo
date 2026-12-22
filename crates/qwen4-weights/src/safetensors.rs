use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use serde::Deserialize;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SafetensorsError {
    #[error("I/O error on {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("JSON parse error in {path}: {source}")]
    Json {
        path: String,
        #[source]
        source: serde_json::Error,
    },
    #[error("Invalid safetensors header in {path}: {reason}")]
    InvalidHeader { path: String, reason: String },
    #[error("Tensor `{0}` not found")]
    TensorNotFound(String),
    #[error("Shard `{0}` not present on disk (still downloading?)")]
    ShardMissing(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    F16,
    BF16,
    I8,
    U8,
    I16,
    I32,
    I64,
    F8E4M3,
    Unknown,
}

impl DType {
    pub fn from_safetensors_str(s: &str) -> Self {
        match s {
            "F32" => Self::F32,
            "F16" => Self::F16,
            "BF16" => Self::BF16,
            "I8" => Self::I8,
            "U8" => Self::U8,
            "I16" => Self::I16,
            "I32" => Self::I32,
            "I64" => Self::I64,
            "F8_E4M3" => Self::F8E4M3,
            _ => Self::Unknown,
        }
    }

    pub fn elem_size_bytes(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 | Self::I16 => 2,
            Self::I8 | Self::U8 | Self::F8E4M3 => 1,
            Self::I64 => 8,
            Self::Unknown => 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data_start: usize,
    pub data_end: usize,
}

impl TensorMeta {
    pub fn num_bytes(&self) -> usize {
        self.data_end.saturating_sub(self.data_start)
    }

    pub fn num_elements(&self) -> usize {
        self.shape.iter().copied().product()
    }
}

#[derive(Debug, Deserialize)]
struct RawTensorInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// Zero-copy memory-mapped single `.safetensors` shard.
pub struct SafetensorsShard {
    pub path: PathBuf,
    mmap: Mmap,
    data_base_offset: usize,
    tensors: HashMap<String, TensorMeta>,
}

impl SafetensorsShard {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, SafetensorsError> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref).map_err(|source| SafetensorsError::Io {
            path: path_ref.display().to_string(),
            source,
        })?;
        // Safety: we only read immutable model weight files.
        let mmap = unsafe {
            Mmap::map(&file).map_err(|source| SafetensorsError::Io {
                path: path_ref.display().to_string(),
                source,
            })?
        };
        if mmap.len() < 8 {
            return Err(SafetensorsError::InvalidHeader {
                path: path_ref.display().to_string(),
                reason: "file smaller than 8 bytes".into(),
            });
        }
        let header_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let data_base_offset = 8usize.checked_add(header_len).ok_or_else(|| {
            SafetensorsError::InvalidHeader {
                path: path_ref.display().to_string(),
                reason: "header length overflow".into(),
            }
        })?;
        if data_base_offset > mmap.len() {
            return Err(SafetensorsError::InvalidHeader {
                path: path_ref.display().to_string(),
                reason: format!(
                    "header end ({data_base_offset}) exceeds file size ({})",
                    mmap.len()
                ),
            });
        }

        let header_json: HashMap<String, serde_json::Value> =
            serde_json::from_slice(&mmap[8..data_base_offset]).map_err(|source| {
                SafetensorsError::Json {
                    path: path_ref.display().to_string(),
                    source,
                }
            })?;

        let mut tensors = HashMap::with_capacity(header_json.len());
        for (name, val) in header_json {
            if name == "__metadata__" {
                continue;
            }
            let raw: RawTensorInfo =
                serde_json::from_value(val).map_err(|source| SafetensorsError::Json {
                    path: path_ref.display().to_string(),
                    source,
                })?;
            let start = raw.data_offsets[0];
            let end = raw.data_offsets[1];
            if end < start || data_base_offset + end > mmap.len() {
                return Err(SafetensorsError::InvalidHeader {
                    path: path_ref.display().to_string(),
                    reason: format!("invalid offsets [{start}, {end}] for tensor `{name}`"),
                });
            }
            tensors.insert(
                name.clone(),
                TensorMeta {
                    name,
                    dtype: DType::from_safetensors_str(&raw.dtype),
                    shape: raw.shape,
                    data_start: start,
                    data_end: end,
                },
            );
        }

        Ok(Self {
            path: path_ref.to_path_buf(),
            mmap,
            data_base_offset,
            tensors,
        })
    }

    pub fn tensor_meta(&self, name: &str) -> Option<&TensorMeta> {
        self.tensors.get(name)
    }

    pub fn iter_metas(&self) -> impl Iterator<Item = &TensorMeta> {
        self.tensors.values()
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], SafetensorsError> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| SafetensorsError::TensorNotFound(name.to_string()))?;
        let start = self.data_base_offset + meta.data_start;
        let end = self.data_base_offset + meta.data_end;
        Ok(&self.mmap[start..end])
    }
}

#[derive(Debug, Deserialize)]
struct RawIndexJson {
    #[serde(default)]
    metadata: Option<HashMap<String, serde_json::Value>>,
    weight_map: BTreeMap<String, String>,
}

/// Logical module category for Qwen4-35B-A3B tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WeightSection {
    EmbedLmHead,
    LinearAttention,
    FullAttention,
    HyperConnection,
    MoeRouted,
    MoeShared,
    NgramPle,
    Mtp,
    Vision,
    Other,
}

impl WeightSection {
    pub fn classify(tensor_name: &str) -> Self {
        if tensor_name.starts_with("model.visual.") || tensor_name.contains("vision") {
            Self::Vision
        } else if tensor_name.starts_with("mtp.") {
            Self::Mtp
        } else if tensor_name.contains(".ple.") || tensor_name.contains("ngram") {
            Self::NgramPle
        } else if tensor_name == "lm_head.weight" || tensor_name.ends_with("embed_tokens.weight") {
            Self::EmbedLmHead
        } else if tensor_name.contains("hyper_connection") {
            Self::HyperConnection
        } else if tensor_name.contains(".mlp.experts.") {
            Self::MoeRouted
        } else if tensor_name.contains(".mlp.shared_expert") || tensor_name.contains(".mlp.gate.") {
            Self::MoeShared
        } else if tensor_name.contains(".linear_attn.") {
            Self::LinearAttention
        } else if tensor_name.contains(".self_attn.") {
            Self::FullAttention
        } else {
            Self::Other
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::EmbedLmHead => "embed_lm_head",
            Self::LinearAttention => "linear_attn",
            Self::FullAttention => "full_attn",
            Self::HyperConnection => "hyper_connection",
            Self::MoeRouted => "moe_routed",
            Self::MoeShared => "moe_shared_and_router",
            Self::NgramPle => "ngram_ple",
            Self::Mtp => "mtp",
            Self::Vision => "vision (Phase 2)",
            Self::Other => "other",
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct SectionSummary {
    pub tensor_count: usize,
    pub inspected_tensors: usize,
    pub inspected_bytes: u64,
}

/// Multi-shard safetensors checkpoint directory backed by `model.safetensors.index.json`.
pub struct SafetensorsIndex {
    pub model_dir: PathBuf,
    pub total_size_metadata: Option<u64>,
    pub weight_map: BTreeMap<String, String>,
    pub shard_files: Vec<String>,
    open_shards: HashMap<String, SafetensorsShard>,
}

impl SafetensorsIndex {
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self, SafetensorsError> {
        let dir = model_dir.as_ref();
        let idx_path = dir.join("model.safetensors.index.json");
        let raw = fs::read_to_string(&idx_path).map_err(|source| SafetensorsError::Io {
            path: idx_path.display().to_string(),
            source,
        })?;
        let parsed: RawIndexJson =
            serde_json::from_str(&raw).map_err(|source| SafetensorsError::Json {
                path: idx_path.display().to_string(),
                source,
            })?;

        let total_size_metadata = parsed
            .metadata
            .as_ref()
            .and_then(|m| m.get("total_size"))
            .and_then(|v| v.as_u64());

        let mut shard_set = BTreeMap::<String, ()>::new();
        for shard in parsed.weight_map.values() {
            shard_set.insert(shard.clone(), ());
        }
        let shard_files = shard_set.into_keys().collect();

        Ok(Self {
            model_dir: dir.to_path_buf(),
            total_size_metadata,
            weight_map: parsed.weight_map,
            shard_files,
            open_shards: HashMap::new(),
        })
    }

    pub fn available_shard_count(&self) -> usize {
        self.shard_files
            .iter()
            .filter(|f| self.model_dir.join(f).is_file())
            .count()
    }

    pub fn open_available_shards(&mut self) -> Result<usize, SafetensorsError> {
        let mut opened = 0usize;
        for shard_name in &self.shard_files {
            if self.open_shards.contains_key(shard_name) {
                opened += 1;
                continue;
            }
            let full = self.model_dir.join(shard_name);
            if full.is_file() {
                let shard = SafetensorsShard::open(&full)?;
                self.open_shards.insert(shard_name.clone(), shard);
                opened += 1;
            }
        }
        Ok(opened)
    }

    pub fn tensor_meta(&self, name: &str) -> Result<&TensorMeta, SafetensorsError> {
        let shard_name = self
            .weight_map
            .get(name)
            .ok_or_else(|| SafetensorsError::TensorNotFound(name.to_string()))?;
        let shard = self
            .open_shards
            .get(shard_name)
            .ok_or_else(|| SafetensorsError::ShardMissing(shard_name.clone()))?;
        shard
            .tensor_meta(name)
            .ok_or_else(|| SafetensorsError::TensorNotFound(name.to_string()))
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], SafetensorsError> {
        let shard_name = self
            .weight_map
            .get(name)
            .ok_or_else(|| SafetensorsError::TensorNotFound(name.to_string()))?;
        let shard = self
            .open_shards
            .get(shard_name)
            .ok_or_else(|| SafetensorsError::ShardMissing(shard_name.clone()))?;
        shard.tensor_bytes(name)
    }

    /// Summarize tensor counts and known byte sizes (from opened shards) by logical section.
    pub fn summarize_sections(&self) -> BTreeMap<WeightSection, SectionSummary> {
        let mut out = BTreeMap::<WeightSection, SectionSummary>::new();
        for (name, shard_name) in &self.weight_map {
            let sec = WeightSection::classify(name);
            let entry = out.entry(sec).or_default();
            entry.tensor_count += 1;
            if let Some(shard) = self.open_shards.get(shard_name) {
                if let Some(meta) = shard.tensor_meta(name) {
                    entry.inspected_tensors += 1;
                    entry.inspected_bytes += meta.num_bytes() as u64;
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_parse_synthetic_safetensors_shard() {
        let dir = std::env::temp_dir().join("qwen4halo_test_st");
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("tiny.safetensors");

        let header = r#"{"w":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}"#;
        let header_bytes = header.as_bytes();
        let payload: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];

        let mut raw = Vec::new();
        raw.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        raw.extend_from_slice(header_bytes);
        raw.extend_from_slice(&payload);
        fs::write(&path, &raw).unwrap();

        let shard = SafetensorsShard::open(&path).unwrap();
        let meta = shard.tensor_meta("w").unwrap();
        assert_eq!(meta.dtype, DType::BF16);
        assert_eq!(meta.shape, vec![2, 2]);
        assert_eq!(meta.num_elements(), 4);
        assert_eq!(meta.num_bytes(), 8);
        assert_eq!(shard.tensor_bytes("w").unwrap(), &payload);

        let _ = fs::remove_file(&path);
    }
}
