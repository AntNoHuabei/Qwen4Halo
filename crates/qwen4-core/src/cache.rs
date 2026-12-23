use qwen4_hip::{DeviceBuffer, HipRuntime, HipStream, Result};

/// KV Cache 量化格式（专为 `head_dim = 256`、`gfx1151` 打造）：
/// - `Bf16`：原始无损 BF16（20 KB/tok @ 10 Full-Attn 层）
/// - `Q8`：分组对称 INT8 `Q8_G32`（10.625 KB/tok，1.88× 显存与带宽压缩，几乎零损失）
/// - `Q4Wht`：8 级 Wave32 Walsh-Hadamard 正交旋转 + `Q4_G32`（5.625 KB/tok，3.56× 压缩，1M 仅 ~6.2 GB KV）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvQuantMode {
    Bf16,
    Q8,
    Q4Wht,
}

impl KvQuantMode {
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Q8 => "q8",
            Self::Q4Wht => "q4wht",
        }
    }

    pub fn parse(s: &str) -> std::result::Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf16" | "fp16" | "none" => Ok(Self::Bf16),
            "q8" | "int8" | "q8_0" | "q8_g32" => Ok(Self::Q8),
            "q4wht" | "q4" | "wht" | "hadamard" | "q4_g32" => Ok(Self::Q4Wht),
            other => Err(format!(
                "unsupported --kv-quant `{other}` (expected one of: bf16, q8, q4wht)"
            )),
        }
    }

    /// 供 HIP 核函数区分的量化模式编码：`0 = BF16`, `1 = Q8_G32`, `2 = Q4WHT`。
    #[inline]
    pub fn quant_code(self) -> u32 {
        match self {
            Self::Bf16 => 0,
            Self::Q8 => 1,
            Self::Q4Wht => 2,
        }
    }

    /// 单个 `(token, kv_head)` 在主数据缓冲区占用的字节数。
    #[inline]
    pub fn data_bytes_per_head(self, head_dim: usize) -> usize {
        match self {
            Self::Bf16 => head_dim * 2,
            Self::Q8 => head_dim,
            Self::Q4Wht => head_dim / 2,
        }
    }

    /// 单个 `(token, kv_head)` 在 BF16 scale 缓冲区占用的字节数（每 32 维 1 个 BF16 scale）。
    #[inline]
    pub fn scale_bytes_per_head(self, head_dim: usize) -> usize {
        match self {
            Self::Bf16 => 0,
            Self::Q8 | Self::Q4Wht => (head_dim / 32) * 2,
        }
    }
}

/// GPU KV Cache for the 10 `full_attention` layers of Qwen4-35B-A3B.
///
/// Only 10 out of 40 layers require KV Cache (with GQA `num_kv_heads = 2`, `head_dim = 256`),
/// supporting BF16 (`20 KB/tok`), Q8_G32 (`10.625 KB/tok`), and FWHT+Q4_G32 (`5.625 KB/tok`).
pub struct FullAttentionKvCache {
    pub num_full_layers: usize,
    pub max_seq_len: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub quant_mode: KvQuantMode,
    pub seq_len: usize,
    pub k_caches: Vec<DeviceBuffer>,
    pub v_caches: Vec<DeviceBuffer>,
    pub k_scales: Vec<DeviceBuffer>,
    pub v_scales: Vec<DeviceBuffer>,
}

impl FullAttentionKvCache {
    pub fn allocate(
        rt: &HipRuntime,
        num_full_layers: usize,
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        Self::allocate_with_quant(
            rt,
            num_full_layers,
            max_seq_len,
            num_kv_heads,
            head_dim,
            KvQuantMode::Bf16,
        )
    }

    pub fn allocate_with_quant(
        rt: &HipRuntime,
        num_full_layers: usize,
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        quant_mode: KvQuantMode,
    ) -> Result<Self> {
        let data_bytes = max_seq_len * num_kv_heads * quant_mode.data_bytes_per_head(head_dim);
        let scale_bytes = max_seq_len * num_kv_heads * quant_mode.scale_bytes_per_head(head_dim);
        let mut k_caches = Vec::with_capacity(num_full_layers);
        let mut v_caches = Vec::with_capacity(num_full_layers);
        let mut k_scales = Vec::with_capacity(num_full_layers);
        let mut v_scales = Vec::with_capacity(num_full_layers);
        for _ in 0..num_full_layers {
            k_caches.push(rt.alloc_device(data_bytes)?);
            v_caches.push(rt.alloc_device(data_bytes)?);
            if scale_bytes > 0 {
                k_scales.push(rt.alloc_device(scale_bytes)?);
                v_scales.push(rt.alloc_device(scale_bytes)?);
            }
        }
        Ok(Self {
            num_full_layers,
            max_seq_len,
            num_kv_heads,
            head_dim,
            quant_mode,
            seq_len: 0,
            k_caches,
            v_caches,
            k_scales,
            v_scales,
        })
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
    }

    pub fn total_bytes(&self) -> usize {
        self.k_caches.iter().map(|b| b.len()).sum::<usize>()
            + self.v_caches.iter().map(|b| b.len()).sum::<usize>()
            + self.k_scales.iter().map(|b| b.len()).sum::<usize>()
            + self.v_scales.iter().map(|b| b.len()).sum::<usize>()
    }
}

/// GPU O(1) Recurrent State Pool for the 30 `linear_attention` (Gated DeltaNet) layers.
///
/// Always kept in FP32 per `config.json` (`mamba_ssm_dtype = "float32"`).
/// Memory footprint is independent of sequence length (~60 MB total for all 30 layers).
pub struct LinearAttentionStatePool {
    pub num_linear_layers: usize,
    pub num_v_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub conv_channels: usize,
    pub conv_kernel_dim: usize,
    pub ssm_states: Vec<DeviceBuffer>,
    pub conv_states: Vec<DeviceBuffer>,
    pub ssm_backups: Vec<DeviceBuffer>,
    pub conv_backups: Vec<DeviceBuffer>,
    pub ssm_backups1: Vec<DeviceBuffer>,
    pub conv_backups1: Vec<DeviceBuffer>,
}

impl LinearAttentionStatePool {
    pub fn allocate(
        rt: &HipRuntime,
        num_linear_layers: usize,
        num_v_heads: usize,
        k_dim: usize,
        v_dim: usize,
        conv_channels: usize,
        conv_kernel_dim: usize,
    ) -> Result<Self> {
        let ssm_bytes = num_v_heads * k_dim * v_dim * std::mem::size_of::<f32>();
        let conv_bytes = conv_channels * conv_kernel_dim.saturating_sub(1) * std::mem::size_of::<f32>();

        let mut ssm_states = Vec::with_capacity(num_linear_layers);
        let mut conv_states = Vec::with_capacity(num_linear_layers);
        let mut ssm_backups = Vec::with_capacity(num_linear_layers);
        let mut conv_backups = Vec::with_capacity(num_linear_layers);
        let mut ssm_backups1 = Vec::with_capacity(num_linear_layers);
        let mut conv_backups1 = Vec::with_capacity(num_linear_layers);
        for _ in 0..num_linear_layers {
            let s = rt.alloc_device(ssm_bytes)?;
            s.zero()?;
            let c = rt.alloc_device(conv_bytes)?;
            c.zero()?;
            let sb = rt.alloc_device(ssm_bytes)?;
            sb.zero()?;
            let cb = rt.alloc_device(conv_bytes)?;
            cb.zero()?;
            let sb1 = rt.alloc_device(ssm_bytes)?;
            sb1.zero()?;
            let cb1 = rt.alloc_device(conv_bytes)?;
            cb1.zero()?;
            ssm_states.push(s);
            conv_states.push(c);
            ssm_backups.push(sb);
            conv_backups.push(cb);
            ssm_backups1.push(sb1);
            conv_backups1.push(cb1);
        }

        Ok(Self {
            num_linear_layers,
            num_v_heads,
            k_dim,
            v_dim,
            conv_channels,
            conv_kernel_dim,
            ssm_states,
            conv_states,
            ssm_backups,
            conv_backups,
            ssm_backups1,
            conv_backups1,
        })
    }

    pub fn restore_from_backup_on(&self, stream: &HipStream) -> Result<()> {
        for (dst, src) in self.ssm_states.iter().zip(self.ssm_backups.iter()) {
            dst.copy_from_device_on(stream, src)?;
        }
        for (dst, src) in self.conv_states.iter().zip(self.conv_backups.iter()) {
            dst.copy_from_device_on(stream, src)?;
        }
        Ok(())
    }

    pub fn restore_from_backup1_on(&self, stream: &HipStream) -> Result<()> {
        for (dst, src) in self.ssm_states.iter().zip(self.ssm_backups1.iter()) {
            dst.copy_from_device_on(stream, src)?;
        }
        for (dst, src) in self.conv_states.iter().zip(self.conv_backups1.iter()) {
            dst.copy_from_device_on(stream, src)?;
        }
        Ok(())
    }

    pub fn reset_on(&self, stream: &HipStream) -> Result<()> {
        for s in &self.ssm_states {
            s.zero_on(stream)?;
        }
        for c in &self.conv_states {
            c.zero_on(stream)?;
        }
        Ok(())
    }

    pub fn restore_from_backup(&self) -> Result<()> {
        for (dst, src) in self.ssm_states.iter().zip(self.ssm_backups.iter()) {
            dst.copy_from_device(src)?;
        }
        for (dst, src) in self.conv_states.iter().zip(self.conv_backups.iter()) {
            dst.copy_from_device(src)?;
        }
        Ok(())
    }

    pub fn restore_from_backup1(&self) -> Result<()> {
        for (dst, src) in self.ssm_states.iter().zip(self.ssm_backups1.iter()) {
            dst.copy_from_device(src)?;
        }
        for (dst, src) in self.conv_states.iter().zip(self.conv_backups1.iter()) {
            dst.copy_from_device(src)?;
        }
        Ok(())
    }

    pub fn reset(&self) -> Result<()> {
        for s in &self.ssm_states {
            s.zero()?;
        }
        for c in &self.conv_states {
            c.zero()?;
        }
        Ok(())
    }

    pub fn total_bytes(&self) -> usize {
        self.ssm_states.iter().map(|b| b.len()).sum::<usize>()
            + self.conv_states.iter().map(|b| b.len()).sum::<usize>()
    }
}
