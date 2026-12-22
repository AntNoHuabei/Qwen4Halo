use qwen4_hip::{DeviceBuffer, HipRuntime, Result};

/// GPU KV Cache for the 10 `full_attention` layers of Qwen4-35B-A3B.
///
/// Only 10 out of 40 layers require KV Cache (with GQA `num_kv_heads = 2`, `head_dim = 256`),
/// making even 128K context very compact (~2.5 GB in FP32, ~1.25 GB in FP16, ~0.64 GB in Q8).
pub struct FullAttentionKvCache {
    pub num_full_layers: usize,
    pub max_seq_len: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub seq_len: usize,
    pub k_caches: Vec<DeviceBuffer>,
    pub v_caches: Vec<DeviceBuffer>,
}

impl FullAttentionKvCache {
    pub fn allocate(
        rt: &HipRuntime,
        num_full_layers: usize,
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let per_layer_bytes = max_seq_len * num_kv_heads * head_dim * std::mem::size_of::<f32>();
        let mut k_caches = Vec::with_capacity(num_full_layers);
        let mut v_caches = Vec::with_capacity(num_full_layers);
        for _ in 0..num_full_layers {
            k_caches.push(rt.alloc_device(per_layer_bytes)?);
            v_caches.push(rt.alloc_device(per_layer_bytes)?);
        }
        Ok(Self {
            num_full_layers,
            max_seq_len,
            num_kv_heads,
            head_dim,
            seq_len: 0,
            k_caches,
            v_caches,
        })
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
    }

    pub fn total_bytes(&self) -> usize {
        self.k_caches.iter().map(|b| b.len()).sum::<usize>()
            + self.v_caches.iter().map(|b| b.len()).sum::<usize>()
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
