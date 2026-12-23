//! 多会话混合状态内存快照（`ModelStateCheckpoint`）：
//! 在 Strix Halo 统一内存下约 1–3 ms 即可完成 30 层 Gated DeltaNet SSM/Conv1D、
//! Layer 1 PLE、10 层 BF16 KV 前缀、MTP KV 前缀与 Hyper-Connections 状态的无损捕获与恢复。

use anyhow::{Result, bail};

use super::Qwen4Model;

/// MTP 1-Layer KV Cache 内存快照。
pub struct MtpCheckpointState {
    pub seq_pos: usize,
    pub k_data: Vec<u8>,
    pub v_data: Vec<u8>,
    pub k_scales: Vec<u8>,
    pub v_scales: Vec<u8>,
}

/// Complete host-RAM snapshot of the mutable hybrid state of `Qwen4Model`
/// (10-layer KV prefix + 30-layer Gated DeltaNet SSM/Conv1D + Layer 1 PLE + MTP KV + HC streams).
pub struct ModelStateCheckpoint {
    pub seq_pos: usize,
    pub rope_pos_delta: i32,
    pub kv_k: Vec<Vec<u8>>,
    pub kv_v: Vec<Vec<u8>>,
    pub kv_k_scales: Vec<Vec<u8>>,
    pub kv_v_scales: Vec<Vec<u8>>,
    pub ssm_states: Vec<Vec<u8>>,
    pub conv_states: Vec<Vec<u8>>,
    pub ple_states: Vec<(usize, Vec<u8>, [u32; 2])>,
    pub hc_streams: Vec<u8>,
    pub mtp_state: Option<MtpCheckpointState>,
}

impl ModelStateCheckpoint {
    pub fn total_bytes(&self) -> usize {
        let kv: usize = self.kv_k.iter().map(|v| v.len()).sum::<usize>()
            + self.kv_v.iter().map(|v| v.len()).sum::<usize>()
            + self.kv_k_scales.iter().map(|v| v.len()).sum::<usize>()
            + self.kv_v_scales.iter().map(|v| v.len()).sum::<usize>();
        let lin: usize = self.ssm_states.iter().map(|v| v.len()).sum::<usize>()
            + self.conv_states.iter().map(|v| v.len()).sum::<usize>();
        let ple: usize = self.ple_states.iter().map(|(_, v, _)| v.len()).sum();
        let mtp: usize = self
            .mtp_state
            .as_ref()
            .map(|m| m.k_data.len() + m.v_data.len() + m.k_scales.len() + m.v_scales.len())
            .unwrap_or(0);
        kv + lin + ple + self.hc_streams.len() + mtp
    }
}


impl Qwen4Model {
    /// Capture the full mutable hybrid state (10-layer KV prefix + 30-layer Gated DeltaNet
    /// SSM/Conv1D + Layer 1 PLE + MTP KV prefix + HC streams) into host RAM (~1-3 ms on Strix Halo UMA).
    pub fn capture_checkpoint(&self) -> Result<ModelStateCheckpoint> {
        self.stream.synchronize()?;

        let qm = self.kv_cache.quant_mode;
        let kv_row_bytes =
            self.kv_cache.num_kv_heads * qm.data_bytes_per_head(self.kv_cache.head_dim);
        let scale_row_bytes =
            self.kv_cache.num_kv_heads * qm.scale_bytes_per_head(self.kv_cache.head_dim);
        let active_kv_bytes = self.seq_pos * kv_row_bytes;
        let active_scale_bytes = self.seq_pos * scale_row_bytes;

        let mut kv_k = Vec::with_capacity(self.kv_cache.k_caches.len());
        let mut kv_v = Vec::with_capacity(self.kv_cache.v_caches.len());
        for (kc, vc) in self.kv_cache.k_caches.iter().zip(self.kv_cache.v_caches.iter()) {
            let mut kb = vec![0u8; active_kv_bytes];
            let mut vb = vec![0u8; active_kv_bytes];
            if active_kv_bytes > 0 {
                kc.copy_to_host_bytes_on(&self.stream, &mut kb)?;
                vc.copy_to_host_bytes_on(&self.stream, &mut vb)?;
            }
            kv_k.push(kb);
            kv_v.push(vb);
        }

        let mut kv_k_scales = Vec::with_capacity(self.kv_cache.k_scales.len());
        let mut kv_v_scales = Vec::with_capacity(self.kv_cache.v_scales.len());
        for (ks, vs) in self.kv_cache.k_scales.iter().zip(self.kv_cache.v_scales.iter()) {
            let mut ksb = vec![0u8; active_scale_bytes];
            let mut vsb = vec![0u8; active_scale_bytes];
            if active_scale_bytes > 0 {
                ks.copy_to_host_bytes_on(&self.stream, &mut ksb)?;
                vs.copy_to_host_bytes_on(&self.stream, &mut vsb)?;
            }
            kv_k_scales.push(ksb);
            kv_v_scales.push(vsb);
        }

        let mut ssm_states = Vec::with_capacity(self.linear_states.ssm_states.len());
        let mut conv_states = Vec::with_capacity(self.linear_states.conv_states.len());
        for (ssm, conv) in self
            .linear_states
            .ssm_states
            .iter()
            .zip(self.linear_states.conv_states.iter())
        {
            let mut sb = vec![0u8; ssm.len()];
            let mut cb = vec![0u8; conv.len()];
            ssm.copy_to_host_bytes_on(&self.stream, &mut sb)?;
            conv.copy_to_host_bytes_on(&self.stream, &mut cb)?;
            ssm_states.push(sb);
            conv_states.push(cb);
        }

        let mut ple_states = Vec::new();
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if let Some(ref ple) = layer.ple {
                let mut cb = vec![0u8; ple.conv_state.len()];
                ple.conv_state.copy_to_host_bytes_on(&self.stream, &mut cb)?;
                ple_states.push((layer_idx, cb, ple.token_history));
            }
        }

        let mut hc_streams = vec![0u8; self.hc_streams.len()];
        self.hc_streams.copy_to_host_bytes_on(&self.stream, &mut hc_streams)?;

        let mtp_state = if let Some(ref mtp) = self.mtp {
            let mtp_rows = mtp.seq_pos.max(self.seq_pos).min(self.kv_cache.max_seq_len);
            let mtp_bytes = mtp_rows * kv_row_bytes;
            let mtp_sc_bytes = mtp_rows * scale_row_bytes;
            let mut mk = vec![0u8; mtp_bytes];
            let mut mv = vec![0u8; mtp_bytes];
            let mut mks = vec![0u8; mtp_sc_bytes];
            let mut mvs = vec![0u8; mtp_sc_bytes];
            if mtp_bytes > 0 {
                mtp.k_cache.copy_to_host_bytes_on(&self.stream, &mut mk)?;
                mtp.v_cache.copy_to_host_bytes_on(&self.stream, &mut mv)?;
            }
            if mtp_sc_bytes > 0
                && let (Some(ks), Some(vs)) = (&mtp.k_scales, &mtp.v_scales)
            {
                ks.copy_to_host_bytes_on(&self.stream, &mut mks)?;
                vs.copy_to_host_bytes_on(&self.stream, &mut mvs)?;
            }
            Some(MtpCheckpointState {
                seq_pos: mtp.seq_pos,
                k_data: mk,
                v_data: mv,
                k_scales: mks,
                v_scales: mvs,
            })
        } else {
            None
        };

        Ok(ModelStateCheckpoint {
            seq_pos: self.seq_pos,
            rope_pos_delta: self.rope_pos_delta,
            kv_k,
            kv_v,
            kv_k_scales,
            kv_v_scales,
            ssm_states,
            conv_states,
            ple_states,
            hc_streams,
            mtp_state,
        })
    }

    /// Restore the full mutable hybrid state from a host-RAM checkpoint (~1-3 ms on Strix Halo UMA).
    pub fn restore_checkpoint(&mut self, ckpt: &ModelStateCheckpoint) -> Result<()> {
        if ckpt.seq_pos > self.kv_cache.max_seq_len {
            bail!(
                "checkpoint seq_pos ({}) exceeds max_seq_len ({})",
                ckpt.seq_pos,
                self.kv_cache.max_seq_len
            );
        }
        if ckpt.kv_k.len() != self.kv_cache.k_caches.len()
            || ckpt.kv_k_scales.len() != self.kv_cache.k_scales.len()
            || ckpt.ssm_states.len() != self.linear_states.ssm_states.len()
        {
            bail!("checkpoint layer layout mismatch with active model");
        }

        self.stream.synchronize()?;

        for ((kc, vc), (kb, vb)) in self
            .kv_cache
            .k_caches
            .iter()
            .zip(self.kv_cache.v_caches.iter())
            .zip(ckpt.kv_k.iter().zip(ckpt.kv_v.iter()))
        {
            if !kb.is_empty() {
                kc.copy_from_host_bytes_on(&self.stream, kb)?;
                vc.copy_from_host_bytes_on(&self.stream, vb)?;
            }
        }

        for ((ks, vs), (ksb, vsb)) in self
            .kv_cache
            .k_scales
            .iter()
            .zip(self.kv_cache.v_scales.iter())
            .zip(ckpt.kv_k_scales.iter().zip(ckpt.kv_v_scales.iter()))
        {
            if !ksb.is_empty() {
                ks.copy_from_host_bytes_on(&self.stream, ksb)?;
                vs.copy_from_host_bytes_on(&self.stream, vsb)?;
            }
        }

        for ((ssm, conv), (sb, cb)) in self
            .linear_states
            .ssm_states
            .iter()
            .zip(self.linear_states.conv_states.iter())
            .zip(ckpt.ssm_states.iter().zip(ckpt.conv_states.iter()))
        {
            ssm.copy_from_host_bytes_on(&self.stream, sb)?;
            conv.copy_from_host_bytes_on(&self.stream, cb)?;
        }

        for (layer_idx, cb, hist) in &ckpt.ple_states {
            if let Some(layer) = self.layers.get_mut(*layer_idx)
                && let Some(ref mut ple) = layer.ple
            {
                ple.conv_state.copy_from_host_bytes_on(&self.stream, cb)?;
                ple.token_history = *hist;
            }
        }

        self.hc_streams.copy_from_host_bytes_on(&self.stream, &ckpt.hc_streams)?;

        if let (Some(mtp), Some(ms)) = (self.mtp.as_mut(), ckpt.mtp_state.as_ref()) {
            if !ms.k_data.is_empty() {
                mtp.k_cache.copy_from_host_bytes_on(&self.stream, &ms.k_data)?;
                mtp.v_cache.copy_from_host_bytes_on(&self.stream, &ms.v_data)?;
            }
            if !ms.k_scales.is_empty()
                && let (Some(ks), Some(vs)) = (&mtp.k_scales, &mtp.v_scales)
            {
                ks.copy_from_host_bytes_on(&self.stream, &ms.k_scales)?;
                vs.copy_from_host_bytes_on(&self.stream, &ms.v_scales)?;
            }
            mtp.seq_pos = ms.seq_pos;
        }

        self.seq_pos = ckpt.seq_pos;
        self.kv_cache.seq_len = ckpt.seq_pos;
        self.rope_pos_delta = ckpt.rope_pos_delta;
        Ok(())
    }

}
