//! 多会话混合 SSM+KV 内存快照池（LRU 淘汰）。
//!
//! Qwen4 是 30 层 Gated DeltaNet (线性注意力 SSM) + 10 层 Full Attention (KV Cache) 混合架构，
//! 无法像纯 Transformer 那样只截断 KV 长度；通过把每轮边界的完整状态快照到主机内存
//! （Strix Halo 128 GB UMA 下保存/恢复仅 ~2–3 ms），即可在多会话切换、客户端插队生成标题、
//! 重新生成与 BPE 漂移时实现近零开销恢复。

use qwen4_model::ModelStateCheckpoint;

pub struct CheckpointEntry {
    pub tokens: Vec<u64>,
    pub checkpoint: ModelStateCheckpoint,
    bytes: usize,
    last_used: u64,
}

pub struct CheckpointPool {
    entries: Vec<CheckpointEntry>,
    max_entries: usize,
    max_bytes: usize,
    total_bytes: usize,
    clock: u64,
}

impl CheckpointPool {
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            entries: Vec::new(),
            max_entries,
            max_bytes,
            total_bytes: 0,
            clock: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn entry(&self, idx: usize) -> &CheckpointEntry {
        &self.entries[idx]
    }

    pub fn contains_exact(&self, tokens: &[u64]) -> bool {
        self.entries.iter().any(|e| e.tokens.as_slice() == tokens)
    }

    pub fn insert(&mut self, tokens: Vec<u64>, checkpoint: ModelStateCheckpoint) {
        if tokens.is_empty() {
            return;
        }
        self.clock += 1;
        let tick = self.clock;
        if let Some(existing) = self.entries.iter_mut().find(|e| e.tokens == tokens) {
            existing.last_used = tick;
            return;
        }

        // 若池中已有同一长会话（>= 1024 tok）相距 <= 64 token 的前缀快照（例如刚结束大 Prefill
        // 的解码前快照与几步解码后的快照），原地升级替换，避免单次长会话占双份内存把其他会话挤出池！
        if let Some(near_idx) = self.entries.iter().position(|e| {
            e.tokens.len() >= 1024
                && tokens.len() > e.tokens.len()
                && tokens.len() - e.tokens.len() <= 64
                && tokens.starts_with(&e.tokens)
        }) {
            let old = self.entries.swap_remove(near_idx);
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
        }

        let bytes = checkpoint.total_bytes();
        while !self.entries.is_empty()
            && (self.entries.len() >= self.max_entries
                || self.total_bytes + bytes > self.max_bytes)
        {
            if let Some((lru_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
            {
                let removed = self.entries.swap_remove(lru_idx);
                self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
            } else {
                break;
            }
        }
        self.total_bytes += bytes;
        self.entries.push(CheckpointEntry {
            tokens,
            checkpoint,
            bytes,
            last_used: tick,
        });
    }

    /// 查找与 `prompt_ids` 严格匹配的最长前缀快照（严格小于 `prompt_ids.len()`，保留至少 1 token 用于计算 logits）。
    pub fn find_longest_prefix(&mut self, prompt_ids: &[u64]) -> Option<usize> {
        let best_idx = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                !e.tokens.is_empty()
                    && e.tokens.len() < prompt_ids.len()
                    && prompt_ids.starts_with(&e.tokens)
            })
            .max_by_key(|(_, e)| e.tokens.len())
            .map(|(idx, _)| idx);
        if let Some(idx) = best_idx {
            self.clock += 1;
            self.entries[idx].last_used = self.clock;
        }
        best_idx
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_checkpoint(seq_pos: usize, payload_bytes: usize) -> ModelStateCheckpoint {
        ModelStateCheckpoint {
            seq_pos,
            rope_pos_delta: 0,
            kv_k: vec![vec![0u8; payload_bytes]],
            kv_v: vec![],
            kv_k_scales: vec![],
            kv_v_scales: vec![],
            ssm_states: vec![],
            conv_states: vec![],
            ple_states: vec![],
            hc_streams: vec![],
            mtp_state: None,
        }
    }

    #[test]
    fn test_checkpoint_pool_longest_prefix_and_lru() {
        let mut pool = CheckpointPool::new(2, 1024);
        pool.insert(vec![1, 2, 3], dummy_checkpoint(3, 100));
        pool.insert(vec![1, 2, 3, 4, 5], dummy_checkpoint(5, 100));

        let idx = pool.find_longest_prefix(&[1, 2, 3, 4, 5, 6]).unwrap();
        assert_eq!(pool.entry(idx).tokens, vec![1, 2, 3, 4, 5]);

        let idx2 = pool.find_longest_prefix(&[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(pool.entry(idx2).tokens, vec![1, 2, 3]);

        pool.insert(vec![9, 8, 7], dummy_checkpoint(3, 100));
        assert_eq!(pool.len(), 2);
        assert!(pool.contains_exact(&[1, 2, 3]));
        assert!(pool.contains_exact(&[9, 8, 7]));

        // Verify near-duplicate dedup for large (>= 1024 tok) checkpoints within 64 tokens
        let mut pool2 = CheckpointPool::new(4, 1024);
        let base: Vec<u64> = (0..2048).collect();
        let mut extended = base.clone();
        extended.extend_from_slice(&[9991, 9992, 9993]);
        pool2.insert(base, dummy_checkpoint(2048, 400));
        pool2.insert(extended.clone(), dummy_checkpoint(2051, 410));
        assert_eq!(pool2.len(), 1);
        assert_eq!(pool2.total_bytes(), 410);
        assert!(pool2.contains_exact(&extended));
    }
}
