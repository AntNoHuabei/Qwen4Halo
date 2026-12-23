use std::collections::HashMap;

/// Token sampler supporting Greedy, Temperature, Top-K, Top-P (nucleus),
/// Repetition Penalty, Presence Penalty, and Frequency Penalty.
#[derive(Debug, Clone)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 42,
        }
    }
}

impl SamplerConfig {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 0,
        }
    }
}

pub struct Sampler {
    cfg: SamplerConfig,
    rng_state: u64,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Self {
        let seed = if cfg.seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { cfg.seed };
        Self {
            cfg,
            rng_state: seed,
        }
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        // XorShift64*
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
        (v as f32) / ((1u32 << 24) as f32)
    }

    #[inline]
    fn has_penalties(&self) -> bool {
        (self.cfg.repetition_penalty > 0.0 && (self.cfg.repetition_penalty - 1.0).abs() > 1e-6)
            || self.cfg.presence_penalty.abs() > 1e-6
            || self.cfg.frequency_penalty.abs() > 1e-6
    }

    fn build_token_counts(recent_tokens: &[u32]) -> HashMap<u32, u32> {
        let mut counts = HashMap::with_capacity(recent_tokens.len().min(4096));
        for &tok in recent_tokens {
            *counts.entry(tok).or_insert(0) += 1;
        }
        counts
    }

    #[inline]
    fn apply_penalties_to_logit(&self, mut v: f32, count: u32) -> f32 {
        if count == 0 || !v.is_finite() {
            return v;
        }
        if self.cfg.repetition_penalty > 0.0 && (self.cfg.repetition_penalty - 1.0).abs() > 1e-6 {
            if v > 0.0 {
                v /= self.cfg.repetition_penalty;
            } else {
                v *= self.cfg.repetition_penalty;
            }
        }
        if self.cfg.presence_penalty.abs() > 1e-6 {
            v -= self.cfg.presence_penalty;
        }
        if self.cfg.frequency_penalty.abs() > 1e-6 {
            v -= self.cfg.frequency_penalty * (count as f32);
        }
        v
    }

    /// 计算经过 NaN 清洗、repetition/presence/frequency penalty、temperature、top-k 与 top-p 截断后的稀疏概率分布。
    pub fn distribution(&self, logits: &mut [f32], recent_tokens: &[u32]) -> Vec<(u32, f32)> {
        assert!(!logits.is_empty(), "logits must not be empty");

        // Sanitize NaN / non-finite logits to -inf so neither greedy nor softmax gets poisoned
        for slot in logits.iter_mut() {
            if !slot.is_finite() {
                *slot = f32::NEG_INFINITY;
            }
        }

        if self.has_penalties() && !recent_tokens.is_empty() {
            let counts = Self::build_token_counts(recent_tokens);
            for (tok, count) in counts {
                if let Some(slot) = logits.get_mut(tok as usize) {
                    *slot = self.apply_penalties_to_logit(*slot, count);
                }
            }
        }

        // Greedy fast path
        if self.cfg.temperature <= 0.0 || self.cfg.top_k == 1 {
            let mut best_id = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_id = i;
                }
            }
            return vec![(best_id as u32, 1.0)];
        }

        let inv_temp = 1.0 / self.cfg.temperature;
        let mut cands: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v * inv_temp))
            .collect();

        // Top-K partial sort
        if self.cfg.top_k > 0 && self.cfg.top_k < cands.len() {
            let k = self.cfg.top_k;
            cands.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
            cands.truncate(k);
        }
        cands.sort_by(|a, b| b.1.total_cmp(&a.1));

        // Softmax
        let max_l = cands[0].1;
        let mut sum = 0.0f32;
        for c in &mut cands {
            c.1 = (c.1 - max_l).exp();
            sum += c.1;
        }
        let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        for c in &mut cands {
            c.1 *= inv_sum;
        }

        // Top-P (nucleus) truncation
        if self.cfg.top_p > 0.0 && self.cfg.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut cut = cands.len();
            for (i, c) in cands.iter().enumerate() {
                cum += c.1;
                if cum >= self.cfg.top_p {
                    cut = i + 1;
                    break;
                }
            }
            cands.truncate(cut);
            let norm: f32 = cands.iter().map(|c| c.1).sum();
            let inv = if norm > 0.0 { 1.0 / norm } else { 0.0 };
            for c in &mut cands {
                c.1 *= inv;
            }
        }
        cands
    }

    /// 直接基于 GPU 预筛的稀疏候选 `(token_id, logit)`（如 512 项）计算采样分布，
    /// 避免每次在 CPU 上扫描/排序全量 248K 词表（耗时从 ~3–5 ms 降到 < 10 μs）。
    pub fn distribution_from_candidates(
        &self,
        candidates: &[(u32, f32)],
        recent_tokens: &[u32],
    ) -> Vec<(u32, f32)> {
        assert!(!candidates.is_empty(), "candidates must not be empty");
        let counts = if self.has_penalties() && !recent_tokens.is_empty() {
            Some(Self::build_token_counts(recent_tokens))
        } else {
            None
        };

        let mut cands: Vec<(u32, f32)> = candidates
            .iter()
            .filter_map(|&(id, mut v)| {
                if !v.is_finite() {
                    return None;
                }
                if let Some(ref map) = counts
                    && let Some(&c) = map.get(&id)
                {
                    v = self.apply_penalties_to_logit(v, c);
                }
                Some((id, v))
            })
            .collect();
        if cands.is_empty() {
            return vec![(candidates[0].0, 1.0)];
        }

        if self.cfg.temperature <= 0.0 || self.cfg.top_k == 1 {
            let best = cands
                .iter()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map(|&(id, _)| id)
                .unwrap_or(0);
            return vec![(best, 1.0)];
        }

        let inv_temp = 1.0 / self.cfg.temperature;
        for c in &mut cands {
            c.1 *= inv_temp;
        }
        if self.cfg.top_k > 0 && self.cfg.top_k < cands.len() {
            let k = self.cfg.top_k;
            cands.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
            cands.truncate(k);
        }
        cands.sort_by(|a, b| b.1.total_cmp(&a.1));

        let max_l = cands[0].1;
        let mut sum = 0.0f32;
        for c in &mut cands {
            c.1 = (c.1 - max_l).exp();
            sum += c.1;
        }
        let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        for c in &mut cands {
            c.1 *= inv_sum;
        }

        if self.cfg.top_p > 0.0 && self.cfg.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut cut = cands.len();
            for (i, c) in cands.iter().enumerate() {
                cum += c.1;
                if cum >= self.cfg.top_p {
                    cut = i + 1;
                    break;
                }
            }
            cands.truncate(cut);
            let norm: f32 = cands.iter().map(|c| c.1).sum();
            let inv = if norm > 0.0 { 1.0 / norm } else { 0.0 };
            for c in &mut cands {
                c.1 *= inv;
            }
        }
        cands
    }

    pub fn sample_from_candidates(
        &mut self,
        candidates: &[(u32, f32)],
        recent_tokens: &[u32],
    ) -> u32 {
        let dist = self.distribution_from_candidates(candidates, recent_tokens);
        self.sample_from_dist(&dist)
    }

    pub fn sample_from_dist(&mut self, dist: &[(u32, f32)]) -> u32 {
        assert!(!dist.is_empty(), "distribution must not be empty");
        if dist.len() == 1 {
            return dist[0].0;
        }
        let r = self.next_f32();
        let mut cdf = 0.0f32;
        for &(id, prob) in dist {
            cdf += prob;
            if r <= cdf {
                return id;
            }
        }
        dist.last().unwrap().0
    }

    pub fn sample(&mut self, logits: &mut [f32], recent_tokens: &[u32]) -> u32 {
        let dist = self.distribution(logits, recent_tokens);
        self.sample_from_dist(&dist)
    }

    /// Leviathan et al. (2023) 无损推测拒绝采样：
    /// - 以概率 `min(1, q(draft) / p(draft))` 接受草稿 token（返回 `Ok(draft)`）
    /// - 拒绝时从精确残差分布 `norm(max(0, q(x) - p(x)))` 采样修正 token（返回 `Err(corrected)`）
    ///
    /// 数学上严格等价于直接从目标分布 `q` 采样，零质量损失！
    pub fn verify_speculative(
        &mut self,
        draft_tok: u32,
        draft_dist: &[(u32, f32)],
        target_dist: &[(u32, f32)],
    ) -> Result<u32, u32> {
        let p = draft_dist
            .iter()
            .find(|&&(id, _)| id == draft_tok)
            .map(|&(_, pr)| pr)
            .unwrap_or(0.0);
        let q = target_dist
            .iter()
            .find(|&&(id, _)| id == draft_tok)
            .map(|&(_, pr)| pr)
            .unwrap_or(0.0);

        if q >= p && q > 0.0 {
            return Ok(draft_tok);
        }
        if p > 0.0 && self.next_f32() * p <= q {
            return Ok(draft_tok);
        }

        // 构造残差分布 max(0, q(x) - p(x))
        let mut residual: Vec<(u32, f32)> = Vec::with_capacity(target_dist.len());
        let mut sum = 0.0f32;
        for &(id, qx) in target_dist {
            let px = draft_dist
                .iter()
                .find(|&&(did, _)| did == id)
                .map(|&(_, pr)| pr)
                .unwrap_or(0.0);
            let diff = (qx - px).max(0.0);
            if diff > 0.0 {
                residual.push((id, diff));
                sum += diff;
            }
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for item in &mut residual {
                item.1 *= inv;
            }
            Err(self.sample_from_dist(&residual))
        } else {
            Err(self.sample_from_dist(target_dist))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_nucleus_sampling_behave_deterministically() {
        let mut greedy = Sampler::new(SamplerConfig::greedy());
        let mut logits = vec![-1.0, 2.5, 0.3, 4.2, 1.0];
        assert_eq!(greedy.sample(&mut logits, &[]), 3);

        // With repetition penalty on token 3 (4.2 / 2.0 = 2.1 < 2.5), token 1 should win
        let mut penalized = Sampler::new(SamplerConfig {
            temperature: 0.0,
            repetition_penalty: 2.0,
            ..SamplerConfig::greedy()
        });
        let mut logits2 = vec![-1.0, 2.5, 0.3, 4.2, 1.0];
        assert_eq!(penalized.sample(&mut logits2, &[3]), 1);

        // Deterministic seeded top-k/top-p sampling
        let cfg = SamplerConfig {
            temperature: 0.8,
            top_k: 3,
            top_p: 0.85,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 12345,
        };
        let mut s1 = Sampler::new(cfg.clone());
        let mut s2 = Sampler::new(cfg);
        let mut l1 = vec![0.1, 1.5, 2.0, 1.8, -0.5];
        let mut l2 = l1.clone();
        assert_eq!(s1.sample(&mut l1, &[]), s2.sample(&mut l2, &[]));

        // Presence & frequency penalty work on both full logits and GPU top-k candidates
        let mut pres = Sampler::new(SamplerConfig {
            temperature: 0.0,
            presence_penalty: 2.0,
            ..SamplerConfig::greedy()
        });
        let cands = vec![(0, 1.0), (1, 2.5), (3, 4.2)];
        // Token 3: 4.2 - 2.0 = 2.2 < 2.5 -> token 1 wins
        assert_eq!(pres.sample_from_candidates(&cands, &[3, 3, 3]), 1);

        let mut freq = Sampler::new(SamplerConfig {
            temperature: 0.0,
            frequency_penalty: 1.0,
            ..SamplerConfig::greedy()
        });
        // Token 3 seen twice: 4.2 - 2.0 = 2.2 < 2.5 -> token 1 wins; seen once: 3.2 > 2.5 -> token 3 wins
        assert_eq!(freq.sample_from_candidates(&cands, &[3]), 3);
        assert_eq!(freq.sample_from_candidates(&cands, &[3, 3]), 1);

        // NaN logits must not poison greedy or nucleus sampling
        let mut nan_logits = vec![f32::NAN, -2.0, 3.5, f32::NAN];
        assert_eq!(greedy.sample(&mut nan_logits, &[]), 2);
    }
}
