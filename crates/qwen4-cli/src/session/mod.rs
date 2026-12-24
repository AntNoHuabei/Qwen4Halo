//! 有状态多轮对话推理会话（`ChatSession`）。
//!
//! 子模块职责划分：
//! - `chatml.rs`     — ChatML 分段分词、助手精确 token 缓存、流式 UTF-8 解码
//! - `checkpoint.rs` — 多会话 SSM+KV 内存快照 LRU 池
//! - `mod.rs`        — Prefill（纯文本前缀复用 / 多模态双帧视频）与 Decode（自适应 MTP / 标准采样 / Thinking Budget）

mod chatml;
mod checkpoint;

use std::collections::{HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::Result;
use qwen4_core::{Qwen4Tokenizer, Sampler, SamplerConfig};
use qwen4_model::{EncodedImage, Qwen4Model, RgbImage};

use chatml::{StreamingUtf8Decoder, encode_chatml_message_tokens, encode_chatml_tokens_cached};
pub use checkpoint::CheckpointPool;

pub const DEFAULT_MAX_IMAGE_PIXELS: usize = 512 * 512;
const DEFAULT_MAX_CHECKPOINTS: usize = 16;
const DEFAULT_MAX_CHECKPOINT_BYTES: usize = 4 * 1024 * 1024 * 1024; // 4 GB（128 GB UMA 中占比 ~3%，容纳多个 80K 长会话不互相驱逐）
const MAX_ASSISTANT_TOKEN_CACHE: usize = 512;
const MAX_VISION_ENCODE_CACHE: usize = 256;
const MAX_VISION_UNPAIRABLE_CACHE: usize = 512;

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[derive(Debug, Clone)]
pub struct ChatToolCall {
    pub name: String,
    pub arguments: serde_json::Value,
}

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    /// 可选思考内容（历史 `assistant` 消息中的 `reasoning_content`）。
    pub reasoning_content: Option<String>,
    /// 历史 `assistant` 消息发起的结构化工具调用列表（由 `chatml.rs` 按 Qwen4 官方段式编码渲染）。
    pub tool_calls: Vec<ChatToolCall>,
    /// 仅用于 `system` 消息：原始工具 JSON Schema 列表（以 `allow_special=false` 独立编码防注入）。
    pub tool_declarations: Vec<String>,
    /// 可选图片/视频帧（本地路径、`data:image/...;base64,...` 或极速 `data:image/x-q4h-rgb;...`）。
    pub images: Vec<String>,
}

impl ChatMessage {
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_declarations: Vec::new(),
            images: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct GenerationParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub seed: Option<u64>,
    pub enable_thinking: bool,
    /// 思考 token 上限（如 `low=256`、`medium=1024`）；达上限自动注入 `</think>` 收敛答案。
    pub thinking_budget: Option<usize>,
    pub use_mtp: bool,
    /// `0` = 上下文自适应 `K=1 <-> K=2`；`1` = 固定 Batch-2；`2` = 固定 Batch-3。
    pub mtp_steps: usize,
    pub stop: Vec<String>,
}

impl Default for GenerationParams {
    fn default() -> Self {
        Self {
            max_tokens: 16384,
            temperature: 0.0,
            top_p: 0.95,
            top_k: 20,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: None,
            enable_thinking: false,
            thinking_budget: None,
            use_mtp: true,
            mtp_steps: 1,
            stop: Vec::new(),
        }
    }
}

fn next_sampling_seed() -> u64 {
    static SEED_SEQ: AtomicU64 = AtomicU64::new(1);
    let seq = SEED_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x517C_C1B7_2722_0A95);
    nanos ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

#[derive(Debug, Clone, Default)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub cached_prefix_tokens: usize,
    pub checkpoint_restored: bool,
    pub checkpoint_restore_ms: f64,
    pub completion_tokens: usize,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub mtp_hits: usize,
    pub mtp_total: usize,
    pub mtp_k1_steps: usize,
    pub mtp_k2_steps: usize,
    pub finish_reason: String,
}

impl GenerationStats {
    pub fn prefill_tps(&self) -> f64 {
        let new_prompt = self.prompt_tokens.saturating_sub(self.cached_prefix_tokens);
        if self.prefill_s > 0.0 {
            new_prompt as f64 / self.prefill_s
        } else {
            0.0
        }
    }

    pub fn decode_tps(&self) -> f64 {
        if self.decode_s > 0.0 {
            self.completion_tokens as f64 / self.decode_s
        } else {
            0.0
        }
    }
}

/// Prefill 阶段输出：首步采样输入 + 缓存命中统计。
struct PrefillOutcome {
    prompt_tokens: usize,
    cached_prefix_tokens: usize,
    checkpoint_restored: bool,
    checkpoint_restore_ms: f64,
    first_greedy_tok: Option<u32>,
    first_topk_cands: Option<Vec<(u32, f32)>>,
    logits: Vec<f32>,
}

/// 解码循环共享状态：统一封装 UTF-8 输出、Stop 词判定与 Thinking Budget 计数。
struct DecodeEmitter<'a, F> {
    tokenizer: &'a Qwen4Tokenizer,
    stop: &'a [String],
    thinking_budget: Option<usize>,
    think_start_id: Option<u32>,
    think_end_id: Option<u32>,
    in_thinking: bool,
    think_tokens: usize,
    utf8: StreamingUtf8Decoder,
    full_text: String,
    generated_ids: Vec<u32>,
    finish_reason: String,
    on_chunk: F,
}

impl<'a, F: FnMut(&str) -> Result<bool>> DecodeEmitter<'a, F> {
    fn new(
        tokenizer: &'a Qwen4Tokenizer,
        params: &'a GenerationParams,
        max_gen: usize,
        on_chunk: F,
    ) -> Self {
        Self {
            tokenizer,
            stop: &params.stop,
            thinking_budget: params.thinking_budget,
            think_start_id: tokenizer.encode("<think>", true).first().copied(),
            think_end_id: tokenizer.encode("</think>", true).first().copied(),
            in_thinking: params.enable_thinking,
            think_tokens: 0,
            utf8: StreamingUtf8Decoder::new(),
            full_text: String::new(),
            generated_ids: Vec::with_capacity(max_gen),
            finish_reason: "length".to_string(),
            on_chunk,
        }
    }

    /// 若达到思考预算上限，将当前待发射 token 替换为 `</think>`。
    fn apply_thinking_budget(&self, next_tok: u32) -> u32 {
        if let (Some(budget), Some(end_id)) = (self.thinking_budget, self.think_end_id)
            && self.in_thinking
            && self.think_tokens >= budget
            && next_tok != end_id
        {
            return end_id;
        }
        next_tok
    }

    fn is_eos(&self, tok: u32) -> bool {
        tok == self.tokenizer.eos_id || tok == self.tokenizer.pad_id
    }

    /// 发射单个生成 token；返回 `Ok(false)` 表示命中 stop 词或客户端断开连接。
    fn emit(&mut self, tok: u32) -> Result<bool> {
        if Some(tok) == self.think_start_id {
            self.in_thinking = true;
        } else if Some(tok) == self.think_end_id {
            self.in_thinking = false;
        } else if self.in_thinking {
            self.think_tokens += 1;
        }

        self.generated_ids.push(tok);
        let bytes = self.tokenizer.decode_bytes(&[tok]);
        let piece = self.utf8.push_bytes(&bytes);
        if !piece.is_empty() {
            self.full_text.push_str(&piece);
            if !self.stop.is_empty()
                && self.stop.iter().any(|s| !s.is_empty() && self.full_text.ends_with(s))
            {
                self.finish_reason = "stop".to_string();
                let _ = (self.on_chunk)(&piece)?;
                return Ok(false);
            }
            if !(self.on_chunk)(&piece)? {
                self.finish_reason = "stop".to_string();
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn flush_tail(&mut self) {
        let tail = self.utf8.flush();
        if !tail.is_empty() {
            self.full_text.push_str(&tail);
            let _ = (self.on_chunk)(&tail);
        }
    }
}

pub struct ChatSession {
    pub model: Qwen4Model,
    pub tokenizer: Qwen4Tokenizer,
    pub model_dir: PathBuf,
    /// 当前驻留在 GPU 状态中的纯文本精确 token 序列（纯文本模式下 `cached_tokens.len() == model.seq_pos`）。
    cached_tokens: Vec<u32>,
    /// 当前驻留在 GPU 状态中的多模态步进键序列（含图片前缀的精确复用，`cached_mm_keys.len() == model.seq_pos`）。
    cached_mm_keys: Vec<u64>,
    /// ViT 编码结果真 LRU 缓存（按图片内容哈希键控，多轮带图对话免重复 27 层 ViT 编码）。
    vision_encode_cache: VecDeque<(u64, Arc<EncodedImage>)>,
    /// 记录已确认分辨率不匹配、无法配对为双帧视频的相邻图片对哈希，避免后续轮次重复 base64 解码。
    vision_unpairable_pairs: HashSet<u64>,
    /// 多会话混合状态内存快照池（4 GB 上限）。
    pub checkpoints: CheckpointPool,
    /// 历史助手回复原文 → 精确 token IDs 缓存，防止多轮重分词 BPE 漂移。
    assistant_token_cache: VecDeque<(String, Vec<u32>)>,
}

impl ChatSession {
    pub fn new(model: Qwen4Model, tokenizer: Qwen4Tokenizer, model_dir: PathBuf) -> Self {
        Self {
            model,
            tokenizer,
            model_dir,
            cached_tokens: Vec::new(),
            cached_mm_keys: Vec::new(),
            vision_encode_cache: VecDeque::with_capacity(MAX_VISION_ENCODE_CACHE),
            vision_unpairable_pairs: HashSet::new(),
            checkpoints: CheckpointPool::new(DEFAULT_MAX_CHECKPOINTS, DEFAULT_MAX_CHECKPOINT_BYTES),
            assistant_token_cache: VecDeque::with_capacity(MAX_ASSISTANT_TOKEN_CACHE),
        }
    }

    pub fn reset(&mut self) -> Result<()> {
        self.model.reset()?;
        self.cached_tokens.clear();
        self.cached_mm_keys.clear();
        Ok(())
    }

    pub fn cached_len(&self) -> usize {
        self.cached_tokens.len().max(self.cached_mm_keys.len())
    }

    fn get_cached_vision(&mut self, hash: u64) -> Option<Arc<EncodedImage>> {
        let pos = self.vision_encode_cache.iter().rposition(|(h, _)| *h == hash)?;
        let entry = self.vision_encode_cache.remove(pos)?;
        let arc = Arc::clone(&entry.1);
        self.vision_encode_cache.push_back(entry);
        Some(arc)
    }

    fn put_cached_vision(&mut self, hash: u64, enc: Arc<EncodedImage>) {
        if let Some(pos) = self.vision_encode_cache.iter().rposition(|(h, _)| *h == hash) {
            self.vision_encode_cache.remove(pos);
        }
        while self.vision_encode_cache.len() >= MAX_VISION_ENCODE_CACHE {
            self.vision_encode_cache.pop_front();
        }
        self.vision_encode_cache.push_back((hash, enc));
    }

    fn snapshot_live_state_if_worthwhile(&mut self) {
        let keys: Vec<u64> = if !self.cached_mm_keys.is_empty()
            && self.cached_mm_keys.len() == self.model.seq_pos
        {
            self.cached_mm_keys.clone()
        } else if !self.cached_tokens.is_empty()
            && self.cached_tokens.len() == self.model.seq_pos
        {
            self.cached_tokens.iter().map(|&t| t as u64).collect()
        } else {
            return;
        };
        if keys.len() < 16 || self.checkpoints.contains_exact(&keys) {
            return;
        }
        match self.model.capture_checkpoint() {
            Ok(ckpt) => self.checkpoints.insert(keys, ckpt),
            Err(e) => eprintln!("  [checkpoint-warn] capture_checkpoint failed: {e}"),
        }
    }

    /// 完整对话生成入口：自动路由多模态/纯文本 Prefill 与自适应 MTP/标准采样 Decode。
    pub fn generate_messages<F>(
        &mut self,
        messages: &[ChatMessage],
        params: &GenerationParams,
        on_chunk: F,
    ) -> Result<(String, GenerationStats)>
    where
        F: FnMut(&str) -> Result<bool>,
    {
        let has_images = messages.iter().any(|m| !m.images.is_empty());
        let use_mtp_spec = params.use_mtp && self.model.mtp.is_some();
        let max_seq = self.model.kv_cache.max_seq_len;

        // 1. Prefill 阶段
        let t_prefill = Instant::now();
        let prefill = if has_images {
            self.prefill_multimodal(messages, params, use_mtp_spec, max_seq)?
        } else {
            let Some(out) = self.prefill_text_with_cache(messages, params, use_mtp_spec, max_seq)? else {
                return Ok((
                    String::new(),
                    GenerationStats {
                        finish_reason: "stop".to_string(),
                        ..Default::default()
                    },
                ));
            };
            out
        };
        let prefill_s = t_prefill.elapsed().as_secs_f64();

        // 2. Decode 阶段
        let mut sampler = Sampler::new(if params.temperature <= 0.0 {
            SamplerConfig {
                presence_penalty: params.presence_penalty,
                frequency_penalty: params.frequency_penalty,
                repetition_penalty: params.repetition_penalty,
                ..SamplerConfig::greedy()
            }
        } else {
            SamplerConfig {
                temperature: params.temperature,
                top_k: params.top_k,
                top_p: params.top_p,
                repetition_penalty: params.repetition_penalty,
                presence_penalty: params.presence_penalty,
                frequency_penalty: params.frequency_penalty,
                seed: params.seed.unwrap_or_else(next_sampling_seed),
            }
        });
        let available_ctx = max_seq.saturating_sub(self.model.seq_pos + 2);
        let max_gen = params.max_tokens.min(available_ctx);

        let mut logits = prefill.logits;
        let first_tok = match (prefill.first_greedy_tok, prefill.first_topk_cands.as_deref()) {
            (Some(t), _) => t,
            (None, Some(cands)) => sampler.sample_from_candidates(cands, &[]),
            (None, None) => sampler.sample(&mut logits, &[]),
        };

        let has_penalties = params.presence_penalty.abs() > 1e-6
            || params.frequency_penalty.abs() > 1e-6
            || (params.repetition_penalty > 0.0 && (params.repetition_penalty - 1.0).abs() > 1e-6);
        let pure_greedy = params.temperature <= 0.0 && !has_penalties;

        let mut emitter = DecodeEmitter::new(&self.tokenizer, params, max_gen, on_chunk);
        let t_decode = Instant::now();
        let (mtp_hits, mtp_total, mtp_k1_steps, mtp_k2_steps) =
            if use_mtp_spec && pure_greedy {
                decode_mtp_adaptive(
                    &mut self.model,
                    &mut self.cached_tokens,
                    first_tok,
                    max_gen,
                    max_seq,
                    params.mtp_steps,
                    &mut emitter,
                )?
            } else if use_mtp_spec {
                decode_mtp_stochastic(
                    &mut self.model,
                    &mut self.cached_tokens,
                    first_tok,
                    max_gen,
                    max_seq,
                    params.mtp_steps,
                    &mut sampler,
                    &mut emitter,
                )?
            } else {
                decode_standard(
                    &mut self.model,
                    &mut self.cached_tokens,
                    first_tok,
                    max_gen,
                    if pure_greedy { 0.0 } else { params.temperature.max(1e-6) },
                    &mut sampler,
                    &mut emitter,
                )?;
                (0, 0, 0, 0)
            };
        emitter.flush_tail();
        // 确保末步 commit_verify* 排队的异步 D2D/回滚全部完成，避免未同步指令跨请求空闲挂起。
        self.model.stream.synchronize()?;
        let decode_s = t_decode.elapsed().as_secs_f64();

        // 3. 同步多模态前缀键 & 记录精确助手 token ID 供下一轮零漂移缓存复用
        if has_images {
            self.cached_mm_keys
                .extend(self.cached_tokens.drain(..).map(|t| t as u64));
        }
        if !emitter.full_text.is_empty() && !emitter.generated_ids.is_empty() {
            if self.assistant_token_cache.len() >= MAX_ASSISTANT_TOKEN_CACHE {
                self.assistant_token_cache.pop_front();
            }
            self.assistant_token_cache
                .push_back((emitter.full_text.clone(), emitter.generated_ids.clone()));
        }

        let stats = GenerationStats {
            prompt_tokens: prefill.prompt_tokens,
            cached_prefix_tokens: prefill.cached_prefix_tokens,
            checkpoint_restored: prefill.checkpoint_restored,
            checkpoint_restore_ms: prefill.checkpoint_restore_ms,
            completion_tokens: emitter.generated_ids.len(),
            prefill_s,
            decode_s,
            mtp_hits,
            mtp_total,
            mtp_k1_steps,
            mtp_k2_steps,
            finish_reason: emitter.finish_reason,
        };
        Ok((emitter.full_text, stats))
    }

    /// 纯文本 Prefill：优先零拷贝复用 GPU 活态 → 次选 2 ms 恢复内存快照池 → 最后全量计算。
    fn prefill_text_with_cache(
        &mut self,
        messages: &[ChatMessage],
        params: &GenerationParams,
        use_mtp_spec: bool,
        max_seq: usize,
    ) -> Result<Option<PrefillOutcome>> {
        let prompt_ids = encode_chatml_tokens_cached(
            &self.tokenizer,
            messages,
            params.enable_thinking,
            Some(&self.assistant_token_cache),
        );
        if prompt_ids.is_empty() {
            return Ok(None);
        }
        if prompt_ids.len() >= max_seq {
            anyhow::bail!(
                "prompt length ({}) exceeds allocated max_seq_len ({}); restart with a larger --max-seq-len",
                prompt_ids.len(),
                max_seq
            );
        }

        let mut checkpoint_restored = false;
        let mut checkpoint_restore_ms = 0.0f64;

        let live_hit = !self.cached_tokens.is_empty()
            && self.cached_tokens.len() == self.model.seq_pos
            && prompt_ids.len() > self.cached_tokens.len()
            && prompt_ids.starts_with(&self.cached_tokens);

        let start_idx = if live_hit {
            let idx = self.cached_tokens.len();
            if use_mtp_spec
                && idx > 0
                && self.model.mtp.as_ref().is_some_and(|m| m.seq_pos < idx)
            {
                self.model.mtp_fill_kv_only(prompt_ids[idx], idx - 1)?;
            }
            idx
        } else {
            // 切换会话前先将当前活态存入 RAM 快照池
            self.snapshot_live_state_if_worthwhile();
            let prompt_keys: Vec<u64> = prompt_ids.iter().map(|&t| t as u64).collect();
            if let Some(best_idx) = self.checkpoints.find_longest_prefix(&prompt_keys) {
                let t_rest = Instant::now();
                let restored_tokens: Vec<u32> = self
                    .checkpoints
                    .entry(best_idx)
                    .tokens
                    .iter()
                    .map(|&k| k as u32)
                    .collect();
                self.model
                    .restore_checkpoint(&self.checkpoints.entry(best_idx).checkpoint)?;
                self.cached_mm_keys.clear();
                self.cached_tokens = restored_tokens;
                checkpoint_restored = true;
                checkpoint_restore_ms = t_rest.elapsed().as_secs_f64() * 1e3;
                let idx = self.cached_tokens.len();
                if use_mtp_spec
                    && idx > 0
                    && self.model.mtp.as_ref().is_some_and(|m| m.seq_pos < idx)
                {
                    self.model.mtp_fill_kv_only(prompt_ids[idx], idx - 1)?;
                }
                println!(
                    "  [checkpoint-hit] restored {idx}/{} tokens in {:.2}ms (pool={} slots, {:.0} MB)",
                    prompt_ids.len(),
                    checkpoint_restore_ms,
                    self.checkpoints.len(),
                    self.checkpoints.total_bytes() as f64 / (1024.0 * 1024.0)
                );
                idx
            } else {
                if !self.cached_tokens.is_empty() {
                    let common = prompt_ids
                        .iter()
                        .zip(self.cached_tokens.iter())
                        .take_while(|(a, b)| a == b)
                        .count();
                    println!(
                        "  [prefix-cache miss] matched={common}/{} (new_len={}) -> saved live state to pool ({} slots)",
                        self.cached_tokens.len(),
                        prompt_ids.len(),
                        self.checkpoints.len()
                    );
                }
                self.reset()?;
                0
            }
        };

        let new_prefill = prompt_ids.len().saturating_sub(start_idx);
        if start_idx + 1 < prompt_ids.len() {
            let prefill_slice = &prompt_ids[start_idx..prompt_ids.len() - 1];
            let mtp_next = use_mtp_spec.then_some(&prompt_ids[start_idx + 1..]);
            self.model.forward_prefill_tokens(prefill_slice, mtp_next)?;
            self.cached_tokens.extend_from_slice(prefill_slice);
            // 较大 Prefill 后顺手留一份解码前快照，方便「重新生成」秒级恢复
            if new_prefill >= 64 {
                self.snapshot_live_state_if_worthwhile();
            }
        }

        let mut first_greedy_tok = None;
        let mut first_topk_cands = None;
        let logits = Vec::new();
        if let Some(&last_tok) = prompt_ids.last() {
            if params.temperature <= 0.0 {
                first_greedy_tok = Some(self.model.forward_token_greedy(last_tok)?);
            } else {
                first_topk_cands = Some(self.model.forward_token_topk(last_tok)?);
            }
            self.cached_tokens.push(last_tok);
        }

        Ok(Some(PrefillOutcome {
            prompt_tokens: prompt_ids.len(),
            cached_prefix_tokens: start_idx,
            checkpoint_restored,
            checkpoint_restore_ms,
            first_greedy_tok,
            first_topk_cands,
            logits,
        }))
    }

    /// 多模态 Prefill：27 层 BF16 WMMA ViT 编码（相邻同尺寸帧自动双帧打包进 `temporal_patch_size=2`）+ 3D M-RoPE。
    /// 与纯文本路径完全对齐 ChatML（完整保留 `system.tool_declarations`、`assistant.tool_calls`、`<think>`），
    /// 并支持带图多轮对话的 ViT 结果缓存与 GPU 前缀零重算复用！
    fn prefill_multimodal(
        &mut self,
        messages: &[ChatMessage],
        params: &GenerationParams,
        use_mtp_spec: bool,
        max_seq: usize,
    ) -> Result<PrefillOutcome> {
        self.model.ensure_vision_loaded(&self.model_dir)?;

        let image_token_id = self.model.config.image_token_id.unwrap_or(248_056);
        let vision_start_id = self.model.config.vision_start_token_id.unwrap_or(248_053);
        let vision_end_id = self.model.config.vision_end_token_id.unwrap_or(248_054);

        enum PrefillStep {
            Text { tok: u32, rope_pos: i32 },
            Vision { img_idx: usize, tok_idx: usize, pos_t: i32, pos_h: i32, pos_w: i32 },
        }

        let mut encoded_images: Vec<Arc<EncodedImage>> = Vec::new();
        let mut steps: Vec<PrefillStep> = Vec::new();
        let mut step_keys: Vec<u64> = Vec::new();
        let mut cur_rope_pos: i32 = 0;

        for msg in messages {
            if msg.images.is_empty() {
                let mut msg_toks = Vec::new();
                encode_chatml_message_tokens(
                    &self.tokenizer,
                    msg,
                    Some(&self.assistant_token_cache),
                    &mut msg_toks,
                );
                for tok in msg_toks {
                    steps.push(PrefillStep::Text { tok, rope_pos: cur_rope_pos });
                    step_keys.push(tok as u64);
                    cur_rope_pos += 1;
                }
                continue;
            }

            for tok in self.tokenizer.encode(&format!("<|im_start|>{}\n", msg.role), true) {
                steps.push(PrefillStep::Text { tok, rope_pos: cur_rope_pos });
                step_keys.push(tok as u64);
                cur_rope_pos += 1;
            }

            let mut fi = 0usize;
            let mut temporal_idx = 0i32;
            while fi < msg.images.len() {
                let url0 = &msg.images[fi];
                let (img_hash, enc) = if fi + 1 < msg.images.len() {
                    let url1 = &msg.images[fi + 1];
                    let pair_hash = fnv1a_64(url0.as_bytes())
                        ^ fnv1a_64(url1.as_bytes()).rotate_left(17)
                        ^ 0x9E37_79B9_7F4A_7C15;
                    if let Some(cached) = self.get_cached_vision(pair_hash) {
                        fi += 2;
                        (pair_hash, cached)
                    } else if self.vision_unpairable_pairs.contains(&pair_hash) {
                        let h0 = fnv1a_64(url0.as_bytes());
                        let e = if let Some(cached) = self.get_cached_vision(h0) {
                            cached
                        } else {
                            let f0 = RgbImage::load_from_url_or_path(url0, DEFAULT_MAX_IMAGE_PIXELS)?;
                            let e = Arc::new(self.model.vision.as_mut().unwrap().encode_image(
                                &self.model.rt,
                                &self.model.stream,
                                &self.model.ops,
                                &f0,
                            )?);
                            self.put_cached_vision(h0, Arc::clone(&e));
                            e
                        };
                        fi += 1;
                        (h0, e)
                    } else {
                        let f0 = RgbImage::load_from_url_or_path(url0, DEFAULT_MAX_IMAGE_PIXELS)?;
                        let f1 = RgbImage::load_from_url_or_path(url1, DEFAULT_MAX_IMAGE_PIXELS)?;
                        if f0.width == f1.width && f0.height == f1.height {
                            let e = Arc::new(self.model.vision.as_mut().unwrap().encode_frame_pair(
                                &self.model.rt,
                                &self.model.stream,
                                &self.model.ops,
                                &f0,
                                &f1,
                            )?);
                            self.put_cached_vision(pair_hash, Arc::clone(&e));
                            fi += 2;
                            (pair_hash, e)
                        } else {
                            if self.vision_unpairable_pairs.len() >= MAX_VISION_UNPAIRABLE_CACHE {
                                self.vision_unpairable_pairs.clear();
                            }
                            self.vision_unpairable_pairs.insert(pair_hash);
                            let h0 = fnv1a_64(url0.as_bytes());
                            let e = if let Some(cached) = self.get_cached_vision(h0) {
                                cached
                            } else {
                                let e = Arc::new(self.model.vision.as_mut().unwrap().encode_image(
                                    &self.model.rt,
                                    &self.model.stream,
                                    &self.model.ops,
                                    &f0,
                                )?);
                                self.put_cached_vision(h0, Arc::clone(&e));
                                e
                            };
                            fi += 1;
                            (h0, e)
                        }
                    }
                } else {
                    let h0 = fnv1a_64(url0.as_bytes());
                    let e = if let Some(cached) = self.get_cached_vision(h0) {
                        cached
                    } else {
                        let f0 = RgbImage::load_from_url_or_path(url0, DEFAULT_MAX_IMAGE_PIXELS)?;
                        let e = Arc::new(self.model.vision.as_mut().unwrap().encode_image(
                            &self.model.rt,
                            &self.model.stream,
                            &self.model.ops,
                            &f0,
                        )?);
                        self.put_cached_vision(h0, Arc::clone(&e));
                        e
                    };
                    fi += 1;
                    (h0, e)
                };

                let img_idx = encoded_images.len();
                let llm_h = enc.grid_thw[1] / 2;
                let llm_w = enc.grid_thw[2] / 2;
                encoded_images.push(enc);

                steps.push(PrefillStep::Text { tok: vision_start_id, rope_pos: cur_rope_pos });
                step_keys.push(vision_start_id as u64);
                cur_rope_pos += 1;

                let start_pos = cur_rope_pos;
                let img_tag = (1u64 << 63) | ((img_hash & 0x7FFF_FFFF) << 32);
                for r in 0..llm_h {
                    for c in 0..llm_w {
                        let tok_idx = r * llm_w + c;
                        steps.push(PrefillStep::Vision {
                            img_idx,
                            tok_idx,
                            pos_t: start_pos + temporal_idx,
                            pos_h: start_pos + r as i32,
                            pos_w: start_pos + c as i32,
                        });
                        step_keys.push(img_tag | (tok_idx as u64));
                    }
                }
                cur_rope_pos = start_pos + (llm_h.max(llm_w) as i32).max(temporal_idx + 1);
                temporal_idx += 1;

                steps.push(PrefillStep::Text { tok: vision_end_id, rope_pos: cur_rope_pos });
                step_keys.push(vision_end_id as u64);
                cur_rope_pos += 1;
            }

            if !msg.content.is_empty() {
                for tok in self.tokenizer.encode(&msg.content, false) {
                    steps.push(PrefillStep::Text { tok, rope_pos: cur_rope_pos });
                    step_keys.push(tok as u64);
                    cur_rope_pos += 1;
                }
            }
            let close_tag = if msg.role == "tool" { "\n<|im_end|>\n" } else { "<|im_end|>\n" };
            for tok in self.tokenizer.encode(close_tag, true) {
                steps.push(PrefillStep::Text { tok, rope_pos: cur_rope_pos });
                step_keys.push(tok as u64);
                cur_rope_pos += 1;
            }
        }

        let tail_prompt = if params.enable_thinking {
            "<|im_start|>assistant\n<think>"
        } else {
            "<|im_start|>assistant\n<think></think>"
        };
        for tok in self.tokenizer.encode(tail_prompt, true) {
            steps.push(PrefillStep::Text { tok, rope_pos: cur_rope_pos });
            step_keys.push(tok as u64);
            cur_rope_pos += 1;
        }

        let total = steps.len();
        if total >= max_seq {
            anyhow::bail!("multimodal prompt length ({total}) exceeds max_seq_len ({max_seq})");
        }

        let all_ple_toks: Vec<u32> = steps
            .iter()
            .map(|s| match s {
                PrefillStep::Text { tok, .. } => *tok,
                PrefillStep::Vision { .. } => image_token_id,
            })
            .collect();

        // 多模态增量前缀缓存复用：支持「带图多轮连续命中」与「纯文本会话首贴图无缝续接」
        let mm_live_hit = !self.cached_mm_keys.is_empty()
            && self.cached_mm_keys.len() == self.model.seq_pos
            && step_keys.len() > self.cached_mm_keys.len()
            && step_keys.starts_with(&self.cached_mm_keys);

        let text_to_mm_hit = !mm_live_hit
            && !self.cached_tokens.is_empty()
            && self.cached_tokens.len() == self.model.seq_pos
            && step_keys.len() > self.cached_tokens.len()
            && self
                .cached_tokens
                .iter()
                .enumerate()
                .all(|(i, &t)| step_keys[i] == t as u64);

        let mut checkpoint_restored = false;
        let mut checkpoint_restore_ms = 0.0f64;

        let start_idx = if mm_live_hit {
            let idx = self.cached_mm_keys.len();
            if use_mtp_spec
                && idx > 0
                && self.model.mtp.as_ref().is_some_and(|m| m.seq_pos < idx)
            {
                self.model.mtp_fill_kv_only(all_ple_toks[idx], idx - 1)?;
            }
            idx
        } else if text_to_mm_hit {
            let idx = self.cached_tokens.len();
            if use_mtp_spec
                && idx > 0
                && self.model.mtp.as_ref().is_some_and(|m| m.seq_pos < idx)
            {
                self.model.mtp_fill_kv_only(all_ple_toks[idx], idx - 1)?;
            }
            self.cached_tokens.clear();
            idx
        } else {
            self.snapshot_live_state_if_worthwhile();
            if let Some(best_idx) = self.checkpoints.find_longest_prefix(&step_keys) {
                let t_rest = Instant::now();
                let restored_keys = self.checkpoints.entry(best_idx).tokens.clone();
                self.model
                    .restore_checkpoint(&self.checkpoints.entry(best_idx).checkpoint)?;
                self.cached_tokens.clear();
                self.cached_mm_keys = restored_keys;
                checkpoint_restored = true;
                checkpoint_restore_ms = t_rest.elapsed().as_secs_f64() * 1e3;
                let idx = self.cached_mm_keys.len();
                if use_mtp_spec
                    && idx > 0
                    && self.model.mtp.as_ref().is_some_and(|m| m.seq_pos < idx)
                {
                    self.model.mtp_fill_kv_only(all_ple_toks[idx], idx - 1)?;
                }
                println!(
                    "  [mm-checkpoint-hit] restored {idx}/{} tokens in {:.2}ms (pool={} slots, {:.0} MB)",
                    step_keys.len(),
                    checkpoint_restore_ms,
                    self.checkpoints.len(),
                    self.checkpoints.total_bytes() as f64 / (1024.0 * 1024.0)
                );
                idx
            } else {
                if !self.cached_mm_keys.is_empty() {
                    let common = step_keys
                        .iter()
                        .zip(self.cached_mm_keys.iter())
                        .take_while(|(a, b)| a == b)
                        .count();
                    println!(
                        "  [mm-cache miss] matched={common}/{} (new_len={}) -> saved live state to pool ({} slots)",
                        self.cached_mm_keys.len(),
                        step_keys.len(),
                        self.checkpoints.len()
                    );
                }
                self.reset()?;
                0
            }
        };

        let new_prefill = total.saturating_sub(start_idx);

        // 将连续文本段和连续视觉段分批送入 Batch Prefill
        let mut idx = start_idx;
        while idx + 1 < total {
            match steps[idx] {
                PrefillStep::Text { rope_pos, .. } => {
                    let mut end = idx;
                    let mut toks = Vec::new();
                    while end + 1 < total {
                        if let PrefillStep::Text { tok, .. } = steps[end] {
                            toks.push(tok);
                            end += 1;
                        } else {
                            break;
                        }
                    }
                    self.model.rope_pos_delta = rope_pos - (self.model.seq_pos as i32);
                    let mtp_next = use_mtp_spec.then_some(&all_ple_toks[idx + 1..end + 1]);
                    self.model.forward_prefill_tokens(&toks, mtp_next)?;
                    idx = end;
                }
                PrefillStep::Vision { img_idx, .. } => {
                    let mut end = idx;
                    let (mut pt, mut ph, mut pw) = (Vec::new(), Vec::new(), Vec::new());
                    let mut start_tok = 0usize;
                    while end + 1 < total {
                        if let PrefillStep::Vision {
                            img_idx: ii,
                            tok_idx,
                            pos_t,
                            pos_h,
                            pos_w,
                        } = steps[end]
                            && ii == img_idx
                        {
                            if end == idx {
                                start_tok = tok_idx;
                            }
                            pt.push(pos_t);
                            ph.push(pos_h);
                            pw.push(pos_w);
                            end += 1;
                        } else {
                            break;
                        }
                    }
                    let enc = &encoded_images[img_idx];
                    let hdim = enc.out_hidden_size;
                    let emb_slice = &enc.embeddings[start_tok * hdim..(start_tok + end - idx) * hdim];
                    let mtp_next = use_mtp_spec.then_some(&all_ple_toks[idx + 1..end + 1]);
                    self.model.forward_prefill_embeddings_3d(
                        emb_slice,
                        image_token_id,
                        &pt,
                        &ph,
                        &pw,
                        mtp_next,
                    )?;
                    idx = end;
                }
            }
        }

        // 较大多模态 Prefill 后顺手留一份解码前快照，避免工具调用重试/切换时重复全量计算
        if new_prefill >= 256 && total > 1 {
            if let Some(PrefillStep::Text { rope_pos, .. }) = steps.last() {
                self.model.rope_pos_delta = *rope_pos - (self.model.seq_pos as i32);
            }
            self.cached_tokens.clear();
            self.cached_mm_keys = step_keys[..total - 1].to_vec();
            self.snapshot_live_state_if_worthwhile();
        }

        let mut first_greedy_tok = None;
        let mut first_topk_cands = None;
        let mut logits = Vec::new();
        if let Some(last_step) = steps.last() {
            match *last_step {
                PrefillStep::Text { tok, rope_pos } => {
                    self.model.rope_pos_delta = rope_pos - (self.model.seq_pos as i32);
                    if params.temperature <= 0.0 {
                        first_greedy_tok = Some(self.model.forward_token_greedy(tok)?);
                    } else {
                        first_topk_cands = Some(self.model.forward_token_topk(tok)?);
                    }
                }
                PrefillStep::Vision { img_idx, tok_idx, pos_t, pos_h, pos_w } => {
                    let enc = &encoded_images[img_idx];
                    let hdim = enc.out_hidden_size;
                    let emb = &enc.embeddings[tok_idx * hdim..(tok_idx + 1) * hdim];
                    if let Some(l) =
                        self.model
                            .forward_embedding_3d(emb, image_token_id, pos_t, pos_h, pos_w, true)?
                    {
                        logits = l;
                    }
                }
            }
        }

        self.model.rope_pos_delta = cur_rope_pos - (self.model.seq_pos as i32);
        self.cached_tokens.clear();
        self.cached_mm_keys = step_keys;

        Ok(PrefillOutcome {
            prompt_tokens: total,
            cached_prefix_tokens: start_idx,
            checkpoint_restored,
            checkpoint_restore_ms,
            first_greedy_tok,
            first_topk_cands,
            logits,
        })
    }
}

/// Zero-cost CPU Context N-gram Prompt-Lookup Drafter (< 0.02 ms!).
/// Scans `cached_tokens` backwards (up to last 32K tokens) for an exact 4-gram suffix match
/// of `[cached[len-3..len], next_tok]`, returning up to `max_draft` continuation tokens.
/// 100% mathematically lossless for BOTH greedy (`temp=0`) and stochastic (`temp>0`, point-mass p=1.0)!
fn prompt_lookup_draft(cached_tokens: &[u32], next_tok: u32, max_draft: usize) -> Vec<u32> {
    const NGRAM: usize = 4;
    const TAIL: usize = NGRAM - 1;
    const WINDOW: usize = 32_768;
    let len = cached_tokens.len();
    if max_draft == 0 || len < TAIL + 2 {
        return Vec::new();
    }
    let tail = &cached_tokens[len - TAIL..len];
    let lo = len.saturating_sub(WINDOW).max(TAIL);
    let mut pos = len - 2; // need at least 1 continuation token at pos + 1
    while pos >= lo {
        if cached_tokens[pos] == next_tok && cached_tokens[pos - TAIL..pos] == *tail {
            let avail = (len - (pos + 1)).min(max_draft);
            if avail >= 2 {
                return cached_tokens[pos + 1..pos + 1 + avail].to_vec();
            }
        }
        if pos == 0 {
            break;
        }
        pos -= 1;
    }
    Vec::new()
}

/// 1-Layer MTP + Prompt-Lookup 无损推测解码循环（支持 `K=5` Batch-6 Verify 与自适应 `K=1 <-> K=2`）。
fn decode_mtp_adaptive<F: FnMut(&str) -> Result<bool>>(
    model: &mut Qwen4Model,
    cached_tokens: &mut Vec<u32>,
    mut next_tok: u32,
    max_gen: usize,
    max_seq: usize,
    mtp_steps: usize,
    emitter: &mut DecodeEmitter<'_, F>,
) -> Result<(usize, usize, usize, usize)> {
    let adaptive = mtp_steps == 0;
    let mut active_k: usize = if adaptive { 2 } else { mtp_steps.clamp(1, 2) };
    let mut recent_d1: VecDeque<bool> = VecDeque::with_capacity(8);
    let mut recent_d2: VecDeque<bool> = VecDeque::with_capacity(8);
    let (mut mtp_hits, mut mtp_total, mut k1_steps, mut k2_steps) = (0, 0, 0, 0);

    while emitter.generated_ids.len() < max_gen {
        next_tok = emitter.apply_thinking_budget(next_tok);
        if emitter.is_eos(next_tok) {
            emitter.finish_reason = "stop".to_string();
            break;
        }
        if !emitter.emit(next_tok)? || emitter.generated_ids.len() >= max_gen {
            break;
        }

        // 0. Zero-cost Context N-gram Prompt-Lookup (0.00 ms GPU draft, up to K=5 -> 6 tok/step!)
        let pl = prompt_lookup_draft(cached_tokens, next_tok, 5);
        if pl.len() >= 3
            && emitter.generated_ids.len() + 5 < max_gen
            && model.seq_pos + 6 < max_seq
        {
            let mut toks = [next_tok, pl[0], pl[1], pl[2], pl[2], pl[2]];
            if pl.len() >= 4 {
                toks[4] = pl[3];
            }
            if pl.len() >= 5 {
                toks[5] = pl[4];
            }
            let preds = model.forward_verify6_greedy(&toks, true)?;
            mtp_total += 1;
            k2_steps += 1;
            cached_tokens.push(next_tok);

            let mut accepted_raw = 0usize;
            for (i, &dtok) in pl.iter().enumerate() {
                if preds[i] == dtok {
                    accepted_raw += 1;
                } else {
                    break;
                }
            }

            let mut committed = 0usize;
            let mut stopped = false;
            for &dtok in &pl[..accepted_raw] {
                committed += 1;
                cached_tokens.push(dtok);
                if emitter.is_eos(dtok) {
                    emitter.finish_reason = "stop".to_string();
                    stopped = true;
                    break;
                }
                if !emitter.emit(dtok)? {
                    stopped = true;
                    break;
                }
            }
            model.commit_verify6_step(committed)?;
            mtp_hits += committed;
            if stopped {
                break;
            }
            next_tok = preds[committed];
            continue;
        } else if pl.len() == 2
            && emitter.generated_ids.len() + 2 < max_gen
            && model.seq_pos + 3 < max_seq
        {
            let (d1, d2) = (pl[0], pl[1]);
            let (v0, v1, v2) = model.forward_verify3_greedy_skip_mtp(next_tok, d1, d2)?;
            mtp_total += 1;
            k2_steps += 1;
            let accepted = if v0 == d1 { if v1 == d2 { 2 } else { 1 } } else { 0 };
            cached_tokens.push(next_tok);
            match accepted {
                2 => {
                    if emitter.is_eos(d1) {
                        model.commit_verify3_step(1, d1, d2)?;
                        mtp_hits += 1;
                        cached_tokens.push(d1);
                        emitter.finish_reason = "stop".to_string();
                        break;
                    }
                    if !emitter.emit(d1)? {
                        model.commit_verify3_step(1, d1, d2)?;
                        mtp_hits += 1;
                        cached_tokens.push(d1);
                        break;
                    }
                    model.commit_verify3_step(2, d1, d2)?;
                    mtp_hits += 2;
                    cached_tokens.push(d1);
                    cached_tokens.push(d2);
                    if emitter.is_eos(d2) {
                        emitter.finish_reason = "stop".to_string();
                        break;
                    }
                    if !emitter.emit(d2)? {
                        break;
                    }
                    next_tok = v2;
                }
                1 => {
                    model.commit_verify3_step(1, d1, d2)?;
                    mtp_hits += 1;
                    cached_tokens.push(d1);
                    if emitter.is_eos(d1) {
                        emitter.finish_reason = "stop".to_string();
                        break;
                    }
                    if !emitter.emit(d1)? {
                        break;
                    }
                    next_tok = v1;
                }
                _ => {
                    model.commit_verify3_step(0, d1, d2)?;
                    next_tok = v0;
                }
            }
            continue;
        }

        if active_k >= 2 {
            if emitter.generated_ids.len() + 2 >= max_gen || model.seq_pos + 3 >= max_seq {
                let next = model.forward_token_greedy(next_tok)?;
                cached_tokens.push(next_tok);
                next_tok = next;
                continue;
            }

            let mtp_pos = model.seq_pos - 1;
            let d1 = model.mtp_draft_token(next_tok, mtp_pos)?.unwrap();
            let d2 = model.mtp_draft_token_chained(d1, mtp_pos + 1)?.unwrap();
            let (v0, v1, v2) = model.forward_verify3_greedy(next_tok, d1, d2)?;
            mtp_total += 1;
            k2_steps += 1;
            let accepted = if v0 == d1 { if v1 == d2 { 2 } else { 1 } } else { 0 };
            cached_tokens.push(next_tok);

            if adaptive {
                push_window(&mut recent_d1, accepted >= 1);
                push_window(&mut recent_d2, accepted == 2);
                if recent_d1.len() >= 6
                    && (win_rate(&recent_d1) < 0.50
                        || (recent_d2.len() >= 6 && win_rate(&recent_d2) < 0.25))
                {
                    active_k = 1;
                    recent_d2.clear();
                }
            }

            match accepted {
                2 => {
                    // 若 d1 为 EOS 或命中 stop 词，必须仅提交 1 步以回滚 d2，确保 model.seq_pos == cached_tokens.len()
                    if emitter.is_eos(d1) {
                        model.commit_verify3_step(1, d1, d2)?;
                        mtp_hits += 1;
                        cached_tokens.push(d1);
                        emitter.finish_reason = "stop".to_string();
                        break;
                    }
                    if !emitter.emit(d1)? {
                        model.commit_verify3_step(1, d1, d2)?;
                        mtp_hits += 1;
                        cached_tokens.push(d1);
                        break;
                    }
                    model.commit_verify3_step(2, d1, d2)?;
                    mtp_hits += 2;
                    cached_tokens.push(d1);
                    cached_tokens.push(d2);
                    if emitter.is_eos(d2) {
                        emitter.finish_reason = "stop".to_string();
                        break;
                    }
                    if !emitter.emit(d2)? {
                        break;
                    }
                    next_tok = v2;
                }
                1 => {
                    model.commit_verify3_step(1, d1, d2)?;
                    mtp_hits += 1;
                    cached_tokens.push(d1);
                    if emitter.is_eos(d1) {
                        emitter.finish_reason = "stop".to_string();
                        break;
                    }
                    if !emitter.emit(d1)? {
                        break;
                    }
                    next_tok = v1;
                }
                _ => {
                    model.commit_verify3_step(0, d1, d2)?;
                    next_tok = v0;
                }
            }
        } else {
            if emitter.generated_ids.len() + 1 == max_gen || model.seq_pos + 2 >= max_seq {
                let next = model.forward_token_greedy(next_tok)?;
                cached_tokens.push(next_tok);
                next_tok = next;
                continue;
            }

            let mtp_pos = model.seq_pos - 1;
            let draft = model.mtp_draft_token(next_tok, mtp_pos)?.unwrap();
            let (v0, v1) = model.forward_verify2_greedy(next_tok, draft)?;
            mtp_total += 1;
            k1_steps += 1;
            let accepted = v0 == draft;
            model.commit_verify2_step(accepted, draft)?;
            cached_tokens.push(next_tok);

            if adaptive {
                push_window(&mut recent_d1, accepted);
                if recent_d1.len() >= 6 && win_rate(&recent_d1) >= 0.65 {
                    active_k = 2;
                    recent_d2.clear();
                }
            }

            if accepted {
                cached_tokens.push(draft);
                mtp_hits += 1;
                if emitter.is_eos(draft) {
                    emitter.finish_reason = "stop".to_string();
                    break;
                }
                if !emitter.emit(draft)? {
                    break;
                }
                next_tok = v1;
            } else {
                next_tok = v0;
            }
        }
    }
    Ok((mtp_hits, mtp_total, k1_steps, k2_steps))
}

/// 非零温度无损自适应 1-Layer MTP 推测采样循环（GPU Top-512 预筛 + Leviathan et al. 2023 多步拒绝采样）：
/// - 全程仅拷回 4~12 KB GPU 候选（零 248K CPU 排序开销）
/// - 支持 `mtp_steps == 0` 滑动窗口自适应 `K=1 <-> K=2`（Batch-2 / Batch-3 共享 KV 验证），
///   让 Chatbox 等 `temperature > 0` 客户端无损享受与 Greedy 同级的 2×–2.5× 加速！
#[allow(clippy::too_many_arguments)]
fn decode_mtp_stochastic<F: FnMut(&str) -> Result<bool>>(
    model: &mut Qwen4Model,
    cached_tokens: &mut Vec<u32>,
    mut next_tok: u32,
    max_gen: usize,
    max_seq: usize,
    mtp_steps: usize,
    sampler: &mut Sampler,
    emitter: &mut DecodeEmitter<'_, F>,
) -> Result<(usize, usize, usize, usize)> {
    let adaptive = mtp_steps == 0;
    let mut active_k: usize = if adaptive || mtp_steps >= 2 { 2 } else { 1 };
    let mut recent_d1: VecDeque<bool> = VecDeque::with_capacity(8);
    let mut recent_d2: VecDeque<bool> = VecDeque::with_capacity(8);
    let (mut mtp_hits, mut mtp_total, mut k1_steps, mut k2_steps) = (0usize, 0usize, 0usize, 0usize);

    while emitter.generated_ids.len() < max_gen {
        next_tok = emitter.apply_thinking_budget(next_tok);
        if emitter.is_eos(next_tok) {
            emitter.finish_reason = "stop".to_string();
            break;
        }
        if !emitter.emit(next_tok)? || emitter.generated_ids.len() >= max_gen {
            break;
        }

        // 0. Zero-cost Context N-gram Prompt-Lookup (mathematically lossless via point-mass p(d)=1.0!)
        let pl = prompt_lookup_draft(cached_tokens, next_tok, 5);
        if pl.len() >= 3
            && emitter.generated_ids.len() + 5 < max_gen
            && model.seq_pos + 6 < max_seq
        {
            let mut toks = [next_tok, pl[0], pl[1], pl[2], pl[2], pl[2]];
            if pl.len() >= 4 {
                toks[4] = pl[3];
            }
            if pl.len() >= 5 {
                toks[5] = pl[4];
            }
            let rows = model.forward_verify6_topk(&toks, true)?;
            mtp_total += 1;
            k2_steps += 1;
            cached_tokens.push(next_tok);

            let mut accepted_raw = 0usize;
            let mut corr_tok: Option<u32> = None;
            for (i, &dtok) in pl.iter().enumerate() {
                let qi = sampler.distribution_from_candidates(&rows[i], &emitter.generated_ids);
                match sampler.verify_speculative(dtok, &[(dtok, 1.0)], &qi) {
                    Ok(_) => accepted_raw += 1,
                    Err(corr) => {
                        corr_tok = Some(corr);
                        break;
                    }
                }
            }

            let mut committed = 0usize;
            let mut stopped = false;
            for &dtok in &pl[..accepted_raw] {
                committed += 1;
                cached_tokens.push(dtok);
                if emitter.is_eos(dtok) {
                    emitter.finish_reason = "stop".to_string();
                    stopped = true;
                    break;
                }
                if !emitter.emit(dtok)? {
                    stopped = true;
                    break;
                }
            }
            model.commit_verify6_step(committed)?;
            mtp_hits += committed;
            if stopped {
                break;
            }
            next_tok = match corr_tok {
                Some(c) => c,
                None => sampler.sample_from_candidates(&rows[committed], &emitter.generated_ids),
            };
            continue;
        } else if pl.len() == 2
            && emitter.generated_ids.len() + 2 < max_gen
            && model.seq_pos + 3 < max_seq
        {
            let (d1, d2) = (pl[0], pl[1]);
            let (q0_cands, q1_cands, q2_cands) =
                model.forward_verify3_topk_skip_mtp(next_tok, d1, d2)?;
            let q0 = sampler.distribution_from_candidates(&q0_cands, &emitter.generated_ids);
            mtp_total += 1;
            k2_steps += 1;
            cached_tokens.push(next_tok);

            match sampler.verify_speculative(d1, &[(d1, 1.0)], &q0) {
                Ok(acc1) => {
                    let q1 =
                        sampler.distribution_from_candidates(&q1_cands, &emitter.generated_ids);
                    match sampler.verify_speculative(d2, &[(d2, 1.0)], &q1) {
                        Ok(acc2) => {
                            if emitter.is_eos(acc1) {
                                model.commit_verify3_step(1, acc1, acc2)?;
                                mtp_hits += 1;
                                cached_tokens.push(acc1);
                                emitter.finish_reason = "stop".to_string();
                                break;
                            }
                            if !emitter.emit(acc1)? {
                                model.commit_verify3_step(1, acc1, acc2)?;
                                mtp_hits += 1;
                                cached_tokens.push(acc1);
                                break;
                            }
                            model.commit_verify3_step(2, acc1, acc2)?;
                            mtp_hits += 2;
                            cached_tokens.push(acc1);
                            cached_tokens.push(acc2);
                            if emitter.is_eos(acc2) {
                                emitter.finish_reason = "stop".to_string();
                                break;
                            }
                            if !emitter.emit(acc2)? {
                                break;
                            }
                            next_tok =
                                sampler.sample_from_candidates(&q2_cands, &emitter.generated_ids);
                        }
                        Err(corr1) => {
                            model.commit_verify3_step(1, acc1, d2)?;
                            mtp_hits += 1;
                            cached_tokens.push(acc1);
                            if emitter.is_eos(acc1) {
                                emitter.finish_reason = "stop".to_string();
                                break;
                            }
                            if !emitter.emit(acc1)? {
                                break;
                            }
                            next_tok = corr1;
                        }
                    }
                }
                Err(corr0) => {
                    model.commit_verify3_step(0, d1, d2)?;
                    next_tok = corr0;
                }
            }
            continue;
        }

        let try_k2 = active_k == 2
            && emitter.generated_ids.len() + 2 < max_gen
            && model.seq_pos + 3 < max_seq;

        if try_k2 {
            let mtp_pos = model.seq_pos - 1;
            let d1_cands = model.mtp_draft_topk(next_tok, mtp_pos)?.unwrap();
            let p1 = sampler.distribution_from_candidates(&d1_cands, &emitter.generated_ids);
            let d1 = sampler.sample_from_dist(&p1);

            let d2_cands = model.mtp_draft_topk_chained(d1, mtp_pos + 1)?.unwrap();
            let p2 = sampler.distribution_from_candidates(&d2_cands, &emitter.generated_ids);
            let d2 = sampler.sample_from_dist(&p2);

            let (q0_cands, q1_cands, q2_cands) = model.forward_verify3_topk(next_tok, d1, d2)?;
            let q0 = sampler.distribution_from_candidates(&q0_cands, &emitter.generated_ids);

            mtp_total += 1;
            k2_steps += 1;
            cached_tokens.push(next_tok);

            match sampler.verify_speculative(d1, &p1, &q0) {
                Ok(acc1) => {
                    let q1 =
                        sampler.distribution_from_candidates(&q1_cands, &emitter.generated_ids);
                    match sampler.verify_speculative(d2, &p2, &q1) {
                        Ok(acc2) => {
                            // 若 acc1 为 EOS 或命中 stop 词，必须仅提交 1 步以回滚 acc2，确保 model.seq_pos == cached_tokens.len()
                            if emitter.is_eos(acc1) {
                                model.commit_verify3_step(1, acc1, acc2)?;
                                mtp_hits += 1;
                                cached_tokens.push(acc1);
                                emitter.finish_reason = "stop".to_string();
                                break;
                            }
                            if !emitter.emit(acc1)? {
                                model.commit_verify3_step(1, acc1, acc2)?;
                                mtp_hits += 1;
                                cached_tokens.push(acc1);
                                break;
                            }
                            model.commit_verify3_step(2, acc1, acc2)?;
                            mtp_hits += 2;
                            if adaptive {
                                push_window(&mut recent_d2, true);
                            }
                            cached_tokens.push(acc1);
                            cached_tokens.push(acc2);
                            if emitter.is_eos(acc2) {
                                emitter.finish_reason = "stop".to_string();
                                break;
                            }
                            if !emitter.emit(acc2)? {
                                break;
                            }
                            next_tok =
                                sampler.sample_from_candidates(&q2_cands, &emitter.generated_ids);
                        }
                        Err(corr1) => {
                            model.commit_verify3_step(1, acc1, d2)?;
                            mtp_hits += 1;
                            if adaptive {
                                push_window(&mut recent_d2, false);
                                if recent_d2.len() >= 6 && win_rate(&recent_d2) < 0.25 {
                                    active_k = 1;
                                    recent_d1.clear();
                                }
                            }
                            cached_tokens.push(acc1);
                            if emitter.is_eos(acc1) {
                                emitter.finish_reason = "stop".to_string();
                                break;
                            }
                            if !emitter.emit(acc1)? {
                                break;
                            }
                            next_tok = corr1;
                        }
                    }
                }
                Err(corr0) => {
                    model.commit_verify3_step(0, d1, d2)?;
                    if adaptive {
                        push_window(&mut recent_d2, false);
                        if recent_d2.len() >= 6 && win_rate(&recent_d2) < 0.25 {
                            active_k = 1;
                            recent_d1.clear();
                        }
                    }
                    next_tok = corr0;
                }
            }
            continue;
        }

        if emitter.generated_ids.len() + 1 == max_gen || model.seq_pos + 2 >= max_seq {
            let cands = model.forward_token_topk(next_tok)?;
            cached_tokens.push(next_tok);
            next_tok = sampler.sample_from_candidates(&cands, &emitter.generated_ids);
            continue;
        }

        let mtp_pos = model.seq_pos - 1;
        let draft_cands = model.mtp_draft_topk(next_tok, mtp_pos)?.unwrap();
        let draft_dist = sampler.distribution_from_candidates(&draft_cands, &emitter.generated_ids);
        let draft_tok = sampler.sample_from_dist(&draft_dist);

        let (target_cands0, target_cands1) = model.forward_verify2_topk(next_tok, draft_tok)?;
        let target_dist0 =
            sampler.distribution_from_candidates(&target_cands0, &emitter.generated_ids);

        mtp_total += 1;
        k1_steps += 1;
        cached_tokens.push(next_tok);

        match sampler.verify_speculative(draft_tok, &draft_dist, &target_dist0) {
            Ok(accepted_tok) => {
                model.commit_verify2_step(true, accepted_tok)?;
                cached_tokens.push(accepted_tok);
                mtp_hits += 1;
                if adaptive {
                    push_window(&mut recent_d1, true);
                    if recent_d1.len() >= 6 && win_rate(&recent_d1) >= 0.65 {
                        active_k = 2;
                        recent_d2.clear();
                    }
                }
                if emitter.is_eos(accepted_tok) {
                    emitter.finish_reason = "stop".to_string();
                    break;
                }
                if !emitter.emit(accepted_tok)? {
                    break;
                }
                next_tok = sampler.sample_from_candidates(&target_cands1, &emitter.generated_ids);
            }
            Err(corrected_tok) => {
                model.commit_verify2_step(false, draft_tok)?;
                if adaptive {
                    push_window(&mut recent_d1, false);
                }
                next_tok = corrected_tok;
            }
        }
    }
    Ok((mtp_hits, mtp_total, k1_steps, k2_steps))
}

/// 标准逐 token 解码循环（禁用 MTP 时）。
fn decode_standard<F: FnMut(&str) -> Result<bool>>(
    model: &mut Qwen4Model,
    cached_tokens: &mut Vec<u32>,
    mut next_tok: u32,
    max_gen: usize,
    temperature: f32,
    sampler: &mut Sampler,
    emitter: &mut DecodeEmitter<'_, F>,
) -> Result<()> {
    while emitter.generated_ids.len() < max_gen {
        next_tok = emitter.apply_thinking_budget(next_tok);
        if emitter.is_eos(next_tok) {
            emitter.finish_reason = "stop".to_string();
            break;
        }
        if !emitter.emit(next_tok)? || emitter.generated_ids.len() >= max_gen {
            break;
        }
        if temperature <= 0.0 {
            let next = model.forward_token_greedy(next_tok)?;
            cached_tokens.push(next_tok);
            next_tok = next;
        } else {
            let mut logits = model.forward_token(next_tok, true)?.unwrap();
            cached_tokens.push(next_tok);
            next_tok = sampler.sample(&mut logits, &emitter.generated_ids);
        }
    }
    Ok(())
}

fn push_window(win: &mut VecDeque<bool>, val: bool) {
    if win.len() == 8 {
        win.pop_front();
    }
    win.push_back(val);
}

fn win_rate(win: &VecDeque<bool>) -> f64 {
    win.iter().filter(|&&b| b).count() as f64 / win.len().max(1) as f64
}
