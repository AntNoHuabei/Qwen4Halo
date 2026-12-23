use std::collections::VecDeque;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use qwen4_core::{Qwen4Tokenizer, Sampler, SamplerConfig};
use qwen4_model::{EncodedImage, ModelStateCheckpoint, Qwen4Model, RgbImage};

pub const DEFAULT_MAX_IMAGE_PIXELS: usize = 512 * 512;
const DEFAULT_MAX_CHECKPOINTS: usize = 16;
const DEFAULT_MAX_CHECKPOINT_BYTES: usize = 2 * 1024 * 1024 * 1024; // 2 GB out of 128 GB UMA
const MAX_ASSISTANT_TOKEN_CACHE: usize = 64;

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    /// Optional image file paths or `data:image/...;base64,...` URIs attached to this message.
    pub images: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct GenerationParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub enable_thinking: bool,
    /// Optional thinking token budget (e.g. `Some(256)` for `low`, `Some(1024)` for `medium`).
    /// When exceeded inside `<think>`, smoothly injects `</think>` so the model concludes its answer.
    pub thinking_budget: Option<usize>,
    pub use_mtp: bool,
    pub mtp_steps: usize,
    pub stop: Vec<String>,
}

impl Default for GenerationParams {
    fn default() -> Self {
        Self {
            max_tokens: 512,
            temperature: 0.0,
            top_p: 0.9,
            enable_thinking: false,
            thinking_budget: None,
            use_mtp: true,
            mtp_steps: 1,
            stop: Vec::new(),
        }
    }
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

/// Incremental UTF-8 decoder that buffers incomplete multi-byte sequences across BPE token boundaries.
pub struct StreamingUtf8Decoder {
    pending: Vec<u8>,
}

impl StreamingUtf8Decoder {
    pub fn new() -> Self {
        Self {
            pending: Vec::with_capacity(16),
        }
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid_len = e.valid_up_to();
                    if valid_len > 0 {
                        out.push_str(
                            std::str::from_utf8(&self.pending[..valid_len]).unwrap_or_default(),
                        );
                        self.pending.drain(..valid_len);
                    }
                    if let Some(err_len) = e.error_len() {
                        // Invalid byte sequence (not an incomplete trailing char)
                        out.push('\u{FFFD}');
                        self.pending.drain(..err_len);
                    } else {
                        // Incomplete UTF-8 sequence at tail; wait for next token
                        break;
                    }
                }
            }
        }
        out
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

/// Tokenize OpenAI-style messages into Qwen4 ChatML token IDs segment-by-segment so that
/// BPE never merges tokens across the `</think>\n` -> `assistant reply` boundary (e.g. `\n` + `\n`
/// merging into `\n\n`), guaranteeing 100% multi-turn KV/SSM/MTP prefix cache hits!
/// When `assistant_token_cache` is supplied, previously generated assistant replies reuse their
/// exact original token IDs (preventing BPE re-merge drift like `"他"+"家" -> "他家"`).
#[allow(dead_code)]
pub fn encode_chatml_tokens(
    tokenizer: &Qwen4Tokenizer,
    messages: &[ChatMessage],
    enable_thinking: bool,
) -> Vec<u32> {
    encode_chatml_tokens_cached(tokenizer, messages, enable_thinking, None)
}

pub fn encode_chatml_tokens_cached(
    tokenizer: &Qwen4Tokenizer,
    messages: &[ChatMessage],
    enable_thinking: bool,
    assistant_token_cache: Option<&VecDeque<(String, Vec<u32>)>>,
) -> Vec<u32> {
    let mut ids = Vec::new();
    for msg in messages {
        let mut header = format!("<|im_start|>{}\n", msg.role);
        if msg.role == "assistant"
            && !enable_thinking
            && !msg.content.starts_with("<think>")
        {
            header.push_str("<think>\n\n</think>\n");
        }
        ids.extend_from_slice(&tokenizer.encode(&header, true));
        if !msg.content.is_empty() {
            let cached = if msg.role == "assistant" {
                assistant_token_cache.and_then(|cache| {
                    cache
                        .iter()
                        .rev()
                        .find(|(txt, _)| txt == &msg.content)
                        .map(|(_, toks)| toks.as_slice())
                })
            } else {
                None
            };
            if let Some(exact_toks) = cached {
                ids.extend_from_slice(exact_toks);
            } else {
                ids.extend_from_slice(&tokenizer.encode(&msg.content, true));
            }
        }
        ids.extend_from_slice(&tokenizer.encode("<|im_end|>\n", true));
    }
    let tail = if enable_thinking {
        "<|im_start|>assistant\n"
    } else {
        "<|im_start|>assistant\n<think>\n\n</think>\n"
    };
    ids.extend_from_slice(&tokenizer.encode(tail, true));
    ids
}

/// Format OpenAI-style messages into Qwen4 ChatML prompt text.
/// Preserves `<think>\n\n</think>\n` on prior assistant turns when `!enable_thinking` so that
/// Turn N's token stream is an exact prefix of Turn N+1's token stream (100% KV/SSM/MTP reuse!).
#[allow(dead_code)]
pub fn format_chatml(messages: &[ChatMessage], enable_thinking: bool) -> String {
    let mut out = String::new();
    for msg in messages {
        out.push_str("<|im_start|>");
        out.push_str(&msg.role);
        out.push('\n');
        if msg.role == "assistant"
            && !enable_thinking
            && !msg.content.starts_with("<think>")
        {
            out.push_str("<think>\n\n</think>\n");
        }
        out.push_str(&msg.content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    if !enable_thinking {
        out.push_str("<think>\n\n</think>\n");
    }
    out
}

/// LRU host-RAM pool of hybrid SSM+KV checkpoints for multi-session switching,
/// out-of-band title requests, regeneration, and BPE-drift rollback.
struct CheckpointEntry {
    tokens: Vec<u32>,
    checkpoint: ModelStateCheckpoint,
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

    #[allow(dead_code)]
    pub fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
    }

    fn contains_exact(&self, tokens: &[u32]) -> bool {
        self.entries.iter().any(|e| e.tokens.as_slice() == tokens)
    }

    fn insert(&mut self, tokens: Vec<u32>, checkpoint: ModelStateCheckpoint) {
        if tokens.is_empty() {
            return;
        }
        self.clock += 1;
        let tick = self.clock;
        if let Some(existing) = self.entries.iter_mut().find(|e| e.tokens == tokens) {
            existing.last_used = tick;
            return;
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

    /// Find index of the longest checkpoint whose token sequence is a strict prefix of `prompt_ids`.
    fn find_longest_prefix(&mut self, prompt_ids: &[u32]) -> Option<usize> {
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

/// Stateful inference session wrapping `Qwen4Model` + `Qwen4Tokenizer` with automatic
/// multi-turn KV/recurrent-state prefix reuse, multi-session RAM checkpoint pool,
/// exact assistant token-ID cache, and adaptive `--mtp` speculative streaming.
pub struct ChatSession {
    pub model: Qwen4Model,
    pub tokenizer: Qwen4Tokenizer,
    pub model_dir: PathBuf,
    /// Exact sequence of token IDs currently committed inside `model` (`cached_tokens.len() == model.seq_pos`).
    cached_tokens: Vec<u32>,
    /// Multi-session hybrid SSM+KV checkpoint pool in host RAM (~2 GB budget).
    pub checkpoints: CheckpointPool,
    /// Exact generated assistant text -> token IDs cache to prevent BPE re-merge drift.
    assistant_token_cache: VecDeque<(String, Vec<u32>)>,
}

impl ChatSession {
    pub fn new(model: Qwen4Model, tokenizer: Qwen4Tokenizer, model_dir: PathBuf) -> Self {
        Self {
            model,
            tokenizer,
            model_dir,
            cached_tokens: Vec::new(),
            checkpoints: CheckpointPool::new(DEFAULT_MAX_CHECKPOINTS, DEFAULT_MAX_CHECKPOINT_BYTES),
            assistant_token_cache: VecDeque::with_capacity(MAX_ASSISTANT_TOKEN_CACHE),
        }
    }

    pub fn reset(&mut self) -> Result<()> {
        self.model.reset()?;
        self.cached_tokens.clear();
        Ok(())
    }

    pub fn cached_len(&self) -> usize {
        self.cached_tokens.len()
    }

    fn snapshot_live_state_if_worthwhile(&mut self) {
        if self.cached_tokens.len() < 16
            || self.cached_tokens.len() != self.model.seq_pos
            || self.checkpoints.contains_exact(&self.cached_tokens)
        {
            return;
        }
        if let Ok(ckpt) = self.model.capture_checkpoint() {
            self.checkpoints.insert(self.cached_tokens.clone(), ckpt);
        }
    }

    /// Generate a completion for `messages` (text-only or multimodal with images),
    /// streaming valid UTF-8 text chunks via `on_chunk`.
    /// Returning `Ok(false)` from `on_chunk` cancels generation early (e.g., client disconnected).
    pub fn generate_messages<F>(
        &mut self,
        messages: &[ChatMessage],
        params: &GenerationParams,
        mut on_chunk: F,
    ) -> Result<(String, GenerationStats)>
    where
        F: FnMut(&str) -> Result<bool>,
    {
        let has_images = messages.iter().any(|m| !m.images.is_empty());
        let use_mtp_spec =
            params.use_mtp && params.temperature <= 0.0 && self.model.mtp.is_some();
        let max_seq = self.model.kv_cache.max_seq_len;

        let t_prefill = Instant::now();
        let mut first_greedy_tok: Option<u32> = None;
        let mut logits = Vec::new();
        let prompt_len: usize;
        let cached_prefix_tokens: usize;
        let mut checkpoint_restored = false;
        let mut checkpoint_restore_ms = 0.0f64;

        if has_images {
            // Phase 2 Multimodal Prefill: Vision Tower encoding + 3D M-RoPE
            self.reset()?;
            self.model.ensure_vision_loaded(&self.model_dir)?;

            let image_token_id = self.model.config.image_token_id.unwrap_or(248_056);
            let vision_start_id = self.model.config.vision_start_token_id.unwrap_or(248_053);
            let vision_end_id = self.model.config.vision_end_token_id.unwrap_or(248_054);

            enum PrefillStep {
                Text { tok: u32, rope_pos: i32 },
                Vision { img_idx: usize, tok_idx: usize, pos_t: i32, pos_h: i32, pos_w: i32 },
            }

            let mut encoded_images: Vec<EncodedImage> = Vec::new();
            let mut steps: Vec<PrefillStep> = Vec::new();
            let mut cur_rope_pos: i32 = 0;

            for msg in messages {
                let header = format!("<|im_start|>{}\n", msg.role);
                for tok in self.tokenizer.encode(&header, true) {
                    steps.push(PrefillStep::Text { tok, rope_pos: cur_rope_pos });
                    cur_rope_pos += 1;
                }
                // Load images; if consecutive frames have identical dimensions (e.g. live video stream),
                // pair them natively into Qwen4's `temporal_patch_size = 2` 3D patch embedding (2x fewer tokens!).
                let mut loaded_frames: Vec<RgbImage> = Vec::with_capacity(msg.images.len());
                for img_url in &msg.images {
                    loaded_frames
                        .push(RgbImage::load_from_url_or_path(img_url, DEFAULT_MAX_IMAGE_PIXELS)?);
                }
                let mut fi = 0usize;
                let mut temporal_idx = 0i32;
                while fi < loaded_frames.len() {
                    let enc = if fi + 1 < loaded_frames.len()
                        && loaded_frames[fi].width == loaded_frames[fi + 1].width
                        && loaded_frames[fi].height == loaded_frames[fi + 1].height
                    {
                        let e = self.model.vision.as_mut().unwrap().encode_frame_pair(
                            &self.model.rt,
                            &self.model.stream,
                            &self.model.ops,
                            &loaded_frames[fi],
                            &loaded_frames[fi + 1],
                        )?;
                        fi += 2;
                        e
                    } else {
                        let e = self.model.vision.as_mut().unwrap().encode_image(
                            &self.model.rt,
                            &self.model.stream,
                            &self.model.ops,
                            &loaded_frames[fi],
                        )?;
                        fi += 1;
                        e
                    };
                    let img_idx = encoded_images.len();
                    let llm_h = enc.grid_thw[1] / 2;
                    let llm_w = enc.grid_thw[2] / 2;
                    encoded_images.push(enc);

                    steps.push(PrefillStep::Text {
                        tok: vision_start_id,
                        rope_pos: cur_rope_pos,
                    });
                    cur_rope_pos += 1;

                    let start_pos = cur_rope_pos;
                    let mut tok_idx = 0usize;
                    for r in 0..llm_h {
                        for c in 0..llm_w {
                            steps.push(PrefillStep::Vision {
                                img_idx,
                                tok_idx,
                                pos_t: start_pos + temporal_idx,
                                pos_h: start_pos + r as i32,
                                pos_w: start_pos + c as i32,
                            });
                            tok_idx += 1;
                        }
                    }
                    cur_rope_pos = start_pos + (llm_h.max(llm_w) as i32).max(temporal_idx + 1);
                    temporal_idx += 1;

                    steps.push(PrefillStep::Text {
                        tok: vision_end_id,
                        rope_pos: cur_rope_pos,
                    });
                    cur_rope_pos += 1;
                }
                let body = format!("{}<|im_end|>\n", msg.content);
                for tok in self.tokenizer.encode(&body, true) {
                    steps.push(PrefillStep::Text { tok, rope_pos: cur_rope_pos });
                    cur_rope_pos += 1;
                }
            }
            let tail_prompt = if params.enable_thinking {
                "<|im_start|>assistant\n"
            } else {
                "<|im_start|>assistant\n<think>\n\n</think>\n"
            };
            for tok in self.tokenizer.encode(tail_prompt, true) {
                steps.push(PrefillStep::Text { tok, rope_pos: cur_rope_pos });
                cur_rope_pos += 1;
            }

            prompt_len = steps.len();
            cached_prefix_tokens = 0;
            if prompt_len >= max_seq {
                anyhow::bail!(
                    "multimodal prompt length ({prompt_len}) exceeds max_seq_len ({max_seq})"
                );
            }

            let step_ple_tok = |s: &PrefillStep| -> u32 {
                match s {
                    PrefillStep::Text { tok, .. } => *tok,
                    PrefillStep::Vision { .. } => image_token_id,
                }
            };

            // Execute all steps except the final token in Batch-8 weight-sharing chunks!
            let total = steps.len();
            let all_ple_toks: Vec<u32> = steps.iter().map(step_ple_tok).collect();
            let mut idx = 0usize;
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
                        let mtp_next = if use_mtp_spec {
                            Some(&all_ple_toks[idx + 1..end + 1])
                        } else {
                            None
                        };
                        self.model.forward_prefill_tokens(&toks, mtp_next)?;
                        idx = end;
                    }
                    PrefillStep::Vision { img_idx, .. } => {
                        let mut end = idx;
                        let mut pt = Vec::new();
                        let mut ph = Vec::new();
                        let mut pw = Vec::new();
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
                        let count = end - idx;
                        let emb_slice = &enc.embeddings[start_tok * hdim..(start_tok + count) * hdim];
                        let mtp_next = if use_mtp_spec {
                            Some(&all_ple_toks[idx + 1..end + 1])
                        } else {
                            None
                        };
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
            // Final prompt token computes first greedy token / logits
            if let Some(last_step) = steps.last() {
                match *last_step {
                    PrefillStep::Text { tok, rope_pos } => {
                        self.model.rope_pos_delta = rope_pos - (self.model.seq_pos as i32);
                        if params.temperature <= 0.0 {
                            first_greedy_tok = Some(self.model.forward_token_greedy(tok)?);
                        } else if let Some(l) = self.model.forward_token(tok, true)? {
                            logits = l;
                        }
                    }
                    PrefillStep::Vision {
                        img_idx,
                        tok_idx,
                        pos_t,
                        pos_h,
                        pos_w,
                    } => {
                        let enc = &encoded_images[img_idx];
                        let hdim = enc.out_hidden_size;
                        let emb = &enc.embeddings[tok_idx * hdim..(tok_idx + 1) * hdim];
                        if let Some(l) = self.model.forward_embedding_3d(
                            emb,
                            image_token_id,
                            pos_t,
                            pos_h,
                            pos_w,
                            true,
                        )? {
                            logits = l;
                        }
                    }
                }
            }
            // Lock final M-RoPE delta for subsequent text decode steps (compatible with HIP Graph + MTP!)
            self.model.rope_pos_delta = cur_rope_pos - (self.model.seq_pos as i32);
            // Do not reuse prefix cache across multimodal sessions
            self.cached_tokens.clear();
        } else {
            let prompt_ids = encode_chatml_tokens_cached(
                &self.tokenizer,
                messages,
                params.enable_thinking,
                Some(&self.assistant_token_cache),
            );
            if prompt_ids.is_empty() {
                return Ok((
                    String::new(),
                    GenerationStats {
                        finish_reason: "stop".to_string(),
                        ..Default::default()
                    },
                ));
            }

            // 1. Check fast-path live GPU state reuse (zero copy)
            let live_hit = !self.cached_tokens.is_empty()
                && prompt_ids.len() > self.cached_tokens.len()
                && prompt_ids.starts_with(&self.cached_tokens);

            let start_idx = if live_hit {
                self.cached_tokens.len()
            } else {
                // Save current live conversation into the RAM checkpoint pool before switching/resetting!
                self.snapshot_live_state_if_worthwhile();

                // 2. Search the multi-session RAM checkpoint pool for the longest matching strict prefix
                if let Some(best_idx) = self.checkpoints.find_longest_prefix(&prompt_ids) {
                    let t_rest = Instant::now();
                    let restored_tokens = self.checkpoints.entries[best_idx].tokens.clone();
                    self.model
                        .restore_checkpoint(&self.checkpoints.entries[best_idx].checkpoint)?;
                    self.cached_tokens = restored_tokens;
                    checkpoint_restored = true;
                    checkpoint_restore_ms = t_rest.elapsed().as_secs_f64() * 1e3;
                    let idx = self.cached_tokens.len();
                    if use_mtp_spec && idx > 0 {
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
                        let common_prefix = prompt_ids
                            .iter()
                            .zip(self.cached_tokens.iter())
                            .take_while(|(a, b)| a == b)
                            .count();
                        println!(
                            "  [prefix-cache miss] matched={common_prefix}/{} (new_len={}) -> saved live state to pool ({} slots)",
                            self.cached_tokens.len(),
                            prompt_ids.len(),
                            self.checkpoints.len()
                        );
                    }
                    self.reset()?;
                    0
                }
            };

            if prompt_ids.len() >= max_seq {
                anyhow::bail!(
                    "prompt length ({}) exceeds allocated max_seq_len ({}); restart with a larger --max-seq-len",
                    prompt_ids.len(),
                    max_seq
                );
            }

            prompt_len = prompt_ids.len();
            cached_prefix_tokens = start_idx;
            let new_prefill_tokens = prompt_ids.len().saturating_sub(start_idx);

            if start_idx + 1 < prompt_ids.len() {
                let prefill_slice = &prompt_ids[start_idx..prompt_ids.len() - 1];
                let mtp_next = if use_mtp_spec {
                    Some(&prompt_ids[start_idx + 1..])
                } else {
                    None
                };
                self.model.forward_prefill_tokens(prefill_slice, mtp_next)?;
                self.cached_tokens.extend_from_slice(prefill_slice);
                // Snapshot pre-decode state after a sizable prefill so Regenerate / Edit restores in <2 ms!
                if new_prefill_tokens >= 64 {
                    self.snapshot_live_state_if_worthwhile();
                }
            }
            if let Some(&last_tok) = prompt_ids.last() {
                if params.temperature <= 0.0 {
                    first_greedy_tok = Some(self.model.forward_token_greedy(last_tok)?);
                } else if let Some(l) = self.model.forward_token(last_tok, true)? {
                    logits = l;
                }
                self.cached_tokens.push(last_tok);
            }
        }
        let prefill_s = t_prefill.elapsed().as_secs_f64();

        let mut sampler = Sampler::new(if params.temperature <= 0.0 {
            SamplerConfig::greedy()
        } else {
            SamplerConfig {
                temperature: params.temperature,
                top_p: params.top_p,
                ..SamplerConfig::default()
            }
        });

        let available_ctx = max_seq.saturating_sub(self.model.seq_pos + 2);
        let max_gen = params.max_tokens.min(available_ctx);

        let mut generated_ids: Vec<u32> = Vec::with_capacity(max_gen);
        let mut full_text = String::new();
        let mut utf8 = StreamingUtf8Decoder::new();
        let mut mtp_hits = 0usize;
        let mut mtp_total = 0usize;
        let mut mtp_k1_steps = 0usize;
        let mut mtp_k2_steps = 0usize;
        let mut finish_reason = "length".to_string();

        let think_start_id = self.tokenizer.encode("<think>", true).first().copied();
        let think_end_id = self.tokenizer.encode("</think>", true).first().copied();
        let mut in_thinking = false;
        let mut think_tokens = 0usize;

        let t_decode = Instant::now();
        let mut next_tok = match first_greedy_tok {
            Some(t) => t,
            None => sampler.sample(&mut logits, &generated_ids),
        };

        let mut emit_token = |tok: u32,
                              tokenizer: &Qwen4Tokenizer,
                              utf8: &mut StreamingUtf8Decoder,
                              full_text: &mut String,
                              generated_ids: &mut Vec<u32>,
                              finish_reason: &mut String,
                              in_thinking: &mut bool,
                              think_tokens: &mut usize|
         -> Result<bool> {
            if Some(tok) == think_start_id {
                *in_thinking = true;
            } else if Some(tok) == think_end_id {
                *in_thinking = false;
            } else if *in_thinking {
                *think_tokens += 1;
            }
            generated_ids.push(tok);
            let bytes = tokenizer.decode_bytes(&[tok]);
            let piece = utf8.push_bytes(&bytes);
            if !piece.is_empty() {
                full_text.push_str(&piece);
                if !params.stop.is_empty()
                    && params.stop.iter().any(|s| !s.is_empty() && full_text.ends_with(s))
                {
                    *finish_reason = "stop".to_string();
                    let _ = on_chunk(&piece)?;
                    return Ok(false);
                }
                if !on_chunk(&piece)? {
                    *finish_reason = "stop".to_string();
                    return Ok(false);
                }
            }
            Ok(true)
        };

        if use_mtp_spec {
            // Context-Adaptive MTP (mtp_steps == 0): dynamically upshift K=1 -> K=2 on high-acceptance
            // spans (code/JSON/structured text) and downshift K=2 -> K=1 on creative/casual chat.
            let adaptive_mtp = params.mtp_steps == 0;
            let mut active_k: usize = if adaptive_mtp { 1 } else { params.mtp_steps.clamp(1, 2) };
            let mut recent_d1: VecDeque<bool> = VecDeque::with_capacity(8);
            let mut recent_d2: VecDeque<bool> = VecDeque::with_capacity(8);

            while generated_ids.len() < max_gen {
                if let (Some(budget), Some(end_id)) = (params.thinking_budget, think_end_id)
                    && in_thinking
                    && think_tokens >= budget
                    && next_tok != end_id
                {
                    next_tok = end_id;
                }
                if next_tok == self.tokenizer.eos_id || next_tok == self.tokenizer.pad_id {
                    finish_reason = "stop".to_string();
                    break;
                }
                if !emit_token(
                    next_tok,
                    &self.tokenizer,
                    &mut utf8,
                    &mut full_text,
                    &mut generated_ids,
                    &mut finish_reason,
                    &mut in_thinking,
                    &mut think_tokens,
                )? {
                    break;
                }
                if generated_ids.len() >= max_gen {
                    break;
                }

                if active_k >= 2 {
                    if generated_ids.len() + 2 >= max_gen || self.model.seq_pos + 3 >= max_seq {
                        let next = self.model.forward_token_greedy(next_tok)?;
                        self.cached_tokens.push(next_tok);
                        next_tok = next;
                        continue;
                    }

                    let mtp_pos = self.model.seq_pos - 1;
                    let d1 = self.model.mtp_draft_token(next_tok, mtp_pos)?.unwrap();
                    let d2 = self.model.mtp_draft_token_chained(d1, mtp_pos + 1)?.unwrap();
                    let (v0, v1, v2) = self.model.forward_verify3_greedy(next_tok, d1, d2)?;
                    mtp_total += 1;
                    mtp_k2_steps += 1;
                    let accepted_drafts = if v0 == d1 {
                        if v1 == d2 { 2 } else { 1 }
                    } else {
                        0
                    };
                    mtp_hits += accepted_drafts;
                    self.model.commit_verify3_step(accepted_drafts, d1, d2)?;
                    self.cached_tokens.push(next_tok);

                    if adaptive_mtp {
                        if recent_d1.len() == 8 {
                            recent_d1.pop_front();
                        }
                        recent_d1.push_back(accepted_drafts >= 1);
                        if recent_d2.len() == 8 {
                            recent_d2.pop_front();
                        }
                        recent_d2.push_back(accepted_drafts == 2);
                        if recent_d1.len() >= 6 {
                            let d1_rate = recent_d1.iter().filter(|&&b| b).count() as f64
                                / recent_d1.len() as f64;
                            let d2_rate = recent_d2.iter().filter(|&&b| b).count() as f64
                                / recent_d2.len().max(1) as f64;
                            if d1_rate < 0.65 || (recent_d2.len() >= 4 && d2_rate < 0.45) {
                                active_k = 1;
                                recent_d2.clear();
                            }
                        }
                    }

                    match accepted_drafts {
                        2 => {
                            self.cached_tokens.push(d1);
                            self.cached_tokens.push(d2);
                            if d1 == self.tokenizer.eos_id || d1 == self.tokenizer.pad_id {
                                finish_reason = "stop".to_string();
                                break;
                            }
                            if !emit_token(
                                d1,
                                &self.tokenizer,
                                &mut utf8,
                                &mut full_text,
                                &mut generated_ids,
                                &mut finish_reason,
                                &mut in_thinking,
                                &mut think_tokens,
                            )? {
                                break;
                            }
                            if d2 == self.tokenizer.eos_id || d2 == self.tokenizer.pad_id {
                                finish_reason = "stop".to_string();
                                break;
                            }
                            if !emit_token(
                                d2,
                                &self.tokenizer,
                                &mut utf8,
                                &mut full_text,
                                &mut generated_ids,
                                &mut finish_reason,
                                &mut in_thinking,
                                &mut think_tokens,
                            )? {
                                break;
                            }
                            next_tok = v2;
                        }
                        1 => {
                            self.cached_tokens.push(d1);
                            if d1 == self.tokenizer.eos_id || d1 == self.tokenizer.pad_id {
                                finish_reason = "stop".to_string();
                                break;
                            }
                            if !emit_token(
                                d1,
                                &self.tokenizer,
                                &mut utf8,
                                &mut full_text,
                                &mut generated_ids,
                                &mut finish_reason,
                                &mut in_thinking,
                                &mut think_tokens,
                            )? {
                                break;
                            }
                            next_tok = v1;
                        }
                        _ => {
                            next_tok = v0;
                        }
                    }
                } else {
                    if generated_ids.len() + 1 == max_gen || self.model.seq_pos + 2 >= max_seq {
                        let next = self.model.forward_token_greedy(next_tok)?;
                        self.cached_tokens.push(next_tok);
                        next_tok = next;
                        continue;
                    }

                    let mtp_pos = self.model.seq_pos - 1;
                    let draft = self.model.mtp_draft_token(next_tok, mtp_pos)?.unwrap();
                    let (v0, v1) = self.model.forward_verify2_greedy(next_tok, draft)?;
                    mtp_total += 1;
                    mtp_k1_steps += 1;
                    let accepted = v0 == draft;
                    self.model.commit_verify2_step(accepted, draft)?;
                    self.cached_tokens.push(next_tok);

                    if adaptive_mtp {
                        if recent_d1.len() == 8 {
                            recent_d1.pop_front();
                        }
                        recent_d1.push_back(accepted);
                        if recent_d1.len() >= 6 {
                            let d1_rate = recent_d1.iter().filter(|&&b| b).count() as f64
                                / recent_d1.len() as f64;
                            if d1_rate >= 0.78 {
                                active_k = 2;
                                recent_d2.clear();
                            }
                        }
                    }

                    if accepted {
                        self.cached_tokens.push(draft);
                        mtp_hits += 1;
                        if draft == self.tokenizer.eos_id || draft == self.tokenizer.pad_id {
                            finish_reason = "stop".to_string();
                            break;
                        }
                        if !emit_token(
                            draft,
                            &self.tokenizer,
                            &mut utf8,
                            &mut full_text,
                            &mut generated_ids,
                            &mut finish_reason,
                            &mut in_thinking,
                            &mut think_tokens,
                        )? {
                            break;
                        }
                        next_tok = v1;
                    } else {
                        next_tok = v0;
                    }
                }
            }
        } else {
            while generated_ids.len() < max_gen {
                if let (Some(budget), Some(end_id)) = (params.thinking_budget, think_end_id)
                    && in_thinking
                    && think_tokens >= budget
                    && next_tok != end_id
                {
                    next_tok = end_id;
                }
                if next_tok == self.tokenizer.eos_id || next_tok == self.tokenizer.pad_id {
                    finish_reason = "stop".to_string();
                    break;
                }
                if !emit_token(
                    next_tok,
                    &self.tokenizer,
                    &mut utf8,
                    &mut full_text,
                    &mut generated_ids,
                    &mut finish_reason,
                    &mut in_thinking,
                    &mut think_tokens,
                )? {
                    break;
                }
                if generated_ids.len() >= max_gen {
                    break;
                }
                if params.temperature <= 0.0 {
                    let next = self.model.forward_token_greedy(next_tok)?;
                    self.cached_tokens.push(next_tok);
                    next_tok = next;
                } else {
                    logits = self.model.forward_token(next_tok, true)?.unwrap();
                    self.cached_tokens.push(next_tok);
                    next_tok = sampler.sample(&mut logits, &generated_ids);
                }
            }
        }

        let tail = utf8.flush();
        if !tail.is_empty() {
            full_text.push_str(&tail);
            let _ = on_chunk(&tail);
        }

        let decode_s = t_decode.elapsed().as_secs_f64();
        if has_images {
            self.cached_tokens.clear();
        } else if !full_text.is_empty() && !generated_ids.is_empty() {
            if self.assistant_token_cache.len() >= MAX_ASSISTANT_TOKEN_CACHE {
                self.assistant_token_cache.pop_front();
            }
            self.assistant_token_cache
                .push_back((full_text.clone(), generated_ids.clone()));
        }
        let stats = GenerationStats {
            prompt_tokens: prompt_len,
            cached_prefix_tokens,
            checkpoint_restored,
            checkpoint_restore_ms,
            completion_tokens: generated_ids.len(),
            prefill_s,
            decode_s,
            mtp_hits,
            mtp_total,
            mtp_k1_steps,
            mtp_k2_steps,
            finish_reason,
        };
        Ok((full_text, stats))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_format_chatml_multiturn_prefix_match() {
        let turn1 = vec![ChatMessage {
            role: "user".into(),
            content: "Hello".into(),
            images: vec![],
        }];
        let p1 = format_chatml(&turn1, false);
        let reply1 = "Hi there!";
        let after_turn1 = format!("{p1}{reply1}");

        let turn2 = vec![
            ChatMessage {
                role: "user".into(),
                content: "Hello".into(),
                images: vec![],
            },
            ChatMessage {
                role: "assistant".into(),
                content: reply1.into(),
                images: vec![],
            },
            ChatMessage {
                role: "user".into(),
                content: "How are you?".into(),
                images: vec![],
            },
        ];
        let p2 = format_chatml(&turn2, false);
        assert!(
            p2.starts_with(&after_turn1),
            "Turn 2 prompt must start with Turn 1 prompt + reply for 100% KV prefix reuse!\np1+r1={after_turn1:?}\np2={p2:?}"
        );
    }

    fn dummy_checkpoint(seq_pos: usize, payload_bytes: usize) -> ModelStateCheckpoint {
        ModelStateCheckpoint {
            seq_pos,
            rope_pos_delta: 0,
            kv_k: vec![vec![0u8; payload_bytes]],
            kv_v: vec![],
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

        // Strict longest prefix of [1, 2, 3, 4, 5, 6] is [1, 2, 3, 4, 5]
        let idx = pool.find_longest_prefix(&[1, 2, 3, 4, 5, 6]).unwrap();
        assert_eq!(pool.entries[idx].tokens, vec![1, 2, 3, 4, 5]);

        // Exact match is NOT a strict prefix (need >= 1 new token to compute logits) -> falls back to [1, 2, 3]
        let idx2 = pool.find_longest_prefix(&[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(pool.entries[idx2].tokens, vec![1, 2, 3]);

        // Inserting a 3rd entry evicts the least-recently-used one ([1, 2, 3, 4, 5])
        pool.insert(vec![9, 8, 7], dummy_checkpoint(3, 100));
        assert_eq!(pool.len(), 2);
        assert!(pool.contains_exact(&[1, 2, 3]));
        assert!(pool.contains_exact(&[9, 8, 7]));
    }
}
