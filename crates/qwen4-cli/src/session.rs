use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use qwen4_core::{Qwen4Tokenizer, Sampler, SamplerConfig};
use qwen4_model::{EncodedImage, Qwen4Model, RgbImage};

pub const DEFAULT_MAX_IMAGE_PIXELS: usize = 512 * 512;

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
    pub completion_tokens: usize,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub mtp_hits: usize,
    pub mtp_total: usize,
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
pub fn encode_chatml_tokens(
    tokenizer: &Qwen4Tokenizer,
    messages: &[ChatMessage],
    enable_thinking: bool,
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
            ids.extend_from_slice(&tokenizer.encode(&msg.content, true));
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

/// Stateful inference session wrapping `Qwen4Model` + `Qwen4Tokenizer` with automatic
/// multi-turn KV/recurrent-state prefix reuse and `--mtp` speculative streaming.
pub struct ChatSession {
    pub model: Qwen4Model,
    pub tokenizer: Qwen4Tokenizer,
    pub model_dir: PathBuf,
    /// Exact sequence of token IDs currently committed inside `model` (`cached_tokens.len() == model.seq_pos`).
    cached_tokens: Vec<u32>,
}

impl ChatSession {
    pub fn new(model: Qwen4Model, tokenizer: Qwen4Tokenizer, model_dir: PathBuf) -> Self {
        Self {
            model,
            tokenizer,
            model_dir,
            cached_tokens: Vec::new(),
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
                for img_url in &msg.images {
                    let rgb = RgbImage::load_from_url_or_path(img_url, DEFAULT_MAX_IMAGE_PIXELS)?;
                    let enc = self.model.vision.as_ref().unwrap().encode_image(
                        &self.model.rt,
                        &self.model.stream,
                        &self.model.ops,
                        &rgb,
                    )?;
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
                                pos_t: start_pos,
                                pos_h: start_pos + r as i32,
                                pos_w: start_pos + c as i32,
                            });
                            tok_idx += 1;
                        }
                    }
                    cur_rope_pos = start_pos + (llm_h.max(llm_w) as i32);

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
            let prompt_ids =
                encode_chatml_tokens(&self.tokenizer, messages, params.enable_thinking);
            if prompt_ids.is_empty() {
                return Ok((
                    String::new(),
                    GenerationStats {
                        finish_reason: "stop".to_string(),
                        ..Default::default()
                    },
                ));
            }

            // Check if we can reuse the existing KV + LinearAttn + PLE + MTP prefix state
            let common_prefix = prompt_ids
                .iter()
                .zip(self.cached_tokens.iter())
                .take_while(|(a, b)| a == b)
                .count();
            let can_reuse = !self.cached_tokens.is_empty()
                && prompt_ids.len() > self.cached_tokens.len()
                && common_prefix == self.cached_tokens.len();

            let start_idx = if can_reuse {
                self.cached_tokens.len()
            } else {
                if !self.cached_tokens.is_empty() {
                    let cached_tok = self.cached_tokens.get(common_prefix).copied();
                    let new_tok = prompt_ids.get(common_prefix).copied();
                    let cached_s = cached_tok
                        .map(|t| String::from_utf8_lossy(&self.tokenizer.decode_bytes(&[t])).into_owned())
                        .unwrap_or_default();
                    let new_s = new_tok
                        .map(|t| String::from_utf8_lossy(&self.tokenizer.decode_bytes(&[t])).into_owned())
                        .unwrap_or_default();
                    println!(
                        "  [prefix-cache miss] matched={common_prefix}/{} (new_len={}) | diff@{common_prefix}: cached={cached_tok:?}({cached_s:?}) vs new={new_tok:?}({new_s:?})",
                        self.cached_tokens.len(),
                        prompt_ids.len()
                    );
                }
                self.reset()?;
                0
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

            if start_idx + 1 < prompt_ids.len() {
                let prefill_slice = &prompt_ids[start_idx..prompt_ids.len() - 1];
                let mtp_next = if use_mtp_spec {
                    Some(&prompt_ids[start_idx + 1..])
                } else {
                    None
                };
                self.model.forward_prefill_tokens(prefill_slice, mtp_next)?;
                self.cached_tokens.extend_from_slice(prefill_slice);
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
        let mut finish_reason = "length".to_string();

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
                              finish_reason: &mut String|
         -> Result<bool> {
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

        if use_mtp_spec && params.mtp_steps >= 2 {
            while generated_ids.len() < max_gen {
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
                )? {
                    break;
                }
                if generated_ids.len() >= max_gen {
                    break;
                }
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
                let accepted_drafts = if v0 == d1 {
                    if v1 == d2 { 2 } else { 1 }
                } else {
                    0
                };
                mtp_hits += accepted_drafts;
                self.model.commit_verify3_step(accepted_drafts, d1, d2)?;
                self.cached_tokens.push(next_tok);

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
                        )? {
                            break;
                        }
                        next_tok = v1;
                    }
                    _ => {
                        next_tok = v0;
                    }
                }
            }
        } else if use_mtp_spec {
            while generated_ids.len() < max_gen {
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
                )? {
                    break;
                }
                if generated_ids.len() >= max_gen {
                    break;
                }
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
                let accepted = v0 == draft;
                self.model.commit_verify2_step(accepted, draft)?;
                self.cached_tokens.push(next_tok);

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
                    )? {
                        break;
                    }
                    next_tok = v1;
                } else {
                    next_tok = v0;
                }
            }
        } else {
            while generated_ids.len() < max_gen {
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
        }
        let stats = GenerationStats {
            prompt_tokens: prompt_len,
            cached_prefix_tokens,
            completion_tokens: generated_ids.len(),
            prefill_s,
            decode_s,
            mtp_hits,
            mtp_total,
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
}
