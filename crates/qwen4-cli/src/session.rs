use std::time::Instant;

use anyhow::Result;
use qwen4_core::{Qwen4Tokenizer, Sampler, SamplerConfig};
use qwen4_model::Qwen4Model;

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone)]
pub struct GenerationParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub enable_thinking: bool,
    pub use_mtp: bool,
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

/// Format OpenAI-style messages into Qwen4 ChatML prompt text.
pub fn format_chatml(messages: &[ChatMessage], enable_thinking: bool) -> String {
    let mut out = String::new();
    for msg in messages {
        out.push_str("<|im_start|>");
        out.push_str(&msg.role);
        out.push('\n');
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
    /// Exact sequence of token IDs currently committed inside `model` (`cached_tokens.len() == model.seq_pos`).
    cached_tokens: Vec<u32>,
}

impl ChatSession {
    pub fn new(model: Qwen4Model, tokenizer: Qwen4Tokenizer) -> Self {
        Self {
            model,
            tokenizer,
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

    /// Generate a completion for `messages`, streaming valid UTF-8 text chunks via `on_chunk`.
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
        let prompt_text = format_chatml(messages, params.enable_thinking);
        let prompt_ids = self.tokenizer.encode(&prompt_text, true);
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
        let can_reuse = !self.cached_tokens.is_empty()
            && prompt_ids.len() > self.cached_tokens.len()
            && prompt_ids[..self.cached_tokens.len()] == self.cached_tokens[..];

        let start_idx = if can_reuse {
            self.cached_tokens.len()
        } else {
            self.reset()?;
            0
        };

        let use_mtp_spec =
            params.use_mtp && params.temperature <= 0.0 && self.model.mtp.is_some();

        let max_seq = self.model.kv_cache.max_seq_len;
        if prompt_ids.len() >= max_seq {
            anyhow::bail!(
                "prompt length ({}) exceeds allocated max_seq_len ({}); restart with a larger --max-seq-len",
                prompt_ids.len(),
                max_seq
            );
        }

        // Prefill only the uncached suffix
        let t_prefill = Instant::now();
        let mut first_greedy_tok: Option<u32> = None;
        let mut logits = Vec::new();
        for i in start_idx..prompt_ids.len() {
            let tok = prompt_ids[i];
            let is_last = i + 1 == prompt_ids.len();
            if is_last && params.temperature <= 0.0 {
                first_greedy_tok = Some(self.model.forward_token_greedy(tok)?);
            } else if let Some(l) = self.model.forward_token(tok, is_last)? {
                logits = l;
            }
            self.cached_tokens.push(tok);

            if use_mtp_spec && !is_last {
                self.model.mtp_fill_kv_only(prompt_ids[i + 1], i)?;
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

        if use_mtp_spec {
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
        let stats = GenerationStats {
            prompt_tokens: prompt_ids.len(),
            cached_prefix_tokens: start_idx,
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
