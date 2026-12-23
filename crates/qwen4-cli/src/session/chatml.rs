//! ChatML 对话模板分词与流式 UTF-8 字节缓冲解码器。

use std::collections::VecDeque;

use qwen4_core::Qwen4Tokenizer;

use super::ChatMessage;

/// 增量 UTF-8 解码器：自动缓冲跨 BPE token 边界的多字节中文/Emoji 残片，避免流式输出乱码。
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
                        out.push('\u{FFFD}');
                        self.pending.drain(..err_len);
                    } else {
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

/// 分段将 OpenAI 消息列表编码为 Qwen4 ChatML token ID 序列：
/// - 在 `</think>\n` 与回复内容之间分段编码，防止 BPE 跨边界合并（如 `\n`+`\n`→`\n\n`）；
/// - 命中 `assistant_token_cache` 时直接复用历史生成时的原始 token ID，消除 BPE 重合并漂移，
///   确保多轮对话 KV/SSM/MTP 前缀缓存 100% 命中。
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

#[cfg(test)]
fn format_chatml(messages: &[ChatMessage], enable_thinking: bool) -> String {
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
