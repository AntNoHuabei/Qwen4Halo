//! ChatML 对话模板段式分词（严格对齐官方 `encoding_qwen4.py`）与流式 UTF-8 字节缓冲解码器。
//!
//! 关键不变量：
//! - 仅协议控制定界符（`<|im_start|>`、`<|im_end|>`、`<think>`、`</think>`、`<tool_call>`、`</tool_call>`）
//!   使用 `allow_special = true`；
//! - 所有数据正文（用户输入、工具输出源代码、工具 Schema JSON、助手回复与 XML 参数体）
//!   均使用 `allow_special = false`，彻底杜绝源代码中的 `<|im_end|>` / `<tool_call>` 注入破坏对话边界！

use std::collections::VecDeque;

use qwen4_core::Qwen4Tokenizer;
use serde_json::Value;

use super::{ChatMessage, ChatToolCall};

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

/// 渲染单个 `<tool_call>` 内部 XML 正文（严格对齐 `encoding_qwen4.py::_tool_call_segments`）：
/// 整个 `<function=...>\n<parameter=...>\n...\n</parameter>\n</function>\n` 作为单个普通数据段连续 BPE 编码，
/// 保证与模型原生连续生成时的 BPE 切分完全一致。
fn format_tool_call_body(tc: &ChatToolCall) -> String {
    let mut body = format!("<function={}>\n", tc.name);
    if let Some(map) = tc.arguments.as_object() {
        for (k, v) in map {
            let v_str = match v {
                Value::String(s) => s.clone(),
                other => serde_json::to_string(other).unwrap_or_default(),
            };
            body.push_str(&format!("<parameter={k}>\n{v_str}\n</parameter>\n"));
        }
    }
    body.push_str("</function>\n");
    body
}

/// 拆分历史 `assistant` 消息的 `(reasoning, body)`，兼容显式 `reasoning_content` 与 CLI 原始含 `</think>` 回复。
fn split_assistant_reasoning(msg: &ChatMessage) -> (&str, &str) {
    if let Some(ref rc) = msg.reasoning_content {
        return (rc.trim(), msg.content.trim());
    }
    let raw = msg.content.as_str();
    if let Some(after_open) = raw.strip_prefix("<think>")
        && let Some(end) = after_open.find("</think>")
    {
        return (after_open[..end].trim(), after_open[end + "</think>".len()..].trim());
    }
    if let Some(end) = raw.find("</think>") {
        return (raw[..end].trim(), raw[end + "</think>".len()..].trim());
    }
    ("", raw.trim())
}

/// 构造历史 `assistant` 消息的规范文本键，用于匹配 `assistant_token_cache` 中的精确生成 token IDs。
fn canonical_assistant_post_think_text(content: &str, tool_calls: &[ChatToolCall]) -> String {
    let mut s = content.trim().to_string();
    for tc in tool_calls {
        s.push_str("<tool_call>\n");
        s.push_str(&format_tool_call_body(tc));
        s.push_str("</tool_call>");
    }
    s
}

/// 将 `<tool_call>` 内部参数按参数名字典序规范化（键序无关），消除模型原生生成参数顺序与
/// `serde_json::Map` 字母序不一致导致的 64K+ 长对话前缀缓存失配。
fn canonicalize_single_tool_call(block: &str) -> String {
    let trimmed = block.trim();
    let Some(fn_start) = trimmed.find("<function=") else {
        return trimmed.to_string();
    };
    let after_fn = &trimmed[fn_start + "<function=".len()..];
    let Some(fn_end) = after_fn.find('>') else {
        return trimmed.to_string();
    };
    let fn_name = after_fn[..fn_end].trim();
    let mut rest = &after_fn[fn_end + 1..];
    if let Some(close_fn) = rest.rfind("</function>") {
        rest = &rest[..close_fn];
    }

    let mut params: std::collections::BTreeMap<String, String> = std::collections::BTreeMap::new();
    let mut cursor = rest;
    while let Some(p_start) = cursor.find("<parameter=") {
        let after_p = &cursor[p_start + "<parameter=".len()..];
        let Some(p_name_end) = after_p.find('>') else {
            break;
        };
        let p_name = after_p[..p_name_end].trim().to_string();
        let val_start = &after_p[p_name_end + 1..];
        let Some(p_close) = val_start.find("</parameter>") else {
            break;
        };
        let p_val = val_start[..p_close]
            .strip_prefix('\n')
            .unwrap_or(&val_start[..p_close]);
        let p_val = p_val.strip_suffix('\n').unwrap_or(p_val).to_string();
        params.insert(p_name, p_val);
        cursor = &val_start[p_close + "</parameter>".len()..];
    }

    let mut out = format!("<tool_call><function={fn_name}>");
    for (k, v) in params {
        out.push_str(&format!("<parameter={k}>{v}</parameter>"));
    }
    out.push_str("</function></tool_call>");
    out
}

/// 归约 `<tool_call>` 前后空白差异并对参数按名称排序，使模型原生输出与重构键 100% 稳定匹配。
fn normalize_post_think_key(raw: &str) -> String {
    let trimmed = raw.trim();
    if !trimmed.contains("<tool_call>") {
        return trimmed.to_string();
    }
    let mut out = String::with_capacity(trimmed.len());
    let mut cursor = trimmed;
    while let Some(start) = cursor.find("<tool_call>") {
        let before = cursor[..start].trim();
        if !before.is_empty() {
            out.push_str(before);
        }
        let after_open = &cursor[start + "<tool_call>".len()..];
        if let Some(end) = after_open.find("</tool_call>") {
            out.push_str(&canonicalize_single_tool_call(&after_open[..end]));
            cursor = &after_open[end + "</tool_call>".len()..];
        } else {
            out.push_str(cursor[start..].trim());
            cursor = "";
            break;
        }
    }
    let tail = cursor.trim();
    if !tail.is_empty() {
        out.push_str(tail);
    }
    out
}

/// 在 `assistant_token_cache` 中按 `(reasoning, post_think)` 归一化匹配模型实际生成时的原始 token ID 序列，
/// 兼容模型在 `</think>` / `<tool_call>` 前后自动生成的换行符，确保 `think=on` 多轮工具调用 100% 命中前缀缓存。
fn find_cached_assistant_tokens<'a>(
    cache: Option<&'a VecDeque<(String, Vec<u32>)>>,
    reasoning: &str,
    post_think: &str,
) -> Option<&'a [u32]> {
    let cache = cache?;
    let r_target = reasoning.trim();
    let p_target = normalize_post_think_key(post_think);
    cache.iter().rev().find_map(|(raw, toks)| {
        let (r_raw, p_raw) = if let Some(end) = raw.find("</think>") {
            let r_part = raw[..end].strip_prefix("<think>").unwrap_or(&raw[..end]);
            (r_part.trim(), &raw[end + "</think>".len()..])
        } else if !r_target.is_empty() && p_target.is_empty() {
            // 兼容被 max_tokens 截断在思考阶段、尚未生成 `</think>` 的回复
            (raw.strip_prefix("<think>").unwrap_or(raw).trim(), "")
        } else {
            ("", raw.as_str())
        };
        if r_raw == r_target && normalize_post_think_key(p_raw) == p_target {
            Some(toks.as_slice())
        } else {
            None
        }
    })
}

/// 编码单条纯文本 `ChatMessage` 为 Qwen4 官方段式 ChatML token ID 序列（供纯文本与多模态共享，
/// 确保多模态会话同样完整保留 `system.tool_declarations`、`assistant.tool_calls` 与 `reasoning_content`）。
pub fn encode_chatml_message_tokens(
    tokenizer: &Qwen4Tokenizer,
    msg: &ChatMessage,
    assistant_token_cache: Option<&VecDeque<(String, Vec<u32>)>>,
    ids: &mut Vec<u32>,
) {
    match msg.role.as_str() {
        "system" => {
            ids.extend_from_slice(&tokenizer.encode("<|im_start|>system\n", true));
            if !msg.content.is_empty() {
                ids.extend_from_slice(&tokenizer.encode(&msg.content, false));
            }
            if !msg.tool_declarations.is_empty() {
                if !msg.content.is_empty() {
                    ids.extend_from_slice(&tokenizer.encode("\n\n", false));
                }
                encode_tools_block(tokenizer, ids, &msg.tool_declarations);
            }
            ids.extend_from_slice(&tokenizer.encode("<|im_end|>\n", true));
        }
        "tool" => {
            ids.extend_from_slice(&tokenizer.encode("<|im_start|>tool\n", true));
            if !msg.content.is_empty() {
                ids.extend_from_slice(&tokenizer.encode(&msg.content, false));
            }
            ids.extend_from_slice(&tokenizer.encode("\n<|im_end|>\n", true));
        }
        "assistant" => {
            let (reasoning, content) = split_assistant_reasoning(msg);
            let post_think = canonical_assistant_post_think_text(content, &msg.tool_calls);

            if !reasoning.is_empty()
                && let Some(exact) =
                    find_cached_assistant_tokens(assistant_token_cache, reasoning, &post_think)
            {
                ids.extend_from_slice(&tokenizer.encode("<|im_start|>assistant\n<think>", true));
                ids.extend_from_slice(exact);
                ids.extend_from_slice(&tokenizer.encode("<|im_end|>\n", true));
                return;
            }

            ids.extend_from_slice(&tokenizer.encode("<|im_start|>assistant\n<think>", true));
            if !reasoning.is_empty() {
                ids.extend_from_slice(&tokenizer.encode(reasoning, false));
            }
            ids.extend_from_slice(&tokenizer.encode("</think>", true));

            let cached_post = if reasoning.is_empty() && !post_think.is_empty() {
                find_cached_assistant_tokens(assistant_token_cache, "", &post_think)
            } else {
                None
            };

            if let Some(exact_toks) = cached_post {
                ids.extend_from_slice(exact_toks);
            } else {
                if !content.is_empty() {
                    ids.extend_from_slice(&tokenizer.encode(content, false));
                }
                for tc in &msg.tool_calls {
                    ids.extend_from_slice(&tokenizer.encode("<tool_call>\n", true));
                    ids.extend_from_slice(&tokenizer.encode(&format_tool_call_body(tc), false));
                    ids.extend_from_slice(&tokenizer.encode("</tool_call>", true));
                }
            }
            ids.extend_from_slice(&tokenizer.encode("<|im_end|>\n", true));
        }
        role => {
            ids.extend_from_slice(&tokenizer.encode(&format!("<|im_start|>{role}\n"), true));
            if !msg.content.is_empty() {
                ids.extend_from_slice(&tokenizer.encode(&msg.content, false));
            }
            ids.extend_from_slice(&tokenizer.encode("<|im_end|>\n", true));
        }
    }
}

fn encode_tools_block(tokenizer: &Qwen4Tokenizer, ids: &mut Vec<u32>, schemas: &[String]) {
    ids.extend_from_slice(&tokenizer.encode(
        "# Tools\n\n\
         You may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n\
         <tools>\n",
        false,
    ));
    for schema in schemas {
        ids.extend_from_slice(&tokenizer.encode(schema, false));
        ids.extend_from_slice(&tokenizer.encode("\n", false));
    }
    ids.extend_from_slice(&tokenizer.encode(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
        false,
    ));
    ids.extend_from_slice(&tokenizer.encode("<tool_call>\n", true));
    ids.extend_from_slice(&tokenizer.encode(
        "<function={function-name}>\n\
         <parameter={parameter-name}>\n\
         {parameter-value}\n\
         </parameter>\n\
         </function>\n",
        false,
    ));
    ids.extend_from_slice(&tokenizer.encode("</tool_call>", true));
}

/// 严格按 Qwen4 官方 `encoding_qwen4.py` 段式规则将消息列表编码为 token ID 序列：
/// - `system`    : `<|im_start|>system\n` + data(content) + 可选 `# Tools` 块 + `<|im_end|>\n`
/// - `user`      : `<|im_start|>user\n` + data(content) + `<|im_end|>\n`
/// - `tool`      : `<|im_start|>tool\n` + data(content) + `\n<|im_end|>\n`
/// - `assistant` : `<|im_start|>assistant\n<think>` + data(reasoning) + `</think>`
///   + data(content) + `[<tool_call>\n` + data(xml) + `</tool_call>]*` + `<|im_end|>\n`
/// - 生成前缀    : 思考开 `<|im_start|>assistant\n<think>`；思考关 `<|im_start|>assistant\n<think></think>`
/// - 命中 `assistant_token_cache` 时直接复用历史生成时的原始 token ID，确保多轮 KV/SSM 前缀 100% 命中。
pub fn encode_chatml_tokens_cached(
    tokenizer: &Qwen4Tokenizer,
    messages: &[ChatMessage],
    enable_thinking: bool,
    assistant_token_cache: Option<&VecDeque<(String, Vec<u32>)>>,
) -> Vec<u32> {
    let mut ids = Vec::new();
    for msg in messages {
        encode_chatml_message_tokens(tokenizer, msg, assistant_token_cache, &mut ids);
    }

    let tail = if enable_thinking {
        "<|im_start|>assistant\n<think>"
    } else {
        "<|im_start|>assistant\n<think></think>"
    };
    ids.extend_from_slice(&tokenizer.encode(tail, true));
    ids
}

#[cfg(test)]
fn format_chatml(messages: &[ChatMessage], enable_thinking: bool) -> String {
    let mut out = String::new();
    for msg in messages {
        match msg.role.as_str() {
            "system" => {
                out.push_str("<|im_start|>system\n");
                out.push_str(&msg.content);
                if !msg.tool_declarations.is_empty() {
                    if !msg.content.is_empty() {
                        out.push_str("\n\n");
                    }
                    out.push_str("# Tools\n\n<tools>\n");
                    for s in &msg.tool_declarations {
                        out.push_str(s);
                        out.push('\n');
                    }
                    out.push_str("</tools>");
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                out.push_str("<|im_start|>tool\n");
                out.push_str(&msg.content);
                out.push_str("\n<|im_end|>\n");
            }
            "assistant" => {
                let (reasoning, content) = split_assistant_reasoning(msg);
                out.push_str("<|im_start|>assistant\n<think>");
                out.push_str(reasoning);
                out.push_str("</think>");
                out.push_str(content);
                for tc in &msg.tool_calls {
                    out.push_str("<tool_call>\n");
                    out.push_str(&format_tool_call_body(tc));
                    out.push_str("</tool_call>");
                }
                out.push_str("<|im_end|>\n");
            }
            role => {
                out.push_str("<|im_start|>");
                out.push_str(role);
                out.push('\n');
                out.push_str(&msg.content);
                out.push_str("<|im_end|>\n");
            }
        }
    }
    if enable_thinking {
        out.push_str("<|im_start|>assistant\n<think>");
    } else {
        out.push_str("<|im_start|>assistant\n<think></think>");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_format_chatml_multiturn_prefix_match() {
        let turn1 = vec![ChatMessage::text("user", "Hello")];
        let p1 = format_chatml(&turn1, false);
        let reply1 = "Hi there!";
        let after_turn1 = format!("{p1}{reply1}");

        let turn2 = vec![
            ChatMessage::text("user", "Hello"),
            ChatMessage::text("assistant", reply1),
            ChatMessage::text("user", "How are you?"),
        ];
        let p2 = format_chatml(&turn2, false);
        assert!(
            p2.starts_with(&after_turn1),
            "Turn 2 prompt must start with Turn 1 prompt + reply for 100% KV prefix reuse!\np1+r1={after_turn1:?}\np2={p2:?}"
        );
    }

    #[test]
    fn test_format_chatml_multiturn_tool_call_prefix_match() {
        let turn1 = vec![ChatMessage::text("user", "List files")];
        let p1 = format_chatml(&turn1, false);
        let reply1 = "<tool_call>\n<function=list_files>\n<parameter=path>\nD:/code/Qwen4Halo\n</parameter>\n</function>\n</tool_call>";
        let after_turn1 = format!("{p1}{reply1}");

        let mut asst = ChatMessage::text("assistant", "");
        asst.tool_calls.push(ChatToolCall {
            name: "list_files".into(),
            arguments: json!({"path": "D:/code/Qwen4Halo"}),
        });
        let turn2 = vec![
            ChatMessage::text("user", "List files"),
            asst,
            ChatMessage::text("tool", "[\"README.md\"]"),
        ];
        let p2 = format_chatml(&turn2, false);
        assert!(
            p2.starts_with(&after_turn1),
            "Tool-call Turn 2 must preserve 100% KV prefix!\np1+r1={after_turn1:?}\np2={p2:?}"
        );
        assert!(p2.contains("<|im_start|>tool\n[\"README.md\"]\n<|im_end|>\n"));
    }

    #[test]
    fn test_find_cached_assistant_tokens_handles_think_and_tool_newlines() {
        let mut cache = VecDeque::new();
        let raw_emitted = "Checking screenshot...\n</think>\n\nI see the issue.\n<tool_call>\n<function=write>\n<parameter=file_path>\nfoo.html\n</parameter>\n</function>\n</tool_call>";
        cache.push_back((raw_emitted.to_string(), vec![101, 102, 103, 104]));

        let post = canonical_assistant_post_think_text(
            "I see the issue.",
            &[ChatToolCall {
                name: "write".into(),
                arguments: json!({"file_path": "foo.html"}),
            }],
        );
        let hit = find_cached_assistant_tokens(Some(&cache), "Checking screenshot...", &post);
        assert_eq!(hit, Some(&[101u32, 102, 103, 104][..]));

        // Verify key-order-insensitive matching (model emitted file_path before content, serde_json sorts content before file_path!)
        let mut cache2 = VecDeque::new();
        let raw_reversed = "Fixing...\n</think>\n\n<tool_call>\n<function=write>\n<parameter=file_path>\na.html\n</parameter>\n<parameter=content>\n<h1>hi</h1>\n</parameter>\n</function>\n</tool_call>";
        cache2.push_back((raw_reversed.to_string(), vec![201, 202, 203]));
        let post2 = canonical_assistant_post_think_text(
            "",
            &[ChatToolCall {
                name: "write".into(),
                arguments: json!({"content": "<h1>hi</h1>", "file_path": "a.html"}),
            }],
        );
        assert_eq!(
            find_cached_assistant_tokens(Some(&cache2), "Fixing...", &post2),
            Some(&[201u32, 202, 203][..])
        );
    }
}
