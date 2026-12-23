//! OpenAI Chat Completions 协议编解码：
//! - 请求结构（含 `reasoning_effort`、`thinking_budget`、`stream_options`、`tools`、`response_format`）
//! - 思考内容 (`<think>`) 拆分到标准 `reasoning_content`
//! - 工具调用 (`<tool_call>`) 解析到标准 `tool_calls`
//! - 流式 SSE 增量状态机 `StreamingOutputParser`（跨 token 无标签泄漏）

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::session::{ChatMessage, GenerationStats};

pub const MODEL_ID: &str = "qwen4-35b-a3b";
pub const SYSTEM_FINGERPRINT: &str = "qwen4halo-gfx1151-q4ultra";

#[derive(Debug, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ApiMessage>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub stop: Option<StopParam>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub thinking_budget: Option<usize>,
    #[serde(default)]
    pub chat_template_kwargs: Option<Value>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub response_format: Option<Value>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum StopParam {
    Single(String),
    Multiple(Vec<String>),
}

#[derive(Debug, Deserialize)]
pub struct ApiMessage {
    pub role: String,
    #[serde(default)]
    pub content: Value,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
}

#[derive(Serialize)]
pub struct SseChunk<'a> {
    pub id: &'a str,
    pub object: &'static str,
    pub created: u64,
    pub model: &'a str,
    pub system_fingerprint: &'static str,
    pub choices: Vec<SseChoice<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timings: Option<Value>,
}

#[derive(Serialize)]
pub struct SseChoice<'a> {
    pub index: usize,
    pub delta: Value,
    pub finish_reason: Option<&'a str>,
}

/// 构造标准 OpenAI `usage` JSON（含 `cached_tokens` 与 `reasoning_tokens` 明细）。
pub fn build_usage_json(stats: &GenerationStats, reasoning_tokens: usize) -> Value {
    json!({
        "prompt_tokens": stats.prompt_tokens,
        "completion_tokens": stats.completion_tokens,
        "total_tokens": stats.prompt_tokens + stats.completion_tokens,
        "prompt_tokens_details": {
            "cached_tokens": stats.cached_prefix_tokens
        },
        "completion_tokens_details": {
            "reasoning_tokens": reasoning_tokens
        }
    })
}

/// 构造推理耗时与 MTP 命中率统计 JSON。
pub fn build_timings_json(stats: &GenerationStats) -> Value {
    json!({
        "prefill_ms": stats.prefill_s * 1e3,
        "prefill_tokens_per_second": stats.prefill_tps(),
        "decode_ms": stats.decode_s * 1e3,
        "decode_tokens_per_second": stats.decode_tps(),
        "mtp_accept_rate": if stats.mtp_total > 0 {
            stats.mtp_hits as f64 / stats.mtp_total as f64
        } else {
            0.0
        }
    })
}

/// 将 OpenAI 消息数组转换为引擎内部 `ChatMessage`（处理多模态 `image_url`、`role="tool"` 及历史 `tool_calls`）。
pub fn convert_api_messages(req: &ChatCompletionRequest) -> Vec<ChatMessage> {
    let sys_aug = build_system_augmentation(
        req.tools.as_deref(),
        req.tool_choice.as_ref(),
        req.response_format.as_ref(),
    );

    let mut messages: Vec<ChatMessage> = req
        .messages
        .iter()
        .map(|m| {
            let (mut content, images) = extract_message_parts(&m.content);
            if m.role == "tool" {
                return ChatMessage {
                    role: "user".to_string(),
                    content: format!("<tool_response>\n{content}\n</tool_response>"),
                    images,
                };
            }
            if m.role == "assistant"
                && let Some(ref tcs) = m.tool_calls
            {
                for tc in tcs {
                    if let Some(func) = tc.get("function")
                        && let Some(name) = func.get("name").and_then(|v| v.as_str())
                    {
                        let args = func
                            .get("arguments")
                            .and_then(|v| v.as_str())
                            .unwrap_or("{}");
                        if !content.is_empty() {
                            content.push('\n');
                        }
                        content.push_str(&format!(
                            "<tool_call>\n{{\"name\": \"{name}\", \"arguments\": {args}}}\n</tool_call>"
                        ));
                    }
                }
            }
            ChatMessage {
                role: m.role.clone(),
                content,
                images,
            }
        })
        .collect();

    if !sys_aug.is_empty() {
        if let Some(first) = messages.first_mut()
            && first.role == "system"
        {
            first.content.push_str(&sys_aug);
        } else {
            messages.insert(
                0,
                ChatMessage {
                    role: "system".to_string(),
                    content: format!("You are Qwen, a helpful assistant.{sys_aug}"),
                    images: Vec::new(),
                },
            );
        }
    }
    messages
}

/// 解析思考模式开关与思考预算（兼容 `enable_thinking`、`chat_template_kwargs`、`reasoning_effort` 与 `thinking_budget`）。
pub fn resolve_thinking_config(
    req: &ChatCompletionRequest,
    default_thinking: bool,
) -> (bool, Option<usize>) {
    let enable_thinking = req
        .enable_thinking
        .or_else(|| {
            req.chat_template_kwargs
                .as_ref()
                .and_then(|kw| kw.get("enable_thinking"))
                .and_then(|v| v.as_bool())
        })
        .or_else(|| {
            req.reasoning_effort.as_deref().map(|e| {
                !matches!(
                    e.trim().to_ascii_lowercase().as_str(),
                    "" | "none" | "off" | "disabled" | "false"
                )
            })
        })
        .unwrap_or(default_thinking);

    let effort_budget = req.reasoning_effort.as_deref().and_then(|e| {
        match e.trim().to_ascii_lowercase().as_str() {
            "low" | "minimal" => Some(256usize),
            "medium" => Some(1024usize),
            _ => None,
        }
    });
    (enable_thinking, req.thinking_budget.or(effort_budget))
}

/// 从纯字符串或 OpenAI 多模态 content 数组中提取文本与图片 URI。
fn extract_message_parts(val: &Value) -> (String, Vec<String>) {
    match val {
        Value::String(s) => (s.clone(), Vec::new()),
        Value::Array(items) => {
            let mut text = String::new();
            let mut images = Vec::new();
            for item in items {
                match item.get("type").and_then(|v| v.as_str()) {
                    Some("text") => {
                        if let Some(txt) = item.get("text").and_then(|v| v.as_str()) {
                            if !text.is_empty() {
                                text.push('\n');
                            }
                            text.push_str(txt);
                        }
                    }
                    Some("image_url") => {
                        if let Some(url) = item
                            .get("image_url")
                            .and_then(|u| u.get("url").or(Some(u)))
                            .and_then(|v| v.as_str())
                        {
                            images.push(url.to_string());
                        }
                    }
                    _ => {}
                }
            }
            (text, images)
        }
        _ => (String::new(), Vec::new()),
    }
}

/// 为 Qwen4 注入 Hermes 风格工具声明与 JSON Schema 约束后缀。
fn build_system_augmentation(
    tools: Option<&[Value]>,
    tool_choice: Option<&Value>,
    response_format: Option<&Value>,
) -> String {
    let mut aug = String::new();
    let tools_disabled = matches!(tool_choice, Some(Value::String(s)) if s == "none");
    if let Some(ts) = tools
        && !ts.is_empty()
        && !tools_disabled
    {
        aug.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for t in ts {
            if let Ok(s) = serde_json::to_string(t) {
                aug.push_str(&s);
                aug.push('\n');
            }
        }
        aug.push_str("</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
    }
    if let Some(rf) = response_format {
        match rf.get("type").and_then(|v| v.as_str()) {
            Some("json_object") => {
                aug.push_str("\n\nRespond ONLY with a valid JSON object (no markdown fences, no extra prose).");
            }
            Some("json_schema") => {
                if let Some(schema) = rf.get("json_schema")
                    && let Ok(s) = serde_json::to_string(schema)
                {
                    aug.push_str(&format!(
                        "\n\nRespond ONLY with a valid JSON object conforming to this JSON schema (no markdown fences): {s}"
                    ));
                }
            }
            _ => {}
        }
    }
    aug
}

/// 将 `<think>...</think>` 拆分为标准 OpenAI `(reasoning_content, clean_content)`。
pub fn extract_reasoning_content(text: &str) -> (Option<String>, String) {
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut rest = text;

    while let Some(start) = rest.find("<think>") {
        content.push_str(&rest[..start]);
        let after = &rest[start + "<think>".len()..];
        if let Some(end) = after.find("</think>") {
            let chunk = after[..end].trim();
            if !chunk.is_empty() {
                if !reasoning.is_empty() {
                    reasoning.push('\n');
                }
                reasoning.push_str(chunk);
            }
            rest = after[end + "</think>".len()..].trim_start_matches(['\r', '\n']);
        } else {
            let chunk = after.trim();
            if !chunk.is_empty() {
                if !reasoning.is_empty() {
                    reasoning.push('\n');
                }
                reasoning.push_str(chunk);
            }
            rest = "";
            break;
        }
    }
    content.push_str(rest);

    let r = if reasoning.is_empty() { None } else { Some(reasoning) };
    (r, content.trim_start_matches(['\r', '\n']).to_string())
}

/// 从输出文本中提取所有 `<tool_call>{...}</tool_call>` 块为标准 OpenAI `tool_calls` 数组。
pub fn parse_qwen_tool_calls(text: &str) -> (String, Vec<Value>) {
    let mut calls = Vec::new();
    let mut remaining = String::new();
    let mut rest = text;
    let mut idx = 0usize;
    while let Some(start) = rest.find("<tool_call>") {
        remaining.push_str(&rest[..start]);
        let after = &rest[start + "<tool_call>".len()..];
        let Some(end) = after.find("</tool_call>") else {
            remaining.push_str(&rest[start..]);
            rest = "";
            break;
        };
        if let Some(call_val) = parse_single_tool_call(&after[..end], idx) {
            calls.push(call_val);
            idx += 1;
        }
        rest = &after[end + "</tool_call>".len()..];
    }
    remaining.push_str(rest);
    (remaining.trim().to_string(), calls)
}

fn parse_single_tool_call(raw_json: &str, idx: usize) -> Option<Value> {
    let val = serde_json::from_str::<Value>(raw_json.trim()).ok()?;
    let name = val.get("name").and_then(|v| v.as_str())?;
    let args_str = match val.get("arguments") {
        Some(Value::String(s)) => s.clone(),
        Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".into()),
        None => "{}".into(),
    };
    Some(json!({
        "id": format!("call_q4h_{idx}"),
        "type": "function",
        "function": {
            "name": name,
            "arguments": args_str
        }
    }))
}

#[derive(Debug, PartialEq)]
pub enum StreamDelta {
    Reasoning(String),
    Content(String),
    ToolCall { index: usize, call: Value },
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ParseMode {
    Normal,
    Thinking,
    ToolCall,
}

/// 流式增量解析状态机：跨任意 BPE token 边界将 `<think>...</think>` 路由到 `reasoning_content`、
/// `<tool_call>...</tool_call>` 路由到 `tool_calls`，正文零延迟直出到 `content`。
pub struct StreamingOutputParser {
    buf: String,
    mode: ParseMode,
    tools_enabled: bool,
    trim_leading_nl: bool,
    tool_call_index: usize,
    pub emitted_tool_calls: bool,
}

impl StreamingOutputParser {
    const THINK_OPEN: &'static str = "<think>";
    const THINK_CLOSE: &'static str = "</think>";
    const TOOL_OPEN: &'static str = "<tool_call>";
    const TOOL_CLOSE: &'static str = "</tool_call>";

    pub fn new(tools_enabled: bool) -> Self {
        Self {
            buf: String::new(),
            mode: ParseMode::Normal,
            tools_enabled,
            trim_leading_nl: false,
            tool_call_index: 0,
            emitted_tool_calls: false,
        }
    }

    /// 计算字符串尾部与候选标签前缀重合的最长字节数，避免半截标签提前刷出。
    fn trailing_tag_prefix_len(s: &str, tags: &[&str]) -> usize {
        let mut best = 0usize;
        for tag in tags {
            let max_len = (tag.len() - 1).min(s.len());
            for len in (best + 1..=max_len).rev() {
                if s.is_char_boundary(s.len() - len)
                    && tag.starts_with(&s[s.len() - len..])
                {
                    best = len;
                    break;
                }
            }
        }
        best
    }

    fn drain_leading_newlines(&mut self) -> bool {
        if !self.trim_leading_nl {
            return false;
        }
        let trimmed = self.buf.trim_start_matches(['\r', '\n']);
        if trimmed.is_empty() {
            self.buf.clear();
            return true;
        }
        let drop_n = self.buf.len() - trimmed.len();
        if drop_n > 0 {
            self.buf.drain(..drop_n);
        }
        self.trim_leading_nl = false;
        false
    }

    pub fn push(&mut self, piece: &str) -> Vec<StreamDelta> {
        self.buf.push_str(piece);
        let mut out = Vec::new();
        loop {
            match self.mode {
                ParseMode::Normal => {
                    if self.drain_leading_newlines() {
                        break;
                    }
                    let think_pos = self.buf.find(Self::THINK_OPEN);
                    let tool_pos = if self.tools_enabled {
                        self.buf.find(Self::TOOL_OPEN)
                    } else {
                        None
                    };
                    match (think_pos, tool_pos) {
                        (Some(tp), Some(lp)) if lp < tp => {
                            if lp > 0 {
                                out.push(StreamDelta::Content(self.buf[..lp].to_string()));
                            }
                            self.buf.drain(..lp + Self::TOOL_OPEN.len());
                            self.mode = ParseMode::ToolCall;
                        }
                        (Some(tp), _) => {
                            if tp > 0 {
                                out.push(StreamDelta::Content(self.buf[..tp].to_string()));
                            }
                            self.buf.drain(..tp + Self::THINK_OPEN.len());
                            self.mode = ParseMode::Thinking;
                            self.trim_leading_nl = true;
                        }
                        (None, Some(lp)) => {
                            if lp > 0 {
                                out.push(StreamDelta::Content(self.buf[..lp].to_string()));
                            }
                            self.buf.drain(..lp + Self::TOOL_OPEN.len());
                            self.mode = ParseMode::ToolCall;
                        }
                        (None, None) => {
                            let tags: &[&str] = if self.tools_enabled {
                                &[Self::THINK_OPEN, Self::TOOL_OPEN]
                            } else {
                                &[Self::THINK_OPEN]
                            };
                            let keep = Self::trailing_tag_prefix_len(&self.buf, tags);
                            let emit_len = self.buf.len() - keep;
                            if emit_len > 0 {
                                out.push(StreamDelta::Content(self.buf[..emit_len].to_string()));
                                self.buf.drain(..emit_len);
                            }
                            break;
                        }
                    }
                }
                ParseMode::Thinking => {
                    if self.drain_leading_newlines() {
                        break;
                    }
                    if let Some(end) = self.buf.find(Self::THINK_CLOSE) {
                        let before = self.buf[..end].trim_end_matches(['\r', '\n']);
                        if !before.is_empty() {
                            out.push(StreamDelta::Reasoning(before.to_string()));
                        }
                        self.buf.drain(..end + Self::THINK_CLOSE.len());
                        self.mode = ParseMode::Normal;
                        self.trim_leading_nl = true;
                    } else {
                        let keep = Self::trailing_tag_prefix_len(&self.buf, &[Self::THINK_CLOSE]);
                        let emit_len = self.buf.len() - keep;
                        if emit_len > 0 {
                            out.push(StreamDelta::Reasoning(self.buf[..emit_len].to_string()));
                            self.buf.drain(..emit_len);
                        }
                        break;
                    }
                }
                ParseMode::ToolCall => {
                    if let Some(end) = self.buf.find(Self::TOOL_CLOSE) {
                        let raw_json = self.buf[..end].to_string();
                        self.buf.drain(..end + Self::TOOL_CLOSE.len());
                        self.mode = ParseMode::Normal;
                        if let Some(call) = parse_single_tool_call(&raw_json, self.tool_call_index) {
                            out.push(StreamDelta::ToolCall {
                                index: self.tool_call_index,
                                call,
                            });
                            self.tool_call_index += 1;
                            self.emitted_tool_calls = true;
                        } else {
                            out.push(StreamDelta::Content(format!(
                                "{}{raw_json}{}",
                                Self::TOOL_OPEN,
                                Self::TOOL_CLOSE
                            )));
                        }
                    } else {
                        break;
                    }
                }
            }
        }
        out
    }

    pub fn flush(&mut self) -> Vec<StreamDelta> {
        let mut out = Vec::new();
        if !self.buf.is_empty() {
            match self.mode {
                ParseMode::Thinking => {
                    let s = self.buf.trim_end_matches(['\r', '\n']);
                    if !s.is_empty() {
                        out.push(StreamDelta::Reasoning(s.to_string()));
                    }
                }
                ParseMode::ToolCall => {
                    out.push(StreamDelta::Content(format!("{}{}", Self::TOOL_OPEN, self.buf)));
                }
                ParseMode::Normal => {
                    out.push(StreamDelta::Content(std::mem::take(&mut self.buf)));
                }
            }
            self.buf.clear();
            self.mode = ParseMode::Normal;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_qwen_tool_calls() {
        let raw = "Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Shanghai\"}}\n</tool_call>";
        let (content, calls) = parse_qwen_tool_calls(raw);
        assert_eq!(content, "Let me check.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert_eq!(calls[0]["function"]["arguments"], "{\"city\":\"Shanghai\"}");
    }

    #[test]
    fn test_extract_reasoning_content() {
        let raw = "<think>\nFirst analyze A.\nThen check B.\n</think>\n\nFinal answer!";
        let (rc, content) = extract_reasoning_content(raw);
        assert_eq!(rc.as_deref(), Some("First analyze A.\nThen check B."));
        assert_eq!(content, "Final answer!");

        let (rc2, content2) = extract_reasoning_content("Plain reply");
        assert_eq!(rc2, None);
        assert_eq!(content2, "Plain reply");
    }

    #[test]
    fn test_streaming_output_parser_reasoning_and_tool_calls() {
        let mut p = StreamingOutputParser::new(true);
        let mut deltas = Vec::new();
        for tok in [
            "<thi",
            "nk>\nStep 1: ",
            "need temp.\n</th",
            "ink>\n\nChecking ",
            "<tool",
            "_call>\n{\"name\":\"calc\",",
            "\"arguments\":{\"x\":42}}\n</tool_",
            "call>",
            " done.",
        ] {
            deltas.extend(p.push(tok));
        }
        deltas.extend(p.flush());
        assert!(p.emitted_tool_calls);
        let reasoning: String = deltas
            .iter()
            .filter_map(|d| match d {
                StreamDelta::Reasoning(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning.trim(), "Step 1: need temp.");
        let text: String = deltas
            .iter()
            .filter_map(|d| match d {
                StreamDelta::Content(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text, "Checking  done.");
        let tools: Vec<_> = deltas
            .iter()
            .filter_map(|d| match d {
                StreamDelta::ToolCall { index, call } => Some((*index, call)),
                _ => None,
            })
            .collect();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].0, 0);
        assert_eq!(tools[0].1["function"]["name"], "calc");
        assert_eq!(tools[0].1["function"]["arguments"], "{\"x\":42}");
    }
}
