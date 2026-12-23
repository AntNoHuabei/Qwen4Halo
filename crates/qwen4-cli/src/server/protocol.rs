//! OpenAI Chat Completions 协议编解码：
//! - 请求结构（含 `reasoning_effort`、`thinking_budget`、`stream_options`、`tools`、`response_format`）
//! - 思考内容 (`<think>`) 拆分到标准 `reasoning_content`
//! - 工具调用 (`<tool_call>`) 解析到标准 `tool_calls`
//! - 流式 SSE 增量状态机 `StreamingOutputParser`（跨 token 无标签泄漏）

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::session::{ChatMessage, ChatToolCall, GenerationStats};

pub const MODEL_ID: &str = "qwen4-35b-a3b";
pub const SYSTEM_FINGERPRINT: &str = "qwen4halo-gfx1151-q4ultra";

static TOOL_CALL_SEQ: AtomicU64 = AtomicU64::new(1);

/// 生成跨轮次、跨重启全局唯一的 OpenAI `tool_calls[].id`，杜绝客户端（如 Chatbox / AI SDK）
/// 因不同轮次复用 `call_q4h_0` 导致工具结果错位覆盖或步骤堆积。
fn next_tool_call_id(idx: usize) -> String {
    let seq = TOOL_CALL_SEQ.fetch_add(1, Ordering::Relaxed);
    let ts_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    // 24 位以内的紧凑十六进制唯一 ID（含时间戳低 32 位 + 原子序号 + 批内索引）
    format!("call_q4h_{:08x}{:04x}_{idx}", ts_ms & 0xffff_ffff, seq & 0xffff)
}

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
    pub top_k: Option<usize>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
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
    pub reasoning_content: Option<Value>,
    #[serde(default)]
    pub reasoning: Option<Value>,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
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

/// 按 `encoding_qwen4.py::_reorder_tool_results` 规则重排每段连续 `tool` 消息，
/// 使其顺序与前一条 `assistant.tool_calls[].id` 一一对齐。
fn reorder_tool_message_indices(msgs: &[ApiMessage]) -> Vec<usize> {
    let n = msgs.len();
    let mut order = Vec::with_capacity(n);
    let mut id_pos: HashMap<String, usize> = HashMap::new();
    let mut i = 0usize;

    while i < n {
        let role = msgs[i].role.as_str();
        if role == "assistant" {
            id_pos.clear();
            if let Some(ref tcs) = msgs[i].tool_calls {
                for (pos, tc) in tcs.iter().enumerate() {
                    if let Some(id) = tc.get("id").and_then(|v| v.as_str()) {
                        id_pos.entry(id.to_string()).or_insert(pos);
                    }
                }
            }
            order.push(i);
            i += 1;
            continue;
        }
        if role != "tool" {
            order.push(i);
            i += 1;
            continue;
        }
        let mut run: Vec<(Option<usize>, usize)> = Vec::new();
        let mut unresolved = false;
        while i < n && msgs[i].role == "tool" {
            let matched = msgs[i]
                .tool_call_id
                .as_deref()
                .and_then(|cid| id_pos.get(cid).copied());
            if matched.is_none() {
                unresolved = true;
            }
            run.push((matched, i));
            i += 1;
        }
        if !unresolved {
            run.sort_by_key(|&(pos, orig)| (pos.unwrap_or(usize::MAX), orig));
        }
        order.extend(run.into_iter().map(|(_, orig)| orig));
    }
    order
}

/// 将历史 `assistant.tool_calls` 条目解析为结构化 `ChatToolCall`。
fn parse_history_tool_call(tc: &Value) -> Option<ChatToolCall> {
    let func = tc.get("function").unwrap_or(tc);
    let name = func.get("name").and_then(|v| v.as_str())?.trim();
    if name.is_empty() {
        return None;
    }
    let arguments = match func.get("arguments") {
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                json!({})
            } else {
                serde_json::from_str(trimmed).unwrap_or_else(|_| json!({}))
            }
        }
        Some(Value::Null) | None => json!({}),
        Some(other) => other.clone(),
    };
    Some(ChatToolCall {
        name: name.to_string(),
        arguments,
    })
}

fn extract_reasoning_text(val: Option<&Value>) -> Option<String> {
    let v = val?;
    let s = match v {
        Value::Null => return None,
        Value::String(s) => s.clone(),
        Value::Array(items) => {
            let mut buf = String::new();
            for item in items {
                match item {
                    Value::String(t) => buf.push_str(t),
                    Value::Object(map) => {
                        if let Some(t) = map.get("text").and_then(|x| x.as_str()) {
                            buf.push_str(t);
                        }
                    }
                    other => buf.push_str(&serde_json::to_string(other).unwrap_or_default()),
                }
            }
            buf
        }
        other => serde_json::to_string(other).unwrap_or_default(),
    };
    let trimmed = s.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// 将 OpenAI 消息数组转换为引擎内部 `ChatMessage`（严格对齐官方 `encoding_qwen4.py`）：
/// - `developer` 归并为 `system`
/// - `role="tool"` 原生保留 `tool` 角色并按 `tool_call_id` 与前条 `assistant.tool_calls` 对齐重排
/// - 历史 `assistant.tool_calls` 与 `reasoning_content` 结构化保留，交由 `chatml.rs` 段式防注入编码
/// - `tools` 作为 `system.tool_declarations` 独立传递（每个 Schema 均以 `allow_special=false` 编码）
pub fn convert_api_messages(req: &ChatCompletionRequest) -> Vec<ChatMessage> {
    let tools_disabled = matches!(req.tool_choice.as_ref(), Some(Value::String(s)) if s == "none");
    let tool_declarations: Vec<String> = if !tools_disabled {
        req.tools
            .as_deref()
            .unwrap_or(&[])
            .iter()
            .filter_map(|t| {
                let normalized = if t.get("type").and_then(|v| v.as_str()) == Some("function")
                    && t.get("function").is_some()
                {
                    t.clone()
                } else if let Some(f) = t.get("function") {
                    json!({"type": "function", "function": f})
                } else {
                    json!({"type": "function", "function": t})
                };
                serde_json::to_string(&normalized).ok()
            })
            .collect()
    } else {
        Vec::new()
    };

    let response_format_suffix = build_response_format_suffix(req.response_format.as_ref());
    let order = reorder_tool_message_indices(&req.messages);

    let mut messages: Vec<ChatMessage> = order
        .into_iter()
        .map(|idx| {
            let m = &req.messages[idx];
            let role = if m.role == "developer" {
                "system".to_string()
            } else {
                m.role.clone()
            };
            let (content, images) = extract_message_parts(&m.content);
            if role == "tool" {
                return ChatMessage {
                    role,
                    content: content.trim_end_matches('\n').to_string(),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_declarations: Vec::new(),
                    images,
                };
            }
            let reasoning_content = if role == "assistant" {
                extract_reasoning_text(m.reasoning_content.as_ref().or(m.reasoning.as_ref()))
            } else {
                None
            };
            let tool_calls = if role == "assistant" {
                m.tool_calls
                    .as_deref()
                    .unwrap_or(&[])
                    .iter()
                    .filter_map(parse_history_tool_call)
                    .collect()
            } else {
                Vec::new()
            };
            ChatMessage {
                role,
                content,
                reasoning_content,
                tool_calls,
                tool_declarations: Vec::new(),
                images,
            }
        })
        .collect();

    if !tool_declarations.is_empty() || !response_format_suffix.is_empty() {
        if let Some(first) = messages.first_mut()
            && first.role == "system"
        {
            first.content.push_str(&response_format_suffix);
            first.tool_declarations = tool_declarations;
        } else {
            messages.insert(
                0,
                ChatMessage {
                    role: "system".to_string(),
                    content: response_format_suffix.trim_start().to_string(),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_declarations,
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

/// 从字符串、OpenAI 多模态 content 数组或结构化 JSON 中提取文本与图片 URI（不静默丢弃结构化工具结果）。
fn extract_message_parts(val: &Value) -> (String, Vec<String>) {
    match val {
        Value::Null => (String::new(), Vec::new()),
        Value::String(s) => (s.clone(), Vec::new()),
        Value::Array(items) => {
            let mut text = String::new();
            let mut images = Vec::new();
            for item in items {
                match item {
                    Value::String(s) => {
                        if !text.is_empty() {
                            text.push('\n');
                        }
                        text.push_str(s);
                    }
                    Value::Object(map) => match map.get("type").and_then(|v| v.as_str()) {
                        Some("text") => {
                            if let Some(txt) = map.get("text").and_then(|v| v.as_str()) {
                                if !text.is_empty() {
                                    text.push('\n');
                                }
                                text.push_str(txt);
                            }
                        }
                        Some("image_url") => {
                            if let Some(url) = map
                                .get("image_url")
                                .and_then(|u| u.get("url").or(Some(u)))
                                .and_then(|v| v.as_str())
                            {
                                images.push(url.to_string());
                            }
                        }
                        _ => {
                            if let Ok(s) = serde_json::to_string(item) {
                                if !text.is_empty() {
                                    text.push('\n');
                                }
                                text.push_str(&s);
                            }
                        }
                    },
                    other => {
                        if let Ok(s) = serde_json::to_string(other) {
                            if !text.is_empty() {
                                text.push('\n');
                            }
                            text.push_str(&s);
                        }
                    }
                }
            }
            (text, images)
        }
        other => (serde_json::to_string(other).unwrap_or_default(), Vec::new()),
    }
}

/// 生成 `response_format` JSON Schema 约束后缀。
fn build_response_format_suffix(response_format: Option<&Value>) -> String {
    let mut aug = String::new();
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
/// 当 `prefilled_think == true` 时（Qwen4 官方生成前缀已包含 `<think>`），首段至 `</think>` 自动归入 `reasoning_content`。
pub fn extract_reasoning_content(text: &str, prefilled_think: bool) -> (Option<String>, String) {
    let normalized;
    let mut rest = if prefilled_think && !text.starts_with("<think>") {
        normalized = format!("<think>{text}");
        normalized.as_str()
    } else {
        text
    };
    let mut reasoning = String::new();
    let mut content = String::new();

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

/// 从输出文本中提取所有 `<tool_call>...</tool_call>` 块为标准 OpenAI `tool_calls` 数组。
/// 同时支持 Qwen4 官方 XML 格式（`<function=name><parameter=k>v</parameter></function>`）
/// 与兼容 JSON 格式（`{"name": ..., "arguments": ...}`）。
pub fn parse_qwen_tool_calls(text: &str, tools: Option<&[Value]>) -> (String, Vec<Value>) {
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
        if let Some(call_val) = parse_single_tool_call(&after[..end], idx, tools) {
            calls.push(call_val);
            idx += 1;
        }
        rest = &after[end + "</tool_call>".len()..];
    }
    remaining.push_str(rest);
    (remaining.trim().to_string(), calls)
}

/// 依据工具的 JSON Schema 推断参数期望类型（对齐官方 `qwen4_detector.py::_schema_type`）。
fn schema_type(schema: Option<&Value>) -> Option<&'static str> {
    let map = schema?.as_object()?;
    if let Some(Value::String(s)) = map.get("type") {
        return match s.to_ascii_lowercase().as_str() {
            "string" => Some("string"),
            "integer" => Some("integer"),
            "number" => Some("number"),
            "boolean" => Some("boolean"),
            "object" => Some("object"),
            "array" => Some("array"),
            "null" => Some("null"),
            _ => None,
        };
    }
    if let Some(Value::Array(arr)) = map.get("type") {
        for item in arr {
            if let Some(s) = item.as_str()
                && !s.eq_ignore_ascii_case("null")
            {
                return match s.to_ascii_lowercase().as_str() {
                    "string" => Some("string"),
                    "integer" => Some("integer"),
                    "number" => Some("number"),
                    "boolean" => Some("boolean"),
                    "object" => Some("object"),
                    "array" => Some("array"),
                    _ => None,
                };
            }
        }
        return Some("null");
    }
    for union_key in ["anyOf", "oneOf"] {
        if let Some(Value::Array(choices)) = map.get(union_key) {
            for c in choices {
                if let Some(t) = schema_type(Some(c))
                    && t != "null"
                {
                    return Some(t);
                }
            }
        }
    }
    if map.contains_key("properties") {
        return Some("object");
    }
    if map.contains_key("items") {
        return Some("array");
    }
    None
}

/// 按参数 Schema 解码 XML `<parameter>` 字符串值（对齐官方 `qwen4_detector.py::_decode_value`）。
fn decode_xml_param_value(raw: &str, schema: Option<&Value>) -> Value {
    let kind = schema_type(schema);
    if kind == Some("string") {
        return Value::String(raw.to_string());
    }
    let Ok(parsed) = serde_json::from_str::<Value>(raw) else {
        return Value::String(raw.to_string());
    };
    match kind {
        Some("integer") => match &parsed {
            Value::Number(n) if n.is_i64() || n.is_u64() => parsed,
            Value::Number(n) if n.as_f64().is_some_and(|f| f.fract() == 0.0) => {
                json!(n.as_f64().unwrap() as i64)
            }
            _ => Value::String(raw.to_string()),
        },
        Some("number") => {
            if parsed.is_number() {
                parsed
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("boolean") => {
            if parsed.is_boolean() {
                parsed
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("object") => {
            if parsed.is_object() {
                parsed
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("array") => {
            if parsed.is_array() {
                parsed
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("null") => {
            if parsed.is_null() {
                Value::Null
            } else {
                Value::String(raw.to_string())
            }
        }
        _ => parsed,
    }
}

fn lookup_tool_properties<'a>(
    func_name: &str,
    tools: Option<&'a [Value]>,
) -> Option<&'a serde_json::Map<String, Value>> {
    let ts = tools?;
    for t in ts {
        let f = t.get("function").unwrap_or(t);
        if f.get("name").and_then(|v| v.as_str()) == Some(func_name) {
            return f
                .get("parameters")
                .and_then(|p| p.get("properties"))
                .and_then(|p| p.as_object());
        }
    }
    None
}

/// 解析单个 `<tool_call>` 内部内容：优先解析 Qwen4 原生 XML (`<function=...>`)，回退兼容 JSON。
fn parse_single_tool_call(raw: &str, idx: usize, tools: Option<&[Value]>) -> Option<Value> {
    let normalized = raw.replace("\r\n", "\n");
    let trimmed = normalized.trim();

    // 1. Qwen4 官方 XML 格式：<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>
    if let Some(fn_start) = trimmed.find("<function=") {
        let after_eq = &trimmed[fn_start + "<function=".len()..];
        let gt = after_eq.find('>')?;
        let name = after_eq[..gt].trim();
        if name.is_empty() {
            return None;
        }
        let after_open = &after_eq[gt + 1..];
        let body = match after_open.rfind("</function>") {
            Some(end) => &after_open[..end],
            None => after_open,
        };
        let props = lookup_tool_properties(name, tools);
        let mut args_map = serde_json::Map::new();
        let mut rest = body;
        while let Some(p_start) = rest.find("<parameter=") {
            let after_peq = &rest[p_start + "<parameter=".len()..];
            let Some(pgt) = after_peq.find('>') else {
                break;
            };
            let key = after_peq[..pgt].trim();
            let val_part = &after_peq[pgt + 1..];
            let Some(p_end) = val_part.find("</parameter>") else {
                break;
            };
            // 剥离 `<parameter=k>\n` 后紧跟的单个换行与 `\n</parameter>` 前的单个换行（保留值内原有空白）
            let mut val_raw = &val_part[..p_end];
            if let Some(stripped) = val_raw.strip_prefix('\n') {
                val_raw = stripped;
            }
            if let Some(stripped) = val_raw.strip_suffix('\n') {
                val_raw = stripped;
            }
            let prop_schema = props.and_then(|m| m.get(key));
            args_map.insert(key.to_string(), decode_xml_param_value(val_raw, prop_schema));
            rest = &val_part[p_end + "</parameter>".len()..];
        }
        let args_str = serde_json::to_string(&Value::Object(args_map)).unwrap_or_else(|_| "{}".into());
        return Some(json!({
            "id": next_tool_call_id(idx),
            "type": "function",
            "function": {
                "name": name,
                "arguments": args_str
            }
        }));
    }

    // 2. 兼容 Hermes JSON 格式：{"name": "...", "arguments": {...}}
    let val = serde_json::from_str::<Value>(trimmed).ok()?;
    let name = val.get("name").and_then(|v| v.as_str())?;
    let args_str = match val.get("arguments") {
        Some(Value::String(s)) => s.clone(),
        Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".into()),
        None => "{}".into(),
    };
    Some(json!({
        "id": next_tool_call_id(idx),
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
pub struct StreamingOutputParser<'a> {
    buf: String,
    mode: ParseMode,
    tools_enabled: bool,
    tools: Option<&'a [Value]>,
    trim_leading_nl: bool,
    pub tool_call_index: usize,
    pub emitted_tool_calls: bool,
}

impl<'a> StreamingOutputParser<'a> {
    const THINK_OPEN: &'static str = "<think>";
    const THINK_CLOSE: &'static str = "</think>";
    const TOOL_OPEN: &'static str = "<tool_call>";
    const TOOL_CLOSE: &'static str = "</tool_call>";

    pub fn new(tools_enabled: bool, tools: Option<&'a [Value]>, start_in_thinking: bool) -> Self {
        Self {
            buf: String::new(),
            mode: if start_in_thinking {
                ParseMode::Thinking
            } else {
                ParseMode::Normal
            },
            tools_enabled,
            tools,
            trim_leading_nl: start_in_thinking,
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
                        self.trim_leading_nl = true;
                        if let Some(call) =
                            parse_single_tool_call(&raw_json, self.tool_call_index, self.tools)
                        {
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
                    // 容错恢复：若模型已输出完整 `</function>` 但漏掉末尾 `</tool_call>`（或后续跑偏），
                    // 优先提取已闭合的工具调用，避免把原始 `<tool_call>` XML 泄漏到客户端正文。
                    let recovered = self.buf.find("</function>").and_then(|end| {
                        let candidate = &self.buf[..end + "</function>".len()];
                        parse_single_tool_call(candidate, self.tool_call_index, self.tools)
                    });
                    if let Some(call) = recovered {
                        out.push(StreamDelta::ToolCall {
                            index: self.tool_call_index,
                            call,
                        });
                        self.tool_call_index += 1;
                        self.emitted_tool_calls = true;
                    } else if !self.emitted_tool_calls {
                        // 若未形成合法工具调用且此前尚未发出任何 tool_call，则按原样回退文本。
                        out.push(StreamDelta::Content(format!("{}{}", Self::TOOL_OPEN, self.buf)));
                    }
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
    fn test_parse_qwen_tool_calls_xml_and_json() {
        // 1. Qwen4 native XML format (with JSON-Schema string preservation + int/bool decoding)
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "list_files",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "depth": {"type": "integer"},
                        "recursive": {"type": "boolean"}
                    }
                }
            }
        })];
        let raw_xml = "我先看一下项目的结构。<tool_call>\n<function=list_files>\n<parameter=path>\nD:/code/Qwen4Halo\n</parameter>\n<parameter=depth>\n2\n</parameter>\n<parameter=recursive>\ntrue\n</parameter>\n</function>\n</tool_call>";
        let (content, calls) = parse_qwen_tool_calls(raw_xml, Some(&tools));
        assert_eq!(content, "我先看一下项目的结构。");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "list_files");
        let parsed_args: Value =
            serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(parsed_args["path"], "D:/code/Qwen4Halo");
        assert_eq!(parsed_args["depth"], 2);
        assert_eq!(parsed_args["recursive"], true);

        // 2. Fallback Hermes JSON format
        let raw_json = "Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Shanghai\"}}\n</tool_call>";
        let (c2, calls2) = parse_qwen_tool_calls(raw_json, None);
        assert_eq!(c2, "Let me check.");
        assert_eq!(calls2.len(), 1);
        assert_eq!(calls2[0]["function"]["name"], "get_weather");
        assert_eq!(calls2[0]["function"]["arguments"], "{\"city\":\"Shanghai\"}");
    }

    #[test]
    fn test_extract_reasoning_content() {
        let raw = "<think>\nFirst analyze A.\nThen check B.\n</think>\n\nFinal answer!";
        let (rc, content) = extract_reasoning_content(raw, false);
        assert_eq!(rc.as_deref(), Some("First analyze A.\nThen check B."));
        assert_eq!(content, "Final answer!");

        let (rc_pre, c_pre) = extract_reasoning_content("Prefilled reasoning</think>Answer!", true);
        assert_eq!(rc_pre.as_deref(), Some("Prefilled reasoning"));
        assert_eq!(c_pre, "Answer!");

        let (rc2, content2) = extract_reasoning_content("Plain reply", false);
        assert_eq!(rc2, None);
        assert_eq!(content2, "Plain reply");
    }

    #[test]
    fn test_streaming_output_parser_reasoning_and_tool_calls() {
        let mut p = StreamingOutputParser::new(true, None, false);
        let mut deltas = Vec::new();
        for tok in [
            "<thi",
            "nk>\nStep 1: ",
            "need temp.\n</th",
            "ink>\n\nChecking ",
            "<tool",
            "_call>\n<function=list_files>\n<parameter=path>\nD:/code/Qwen4Halo\n</parameter>\n</function>\n</tool_",
            "call>\n<tool_call>\n<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n</function>\n</tool_call>",
            " done.",
        ] {
            deltas.extend(p.push(tok));
        }
        deltas.extend(p.flush());
        assert!(p.emitted_tool_calls);

        // 验证漏写 `</tool_call>` 但 `</function>` 已闭合时的容错提取（防止原始 XML 泄漏到正文）
        let mut p2 = StreamingOutputParser::new(true, None, false);
        let mut d2 = p2.push(
            "<tool_call>\n<function=read_file>\n<parameter=path>\nconfig.rs\n</parameter>\n</function>\n-stray-tail>",
        );
        d2.extend(p2.flush());
        assert!(p2.emitted_tool_calls);
        let calls2: Vec<&Value> = d2
            .iter()
            .filter_map(|d| match d {
                StreamDelta::ToolCall { call, .. } => Some(call),
                _ => None,
            })
            .collect();
        assert_eq!(calls2.len(), 1);
        assert_eq!(calls2[0]["function"]["name"], "read_file");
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
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0].0, 0);
        assert_eq!(tools[1].0, 1);
        assert_ne!(tools[0].1["id"], tools[1].1["id"]);
        assert_eq!(tools[0].1["function"]["name"], "list_files");
        assert_eq!(tools[1].1["function"]["name"], "read_file");
        assert_eq!(
            tools[0].1["function"]["arguments"],
            "{\"path\":\"D:/code/Qwen4Halo\"}"
        );
    }

    #[test]
    fn test_tool_call_ids_unique_across_turns_and_tool_reordering() {
        let (_, c1) = parse_qwen_tool_calls(
            "<tool_call>\n<function=a>\n</function>\n</tool_call>",
            None,
        );
        let (_, c2) = parse_qwen_tool_calls(
            "<tool_call>\n<function=a>\n</function>\n</tool_call>",
            None,
        );
        assert_ne!(
            c1[0]["id"], c2[0]["id"],
            "Separate turns must NEVER collide on tool_call id!"
        );

        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "messages": [
                {"role": "user", "content": "check two files"},
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [
                        {"id": "call_first", "type": "function", "function": {"name": "f1", "arguments": "{}"}},
                        {"id": "call_second", "type": "function", "function": {"name": "f2", "arguments": "{}"}}
                    ]
                },
                {"role": "tool", "tool_call_id": "call_second", "content": {"res": 2}},
                {"role": "tool", "tool_call_id": "call_first", "content": "res1"}
            ]
        }))
        .unwrap();
        let converted = convert_api_messages(&req);
        assert_eq!(converted[2].role, "tool");
        assert_eq!(converted[2].content, "res1");
        assert_eq!(converted[3].role, "tool");
        assert_eq!(converted[3].content, "{\"res\":2}");
    }
}
