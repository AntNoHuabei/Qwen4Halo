use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Result;
use qwen4_npu::NpuAsrEngine;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::session::{ChatMessage, ChatSession, GenerationParams, GenerationStats};

pub const MODEL_ID: &str = "qwen4-35b-a3b";
const SYSTEM_FINGERPRINT: &str = "qwen4halo-gfx1151-q4ultra";
const CONSOLE_HTML: &str = include_str!("console_ui.html");

#[derive(Debug, Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ApiMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    stop: Option<StopParam>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    thinking_budget: Option<usize>,
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    response_format: Option<Value>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum StopParam {
    Single(String),
    Multiple(Vec<String>),
}

#[derive(Debug, Deserialize)]
struct ApiMessage {
    role: String,
    #[serde(default)]
    content: Value,
    #[serde(default)]
    tool_calls: Option<Vec<Value>>,
}

#[derive(Serialize)]
struct SseChunk<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    system_fingerprint: &'static str,
    choices: Vec<SseChoice<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    timings: Option<Value>,
}

fn build_usage_json(stats: &GenerationStats, reasoning_tokens: usize) -> Value {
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

fn build_timings_json(stats: &GenerationStats) -> Value {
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

#[derive(Serialize)]
struct SseChoice<'a> {
    index: usize,
    delta: Value,
    finish_reason: Option<&'a str>,
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Extract text and image URLs/paths from either a plain JSON string or OpenAI multimodal content array.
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

fn write_html_response(stream: &mut TcpStream, html: &str) -> Result<()> {
    let resp = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: text/html; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n\
         {html}",
        html.len()
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()?;
    Ok(())
}

/// Build Qwen4 Hermes-style tool-calling & JSON-mode system prompt suffix when requested.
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

/// Parse `<tool_call>{...}</tool_call>` blocks out of assistant output into OpenAI `tool_calls`.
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
        let raw_json = after[..end].trim();
        if let Some(call_val) = parse_single_tool_call(raw_json, idx) {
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

/// Split `<think>...</think>` blocks out of assistant output into standard OpenAI
/// `(reasoning_content, clean_content)` without leaking raw `<think>` tags.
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
            // Unclosed `<think>` (e.g. hit max_tokens during reasoning)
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

    let r = if reasoning.is_empty() {
        None
    } else {
        Some(reasoning)
    };
    (r, content.trim_start_matches(['\r', '\n']).to_string())
}

#[derive(Debug, PartialEq)]
enum StreamDelta {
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

/// Incremental SSE parser that splits `<think>...</think>` into OpenAI `delta.reasoning_content`,
/// `<tool_call>...</tool_call>` into OpenAI `delta.tool_calls`, and normal text into `delta.content`
/// with zero tag leakage across arbitrary BPE token boundaries.
struct StreamingOutputParser {
    buf: String,
    mode: ParseMode,
    tools_enabled: bool,
    trim_leading_nl: bool,
    tool_call_index: usize,
    emitted_tool_calls: bool,
}

impl StreamingOutputParser {
    const THINK_OPEN: &'static str = "<think>";
    const THINK_CLOSE: &'static str = "</think>";
    const TOOL_OPEN: &'static str = "<tool_call>";
    const TOOL_CLOSE: &'static str = "</tool_call>";

    fn new(tools_enabled: bool) -> Self {
        Self {
            buf: String::new(),
            mode: ParseMode::Normal,
            tools_enabled,
            trim_leading_nl: false,
            tool_call_index: 0,
            emitted_tool_calls: false,
        }
    }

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

    fn push(&mut self, piece: &str) -> Vec<StreamDelta> {
        self.buf.push_str(piece);
        let mut out = Vec::new();
        loop {
            match self.mode {
                ParseMode::Normal => {
                    if self.trim_leading_nl {
                        let trimmed = self.buf.trim_start_matches(['\r', '\n']);
                        if trimmed.is_empty() {
                            self.buf.clear();
                            break;
                        }
                        let drop_n = self.buf.len() - trimmed.len();
                        if drop_n > 0 {
                            self.buf.drain(..drop_n);
                        }
                        self.trim_leading_nl = false;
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
                            let keep = if self.tools_enabled {
                                Self::trailing_tag_prefix_len(
                                    &self.buf,
                                    &[Self::THINK_OPEN, Self::TOOL_OPEN],
                                )
                            } else {
                                Self::trailing_tag_prefix_len(&self.buf, &[Self::THINK_OPEN])
                            };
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
                    if self.trim_leading_nl {
                        let trimmed = self.buf.trim_start_matches(['\r', '\n']);
                        if trimmed.is_empty() {
                            self.buf.clear();
                            break;
                        }
                        let drop_n = self.buf.len() - trimmed.len();
                        if drop_n > 0 {
                            self.buf.drain(..drop_n);
                        }
                        self.trim_leading_nl = false;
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
                        let keep =
                            Self::trailing_tag_prefix_len(&self.buf, &[Self::THINK_CLOSE]);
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

    fn flush(&mut self) -> Vec<StreamDelta> {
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

fn write_json_response(stream: &mut TcpStream, status: &str, body: &Value) -> Result<()> {
    let payload = serde_json::to_string(body)?;
    let resp = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n\
         {payload}",
        payload.len()
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()?;
    Ok(())
}

fn write_cors_preflight(stream: &mut TcpStream) -> Result<()> {
    let resp = "HTTP/1.1 204 No Content\r\n\
                Access-Control-Allow-Origin: *\r\n\
                Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
                Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
                Content-Length: 0\r\n\
                Connection: close\r\n\r\n";
    stream.write_all(resp.as_bytes())?;
    stream.flush()?;
    Ok(())
}

struct HttpRequest {
    method: String,
    path: String,
    query: String,
    content_type: String,
    body: Vec<u8>,
}

fn read_http_request(stream: &mut TcpStream) -> Result<Option<HttpRequest>> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    let n = reader.read_line(&mut request_line)?;
    if n == 0 {
        return Ok(None);
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let raw_path = parts.next().unwrap_or("/");
    let (path_part, query_part) = raw_path.split_once('?').unwrap_or((raw_path, ""));
    let path = path_part.to_string();
    let query = query_part.to_string();

    let mut content_length = 0usize;
    let mut content_type = String::new();
    loop {
        let mut line = String::new();
        let read = reader.read_line(&mut line)?;
        if read == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            } else if k.trim().eq_ignore_ascii_case("content-type") {
                content_type = v.trim().to_string();
            }
        }
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }

    Ok(Some(HttpRequest {
        method,
        path,
        query,
        content_type,
        body,
    }))
}

fn query_param(query: &str, key: &str) -> Option<String> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == key
            && !v.is_empty()
        {
            return Some(v.to_string());
        }
    }
    None
}

/// Extract audio file bytes and optional `language` field from OpenAI `multipart/form-data`
/// or raw `audio/wav` POST body for `/v1/audio/transcriptions`.
fn extract_audio_upload(content_type: &str, body: &[u8]) -> (Vec<u8>, Option<String>) {
    let lower = content_type.to_ascii_lowercase();
    if let Some(pos) = lower.find("boundary=") {
        let raw_b = content_type[pos + 9..]
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .trim_matches('"');
        let delim = format!("--{raw_b}").into_bytes();
        let mut audio = Vec::new();
        let mut lang = None;
        let mut i = 0usize;
        while let Some(rel) = find_bytes(&body[i..], &delim) {
            let start = i + rel + delim.len();
            if start + 2 <= body.len() && &body[start..start + 2] == b"--" {
                break;
            }
            let part_start = if start + 2 <= body.len() && &body[start..start + 2] == b"\r\n" {
                start + 2
            } else {
                start
            };
            let next_delim = find_bytes(&body[part_start..], &delim)
                .map(|r| part_start + r)
                .unwrap_or(body.len());
            let part = &body[part_start..next_delim];
            if let Some(hdr_end) = find_bytes(part, b"\r\n\r\n") {
                let hdr = String::from_utf8_lossy(&part[..hdr_end]);
                let mut payload = &part[hdr_end + 4..];
                if payload.ends_with(b"\r\n") {
                    payload = &payload[..payload.len() - 2];
                }
                if hdr.contains("name=\"file\"") {
                    audio = payload.to_vec();
                } else if hdr.contains("name=\"language\"") {
                    let s = String::from_utf8_lossy(payload).trim().to_string();
                    if !s.is_empty() {
                        lang = Some(s);
                    }
                }
            }
            i = next_delim;
        }
        return (audio, lang);
    }
    (body.to_vec(), None)
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn handle_client(
    mut stream: TcpStream,
    session: &mut ChatSession,
    asr: Option<&NpuAsrEngine>,
    default_mtp: bool,
    default_mtp_steps: usize,
    default_thinking: bool,
) -> Result<()> {
    let Some(req) = read_http_request(&mut stream)? else {
        return Ok(());
    };

    if req.method == "OPTIONS" {
        return write_cors_preflight(&mut stream);
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") | ("GET", "/index.html") => write_html_response(&mut stream, CONSOLE_HTML),
        ("GET", "/health") => {
            let has_mtp = session.model.mtp.is_some();
            let cached = session.cached_len();
            write_json_response(
                &mut stream,
                "200 OK",
                &json!({
                    "status": "ok",
                    "model": MODEL_ID,
                    "mtp_available": has_mtp,
                    "mtp_enabled": default_mtp && has_mtp,
                    "mtp_steps": default_mtp_steps,
                    "mtp_mode": match default_mtp_steps {
                        0 => "adaptive",
                        1 => "fixed_k1",
                        _ => "fixed_k2",
                    },
                    "cached_prefix_tokens": cached,
                    "checkpoint_count": session.checkpoints.len(),
                    "checkpoint_bytes": session.checkpoints.total_bytes(),
                    "asr_available": asr.is_some(),
                    "asr_provider": asr.map(|a| a.provider.as_str()).unwrap_or("disabled")
                }),
            )
        }
        ("POST", "/v1/audio/transcriptions") => {
            let Some(asr_engine) = asr else {
                return write_json_response(
                    &mut stream,
                    "503 Service Unavailable",
                    &json!({"error": {"message": "ASR engine not loaded (pass --asr-dir <SenseVoice dir>)", "type": "service_unavailable"}}),
                );
            };
            let (audio_bytes, mut language) = extract_audio_upload(&req.content_type, &req.body);
            if language.is_none() {
                language = query_param(&req.query, "language");
            }
            if audio_bytes.is_empty() {
                return write_json_response(
                    &mut stream,
                    "400 Bad Request",
                    &json!({"error": {"message": "Empty audio payload", "type": "invalid_request_error"}}),
                );
            }
            match asr_engine.transcribe_wav(&audio_bytes, language.as_deref(), true) {
                Ok(res) => {
                    println!(
                        "[POST /v1/audio/transcriptions] {:.2}s audio (peak={:.3} rms={:.4}) -> {:.1}ms ({}) | lang={} emo={} | {:?}",
                        res.audio_duration_s,
                        res.peak,
                        res.rms,
                        res.inference_ms,
                        res.provider,
                        res.language,
                        res.emotion,
                        res.text
                    );
                    write_json_response(
                        &mut stream,
                        "200 OK",
                        &json!({
                            "text": res.text,
                            "language": res.language,
                            "emotion": res.emotion,
                            "event": res.event,
                            "duration": res.audio_duration_s,
                            "peak": res.peak,
                            "rms": res.rms,
                            "inference_ms": res.inference_ms,
                            "provider": res.provider
                        }),
                    )
                }
                Err(e) => write_json_response(
                    &mut stream,
                    "400 Bad Request",
                    &json!({"error": {"message": format!("ASR decode error: {e}"), "type": "invalid_request_error"}}),
                ),
            }
        }
        ("GET", "/v1/models") => {
            let now = unix_timestamp();
            write_json_response(
                &mut stream,
                "200 OK",
                &json!({
                    "object": "list",
                    "data": [{
                        "id": MODEL_ID,
                        "object": "model",
                        "created": now,
                        "owned_by": "qwen4halo"
                    }]
                }),
            )
        }
        ("POST", "/v1/chat/completions") => {
            let parsed: ChatCompletionRequest = match serde_json::from_slice(&req.body) {
                Ok(r) => r,
                Err(e) => {
                    return write_json_response(
                        &mut stream,
                        "400 Bad Request",
                        &json!({"error": {"message": format!("Invalid JSON: {e}"), "type": "invalid_request_error"}}),
                    );
                }
            };

            let model_name = parsed.model.unwrap_or_else(|| MODEL_ID.to_string());
            let sys_aug = build_system_augmentation(
                parsed.tools.as_deref(),
                parsed.tool_choice.as_ref(),
                parsed.response_format.as_ref(),
            );
            let mut messages: Vec<ChatMessage> = parsed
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

            let stop = match parsed.stop {
                Some(StopParam::Single(s)) => vec![s],
                Some(StopParam::Multiple(v)) => v,
                None => Vec::new(),
            };

            let enable_thinking = parsed
                .enable_thinking
                .or_else(|| {
                    parsed
                        .chat_template_kwargs
                        .as_ref()
                        .and_then(|kw| kw.get("enable_thinking"))
                        .and_then(|v| v.as_bool())
                })
                .or_else(|| {
                    parsed.reasoning_effort.as_deref().map(|e| {
                        !matches!(
                            e.trim().to_ascii_lowercase().as_str(),
                            "" | "none" | "off" | "disabled" | "false"
                        )
                    })
                })
                .unwrap_or(default_thinking);

            let effort_budget = parsed.reasoning_effort.as_deref().and_then(|e| {
                match e.trim().to_ascii_lowercase().as_str() {
                    "low" | "minimal" => Some(256usize),
                    "medium" => Some(1024usize),
                    _ => None,
                }
            });
            let thinking_budget = parsed.thinking_budget.or(effort_budget);

            let params = GenerationParams {
                max_tokens: parsed
                    .max_completion_tokens
                    .or(parsed.max_tokens)
                    .unwrap_or(512),
                temperature: parsed.temperature.unwrap_or(0.0),
                top_p: parsed.top_p.unwrap_or(0.9),
                enable_thinking,
                thinking_budget,
                use_mtp: default_mtp,
                mtp_steps: default_mtp_steps,
                stop,
            };

            let created = unix_timestamp();
            let req_id = format!("chatcmpl-q4h-{created}");
            let include_usage = parsed
                .stream_options
                .as_ref()
                .and_then(|o| o.include_usage)
                .unwrap_or(true);

            let tools_enabled = parsed
                .tools
                .as_deref()
                .is_some_and(|ts| !ts.is_empty())
                && !matches!(parsed.tool_choice.as_ref(), Some(Value::String(s)) if s == "none");

            if parsed.stream {
                let headers = "HTTP/1.1 200 OK\r\n\
                               Content-Type: text/event-stream; charset=utf-8\r\n\
                               Cache-Control: no-cache\r\n\
                               Access-Control-Allow-Origin: *\r\n\
                               Connection: close\r\n\r\n";
                stream.write_all(headers.as_bytes())?;

                // Initial role delta chunk
                let init_chunk = SseChunk {
                    id: &req_id,
                    object: "chat.completion.chunk",
                    created,
                    model: &model_name,
                    system_fingerprint: SYSTEM_FINGERPRINT,
                    choices: vec![SseChoice {
                        index: 0,
                        delta: json!({"role": "assistant"}),
                        finish_reason: None,
                    }],
                    usage: None,
                    timings: None,
                };
                writeln!(stream, "data: {}\n", serde_json::to_string(&init_chunk)?)?;
                stream.flush()?;

                let mut output_parser = StreamingOutputParser::new(tools_enabled);
                let mut reasoning_accum = String::new();
                let mut send_delta = |delta: Value| -> Result<bool> {
                    let chunk = SseChunk {
                        id: &req_id,
                        object: "chat.completion.chunk",
                        created,
                        model: &model_name,
                        system_fingerprint: SYSTEM_FINGERPRINT,
                        choices: vec![SseChoice {
                            index: 0,
                            delta,
                            finish_reason: None,
                        }],
                        usage: None,
                        timings: None,
                    };
                    if writeln!(stream, "data: {}\n", serde_json::to_string(&chunk)?).is_err()
                        || stream.flush().is_err()
                    {
                        return Ok(false);
                    }
                    Ok(true)
                };

                let (_, stats) = session.generate_messages(&messages, &params, |piece| {
                    for ev in output_parser.push(piece) {
                        let delta = match ev {
                            StreamDelta::Reasoning(r) => {
                                reasoning_accum.push_str(&r);
                                json!({"reasoning_content": r})
                            }
                            StreamDelta::Content(c) => json!({"content": c}),
                            StreamDelta::ToolCall { index, call } => json!({
                                "tool_calls": [{
                                    "index": index,
                                    "id": call["id"],
                                    "type": call["type"],
                                    "function": call["function"]
                                }]
                            }),
                        };
                        if !send_delta(delta)? {
                            return Ok(false);
                        }
                    }
                    Ok(true)
                })?;

                for ev in output_parser.flush() {
                    let delta = match ev {
                        StreamDelta::Reasoning(r) => {
                            reasoning_accum.push_str(&r);
                            json!({"reasoning_content": r})
                        }
                        StreamDelta::Content(c) => json!({"content": c}),
                        StreamDelta::ToolCall { index, call } => json!({
                            "tool_calls": [{
                                "index": index,
                                "id": call["id"],
                                "type": call["type"],
                                "function": call["function"]
                            }]
                        }),
                    };
                    let _ = send_delta(delta);
                }

                let final_reason = if output_parser.emitted_tool_calls {
                    "tool_calls"
                } else {
                    stats.finish_reason.as_str()
                };
                let done_chunk = SseChunk {
                    id: &req_id,
                    object: "chat.completion.chunk",
                    created,
                    model: &model_name,
                    system_fingerprint: SYSTEM_FINGERPRINT,
                    choices: vec![SseChoice {
                        index: 0,
                        delta: json!({}),
                        finish_reason: Some(final_reason),
                    }],
                    usage: None,
                    timings: None,
                };
                let _ = writeln!(stream, "data: {}\n", serde_json::to_string(&done_chunk)?);
                if include_usage {
                    let reasoning_tokens = if reasoning_accum.is_empty() {
                        0
                    } else {
                        session.tokenizer.encode(&reasoning_accum, false).len()
                    };
                    let usage_chunk = SseChunk {
                        id: &req_id,
                        object: "chat.completion.chunk",
                        created,
                        model: &model_name,
                        system_fingerprint: SYSTEM_FINGERPRINT,
                        choices: Vec::new(),
                        usage: Some(build_usage_json(&stats, reasoning_tokens)),
                        timings: Some(build_timings_json(&stats)),
                    };
                    let _ = writeln!(stream, "data: {}\n", serde_json::to_string(&usage_chunk)?);
                }
                let _ = writeln!(stream, "data: [DONE]\n");
                let _ = stream.flush();

                println!(
                    "[POST /v1/chat/completions stream] prompt={} (cached={}{}) prefill={:.0}ms ({:.0} tok/s) | completion={} decode={:.2} tok/s{}",
                    stats.prompt_tokens,
                    stats.cached_prefix_tokens,
                    if stats.checkpoint_restored {
                        format!(", ckpt {:.1}ms", stats.checkpoint_restore_ms)
                    } else {
                        String::new()
                    },
                    stats.prefill_s * 1e3,
                    stats.prefill_tps(),
                    stats.completion_tokens,
                    stats.decode_tps(),
                    if stats.mtp_total > 0 {
                        format!(
                            " | mtp={}/{} ({:.1}%, K1={} K2={})",
                            stats.mtp_hits,
                            stats.mtp_total,
                            stats.mtp_hits as f64 / stats.mtp_total as f64 * 100.0,
                            stats.mtp_k1_steps,
                            stats.mtp_k2_steps
                        )
                    } else {
                        String::new()
                    }
                );
                Ok(())
            } else {
                let (full_text, stats) =
                    session.generate_messages(&messages, &params, |_| Ok(true))?;
                println!(
                    "[POST /v1/chat/completions] prompt={} (cached={}{}) completion={} | decode={:.2} tok/s{}",
                    stats.prompt_tokens,
                    stats.cached_prefix_tokens,
                    if stats.checkpoint_restored {
                        format!(", ckpt {:.1}ms", stats.checkpoint_restore_ms)
                    } else {
                        String::new()
                    },
                    stats.completion_tokens,
                    stats.decode_tps(),
                    if stats.mtp_total > 0 {
                        format!(
                            " | mtp={}/{} ({:.1}%, K1={} K2={})",
                            stats.mtp_hits,
                            stats.mtp_total,
                            stats.mtp_hits as f64 / stats.mtp_total as f64 * 100.0,
                            stats.mtp_k1_steps,
                            stats.mtp_k2_steps
                        )
                    } else {
                        String::new()
                    }
                );
                let (reasoning_content, without_think) = extract_reasoning_content(&full_text);
                let reasoning_tokens = reasoning_content
                    .as_deref()
                    .map(|r| session.tokenizer.encode(r, false).len())
                    .unwrap_or(0);
                let (clean_content, tool_calls) = parse_qwen_tool_calls(&without_think);
                let has_tools = !tool_calls.is_empty();
                let finish_reason = if has_tools {
                    "tool_calls"
                } else {
                    stats.finish_reason.as_str()
                };
                let mut msg_obj = serde_json::Map::new();
                msg_obj.insert("role".into(), Value::String("assistant".into()));
                if let Some(rc) = reasoning_content {
                    msg_obj.insert("reasoning_content".into(), Value::String(rc));
                }
                if has_tools {
                    msg_obj.insert(
                        "content".into(),
                        if clean_content.is_empty() {
                            Value::Null
                        } else {
                            Value::String(clean_content)
                        },
                    );
                    msg_obj.insert("tool_calls".into(), Value::Array(tool_calls));
                } else {
                    msg_obj.insert("content".into(), Value::String(without_think));
                }
                let msg_json = Value::Object(msg_obj);
                write_json_response(
                    &mut stream,
                    "200 OK",
                    &json!({
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_name,
                        "system_fingerprint": SYSTEM_FINGERPRINT,
                        "choices": [{
                            "index": 0,
                            "message": msg_json,
                            "finish_reason": finish_reason
                        }],
                        "usage": build_usage_json(&stats, reasoning_tokens),
                        "timings": build_timings_json(&stats)
                    }),
                )
            }
        }
        _ => write_json_response(
            &mut stream,
            "404 Not Found",
            &json!({"error": {"message": format!("Unknown endpoint {} {}", req.method, req.path), "type": "not_found"}}),
        ),
    }
}

pub fn run_openai_server(
    mut session: ChatSession,
    asr: Option<NpuAsrEngine>,
    host: &str,
    port: u16,
    default_mtp: bool,
    default_mtp_steps: usize,
    default_thinking: bool,
) -> Result<()> {
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr)?;
    let mtp_ready = default_mtp && session.model.mtp.is_some();

    println!("=== Qwen4Halo OpenAI-Compatible API Server ===");
    println!("Listening on:   http://{addr}");
    println!("Model ID:       {MODEL_ID}");
    println!(
        "MTP SpecDecode: {}",
        if mtp_ready {
            match default_mtp_steps {
                0 => "ENABLED (Context-Adaptive K=1 <-> K=2 HIP Graphs)",
                1 => "ENABLED (K=1 Batch-2 Verify HIP Graph)",
                _ => "ENABLED (K=2 Chained Batch-3 Verify HIP Graph)",
            }
        } else {
            "disabled"
        }
    );
    println!(
        "Real-Time ASR:  {}",
        asr.as_ref()
            .map(|a| format!("ENABLED — SenseVoice-Small INT8 on {}", a.provider))
            .unwrap_or_else(|| "disabled (no --asr-dir model found)".to_string())
    );
    println!("Endpoints:");
    println!("  GET  http://{addr}/                         (Multimodal Voice + Live Video Console)");
    println!("  GET  http://{addr}/health");
    println!("  GET  http://{addr}/v1/models");
    println!("  POST http://{addr}/v1/chat/completions      (stream, vision, video-pairs, tools, json)");
    println!("  POST http://{addr}/v1/audio/transcriptions  (Whisper-compatible SenseVoice ASR)");
    println!("Press Ctrl+C to stop.\n");

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                if let Err(e) = handle_client(
                    stream,
                    &mut session,
                    asr.as_ref(),
                    default_mtp,
                    default_mtp_steps,
                    default_thinking,
                ) {
                    eprintln!("[server error] {e:#}");
                }
            }
            Err(e) => eprintln!("[accept error] {e}"),
        }
    }
    Ok(())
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
