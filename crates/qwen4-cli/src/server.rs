use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::session::{ChatMessage, ChatSession, GenerationParams};

pub const MODEL_ID: &str = "qwen4-35b-a3b";

#[derive(Debug, Deserialize)]
struct ChatCompletionRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ApiMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stop: Option<StopParam>,
    #[serde(default)]
    enable_thinking: Option<bool>,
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
    content: Value,
}

#[derive(Serialize)]
struct SseChunk<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: Vec<SseChoice<'a>>,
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
    let path = raw_path.split('?').next().unwrap_or("/").to_string();

    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        let read = reader.read_line(&mut line)?;
        if read == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            content_length = v.trim().parse().unwrap_or(0);
        }
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }

    Ok(Some(HttpRequest { method, path, body }))
}

fn handle_client(
    mut stream: TcpStream,
    session: &mut ChatSession,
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
                    "cached_prefix_tokens": cached
                }),
            )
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
            let messages: Vec<ChatMessage> = parsed
                .messages
                .iter()
                .map(|m| {
                    let (content, images) = extract_message_parts(&m.content);
                    ChatMessage {
                        role: m.role.clone(),
                        content,
                        images,
                    }
                })
                .collect();

            let stop = match parsed.stop {
                Some(StopParam::Single(s)) => vec![s],
                Some(StopParam::Multiple(v)) => v,
                None => Vec::new(),
            };

            let params = GenerationParams {
                max_tokens: parsed.max_tokens.unwrap_or(512),
                temperature: parsed.temperature.unwrap_or(0.0),
                top_p: parsed.top_p.unwrap_or(0.9),
                enable_thinking: parsed.enable_thinking.unwrap_or(default_thinking),
                use_mtp: default_mtp,
                mtp_steps: default_mtp_steps,
                stop,
            };

            let created = unix_timestamp();
            let req_id = format!("chatcmpl-q4h-{created}");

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
                    choices: vec![SseChoice {
                        index: 0,
                        delta: json!({"role": "assistant"}),
                        finish_reason: None,
                    }],
                };
                writeln!(stream, "data: {}\n", serde_json::to_string(&init_chunk)?)?;
                stream.flush()?;

                let (_, stats) = session.generate_messages(&messages, &params, |piece| {
                    let chunk = SseChunk {
                        id: &req_id,
                        object: "chat.completion.chunk",
                        created,
                        model: &model_name,
                        choices: vec![SseChoice {
                            index: 0,
                            delta: json!({"content": piece}),
                            finish_reason: None,
                        }],
                    };
                    if writeln!(stream, "data: {}\n", serde_json::to_string(&chunk)?).is_err()
                        || stream.flush().is_err()
                    {
                        return Ok(false);
                    }
                    Ok(true)
                })?;

                let done_chunk = SseChunk {
                    id: &req_id,
                    object: "chat.completion.chunk",
                    created,
                    model: &model_name,
                    choices: vec![SseChoice {
                        index: 0,
                        delta: json!({}),
                        finish_reason: Some(&stats.finish_reason),
                    }],
                };
                let _ = writeln!(stream, "data: {}\n", serde_json::to_string(&done_chunk)?);
                let _ = writeln!(stream, "data: [DONE]\n");
                let _ = stream.flush();

                println!(
                    "[POST /v1/chat/completions stream] prompt={} (cached={}) completion={} | decode={:.2} tok/s{}",
                    stats.prompt_tokens,
                    stats.cached_prefix_tokens,
                    stats.completion_tokens,
                    stats.decode_tps(),
                    if stats.mtp_total > 0 {
                        format!(
                            " | mtp={}/{} ({:.1}%)",
                            stats.mtp_hits,
                            stats.mtp_total,
                            stats.mtp_hits as f64 / stats.mtp_total as f64 * 100.0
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
                    "[POST /v1/chat/completions] prompt={} (cached={}) completion={} | decode={:.2} tok/s{}",
                    stats.prompt_tokens,
                    stats.cached_prefix_tokens,
                    stats.completion_tokens,
                    stats.decode_tps(),
                    if stats.mtp_total > 0 {
                        format!(
                            " | mtp={}/{} ({:.1}%)",
                            stats.mtp_hits,
                            stats.mtp_total,
                            stats.mtp_hits as f64 / stats.mtp_total as f64 * 100.0
                        )
                    } else {
                        String::new()
                    }
                );
                write_json_response(
                    &mut stream,
                    "200 OK",
                    &json!({
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_name,
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": full_text
                            },
                            "finish_reason": stats.finish_reason
                        }],
                        "usage": {
                            "prompt_tokens": stats.prompt_tokens,
                            "completion_tokens": stats.completion_tokens,
                            "total_tokens": stats.prompt_tokens + stats.completion_tokens,
                            "cached_tokens": stats.cached_prefix_tokens
                        },
                        "timings": {
                            "prefill_ms": stats.prefill_s * 1e3,
                            "prefill_tokens_per_second": stats.prefill_tps(),
                            "decode_ms": stats.decode_s * 1e3,
                            "decode_tokens_per_second": stats.decode_tps(),
                            "mtp_accept_rate": if stats.mtp_total > 0 {
                                stats.mtp_hits as f64 / stats.mtp_total as f64
                            } else {
                                0.0
                            }
                        }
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
            if default_mtp_steps >= 2 {
                "ENABLED (K=2 Chained Batch-3 Verify HIP Graph)"
            } else {
                "ENABLED (K=1 Batch-2 Verify HIP Graph)"
            }
        } else {
            "disabled"
        }
    );
    println!("Endpoints:");
    println!("  GET  http://{addr}/health");
    println!("  GET  http://{addr}/v1/models");
    println!("  POST http://{addr}/v1/chat/completions  (supports stream: true/false)");
    println!("Press Ctrl+C to stop.\n");

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                if let Err(e) = handle_client(
                    stream,
                    &mut session,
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
