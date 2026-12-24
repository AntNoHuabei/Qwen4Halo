//! OpenAI 兼容 HTTP/SSE API 服务器与内置多模态控制台入口。
//!
//! 子模块职责划分：
//! - `http.rs`     — 零依赖 HTTP/1.1 请求解析、CORS、JSON/HTML/SSE 响应与 multipart 音频提取
//! - `protocol.rs` — OpenAI 请求/响应结构体、`<think>` → `reasoning_content` 与 `<tool_call>` 解析器
//! - `mod.rs`      — 路由分发（`/`、`/health`、`/v1/models`、`/v1/chat/completions`、`/v1/audio/transcriptions`）

mod http;
mod protocol;

use std::io::Write;
use std::net::{TcpListener, TcpStream};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Result;
use qwen4_npu::NpuAsrEngine;
use serde_json::{Value, json};

use crate::session::{ChatSession, GenerationParams, GenerationStats};
use http::{
    HttpRequest, extract_audio_upload, query_param, read_http_request, write_cors_preflight,
    write_html_response, write_json_response, write_sse_headers,
};
use protocol::{
    ChatCompletionRequest, MODEL_ID, SYSTEM_FINGERPRINT, SseChoice, SseChunk, StopParam,
    StreamDelta, StreamingOutputParser, build_timings_json, build_usage_json, convert_api_messages,
    extract_reasoning_content, parse_qwen_tool_calls, resolve_thinking_config,
};

const CONSOLE_HTML: &str = include_str!("../console_ui.html");

struct ServerDefaults {
    mtp: bool,
    mtp_steps: usize,
    thinking: bool,
    ngram_warmed: bool,
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn format_request_log(
    tag: &str,
    stats: &GenerationStats,
    params: &GenerationParams,
    finish_reason: &str,
    tool_calls: usize,
) -> String {
    let ckpt_note = if stats.checkpoint_restored {
        format!(", ckpt {:.1}ms", stats.checkpoint_restore_ms)
    } else {
        String::new()
    };
    let tool_note = if tool_calls > 0 {
        format!(" tools={tool_calls}")
    } else {
        String::new()
    };
    let mtp_note = if stats.mtp_total > 0 {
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
    };
    format!(
        "[{tag}] temp={:.2} think={} prompt={} (cached={}{ckpt_note}) prefill={:.0}ms ({:.0} tok/s) | completion={} finish={finish_reason}{tool_note} decode={:.2} tok/s{mtp_note}",
        params.temperature,
        if params.enable_thinking { "on" } else { "off" },
        stats.prompt_tokens,
        stats.cached_prefix_tokens,
        stats.prefill_s * 1e3,
        stats.prefill_tps(),
        stats.completion_tokens,
        stats.decode_tps()
    )
}

fn delta_to_json_list(ev: StreamDelta, reasoning_accum: &mut String) -> Vec<Value> {
    match ev {
        StreamDelta::Reasoning(r) => {
            reasoning_accum.push_str(&r);
            vec![json!({"reasoning_content": r})]
        }
        StreamDelta::Content(c) => vec![json!({"content": c})],
        // 按标准 OpenAI 流式工具调用线协议：先发 header（含 id/type/name/arguments=""），再发 arguments 增量
        StreamDelta::ToolCall { index, call } => vec![
            json!({
                "tool_calls": [{
                    "index": index,
                    "id": call["id"],
                    "type": call["type"],
                    "function": {
                        "name": call["function"]["name"],
                        "arguments": ""
                    }
                }]
            }),
            json!({
                "tool_calls": [{
                    "index": index,
                    "function": {
                        "arguments": call["function"]["arguments"]
                    }
                }]
            }),
        ],
    }
}

fn handle_health(
    stream: &mut TcpStream,
    session: &ChatSession,
    asr: Option<&NpuAsrEngine>,
    cfg: &ServerDefaults,
) -> Result<()> {
    let has_mtp = session.model.mtp.is_some();
    write_json_response(
        stream,
        "200 OK",
        &json!({
            "status": "ok",
            "model": MODEL_ID,
            "kv_quant": session.model.kv_cache.quant_mode.as_str(),
            "kv_cache_bytes": session.model.kv_cache.total_bytes(),
            "mtp_available": has_mtp,
            "mtp_enabled": cfg.mtp && has_mtp,
            "mtp_steps": cfg.mtp_steps,
            "mtp_mode": match cfg.mtp_steps {
                0 => "adaptive",
                1 => "fixed_k1",
                _ => "fixed_k2",
            },
            "cached_prefix_tokens": session.cached_len(),
            "checkpoint_count": session.checkpoints.len(),
            "checkpoint_bytes": session.checkpoints.total_bytes(),
            "ple_ngram_warmed": cfg.ngram_warmed,
            "asr_available": asr.is_some(),
            "asr_provider": asr.map(|a| a.provider.as_str()).unwrap_or("disabled")
        }),
    )
}

fn handle_audio_transcriptions(
    stream: &mut TcpStream,
    req: &HttpRequest,
    asr: Option<&NpuAsrEngine>,
) -> Result<()> {
    let Some(asr_engine) = asr else {
        return write_json_response(
            stream,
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
            stream,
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
                stream,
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
            stream,
            "400 Bad Request",
            &json!({"error": {"message": format!("ASR decode error: {e}"), "type": "invalid_request_error"}}),
        ),
    }
}

fn handle_chat_completions(
    stream: &mut TcpStream,
    req: &HttpRequest,
    session: &mut ChatSession,
    cfg: &ServerDefaults,
) -> Result<()> {
    let parsed: ChatCompletionRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => {
            return write_json_response(
                stream,
                "400 Bad Request",
                &json!({"error": {"message": format!("Invalid JSON: {e}"), "type": "invalid_request_error"}}),
            );
        }
    };

    let model_name = parsed.model.clone().unwrap_or_else(|| MODEL_ID.to_string());
    let messages = convert_api_messages(&parsed);
    let (enable_thinking, thinking_budget) = resolve_thinking_config(&parsed, cfg.thinking);
    let stop = match parsed.stop {
        Some(StopParam::Single(s)) => vec![s],
        Some(StopParam::Multiple(v)) => v,
        None => Vec::new(),
    };
    // 遵循 Qwen4-35B-A3B 官方 generation_config / README 推荐采样默认值，
    // 防止客户端省略 temperature 时误落入纯 Greedy (0.0) 触发思考死循环：
    // - Thinking Mode    : temperature=1.0, top_p=0.95, top_k=20, presence_penalty=0.0
    // - Non-thinking Mode: temperature=0.7, top_p=0.80, top_k=20, presence_penalty=1.5
    let (default_temp, default_top_p, default_presence) = if enable_thinking {
        (1.0f32, 0.95f32, 0.0f32)
    } else {
        (0.7f32, 0.80f32, 1.5f32)
    };
    let params = GenerationParams {
        max_tokens: parsed
            .max_completion_tokens
            .or(parsed.max_tokens)
            .unwrap_or(16384),
        temperature: parsed.temperature.unwrap_or(default_temp),
        top_p: parsed.top_p.unwrap_or(default_top_p),
        top_k: parsed.top_k.unwrap_or(20),
        presence_penalty: parsed.presence_penalty.unwrap_or(default_presence),
        frequency_penalty: parsed.frequency_penalty.unwrap_or(0.0),
        repetition_penalty: parsed.repetition_penalty.unwrap_or(1.0),
        seed: parsed.seed,
        enable_thinking,
        thinking_budget,
        use_mtp: cfg.mtp,
        mtp_steps: cfg.mtp_steps,
        stop,
    };

    let created = unix_timestamp();
    let req_id = format!("chatcmpl-q4h-{created}");
    let include_usage = parsed
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(true);
    let tools_enabled = parsed.tools.as_deref().is_some_and(|ts| !ts.is_empty())
        && !matches!(parsed.tool_choice.as_ref(), Some(Value::String(s)) if s == "none");

    if parsed.stream {
        write_sse_headers(stream)?;
        let send_chunk = |s: &mut TcpStream, chunk: &SseChunk<'_>| -> bool {
            serde_json::to_string(chunk)
                .ok()
                .and_then(|json_str| writeln!(s, "data: {json_str}\n").ok())
                .and_then(|_| s.flush().ok())
                .is_some()
        };

        // 首帧声明 assistant 角色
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
        send_chunk(stream, &init_chunk);

        let mut parser =
            StreamingOutputParser::new(tools_enabled, parsed.tools.as_deref(), enable_thinking);
        let mut reasoning_accum = String::new();
        let (_, stats) = match session.generate_messages(&messages, &params, |piece| {
            for ev in parser.push(piece) {
                for delta in delta_to_json_list(ev, &mut reasoning_accum) {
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
                    if !send_chunk(stream, &chunk) {
                        return Ok(false);
                    }
                }
            }
            Ok(true)
        }) {
            Ok(res) => res,
            Err(e) => {
                eprintln!("[server error] stream generation failed: {e}");
                let err_chunk = SseChunk {
                    id: &req_id,
                    object: "chat.completion.chunk",
                    created,
                    model: &model_name,
                    system_fingerprint: SYSTEM_FINGERPRINT,
                    choices: vec![SseChoice {
                        index: 0,
                        delta: json!({"content": format!("\n\n[Qwen4Halo Server Error: {e}]")}),
                        finish_reason: Some("stop"),
                    }],
                    usage: None,
                    timings: None,
                };
                let _ = send_chunk(stream, &err_chunk);
                let _ = writeln!(stream, "data: [DONE]\n");
                let _ = stream.flush();
                return Ok(());
            }
        };

        for ev in parser.flush() {
            for delta in delta_to_json_list(ev, &mut reasoning_accum) {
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
                let _ = send_chunk(stream, &chunk);
            }
        }

        let final_reason = if parser.emitted_tool_calls {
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
        let _ = send_chunk(stream, &done_chunk);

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
            let _ = send_chunk(stream, &usage_chunk);
        }
        let _ = writeln!(stream, "data: [DONE]\n");
        let _ = stream.flush();

        println!(
            "{}",
            format_request_log(
                "POST /v1/chat/completions stream",
                &stats,
                &params,
                final_reason,
                parser.tool_call_index
            )
        );
        return Ok(());
    }

    // 非流式请求
    let (full_text, stats) = session.generate_messages(&messages, &params, |_| Ok(true))?;

    let (reasoning_content, without_think) =
        extract_reasoning_content(&full_text, enable_thinking);
    let reasoning_tokens = reasoning_content
        .as_deref()
        .map(|r| session.tokenizer.encode(r, false).len())
        .unwrap_or(0);
    let (clean_content, tool_calls) =
        parse_qwen_tool_calls(&without_think, parsed.tools.as_deref());
    let has_tools = !tool_calls.is_empty();
    let finish_reason = if has_tools {
        "tool_calls"
    } else {
        stats.finish_reason.as_str()
    };
    println!(
        "{}",
        format_request_log(
            "POST /v1/chat/completions",
            &stats,
            &params,
            finish_reason,
            tool_calls.len()
        )
    );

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

    write_json_response(
        stream,
        "200 OK",
        &json!({
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "system_fingerprint": SYSTEM_FINGERPRINT,
            "choices": [{
                "index": 0,
                "message": Value::Object(msg_obj),
                "finish_reason": finish_reason
            }],
            "usage": build_usage_json(&stats, reasoning_tokens),
            "timings": build_timings_json(&stats)
        }),
    )
}

fn build_model_object(session: &ChatSession, cfg: &ServerDefaults) -> Value {
    let max_seq = session.model.kv_cache.max_seq_len;
    let has_mtp = session.model.mtp.is_some();
    json!({
        "id": MODEL_ID,
        "object": "model",
        "created": unix_timestamp(),
        "owned_by": "qwen4halo",
        "root": MODEL_ID,
        "parent": Value::Null,
        "max_model_len": max_seq,
        "context_length": max_seq,
        "meta": {
            "vocab_size": session.model.config.text_config.vocab_size,
            "n_ctx_train": max_seq,
            "kv_quant": session.model.kv_cache.quant_mode.as_str(),
            "mtp_enabled": cfg.mtp && has_mtp
        }
    })
}

fn handle_list_models(
    stream: &mut TcpStream,
    session: &ChatSession,
    cfg: &ServerDefaults,
) -> Result<()> {
    write_json_response(
        stream,
        "200 OK",
        &json!({
            "object": "list",
            "data": [build_model_object(session, cfg)]
        }),
    )
}

fn handle_get_model(
    stream: &mut TcpStream,
    model_id: &str,
    session: &ChatSession,
    cfg: &ServerDefaults,
) -> Result<()> {
    if model_id == MODEL_ID {
        write_json_response(stream, "200 OK", &build_model_object(session, cfg))
    } else {
        write_json_response(
            stream,
            "404 Not Found",
            &json!({
                "error": {
                    "message": format!("The model '{model_id}' does not exist"),
                    "type": "invalid_request_error",
                    "param": "model",
                    "code": "model_not_found"
                }
            }),
        )
    }
}

fn normalize_path(path: &str) -> &str {
    let trimmed = path.trim_end_matches('/');
    if trimmed.is_empty() { "/" } else { trimmed }
}

fn extract_model_id(path: &str) -> Option<&str> {
    path.strip_prefix("/v1/models/")
        .or_else(|| path.strip_prefix("/models/"))
        .filter(|id| !id.is_empty() && !id.contains('/'))
}

fn handle_client(
    mut stream: TcpStream,
    session: &mut ChatSession,
    asr: Option<&NpuAsrEngine>,
    cfg: &ServerDefaults,
) -> Result<()> {
    let Some(req) = read_http_request(&mut stream)? else {
        return Ok(());
    };
    if req.method == "OPTIONS" {
        return write_cors_preflight(&mut stream);
    }

    let path = normalize_path(&req.path);
    match (req.method.as_str(), path) {
        ("GET", "/") | ("GET", "/index.html") => write_html_response(&mut stream, CONSOLE_HTML),
        ("GET", "/health") | ("GET", "/v1/health") => handle_health(&mut stream, session, asr, cfg),
        ("GET", "/models") | ("GET", "/v1/models") => handle_list_models(&mut stream, session, cfg),
        ("GET", p) if extract_model_id(p).is_some() => {
            let model_id = extract_model_id(p).unwrap();
            handle_get_model(&mut stream, model_id, session, cfg)
        }
        ("POST", "/v1/audio/transcriptions") | ("POST", "/audio/transcriptions") => {
            handle_audio_transcriptions(&mut stream, &req, asr)
        }
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
            handle_chat_completions(&mut stream, &req, session, cfg)
        }
        _ => {
            eprintln!("[server 404] {} {}", req.method, req.path);
            write_json_response(
                &mut stream,
                "404 Not Found",
                &json!({"error": {"message": format!("Unknown endpoint {} {}", req.method, req.path), "type": "not_found"}}),
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_openai_server(
    mut session: ChatSession,
    asr: Option<NpuAsrEngine>,
    host: &str,
    port: u16,
    default_mtp: bool,
    default_mtp_steps: usize,
    default_thinking: bool,
    ngram_warmed: bool,
) -> Result<()> {
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr)?;
    let cfg = ServerDefaults {
        mtp: default_mtp,
        mtp_steps: default_mtp_steps,
        thinking: default_thinking,
        ngram_warmed,
    };
    let mtp_ready = default_mtp && session.model.mtp.is_some();

    println!("=== Qwen4Halo OpenAI-Compatible API Server ===");
    println!("Listening on:   http://{addr}");
    println!("Model ID:       {MODEL_ID}");
    println!(
        "KV Cache:       {} ({:.2} GB @ ctx={})",
        session.model.kv_cache.quant_mode.as_str(),
        session.model.kv_cache.total_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        session.model.kv_cache.max_seq_len
    );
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
        "PLE N-gram:     {}",
        if ngram_warmed {
            "WARMED (pre-faulted into OS page cache)"
        } else {
            "on-demand mmap (pass --warmup-ngram to pre-fault)"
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
    println!("  GET  http://{addr}/v1/models                (also /models, /v1/models/{{id}})");
    println!("  POST http://{addr}/v1/chat/completions      (stream, vision, video-pairs, tools, reasoning)");
    println!("  POST http://{addr}/v1/audio/transcriptions  (Whisper-compatible SenseVoice ASR)");
    println!("Press Ctrl+C to stop.\n");

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                if let Err(e) = handle_client(stream, &mut session, asr.as_ref(), &cfg) {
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
    fn route_path_normalization_and_model_id_extraction() {
        assert_eq!(normalize_path("/"), "/");
        assert_eq!(normalize_path("/models/"), "/models");
        assert_eq!(normalize_path("/v1/models/"), "/v1/models");
        assert_eq!(normalize_path("/v1/models/qwen4-35b-a3b/"), "/v1/models/qwen4-35b-a3b");

        assert_eq!(extract_model_id("/v1/models/qwen4-35b-a3b"), Some("qwen4-35b-a3b"));
        assert_eq!(extract_model_id("/models/qwen4-35b-a3b"), Some("qwen4-35b-a3b"));
        assert_eq!(extract_model_id("/v1/models"), None);
        assert_eq!(extract_model_id("/models"), None);
        assert_eq!(extract_model_id("/v1/models/a/b"), None);
    }
}
