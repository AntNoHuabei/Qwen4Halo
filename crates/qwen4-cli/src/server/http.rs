//! 极简零依赖 HTTP/1.1 请求解析、CORS 与响应发送工具。

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;

use anyhow::Result;
use serde_json::Value;

pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub query: String,
    pub content_type: String,
    pub body: Vec<u8>,
}

/// 从 TCP 流读取一条完整 HTTP/1.1 请求（请求行 + Header + 按 Content-Length 读 Body）。
pub fn read_http_request(stream: &mut TcpStream) -> Result<Option<HttpRequest>> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(None);
    }

    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let raw_path = parts.next().unwrap_or("/");
    let (path, query) = raw_path.split_once('?').unwrap_or((raw_path, ""));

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
        path: path.to_string(),
        query: query.to_string(),
        content_type,
        body,
    }))
}

/// 从 URL query 字符串中提取指定键值（例如 `?language=zh`）。
pub fn query_param(query: &str, key: &str) -> Option<String> {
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

pub fn write_html_response(stream: &mut TcpStream, html: &str) -> Result<()> {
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

pub fn write_json_response(stream: &mut TcpStream, status: &str, body: &Value) -> Result<()> {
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

pub fn write_cors_preflight(stream: &mut TcpStream) -> Result<()> {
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

pub fn write_sse_headers(stream: &mut TcpStream) -> Result<()> {
    let headers = "HTTP/1.1 200 OK\r\n\
                   Content-Type: text/event-stream; charset=utf-8\r\n\
                   Cache-Control: no-cache\r\n\
                   Access-Control-Allow-Origin: *\r\n\
                   Connection: close\r\n\r\n";
    stream.write_all(headers.as_bytes())?;
    Ok(())
}

/// 从 OpenAI `multipart/form-data` 或原始 `audio/wav` 请求体中提取音频字节与可选 `language` 字段。
pub fn extract_audio_upload(content_type: &str, body: &[u8]) -> (Vec<u8>, Option<String>) {
    let lower = content_type.to_ascii_lowercase();
    let Some(pos) = lower.find("boundary=") else {
        return (body.to_vec(), None);
    };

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
    (audio, lang)
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}
