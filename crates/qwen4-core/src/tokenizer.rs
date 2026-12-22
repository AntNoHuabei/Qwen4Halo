use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde::Deserialize;
use thiserror::Error;

pub const QWEN4_VOCAB_SIZE: usize = 248_320;
pub const QWEN4_NUM_RESERVED_SPECIALS: usize = 276;

#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("I/O error reading {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("Invalid tiktoken.model format at line {line}: {reason}")]
    InvalidVocab { line: usize, reason: String },
    #[error("Failed to parse tokenizer_config.json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Unexpected Qwen4 vocab size: {0} (expected {QWEN4_VOCAB_SIZE})")]
    UnexpectedVocabSize(usize),
}

#[derive(Debug, Deserialize)]
struct AddedTokenEntry {
    content: String,
}

#[derive(Debug, Deserialize)]
struct TokenizerConfigJson {
    #[serde(default)]
    added_tokens_decoder: HashMap<String, AddedTokenEntry>,
}

pub struct Qwen4Tokenizer {
    mergeable_ranks: HashMap<Vec<u8>, u32>,
    special_to_id: HashMap<String, u32>,
    specials_sorted: Vec<(String, u32)>,
    decoder: Vec<Vec<u8>>,
    pub eos_id: u32,
    pub pad_id: u32,
    pub im_start_id: u32,
    pub im_end_id: u32,
}

impl Qwen4Tokenizer {
    pub fn from_model_dir(dir: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let dir = dir.as_ref();
        let vocab_path = dir.join("tiktoken.model");
        let cfg_path = dir.join("tokenizer_config.json");

        let vocab_text = fs::read_to_string(&vocab_path).map_err(|source| TokenizerError::Io {
            path: vocab_path.display().to_string(),
            source,
        })?;

        let mut mergeable_ranks = HashMap::with_capacity(250_000);
        let mut decoder: Vec<Vec<u8>> = Vec::with_capacity(QWEN4_VOCAB_SIZE);

        for (idx, line) in vocab_text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split_whitespace();
            let b64 = parts.next().ok_or_else(|| TokenizerError::InvalidVocab {
                line: idx + 1,
                reason: "missing base64 token".into(),
            })?;
            let rank_str = parts.next().ok_or_else(|| TokenizerError::InvalidVocab {
                line: idx + 1,
                reason: "missing rank".into(),
            })?;
            let rank: u32 = rank_str
                .parse()
                .map_err(|_| TokenizerError::InvalidVocab {
                    line: idx + 1,
                    reason: format!("invalid rank `{rank_str}`"),
                })?;
            let bytes = decode_base64(b64).ok_or_else(|| TokenizerError::InvalidVocab {
                line: idx + 1,
                reason: format!("invalid base64 `{b64}`"),
            })?;
            if rank as usize >= decoder.len() {
                decoder.resize(rank as usize + 1, Vec::new());
            }
            decoder[rank as usize] = bytes.clone();
            mergeable_ranks.insert(bytes, rank);
        }

        let num_base = mergeable_ranks.len();
        let total_vocab = num_base + QWEN4_NUM_RESERVED_SPECIALS;
        if total_vocab != QWEN4_VOCAB_SIZE {
            return Err(TokenizerError::UnexpectedVocabSize(total_vocab));
        }

        let mut known_specials: HashMap<u32, String> = HashMap::new();
        if cfg_path.is_file() {
            let cfg_raw = fs::read_to_string(&cfg_path).map_err(|source| TokenizerError::Io {
                path: cfg_path.display().to_string(),
                source,
            })?;
            let parsed: TokenizerConfigJson = serde_json::from_str(&cfg_raw)?;
            for (k, v) in parsed.added_tokens_decoder {
                if let Ok(id) = k.parse::<u32>() {
                    known_specials.insert(id, v.content);
                }
            }
        }

        decoder.resize(total_vocab, Vec::new());
        let mut special_to_id = HashMap::with_capacity(QWEN4_NUM_RESERVED_SPECIALS);
        let mut specials_sorted = Vec::with_capacity(QWEN4_NUM_RESERVED_SPECIALS);

        for id in (num_base as u32)..(total_vocab as u32) {
            let content = known_specials
                .remove(&id)
                .unwrap_or_else(|| format!("<|reserved_token_{id}|>"));
            decoder[id as usize] = content.as_bytes().to_vec();
            special_to_id.insert(content.clone(), id);
            specials_sorted.push((content, id));
        }
        // Longest match first
        specials_sorted.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let pad_id = *special_to_id.get("<|endoftext|>").unwrap_or(&248_044);
        let im_start_id = *special_to_id.get("<|im_start|>").unwrap_or(&248_045);
        let im_end_id = *special_to_id.get("<|im_end|>").unwrap_or(&248_046);

        Ok(Self {
            mergeable_ranks,
            special_to_id,
            specials_sorted,
            decoder,
            eos_id: im_end_id,
            pad_id,
            im_start_id,
            im_end_id,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.decoder.len()
    }

    pub fn special_token_id(&self, token: &str) -> Option<u32> {
        self.special_to_id.get(token).copied()
    }

    pub fn encode(&self, text: &str, allow_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if !allow_special {
            self.encode_ordinary(text, &mut out);
            return out;
        }

        let mut cursor = 0usize;
        let bytes = text.as_bytes();
        while cursor < text.len() {
            // Find the next *actual* special token without splitting ordinary '<' characters
            let mut search = cursor;
            let mut found = None;
            while search < text.len() {
                let Some(rel) = bytes[search..].iter().position(|&b| b == b'<') else {
                    break;
                };
                let pos = search + rel;
                let rest = &text[pos..];
                if let Some((sp, id)) = self
                    .specials_sorted
                    .iter()
                    .find(|(sp, _)| rest.starts_with(sp.as_str()))
                {
                    found = Some((pos, sp.len(), *id));
                    break;
                }
                search = pos + 1;
            }

            match found {
                Some((pos, len, id)) => {
                    if pos > cursor {
                        self.encode_ordinary(&text[cursor..pos], &mut out);
                    }
                    out.push(id);
                    cursor = pos + len;
                }
                None => {
                    self.encode_ordinary(&text[cursor..], &mut out);
                    break;
                }
            }
        }
        out
    }

    fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) {
        let mut start = 0usize;
        while start < text.len() {
            let end = next_pretoken_end(text, start);
            let piece = &text.as_bytes()[start..end];
            if let Some(&rank) = self.mergeable_ranks.get(piece) {
                out.push(rank);
            } else {
                self.bpe_encode_piece(piece, out);
            }
            start = end;
        }
    }

    fn bpe_encode_piece(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        if piece.len() == 1 {
            if let Some(&r) = self.mergeable_ranks.get(piece) {
                out.push(r);
            }
            return;
        }

        // Standard tiktoken byte-pair merge: parts[i] = (byte_start, merge_rank_with_next)
        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
        let mut min_rank = (u32::MAX, usize::MAX);

        for i in 0..piece.len() - 1 {
            let rank = self
                .mergeable_ranks
                .get(&piece[i..i + 2])
                .copied()
                .unwrap_or(u32::MAX);
            if rank < min_rank.0 {
                min_rank = (rank, i);
            }
            parts.push((i, rank));
        }
        parts.push((piece.len() - 1, u32::MAX));
        parts.push((piece.len(), u32::MAX));

        while min_rank.0 != u32::MAX {
            let i = min_rank.1;
            if i > 0 {
                parts[i - 1].1 = get_pair_rank(&self.mergeable_ranks, piece, &parts, i - 1, 2);
            }
            parts[i].1 = get_pair_rank(&self.mergeable_ranks, piece, &parts, i, 2);
            parts.remove(i + 1);

            min_rank = (u32::MAX, usize::MAX);
            for (idx, &(_, rank)) in parts[..parts.len() - 1].iter().enumerate() {
                if rank < min_rank.0 {
                    min_rank = (rank, idx);
                }
            }
        }

        for w in parts.windows(2) {
            let slice = &piece[w[0].0..w[1].0];
            if let Some(&rank) = self.mergeable_ranks.get(slice) {
                out.push(rank);
            }
        }
    }

    pub fn decode_bytes(&self, token_ids: &[u32]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(token_ids.len() * 4);
        for &id in token_ids {
            if let Some(tok) = self.decoder.get(id as usize) {
                bytes.extend_from_slice(tok);
            }
        }
        bytes
    }

    pub fn decode(&self, token_ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(token_ids)).into_owned()
    }
}

#[inline]
fn get_pair_rank(
    ranks: &HashMap<Vec<u8>, u32>,
    piece: &[u8],
    parts: &[(usize, u32)],
    i: usize,
    skip: usize,
) -> u32 {
    if i + skip + 1 < parts.len() {
        let start = parts[i].0;
        let end = parts[i + skip + 1].0;
        ranks.get(&piece[start..end]).copied().unwrap_or(u32::MAX)
    } else {
        u32::MAX
    }
}

#[inline]
fn is_combining_mark(c: char) -> bool {
    let cp = c as u32;
    matches!(
        cp,
        0x0300..=0x036F
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0xFE20..=0xFE2F
    )
}

#[inline]
fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

#[inline]
fn is_letter_or_mark(c: char) -> bool {
    c.is_alphabetic() || is_combining_mark(c)
}

#[inline]
fn is_number(c: char) -> bool {
    c.is_numeric()
}

#[inline]
fn match_contraction(rest: &str) -> Option<usize> {
    let b = rest.as_bytes();
    if b.len() < 2 || b[0] != b'\'' {
        return None;
    }
    let c1 = b[1].to_ascii_lowercase();
    if matches!(c1, b's' | b't' | b'm' | b'd') {
        return Some(2);
    }
    if b.len() >= 3 {
        let c2 = b[2].to_ascii_lowercase();
        if (c1 == b'r' && c2 == b'e')
            || (c1 == b'v' && c2 == b'e')
            || (c1 == b'l' && c2 == b'l')
        {
            return Some(3);
        }
    }
    None
}

/// Exact hand-written state machine for Qwen4's tiktoken `pat_str`:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn next_pretoken_end(text: &str, start: usize) -> usize {
    let rest = &text[start..];

    // Branch 1: English contractions (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if let Some(len) = match_contraction(rest) {
        return start + len;
    }

    let mut iter = rest.char_indices();
    let (_, c0) = iter.next().unwrap();
    let c0_len = c0.len_utf8();

    // Branch 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if is_letter_or_mark(c0) {
        let mut end = c0_len;
        for (idx, ch) in iter {
            if is_letter_or_mark(ch) {
                end = idx + ch.len_utf8();
            } else {
                break;
            }
        }
        return start + end;
    }
    if c0 != '\r' && c0 != '\n' && !is_letter(c0) && !is_number(c0) {
        if let Some((idx1, c1)) = iter.clone().next() {
            if is_letter_or_mark(c1) {
                let tail_base = idx1 + c1.len_utf8();
                let mut end = tail_base;
                for (idx, ch) in rest[tail_base..].char_indices() {
                    if is_letter_or_mark(ch) {
                        end = tail_base + idx + ch.len_utf8();
                    } else {
                        break;
                    }
                }
                return start + end;
            }
        }
    }

    // Branch 3: \p{N} (single digit)
    if is_number(c0) {
        return start + c0_len;
    }

    // Branch 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    let is_punct_like = |c: char| !c.is_whitespace() && !is_letter_or_mark(c) && !is_number(c);
    let branch4_start = if c0 == ' ' {
        match iter.clone().next() {
            Some((idx1, c1)) if is_punct_like(c1) => Some(idx1),
            _ => None,
        }
    } else if is_punct_like(c0) {
        Some(0)
    } else {
        None
    };

    if let Some(p_start) = branch4_start {
        let mut end = p_start;
        let mut sub = rest[p_start..].char_indices().peekable();
        while let Some(&(i, ch)) = sub.peek() {
            if is_punct_like(ch) {
                end = p_start + i + ch.len_utf8();
                sub.next();
            } else {
                break;
            }
        }
        while let Some(&(i, ch)) = sub.peek() {
            if ch == '\r' || ch == '\n' {
                end = p_start + i + ch.len_utf8();
                sub.next();
            } else {
                break;
            }
        }
        return start + end;
    }

    // Branches 5, 6, 7: whitespace (\s*[\r\n]+ | \s+(?!\S) | \s+)
    if c0.is_whitespace() {
        let mut ws_end = c0_len;
        let mut last_nl_end: Option<usize> = if c0 == '\r' || c0 == '\n' {
            Some(c0_len)
        } else {
            None
        };
        let mut last_ws_start = 0usize;
        let mut ws_count = 1usize;

        for (idx, ch) in iter {
            if ch.is_whitespace() {
                last_ws_start = idx;
                ws_end = idx + ch.len_utf8();
                ws_count += 1;
                if ch == '\r' || ch == '\n' {
                    last_nl_end = Some(ws_end);
                }
            } else {
                break;
            }
        }

        // Branch 5: \s*[\r\n]+ (greedy up to the last newline within the contiguous whitespace)
        if let Some(nl_end) = last_nl_end {
            return start + nl_end;
        }

        // Branch 6: \s+(?!\S) — if followed by non-whitespace and ws_count > 1, leave last ws char
        if ws_end < rest.len() && ws_count > 1 {
            return start + last_ws_start;
        }

        // Branch 7: \s+
        return start + ws_end;
    }

    start + c0_len
}

fn decode_base64(input: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;

    for &b in input.as_bytes() {
        if b == b'=' {
            break;
        }
        let val = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn pretokenizer_branches_match_qwen4_rules() {
        let s = "Hello, world! I'm testing 12345   \n\n你好世界";
        let mut pieces = Vec::new();
        let mut i = 0;
        while i < s.len() {
            let end = next_pretoken_end(s, i);
            assert!(end > i);
            pieces.push(&s[i..end]);
            i = end;
        }
        assert_eq!(
            pieces,
            vec![
                "Hello", ",", " world", "!", " I", "'m", " testing", " ", "1", "2", "3", "4", "5",
                "   \n\n", "你好世界"
            ]
        );
    }

    #[test]
    fn real_qwen4_tokenizer_roundtrip_if_present() {
        let model_dir = PathBuf::from(r"D:\models\Qwen4-35B-A3B");
        if !model_dir.join("tiktoken.model").is_file() {
            return;
        }
        let tok = Qwen4Tokenizer::from_model_dir(&model_dir).unwrap();
        assert_eq!(tok.vocab_size(), QWEN4_VOCAB_SIZE);
        assert_eq!(tok.special_token_id("<|im_start|>"), Some(248_045));
        assert_eq!(tok.special_token_id("<|im_end|>"), Some(248_046));
        assert_eq!(tok.special_token_id("<think>"), Some(248_068));

        let sample = "<|im_start|>system\nYou are Qwen4.<|im_end|>\n<|im_start|>user\n写一段 Rust 代码计算 2+2=4，don't fail!<|im_end|>\n<|im_start|>assistant\n<think>";
        let ids = tok.encode(sample, true);
        assert_eq!(ids.first().copied(), Some(248_045));
        assert_eq!(ids.last().copied(), Some(248_068));
        assert_eq!(tok.decode(&ids), sample);
    }
}
