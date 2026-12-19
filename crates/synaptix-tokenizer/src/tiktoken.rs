use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel as ByteLevelPre;
use tokenizers::Tokenizer as HfInner;

use crate::bpe::serialize_tokenizer;
use crate::byte_level::bytes_to_string;
use crate::error::{Result, TokenizerError};
use crate::hf::HfTokenizer;

#[derive(Debug, Clone)]
pub struct TiktokenTokenizer {
    inner: HfTokenizer,
}

impl TiktokenTokenizer {
    pub fn from_tokenizer_json(path: impl AsRef<Path>) -> Result<Self> {
        Ok(Self { inner: HfTokenizer::from_file(path)? })
    }

    pub fn from_tiktoken_bpe(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if !path.exists() {
            return Err(TokenizerError::MissingFile(PathBuf::from(path)));
        }
        let raw = fs::read_to_string(path).map_err(|e| TokenizerError::io_at(path, e))?;
        let ranks = parse_tiktoken_bpe(&raw)?;
        let (vocab, merges) = ranks_to_vocab_and_merges(&ranks)?;
        let vocab_ahash: ahash::AHashMap<String, u32> = vocab.into_iter().collect();
        let model = BPE::builder()
            .vocab_and_merges(vocab_ahash, merges)
            .build()
            .map_err(TokenizerError::from)?;
        let mut tk = HfInner::new(model);
        tk.with_pre_tokenizer(Some(ByteLevelPre::default()));
        tk.with_decoder(Some(ByteLevelDecoder::default()));
        Ok(Self { inner: HfTokenizer::from_bytes(&serialize_tokenizer(&tk)?)? })
    }

    /// Токенизатор Mistral `tekken.json` (tiktoken-BPE по байтам + таблица
    /// спецтокенов). Собирается как HF-токенизатор: см. [`tekken_to_tokenizer_json`].
    pub fn from_tekken_json(path: impl AsRef<Path>) -> Result<Self> {
        let bytes = tekken_to_tokenizer_json(path)?;
        Ok(Self { inner: HfTokenizer::from_bytes(&bytes)? })
    }

    pub fn hf(&self) -> &HfTokenizer {
        &self.inner
    }

    pub fn into_hf(self) -> HfTokenizer {
        self.inner
    }
}

impl AsRef<HfTokenizer> for TiktokenTokenizer {
    fn as_ref(&self) -> &HfTokenizer {
        &self.inner
    }
}

/// `tekken.json` (Mistral) → `tokenizer.json` HF.
///
/// Раскладка tekken: id `0..N_SPECIAL` — спецтокены (`special_tokens[i].rank`),
/// дальше словарь BPE со сдвигом `N_SPECIAL` (`vocab[r]` → id `r + N_SPECIAL`),
/// обрезанный до `num_vocab_tokens - N_SPECIAL` строк. Разбиение на куски —
/// регэксп `config.pattern`, BPE — по байтам, как tiktoken: сливается соседняя
/// пара с наименьшим рангом результата. Чтобы HF-BPE давал то же самое, в
/// слияния идут ВСЕ разбиения каждого токена на две части из словаря
/// (приоритет — ранг результата), а кусок, целиком лежащий в словаре, берётся
/// сразу (`ignore_merges`, как у tiktoken).
pub fn tekken_to_tokenizer_json(path: impl AsRef<Path>) -> Result<Vec<u8>> {
    use serde_json::{json, Map, Value};
    let path = path.as_ref();
    if !path.exists() {
        return Err(TokenizerError::MissingFile(PathBuf::from(path)));
    }
    let raw = fs::read(path).map_err(|e| TokenizerError::io_at(path, e))?;
    let v: Value = serde_json::from_slice(&raw).map_err(|e| TokenizerError::invalid_arg(format!("tekken.json: {e}")))?;
    let bad = |m: &str| TokenizerError::invalid_arg(format!("tekken.json: {m}"));
    let cfg = v.get("config").ok_or_else(|| bad("нет config"))?;
    let pattern = cfg.get("pattern").and_then(Value::as_str).ok_or_else(|| bad("нет config.pattern"))?;
    let n_special = cfg.get("default_num_special_tokens").and_then(Value::as_u64).unwrap_or(1000) as usize;
    let n_total = cfg.get("default_vocab_size").or_else(|| cfg.get("num_vocab_tokens")).and_then(Value::as_u64).ok_or_else(|| bad("нет размера словаря"))? as usize;
    let specials = v.get("special_tokens").and_then(Value::as_array).ok_or_else(|| bad("нет special_tokens"))?;
    let vocab_in = v.get("vocab").and_then(Value::as_array).ok_or_else(|| bad("нет vocab"))?;
    let n_bpe = n_total.saturating_sub(n_special).min(vocab_in.len());

    // Ранги BPE: байты → ранг (без сдвига).
    let mut ranks: HashMap<Vec<u8>, u32> = HashMap::with_capacity(n_bpe);
    let mut by_rank: Vec<Vec<u8>> = Vec::with_capacity(n_bpe);
    for (i, t) in vocab_in.iter().take(n_bpe).enumerate() {
        let b64 = t.get("token_bytes").and_then(Value::as_str).ok_or_else(|| bad("vocab без token_bytes"))?;
        let bytes = base64_decode(b64).map_err(|e| bad(&format!("vocab[{i}]: {e}")))?;
        let r = t.get("rank").and_then(Value::as_u64).unwrap_or(i as u64) as u32;
        if r as usize != i {
            return Err(bad(&format!("vocab[{i}].rank = {r}: ожидался порядок рангов")));
        }
        ranks.insert(bytes.clone(), r);
        by_rank.push(bytes);
    }

    let mut vocab = Map::with_capacity(n_bpe);
    let mut merges: Vec<(u32, String, String)> = Vec::new();
    for (r, bytes) in by_rank.iter().enumerate() {
        vocab.insert(bytes_to_string(bytes), json!(r + n_special));
        for split in 1..bytes.len() {
            if ranks.contains_key(&bytes[..split]) && ranks.contains_key(&bytes[split..]) {
                merges.push((r as u32, bytes_to_string(&bytes[..split]), bytes_to_string(&bytes[split..])));
            }
        }
    }
    merges.sort_by_key(|m| m.0);
    let merges: Vec<Value> = merges.into_iter().map(|(_, a, b)| json!([a, b])).collect();

    let mut added = Vec::with_capacity(specials.len());
    for (i, s) in specials.iter().enumerate() {
        let content = s.get("token_str").and_then(Value::as_str).ok_or_else(|| bad("special без token_str"))?;
        let id = s.get("rank").and_then(Value::as_u64).unwrap_or(i as u64);
        if id as usize >= n_special {
            return Err(bad(&format!("спецтокен {content} с id {id} ≥ {n_special}")));
        }
        // HF выдаёт added-токену id из словаря модели, иначе — следующий за
        // словарём: строка спецтокена должна быть в vocab со своим id.
        if vocab.insert(content.to_string(), json!(id)).is_some() {
            return Err(bad(&format!("спецтокен {content} совпал с токеном словаря")));
        }
        // `special` (пропуск при декоде) — только управляющие токены tekken
        // (`is_control`); размышления (`[THINK]`) и разметка вызовов
        // (`[TOOL_CALLS]`, `[ARGS]`, `[CALL_ID]`) остаются в тексте — их
        // разбирают парсеры ответа.
        let control = s.get("is_control").and_then(Value::as_bool).unwrap_or(true);
        let special = control && !matches!(content, "[TOOL_CALLS]" | "[ARGS]" | "[CALL_ID]");
        added.push(json!({
            "id": id, "content": content, "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": false, "special": special,
        }));
    }

    let tk = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                { "type": "Split", "pattern": { "Regex": pattern }, "behavior": "Isolated", "invert": false },
                { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false },
            ],
        },
        "post_processor": null,
        "decoder": { "type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true },
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
            "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": true,
            "vocab": vocab, "merges": merges,
        },
    });
    serde_json::to_vec(&tk).map_err(|e| bad(&format!("сериализация: {e}")))
}

fn parse_tiktoken_bpe(raw: &str) -> Result<HashMap<Vec<u8>, u32>> {
    let mut ranks: HashMap<Vec<u8>, u32> = HashMap::new();
    for (lineno, line) in raw.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        let (encoded, rank) = line.split_once(' ').ok_or_else(|| {
            TokenizerError::invalid_arg(format!("line {} not in `base64 rank` form", lineno + 1))
        })?;
        let bytes = base64_decode(encoded.trim()).map_err(|e| {
            TokenizerError::invalid_arg(format!("line {}: bad base64: {}", lineno + 1, e))
        })?;
        let rank: u32 = rank.trim().parse().map_err(|e| {
            TokenizerError::invalid_arg(format!("line {}: bad rank: {}", lineno + 1, e))
        })?;
        ranks.insert(bytes, rank);
    }
    Ok(ranks)
}

fn ranks_to_vocab_and_merges(
    ranks: &HashMap<Vec<u8>, u32>,
) -> Result<(HashMap<String, u32>, Vec<(String, String)>)> {
    let mut sorted: Vec<(&Vec<u8>, &u32)> = ranks.iter().collect();
    sorted.sort_by_key(|(_, r)| **r);
    let mut vocab: HashMap<String, u32> = HashMap::with_capacity(ranks.len());
    let mut merges_indexed: Vec<(u32, String, String)> = Vec::new();
    for (bytes, rank) in &sorted {
        let token = bytes_to_string(bytes);
        vocab.insert(token, **rank);
        if bytes.len() <= 1 {
            continue;
        }
        let mut best: Option<(u32, usize)> = None;
        for split in 1..bytes.len() {
            let left = &bytes[..split];
            let right = &bytes[split..];
            let (Some(&lr), Some(&rr)) = (ranks.get(left), ranks.get(right)) else {
                continue;
            };
            if lr >= **rank || rr >= **rank {
                continue;
            }
            let score = lr.max(rr);
            if best.map(|(b, _)| score < b).unwrap_or(true) {
                best = Some((score, split));
            }
        }
        if let Some((_, split)) = best {
            let left = bytes_to_string(&bytes[..split]);
            let right = bytes_to_string(&bytes[split..]);
            merges_indexed.push((**rank, left, right));
        }
    }
    merges_indexed.sort_by_key(|(r, _, _)| *r);
    let merges = merges_indexed.into_iter().map(|(_, a, b)| (a, b)).collect();
    Ok((vocab, merges))
}

fn base64_decode(s: &str) -> std::result::Result<Vec<u8>, String> {
    let mut out: Vec<u8> = Vec::with_capacity(s.len() * 3 / 4);
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;
    for ch in s.chars() {
        if ch == '=' {
            break;
        }
        let value = match ch {
            'A'..='Z' => ch as u32 - 'A' as u32,
            'a'..='z' => ch as u32 - 'a' as u32 + 26,
            '0'..='9' => ch as u32 - '0' as u32 + 52,
            '+' | '-' => 62,
            '/' | '_' => 63,
            c if c.is_whitespace() => continue,
            _ => return Err(format!("invalid base64 char `{}`", ch)),
        };
        buf = (buf << 6) | value;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_basic() {
        assert_eq!(base64_decode("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64_decode("YQ==").unwrap(), b"a");
        assert_eq!(base64_decode("YWI=").unwrap(), b"ab");
        assert_eq!(base64_decode("YWJj").unwrap(), b"abc");
    }

    #[test]
    fn ranks_roundtrip_minimal() {
        let mut ranks: HashMap<Vec<u8>, u32> = HashMap::new();
        ranks.insert(b"a".to_vec(), 0);
        ranks.insert(b"b".to_vec(), 1);
        ranks.insert(b"ab".to_vec(), 2);
        let (vocab, merges) = ranks_to_vocab_and_merges(&ranks).unwrap();
        assert_eq!(vocab.len(), 3);
        assert_eq!(merges.len(), 1);
        assert_eq!(merges[0], (bytes_to_string(b"a"), bytes_to_string(b"b")));
    }
}
