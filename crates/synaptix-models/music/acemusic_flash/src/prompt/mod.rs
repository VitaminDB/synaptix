use std::collections::BTreeMap;

use crate::config::{FRAME_RATE, MAX_DURATION_SECONDS, MIN_AUTO_DURATION_SECONDS};
use crate::{FlashError, R};

pub const SYSTEM_PROMPT: &str =
    "# Instruction\nGenerate audio semantic tokens based on the given conditions:";
pub const MUSIC_TOKEN_TASK_INSTRUCTION: &str =
    "Generate audio semantic tokens based on the given conditions:";
pub const PLAN_FIELDS: [&str; 6] = [
    "bpm",
    "caption",
    "duration",
    "keyscale",
    "language",
    "timesignature",
];

#[derive(Debug, Clone, Default)]
pub struct PlanMetadata {
    pub caption: Option<String>,
    pub bpm: Option<String>,
    pub keyscale: Option<String>,
    pub timesignature: Option<String>,
    pub duration: Option<f64>,
    pub language: Option<String>,
}

#[derive(Debug, Clone)]
pub struct DitCondition {
    pub caption: String,
    pub lyrics: String,
    pub duration_seconds: f64,
    pub bpm: Option<String>,
    pub timesignature: Option<String>,
    pub keyscale: Option<String>,
    pub vocal_language: Option<String>,
}

pub fn is_instrumental_lyric(lyrics: &str) -> bool {
    if lyrics.trim().is_empty() {
        return true;
    }
    for line in lyrics.lines() {
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        if is_bracket_only_line(s) {
            continue;
        }
        return false;
    }
    true
}

fn is_bracket_only_line(line: &str) -> bool {
    let mut rest = line.trim();
    if rest.is_empty() {
        return true;
    }
    while let Some(after_open) = rest.strip_prefix('[') {
        let Some(close_idx) = after_open.find(']') else {
            return false;
        };
        rest = after_open[close_idx + 1..].trim_start();
    }
    rest.is_empty()
}

pub fn prepare_user_prompt(caption: &str, lyrics: &str) -> R<String> {
    let caption = caption.trim();
    if caption.is_empty() {
        return Err(FlashError::Input("caption cannot be empty".into()));
    }
    let normalized = lyrics.replace("\r\n", "\n").replace('\r', "\n");
    let joined: String = normalized
        .lines()
        .map(|l| l.trim())
        .collect::<Vec<_>>()
        .join("\n");
    let final_lyrics = if is_instrumental_lyric(&joined) {
        "[Instrumental]".to_string()
    } else {
        joined
    };
    let mut out = format!("# Caption\n{caption}\n\n# Lyric\n{final_lyrics}\n");
    if out.chars().count() > 4096 {
        out = out.chars().take(4096).collect();
    }
    Ok(out)
}

pub fn build_chat_prompt(user_prompt: &str, use_abc: bool) -> String {
    let abc = if use_abc { "true" } else { "false" };
    format!(
        "<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{user_prompt}\n\n# Reference\nnone\nuse_abc: {abc}<|im_end|>\n<|im_start|>assistant\n"
    )
}

pub fn extract_cot(text: &str) -> (String, bool) {
    if let Some(pos) = text.find("</think>") {
        (format!("{}</think>", &text[..pos]), true)
    } else {
        (text.to_string(), false)
    }
}

fn usable_caption(v: &str) -> Option<String> {
    let t = v.trim().trim_matches('"').trim_matches('\'').trim();
    if t.is_empty() {
        return None;
    }
    let low = t.to_ascii_lowercase();
    if matches!(low.as_str(), "n/a" | "none" | "null") {
        None
    } else {
        Some(t.to_string())
    }
}

fn clean_yaml_val(v: &str) -> Option<String> {
    let t = v.trim().trim_matches('"').trim_matches('\'').trim();
    if t.is_empty() || matches!(t.to_ascii_lowercase().as_str(), "n/a" | "none" | "null") {
        None
    } else {
        Some(t.to_string())
    }
}

pub fn parse_cot_metadata(cot_text: &str) -> R<PlanMetadata> {
    let body = cot_text
        .replace("<think>", "")
        .replace("</think>", "");
    let mut map: BTreeMap<String, String> = BTreeMap::new();
    let mut cur_key: Option<String> = None;
    for raw_line in body.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if !raw_line.starts_with(' ') && !raw_line.starts_with('\t') {
            if let Some((k, v)) = raw_line.split_once(':') {
                let key = k.trim().to_string();
                let val = v.trim().to_string();
                cur_key = Some(key.clone());
                map.insert(key, val);
                continue;
            }
        }
        if let Some(ref k) = cur_key {
            if let Some(entry) = map.get_mut(k) {
                if !entry.is_empty() {
                    entry.push(' ');
                }
                entry.push_str(trimmed);
            }
        }
    }
    if map.is_empty() {
        return Err(FlashError::Input("empty CoT metadata".into()));
    }
    let caption = map.get("caption").and_then(|v| usable_caption(v));
    let bpm = map.get("bpm").and_then(|v| clean_yaml_val(v));
    let keyscale = map.get("keyscale").and_then(|v| clean_yaml_val(v));
    let timesignature = map.get("timesignature").and_then(|v| clean_yaml_val(v));
    let language = map.get("language").and_then(|v| clean_yaml_val(v));
    let duration = map
        .get("duration")
        .and_then(|v| clean_yaml_val(v))
        .and_then(|v| v.split_whitespace().next().and_then(|n| n.parse::<f64>().ok()))
        .filter(|d| d.is_finite() && *d > 0.0);
    Ok(PlanMetadata {
        caption,
        bpm,
        keyscale,
        timesignature,
        duration,
        language,
    })
}

pub fn given_plan_prefix(plan: &str, given: &BTreeMap<String, String>) -> Option<String> {
    let mut fields: Vec<(usize, String, String)> = Vec::new();
    let mut offset = 0usize;
    for line in plan.split_inclusive('\n') {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim();
            if !key.is_empty() && key.chars().all(|c| c.is_ascii_lowercase() || c == '_') {
                fields.push((offset, key.to_string(), v.trim().to_string()));
            }
        }
        offset += line.len();
    }
    for key in PLAN_FIELDS {
        let Some(want) = given.get(key) else {
            continue;
        };
        let written = fields.iter().find(|(_, k, _)| k == key);
        if let Some((_, _, val)) = written {
            if val == want {
                continue;
            }
        }
        let cut = if let Some((pos, _, _)) = written {
            *pos
        } else {
            let key_idx = PLAN_FIELDS.iter().position(|&k| k == key).unwrap_or(0);
            fields
                .iter()
                .filter(|(_, k, _)| {
                    PLAN_FIELDS
                        .iter()
                        .position(|&pf| pf == k)
                        .map(|idx| idx > key_idx)
                        .unwrap_or(false)
                })
                .map(|(pos, _, _)| *pos)
                .min()
                .unwrap_or_else(|| plan.find("</think>").unwrap_or(plan.len()))
        };
        return Some(format!("{}{}: {}\n", &plan[..cut], key, want));
    }
    None
}

pub fn replace_cot_duration(cot_text: &str, duration_seconds: f64) -> String {
    let val = if (duration_seconds - duration_seconds.round()).abs() < 1e-6 {
        format!("{}", duration_seconds.round() as i64)
    } else {
        format!("{duration_seconds:.2}")
    };
    let mut out = String::with_capacity(cot_text.len() + 16);
    let mut replaced = false;
    for line in cot_text.split_inclusive('\n') {
        if let Some(rest) = line.strip_prefix("duration:") {
            let _ = rest;
            out.push_str(&format!("duration: {val}\n"));
            replaced = true;
        } else {
            out.push_str(line);
        }
    }
    if !replaced {
        if let Some(pos) = out.find("</think>") {
            let prefix = out[..pos].trim_end();
            return format!("{prefix}\nduration: {val}\n</think>");
        }
    }
    out
}

pub fn resolve_auto_duration(meta: &PlanMetadata, max_duration: f64) -> f64 {
    let ceiling = MAX_DURATION_SECONDS.min(max_duration);
    let raw = meta.duration.unwrap_or(MIN_AUTO_DURATION_SECONDS);
    raw.clamp(MIN_AUTO_DURATION_SECONDS, ceiling)
}

pub fn code_generation_budget(duration_seconds: f64) -> R<usize> {
    if !duration_seconds.is_finite() || duration_seconds <= 0.0 || duration_seconds > MAX_DURATION_SECONDS {
        return Err(FlashError::Input(format!(
            "duration {duration_seconds} out of (0, {MAX_DURATION_SECONDS}]"
        )));
    }
    let budget = (duration_seconds * FRAME_RATE as f64).floor() as usize;
    if budget < 2 {
        return Err(FlashError::Input("duration too short".into()));
    }
    Ok(budget)
}

pub fn dit_language(planned: Option<&str>, lyrics: &str) -> String {
    if is_instrumental_lyric(lyrics) {
        return "zxx".to_string();
    }
    if let Some(p) = planned {
        let first = p.split(',').next().unwrap_or("").trim();
        let low = first.to_ascii_lowercase();
        if !first.is_empty()
            && !matches!(
                low.as_str(),
                "unknown" | "und" | "zxx" | "none" | "null" | "n/a"
            )
        {
            return first.to_string();
        }
    }
    detect_language_heuristic(lyrics)
}

fn detect_language_heuristic(lyrics: &str) -> String {
    let mut cyrillic = 0usize;
    let mut cjk = 0usize;
    let mut kana = 0usize;
    let mut hangul = 0usize;
    let mut latin = 0usize;
    for ch in lyrics.chars() {
        match ch {
            '\u{0400}'..='\u{04FF}' => cyrillic += 1,
            '\u{3040}'..='\u{30FF}' => kana += 1,
            '\u{AC00}'..='\u{D7AF}' => hangul += 1,
            '\u{4E00}'..='\u{9FFF}' => cjk += 1,
            'a'..='z' | 'A'..='Z' => latin += 1,
            _ => {}
        }
    }
    if kana > 0 {
        "ja".to_string()
    } else if hangul > 0 {
        "ko".to_string()
    } else if cjk > latin && cjk > cyrillic {
        "zh".to_string()
    } else if cyrillic > latin {
        "ru".to_string()
    } else {
        "en".to_string()
    }
}

fn meta_text(v: Option<&str>) -> String {
    let Some(s) = v else {
        return "N/A".to_string();
    };
    let t = s.trim();
    if t.is_empty() || matches!(t.to_ascii_lowercase().as_str(), "-1" | "none" | "null" | "n/a") {
        "N/A".to_string()
    } else {
        t.to_string()
    }
}

pub fn format_condition(cond: &DitCondition) -> (String, String) {
    let mut ts = meta_text(cond.timesignature.as_deref());
    if ts != "N/A" {
        ts = ts.replace("time signature", "").trim().to_string();
        if ts.is_empty() {
            ts = "N/A".to_string();
        }
    }
    let dur_ceil = cond.duration_seconds.ceil() as i64;
    let metadata = format!(
        "- bpm: {}\n- timesignature: {}\n- keyscale: {}\n- duration: {} seconds\n",
        meta_text(cond.bpm.as_deref()),
        ts,
        meta_text(cond.keyscale.as_deref()),
        dur_ceil,
    );
    let prompt_text = format!(
        "# Instruction\n{MUSIC_TOKEN_TASK_INSTRUCTION}\n\n# Caption\n{}\n\n# Metas\n{metadata}<|endoftext|>\n",
        cond.caption
    );
    let lang = dit_language(cond.vocal_language.as_deref(), &cond.lyrics);
    let lyric_text = format!("# Languages\n{lang}\n\n# Lyric\n{}<|endoftext|>\n", cond.lyrics);
    (prompt_text, lyric_text)
}

pub fn completed_abc_prefix(text: &str) -> String {
    let mut header_end = None;
    let mut offset = 0usize;
    for line in text.split_inclusive('\n') {
        if line.starts_with("K:") {
            header_end = Some(offset + line.len());
            break;
        }
        offset += line.len();
    }
    let Some(h_end) = header_end else {
        return String::new();
    };
    let body = &text[h_end..];
    let mut last_bar_end = None;
    let bytes = body.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'|' {
            let mut end = i + 1;
            if end < bytes.len() && matches!(bytes[end], b'|' | b']' | b':') {
                end += 1;
            }
            last_bar_end = Some(end);
            i = end;
        } else {
            i += 1;
        }
    }
    let Some(boundary) = last_bar_end else {
        return String::new();
    };
    let prefix_body = &body[..boundary];
    if !prefix_body
        .chars()
        .any(|c| matches!(c, 'A'..='G' | 'a'..='g' | 'z' | 'Z'))
    {
        return String::new();
    }
    text[..h_end + boundary].to_string()
}
