//! Потоковый парсер формата OpenAI Harmony (GPT-OSS-120B / GPT-OSS-20B):
//!
//! - `<|channel|>analysis<|message|>…<|end|>` → `thinking`
//! - `<|start|>assistant<|channel|>final<|message|>…<|return|>` → `body`
//! - `<|start|>assistant<|channel|>commentary to=functions.NAME <|constrain|>json<|message|>{…}<|call|>`
//!   (или `to=functions.NAME` до `<|channel|>`) → `tool` + `RawToolCall`.

use crate::facade::llm::LlmTokenizer;

use super::tool_parser::RawToolCall;

const TOK_START: &str = "<|start|>";
const TOK_CHANNEL: &str = "<|channel|>";
const TOK_MESSAGE: &str = "<|message|>";
const TOK_END: &str = "<|end|>";
const TOK_CALL: &str = "<|call|>";
const TOK_RETURN: &str = "<|return|>";
const TOK_CONSTRAIN: &str = "<|constrain|>";

#[derive(Debug, Clone, Copy)]
pub struct HarmonyIds {
    start: u32,
    channel: u32,
    message: u32,
    end: u32,
    call: u32,
    ret: u32,
    constrain: Option<u32>,
}

impl HarmonyIds {
    pub fn detect(tokenizer: &LlmTokenizer) -> Option<Self> {
        let single = |s: &str| -> Option<u32> {
            match tokenizer.encode(s) {
                Ok(ids) if ids.len() == 1 => Some(ids[0]),
                _ => None,
            }
        };
        Some(Self {
            start: single(TOK_START)?,
            channel: single(TOK_CHANNEL)?,
            message: single(TOK_MESSAGE)?,
            end: single(TOK_END)?,
            call: single(TOK_CALL)?,
            ret: single(TOK_RETURN)?,
            constrain: single(TOK_CONSTRAIN),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum HChannel {
    Analysis,
    Final,
    Tool(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum State {
    Header,
    Body(HChannel),
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct HarmonySplit {
    pub body: String,
    pub thinking: String,
    pub tool: String,
}

pub struct HarmonyParser {
    ids: HarmonyIds,
    state: State,
    header: String,
    tool_buf: String,
    calls: Vec<RawToolCall>,
    done: bool,
}

impl HarmonyParser {
    pub fn new(ids: HarmonyIds) -> Self {
        Self {
            ids,
            state: State::Header,
            header: String::new(),
            tool_buf: String::new(),
            calls: Vec::new(),
            done: false,
        }
    }

    pub fn has_closed_call(&self) -> bool {
        !self.calls.is_empty() && matches!(self.state, State::Header)
    }

    pub fn feed(&mut self, id: u32, delta: &str) -> HarmonySplit {
        if id == self.ids.message {
            let ch = parse_harmony_header(&self.header);
            self.header.clear();
            self.tool_buf.clear();
            self.state = State::Body(ch);
            return HarmonySplit::default();
        }
        if id == self.ids.call || id == self.ids.end || id == self.ids.start || id == self.ids.ret {
            if let State::Body(HChannel::Tool(name)) = &self.state {
                let args = self.tool_buf.trim().to_string();
                self.calls.push(RawToolCall {
                    name: name.clone(),
                    arguments_json: if args.is_empty() { "{}".into() } else { args },
                });
                self.tool_buf.clear();
            }
            self.state = State::Header;
            self.header.clear();
            if id == self.ids.ret {
                self.done = true;
            }
            return HarmonySplit::default();
        }
        if id == self.ids.channel || self.ids.constrain == Some(id) {
            if matches!(self.state, State::Header) {
                self.header.push(' ');
            }
            return HarmonySplit::default();
        }
        if delta.is_empty() || self.done {
            return HarmonySplit::default();
        }

        match &self.state {
            State::Header => {
                self.header.push_str(delta);
                HarmonySplit::default()
            }
            State::Body(HChannel::Analysis) => HarmonySplit {
                thinking: delta.to_string(),
                ..Default::default()
            },
            State::Body(HChannel::Final) => HarmonySplit {
                body: delta.to_string(),
                ..Default::default()
            },
            State::Body(HChannel::Tool(_)) => {
                self.tool_buf.push_str(delta);
                HarmonySplit {
                    tool: delta.to_string(),
                    ..Default::default()
                }
            }
        }
    }

    pub fn finish(mut self) -> Vec<RawToolCall> {
        if let State::Body(HChannel::Tool(name)) = self.state {
            let args = self.tool_buf.trim().to_string();
            if !args.is_empty() {
                self.calls.push(RawToolCall { name, arguments_json: args });
            }
        }
        self.calls
    }
}

fn parse_harmony_header(header: &str) -> HChannel {
    // Ищем `to=functions.NAME` или `to=NAME`
    for tok in header.split_whitespace() {
        if let Some(rest) = tok.strip_prefix("to=") {
            let name = rest.strip_prefix("functions.").unwrap_or(rest).trim();
            if !name.is_empty() && name != "user" {
                return HChannel::Tool(name.to_string());
            }
        }
    }
    let low = header.to_ascii_lowercase();
    if low.contains("analysis") {
        HChannel::Analysis
    } else if low.contains("final") {
        HChannel::Final
    } else if low.contains("commentary") {
        // commentary без `to=...` — преамбула пользователю
        HChannel::Final
    } else {
        HChannel::Final
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_ids() -> HarmonyIds {
        HarmonyIds { start: 1, channel: 2, message: 3, end: 4, call: 5, ret: 6, constrain: Some(7) }
    }

    #[test]
    fn parses_analysis_and_final() {
        let ids = test_ids();
        let mut p = HarmonyParser::new(ids);
        assert_eq!(p.feed(2, ""), HarmonySplit::default());
        assert_eq!(p.feed(10, "analysis"), HarmonySplit::default());
        assert_eq!(p.feed(3, ""), HarmonySplit::default());
        assert_eq!(p.feed(11, "думаю").thinking, "думаю");
        assert_eq!(p.feed(4, ""), HarmonySplit::default());
        assert_eq!(p.feed(1, ""), HarmonySplit::default());
        assert_eq!(p.feed(12, "assistant"), HarmonySplit::default());
        assert_eq!(p.feed(2, ""), HarmonySplit::default());
        assert_eq!(p.feed(13, "final"), HarmonySplit::default());
        assert_eq!(p.feed(3, ""), HarmonySplit::default());
        assert_eq!(p.feed(14, "Привет!").body, "Привет!");
        assert_eq!(p.feed(6, ""), HarmonySplit::default());
        assert!(p.finish().is_empty());
    }

    #[test]
    fn parses_tool_call() {
        let ids = test_ids();
        let mut p = HarmonyParser::new(ids);
        p.feed(2, "");
        p.feed(10, "commentary to=functions.get_weather");
        p.feed(7, "");
        p.feed(11, "json");
        p.feed(3, "");
        let sp = p.feed(12, "{\"city\":\"Moscow\"}");
        assert_eq!(sp.tool, "{\"city\":\"Moscow\"}");
        p.feed(5, "");
        assert!(p.has_closed_call());
        let calls = p.finish();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments_json, "{\"city\":\"Moscow\"}");
    }
}
