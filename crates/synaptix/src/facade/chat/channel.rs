use crate::facade::llm::LlmTokenizer;

use super::tool_parser::RawToolCall;

const TOK_START: &str = "<|start|>";
const TOK_MESSAGE: &str = "<|message|>";
const TOK_EOM: &str = "<|eom|>";
const TOK_EOT: &str = "<|eot|>";

const ATEM_OPEN: &str = "<atem:function_calls>";
pub const ATEM_CLOSE: &str = "</atem:function_calls>";

#[derive(Debug, Clone, Copy)]
pub struct ChannelIds {
    start: u32,
    message: u32,
    eom: u32,
    eot: u32,
}

impl ChannelIds {
    pub fn detect(tokenizer: &LlmTokenizer) -> Option<Self> {
        let single = |s: &str| -> Option<u32> {
            match tokenizer.encode(s) {
                Ok(ids) if ids.len() == 1 => Some(ids[0]),
                _ => None,
            }
        };
        Some(Self {
            start: single(TOK_START)?,
            message: single(TOK_MESSAGE)?,
            eom: single(TOK_EOM)?,
            eot: single(TOK_EOT)?,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Channel {
    SelfChannel,
    User,
    Tool(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum State {
    Header,
    Body(Channel),
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct ChannelSplit {
    pub body: String,
    pub thinking: String,
    pub tool: String,
}

pub struct ChannelParser {
    ids: ChannelIds,
    state: State,
    header: String,
    atem: AtemParser,
    done: bool,
}

impl ChannelParser {
    pub fn new(ids: ChannelIds) -> Self {
        Self {
            ids,
            state: State::Header,
            header: String::new(),
            atem: AtemParser::new(),
            done: false,
        }
    }

    pub fn feed(&mut self, id: u32, delta: &str) -> ChannelSplit {
        if id == self.ids.message {
            let channel = parse_recipient(&self.header);
            self.header.clear();
            self.state = State::Body(channel);
            return ChannelSplit::default();
        }
        if id == self.ids.eom || id == self.ids.start || id == self.ids.eot {
            self.atem.close_block();
            self.state = State::Header;
            self.header.clear();
            if id == self.ids.eot {
                self.done = true;
            }
            return ChannelSplit::default();
        }
        if delta.is_empty() || self.done {
            return ChannelSplit::default();
        }

        match &self.state {
            State::Header => {
                self.header.push_str(delta);
                ChannelSplit::default()
            }
            State::Body(Channel::User) => {
                let (clean, tool) = self.atem.feed(delta, None);
                ChannelSplit { body: clean, thinking: String::new(), tool }
            }
            State::Body(Channel::SelfChannel) => {
                let (clean, tool) = self.atem.feed(delta, None);
                ChannelSplit { body: String::new(), thinking: clean, tool }
            }
            State::Body(Channel::Tool(name)) => {
                let name = name.clone();
                let (clean, tool) = self.atem.feed(delta, Some(&name));
                let mut merged = clean;
                merged.push_str(&tool);
                ChannelSplit { body: String::new(), thinking: String::new(), tool: merged }
            }
        }
    }

    pub fn has_closed_call(&self) -> bool {
        self.atem.has_closed_call()
    }

    pub fn finish(self) -> Vec<RawToolCall> {
        self.atem.finish()
    }
}

pub fn rebuild_turn_text(body: &str, calls: &[RawToolCall]) -> String {
    let mut out = body.trim().to_string();
    if calls.is_empty() {
        return out;
    }
    if !out.is_empty() {
        out.push('\n');
    }
    out.push_str(ATEM_OPEN);
    for call in calls {
        out.push_str(&format!("\n<atem:invoke name=\"{}\">\n", call.name));
        if let Ok(serde_json::Value::Object(args)) =
            serde_json::from_str::<serde_json::Value>(&call.arguments_json)
        {
            for (k, v) in args {
                let text = match v {
                    serde_json::Value::String(s) => s,
                    other => other.to_string(),
                };
                out.push_str(&format!("<atem:parameter name=\"{k}\">{text}</atem:parameter>\n"));
            }
        }
        out.push_str("</atem:invoke>");
    }
    out.push('\n');
    out.push_str(ATEM_CLOSE);
    out
}

fn parse_recipient(header: &str) -> Channel {
    let Some(pos) = header.find("to=") else {
        return Channel::User;
    };
    let rest = &header[pos + 3..];
    let end = rest
        .find(|c: char| c.is_whitespace() || c == '<')
        .unwrap_or(rest.len());
    match rest[..end].trim() {
        "self" => Channel::SelfChannel,
        // `commentary` (Muse Glimmer 1.5) — промежуточные сообщения
        // пользователю между вызовами инструментов: обычный видимый текст.
        "user" | "commentary" | "" => Channel::User,
        name => Channel::Tool(name.to_string()),
    }
}

struct AtemParser {
    inside: bool,
    buf: String,
    inner: String,
    calls: Vec<RawToolCall>,
    closed_block: bool,
}

impl AtemParser {
    fn new() -> Self {
        Self {
            inside: false,
            buf: String::new(),
            inner: String::new(),
            calls: Vec::new(),
            closed_block: false,
        }
    }

    fn feed(&mut self, delta: &str, fallback_name: Option<&str>) -> (String, String) {
        let mut out = String::new();
        let mut tool_out = String::new();
        let mut work = std::mem::take(&mut self.buf);
        work.push_str(delta);

        loop {
            if self.inside {
                if let Some(idx) = work.find(ATEM_CLOSE) {
                    tool_out.push_str(&work[..idx]);
                    self.inner.push_str(&work[..idx]);
                    self.calls.extend(parse_atem_invokes(&self.inner, fallback_name));
                    self.inner.clear();
                    self.closed_block = true;
                    work.drain(..idx + ATEM_CLOSE.len());
                    self.inside = false;
                    continue;
                }
                let hold = potential_prefix_len(&work, ATEM_CLOSE);
                let emit_end = work.len() - hold;
                if emit_end > 0 {
                    tool_out.push_str(&work[..emit_end]);
                    self.inner.push_str(&work[..emit_end]);
                    work.drain(..emit_end);
                }
                break;
            }
            if let Some(idx) = work.find(ATEM_OPEN) {
                out.push_str(&work[..idx]);
                work.drain(..idx + ATEM_OPEN.len());
                self.inside = true;
                continue;
            }
            let hold = potential_prefix_len(&work, ATEM_OPEN);
            let emit_end = work.len() - hold;
            if emit_end > 0 {
                out.push_str(&work[..emit_end]);
                work.drain(..emit_end);
            }
            break;
        }

        self.buf = work;
        (out, tool_out)
    }

    fn close_block(&mut self) {
        if self.inside && !(self.inner.trim().is_empty() && self.buf.trim().is_empty()) {
            tracing::warn!("[syn_chat] ATEM-блок оборван без закрывающего тега — пропускаем");
        }
        self.inside = false;
        self.buf.clear();
        self.inner.clear();
    }

    fn has_closed_call(&self) -> bool {
        self.closed_block && !self.calls.is_empty()
    }

    fn finish(mut self) -> Vec<RawToolCall> {
        self.close_block();
        self.calls
    }
}

fn parse_atem_invokes(body: &str, fallback_name: Option<&str>) -> Vec<RawToolCall> {
    let mut out = Vec::new();
    let mut cursor = body;
    while let Some(start) = cursor.find("<atem:invoke") {
        let after = &cursor[start + "<atem:invoke".len()..];
        let Some(tag_end) = after.find('>') else { break };
        let name = attr_value(&after[..tag_end], "name")
            .or_else(|| fallback_name.map(str::to_string))
            .unwrap_or_default();
        let inner_start = tag_end + 1;
        let (inner, next) = match after[inner_start..].find("</atem:invoke>") {
            Some(rel) => (
                &after[inner_start..inner_start + rel],
                inner_start + rel + "</atem:invoke>".len(),
            ),
            None => (&after[inner_start..], after.len()),
        };
        if !name.is_empty() {
            out.push(RawToolCall { name, arguments_json: parse_atem_params(inner) });
        } else {
            tracing::warn!("[syn_chat] <atem:invoke> без имени функции — пропускаем");
        }
        cursor = &after[next..];
    }
    out
}

fn parse_atem_params(inner: &str) -> String {
    let mut args = serde_json::Map::new();
    let mut cursor = inner;
    while let Some(start) = cursor.find("<atem:parameter") {
        let after = &cursor[start + "<atem:parameter".len()..];
        let Some(tag_end) = after.find('>') else { break };
        let key = attr_value(&after[..tag_end], "name").unwrap_or_default();
        let value_start = tag_end + 1;
        let Some(rel) = after[value_start..].find("</atem:parameter>") else { break };
        let raw = &after[value_start..value_start + rel];
        if !key.is_empty() {
            let v = serde_json::from_str::<serde_json::Value>(raw.trim())
                .unwrap_or_else(|_| serde_json::Value::String(raw.to_string()));
            args.insert(key, v);
        }
        cursor = &after[value_start + rel + "</atem:parameter>".len()..];
    }
    serde_json::Value::Object(args).to_string()
}

fn attr_value(tag: &str, key: &str) -> Option<String> {
    let pat = format!("{key}=\"");
    let start = tag.find(&pat)? + pat.len();
    let end = tag[start..].find('"')?;
    Some(tag[start..start + end].to_string())
}

fn potential_prefix_len(text: &str, tag: &str) -> usize {
    let bytes = text.as_bytes();
    let tag_bytes = tag.as_bytes();
    let max_check = tag_bytes.len().saturating_sub(1).min(bytes.len());
    for hold in (1..=max_check).rev() {
        let start = bytes.len() - hold;
        if !text.is_char_boundary(start) {
            continue;
        }
        if tag_bytes.starts_with(&bytes[start..]) {
            return hold;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    const START: u32 = 1;
    const MESSAGE: u32 = 2;
    const EOM: u32 = 3;
    const EOT: u32 = 4;
    const TEXT: u32 = 100;

    fn ids() -> ChannelIds {
        ChannelIds { start: START, message: MESSAGE, eom: EOM, eot: EOT }
    }

    fn run(script: &[(u32, &str)]) -> (ChannelSplit, Vec<RawToolCall>) {
        let mut p = ChannelParser::new(ids());
        let mut acc = ChannelSplit::default();
        for (id, delta) in script {
            let s = p.feed(*id, delta);
            acc.body.push_str(&s.body);
            acc.thinking.push_str(&s.thinking);
            acc.tool.push_str(&s.tool);
        }
        let calls = p.finish();
        (acc, calls)
    }

    #[test]
    fn header_does_not_leak_into_body() {
        let (out, _) = run(&[
            (TEXT, " to"),
            (TEXT, "=user"),
            (MESSAGE, ""),
            (TEXT, "Привет!"),
            (EOT, ""),
        ]);
        assert_eq!(out.body, "Привет!");
        assert_eq!(out.thinking, "");
    }

    #[test]
    fn self_channel_goes_to_thinking() {
        let (out, _) = run(&[
            (TEXT, " to=self"),
            (MESSAGE, ""),
            (TEXT, "надо подумать"),
            (EOM, ""),
            (START, ""),
            (TEXT, "assistant to=user"),
            (MESSAGE, ""),
            (TEXT, "ответ"),
            (EOT, ""),
        ]);
        assert_eq!(out.thinking, "надо подумать");
        assert_eq!(out.body, "ответ");
    }

    #[test]
    fn missing_recipient_is_user_channel() {
        let (out, _) = run(&[(TEXT, "assistant"), (MESSAGE, ""), (TEXT, "текст"), (EOT, "")]);
        assert_eq!(out.body, "текст");
    }

    #[test]
    fn tool_channel_collects_call_and_hides_text() {
        let (out, calls) = run(&[
            (TEXT, " to=web.search"),
            (MESSAGE, ""),
            (TEXT, "<atem:function_calls>\n<atem:invoke name=\"web.search\">\n"),
            (TEXT, "<atem:parameter name=\"query\">погода в Томске</atem:parameter>\n"),
            (TEXT, "<atem:parameter name=\"limit\">5</atem:parameter>\n"),
            (TEXT, "</atem:invoke>\n</atem:function_calls>"),
            (EOM, ""),
        ]);
        assert_eq!(out.body, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "web.search");
        let v: serde_json::Value = serde_json::from_str(&calls[0].arguments_json).unwrap();
        assert_eq!(v["query"], "погода в Томске");
        assert_eq!(v["limit"], 5);
    }

    #[test]
    fn atem_block_inside_user_channel_is_extracted() {
        let (out, calls) = run(&[
            (TEXT, " to=user"),
            (MESSAGE, ""),
            (TEXT, "сейчас гляну "),
            (TEXT, "<atem:function_calls><atem:invoke name=\"bash\">"),
            (TEXT, "<atem:parameter name=\"command\">ls</atem:parameter>"),
            (TEXT, "</atem:invoke></atem:function_calls>"),
            (EOT, ""),
        ]);
        assert_eq!(out.body, "сейчас гляну ");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "bash");
    }

    #[test]
    fn partial_open_tag_is_held_back() {
        let mut p = ChannelParser::new(ids());
        p.feed(MESSAGE, "");
        assert_eq!(p.feed(TEXT, "готово <atem:fun").body, "готово ");
        assert_eq!(p.feed(TEXT, "ction_calls><atem:invoke name=\"x\"></atem:invoke>").body, "");
    }

    #[test]
    fn unterminated_block_is_dropped() {
        let (out, calls) = run(&[
            (TEXT, " to=bash"),
            (MESSAGE, ""),
            (TEXT, "<atem:function_calls><atem:invoke name=\"bash\">"),
        ]);
        assert_eq!(out.body, "");
        assert!(calls.is_empty());
    }

    #[test]
    fn invoke_name_falls_back_to_recipient() {
        let (_, calls) = run(&[
            (TEXT, " to=kb_search"),
            (MESSAGE, ""),
            (TEXT, "<atem:function_calls><atem:invoke>"),
            (TEXT, "<atem:parameter name=\"q\">rust</atem:parameter>"),
            (TEXT, "</atem:invoke></atem:function_calls>"),
            (EOM, ""),
        ]);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "kb_search");
    }

    #[test]
    fn history_text_drops_channel_headers() {
        let (out, calls) = run(&[
            (TEXT, " to=self"),
            (MESSAGE, ""),
            (TEXT, "надо посмотреть файлы"),
            (EOM, ""),
            (START, ""),
            (TEXT, "assistant to=bash"),
            (MESSAGE, ""),
            (TEXT, "<atem:function_calls><atem:invoke name=\"bash\">"),
            (TEXT, "<atem:parameter name=\"command\">ls -la</atem:parameter>"),
            (TEXT, "</atem:invoke></atem:function_calls>"),
            (EOM, ""),
        ]);
        let text = rebuild_turn_text(&out.body, &calls);
        assert!(!text.contains("to=self"), "{text}");
        assert!(!text.contains("надо посмотреть файлы"), "{text}");
        assert!(text.contains("<atem:invoke name=\"bash\">"), "{text}");
        assert!(text.contains("<atem:parameter name=\"command\">ls -la</atem:parameter>"), "{text}");
        assert!(text.ends_with(ATEM_CLOSE), "{text}");
    }

    #[test]
    fn history_text_without_calls_is_plain_answer() {
        assert_eq!(rebuild_turn_text(" Привет!\n", &[]), "Привет!");
    }

    #[test]
    fn tool_delta_streams_from_tool_channel() {
        let (out, calls) = run(&[
            (TEXT, " to=bash"),
            (MESSAGE, ""),
            (TEXT, "<atem:function_calls><atem:invoke name=\"bash\">"),
            (TEXT, "<atem:parameter name=\"command\">ls -la</atem:parameter>"),
            (TEXT, "</atem:invoke></atem:function_calls>"),
            (EOM, ""),
        ]);
        assert!(out.tool.contains("<atem:invoke name=\"bash\">"), "{}", out.tool);
        assert!(out.tool.contains("ls -la"), "{}", out.tool);
        assert!(!out.tool.contains("<atem:function_calls>"), "{}", out.tool);
        assert_eq!(out.body, "");
        assert_eq!(calls.len(), 1);
    }

    #[test]
    fn tool_delta_streams_from_user_channel_block() {
        let (out, calls) = run(&[
            (TEXT, " to=user"),
            (MESSAGE, ""),
            (TEXT, "сейчас гляну "),
            (TEXT, "<atem:function_calls><atem:invoke name=\"bash\">"),
            (TEXT, "<atem:parameter name=\"command\">pwd</atem:parameter>"),
            (TEXT, "</atem:invoke></atem:function_calls>"),
            (EOT, ""),
        ]);
        assert_eq!(out.body, "сейчас гляну ");
        assert!(out.tool.contains("pwd"), "{}", out.tool);
        assert_eq!(calls.len(), 1);
    }

    #[test]
    fn recipient_parsing() {
        assert_eq!(parse_recipient(" to=self"), Channel::SelfChannel);
        assert_eq!(parse_recipient("assistant to=user"), Channel::User);
        assert_eq!(parse_recipient("assistant to=commentary"), Channel::User);
        assert_eq!(parse_recipient("assistant"), Channel::User);
        assert_eq!(parse_recipient(" to=web.search "), Channel::Tool("web.search".into()));
    }
}
