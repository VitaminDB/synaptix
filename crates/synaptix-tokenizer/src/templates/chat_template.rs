use std::collections::BTreeMap;

use minijinja::value::Value as JjValue;
use minijinja::context;
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;

use crate::error::Result;
use crate::special_tokens::SpecialTokens;
use crate::templates::jinja::JinjaEnv;
use crate::templates::reasoning::ReasoningConfig;
use crate::templates::tools::{ToolCall, ToolDef};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MessageRole {
    System,
    User,
    Assistant,
    Tool,
}

impl MessageRole {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: MessageRole,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// Размышления реплики ассистента. Шаблоны Qwen3.x берут их из этого
    /// поля (`message.reasoning_content`), а не из `<think>` в `content`, и
    /// без него рендерят пустой блок `<think>\n\n</think>` — промпт
    /// следующего хода тогда расходится с предыдущим на границе `<think>\n`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

impl Message {
    pub fn system(content: impl Into<String>) -> Self {
        Self { role: MessageRole::System, content: content.into(), name: None, tool_call_id: None, tool_calls: Vec::new(), reasoning_content: None }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self { role: MessageRole::User, content: content.into(), name: None, tool_call_id: None, tool_calls: Vec::new(), reasoning_content: None }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self { role: MessageRole::Assistant, content: content.into(), name: None, tool_call_id: None, tool_calls: Vec::new(), reasoning_content: None }
    }

    pub fn tool(content: impl Into<String>, tool_call_id: impl Into<String>) -> Self {
        Self {
            role: MessageRole::Tool,
            content: content.into(),
            name: None,
            tool_call_id: Some(tool_call_id.into()),
            tool_calls: Vec::new(),
            reasoning_content: None,
        }
    }

    pub fn assistant_with_tools(content: impl Into<String>, calls: Vec<ToolCall>) -> Self {
        Self::assistant_with_reasoning(content, None, calls)
    }

    /// Реплика ассистента с размышлениями и структурными вызовами: шаблон
    /// сам рендерит и `<think>`-блок, и вызовы в своём родном формате.
    pub fn assistant_with_reasoning(
        content: impl Into<String>,
        reasoning: Option<String>,
        calls: Vec<ToolCall>,
    ) -> Self {
        Self {
            role: MessageRole::Assistant,
            content: content.into(),
            name: None,
            tool_call_id: None,
            tool_calls: calls,
            reasoning_content: reasoning,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct RenderOptions {
    pub add_generation_prompt: bool,
    pub tools: Vec<ToolDef>,
    pub extra_vars: BTreeMap<String, JsonValue>,
    pub reasoning: Option<ReasoningConfig>,
}

impl RenderOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_generation_prompt(mut self, v: bool) -> Self {
        self.add_generation_prompt = v;
        self
    }

    pub fn with_tools(mut self, tools: Vec<ToolDef>) -> Self {
        self.tools = tools;
        self
    }

    pub fn with_var(mut self, k: impl Into<String>, v: JsonValue) -> Self {
        self.extra_vars.insert(k.into(), v);
        self
    }

    pub fn with_reasoning(mut self, r: ReasoningConfig) -> Self {
        self.reasoning = Some(r);
        self
    }
}

#[derive(Clone)]
pub struct ChatTemplate {
    env: JinjaEnv,
    source: String,
    specials: SpecialTokens,
}

impl std::fmt::Debug for ChatTemplate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatTemplate")
            .field("source.len", &self.source.len())
            .field("specials", &self.specials)
            .finish()
    }
}

impl ChatTemplate {
    pub fn from_source(source: impl Into<String>) -> Self {
        Self { env: JinjaEnv::new(), source: source.into(), specials: SpecialTokens::default() }
    }

    pub fn from_source_with_specials(source: impl Into<String>, specials: SpecialTokens) -> Self {
        Self { env: JinjaEnv::new(), source: source.into(), specials }
    }

    pub fn source(&self) -> &str {
        &self.source
    }

    pub fn render(&self, msgs: &[Message], opts: &RenderOptions) -> Result<String> {
        let mut messages_for_template = self.prepare_messages(msgs, opts);
        // Шаблон ломает `<|` в тексте (Muse Glimmer 1.5: так пользовательский
        // текст не станет спецтокеном). Блоки медиа, которые движок вставил
        // в текст до рендера, при этом защищаются и возвращаются после.
        let guard = self.source.contains(ESCAPES_SPECIALS);
        if guard {
            for m in &mut messages_for_template {
                m.content = protect_media_blocks(&m.content);
            }
        }
        let out = self.render_raw(messages_for_template, opts)?;
        Ok(if guard { out.replace(MEDIA_GUARD, "<|") } else { out })
    }

    fn render_raw(&self, messages_for_template: Vec<Message>, opts: &RenderOptions) -> Result<String> {
        let mut messages_json: Vec<JsonValue> = messages_for_template
            .iter()
            .map(serde_json::to_value)
            .collect::<std::result::Result<_, _>>()?;
        objectify_tool_call_arguments(&mut messages_json);
        if self.source.contains("message.thinking") {
            mirror_reasoning_to_thinking(&mut messages_json);
        }
        let tools_json: Vec<JsonValue> = opts
            .tools
            .iter()
            .map(serde_json::to_value)
            .collect::<std::result::Result<_, _>>()?;
        let specials_obj: BTreeMap<String, String> = self
            .specials
            .iter()
            .map(|(k, slot)| (format!("{:?}", k).to_lowercase(), slot.token.clone()))
            .collect();
        let mut ctx_obj = serde_json::Map::new();
        ctx_obj.insert("messages".into(), JsonValue::Array(messages_json));
        ctx_obj.insert("add_generation_prompt".into(), JsonValue::Bool(opts.add_generation_prompt));
        ctx_obj.insert("tools".into(), JsonValue::Array(tools_json));
        if let Some(slot) = self.specials.get(crate::SpecialTokenKind::Bos) {
            ctx_obj.insert("bos_token".into(), JsonValue::String(slot.token.clone()));
        }
        if let Some(slot) = self.specials.get(crate::SpecialTokenKind::Eos) {
            ctx_obj.insert("eos_token".into(), JsonValue::String(slot.token.clone()));
        }
        if let Some(slot) = self.specials.get(crate::SpecialTokenKind::Pad) {
            ctx_obj.insert("pad_token".into(), JsonValue::String(slot.token.clone()));
        }
        if let Some(slot) = self.specials.get(crate::SpecialTokenKind::Unk) {
            ctx_obj.insert("unk_token".into(), JsonValue::String(slot.token.clone()));
        }
        ctx_obj.insert("special_tokens".into(), JsonValue::Object(
            specials_obj.into_iter().map(|(k, v)| (k, JsonValue::String(v))).collect(),
        ));
        for (k, v) in &opts.extra_vars {
            ctx_obj.insert(k.clone(), v.clone());
        }
        let ctx_value = JsonValue::Object(ctx_obj);
        let jj_ctx: JjValue = serde_json::from_value::<JjValue>(ctx_value)
            .unwrap_or_else(|_| context! {});
        self.env.render(&self.source, jj_ctx)
    }

    fn prepare_messages(&self, msgs: &[Message], opts: &RenderOptions) -> Vec<Message> {
        let Some(reasoning) = opts.reasoning.as_ref() else {
            return msgs.to_vec();
        };
        if !reasoning.strip_reasoning_in_history {
            return msgs.to_vec();
        }
        msgs.iter()
            .map(|m| {
                if m.role == MessageRole::Assistant {
                    let stripped = reasoning.strip(&m.content);
                    Message { content: stripped, ..m.clone() }
                } else {
                    m.clone()
                }
            })
            .collect()
    }
}


/// Признак шаблона, который экранирует спецтокены в тексте сообщений.
const ESCAPES_SPECIALS: &str = "replace('<|', '< |')";

/// Подмена `<|` внутри блоков медиа на время рендера (символ из области
/// частного использования — в тексте пользователя его не бывает).
const MEDIA_GUARD: &str = "\u{F8F0}";

/// Блоки медиа в тексте: картинка и видео Muse Glimmer.
const MEDIA_BLOCKS: [(&str, &str); 2] = [("<|image_start|>", "<|image_end|>"), ("<|vid_start|>", "<|vid_end|>")];

/// `<|` внутри блоков [`MEDIA_BLOCKS`] → [`MEDIA_GUARD`]; вне блоков текст
/// не меняется (его шаблон экранирует как положено).
fn protect_media_blocks(text: &str) -> String {
    if !MEDIA_BLOCKS.iter().any(|(open, _)| text.contains(open)) {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    loop {
        let next = MEDIA_BLOCKS
            .iter()
            .filter_map(|(open, close)| rest.find(open).map(|at| (at, *close)))
            .min_by_key(|(at, _)| *at);
        let Some((at, close)) = next else {
            out.push_str(rest);
            break;
        };
        let Some(end) = rest[at..].find(close).map(|e| at + e + close.len()) else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..at]);
        out.push_str(&rest[at..end].replace("<|", MEDIA_GUARD));
        rest = &rest[end..];
    }
    out
}

/// `ToolCallFunction::arguments` хранит JSON строкой (так их отдаёт API), а
/// шаблоны перебирают аргументы как объект (`tool_call.arguments|items` у
/// Qwen3.x — так же Python-шаблон HF получает dict). Перед рендером
/// разворачиваем строку в объект; не-JSON оставляем как есть.
fn objectify_tool_call_arguments(messages: &mut [JsonValue]) {
    for msg in messages.iter_mut() {
        let Some(calls) = msg.get_mut("tool_calls").and_then(JsonValue::as_array_mut) else {
            continue;
        };
        for call in calls.iter_mut() {
            let Some(function) = call.get_mut("function").and_then(JsonValue::as_object_mut) else {
                continue;
            };
            let parsed = function
                .get("arguments")
                .and_then(JsonValue::as_str)
                .and_then(|raw| serde_json::from_str::<JsonValue>(raw).ok())
                .filter(JsonValue::is_object);
            if let Some(obj) = parsed {
                function.insert("arguments".into(), obj);
            }
        }
    }
}

/// Шаблон GPT-OSS (Harmony) читает размышления из `message.thinking`, а не из
/// `message.reasoning_content`, и запрещает передавать одновременно `content`
/// и `thinking` в сообщении с `tool_calls`. Переносим `reasoning_content` →
/// `thinking`, чтобы сохранялись цепочка рассуждений и префикс-KV на шагах с инструментами.
fn mirror_reasoning_to_thinking(messages: &mut [JsonValue]) {
    for msg in messages.iter_mut() {
        let Some(obj) = msg.as_object_mut() else { continue };
        let Some(rc) = obj
            .get("reasoning_content")
            .and_then(JsonValue::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
        else {
            continue;
        };
        let has_calls = obj.get("tool_calls").and_then(JsonValue::as_array).is_some_and(|a| !a.is_empty());
        let has_content = obj.get("content").and_then(JsonValue::as_str).is_some_and(|s| !s.is_empty());
        if has_calls && has_content {
            obj.insert("content".into(), JsonValue::String(String::new()));
        }
        obj.entry("thinking".to_string()).or_insert(JsonValue::String(rc));
    }
}
