pub mod channel;
pub mod harmony;
pub mod inkling;
pub mod json_repair;
pub mod think;
pub mod tool_parser;

use synaptix_tokenizer::{Gemma4Ids, Gemma4StreamParser};

use crate::facade::llm::LlmTokenizer;
use channel::{ChannelIds, ChannelParser};
use harmony::{HarmonyIds, HarmonyParser};
use inkling::{InklingIds, InklingParser};
use think::{ThinkParser, ThinkTags};
pub use tool_parser::{LlamaJsonParser, RawToolCall, ToolCallParser};

pub enum StreamParser {
    ChatML { think: ThinkParser, tools: ToolCallParser },
    Channel(ChannelParser),
    Harmony(HarmonyParser),
    Gemma(Gemma4StreamParser),
    Llama(LlamaJsonParser),
    Inkling(InklingParser),
}

impl StreamParser {
    pub fn for_model(tokenizer: &LlmTokenizer, enable_thinking: bool, prompt: &str) -> Self {
        if let Some(ids) = HarmonyIds::detect(tokenizer) {
            return Self::Harmony(HarmonyParser::new(ids));
        }
        if let Some(ids) = ChannelIds::detect(tokenizer) {
            return Self::Channel(ChannelParser::new(ids));
        }
        if let Some(ids) = InklingIds::detect(tokenizer) {
            return Self::Inkling(InklingParser::new(ids));
        }
        if is_llama3_prompt(prompt) {
            return Self::Llama(LlamaJsonParser::new(single_token(tokenizer, "<|python_tag|>")));
        }
        match gemma4_ids(tokenizer) {
            Some(ids) => Self::Gemma(Gemma4StreamParser::new(
                ids,
                prompt.ends_with("<|channel>thought\n"),
            )),
            None => Self::ChatML {
                think: if enable_thinking && knows_think_tokens(tokenizer) {
                    ThinkParser::new_implicit_open()
                } else {
                    ThinkParser::new()
                }
                .with_tags(think_tags(tokenizer)),
                tools: ToolCallParser::new(),
            },
        }
    }

    /// После какой строки ответа включать грамматику вывода (JSON-схему):
    /// конец размышлений. `None` — с первого токена (у channel-моделей
    /// размышления под грамматикой не поддержаны — их выключает вызывающий).
    pub fn grammar_trigger(&self, thinking: bool) -> Option<&'static str> {
        match self {
            Self::Gemma(_) if thinking => Some("<channel|>"),
            Self::ChatML { think, .. } if thinking => Some(think.tags().close),
            _ => None,
        }
    }

    pub fn is_channel(&self) -> bool {
        matches!(self, Self::Channel(_) | Self::Harmony(_))
    }

    pub fn has_native_stops(tokenizer: &LlmTokenizer) -> bool {
        HarmonyIds::detect(tokenizer).is_some()
            || ChannelIds::detect(tokenizer).is_some()
            || gemma4_ids(tokenizer).is_some()
            || InklingIds::detect(tokenizer).is_some()
    }

    pub fn feed(&mut self, id: u32, delta: &str) -> (String, String, String) {
        match self {
            Self::ChatML { think, tools } => {
                let feed = tools.feed(delta);
                let (body, thinking) = if feed.clean_delta.is_empty() {
                    (String::new(), String::new())
                } else {
                    let split = think.feed(&feed.clean_delta);
                    (split.body, split.thinking)
                };
                (body, thinking, feed.tool_delta)
            }
            Self::Channel(p) => {
                let split = p.feed(id, delta);
                (split.body, split.thinking, split.tool)
            }
            Self::Harmony(p) => {
                let split = p.feed(id, delta);
                (split.body, split.thinking, split.tool)
            }
            Self::Gemma(p) => {
                let split = p.feed(id, delta);
                (split.body, split.thinking, split.tool)
            }
            Self::Llama(p) => {
                let (body, tool) = p.feed(id, delta);
                (body, String::new(), tool)
            }
            Self::Inkling(p) => {
                let split = p.feed(id, delta);
                (split.body, split.thinking, split.tool)
            }
        }
    }

    pub fn take_tail(&mut self) -> String {
        match self {
            Self::Llama(p) => p.take_tail(),
            _ => String::new(),
        }
    }

    pub fn tool_call_ready(&self) -> bool {
        match self {
            Self::ChatML { tools, .. } => tools.calls_count() > 0 && tools.is_outside(),
            Self::Channel(p) => p.has_closed_call(),
            Self::Harmony(p) => p.has_closed_call(),
            Self::Gemma(p) => p.has_closed_call(),
            Self::Llama(p) => p.has_closed_call(),
            Self::Inkling(p) => p.has_closed_call(),
        }
    }

    pub fn finish(self) -> Vec<RawToolCall> {
        match self {
            Self::ChatML { tools, .. } => tools.finish().0,
            Self::Channel(p) => p.finish(),
            Self::Harmony(p) => p.finish(),
            Self::Gemma(p) => p
                .finish()
                .into_iter()
                .map(|c| RawToolCall { arguments_json: c.arguments_json(), name: c.name })
                .collect(),
            Self::Llama(p) => p.finish(),
            Self::Inkling(p) => p.finish(),
        }
    }
}

fn is_llama3_prompt(prompt: &str) -> bool {
    prompt.trim_end().ends_with("<|start_header_id|>assistant<|end_header_id|>")
}

fn single_token(tokenizer: &LlmTokenizer, s: &str) -> Option<u32> {
    match tokenizer.encode(s) {
        Ok(ids) if ids.len() == 1 => Some(ids[0]),
        _ => None,
    }
}

fn knows_think_tokens(tokenizer: &LlmTokenizer) -> bool {
    single_token(tokenizer, think_tags(tokenizer).close).is_some()
}

/// Теги размышлений модели по её словарю (`<think>` или `<think:opensource>` у Hy4).
pub fn think_tags(tokenizer: &LlmTokenizer) -> ThinkTags {
    ThinkTags::detect(|s| single_token(tokenizer, s).is_some())
}

fn gemma4_ids(tokenizer: &LlmTokenizer) -> Option<Gemma4Ids> {
    Gemma4Ids::detect_with(|s| match tokenizer.encode(s) {
        Ok(ids) if ids.len() == 1 => Some(ids[0]),
        _ => None,
    })
}

pub fn prompt_for_model(tokenizer: &LlmTokenizer, enable_thinking: bool, prompt: String) -> String {
    if enable_thinking && gemma4_ids(tokenizer).is_some() {
        gemma4_restore_empty_thinking(&prompt)
    } else {
        prompt
    }
}

/// Сколько токенов промпта `ids` занимает история — всё, что стоит до
/// приглашения к ответу (`<|im_start|>assistant\n<think>\n` у ChatML,
/// `<start_of_turn>model\n` у Gemma). `prompt` — тот же промпт текстом, как
/// его собрали из `messages` с `add_generation_prompt` и
/// [`prompt_for_model`].
///
/// Граница для [`crate::facade::llm::LlmKvSession::set_resume_at`]: дальше
/// неё следующий ход может пойти иначе — прерванный ответ в историю не
/// попадает, и вместо него в промпте сразу новое сообщение. `None` — шаблон
/// без приглашения или хвост не лёг на токены отдельно (тогда граница не
/// нужна или её не найти честно).
pub fn history_tokens(
    tokenizer: &LlmTokenizer,
    messages: &[crate::facade::llm::Message],
    enable_thinking: bool,
    effort: Option<&str>,
    tools: Option<&[serde_json::Value]>,
    prompt: &str,
    ids: &[u32],
) -> Option<usize> {
    let history = tokenizer
        .apply_chat_template_reasoning(messages, false, enable_thinking, effort, tools)
        .ok()?;
    let history = prompt_for_model(tokenizer, enable_thinking, history);
    let tail = prompt.strip_prefix(history.as_str()).filter(|t| !t.is_empty())?;
    let tail_ids = tokenizer.encode(tail).ok()?;
    (tail_ids.len() < ids.len() && ids.ends_with(&tail_ids)).then(|| ids.len() - tail_ids.len())
}

/// Сколько токенов промпта `ids` занимает голова — первые `k` сообщений
/// `messages` (системная подсказка роли, выжимка проекта и т. п.) вместе с
/// заголовком следующего сообщения, если он у всех ходов одинаков. `prompt` —
/// тот же промпт текстом (с `add_generation_prompt` и [`prompt_for_model`]).
///
/// Граница для парковки KV головы: ходы с той же головой и разным хвостом
/// делят её токены, и [`crate::facade::llm::LlmKvSession::set_resume_at`] на
/// неё даёт следующему такому ходу считать только хвост. Шаблон Qwen не
/// рендерит чат без сообщения пользователя («No user query found»), поэтому
/// голова, если не рендерится отдельно, дополняется сообщением-заглушкой, и
/// граница — общий префикс этого рендера с настоящим промптом, откатанный
/// к концу строки (там токенизация не склеивает соседей). `None` — общего
/// префикса нет или он не лёг на токены.
pub fn head_tokens(
    tokenizer: &LlmTokenizer,
    messages: &[crate::facade::llm::Message],
    k: usize,
    enable_thinking: bool,
    effort: Option<&str>,
    tools: Option<&[serde_json::Value]>,
    prompt: &str,
    ids: &[u32],
) -> Option<usize> {
    if k == 0 || k >= messages.len() {
        return None;
    }
    // Шаблон рендерит голову сам по себе (Gemma, Inkling) — её конец и есть граница.
    if let Some(h) = history_tokens(tokenizer, &messages[..k], enable_thinking, effort, tools, prompt, ids) {
        return Some(h);
    }
    let mut probe: Vec<crate::facade::llm::Message> = messages[..k].to_vec();
    probe.push(crate::facade::llm::Message::user("\u{2063}".to_string()));
    let other = tokenizer.apply_chat_template_reasoning(&probe, true, enable_thinking, effort, tools).ok()?;
    let other = prompt_for_model(tokenizer, enable_thinking, other);
    let common = prompt.char_indices().zip(other.chars()).take_while(|((_, a), b)| a == b).last().map(|((i, c), _)| i + c.len_utf8())?;
    // Голова не длиннее того, что рендерят сами `k` сообщений плюс заголовок
    // следующего: откат к последнему переводу строки внутри общего префикса.
    let cut = prompt[..common].rfind('\n').map(|i| i + 1)?;
    let head_ids = tokenizer.encode(&prompt[..cut]).ok()?;
    (!head_ids.is_empty() && head_ids.len() < ids.len() && ids.starts_with(&head_ids)).then_some(head_ids.len())
}

fn gemma4_restore_empty_thinking(prompt: &str) -> String {
    const CLOSE: &str = "<tool_response|>";
    const EMPTY_THOUGHT: &str = "<|channel>thought\n<channel|>";
    let mut out = String::with_capacity(prompt.len() + 64);
    let mut rest = prompt;
    while let Some(pos) = rest.find(CLOSE) {
        let after = pos + CLOSE.len();
        out.push_str(&rest[..after]);
        let tail = &rest[after..];
        if !tail.is_empty() && !tail.starts_with("<|channel>") && !tail.starts_with("<|tool_response>") {
            out.push_str(EMPTY_THOUGHT);
        }
        rest = tail;
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemma4_empty_thinking_restored_after_tool_response() {
        let p = "<|tool_call>call:bash{}<tool_call|><|tool_response>response:bash{value:<|\"|>ok<|\"|>}<tool_response|>Ответ.<turn|>\n<|turn>user\nещё<turn|>\n<|turn>model\n";
        let fixed = gemma4_restore_empty_thinking(p);
        assert_eq!(
            fixed,
            "<|tool_call>call:bash{}<tool_call|><|tool_response>response:bash{value:<|\"|>ok<|\"|>}<tool_response|><|channel>thought\n<channel|>Ответ.<turn|>\n<|turn>user\nещё<turn|>\n<|turn>model\n"
        );
        let p = "…<tool_response|><|channel>thought\n";
        assert_eq!(gemma4_restore_empty_thinking(p), p);
        let p = "…<tool_response|>";
        assert_eq!(gemma4_restore_empty_thinking(p), p);
        let p = "…<tool_response|><|channel>thought\nмысль\n<channel|>Ответ.";
        assert_eq!(gemma4_restore_empty_thinking(p), p);
        let p = "…<tool_response|><|tool_response>response:x{value:1}<tool_response|><|tool_call>call:y{}<tool_call|>";
        assert_eq!(
            gemma4_restore_empty_thinking(p),
            "…<tool_response|><|tool_response>response:x{value:1}<tool_response|><|channel>thought\n<channel|><|tool_call>call:y{}<tool_call|>"
        );
    }
}
