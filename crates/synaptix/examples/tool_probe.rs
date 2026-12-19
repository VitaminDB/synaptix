//! `tool_probe <model> [effort]` — вызов инструмента через фасад: шаблон с
//! `tools`, жадная генерация, разбор ответа парсером фасада, затем второй ход
//! с результатом инструмента.
use synaptix::facade::chat::StreamParser;
use synaptix::facade::llm::{load_llm_with_policy, GenerationOptions, LlmGeneration, Message, QuantPolicy};
use synaptix_core::device::Device;

fn turn(model: &synaptix::facade::llm::Llm, tok: &synaptix::facade::llm::LlmTokenizer, msgs: &[Message], tools: &[serde_json::Value], effort: &str) -> (String, String, Vec<(String, String)>) {
    let prompt = tok.apply_chat_template_reasoning(msgs, true, true, Some(effort), Some(tools)).unwrap();
    let ids = tok.encode(&prompt).unwrap();
    let opts = GenerationOptions { max_new_tokens: 600, max_seq_len: 8192, temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 0, repeat_penalty: 1.0, repeat_last_n: 0, presence_penalty: 0.0, frequency_penalty: 0.0 };
    let mut g = LlmGeneration::new(model, opts);
    g.set_stop_tokens(tok.eos_ids().to_vec());
    let mut parser = StreamParser::for_model(tok, true, &prompt);
    let (mut body, mut think) = (String::new(), String::new());
    g.generate_streaming(&ids, tok, |id, d| {
        let (b, t, _) = parser.feed(id, d);
        body.push_str(&b);
        think.push_str(&t);
        true
    })
    .unwrap();
    let calls = parser.finish().into_iter().map(|c| (c.name, c.arguments_json)).collect();
    (body, think, calls)
}

fn main() {
    synaptix::init().unwrap();
    let path = std::env::args().nth(1).unwrap();
    let effort = std::env::args().nth(2).unwrap_or_else(|| "low".into());
    let (model, tok) = load_llm_with_policy(std::path::Path::new(&path), QuantPolicy::quality(), &Device::Cuda(0)).unwrap();
    let tools = vec![serde_json::json!({"type": "function", "function": {"name": "get_weather", "description": "Текущая погода в городе", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}})];
    let mut msgs = vec![Message::user("Какая сейчас погода в Париже? Узнай через инструмент.")];
    let (body, think, calls) = turn(&model, &tok, &msgs, &tools, &effort);
    println!("ход 1 — размышления: {think:?}\nтекст: {body:?}\nвызовы: {calls:?}");
    let Some((name, args)) = calls.first().cloned() else { return };
    msgs.push(Message::assistant_turn(body, Some(think), calls.clone()));
    msgs.push(Message::tool_named(name, "Солнечно, +22 °C, ветер 3 м/с"));
    let (body, think, calls) = turn(&model, &tok, &msgs, &tools, &effort);
    println!("ход 2 (аргументы были {args}) — размышления: {} симв.\nтекст: {body:?}\nвызовы: {calls:?}", think.chars().count());
}
