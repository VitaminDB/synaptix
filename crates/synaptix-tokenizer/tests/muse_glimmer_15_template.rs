//! Шаблон Muse Glimmer 1.5: рендер нашим движком.
//!
//! Сверка с эталоном (jinja2 через transformers): `MUSE15_DUMP=<каталог>
//! cargo test -p synaptix-tokenizer --test muse_glimmer_15_template` пишет
//! входы (`cases.json`) и наши рендеры (`<случай>.txt`), а
//! `reference/muse15_template_ref.py <каталог> <каталог модели>` рендерит те
//! же входы эталоном и сравнивает.

use serde_json::{json, Value};
use synaptix_tokenizer::templates::chat_template::{ChatTemplate, Message, RenderOptions};
use synaptix_tokenizer::templates::tools::{ToolCall, ToolDef, ToolParamProperty, ToolParameterSchema};

const TEMPLATE: &str = include_str!("fixtures/muse_glimmer_15_chat_template.jinja");

struct Case {
    name: &'static str,
    msgs: Vec<Message>,
    tools: Vec<ToolDef>,
    vars: Vec<(&'static str, Value)>,
    add_gen: bool,
}

fn tools() -> Vec<ToolDef> {
    vec![
        ToolDef::function(
            "get_weather",
            "Погода в городе",
            ToolParameterSchema::object()
                .property("city", ToolParamProperty::new("string").description("Город"))
                .property("unit", ToolParamProperty::new("string").enumerated(["c".to_string(), "f".to_string()]))
                .require("city"),
        ),
        ToolDef::function("list_files", "", ToolParameterSchema::object()),
    ]
}

fn cases() -> Vec<Case> {
    let date = ("current_date", json!("2026-12-20"));
    let mut call = ToolCall::function("get_weather", r#"{"city": "Алматы", "unit": "c"}"#);
    call.id = Some("call_1".into());
    vec![
        Case { name: "basic", msgs: vec![Message::system("Ты помощник."), Message::user("Столица Франции?")], tools: vec![], vars: vec![date.clone()], add_gen: true },
        Case { name: "no_system_low", msgs: vec![Message::user("hi <|eot|> <image>")], tools: vec![], vars: vec![date.clone(), ("reasoning_effort", json!("low"))], add_gen: true },
        Case {
            name: "multi_turn",
            msgs: vec![Message::user("2+2?"), Message::assistant("4"), Message::user("а 3+3?")],
            tools: vec![],
            vars: vec![date.clone(), ("reasoning_effort", json!("high"))],
            add_gen: true,
        },
        Case {
            name: "tools",
            msgs: vec![
                Message::system("Отвечай кратко. Reasoning effort: medium."),
                Message::user("Какая погода в Алматы?"),
                Message::assistant_with_reasoning("Сейчас посмотрю.", Some("Нужен вызов get_weather.".into()), vec![call]),
                Message::tool(r#"{"temp": -7}"#, "call_1"),
                Message::assistant_with_reasoning("Минус 7 °C.", Some("Ответ готов.".into()), vec![]),
                Message::user("Спасибо"),
            ],
            tools: tools(),
            vars: vec![date.clone()],
            add_gen: true,
        },
        Case {
            name: "media",
            msgs: vec![Message::user("<|image_start|><|patch|><|patch|><|image_end|>Что на фото?")],
            tools: vec![],
            vars: vec![date],
            add_gen: true,
        },
    ]
}

fn render(c: &Case) -> String {
    let t = ChatTemplate::from_source(TEMPLATE);
    let mut opts = RenderOptions::new().with_generation_prompt(c.add_gen).with_tools(c.tools.clone()).with_var("bos_token", json!("<|begin_of_text|>"));
    for (k, v) in &c.vars {
        opts = opts.with_var(*k, v.clone());
    }
    t.render(&c.msgs, &opts).unwrap_or_else(|e| panic!("{}: {e}", c.name))
}

#[test]
fn renders_and_dumps() {
    let dump = std::env::var("MUSE15_DUMP").ok();
    let mut meta = Vec::new();
    for c in cases() {
        let out = render(&c);
        assert!(out.starts_with("<|begin_of_text|><|start|>system<|message|>"), "{}: {out}", c.name);
        assert!(out.ends_with("<|start|>assistant"), "{}: {out}", c.name);
        if let Some(d) = &dump {
            std::fs::write(format!("{d}/{}.txt", c.name), &out).unwrap();
            meta.push(json!({
                "name": c.name,
                "messages": c.msgs,
                "tools": c.tools,
                "vars": c.vars.iter().map(|(k, v)| (k.to_string(), v.clone())).collect::<serde_json::Map<_, _>>(),
                "gen": c.add_gen,
            }));
        }
    }
    if let Some(d) = &dump {
        std::fs::write(format!("{d}/cases.json"), serde_json::to_vec_pretty(&meta).unwrap()).unwrap();
    }
}

#[test]
fn effort_levels_and_escape() {
    let by_name = |n: &str| cases().into_iter().find(|c| c.name == n).unwrap();
    let low = render(&by_name("no_system_low"));
    assert!(low.contains("Reasoning strength: 8."), "{low}");
    // Пользовательский спецтокен и заполнитель экранируются шаблоном.
    assert!(low.contains("hi < |eot|> < image>"), "{low}");
    let basic = render(&by_name("basic"));
    assert!(basic.contains("Reasoning strength: 512."), "{basic}");
    let tools = render(&by_name("tools"));
    // Уровень из системного сообщения переименован в strength и не дублируется.
    assert!(tools.contains("Reasoning strength: medium."), "{tools}");
    assert!(!tools.contains("Reasoning strength: 512."), "{tools}");
    assert!(tools.contains("<|start|>assistant to=self<|message|>Нужен вызов get_weather.<|eom|>"), "{tools}");
    assert!(tools.contains("<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">"), "{tools}");
    // Блок медиа, вставленный движком до рендера, остаётся спецтокенами.
    let media = render(&by_name("media"));
    assert!(media.contains("<|start|>user<|message|><|image_start|><|patch|><|patch|><|image_end|>Что на фото?<|eot|>"), "{media}");
}
