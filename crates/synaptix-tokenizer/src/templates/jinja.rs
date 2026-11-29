use std::sync::Arc;

use minijinja::value::Value;
use minijinja::{Environment, Template};

use crate::error::{Result, TokenizerError};
use crate::templates::pycompat;

#[derive(Clone)]
pub struct JinjaEnv {
    inner: Arc<EnvCell>,
}

struct EnvCell {
    env: Environment<'static>,
}

impl JinjaEnv {
    pub fn new() -> Self {
        let mut env = Environment::new();
        // Как jinja2 в transformers: один завершающий `\n` исходника шаблона
        // срезается. Иначе у Llama-3.x (шаблон из GGUF кончается `{%- endif %}\n`)
        // промпт хода получал лишний `\n` после заголовка ассистента, модель
        // видела не тот префикс, а перерендеренная история с ним расходилась —
        // префикс-KV не переиспользовался ни на одном ходу.
        env.set_keep_trailing_newline(false);
        // И как `ImmutableSandboxedEnvironment(trim_blocks=True,
        // lstrip_blocks=True)` в transformers: у шаблонов без `{%-`/`-%}`
        // иначе в промпт попадали лишние `\n` и отступы блочных тегов.
        // Шаблоны всех моделей в syn_models (23.09) рендерятся одинаково в
        // обоих режимах — поправка для будущих.
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        pycompat::register_all(&mut env);
        Self { inner: Arc::new(EnvCell { env }) }
    }

    pub fn render(&self, template_src: &str, ctx: Value) -> Result<String> {
        let mut env = self.inner.env.clone();
        let prepared = pycompat::preprocess(template_src);
        env.add_template_owned("__synaptix_tokenizer_template", prepared)
            .map_err(|e| TokenizerError::template_syntax(format!("{e:#}")))?;
        let tmpl: Template<'_, '_> = env
            .get_template("__synaptix_tokenizer_template")
            .map_err(|e| TokenizerError::template(format!("{e:#}")))?;
        tmpl.render(ctx).map_err(|e| TokenizerError::template(format!("{e:#}")))
    }

    pub fn render_named(&self, name: &str, ctx: Value) -> Result<String> {
        let env = &self.inner.env;
        let tmpl = env
            .get_template(name)
            .map_err(|e| TokenizerError::template(format!("{e:#}")))?;
        tmpl.render(ctx).map_err(|e| TokenizerError::template(format!("{e:#}")))
    }

    pub fn register_template(&mut self, name: &'static str, source: String) -> Result<()> {
        let prepared = pycompat::preprocess(&source);
        let cell = Arc::make_mut(&mut self.inner);
        cell.env
            .add_template_owned(name, prepared)
            .map_err(|e| TokenizerError::template_syntax(format!("{e:#}")))?;
        Ok(())
    }
}

impl Default for JinjaEnv {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for EnvCell {
    fn clone(&self) -> Self {
        Self { env: self.env.clone() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use minijinja::context;

    #[test]
    fn basic_render() {
        let env = JinjaEnv::new();
        let out = env.render("Hello {{ name }}!", context! { name => "world" }).unwrap();
        assert_eq!(out, "Hello world!");
    }

    #[test]
    fn pycompat_str_format() {
        let src = "{%- set HYTK = ':opensource' %}{%- set t = '<｜hy_start{}｜>'.format(HYTK) %}{{ t }}|{{ '{1}-{0}-{{x}}'.format('a', 'b') }}";
        let out = JinjaEnv::new().render(src, context! {}).unwrap();
        assert_eq!(out, "<｜hy_start:opensource｜>|b-a-{x}");
    }

    #[test]
    fn pycompat_startswith() {
        let env = JinjaEnv::new();
        let src = "{% if name.startswith('A') %}A!{% else %}other{% endif %}";
        let out = env.render(src, context! { name => "Alice" }).unwrap();
        assert_eq!(out, "A!");
    }

    #[test]
    fn pycompat_raise_exception() {
        let env = JinjaEnv::new();
        let src = "{{ raise_exception('oops') }}";
        let err = env.render(src, context! {}).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("oops"), "expected `oops` in error, got {msg}");
    }

    #[test]
    fn pycompat_strftime_now() {
        let env = JinjaEnv::new();
        let out = env.render("{{ strftime_now('%Y-%m-%d') }}", context! {}).unwrap();
        assert_eq!(out.len(), 10, "expected YYYY-MM-DD, got {out}");
        assert_eq!(&out[4..5], "-");
        assert_eq!(&out[7..8], "-");
    }

    #[test]
    fn gpt_oss_real_template_with_tools() {
        let path = "/home/master/Storage/Нейросети/Модели/_hf/gpt-oss-120b/chat_template.jinja";
        let Ok(src) = std::fs::read_to_string(path) else { return };
        let env = JinjaEnv::new();
        let msgs = serde_json::json!([
            {"role": "system", "content": "You are a helpful director."},
            {"role": "user", "content": "Create a 3D movie."},
            {"role": "assistant", "content": "Thinking...", "tool_calls": [{"type": "function", "function": {"name": "read_doc", "arguments": {"name": "00_orig"}}}]},
            {"role": "tool", "content": "Script text"},
            {"role": "user", "content": "Continue."}
        ]);
        let tools = serde_json::json!([
            {
                "type": "function",
                "function": {
                    "name": "read_doc",
                    "description": "Read a project document",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "description": "Doc name"},
                            "limit": {"type": "integer", "default": 100}
                        },
                        "required": ["name"]
                    }
                }
            }
        ]);
        let out = env
            .render(
                &src,
                context! {
                    messages => msgs,
                    tools => tools,
                    add_generation_prompt => true,
                    reasoning_effort => "medium",
                },
            )
            .unwrap();
        assert!(out.contains("Current date: "), "missing date in {out}");
        assert!(out.contains("Calls to these tools must go to the commentary channel"), "missing commentary instruction in {out}");
        assert!(out.contains("namespace functions"), "missing tools in {out}");
        assert!(out.ends_with("<|start|>assistant"), "bad suffix in {out}");
    }

    #[test]
    fn ling32_real_template_with_tools() {
        let path = "/home/master/Storage/Нейросети/Модели/_hf/Ling-3.2-air/chat_template.jinja";
        let Ok(src) = std::fs::read_to_string(path) else { return };
        let env = JinjaEnv::new();
        let msgs = serde_json::json!([
            {"role": "system", "content": "You are a helpful director."},
            {"role": "user", "content": "Create a 3D movie."},
            {"role": "assistant", "content": "Checking.", "reasoning_content": "Let me read the doc.", "tool_calls": [{"type": "function", "function": {"name": "read_doc", "arguments": {"name": "00_orig"}}}]},
            {"role": "tool", "content": "Script text"},
            {"role": "user", "content": "Continue."}
        ]);
        let tools = serde_json::json!([
            {
                "type": "function",
                "function": {
                    "name": "read_doc",
                    "description": "Read a project document",
                    "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
                }
            }
        ]);
        let out = env
            .render(
                &src,
                context! {
                    messages => msgs,
                    tools => tools,
                    add_generation_prompt => true,
                    enable_thinking => true,
                },
            )
            .unwrap();
        assert!(out.contains("<role>SYSTEM</role>"), "missing system role");
        assert!(out.contains("<tools>"), "missing tools");
        assert!(out.contains("<tool_call>read_doc"), "missing tool_call");
        assert!(out.ends_with("<role>ASSISTANT</role>\n<think>"), "bad suffix in {out}");
    }

    #[test]
    fn pycompat_python_string_method_args() {
        // Qwen3: `.split('</think>')[-1].lstrip('\n')` на ходах ассистента в
        // истории — раньше strip-семейство не принимало аргумент.
        let env = JinjaEnv::new();
        let src = "{{ c.split('</think>')[-1].lstrip('\\n') }}|{{ c.split('</think>')[0].rstrip('\\n').split('<think>')[-1].lstrip('\\n') }}|{{ '--x--'.strip('-') }}|{{ '  y '.strip() }}|{{ 'a,b,c'.split(',', 1) | join(';') }}|{{ ' p  q r '.split(none, 1) | join(';') }}|{{ 'aaa'.replace('a', 'b', 2) }}|{{ 'aaa'.replace('a', 'b') }}";
        let out = env.render(src, context! { c => "<think>\nhm\n</think>\n\nhello" }).unwrap();
        assert_eq!(out, "hello|hm|x|y|a;b,c|p;q r |bba|bbb");
    }

    #[test]
    fn pycompat_tojson_indent_kwarg() {
        // Llama 3.x: `{{ t | tojson(indent=4) }}` при переданных tools.
        let env = JinjaEnv::new();
        let src = "{% for t in tools %}{{ t | tojson(indent=4) }}|{{ t | tojson(2) }}|{{ t | tojson }}{% endfor %}";
        let out = env.render(src, context! { tools => vec![context! { name => "f" }] }).unwrap();
        assert_eq!(out, "{\n    \"name\": \"f\"\n}|{\n  \"name\": \"f\"\n}|{\"name\": \"f\"}");
    }

    #[test]
    fn pycompat_tojson_separators_and_sort_keys() {
        // Inkling-2: `tojson(sort_keys=true, separators=(",", ":"))`; эталон —
        // `json.dumps(..., ensure_ascii=False)` Python.
        let env = JinjaEnv::new();
        let x: Value = serde_json::from_str::<Value>(r#"{"b":[1,{}],"a":{"d":[],"c":"ы"}}"#).unwrap();
        let r = |src: &str| env.render(src, context! { x => x.clone() }).unwrap();
        assert_eq!(r(r#"{{ x | tojson(sort_keys=true, separators=(",", ":")) }}"#), r#"{"a":{"c":"ы","d":[]},"b":[1,{}]}"#);
        assert_eq!(r(r#"{{ x | tojson(separators=(",", ":")) }}"#), r#"{"b":[1,{}],"a":{"d":[],"c":"ы"}}"#);
        assert_eq!(
            r(r#"{{ x | tojson(indent=2, sort_keys=true) }}"#),
            "{\n  \"a\": {\n    \"c\": \"ы\",\n    \"d\": []\n  },\n  \"b\": [\n    1,\n    {}\n  ]\n}"
        );
        assert_eq!(r("{{ x | tojson }}"), r#"{"b": [1, {}], "a": {"d": [], "c": "ы"}}"#);
    }

    #[test]
    fn trailing_newline_of_template_is_dropped() {
        let env = JinjaEnv::new();
        let src = "{%- if add_generation_prompt %}{{ 'assistant\n\n' }}{%- endif %}\n";
        assert_eq!(env.render(src, context! { add_generation_prompt => true }).unwrap(), "assistant\n\n");
    }
}
