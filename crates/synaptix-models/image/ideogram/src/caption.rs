//! Структурированные описания Ideogram 4.6 (`caption_verifier.py` и
//! помощники `magic_prompt.py`): проверка JSON-описания до генерации и
//! приведение ответа улучшателя к виду, который читает модель.
//!
//! Два формата: описание картинки по тексту (`high_level_description`,
//! `style_description`, `compositional_deconstruction`) и описание правки —
//! единственный ключ `instruction_caption`. Порядок ключей значим (модель
//! училась на нём), поэтому разбор идёт с сохранением порядка.

use serde_json::{Map, Value};

const TOP_LEVEL: [&str; 3] = ["high_level_description", "style_description", "compositional_deconstruction"];
const STYLE_PHOTO: [&str; 5] = ["aesthetics", "lighting", "photo", "medium", "color_palette"];
const STYLE_ART: [&str; 5] = ["aesthetics", "lighting", "medium", "art_style", "color_palette"];
const STYLE_KNOWN: [&str; 6] = ["aesthetics", "lighting", "photo", "art_style", "medium", "color_palette"];
const COMPOSITION: [&str; 2] = ["background", "elements"];
pub const ELEMENT_OBJ: [&str; 4] = ["type", "bbox", "desc", "color_palette"];
pub const ELEMENT_TEXT: [&str; 5] = ["type", "bbox", "text", "desc", "color_palette"];
const ELEMENT_KNOWN: [&str; 5] = ["type", "bbox", "text", "desc", "color_palette"];
pub const INSTRUCTION: [&str; 5] = [
    "high_level_instruction",
    "content_change_instructions",
    "content_that_stay_the_same",
    "style_change_instructions",
    "style_that_stay_the_same",
];
pub const INSTRUCTION_ENTRY: [&str; 2] = ["type", "desc"];
const STYLE_PALETTE_MAX: usize = 16;
const ELEMENT_PALETTE_MAX: usize = 5;

fn type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

fn unknown_keys(obj: &Map<String, Value>, known: &[&str], path: &str, w: &mut Vec<String>) {
    let unknown: Vec<&str> = obj.keys().map(String::as_str).filter(|k| !known.contains(k)).collect();
    if !unknown.is_empty() {
        w.push(format!("{path}: unknown keys {unknown:?} (not in schema)"));
    }
}

fn key_order(obj: &Map<String, Value>, expected: &[&str], path: &str, w: &mut Vec<String>) {
    let present: Vec<&str> = obj.keys().map(String::as_str).filter(|k| expected.contains(k)).collect();
    if present != expected {
        w.push(format!("{path}: key order is {present:?}, expected {expected:?}"));
    }
    let extra: Vec<&str> = obj.keys().map(String::as_str).filter(|k| !expected.contains(k)).collect();
    if !extra.is_empty() {
        w.push(format!("{path}: keys {extra:?} are not allowed in this context"));
    }
}

/// Ожидаемый порядок с необязательными ключами только если они есть.
fn order_for<'a>(full: &[&'a str], obj: &Map<String, Value>, optional: &[&str]) -> Vec<&'a str> {
    full.iter().copied().filter(|k| !optional.contains(k) || obj.contains_key(*k)).collect()
}

fn palette(v: &Value, path: &str, max: usize, w: &mut Vec<String>) {
    let Some(list) = v.as_array() else {
        w.push(format!("{path}: expected a list"));
        return;
    };
    if list.len() > max {
        w.push(format!("{path}: too many colors ({}), expected at most {max}", list.len()));
        return;
    }
    for (i, c) in list.iter().enumerate() {
        let ok = c.as_str().is_some_and(|s| {
            s.len() == 7 && s.starts_with('#') && s[1..].chars().all(|ch| "0123456789ABCDEF".contains(ch))
        });
        if !ok {
            let shown = c.as_str().map(str::to_string).unwrap_or_else(|| c.to_string());
            w.push(format!("{path}[{i}]: '{shown}' is not a valid #RRGGBB hex color"));
        }
    }
}

fn bbox(i: usize, v: &Value, w: &mut Vec<String>) {
    let Some(b) = v.as_array().filter(|b| b.len() == 4) else {
        w.push(format!("elements[{i}].bbox: expected [ymin, xmin, ymax, xmax]"));
        return;
    };
    if !b.iter().all(|x| x.is_i64() || x.is_u64()) {
        w.push(format!("elements[{i}].bbox: all values must be int"));
        return;
    }
    let v: Vec<i64> = b.iter().map(|x| x.as_i64().unwrap_or(i64::MAX)).collect();
    if !v.iter().all(|x| (0..=1000).contains(x)) {
        w.push(format!("elements[{i}].bbox: values must be in [0, 1000], got {v:?}"));
    }
    if v[0] > v[2] {
        w.push(format!("elements[{i}].bbox: ymin ({}) > ymax ({})", v[0], v[2]));
    }
    if v[1] > v[3] {
        w.push(format!("elements[{i}].bbox: xmin ({}) > xmax ({})", v[1], v[3]));
    }
}

fn element(i: usize, e: &Value, w: &mut Vec<String>) {
    let Some(obj) = e.as_object() else {
        w.push(format!("elements[{i}]: expected a dict"));
        return;
    };
    unknown_keys(obj, &ELEMENT_KNOWN, &format!("elements[{i}]"), w);
    let full: &[&str] = match obj.get("type").and_then(Value::as_str) {
        None if !obj.contains_key("type") => {
            w.push(format!("elements[{i}]: 'type' must exist"));
            return;
        }
        Some("text") => &ELEMENT_TEXT,
        Some("obj") => &ELEMENT_OBJ,
        _ => {
            w.push(format!("elements[{i}]: 'type' must be one of {{'obj', 'text'}}"));
            return;
        }
    };
    key_order(obj, &order_for(full, obj, &["bbox", "color_palette"]), &format!("elements[{i}]"), w);
    if let Some(b) = obj.get("bbox") {
        bbox(i, b, w);
    }
    if let Some(p) = obj.get("color_palette") {
        palette(p, &format!("elements[{i}].color_palette"), ELEMENT_PALETTE_MAX, w);
    }
}

fn instruction(ic: &Value, w: &mut Vec<String>) {
    let Some(obj) = ic.as_object() else {
        w.push("instruction_caption: expected a dict".into());
        return;
    };
    let missing: Vec<&str> = INSTRUCTION.iter().copied().filter(|k| !obj.contains_key(*k)).collect();
    if !missing.is_empty() {
        w.push(format!("instruction_caption: keys {missing:?} must exist"));
        return;
    }
    key_order(obj, &INSTRUCTION, "instruction_caption", w);
    if !obj["high_level_instruction"].is_string() {
        w.push(format!(
            "instruction_caption.high_level_instruction: expected a string, got {}",
            type_name(&obj["high_level_instruction"])
        ));
    }
    for key in &INSTRUCTION[1..] {
        let Some(list) = obj[*key].as_array() else {
            w.push(format!("instruction_caption.{key}: expected a list"));
            continue;
        };
        for (i, e) in list.iter().enumerate() {
            let path = format!("instruction_caption.{key}[{i}]");
            let Some(eo) = e.as_object() else {
                w.push(format!("{path}: expected a dict"));
                continue;
            };
            let missing: Vec<&str> = INSTRUCTION_ENTRY.iter().copied().filter(|k| !eo.contains_key(*k)).collect();
            if !missing.is_empty() {
                w.push(format!("{path}: keys {missing:?} must exist"));
                continue;
            }
            key_order(eo, &INSTRUCTION_ENTRY, &path, w);
            for f in INSTRUCTION_ENTRY {
                if !eo[f].is_string() {
                    w.push(format!("{path}.{f}: expected a string, got {}", type_name(&eo[f])));
                }
            }
        }
    }
}

fn style(sd: &Value, w: &mut Vec<String>) {
    let Some(obj) = sd.as_object() else {
        w.push("style_description: expected a dict".into());
        return;
    };
    unknown_keys(obj, &STYLE_KNOWN, "style_description", w);
    let full: &[&str] = match (obj.contains_key("photo"), obj.contains_key("art_style")) {
        (true, true) => {
            w.push("style_description: contains both 'photo' and 'art_style'; expected exactly one".into());
            return;
        }
        (false, false) => {
            w.push(
                "style_description: expected one of 'photo' (for photo captions) or 'art_style' (for non-photo captions)"
                    .into(),
            );
            return;
        }
        (true, false) => &STYLE_PHOTO,
        (false, true) => &STYLE_ART,
    };
    key_order(obj, &order_for(full, obj, &["color_palette"]), "style_description", w);
    if let Some(p) = obj.get("color_palette") {
        palette(p, "style_description.color_palette", STYLE_PALETTE_MAX, w);
    }
}

fn composition(cd: &Value, w: &mut Vec<String>) {
    let Some(obj) = cd.as_object() else {
        w.push("compositional_deconstruction: expected a dict".into());
        return;
    };
    match obj.get("background") {
        None => {
            w.push("compositional_deconstruction: 'background' must exist".into());
            return;
        }
        Some(b) if !b.is_string() => {
            w.push(format!("compositional_deconstruction.background: expected a string, got {}", type_name(b)));
            return;
        }
        _ => {}
    }
    let Some(elements) = obj.get("elements") else {
        w.push("compositional_deconstruction: 'elements' must exist".into());
        return;
    };
    key_order(obj, &COMPOSITION, "compositional_deconstruction", w);
    let Some(list) = elements.as_array() else {
        w.push("compositional_deconstruction.elements: expected a list".into());
        return;
    };
    for (i, e) in list.iter().enumerate() {
        element(i, e, w);
    }
}

/// Проверка разобранного описания; пустой список — всё в порядке.
pub fn verify(caption: &Value) -> Vec<String> {
    let mut w = Vec::new();
    let Some(obj) = caption.as_object() else {
        w.push(format!("root: expected a JSON object (dict), got {}", type_name(caption)));
        return w;
    };
    if let Some(ic) = obj.get("instruction_caption") {
        unknown_keys(obj, &["instruction_caption"], "root", &mut w);
        instruction(ic, &mut w);
        return w;
    }
    unknown_keys(obj, &TOP_LEVEL, "root", &mut w);
    if let Some(h) = obj.get("high_level_description") {
        if !h.is_string() {
            w.push(format!("high_level_description: expected a string, got {}", type_name(h)));
        }
    }
    if let Some(s) = obj.get("style_description") {
        style(s, &mut w);
    }
    match obj.get("compositional_deconstruction") {
        Some(c) => composition(c, &mut w),
        None => w.push("root: 'compositional_deconstruction' must exist".into()),
    }
    w
}

/// Проверка сырого текста: JSON и экранирование не-ASCII (`\uXXXX` без
/// единого литерального не-ASCII символа — признак `ensure_ascii=True`).
pub fn verify_raw(raw: &str) -> Vec<String> {
    let mut w = Vec::new();
    let escapes = non_ascii_escapes(raw);
    if !escapes.is_empty() && raw.is_ascii() {
        let mut uniq = escapes.clone();
        uniq.sort();
        uniq.dedup();
        let shown: Vec<&str> = uniq.iter().take(3).map(String::as_str).collect();
        let extra = if uniq.len() > 3 { ", ..." } else { "" };
        w.push(format!(
            "raw text: found {} non-ASCII unicode escape(s) (e.g. {}{extra}) and no literal non-ASCII characters; \
             re-save with ensure_ascii=False (warning only)",
            escapes.len(),
            shown.join(", ")
        ));
    }
    match serde_json::from_str::<Value>(raw) {
        Ok(v) => w.extend(verify(&v)),
        Err(e) => w.push(format!("invalid JSON: {e}")),
    }
    w
}

/// `\uXXXX` с кодом ≥ 0x80.
fn non_ascii_escapes(raw: &str) -> Vec<String> {
    let b = raw.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i + 6 <= b.len() {
        if b[i] == b'\\' && b[i + 1] == b'u' {
            let hex = &raw[i + 2..i + 6];
            if let Ok(code) = u32::from_str_radix(hex, 16) {
                if code >= 0x80 && hex.chars().all(|c| c.is_ascii_hexdigit()) {
                    out.push(raw[i..i + 6].to_string());
                }
            }
            i += 6;
        } else {
            i += 1;
        }
    }
    out
}

/// Промпт-JSON (начинается с `{`) проверяется; обычный текст — нет. Ошибки
/// схемы — отказ, как у эталона (`raise_on_caption_issues=True`).
pub fn check_prompt(prompt: &str) -> Result<(), String> {
    if !prompt.trim_start().starts_with('{') {
        return Ok(());
    }
    let issues: Vec<String> = verify_raw(prompt).into_iter().filter(|s| !s.starts_with("raw text:")).collect();
    if issues.is_empty() {
        Ok(())
    } else {
        Err(format!("JSON-описание не по схеме Ideogram:\n{}", issues.join("\n")))
    }
}

/// Убрать обрамление ```` ```json … ``` ````, если модель его добавила.
pub fn strip_code_fences(text: &str) -> String {
    let t = text.trim();
    if !t.starts_with("```") {
        return t.to_string();
    }
    let mut lines: Vec<&str> = t.lines().collect();
    if lines.first().is_some_and(|l| l.starts_with("```")) {
        lines.remove(0);
    }
    if lines.last().is_some_and(|l| l.trim() == "```") {
        lines.pop();
    }
    lines.join("\n").trim().to_string()
}

/// Ключи каждого элемента — в порядке схемы, чужие — после известных.
fn order_elements(data: &mut Value) {
    let Some(els) = data.pointer_mut("/compositional_deconstruction/elements").and_then(Value::as_array_mut) else {
        return;
    };
    for e in els.iter_mut() {
        let Some(obj) = e.as_object() else { continue };
        let mut out = Map::new();
        let known = ELEMENT_TEXT.iter().chain(ELEMENT_OBJ.iter());
        for k in known.map(|s| s.to_string()).chain(obj.keys().cloned()) {
            if let (Some(v), false) = (obj.get(&k), out.contains_key(&k)) {
                out.insert(k, v.clone());
            }
        }
        *e = Value::Object(out);
    }
}

/// Ответ улучшателя на картинку по тексту → описание для модели: без
/// `aspect_ratio` и рамок, ключи элементов по схеме.
pub fn text_to_image_caption(response: &str) -> Result<String, String> {
    let r = strip_code_fences(response);
    let mut data: Value = serde_json::from_str(&r).map_err(|_| format!("улучшатель вернул не JSON: {}", short(&r)))?;
    let Some(obj) = data.as_object_mut() else {
        return Err(format!("улучшатель вернул не JSON-объект: {}", short(&r)));
    };
    obj.shift_remove("aspect_ratio");
    if let Some(els) = data.pointer_mut("/compositional_deconstruction/elements").and_then(Value::as_array_mut) {
        for e in els.iter_mut() {
            if let Some(o) = e.as_object_mut() {
                o.shift_remove("bbox");
            }
        }
    }
    order_elements(&mut data);
    Ok(data.to_string())
}

/// Бриф (`{"aspect_ratio": …, "prompt": …}`) → строка `prompt`.
pub fn brief(response: &str) -> Result<String, String> {
    let r = strip_code_fences(response);
    let p = serde_json::from_str::<Value>(&r)
        .ok()
        .and_then(|v| v.get("prompt").and_then(Value::as_str).map(str::to_string))
        .filter(|p| !p.trim().is_empty());
    p.ok_or_else(|| format!("улучшатель не вернул бриф: {}", short(&r)))
}

/// Ответ улучшателя на правку (`{"target_canvas": …, "instruction_caption":
/// …}`) → `{"instruction_caption": …}` с ключами по схеме.
pub fn instruction_caption(response: &str) -> Result<String, String> {
    let r = strip_code_fences(response);
    let data: Value = serde_json::from_str(&r).map_err(|_| format!("улучшатель вернул не JSON: {}", short(&r)))?;
    let Some(c) = data.get("instruction_caption").and_then(Value::as_object) else {
        return Err(format!("улучшатель не вернул instruction_caption: {}", short(&r)));
    };
    let mut ordered = Map::new();
    for key in INSTRUCTION {
        let Some(v) = c.get(key) else { continue };
        let v = match v.as_array() {
            Some(list) => Value::Array(
                list.iter()
                    .map(|e| match e.as_object() {
                        Some(o) => Value::Object(
                            INSTRUCTION_ENTRY.iter().filter_map(|k| o.get(*k).map(|x| (k.to_string(), x.clone()))).collect(),
                        ),
                        None => e.clone(),
                    })
                    .collect(),
            ),
            None => v.clone(),
        };
        ordered.insert(key.to_string(), v);
    }
    let mut root = Map::new();
    root.insert("instruction_caption".into(), Value::Object(ordered));
    Ok(Value::Object(root).to_string())
}

fn short(s: &str) -> String {
    s.chars().take(300).collect()
}

/// Соотношение сторон `w:h` несократимой дробью, в пределах 1:6…6:1.
pub fn lowest_terms_aspect(w: usize, h: usize) -> String {
    if w > 6 * h {
        return "6:1".into();
    }
    if h > 6 * w {
        return "1:6".into();
    }
    let (mut a, mut b) = (w.max(1), h.max(1));
    while b != 0 {
        (a, b) = (b, a % b);
    }
    format!("{}:{}", w / a, h / a)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOOD: &str = r##"{"high_level_description":"a cat","style_description":{"aesthetics":"cozy","lighting":"warm","medium":"watercolor","art_style":"storybook","color_palette":["#FFAA00"]},"compositional_deconstruction":{"background":"plain","elements":[{"type":"obj","desc":"cat"},{"type":"text","text":"HI","desc":"sign","color_palette":["#000000"]}]}}"##;

    #[test]
    fn good_caption_passes() {
        assert!(verify_raw(GOOD).is_empty(), "{:?}", verify_raw(GOOD));
        assert!(check_prompt(GOOD).is_ok());
        assert!(check_prompt("a plain prompt").is_ok());
    }

    #[test]
    fn bad_caption_flags() {
        let bad = r##"{"style_description":{"photo":"x","art_style":"y"},"compositional_deconstruction":{"background":"b","elements":[{"type":"obj","bbox":[10,20,5,30],"desc":"d"},{"desc":"no type"}]}}"##;
        let w = verify_raw(bad);
        assert!(w.iter().any(|s| s.contains("both 'photo' and 'art_style'")), "{w:?}");
        assert!(w.iter().any(|s| s.contains("ymin (10) > ymax (5)")), "{w:?}");
        assert!(w.iter().any(|s| s.contains("'type' must exist")), "{w:?}");
        let order = r##"{"compositional_deconstruction":{"elements":[],"background":"b"}}"##;
        assert!(verify_raw(order).iter().any(|s| s.contains("key order")));
        assert!(check_prompt("{not json").is_err());
    }

    #[test]
    fn instruction_caption_is_reordered() {
        let resp = "```json\n{\"target_canvas\":{\"aspect_ratio\":\"1:1\"},\"instruction_caption\":{\"content_change_instructions\":[{\"desc\":\"make red\",\"type\":\"color\",\"x\":1}],\"high_level_instruction\":\"recolor\",\"content_that_stay_the_same\":[],\"style_change_instructions\":[],\"style_that_stay_the_same\":[]}}\n```";
        let c = instruction_caption(resp).unwrap();
        assert!(c.starts_with(r#"{"instruction_caption":{"high_level_instruction":"recolor","content_change_instructions":[{"type":"color","desc":"make red"}]"#), "{c}");
        assert!(verify_raw(&c).is_empty(), "{:?}", verify_raw(&c));
    }

    #[test]
    fn t2i_caption_drops_ratio_and_bbox() {
        let resp = r##"{"aspect_ratio":"16:9","high_level_description":"x","compositional_deconstruction":{"background":"b","elements":[{"desc":"cat","bbox":[1,2,3,4],"type":"obj"}]}}"##;
        let c = text_to_image_caption(resp).unwrap();
        assert_eq!(c, r#"{"high_level_description":"x","compositional_deconstruction":{"background":"b","elements":[{"type":"obj","desc":"cat"}]}}"#);
        assert_eq!(brief(r#"{"aspect_ratio":"1:1","prompt":"a cat"}"#).unwrap(), "a cat");
    }

    #[test]
    fn aspect_terms() {
        assert_eq!(lowest_terms_aspect(1920, 1080), "16:9");
        assert_eq!(lowest_terms_aspect(1000, 100), "6:1");
        assert_eq!(lowest_terms_aspect(512, 512), "1:1");
    }
}
