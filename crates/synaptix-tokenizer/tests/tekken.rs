//! `tekken.json` (Mistral) через HF-BPE против эталона `mistral_common`
//! (`Tekkenizer.encode(text, bos=False, eos=False)`, фикстура `tekken_ref.json`).
//! Сам `tekken.json` лежит вне репозитория (`SYN_TEKKEN`): без него — пропуск.

use std::path::PathBuf;

use serde_json::Value;
use synaptix_tokenizer::tokenizer::Tokenizer;
use synaptix_tokenizer::TiktokenTokenizer;

fn tekken_path() -> Option<PathBuf> {
    let p = std::env::var_os("SYN_TEKKEN").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("Storage/Нейросети/Модели/_hf/NemoChonk-Nano-95B-A7B-Preview/tekken.json")
    });
    p.is_file().then_some(p)
}

#[test]
fn tekken_matches_mistral_common() {
    let Some(path) = tekken_path() else {
        eprintln!("нет tekken.json — пропуск");
        return;
    };
    let tk = TiktokenTokenizer::from_tekken_json(&path).expect("tekken.json");
    let hf = tk.hf();
    let refs: Vec<Value> = serde_json::from_str(include_str!("fixtures/tekken_ref.json")).unwrap();
    let mut bad = 0;
    for r in &refs {
        let text = r["text"].as_str().unwrap();
        // mistral_common кодирует спецтокены в тексте буквально; в чате их
        // строки приходят из шаблона и должны стать спецтокенами — пропуск.
        if text.contains("[INST]") {
            continue;
        }
        let want: Vec<u32> = r["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let got = hf.encode(text, false).unwrap().ids.clone();
        if got != want {
            bad += 1;
            let i = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
            eprintln!("расхождение в {:?}…: позиция {i}, наше {:?}, эталон {:?}", &text.chars().take(40).collect::<String>(), &got[i..(i + 5).min(got.len())], &want[i..(i + 5).min(want.len())]);
        }
        let back = hf.decode(&want, false).unwrap();
        assert_eq!(back, text, "decode");
    }
    assert_eq!(bad, 0, "текстов с расхождением: {bad}");
    // Разметка размышлений и вызовов видна при декоде без спецтокенов, BOS — нет.
    let ids = hf.encode("<s>[THINK]x[/THINK][TOOL_CALLS]f[ARGS]{}", false).unwrap().ids.clone();
    assert_eq!(hf.decode(&ids, true).unwrap(), "[THINK]x[/THINK][TOOL_CALLS]f[ARGS]{}");
    // Спецтокены шаблона.
    let ids = hf.encode("<s>[INST]Hi[/INST]", false).unwrap().ids.clone();
    assert_eq!(&ids[..2], &[1, 3]);
    assert_eq!(*ids.last().unwrap(), 4);
}
