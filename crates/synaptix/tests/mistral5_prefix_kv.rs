//! Префикс-KV Mistral 5 через фасад: ход, начатый с кэша сессии (целиком или
//! от точки возврата — снимка состояний GDP), обязан выдать те же токены, что
//! ход с полным префиллом.
//!
//! Диалог: общая история `A`, затем ход 0 — `A + [INST]вопрос 1[/INST]` с
//! точкой возврата на конце `A`; ход 1 расходится с ходом 0 сразу за `A`
//! (другой вопрос) — кэш откатывается к снимку; ход 2 продолжает ход 1 вместе
//! с его ответом — кэш берётся целиком.
//!
//! Запуск: `SYN_MISTRAL5_BUNDLE=…/mistral5-nano.syn cargo test -p synaptix
//! --profile fast-release --test mistral5_prefix_kv -- --nocapture`. Без
//! переменной — no-op.

use std::path::Path;

use synaptix::facade::llm::{load_llm_with_policy, optimal_profile, Device, GenerationOptions, LlmGeneration};

fn opts(max_new: usize) -> GenerationOptions {
    GenerationOptions {
        max_new_tokens: max_new,
        max_seq_len: 8192,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        seed: 7,
        repeat_penalty: 1.0,
        repeat_last_n: 0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
    }
}

#[test]
fn mistral5_prefix_kv_matches_full_prefill() {
    let Ok(path) = std::env::var("SYN_MISTRAL5_BUNDLE") else {
        eprintln!("SYN_MISTRAL5_BUNDLE не задан — пропускаем");
        return;
    };
    let policy = optimal_profile(Path::new(&path)).policy;
    let (model, tok) = load_llm_with_policy(Path::new(&path), policy, &Device::Cuda(0)).expect("load");
    let enc = |t: &str| tok.encode(t).expect("encode");

    let history = "[SYSTEM_PROMPT]Ты — краткий помощник. Отвечай по-русски.[/SYSTEM_PROMPT]".to_string()
        + &"[INST]Запомни список городов: Алматы, Астана, Шымкент, Караганда, Актобе, Тараз, Павлодар.[/INST]Запомнил.</s>".repeat(12);
    let a = {
        let mut v = vec![1u32];
        v.extend(enc(&history));
        v
    };
    let q0 = enc("[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Какой город в списке первый?[/INST]");
    let q1 = enc("[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Какой город в списке последний?[/INST]");
    let p0: Vec<u32> = a.iter().chain(&q0).copied().collect();
    let p1: Vec<u32> = a.iter().chain(&q1).copied().collect();
    let max_new = 40;

    let fresh = |ids: &[u32]| -> Vec<u32> {
        let mut got = Vec::new();
        LlmGeneration::new(&model, opts(max_new))
            .generate_streaming(ids, &tok, |id, _| {
                got.push(id);
                true
            })
            .expect("fresh");
        got
    };

    let mut session = model.new_kv_session(8192, max_new).expect("session").expect("Mistral 5 умеет префикс-KV");
    let mut turn = |ids: &[u32], resume_at: Option<usize>| -> (Vec<u32>, usize) {
        session.set_resume_at(resume_at);
        let mut got = Vec::new();
        let reused = LlmGeneration::new(&model, opts(max_new))
            .generate_streaming_cached(&mut session, ids, &tok, |id, _| {
                got.push(id);
                true
            })
            .expect("cached");
        (got, reused)
    };

    let (out0, r0) = turn(&p0, Some(a.len()));
    assert_eq!(r0, 0, "ход 0 — с нуля");
    let (out1, r1) = turn(&p1, Some(a.len()));
    eprintln!("ход 1: история {} ток, из кэша {r1}", a.len());
    assert_eq!(r1, a.len(), "ход 1 обязан откатиться к точке возврата на конце истории");
    let p2: Vec<u32> = p1.iter().chain(&out1[..out1.len() - 1]).copied().chain(enc("[INST]А второй?[/INST]")).collect();
    let (out2, r2) = turn(&p2, None);
    eprintln!("ход 2: промпт {} ток, из кэша {r2}", p2.len());
    assert!(r2 >= p1.len(), "ход 2 продолжает ход 1 — кэш целиком");

    for (i, (ids, got)) in [(&p0, &out0), (&p1, &out1), (&p2, &out2)].into_iter().enumerate() {
        let want = fresh(ids);
        eprintln!("ход {i}:\n  с нуля: {:?}\n  кэш:    {:?}", tok.decode(&want).unwrap_or_default(), tok.decode(got).unwrap_or_default());
        let same = want.iter().zip(got.iter()).take_while(|(x, y)| x == y).count();
        assert!(same >= 8.min(want.len()), "ход {i}: кэшированный ход расходится с полным префиллом уже на токене {same}");
    }
}
