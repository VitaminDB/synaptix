//! Прогон Mistral 5 из `.syn`:
//! - `mistral5_run <bundle.syn> "<вопрос>"|@файл [max_tokens] [low|high|max]` — чат (жадно);
//! - `mistral5_run <bundle.syn> --ids 1,2,3 [max_tokens]` — сырые токены, топ-5
//!   логитов последней позиции и жадное продолжение (сверка с эталоном).

use std::io::Write;
use std::time::Instant;

use synaptix_core::device::Device;
use synaptix_llm_common::generate::{GenerationConfig, StreamSink};
use synaptix_llm_mistral5::Mistral5Pipeline;
use synaptix_tokenizer::Tokenizer;

struct PrintSink<'a> {
    tok: &'a synaptix_tokenizer::hf::HfTokenizer,
    ids: Vec<u32>,
}

impl StreamSink for PrintSink<'_> {
    fn on_token(&mut self, id: u32) -> bool {
        self.ids.push(id);
        if let Ok(s) = self.tok.decode(&[id], false) {
            print!("{s}");
            let _ = std::io::stdout().flush();
        }
        true
    }
}

fn main() {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        eprintln!("использование: {} <bundle.syn> (\"<вопрос>\" | --ids 1,2,3) [max_tokens] [effort]", a[0]);
        std::process::exit(2);
    }
    let t0 = Instant::now();
    let pipe = Mistral5Pipeline::load(&a[1], Device::Cuda(0), Some(32768)).expect("загрузка");
    eprintln!("загружено за {:.1} с", t0.elapsed().as_secs_f64());
    let (ids, max_new) = if a[2] == "--ids" {
        let ids: Vec<u32> = a[3].split(',').map(|x| x.trim().parse().expect("id")).collect();
        (ids, a.get(4).and_then(|s| s.parse().ok()).unwrap_or(8))
    } else {
        let effort = a.get(4).map(String::as_str).unwrap_or("high");
        // `@файл` — вопрос из файла (длинный промпт не влезает в аргумент).
        let q = match a[2].strip_prefix('@') {
            Some(path) => std::fs::read_to_string(path).expect("файл вопроса"),
            None => a[2].clone(),
        };
        let text = format!("<s>[MODEL_SETTINGS]{{\"reasoning_effort\": \"{effort}\"}}[/MODEL_SETTINGS][INST]{q}[/INST]");
        (pipe.encode(&text).expect("токены"), a.get(3).and_then(|s| s.parse().ok()).unwrap_or(256))
    };
    eprintln!("промпт: {} токенов", ids.len());
    if a[2] == "--ids" {
        let mut s = pipe.new_session(ids.len() + max_new + 1).expect("сессия");
        let (logits, _) = pipe.prefill(&mut s, &ids, &mut |_t: u32| true).expect("префилл");
        let v = logits.flatten_all().and_then(|t| t.to_vec1::<f32>()).expect("логиты");
        let mut idx: Vec<usize> = (0..v.len()).collect();
        idx.sort_by(|&x, &y| v[y].total_cmp(&v[x]));
        let top: Vec<(usize, f32)> = idx[..5].iter().map(|&i| (i, (v[i] * 1000.0).round() / 1000.0)).collect();
        println!("топ-5 последнего: {top:?}");
    }
    let cfg = GenerationConfig { max_new_tokens: max_new, temperature: 0.0, eos_token_ids: vec![2], ..Default::default() };
    // `MISTRAL5_RUN_REPEAT=N` — тот же ход N раз в одном процессе (замер на
    // прогретом зеркале экспертов: первый ход ждёт чтения их с диска).
    let repeat: usize = std::env::var("MISTRAL5_RUN_REPEAT").ok().and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
    for r in 0..repeat {
        let mut sink = PrintSink { tok: &pipe.tokenizer, ids: Vec::new() };
        let (_, st) = pipe.generate_streaming(&ids, &cfg, &mut sink).expect("генерация");
        println!();
        eprintln!("ген: {:?}", sink.ids);
        let pre = st.prompt_tokens as f64 * 1000.0 / st.prefill_ms.max(1) as f64;
        eprintln!("ход {}: префилл {} ток. за {} мс ({pre:.0} ток/с); декод {} ток. за {} мс ({:.1} ток/с)", r + 1, st.prompt_tokens, st.prefill_ms, st.new_tokens, st.decode_ms, st.new_tokens as f64 * 1000.0 / st.decode_ms.max(1) as f64);
    }
}
