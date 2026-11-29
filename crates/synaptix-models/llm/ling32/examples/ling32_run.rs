//! Тестовый запуск Ling-3.2-Air: чат или бенчмарк длинного префилла (`--prefill <N> [max_tokens]`).

use std::io::Write;
use std::time::Instant;

use synaptix_core::device::Device;
use synaptix_llm_common::generate::{GenerationConfig, TokenSampler};
use synaptix_llm_ling32::Ling32Pipeline;

fn main() {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();

    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Использование: ling32_run <model.syn> [prompt | --prefill <N> [max_tokens]]");
        std::process::exit(2);
    }
    let path = &args[1];
    let prefill_mode = args.get(2).map(|s| s.as_str()) == Some("--prefill");

    let dev = Device::Cuda(0);
    let t0 = Instant::now();
    let max_seq = if prefill_mode {
        let n: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(100_000);
        let max_new: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(64);
        Some(n + max_new + 64)
    } else {
        Some(8192)
    };
    let pipe = Ling32Pipeline::load(path, dev, max_seq).expect("load");
    eprintln!("Загружено за {:.2} с (ctx_cap={})", t0.elapsed().as_secs_f64(), pipe.max_seq);

    let mut cache = pipe.new_cache().expect("cache");
    let mut cfg = GenerationConfig::default();
    cfg.temperature = 0.0;
    let v = pipe.config().text.vocab_size;

    if prefill_mode {
        let target: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(100_000);
        let max_new: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(64);
        cfg.max_new_tokens = max_new;
        let needle = "Remember this secret code: ALPHA-7392.\n";
        let filler = "The quick brown fox jumps over the lazy dog in the quiet forest under a clear sky. ";
        let question = "\nWhat was the secret code mentioned at the beginning? Answer with just the code.";
        let f_ids = pipe.encode(filler).expect("enc");
        let mut ids = Vec::with_capacity(target);
        let prefix = pipe.encode("<role>SYSTEM</role>detailed thinking off<|role_end|><role>HUMAN</role>").expect("enc");
        let needle_ids = pipe.encode(needle).expect("enc");
        let suffix = pipe.encode(&format!("{question}<|role_end|><role>ASSISTANT</role>\n<think></think>")).expect("enc");
        ids.extend_from_slice(&prefix);
        ids.extend_from_slice(&needle_ids);
        while ids.len() + suffix.len() < target {
            let need = target - suffix.len() - ids.len();
            ids.extend_from_slice(&f_ids[..need.min(f_ids.len())]);
        }
        ids.extend_from_slice(&suffix);
        eprintln!("Собран промпт: {} токенов (цель {target})", ids.len());

        let tp0 = Instant::now();
        let mut logits = pipe.prefill(&ids, &mut cache).expect("prefill");
        let pt = tp0.elapsed().as_secs_f64();

        let td0 = Instant::now();
        let mut sampler = TokenSampler::new(&cfg, &ids);
        let mut gen = Vec::new();
        for _ in 0..max_new {
            let l1d = logits.reshape(vec![v]).expect("reshape");
            let next = sampler.sample(&l1d).expect("sample");
            gen.push(next);
            let piece = pipe.decode(&[next]).unwrap_or_default();
            print!("{piece}");
            let _ = std::io::stdout().flush();
            if pipe.config().eos_ids.contains(&next) {
                break;
            }
            logits = pipe.step(next, &mut cache).expect("step");
        }
        let dt = td0.elapsed().as_secs_f64();
        println!(
            "\n---\n100K ИТОГ: prompt={} ({pt:.2} с, {:.1} tok/s), new={} ({dt:.2} с, {:.1} tok/s), zc={}/{}, graph_launches={}",
            ids.len(),
            ids.len() as f64 / pt,
            gen.len(),
            gen.len() as f64 / dt,
            pipe.model.zc_active_layers(),
            pipe.model.moe_layer_count(),
            cache.graph_launches,
        );
    } else {
        let user = args.get(2).map(|s| s.as_str()).unwrap_or("Привет! Как тебя зовут и чем ты отличаешься от других моделей? Ответь кратко.");
        let max_new: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(128);
        cfg.max_new_tokens = max_new;
        let prompt = pipe.format_prompt(None, user, false);
        let ids = pipe.encode(&prompt).expect("encode");
        let tp0 = Instant::now();
        let mut logits = pipe.prefill(&ids, &mut cache).expect("prefill");
        let pt = tp0.elapsed().as_secs_f64();

        let td0 = Instant::now();
        let mut sampler = TokenSampler::new(&cfg, &ids);
        let mut gen = Vec::new();
        for _ in 0..max_new {
            let l1d = logits.reshape(vec![v]).expect("reshape");
            let next = sampler.sample(&l1d).expect("sample");
            gen.push(next);
            let piece = pipe.decode(&[next]).unwrap_or_default();
            print!("{piece}");
            let _ = std::io::stdout().flush();
            if pipe.config().eos_ids.contains(&next) {
                break;
            }
            logits = pipe.step(next, &mut cache).expect("step");
        }
        let dt = td0.elapsed().as_secs_f64();
        println!(
            "\n---\nprompt={} ({pt:.2} с, {:.1} tok/s), new={} ({dt:.2} с, {:.1} tok/s), zc={}/{}, graph_launches={}",
            ids.len(),
            ids.len() as f64 / pt,
            gen.len(),
            gen.len() as f64 / dt,
            pipe.model.zc_active_layers(),
            pipe.model.moe_layer_count(),
            cache.graph_launches,
        );
    }
}
