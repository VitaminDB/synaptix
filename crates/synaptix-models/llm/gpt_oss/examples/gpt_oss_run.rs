//! Прогон и бенчмарк GPT-OSS-120B из `.syn`-бандла на GPU:
//! - Чат: `gpt_oss_run <bundle.syn> "<prompt>" [max_tokens]`
//! - Длинный контекст: `gpt_oss_run <bundle.syn> --prefill <N> [max_tokens]`

use std::io::Write;
use std::time::Instant;

use synaptix_core::device::Device;
use synaptix_llm_common::generate::{GenerationConfig, StreamSink};
use synaptix_llm_gpt_oss::GptOssPipeline;
use synaptix_tokenizer::Tokenizer;

struct PrintSink<'a> {
    tok: &'a synaptix_tokenizer::hf::HfTokenizer,
    quiet: bool,
}

impl StreamSink for PrintSink<'_> {
    fn on_token(&mut self, id: u32) -> bool {
        if !self.quiet {
            if let Ok(s) = self.tok.decode(&[id], false) {
                print!("{s}");
                let _ = std::io::stdout().flush();
            }
        }
        true
    }
}

fn main() {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();

    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("Использование: {} <bundle.syn> (<prompt> | --prefill <N>) [max_tokens]", args[0]);
        std::process::exit(1);
    }
    let path = &args[1];

    if args[2] == "--prefill" {
        let target_len: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(100_000);
        let max_tokens: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(32);
        let ctx_cap = (target_len + max_tokens + 64).min(131_072);

        let t0 = Instant::now();
        let pipe = GptOssPipeline::load(path, Device::Cuda(0), Some(ctx_cap)).expect("load gpt_oss");
        println!("Загружено за {:.2} с (ctx_cap={ctx_cap})", t0.elapsed().as_secs_f64());

        // Собираем промпт ровно на target_len токенов с «иголкой» в начале и вопросом в конце.
        let head = "<|start|>system<|message|>You are a helpful assistant.\nReasoning: low<|end|>\
                    <|start|>user<|message|>Remember this secret code: ALPHA-7392.\n";
        let filler = "The quick brown fox jumps over the lazy dog near the quiet river bank. ";
        let tail = "\nWhat was the secret code mentioned at the beginning? Answer with just the code.<|end|><|start|>assistant";

        let head_ids = pipe.tokenizer.encode(head, false).expect("enc").ids;
        let fill_ids = pipe.tokenizer.encode(filler, false).expect("enc").ids;
        let tail_ids = pipe.tokenizer.encode(tail, false).expect("enc").ids;

        let mut ids = Vec::with_capacity(target_len);
        ids.extend_from_slice(&head_ids);
        let need_fill = target_len.saturating_sub(head_ids.len() + tail_ids.len());
        while ids.len() - head_ids.len() + fill_ids.len() <= need_fill {
            ids.extend_from_slice(&fill_ids);
        }
        let rem = need_fill.saturating_sub(ids.len() - head_ids.len());
        ids.extend_from_slice(&fill_ids[..rem]);
        ids.extend_from_slice(&tail_ids);
        println!("Собран промпт: {} токенов (цель {target_len})", ids.len());

        let mut session = pipe.new_session(ctx_cap).expect("session");
        let mut cfg = GenerationConfig::default();
        cfg.max_new_tokens = max_tokens;
        cfg.temperature = 0.0;

        let mut sink = PrintSink { tok: &pipe.tokenizer, quiet: false };
        let (_, stats, _) = pipe
            .generate_cached_streaming(&mut session, &ids, &cfg, &mut sink)
            .expect("generate");
        println!("\n---");
        let ptps = if stats.prefill_ms > 0 { stats.prompt_tokens as f64 / (stats.prefill_ms as f64 / 1000.0) } else { 0.0 };
        let dtps = if stats.decode_ms > 0 { stats.new_tokens as f64 / (stats.decode_ms as f64 / 1000.0) } else { 0.0 };
        println!(
            "100K ИТОГ: prompt={} ({:.2} с, {:.1} tok/s), new={} ({:.2} с, {:.1} tok/s), zc={}/{}, graph_launches={}",
            stats.prompt_tokens, stats.prefill_ms as f64 / 1000.0, ptps,
            stats.new_tokens, stats.decode_ms as f64 / 1000.0, dtps,
            pipe.model.zc_active_layers(), pipe.config.num_hidden_layers,
            session.cache.graph_launches,
        );
        return;
    }

    let user_msg = &args[2];
    let max_tokens: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(80);
    let raw_prompt = if user_msg.starts_with('@') {
        Some(std::fs::read_to_string(&user_msg[1..]).expect("read raw prompt"))
    } else {
        None
    };

    let t0 = Instant::now();
    let pipe = GptOssPipeline::load(path, Device::Cuda(0), Some(32768)).expect("load gpt_oss");
    println!("Загружено за {:.2} с", t0.elapsed().as_secs_f64());

    let prompt = raw_prompt.unwrap_or_else(|| format!(
        "<|start|>system<|message|>You are a helpful assistant.\nReasoning: low<|end|>\
         <|start|>user<|message|>{user_msg}<|end|>\
         <|start|>assistant"
    ));
    let ids = pipe.tokenizer.encode(&prompt, false).expect("encode").ids;
    println!("Промпт: {} токенов\n---", ids.len());

    let mut session = pipe.new_session(ids.len() + max_tokens + 64).expect("session");
    let mut cfg = GenerationConfig::default();
    cfg.max_new_tokens = max_tokens;
    cfg.temperature = 0.0;

    let mut sink = PrintSink { tok: &pipe.tokenizer, quiet: false };
    let (_, stats, _) = pipe
        .generate_cached_streaming(&mut session, &ids, &cfg, &mut sink)
        .expect("generate");
    println!("\n---");
    let prefill_tps = if stats.prefill_ms > 0 { stats.prompt_tokens as f64 / (stats.prefill_ms as f64 / 1000.0) } else { 0.0 };
    let decode_tps = if stats.decode_ms > 0 { stats.new_tokens as f64 / (stats.decode_ms as f64 / 1000.0) } else { 0.0 };
    println!(
        "Прогон 1: prompt={} ({} ms, {:.1} tok/s), new={} ({} ms, {:.1} tok/s), zc={}/{}, graph_launches={}",
        stats.prompt_tokens, stats.prefill_ms, prefill_tps,
        stats.new_tokens, stats.decode_ms, decode_tps,
        pipe.model.zc_active_layers(), pipe.config.num_hidden_layers,
        session.cache.graph_launches,
    );

    // Прогон 2 на той же сессии (граф уже захвачен!)
    session.invalidate();
    let prev_launches = session.cache.graph_launches;
    let mut sink2 = PrintSink { tok: &pipe.tokenizer, quiet: true };
    let (_, stats2, _) = pipe
        .generate_cached_streaming(&mut session, &ids, &cfg, &mut sink2)
        .expect("generate2");
    let decode_tps2 = if stats2.decode_ms > 0 { stats2.new_tokens as f64 / (stats2.decode_ms as f64 / 1000.0) } else { 0.0 };
    println!(
        "Прогон 2 (с CUDA-графом): new={} ({} ms, {:.1} tok/s), zc={}/{}, graph_launches=+{}",
        stats2.new_tokens, stats2.decode_ms, decode_tps2,
        pipe.model.zc_active_layers(), pipe.config.num_hidden_layers,
        session.cache.graph_launches - prev_launches,
    );
}
