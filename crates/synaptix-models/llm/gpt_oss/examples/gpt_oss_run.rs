//! Прогон GPT-OSS-120B из `.syn`-бандла на GPU:
//! `cargo run --release -p synaptix-llm-gpt-oss --example gpt_oss_run -- <bundle.syn> "<prompt>" [max_tokens]`

use std::io::Write;
use std::time::Instant;

use synaptix_core::device::Device;
use synaptix_llm_common::generate::{GenerationConfig, StreamSink};
use synaptix_llm_gpt_oss::GptOssPipeline;
use synaptix_tokenizer::Tokenizer;

struct PrintSink<'a> {
    tok: &'a synaptix_tokenizer::hf::HfTokenizer,
}

impl StreamSink for PrintSink<'_> {
    fn on_token(&mut self, id: u32) -> bool {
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

    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("Использование: {} <bundle.syn> <prompt> [max_tokens]", args[0]);
        std::process::exit(1);
    }
    let path = &args[1];
    let user_msg = &args[2];
    let max_tokens: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(128);

    let t0 = Instant::now();
    let pipe = GptOssPipeline::load(path, Device::Cuda(0), Some(4096)).expect("load gpt_oss");
    println!("Загружено за {:.2} с", t0.elapsed().as_secs_f64());

    let prompt = format!(
        "<|start|>system<|message|>You are a helpful assistant.\nReasoning: low<|end|>\
         <|start|>user<|message|>{user_msg}<|end|>\
         <|start|>assistant"
    );
    let enc = pipe.tokenizer.encode(&prompt, false).expect("encode");
    let ids = enc.ids;
    println!("Промпт: {} токенов\n---", ids.len());

    let mut cfg = GenerationConfig::default();
    cfg.max_new_tokens = max_tokens;
    cfg.temperature = 0.0;

    let mut sink = PrintSink { tok: &pipe.tokenizer };
    let (_gen, stats) = pipe.generate_streaming(&ids, &cfg, &mut sink).expect("generate");
    println!("\n---");
    let prefill_tps = if stats.prefill_ms > 0 { stats.prompt_tokens as f64 / (stats.prefill_ms as f64 / 1000.0) } else { 0.0 };
    let decode_tps = if stats.decode_ms > 0 { stats.new_tokens as f64 / (stats.decode_ms as f64 / 1000.0) } else { 0.0 };
    println!(
        "Итого: prompt={} ({} ms, {:.1} tok/s), new={} ({} ms, {:.1} tok/s), zc={}/{}",
        stats.prompt_tokens, stats.prefill_ms, prefill_tps,
        stats.new_tokens, stats.decode_ms, decode_tps,
        pipe.model.zc_active_layers(), pipe.config.num_hidden_layers,
    );
    // Второй прогон (после прогрева зеркала и слотов)
    let mut sink2 = PrintSink { tok: &pipe.tokenizer };
    let (_, stats2) = pipe.generate_streaming(&ids, &cfg, &mut sink2).expect("generate2");
    let decode_tps2 = if stats2.decode_ms > 0 { stats2.new_tokens as f64 / (stats2.decode_ms as f64 / 1000.0) } else { 0.0 };
    println!(
        "\nПрогон 2: new={} ({} ms, {:.1} tok/s), zc={}/{}",
        stats2.new_tokens, stats2.decode_ms, decode_tps2,
        pipe.model.zc_active_layers(), pipe.config.num_hidden_layers,
    );
}
