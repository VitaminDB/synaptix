use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use synaptix_core::device::Device;
use synaptix_llm_common::generate::{GenerationConfig, StreamSink};
use synaptix_llm_mistral5::{Mistral5LoadOptions, Mistral5ModelOptions, Mistral5Pipeline};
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
    let raw: Vec<String> = std::env::args().collect();
    if raw.len() < 3 {
        eprintln!(
            "использование: {} <bundle.syn> (\"<вопрос>\" | --ids 1,2,3) [max_tokens] [effort] [--repeat N] [--mtp N] [--dump DIR] [--topk N] [--quant-gdp|--no-quant-gdp] [--quant-lm-head|--no-quant-lm-head] [--temp F] [--min-p F]",
            raw[0]
        );
        std::process::exit(2);
    }

    let mut pos = Vec::new();
    let mut repeat: usize = 1;
    let mut mtp_depth: Option<usize> = None;
    let mut model_opts = Mistral5ModelOptions::default();
    let mut ids_arg: Option<String> = None;
    let mut temperature: f32 = 0.0;
    let mut min_p: f32 = 0.0;

    let mut i = 1;
    while i < raw.len() {
        match raw[i].as_str() {
            "--ids" => {
                i += 1;
                ids_arg = raw.get(i).cloned();
            }
            "--repeat" => {
                i += 1;
                repeat = raw.get(i).and_then(|s| s.parse().ok()).unwrap_or(1).max(1);
            }
            "--mtp" => {
                i += 1;
                mtp_depth = raw.get(i).and_then(|s| s.parse().ok());
            }
            "--dump" => {
                i += 1;
                model_opts.dump_dir = raw.get(i).map(PathBuf::from);
            }
            "--topk" => {
                i += 1;
                model_opts.topk_override = raw.get(i).and_then(|s| s.parse().ok());
            }
            "--quant-gdp" => model_opts.quant_gdp_mxfp8 = true,
            "--no-quant-gdp" => model_opts.quant_gdp_mxfp8 = false,
            "--quant-lm-head" => model_opts.quant_lm_head_mxfp8 = true,
            "--no-quant-lm-head" => model_opts.quant_lm_head_mxfp8 = false,
            "--temp" => {
                i += 1;
                temperature = raw.get(i).and_then(|s| s.parse().ok()).unwrap_or(0.0);
            }
            "--min-p" => {
                i += 1;
                min_p = raw.get(i).and_then(|s| s.parse().ok()).unwrap_or(0.0);
            }
            _ => pos.push(raw[i].clone()),
        }
        i += 1;
    }

    let opts = Mistral5LoadOptions {
        max_seq: Some(32768),
        mtp_depth,
        prefill_chunk: None,
        model: model_opts,
    };
    let t0 = Instant::now();
    let pipe = Mistral5Pipeline::load_with_options(&pos[0], Device::Cuda(0), opts).expect("загрузка");
    eprintln!("загружено за {:.1} с", t0.elapsed().as_secs_f64());

    let is_ids = ids_arg.is_some();
    let (ids, max_new) = if let Some(spec) = ids_arg {
        let ids: Vec<u32> = spec.split(',').map(|x| x.trim().parse().expect("id")).collect();
        let max_new = pos.get(1).and_then(|s| s.parse().ok()).unwrap_or(8);
        (ids, max_new)
    } else {
        let effort = pos.get(3).map(String::as_str).unwrap_or("high");
        let q = match pos[1].strip_prefix('@') {
            Some(path) => std::fs::read_to_string(path).expect("файл вопроса"),
            None => pos[1].clone(),
        };
        let text = format!("<s>[MODEL_SETTINGS]{{\"reasoning_effort\": \"{effort}\"}}[/MODEL_SETTINGS][INST]{q}[/INST]");
        let max_new = pos.get(2).and_then(|s| s.parse().ok()).unwrap_or(256);
        (pipe.encode(&text).expect("токены"), max_new)
    };
    eprintln!("промпт: {} токенов", ids.len());

    if is_ids {
        let mut s = pipe.new_session(ids.len() + max_new + 1).expect("сессия");
        let (logits, _) = pipe.prefill(&mut s, &ids, &mut |_t: u32| true).expect("префилл");
        let v = logits.flatten_all().and_then(|t| t.to_vec1::<f32>()).expect("логиты");
        let mut idx: Vec<usize> = (0..v.len()).collect();
        idx.sort_by(|&x, &y| v[y].total_cmp(&v[x]));
        let top: Vec<(usize, f32)> = idx[..5].iter().map(|&j| (j, (v[j] * 1000.0).round() / 1000.0)).collect();
        println!("топ-5 последнего: {top:?}");
    }

    let cfg = GenerationConfig {
        max_new_tokens: max_new,
        temperature,
        top_p: 1.0,
        top_k: 0,
        min_p,
        eos_token_ids: vec![2],
        ..Default::default()
    };
    for r in 0..repeat {
        let mut sink = PrintSink { tok: &pipe.tokenizer, ids: Vec::new() };
        let (_, st) = pipe.generate_streaming(&ids, &cfg, &mut sink).expect("генерация");
        println!();
        eprintln!("ген: {:?}", sink.ids);
        let pre = st.prompt_tokens as f64 * 1000.0 / st.prefill_ms.max(1) as f64;
        let (hits, total) = pipe.model.zc_stats();
        let hit_pct = if total > 0 { 100.0 * hits as f64 / total as f64 } else { 0.0 };
        eprintln!(
            "ход {}: префилл {} ток. за {} мс ({pre:.0} ток/с); декод {} ток. за {} мс ({:.1} ток/с); zc hit {hits}/{total} ({hit_pct:.1}%)",
            r + 1,
            st.prompt_tokens,
            st.prefill_ms,
            st.new_tokens,
            st.decode_ms,
            st.new_tokens as f64 * 1000.0 / st.decode_ms.max(1) as f64
        );
    }
}
