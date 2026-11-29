//! Конвертер HF `inclusionAI/Ling-3.2-air` → `.syn` (NVFP4 эксперты + MXFP8 плотные/внимание/shared/lm_head).

use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("Использование: ling32_convert <hf_dir> <out.syn>");
        std::process::exit(2);
    }
    let hf_dir = PathBuf::from(&args[1]);
    let out = PathBuf::from(&args[2]);
    let t0 = Instant::now();
    if let Err(e) = synaptix_llm_ling32::convert_hf_to_syn(&hf_dir, &out) {
        eprintln!("Ошибка конвертации: {e}");
        std::process::exit(1);
    }
    let sz = std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0);
    eprintln!(
        "Готово: {} ({:.2} ГБ) за {:.1} с",
        out.display(),
        sz as f64 / 1e9,
        t0.elapsed().as_secs_f64()
    );
}
