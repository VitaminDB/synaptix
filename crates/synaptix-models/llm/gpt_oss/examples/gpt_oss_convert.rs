//! Конвертер HuggingFace `openai/gpt-oss-120b` → `.syn`-бандл:
//! `cargo run --release -p synaptix-llm-gpt-oss --example gpt_oss_convert -- <hf_dir> <out.syn> [bundle_id]`

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use synaptix_bundle::ProgressEvent;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("Использование: {} <hf_dir> <out.syn> [bundle_id]", args[0]);
        std::process::exit(1);
    }
    let hf_dir = PathBuf::from(&args[1]);
    let out_syn = PathBuf::from(&args[2]);
    let id = args.get(3).map(String::as_str).unwrap_or("gpt-oss-120b");

    let total = Arc::new(AtomicU64::new(1));
    let done = Arc::new(AtomicU64::new(0));
    let last_pct = Arc::new(AtomicU64::new(0));
    let (t, d, l) = (total.clone(), done.clone(), last_pct.clone());
    let cb = Arc::new(move |ev: ProgressEvent| match ev {
        ProgressEvent::Plan { total_bytes, total_items, payload_bytes } => {
            t.store(total_bytes.max(1), Ordering::Relaxed);
            println!("План: {total_items} чанков, payload {:.2} ГБ", payload_bytes as f64 / 1e9);
        }
        ProgressEvent::ItemStart { index, name, bytes } => {
            println!("  [{index}] {name} — {:.2} ГБ", bytes as f64 / 1e9);
        }
        ProgressEvent::Bytes { delta } => {
            let cur = d.fetch_add(delta, Ordering::Relaxed) + delta;
            let tot = t.load(Ordering::Relaxed);
            let pct = cur * 100 / tot.max(1);
            if pct > l.load(Ordering::Relaxed) {
                l.store(pct, Ordering::Relaxed);
                println!("    {pct}% ({:.1}/{:.1} ГБ)", cur as f64 / 1e9, tot as f64 / 1e9);
            }
        }
        ProgressEvent::ItemDone { .. } => {}
        ProgressEvent::Finalizing => println!("Финализация бандла..."),
        ProgressEvent::Done => println!("Готово!"),
    });

    if let Err(e) = synaptix_llm_gpt_oss::convert::convert_hf_to_syn(&hf_dir, &out_syn, id, Some(cb)) {
        eprintln!("Ошибка конвертации: {e}");
        std::process::exit(1);
    }
}
