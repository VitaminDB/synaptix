//! `mistral5_convert <каталог оригинала> <out.syn>` — упаковка без переквантования.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 3 {
        eprintln!("использование: mistral5_convert <каталог оригинала> <out.syn>");
        std::process::exit(2);
    }
    let t0 = std::time::Instant::now();
    match synaptix_llm_mistral5::convert::convert(std::path::Path::new(&a[1]), std::path::Path::new(&a[2]), None) {
        Ok(r) => {
            use std::sync::atomic::Ordering::Relaxed;
            let s = &r.stats;
            let n = s.mxfp8_elems.load(Relaxed).max(1);
            eprintln!("готово за {:.0} с: тензоров {}, MXFP8 {}, стопок экспертов {}", t0.elapsed().as_secs_f64(), r.tensors, r.mxfp8, r.expert_stacks);
            eprintln!("MXFP8 (округление RNE по заводской шкале, как vLLM): изменилось {} из {} значений ({:.2e}), насыщено {}, шкал не степени 2: {}", s.off_grid.load(Relaxed), n, s.off_grid.load(Relaxed) as f64 / n as f64, s.saturated.load(Relaxed), s.bad_scales.load(Relaxed));
        }
        Err(e) => {
            eprintln!("ошибка: {e}");
            std::process::exit(1);
        }
    }
}
