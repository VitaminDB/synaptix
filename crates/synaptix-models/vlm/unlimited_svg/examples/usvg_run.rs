//! Картинка → SVG.
//!
//! cargo run --profile fast-release -p synaptix-vlm-unlimited-svg --example usvg_run -- \
//!     model.syn image.png out.svg [max_tokens] [temperature]

use std::io::Write;
use std::path::PathBuf;

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_vlm_unlimited_svg::{default_generation, extract_svg, prepare, UnlimitedSvg};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (bundle, image, out) = (PathBuf::from(&args[1]), PathBuf::from(&args[2]), PathBuf::from(&args[3]));
    let mut cfg = default_generation();
    if let Some(n) = args.get(4) {
        cfg.max_new_tokens = n.parse().unwrap();
    }
    if let Some(t) = args.get(5) {
        cfg.temperature = t.parse().unwrap();
    }
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let t0 = std::time::Instant::now();
    let m = UnlimitedSvg::load_with(&bundle, Device::Cuda(0), DType::BF16, mlp_w()).unwrap();
    eprintln!("загрузка {:.1} с", t0.elapsed().as_secs_f32());
    let pix = prepare(&image).unwrap();
    let t0 = std::time::Instant::now();
    let mut n = 0usize;
    let mut sink = |_t: u32| {
        n += 1;
        if n % 1000 == 0 {
            eprint!("\r{n} ток");
            let _ = std::io::stderr().flush();
        }
        true
    };
    let prof = std::env::var("USVG_PROF").is_ok();
    synaptix_llm_common::model::set_decode_prof(prof);
    let te = std::time::Instant::now();
    let img = synaptix_core::grad::no_grad(|| m.encoder.encode(&pix)).unwrap();
    let _ = synaptix_core::device::cuda::synchronize_all(0);
    let enc_ms = te.elapsed().as_millis();
    let (ids, stats) = m.generate_from_image(&img, &cfg, &mut sink).unwrap();
    let total = t0.elapsed().as_secs_f32();
    let text = m.decode(&ids).unwrap();
    eprintln!(
        "\n{} ток за {total:.1} с: энкодер {enc_ms} мс, префилл {} мс, декод {} мс ({:.0} ток/с)",
        stats.new_tokens,
        stats.prefill_ms,
        stats.decode_ms,
        stats.new_tokens as f64 * 1000.0 / stats.decode_ms.max(1) as f64
    );
    if prof {
        eprintln!("{}", synaptix_llm_common::model::decode_prof_report_and_clear());
    }
    std::fs::write(out.with_extension("txt"), &text).unwrap();
    let raw: Vec<u8> = ids.iter().flat_map(|t| t.to_le_bytes()).collect();
    std::fs::write(out.with_extension("ids"), raw).unwrap();
    match extract_svg(&text) {
        Some(svg) => {
            std::fs::write(&out, svg).unwrap();
            eprintln!("SVG: {} ({} байт)", out.display(), svg.len());
        }
        None => eprintln!("SVG не закончен — сырой ответ в {}", out.with_extension("txt").display()),
    }
}

/// `USVG_MLP=mxfp8|nvfp4` — квант экспертов при загрузке.
fn mlp_w() -> DType {
    match std::env::var("USVG_MLP").as_deref() {
        Ok("mxfp8") => DType::MXFP8,
        Ok("nvfp4") => DType::NVFP4,
        _ => DType::BF16,
    }
}
