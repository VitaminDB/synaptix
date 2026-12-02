//! `synaptix svg` — растровая картинка → SVG (Unlimited-SVG).

use std::io::Write;
use std::path::Path;

use synaptix_core::dtype::DType;
use synaptix_vlm_unlimited_svg::{default_generation, extract_svg, prepare, UnlimitedSvg};

use crate::commands::device;

type R<T> = Result<T, Box<dyn std::error::Error>>;

#[allow(clippy::too_many_arguments)]
pub fn run(
    model: &Path,
    image: &Path,
    output: &Path,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    seed: u64,
    device_name: &str,
) -> R<()> {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let dev = device::resolve(device_name);
    let t0 = std::time::Instant::now();
    let m = UnlimitedSvg::load(model, dev, DType::BF16)?;
    eprintln!("synaptix svg: модель загружена за {:.1} с", t0.elapsed().as_secs_f32());
    let pix = prepare(image)?;
    let mut cfg = default_generation();
    cfg.max_new_tokens = max_tokens;
    cfg.temperature = temperature;
    cfg.top_p = top_p;
    cfg.seed = seed;
    let t0 = std::time::Instant::now();
    let mut n = 0usize;
    let mut sink = |_t: u32| {
        n += 1;
        if n % 500 == 0 {
            eprint!("\r  {n} токенов");
            let _ = std::io::stderr().flush();
        }
        true
    };
    let (ids, stats) = m.generate(&pix, &cfg, &mut sink)?;
    let text = m.decode(&ids)?;
    let secs = t0.elapsed().as_secs_f32();
    eprintln!(
        "\r  {} токенов за {secs:.1} с ({:.0} ток/с декода)",
        stats.new_tokens,
        stats.new_tokens as f64 * 1000.0 / stats.decode_ms.max(1) as f64
    );
    match extract_svg(&text) {
        Some(svg) => {
            std::fs::write(output, svg)?;
            eprintln!("synaptix svg: {} → {} ({} байт)", image.display(), output.display(), svg.len());
            Ok(())
        }
        None => {
            let raw = output.with_extension("txt");
            std::fs::write(&raw, &text)?;
            Err(format!(
                "SVG не закончен за {} токенов (увеличьте --max-tokens или поднимите --temperature); сырой ответ — {}",
                stats.new_tokens,
                raw.display()
            )
            .into())
        }
    }
}
