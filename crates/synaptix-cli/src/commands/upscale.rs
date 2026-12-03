//! `synaptix upscale` — улучшение/увеличение картинки (Kandinsky ImageSR 2.0).

use std::io::Write;
use std::path::Path;

use synaptix_core::dtype::DType;
use synaptix_image_kandinsky_sr::{image, KandinskySr};

use crate::commands::device;

type R<T> = Result<T, Box<dyn std::error::Error>>;

pub fn run(model: &Path, input: &Path, output: &Path, factor: usize, creativity: u8, device_name: &str) -> R<()> {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let dev = device::resolve(device_name);
    let t0 = std::time::Instant::now();
    let m = KandinskySr::load(model, dev, DType::BF16)?;
    eprintln!("synaptix upscale: модель загружена за {:.1} с", t0.elapsed().as_secs_f32());
    let img = image::load(input)?;
    let t = m.timestep(factor, creativity)?;
    let (out, st) = m.upscale(&img, factor, t, &mut |d, n| {
        eprint!("\r  плитка {d}/{n}");
        let _ = std::io::stderr().flush();
    })?;
    eprintln!();
    out.to_rgb8().save(output)?;
    eprintln!(
        "synaptix upscale: {} ({}×{}) → {} ({}×{}), ×{factor}, креативность {creativity} (t = {t}), {} плиток за {:.1} с",
        input.display(),
        img.w,
        img.h,
        output.display(),
        out.w,
        out.h,
        st.tiles,
        st.total_ms / 1e3
    );
    Ok(())
}
