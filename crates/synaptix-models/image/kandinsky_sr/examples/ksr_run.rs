//! Прогон Kandinsky ImageSR 2.0 с замерами.
//!
//! `ksr_run model.syn|dir in.png out.png [множитель=4] [креативность=4]`
//! Env: `KSR_T=<t>` — шаг напрямую вместо креативности, `KSR_DEVICE=cpu`.

use std::time::Instant;

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_image_kandinsky_sr::{image, KandinskySr};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("ksr_run model in.png out.png [factor] [creativity]");
        std::process::exit(2);
    }
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let factor: usize = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(4);
    let creativity: u8 = a.get(5).map(|s| s.parse().unwrap()).unwrap_or(4);
    let dev = if std::env::var("KSR_DEVICE").as_deref() == Ok("cpu") { Device::Cpu } else { Device::Cuda(0) };
    let dt = if std::env::var("KSR_DTYPE").as_deref() == Ok("f32") { DType::F32 } else { DType::BF16 };
    let t0 = Instant::now();
    let m = KandinskySr::load(&a[1], dev, dt).unwrap();
    eprintln!("загрузка: {:.2} с", t0.elapsed().as_secs_f64());
    let img = image::load(std::path::Path::new(&a[2])).unwrap();
    let t = match std::env::var("KSR_T") {
        Ok(s) => s.parse().unwrap(),
        Err(_) => m.timestep(factor, creativity).unwrap(),
    };
    eprintln!("вход {}×{}, ×{factor}, t = {t}", img.w, img.h);
    let runs: usize = std::env::var("KSR_RUNS").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    for run in 0..runs {
        let (out, st) = m
            .upscale(&img, factor, t, &mut |d, n| eprint!("\r  плитка {d}/{n}"))
            .unwrap();
        eprintln!();
        eprintln!(
            "прогон {run}: {} плиток, всего {:.2} с: бикубика {:.0} мс, VAE-энкодер {:.0} мс, DiT {:.0} мс, VAE-декодер {:.0} мс",
            st.tiles,
            st.total_ms / 1e3,
            st.resize_ms,
            st.encode_ms,
            st.dit_ms,
            st.decode_ms
        );
        if run + 1 == runs {
            out.to_rgb8().save(&a[3]).unwrap();
            eprintln!("→ {} ({}×{})", a[3], out.w, out.h);
        }
    }
}
