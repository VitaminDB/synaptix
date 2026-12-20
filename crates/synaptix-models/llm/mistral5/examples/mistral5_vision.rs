//! Башня зрения Mistral 5 отдельно: подготовка картинки и признаки.
//!
//!   mistral5_vision <bundle.syn> <картинка> <каталог дампа> [макс. токенов]
//!
//! В дамп: `pixels.f32` (`[3, h, w]` после нормировки), `feats.f32`
//! (`[rows·cols, H]`), `meta.json` (`h`, `w`, `rows`, `cols`) — для сверки с
//! `reference/mistral5_vision_ref.py`.

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_llm_mistral5::loader::Mistral5Weights;
use synaptix_llm_mistral5::vision::{prepare, Mistral5Vision};

fn write_f32(path: &std::path::Path, v: &[f32]) -> std::io::Result<()> {
    std::fs::write(path, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        return Err("usage: mistral5_vision <bundle.syn> <картинка> <каталог> [макс. токенов]".into());
    }
    let out = std::path::Path::new(&a[3]);
    std::fs::create_dir_all(out)?;
    let w = Mistral5Weights::open(&a[1])?;
    let cfg = w.config.vision.clone().ok_or("нет зрения")?;
    let p = prepare(std::path::Path::new(&a[2]), &cfg, a.get(4).and_then(|s| s.parse().ok()))?;
    println!("картинка {}×{} px → сетка {} строк × {} столбцов", p.w, p.h, p.rows, p.cols);
    let t = std::time::Instant::now();
    let v = Mistral5Vision::load(&w, Device::Cuda(0))?;
    println!("башня загружена за {:.1} с", t.elapsed().as_secs_f64());
    let t = std::time::Instant::now();
    let f = synaptix_core::grad::no_grad(|| v.encode(&p))?;
    let f = f.to_device(Device::Cpu)?.to_dtype(DType::F32)?;
    println!("признаки {:?} за {:.2} с", f.dims(), t.elapsed().as_secs_f64());
    write_f32(&out.join("pixels.f32"), &p.pixels)?;
    write_f32(&out.join("feats.f32"), &f.flatten_all()?.to_vec1::<f32>()?)?;
    std::fs::write(out.join("meta.json"), format!("{{\"h\": {}, \"w\": {}, \"rows\": {}, \"cols\": {}}}", p.h, p.w, p.rows, p.cols))?;
    Ok(())
}
