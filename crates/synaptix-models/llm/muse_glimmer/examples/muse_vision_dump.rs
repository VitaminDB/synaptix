//! Дамп препроцессинга и признаков зрения для сверки с эталоном
//! (`reference/muse15_vision_ref.py`): `pixels.f32` (патчи), `feats.f32`
//! (признаки после проекции и нормы), `meta.json` (сетка).
//!
//!   muse_vision_dump <бандл .syn> <картинка> <каталог>

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_llm_muse_glimmer::{prepare_image, BundleVisionWeights, MuseWeights, VisionTower};

fn dump(t: &Tensor, path: &str) {
    let v = t.to_dtype(DType::F32).and_then(|t| t.flatten_all()).and_then(|t| t.to_vec1::<f32>()).unwrap();
    std::fs::write(path, bytemuck_cast(&v)).unwrap();
}

fn bytemuck_cast(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn main() {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let a: Vec<String> = std::env::args().collect();
    let (bundle, image, out) = (&a[1], &a[2], &a[3]);
    let dev = Device::Cuda(0);
    let w = MuseWeights::load(bundle, dev, DType::BF16).unwrap();
    let cfg = w.config.vision.clone().expect("зрение в конфиге");
    let vw = BundleVisionWeights::open(bundle, dev).unwrap();
    let tower = VisionTower::build(cfg.clone(), w.config.rms_norm_eps, &vw, dev, DType::BF16).unwrap();
    let p = prepare_image(image, &cfg, dev).unwrap();
    dump(&p.patches, &format!("{out}/pixels.f32"));
    let f = synaptix_core::grad::no_grad(|| tower.forward(&p.patches, p.grid)).unwrap();
    dump(&f, &format!("{out}/feats.f32"));
    let meta = format!(r#"{{"t": {}, "h": {}, "w": {}, "feats": {:?}}}"#, p.grid.t, p.grid.h, p.grid.w, f.dims());
    std::fs::write(format!("{out}/meta.json"), &meta).unwrap();
    println!("{meta}");
}
