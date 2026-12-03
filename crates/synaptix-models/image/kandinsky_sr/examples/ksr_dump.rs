//! Выгрузка промежуточных тензоров одной плитки для сверки с эталоном
//! (`reference/ksr_ref.py`).
//!
//! `ksr_dump model in.png out.safetensors [множитель=4] [креативность=4]`
//! Вход — картинка не больше плитки LQ (одна плитка). Пишет `pixels`
//! (плитка после бикубики, `[1,3,T,T]`), `lq`, `v` (выход DiT), `out`
//! (декод, [0, 1]) — все F32. `KSR_DTYPE=f32` — DiT в F32.

use std::collections::HashMap;

use safetensors::tensor::{Dtype, TensorView};
use synaptix_core::{device::Device, dtype::DType, grad::no_grad, tensor::Tensor};
use synaptix_image_kandinsky_sr::{image, KandinskySr};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let factor: usize = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(4);
    let creativity: u8 = a.get(5).map(|s| s.parse().unwrap()).unwrap_or(4);
    let dt = if std::env::var("KSR_DTYPE").as_deref() == Ok("f32") { DType::F32 } else { DType::BF16 };
    let m = KandinskySr::load(&a[1], Device::Cuda(0), dt).unwrap();
    let img = image::load(std::path::Path::new(&a[2])).unwrap();
    let tile = m.pipe.tile_size;
    let lq_tile = tile / factor;
    let img = image::pad_to_min(&img, lq_tile).crop(0, 0, lq_tile, lq_tile);
    let px = if factor == 1 { img } else { image::resize_bicubic(&img, tile, tile) };
    let t = m.timestep(factor, creativity).unwrap();
    let ti = m.dit.config().timestep_index(t).unwrap();
    let (lq, v, out) = no_grad(|| -> synaptix_image_kandinsky_sr::Result<(Tensor, Tensor, _)> {
        let lq = m.encode(&px)?;
        let v = m.dit.forward(&lq, ti)?;
        let z = lq.sub(&v.mul_scalar(t)?)?;
        let out = m.decode(&z)?;
        Ok((lq, v, out))
    })
    .unwrap();
    let host = |t: &Tensor| -> (Vec<usize>, Vec<f32>) {
        (t.dims().to_vec(), t.to_device(Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap())
    };
    let mut items: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut push = |n: &str, shape: Vec<usize>, d: &[f32]| {
        items.push((n.to_string(), shape, d.iter().flat_map(|v| v.to_le_bytes()).collect()));
    };
    push("pixels", vec![1, 3, tile, tile], &px.data);
    let (s, d) = host(&lq);
    push("lq", s, &d);
    let (s, d) = host(&v);
    push("v", s, &d);
    push("out", vec![1, 3, out.h, out.w], &out.data);
    push("t", vec![1], &[t]);
    let views: HashMap<String, TensorView> =
        items.iter().map(|(n, s, b)| (n.clone(), TensorView::new(Dtype::F32, s.clone(), b).unwrap())).collect();
    safetensors::serialize_to_file(&views, None, std::path::Path::new(&a[3])).unwrap();
    eprintln!("→ {} (t = {t})", a[3]);
}
