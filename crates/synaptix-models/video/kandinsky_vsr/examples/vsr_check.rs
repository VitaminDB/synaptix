//! Сверка порта с выгрузкой `reference/vsr_ref.py` по стадиям: каждая стадия
//! получает вход из эталона, поэтому ошибки не накапливаются.
//!
//! `vsr_check model ref.safetensors [stage…]` — стадии: enc up dit step dec full.

use safetensors::SafeTensors;
use synaptix_core::{device::Device, dtype::DType, grad::no_grad, tensor::Tensor};
use synaptix_video_kandinsky_vsr::scheduler::{schedule, PiflowConfig};
use synaptix_video_kandinsky_vsr::KandinskyVsr;

fn load(st: &SafeTensors, name: &str, dev: Device) -> Tensor {
    let v = st.tensor(name).unwrap_or_else(|_| panic!("нет {name}"));
    let data: Vec<f32> = v.data().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    Tensor::from_vec(data, v.shape().to_vec(), dev).unwrap()
}

fn cmp(name: &str, a: &Tensor, b: &Tensor) {
    let a = a.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let b = b.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert_eq!(a.len(), b.len(), "{name}: размеры");
    let (mut dot, mut na, mut nb, mut mx, mut sum) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(&b) {
        let (x, y) = (*x as f64, *y as f64);
        dot += x * y;
        na += x * x;
        nb += y * y;
        mx = mx.max((x - y).abs());
        sum += (x - y).abs();
    }
    println!("{name:8} cos {:.6}  max|Δ| {mx:.3e}  mean|Δ| {:.3e}", dot / (na.sqrt() * nb.sqrt()).max(1e-30), sum / a.len() as f64);
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let dev = Device::Cuda(0);
    let dt = if std::env::var("VSR_DTYPE").as_deref() == Ok("f32") { DType::F32 } else { DType::BF16 };
    let m = KandinskyVsr::load(&a[1], dev, dt).unwrap();
    let bytes = std::fs::read(&a[2]).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let all = ["enc", "up", "dit", "step", "dec", "full"];
    let stages: Vec<&str> = if a.len() > 3 { a[3..].iter().map(|s| s.as_str()).collect() } else { all.to_vec() };
    let steps = schedule(&PiflowConfig::default(), 2);
    no_grad(|| {
        if stages.contains(&"enc") {
            let z = m.encode_video(&load(&st, "video", dev)).unwrap();
            cmp("enc", &z, &load(&st, "enc", dev));
            if let Ok(p) = std::env::var("VSR_REF32") {
                let b32 = std::fs::read(&p).unwrap();
                let s32 = SafeTensors::deserialize(&b32).unwrap();
                cmp("enc/F32", &z, &load(&s32, "enc32", dev));
                cmp("эталон", &load(&st, "enc", dev), &load(&s32, "enc32", dev));
            }
        }
        if stages.contains(&"dit") {
            for i in 0..2 {
                let x = load(&st, &format!("x_in{i}"), dev).squeeze(0).unwrap().to_dtype(DType::BF16).unwrap();
                let t = load(&st, &format!("t{i}"), Device::Cpu).to_vec1::<f32>().unwrap()[0];
                println!("t{i}: эталон {t}, наш {}", steps[i].timestep);
                let v = m.dit.forward(&x, t).unwrap();
                cmp(&format!("v{i}"), &v, &load(&st, &format!("v{i}"), dev).squeeze(0).unwrap());
            }
        }
        if stages.contains(&"step") {
            // Шаг 0 по выходу эталона: x0 = политика(x_in0[..64], v0).
            for i in 0..2 {
                let xin = load(&st, &format!("x_in{i}"), dev).squeeze(0).unwrap();
                let lat = xin.narrow(3, 0, 64).unwrap().contiguous().unwrap().to_dtype(DType::BF16).unwrap();
                let u = load(&st, &format!("v{i}"), dev).squeeze(0).unwrap();
                let s = &steps[i];
                let x = lat.to_dtype(DType::F32).unwrap();
                let mut acc = x.mul_scalar(s.a).unwrap();
                for (g, &bg) in s.b.iter().enumerate() {
                    acc = acc.sub(&u.narrow(3, g * 64, 64).unwrap().contiguous().unwrap().mul_scalar(s.sigma * bg).unwrap()).unwrap();
                }
                cmp(&format!("x{i}"), &acc.to_dtype(DType::BF16).unwrap(), &load(&st, &format!("x{i}"), dev).squeeze(0).unwrap());
            }
        }
        if stages.contains(&"up") {
            println!("(увеличитель — через полный прогон: lq0 сверяется в full)");
        }
        if stages.contains(&"full") {
            let video = load(&st, "video", dev);
            let x_in0 = load(&st, "x_in0", dev).squeeze(0).unwrap();
            // Шум из эталона: z = (x_in0 − √(1−σ²)·lq0) / σ.
            let lq0 = load(&st, "lq0", dev).squeeze(0).unwrap().permute(vec![1, 2, 3, 0]).unwrap().contiguous().unwrap();
            let c1 = (1.0f32 - 0.49).sqrt();
            let lq0b = lq0.to_dtype(DType::BF16).unwrap().to_dtype(DType::F32).unwrap();
            let z = x_in0.narrow(3, 0, 64).unwrap().contiguous().unwrap().sub(&lq0b.mul_scalar(c1).unwrap()).unwrap().mul_scalar(1.0 / 0.7).unwrap();
            let mut nf = |_i: usize, _s: &[usize]| Ok(z.clone());
            let t0 = std::time::Instant::now();
            let (out, stats) = m.upscale_clip(&video, 2.0, 0, Some(&mut nf), &mut |d, n| eprint!("\r плитка {d}/{n}")).unwrap();
            eprintln!();
            println!("прогон: {:.2} с ({stats:?})", t0.elapsed().as_secs_f64());
            let r = load(&st, "out", Device::Cpu).permute(vec![0, 2, 1, 3, 4]).unwrap().contiguous().unwrap();
            // Эталон out — [0, 1] (`output_type="pt"`), наш — [-1, 1].
            cmp("out", &out.affine(0.5, 0.5).unwrap(), &r);
            let (oa, ra) = (out.affine(0.5, 0.5).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap(), r.flatten_all().unwrap().to_vec1::<f32>().unwrap());
            let mse: f64 = oa.iter().zip(&ra).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>() / oa.len() as f64;
            println!("PSNR out: {:.2} дБ", 10.0 * (1.0 / mse).log10());
        }
        if stages.contains(&"dec") {
            // Декод итогового латента эталона: x1 [1, T, h, w, 64] → [1, 64, T, h, w].
            let z = load(&st, "x1", dev).permute(vec![0, 4, 1, 2, 3]).unwrap().contiguous().unwrap();
            let v = m.decode_latents(&z).unwrap();
            cmp("dec", &v, &load(&st, "dec0", dev));
            if let Ok(p) = std::env::var("VSR_DEC32") {
                let b32 = std::fs::read(&p).unwrap();
                let s32 = SafeTensors::deserialize(&b32).unwrap();
                cmp("dec/F32", &v, &load(&s32, "dec32", dev));
                cmp("эталон", &load(&st, "dec0", dev), &load(&s32, "dec32", dev));
            }
        }
    });
}
