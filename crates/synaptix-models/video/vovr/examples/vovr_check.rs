//! Сверка порта с выгрузкой `reference/vovr_ref.py` по стадиям: каждая стадия получает
//! вход из эталона, поэтому ошибки не накапливаются.
//!
//! `vovr_check model ref.safetensors [стадия…]` — стадии: canvas enc dino dit dec full.

use safetensors::SafeTensors;
use synaptix_core::{device::Device, dtype::DType, grad::no_grad, tensor::Tensor};
use synaptix_video_vovr::resize::{Filter, Resize};
use synaptix_video_vovr::transformer::KvCache;
use synaptix_video_vovr::Vovr;

fn load(st: &SafeTensors, name: &str, dev: Device) -> Tensor {
    let v = st.tensor(name).unwrap_or_else(|_| panic!("нет {name}"));
    let data: Vec<f32> = v.data().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    Tensor::from_vec(data, v.shape().to_vec(), dev).unwrap()
}

fn host(t: &Tensor) -> Vec<f32> {
    t.contiguous().unwrap().to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap()
}

fn cmp(name: &str, a: &Tensor, b: &Tensor) {
    assert_eq!(a.dims(), b.dims(), "{name}: размеры");
    cmpv(name, &host(a), &host(b));
}

fn cmpv(name: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{name}: размеры");
    let (mut dot, mut na, mut nb, mut mx, mut sum, mut sq) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (*x as f64, *y as f64);
        dot += x * y;
        na += x * x;
        nb += y * y;
        mx = mx.max((x - y).abs());
        sum += (x - y).abs();
        sq += (x - y) * (x - y);
    }
    let n = a.len() as f64;
    println!("{name:10} cos {:.6}  max|Δ| {mx:.3e}  mean|Δ| {:.3e}  PSNR(1.0) {:.1}", dot / (na.sqrt() * nb.sqrt()).max(1e-30), sum / n, -10.0 * (sq / n).max(1e-20).log10());
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let dev = Device::Cuda(0);
    let m = Vovr::load(&a[1], dev).unwrap();
    let bytes = std::fs::read(&a[2]).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let on = |s: &str| a.len() <= 3 || a[3..].iter().any(|x| x == s);
    no_grad(|| {
        let lq = load(&st, "lq", dev); // [T, h, w, 3] в 0..255
        let d = lq.dims().to_vec();
        let canvas = load(&st, "canvas", dev); // [T, H, W, 3] в [0, 1]
        let cd = canvas.dims().to_vec();
        let scale = cd[1] / d[1];
        let frame = |t: &Tensor, i: usize| t.narrow(0, i, 1).unwrap().contiguous().unwrap();
        if on("canvas") {
            let r = Resize::new((d[1], d[2]), (d[1] * scale, d[2] * scale), (cd[1], cd[2]), Filter::Bilinear, dev).unwrap();
            let y = r.apply(&frame(&lq, 1).reshape(vec![d[1], d[2], 3]).unwrap().mul_scalar(1.0 / 255.0).unwrap()).unwrap();
            cmp("canvas", &y, &frame(&canvas, 1).reshape(vec![cd[1], cd[2], 3]).unwrap());
        }
        if on("enc") {
            let mut s = m.enc.state();
            let mut v = Vec::new();
            let groups = 1 + (d[0] - 1) / 4;
            for g in 0..groups {
                let f: Vec<Tensor> = (0..4).map(|k| frame(&canvas, (4 * g + k).saturating_sub(3))).collect();
                let f = Tensor::cat(&f.iter().collect::<Vec<_>>(), 0).unwrap();
                v.extend(m.enc.step(&mut s, Some(&f), g + 1 == groups).unwrap());
            }
            let z = Tensor::cat(&v.iter().collect::<Vec<_>>(), 0).unwrap();
            cmp("enc", &z, &load(&st, "z_lq_raw", dev));
        }
        if on("dino") {
            let want = load(&st, "dino", dev); // [K, 1024, 768] признаки латентов
            let side = m.dino.side();
            let r = Resize::new((cd[1], cd[2]), (side, side), (side, side), Filter::Bicubic, dev).unwrap();
            let tiles: Vec<Tensor> = (0..want.dims()[0])
                .map(|k| r.apply(&m.dino.normalize(&frame(&canvas, if k == 0 { 0 } else { 4 * k - 3 }).reshape(vec![cd[1], cd[2], 3]).unwrap()).unwrap()).unwrap())
                .collect();
            cmp("dino", &m.dino.forward(&tiles).unwrap(), &want);
        }
        if on("dit") {
            let (z, e, c, u) = (load(&st, "z_lq", dev), load(&st, "noise", dev), load(&st, "conds", dev), load(&st, "u", dev));
            let mut cache = KvCache::default();
            let n = z.dims()[0];
            for (k, s) in (0..n).step_by(2).enumerate() {
                let f = 2.min(n - s);
                let part = |t: &Tensor| t.narrow(0, s, f).unwrap().contiguous().unwrap();
                let x = Tensor::cat(&[&part(&z), &part(&e)], 3).unwrap();
                let v = m.dit.forward(&x, &frame(&c, k), &mut cache).unwrap();
                cmp(&format!("dit{k}"), &v, &part(&u));
            }
        }
        if on("dec") {
            let z = load(&st, "z_sr", dev);
            let mut s = m.dec.state();
            let mut v = Vec::new();
            let n = z.dims()[0];
            for i in (0..n).step_by(2) {
                let f = 2.min(n - i);
                let zz = z.narrow(0, i, f).unwrap().contiguous().unwrap();
                m.dec
                    .step(
                        &mut s,
                        Some(&zz),
                        i + f == n,
                        &mut |a, k| {
                            let f: Vec<Tensor> = (a..a + k).map(|p| frame(&canvas, p.saturating_sub(3).min(d[0] - 1))).collect();
                            Tensor::cat(&f.iter().collect::<Vec<_>>(), 0)
                        },
                        &mut |y| {
                            v.push(y);
                            Ok(())
                        },
                    )
                    .unwrap();
            }
            let y = Tensor::cat(&v.iter().collect::<Vec<_>>(), 0).unwrap();
            let y = y.narrow(0, 3, d[0]).unwrap().clamp(0.0, 1.0).unwrap();
            cmp("dec", &y, &load(&st, "sr", dev));
        }
        if on("full") {
            let e = host(&load(&st, "noise", dev));
            let per = cd[1] / 8 * (cd[2] / 8) * 16;
            let mut s = m.stream(d[2], d[1], scale, 0).unwrap();
            s.noise = Some(Box::new(move |i| e[i * per..(i + 1) * per].to_vec()));
            s.keep_latents = Some(Vec::new());
            let px: Vec<u8> = host(&lq).iter().map(|x| *x as u8).collect();
            let mut out: Vec<f32> = Vec::new();
            let mut emit = |f: synaptix_video_vovr::pipeline::RgbFrame| out.extend(f.rgb.iter().map(|x| *x as f32 / 255.0));
            for f in px.chunks_exact(d[1] * d[2] * 3) {
                s.push(&m, f, &mut emit).unwrap();
            }
            s.finish(&m, &mut emit).unwrap();
            let k = s.keep_latents.take().unwrap();
            cmp("z_sr", &Tensor::cat(&k.iter().collect::<Vec<_>>(), 0).unwrap(), &load(&st, "z_sr", dev));
            cmpv("full", &out, &host(&load(&st, "sr", dev).narrow(1, 0, d[1] * scale).unwrap().narrow(2, 0, d[2] * scale).unwrap()));
        }
    });
}
