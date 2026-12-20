//! Сверка Ideogram 4.6 с эталоном `reference/ideogram46_ref.py`.
//!
//! ```sh
//! ideogram_check text   <модель> <промпт> <edit 0|1> <ref_text.st> [свои.st]
//! ideogram_check inputs <ref_text.st> <inputs.st> <w> <h> [seed] [ref_vae.st …]
//! ideogram_check dit    <модель> <inputs.st> <ref_dit.st> [шагов] [mxfp8|nvfp4|bf16]
//! ideogram_check vae    <модель> <картинка.png> <ref_vae.st>
//! ideogram_check decode <модель> <латент.st> <выход.png>
//! ```
//! `.st` — safetensors. `inputs` собирает входы DiT из эталонных признаков
//! текста (и токенов референсов) с шумом Philox — их же читает эталон.

use std::collections::BTreeMap;
use std::path::Path;

use synaptix_core::{device::Device, dtype::DType, tensor::Tensor};
use synaptix_image_ideogram::model::{IdeogramModel, IdeogramReferences, SampleParams};
use synaptix_image_ideogram::IdeogramConditioning;
use synaptix_io::weights::safetensors::SafetensorsLoader;
use synaptix_io::weights::WeightLoader;

type R<T> = Result<T, Box<dyn std::error::Error>>;

fn read(path: &str) -> R<BTreeMap<String, Tensor>> {
    let l = SafetensorsLoader::open(path)?;
    let mut out = BTreeMap::new();
    let names: Vec<(String, DType)> = l.infos().map(|(n, d, _)| (n.to_string(), d)).collect();
    for (n, d) in names {
        let dt = if d.is_float() { DType::F32 } else { d };
        out.insert(n.clone(), l.load_to(&n, Device::Cpu, dt)?);
    }
    Ok(out)
}

/// Простая запись safetensors (F32 и I64).
fn write(path: &str, tensors: &[(&str, &Tensor)]) -> R<()> {
    let mut header = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    for (name, t) in tensors {
        let t = t.to_device(Device::Cpu)?.contiguous()?;
        let (bytes, dt): (Vec<u8>, &str) = match t.dtype() {
            DType::I64 => (t.flatten_all()?.to_vec1::<i64>()?.iter().flat_map(|v| v.to_le_bytes()).collect(), "I64"),
            _ => (t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?.iter().flat_map(|v| v.to_le_bytes()).collect(), "F32"),
        };
        let start = data.len();
        data.extend_from_slice(&bytes);
        header.insert(
            name.to_string(),
            serde_json::json!({"dtype": dt, "shape": t.dims(), "data_offsets": [start, data.len()]}),
        );
    }
    let mut h = serde_json::to_vec(&serde_json::Value::Object(header))?;
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + h.len() + data.len());
    out.extend_from_slice(&(h.len() as u64).to_le_bytes());
    out.extend_from_slice(&h);
    out.extend_from_slice(&data);
    std::fs::write(path, out)?;
    Ok(())
}

fn vec(t: &Tensor) -> R<Vec<f32>> {
    Ok(t.to_dtype(DType::F32)?.to_device(Device::Cpu)?.contiguous()?.flatten_all()?.to_vec1::<f32>()?)
}

/// (косинус, относительная L2, max |Δ|).
fn compare(a: &[f32], b: &[f32]) -> (f64, f64, f64) {
    assert_eq!(a.len(), b.len(), "разная длина");
    let (mut dot, mut na, mut nb, mut d2, mut mx) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (*x as f64, *y as f64);
        dot += x * y;
        na += x * x;
        nb += y * y;
        d2 += (x - y) * (x - y);
        mx = mx.max((x - y).abs());
    }
    (dot / (na.sqrt() * nb.sqrt()).max(1e-30), (d2 / nb.max(1e-30)).sqrt(), mx)
}

fn report(what: &str, ours: &Tensor, theirs: &Tensor) -> R<()> {
    let (c, rel, mx) = compare(&vec(ours)?, &vec(theirs)?);
    println!("{what}: cos {c:.6}, rel {rel:.4}, max|Δ| {mx:.4}  {:?}", ours.dims());
    Ok(())
}

fn quant(s: Option<&String>) -> DType {
    match s.map(String::as_str) {
        Some("nvfp4") => DType::NVFP4,
        Some("bf16") => DType::BF16,
        _ => DType::MXFP8,
    }
}

fn main() -> R<()> {
    synaptix_kernels_cuda::ensure_registered();
    synaptix_kernels_cpu::ensure_registered();
    let a: Vec<String> = std::env::args().skip(1).collect();
    let dev = Device::Cuda(0);
    match a.first().map(String::as_str) {
        Some("text") => {
            let m = IdeogramModel::open(&a[1], dev, DType::BF16, DType::MXFP8)?;
            let edit = a[3] == "1";
            let r = read(&a[4])?;
            let ids: Vec<i64> = r["ids"].to_vec1::<i64>()?;
            let ours_ids: Vec<i64> = m.tokenize(&a[2], edit)?.into_iter().map(|v| v as i64).collect();
            println!("токены: наши {} / эталон {} — {}", ours_ids.len(), ids.len(), if ours_ids == ids { "совпали" } else { "РАЗНЫЕ" });
            let c = m.encode_prompt(&a[2], edit)?;
            report("признаки текста", &c.features, &r["features"])?;
            if let Some(out) = a.get(5) {
                // свои признаки — в формате эталона (для `inputs`)
                let ids_t = Tensor::from_vec(ours_ids.clone(), ours_ids.len(), Device::Cpu)?;
                write(out, &[("features", &c.features.to_dtype(DType::F32)?), ("ids", &ids_t)])?;
            }
            // по слоям: признак h·13 + слой
            let (s, n) = (c.features.dims()[0], 13);
            let ours = c.features.to_dtype(DType::F32)?.reshape((s, c.features.dims()[1] / n, n))?;
            let theirs = r["features"].reshape((s, r["features"].dims()[1] / n, n))?;
            for l in [0usize, 6, 12] {
                let o = ours.narrow(2, l, 1)?.contiguous()?;
                let t = theirs.narrow(2, l, 1)?.contiguous()?;
                report(&format!("  срез {l}"), &o, &t)?;
            }
        }
        Some("inputs") => {
            let r = read(&a[1])?;
            let (w, h): (usize, usize) = (a[3].parse()?, a[4].parse()?);
            let seed: u64 = a.get(5).map(|s| s.parse()).transpose()?.unwrap_or(0);
            let lo = (w / 16) * (h / 16);
            let mut rng = synaptix_ops::rng::Philox4x32::new(seed);
            let noise = synaptix_diffusion::schedulers::randn_seeded(&[lo, 128], Device::Cpu, &mut rng)?;
            let size = Tensor::from_vec(vec![w as i64, h as i64], 2, Device::Cpu)?;
            let mut list: Vec<(&str, &Tensor)> = vec![("text", &r["features"]), ("noise", &noise), ("size", &size)];
            let mut toks = Vec::new();
            let mut grids = Vec::new();
            for p in a.iter().skip(6) {
                let v = read(p)?;
                toks.push(v["tokens"].clone());
                grids.extend(v["grid"].to_vec1::<i64>()?);
            }
            let refs;
            let g;
            if !toks.is_empty() {
                let t: Vec<&Tensor> = toks.iter().collect();
                refs = Tensor::cat(&t, 0)?;
                g = Tensor::from_vec(grids.clone(), (grids.len() / 2, 2), Device::Cpu)?;
                list.push(("refs", &refs));
                list.push(("grids", &g));
            }
            write(&a[2], &list)?;
            println!("входы: текст {:?}, шум {:?}, референсов {}", r["features"].dims(), noise.dims(), toks.len());
        }
        Some("dit") => {
            let q = quant(a.get(5));
            let m = IdeogramModel::open(&a[1], dev, DType::BF16, q)?;
            let inp = read(&a[2])?;
            let r = read(&a[3])?;
            let size = inp["size"].to_vec1::<i64>()?;
            let (w, h) = (size[0] as usize, size[1] as usize);
            let refs = match (inp.get("refs"), inp.get("grids")) {
                (Some(t), Some(g)) => {
                    let gv = g.flatten_all()?.to_vec1::<i64>()?;
                    let grids = gv.chunks(2).map(|c| (c[0] as usize, c[1] as usize)).collect();
                    Some(IdeogramReferences { tokens: t.clone(), grids })
                }
                _ => None,
            };
            let cond = IdeogramConditioning { features: inp["text"].to_dtype(DType::BF16)?, edit: refs.is_some() };
            let steps: usize = a.get(4).map(|s| s.parse()).transpose()?.unwrap_or(12);
            let rt = refs.as_ref().map(|r| r.num_tokens()).unwrap_or(0);
            let t = m.load_transformer(IdeogramModel::tokens_for(w, h, rt, cond.num_tokens()))?;
            // первый шаг отдельно — скорость v0
            let p1 = SampleParams { width: w, height: h, steps: 12, seed: 0 };
            let noise = &inp["noise"];
            let lat1 = m.sample_steps(&t, &cond, refs.as_ref(), Some(noise), &p1, 1)?;
            let (gh, gw) = (h / 16, w / 16);
            let v0 = lat1.reshape((gh * gw, 128))?.sub(noise)?; // = v0·(s−t)
            let sched = synaptix_image_ideogram::schedule::LogitNormalSchedule::for_resolution(w, h, 1.25, 2.25, 0.25);
            let (t0, s0) = sched.steps(12)[0];
            let v0 = v0.mul_scalar(1.0 / (s0 - t0))?;
            report("v0 (первый шаг)", &v0, &r["v0"])?;
            let t1 = std::time::Instant::now();
            let lat = m.sample_steps(&t, &cond, refs.as_ref(), Some(noise), &p1, steps)?;
            println!("{steps} шагов за {:.1} с", t1.elapsed().as_secs_f64());
            report(&format!("латент после {steps} шагов"), &lat, &r["latent"])?;
            if steps == 12 {
                let img = m.decode(&lat)?;
                let out = Path::new(&a[3]).with_extension("ours.png");
                synaptix_io::image::png::save_image(&img, &out)?;
                println!("картинка: {}", out.display());
            }
        }
        Some("vae") => {
            let m = IdeogramModel::open(&a[1], dev, DType::BF16, DType::MXFP8)?;
            let img = synaptix_io::image::png::load_image(&a[2], Device::Cpu)?;
            let r = read(&a[3])?;
            let refs = m.encode_references(&[img])?;
            println!("сетка {:?} (эталон {:?})", refs.grids, r["grid"].to_vec1::<i64>()?);
            report("токены референса", &refs.tokens, &r["tokens"])?;
        }
        Some("decode") => {
            let m = IdeogramModel::open(&a[1], dev, DType::BF16, DType::MXFP8)?;
            let r = read(&a[2])?;
            let img = m.decode(&r["latent"])?;
            synaptix_io::image::png::save_image(&img, &a[3])?;
            println!("→ {}", a[3]);
        }
        _ => {
            eprintln!("режимы: text | inputs | dit | vae | decode (см. исходник)");
            std::process::exit(2);
        }
    }
    Ok(())
}
