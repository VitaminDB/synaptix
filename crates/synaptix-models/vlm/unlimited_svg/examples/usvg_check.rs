//! Сверка порта Unlimited-SVG с эталоном `reference/usvg_ref.py`.
//!
//! cargo run --profile fast-release -p synaptix-vlm-unlimited-svg --example usvg_check -- \
//!     model.syn ref.safetensors image.png [f32|bf16]
//!
//! Точки: подготовка картинки (побайтно), SAM (патчи, блоки 0/2/11, шея,
//! выход), CLIP, проектор, эмбеддинги промпта, логиты префилла — по
//! строкам (наименьший косинус, наибольшее отклонение); затем жадные токены
//! от эмбеддингов эталона и от своих.

use std::path::PathBuf;

use safetensors::SafeTensors;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::grad::no_grad;
use synaptix_core::tensor::Tensor;
use synaptix_vlm_unlimited_svg::{preprocess, UnlimitedSvg};

fn ref_f32(st: &SafeTensors, name: &str) -> (Vec<f32>, Vec<usize>) {
    let t = st.tensor(name).unwrap_or_else(|_| panic!("нет {name} в эталоне"));
    let v = t.data().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    (v, t.shape().to_vec())
}

fn ref_i32(st: &SafeTensors, name: &str) -> Vec<u32> {
    let t = st.tensor(name).unwrap();
    t.data().chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u32).collect()
}

fn host(t: &Tensor) -> Vec<f32> {
    t.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap()
}

/// Сравнение построчно: строки длины `row`.
fn cmp(name: &str, a: &[f32], b: &[f32], row: usize) {
    assert_eq!(a.len(), b.len(), "{name}: длины {} и {}", a.len(), b.len());
    let mut min_cos = 1.0f64;
    let mut worst = 0usize;
    let mut max_abs = 0f32;
    let mut ref_max = 0f32;
    let (mut sum_cos, mut rows) = (0f64, 0usize);
    for (i, (ra, rb)) in a.chunks(row).zip(b.chunks(row)).enumerate() {
        let (mut d, mut na, mut nb) = (0f64, 0f64, 0f64);
        for (x, y) in ra.iter().zip(rb) {
            d += *x as f64 * *y as f64;
            na += (*x as f64).powi(2);
            nb += (*y as f64).powi(2);
            max_abs = max_abs.max((x - y).abs());
            ref_max = ref_max.max(y.abs());
        }
        let c = if na == 0.0 && nb == 0.0 { 1.0 } else { d / (na.sqrt() * nb.sqrt()).max(1e-30) };
        sum_cos += c;
        rows += 1;
        if c < min_cos {
            min_cos = c;
            worst = i;
        }
    }
    let mean = sum_cos / rows.max(1) as f64;
    println!("{name:<16} min cos {min_cos:.9} (строка {worst}), mean {mean:.7}, max |Δ| {max_abs:.3e} при max |ref| {ref_max:.3e}");
}

/// Перестановка `[C, H·W]` ↔ `[H·W, C]`.
fn chw_to_hwc(v: &[f32], c: usize, hw: usize) -> Vec<f32> {
    let mut o = vec![0f32; v.len()];
    for ch in 0..c {
        for i in 0..hw {
            o[i * c + ch] = v[ch * hw + i];
        }
    }
    o
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let bundle = PathBuf::from(&args[1]);
    let reff = std::fs::read(&args[2]).expect("эталон");
    let image = PathBuf::from(&args[3]);
    let dtype = match args.get(4).map(|s| s.as_str()).unwrap_or("f32") {
        "bf16" => DType::BF16,
        _ => DType::F32,
    };
    let st = SafeTensors::deserialize(&reff).unwrap();
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let device = Device::Cuda(0);

    // 1. Подготовка картинки.
    let (rpix, _) = ref_f32(&st, "pixels");
    let pix = preprocess::prepare(&image).unwrap();
    let diff = pix.iter().zip(&rpix).filter(|(a, b)| a != b).count();
    println!("pixels           отличий {diff} из {}", pix.len());

    let t0 = std::time::Instant::now();
    let m = UnlimitedSvg::load_with(&bundle, device, dtype, if mlp_w() == DType::BF16 { dtype } else { mlp_w() }).unwrap();
    println!("загрузка {:.1} с ({dtype:?})", t0.elapsed().as_secs_f32());

    // 2. Энкодер на пикселях эталона.
    let mut taps = Vec::new();
    let t0 = std::time::Instant::now();
    let img = no_grad(|| m.encoder.encode_tapped(&rpix, &mut taps)).unwrap();
    let _ = synaptix_core::device::cuda::synchronize_all(0);
    println!("энкодер {:.2} с", t0.elapsed().as_secs_f32());
    for (name, t) in &taps {
        let (r, shape) = ref_f32(&st, name);
        let mut ours = host(t);
        let row = *shape.last().unwrap();
        // NCHW-точки эталона сравниваем по каналам как есть, наши `[HW, C]` — переставляем.
        if name == "sam.neck" || name == "sam.out" {
            let c = shape[1];
            let hw = shape[2] * shape[3];
            ours = chw_to_hwc(&ours, c, hw);
            let r2 = chw_to_hwc(&r, c, hw);
            cmp(name, &ours, &r2, c);
            continue;
        }
        cmp(name, &ours, &r, row);
    }
    let ids = m.prompt_ids().unwrap();
    let rids = ref_i32(&st, "input_ids");
    println!("input_ids        совпали: {} ({} ток)", ids == rids, ids.len());
    let (remb, eshape) = ref_f32(&st, "llm.embeds");
    let h = eshape[1];
    let n_img = img.dims()[0];
    cmp("image.embeds", &host(&img), &remb[h..(1 + n_img) * h], h);
    let ref_img = Tensor::from_vec(remb[h..(1 + n_img) * h].to_vec(), vec![n_img, h], device)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();

    // 3. Логиты префилла: от эмбеддингов эталона (только декодер) и от своих.
    let (rlog, _) = ref_f32(&st, "llm.logits_last");
    let argmax = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |a, (i, &x)| if x > a.1 { (i, x) } else { a }).0;
    for (label, im) in [("ref-emb", &ref_img), ("own-emb", &img)] {
        let lg = host(&m.prompt_logits(im).unwrap());
        cmp(&format!("logits[{label}]"), &lg, &rlog, rlog.len());
        println!("   argmax {} (эталон {})", argmax(&lg), argmax(&rlog));
    }

    // 3б. Шаг декода (1 токен — device-путь MoE, если он готов) против
    // того же хвоста одним многотокенным проходом (хост-маршрутизация).
    {
        let rgen = ref_i32(&st, "gen");
        let ids = m.prompt_ids().unwrap();
        let run = |kv: &mut synaptix_llm_common::KvCache| {
            m.prefill_image(kv, &ids, &img).unwrap();
            let last = Tensor::from_vec(vec![*ids.last().unwrap()], vec![1usize, 1], device).unwrap();
            no_grad(|| m.model.forward(&last, kv)).unwrap();
        };
        let mut kv1 = m.model.make_kv_cache(1, ids.len() + rgen.len() + 1).unwrap();
        run(&mut kv1);
        let mut step_logits = Vec::new();
        for &t in &rgen {
            let x = Tensor::from_vec(vec![t], vec![1usize, 1], device).unwrap();
            step_logits.push(host(&no_grad(|| m.model.forward(&x, &mut kv1)).unwrap()));
        }
        let mut kv2 = m.model.make_kv_cache(1, ids.len() + rgen.len() + 1).unwrap();
        run(&mut kv2);
        let x = Tensor::from_vec(rgen.clone(), vec![1usize, rgen.len()], device).unwrap();
        let hid = no_grad(|| m.model.forward_trunk(&x, &mut kv2)).unwrap();
        let mut a = Vec::new();
        let mut b = Vec::new();
        for (i, sl) in step_logits.iter().enumerate() {
            a.extend_from_slice(sl);
            b.extend(host(&m.model.head_at(&hid, i).unwrap()));
        }
        cmp("step vs batch", &a, &b, step_logits[0].len());
        // USVG_DUMP=файл — сохранить пошаговые логиты; USVG_CMP=файл — сравнить с ними.
        if let Ok(p) = std::env::var("USVG_DUMP") {
            let bytes: Vec<u8> = a.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(p, bytes).unwrap();
        }
        if let Ok(p) = std::env::var("USVG_CMP") {
            let other: Vec<f32> = std::fs::read(p).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            cmp("step vs dump", &a, &other, step_logits[0].len());
        }
    }

    // 4. Жадные токены.
    let rgen = ref_i32(&st, "gen");
    let mut cfg = synaptix_vlm_unlimited_svg::default_generation();
    cfg.max_new_tokens = rgen.len();
    for (label, im) in [("ref-emb", &ref_img), ("own-emb", &img)] {
        let mut sink = |_t: u32| true;
        let (out, stats) = m.generate_from_image(im, &cfg, &mut sink).unwrap();
        let same = out.iter().zip(&rgen).take_while(|(a, b)| a == b).count();
        println!(
            "gen[{label}]     совпало {same}/{} токенов; префилл {} мс, декод {} мс",
            rgen.len(),
            stats.prefill_ms,
            stats.decode_ms
        );
        if same < rgen.len() {
            println!("   наше:   {:?}", &out[..out.len().min(48)]);
            println!("   эталон: {:?}", &rgen[..rgen.len().min(48)]);
        }
        println!("   текст: {}", m.decode(&out).unwrap().replace('\n', "⏎"));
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
