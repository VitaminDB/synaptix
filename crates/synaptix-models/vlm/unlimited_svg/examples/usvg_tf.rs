//! Сверка путей декода «с подстановкой»: заданная последовательность токенов
//! прогоняется шагами декода, на каждом шаге пишутся top-5 логитов и логит
//! подставленного токена. Так видно, где и насколько близко к ничьей выбор
//! пути расходится с последовательностью, а не только первое расхождение.
//!
//! Прогон:  usvg_tf run model.syn image.png seq.ids out.bin   (USVG_DTYPE=f32|bf16)
//!   шаг — как у генератора: при графовом декоде `forward_decode_dev`, иначе `forward`.
//! Сводка: usvg_tf cmp seq.ids path.bin [f32.bin]

use std::path::PathBuf;

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::grad::no_grad;
use synaptix_core::tensor::Tensor;
use synaptix_vlm_unlimited_svg::{prepare, UnlimitedSvg};

const REC: usize = 11;

fn read_u32(p: &str) -> Vec<u32> {
    std::fs::read(p).unwrap().chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn read_f32(p: &str) -> Vec<f32> {
    std::fs::read(p).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn record(logits: &[f32], forced: u32, out: &mut Vec<f32>) {
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(6);
    for (i, &v) in logits.iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        // Порядок как у GreedySampler: больше — лучше, при равенстве — больший индекс.
        let pos = top.iter().position(|(j, w)| v.total_cmp(w).is_gt() || (v == *w && i as u32 > *j)).unwrap_or(top.len());
        if pos < 5 {
            top.insert(pos, (i as u32, v));
            top.truncate(5);
        }
    }
    for k in 0..5 {
        out.push(f32::from_bits(top[k].0));
    }
    for k in 0..5 {
        out.push(top[k].1);
    }
    out.push(logits[forced as usize]);
}

fn run(bundle: &str, image: &str, seq_p: &str, out_p: &str) {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let dtype = if std::env::var("USVG_DTYPE").as_deref() == Ok("f32") { DType::F32 } else { DType::BF16 };
    let device = Device::Cuda(0);
    let m = UnlimitedSvg::load(bundle, device, dtype).unwrap();
    let seq = read_u32(seq_p);
    let pix = prepare(std::path::Path::new(image)).unwrap();
    let img = no_grad(|| m.encoder.encode(&pix)).unwrap();
    let ids = m.prompt_ids().unwrap();
    // Ёмкость — как у генератора (промпт + 30 000, не больше контекста модели): от неё
    // зависит разбиение внимания на части, а значит и порядок суммирования.
    let cap = (ids.len() + 30_000).min(m.config.language.max_position_embeddings);
    let mut kv = m.model.make_kv_cache(1, cap).unwrap();
    m.prefill_image(&mut kv, &ids, &img).unwrap();
    let graph = m.model.graph_decode_supported() && dtype == DType::BF16;
    eprintln!("шаг: {}", if graph { "forward_decode_dev (как граф)" } else { "forward" });
    let host = |t: &Tensor| -> Vec<f32> {
        t.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap()
    };
    // Входы шагов: последний токен промпта, затем последовательность без последнего.
    let mut inputs = vec![*ids.last().unwrap()];
    inputs.extend_from_slice(&seq[..seq.len() - 1]);
    let mut out = Vec::with_capacity(seq.len() * REC);
    let mut state = if graph { Some(m.model.make_decode_state().unwrap()) } else { None };
    let p0 = ids.len() - 1;
    for (i, (&tin, &forced)) in inputs.iter().zip(&seq).enumerate() {
        let pos = p0 + i;
        let logits = match state.as_mut() {
            Some(st) => {
                let start = m.model.ring_prepare_decode(&mut kv, pos).unwrap();
                st.update_ring(tin, pos as u32, start as u32).unwrap();
                no_grad(|| m.model.forward_decode_dev(st, &mut kv)).unwrap();
                host(&st.logits)
            }
            None => {
                let x = Tensor::from_vec(vec![tin], vec![1usize, 1], device).unwrap();
                host(&no_grad(|| m.model.forward(&x, &mut kv)).unwrap())
            }
        };
        record(&logits, forced, &mut out);
        if i % 1000 == 0 {
            eprint!("\r{i}/{}", seq.len());
        }
    }
    eprintln!();
    let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(out_p, bytes).unwrap();
}

fn cmp(seq_p: &str, path_p: &str, f32_p: Option<&String>) {
    let seq = read_u32(seq_p);
    let a = read_f32(path_p);
    let f = f32_p.map(|p| read_f32(p));
    let n = seq.len();
    let (mut agree, mut agree_f32_path, mut agree_f32_seq) = (0usize, 0usize, 0usize);
    let mut gaps = Vec::new();
    let mut closer = (0usize, 0usize, 0usize); // ближе к f32: последовательность, путь, неясно
    for i in 0..n {
        let r = &a[i * REC..(i + 1) * REC];
        let top = r[0].to_bits();
        if top == seq[i] {
            agree += 1;
        } else {
            gaps.push((r[5] - r[10], i));
            if let Some(f) = &f {
                let fr = &f[i * REC..(i + 1) * REC];
                // Логит f32 для выбора пути: из top-5 f32, иначе не выше пятого.
                let f_path = (0..5).find(|k| fr[*k].to_bits() == top).map(|k| fr[5 + k]);
                let f_seq = fr[10];
                match f_path {
                    Some(fp) if fp > f_seq => closer.1 += 1,
                    Some(fp) if fp < f_seq => closer.0 += 1,
                    None if f_seq >= fr[9] => closer.0 += 1,
                    _ => closer.2 += 1,
                }
            }
        }
        if let Some(f) = &f {
            let fr = &f[i * REC..(i + 1) * REC];
            if fr[0].to_bits() == top {
                agree_f32_path += 1;
            }
            if fr[0].to_bits() == seq[i] {
                agree_f32_seq += 1;
            }
        }
    }
    gaps.sort_by(|x, y| y.0.total_cmp(&x.0));
    println!("шагов {n}: выбор пути = последовательности на {agree} ({:.3} %)", 100.0 * agree as f64 / n as f64);
    if !gaps.is_empty() {
        let max_gap = gaps[0].0;
        let mut g: Vec<f32> = gaps.iter().map(|x| x.0).collect();
        g.sort_by(|x, y| x.total_cmp(y));
        println!(
            "  расхождений {}: разрыв логитов «выбор пути − подставленный» медиана {:.3}, макс {:.3} (шаг {})",
            gaps.len(),
            g[g.len() / 2],
            max_gap,
            gaps[0].1
        );
    }
    if f.is_some() {
        println!(
            "  f32 выбирает то же, что путь: {} ({:.3} %); то же, что последовательность: {} ({:.3} %)",
            agree_f32_path,
            100.0 * agree_f32_path as f64 / n as f64,
            agree_f32_seq,
            100.0 * agree_f32_seq as f64 / n as f64
        );
        println!("  в расхождениях f32 ближе к: последовательности {}, пути {}, неясно {}", closer.0, closer.1, closer.2);
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a[1].as_str() {
        "run" => run(&a[2], &a[3], &a[4], &a[5]),
        "cmp" => cmp(&a[2], &a[3], a.get(4)),
        _ => eprintln!("usvg_tf run|cmp …"),
    }
    let _ = PathBuf::new();
}
