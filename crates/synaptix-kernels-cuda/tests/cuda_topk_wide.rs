//! Top-k по широким строкам против отбора на процессоре.
//!
//! Порядок индексов в выдаче не определён (порог ищется radix-select'ом, а
//! равные порогу добираются атомарным счётчиком), поэтому сверяется набор:
//! он обязан совпасть с k наибольшими значениями строки.

use std::collections::HashSet;

use synaptix_core::device::Device;
use synaptix_core::tensor::Tensor;

fn noise(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            // Скоры индексатора идут после relu: половина обнуляется.
            let v = ((s >> 33) as f32 / (1u64 << 31) as f32) - 0.4;
            v.max(0.0)
        })
        .collect()
}

fn ready() -> bool {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    synaptix_core::device::cuda::get(0).is_ok()
}

fn check(rows: usize, cols: usize, k: usize, valid_of: impl Fn(usize) -> usize) {
    check_data(noise(11, rows * cols), rows, cols, k, valid_of);
}

fn check_data(data: Vec<f32>, rows: usize, cols: usize, k: usize, valid_of: impl Fn(usize) -> usize) {
    let device = Device::Cuda(0);
    let valid: Vec<u32> = (0..rows).map(|r| valid_of(r) as u32).collect();
    let scores = Tensor::from_vec(data.clone(), vec![rows, cols], device).expect("скоры");
    let valid_t = Tensor::from_vec(valid.clone(), vec![rows], device).expect("valid");
    let out = scores.topk_wide(&valid_t, k).expect("top-k");
    let host = out
        .to_device(Device::Cpu)
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<u32>())
        .expect("индексы");

    for r in 0..rows {
        let n = valid[r] as usize;
        let row = &data[r * cols..r * cols + n];
        let got: Vec<u32> = host[r * k..(r + 1) * k].to_vec();
        let filled: Vec<u32> = got.iter().copied().filter(|i| *i != u32::MAX).collect();
        assert!(filled.iter().all(|i| (*i as usize) < n), "строка {r}: индекс вне валидной части");
        let unique: HashSet<u32> = filled.iter().copied().collect();
        assert_eq!(unique.len(), filled.len(), "строка {r}: повтор индекса");

        if n <= k {
            assert_eq!(filled.len(), n, "строка {r}: короткая строка обязана войти целиком");
            continue;
        }
        assert_eq!(filled.len(), k, "строка {r}: слотов заполнено {}", filled.len());
        let mut sorted: Vec<f32> = row.to_vec();
        sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let threshold = sorted[k - 1];
        // Порог ищется по старшим двадцати четырём битам, поэтому у самой
        // границы выбор может взять соседа с почти тем же значением.
        let chosen_min = filled.iter().map(|i| row[*i as usize]).fold(f32::INFINITY, f32::min);
        let slack = threshold.abs() * 1e-4 + 1e-6;
        assert!(
            chosen_min >= threshold - slack,
            "строка {r}: взят элемент {chosen_min} ниже порога {threshold}"
        );
    }
}

/// Оценки любого знака (у Hy4 — `Σ w_h·relu(…)` с весами разного знака) и
/// `-inf` маскированных столбцов: отрицательные не должны обгонять положительные.
#[test]
fn wide_topk_signed_scores() {
    if !ready() {
        eprintln!("CUDA-устройств нет — пропуск");
        return;
    }
    let (rows, cols) = (32, 650);
    let mut s = 7u64;
    let data: Vec<f32> = (0..rows * cols)
        .map(|i| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = ((s >> 33) as f32 / (1u64 << 31) as f32) * 8.0 - 6.0;
            if i % cols >= cols - 20 { f32::NEG_INFINITY } else { v }
        })
        .collect();
    check_data(data.clone(), rows, cols, 511, |r| 560 + r);
    check_data(data, rows, cols, 511, |_| cols);
}

#[test]
fn wide_topk_matches_cpu_threshold() {
    if !ready() {
        eprintln!("CUDA-устройств нет — пропуск");
        return;
    }
    check(64, 4096, 512, |_| 4096);
}

#[test]
fn wide_topk_respects_valid_prefix() {
    if !ready() {
        return;
    }
    // У ранних запросов виден лишь префикс контекста, а у самых первых
    // кандидатов меньше, чем слотов.
    check(32, 2048, 128, |r| 40 + r * 60);
}

/// Отбор детерминирован: при равных оценках (нули после relu) добираются
/// блоки с наименьшими индексами, выдача — по возрастанию индекса, повторный
/// запуск даёт те же байты. Гонка в этом месте делала выбор блоков
/// разреженного внимания случайным от запуска к запуску.
#[test]
fn ties_are_broken_by_index_and_output_is_sorted() {
    if !ready() {
        return;
    }
    let device = Device::Cuda(0);
    let (rows, cols, k) = (3usize, 5000usize, 512usize);
    // Положительных оценок меньше k: остальное — нули, из них берутся первые.
    let mut data = vec![0f32; rows * cols];
    for r in 0..rows {
        for j in 0..200 {
            data[r * cols + (j * 23 + r * 7 + 11) % cols] = 0.5 + j as f32 * 0.01;
        }
    }
    let valid = vec![cols as u32, 4000u32, 600u32];
    let scores = Tensor::from_vec(data.clone(), vec![rows, cols], device).expect("скоры");
    let valid_t = Tensor::from_vec(valid.clone(), vec![rows], device).expect("valid");
    let run = || -> Vec<u32> {
        scores.topk_wide(&valid_t, k).and_then(|t| t.to_device(Device::Cpu)).and_then(|t| t.flatten_all()).and_then(|t| t.to_vec1::<u32>()).expect("top-k")
    };
    let first = run();
    for _ in 0..20 {
        assert_eq!(run(), first, "повторный запуск дал другой отбор");
    }
    for r in 0..rows {
        let n = valid[r] as usize;
        let row = &data[r * cols..r * cols + n];
        let got = &first[r * k..(r + 1) * k];
        assert!(got.windows(2).all(|w| w[0] < w[1]), "строка {r}: индексы не по возрастанию");
        let positive: Vec<u32> = (0..n as u32).filter(|i| row[*i as usize] > 0.0).collect();
        let mut want: Vec<u32> = positive.clone();
        want.extend((0..n as u32).filter(|i| row[*i as usize] == 0.0).take(k - positive.len()));
        want.sort_unstable();
        assert_eq!(got, want.as_slice(), "строка {r}: при равных оценках ждём наименьшие индексы");
    }
}

#[test]
fn wide_topk_vocab_262k_and_dsa_32k() {
    if !ready() {
        return;
    }
    check(1, 262_144, 256, |_| 262_144);
    check(1, 32_768, 2048, |_| 32_768);
    check(1, 32_768, 2048, |_| 10_000);
    check(1, 262_144, 256, |_| 100);
}

#[test]
fn wide_topk_262k_mass_ties_branch_b() {
    if !ready() {
        return;
    }
    let device = Device::Cuda(0);
    let (rows, cols, k) = (1usize, 262_144usize, 256usize);
    let mut data = vec![0.0f32; cols];
    for j in 0..80 {
        data[(j * 997 + 17) % cols] = 1.0 + j as f32 * 0.05;
    }
    let valid_t = Tensor::from_vec(vec![cols as u32], vec![1], device).expect("valid");
    let scores = Tensor::from_vec(data.clone(), vec![rows, cols], device).expect("scores");
    let got = scores
        .topk_wide(&valid_t, k)
        .and_then(|t| t.to_device(Device::Cpu))
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<u32>())
        .expect("top-k");
    assert!(got.windows(2).all(|w| w[0] < w[1]), "не по возрастанию");
    let positive: Vec<u32> = (0..cols as u32).filter(|i| data[*i as usize] > 0.0).collect();
    let mut want = positive.clone();
    want.extend((0..cols as u32).filter(|i| data[*i as usize] == 0.0).take(k - positive.len()));
    want.sort_unstable();
    assert_eq!(got, want, "Branch B тай-брейки не совпали");
}

#[test]
fn wide_topk_262k_latency() {
    if !ready() {
        return;
    }
    let device = Device::Cuda(0);
    let cols = 262_144usize;
    let mut s = 42u64;
    let data: Vec<f32> = (0..cols)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) * 20.0 - 10.0
        })
        .collect();
    let scores = Tensor::from_vec(data, vec![1, cols], device).expect("scores");
    let valid_t = Tensor::from_vec(vec![cols as u32], vec![1], device).expect("valid");
    for _ in 0..10 {
        let _ = scores.topk_wide(&valid_t, 256).expect("warmup");
    }
    synaptix_core::device::cuda::synchronize(0).expect("sync");
    let t0 = std::time::Instant::now();
    let iters = 200;
    for _ in 0..iters {
        let _ = scores.topk_wide(&valid_t, 256).expect("run");
    }
    synaptix_core::device::cuda::synchronize(0).expect("sync");
    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    eprintln!("topk_wide (1, 262144, k=256): {us:.1} us");
    assert!(us < 100.0, "ожидали < 100 us, получили {us:.1} us");
}
