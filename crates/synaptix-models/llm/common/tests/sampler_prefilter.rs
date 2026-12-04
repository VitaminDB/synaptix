//! Отбор кандидатов на карте (`TokenSampler::sample_prefiltered`) обязан
//! давать те же токены, что выбор по всему словарю: одинаковые настройки и
//! зерно, логиты на карте против тех же логитов на процессоре.

use synaptix_core::device::Device;
use synaptix_core::tensor::Tensor;
use synaptix_llm_common::generate::{GenerationConfig, TokenSampler};

fn noise(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 12.0
        })
        .collect()
}

fn run(cfg: &GenerationConfig, steps: usize) -> (Vec<u32>, Vec<u32>) {
    let vocab = 6000;
    let prompt: Vec<u32> = (0..400).map(|i| (i * 37 % vocab) as u32).collect();
    let mut a = TokenSampler::new(cfg, &prompt);
    let mut b = TokenSampler::new(cfg, &prompt);
    let (mut ta, mut tb) = (Vec::new(), Vec::new());
    for step in 0..steps {
        let mut v = noise(step as u64 + 1, vocab);
        // Часть лучших токенов — из контекста: штрафы их опускают.
        for (j, t) in prompt.iter().take(30).enumerate() {
            v[*t as usize] = 9.0 - j as f32 * 0.1;
        }
        let cpu = Tensor::from_vec(v, vec![1, vocab], Device::Cpu).expect("cpu");
        let gpu = cpu.to_device(Device::Cuda(0)).expect("gpu");
        ta.push(a.sample(&gpu).expect("prefilter"));
        tb.push(b.sample(&cpu).expect("full"));
    }
    (ta, tb)
}

#[test]
fn prefilter_matches_full_vocab() {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let base = GenerationConfig::default();
    let cases = [
        ("жадно + presence", GenerationConfig { temperature: 0.0, presence_penalty: 1.5, ..base.clone() }),
        ("thinking Qwen4", GenerationConfig { temperature: 1.0, top_k: 20, top_p: 0.95, seed: 7, ..base.clone() }),
        ("instruct + presence", GenerationConfig { temperature: 0.7, top_k: 20, top_p: 0.8, presence_penalty: 1.5, seed: 11, ..base.clone() }),
        ("repetition", GenerationConfig { temperature: 0.6, top_k: 40, top_p: 0.95, repetition_penalty: 1.3, seed: 3, ..base.clone() }),
    ];
    for (name, cfg) in cases {
        let (a, b) = run(&cfg, 300);
        assert_eq!(a, b, "{name}: выбор по кандидатам разошёлся с полным");
        eprintln!("{name}: 300 токенов совпали");
    }
}
