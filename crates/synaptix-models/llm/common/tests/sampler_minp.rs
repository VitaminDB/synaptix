use synaptix_core::device::Device;
use synaptix_core::tensor::Tensor;
use synaptix_llm_common::generate::{GenerationConfig, TokenSampler};

#[test]
fn minp_prefilter_matches_cpu_exact() {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    if synaptix_core::device::cuda::get(0).is_err() {
        return;
    }
    let vocab = 262_144usize;
    let mut s = 123456789u64;
    let mut logits_v: Vec<f32> = (0..vocab)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) * 4.0 - 2.0
        })
        .collect();
    logits_v[34] = 15.0;
    logits_v[1234] = 13.8;
    logits_v[5678] = 12.2;
    logits_v[9999] = 11.4;
    logits_v[42] = 10.7;

    let cfg = GenerationConfig {
        temperature: 1.0,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.005,
        seed: 777,
        ..Default::default()
    };

    let t_cpu = Tensor::from_vec(logits_v.clone(), vec![1, vocab], Device::Cpu).unwrap();
    let t_gpu = Tensor::from_vec(logits_v, vec![1, vocab], Device::Cuda(0)).unwrap();

    let mut s_cpu = TokenSampler::new(&cfg, &[1, 2, 3]);
    let mut s_gpu = TokenSampler::new(&cfg, &[1, 2, 3]);
    for step in 0..8 {
        let c = s_cpu.sample(&t_cpu).unwrap();
        let g = s_gpu.sample(&t_gpu).unwrap();
        assert_eq!(c, g, "step {step}: cpu={c} gpu={g}");
    }
}
