//! Замер implicit-свёртки `conv3d_ndhwc` на формах декодера K-VAE (плитка
//! 512×768) и контрольная сумма выхода — сверка правок ядра побитно.
//!
//! `conv_bench [повторов=8]`

use synaptix_core::{device::Device, dtype::DType, tensor::Tensor};

fn main() {
    let reps: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(8);
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let dev = Device::Cuda(0);
    let sync = || synaptix_core::device::cuda::synchronize_all(0).unwrap();
    // (кадров выхода, H, W, Cin, Cout, Kt, шаг)
    for (t, h, w, ci, co, kt, s) in [
        (1usize, 32usize, 48usize, 512usize, 512usize, 3usize, 1usize),
        (2, 128, 192, 512, 512, 3, 1),
        (4, 256, 384, 256, 256, 3, 1),
        (4, 512, 768, 128, 128, 3, 1),
        (4, 512, 768, 128, 128, 1, 1),
        (4, 512, 768, 128, 128, 1, 2),
        (2, 60, 90, 48, 72, 3, 1),
    ] {
        let r = |sh: Vec<usize>, seed, k: f32| Tensor::randn_seeded(sh, seed, Device::Cpu).unwrap().mul_scalar(k).unwrap().to_dtype(DType::BF16).unwrap().to_device(dev).unwrap();
        let x = r(vec![t + kt - 1, h, w, ci], 1, 1.0);
        let wt = r(vec![co, ci, kt, 3, 3], 2, 0.02);
        let b = r(vec![co], 3, 0.1);
        let run = || x.conv3d_ndhwc(&wt, Some(&b), (s, s), (1, 1)).unwrap();
        let y = run();
        sync();
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            let _ = run();
        }
        sync();
        let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
        let d = y.dims().to_vec();
        let flop = 2.0 * (d.iter().product::<usize>() * ci * kt * 9) as f64;
        let v = y.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let sum = v.iter().fold(0xcbf2_9ce4_8422_2325u64, |a, f| (a ^ f.to_bits() as u64).wrapping_mul(0x100_0000_01b3));
        println!("{t}×{h}×{w} {ci}→{co} kt{kt} s{s}: {ms:8.2} мс  {:5.1} TFLOPS  {sum:016x}", flop / ms / 1e9);
    }
}
