//! Время одного прогона DiT на плитке 512×512 (2 латента + 2 в кэше): `dit_bench model`.
use synaptix_core::{device::Device, dtype::DType, grad::no_grad, tensor::Tensor};
use synaptix_video_vovr::{transformer::KvCache, Vovr};

fn main() {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let dev = Device::Cuda(0);
    let m = Vovr::load(std::env::args().nth(1).expect("модель"), dev).unwrap();
    let sync = || synaptix_core::device::cuda::synchronize_all(0).unwrap();
    let time = |name: &str, f: &mut dyn FnMut()| {
        (0..3).for_each(|_| f());
        sync();
        let t = std::time::Instant::now();
        (0..20).for_each(|_| f());
        sync();
        println!("{name:22} {:.2} мс", t.elapsed().as_secs_f64() * 50.0);
    };
    no_grad(|| {
        let x = Tensor::zeros(vec![2, 64, 64, 32], DType::F32, dev).unwrap();
        let ctx = Tensor::zeros(vec![1, 1024, 768], DType::F32, dev).unwrap();
        let mut c = KvCache::default();
        time("DiT", &mut || drop(m.dit.forward(&x, &ctx, &mut c).unwrap()));
        let r = |s: Vec<usize>, d| Tensor::zeros(s, d, dev).unwrap();
        let h = r(vec![1, 2048, 1536], DType::BF16);
        let (w1, w2, w3) = (r(vec![8960, 1536], DType::BF16), r(vec![1536, 8960], DType::BF16), r(vec![1536, 1536], DType::BF16));
        let e = h.linear_bias_residual(&w1, None, None).unwrap();
        time("1536→8960", &mut || drop(h.linear_bias_residual(&w1, None, None).unwrap()));
        time("8960→1536", &mut || drop(e.linear_bias_residual(&w2, None, None).unwrap()));
        time("1536→1536", &mut || drop(h.linear_bias_residual(&w3, None, None).unwrap()));
        time("gelu", &mut || drop(e.gelu_tanh().unwrap()));
        let q = r(vec![1, 2048, 12, 128], DType::BF16);
        let kv = r(vec![1, 4096, 12, 128], DType::BF16);
        time("внимание 2048×4096", &mut || drop(q.flash_attention_bshd(&kv, &kv, 0.088, false).unwrap()));
    });
}
