//! Пакет кадров, где блоков по строкам больше предела сетки CUDA (65535 × 128
//! пикселей): результат тот же, что по одному кадру.

use synaptix_core::{device::Device, dtype::DType, tensor::Tensor};

#[test]
fn rows_beyond_grid_limit_match_single_frames() {
    synaptix_kernels_cuda::ensure_registered();
    let dev = Device::Cuda(0);
    if synaptix_core::device::cuda::get(0).is_err() {
        return;
    }
    let (b, c, h, w) = (3usize, 16usize, 2304usize, 1536usize);
    let noise = |n: usize, seed: u32| -> Vec<f32> { (0..n as u32).map(|i| ((i ^ seed).wrapping_mul(2654435761) >> 16) as f32 / 32768.0 - 1.0).collect() };
    let x = Tensor::from_vec(noise(b * c * h * w, 1), vec![b, c, h, w], dev).unwrap();
    // 16 каналов — ядро с неполным краем, 128 — основное
    for (dt, cout) in [(DType::BF16, 16usize), (DType::F16, 16), (DType::F32, 16), (DType::BF16, 128)] {
        let x = x.to_dtype(dt).unwrap();
        let k = Tensor::from_vec(noise(cout * c * 9, 7), vec![cout, c, 3, 3], dev).unwrap().to_dtype(dt).unwrap();
        let all = x.conv2d(&k, None, (1, 1), (1, 1)).unwrap();
        for i in 0..b {
            let one = x.narrow(0, i, 1).unwrap().contiguous().unwrap().conv2d(&k, None, (1, 1), (1, 1)).unwrap();
            let v = |t: &Tensor, ch: usize| t.narrow(1, ch, 1).unwrap().contiguous().unwrap().to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let part = all.narrow(0, i, 1).unwrap();
            for ch in [0, cout - 1] {
                let (p, q) = (v(&part, ch), v(&one, ch));
                assert!(q.iter().any(|x| x.abs() > 0.1));
                assert!(p == q, "{dt:?} cout {cout}, кадр {i}, канал {ch}");
            }
        }
    }
}
