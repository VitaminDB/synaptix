//! Поканальная свёртка K×K NHWC: ядро против прямого счёта, края, все типы.
use synaptix_core::{device::Device, dtype::DType, tensor::Tensor};

fn host(t: &Tensor) -> Vec<f32> {
    t.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap()
}

#[test]
fn dwconv2d_matches_direct() {
    if synaptix_core::device::cuda::mem_info(0).is_err() {
        return;
    }
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let dev = Device::Cuda(0);
    for (b, h, w, c, k) in [(1usize, 5usize, 9usize, 8usize, 7usize), (2, 33, 47, 24, 7), (1, 16, 16, 8, 3), (3, 20, 31, 16, 5)] {
        let x: Vec<f32> = (0..b * h * w * c).map(|i| ((i * 37 % 101) as f32 - 50.0) / 32.0).collect();
        let wt: Vec<f32> = (0..k * k * c).map(|i| ((i * 53 % 67) as f32 - 33.0) / 64.0).collect();
        let mut want = vec![0f32; x.len()];
        for (o, v) in want.iter_mut().enumerate() {
            let (ch, px, py, bb) = (o % c, o / c % w, o / c / w % h, o / c / w / h);
            for j in 0..k {
                for i in 0..k {
                    let (yy, xx) = ((py + j).wrapping_sub(k / 2), (px + i).wrapping_sub(k / 2));
                    if yy < h && xx < w {
                        *v += x[((bb * h + yy) * w + xx) * c + ch] * wt[(j * k + i) * c + ch];
                    }
                }
            }
        }
        for (dt, tol) in [(DType::F32, 1e-4f32), (DType::F16, 3e-2), (DType::BF16, 2e-1)] {
            for d in [dev, Device::Cpu] {
                if d == Device::Cpu && dt != DType::F32 {
                    continue;
                }
                let xt = Tensor::from_vec(x.clone(), vec![b, h, w, c], d).unwrap().to_dtype(dt).unwrap();
                let wv = Tensor::from_vec(wt.clone(), vec![k * k, c], d).unwrap().to_dtype(dt).unwrap();
                let y = host(&xt.dwconv2d_nhwc(&wv).unwrap());
                let e = y.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(e < tol, "{d:?} {dt:?} {h}x{w}x{c} k{k}: {e}");
            }
        }
    }
}
