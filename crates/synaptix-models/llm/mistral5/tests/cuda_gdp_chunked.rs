//! Чанковый скан GDP (`gdp_scan_chunked`, подшаги общего Gated DeltaNet)
//! против последовательного ядра на случайных входах: выход и конечное
//! состояние совпадают до ошибки F32.

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_llm_mistral5::kern;

fn rnd(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 2.0 * scale
        })
        .collect()
}

fn rel(a: &Tensor, b: &Tensor) -> f32 {
    let a = a.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let b = b.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let d: f32 = a.iter().zip(&b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt();
    let n: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    d / n.max(1e-30)
}

#[test]
fn chunked_scan_matches_sequential() {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let dev = Device::Cuda(0);
    let (h, nh) = (24usize, 3usize);
    let c = h * 128 + h * nh * 128 + h * nh * 64;
    for t in [37usize, 300, 1029] {
        let conv = Tensor::from_vec(rnd(t * c, 1 + t as u64, 1.0), vec![t, c], dev).unwrap();
        let db = Tensor::from_vec(rnd(t * (h + h * nh), 7 + t as u64, 3.0), vec![t, h + h * nh], dev).unwrap();
        let a_log = Tensor::from_vec(rnd(h, 11, 1.0), vec![h], dev).unwrap();
        let dt_bias = Tensor::from_vec(rnd(h, 13, 1.0), vec![h], dev).unwrap();
        let s0 = rnd(h * 128 * 64, 17, 0.1);
        let st_a = Tensor::from_vec(s0.clone(), vec![h, 128, 64], dev).unwrap();
        let mut st_b = Tensor::from_vec(s0, vec![h, 128, 64], dev).unwrap();
        let oa = kern::gdp_scan(&conv, &db, &a_log, &dt_bias, &st_a, h, nh, None).unwrap();
        let ob = kern::gdp_scan_chunked(&conv, &db, &a_log, &dt_bias, &mut st_b, h, nh).unwrap();
        let (ro, rs) = (rel(&oa, &ob), rel(&st_a, &st_b));
        eprintln!("T={t}: выход {ro:.2e}, состояние {rs:.2e}");
        assert!(ro < 1e-3 && rs < 1e-3, "T={t}: выход {ro}, состояние {rs}");
    }
}
