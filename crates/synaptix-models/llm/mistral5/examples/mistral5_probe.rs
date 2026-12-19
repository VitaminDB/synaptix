//! Пробник MXFP8-проекции бандла: `mistral5_probe <bundle.syn> <ключ веса> <x.f32 [T,K]> <каталог>`
//! — пишет деквант веса `w.f32` и выход слоя `y.f32` (сверка с эталоном).
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_llm_common::WeightSource;

fn save(path: &str, t: &Tensor) {
    let v = t.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
    std::fs::write(path, v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
}

fn main() {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let a: Vec<String> = std::env::args().collect();
    let w = synaptix_llm_mistral5::loader::Mistral5Weights::open(&a[1]).expect("бандл");
    let dev = Device::Cuda(0);
    let q = w.quant(&a[2], dev).expect("не квант").expect("квант");
    let (n, k) = (q.n(), q.k());
    eprintln!("{}: {:?} [{n}, {k}]", a[2], q.dtype());
    save(&format!("{}/w.f32", a[4]), &q.dequantize(DType::BF16).unwrap());
    let raw = std::fs::read(&a[3]).unwrap();
    let xv: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let t = xv.len() / k;
    let x = Tensor::from_vec(xv, vec![t, k], dev).unwrap().to_dtype(DType::BF16).unwrap();
    let lin = synaptix_llm_common::QLinear::Quant(q);
    save(&format!("{}/y.f32", a[4]), &lin.forward(&x).unwrap());
}
