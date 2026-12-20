use std::path::Path;

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::precision::PrecisionConfig;
use synaptix_llm_muse_glimmer::MusePipeline;

#[test]
#[ignore]
fn muse_glimmer_15_nvfp4_kv_1m_allocation() {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let path = Path::new("/home/master/Storage/Нейросети/Модели/llm/muse-glimmer-1.5.syn");
    assert!(path.exists(), "missing {}", path.display());
    let mut prec = PrecisionConfig::dense(DType::BF16);
    prec.kv = DType::NVFP4;
    let mut pipe = MusePipeline::load_with_precision(path, Device::Cuda(0), prec, Some(1_048_576))
        .expect("load muse-glimmer-1.5");
    assert_eq!(pipe.model.kv_bytes_per_token(), 3744);
    assert!(!pipe.model.kv_all_dense());
    let has_df = pipe.load_dflash(path, prec).expect("load dflash");
    assert!(has_df, "expected dflash in bundle");
    let kv = pipe.model.make_kv_cache(1, 1_048_576).expect("allocate 1M NVFP4 KV cache");
    assert_eq!(kv.max_seq, 1_048_576);
    let fixed = pipe.model.kv_fixed_bytes(1, 1_048_576);
    let total_gib = (fixed + 1_048_576 * pipe.model.kv_bytes_per_token()) as f64 / (1024.0 * 1024.0 * 1024.0);
    eprintln!("1M KV allocated OK: bpt={} fixed={} total={total_gib:.2} GiB", pipe.model.kv_bytes_per_token(), fixed);
}
