//! Причинность: логиты первых n/2 позиций при прогоне n токенов должны
//! совпадать с прогоном одних n/2 (будущее не должно влиять на прошлое).
//!
//!   causal_check <модель> <текст.txt> [n, 512]

use std::path::PathBuf;

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::precision::PrecisionConfig;
use synaptix_llm_qwen4_exp::Qwen4ExpPipeline;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let n: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(512);
    let prec = match std::env::var("LOGIT_KL_PRECISION").as_deref() {
        Ok("f16") => PrecisionConfig::dense(DType::F16),
        Ok("bf16") => PrecisionConfig::dense(DType::BF16),
        _ => PrecisionConfig::nvfp4(),
    };
    let p = Qwen4ExpPipeline::load_with_precision(&PathBuf::from(&a[1]), Device::Cuda(0), prec, Some(n + 64))?;
    let text = String::from_utf8_lossy(&std::fs::read(&a[2])?).into_owned();
    let ids: Vec<u32> = p.encode(&text)?.into_iter().take(n).collect();
    let h = n / 2;
    let run = |k: usize| -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let mut c = p.make_cache(n + 8)?;
        let t = p.model.forward(&ids[..k], &mut c)?;
        Ok(t.to_device(Device::Cpu)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?)
    };
    let full = run(n)?;
    let half = run(h)?;
    let v = p.config.vocab_size;
    if full.len() != n * v || half.len() != h * v {
        println!("логиты не на все позиции: {} и {} (словарь {v})", full.len(), half.len());
        return Ok(());
    }
    let am = |r: &[f32]| r.iter().enumerate().fold(0, |b, (i, x)| if *x > r[b] { i } else { b });
    let mut worst = 0f32;
    let mut diff_top = 0;
    for i in 0..h {
        let (x, y) = (&full[i * v..(i + 1) * v], &half[i * v..(i + 1) * v]);
        let d = x.iter().zip(y).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        worst = worst.max(d);
        if am(x) != am(y) {
            diff_top += 1;
        }
        if i % 32 == 0 || i + 1 == h {
            println!("позиция {i:4}: макс. |Δлогит| {d:.4}");
        }
    }
    println!("итог: макс. |Δ| {worst:.4}, разный top-1 на {diff_top} из {h} позиций");
    Ok(())
}
