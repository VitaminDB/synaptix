use std::path::PathBuf;
use std::time::Instant;

use synaptix_core::{device::Device, dtype::DType};
use synaptix_music_acemusic_flash::{
    decoder::FlashAudioDecoder,
    dit::noise::seeded_noise,
    loader::Comp,
    AceMusicFlash,
};

fn read_f32_bin(path: &str) -> Option<Vec<f32>> {
    let bytes = std::fs::read(path).ok()?;
    Some(
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

fn stats(name: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{name}: len mismatch {} vs {}", a.len(), b.len());
    let mut max_abs = 0.0f32;
    let mut sum_sq_err = 0.0f64;
    let mut sum_sq_ref = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        if d > max_abs {
            max_abs = d;
        }
        sum_sq_err += (x - y) as f64 * (x - y) as f64;
        sum_sq_ref += y as f64 * y as f64;
    }
    let rel_l2 = (sum_sq_err / sum_sq_ref.max(1e-12)).sqrt();
    let snr_db = 10.0 * (sum_sq_ref / sum_sq_err.max(1e-18)).log10();
    eprintln!("[parity] {name}: max_abs={max_abs:.6e} rel_l2={rel_l2:.6e} snr={snr_db:.1} dB");
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();

    let bundle = PathBuf::from("/home/master/Storage/Нейросети/Модели/music/ace-music-v1-flash.syn");
    let dev = Device::Cuda(0);
    let flash = AceMusicFlash::open(&bundle, dev)?;

    if let (Some(ref_noise), Some(ref_wav)) = (read_f32_bin("/tmp/ref_noise.bin"), read_f32_bin("/tmp/ref_wav.bin")) {
        let got_noise_t = seeded_noise(16, 42, Device::Cpu)?;
        let got_noise: Vec<f32> = got_noise_t.flatten_all()?.to_vec1()?;
        stats("seeded_noise(16, 42)", &got_noise, &ref_noise);
        let lat8 = got_noise_t.narrow(0, 0, 8)?.contiguous()?;
        for (label, dt) in [("decoder_f32_cuda", DType::F32), ("decoder_f16_cuda", DType::F16)] {
            let dec_comp = Comp::open(&bundle, "decoder", dev)?;
            let dec = FlashAudioDecoder::load(&dec_comp, &flash.config().decoder, dt)?;
            let wav_pairs = dec.decode_chunk(&lat8)?;
            let mut flat = Vec::with_capacity(wav_pairs.len() * 2);
            for [l, r] in wav_pairs {
                flat.push(l);
                flat.push(r);
            }
            stats(label, &flat, &ref_wav);
        }
    }

    let dec_comp = Comp::open(&bundle, "decoder", dev)?;
    let dec = FlashAudioDecoder::load(&dec_comp, &flash.config().decoder, DType::F16)?;
    let lat128 = seeded_noise(128, 42, Device::Cpu)?;
    let _ = dec.decode_chunk(&lat128)?;
    let t0 = Instant::now();
    let _ = dec.decode_chunk(&lat128)?;
    eprintln!("[bench] decoder_f16_cuda 128-frame chunk: {:.1} ms", t0.elapsed().as_secs_f64() * 1000.0);
    Ok(())
}
