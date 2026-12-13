use std::path::PathBuf;

use synaptix_core::device::Device;
use synaptix_music_acemusic_flash::{pipeline::wav_bytes, AceMusicFlash, FlashRequest, FlowSampler};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut bundle = PathBuf::from("/home/master/Storage/Нейросети/Модели/music/ace-music-v1-flash.syn");
    let mut out = PathBuf::from("/tmp/ace_flash_out.wav");
    let mut caption = String::from("Upbeat synthwave pop with warm analog pads and crisp drums");
    let mut lyrics = String::from("[Instrumental]");
    let mut duration: Option<f64> = Some(15.0);
    let mut use_abc = false;
    let mut steps = 15usize;
    let mut seed = 42u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--bundle" => {
                i += 1;
                bundle = PathBuf::from(&args[i]);
            }
            "-o" | "--out" => {
                i += 1;
                out = PathBuf::from(&args[i]);
            }
            "--caption" => {
                i += 1;
                caption = args[i].clone();
            }
            "--lyrics" => {
                i += 1;
                lyrics = args[i].clone();
            }
            "--duration" => {
                i += 1;
                duration = Some(args[i].parse()?);
            }
            "--abc" => {
                use_abc = true;
            }
            "--steps" => {
                i += 1;
                steps = args[i].parse()?;
            }
            "--seed" => {
                i += 1;
                seed = args[i].parse()?;
            }
            _ => {}
        }
        i += 1;
    }

    let device = Device::Cuda(0);
    let model = AceMusicFlash::open(&bundle, device)?;
    let req = FlashRequest {
        caption,
        lyrics,
        duration,
        use_abc,
        steps,
        seed,
        sampler: FlowSampler::Ab3,
        ..Default::default()
    };
    let mut last_stage = String::new();
    let res = model.generate(&req, &mut |stage, idx, total| {
        if stage != last_stage || idx % 50 == 0 || idx + 1 == total {
            eprint!("\r[ace-flash] {stage}: {idx}/{total}    ");
            last_stage = stage.to_string();
        }
        true
    })?;
    eprintln!();
    let secs = res.pcm.len() as f64 / (2.0 * res.sample_rate as f64);
    eprintln!(
        "[ace-flash] {:.1}s audio ({} frames) | lm {:.2}s | dit {:.2}s | dec {:.2}s",
        secs, res.frames, res.lm_seconds, res.dit_seconds, res.decode_seconds
    );
    eprintln!("[ace-flash] plan:\n{}", res.plan);
    if let Some(abc) = &res.abc {
        eprintln!("[ace-flash] abc ({} chars)", abc.len());
    }
    let wav = wav_bytes(&res.pcm, res.sample_rate, res.channels);
    std::fs::write(&out, wav)?;
    eprintln!("[ace-flash] wrote {}", out.display());
    Ok(())
}
