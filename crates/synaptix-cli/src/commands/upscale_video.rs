//! `synaptix upscale-video` — увеличение видео Kandinsky 6 Video SR (×2, ×2,25, ×4)
//! или VOVR (×1…×4, потоком: длина видео не ограничена памятью).
//! Кадры читает и пишет ffmpeg, звук переносится из исходника.

use std::io::{Read, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};

use synaptix_core::dtype::DType;
use synaptix_video_kandinsky_vsr::pipeline::VideoFrames;
use synaptix_video_kandinsky_vsr::KandinskyVsr;
use synaptix_video_vovr::Vovr;

use crate::commands::device;

type R<T> = Result<T, Box<dyn std::error::Error>>;

fn probe(path: &Path) -> R<(usize, usize, String)> {
    let o = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate", "-of", "csv=p=0"])
        .arg(path)
        .output()?;
    let s = String::from_utf8_lossy(&o.stdout);
    let p: Vec<&str> = s.trim().split(',').collect();
    if p.len() < 3 {
        return Err(format!("{}: нет видеопотока", path.display()).into());
    }
    Ok((p[0].parse()?, p[1].parse()?, p[2].to_string()))
}

/// Кодер выхода: кадры RGB из stdin, звук — из исходника.
fn encoder(input: &Path, output: &Path, w: usize, h: usize, fps: &str, crf: u8) -> std::io::Result<Child> {
    Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{w}x{h}"), "-r", fps, "-i", "-", "-i"])
        .arg(input)
        .args(["-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-crf", &crf.to_string(), "-preset", "slow", "-pix_fmt", "yuv420p", "-c:a", "copy"])
        .arg(output)
        .stdin(Stdio::piped())
        .spawn()
}

/// Бандл или каталог модели VOVR.
fn is_vovr(model: &Path) -> bool {
    if model.is_dir() {
        return std::fs::read_to_string(model.join("config.json")).is_ok_and(|s| s.contains("\"vovr\""));
    }
    synaptix_bundle::Bundle::open(model).is_ok_and(|b| b.meta().arch == synaptix_video_vovr::ARCH)
}

#[allow(clippy::too_many_arguments)]
fn run_vovr(model: &Path, input: &Path, output: &Path, scale: f32, seed: u64, crf: u8, device_name: &str, (w, h, fps): (usize, usize, &str)) -> R<()> {
    if scale.fract() != 0.0 || !(1.0..=4.0).contains(&scale) {
        return Err(format!("VOVR: масштаб ×{scale}, а нужно 1, 2, 3 или 4").into());
    }
    let t0 = std::time::Instant::now();
    let m = Vovr::load(model, device::resolve(device_name))?;
    let mut s = m.stream(w, h, scale as usize, seed)?;
    s.profile = std::env::var_os("VOVR_PROFILE").is_some();
    let (ow, oh) = s.output();
    eprintln!("synaptix upscale-video: {} — {w}×{h} → {ow}×{oh}, VOVR, модель загружена за {:.1} с", input.display(), t0.elapsed().as_secs_f32());
    let mut dec = Command::new("ffmpeg").args(["-v", "error", "-i"]).arg(input).args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]).stdout(Stdio::piped()).spawn()?;
    let mut raw = std::io::BufReader::with_capacity(1 << 20, dec.stdout.take().ok_or("ffmpeg: нет вывода")?);
    let mut enc = encoder(input, output, ow, oh, fps, crf)?;
    let mut sink = enc.stdin.take().ok_or("ffmpeg: нет ввода")?;
    let t1 = std::time::Instant::now();
    let mut failed: Option<std::io::Error> = None;
    let mut shown = 0usize;
    let mut buf = vec![0u8; w * h * 3];
    let mut put = |f: synaptix_video_vovr::pipeline::RgbFrame| {
        if failed.is_none() {
            failed = sink.write_all(&f.rgb).err();
        }
    };
    loop {
        match raw.read_exact(&mut buf) {
            Ok(()) => s.push(&m, &buf, &mut put)?,
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.into()),
        }
        if s.stats.frames >= shown + 100 {
            shown = s.stats.frames;
            eprintln!("  {shown} кадров, {:.1} кадр/с", shown as f64 / t1.elapsed().as_secs_f64());
        }
    }
    s.finish(&m, &mut put)?;
    if let Some(e) = failed {
        return Err(format!("ffmpeg: {e}").into());
    }
    drop(sink);
    dec.wait()?;
    if !enc.wait()?.success() {
        return Err("ffmpeg не записал выход".into());
    }
    let (st, secs) = (&s.stats, t1.elapsed().as_secs_f64());
    eprintln!(
        "synaptix upscale-video: → {} — {} кадров за {secs:.1} с ({:.2} кадр/с; плиток {}{}; кодер {:.1}, DINOv2 {:.1}, DiT {:.1}, декодер {:.1} с)",
        output.display(),
        st.frames,
        st.frames as f64 / secs,
        st.tiles,
        if st.host_cache { ", кэш внимания в ОЗУ" } else { "" },
        st.encode_ms / 1e3,
        st.dino_ms / 1e3,
        st.dit_ms / 1e3,
        st.decode_ms / 1e3
    );
    Ok(())
}

pub fn run(model: &Path, input: &Path, output: &Path, scale: f32, seed: u64, crf: u8, device_name: &str) -> R<()> {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let (w, h, fps) = probe(input)?;
    if is_vovr(model) {
        return run_vovr(model, input, output, scale, seed, crf, device_name, (w, h, &fps));
    }
    let mut child = Command::new("ffmpeg").args(["-v", "error", "-i"]).arg(input).args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]).stdout(Stdio::piped()).spawn()?;
    let mut raw = Vec::new();
    child.stdout.take().ok_or("ffmpeg: нет вывода")?.read_to_end(&mut raw)?;
    child.wait()?;
    let frames: Vec<Vec<u8>> = raw.chunks_exact(w * h * 3).map(|c| c.to_vec()).collect();
    drop(raw);
    eprintln!("synaptix upscale-video: {} — {w}×{h}, {} кадров, ×{scale}", input.display(), frames.len());
    let t0 = std::time::Instant::now();
    let m = KandinskyVsr::load(model, device::resolve(device_name), DType::BF16)?;
    eprintln!("  модель загружена за {:.1} с", t0.elapsed().as_secs_f32());
    let v = VideoFrames { w, h, frames };
    let n = v.frames.len();
    let mut enc: Option<std::process::Child> = None;
    let t1 = std::time::Instant::now();
    let st = m.upscale_long(&v, scale, seed, 121, 9, &mut |d, k| eprintln!("  часть {d}/{k}: {:.0} с", t1.elapsed().as_secs_f64()), &mut |fr, ow, oh| {
        if enc.is_none() {
            let c = encoder(input, output, ow, oh, &fps, crf).map_err(|e| synaptix_video_kandinsky_vsr::KandinskyVsrError::Load(format!("ffmpeg: {e}")))?;
            enc = Some(c);
        }
        let sin = enc.as_mut().and_then(|e| e.stdin.as_mut()).ok_or_else(|| synaptix_video_kandinsky_vsr::KandinskyVsrError::Load("ffmpeg: нет ввода".into()))?;
        for f in fr {
            sin.write_all(f).map_err(|e| synaptix_video_kandinsky_vsr::KandinskyVsrError::Load(format!("ffmpeg: {e}")))?;
        }
        Ok(())
    })?;
    if let Some(mut e) = enc {
        drop(e.stdin.take());
        e.wait()?;
    }
    let secs = t1.elapsed().as_secs_f64();
    eprintln!(
        "synaptix upscale-video: → {} за {secs:.0} с ({:.2} с на кадр; DiT {:.0} с, VAE {:.0} с)",
        output.display(),
        secs / n as f64,
        st.dit_ms / 1e3,
        (st.encode_ms + st.decode_ms) / 1e3
    );
    Ok(())
}
