//! `synaptix upscale-video` — увеличение видео Kandinsky 6 Video SR (×2, ×2,25, ×4).
//! Кадры читает и пишет ffmpeg, звук переносится из исходника.

use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};

use synaptix_core::dtype::DType;
use synaptix_video_kandinsky_vsr::pipeline::VideoFrames;
use synaptix_video_kandinsky_vsr::KandinskyVsr;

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

pub fn run(model: &Path, input: &Path, output: &Path, scale: f32, seed: u64, crf: u8, device_name: &str) -> R<()> {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let (w, h, fps) = probe(input)?;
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
            let c = Command::new("ffmpeg")
                .args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{ow}x{oh}"), "-r", &fps, "-i", "-", "-i"])
                .arg(input)
                .args(["-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-crf", &crf.to_string(), "-preset", "slow", "-pix_fmt", "yuv420p", "-c:a", "copy", "-shortest"])
                .arg(output)
                .stdin(Stdio::piped())
                .spawn()
                .map_err(|e| synaptix_video_kandinsky_vsr::KandinskyVsrError::Load(format!("ffmpeg: {e}")))?;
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
