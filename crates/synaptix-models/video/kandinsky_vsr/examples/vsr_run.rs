//! Увеличение видеофайла Kandinsky 6 Video SR с замерами.
//!
//! `vsr_run model in.mp4 out.mp4 [масштаб=2] [зерно=1137]` — звук переносится из
//! исходника. Env: `VSR_WINDOW` (кадров в окне, 121), `VSR_MAX_FRAMES`,
//! `VSR_FAST` (0 — плитки как у оригинала).

use std::io::{Read, Write};
use std::process::{Command, Stdio};

use synaptix_core::{device::Device, dtype::DType};
use synaptix_video_kandinsky_vsr::pipeline::VideoFrames;
use synaptix_video_kandinsky_vsr::KandinskyVsr;

fn probe(path: &str) -> (usize, usize, String) {
    let o = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate", "-of", "csv=p=0", path])
        .output()
        .unwrap();
    let s = String::from_utf8_lossy(&o.stdout);
    let p: Vec<&str> = s.trim().split(',').collect();
    (p[0].parse().unwrap(), p[1].parse().unwrap(), p[2].to_string())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let scale: f32 = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(2.0);
    let seed: u64 = a.get(5).map(|s| s.parse().unwrap()).unwrap_or(1137);
    let window: usize = std::env::var("VSR_WINDOW").ok().and_then(|s| s.parse().ok()).unwrap_or(121);
    let max_frames: usize = std::env::var("VSR_MAX_FRAMES").ok().and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
    let (w, h, fps) = probe(&a[2]);
    let mut child = Command::new("ffmpeg").args(["-v", "error", "-i", &a[2], "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]).stdout(Stdio::piped()).spawn().unwrap();
    let mut raw = Vec::new();
    child.stdout.take().unwrap().read_to_end(&mut raw).unwrap();
    child.wait().unwrap();
    let frames: Vec<Vec<u8>> = raw.chunks_exact(w * h * 3).take(max_frames).map(|c| c.to_vec()).collect();
    eprintln!("вход {w}×{h}, {} кадров, {fps} к/с, ×{scale}", frames.len());
    let t0 = std::time::Instant::now();
    let mut m = KandinskyVsr::load(&a[1], Device::Cuda(0), DType::BF16).unwrap();
    // VSR_FAST=0 — как у оригинала; 1 (по умолчанию) — сведение плиток в латенте
    if std::env::var("VSR_FAST").as_deref() != Ok("0") {
        m = m.fast();
    }
    eprintln!("загрузка: {:.1} с", t0.elapsed().as_secs_f64());
    let v = VideoFrames { w, h, frames };
    let mut enc: Option<std::process::Child> = None;
    let out_path = a[3].clone();
    let src = a[2].clone();
    let fps2 = fps.clone();
    let t1 = std::time::Instant::now();
    let st = m
        .upscale_long(&v, scale, seed, window, 9, &mut |d, n| eprintln!("  часть {d}/{n}: {:.1} с", t1.elapsed().as_secs_f64()), &mut |fr, ow, oh| {
            let e = enc.get_or_insert_with(|| {
                Command::new("ffmpeg")
                    .args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{ow}x{oh}"), "-r", &fps2, "-i", "-", "-i", &src])
                    .args(["-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-crf", "14", "-preset", "slow", "-pix_fmt", "yuv420p", "-c:a", "copy", "-shortest", &out_path])
                    .stdin(Stdio::piped())
                    .spawn()
                    .unwrap()
            });
            let sin = e.stdin.as_mut().unwrap();
            for f in fr {
                sin.write_all(f).unwrap();
            }
            Ok(())
        })
        .unwrap();
    let secs = t1.elapsed().as_secs_f64();
    if let Some(mut e) = enc {
        drop(e.stdin.take());
        e.wait().unwrap();
    }
    eprintln!(
        "готово за {secs:.1} с ({:.2} с на кадр): плиток {}, VAE-энкодер {:.1} с, увеличитель {:.1} с, DiT {:.1} с, VAE-декодер {:.1} с → {}",
        secs / v.frames.len() as f64,
        st.tiles,
        st.encode_ms / 1e3,
        st.upscale_ms / 1e3,
        st.dit_ms / 1e3,
        st.decode_ms / 1e3,
        a[3]
    );
}
