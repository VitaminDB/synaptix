//! Поток кадров через любой `Upscaler` synaptix-vfx: `vfx_upscale model.syn in.mp4 out.rgb [масштаб]`.
//! Пишет сырые RGBA-кадры подряд и печатает число кадров, размер и время.
use std::io::{Read, Write};
use std::process::{Command, Stdio};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let scale: u32 = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(0);
    let o = Command::new("ffprobe").args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", &a[2]]).output().unwrap();
    let s = String::from_utf8_lossy(&o.stdout);
    let p: Vec<usize> = s.trim().split(',').map(|x| x.parse().unwrap()).collect();
    let (w, h) = (p[0], p[1]);
    let mut ch = Command::new("ffmpeg").args(["-v", "error", "-i", &a[2], "-f", "rawvideo", "-pix_fmt", "rgba", "-"]).stdout(Stdio::piped()).spawn().unwrap();
    let mut raw = Vec::new();
    ch.stdout.take().unwrap().read_to_end(&mut raw).unwrap();
    let mut up = synaptix_vfx::open_upscaler_scaled(std::path::Path::new(&a[1]), 0, scale).unwrap();
    eprintln!("{}: ×{}, задержка {}", up.name(), up.scale(), up.latency());
    let mut out = std::fs::File::create(&a[3]).unwrap();
    let (mut n, mut size) = (0usize, (0, 0));
    let t0 = std::time::Instant::now();
    {
        let mut emit = |f: synaptix_vfx::Frame| {
            out.write_all(f.rgba).unwrap();
            n += 1;
            size = (f.width, f.height);
        };
        for fr in raw.chunks_exact(w * h * 4) {
            up.push(fr, w as u32, h as u32, &mut emit).unwrap();
        }
        up.flush(&mut emit).unwrap();
    }
    eprintln!("кадров на входе {}, на выходе {n}, {}×{}, {:.1} с", raw.len() / (w * h * 4), size.0, size.1, t0.elapsed().as_secs_f64());
}
