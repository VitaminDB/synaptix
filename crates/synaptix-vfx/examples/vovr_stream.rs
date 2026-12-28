//! VOVR через [`synaptix_vfx::Upscaler`]: число и размер кадров, сброс, смена размера,
//! возврат видеопамяти: `vovr_stream бандл`.
fn main() {
    let path = std::path::PathBuf::from(std::env::args().nth(1).expect("бандл"));
    let mut up = synaptix_vfx::open_upscaler_scaled(&path, 0, 2).unwrap();
    println!("{} ×{} задержка {}", up.name(), up.scale(), up.latency());
    let frame = |w: usize, h: usize, i: usize| -> Vec<u8> { (0..w * h).flat_map(|p| [((p % w + i) % 256) as u8, (p / w % 256) as u8, 90, 255]).collect() };
    let mut run = |w: usize, h: usize, n: usize, flush: bool| {
        let (mut out, mut lag, mut diff) = (0usize, 0usize, 0f64);
        let mut emit = |f: synaptix_vfx::Frame| {
            assert_eq!((f.width as usize, f.height as usize, f.rgba.len()), (w * 2, h * 2, w * h * 16));
            let src = frame(w, h, out);
            // кадр на своём месте: среднее отличие от источника мало
            let (x, y) = (w / 2, h / 2);
            diff += (f.rgba[(y * 2 * w * 2 + x * 2) * 4 + 1] as f64 - src[(y * w + x) * 4 + 1] as f64).abs();
            out += 1;
        };
        for i in 0..n {
            up.push(&frame(w, h, i), w as u32, h as u32, &mut emit).unwrap();
        }
        if flush {
            up.flush(&mut emit).unwrap();
        } else {
            up.reset();
        }
        lag += n - out;
        println!("{w}×{h}: вошло {n}, вышло {out}, не вышло {lag}, отличие {:.1}", diff / out.max(1) as f64);
        out
    };
    for n in [1, 4, 5, 18, 37] {
        assert_eq!(run(256, 256, n, true), n);
    }
    run(256, 256, 40, false);
    assert_eq!(run(320, 240, 21, true), 21);
}
