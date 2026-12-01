use std::path::PathBuf;
use std::time::Instant;

use synaptix_core::device::Device;

fn main() {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();

    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: ling32_convert <hf_dir> <out.syn> [--calib <calib.safetensors>]");
        std::process::exit(2);
    }
    let hf_dir = PathBuf::from(&args[1]);
    let out = PathBuf::from(&args[2]);
    let mut calib: Option<PathBuf> = None;
    let mut i = 3;
    while i < args.len() {
        if args[i] == "--calib" && i + 1 < args.len() {
            calib = Some(PathBuf::from(&args[i + 1]));
            i += 2;
        } else {
            eprintln!("unknown arg: {}", args[i]);
            std::process::exit(2);
        }
    }
    let t0 = Instant::now();
    if let Err(e) = synaptix_llm_ling32::convert_hf_to_syn_with_calib(
        &hf_dir,
        &out,
        calib.as_deref(),
        Device::Cuda(0),
    ) {
        eprintln!("convert error: {e}");
        std::process::exit(1);
    }
    let sz = std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0);
    eprintln!(
        "done: {} ({:.2} GB) in {:.1}s",
        out.display(),
        sz as f64 / 1e9,
        t0.elapsed().as_secs_f64()
    );
}
