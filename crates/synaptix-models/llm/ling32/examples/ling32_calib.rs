use std::path::PathBuf;

use synaptix_core::device::Device;
use synaptix_llm_ling32::calibrate::{calibrate_experts, CalibOpts};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        return Err("usage: ling32_calib <bundle.syn> <text.txt> <out.safetensors> [--tokens N] [--window W] [--chunk C] [--prior P]".into());
    }
    let bundle = PathBuf::from(&args[1]);
    let text = String::from_utf8_lossy(&std::fs::read(&args[2])?).into_owned();
    let out = PathBuf::from(&args[3]);
    let mut opts = CalibOpts {
        tokens: 32768,
        window: 4096,
        chunk: 1024,
        prior: 64,
    };
    let mut i = 4;
    while i < args.len() {
        if i + 1 >= args.len() {
            return Err(format!("missing value for {}", args[i]).into());
        }
        let v: usize = args[i + 1].parse()?;
        match args[i].as_str() {
            "--tokens" => opts.tokens = v,
            "--window" => opts.window = v,
            "--chunk" => opts.chunk = v,
            "--prior" => opts.prior = v,
            other => return Err(format!("unknown arg: {other}").into()),
        }
        i += 2;
    }

    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();

    let r = calibrate_experts(&bundle, &text, &out, Device::Cuda(0), &opts, &|done, n| {
        eprintln!("  calib {done}/{n}");
    })?;
    println!(
        "calib done: {} — {} expert matrices ({} rare), {} grams, {} tokens in {:.1}s",
        out.display(),
        r.matrices,
        r.rare,
        r.grams,
        r.tokens,
        r.seconds
    );
    Ok(())
}
