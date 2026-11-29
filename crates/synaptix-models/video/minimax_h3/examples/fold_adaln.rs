use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use synaptix_bundle::{Bundle, BundleBuilder, FileTag, StDtype, StreamTensor, TensorStream, CAP_QUANT_WEIGHTS};
use synaptix_core::{device::Device, dtype::DType, tensor::Tensor};
use synaptix_io::{SafetensorsLoader, WeightLoader};
use synaptix_video_minimax_h3::adaln::TimeEmbedder;

fn st_dtype(dt: DType) -> StDtype {
    match dt {
        DType::F64 => StDtype::F64,
        DType::F32 => StDtype::F32,
        DType::F16 => StDtype::F16,
        DType::BF16 => StDtype::BF16,
        DType::I64 => StDtype::I64,
        DType::I32 => StDtype::I32,
        DType::U8 => StDtype::U8,
        _ => StDtype::U8,
    }
}

/// Top-R right singular vectors of Xc (N x D) via subspace iteration in f64.
fn top_basis_f64(x: &[f32], n: usize, d: usize, rank: usize) -> (Vec<f32>, Vec<f32>, f64) {
    let mut mean = vec![0.0f64; d];
    for i in 0..n {
        let row = &x[i * d..(i + 1) * d];
        for j in 0..d {
            mean[j] += row[j] as f64;
        }
    }
    for m in &mut mean {
        *m /= n as f64;
    }
    let mut xc = vec![0.0f64; n * d];
    let mut norm2 = 0.0f64;
    for i in 0..n {
        for j in 0..d {
            let v = x[i * d + j] as f64 - mean[j];
            xc[i * d + j] = v;
            norm2 += v * v;
        }
    }
    // Initialize basis V [rank, d] with deterministic samples from xc.
    let mut v = vec![0.0f64; rank * d];
    for r in 0..rank {
        let idx = (r * (n - 1)) / rank.max(1);
        v[r * d..(r + 1) * d].copy_from_slice(&xc[idx * d..(idx + 1) * d]);
    }
    let orthonormalize = |mat: &mut [f64], rows: usize, cols: usize| {
        for r in 0..rows {
            for p in 0..r {
                let mut dot = 0.0f64;
                for c in 0..cols {
                    dot += mat[r * cols + c] * mat[p * cols + c];
                }
                for c in 0..cols {
                    mat[r * cols + c] -= dot * mat[p * cols + c];
                }
            }
            let mut s = 0.0f64;
            for c in 0..cols {
                s += mat[r * cols + c] * mat[r * cols + c];
            }
            let inv = if s > 1e-30 { 1.0 / s.sqrt() } else { 0.0 };
            for c in 0..cols {
                mat[r * cols + c] *= inv;
            }
        }
    };
    orthonormalize(&mut v, rank, d);

    let mut u = vec![0.0f64; n * rank];
    for _ in 0..40 {
        // u = xc @ v^T  [n, rank]
        for i in 0..n {
            let xr = &xc[i * d..(i + 1) * d];
            for r in 0..rank {
                let vr = &v[r * d..(r + 1) * d];
                let mut acc = 0.0f64;
                for j in 0..d {
                    acc += xr[j] * vr[j];
                }
                u[i * rank + r] = acc;
            }
        }
        // v = u^T @ xc  [rank, d]
        v.fill(0.0);
        for i in 0..n {
            let xr = &xc[i * d..(i + 1) * d];
            for r in 0..rank {
                let ur = u[i * rank + r];
                let vr = &mut v[r * d..(r + 1) * d];
                for j in 0..d {
                    vr[j] += ur * xr[j];
                }
            }
        }
        orthonormalize(&mut v, rank, d);
    }

    // Measure relative RMS residual.
    let mut err2 = 0.0f64;
    for i in 0..n {
        let xr = &xc[i * d..(i + 1) * d];
        let mut coeffs = vec![0.0f64; rank];
        for r in 0..rank {
            let vr = &v[r * d..(r + 1) * d];
            let mut acc = 0.0f64;
            for j in 0..d {
                acc += xr[j] * vr[j];
            }
            coeffs[r] = acc;
        }
        for j in 0..d {
            let mut rec = 0.0f64;
            for r in 0..rank {
                rec += coeffs[r] * v[r * d + j];
            }
            let diff = xr[j] - rec;
            err2 += diff * diff;
        }
    }
    let rel_rms = (err2 / norm2).sqrt();
    let mean_f32: Vec<f32> = mean.into_iter().map(|z| z as f32).collect();
    let basis_f32: Vec<f32> = v.into_iter().map(|z| z as f32).collect();
    (mean_f32, basis_f32, rel_rms)
}

enum Item {
    Raw(String),
    FoldWeight(String),
    FoldBias { bias: String, weight: String },
    Extra(Vec<u8>),
}

struct CopyStream {
    loader: SafetensorsLoader,
    plan: Vec<StreamTensor>,
}

impl TensorStream for CopyStream {
    fn plan(&self) -> &[StreamTensor] {
        &self.plan
    }
    fn write_tensor(&mut self, index: usize, w: &mut dyn Write) -> synaptix_bundle::Result<()> {
        let name = &self.plan[index].name;
        let (bytes, _, _) = self
            .loader
            .raw_bytes(name)
            .ok_or_else(|| synaptix_bundle::Error::Safetensors(format!("missing {name}")))?;
        w.write_all(bytes)?;
        Ok(())
    }
}

struct FoldStream {
    loader: SafetensorsLoader,
    plan: Vec<StreamTensor>,
    items: Vec<Item>,
    basis_t: Tensor,
    mean_col: Tensor,
    device: Device,
    folded_count: usize,
}

impl TensorStream for FoldStream {
    fn plan(&self) -> &[StreamTensor] {
        &self.plan
    }
    fn write_tensor(&mut self, index: usize, w: &mut dyn Write) -> synaptix_bundle::Result<()> {
        match &self.items[index] {
            Item::Raw(name) => {
                let (bytes, _, _) = self
                    .loader
                    .raw_bytes(name)
                    .ok_or_else(|| synaptix_bundle::Error::Safetensors(format!("missing {name}")))?;
                w.write_all(bytes)?;
            }
            Item::FoldWeight(name) => {
                self.folded_count += 1;
                eprint!("\r  [{:2}/51] folding {name}   ", self.folded_count);
                let tw = self
                    .loader
                    .load_to(name, self.device, DType::F32)
                    .map_err(|e| synaptix_bundle::Error::Safetensors(e.to_string()))?;
                let wf = tw
                    .matmul(&self.basis_t)
                    .and_then(|t| t.to_dtype(DType::BF16))
                    .and_then(|t| t.to_device(Device::Cpu))
                    .map_err(|e| synaptix_bundle::Error::Safetensors(e.to_string()))?;
                let bytes = wf
                    .to_bytes()
                    .map_err(|e| synaptix_bundle::Error::Safetensors(e.to_string()))?;
                w.write_all(&bytes)?;
            }
            Item::FoldBias { bias, weight } => {
                let tb = self
                    .loader
                    .load_to(bias, self.device, DType::F32)
                    .map_err(|e| synaptix_bundle::Error::Safetensors(e.to_string()))?;
                let tw = self
                    .loader
                    .load_to(weight, self.device, DType::F32)
                    .map_err(|e| synaptix_bundle::Error::Safetensors(e.to_string()))?;
                let out = tw.dims()[0];
                let bf = tw
                    .matmul(&self.mean_col)
                    .and_then(|d| d.reshape(vec![out]))
                    .and_then(|d| tb.add(&d))
                    .and_then(|t| t.to_device(Device::Cpu))
                    .map_err(|e| synaptix_bundle::Error::Safetensors(e.to_string()))?;
                let bytes = bf
                    .to_bytes()
                    .map_err(|e| synaptix_bundle::Error::Safetensors(e.to_string()))?;
                w.write_all(&bytes)?;
            }
            Item::Extra(bytes) => {
                w.write_all(bytes)?;
            }
        }
        Ok(())
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();

    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: fold_adaln <input.syn> <output.syn> [rank=8]");
        std::process::exit(1);
    }
    let src = PathBuf::from(&args[1]);
    let dst = PathBuf::from(&args[2]);
    let rank: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(8);
    let t0 = Instant::now();
    let device = Device::Cuda(0);

    let bundle = Bundle::open(&src)?;
    let meta = bundle.meta().clone();
    let tf_loader = SafetensorsLoader::open_bundle(&src, Some("transformer"))?;

    // 1. Evaluate silu(time_embedder(t)) over 1025 grid points in [0, 1000].
    let te = TimeEmbedder::new(
        tf_loader.load_to("time_embedder.proj_in.weight", device, DType::F32)?,
        tf_loader.load_to("time_embedder.proj_in.bias", device, DType::F32)?,
        tf_loader.load_to("time_embedder.proj_out.weight", device, DType::F32)?,
        tf_loader.load_to("time_embedder.proj_out.bias", device, DType::F32)?,
        256,
    );
    let n_grid = 1025usize;
    let ts: Vec<f32> = (0..n_grid).map(|i| (i as f32) / ((n_grid - 1) as f32)).collect();
    let x = te.forward(&ts, device)?.silu()?.to_device(Device::Cpu)?;
    let hidden = x.dims()[1];
    let x_vec: Vec<f32> = x.reshape(vec![n_grid * hidden])?.to_vec1()?;
    let (mean_f32, basis_f32, rel_rms) = top_basis_f64(&x_vec, n_grid, hidden, rank);
    eprintln!("[fold_adaln] rank={rank}, hidden={hidden}, rel_rms={rel_rms:.3e} ({:.2}s)", t0.elapsed().as_secs_f64());

    let basis_t = Tensor::from_vec(basis_f32.clone(), vec![rank, hidden], device)?
        .transpose(0, 1)?
        .contiguous()?;
    let mean_col = Tensor::from_vec(mean_f32.clone(), vec![hidden, 1], device)?;

    // 2. Build transformer stream plan.
    let mut plan = Vec::new();
    let mut items = Vec::new();
    let mut infos: Vec<(String, DType, Vec<usize>)> = tf_loader
        .infos()
        .map(|(n, d, s)| (n.to_string(), d, s.to_vec()))
        .collect();
    infos.sort_by(|a, b| a.0.cmp(&b.0));

    for (name, dt, shape) in infos {
        if name.ends_with(".adaln_proj.linear.weight") && shape.len() == 2 && shape[1] == hidden {
            plan.push(StreamTensor { name: name.clone(), dtype: StDtype::BF16, shape: vec![shape[0], rank] });
            items.push(Item::FoldWeight(name));
        } else if name.ends_with(".adaln_proj.linear.bias") {
            let weight = name.replace(".bias", ".weight");
            plan.push(StreamTensor { name: name.clone(), dtype: StDtype::F32, shape });
            items.push(Item::FoldBias { bias: name, weight });
        } else if let Some((_, rdt, rsh)) = tf_loader.raw_bytes(&name) {
            plan.push(StreamTensor { name: name.clone(), dtype: st_dtype(rdt), shape: rsh.to_vec() });
            items.push(Item::Raw(name));
        } else {
            for suf in [".qpacked", ".qscales", ".qscales2"] {
                let sub = format!("{name}{suf}");
                if let Some((_, rdt, rsh)) = tf_loader.raw_bytes(&sub) {
                    plan.push(StreamTensor { name: sub.clone(), dtype: st_dtype(rdt), shape: rsh.to_vec() });
                    items.push(Item::Raw(sub));
                }
            }
        }
    }
    plan.push(StreamTensor { name: "adaln_basis".into(), dtype: StDtype::F32, shape: vec![rank, hidden] });
    items.push(Item::Extra(f32_bytes(&basis_f32)));
    plan.push(StreamTensor { name: "adaln_mean".into(), dtype: StDtype::F32, shape: vec![hidden] });
    items.push(Item::Extra(f32_bytes(&mean_f32)));

    let mut builder = BundleBuilder::new(format!("{}-adaln{rank}", meta.id), meta.version.clone())
        .arch(meta.arch.clone())
        .purpose(meta.purpose.clone())
        .require_capability(CAP_QUANT_WEIGHTS);

    for (cname, cprefix) in &meta.components {
        builder = builder.component(cname.clone(), cprefix.clone());
    }
    let fold_stream = FoldStream {
        loader: tf_loader,
        plan,
        items,
        basis_t,
        mean_col,
        device,
        folded_count: 0,
    };
    builder = builder.add_tensor_stream("transformer", Box::new(fold_stream));

    for (cname, _) in &meta.components {
        if cname == "transformer" {
            continue;
        }
        let l = SafetensorsLoader::open_bundle(&src, Some(cname))?;
        let mut p: Vec<StreamTensor> = l
            .infos()
            .map(|(n, d, s)| StreamTensor { name: n.to_string(), dtype: st_dtype(d), shape: s.to_vec() })
            .collect();
        p.sort_by(|a, b| a.name.cmp(&b.name));
        builder = builder.add_tensor_stream(cname, Box::new(CopyStream { loader: l, plan: p }));
    }

    for entry in &bundle.cdir().entries {
        if !entry.name.starts_with("tensors:") {
            if let Ok(bytes) = bundle.read_file(&entry.name) {
                builder = builder.add_file_bytes(&entry.name, bytes.to_vec(), FileTag::Inference)?;
            }
        }
    }

    builder.write(&dst)?;
    eprintln!("\n[fold_adaln] done in {:.1}s → {}", t0.elapsed().as_secs_f64(), dst.display());
    let _ = Arc::new(());
    Ok(())
}
