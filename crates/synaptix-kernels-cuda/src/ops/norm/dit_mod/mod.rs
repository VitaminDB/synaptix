//! Слитые шаги блока DiT с AdaLN-модуляцией (`dit_mod.cu`): остаток с гейтом,
//! сдвиг и LN-модуляция следующей нормы одним запуском.

use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaStream, LaunchConfig, PushKernelArg};
use parking_lot::Mutex;
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};

use crate::runtime::compile::{compile_module, load_fn};

pub struct DitModKernels {
    _module: Arc<CudaModule>,
    bf16: CudaFunction,
    f16: CudaFunction,
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<DitModKernels>)>>> = OnceLock::new();

impl DitModKernels {
    pub fn for_context(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
        let key = Arc::as_ptr(ctx) as usize;
        if let Some((_, v)) = cache.lock().iter().find(|(k, _)| *k == key) {
            return Ok(v.clone());
        }
        let module = compile_module(ctx, include_str!("dit_mod.cu"), "dit_mod.cu")?;
        let new = Arc::new(Self { bf16: load_fn(&module, "dit_mod_bf16")?, f16: load_fn(&module, "dit_mod_f16")?, _module: module });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }
}

/// Адреса (0 — нет): `x, y, gate, bias, scale, shift, xout, nout`.
#[allow(clippy::too_many_arguments)]
pub fn dit_mod(k: &DitModKernels, stream: &Arc<CudaStream>, dtype: DType, ptrs: [u64; 8], rows: u32, d: u32, eps: f32) -> Result<()> {
    let f = match dtype {
        DType::BF16 => &k.bf16,
        DType::F16 => &k.f16,
        _ => return Err(SynaptixError::Unsupported("dit_mod: BF16/F16")),
    };
    if rows == 0 || d == 0 {
        return Ok(());
    }
    let threads = if d >= 2048 { 512 } else { 256 };
    let mut b = stream.launch_builder(f);
    for p in &ptrs {
        b.arg(p);
    }
    b.arg(&d).arg(&eps);
    unsafe {
        b.launch(LaunchConfig { grid_dim: (rows, 1, 1), block_dim: (threads, 1, 1), shared_mem_bytes: d * 4 })
            .map_err(|e| SynaptixError::Cuda(format!("launch dit_mod: {e:?}")))?;
    }
    Ok(())
}
