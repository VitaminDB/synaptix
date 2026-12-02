//! argmax по строкам с правилом жадного сэмплера движка (`argmax_rows.cu`).

use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaStream, LaunchConfig, PushKernelArg};
use parking_lot::Mutex;
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};

use crate::runtime::compile::{compile_module, load_fn};

pub struct ArgmaxRowsKernels {
    _module: Arc<CudaModule>,
    f32: CudaFunction,
    f16: CudaFunction,
    bf16: CudaFunction,
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<ArgmaxRowsKernels>)>>> = OnceLock::new();

impl ArgmaxRowsKernels {
    pub fn for_context(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
        let key = Arc::as_ptr(ctx) as usize;
        if let Some((_, v)) = cache.lock().iter().find(|(k, _)| *k == key) {
            return Ok(v.clone());
        }
        let module = compile_module(ctx, include_str!("argmax_rows.cu"), "argmax_rows.cu")?;
        let new = Arc::new(Self {
            f32: load_fn(&module, "argmax_rows_f32")?,
            f16: load_fn(&module, "argmax_rows_f16")?,
            bf16: load_fn(&module, "argmax_rows_bf16")?,
            _module: module,
        });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }
}

/// `x` — `[rows, cols]` подряд по адресу `x`, `out` — U32 `[rows]`.
pub fn argmax_rows(k: &ArgmaxRowsKernels, stream: &Arc<CudaStream>, dtype: DType, x: u64, out: u64, rows: u32, cols: u32) -> Result<()> {
    let f = match dtype {
        DType::F32 => &k.f32,
        DType::F16 => &k.f16,
        DType::BF16 => &k.bf16,
        _ => return Err(SynaptixError::Unsupported("argmax_rows: F32/F16/BF16")),
    };
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    let mut b = stream.launch_builder(f);
    b.arg(&x).arg(&out).arg(&cols);
    unsafe {
        b.launch(LaunchConfig { grid_dim: (rows, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 })
            .map_err(|e| SynaptixError::Cuda(format!("launch argmax_rows: {e:?}")))?;
    }
    Ok(())
}
