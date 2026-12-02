//! Слитое внимание с разложенной относительной позицией (`attn_relpos.cu`,
//! SAM/ViTDet): без матрицы оценок, тензорные ядра BF16.

use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaStream, LaunchConfig, PushKernelArg};
use parking_lot::Mutex;
use synaptix_core::error::{Result, SynaptixError};

use crate::runtime::compile::{compile_module, load_fn};

pub struct AttnRelposKernels {
    _module: Arc<CudaModule>,
    bf16: CudaFunction,
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<AttnRelposKernels>)>>> = OnceLock::new();

impl AttnRelposKernels {
    pub fn for_context(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
        let key = Arc::as_ptr(ctx) as usize;
        if let Some((_, v)) = cache.lock().iter().find(|(k, _)| *k == key) {
            return Ok(v.clone());
        }
        let module = compile_module(ctx, include_str!("attn_relpos.cu"), "attn_relpos.cu")?;
        let new = Arc::new(Self { bf16: load_fn(&module, "attn_relpos_bf16")?, _module: module });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }
}

/// Q/K/V/O — BF16 `[g, n, 64]`, rel_h/rel_w — F32 `[g, n, s]`, ключи — сетка `s×s` (`n == s·s`).
#[allow(clippy::too_many_arguments)]
pub fn attn_relpos_bf16(
    k: &AttnRelposKernels,
    stream: &Arc<CudaStream>,
    q: u64,
    kk: u64,
    v: u64,
    rh: u64,
    rw: u64,
    o: u64,
    g: u32,
    n: u32,
    s: u32,
    scale: f32,
) -> Result<()> {
    if (s as u64) * (s as u64) != n as u64 {
        return Err(SynaptixError::Unsupported("attn_relpos: n ≠ s·s"));
    }
    let (n_i, s_i) = (n as i32, s as i32);
    let mut b = stream.launch_builder(&k.bf16);
    b.arg(&q).arg(&kk).arg(&v).arg(&rh).arg(&rw).arg(&o).arg(&n_i).arg(&s_i).arg(&scale);
    unsafe {
        b.launch(LaunchConfig { grid_dim: (n.div_ceil(64), g, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })
            .map_err(|e| SynaptixError::Cuda(format!("launch attn_relpos_bf16: {e:?}")))?;
    }
    Ok(())
}
