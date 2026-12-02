//! Индексный GEMV по плотным BF16/F16-экспертам MoE (`plain_gemv.cu`):
//! веса не квантованы, адреса матриц экспертов — в таблице на карте.

use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaStream, LaunchConfig, PushKernelArg};
use parking_lot::Mutex;
use synaptix_core::error::{Result, SynaptixError};

use crate::runtime::compile::{compile_module, load_fn};

const WARPS: u32 = 8;
/// Строк на варп (`PG_ROWS` в ядре).
const ROWS: u32 = 4;

pub struct PlainGemvKernels {
    _module: Arc<CudaModule>,
    indexed: [CudaFunction; 2],
    indexed_acc: [CudaFunction; 2],
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<PlainGemvKernels>)>>> = OnceLock::new();

impl PlainGemvKernels {
    pub fn for_context(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
        let key = Arc::as_ptr(ctx) as usize;
        if let Some((_, v)) = cache.lock().iter().find(|(k, _)| *k == key) {
            return Ok(v.clone());
        }
        let module = compile_module(ctx, include_str!("plain_gemv.cu"), "plain_gemv.cu")?;
        let new = Arc::new(Self {
            indexed: [load_fn(&module, "plain_gemv_indexed_f16")?, load_fn(&module, "plain_gemv_indexed_bf16")?],
            indexed_acc: [load_fn(&module, "plain_gemv_indexed_acc_f16")?, load_fn(&module, "plain_gemv_indexed_acc_bf16")?],
            _module: module,
        });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }
}

fn check(k: u32) -> Result<()> {
    if k % 8 != 0 {
        return Err(SynaptixError::Unsupported("plain_gemv_indexed: K должно быть кратно 8"));
    }
    Ok(())
}

/// `out[p, :] = W_{idx[p]} · x_p` (`[pairs, N]` в типе весов).
#[allow(clippy::too_many_arguments)]
pub fn plain_gemv_indexed(
    kernels: &PlainGemvKernels,
    stream: &Arc<CudaStream>,
    bf16: bool,
    w_table: u64,
    idx: u64,
    x: u64,
    out: u64,
    experts: u32,
    pairs: u32,
    n: u32,
    k: u32,
    rows_per_pair: bool,
) -> Result<()> {
    check(k)?;
    if n == 0 || pairs == 0 {
        return Ok(());
    }
    let rpp = rows_per_pair as i32;
    let mut b = stream.launch_builder(&kernels.indexed[bf16 as usize]);
    b.arg(&w_table).arg(&idx).arg(&x).arg(&out).arg(&n).arg(&k).arg(&experts).arg(&rpp);
    unsafe {
        b.launch(LaunchConfig { grid_dim: (n.div_ceil(WARPS * ROWS), pairs, 1), block_dim: (WARPS * 32, 1, 1), shared_mem_bytes: 0 })
            .map_err(|e| SynaptixError::Cuda(format!("launch plain_gemv_indexed: {e:?}")))?;
    }
    Ok(())
}

/// `acc[:] += Σ_p pw[p] · (W_{idx[p]} · x_p)` (`acc` — F32 `[N]`).
#[allow(clippy::too_many_arguments)]
pub fn plain_gemv_indexed_acc(
    kernels: &PlainGemvKernels,
    stream: &Arc<CudaStream>,
    bf16: bool,
    w_table: u64,
    idx: u64,
    pw: u64,
    x: u64,
    acc: u64,
    experts: u32,
    pairs: u32,
    n: u32,
    k: u32,
    rows_per_pair: bool,
) -> Result<()> {
    check(k)?;
    if n == 0 || pairs == 0 {
        return Ok(());
    }
    let rpp = rows_per_pair as i32;
    let mut b = stream.launch_builder(&kernels.indexed_acc[bf16 as usize]);
    b.arg(&w_table).arg(&idx).arg(&pw).arg(&x).arg(&acc).arg(&n).arg(&k).arg(&experts).arg(&pairs).arg(&rpp);
    unsafe {
        b.launch(LaunchConfig { grid_dim: (n.div_ceil(WARPS * ROWS), 1, 1), block_dim: (WARPS * 32, 1, 1), shared_mem_bytes: 0 })
            .map_err(|e| SynaptixError::Cuda(format!("launch plain_gemv_indexed_acc: {e:?}")))?;
    }
    Ok(())
}
