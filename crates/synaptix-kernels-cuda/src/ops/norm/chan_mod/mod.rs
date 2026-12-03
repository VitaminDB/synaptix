//! Канальная RMS-норма видео-VAE с модуляцией латентом и SiLU (`chan_mod.cu`).

use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaStream, LaunchConfig, PushKernelArg};
use parking_lot::Mutex;
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};

use crate::runtime::compile::{compile_module, load_fn};

pub struct ChanModKernels {
    _module: Arc<CudaModule>,
    bf16: CudaFunction,
    f16: CudaFunction,
    cl_bf16: CudaFunction,
    cl_f16: CudaFunction,
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<ChanModKernels>)>>> = OnceLock::new();

impl ChanModKernels {
    pub fn for_context(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
        let key = Arc::as_ptr(ctx) as usize;
        if let Some((_, v)) = cache.lock().iter().find(|(k, _)| *k == key) {
            return Ok(v.clone());
        }
        let module = compile_module(ctx, include_str!("chan_mod.cu"), "chan_mod.cu")?;
        let new = Arc::new(Self {
            bf16: load_fn(&module, "chan_mod_bf16")?,
            f16: load_fn(&module, "chan_mod_f16")?,
            cl_bf16: load_fn(&module, "chan_mod_cl_bf16")?,
            cl_f16: load_fn(&module, "chan_mod_cl_f16")?,
            _module: module,
        });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }
}

/// Адреса `[x, gamma, y, b, tmap, out]` (y/b/tmap — 0, если нет); размеры
/// `dims = [C, T, H, W, Tz, Hz, Wz, fh, fw]`.
/// `channels_last`: x `[T, H, W, C]` (варп на позицию), иначе `[C, T, H, W]`.
#[allow(clippy::too_many_arguments)]
pub fn chan_mod(k: &ChanModKernels, stream: &Arc<CudaStream>, dtype: DType, ptrs: [u64; 6], dims: [i32; 9], scale: f32, silu: bool, channels_last: bool) -> Result<()> {
    let f = match (dtype, channels_last) {
        (DType::BF16, false) => &k.bf16,
        (DType::F16, false) => &k.f16,
        (DType::BF16, true) => &k.cl_bf16,
        (DType::F16, true) => &k.cl_f16,
        _ => return Err(SynaptixError::Unsupported("chan_mod: BF16/F16")),
    };
    let p = dims[1] as u64 * dims[2] as u64 * dims[3] as u64;
    if p == 0 {
        return Ok(());
    }
    let s = silu as i32;
    let mut b = stream.launch_builder(f);
    for v in &ptrs {
        b.arg(v);
    }
    for v in &dims {
        b.arg(v);
    }
    b.arg(&scale).arg(&s);
    unsafe {
        let threads = if channels_last { p * 32 } else { p };
        b.launch(LaunchConfig { grid_dim: (threads.div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
            .map_err(|e| SynaptixError::Cuda(format!("launch chan_mod: {e:?}")))?;
    }
    Ok(())
}
