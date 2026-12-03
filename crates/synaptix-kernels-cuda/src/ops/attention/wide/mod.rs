//! Внимание с одной широкой головой d = 512 (`attn_wide.cu`, mid-блок VAE
//! SD/FLUX): FlashAttention-2 на тензорных ядрах BF16 без матрицы оценок.

use std::sync::{Arc, OnceLock};

use cudarc::driver::sys::CUfunction_attribute_enum;
use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaStream, LaunchConfig, PushKernelArg};
use parking_lot::Mutex;
use synaptix_core::error::{Result, SynaptixError};

use crate::runtime::compile::{compile_module, load_fn};

pub const WIDE_D: usize = 512;
const SMEM: u32 = ((64 + 16) * (512 + 8) * 2 + 16 * (256 + 8) * 2) as u32;

pub struct AttnWideKernels {
    _module: Arc<CudaModule>,
    bf16: CudaFunction,
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<AttnWideKernels>)>>> = OnceLock::new();

impl AttnWideKernels {
    pub fn for_context(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
        let key = Arc::as_ptr(ctx) as usize;
        if let Some((_, v)) = cache.lock().iter().find(|(k, _)| *k == key) {
            return Ok(v.clone());
        }
        let module = compile_module(ctx, include_str!("attn_wide.cu"), "attn_wide.cu")?;
        let bf16 = load_fn(&module, "attn_wide_bf16")?;
        bf16.set_attribute(CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, SMEM as i32)
            .map_err(|e| SynaptixError::Cuda(format!("set_attribute attn_wide shared: {e:?}")))?;
        let new = Arc::new(Self { bf16, _module: module });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }
}

/// Q/K/V/O — BF16 `[b, n, 512]` подряд.
#[allow(clippy::too_many_arguments)]
pub fn attn_wide_bf16(k: &AttnWideKernels, stream: &Arc<CudaStream>, q: u64, kk: u64, v: u64, o: u64, b: u32, n: u32, scale: f32) -> Result<()> {
    if n == 0 || b == 0 {
        return Ok(());
    }
    let n_i = n as i32;
    let mut l = stream.launch_builder(&k.bf16);
    l.arg(&q).arg(&kk).arg(&v).arg(&o).arg(&n_i).arg(&scale);
    unsafe {
        l.launch(LaunchConfig { grid_dim: (n.div_ceil(64), 2, b), block_dim: (128, 1, 1), shared_mem_bytes: SMEM })
            .map_err(|e| SynaptixError::Cuda(format!("launch attn_wide_bf16: {e:?}")))?;
    }
    Ok(())
}
