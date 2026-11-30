use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use parking_lot::Mutex;
use synaptix_core::error::{Result, SynaptixError};

use crate::runtime::compile::{compile_module_with_opts, load_fn};

const WARPS: u32 = 8;
const THREADS: u32 = WARPS * 32;

pub struct GemvMxfp6Kernels {
    _module: Arc<CudaModule>,
    a16: [CudaFunction; 4],
}

static CACHE_F16: OnceLock<Mutex<Vec<(usize, Arc<GemvMxfp6Kernels>)>>> = OnceLock::new();
static CACHE_BF16: OnceLock<Mutex<Vec<(usize, Arc<GemvMxfp6Kernels>)>>> = OnceLock::new();

impl GemvMxfp6Kernels {
    pub fn for_context(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        Self::build(ctx, CACHE_F16.get_or_init(|| Mutex::new(Vec::new())), &[], "gemv_mxfp6.cu")
    }

    pub fn for_context_bf16(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        Self::build(
            ctx,
            CACHE_BF16.get_or_init(|| Mutex::new(Vec::new())),
            &["-DSYN_OUT_BF16"],
            "gemv_mxfp6_bf16.cu",
        )
    }

    fn build(
        ctx: &Arc<CudaContext>,
        cache: &Mutex<Vec<(usize, Arc<GemvMxfp6Kernels>)>>,
        opts: &[&str],
        name: &'static str,
    ) -> Result<Arc<Self>> {
        let key = Arc::as_ptr(ctx) as usize;
        if let Some((_, v)) = cache.lock().iter().find(|(k, _)| *k == key) {
            return Ok(v.clone());
        }
        let module = compile_module_with_opts(ctx, include_str!("gemv_mxfp6.cu"), name, opts, None)?;
        let a16 = [
            load_fn(&module, "gemv_mxfp6_a16_m1")?,
            load_fn(&module, "gemv_mxfp6_a16_m2")?,
            load_fn(&module, "gemv_mxfp6_a16_m3")?,
            load_fn(&module, "gemv_mxfp6_a16_m4")?,
        ];
        let new = Arc::new(Self { _module: module, a16 });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_mxfp6_a16_u8(
    kernels: &GemvMxfp6Kernels,
    stream: &Arc<CudaStream>,
    w: &CudaSlice<u8>,
    sw: &CudaSlice<u8>,
    x: &CudaSlice<u8>,
    out: &mut CudaSlice<u8>,
    n: u32,
    k: u32,
    m: u32,
) -> Result<()> {
    if n == 0 || m == 0 {
        return Ok(());
    }
    if m > 4 || k % 32 != 0 {
        return Err(SynaptixError::Unsupported("gemv_mxfp6_a16: до 4 строк, K кратно 32"));
    }
    let grid = n.div_ceil(WARPS);
    let (ni, ki) = (n as i32, k as i32);
    let mut bld = stream.launch_builder(&kernels.a16[m as usize - 1]);
    bld.arg(w).arg(sw).arg(x).arg(out).arg(&ni).arg(&ki);
    unsafe {
        bld.launch(LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        })
        .map_err(|e| SynaptixError::Cuda(format!("launch gemv_mxfp6_a16: {e:?}")))?;
    }
    Ok(())
}
