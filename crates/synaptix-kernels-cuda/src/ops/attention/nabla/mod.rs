//! Разреженное по блокам внимание NABLA (`attn_nabla.cu`, Kandinsky 6 SR):
//! выбор блоков ключей по карте средних q/k и FA2 по списку блоков.

use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaStream, LaunchConfig, PushKernelArg};
use parking_lot::Mutex;
use synaptix_core::error::{Result, SynaptixError};

use crate::runtime::compile::{compile_module, load_fn};

pub struct NablaKernels {
    _module: Arc<CudaModule>,
    select: CudaFunction,
    attn: CudaFunction,
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<NablaKernels>)>>> = OnceLock::new();

impl NablaKernels {
    pub fn for_context(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
        let key = Arc::as_ptr(ctx) as usize;
        if let Some((_, v)) = cache.lock().iter().find(|(k, _)| *k == key) {
            return Ok(v.clone());
        }
        let module = compile_module(ctx, include_str!("attn_nabla.cu"), "attn_nabla.cu")?;
        let new = Arc::new(Self { select: load_fn(&module, "nabla_select_f32")?, attn: load_fn(&module, "attn_nabla_bf16")?, _module: module });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }
}

/// `p` — F32 `[h, nb, nb]`, `list` — I32 `[h, nb, nb]`, `count` — I32 `[h, nb]`;
/// сетка блоков `grid = (nt, nh, nw)`, окно `win = (wt, wh, ww)` — полуширины.
#[allow(clippy::too_many_arguments)]
pub fn nabla_select(k: &NablaKernels, stream: &Arc<CudaStream>, p: u64, list: u64, count: u64, h: u32, nb: u32, grid: (u32, u32, u32), win: (u32, u32, u32), thr: f32) -> Result<()> {
    let np2 = nb.next_power_of_two();
    let smem = np2 * 8 + nb;
    if smem > 96 * 1024 {
        return Err(SynaptixError::Unsupported("nabla_select: блоков больше 8K"));
    }
    let a: [i32; 8] = [nb as i32, np2 as i32, grid.0 as i32, grid.1 as i32, grid.2 as i32, win.0 as i32, win.1 as i32, win.2 as i32];
    let mut b = stream.launch_builder(&k.select);
    b.arg(&p).arg(&list).arg(&count);
    for v in &a {
        b.arg(v);
    }
    b.arg(&thr);
    if smem > 40 * 1024 {
        k.select
            .set_attribute(cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32)
            .map_err(|e| SynaptixError::Cuda(format!("nabla_select shared: {e:?}")))?;
    }
    unsafe {
        b.launch(LaunchConfig { grid_dim: (nb, h, 1), block_dim: (512, 1, 1), shared_mem_bytes: smem })
            .map_err(|e| SynaptixError::Cuda(format!("launch nabla_select: {e:?}")))?;
    }
    Ok(())
}

/// Q/K/V/O — BF16 `[nb·64, h·64]`.
#[allow(clippy::too_many_arguments)]
pub fn attn_nabla(k: &NablaKernels, stream: &Arc<CudaStream>, q: u64, kk: u64, v: u64, o: u64, list: u64, count: u64, h: u32, nb: u32, scale: f32) -> Result<()> {
    let (nb_i, h_i) = (nb as i32, h as i32);
    let mut b = stream.launch_builder(&k.attn);
    b.arg(&q).arg(&kk).arg(&v).arg(&o).arg(&list).arg(&count).arg(&nb_i).arg(&h_i).arg(&scale);
    unsafe {
        b.launch(LaunchConfig { grid_dim: (nb, h, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })
            .map_err(|e| SynaptixError::Cuda(format!("launch attn_nabla: {e:?}")))?;
    }
    Ok(())
}
