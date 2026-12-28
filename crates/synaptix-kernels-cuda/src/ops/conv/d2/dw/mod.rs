use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaContext, CudaFunction, CudaModule, LaunchConfig, PushKernelArg};
use parking_lot::Mutex;
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};
use synaptix_core::tensor::layout::Layout;
use synaptix_core::tensor::storage::Storage;

use crate::runtime::compile::{compile_module, load_fn};

const TILE: usize = 16;
const CH: usize = 8;

pub struct Dwconv2dKernels {
    _module: Arc<CudaModule>,
    f32: CudaFunction,
    f16: CudaFunction,
    bf16: CudaFunction,
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<Dwconv2dKernels>)>>> = OnceLock::new();

impl Dwconv2dKernels {
    pub fn for_context(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
        let key = Arc::as_ptr(ctx) as usize;
        if let Some((_, v)) = cache.lock().iter().find(|(k, _)| *k == key) {
            return Ok(v.clone());
        }
        let module = compile_module(ctx, include_str!("dwconv2d.cu"), "dwconv2d.cu")?;
        let new = Arc::new(Self {
            f32: load_fn(&module, "dwconv2d_f32")?,
            f16: load_fn(&module, "dwconv2d_f16")?,
            bf16: load_fn(&module, "dwconv2d_bf16")?,
            _module: module,
        });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }
}

/// `input [B, H, W, C]`, `weight [K·K, C]` → `out [B, H, W, C]` (шаг 1, нули по краям).
pub fn run_dwconv2d(kernels: &Dwconv2dKernels, input: (&Storage, &Layout), weight: (&Storage, &Layout), out: (&mut Storage, &Layout), k: usize) -> Result<()> {
    let (x_st, x_lo) = input;
    let (w_st, w_lo) = weight;
    let (o_st, o_lo) = out;
    let dtype = x_lo.dtype();
    if w_lo.dtype() != dtype || o_lo.dtype() != dtype {
        return Err(SynaptixError::Unsupported("dwconv2d: dtype mismatch"));
    }
    let d = x_lo.dims();
    let (b, h, w, c) = (d[0], d[1], d[2], d[3]);
    if !matches!(k, 3 | 5 | 7) || c % CH != 0 || w_lo.dims() != [k * k, c] {
        return Err(SynaptixError::Unsupported("dwconv2d: K 3/5/7, C кратно 8, вес [K·K, C]"));
    }
    // Сдвиг кратен восьмёрке каналов — чтение вектором остаётся выровненным.
    let plain = |l: &Layout| l.is_contiguous() && l.offset() % CH == 0;
    if !plain(x_lo) || !plain(w_lo) || o_lo.offset() != 0 {
        return Err(SynaptixError::NonContiguous);
    }
    let func = match dtype {
        DType::F32 => &kernels.f32,
        DType::F16 => &kernels.f16,
        DType::BF16 => &kernels.bf16,
        _ => return Err(SynaptixError::Unsupported("dwconv2d: dtype")),
    };
    let esz = dtype.size_in_bits() / 8;
    let x_buf = x_st.as_cuda().ok_or(SynaptixError::Unsupported("dwconv2d: x non-cuda"))?;
    let w_buf = w_st.as_cuda().ok_or(SynaptixError::Unsupported("dwconv2d: w non-cuda"))?;
    let o_buf = o_st.as_cuda_mut().ok_or(SynaptixError::Unsupported("dwconv2d: out non-cuda"))?;
    let side = TILE + k - 1;
    let cfg = LaunchConfig {
        grid_dim: ((h.div_ceil(TILE) * w.div_ceil(TILE)) as u32, (c / CH) as u32, b as u32),
        block_dim: ((TILE * TILE) as u32, 1, 1),
        shared_mem_bytes: ((side * side + k * k) * CH * 4) as u32,
    };
    let stream = x_buf.stream().clone();
    let (xo, wo) = (x_lo.offset() * esz, w_lo.offset() * esz);
    let x_v = x_buf.slice().slice(xo..xo + d.iter().product::<usize>() * esz);
    let w_v = w_buf.slice().slice(wo..wo + k * k * c * esz);
    let mut o_v = o_buf.slice_mut().as_view_mut();
    let (hi, wi, ci, ki) = (h as i32, w as i32, c as i32, k as i32);
    let mut l = stream.launch_builder(func);
    l.arg(&x_v).arg(&w_v).arg(&mut o_v).arg(&hi).arg(&wi).arg(&ci).arg(&ki);
    unsafe { l.launch(cfg) }.map_err(|e| SynaptixError::Cuda(format!("launch dwconv2d: {e:?}")))?;
    Ok(())
}
