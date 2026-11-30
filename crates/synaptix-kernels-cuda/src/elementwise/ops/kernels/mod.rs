use std::sync::{Arc, OnceLock};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, DeviceRepr, LaunchConfig,
};
use parking_lot::Mutex;
use synaptix_core::error::{Result, SynaptixError};

use crate::runtime::compile::{compile_module, load_fn};

const MAX_RANK: usize = 8;
const BLOCK: u32 = 256;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct UnaryParams {
    pub(crate) op_code: i32,
    pub(crate) scalar_a: f32,
    pub(crate) scalar_b: f32,
    pub(crate) rank: i32,
    pub(crate) numel: i64,
    pub(crate) in_offset: i64,
    pub(crate) dims: [i32; MAX_RANK],
    pub(crate) in_strides: [i32; MAX_RANK],
}
unsafe impl DeviceRepr for UnaryParams {}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BinaryParams {
    pub(crate) op_code: i32,
    pub(crate) rank: i32,
    pub(crate) numel: i64,
    pub(crate) a_offset: i64,
    pub(crate) b_offset: i64,
    pub(crate) dims: [i32; MAX_RANK],
    pub(crate) a_strides: [i32; MAX_RANK],
    pub(crate) b_strides: [i32; MAX_RANK],
}
unsafe impl DeviceRepr for BinaryParams {}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CastParams {
    pub(crate) numel: i64,
    pub(crate) in_offset: i64,
    pub(crate) rank: i32,
    pub(crate) dims: [i32; MAX_RANK],
    pub(crate) in_strides: [i32; MAX_RANK],
}
unsafe impl DeviceRepr for CastParams {}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RowsParams {
    pub(crate) op_code: i32,
    pub(crate) scalar_a: f32,
    pub(crate) scalar_b: f32,
    pub(crate) rank_outer: i32,
    pub(crate) d: i32,
    pub(crate) numel: i64,
    pub(crate) in_offset: i64,
    pub(crate) dims: [i32; MAX_RANK],
    pub(crate) strides: [i32; MAX_RANK],
}
unsafe impl DeviceRepr for RowsParams {}

pub struct ElementwiseKernels {
    pub(crate) _module: Arc<CudaModule>,
    pub(crate) unary_f32: CudaFunction,
    pub(crate) unary_f16: CudaFunction,
    pub(crate) unary_bf16: CudaFunction,
    pub(crate) unary_flat_f32: CudaFunction,
    pub(crate) unary_flat_f16: CudaFunction,
    pub(crate) unary_flat_bf16: CudaFunction,
    pub(crate) unary_rows_f32: CudaFunction,
    pub(crate) unary_rows_f16: CudaFunction,
    pub(crate) unary_rows_bf16: CudaFunction,
    pub(crate) binary_f32: CudaFunction,
    pub(crate) binary_f16: CudaFunction,
    pub(crate) binary_bf16: CudaFunction,
    pub(crate) binary_flat_f32: CudaFunction,
    pub(crate) binary_flat_f16: CudaFunction,
    pub(crate) binary_flat_bf16: CudaFunction,
    pub(crate) binary_rowb_f32: CudaFunction,
    pub(crate) binary_rowb_f16: CudaFunction,
    pub(crate) binary_rowb_bf16: CudaFunction,
    pub(crate) binary_colb_f32: CudaFunction,
    pub(crate) binary_colb_f16: CudaFunction,
    pub(crate) binary_colb_bf16: CudaFunction,
    pub(crate) fma_flat_f32: CudaFunction,
    pub(crate) fma_flat_f16: CudaFunction,
    pub(crate) fma_flat_bf16: CudaFunction,
    pub(crate) fma_rowb_f32: CudaFunction,
    pub(crate) fma_rowb_f16: CudaFunction,
    pub(crate) fma_rowb_bf16: CudaFunction,
    pub(crate) mod_rowb_f32: CudaFunction,
    pub(crate) mod_rowb_f16: CudaFunction,
    pub(crate) mod_rowb_bf16: CudaFunction,
    pub(crate) mod_flat_f32: CudaFunction,
    pub(crate) mod_flat_f16: CudaFunction,
    pub(crate) mod_flat_bf16: CudaFunction,
    pub(crate) cast_flat_f16_bf16: CudaFunction,
    pub(crate) cast_flat_bf16_f16: CudaFunction,
    pub(crate) cast_flat_f32_bf16: CudaFunction,
    pub(crate) cast_flat_bf16_f32: CudaFunction,
    pub(crate) cast_flat_f32_f16: CudaFunction,
    pub(crate) cast_flat_f16_f32: CudaFunction,
    pub(crate) cast_f32_f16: CudaFunction,
    pub(crate) cast_f32_bf16: CudaFunction,
    pub(crate) cast_f32_f64: CudaFunction,
    pub(crate) cast_f32_u32: CudaFunction,
    pub(crate) cast_f16_f32: CudaFunction,
    pub(crate) cast_f16_bf16: CudaFunction,
    pub(crate) cast_bf16_f32: CudaFunction,
    pub(crate) cast_bf16_f16: CudaFunction,
    pub(crate) cast_f64_f32: CudaFunction,
    pub(crate) cast_u32_f32: CudaFunction,
    pub(crate) cast_u32_i64: CudaFunction,
    pub(crate) cast_i64_u32: CudaFunction,
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<ElementwiseKernels>)>>> = OnceLock::new();

impl ElementwiseKernels {
    pub fn for_context(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
        let key = Arc::as_ptr(ctx) as usize;
        {
            let g = cache.lock();
            for (k, v) in g.iter() {
                if *k == key {
                    return Ok(v.clone());
                }
            }
        }
        let src = include_str!("../elementwise.cu");
        let module = compile_module(ctx, src, "elementwise.cu")?;
        let new = Arc::new(Self {
            unary_f32: load_fn(&module, "unary_f32")?,
            unary_f16: load_fn(&module, "unary_f16")?,
            unary_bf16: load_fn(&module, "unary_bf16")?,
            unary_flat_f32: load_fn(&module, "unary_flat_f32")?,
            unary_flat_f16: load_fn(&module, "unary_flat_f16")?,
            unary_flat_bf16: load_fn(&module, "unary_flat_bf16")?,
            unary_rows_f32: load_fn(&module, "unary_rows_f32")?,
            unary_rows_f16: load_fn(&module, "unary_rows_f16")?,
            unary_rows_bf16: load_fn(&module, "unary_rows_bf16")?,
            binary_f32: load_fn(&module, "binary_f32")?,
            binary_f16: load_fn(&module, "binary_f16")?,
            binary_bf16: load_fn(&module, "binary_bf16")?,
            binary_flat_f32: load_fn(&module, "binary_flat_f32")?,
            binary_flat_f16: load_fn(&module, "binary_flat_f16")?,
            binary_flat_bf16: load_fn(&module, "binary_flat_bf16")?,
            binary_rowb_f32: load_fn(&module, "binary_rowb_f32")?,
            binary_rowb_f16: load_fn(&module, "binary_rowb_f16")?,
            binary_rowb_bf16: load_fn(&module, "binary_rowb_bf16")?,
            binary_colb_f32: load_fn(&module, "binary_colb_f32")?,
            binary_colb_f16: load_fn(&module, "binary_colb_f16")?,
            binary_colb_bf16: load_fn(&module, "binary_colb_bf16")?,
            fma_flat_f32: load_fn(&module, "fma_flat_f32")?,
            fma_flat_f16: load_fn(&module, "fma_flat_f16")?,
            fma_flat_bf16: load_fn(&module, "fma_flat_bf16")?,
            fma_rowb_f32: load_fn(&module, "fma_rowb_f32")?,
            fma_rowb_f16: load_fn(&module, "fma_rowb_f16")?,
            fma_rowb_bf16: load_fn(&module, "fma_rowb_bf16")?,
            mod_rowb_f32: load_fn(&module, "mod_rowb_f32")?,
            mod_rowb_f16: load_fn(&module, "mod_rowb_f16")?,
            mod_rowb_bf16: load_fn(&module, "mod_rowb_bf16")?,
            mod_flat_f32: load_fn(&module, "mod_flat_f32")?,
            mod_flat_f16: load_fn(&module, "mod_flat_f16")?,
            mod_flat_bf16: load_fn(&module, "mod_flat_bf16")?,
            cast_flat_f16_bf16: load_fn(&module, "cast_flat_f16_bf16")?,
            cast_flat_bf16_f16: load_fn(&module, "cast_flat_bf16_f16")?,
            cast_flat_f32_bf16: load_fn(&module, "cast_flat_f32_bf16")?,
            cast_flat_bf16_f32: load_fn(&module, "cast_flat_bf16_f32")?,
            cast_flat_f32_f16: load_fn(&module, "cast_flat_f32_f16")?,
            cast_flat_f16_f32: load_fn(&module, "cast_flat_f16_f32")?,
            cast_f32_f16: load_fn(&module, "cast_f32_f16")?,
            cast_f32_bf16: load_fn(&module, "cast_f32_bf16")?,
            cast_f32_f64: load_fn(&module, "cast_f32_f64")?,
            cast_f32_u32: load_fn(&module, "cast_f32_u32")?,
            cast_f16_f32: load_fn(&module, "cast_f16_f32")?,
            cast_f16_bf16: load_fn(&module, "cast_f16_bf16")?,
            cast_bf16_f32: load_fn(&module, "cast_bf16_f32")?,
            cast_bf16_f16: load_fn(&module, "cast_bf16_f16")?,
            cast_f64_f32: load_fn(&module, "cast_f64_f32")?,
            cast_u32_f32: load_fn(&module, "cast_u32_f32")?,
            cast_u32_i64: load_fn(&module, "cast_u32_i64")?,
            cast_i64_u32: load_fn(&module, "cast_i64_u32")?,
            _module: module,
        });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }
}

pub(crate) fn launch_cfg(numel: i64) -> LaunchConfig {
    let n = numel.max(1) as u64;
    let grid = (n + (BLOCK as u64) - 1) / (BLOCK as u64);
    LaunchConfig {
        grid_dim: (grid.min(u32::MAX as u64) as u32, 1, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: 0,
    }
}

pub(crate) fn pad_to<const N: usize>(src: &[i64]) -> Result<[i32; N]> {
    if src.len() > N {
        return Err(SynaptixError::Unsupported("rank > MAX_RANK"));
    }
    let mut out = [0i32; N];
    for (i, v) in src.iter().enumerate() {
        let cast: i32 = (*v)
            .try_into()
            .map_err(|_| SynaptixError::Cuda(format!("dim/stride does not fit in i32: {v}")))?;
        out[i] = cast;
    }
    Ok(out)
}
