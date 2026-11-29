//! Блочное нормированное преобразование Уолша–Адамара (Sylvester FWHT)
//! с опциональными знаками `signs[K]` (±1) для тернарных моделей PrismML (Bonsai).

use std::sync::{Arc, OnceLock};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaStream, LaunchConfig, PushKernelArg,
};
use parking_lot::Mutex;
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};
use synaptix_core::tensor::layout::Layout;
use synaptix_core::tensor::storage::Storage;

use crate::kernels::compile::{compile_module, load_fn};

pub struct HadamardKernels {
    _module: Arc<CudaModule>,
    f32: CudaFunction,
    f16: CudaFunction,
    bf16: CudaFunction,
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<HadamardKernels>)>>> = OnceLock::new();

impl HadamardKernels {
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
        let src = include_str!("../cu/elementwise/hadamard.cu");
        let module = compile_module(ctx, src, "hadamard.cu")?;
        let new = Arc::new(Self {
            f32: load_fn(&module, "hadamard_block_f32")?,
            f16: load_fn(&module, "hadamard_block_f16")?,
            bf16: load_fn(&module, "hadamard_block_bf16")?,
            _module: module,
        });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }
}

pub fn run_hadamard_block(
    kernels: &HadamardKernels,
    stream: &Arc<CudaStream>,
    x: (&Storage, &Layout),
    signs: Option<(&Storage, &Layout)>,
    dst: (&mut Storage, &Layout),
    block_size: usize,
    inverse: bool,
) -> Result<()> {
    let dt = x.1.dtype();
    if dst.1.dtype() != dt {
        return Err(SynaptixError::Cuda("hadamard_block: dtype mismatch".into()));
    }
    if !x.1.is_contiguous() || !dst.1.is_contiguous() || x.1.offset() != 0 || dst.1.offset() != 0 {
        return Err(SynaptixError::Cuda("hadamard_block: requires contiguous tensors".into()));
    }
    let dims = x.1.dims();
    let Some(&k) = dims.last() else {
        return Ok(());
    };
    if block_size < 2 || !block_size.is_power_of_two() || block_size > 2048 || k % block_size != 0 {
        return Err(SynaptixError::Cuda(format!(
            "hadamard_block: invalid block_size={block_size} for k={k}"
        )));
    }
    let rows: usize = dims[..dims.len() - 1].iter().product::<usize>().max(1);
    if rows == 0 || k == 0 {
        return Ok(());
    }
    let signs_ptr: u64 = match signs {
        Some((s_st, s_lo)) => {
            if s_lo.dtype() != DType::F32 || s_lo.numel() != k || !s_lo.is_contiguous() || s_lo.offset() != 0 {
                return Err(SynaptixError::Cuda("hadamard_block: signs must be contiguous F32[K]".into()));
            }
            s_st.as_cuda()
                .ok_or_else(|| SynaptixError::Cuda("hadamard_block: signs non-cuda".into()))?
                .device_address()
        }
        None => 0u64,
    };
    let x_ptr: u64 = x
        .0
        .as_cuda()
        .ok_or_else(|| SynaptixError::Cuda("hadamard_block: x non-cuda".into()))?
        .device_address();
    let out_ptr: u64 = dst
        .0
        .as_cuda()
        .ok_or_else(|| SynaptixError::Cuda("hadamard_block: dst non-cuda".into()))?
        .device_address();

    let func = match dt {
        DType::F32 => &kernels.f32,
        DType::F16 => &kernels.f16,
        DType::BF16 => &kernels.bf16,
        other => {
            return Err(SynaptixError::Cuda(format!(
                "hadamard_block: unsupported dtype {other:?}"
            )))
        }
    };
    let total_blocks = (rows * (k / block_size)) as u32;
    let cfg = LaunchConfig {
        grid_dim: (total_blocks, 1, 1),
        block_dim: ((block_size / 2) as u32, 1, 1),
        shared_mem_bytes: (block_size * 4) as u32,
    };
    let k_i = k as i32;
    let b_i = block_size as i32;
    let inv_i = if inverse { 1i32 } else { 0i32 };
    let mut bld = stream.launch_builder(func);
    bld.arg(&x_ptr)
        .arg(&signs_ptr)
        .arg(&out_ptr)
        .arg(&k_i)
        .arg(&b_i)
        .arg(&inv_i);
    unsafe {
        bld.launch(cfg)
            .map_err(|e| SynaptixError::Cuda(format!("launch hadamard_block: {e:?}")))?;
    }
    Ok(())
}
