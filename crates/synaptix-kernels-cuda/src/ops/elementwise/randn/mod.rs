use std::sync::{Arc, OnceLock};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use half::{bf16, f16};
use parking_lot::Mutex;
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};

use crate::runtime::compile::{compile_module, load_fn};

const BLOCK: u32 = 256;

pub struct RandnKernels {
    _module: Arc<CudaModule>,
    f32: CudaFunction,
    f16: CudaFunction,
    bf16: CudaFunction,
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<RandnKernels>)>>> = OnceLock::new();

impl RandnKernels {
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
        let src = include_str!("randn.cu");
        let module = compile_module(ctx, src, "randn.cu")?;
        let new = Arc::new(Self {
            f32: load_fn(&module, "randn_normal_f32")?,
            f16: load_fn(&module, "randn_normal_f16")?,
            bf16: load_fn(&module, "randn_normal_bf16")?,
            _module: module,
        });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }
}

pub fn randn_normal_u8(
    kernels: &RandnKernels,
    stream: &Arc<CudaStream>,
    out: &mut CudaSlice<u8>,
    n: usize,
    seed: u64,
    dtype: DType,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let pairs = (n as u64).div_ceil(2);
    let grid = pairs.div_ceil(BLOCK as u64).min(65535) as u32;
    let cfg = LaunchConfig {
        grid_dim: (grid.max(1), 1, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: 0,
    };
    let n_u64 = n as u64;
    let esz = (dtype.size_in_bits() / 8) as usize;
    macro_rules! launch_t {
        ($func:expr, $t:ty) => {{
            let mut s = out.slice_mut(0..n * esz);
            let mut v = unsafe {
                s.transmute_mut::<$t>(n)
                    .ok_or_else(|| SynaptixError::Cuda("randn_normal: transmute".into()))?
            };
            let mut bld = stream.launch_builder($func);
            bld.arg(&mut v).arg(&n_u64).arg(&seed);
            unsafe {
                bld.launch(cfg)
                    .map_err(|e| SynaptixError::Cuda(format!("launch randn_normal: {e:?}")))?;
            }
        }};
    }
    match dtype {
        DType::F32 => launch_t!(&kernels.f32, f32),
        DType::F16 => launch_t!(&kernels.f16, f16),
        DType::BF16 => launch_t!(&kernels.bf16, bf16),
        other => return Err(SynaptixError::Unsupported(match other {
            _ => "cuda randn_normal: unsupported dtype",
        })),
    }
    Ok(())
}
