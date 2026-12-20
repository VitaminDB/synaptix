use std::sync::{Arc, OnceLock};

use cudarc::driver::sys::CUfunction_attribute_enum;
use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaStream, LaunchConfig, PushKernelArg};
use parking_lot::Mutex;
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};

use crate::runtime::compile::{compile_module_with_opts, load_fn};

const BM: u32 = 64;
const THREADS: u32 = 256;
const SMEM_BYTES: u32 = 98_304;

pub struct FlashHd256Kernels {
    _module: Arc<CudaModule>,
    bf16: CudaFunction,
    f16: CudaFunction,
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<FlashHd256Kernels>)>>> = OnceLock::new();

impl FlashHd256Kernels {
    pub fn for_context(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
        let key = Arc::as_ptr(ctx) as usize;
        if let Some((_, v)) = cache.lock().iter().find(|(k, _)| *k == key) {
            return Ok(v.clone());
        }
        let src = include_str!("flash_hd256.cu");
        let module = compile_module_with_opts(ctx, src, "flash_hd256.cu", &[], None)?;
        let bf16 = load_fn(&module, "flash_hd256_bf16")?;
        let f16 = load_fn(&module, "flash_hd256_f16")?;
        for f in [&bf16, &f16] {
            f.set_attribute(
                CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                SMEM_BYTES as i32,
            )
            .map_err(|e| SynaptixError::Cuda(format!("flash_hd256 smem: {e:?}")))?;
        }
        let new = Arc::new(Self { _module: module, bf16, f16 });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn flash_hd256_strided(
    kernels: &FlashHd256Kernels,
    stream: &Arc<CudaStream>,
    dtype: DType,
    q_ptr: u64,
    k_ptr: u64,
    v_ptr: u64,
    out_ptr: u64,
    b: u32,
    nh: u32,
    nkv: u32,
    t_q: u32,
    t_kv: u32,
    scale: f32,
    causal: bool,
    q_strides: [i64; 3],
    kv_strides: [i64; 3],
    o_strides: [i64; 3],
) -> Result<()> {
    if b == 0 || nh == 0 || t_q == 0 || t_kv == 0 {
        return Ok(());
    }
    if nkv == 0 || nh % nkv != 0 {
        return Err(SynaptixError::Cuda(format!("flash_hd256: NH={nh} not multiple of NKV={nkv}")));
    }
    let func = match dtype {
        DType::BF16 => &kernels.bf16,
        DType::F16 => &kernels.f16,
        _ => return Err(SynaptixError::Unsupported("flash_hd256: dtype (F16/BF16)")),
    };
    let cfg = LaunchConfig {
        grid_dim: (t_q.div_ceil(BM), b * nh, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: SMEM_BYTES,
    };
    let (bi, nhi, nkvi, tqi, tkvi) = (b as i32, nh as i32, nkv as i32, t_q as i32, t_kv as i32);
    let causal_i: i32 = if causal { 1 } else { 0 };
    let mut bld = stream.launch_builder(func);
    bld.arg(&q_ptr)
        .arg(&k_ptr)
        .arg(&v_ptr)
        .arg(&out_ptr)
        .arg(&scale)
        .arg(&bi)
        .arg(&nhi)
        .arg(&nkvi)
        .arg(&tqi)
        .arg(&tkvi)
        .arg(&causal_i)
        .arg(&q_strides[0])
        .arg(&q_strides[1])
        .arg(&q_strides[2])
        .arg(&kv_strides[0])
        .arg(&kv_strides[1])
        .arg(&kv_strides[2])
        .arg(&o_strides[0])
        .arg(&o_strides[1])
        .arg(&o_strides[2]);
    unsafe {
        bld.launch(cfg)
            .map_err(|e| SynaptixError::Cuda(format!("launch flash_hd256: {e:?}")))?;
    }
    Ok(())
}
