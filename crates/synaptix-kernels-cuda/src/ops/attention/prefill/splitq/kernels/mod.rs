use std::sync::{Arc, OnceLock};

use cudarc::driver::sys::CUfunction_attribute_enum;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, LaunchConfig,
};
use parking_lot::Mutex;
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};

use crate::runtime::compile::{compile_module_with_opts, load_fn, compile_module_req};

const BM: u32 = 64;
const BN: u32 = 32;
const THREADS: u32 = 128;

const HD512_SMEM_BYTES: u32 = (64 * 520 + 16 * 520 + 16 * 264) * 2;

pub struct FlashSplitQKernels {
    pub(crate) _module: Arc<CudaModule>,
    pub(crate) f16_hd64: CudaFunction,
    pub(crate) f16_hd128: CudaFunction,
    pub(crate) f16_hd256: CudaFunction,
    pub(crate) bf16_hd64: CudaFunction,
    pub(crate) bf16_hd128: CudaFunction,
    pub(crate) bf16_hd256: CudaFunction,
    pub(crate) f16_hd64_bshd: CudaFunction,
    pub(crate) bf16_hd64_bshd: CudaFunction,
    pub(crate) f16_hd128_bshd: CudaFunction,
    pub(crate) bf16_hd128_bshd: CudaFunction,
    pub(crate) f16_hd64_dev: CudaFunction,
    pub(crate) f16_hd128_dev: CudaFunction,
    pub(crate) f16_hd256_dev: CudaFunction,
    pub(crate) bf16_hd64_dev: CudaFunction,
    pub(crate) bf16_hd128_dev: CudaFunction,
    pub(crate) bf16_hd256_dev: CudaFunction,

    pub(crate) f16_hd128_v5: CudaFunction,
    pub(crate) bf16_hd128_v5: CudaFunction,
    pub(crate) bf16_hd128_win: CudaFunction,
    pub(crate) bf16_hd128_v5_win: CudaFunction,
    pub(crate) f16_hd128_win: CudaFunction,
    pub(crate) f16_hd128_v5_win: CudaFunction,
    pub(crate) f16_hd128_win_dev: CudaFunction,
    pub(crate) bf16_hd128_win_dev: CudaFunction,
    pub(crate) f16_hd256_win_dev: CudaFunction,
    pub(crate) bf16_hd256_win_dev: CudaFunction,
    pub(crate) f16_hd128_bshd_facc: CudaFunction,
    pub(crate) f16_hd128_v5_facc: CudaFunction,
    pub(crate) f16_hd128_v5_bshd: CudaFunction,
    pub(crate) bf16_hd128_v5_bshd: CudaFunction,
    pub(crate) f16_hd128_v5_bshd_facc: CudaFunction,
    pub(crate) f16_hd512: CudaFunction,
    pub(crate) bf16_hd512: CudaFunction,
    pub(crate) f16_hd512_dev: CudaFunction,
    pub(crate) bf16_hd512_dev: CudaFunction,
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<FlashSplitQKernels>)>>> = OnceLock::new();

impl FlashSplitQKernels {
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
        let src = concat!(include_str!("../splitq_mma.cuh"), "\n", include_str!("../splitq_launch.cu"));
        let module = compile_module_with_opts(ctx, src, "flash_splitq.cu", &[], None)?;
        let f16_hd64 = load_fn(&module, "flash_splitq_f16_hd64")?;
        let f16_hd128 = load_fn(&module, "flash_splitq_f16_hd128")?;
        let f16_hd256 = load_fn(&module, "flash_splitq_f16_hd256")?;
        let bf16_hd64 = load_fn(&module, "flash_splitq_bf16_hd64")?;
        let bf16_hd128 = load_fn(&module, "flash_splitq_bf16_hd128")?;
        let bf16_hd256 = load_fn(&module, "flash_splitq_bf16_hd256")?;
        let f16_hd64_bshd = load_fn(&module, "flash_splitq_f16_hd64_bshd")?;
        let bf16_hd64_bshd = load_fn(&module, "flash_splitq_bf16_hd64_bshd")?;
        let f16_hd128_bshd = load_fn(&module, "flash_splitq_f16_hd128_bshd")?;
        let bf16_hd128_bshd = load_fn(&module, "flash_splitq_bf16_hd128_bshd")?;
        let f16_hd64_dev = load_fn(&module, "flash_splitq_f16_hd64_dev")?;
        let f16_hd128_dev = load_fn(&module, "flash_splitq_f16_hd128_dev")?;
        let f16_hd256_dev = load_fn(&module, "flash_splitq_f16_hd256_dev")?;
        let bf16_hd64_dev = load_fn(&module, "flash_splitq_bf16_hd64_dev")?;
        let bf16_hd128_dev = load_fn(&module, "flash_splitq_bf16_hd128_dev")?;
        let bf16_hd256_dev = load_fn(&module, "flash_splitq_bf16_hd256_dev")?;
        let f16_hd128_v5 = load_fn(&module, "flash_splitq5_f16_hd128")?;
        let bf16_hd128_v5 = load_fn(&module, "flash_splitq5_bf16_hd128")?;
        let bf16_hd128_win = load_fn(&module, "flash_splitq_bf16_hd128_win")?;
        let bf16_hd128_v5_win = load_fn(&module, "flash_splitq5_bf16_hd128_win")?;
        let f16_hd128_win = load_fn(&module, "flash_splitq_f16_hd128_win")?;
        let f16_hd128_v5_win = load_fn(&module, "flash_splitq5_f16_hd128_win")?;
        let f16_hd128_win_dev = load_fn(&module, "flash_splitq_f16_hd128_win_dev")?;
        let bf16_hd128_win_dev = load_fn(&module, "flash_splitq_bf16_hd128_win_dev")?;
        let f16_hd256_win_dev = load_fn(&module, "flash_splitq_f16_hd256_win_dev")?;
        let bf16_hd256_win_dev = load_fn(&module, "flash_splitq_bf16_hd256_win_dev")?;
        let f16_hd128_bshd_facc = load_fn(&module, "flash_splitq_f16_hd128_bshd_facc")?;
        let f16_hd128_v5_facc = load_fn(&module, "flash_splitq5_f16_hd128_facc")?;
        let f16_hd128_v5_bshd = load_fn(&module, "flash_splitq5_f16_hd128_bshd")?;
        let bf16_hd128_v5_bshd = load_fn(&module, "flash_splitq5_bf16_hd128_bshd")?;
        let f16_hd128_v5_bshd_facc = load_fn(&module, "flash_splitq5_f16_hd128_bshd_facc")?;
        let f16_hd512 = load_fn(&module, "flash_splitq_f16_hd512")?;
        let bf16_hd512 = load_fn(&module, "flash_splitq_bf16_hd512")?;
        let f16_hd512_dev = load_fn(&module, "flash_splitq_f16_hd512_dev")?;
        let bf16_hd512_dev = load_fn(&module, "flash_splitq_bf16_hd512_dev")?;

        for func in [&f16_hd512, &bf16_hd512, &f16_hd512_dev, &bf16_hd512_dev] {
            func.set_attribute(
                CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                HD512_SMEM_BYTES as i32,
            )
            .map_err(|e| SynaptixError::Cuda(format!("set_attribute flash_splitq hd512 shared: {e:?}")))?;
        }

        for func in [&f16_hd128_v5, &bf16_hd128_v5, &bf16_hd128_v5_win, &f16_hd128_v5_win, &f16_hd128_v5_facc, &f16_hd128_v5_bshd, &bf16_hd128_v5_bshd, &f16_hd128_v5_bshd_facc] {
            func.set_attribute(
                CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                96 * 1024,
            )
            .map_err(|e| SynaptixError::Cuda(format!("set_attribute flash_splitq2 shared: {e:?}")))?;
        }

        for func in [
            &f16_hd64,
            &f16_hd128,
            &f16_hd256,
            &bf16_hd64,
            &bf16_hd128,
            &bf16_hd256,
            &f16_hd64_bshd,
            &bf16_hd64_bshd,
            &f16_hd128_bshd,
            &bf16_hd128_bshd,
            &f16_hd128_bshd_facc,
            &bf16_hd128_win,
            &f16_hd128_win,
            &f16_hd128_win_dev,
            &bf16_hd128_win_dev,
            &f16_hd256_win_dev,
            &bf16_hd256_win_dev,
            &f16_hd64_dev,
            &f16_hd128_dev,
            &f16_hd256_dev,
            &bf16_hd64_dev,
            &bf16_hd128_dev,
            &bf16_hd256_dev,
        ] {
            func.set_attribute(
                CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                80 * 1024,
            )
            .map_err(|e| SynaptixError::Cuda(format!("set_attribute flash_splitq shared: {e:?}")))?;
        }
        let new = Arc::new(Self {
            f16_hd64,
            f16_hd128,
            f16_hd256,
            bf16_hd64,
            bf16_hd128,
            bf16_hd256,
            f16_hd64_bshd,
            bf16_hd64_bshd,
            f16_hd128_bshd,
            bf16_hd128_bshd,
            f16_hd64_dev,
            f16_hd128_dev,
            f16_hd256_dev,
            bf16_hd64_dev,
            bf16_hd128_dev,
            bf16_hd256_dev,
            f16_hd128_v5,
            bf16_hd128_v5,
            bf16_hd128_win,
            bf16_hd128_v5_win,
            f16_hd128_win,
            f16_hd128_v5_win,
            f16_hd128_win_dev,
            bf16_hd128_win_dev,
            f16_hd256_win_dev,
            bf16_hd256_win_dev,
            f16_hd128_bshd_facc,
            f16_hd128_v5_facc,
            f16_hd128_v5_bshd,
            bf16_hd128_v5_bshd,
            f16_hd128_v5_bshd_facc,
            f16_hd512,
            bf16_hd512,
            f16_hd512_dev,
            bf16_hd512_dev,
            _module: module,
        });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }
}

pub(crate) fn splitq_pick_func_dev(
    kernels: &FlashSplitQKernels,
    dtype: DType,
    d: u32,
) -> Result<&CudaFunction> {
    Ok(match (dtype, d) {
        (DType::F16, 64) => &kernels.f16_hd64_dev,
        (DType::F16, 128) => &kernels.f16_hd128_dev,
        (DType::F16, 256) => &kernels.f16_hd256_dev,
        (DType::BF16, 64) => &kernels.bf16_hd64_dev,
        (DType::BF16, 128) => &kernels.bf16_hd128_dev,
        (DType::BF16, 256) => &kernels.bf16_hd256_dev,
        _ => {
            return Err(SynaptixError::Unsupported(
                "flash_splitq_dev: HD in {64,128,256}, F16/BF16",
            ))
        }
    })
}

pub(crate) fn splitq_pick_func(
    kernels: &FlashSplitQKernels,
    dtype: DType,
    d: u32,
    bshd: bool,
) -> Result<&CudaFunction> {
    if bshd {
        return match (dtype, d) {
            (DType::F16, 64) => Ok(&kernels.f16_hd64_bshd),
            (DType::BF16, 64) => Ok(&kernels.bf16_hd64_bshd),
            (DType::F16, 128) => Ok(&kernels.f16_hd128_bshd),
            (DType::BF16, 128) => Ok(&kernels.bf16_hd128_bshd),
            _ => Err(SynaptixError::Unsupported("flash_splitq bshd: only HD=64 F16/BF16")),
        };
    }
    Ok(match (dtype, d) {
        (DType::F16, 64) => &kernels.f16_hd64,
        (DType::F16, 128) => &kernels.f16_hd128,
        (DType::F16, 256) => &kernels.f16_hd256,
        (DType::BF16, 64) => &kernels.bf16_hd64,
        (DType::BF16, 128) => &kernels.bf16_hd128,
        (DType::BF16, 256) => &kernels.bf16_hd256,
        (DType::F16 | DType::BF16, other) => {
            return Err(SynaptixError::Cuda(format!(
                "flash_splitq: HD must be 64, 128 or 256, got {other}"
            )))
        }
        (other, _) => {
            return Err(SynaptixError::Cuda(format!(
                "flash_splitq: unsupported dtype {other:?} (tensor-core: F16/BF16)"
            )))
        }
    })
}

pub(crate) fn splitq_cfg(b: u32, nh: u32, t_q: u32, d: u32) -> LaunchConfig {
    let shared_bytes: u32 = 4 * BN * (d + 8) * 2;
    LaunchConfig {

        grid_dim: (t_q.div_ceil(BM), b * nh, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: shared_bytes,
    }
}

#[allow(clippy::too_many_arguments)]
pub struct FlashSplitQ6Kernels {
    pub(crate) _module: Arc<CudaModule>,
    pub(crate) f16_hd128: CudaFunction,
    pub(crate) bf16_hd128: CudaFunction,
    pub(crate) f16_hd128_bshd: CudaFunction,
    pub(crate) bf16_hd128_bshd: CudaFunction,
}

static CACHE6: OnceLock<Mutex<Vec<(usize, Arc<FlashSplitQ6Kernels>)>>> = OnceLock::new();

impl FlashSplitQ6Kernels {
    pub fn for_context(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        let cache = CACHE6.get_or_init(|| Mutex::new(Vec::new()));
        let key = Arc::as_ptr(ctx) as usize;
        if let Some((_, k)) = cache.lock().iter().find(|(p, _)| *p == key) {
            return Ok(k.clone());
        }
        let src = include_str!("../flash_splitq6.cu");
        let module = compile_module_req(ctx, src, "flash_splitq6.cu", &[], crate::runtime::caps::Feature::Sm90)?;
        let f16_hd128 = load_fn(&module, "flash_splitq6_f16_hd128")?;
        let bf16_hd128 = load_fn(&module, "flash_splitq6_bf16_hd128")?;
        let f16_hd128_bshd = load_fn(&module, "flash_splitq6_f16_hd128_bshd")?;
        let bf16_hd128_bshd = load_fn(&module, "flash_splitq6_bf16_hd128_bshd")?;
        for func in [&f16_hd128, &bf16_hd128, &f16_hd128_bshd, &bf16_hd128_bshd] {
            func.set_attribute(
                CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                96 * 1024,
            )
            .map_err(|e| SynaptixError::Cuda(format!("set_attribute flash_splitq6 shared: {e:?}")))?;
        }
        let new = Arc::new(Self {
            _module: module,
            f16_hd128,
            bf16_hd128,
            f16_hd128_bshd,
            bf16_hd128_bshd,
        });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }
}

pub(crate) fn flash_v6_enabled() -> bool {
    false
}

pub(crate) fn flash_v5_bshd_enabled() -> bool {
    false
}

pub(crate) fn flash_f16acc_enabled() -> bool {
    false
}
