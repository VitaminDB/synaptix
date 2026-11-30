pub mod gemv;

use std::sync::{Arc, OnceLock};

use cudarc::driver::sys::{CUfunction_attribute_enum, CUtensorMapSwizzle};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, LaunchConfig,
    PushKernelArg,
};
use parking_lot::Mutex;
use synaptix_core::error::{Result, SynaptixError};

use crate::ops::gemm::nvfp4::gemm::cached_desc_2d;
use crate::runtime::compile::{compile_module_req, load_fn};

const SMEM_128X128: u32 = (128 + 128) * (128 + 4) * 2;
const SMEM_64X128: u32 = (64 + 128) * (128 + 4) * 3;
const SMEM_WS_128X128: u32 = (128 + 128) * (128 + 4) * 2 + 2 * 2 * 8;

pub struct GemmMxFp6Kernels {
    _module: Arc<CudaModule>,
    f_ws_128x128: CudaFunction,
    f_128x128: CudaFunction,
    f_64x128: CudaFunction,
}

static CACHE_F16: OnceLock<Mutex<Vec<(usize, Arc<GemmMxFp6Kernels>)>>> = OnceLock::new();
static CACHE_BF16: OnceLock<Mutex<Vec<(usize, Arc<GemmMxFp6Kernels>)>>> = OnceLock::new();

impl GemmMxFp6Kernels {
    pub fn for_context(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        Self::build(ctx, CACHE_F16.get_or_init(|| Mutex::new(Vec::new())), &[], "gemm_mxfp6.cu")
    }

    pub fn for_context_bf16(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        Self::build(
            ctx,
            CACHE_BF16.get_or_init(|| Mutex::new(Vec::new())),
            &["-DSYN_OUT_BF16"],
            "gemm_mxfp6_bf16.cu",
        )
    }

    fn build(
        ctx: &Arc<CudaContext>,
        cache: &Mutex<Vec<(usize, Arc<GemmMxFp6Kernels>)>>,
        opts: &[&str],
        name: &'static str,
    ) -> Result<Arc<Self>> {
        let key = Arc::as_ptr(ctx) as usize;
        if let Some((_, v)) = cache.lock().iter().find(|(k, _)| *k == key) {
            return Ok(v.clone());
        }
        let module = compile_module_req(
            ctx,
            include_str!("gemm_mxfp6.cu"),
            name,
            opts,
            crate::runtime::caps::Feature::Mxfp8Mma,
        )?;
        let f_ws_128x128 = load_fn(&module, "gn_mxfp6_ws_128x128")?;
        f_ws_128x128
            .set_attribute(
                CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                SMEM_WS_128X128 as i32,
            )
            .map_err(|e| SynaptixError::Cuda(format!("set_attr mxfp6 ws 128x128: {e:?}")))?;
        let f_128x128 = load_fn(&module, "gn_mxfp6_128x128")?;
        f_128x128
            .set_attribute(
                CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                SMEM_128X128 as i32,
            )
            .map_err(|e| SynaptixError::Cuda(format!("set_attr mxfp6 128x128: {e:?}")))?;
        let f_64x128 = load_fn(&module, "gn_mxfp6_64x128")?;
        f_64x128
            .set_attribute(
                CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                SMEM_64X128 as i32,
            )
            .map_err(|e| SynaptixError::Cuda(format!("set_attr mxfp6 64x128: {e:?}")))?;
        let new = Arc::new(Self {
            _module: module,
            f_ws_128x128,
            f_128x128,
            f_64x128,
        });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_mxfp6_u8(
    kernels: &GemmMxFp6Kernels,
    stream: &Arc<CudaStream>,
    a: &CudaSlice<u8>,
    b: &CudaSlice<u8>,
    sa: &CudaSlice<u8>,
    sb: &CudaSlice<u8>,
    y: &mut CudaSlice<u8>,
    m: u32,
    n: u32,
    k: u32,
) -> Result<()> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    if k % 32 != 0 {
        return Err(SynaptixError::Cuda(format!(
            "gemm_mxfp6: K={k} должно быть кратно 32"
        )));
    }
    if n % 128 == 0 && k % 128 == 0 && k >= 256 && m >= 64 {
        let (a_ptr, _ra) = a.device_ptr(stream);
        let out_ptr = {
            let (p, _ro) = y.device_ptr(stream);
            p
        };
        let a_desc = cached_desc_2d(
            stream,
            a_ptr,
            m,
            k,
            128,
            128,
            CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B,
        )?;
        let out_desc = cached_desc_2d(
            stream,
            out_ptr,
            m,
            n * 2,
            64,
            64,
            CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B,
        )?;
        let tiles_n = n / 128;
        let mut raster_gr: u32 = if (n as u64) * (k as u64) <= 24 * 1024 * 1024 {
            32
        } else {
            8
        };
        while raster_gr > 1 && tiles_n % raster_gr != 0 {
            raster_gr /= 2;
        }
        let raster_gr = raster_gr.max(1);
        let mut bld = stream.launch_builder(&kernels.f_ws_128x128);
        bld.arg(&*a_desc)
            .arg(b)
            .arg(sa)
            .arg(sb)
            .arg(&*out_desc)
            .arg(&m)
            .arg(&n)
            .arg(&k)
            .arg(&raster_gr);
        unsafe {
            bld.launch(LaunchConfig {
                grid_dim: (tiles_n * m.div_ceil(128), 1, 1),
                block_dim: (384, 1, 1),
                shared_mem_bytes: SMEM_WS_128X128,
            })
            .map_err(|e| SynaptixError::Cuda(format!("launch gemm_mxfp6_ws: {e:?}")))?;
        }
        return Ok(());
    }
    let (func, bm, smem) = if m <= 64 {
        (&kernels.f_64x128, 64u32, SMEM_64X128)
    } else {
        (&kernels.f_128x128, 128u32, SMEM_128X128)
    };
    let grid = m.div_ceil(bm) * n.div_ceil(128);
    let (mi, ni, ki) = (m as i32, n as i32, k as i32);
    let mut bld = stream.launch_builder(func);
    bld.arg(a).arg(b).arg(sa).arg(sb).arg(y).arg(&mi).arg(&ni).arg(&ki);
    unsafe {
        bld.launch(LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem,
        })
        .map_err(|e| SynaptixError::Cuda(format!("launch gemm_mxfp6: {e:?}")))?;
    }
    Ok(())
}
