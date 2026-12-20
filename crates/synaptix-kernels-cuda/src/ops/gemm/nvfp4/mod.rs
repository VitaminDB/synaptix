pub mod gemm;
pub mod gemv;
pub mod w4a16;

use std::sync::Arc;
use cudarc::driver::CudaContext;
use synaptix_core::error::{Result, SynaptixError};

pub(crate) fn query_sm_count(ctx: &Arc<CudaContext>) -> Result<u32> {
    let dev = ctx.cu_device();
    let mut v: i32 = 0;
    unsafe {
        cudarc::driver::sys::cuDeviceGetAttribute(
            &mut v as *mut i32,
            cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            dev,
        )
        .result()
        .map_err(|e| SynaptixError::Cuda(format!("cuDeviceGetAttribute SM_COUNT: {e:?}")))?;
    }
    Ok(v as u32)
}
