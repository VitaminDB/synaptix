use std::sync::{Arc, OnceLock};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, DevicePtrMut,
    LaunchConfig, PushKernelArg,
};
use parking_lot::Mutex;
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};

use crate::runtime::compile::{compile_module, load_fn};

pub struct BlockConvKernels {
    _module: Arc<CudaModule>,
    bf16: CudaFunction,
    f16: CudaFunction,
    f32: CudaFunction,
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<BlockConvKernels>)>>> = OnceLock::new();

impl BlockConvKernels {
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
        let src = include_str!("block_conv.cu");
        let module = compile_module(ctx, src, "block_conv.cu")?;
        let new = Arc::new(Self {
            bf16: load_fn(&module, "dflash_block_conv_bf16")?,
            f16: load_fn(&module, "dflash_block_conv_f16")?,
            f32: load_fn(&module, "dflash_block_conv_f32")?,
            _module: module,
        });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_dflash_block_conv_u8(
    kernels: &BlockConvKernels,
    stream: &Arc<CudaStream>,
    x: &CudaSlice<u8>,
    x_off: usize,
    delta: &CudaSlice<u8>,
    delta_off: usize,
    base: &CudaSlice<u8>,
    base_off: usize,
    out: &mut CudaSlice<u8>,
    out_off: usize,
    bs: usize,
    h: usize,
    taps: usize,
    groups: usize,
    group: usize,
    side: usize,
    dtype: DType,
) -> Result<()> {
    let total = bs * h;
    if total == 0 {
        return Ok(());
    }
    let f = match dtype {
        DType::BF16 => &kernels.bf16,
        DType::F16 => &kernels.f16,
        DType::F32 => &kernels.f32,
        _ => return Err(SynaptixError::Unsupported("dflash_block_conv: dtype")),
    };
    let (xp, _gx) = x.device_ptr(stream);
    let (dp, _gd) = delta.device_ptr(stream);
    let (bp, _gb) = base.device_ptr(stream);
    let (op, _go) = out.device_ptr_mut(stream);
    let x_ptr = xp + x_off as u64;
    let d_ptr = dp + delta_off as u64;
    let b_ptr = bp + base_off as u64;
    let o_ptr = op + out_off as u64;
    let bs_i = bs as i32;
    let h_i = h as i32;
    let taps_i = taps as i32;
    let groups_i = groups as i32;
    let group_i = group as i32;
    let side_i = side as i32;
    let blocks = total.div_ceil(256) as u32;
    let cfg = LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut bld = stream.launch_builder(f);
    bld.arg(&x_ptr)
        .arg(&d_ptr)
        .arg(&b_ptr)
        .arg(&o_ptr)
        .arg(&bs_i)
        .arg(&h_i)
        .arg(&taps_i)
        .arg(&groups_i)
        .arg(&group_i)
        .arg(&side_i);
    unsafe { bld.launch(cfg) }
        .map_err(|e| SynaptixError::Cuda(format!("launch dflash_block_conv: {e:?}")))?;
    Ok(())
}
