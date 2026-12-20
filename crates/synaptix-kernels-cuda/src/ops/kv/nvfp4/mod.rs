use std::sync::{Arc, OnceLock};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, LaunchConfig,
    PushKernelArg,
};
use half::{bf16, f16};
use parking_lot::Mutex;
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};

use crate::runtime::compile::{compile_module, load_fn};

pub struct Nvfp4KvKernels {
    _module: Arc<CudaModule>,
    append_bf16: CudaFunction,
    append_f16: CudaFunction,
    append_bf16_dev: CudaFunction,
    append_f16_dev: CudaFunction,
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<Nvfp4KvKernels>)>>> = OnceLock::new();

impl Nvfp4KvKernels {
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
        let src = include_str!("nvfp4_kv.cu");
        let module = compile_module(ctx, src, "nvfp4_kv.cu")?;
        let new = Arc::new(Self {
            append_bf16: load_fn(&module, "kv_quant_append_nvfp4_bf16")?,
            append_f16: load_fn(&module, "kv_quant_append_nvfp4_f16")?,
            append_bf16_dev: load_fn(&module, "kv_quant_append_nvfp4_bf16_dev")?,
            append_f16_dev: load_fn(&module, "kv_quant_append_nvfp4_f16_dev")?,
            _module: module,
        });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn quant_append_nvfp4_u8(
    kernels: &Nvfp4KvKernels,
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    src_off: usize,
    dst: &mut CudaSlice<u8>,
    dst_off: usize,
    scale_dst: &mut CudaSlice<u8>,
    scale_off: usize,
    b: u32,
    nkv: u32,
    t_new: u32,
    hd: u32,
    max_seq: u32,
    seq_pos: u32,
    src_dtype: DType,
) -> Result<()> {
    if b == 0 || nkv == 0 || t_new == 0 || hd == 0 {
        return Ok(());
    }
    if hd % 32 != 0 {
        return Err(SynaptixError::Cuda(format!("nvfp4 kv: hd={hd} must be %32")));
    }
    let nb = (hd / 16) as usize;
    let src_n = (b as usize) * (nkv as usize) * (t_new as usize) * (hd as usize);
    let dst_n = (b as usize) * (nkv as usize) * (max_seq as usize) * (hd as usize / 2);
    let scale_n = (b as usize) * (nkv as usize) * (max_seq as usize) * nb;
    let block = hd.min(256);
    let grid = b * nkv * t_new;
    let cfg = LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (block, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut dst_v = dst.slice_mut(dst_off..dst_off + dst_n);
    let mut sc_v = scale_dst.slice_mut(scale_off..scale_off + scale_n);
    match src_dtype {
        DType::BF16 => {
            let src_v = unsafe {
                src.slice(src_off..src_off + src_n * 2)
                    .transmute::<bf16>(src_n)
                    .ok_or_else(|| SynaptixError::Cuda("nvfp4 kv: transmute bf16".into()))?
            };
            let mut bld = stream.launch_builder(&kernels.append_bf16);
            bld.arg(&src_v)
                .arg(&mut dst_v)
                .arg(&mut sc_v)
                .arg(&b)
                .arg(&nkv)
                .arg(&t_new)
                .arg(&hd)
                .arg(&max_seq)
                .arg(&seq_pos);
            unsafe { bld.launch(cfg) }
                .map_err(|e| SynaptixError::Cuda(format!("launch kv_quant_append_nvfp4_bf16: {e:?}")))?;
        }
        DType::F16 => {
            let src_v = unsafe {
                src.slice(src_off..src_off + src_n * 2)
                    .transmute::<f16>(src_n)
                    .ok_or_else(|| SynaptixError::Cuda("nvfp4 kv: transmute f16".into()))?
            };
            let mut bld = stream.launch_builder(&kernels.append_f16);
            bld.arg(&src_v)
                .arg(&mut dst_v)
                .arg(&mut sc_v)
                .arg(&b)
                .arg(&nkv)
                .arg(&t_new)
                .arg(&hd)
                .arg(&max_seq)
                .arg(&seq_pos);
            unsafe { bld.launch(cfg) }
                .map_err(|e| SynaptixError::Cuda(format!("launch kv_quant_append_nvfp4_f16: {e:?}")))?;
        }
        _ => return Err(SynaptixError::Unsupported("nvfp4 kv: src dtype")),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn quant_append_nvfp4_u8_dev(
    kernels: &Nvfp4KvKernels,
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    src_off: usize,
    dst: &mut CudaSlice<u8>,
    dst_off: usize,
    scale_dst: &mut CudaSlice<u8>,
    scale_off: usize,
    b: u32,
    nkv: u32,
    t_new: u32,
    hd: u32,
    max_seq: u32,
    seq_pos_dev: &CudaView<u32>,
    src_dtype: DType,
) -> Result<()> {
    if b == 0 || nkv == 0 || t_new == 0 || hd == 0 {
        return Ok(());
    }
    if hd % 32 != 0 {
        return Err(SynaptixError::Cuda(format!("nvfp4 kv dev: hd={hd} must be %32")));
    }
    let nb = (hd / 16) as usize;
    let src_n = (b as usize) * (nkv as usize) * (t_new as usize) * (hd as usize);
    let dst_n = (b as usize) * (nkv as usize) * (max_seq as usize) * (hd as usize / 2);
    let scale_n = (b as usize) * (nkv as usize) * (max_seq as usize) * nb;
    let block = hd.min(256);
    let grid = b * nkv * t_new;
    let cfg = LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (block, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut dst_v = dst.slice_mut(dst_off..dst_off + dst_n);
    let mut sc_v = scale_dst.slice_mut(scale_off..scale_off + scale_n);
    match src_dtype {
        DType::BF16 => {
            let src_v = unsafe {
                src.slice(src_off..src_off + src_n * 2)
                    .transmute::<bf16>(src_n)
                    .ok_or_else(|| SynaptixError::Cuda("nvfp4 kv dev: transmute bf16".into()))?
            };
            let mut bld = stream.launch_builder(&kernels.append_bf16_dev);
            bld.arg(&src_v)
                .arg(&mut dst_v)
                .arg(&mut sc_v)
                .arg(&b)
                .arg(&nkv)
                .arg(&t_new)
                .arg(&hd)
                .arg(&max_seq)
                .arg(seq_pos_dev);
            unsafe { bld.launch(cfg) }
                .map_err(|e| SynaptixError::Cuda(format!("launch kv_quant_append_nvfp4_bf16_dev: {e:?}")))?;
        }
        DType::F16 => {
            let src_v = unsafe {
                src.slice(src_off..src_off + src_n * 2)
                    .transmute::<f16>(src_n)
                    .ok_or_else(|| SynaptixError::Cuda("nvfp4 kv dev: transmute f16".into()))?
            };
            let mut bld = stream.launch_builder(&kernels.append_f16_dev);
            bld.arg(&src_v)
                .arg(&mut dst_v)
                .arg(&mut sc_v)
                .arg(&b)
                .arg(&nkv)
                .arg(&t_new)
                .arg(&hd)
                .arg(&max_seq)
                .arg(seq_pos_dev);
            unsafe { bld.launch(cfg) }
                .map_err(|e| SynaptixError::Cuda(format!("launch kv_quant_append_nvfp4_f16_dev: {e:?}")))?;
        }
        _ => return Err(SynaptixError::Unsupported("nvfp4 kv dev: src dtype")),
    }
    Ok(())
}
