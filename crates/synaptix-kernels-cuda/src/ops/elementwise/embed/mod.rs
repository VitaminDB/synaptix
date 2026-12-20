use std::sync::{Arc, OnceLock};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, DeviceRepr,
    LaunchConfig, PushKernelArg,
};
use half::{bf16, f16};
use parking_lot::Mutex;
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};

use crate::runtime::compile::{compile_module, load_fn};

const BLOCK: u32 = 256;

pub struct EmbedKernels {
    _module: Arc<CudaModule>,
    f32: CudaFunction,
    f16: CudaFunction,
    bf16: CudaFunction,
    mxfp8_f16: CudaFunction,
    nvfp4_f16: CudaFunction,
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<EmbedKernels>)>>> = OnceLock::new();

impl EmbedKernels {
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
        let src = include_str!("embed.cu");
        let module = compile_module(ctx, src, "embed.cu")?;
        let new = Arc::new(Self {
            f32: load_fn(&module, "embed_gather_f32")?,
            f16: load_fn(&module, "embed_gather_f16")?,
            bf16: load_fn(&module, "embed_gather_bf16")?,
            mxfp8_f16: load_fn(&module, "embed_gather_mxfp8_f16")?,
            nvfp4_f16: load_fn(&module, "embed_gather_nvfp4_f16")?,
            _module: module,
        });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn embed_gather<T: DeviceRepr>(
    kernels: &EmbedKernels,
    stream: &Arc<CudaStream>,
    table: &CudaSlice<T>,
    ids: &CudaSlice<u32>,
    out: &mut CudaSlice<T>,
    n_ids: u32,
    dim: u32,
    vocab: u32,
    dtype: DType,
) -> Result<()> {
    if n_ids == 0 || dim == 0 {
        return Ok(());
    }
    let func = match dtype {
        DType::F32 => &kernels.f32,
        DType::F16 => &kernels.f16,
        DType::BF16 => &kernels.bf16,
        other => {
            return Err(SynaptixError::Cuda(format!(
                "embed: unsupported dtype {other:?}"
            )))
        }
    };
    let total = (n_ids as u64) * (dim as u64);
    let grid = total.div_ceil(BLOCK as u64) as u32;
    let cfg = LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: 0,
    };
    let (n_ids_i, dim_i, vocab_i) = (n_ids as i32, dim as i32, vocab as i32);
    let mut bld = stream.launch_builder(func);
    bld.arg(table)
        .arg(ids)
        .arg(&mut *out)
        .arg(&n_ids_i)
        .arg(&dim_i)
        .arg(&vocab_i);
    unsafe {
        bld.launch(cfg)
            .map_err(|e| SynaptixError::Cuda(format!("launch embed_gather: {e:?}")))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn embed_gather_mxfp8(
    kernels: &EmbedKernels,
    stream: &Arc<CudaStream>,
    table: &CudaSlice<u8>,
    table_off: usize,
    scales: &CudaSlice<u8>,
    scales_off: usize,
    ids_dev: &CudaView<u32>,
    out: &mut CudaSlice<u8>,
    out_off: usize,
    n_ids: u32,
    dim: u32,
    vocab: u32,
) -> Result<()> {
    if n_ids == 0 || dim == 0 {
        return Ok(());
    }
    if dim % 32 != 0 {
        return Err(SynaptixError::Unsupported(
            "embed_gather_mxfp8: dim должен быть кратен 32",
        ));
    }
    let table_n = (vocab as usize) * (dim as usize);
    let scales_n = table_n / 32;
    let out_n = (n_ids as usize) * (dim as usize);
    let total = (n_ids as u64) * (dim as u64);
    let grid = total.div_ceil(BLOCK as u64) as u32;
    let cfg = LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: 0,
    };
    let (n_ids_i, dim_i, vocab_i) = (n_ids as i32, dim as i32, vocab as i32);
    let table_v = table.slice(table_off..table_off + table_n);
    let scales_v = scales.slice(scales_off..scales_off + scales_n);
    let mut out_s = out.slice_mut(out_off..out_off + out_n * 2);
    let mut out_v = unsafe {
        out_s
            .transmute_mut::<f16>(out_n)
            .ok_or_else(|| SynaptixError::Cuda("embed mxfp8: transmute out".into()))?
    };
    let mut bld = stream.launch_builder(&kernels.mxfp8_f16);
    bld.arg(&table_v)
        .arg(&scales_v)
        .arg(ids_dev)
        .arg(&mut out_v)
        .arg(&n_ids_i)
        .arg(&dim_i)
        .arg(&vocab_i);
    unsafe {
        bld.launch(cfg)
            .map_err(|e| SynaptixError::Cuda(format!("launch embed_gather_mxfp8: {e:?}")))?;
    }
    Ok(())
}

/// Строки NVFP4-таблицы (тайловые шкалы движка) × общий множитель → F16.
#[allow(clippy::too_many_arguments)]
pub fn embed_gather_nvfp4(
    kernels: &EmbedKernels,
    stream: &Arc<CudaStream>,
    table: &CudaSlice<u8>,
    scales: &CudaSlice<u8>,
    ids_dev: &CudaView<u32>,
    out: &mut CudaSlice<u8>,
    n_ids: u32,
    dim: u32,
    vocab: u32,
    global: f32,
    shuffled: bool,
) -> Result<()> {
    if n_ids == 0 || dim == 0 {
        return Ok(());
    }
    if shuffled && (dim % 64 != 0 || vocab % 16 != 0) {
        return Err(SynaptixError::Unsupported("embed_gather_nvfp4: перемешанная раскладка требует dim%64, vocab%16"));
    }
    if dim % 16 != 0 {
        return Err(SynaptixError::Unsupported("embed_gather_nvfp4: dim должен быть кратен 16"));
    }
    let out_n = (n_ids as usize) * (dim as usize);
    let total = out_n as u64;
    let cfg = LaunchConfig {
        grid_dim: (total.div_ceil(BLOCK as u64) as u32, 1, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: 0,
    };
    let (n_ids_i, dim_i, vocab_i, shuf_i) = (n_ids as i32, dim as i32, vocab as i32, shuffled as i32);
    let mut out_s = out.slice_mut(0..out_n * 2);
    let mut out_v = unsafe {
        out_s
            .transmute_mut::<f16>(out_n)
            .ok_or_else(|| SynaptixError::Cuda("embed nvfp4: transmute out".into()))?
    };
    let mut bld = stream.launch_builder(&kernels.nvfp4_f16);
    bld.arg(table)
        .arg(scales)
        .arg(ids_dev)
        .arg(&mut out_v)
        .arg(&n_ids_i)
        .arg(&dim_i)
        .arg(&vocab_i)
        .arg(&global)
        .arg(&shuf_i);
    unsafe {
        bld.launch(cfg)
            .map_err(|e| SynaptixError::Cuda(format!("launch embed_gather_nvfp4: {e:?}")))?;
    }
    Ok(())
}

pub fn embed_gather_f32(
    kernels: &EmbedKernels,
    stream: &Arc<CudaStream>,
    table: &CudaSlice<f32>,
    ids: &CudaSlice<u32>,
    out: &mut CudaSlice<f32>,
    n_ids: u32,
    dim: u32,
    vocab: u32,
) -> Result<()> {
    embed_gather::<f32>(
        kernels,
        stream,
        table,
        ids,
        out,
        n_ids,
        dim,
        vocab,
        DType::F32,
    )
}

pub fn embed_gather_f16(
    kernels: &EmbedKernels,
    stream: &Arc<CudaStream>,
    table: &CudaSlice<f16>,
    ids: &CudaSlice<u32>,
    out: &mut CudaSlice<f16>,
    n_ids: u32,
    dim: u32,
    vocab: u32,
) -> Result<()> {
    embed_gather::<f16>(
        kernels,
        stream,
        table,
        ids,
        out,
        n_ids,
        dim,
        vocab,
        DType::F16,
    )
}

pub fn embed_gather_bf16(
    kernels: &EmbedKernels,
    stream: &Arc<CudaStream>,
    table: &CudaSlice<bf16>,
    ids: &CudaSlice<u32>,
    out: &mut CudaSlice<bf16>,
    n_ids: u32,
    dim: u32,
    vocab: u32,
) -> Result<()> {
    embed_gather::<bf16>(
        kernels,
        stream,
        table,
        ids,
        out,
        n_ids,
        dim,
        vocab,
        DType::BF16,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn embed_gather_u8(
    kernels: &EmbedKernels,
    stream: &Arc<CudaStream>,
    table: &CudaSlice<u8>,
    table_off: usize,
    ids_dev: &CudaView<u32>,
    out: &mut CudaSlice<u8>,
    out_off: usize,
    n_ids: u32,
    dim: u32,
    vocab: u32,
    dtype: DType,
) -> Result<()> {
    if n_ids == 0 || dim == 0 {
        return Ok(());
    }
    let func = match dtype {
        DType::F32 => &kernels.f32,
        DType::F16 => &kernels.f16,
        DType::BF16 => &kernels.bf16,
        other => {
            return Err(SynaptixError::Cuda(format!(
                "embed u8: unsupported dtype {other:?}"
            )))
        }
    };
    let esz = (dtype.size_in_bits() / 8) as usize;
    let table_n = (vocab as usize) * (dim as usize);
    let out_n = (n_ids as usize) * (dim as usize);
    let total = (n_ids as u64) * (dim as u64);
    let grid = total.div_ceil(BLOCK as u64) as u32;
    let cfg = LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: 0,
    };
    let (n_ids_i, dim_i, vocab_i) = (n_ids as i32, dim as i32, vocab as i32);
    macro_rules! go {
        ($t:ty) => {{
            let table_v = unsafe {
                table
                    .slice(table_off..table_off + table_n * esz)
                    .transmute::<$t>(table_n)
                    .ok_or_else(|| SynaptixError::Cuda("embed u8: transmute table".into()))?
            };
            let mut out_s = out.slice_mut(out_off..out_off + out_n * esz);
            let mut out_v = unsafe {
                out_s
                    .transmute_mut::<$t>(out_n)
                    .ok_or_else(|| SynaptixError::Cuda("embed u8: transmute out".into()))?
            };
            let mut bld = stream.launch_builder(func);
            bld.arg(&table_v)
                .arg(ids_dev)
                .arg(&mut out_v)
                .arg(&n_ids_i)
                .arg(&dim_i)
                .arg(&vocab_i);
            unsafe {
                bld.launch(cfg)
                    .map_err(|e| SynaptixError::Cuda(format!("launch embed_gather_u8: {e:?}")))?;
            }
        }};
    }
    match dtype {
        DType::F32 => go!(f32),
        DType::F16 => go!(f16),
        DType::BF16 => go!(bf16),
        _ => unreachable!(),
    }
    Ok(())
}
