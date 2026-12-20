use std::sync::{Arc, OnceLock};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use half::{bf16, f16};
use parking_lot::Mutex;
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};

use crate::runtime::compile::{compile_module, load_fn};

pub struct Upsample2xKernels {
    _module: Arc<CudaModule>,
    f32: CudaFunction,
    f16: CudaFunction,
    bf16: CudaFunction,
    nhwc_f32: CudaFunction,
    nhwc_f16: CudaFunction,
    nhwc_bf16: CudaFunction,
    nd_f32: CudaFunction,
    nd_f16: CudaFunction,
    nd_bf16: CudaFunction,
    ps_f32: CudaFunction,
    ps_f16: CudaFunction,
    ps_bf16: CudaFunction,
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<Upsample2xKernels>)>>> = OnceLock::new();

impl Upsample2xKernels {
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
        let src = include_str!("upsample_nearest2x.cu");
        let module = compile_module(ctx, src, "upsample_nearest2x.cu")?;
        let new = Arc::new(Self {
            f32: load_fn(&module, "upsample_nearest2x_f32")?,
            f16: load_fn(&module, "upsample_nearest2x_f16")?,
            bf16: load_fn(&module, "upsample_nearest2x_bf16")?,
            nhwc_f32: load_fn(&module, "upsample_nearest2x_nhwc_f32")?,
            nhwc_f16: load_fn(&module, "upsample_nearest2x_nhwc_f16")?,
            nhwc_bf16: load_fn(&module, "upsample_nearest2x_nhwc_bf16")?,
            nd_f32: load_fn(&module, "upsample_nearest2d_f32")?,
            nd_f16: load_fn(&module, "upsample_nearest2d_f16")?,
            nd_bf16: load_fn(&module, "upsample_nearest2d_bf16")?,
            ps_f32: load_fn(&module, "pixel_shuffle_crop_bias_f32")?,
            ps_f16: load_fn(&module, "pixel_shuffle_crop_bias_f16")?,
            ps_bf16: load_fn(&module, "pixel_shuffle_crop_bias_bf16")?,
            _module: module,
        });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_upsample2x_u8(
    kernels: &Upsample2xKernels,
    stream: &Arc<CudaStream>,
    input: &CudaSlice<u8>,
    input_off: usize,
    output: &mut CudaSlice<u8>,
    output_off: usize,
    b: u32,
    c: u32,
    h: u32,
    w: u32,
    dtype: DType,
) -> Result<()> {
    let n_in = (b as usize) * (c as usize) * (h as usize) * (w as usize);
    let n_out = n_in * 4;
    if n_out == 0 {
        return Ok(());
    }
    let esz = (dtype.size_in_bits() / 8) as usize;
    const BLOCK: u32 = 256;
    let grid = ((n_out as u64).div_ceil(BLOCK as u64).min(65535) as u32).max(1);
    let cfg = LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: 0,
    };
    let b_i = b as i32;
    let c_i = c as i32;
    let h_i = h as i32;
    let w_i = w as i32;

    macro_rules! go {
        ($t:ty, $func:expr) => {{
            let in_v = unsafe {
                input
                    .slice(input_off..input_off + n_in * esz)
                    .transmute::<$t>(n_in)
                    .ok_or_else(|| SynaptixError::Cuda("upsample2x: transmute input".into()))?
            };
            let mut out_s = output.slice_mut(output_off..output_off + n_out * esz);
            let mut out_v = unsafe {
                out_s
                    .transmute_mut::<$t>(n_out)
                    .ok_or_else(|| SynaptixError::Cuda("upsample2x: transmute output".into()))?
            };
            let mut bld = stream.launch_builder($func);
            bld.arg(&in_v)
                .arg(&mut out_v)
                .arg(&b_i)
                .arg(&c_i)
                .arg(&h_i)
                .arg(&w_i);
            unsafe {
                bld.launch(cfg)
                    .map_err(|e| SynaptixError::Cuda(format!("launch upsample2x: {e:?}")))?;
            }
        }};
    }

    match dtype {
        DType::F32 => go!(f32, &kernels.f32),
        DType::F16 => go!(f16, &kernels.f16),
        DType::BF16 => go!(bf16, &kernels.bf16),
        other => {
            return Err(SynaptixError::Cuda(format!(
                "upsample2x: unsupported dtype {other:?}"
            )))
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_upsample2x_nhwc_u8(
    kernels: &Upsample2xKernels,
    stream: &Arc<CudaStream>,
    input: &CudaSlice<u8>,
    input_off: usize,
    output: &mut CudaSlice<u8>,
    output_off: usize,
    b: u32,
    h: u32,
    w: u32,
    c: u32,
    dtype: DType,
) -> Result<()> {
    let n_in = (b as usize) * (h as usize) * (w as usize) * (c as usize);
    let n_out = n_in * 4;
    if n_out == 0 {
        return Ok(());
    }
    let esz = (dtype.size_in_bits() / 8) as usize;
    let vec_n = 16 / esz;
    let work = if (c as usize) % vec_n == 0 && input_off % 16 == 0 && output_off % 16 == 0 {
        n_out / vec_n
    } else {
        n_out
    };
    const BLOCK: u32 = 256;
    let grid = ((work as u64).div_ceil(BLOCK as u64).min(65535) as u32).max(1);
    let cfg = LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: 0,
    };
    let (b_i, h_i, w_i, c_i) = (b as i32, h as i32, w as i32, c as i32);
    macro_rules! go {
        ($t:ty, $func:expr) => {{
            let in_v = unsafe {
                input
                    .slice(input_off..input_off + n_in * esz)
                    .transmute::<$t>(n_in)
                    .ok_or_else(|| SynaptixError::Cuda("upsample2x_nhwc: transmute input".into()))?
            };
            let mut out_s = output.slice_mut(output_off..output_off + n_out * esz);
            let mut out_v = unsafe {
                out_s
                    .transmute_mut::<$t>(n_out)
                    .ok_or_else(|| SynaptixError::Cuda("upsample2x_nhwc: transmute output".into()))?
            };
            let mut bld = stream.launch_builder($func);
            bld.arg(&in_v)
                .arg(&mut out_v)
                .arg(&b_i)
                .arg(&h_i)
                .arg(&w_i)
                .arg(&c_i);
            unsafe {
                bld.launch(cfg)
                    .map_err(|e| SynaptixError::Cuda(format!("launch upsample2x_nhwc: {e:?}")))?;
            }
        }};
    }
    match dtype {
        DType::F32 => go!(f32, &kernels.nhwc_f32),
        DType::F16 => go!(f16, &kernels.nhwc_f16),
        DType::BF16 => go!(bf16, &kernels.nhwc_bf16),
        other => {
            return Err(SynaptixError::Cuda(format!(
                "upsample2x_nhwc: unsupported dtype {other:?}"
            )))
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_upsample2d_u8(
    kernels: &Upsample2xKernels,
    stream: &Arc<CudaStream>,
    input: &CudaSlice<u8>,
    input_off: usize,
    output: &mut CudaSlice<u8>,
    output_off: usize,
    b: u32,
    c: u32,
    h: u32,
    w: u32,
    sh: u32,
    sw: u32,
    dtype: DType,
) -> Result<()> {
    let n_in = (b as usize) * (c as usize) * (h as usize) * (w as usize);
    let n_out = n_in * (sh as usize) * (sw as usize);
    if n_out == 0 {
        return Ok(());
    }
    let esz = (dtype.size_in_bits() / 8) as usize;
    const BLOCK: u32 = 256;
    let grid = ((n_out as u64).div_ceil(BLOCK as u64).min(65535) as u32).max(1);
    let cfg = LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: 0,
    };
    let b_i = b as i32;
    let c_i = c as i32;
    let h_i = h as i32;
    let w_i = w as i32;
    let sh_i = sh as i32;
    let sw_i = sw as i32;

    macro_rules! go {
        ($t:ty, $func:expr) => {{
            let in_v = unsafe {
                input
                    .slice(input_off..input_off + n_in * esz)
                    .transmute::<$t>(n_in)
                    .ok_or_else(|| SynaptixError::Cuda("upsample2d: transmute input".into()))?
            };
            let mut out_s = output.slice_mut(output_off..output_off + n_out * esz);
            let mut out_v = unsafe {
                out_s
                    .transmute_mut::<$t>(n_out)
                    .ok_or_else(|| SynaptixError::Cuda("upsample2d: transmute output".into()))?
            };
            let mut bld = stream.launch_builder($func);
            bld.arg(&in_v)
                .arg(&mut out_v)
                .arg(&b_i)
                .arg(&c_i)
                .arg(&h_i)
                .arg(&w_i)
                .arg(&sh_i)
                .arg(&sw_i);
            unsafe {
                bld.launch(cfg)
                    .map_err(|e| SynaptixError::Cuda(format!("launch upsample2d: {e:?}")))?;
            }
        }};
    }

    match dtype {
        DType::F32 => go!(f32, &kernels.nd_f32),
        DType::F16 => go!(f16, &kernels.nd_f16),
        DType::BF16 => go!(bf16, &kernels.nd_bf16),
        other => {
            return Err(SynaptixError::Cuda(format!(
                "upsample2d: unsupported dtype {other:?}"
            )))
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_pixel_shuffle_crop_bias_u8(
    kernels: &Upsample2xKernels,
    stream: &Arc<CudaStream>,
    input: &CudaSlice<u8>,
    input_off: usize,
    bias: Option<(&CudaSlice<u8>, usize)>,
    output: &mut CudaSlice<u8>,
    output_off: usize,
    b: u32,
    c_out: u32,
    sh: u32,
    sw: u32,
    h_q: u32,
    w_q: u32,
    pad_h: u32,
    pad_w: u32,
    out_h: u32,
    out_w: u32,
    dtype: DType,
) -> Result<()> {
    let n_in = (b as usize) * (c_out as usize) * (sh as usize) * (sw as usize) * (h_q as usize) * (w_q as usize);
    let n_out = (b as usize) * (c_out as usize) * (out_h as usize) * (out_w as usize);
    if n_out == 0 {
        return Ok(());
    }
    let esz = (dtype.size_in_bits() / 8) as usize;
    const BLOCK: u32 = 256;
    let grid = ((n_out as u64).div_ceil(BLOCK as u64).min(65535) as u32).max(1);
    let cfg = LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: 0,
    };
    let has_bias_i: i32 = if bias.is_some() { 1 } else { 0 };
    let b_i = b as i32;
    let co_i = c_out as i32;
    let sh_i = sh as i32;
    let sw_i = sw as i32;
    let hq_i = h_q as i32;
    let wq_i = w_q as i32;
    let ph_i = pad_h as i32;
    let pw_i = pad_w as i32;
    let oh_i = out_h as i32;
    let ow_i = out_w as i32;
    let n_b = c_out as usize;

    macro_rules! go {
        ($t:ty, $func:expr) => {{
            let in_v = unsafe {
                input
                    .slice(input_off..input_off + n_in * esz)
                    .transmute::<$t>(n_in)
                    .ok_or_else(|| SynaptixError::Cuda("pixel_shuffle: transmute input".into()))?
            };
            let bias_v = match bias {
                Some((bs, bo)) => unsafe {
                    bs.slice(bo..bo + n_b * esz)
                        .transmute::<$t>(n_b)
                        .ok_or_else(|| SynaptixError::Cuda("pixel_shuffle: transmute bias".into()))?
                },
                None => unsafe {
                    input
                        .slice(input_off..input_off + n_in * esz)
                        .transmute::<$t>(n_in)
                        .ok_or_else(|| SynaptixError::Cuda("pixel_shuffle: dummy bias".into()))?
                },
            };
            let mut out_s = output.slice_mut(output_off..output_off + n_out * esz);
            let mut out_v = unsafe {
                out_s
                    .transmute_mut::<$t>(n_out)
                    .ok_or_else(|| SynaptixError::Cuda("pixel_shuffle: transmute output".into()))?
            };
            let mut bld = stream.launch_builder($func);
            bld.arg(&in_v)
                .arg(&bias_v)
                .arg(&has_bias_i)
                .arg(&mut out_v)
                .arg(&b_i)
                .arg(&co_i)
                .arg(&sh_i)
                .arg(&sw_i)
                .arg(&hq_i)
                .arg(&wq_i)
                .arg(&ph_i)
                .arg(&pw_i)
                .arg(&oh_i)
                .arg(&ow_i);
            unsafe {
                bld.launch(cfg)
                    .map_err(|e| SynaptixError::Cuda(format!("launch pixel_shuffle: {e:?}")))?;
            }
        }};
    }

    match dtype {
        DType::F32 => go!(f32, &kernels.ps_f32),
        DType::F16 => go!(f16, &kernels.ps_f16),
        DType::BF16 => go!(bf16, &kernels.ps_bf16),
        other => {
            return Err(SynaptixError::Cuda(format!(
                "pixel_shuffle: unsupported dtype {other:?}"
            )))
        }
    }
    Ok(())
}
