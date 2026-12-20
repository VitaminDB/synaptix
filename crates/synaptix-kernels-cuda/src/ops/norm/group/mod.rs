use std::sync::{Arc, OnceLock};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DeviceRepr, LaunchConfig,
    PushKernelArg,
};
use half::{bf16, f16};
use parking_lot::Mutex;
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};

use crate::runtime::compile::{compile_module, load_fn};

const BLOCK: u32 = 256;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GroupNormParams {
    pub c: i32,
    pub hw: i32,
    pub g: i32,
    pub eps: f32,
    pub has_affine: i32,
    pub apply_silu: i32,
    pub x_offset: i64,
    pub w_offset: i64,
    pub b_offset: i64,
    pub y_offset: i64,
}
unsafe impl DeviceRepr for GroupNormParams {}

pub struct GroupNormKernels {
    _module: Arc<CudaModule>,
    f32: CudaFunction,
    f16: CudaFunction,
    bf16: CudaFunction,
    f32_nhwc: CudaFunction,
    f16_nhwc: CudaFunction,
    bf16_nhwc: CudaFunction,
    stats_bf16: CudaFunction,
    apply_bf16: CudaFunction,
    stats_f16: CudaFunction,
    apply_f16: CudaFunction,
    stats_f32: CudaFunction,
    apply_f32: CudaFunction,
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<GroupNormKernels>)>>> = OnceLock::new();

impl GroupNormKernels {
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
        let src = include_str!("group_norm.cu");
        let module = compile_module(ctx, src, "group_norm.cu")?;
        let new = Arc::new(Self {
            f32: load_fn(&module, "group_norm_f32")?,
            f16: load_fn(&module, "group_norm_f16")?,
            bf16: load_fn(&module, "group_norm_bf16")?,
            f32_nhwc: load_fn(&module, "group_norm_nhwc_f32")?,
            f16_nhwc: load_fn(&module, "group_norm_nhwc_f16")?,
            bf16_nhwc: load_fn(&module, "group_norm_nhwc_bf16")?,
            stats_bf16: load_fn(&module, "gn_nhwc_stats_bf16")?,
            apply_bf16: load_fn(&module, "gn_nhwc_apply_bf16")?,
            stats_f16: load_fn(&module, "gn_nhwc_stats_f16")?,
            apply_f16: load_fn(&module, "gn_nhwc_apply_f16")?,
            stats_f32: load_fn(&module, "gn_nhwc_stats_f32")?,
            apply_f32: load_fn(&module, "gn_nhwc_apply_f32")?,
            _module: module,
        });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_u8(
    kernels: &GroupNormKernels,
    stream: &Arc<CudaStream>,
    x: &CudaSlice<u8>,
    x_off: usize,
    affine: Option<(&CudaSlice<u8>, usize, &CudaSlice<u8>, usize)>,
    y: &mut CudaSlice<u8>,
    y_off: usize,
    b: u32,
    c: u32,
    hw: u32,
    g: u32,
    eps: f32,
    apply_silu: bool,
    nhwc: bool,
    dtype: DType,
) -> Result<()> {
    if b == 0 || c == 0 || hw == 0 || g == 0 {
        return Ok(());
    }
    let esz = (dtype.size_in_bits() / 8) as usize;
    let xn = (b as usize) * (c as usize) * (hw as usize);
    let vec_n: u32 = if dtype == DType::F32 { 4 } else { 8 };
    let nvec = c / vec_n;
    let fast = nhwc
        && matches!(dtype, DType::F32 | DType::BF16 | DType::F16)
        && c % vec_n == 0
        && nvec > 0
        && nvec <= 256
        && 256 % nvec == 0
        && g <= 1024
        && b * g <= 1024
        && c % g == 0
        && x_off % 16 == 0
        && y_off % 16 == 0;
    if fast {
        let (stats, apply) = match dtype {
            DType::F32 => (&kernels.stats_f32, &kernels.apply_f32),
            DType::BF16 => (&kernels.stats_bf16, &kernels.apply_bf16),
            _ => (&kernels.stats_f16, &kernels.apply_f16),
        };
        let acc = stream
            .alloc_zeros::<f64>((b * g * 2) as usize)
            .map_err(|e| SynaptixError::Cuda(format!("group_norm nhwc: acc {e:?}")))?;
        let xs = x.slice(x_off..x_off + xn * esz);
        let (ci, hwi, gi, bi) = (c as i32, hw as i32, g as i32, b as i32);
        let mut st = stream.launch_builder(stats);
        st.arg(&xs).arg(&acc).arg(&ci).arg(&hwi).arg(&gi);
        unsafe {
            st.launch(LaunchConfig { grid_dim: (hw.div_ceil(256), b, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
                .map_err(|e| SynaptixError::Cuda(format!("launch gn_nhwc_stats: {e:?}")))?;
        }
        let cn = c as usize;
        let mut ys = y.slice_mut(y_off..y_off + xn * esz);
        let silu = apply_silu as i32;
        let blocks = ((xn / vec_n as usize).div_ceil(256)).min(65535 * 8) as u32;
        let mut ap = stream.launch_builder(apply);
        ap.arg(&xs);
        let (wv, bv);
        let z = 0u64;
        match affine {
            Some((w, w_off, bb, b_off)) => {
                wv = w.slice(w_off..w_off + cn * esz);
                bv = bb.slice(b_off..b_off + cn * esz);
                ap.arg(&wv).arg(&bv);
            }
            None => {
                ap.arg(&z).arg(&z);
            }
        }
        ap.arg(&acc).arg(&mut ys).arg(&ci).arg(&hwi).arg(&gi).arg(&bi).arg(&eps).arg(&silu);
        unsafe {
            ap.launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
                .map_err(|e| SynaptixError::Cuda(format!("launch gn_nhwc_apply: {e:?}")))?;
        }
        return Ok(());
    }
    let cn = c as usize;
    let params = GroupNormParams {
        c: c as i32,
        hw: hw as i32,
        g: g as i32,
        eps,
        has_affine: if affine.is_some() { 1 } else { 0 },
        apply_silu: if apply_silu { 1 } else { 0 },
        x_offset: 0,
        w_offset: 0,
        b_offset: 0,
        y_offset: 0,
    };
    let cfg = LaunchConfig {
        grid_dim: (b * g, 1, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: 0,
    };
    macro_rules! go {
        ($t:ty, $func:expr) => {{
            let x_v = unsafe {
                x.slice(x_off..x_off + xn * esz)
                    .transmute::<$t>(xn)
                    .ok_or_else(|| SynaptixError::Cuda("group_norm: transmute x".into()))?
            };
            let aff = match affine {
                Some((w, w_off, bb, b_off)) => {
                    let w_v = unsafe {
                        w.slice(w_off..w_off + cn * esz)
                            .transmute::<$t>(cn)
                            .ok_or_else(|| SynaptixError::Cuda("group_norm: transmute w".into()))?
                    };
                    let b_v = unsafe {
                        bb.slice(b_off..b_off + cn * esz)
                            .transmute::<$t>(cn)
                            .ok_or_else(|| SynaptixError::Cuda("group_norm: transmute b".into()))?
                    };
                    Some((w_v, b_v))
                }
                None => None,
            };
            let mut y_s = y.slice_mut(y_off..y_off + xn * esz);
            let mut y_v = unsafe {
                y_s.transmute_mut::<$t>(xn)
                    .ok_or_else(|| SynaptixError::Cuda("group_norm: transmute y".into()))?
            };
            let mut bld = stream.launch_builder($func);
            bld.arg(&x_v);
            match &aff {
                Some((w_v, b_v)) => {
                    bld.arg(w_v).arg(b_v);
                }
                None => {
                    bld.arg(&x_v).arg(&x_v);
                }
            };
            bld.arg(&mut y_v).arg(&params);
            unsafe {
                bld.launch(cfg)
                    .map_err(|e| SynaptixError::Cuda(format!("launch group_norm: {e:?}")))?;
            }
        }};
    }
    match (dtype, nhwc) {
        (DType::F32, false) => go!(f32, &kernels.f32),
        (DType::F16, false) => go!(f16, &kernels.f16),
        (DType::BF16, false) => go!(bf16, &kernels.bf16),
        (DType::F32, true) => go!(f32, &kernels.f32_nhwc),
        (DType::F16, true) => go!(f16, &kernels.f16_nhwc),
        (DType::BF16, true) => go!(bf16, &kernels.bf16_nhwc),
        _ => return Err(SynaptixError::Unsupported("group_norm_u8: dtype")),
    }
    Ok(())
}
