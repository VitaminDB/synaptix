use std::sync::{Arc, OnceLock};

use cudarc::driver::sys::CUfunction_attribute_enum;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, PushKernelArg,
};
use parking_lot::Mutex;
use synaptix_core::error::{Result, SynaptixError};

use crate::runtime::compile::{compile_module_with_opts, load_fn};

const BM: u32 = 128;
const BN: u32 = 128;
const BK: u32 = 8;
const WARP_TILE_K: u32 = 2;
const K_STEP: u32 = BK * WARP_TILE_K;

fn smem_bytes(stages: u32) -> u32 {
    stages * (BM + BN) * BK * WARP_TILE_K * 4
}

pub struct ImplicitConvF32Kernels {
    _module: Arc<CudaModule>,
    s3: CudaFunction,
    s4: CudaFunction,
    part: CudaFunction,
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<ImplicitConvF32Kernels>)>>> = OnceLock::new();

impl ImplicitConvF32Kernels {
    pub fn for_context(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
        let key = Arc::as_ptr(ctx) as usize;
        if let Some((_, v)) = cache.lock().iter().find(|(k, _)| *k == key) {
            return Ok(v.clone());
        }
        let src = include_str!("implicit_conv_f32.cu");
        let module = compile_module_with_opts(ctx, src, "implicit_conv_f32.cu", &[], None)?;
        let s3 = load_fn(&module, "implicit_conv_f32_swz_s3")?;
        let s4 = load_fn(&module, "implicit_conv_f32_swz_s4")?;
        let part = load_fn(&module, "implicit_conv_f32_part")?;
        for (f, st, name) in [
            (&s3, 3u32, "implicit_conv_f32_swz_s3"),
            (&s4, 4u32, "implicit_conv_f32_swz_s4"),
            (&part, 3u32, "implicit_conv_f32_part"),
        ] {
            f.set_attribute(
                CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                smem_bytes(st) as i32,
            )
            .map_err(|e| SynaptixError::Cuda(format!("set smem {name}: {e:?}")))?;
        }
        let new = Arc::new(Self { s3, s4, part, _module: module });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }

    fn select(&self, m: u32, n: u32, num_k_tiles: u32) -> (&CudaFunction, u32) {
        if m % BM != 0 || n % BN != 0 {
            (&self.part, smem_bytes(3))
        } else {
            let desired = if m <= 768 { 4u32 } else { 3u32 };
            let stages = desired.min(num_k_tiles + 1).max(3);
            if stages >= 4 {
                (&self.s4, smem_bytes(4))
            } else {
                (&self.s3, smem_bytes(3))
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_conv2d_implicit_nhwc_f32_u8(
    kernels: &ImplicitConvF32Kernels,
    stream: &Arc<CudaStream>,
    input: &CudaSlice<u8>,
    input_off: usize,
    filter: &CudaSlice<u8>,
    filter_off: usize,
    output: &mut CudaSlice<u8>,
    output_off: usize,
    nb: u32,
    h: u32,
    w: u32,
    c: u32,
    cout: u32,
    kh: u32,
    kw: u32,
    p: u32,
    q: u32,
    pad_h: u32,
    pad_w: u32,
    stride_h: u32,
    stride_w: u32,
    bias: Option<&CudaSlice<u8>>,
    residual: Option<&CudaSlice<u8>>,
    temb: Option<&CudaSlice<u8>>,
    out_nhwc: bool,
) -> Result<()> {
    let m = nb * p * q;
    let n = cout;
    let k = kh * kw * c;
    if m == 0 || n == 0 {
        return Ok(());
    }
    if c % 4 != 0 || k % (K_STEP / 2) != 0 {
        return Err(SynaptixError::Unsupported("implicit_conv_f32: C%4 or K%8"));
    }
    let num_k_tiles = k.div_ceil(K_STEP);
    if num_k_tiles < 2 {
        return Err(SynaptixError::Unsupported("implicit_conv_f32: K<24"));
    }
    let (kfn, smem) = kernels.select(m, n, num_k_tiles);
    let esz = 4usize;
    let n_in = (nb * c * h * w) as usize;
    let n_f = (cout * c * kh * kw) as usize;
    let n_out = (m * n) as usize;
    let launch = super::launch_for(m, n, m % BM != 0 || n % BN != 0, smem);
    let (mi, ni, ki) = (m as i32, n as i32, k as i32);
    let (nbi, hi, wi, ci) = (nb as i32, h as i32, w as i32, c as i32);
    let (khi, kwi, pi, qi) = (kh as i32, kw as i32, p as i32, q as i32);
    let (shi, swi, phi, pwi) = (stride_h as i32, stride_w as i32, pad_h as i32, pad_w as i32);

    let in_v = unsafe {
        input
            .slice(input_off..input_off + n_in * esz)
            .transmute::<f32>(n_in)
            .ok_or_else(|| SynaptixError::Cuda("implicit_conv_f32: transmute input".into()))?
    };
    let f_v = unsafe {
        filter
            .slice(filter_off..filter_off + n_f * esz)
            .transmute::<f32>(n_f)
            .ok_or_else(|| SynaptixError::Cuda("implicit_conv_f32: transmute filter".into()))?
    };
    let mut out_s = output.slice_mut(output_off..output_off + n_out * esz);
    let mut out_v = unsafe {
        out_s
            .transmute_mut::<f32>(n_out)
            .ok_or_else(|| SynaptixError::Cuda("implicit_conv_f32: transmute out".into()))?
    };
    let nbias = n as usize;
    let ntemb = (nb * cout) as usize;
    let bias_v = match bias {
        Some(b) => unsafe { b.slice(..nbias * esz).transmute::<f32>(nbias) }
            .ok_or_else(|| SynaptixError::Cuda("implicit_conv_f32: transmute bias".into()))?,
        None => {
            let dummy = nbias.min(n_in);
            unsafe { input.slice(input_off..input_off + dummy * esz).transmute::<f32>(dummy) }
                .ok_or_else(|| SynaptixError::Cuda("implicit_conv_f32: dummy bias".into()))?
        }
    };
    let res_v = match residual {
        Some(r) => unsafe { r.slice(..n_out * esz).transmute::<f32>(n_out) }
            .ok_or_else(|| SynaptixError::Cuda("implicit_conv_f32: transmute residual".into()))?,
        None => {
            let dummy = n_in.min(n_out);
            unsafe { input.slice(input_off..input_off + dummy * esz).transmute::<f32>(dummy) }
                .ok_or_else(|| SynaptixError::Cuda("implicit_conv_f32: dummy residual".into()))?
        }
    };
    let temb_v = match temb {
        Some(t) => unsafe { t.slice(..ntemb * esz).transmute::<f32>(ntemb) }
            .ok_or_else(|| SynaptixError::Cuda("implicit_conv_f32: transmute temb".into()))?,
        None => {
            let dummy = ntemb.min(n_in);
            unsafe { input.slice(input_off..input_off + dummy * esz).transmute::<f32>(dummy) }
                .ok_or_else(|| SynaptixError::Cuda("implicit_conv_f32: dummy temb".into()))?
        }
    };
    let hb: i32 = if bias.is_some() { 1 } else { 0 };
    let hr: i32 = if residual.is_some() { 1 } else { 0 };
    let ht: i32 = if temb.is_some() { 1 } else { 0 };
    let onhwc: i32 = if out_nhwc { 1 } else { 0 };
    let mut bld = stream.launch_builder(kfn);
    bld.arg(&in_v)
        .arg(&f_v)
        .arg(&mut out_v)
        .arg(&mi)
        .arg(&ni)
        .arg(&ki)
        .arg(&nbi)
        .arg(&hi)
        .arg(&wi)
        .arg(&ci)
        .arg(&khi)
        .arg(&kwi)
        .arg(&pi)
        .arg(&qi)
        .arg(&shi)
        .arg(&swi)
        .arg(&phi)
        .arg(&pwi)
        .arg(&bias_v)
        .arg(&hb)
        .arg(&res_v)
        .arg(&hr)
        .arg(&temb_v)
        .arg(&ht)
        .arg(&onhwc);
    unsafe {
        bld.launch(launch)
            .map_err(|e| SynaptixError::Cuda(format!("launch implicit_conv_f32: {e:?}")))?;
    }
    Ok(())
}
