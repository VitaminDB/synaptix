use std::sync::{Arc, OnceLock};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use half::{bf16, f16};
use parking_lot::Mutex;
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};

use crate::runtime::compile::{compile_module_with_opts, load_fn};

const BM: u32 = 64;
const BN: u32 = 32;
const THREADS: u32 = 128;

pub struct FlashNvfp4SplitqKernels {
    f16_hd128: CudaFunction,
    bf16_hd128: CudaFunction,
    _module: Arc<CudaModule>,
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<FlashNvfp4SplitqKernels>)>>> = OnceLock::new();

impl FlashNvfp4SplitqKernels {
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
        let src = include_str!("flash_nvfp4_splitq.cu");
        let module = compile_module_with_opts(ctx, src, "flash_nvfp4_splitq.cu", &[], None)?;
        let new = Arc::new(Self {
            f16_hd128: load_fn(&module, "flash_nvfp4_splitq_f16_hd128")?,
            bf16_hd128: load_fn(&module, "flash_nvfp4_splitq_bf16_hd128")?,
            _module: module,
        });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }
}

fn smem_bytes(d: u32) -> u32 {
    BN * d * 2 * 2 + BN * (d / 2) * 2 + 2 * BN * (d / 16)
}

#[allow(clippy::too_many_arguments)]
pub fn flash_nvfp4_splitq_u8(
    kernels: &FlashNvfp4SplitqKernels,
    stream: &Arc<CudaStream>,
    q: &CudaSlice<u8>,
    q_off: usize,
    k: &CudaSlice<u8>,
    k_off: usize,
    v: &CudaSlice<u8>,
    v_off: usize,
    k_scale: &CudaSlice<u8>,
    ks_off: usize,
    v_scale: &CudaSlice<u8>,
    vs_off: usize,
    out: &mut CudaSlice<u8>,
    out_off: usize,
    b: u32,
    nh: u32,
    nkv: u32,
    t_q: u32,
    t_kv: u32,
    d: u32,
    scale: f32,
    causal: bool,
    t_stride: u32,
    q_dtype: DType,
) -> Result<()> {
    if b == 0 || nh == 0 || t_q == 0 || t_kv == 0 {
        return Ok(());
    }
    if d != 128 || nkv == 0 || nh % nkv != 0 {
        return Err(SynaptixError::Unsupported("flash_nvfp4_splitq: hd=128 and nh%nkv==0"));
    }
    let func = match q_dtype {
        DType::BF16 => &kernels.bf16_hd128,
        DType::F16 => &kernels.f16_hd128,
        _ => return Err(SynaptixError::Unsupported("flash_nvfp4_splitq: dtype")),
    };
    let smem = smem_bytes(d);
    let n_rep = nh / nkv;
    let cfg = LaunchConfig {
        grid_dim: (n_rep, t_q.div_ceil(BM), b * nkv),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: smem,
    };
    let t_stride_eff = if t_stride > 0 { t_stride } else { t_kv } as usize;
    let nb = (d / 16) as usize;
    let q_n = (b as usize) * (nh as usize) * (t_q as usize) * (d as usize);
    let kv_n = (b as usize) * (nkv as usize) * t_stride_eff * (d as usize / 2);
    let scale_n = (b as usize) * (nkv as usize) * t_stride_eff * nb;
    let (b_i, nh_i, nkv_i, tq_i, tkv_i) =
        (b as i32, nh as i32, nkv as i32, t_q as i32, t_kv as i32);
    let causal_i: i32 = if causal { 1 } else { 0 };
    let ts_i: i32 = t_stride as i32;
    let k_v = k.slice(k_off..k_off + kv_n);
    let v_v = v.slice(v_off..v_off + kv_n);
    let ks_v = k_scale.slice(ks_off..ks_off + scale_n);
    let vs_v = v_scale.slice(vs_off..vs_off + scale_n);
    macro_rules! run {
        ($t:ty) => {{
            let q_v = unsafe {
                q.slice(q_off..q_off + q_n * 2)
                    .transmute::<$t>(q_n)
                    .ok_or_else(|| SynaptixError::Cuda("flash_nvfp4_splitq: transmute q".into()))?
            };
            let mut o_s = out.slice_mut(out_off..out_off + q_n * 2);
            let mut o_v = unsafe {
                o_s.transmute_mut::<$t>(q_n)
                    .ok_or_else(|| SynaptixError::Cuda("flash_nvfp4_splitq: transmute out".into()))?
            };
            let mut bld = stream.launch_builder(func);
            bld.arg(&q_v)
                .arg(&k_v)
                .arg(&v_v)
                .arg(&ks_v)
                .arg(&vs_v)
                .arg(&mut o_v)
                .arg(&scale)
                .arg(&b_i)
                .arg(&nh_i)
                .arg(&nkv_i)
                .arg(&tq_i)
                .arg(&tkv_i)
                .arg(&causal_i)
                .arg(&ts_i);
            unsafe { bld.launch(cfg) }
                .map_err(|e| SynaptixError::Cuda(format!("launch flash_nvfp4_splitq: {e:?}")))?;
        }};
    }
    match q_dtype {
        DType::F16 => run!(f16),
        DType::BF16 => run!(bf16),
        _ => unreachable!(),
    }
    Ok(())
}
