use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaStream, LaunchConfig, PushKernelArg};
use parking_lot::Mutex;
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};

use crate::ops::gemm::nvfp4::query_sm_count;
use crate::runtime::compile::{compile_module_with_opts, load_fn};

const BN: u32 = 64;
const HD: u32 = 128;
pub const SPLIT_K_MAX: u32 = 128;

pub struct FlashNvfp4GqaKernels {
    m128_bf16: CudaFunction,
    m128_f16: CudaFunction,
    m64_bf16: CudaFunction,
    m64_f16: CudaFunction,
    merge_bf16: CudaFunction,
    merge_f16: CudaFunction,
    num_sms: u32,
    _module: Arc<CudaModule>,
}

static CACHE: OnceLock<Mutex<Vec<(usize, Arc<FlashNvfp4GqaKernels>)>>> = OnceLock::new();

impl FlashNvfp4GqaKernels {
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
        let src = include_str!("flash_nvfp4_gqa_splitkv.cu");
        let module = compile_module_with_opts(ctx, src, "flash_nvfp4_gqa_splitkv.cu", &[], None)?;
        let num_sms = query_sm_count(ctx)?;
        let new = Arc::new(Self {
            m128_bf16: load_fn(&module, "flash_nvfp4_gqa_m128_bf16")?,
            m128_f16: load_fn(&module, "flash_nvfp4_gqa_m128_f16")?,
            m64_bf16: load_fn(&module, "flash_nvfp4_gqa_m64_bf16")?,
            m64_f16: load_fn(&module, "flash_nvfp4_gqa_m64_f16")?,
            merge_bf16: load_fn(&module, "flash_nvfp4_gqa_merge_bf16")?,
            merge_f16: load_fn(&module, "flash_nvfp4_gqa_merge_f16")?,
            num_sms,
            _module: module,
        });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }

    pub fn plan_split_k(&self, b: u32, nh: u32, nkv: u32, t_q: u32, t_kv: u32) -> (u32, u32, u32) {
        let n_rep = nh / nkv.max(1);
        let m_total = n_rep * t_q;
        let bm = if m_total > 64 { 128u32 } else { 64u32 };
        let m_tiles = m_total.div_ceil(bm);
        let base_blocks = (b * nkv * m_tiles).max(1);
        let target_blocks = (self.num_sms * 2).max(1);
        let max_by_len = (t_kv / 512).max(1);
        let split_k = (target_blocks / base_blocks)
            .max(1)
            .min(max_by_len)
            .min(SPLIT_K_MAX);
        (bm, m_tiles, split_k)
    }
}

fn smem_bytes() -> u32 {
    BN * HD * 2 * 2 + BN * (HD / 2) * 2 + 2 * BN * (HD / 16)
}

#[allow(clippy::too_many_arguments)]
pub fn flash_nvfp4_gqa_splitkv(
    kernels: &FlashNvfp4GqaKernels,
    stream: &Arc<CudaStream>,
    q_dtype: DType,
    q: u64,
    k: u64,
    v: u64,
    k_scale: u64,
    v_scale: u64,
    out: u64,
    part_m: u64,
    part_l: u64,
    part_acc: u64,
    b: u32,
    nh: u32,
    nkv: u32,
    t_q: u32,
    t_kv: u32,
    scale: f32,
    causal: bool,
    t_stride: u32,
    bm: u32,
    m_tiles: u32,
    split_k: u32,
) -> Result<()> {
    if b == 0 || nh == 0 || t_q == 0 || t_kv == 0 {
        return Ok(());
    }
    if nkv == 0 || nh % nkv != 0 {
        return Err(SynaptixError::Unsupported("flash_nvfp4_gqa: nh % nkv != 0"));
    }
    if split_k == 0 || split_k > SPLIT_K_MAX {
        return Err(SynaptixError::Cuda(format!("flash_nvfp4_gqa: split_k={split_k}")));
    }
    let (split_fn, merge_fn, threads) = match (q_dtype, bm) {
        (DType::BF16, 128) => (&kernels.m128_bf16, &kernels.merge_bf16, 256u32),
        (DType::F16, 128) => (&kernels.m128_f16, &kernels.merge_f16, 256u32),
        (DType::BF16, 64) => (&kernels.m64_bf16, &kernels.merge_bf16, 128u32),
        (DType::F16, 64) => (&kernels.m64_f16, &kernels.merge_f16, 128u32),
        _ => return Err(SynaptixError::Unsupported("flash_nvfp4_gqa: dtype/bm")),
    };
    let (b_i, nh_i, nkv_i, tq_i, tkv_i) =
        (b as i32, nh as i32, nkv as i32, t_q as i32, t_kv as i32);
    let causal_i: i32 = if causal { 1 } else { 0 };
    let ts_i: i32 = t_stride as i32;
    let sk_i: i32 = split_k as i32;
    {
        let mut bld = stream.launch_builder(split_fn);
        bld.arg(&q)
            .arg(&k)
            .arg(&v)
            .arg(&k_scale)
            .arg(&v_scale)
            .arg(&out)
            .arg(&part_m)
            .arg(&part_l)
            .arg(&part_acc)
            .arg(&scale)
            .arg(&b_i)
            .arg(&nh_i)
            .arg(&nkv_i)
            .arg(&tq_i)
            .arg(&tkv_i)
            .arg(&causal_i)
            .arg(&ts_i)
            .arg(&sk_i);
        unsafe {
            bld.launch(LaunchConfig {
                grid_dim: (split_k, m_tiles, b * nkv),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: smem_bytes(),
            })
        }
        .map_err(|e| SynaptixError::Cuda(format!("launch flash_nvfp4_gqa_split: {e:?}")))?;
    }
    if split_k > 1 {
        let rows = b * nh * t_q;
        let mut bld = stream.launch_builder(merge_fn);
        bld.arg(&part_m)
            .arg(&part_l)
            .arg(&part_acc)
            .arg(&out)
            .arg(&sk_i);
        unsafe {
            bld.launch(LaunchConfig {
                grid_dim: (rows, 1, 1),
                block_dim: (HD, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| SynaptixError::Cuda(format!("launch flash_nvfp4_gqa_merge: {e:?}")))?;
    }
    Ok(())
}
