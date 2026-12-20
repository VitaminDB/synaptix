use std::sync::{Arc, OnceLock};

use cudarc::driver::sys::CUfunction_attribute_enum;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use parking_lot::Mutex;
use synaptix_core::error::{Result, SynaptixError};

use crate::ops::gemm::nvfp4::gemv::GemvGroup;
use crate::runtime::compile::{compile_module_with_opts, load_fn};

const SMEM_OPT_IN_BYTES: i32 = 99 * 1024;

pub struct Nvfp4W4a16Kernels {
    _module: Arc<CudaModule>,
    gemv_w8: CudaFunction,
    gemv_splitk: CudaFunction,
    gemv_grouped_splitk: CudaFunction,
    gemm_n8_w8: CudaFunction,
    gemm_n16_w8: CudaFunction,
    gemm_n8_splitk: CudaFunction,
    gemm_n16_splitk: CudaFunction,
    gemm_n8_grouped_splitk: CudaFunction,
    gemm_n16_grouped_splitk: CudaFunction,
    gemm_tiled: CudaFunction,
    num_sms: u32,
}

static CACHE_F16: OnceLock<Mutex<Vec<(usize, Arc<Nvfp4W4a16Kernels>)>>> = OnceLock::new();
static CACHE_BF16: OnceLock<Mutex<Vec<(usize, Arc<Nvfp4W4a16Kernels>)>>> = OnceLock::new();

impl Nvfp4W4a16Kernels {
    pub fn for_context(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        Self::build(
            ctx,
            CACHE_F16.get_or_init(|| Mutex::new(Vec::new())),
            &[],
            "w4a16_nvfp4.cu",
        )
    }

    pub fn for_context_bf16(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        Self::build(
            ctx,
            CACHE_BF16.get_or_init(|| Mutex::new(Vec::new())),
            &["-DSYN_OUT_BF16"],
            "w4a16_nvfp4_bf16.cu",
        )
    }

    fn build(
        ctx: &Arc<CudaContext>,
        cache: &Mutex<Vec<(usize, Arc<Nvfp4W4a16Kernels>)>>,
        opts: &[&str],
        name: &'static str,
    ) -> Result<Arc<Self>> {
        let key = Arc::as_ptr(ctx) as usize;
        {
            let g = cache.lock();
            for (k, v) in g.iter() {
                if *k == key {
                    return Ok(v.clone());
                }
            }
        }
        let src = include_str!("w4a16_nvfp4.cu");
        let module = compile_module_with_opts(ctx, src, name, opts, None)?;
        let gemv_w8 = load_fn(&module, "nvfp4_w4a16_gemv_w8")?;
        let gemv_splitk = load_fn(&module, "nvfp4_w4a16_gemv_splitk")?;
        let gemv_grouped_splitk = load_fn(&module, "nvfp4_w4a16_gemv_grouped_splitk")?;
        let gemm_n8_w8 = load_fn(&module, "nvfp4_w4a16_gemm_n8_w8")?;
        let gemm_n16_w8 = load_fn(&module, "nvfp4_w4a16_gemm_n16_w8")?;
        let gemm_n8_splitk = load_fn(&module, "nvfp4_w4a16_gemm_n8_splitk")?;
        let gemm_n16_splitk = load_fn(&module, "nvfp4_w4a16_gemm_n16_splitk")?;
        let gemm_n8_grouped_splitk = load_fn(&module, "nvfp4_w4a16_gemm_n8_grouped_splitk")?;
        let gemm_n16_grouped_splitk = load_fn(&module, "nvfp4_w4a16_gemm_n16_grouped_splitk")?;
        let gemm_tiled = load_fn(&module, "nvfp4_w4a16_gemm_tiled")?;
        for f in [&gemv_w8, &gemv_splitk, &gemv_grouped_splitk] {
            let _ = f.set_attribute(
                CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                SMEM_OPT_IN_BYTES,
            );
        }
        let num_sms = super::query_sm_count(ctx)?;
        let kernels = Arc::new(Self {
            _module: module,
            gemv_w8,
            gemv_splitk,
            gemv_grouped_splitk,
            gemm_n8_w8,
            gemm_n16_w8,
            gemm_n8_splitk,
            gemm_n16_splitk,
            gemm_n8_grouped_splitk,
            gemm_n16_grouped_splitk,
            gemm_tiled,
            num_sms,
        });
        cache.lock().push((key, kernels.clone()));
        Ok(kernels)
    }

    pub fn num_sms(&self) -> u32 {
        self.num_sms
    }
}

#[allow(clippy::too_many_arguments)]
pub fn nvfp4_w4a16_gemv(
    kernels: &Nvfp4W4a16Kernels,
    stream: &Arc<CudaStream>,
    packed_w: &CudaSlice<u8>,
    scales_w: &CudaSlice<u8>,
    x_bf16: &CudaSlice<u8>,
    out: &mut CudaSlice<u8>,
    n: u32,
    k: u32,
    global_scale: f32,
) -> Result<()> {
    if k % 64 != 0 || n % 16 != 0 {
        return Err(SynaptixError::Cuda(format!(
            "nvfp4_w4a16_gemv: invalid shape n={n} k={k}"
        )));
    }
    let use_w8 = n / 128 >= 2 * kernels.num_sms;
    if use_w8 {
        let smem = k * 2;
        if smem as i32 > SMEM_OPT_IN_BYTES {
            return Err(SynaptixError::Cuda(format!("nvfp4_w4a16_gemv: smem {smem} > limit")));
        }
        let cfg = LaunchConfig {
            grid_dim: (n.div_ceil(128), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem,
        };
        let mut b = stream.launch_builder(&kernels.gemv_w8);
        b.arg(packed_w)
            .arg(scales_w)
            .arg(x_bf16)
            .arg(out)
            .arg(&n)
            .arg(&k)
            .arg(&global_scale);
        unsafe { b.launch(cfg) }
            .map_err(|e| SynaptixError::Cuda(format!("launch nvfp4_w4a16_gemv_w8: {e:?}")))?;
    } else {
        let smem = 512 + k * 2;
        if smem as i32 > SMEM_OPT_IN_BYTES {
            return Err(SynaptixError::Cuda(format!("nvfp4_w4a16_gemv: smem {smem} > limit")));
        }
        let cfg = LaunchConfig {
            grid_dim: (n.div_ceil(16), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem,
        };
        let mut b = stream.launch_builder(&kernels.gemv_splitk);
        b.arg(packed_w)
            .arg(scales_w)
            .arg(x_bf16)
            .arg(out)
            .arg(&n)
            .arg(&k)
            .arg(&global_scale);
        unsafe { b.launch(cfg) }
            .map_err(|e| SynaptixError::Cuda(format!("launch nvfp4_w4a16_gemv_splitk: {e:?}")))?;
    }
    Ok(())
}

pub fn nvfp4_w4a16_gemv_grouped(
    kernels: &Nvfp4W4a16Kernels,
    stream: &Arc<CudaStream>,
    groups: &[GemvGroup],
    x_bf16: &CudaSlice<u8>,
    k: u32,
) -> Result<()> {
    if groups.is_empty() || groups.len() > 3 {
        return Err(SynaptixError::Unsupported(
            "nvfp4_w4a16_gemv_grouped: 1..=3 groups",
        ));
    }
    if k % 64 != 0 {
        return Err(SynaptixError::Cuda(format!(
            "nvfp4_w4a16_gemv_grouped: k={k} not multiple of 64"
        )));
    }
    let mut g = [GemvGroup {
        w_shuf: 0,
        scales: 0,
        out: 0,
        n: 0,
        global: 1.0,
    }; 3];
    let mut blocks = [0u32; 3];
    let mut total_blocks = 0u32;
    for (i, grp) in groups.iter().enumerate() {
        if grp.n % 16 != 0 {
            return Err(SynaptixError::Cuda(format!(
                "nvfp4_w4a16_gemv_grouped: n={} not multiple of 16",
                grp.n
            )));
        }
        g[i] = *grp;
        blocks[i] = grp.n.div_ceil(16);
        total_blocks += blocks[i];
    }
    let smem = 512 + k * 2;
    if smem as i32 > SMEM_OPT_IN_BYTES {
        return Err(SynaptixError::Cuda(format!(
            "nvfp4_w4a16_gemv_grouped: smem {smem} > limit"
        )));
    }
    let cfg = LaunchConfig {
        grid_dim: (total_blocks, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: smem,
    };
    let mut b = stream.launch_builder(&kernels.gemv_grouped_splitk);
    b.arg(&g[0].w_shuf)
        .arg(&g[0].scales)
        .arg(&g[0].out)
        .arg(&g[0].n)
        .arg(&g[0].global)
        .arg(&g[1].w_shuf)
        .arg(&g[1].scales)
        .arg(&g[1].out)
        .arg(&g[1].n)
        .arg(&g[1].global)
        .arg(&g[2].w_shuf)
        .arg(&g[2].scales)
        .arg(&g[2].out)
        .arg(&g[2].n)
        .arg(&g[2].global)
        .arg(&blocks[0])
        .arg(&blocks[1])
        .arg(x_bf16)
        .arg(&k);
    unsafe { b.launch(cfg) }
        .map_err(|e| SynaptixError::Cuda(format!("launch nvfp4_w4a16_gemv_grouped_splitk: {e:?}")))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn nvfp4_w4a16_gemm(
    kernels: &Nvfp4W4a16Kernels,
    stream: &Arc<CudaStream>,
    packed_w: &CudaSlice<u8>,
    scales_w: &CudaSlice<u8>,
    x_bf16: &CudaSlice<u8>,
    out: &mut CudaSlice<u8>,
    n: u32,
    k: u32,
    m: u32,
    global_scale: f32,
) -> Result<()> {
    if k % 64 != 0 || n % 16 != 0 {
        return Err(SynaptixError::Cuda(format!(
            "nvfp4_w4a16_gemm: invalid shape m={m} n={n} k={k}"
        )));
    }
    if m <= 8 {
        let use_splitk = n / 128 < 2 * kernels.num_sms;
        let (func, grid_x, block_x) = if use_splitk {
            (&kernels.gemm_n8_splitk, n.div_ceil(16), 256u32)
        } else {
            (&kernels.gemm_n8_w8, n.div_ceil(128), 256u32)
        };
        let cfg = LaunchConfig {
            grid_dim: (grid_x, 1, 1),
            block_dim: (block_x, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = stream.launch_builder(func);
        b.arg(packed_w)
            .arg(scales_w)
            .arg(x_bf16)
            .arg(out)
            .arg(&n)
            .arg(&k)
            .arg(&m)
            .arg(&global_scale);
        unsafe { b.launch(cfg) }
            .map_err(|e| SynaptixError::Cuda(format!("launch nvfp4_w4a16_gemm_n8: {e:?}")))?;
    } else if m <= 16 {
        let use_splitk = n / 128 < 2 * kernels.num_sms;
        let (func, grid_x, block_x) = if use_splitk {
            (&kernels.gemm_n16_splitk, n.div_ceil(16), 256u32)
        } else {
            (&kernels.gemm_n16_w8, n.div_ceil(128), 256u32)
        };
        let cfg = LaunchConfig {
            grid_dim: (grid_x, 1, 1),
            block_dim: (block_x, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = stream.launch_builder(func);
        b.arg(packed_w)
            .arg(scales_w)
            .arg(x_bf16)
            .arg(out)
            .arg(&n)
            .arg(&k)
            .arg(&m)
            .arg(&global_scale);
        unsafe { b.launch(cfg) }
            .map_err(|e| SynaptixError::Cuda(format!("launch nvfp4_w4a16_gemm_n16: {e:?}")))?;
    } else {
        let cfg = LaunchConfig {
            grid_dim: (n.div_ceil(128), m.div_ceil(64), 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = stream.launch_builder(&kernels.gemm_tiled);
        b.arg(packed_w)
            .arg(scales_w)
            .arg(x_bf16)
            .arg(out)
            .arg(&n)
            .arg(&k)
            .arg(&m)
            .arg(&global_scale);
        unsafe { b.launch(cfg) }
            .map_err(|e| SynaptixError::Cuda(format!("launch nvfp4_w4a16_gemm_tiled: {e:?}")))?;
    }
    Ok(())
}

pub fn nvfp4_w4a16_gemm_grouped(
    kernels: &Nvfp4W4a16Kernels,
    stream: &Arc<CudaStream>,
    groups: &[GemvGroup],
    x_bf16: &CudaSlice<u8>,
    k: u32,
    m: u32,
) -> Result<()> {
    if groups.is_empty() || groups.len() > 3 {
        return Err(SynaptixError::Unsupported(
            "nvfp4_w4a16_gemm_grouped: 1..=3 groups",
        ));
    }
    if k % 64 != 0 || m == 0 || m > 16 {
        return Err(SynaptixError::Cuda(format!(
            "nvfp4_w4a16_gemm_grouped: invalid k={k} m={m}"
        )));
    }
    let mut g = [GemvGroup {
        w_shuf: 0,
        scales: 0,
        out: 0,
        n: 0,
        global: 1.0,
    }; 3];
    let mut blocks = [0u32; 3];
    let mut total_blocks = 0u32;
    for (i, grp) in groups.iter().enumerate() {
        if grp.n % 16 != 0 {
            return Err(SynaptixError::Cuda(format!(
                "nvfp4_w4a16_gemm_grouped: n={} not multiple of 16",
                grp.n
            )));
        }
        g[i] = *grp;
        blocks[i] = grp.n.div_ceil(16);
        total_blocks += blocks[i];
    }
    let func = if m <= 8 {
        &kernels.gemm_n8_grouped_splitk
    } else {
        &kernels.gemm_n16_grouped_splitk
    };
    let cfg = LaunchConfig {
        grid_dim: (total_blocks, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut b = stream.launch_builder(func);
    b.arg(&g[0].w_shuf)
        .arg(&g[0].scales)
        .arg(&g[0].out)
        .arg(&g[0].n)
        .arg(&g[0].global)
        .arg(&g[1].w_shuf)
        .arg(&g[1].scales)
        .arg(&g[1].out)
        .arg(&g[1].n)
        .arg(&g[1].global)
        .arg(&g[2].w_shuf)
        .arg(&g[2].scales)
        .arg(&g[2].out)
        .arg(&g[2].n)
        .arg(&g[2].global)
        .arg(&blocks[0])
        .arg(&blocks[1])
        .arg(x_bf16)
        .arg(&k)
        .arg(&m);
    unsafe { b.launch(cfg) }
        .map_err(|e| SynaptixError::Cuda(format!("launch nvfp4_w4a16_gemm_grouped_splitk: {e:?}")))?;
    Ok(())
}
